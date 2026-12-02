//! A per-repository linear ranker over the six signals' rank and strength features.

use std::{
    collections::{BTreeMap, HashSet},
    fs, io,
    io::Write,
    path::{Path, PathBuf},
    process,
};

use anyhow::{Context, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::{git::Repository, store};

pub(crate) const SIGNALS: usize = 6;
pub(crate) const FEATURES: usize = 4 * SIGNALS;
pub(crate) const MIN_TRAINING_CASES: usize = 10;
pub(crate) const BM25: usize = 0;
pub(crate) const PATH: usize = 1;
pub(crate) const RECENCY: usize = 2;
pub(crate) const COCHANGE: usize = 3;
pub(crate) const HISTORY: usize = 4;
pub(crate) const SEMANTIC: usize = 5;

const SCHEMA_VERSION: u64 = 1;
const LAMBDA: f64 = 1.0;
const MAX_ITERATIONS: usize = 200;
const TOLERANCE: f64 = 1e-7;
// Larger cases keep the leading candidates and a weighted sample of the rest.
const FULL_CASE: usize = 512;
const TOP: usize = 64;

pub(crate) type Weights = [f64; FEATURES];

/// One candidate file's place in each signal. Rank zero means no match.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Signals {
    pub rank: [usize; SIGNALS],
    /// Higher-is-better strength normalized within the query to [0, 1].
    pub strength: [f64; SIGNALS],
}

impl Signals {
    pub fn vote(&self, signal: usize) -> f64 {
        match self.rank[signal] {
            0 => 0.0,
            rank => 1.0 / (60.0 + rank as f64),
        }
    }

    /// The equal-weight score sums identical votes in the same order, whatever their signal.
    pub fn baseline(&self) -> f64 {
        let mut votes: [f64; SIGNALS] = std::array::from_fn(|s| self.vote(s));
        votes.sort_unstable_by(f64::total_cmp);
        votes.iter().sum()
    }

    pub fn features(&self) -> [f64; FEATURES] {
        let mut x = [0.0; FEATURES];
        for s in 0..SIGNALS {
            if self.rank[s] > 0 {
                let rank = self.rank[s] as f64;
                x[4 * s] = 61.0 / (60.0 + rank);
                x[4 * s + 1] = 2.0 / (1.0 + rank);
                x[4 * s + 2] = self.strength[s];
                x[4 * s + 3] = 1.0;
            }
        }
        x
    }

    pub fn score(&self, weights: &Weights) -> f64 {
        dot(weights, &self.features())
    }
}

/// Equal-weight RRF: one unit on each signal's scaled reciprocal rank.
pub(crate) fn prior() -> Weights {
    std::array::from_fn(|k| if k % 4 == 0 { 1.0 } else { 0.0 })
}

// No signal may reward a worse rank or a weaker match. Presence weights are free.
fn project(w: &mut Weights) {
    for (k, value) in w.iter_mut().enumerate() {
        if k % 4 != 3 {
            *value = value.max(0.0);
        }
    }
}

fn dot<T: Copy + Into<f64>>(w: &Weights, x: &[T; FEATURES]) -> f64 {
    w.iter().zip(x).map(|(w, &x)| w * x.into()).sum()
}

/// One query's candidates: relevant rows first, then negatives, then a weighted tail sample.
pub(crate) struct TrainingCase {
    rows: Vec<[f32; FEATURES]>,
    positives: usize,
    tail: usize,
    tail_log_weight: f64,
}

impl TrainingCase {
    /// None unless the query has both a relevant and a non-relevant candidate.
    pub fn new(candidates: &BTreeMap<Vec<u8>, Signals>, relevant: &HashSet<&[u8]>) -> Option<Self> {
        Self::bounded(candidates, relevant, FULL_CASE)
    }

    fn bounded(
        candidates: &BTreeMap<Vec<u8>, Signals>,
        relevant: &HashSet<&[u8]>,
        full: usize,
    ) -> Option<Self> {
        let all: Vec<&Signals> = candidates.values().collect();
        let (mut positive, mut negative) = (Vec::new(), Vec::new());
        for (i, path) in candidates.keys().enumerate() {
            if relevant.contains(path.as_slice()) {
                positive.push(i);
            } else {
                negative.push(i);
            }
        }
        if positive.is_empty() || negative.is_empty() {
            return None;
        }
        let row = |i: usize| all[i].features().map(|x| x as f32);
        let mut rows: Vec<_> = positive.iter().map(|&i| row(i)).collect();
        let positives = rows.len();
        if all.len() <= full {
            rows.extend(negative.iter().map(|&i| row(i)));
            return Some(Self {
                tail: rows.len(),
                rows,
                positives,
                tail_log_weight: 0.0,
            });
        }
        let mut keep = vec![false; all.len()];
        for s in 0..SIGNALS {
            let mut matched: Vec<_> = (0..all.len()).filter(|&i| all[i].rank[s] > 0).collect();
            matched.sort_by_key(|&i| all[i].rank[s]);
            for &i in matched.iter().take(TOP) {
                keep[i] = true;
            }
        }
        let mut leading: Vec<_> = (0..all.len()).map(|i| (all[i].baseline(), i)).collect();
        leading.sort_by(|(a, _), (b, _)| b.total_cmp(a));
        for &(_, i) in leading.iter().take(TOP) {
            keep[i] = true;
        }
        let mut rest = Vec::new();
        for &i in &negative {
            if keep[i] {
                rows.push(row(i));
            } else {
                rest.push(i);
            }
        }
        let tail = rows.len();
        let sampled = rest.len().min(TOP);
        rows.extend((0..sampled).map(|n| row(rest[n * rest.len() / sampled])));
        Some(Self {
            rows,
            positives,
            tail,
            tail_log_weight: if sampled > 0 {
                (rest.len() as f64 / sampled as f64).ln()
            } else {
                0.0
            },
        })
    }

    /// Softmax cross-entropy against the mean of the relevant rows, and its gradient.
    fn loss(&self, w: &Weights) -> (f64, Weights) {
        let logits: Vec<f64> = self
            .rows
            .iter()
            .enumerate()
            .map(|(j, x)| {
                let shift = if j < self.tail {
                    0.0
                } else {
                    self.tail_log_weight
                };
                dot(w, x) + shift
            })
            .collect();
        let top = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut total = 0.0;
        let mut expected = [0.0; FEATURES];
        for (x, logit) in self.rows.iter().zip(&logits) {
            let weight = (logit - top).exp();
            total += weight;
            for (e, &x) in expected.iter_mut().zip(x) {
                *e += weight * f64::from(x);
            }
        }
        let mut loss = top + total.ln();
        let mut gradient = expected.map(|e| e / total);
        let positives = self.positives as f64;
        for (x, logit) in self.rows[..self.positives].iter().zip(&logits) {
            loss -= logit / positives;
            for (g, &x) in gradient.iter_mut().zip(x) {
                *g -= f64::from(x) / positives;
            }
        }
        (loss, gradient)
    }
}

/// Cases are summed in their given order, so the result is deterministic.
fn objective(cases: &[&TrainingCase], w: &Weights) -> (f64, Weights) {
    let parts: Vec<_> = cases.par_iter().map(|case| case.loss(w)).collect();
    let mut loss = 0.0;
    let mut gradient = [0.0; FEATURES];
    for (part, slope) in parts {
        loss += part;
        for (g, s) in gradient.iter_mut().zip(slope) {
            *g += s;
        }
    }
    for ((g, w), p) in gradient.iter_mut().zip(w).zip(prior()) {
        loss += LAMBDA / 2.0 * (w - p) * (w - p);
        *g += LAMBDA * (w - p);
    }
    (loss, gradient)
}

fn step(w: &Weights, direction: &Weights, length: f64) -> Weights {
    let mut next = std::array::from_fn(|k| w[k] + length * direction[k]);
    project(&mut next);
    next
}

/// Spectral projected gradient with a monotone Armijo line search.
pub(crate) fn fit(cases: &[&TrainingCase], start: Option<&Weights>) -> Weights {
    const ARMIJO: f64 = 1e-4;
    const BACKTRACKS: usize = 40;
    let (alpha_min, alpha_max) = (1e-10, 1e10);
    let mut w = *start.unwrap_or(&prior());
    project(&mut w);
    let (mut loss, mut gradient) = objective(cases, &w);
    let descent = |w: &Weights, g: &Weights, alpha: f64| -> Weights {
        let target = step(w, g, -alpha);
        std::array::from_fn(|k| target[k] - w[k])
    };
    let stationarity = |w: &Weights, g: &Weights| {
        descent(w, g, 1.0)
            .iter()
            .fold(0.0, |norm: f64, d| norm.max(d.abs()))
    };
    let initial = stationarity(&w, &gradient);
    let mut alpha = if initial > 0.0 {
        (1.0 / initial).clamp(alpha_min, alpha_max)
    } else {
        1.0
    };
    for _ in 0..MAX_ITERATIONS {
        if stationarity(&w, &gradient) <= TOLERANCE {
            break;
        }
        let direction = descent(&w, &gradient, alpha);
        let slope: f64 = gradient.iter().zip(&direction).map(|(g, d)| g * d).sum();
        let mut length = 1.0;
        let mut accepted = None;
        for _ in 0..BACKTRACKS {
            let trial = step(&w, &direction, length);
            let (trial_loss, trial_gradient) = objective(cases, &trial);
            if trial_loss <= loss + ARMIJO * length * slope {
                accepted = Some((trial, trial_loss, trial_gradient));
                break;
            }
            length /= 2.0;
        }
        let Some((next, next_loss, next_gradient)) = accepted else {
            break;
        };
        let (mut ss, mut sy) = (0.0, 0.0);
        for k in 0..FEATURES {
            let s = next[k] - w[k];
            ss += s * s;
            sy += s * (next_gradient[k] - gradient[k]);
        }
        alpha = if sy > 0.0 {
            (ss / sy).clamp(alpha_min, alpha_max)
        } else {
            alpha_max
        };
        (w, loss, gradient) = (next, next_loss, next_gradient);
    }
    w
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
struct SignalWeights {
    rrf: f64,
    sharp: f64,
    raw: f64,
    present: f64,
}

#[derive(Debug, Serialize, Deserialize)]
struct SignalTable {
    file_bm25: SignalWeights,
    path_match: SignalWeights,
    git_recency: SignalWeights,
    git_cochange: SignalWeights,
    history_lookup: SignalWeights,
    semantic_maxsim: SignalWeights,
}

impl SignalTable {
    fn new(w: &Weights) -> Self {
        let signal = |s: usize| SignalWeights {
            rrf: w[4 * s],
            sharp: w[4 * s + 1],
            raw: w[4 * s + 2],
            present: w[4 * s + 3],
        };
        Self {
            file_bm25: signal(BM25),
            path_match: signal(PATH),
            git_recency: signal(RECENCY),
            git_cochange: signal(COCHANGE),
            history_lookup: signal(HISTORY),
            semantic_maxsim: signal(SEMANTIC),
        }
    }

    fn weights(&self) -> Weights {
        let signals = [
            self.file_bm25,
            self.path_match,
            self.git_recency,
            self.git_cochange,
            self.history_lookup,
            self.semantic_maxsim,
        ];
        std::array::from_fn(|k| {
            let s = &signals[k / 4];
            [s.rrf, s.sharp, s.raw, s.present][k % 4]
        })
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct ModelFile {
    schema_version: u64,
    model_key: Option<String>,
    trained_cases: usize,
    head: String,
    weights: SignalTable,
}

pub(crate) fn path(repo: &Repository, data: &Path) -> Result<PathBuf> {
    Ok(store::repo_data_dir(repo, data)?.join("ranker.json"))
}

/// Replace the model in one rename so a concurrent lookup reads either version whole.
pub(crate) fn save(
    path: &Path,
    model_key: Option<&str>,
    trained_cases: usize,
    head: &str,
    weights: &Weights,
) -> Result<()> {
    let json = serde_json::to_vec_pretty(&ModelFile {
        schema_version: SCHEMA_VERSION,
        model_key: model_key.map(str::to_owned),
        trained_cases,
        head: head.to_owned(),
        weights: SignalTable::new(weights),
    })?;
    let directory = path.parent().context("missing model directory")?;
    let (temporary, mut file) = (0..)
        .find_map(|n| {
            let name = directory.join(format!(".ranker.json.{}.{n}.tmp", process::id()));
            match fs::File::options().write(true).create_new(true).open(&name) {
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => None,
                file => Some(file.map(|file| (name, file))),
            }
        })
        .unwrap()
        .with_context(|| format!("creating a temporary model in {}", directory.display()))?;
    let written = file
        .write_all(&json)
        .and_then(|()| file.sync_all())
        .and_then(|()| fs::rename(&temporary, path));
    if let Err(error) = written {
        let _ = fs::remove_file(&temporary);
        return Err(error).with_context(|| format!("writing {}", path.display()));
    }
    Ok(())
}

pub(crate) fn remove(path: &Path) -> Result<()> {
    match fs::remove_file(path) {
        Err(error) if error.kind() != io::ErrorKind::NotFound => {
            Err(error).with_context(|| format!("removing {}", path.display()))
        }
        _ => Ok(()),
    }
}

/// None selects the equal-weight baseline: no model, another format or encoder, or too few cases.
pub(crate) fn load(path: &Path, model_key: Option<&str>) -> Result<Option<Weights>> {
    #[derive(Deserialize)]
    struct Version {
        schema_version: u64,
    }
    let bytes = match fs::read(path) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        bytes => bytes.with_context(|| format!("reading {}", path.display()))?,
    };
    let invalid = || format!("invalid model {}", path.display());
    let version: Version = serde_json::from_slice(&bytes).with_context(invalid)?;
    if version.schema_version != SCHEMA_VERSION {
        return Ok(None);
    }
    let file: ModelFile = serde_json::from_slice(&bytes).with_context(invalid)?;
    let weights = file.weights.weights();
    Ok((file.trained_cases >= MIN_TRAINING_CASES
        && file.model_key.as_deref() == model_key
        && weights.iter().all(|w| w.is_finite()))
    .then_some(weights))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use ndarray::array;

    use super::*;
    use crate::{
        rank::{
            Scores, fuse_bm25, fuse_cochange, fuse_history, fuse_path, fuse_recency, fuse_semantic,
        },
        semantic::{ChunkEmbedding, FileChunks},
    };

    fn path(name: &str) -> Vec<u8> {
        name.as_bytes().to_vec()
    }

    #[test]
    fn features_follow_each_signals_rank_and_normalized_strength() {
        let mut scores: Scores = ["a", "b", "c", "d"]
            .into_iter()
            .map(|name| (path(name), Signals::default()))
            .collect();
        fuse_bm25(
            &mut scores,
            vec![(path("a"), -4.0), (path("b"), -4.0), (path("c"), -1.0)],
        );
        fuse_path(
            &mut scores,
            vec![
                (path("a"), (3, 0)),
                (path("b"), (2, 0)),
                (path("c"), (1, 2)),
                (path("d"), (1, 1)),
            ],
        );
        fuse_recency(
            &mut scores,
            vec![(path("a"), 5), (path("b"), 5), (path("c"), 5)],
        );
        fuse_cochange(&mut scores, vec![(path("b"), 2), (path("c"), 4)]);
        fuse_history(&mut scores, vec![(path("a"), 0.5), (path("d"), 2.0)]);
        let file = |v: f32| {
            Arc::new(FileChunks {
                chunks: vec![ChunkEmbedding::from_f32(&array![[v, 0.]])],
            })
        };
        // MaxSim is negative for a and b. File d has no chunks.
        let files = [
            ("a", file(-1.)),
            ("b", file(-3.)),
            ("c", file(1.)),
            ("d", Arc::default()),
        ];
        fuse_semantic(
            &mut scores,
            &array![[1., 0.]],
            &files.map(|(name, chunks)| (path(name), chunks)),
        );

        let rank = |r: f64| [61.0 / (60.0 + r), 2.0 / (1.0 + r)];
        let signal = |r: f64, strength: f64| [rank(r)[0], rank(r)[1], strength, 1.0];
        let absent = [0.0; 4];
        let expected = [
            (
                "a",
                [
                    signal(1., 1.),
                    signal(1., 1.),
                    signal(1., 1.),
                    absent,
                    signal(2., 0.25),
                    signal(2., 0.5),
                ],
            ),
            (
                "b",
                [
                    signal(1., 1.),
                    signal(2., 2. / 3.),
                    signal(1., 1.),
                    signal(2., 0.5),
                    absent,
                    signal(3., 0.),
                ],
            ),
            (
                "c",
                [
                    signal(3., 0.25),
                    signal(3., 2. / 3. / 3.),
                    signal(1., 1.),
                    signal(1., 1.),
                    absent,
                    signal(1., 1.),
                ],
            ),
            (
                "d",
                [
                    absent,
                    signal(4., 0.5 / 3.),
                    absent,
                    absent,
                    signal(1., 1.),
                    absent,
                ],
            ),
        ];
        for (name, signals) in expected {
            let actual = scores[&path(name)];
            assert_eq!(actual.features(), *signals.as_flattened(), "{name}");
            let votes: Vec<_> = (0..SIGNALS).map(|s| actual.vote(s)).collect();
            let present: Vec<_> = signals.iter().map(|s| s[3] == 1.0).collect();
            assert_eq!(votes.iter().map(|v| *v > 0.0).collect::<Vec<_>>(), present);
        }
        assert_eq!(
            Signals::default().score(&prior()),
            0.0,
            "an unmatched file scores zero"
        );
    }

    /// A relevant file and one decoy per query, plus identical filler candidates.
    fn case(relevant: Signals, decoy: Signals, filler: usize) -> TrainingCase {
        let mut candidates = BTreeMap::from([(path("relevant"), relevant), (path("decoy"), decoy)]);
        for n in 0..filler {
            candidates.insert(path(&format!("filler{n}")), Signals::default());
        }
        TrainingCase::new(&candidates, &HashSet::from([b"relevant".as_slice()])).unwrap()
    }

    fn signals(entries: &[(usize, usize, f64)]) -> Signals {
        let mut signals = Signals::default();
        for &(s, rank, strength) in entries {
            signals.rank[s] = rank;
            signals.strength[s] = strength;
        }
        signals
    }

    #[test]
    fn indistinguishable_candidates_keep_the_prior() {
        let same = signals(&[(BM25, 1, 1.0), (RECENCY, 1, 1.0)]);
        let cases: Vec<_> = (0..12).map(|_| case(same, same, 0)).collect();
        let weights = fit(&cases.iter().collect::<Vec<_>>(), None);
        for (w, p) in weights.iter().zip(prior()) {
            assert!((w - p).abs() < 1e-12, "{weights:?}");
        }
    }

    #[test]
    fn misleading_signals_stop_at_zero_while_presence_can_turn_negative() {
        // The decoy is always the most recent file and the only co-changed one.
        let relevant = signals(&[(BM25, 1, 1.0), (RECENCY, 5, 0.2)]);
        let decoy = signals(&[(BM25, 1, 1.0), (RECENCY, 1, 1.0), (COCHANGE, 1, 1.0)]);
        let cases: Vec<_> = (0..20).map(|_| case(relevant, decoy, 2)).collect();
        let weights = fit(&cases.iter().collect::<Vec<_>>(), None);
        assert!(
            weights
                .iter()
                .enumerate()
                .all(|(k, w)| k % 4 == 3 || *w >= 0.0),
            "{weights:?}"
        );
        assert_eq!(weights[4 * RECENCY + 1], 0.0, "{weights:?}");
        assert_eq!(weights[4 * RECENCY + 2], 0.0, "{weights:?}");
        assert!(weights[4 * COCHANGE + 3] < 0.0, "{weights:?}");
    }

    #[test]
    fn strong_bm25_and_maxsim_matches_outrank_decoys_with_more_votes() {
        // Close ranks give nearly equal votes. The strengths separate the files.
        let relevant = signals(&[(BM25, 1, 1.0), (RECENCY, 2, 0.9), (SEMANTIC, 1, 1.0)]);
        let decoy = signals(&[
            (BM25, 2, 0.1),
            (PATH, 1, 1.0 / 6.0),
            (RECENCY, 1, 1.0),
            (SEMANTIC, 2, 0.05),
        ]);
        assert!(decoy.baseline() > relevant.baseline());
        let cases: Vec<_> = (0..12).map(|_| case(relevant, decoy, 4)).collect();
        let cases: Vec<_> = cases.iter().collect();
        let weights = fit(&cases, None);
        assert!(
            relevant.score(&weights) > decoy.score(&weights),
            "{weights:?}"
        );
        assert!(weights[4 * BM25 + 2] > 0.0 && weights[4 * SEMANTIC + 2] > 0.0);
        // Identical inputs give identical weights, from any feasible start.
        assert_eq!(fit(&cases, None), weights);
        let restarted = fit(&cases, Some(&[0.5; FEATURES]));
        for (a, b) in restarted.iter().zip(&weights) {
            assert!((a - b).abs() < 1e-5, "{restarted:?} {weights:?}");
        }
    }

    #[test]
    fn a_signal_that_points_either_way_loses_weight() {
        let lexical = (BM25, 1, 1.0);
        let weak = (BM25, 2, 0.5);
        let mut cases = Vec::new();
        for n in 0..20 {
            let (relevant, decoy) = if n % 2 == 0 {
                ((HISTORY, 1, 1.0), (HISTORY, 2, 0.5))
            } else {
                ((HISTORY, 2, 0.5), (HISTORY, 1, 1.0))
            };
            cases.push(case(
                signals(&[lexical, relevant]),
                signals(&[weak, decoy]),
                0,
            ));
        }
        let weights = fit(&cases.iter().collect::<Vec<_>>(), None);
        let total = |s: usize| weights[4 * s] + weights[4 * s + 1] + weights[4 * s + 2];
        assert!(total(HISTORY) < 1.0, "{weights:?}");
        assert!(total(BM25) > 1.0, "{weights:?}");
    }

    #[test]
    fn weighted_tail_sample_estimates_the_full_objective() {
        let mut candidates = BTreeMap::new();
        for n in 0..2000_usize {
            let mut signals = signals(&[(RECENCY, n + 2, 1.0 - n as f64 / 2000.0)]);
            if n % 3 == 0 {
                signals.rank[BM25] = n / 3 + 2;
                signals.strength[BM25] = 1.0 / (1.0 + n as f64);
            }
            candidates.insert(path(&format!("{n:04}")), signals);
        }
        let relevant = signals(&[(BM25, 1, 1.0), (RECENCY, 1, 1.0), (PATH, 1, 1.0)]);
        candidates.insert(path("relevant"), relevant);
        let relevant = HashSet::from([b"relevant".as_slice()]);
        let full = TrainingCase::bounded(&candidates, &relevant, usize::MAX).unwrap();
        let sampled = TrainingCase::new(&candidates, &relevant).unwrap();
        assert_eq!(full.rows.len(), 2001);
        assert!(
            sampled.rows.len() <= 1 + 64 * 3 + 64,
            "{}",
            sampled.rows.len()
        );
        let mut unweighted = TrainingCase::new(&candidates, &relevant).unwrap();
        unweighted.tail_log_weight = 0.0;
        let mut tilted = prior();
        tilted[4 * RECENCY + 1] = 2.0;
        tilted[4 * BM25 + 2] = 3.0;
        tilted[4 * PATH + 3] = -1.0;
        for w in [prior(), tilted] {
            let (exact, _) = full.loss(&w);
            let (estimate, _) = sampled.loss(&w);
            let (biased, _) = unweighted.loss(&w);
            assert!(
                (estimate - exact).abs() < 0.01 * exact,
                "{estimate} {exact}"
            );
            assert!(exact - biased > 0.25 * exact, "{biased} {exact}");
        }
    }

    #[test]
    fn saved_models_load_only_when_compatible() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let file = dir.path().join("ranker.json");
        assert_eq!(load(&file, None)?, None);
        let weights: Weights = std::array::from_fn(|k| k as f64 / 7.0 - 1.0);
        save(&file, Some("model"), 10, "head", &weights)?;
        let names: Vec<_> = fs::read_dir(dir.path())?
            .map(|entry| entry.map(|e| e.file_name()))
            .collect::<io::Result<_>>()?;
        assert_eq!(names, ["ranker.json"]);
        let loaded = load(&file, Some("model"))?.unwrap();
        for (a, b) in loaded.iter().zip(&weights) {
            assert!((a - b).abs() <= 1e-15, "{loaded:?}");
        }
        let json: serde_json::Value = serde_json::from_slice(&fs::read(&file)?)?;
        assert_eq!(json["weights"]["git_cochange"]["present"], weights[15]);
        assert_eq!(load(&file, None)?, None);
        assert_eq!(load(&file, Some("other"))?, None);

        save(&file, None, MIN_TRAINING_CASES - 1, "head", &weights)?;
        assert_eq!(load(&file, None)?, None);
        fs::write(&file, r#"{"schema_version": 2, "layers": []}"#)?;
        assert_eq!(load(&file, None)?, None);
        for invalid in ["{", r#"{"schema_version": 1}"#, r#"{"weights": {}}"#] {
            fs::write(&file, invalid)?;
            assert!(load(&file, None).is_err(), "{invalid}");
        }
        remove(&file)?;
        assert!(!file.exists());
        remove(&file)?;
        Ok(())
    }
}
