use std::{
    borrow::Cow,
    cmp::Ordering,
    collections::{BTreeMap, BTreeSet, HashMap},
    path::Path,
    sync::Arc,
};

use anyhow::{Context, Result};
use ndarray::Array2;
use rusqlite::{Connection, Savepoint, TransactionBehavior, params};

use crate::{
    chunk::{SourceSpan, best_span, winning_span},
    git::{Entry, Repository, TreeDelta, WorktreeChanges},
    history::FixLinks,
    index,
    semantic::{
        FileChunks, SemanticEncoder, adapter,
        cache::{ActiveFiles, Edits, SemanticCache},
        maxsim,
    },
};

mod history;
pub(crate) mod model;
mod touches;
use history::ChangeHistory;
use model::{BM25, COCHANGE, HISTORY, PATH, RECENCY, SEMANTIC, Signals, Weights};
use touches::TouchHistory;

#[derive(Debug, PartialEq)]
pub struct RankedPath {
    pub path: Vec<u8>,
    pub score: f64,
    pub span: Option<SourceSpan>,
}

pub(crate) struct BenchmarkRanker<'a> {
    repo: &'a Repository,
    history: &'a Connection,
    index: Connection,
    touches: TouchHistory<'a>,
    changes: ChangeHistory<'a>,
    semantic_cache: Option<SemanticCache>,
    active_semantic: ActiveFiles,
    encoder: &'a dyn SemanticEncoder,
}

pub(crate) struct CommitScores {
    pub scores: Scores,
    pub query_embedding: Option<Array2<f32>>,
}

impl<'a> BenchmarkRanker<'a> {
    pub fn new(
        repo: &'a Repository,
        history: &'a Connection,
        links: &'a FixLinks<'a>,
        semantic_cache: Option<SemanticCache>,
        encoder: &'a dyn SemanticEncoder,
    ) -> Result<Self> {
        let index = Connection::open_in_memory()?;
        index::create_schema(&index)?;
        history::create_index(&index)?;
        Ok(Self {
            repo,
            history,
            index,
            touches: TouchHistory::new(links.commits, &links.by_hash),
            changes: ChangeHistory::new(links),
            semantic_cache,
            active_semantic: ActiveFiles::new(),
            encoder,
        })
    }

    /// Whether this commit is reachable from the revision last ranked.
    pub fn touches_contains(&self, index: usize) -> bool {
        self.touches.contains(index)
    }

    /// Recompute only the semantic signal using an adapted query against the active fix~1 chunks.
    pub fn with_adapted_semantic(&self, scores: &Scores, adapted_query: &Array2<f32>) -> Scores {
        let mut adapted = scores.clone();
        for signals in adapted.values_mut() {
            signals.rank[SEMANTIC] = 0;
            signals.strength[SEMANTIC] = 0.0;
        }
        if adapted_query.nrows() > 0 {
            let files: Vec<_> = self
                .active_semantic
                .iter()
                .map(|(path, (_, chunks))| (path.clone(), chunks.clone()))
                .collect();
            fuse_semantic(&mut adapted, adapted_query, &files, |_, _| {});
        }
        adapted
    }

    /// The optional delta can come from scoring the previous fix. Refresh
    /// checks both endpoints before using it to index the requested parent.
    pub fn at_commit(
        &mut self,
        revision: &str,
        fix_time: i64,
        query: &str,
        delta: Option<TreeDelta<'_>>,
    ) -> Result<CommitScores> {
        let tx = self.index.transaction()?;
        let refresh = index::refresh(&tx, self.repo, revision, delta, None)?;
        if let index::Refresh::Applied { reset, changes } = refresh
            && let (Some(cache), Some(model)) = (&mut self.semantic_cache, self.encoder.model_key())
        {
            cache.apply_changes(
                self.repo,
                model,
                self.encoder,
                reset,
                changes.as_slice(),
                &mut self.active_semantic,
                |_, _| None,
            )?;
        }
        let changes = self.touches.select(self.history, revision)?;
        self.changes
            .select(&tx, fix_time, &changes, |i| self.touches.contains(i))?;
        let mut scores = lexical_scores(&tx, query, HistoryScope::Benchmark(&mut self.touches))?;
        tx.commit()?;
        let mut query_embedding = None;
        if self.semantic_cache.is_some() && !query.trim().is_empty() {
            let embedding = self.encoder.encode_query(query)?;
            if embedding.nrows() > 0 {
                let files: Vec<_> = self
                    .active_semantic
                    .iter()
                    .map(|(path, (_, chunks))| (path.clone(), chunks.clone()))
                    .collect();
                fuse_semantic(&mut scores, &embedding, &files, |_, _| {});
                query_embedding = Some(embedding);
            }
        }
        Ok(CommitScores {
            scores,
            query_embedding,
        })
    }
}

/// One query's text and Git signals, with the exact source snapshot they scored.
pub(crate) struct Lookup<'a> {
    repo: &'a Repository,
    query: &'a str,
    changes: WorktreeChanges,
    scores: Scores,
    /// Files read from Git: neither changed in the working tree nor omitted from it.
    pub committed: Vec<Entry>,
}

impl<'a> Lookup<'a> {
    /// Hold the same snapshot through refresh and scoring, including when a
    /// different worktree shares this database. Only the committed refresh persists.
    pub fn new(
        repo: &'a Repository,
        db: &mut Connection,
        head: &str,
        query: &'a str,
    ) -> Result<Self> {
        let changes = repo.worktree_changes(head)?;
        let (scores, committed) = refreshed(repo, db, head, &changes, |files| {
            let mut overlay = files.savepoint()?;
            index::overlay(&overlay, &changes)?;
            let scores = lexical_scores(&overlay, query, HistoryScope::Live(head))?;
            // Overlay rows have a NULL blob; deleted and sparse omitted paths have no row.
            let committed = committed_files(&overlay)?;
            overlay.rollback()?;
            overlay.commit()?; // RELEASE the rolled-back savepoint.
            Ok((scores, committed))
        })?;
        Ok(Self {
            repo,
            query,
            changes,
            scores,
            committed,
        })
    }

    pub fn edits(&self, head: &str) -> Edits<'_> {
        Edits::new(&self.changes, head)
    }

    /// Without words to match, a lookup has no semantic signal.
    pub fn is_blank(&self) -> bool {
        self.query.trim().is_empty()
    }

    /// The query's embedding, or None when it gives no semantic signal.
    pub fn embed(&self, encoder: &dyn SemanticEncoder) -> Result<Option<Array2<f32>>> {
        if self.is_blank() || encoder.model_key().is_none() {
            return Ok(None);
        }
        Ok(Some(encoder.encode_query(self.query)?).filter(|embedding| embedding.nrows() > 0))
    }

    /// Rank by the text and Git signals alone, untrained.
    pub fn five_signals(&self, include_spans: bool) -> Result<Vec<RankedPath>> {
        let mut results = top_paths(&self.scores, None);
        if include_spans {
            lexical_spans(
                self.repo,
                &self.changes,
                &self.committed,
                self.query,
                &mut results,
            )?;
        }
        Ok(results)
    }

    /// Rank by every signal and the trained model, encoding files without stored vectors.
    pub fn full(
        mut self,
        head: &str,
        data: &Path,
        encoder: &dyn SemanticEncoder,
        embedding: Option<Array2<f32>>,
        include_spans: bool,
    ) -> Result<Vec<RankedPath>> {
        let weights = model::load(&model::path(self.repo, data)?, encoder.model_key())?;
        let adapter = adapter::load(&adapter::path(self.repo, data)?, encoder.model_key())?;
        let mut winners = BTreeMap::new();
        if let (Some(model), Some(embedding)) = (encoder.model_key(), embedding) {
            let query_embedding = match &adapter {
                Some(adapter) => adapter.transform(&embedding)?,
                None => Cow::Borrowed(&embedding),
            };
            let edits = Edits::new(&self.changes, head);
            let mut cache = SemanticCache::open_at(self.repo, data)?;
            let mut active = ActiveFiles::new();
            let files = self.committed.iter().chain(edits.entries());
            let missing = cache.get_many(model, files, &mut active)?;
            cache.encode_missing(
                self.repo,
                model,
                encoder,
                &missing,
                &edits,
                &mut active,
                |_, _| Ok(()),
            )?;
            let files: Vec<_> = active
                .into_iter()
                .map(|(path, (_, chunks))| (path, chunks))
                .collect();
            fuse_semantic(&mut self.scores, &query_embedding, &files, |path, index| {
                if include_spans {
                    winners.insert(path.to_vec(), index);
                }
            });
        }
        let mut results = top_paths(&self.scores, weights.as_ref());
        // Reconstruct metadata only for displayed winners.
        set_spans(
            self.repo,
            &self.changes,
            &self.committed,
            &mut results,
            |path| winners.contains_key(path),
            |path, bytes| winning_span(path, bytes, winners[path]).map(Some),
        )?;
        Ok(results)
    }
}

/// Without the semantic signal, a result's span is its chunk holding the most distinct query terms.
fn lexical_spans(
    repo: &Repository,
    changes: &WorktreeChanges,
    committed: &[Entry],
    query: &str,
    results: &mut [RankedPath],
) -> Result<()> {
    let query = query.to_lowercase();
    let terms: BTreeSet<_> = words(&query).collect();
    if terms.is_empty() {
        return Ok(());
    }
    set_spans(
        repo,
        changes,
        committed,
        results,
        |_| true,
        |path, bytes| {
            best_span(path, bytes, |source| {
                let source = source.to_lowercase();
                words(&source)
                    .filter(|word| terms.contains(word))
                    .collect::<BTreeSet<_>>()
                    .len()
            })
        },
    )
}

/// Set the span of each `wanted` result from the very source snapshot the lookup
/// scored: its working-tree change, else its committed blob.
fn set_spans(
    repo: &Repository,
    changes: &WorktreeChanges,
    committed: &[Entry],
    results: &mut [RankedPath],
    wanted: impl Fn(&[u8]) -> bool,
    mut span: impl FnMut(&[u8], &[u8]) -> Result<Option<SourceSpan>>,
) -> Result<()> {
    let mut blob_hits = BTreeMap::new();
    for (i, hit) in results.iter_mut().enumerate() {
        if wanted(&hit.path) {
            if let Some(Some(bytes)) = changes.get(&hit.path) {
                hit.span = span(&hit.path, bytes)?;
            } else {
                blob_hits.insert(hit.path.clone(), i);
            }
        }
    }
    if !blob_hits.is_empty() {
        repo.read_blobs(
            committed.iter().filter(|e| blob_hits.contains_key(&e.path)),
            |entry, bytes| {
                let bytes = bytes.with_context(|| format!("missing scored blob {}", entry.oid))?;
                results[blob_hits[&entry.path]].span = span(&entry.path, bytes)?;
                Ok(())
            },
        )?;
    }
    Ok(())
}

fn top_paths(scores: &Scores, weights: Option<&Weights>) -> Vec<RankedPath> {
    ranked(scores, weights)
        .into_iter()
        .take(10)
        .map(|(path, score)| RankedPath {
            path: path.to_vec(),
            score,
            span: None,
        })
        .collect()
}

/// Refresh HEAD's history-match and file index as a lookup does, in one
/// transaction, and list the committed files a semantic lookup reads.
pub(crate) fn index_head(repo: &Repository, db: &mut Connection, head: &str) -> Result<Vec<Entry>> {
    let changes = repo.worktree_changes(head)?;
    refreshed(repo, db, head, &changes, |files| committed_files(files))
}

/// Refresh HEAD's history-match and file index in one transaction and read the
/// refreshed files with `read`. A refresh that a missing Git blob left
/// incomplete is rolled back after the read.
fn refreshed<T>(
    repo: &Repository,
    db: &mut Connection,
    head: &str,
    changes: &WorktreeChanges,
    read: impl FnOnce(&mut Savepoint) -> Result<T>,
) -> Result<T> {
    let mut tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
    history::refresh_live(&tx, head)?;
    index::create_schema(&tx)?;
    let mut files = tx.savepoint()?;
    let incomplete = matches!(
        index::refresh(&files, repo, head, None, Some(changes))?,
        index::Refresh::Incomplete
    );
    let value = read(&mut files)?;
    if incomplete {
        files.rollback()?;
    }
    files.commit()?;
    tx.commit()?;
    Ok(value)
}

fn committed_files(db: &Connection) -> Result<Vec<Entry>> {
    Ok(db
        .prepare("SELECT path, blob FROM files WHERE blob IS NOT NULL")?
        .query_map([], |r| {
            Ok(Entry {
                path: r.get(0)?,
                oid: r.get(1)?,
                is_blob: true,
            })
        })?
        .collect::<rusqlite::Result<_>>()?)
}

pub(crate) type Scores = BTreeMap<Vec<u8>, Signals>;
type PathTouch = (Vec<u8>, i64, i64); // Path, latest timestamp, and commits shared with the seed.

fn fuse_semantic(
    scores: &mut Scores,
    query: &Array2<f32>,
    files: &[(Vec<u8>, Arc<FileChunks>)],
    mut record: impl FnMut(&[u8], usize),
) {
    let matches = maxsim::score_with(&query.view(), files, |path, score, index| {
        (path.to_vec(), (score, index))
    });
    for (path, (_, index)) in &matches {
        record(path, *index);
    }
    let finite = || {
        matches
            .iter()
            .map(|(_, (v, _))| *v)
            .filter(|v| v.is_finite())
    };
    let low = finite().fold(f64::INFINITY, f64::min);
    let high = finite().fold(f64::NEG_INFINITY, f64::max);
    let strength = |&(v, _): &(f64, usize)| {
        if v == f64::INFINITY {
            1.0
        } else if !v.is_finite() {
            0.0
        } else if high > low {
            (v - low) / (high - low)
        } else {
            1.0
        }
    };
    fuse(
        scores,
        SEMANTIC,
        matches,
        |a, b| b.0.total_cmp(&a.0),
        strength,
    );
}

fn share(value: f64, top: f64) -> f64 {
    if top > 0.0 { value / top } else { 1.0 }
}

fn fuse_bm25(scores: &mut Scores, matches: Vec<(Vec<u8>, f64)>) {
    // SQLite's best BM25 match has the lowest value.
    let strength = |bm25: &f64| (-bm25).max(0.0);
    let top = matches.iter().map(|(_, v)| strength(v)).fold(0.0, f64::max);
    fuse(scores, BM25, matches, f64::total_cmp, |v| {
        share(strength(v), top)
    });
}

fn fuse_history(scores: &mut Scores, matches: Vec<(Vec<u8>, f64)>) {
    let top = matches.iter().map(|(_, v)| v.max(0.0)).fold(0.0, f64::max);
    fuse(
        scores,
        HISTORY,
        matches,
        |a, b| b.total_cmp(a),
        |v| share(v.max(0.0), top),
    );
}

/// Full paths, then basenames, then the number of shared terms.
fn fuse_path(scores: &mut Scores, matches: Vec<(Vec<u8>, (u8, usize))>) {
    fuse(
        scores,
        PATH,
        matches,
        |a, b| b.cmp(a),
        |&(tier, shared)| match tier {
            3 => 1.0,
            2 => 2.0 / 3.0,
            _ => shared as f64 / (shared as f64 + 1.0) / 3.0,
        },
    );
}

fn fuse_recency(scores: &mut Scores, touches: Vec<(Vec<u8>, i64)>) {
    let times = || touches.iter().map(|(_, at)| i128::from(*at));
    let (first, last) = (times().min().unwrap_or(0), times().max().unwrap_or(0));
    fuse(
        scores,
        RECENCY,
        touches,
        |a, b| b.cmp(a),
        |&at| {
            if last > first {
                (i128::from(at) - first) as f64 / (last - first) as f64
            } else {
                1.0
            }
        },
    );
}

fn fuse_cochange(scores: &mut Scores, shared: Vec<(Vec<u8>, i64)>) {
    let top = shared.iter().map(|(_, n)| *n).max().unwrap_or(0) as f64;
    fuse(
        scores,
        COCHANGE,
        shared,
        |a, b| b.cmp(a),
        |&n| share(n as f64, top),
    );
}

/// Equal values occupy the same position in a signal's sorted list.
fn fuse<T>(
    scores: &mut Scores,
    slot: usize,
    mut signal: Vec<(Vec<u8>, T)>,
    order: impl Fn(&T, &T) -> Ordering,
    strength: impl Fn(&T) -> f64,
) {
    signal.sort_unstable_by(|(_, a), (_, b)| order(a, b));
    let mut rank = 1;
    for (i, (path, value)) in signal.iter().enumerate() {
        if i > 0 && !order(value, &signal[i - 1].1).is_eq() {
            rank = i + 1;
        }
        let signals = scores.get_mut(path).expect("signal path in corpus");
        signals.rank[slot] = rank;
        signals.strength[slot] = strength(value);
    }
}

fn words(text: &str) -> impl Iterator<Item = &str> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|term| !term.is_empty())
}

struct Query<'a> {
    text: &'a str,
    terms: BTreeSet<&'a str>,
}

impl Query<'_> {
    // Match a named path in prose, including paths with spaces. A basename
    // can follow a directory separator, while an exact repository path starts
    // at a token boundary.
    fn mentions(&self, name: &str, basename: bool) -> bool {
        self.text.match_indices(name).any(|(start, _)| {
            let prefix = &self.text[..start];
            let prefix = if basename {
                prefix
            } else {
                prefix.strip_suffix("./").unwrap_or(prefix)
            };
            let before = prefix.chars().next_back();
            let after = &self.text[start + name.len()..];
            let continues_name = |c: char| c.is_alphanumeric() || matches!(c, '_' | '-');
            let left_ok =
                before.is_none_or(|c| !continues_name(c) && c != '.' && (basename || c != '/'));
            let mut end = after.chars();
            let right_ok = end.next().is_none_or(|c| {
                !continues_name(c)
                    && c != '/'
                    && !(c == '.' && end.next().is_some_and(continues_name))
            });
            left_ok && right_ok
        })
    }

    /// The PATH signal's tier for a lowercased path: 3 for the full path,
    /// 2 for the basename, 1 for shared terms.
    fn path_match(&self, path: &str) -> Option<(u8, usize)> {
        if self.mentions(path, false) {
            return Some((3, 0));
        }
        if self.mentions(path.rsplit('/').next().unwrap(), true) {
            return Some((2, 0));
        }
        let shared = words(path)
            .filter(|word| self.terms.contains(word))
            .collect::<BTreeSet<_>>()
            .len();
        (shared > 0).then_some((1, shared))
    }

    /// How a lowercased path is named, for its untrained lift: 3 for the full
    /// path, 2 for a basename with its extension, 1 for a filename stem.
    fn name_match(&self, path: &str) -> Option<u8> {
        let (basename, stem) = file_name(path);
        let full_path = if path == stem {
            // A bare root name without an extension is a stem. `./` makes it a path.
            self.mentions(&format!("./{path}"), false)
        } else {
            self.mentions(path, false)
        };
        if full_path {
            Some(3)
        } else if stem != basename && self.mentions(basename, true) {
            Some(2)
        } else if self.mentions(stem, true) {
            Some(1)
        } else {
            None
        }
    }
}

/// A path's basename and stem, the basename without its last extension.
/// A basename with no extension is its own stem.
fn file_name(path: &str) -> (&str, &str) {
    let basename = path.rsplit('/').next().unwrap();
    let stem = match basename.rsplit_once('.') {
        Some((stem, _)) if !stem.is_empty() => stem,
        _ => basename,
    };
    (basename, stem)
}

enum HistoryScope<'a, 'graph> {
    Live(&'a str),
    Benchmark(&'a mut TouchHistory<'graph>),
}

fn lexical_scores(index_db: &Connection, text: &str, scope: HistoryScope) -> Result<Scores> {
    let text = text.to_lowercase();
    let query = Query {
        text: &text,
        terms: words(&text).collect(),
    };
    let mut scores: Scores = index_db
        .prepare("SELECT path FROM files")?
        .query_map([], |row| Ok((row.get(0)?, Signals::default())))?
        .collect::<rusqlite::Result<_>>()?;

    if !query.terms.is_empty() {
        let expression = query
            .terms
            .iter()
            .map(|term| format!("\"{term}\""))
            .collect::<Vec<_>>()
            .join(" OR ");
        let matches = index_db
            .prepare(
                "SELECT f.path, bm25(file_fts) FROM file_fts JOIN files f ON f.id = file_fts.rowid
             WHERE file_fts MATCH ?",
            )?
            .query_map([&expression], |row| {
                Ok((row.get(0)?, row.get::<_, f64>(1)?))
            })?
            .collect::<rusqlite::Result<_>>()?;
        fuse_bm25(&mut scores, matches);
        let historical = match &scope {
            HistoryScope::Live(_) => history::live_scores(index_db, &expression)?,
            HistoryScope::Benchmark(touches) => {
                history::benchmark_scores(index_db, touches, &expression)?
            }
        }
        .into_iter()
        .filter(|(path, _)| scores.contains_key(path))
        .collect();
        fuse_history(&mut scores, historical);
    }
    let lowered: Vec<_> = scores
        .keys()
        .map(|path| String::from_utf8_lossy(path).to_lowercase())
        .collect();
    let (mut basenames, mut stems) = (HashMap::new(), HashMap::new());
    for path in &lowered {
        let (basename, stem) = file_name(path);
        *basenames.entry(basename).or_insert(0_usize) += 1;
        *stems.entry(stem).or_insert(0_usize) += 1;
    }
    // A named file's lift in rank-one votes, split among the files sharing its name.
    let mut path_matches = Vec::new();
    for ((path, signals), lower) in scores.iter_mut().zip(&lowered) {
        if let Some(tier) = query.name_match(lower) {
            let (basename, stem) = file_name(lower);
            let votes = match tier {
                3 => 6.0,
                2 => 6.0 / basenames[basename] as f64,
                _ => 1.0 / stems[stem] as f64,
            };
            signals.lift = votes / 61.0;
        }
        if let Some(value) = query.path_match(lower) {
            path_matches.push((path.clone(), value));
        }
    }
    fuse_path(&mut scores, path_matches);

    let seed = scores
        .iter()
        .map(|(path, signals)| (path, signals.vote(BM25) + signals.vote(PATH)))
        .filter(|(_, score)| *score > 0.0)
        .max_by(|(pa, a), (pb, b)| a.total_cmp(b).then_with(|| pb.cmp(pa)))
        .map(|(path, _)| path);
    let mut recency = Vec::new();
    let mut cochange = Vec::new();
    let seed_path = seed.map(Vec::as_slice);
    let touches = match scope {
        HistoryScope::Live(head) => live_touches(index_db, head, seed_path)?,
        HistoryScope::Benchmark(touches) => touches.signals(seed_path),
    };
    for (path, latest, shared) in touches {
        if scores.contains_key(&path) {
            if shared > 0 && seed != Some(&path) {
                cochange.push((path.clone(), shared));
            }
            recency.push((path, latest));
        }
    }
    fuse_recency(&mut scores, recency);
    fuse_cochange(&mut scores, cochange);

    Ok(scores)
}

/// Descending score with ties by path: the trained model's when given, else equal weights.
pub(crate) fn ranked<'a>(scores: &'a Scores, weights: Option<&Weights>) -> Vec<(&'a [u8], f64)> {
    let mut ranked: Vec<_> = scores
        .iter()
        .map(|(path, signals)| {
            let score = weights.map_or_else(|| signals.untrained(), |w| signals.score(w));
            (path.as_slice(), score)
        })
        .collect();
    ranked.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(b.0)));
    ranked
}

fn live_touches(
    history: &Connection,
    revision: &str,
    seed: Option<&[u8]>,
) -> Result<Vec<PathTouch>> {
    let mut touches = crate::store::ancestry_query(
        history,
        "SELECT t.path, max(c.committed_at), count(seed.path)
         FROM ancestry a JOIN commits c ON c.hash = a.hash
         JOIN commit_paths t ON t.commit_hash = a.hash
         LEFT JOIN commit_paths seed ON seed.commit_hash = a.hash AND seed.path = ?2
         GROUP BY t.path",
    )?;
    Ok(touches
        .query_map(params![revision, seed], |row| {
            Ok((row.get(0)?, row.get(1)?, row.get(2)?))
        })?
        .collect::<rusqlite::Result<_>>()?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stems_lift_without_changing_path_tiers() {
        let text = "cache::refresh, the makefile";
        let query = Query {
            text,
            terms: words(text).collect(),
        };
        assert_eq!(query.path_match("src/cache.rs"), Some((1, 1)));
        assert_eq!(query.path_match("makefile"), Some((3, 0)));
        assert_eq!(query.name_match("src/cache.rs"), Some(1));
        assert_eq!(query.name_match("makefile"), Some(1));
    }
}
