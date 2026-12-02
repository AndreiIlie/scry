use std::{
    collections::{BTreeMap, HashSet},
    io::Write,
    ops::ControlFlow,
    path::Path,
    sync::LazyLock,
};

use anyhow::Result;
use ndarray::Array2;
use regex::Regex;
use rusqlite::Connection;

use crate::{
    git::{Change, Commit, Repository, TreeDelta},
    history::{self, FixLinks},
    rank::{
        self, BenchmarkRanker, Scores,
        model::{self, MIN_TRAINING_CASES, TrainingCase, Weights},
    },
    semantic::{SemanticEncoder, adapter, cache::SemanticCache},
    store,
};

const MAX_GIT_FILES: usize = 30;

fn substantive(prose: &str) -> bool {
    static REFERENCES: LazyLock<Regex> = LazyLock::new(|| {
        let id = r"(?:(?:[\w.-]+/[\w.-]+)?#\d+\b|\b[A-Z][A-Z0-9_]*-\d+\b)";
        let prefix = history::CLOSING_PREFIX;
        Regex::new(&format!(
            r"(?:{prefix})?{id}(?:\s*(?:,\s*(?i:and\b)?|(?i:\band\b)|&)\s*{id})*"
        ))
        .unwrap()
    });
    REFERENCES
        .replace_all(prose, " ")
        .split(|c: char| !c.is_alphanumeric())
        .filter(|word| !word.is_empty())
        .any(|word| {
            !matches!(
                word.to_ascii_lowercase().as_str(),
                "bug"
                    | "bugs"
                    | "change"
                    | "changes"
                    | "chore"
                    | "cleanup"
                    | "fix"
                    | "fixed"
                    | "fixes"
                    | "fmt"
                    | "format"
                    | "formatting"
                    | "reformat"
                    | "update"
                    | "updated"
                    | "updates"
                    | "wip"
            )
        })
}

#[derive(Default)]
pub(crate) struct Skips(BTreeMap<&'static str, usize>);

impl Skips {
    pub fn add(&mut self, reason: &'static str, count: usize) {
        if count > 0 {
            *self.0.entry(reason).or_default() += count;
        }
    }

    pub fn write(&self, mut out: impl Write) -> Result<()> {
        writeln!(out, "Skipped cases: {}", self.0.values().sum::<usize>())?;
        for (reason, count) in &self.0 {
            writeln!(out, "  {reason}: {count}")?;
        }
        Ok(())
    }
}

/// Parent paths of changed blobs, and the number of added blobs.
pub(crate) fn relevant(changes: &[Change]) -> (HashSet<&[u8]>, usize) {
    let mut relevant = HashSet::new();
    let mut added = 0;
    for change in changes {
        if let Some(old) = change.old.as_ref().filter(|e| e.is_blob) {
            relevant.insert(old.path.as_slice());
        } else if change.new.as_ref().is_some_and(|e| e.is_blob) {
            added += 1;
        }
    }
    (relevant, added)
}

#[derive(Default)]
struct Metrics {
    recall5: f64,
    recall10: f64,
    reciprocal_rank: f64,
}

impl Metrics {
    fn add(&mut self, ranked: &[(&[u8], f64)], relevant: &HashSet<&[u8]>) {
        let mut hits = ranked
            .iter()
            .enumerate()
            .filter_map(|(i, (path, _))| relevant.contains(path).then_some(i + 1))
            .peekable();
        if let Some(&first) = hits.peek() {
            self.reciprocal_rank += 1.0 / first as f64;
        }
        let mut top5 = 0;
        let mut top10 = 0;
        for position in hits.take_while(|&position| position <= 10) {
            top5 += usize::from(position <= 5);
            top10 += 1;
        }
        self.recall5 += top5 as f64 / relevant.len() as f64;
        self.recall10 += top10 as f64 / relevant.len() as f64;
    }

    fn write(&self, mut out: impl Write, prefix: &str, n: usize) -> Result<()> {
        for (name, sum) in [
            ("Recall@5", self.recall5),
            ("Recall@10", self.recall10),
            ("MRR", self.reciprocal_rank),
        ] {
            if n == 0 {
                writeln!(out, "{prefix}{name}: unavailable")?;
            } else {
                writeln!(out, "{prefix}{name}: {:.6}", sum / n as f64)?;
            }
        }
        Ok(())
    }
}

#[derive(Default)]
struct AdapterReport {
    cases: usize,
    baseline: Metrics,
    adapted: Metrics,
}

#[derive(Default)]
pub(crate) struct Report {
    imported: usize,
    git: usize,
    added: usize,
    baseline: Metrics,
    // Warmup cases count the baseline ranking, so both sets cover the same cases.
    trained: Metrics,
    trained_cases: usize,
    adapter: Option<AdapterReport>,
    skips: Skips,
}

impl Report {
    fn score(
        &mut self,
        scores: &Scores,
        relevant: &HashSet<&[u8]>,
        imported: bool,
        weights: Option<&Weights>,
    ) {
        let baseline = rank::ranked(scores, None);
        self.baseline.add(&baseline, relevant);
        if let Some(weights) = weights {
            self.trained_cases += 1;
            self.trained
                .add(&rank::ranked(scores, Some(weights)), relevant);
        } else {
            self.trained.add(&baseline, relevant);
        }
        if imported {
            self.imported += 1;
        } else {
            self.git += 1;
        }
    }

    fn score_adapter(
        &mut self,
        baseline_scores: &Scores,
        adapted_scores: Option<&Scores>,
        relevant: &HashSet<&[u8]>,
    ) {
        let adapter = self.adapter.get_or_insert_default();
        adapter.cases += 1;
        let baseline = rank::ranked(baseline_scores, None);
        adapter.baseline.add(&baseline, relevant);
        if let Some(adapted_scores) = adapted_scores {
            adapter
                .adapted
                .add(&rank::ranked(adapted_scores, None), relevant);
        } else {
            adapter.adapted.add(&baseline, relevant);
        }
    }

    pub(crate) fn write(&self, mut out: impl Write) -> Result<()> {
        let n = self.imported + self.git;
        writeln!(out, "Scored cases: {n}")?;
        writeln!(out, "Imported cases: {}", self.imported)?;
        writeln!(out, "Git-message cases: {}", self.git)?;
        self.baseline.write(&mut out, "", n)?;
        writeln!(out, "Trained cases: {}", self.trained_cases)?;
        self.trained.write(&mut out, "Trained ", n)?;
        if let Some(adapter) = &self.adapter {
            writeln!(out, "Adapter cases: {}", adapter.cases)?;
            adapter
                .baseline
                .write(&mut out, "Adapter baseline ", adapter.cases)?;
            adapter.adapted.write(&mut out, "Adapter ", adapter.cases)?;
        }
        writeln!(out, "Added paths: {}", self.added)?;
        self.skips.write(out)
    }
}

/// One historical query ranked at its fix's first parent.
pub(crate) struct Case<'a> {
    pub commit: usize,
    pub record: Option<usize>,
    /// The first query visited for this commit.
    pub first: bool,
    pub scores: Scores,
    pub query_embedding: Option<Array2<f32>>,
    pub changes: &'a [Change],
}

/// Reachable commits in committer-time order, with ties by hash.
pub(crate) fn chronological(history: &Connection, head: &str) -> Result<Vec<Commit>> {
    let mut commits = store::reachable(history, head)?;
    commits.sort_unstable_by(|a, b| {
        a.committed_at
            .cmp(&b.committed_at)
            .then_with(|| a.hash.cmp(&b.hash))
    });
    Ok(commits)
}

pub(crate) struct EligibleFix<'a, 'b> {
    pub index: usize,
    pub commit: &'a Commit,
    pub parent: &'a str,
    pub queries: Vec<(Option<usize>, &'b str)>,
    pub delta: Vec<Change>,
}

struct EligibleCommit<'a, 'b> {
    parent: &'a str,
    queries: Vec<(Option<usize>, &'b str)>,
    changes: Option<Vec<Change>>,
}

/// Check whether `commit` supplies imported or fallback Git-message queries, recording any skip.
fn eligible_commit<'a, 'b>(
    repo: &Repository,
    touched_paths: &mut rusqlite::Statement<'_>,
    imports: &'b history::ImportedCases,
    commit: &'a Commit,
    newest_first: bool,
    skips: &mut Skips,
) -> Result<Option<EligibleCommit<'a, 'b>>>
where
    'a: 'b,
{
    let imported = imports.by_fix.get(&commit.hash);
    let Some(parent) = commit.parents.first() else {
        skips.add("no first parent", imported.map_or(1, Vec::len));
        return Ok(None);
    };
    let mut changes = None;
    let mut queries: Vec<(Option<usize>, &'b str)> = if let Some(texts) = imported {
        let records = imports.records[&commit.hash].iter().map(|&r| Some(r));
        records.zip(texts.iter().map(String::as_str)).collect()
    } else {
        if commit.parents.len() > 1 {
            skips.add("merge commit", 1);
            return Ok(None);
        }
        if !substantive(&repo.message_without_trailers(commit)?) {
            skips.add("trivial commit message", 1);
            return Ok(None);
        }
        let touched: i64 = touched_paths.query_row([&commit.hash], |row| row.get(0))?;
        let Some(delta) =
            repo.limited_changes(parent, &commit.hash, touched.try_into()?, MAX_GIT_FILES)?
        else {
            skips.add("more than 30 changed files", 1);
            return Ok(None);
        };
        changes = Some(delta);
        vec![(None, commit.message.as_str())]
    };
    if newest_first {
        queries.reverse();
    }
    Ok(Some(EligibleCommit {
        parent: parent.as_str(),
        queries,
        changes,
    }))
}

/// Walk eligible historical fixes in chronological (or reverse) order with shared import-skip
/// accounting, touched-path filtering, and first-parent diff resolution.
pub(crate) fn visit_eligible_commits<'a>(
    repo: &Repository,
    history: &Connection,
    commits: &'a [Commit],
    links: &FixLinks<'a>,
    snapshot_cutoff: Option<i64>,
    newest_first: bool,
    mut visit: impl for<'b> FnMut(EligibleFix<'a, 'b>, &mut Skips) -> Result<ControlFlow<()>>,
) -> Result<Skips> {
    let imports = match snapshot_cutoff {
        Some(before) => links.resolve_before(before)?,
        None => links.resolve()?,
    };
    let mut skips = Skips::default();
    skips.add("missing fix link", imports.missing_link);
    skips.add("ambiguous fix link", imports.ambiguous_link);
    skips.add("missing pre-fix text", imports.missing_pre_fix_text);

    let mut touched_paths =
        history.prepare("SELECT count(*) FROM commit_paths WHERE commit_hash = ?")?;
    for step in 0..commits.len() {
        let index = if newest_first {
            commits.len() - 1 - step
        } else {
            step
        };
        let commit = &commits[index];
        let Some(EligibleCommit {
            parent,
            queries,
            changes,
        }) = eligible_commit(
            repo,
            &mut touched_paths,
            &imports,
            commit,
            newest_first,
            &mut skips,
        )?
        else {
            continue;
        };
        let delta = match changes {
            Some(delta) => delta,
            None => repo.changes(Some(parent), &commit.hash)?,
        };
        let fix = EligibleFix {
            index,
            commit,
            parent,
            queries,
            delta,
        };
        if visit(fix, &mut skips)?.is_break() {
            break;
        }
    }
    Ok(skips)
}

/// Rank each eligible fix's queries at its first parent, oldest first unless
/// newest_first, which also reverses the imported queries within a fix.
/// The visitor can stop the walk before any older commit is read.
pub(crate) fn visit_cases(
    repo: &Repository,
    history: &Connection,
    head: &str,
    semantic_cache: Option<SemanticCache>,
    encoder: &dyn SemanticEncoder,
    newest_first: bool,
    mut visit: impl FnMut(&BenchmarkRanker, &FixLinks, Case, &mut Skips) -> Result<ControlFlow<()>>,
) -> Result<Skips> {
    let commits = chronological(history, head)?;
    let links = FixLinks::new(history, &commits)?;
    let mut ranker = BenchmarkRanker::new(repo, history, &links, semantic_cache, encoder)?;
    let mut previous: Option<(&str, &str, Vec<Change>)> = None;
    visit_eligible_commits(
        repo,
        history,
        &commits,
        &links,
        None,
        newest_first,
        |fix, skips| {
            for (n, (record, query)) in fix.queries.into_iter().enumerate() {
                let prior_delta =
                    previous
                        .as_ref()
                        .map(|(base, tip, changes)| TreeDelta { base, tip, changes });
                let outcome =
                    ranker.at_commit(fix.parent, fix.commit.committed_at, query, prior_delta)?;
                let case = Case {
                    commit: fix.index,
                    record,
                    first: n == 0,
                    scores: outcome.scores,
                    query_embedding: outcome.query_embedding,
                    changes: &fix.delta,
                };
                if visit(&ranker, &links, case, skips)?.is_break() {
                    return Ok(ControlFlow::Break(()));
                }
            }
            previous = Some((fix.parent, fix.commit.hash.as_str(), fix.delta));
            Ok(ControlFlow::Continue(()))
        },
    )
}

struct PastCase {
    commit: usize,
    record: Option<usize>,
    case: TrainingCase,
}

// Interleaved branches each keep a model whose cases the next fix on that branch can see.
const CACHED_MODELS: usize = 32;

struct Fitted {
    cases: Vec<usize>,
    weights: Weights,
}

/// Train each evaluated fix's model only on cases its first parent could know.
#[derive(Default)]
struct WalkForward {
    pool: Vec<PastCase>,
    // The current fix's cases join the pool once all its queries are scored.
    pending: Vec<PastCase>,
    // Least recently used first. The current fix's model, if any, is last.
    fitted: Vec<Fitted>,
    active: bool,
}

impl WalkForward {
    /// Call with the ranker at this fix's first parent, before scoring its queries.
    fn prepare(&mut self, ranker: &BenchmarkRanker, links: &FixLinks, fix: usize) {
        self.pool.append(&mut self.pending);
        let before = links.commits[fix].committed_at;
        let known = |c: usize| ranker.touches_contains(c);
        let eligible = (0..self.pool.len())
            .filter(|&i| {
                let past = &self.pool[i];
                known(past.commit)
                    && links.commits[past.commit].committed_at < before
                    && past
                        .record
                        .is_none_or(|r| links.links_to(r, past.commit, before, known))
            })
            .collect();
        self.select(eligible);
    }

    /// Choose the model for these ascending pool indices. True when it fitted a new one.
    fn select(&mut self, eligible: Vec<usize>) -> bool {
        self.active = eligible.len() >= MIN_TRAINING_CASES;
        if !self.active {
            return false;
        }
        // Reuse or warm-start only from the largest model whose cases are all still eligible.
        let best = (0..self.fitted.len())
            .filter(|&i| is_subset(&self.fitted[i].cases, &eligible))
            .max_by_key(|&i| (self.fitted[i].cases.len(), i));
        let mut start = None;
        if let Some(i) = best {
            let model = self.fitted.remove(i);
            let added = eligible.len() - model.cases.len();
            let reuse = added < (model.cases.len() / 20).max(1);
            start = Some(model.weights);
            self.fitted.push(model);
            if reuse {
                return false;
            }
        }
        let cases: Vec<_> = eligible.iter().map(|&i| &self.pool[i].case).collect();
        let weights = model::fit(&cases, start.as_ref());
        self.fitted.push(Fitted {
            cases: eligible,
            weights,
        });
        if self.fitted.len() > CACHED_MODELS {
            self.fitted.remove(0);
        }
        true
    }

    fn weights(&self) -> Option<&Weights> {
        self.fitted
            .last()
            .filter(|_| self.active)
            .map(|model| &model.weights)
    }
}

// Both lists are ascending.
fn is_subset(small: &[usize], large: &[usize]) -> bool {
    let mut large = large.iter();
    small.iter().all(|x| large.any(|y| y == x))
}

pub(crate) fn evaluate(
    repo: &Repository,
    db: &mut Connection,
    head: &str,
    semantic_cache: Option<SemanticCache>,
    encoder: &dyn SemanticEncoder,
    adapter_path: Option<&Path>,
) -> Result<Report> {
    let bench_adapter = adapter_path
        .map(|path| adapter::load_for_benchmark(path, encoder.model_key()))
        .transpose()?;
    let history = db.transaction()?;
    let mut report = Report {
        adapter: bench_adapter.as_ref().map(|_| AdapterReport::default()),
        ..Report::default()
    };
    let mut walk = WalkForward::default();
    let skips = visit_cases(
        repo,
        &history,
        head,
        semantic_cache,
        encoder,
        false,
        |ranker, links, case, skips| {
            if case.first {
                walk.prepare(ranker, links, case.commit);
            }
            let (relevant, added) = relevant(case.changes);
            report.added += added;
            if relevant.is_empty() {
                skips.add("no eligible parent paths", 1);
                return Ok(ControlFlow::Continue(()));
            }
            report.score(
                &case.scores,
                &relevant,
                case.record.is_some(),
                walk.weights(),
            );
            if let Some(bench_adapter) = &bench_adapter
                && let Some(&cutoff_idx) = links.by_hash.get(bench_adapter.cutoff.commit.as_str())
                && ranker.touches_contains(cutoff_idx)
                && links.commits[case.commit].committed_at > bench_adapter.cutoff.committed_at
            {
                let adapted = if let (Some(adapter), Some(query_embedding)) =
                    (&bench_adapter.adapter, &case.query_embedding)
                {
                    if adapter.is_identity() {
                        adapter.validate_query_dim(query_embedding)?;
                        None
                    } else {
                        let transformed = adapter.transform(query_embedding)?;
                        Some(ranker.with_adapted_semantic(&case.scores, &transformed))
                    }
                } else {
                    None
                };
                report.score_adapter(&case.scores, adapted.as_ref(), &relevant);
            }
            if let Some(training) = TrainingCase::new(&case.scores, &relevant) {
                walk.pending.push(PastCase {
                    commit: case.commit,
                    record: case.record,
                    case: training,
                });
            }
            Ok(ControlFlow::Continue(()))
        },
    )?;
    report.skips = skips;
    Ok(report)
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, HashSet};

    use super::*;
    use crate::rank::model::{BM25, RECENCY, Signals};

    fn past(commit: usize) -> PastCase {
        let mut relevant = Signals::default();
        relevant.rank[BM25] = 1;
        relevant.strength[BM25] = 1.0;
        relevant.rank[RECENCY] = 2;
        let mut decoy = Signals::default();
        decoy.rank[BM25] = 2;
        decoy.strength[BM25] = 0.1 * (commit % 5) as f64;
        decoy.rank[RECENCY] = 1;
        decoy.strength[RECENCY] = 1.0;
        let candidates =
            BTreeMap::from([(b"decoy".to_vec(), decoy), (b"relevant".to_vec(), relevant)]);
        let relevant = HashSet::from([b"relevant".as_slice()]);
        PastCase {
            commit,
            record: None,
            case: TrainingCase::new(&candidates, &relevant).unwrap(),
        }
    }

    #[test]
    fn interleaved_branches_reuse_their_own_models_without_the_others_cases() {
        // Sixty merged cases, then two branches whose fixes alternate in time.
        let mut walk = WalkForward {
            pool: (0..84).map(past).collect(),
            ..WalkForward::default()
        };
        let main: Vec<usize> = (0..60).collect();
        let mut fits = usize::from(walk.select(main.clone()));
        for k in 0..12 {
            for branch in [60, 61] {
                let mut eligible = main.clone();
                eligible.extend((0..k).map(|j| branch + 2 * j));
                fits += usize::from(walk.select(eligible.clone()));
                assert!(walk.weights().is_some());
                let model = walk.fitted.last().unwrap();
                assert!(is_subset(&model.cases, &eligible), "{k} {branch}");
            }
        }
        // The merged cases' fit, then one refit for every three of a branch's own cases.
        assert_eq!(fits, 7);
    }
}
