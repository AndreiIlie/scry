use std::{
    collections::{BTreeMap, HashSet},
    io::Write,
    ops::ControlFlow,
    sync::LazyLock,
};

use anyhow::Result;
use regex::Regex;
use rusqlite::Connection;

use crate::{
    git::{Change, Commit, Repository, TreeDelta},
    history::{self, FixLinks},
    rank::{
        self, BenchmarkRanker, Scores,
        model::{self, MIN_TRAINING_CASES, TrainingCase, Weights},
    },
    semantic::{SemanticEncoder, cache::SemanticCache},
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
pub(crate) struct Report {
    imported: usize,
    git: usize,
    added: usize,
    baseline: Metrics,
    // Warmup cases count the baseline ranking, so both sets cover the same cases.
    trained: Metrics,
    trained_cases: usize,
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

    pub(crate) fn write(&self, mut out: impl Write) -> Result<()> {
        let n = self.imported + self.git;
        writeln!(out, "Scored cases: {n}")?;
        writeln!(out, "Imported cases: {}", self.imported)?;
        writeln!(out, "Git-message cases: {}", self.git)?;
        self.baseline.write(&mut out, "", n)?;
        writeln!(out, "Trained cases: {}", self.trained_cases)?;
        self.trained.write(&mut out, "Trained ", n)?;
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
    pub changes: &'a [Change],
}

/// Reachable commits in committer-time order, with ties by hash.
fn chronological(history: &Connection, head: &str) -> Result<Vec<Commit>> {
    let mut commits = store::reachable(history, head)?;
    commits.sort_unstable_by(|a, b| {
        a.committed_at
            .cmp(&b.committed_at)
            .then_with(|| a.hash.cmp(&b.hash))
    });
    Ok(commits)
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
    let imports = links.resolve()?;
    let mut skips = Skips::default();
    skips.add("missing fix link", imports.missing_link);
    skips.add("ambiguous fix link", imports.ambiguous_link);
    skips.add("missing pre-fix text", imports.missing_pre_fix_text);

    let mut ranker = BenchmarkRanker::new(repo, history, &links, semantic_cache, encoder)?;
    let mut touched_paths =
        history.prepare("SELECT count(*) FROM commit_paths WHERE commit_hash = ?")?;
    let mut previous: Option<(&str, &str, Vec<Change>)> = None;
    for step in 0..commits.len() {
        let index = if newest_first {
            commits.len() - 1 - step
        } else {
            step
        };
        let commit = &commits[index];
        let imported = imports.by_fix.get(&commit.hash);
        let Some(parent) = commit.parents.first() else {
            skips.add("no first parent", imported.map_or(1, Vec::len));
            continue;
        };
        let mut changes = None;
        let mut queries: Vec<(Option<usize>, &str)> = if let Some(texts) = imported {
            let records = imports.records[&commit.hash].iter().map(|&r| Some(r));
            records.zip(texts.iter().map(String::as_str)).collect()
        } else {
            if commit.parents.len() > 1 {
                skips.add("merge commit", 1);
                continue;
            }
            if !substantive(&repo.message_without_trailers(commit)?) {
                skips.add("trivial commit message", 1);
                continue;
            }
            let touched: i64 = touched_paths.query_row([&commit.hash], |row| row.get(0))?;
            let Some(delta) =
                repo.limited_changes(parent, &commit.hash, touched.try_into()?, MAX_GIT_FILES)?
            else {
                skips.add("more than 30 changed files", 1);
                continue;
            };
            changes = Some(delta);
            vec![(None, commit.message.as_str())]
        };
        if newest_first {
            queries.reverse();
        }
        for (n, (record, query)) in queries.into_iter().enumerate() {
            let prior_delta =
                previous
                    .as_ref()
                    .map(|(base, tip, changes)| TreeDelta { base, tip, changes });
            let scores = ranker.at_commit(parent, commit.committed_at, query, prior_delta)?;
            let delta = match &changes {
                Some(delta) => delta,
                None => changes.insert(repo.changes(Some(parent), &commit.hash)?),
            };
            let case = Case {
                commit: index,
                record,
                first: n == 0,
                scores,
                changes: delta,
            };
            if visit(&ranker, &links, case, &mut skips)?.is_break() {
                return Ok(skips);
            }
        }
        previous = changes.map(|delta| (parent.as_str(), commit.hash.as_str(), delta));
    }
    Ok(skips)
}

struct PastCase {
    commit: usize,
    record: Option<usize>,
    case: TrainingCase,
}

/// Train each evaluated fix's model only on cases its first parent could know.
#[derive(Default)]
struct WalkForward {
    pool: Vec<PastCase>,
    // The current fix's cases join the pool once all its queries are scored.
    pending: Vec<PastCase>,
    fitted: Option<(Vec<usize>, Weights)>,
    active: bool,
}

impl WalkForward {
    /// Call with the ranker at this fix's first parent, before scoring its queries.
    fn prepare(&mut self, ranker: &BenchmarkRanker, links: &FixLinks, fix: usize) {
        self.pool.append(&mut self.pending);
        self.active = false;
        let before = links.commits[fix].committed_at;
        let known = |c: usize| ranker.touches_contains(c);
        let eligible: Vec<usize> = (0..self.pool.len())
            .filter(|&i| {
                let past = &self.pool[i];
                known(past.commit)
                    && links.commits[past.commit].committed_at < before
                    && past
                        .record
                        .is_none_or(|r| links.links_to(r, past.commit, before, known))
            })
            .collect();
        if eligible.len() < MIN_TRAINING_CASES {
            return;
        }
        self.active = true;
        // Reuse or warm-start only from a model whose cases are all still eligible.
        let start = match &self.fitted {
            Some((cases, weights)) if is_subset(cases, &eligible) => {
                if eligible.len() - cases.len() < (cases.len() / 20).max(1) {
                    return;
                }
                Some(*weights)
            }
            _ => None,
        };
        let cases: Vec<_> = eligible.iter().map(|&i| &self.pool[i].case).collect();
        let weights = model::fit(&cases, start.as_ref());
        self.fitted = Some((eligible, weights));
    }

    fn weights(&self) -> Option<&Weights> {
        self.fitted
            .as_ref()
            .filter(|_| self.active)
            .map(|(_, weights)| weights)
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
) -> Result<Report> {
    let history = db.transaction()?;
    let mut report = Report::default();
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
