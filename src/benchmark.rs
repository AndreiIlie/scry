use std::{
    collections::{BTreeMap, HashSet},
    io::Write,
    sync::LazyLock,
};

use anyhow::Result;
use regex::Regex;
use rusqlite::Connection;

use crate::{
    git::{Change, Repository, TreeDelta},
    history,
    rank::{self, RankedPath},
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
pub(crate) struct Report {
    imported: usize,
    git: usize,
    added: usize,
    recall5: f64,
    recall10: f64,
    reciprocal_rank: f64,
    skips: BTreeMap<&'static str, usize>,
}

impl Report {
    fn skip(&mut self, reason: &'static str, count: usize) {
        if count > 0 {
            *self.skips.entry(reason).or_default() += count;
        }
    }

    fn score(&mut self, ranked: &[RankedPath], changes: &[Change], imported: bool) {
        let mut relevant = HashSet::new();
        for change in changes {
            if let Some(old) = change.old.as_ref().filter(|e| e.is_blob) {
                relevant.insert(old.path.as_slice());
            } else if change.new.as_ref().is_some_and(|e| e.is_blob) {
                self.added += 1;
            }
        }
        if relevant.is_empty() {
            self.skip("no eligible parent paths", 1);
            return;
        }
        let mut hits = ranked
            .iter()
            .enumerate()
            .filter_map(|(i, entry)| relevant.contains(entry.path.as_slice()).then_some(i + 1))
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
        for (name, sum) in [
            ("Recall@5", self.recall5),
            ("Recall@10", self.recall10),
            ("MRR", self.reciprocal_rank),
        ] {
            if n == 0 {
                writeln!(out, "{name}: unavailable")?;
            } else {
                writeln!(out, "{name}: {:.6}", sum / n as f64)?;
            }
        }
        writeln!(out, "Added paths: {}", self.added)?;
        writeln!(out, "Skipped cases: {}", self.skips.values().sum::<usize>())?;
        for (reason, count) in &self.skips {
            writeln!(out, "  {reason}: {count}")?;
        }
        Ok(())
    }
}

pub(crate) fn evaluate(
    repo: &Repository,
    db: &mut Connection,
    head: &str,
    semantic_cache: Option<SemanticCache>,
    encoder: &dyn SemanticEncoder,
) -> Result<Report> {
    let history = db.transaction()?;
    let mut commits = store::reachable(&history, head)?;
    commits.sort_unstable_by(|a, b| {
        a.committed_at
            .cmp(&b.committed_at)
            .then_with(|| a.hash.cmp(&b.hash))
    });
    let links = history::FixLinks::new(&history, &commits)?;
    let imports = links.resolve()?;
    let mut report = Report::default();
    report.skip("missing fix link", imports.missing_link);
    report.skip("ambiguous fix link", imports.ambiguous_link);
    report.skip("missing pre-fix text", imports.missing_pre_fix_text);

    let mut ranker = rank::BenchmarkRanker::new(repo, &history, &links, semantic_cache, encoder)?;
    let mut touched_paths =
        history.prepare("SELECT count(*) FROM commit_paths WHERE commit_hash = ?")?;
    let mut previous: Option<(&str, &str, Vec<Change>)> = None;
    for commit in &commits {
        let imported = imports.by_fix.get(&commit.hash);
        let Some(parent) = commit.parents.first() else {
            report.skip("no first parent", imported.map_or(1, Vec::len));
            continue;
        };
        let mut changes = None;
        let queries = if let Some(queries) = imported {
            queries.as_slice()
        } else {
            if commit.parents.len() > 1 {
                report.skip("merge commit", 1);
                continue;
            }
            if !substantive(&repo.message_without_trailers(commit)?) {
                report.skip("trivial commit message", 1);
                continue;
            }
            let touched: i64 = touched_paths.query_row([&commit.hash], |row| row.get(0))?;
            let Some(delta) =
                repo.limited_changes(parent, &commit.hash, touched.try_into()?, MAX_GIT_FILES)?
            else {
                report.skip("more than 30 changed files", 1);
                continue;
            };
            changes = Some(delta);
            std::slice::from_ref(&commit.message)
        };
        for query in queries {
            let prior_delta =
                previous
                    .as_ref()
                    .map(|(base, tip, changes)| TreeDelta { base, tip, changes });
            let ranked = ranker.at_commit(parent, commit.committed_at, query, prior_delta)?;
            let delta = match &changes {
                Some(delta) => delta,
                None => changes.insert(repo.changes(Some(parent), &commit.hash)?),
            };
            report.score(&ranked, delta, imported.is_some());
        }
        previous = changes.map(|delta| (parent.as_str(), commit.hash.as_str(), delta));
    }
    Ok(report)
}
