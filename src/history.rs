use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    fs::File,
    io::{BufRead, BufReader},
    path::Path,
    sync::LazyLock,
};

use anyhow::{Context, Result, ensure};
use chrono::DateTime;
use regex::Regex;
use rusqlite::{Connection, OptionalExtension, params};
use serde::Deserialize;

use crate::git::Commit;

#[cfg(test)]
mod tests;

pub(crate) const SCHEMA: &str = "
    CREATE TABLE IF NOT EXISTS issue_history (
        kind TEXT NOT NULL, id TEXT NOT NULL, text_at INTEGER NOT NULL, subsecond TEXT NOT NULL,
        title TEXT NOT NULL, body TEXT NOT NULL, fix_commit TEXT,
        PRIMARY KEY (kind, id, text_at, subsecond)
    ) WITHOUT ROWID;
    CREATE TABLE IF NOT EXISTS change_index_state (revision TEXT PRIMARY KEY) WITHOUT ROWID;";

#[derive(Deserialize)]
struct Snapshot {
    kind: String,
    id: String,
    text_at: String,
    title: String,
    body: Option<String>,
    fix_commit: Option<String>,
}

fn timestamp(value: &str) -> Result<(i64, String)> {
    let time = DateTime::parse_from_rfc3339(value).context("expected RFC 3339 text_at")?;
    // Keep all significant fractional digits. RFC 3339 allows more than nanoseconds.
    let fraction = value.split_once('.').map_or("", |(_, tail)| {
        tail.split(|c: char| !c.is_ascii_digit())
            .next()
            .unwrap_or("")
            .trim_end_matches('0')
    });
    // Chrono represents a leap second as an extra second within the preceding POSIX second.
    let whole = time.timestamp_subsec_nanos() / 1_000_000_000;
    Ok((time.timestamp(), format!("{whole}.{fraction}")))
}

pub fn import(db: &mut Connection, file: &Path) -> Result<()> {
    let input = File::open(file).with_context(|| format!("opening {}", file.display()))?;
    let tx = db.transaction()?;
    {
        let mut insert = tx.prepare(
            "INSERT INTO issue_history(kind, id, text_at, subsecond, title, body, fix_commit)
             VALUES (?, ?, ?, ?, ?, ?, ?)
             ON CONFLICT(kind, id, text_at, subsecond) DO UPDATE SET
               title = excluded.title, body = excluded.body, fix_commit = excluded.fix_commit",
        )?;
        for (index, line) in BufReader::new(input).lines().enumerate() {
            let location = || format!("{} line {}", file.display(), index + 1);
            let line = line.with_context(location)?;
            let row: Snapshot = serde_json::from_str(&line).with_context(location)?;
            ensure!(
                matches!(row.kind.as_str(), "issue" | "pr"),
                "{}: kind must be issue or pr",
                location()
            );
            ensure!(!row.id.trim().is_empty(), "{}: empty id", location());
            let (seconds, fraction) = timestamp(&row.text_at).with_context(location)?;
            insert
                .execute(params![
                    row.kind,
                    row.id,
                    seconds,
                    fraction,
                    row.title,
                    row.body.as_deref().unwrap_or(""),
                    row.fix_commit.map(|hash| hash.to_ascii_lowercase())
                ])
                .with_context(location)?;
        }
    }
    tx.commit()?;
    Ok(())
}

#[derive(Debug, Default)]
pub struct ImportedCases {
    /// Valid pre-fix queries grouped by fixing hash, in (kind, id) order within each fix.
    pub by_fix: BTreeMap<String, Vec<String>>,
    /// The record index of each query in by_fix, in the same order.
    pub records: BTreeMap<String, Vec<usize>>,
    pub missing_link: usize,
    pub ambiguous_link: usize,
    pub missing_pre_fix_text: usize,
}

/// Regex fragment for a closing verb and its separator before an issue ID.
pub(crate) const CLOSING_PREFIX: &str =
    r"(?i:\b(?:fix(?:es|ed)?|close[sd]?|resolve[sd]?))(?:\s*:\s*|\s+)";

fn unquoted_revert_prose(message: &str) -> impl Iterator<Item = &str> {
    static QUOTATION: LazyLock<Regex> = LazyLock::new(|| {
        // With --reference, Git writes the subject and author date next to the object ID.
        // Reverting a merge includes a second such reference for its mainline parent.
        let reference = r"[0-9a-f]{4,64} \([^\r\n]*, [0-9]{4}-[0-9]{2}-[0-9]{2}\)";
        Regex::new(&format!(
            r#"(?m)\A(?:Revert|Reapply) "[^\r\n]*"|^This reverts commit {reference}(?:, reversing\r?\nchanges made to {reference})?\."#
        ))
        .unwrap()
    });
    QUOTATION.split(message)
}

fn closing_tails(message: &str) -> impl Iterator<Item = &str> {
    static VERB: LazyLock<Regex> = LazyLock::new(|| Regex::new(CLOSING_PREFIX).unwrap());
    unquoted_revert_prose(message)
        .flat_map(|prose| VERB.find_iter(prose).map(move |verb| &prose[verb.end()..]))
}

fn closing_spellings<'a>(
    tail: &'a str,
    ids: &'a HashMap<String, Vec<usize>>,
    lengths: &'a BTreeSet<usize>,
) -> impl Iterator<Item = &'a Vec<usize>> {
    lengths
        .range(..=tail.len())
        .rev()
        .filter_map(move |&length| {
            let (id, rest) = tail.split_at_checked(length)?;
            let rest = rest.trim_start_matches(['.', ')', ']', '}', '!', '?', ':']);
            let ends_id = rest.is_empty()
                || rest.starts_with(|c: char| c.is_whitespace() || c == ',' || c == ';');
            if ends_id { ids.get(id) } else { None }
        })
}

struct Record {
    kind: String,
    id: String,
    first: i64,
    // A closing spelling becomes ambiguous once both kinds have appeared.
    ambiguous_after: i64,
    explicit: HashMap<usize, i64>,
    // Commit and the first snapshot of a longer spelling that supersedes this one.
    closing: Vec<(usize, i64)>,
}

pub(crate) enum Resolution {
    Missing,
    Ambiguous,
    Blank,
    Linked(usize, String),
}

enum Link {
    Missing,
    Ambiguous,
    Fix(usize),
}

pub(crate) const LATEST_WORDING: &str =
    "SELECT title, body FROM issue_history WHERE kind = ? AND id = ? AND text_at < ?
     ORDER BY text_at DESC, subsecond DESC LIMIT 1";

pub(crate) struct FixLinks<'a> {
    db: &'a Connection,
    pub commits: &'a [Commit],
    pub by_hash: HashMap<&'a str, usize>,
    records: Vec<Record>,
    // Record indices affected by a snapshot cutoff crossing or a commit entering/leaving ancestry.
    timeline: Vec<(i64, usize)>,
    by_commit: HashMap<usize, Vec<usize>>,
}

impl<'a> FixLinks<'a> {
    pub fn new(db: &'a Connection, commits: &'a [Commit]) -> Result<Self> {
        let by_hash: HashMap<_, _> = commits
            .iter()
            .enumerate()
            .map(|(i, commit)| (commit.hash.as_str(), i))
            .collect();
        let mut records: Vec<Record> = Vec::new();
        let mut by_id: HashMap<String, Vec<usize>> = HashMap::new();
        let mut timeline = Vec::new();
        let mut by_commit: HashMap<usize, Vec<usize>> = HashMap::new();
        let mut stmt = db.prepare(
            "SELECT kind, id, text_at, fix_commit FROM issue_history ORDER BY kind, id, text_at, subsecond",
        )?;
        let mut rows = stmt.query([])?;
        while let Some(row) = rows.next()? {
            let kind: String = row.get(0)?;
            let id: String = row.get(1)?;
            let at = row.get(2)?;
            if records.last().is_none_or(|r| r.kind != kind || r.id != id) {
                by_id.entry(id.clone()).or_default().push(records.len());
                records.push(Record {
                    kind,
                    id,
                    first: at,
                    ambiguous_after: i64::MAX,
                    explicit: HashMap::new(),
                    closing: Vec::new(),
                });
            }
            let r = records.len() - 1;
            timeline.push((at, r));
            let hash: Option<String> = row.get(3)?;
            if let Some(&c) = hash.as_deref().and_then(|h| by_hash.get(h)) {
                records[r].explicit.entry(c).or_insert(at);
                by_commit.entry(c).or_default().push(r);
            }
        }

        for items in by_id.values() {
            if let &[a, b] = items.as_slice() {
                let both = records[a].first.max(records[b].first);
                for &r in items {
                    records[r].ambiguous_after = both;
                    timeline.push((both, r));
                }
            }
        }
        let mut links = Self {
            db,
            commits,
            by_hash,
            records,
            timeline,
            by_commit,
        };
        links.index_closing_references(&by_id);
        links.timeline.sort_unstable();
        links.timeline.dedup();
        for items in links.by_commit.values_mut() {
            items.sort_unstable();
            items.dedup();
        }
        Ok(links)
    }

    fn index_closing_references(&mut self, by_id: &HashMap<String, Vec<usize>>) {
        if by_id.is_empty() {
            return;
        }
        let lengths = by_id.keys().map(String::len).collect();
        for (commit_index, commit) in self.commits.iter().enumerate() {
            for tail in closing_tails(&commit.message) {
                // Shorter complete IDs can win only before any longer one is known.
                let mut until = i64::MAX;
                for items in closing_spellings(tail, by_id, &lengths) {
                    let mut first = until;
                    for &index in items {
                        let record = &mut self.records[index];
                        first = first.min(record.first);
                        if record.first < until {
                            record.closing.push((commit_index, until));
                            self.by_commit.entry(commit_index).or_default().push(index);
                            if until != i64::MAX {
                                self.timeline.push((until, index));
                            }
                        }
                    }
                    until = first;
                }
            }
        }
    }

    pub fn changed_records(&self, old: i64, new: i64, changes: &[usize]) -> BTreeSet<usize> {
        let start = self.timeline.partition_point(|(at, _)| *at < old.min(new));
        let end = self.timeline.partition_point(|(at, _)| *at < old.max(new));
        let mut changed: BTreeSet<_> = self.timeline[start..end].iter().map(|&(_, r)| r).collect();
        for commit in changes {
            if let Some(records) = self.by_commit.get(commit) {
                changed.extend(records);
            }
        }
        changed
    }

    /// Whether this record links to this commit with the snapshots before the cutoff.
    pub fn links_to(
        &self,
        index: usize,
        commit: usize,
        before: i64,
        reachable: impl Fn(usize) -> bool,
    ) -> bool {
        matches!(self.link(index, before, reachable), Link::Fix(c) if c == commit)
    }

    fn link(&self, index: usize, before: i64, reachable: impl Fn(usize) -> bool) -> Link {
        let record = &self.records[index];
        if record.first >= before {
            return Link::Missing;
        }
        let mut fixes: HashSet<_> = record
            .explicit
            .iter()
            .filter_map(|(&c, &at)| (at < before && reachable(c)).then_some(c))
            .collect();
        if fixes.is_empty() {
            fixes.extend(
                record
                    .closing
                    .iter()
                    .filter_map(|&(c, until)| (before <= until && reachable(c)).then_some(c)),
            );
            if !fixes.is_empty() && record.ambiguous_after < before {
                return Link::Ambiguous;
            }
        }
        match fixes.iter().next() {
            None => Link::Missing,
            Some(_) if fixes.len() > 1 => Link::Ambiguous,
            Some(&fix) => Link::Fix(fix),
        }
    }

    pub fn resolve_record(
        &self,
        index: usize,
        before: i64,
        reachable: impl Fn(usize) -> bool,
    ) -> Result<Resolution> {
        let fix = match self.link(index, before, reachable) {
            Link::Missing => return Ok(Resolution::Missing),
            Link::Ambiguous => return Ok(Resolution::Ambiguous),
            Link::Fix(fix) => fix,
        };
        let record = &self.records[index];
        let cutoff = before.min(self.commits[fix].committed_at);
        let text = self
            .db
            .prepare_cached(LATEST_WORDING)?
            .query_row(params![record.kind, record.id, cutoff], |row| {
                let title: String = row.get(0)?;
                let body: String = row.get(1)?;
                Ok(format!("{title}\n{body}").trim().to_owned())
            })
            .optional()?;
        Ok(match text {
            Some(text) if !text.is_empty() => Resolution::Linked(fix, text),
            _ => Resolution::Blank,
        })
    }

    pub fn resolve(&self) -> Result<ImportedCases> {
        self.resolve_before(i64::MAX)
    }

    pub fn resolve_before(&self, before: i64) -> Result<ImportedCases> {
        let mut cases = ImportedCases::default();
        for r in 0..self.records.len() {
            match self.resolve_record(r, before, |_| true)? {
                Resolution::Missing => cases.missing_link += 1,
                Resolution::Ambiguous => cases.ambiguous_link += 1,
                Resolution::Blank => cases.missing_pre_fix_text += 1,
                Resolution::Linked(c, text) => {
                    let hash = &self.commits[c].hash;
                    cases.by_fix.entry(hash.clone()).or_default().push(text);
                    cases.records.entry(hash.clone()).or_default().push(r);
                }
            }
        }
        Ok(cases)
    }
}

/// Read imports in the same snapshot as the pinned commit graph.
pub fn resolve(db: &Connection, commits: &[Commit]) -> Result<ImportedCases> {
    FixLinks::new(db, commits)?.resolve()
}
