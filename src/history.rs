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
    ) WITHOUT ROWID;";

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

fn closing_id<'a>(
    tail: &'a str,
    ids: &HashMap<&str, usize>,
    lengths: &BTreeSet<usize>,
) -> Option<&'a str> {
    // Prefer the longest complete ID, including any punctuation within the ID itself.
    lengths.range(..=tail.len()).rev().find_map(|&length| {
        let (id, rest) = tail.split_at_checked(length)?;
        let rest = rest.trim_start_matches(['.', ')', ']', '}', '!', '?', ':']);
        let ends_id = rest.is_empty()
            || rest.starts_with(|c: char| c.is_whitespace() || c == ',' || c == ';');
        (ends_id && ids.contains_key(id)).then_some(id)
    })
}

pub(crate) struct FixLinks<'a> {
    db: &'a Connection,
    pub commits: &'a [Commit],
    pub by_hash: HashMap<&'a str, usize>,
    // The first snapshot that can establish each record and explicit hash.
    records: BTreeMap<(String, String), Vec<(i64, Option<usize>)>>,
    tails: Vec<(usize, &'a str)>,
}

impl<'a> FixLinks<'a> {
    pub fn new(db: &'a Connection, commits: &'a [Commit]) -> Result<Self> {
        let by_hash: HashMap<_, _> = commits
            .iter()
            .enumerate()
            .map(|(i, commit)| (commit.hash.as_str(), i))
            .collect();
        let mut records = BTreeMap::new();
        let mut stmt = db.prepare(
            "SELECT kind, id, min(text_at), fix_commit FROM issue_history GROUP BY kind, id, fix_commit"
        )?;
        let mut rows = stmt.query([])?;
        while let Some(row) = rows.next()? {
            let hash: Option<String> = row.get(3)?;
            let index = hash.and_then(|hash| by_hash.get(hash.as_str()).copied());
            records
                .entry((row.get(0)?, row.get(1)?))
                .or_insert_with(Vec::new)
                .push((row.get(2)?, index));
        }
        let mut tails = Vec::new();
        if !records.is_empty() {
            for (i, commit) in commits.iter().enumerate() {
                tails.extend(closing_tails(&commit.message).map(|tail| (i, tail)));
            }
        }
        Ok(Self {
            db,
            commits,
            by_hash,
            records,
            tails,
        })
    }

    pub fn resolve(
        &self,
        before: Option<i64>,
        reachable: impl Fn(usize) -> bool,
    ) -> Result<ImportedCases> {
        let mut cases = ImportedCases::default();
        let mut items = Vec::new();
        let mut id_counts = HashMap::new();
        for ((kind, id), links) in &self.records {
            let mut eligible = links
                .iter()
                .filter(|(at, _)| before.is_none_or(|limit| *at < limit))
                .peekable();
            if eligible.peek().is_none() {
                continue;
            }
            *id_counts.entry(id.as_str()).or_insert(0) += 1;
            let explicit: HashSet<_> = eligible
                .filter_map(|(_, fix)| *fix)
                .filter(|&i| reachable(i))
                .collect();
            items.push((kind, id, explicit));
        }
        if items.is_empty() {
            return Ok(cases);
        }
        let lengths = id_counts.keys().map(|id| id.len()).collect();
        let mut closing = HashMap::<&str, HashSet<usize>>::new();
        for &(i, tail) in &self.tails {
            if reachable(i)
                && let Some(id) = closing_id(tail, &id_counts, &lengths)
            {
                closing.entry(id).or_default().insert(i);
            }
        }

        let mut latest = self.db.prepare_cached(
            "SELECT title, body FROM issue_history
             WHERE kind = ? AND id = ? AND text_at < ?
             ORDER BY text_at DESC, subsecond DESC LIMIT 1",
        )?;
        for (kind, id, explicit) in &items {
            let candidates = if explicit.is_empty() {
                let Some(references) = closing.get(id.as_str()) else {
                    cases.missing_link += 1;
                    continue;
                };
                if id_counts[id.as_str()] > 1 {
                    cases.ambiguous_link += 1;
                    continue;
                }
                references
            } else {
                explicit
            };
            if candidates.len() > 1 {
                cases.ambiguous_link += 1;
                continue;
            }
            let commit = &self.commits[*candidates.iter().next().unwrap()];
            let cutoff = before.map_or(commit.committed_at, |at| at.min(commit.committed_at));
            let wording = latest
                .query_row(params![kind, id, cutoff], |row| {
                    let title: String = row.get(0)?;
                    let body: String = row.get(1)?;
                    Ok(format!("{title}\n{body}").trim().to_owned())
                })
                .optional()?;
            if let Some(query) = wording.filter(|text| !text.is_empty()) {
                cases
                    .by_fix
                    .entry(commit.hash.clone())
                    .or_default()
                    .push(query);
            } else {
                cases.missing_pre_fix_text += 1;
            }
        }
        Ok(cases)
    }
}

/// Read imports in the same snapshot as the pinned commit graph.
pub fn resolve(db: &Connection, commits: &[Commit]) -> Result<ImportedCases> {
    FixLinks::new(db, commits)?.resolve(None, |_| true)
}
