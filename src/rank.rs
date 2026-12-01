use std::{
    cmp::Ordering,
    collections::{BTreeMap, BTreeSet},
};

use anyhow::Result;
use rusqlite::{Connection, TransactionBehavior, params};

use crate::{
    git::{Repository, TreeDelta},
    history::FixLinks,
    index,
};

mod history;
mod touches;
use history::ChangeHistory;
use touches::TouchHistory;

#[derive(Debug, PartialEq)]
pub struct RankedPath {
    pub path: Vec<u8>,
    pub score: f64,
}

pub(crate) struct BenchmarkRanker<'a> {
    repo: &'a Repository,
    history: &'a Connection,
    index: Connection,
    touches: TouchHistory<'a>,
    changes: ChangeHistory<'a>,
}

impl<'a> BenchmarkRanker<'a> {
    pub fn new(
        repo: &'a Repository,
        history: &'a Connection,
        links: &'a FixLinks<'a>,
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
        })
    }

    /// The optional delta can come from scoring the previous fix. Refresh
    /// checks both endpoints before using it to index the requested parent.
    pub fn at_commit(
        &mut self,
        revision: &str,
        fix_time: i64,
        query: &str,
        delta: Option<TreeDelta<'_>>,
    ) -> Result<Vec<RankedPath>> {
        let tx = self.index.transaction()?;
        index::refresh(&tx, self.repo, revision, delta, None)?;
        let changes = self.touches.select(self.history, revision)?;
        self.changes
            .select(&tx, fix_time, &changes, |i| self.touches.contains(i))?;
        let result = score(&tx, query, HistoryScope::Benchmark(&mut self.touches))?;
        tx.commit()?;
        Ok(result)
    }
}

/// Hold the same snapshot through refresh and scoring, including when a
/// different worktree shares this database. Only the committed refresh persists.
pub fn live(
    repo: &Repository,
    db: &mut Connection,
    head: &str,
    query: &str,
) -> Result<Vec<RankedPath>> {
    let mut tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
    history::refresh_live(&tx, head)?;
    index::create_schema(&tx)?;
    let changes = repo.worktree_changes(head)?;
    let mut files = tx.savepoint()?;
    let complete = index::refresh(&files, repo, head, None, Some(&changes))?;
    let mut overlay = files.savepoint()?;
    index::overlay(&overlay, changes)?;
    let result = score(&overlay, query, HistoryScope::Live(head))?;
    overlay.rollback()?;
    overlay.commit()?; // RELEASE the rolled-back savepoint.
    if !complete {
        files.rollback()?;
    }
    files.commit()?;
    tx.commit()?;
    Ok(result)
}

type Scores = BTreeMap<Vec<u8>, [f64; 5]>;
type PathTouch = (Vec<u8>, i64, i64); // Path, latest timestamp, and commits shared with the seed.

/// Equal values occupy the same position in a signal's sorted list.
fn fuse<T>(
    scores: &mut Scores,
    slot: usize,
    mut signal: Vec<(Vec<u8>, T)>,
    order: impl Fn(&T, &T) -> Ordering,
) {
    signal.sort_unstable_by(|(_, a), (_, b)| order(a, b));
    let mut rank = 1;
    for (i, (path, value)) in signal.iter().enumerate() {
        if i > 0 && !order(value, &signal[i - 1].1).is_eq() {
            rank = i + 1;
        }
        scores.get_mut(path).expect("signal path in corpus")[slot] = 1.0 / (60.0 + rank as f64);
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

    fn path_match(&self, path: &[u8]) -> Option<(u8, usize)> {
        let path = String::from_utf8_lossy(path).to_lowercase();
        if self.mentions(&path, false) {
            return Some((3, 0));
        }
        if self.mentions(path.rsplit('/').next().unwrap(), true) {
            return Some((2, 0));
        }
        let shared = words(&path)
            .filter(|word| self.terms.contains(word))
            .collect::<BTreeSet<_>>()
            .len();
        (shared > 0).then_some((1, shared))
    }
}

enum HistoryScope<'a, 'graph> {
    Live(&'a str),
    Benchmark(&'a mut TouchHistory<'graph>),
}

fn score(index_db: &Connection, text: &str, scope: HistoryScope) -> Result<Vec<RankedPath>> {
    let text = text.to_lowercase();
    let query = Query {
        text: &text,
        terms: words(&text).collect(),
    };
    let mut scores: Scores = index_db
        .prepare("SELECT path FROM files")?
        .query_map([], |row| Ok((row.get(0)?, [0.0; 5])))?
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
        // SQLite's best BM25 match has the lowest value.
        fuse(&mut scores, 0, matches, f64::total_cmp);
        let historical = match &scope {
            HistoryScope::Live(_) => history::live_scores(index_db, &expression)?,
            HistoryScope::Benchmark(touches) => {
                history::benchmark_scores(index_db, touches, &expression)?
            }
        }
        .into_iter()
        .filter(|(path, _)| scores.contains_key(path))
        .collect();
        fuse(&mut scores, 4, historical, |a, b| b.total_cmp(a));
    }
    let path_matches = scores
        .keys()
        .filter_map(|path| query.path_match(path).map(|value| (path.clone(), value)))
        .collect();
    fuse(&mut scores, 1, path_matches, |a, b| b.cmp(a));

    let seed = scores
        .iter()
        .map(|(path, votes)| (path, votes[0] + votes[1]))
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
    fuse(&mut scores, 2, recency, |a, b| b.cmp(a));
    fuse(&mut scores, 3, cochange, |a, b| b.cmp(a));

    let mut ranked: Vec<_> = scores
        .into_iter()
        .map(|(path, mut votes)| {
            // Sum identical contributions in the same order, whatever their signal.
            votes.sort_unstable_by(f64::total_cmp);
            RankedPath {
                path,
                score: votes.iter().sum(),
            }
        })
        .collect();
    ranked.sort_unstable_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.path.cmp(&b.path))
    });
    Ok(ranked)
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
