use std::collections::{BTreeSet, HashMap};

use anyhow::{Context, Result};
use rusqlite::Connection;

use super::PathTouch;
use crate::git::Commit;

pub(super) const COMMIT_PATHS: &str =
    "SELECT path FROM commit_paths WHERE commit_hash = ? ORDER BY path";

struct Node<'a> {
    commit: &'a Commit,
    // Count active child edges and the reference from the current revision.
    references: usize,
    paths: Option<Vec<Vec<u8>>>,
}

type Touch = (i64, usize);

// Bound the number of partner counters updated for each touched leading path.
// Larger commits contribute the same vote through their shared membership sets.
const MAX_PAIRED_PATHS: usize = 32;

#[derive(Default)]
struct PathHistory {
    small: BTreeSet<Touch>,
    bulk: BTreeSet<Touch>,
}

impl PathHistory {
    fn touches_mut(&mut self, bulk: bool) -> &mut BTreeSet<Touch> {
        if bulk {
            &mut self.bulk
        } else {
            &mut self.small
        }
    }

    fn latest(&self) -> Option<&Touch> {
        self.small.last().max(self.bulk.last())
    }

    fn shared_bulk(&self, seed: &Self, active_bulk: usize) -> i64 {
        // A path present in every reachable bulk commit shares all the other path's bulk touches.
        let count = if seed.bulk.len() == active_bulk {
            self.bulk.len()
        } else if self.bulk.len() == active_bulk {
            seed.bulk.len()
        } else {
            self.bulk.intersection(&seed.bulk).count()
        };
        count as i64
    }
}

type Counts = HashMap<Vec<u8>, i64>;

/// Derived from store::reachable's mined graph, including its shallow boundaries.
/// Touch rows enter the cache only when ranking a revision that can reach them.
pub(super) struct TouchHistory<'a> {
    nodes: Vec<Node<'a>>,
    by_hash: &'a HashMap<&'a str, usize>,
    current: Option<usize>,
    by_path: HashMap<Vec<u8>, PathHistory>,
    small_by_seed: HashMap<Vec<u8>, Counts>,
    active_bulk: usize,
}

impl<'a> TouchHistory<'a> {
    pub fn new(commits: &'a [Commit], by_hash: &'a HashMap<&'a str, usize>) -> Self {
        Self {
            nodes: commits
                .iter()
                .map(|commit| Node {
                    commit,
                    references: 0,
                    paths: None,
                })
                .collect(),
            by_hash,
            current: None,
            by_path: HashMap::new(),
            small_by_seed: HashMap::new(),
            active_bulk: 0,
        }
    }

    pub fn paths(&self, index: usize) -> &[Vec<u8>] {
        self.nodes[index]
            .paths
            .as_deref()
            .expect("active commit has cached paths")
    }

    pub fn contains(&self, index: usize) -> bool {
        self.nodes[index].references > 0
    }

    /// Return the membership changes for the historical search index as well.
    pub fn select(&mut self, db: &Connection, revision: &str) -> Result<Vec<usize>> {
        let mut changes = Vec::new();
        let next = *self
            .by_hash
            .get(revision)
            .context("unmined benchmark revision")?;
        if self.current == Some(next) {
            return Ok(changes);
        }
        // Acquire the new reference first so shared ancestors stay active even
        // on a rewind or when switching between parents of a merge.
        self.change_reference(db, next, true, &mut changes)?;
        if let Some(old) = self.current {
            self.change_reference(db, old, false, &mut changes)?;
        }
        self.current = Some(next);
        Ok(changes)
    }

    fn change_reference(
        &mut self,
        db: &Connection,
        start: usize,
        add: bool,
        changes: &mut Vec<usize>,
    ) -> Result<()> {
        let mut pending = vec![start];
        while let Some(i) = pending.pop() {
            let node = &mut self.nodes[i];
            if add {
                node.references += 1;
                if node.references != 1 {
                    continue;
                }
            } else {
                node.references -= 1;
                if node.references != 0 {
                    continue;
                }
            }
            changes.push(i);
            if node.paths.is_none() {
                let paths = db
                    .prepare_cached(COMMIT_PATHS)?
                    .query_map([&node.commit.hash], |row| row.get(0))?
                    .collect::<rusqlite::Result<_>>()?;
                node.paths = Some(paths);
            }
            let paths = node.paths.as_ref().unwrap();
            let stamp = (node.commit.committed_at, i);
            let bulk = paths.len() > MAX_PAIRED_PATHS;
            if bulk {
                if add {
                    self.active_bulk += 1;
                } else {
                    self.active_bulk -= 1;
                }
            }
            for path in paths {
                if !bulk && let Some(counts) = self.small_by_seed.get_mut(path) {
                    update_counts(counts, paths, add);
                }
                if add {
                    self.by_path
                        .entry(path.clone())
                        .or_default()
                        .touches_mut(bulk)
                        .insert(stamp);
                } else {
                    let touches = self.by_path.get_mut(path).unwrap();
                    touches.touches_mut(bulk).remove(&stamp);
                    if touches.latest().is_none() {
                        self.by_path.remove(path);
                    }
                }
            }
            for parent in &node.commit.parents {
                pending.push(
                    *self
                        .by_hash
                        .get(parent.as_str())
                        .context("unmined benchmark parent")?,
                );
            }
        }
        Ok(())
    }

    pub fn signals(&mut self, seed: Option<&[u8]>) -> Vec<PathTouch> {
        let shared = seed.and_then(|path| -> Option<(&PathHistory, &Counts)> {
            let history = self.by_path.get(path)?;
            let counts = self.small_by_seed.entry(path.to_vec()).or_insert_with(|| {
                let mut counts = Counts::new();
                for &(_, i) in &history.small {
                    update_counts(&mut counts, self.nodes[i].paths.as_ref().unwrap(), true);
                }
                counts
            });
            Some((history, counts))
        });
        self.by_path
            .iter()
            .map(|(path, history)| {
                let count = shared.map_or(0, |(seed, counts)| {
                    counts.get(path).copied().unwrap_or(0)
                        + history.shared_bulk(seed, self.active_bulk)
                });
                (path.clone(), history.latest().unwrap().0, count)
            })
            .collect()
    }
}

fn update_counts(counts: &mut HashMap<Vec<u8>, i64>, paths: &[Vec<u8>], add: bool) {
    for path in paths {
        if add {
            *counts.entry(path.clone()).or_default() += 1;
        } else {
            let count = counts.get_mut(path).unwrap();
            *count -= 1;
            if *count == 0 {
                counts.remove(path);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{rank::live_touches, store};
    use rusqlite::StatementStatus;

    #[test]
    fn changing_parents_and_seeds_matches_fresh_ancestry_queries() -> Result<()> {
        let db = Connection::open_in_memory()?;
        db.execute_batch("
            CREATE TABLE commits(hash TEXT PRIMARY KEY, committed_at INTEGER, message TEXT);
            CREATE TABLE commit_parents(commit_hash TEXT, position INTEGER, parent_hash TEXT);
            CREATE TABLE commit_paths(commit_hash TEXT, path BLOB, PRIMARY KEY(commit_hash,path));
            INSERT INTO commits VALUES ('root', 4, ''), ('left', 2, ''), ('right', 5, ''),
                ('merge', 1, ''), ('tip', 6, '');
            INSERT INTO commit_parents VALUES ('left', 0, 'root'), ('right', 0, 'root'),
                ('merge', 0, 'left'), ('merge', 1, 'right'), ('tip', 0, 'merge');
            INSERT INTO commit_paths VALUES ('root', X'61'), ('root', X'62'), ('root', X'63'), ('root', X'64'),
                ('left', X'61'), ('left', X'63'), ('right', X'62'), ('right', X'64'),
                ('merge', X'61'), ('merge', X'63'), ('tip', X'62'), ('tip', X'64');
        ")?;
        // Three overlapping bulk commits and two small commits with different partners.
        for hash in ["root", "right", "merge"] {
            for i in 0..MAX_PAIRED_PATHS {
                db.execute(
                    "INSERT INTO commit_paths VALUES (?, ?)",
                    rusqlite::params![hash, format!("file-{i}").as_bytes()],
                )?;
            }
        }
        let graph = store::reachable(&db, "tip")?;
        let by_hash = graph
            .iter()
            .enumerate()
            .map(|(i, c)| (c.hash.as_str(), i))
            .collect();
        let mut history = TouchHistory::new(&graph, &by_hash);
        for (rev, seed) in [
            ("root", Some("a")),
            ("root", Some("b")),
            ("left", Some("a")),
            ("merge", Some("a")),
            ("merge", Some("b")),
            ("tip", Some("b")),
            ("right", Some("b")),
            ("right", None),
            ("root", Some("a")),
            ("merge", Some("b")),
        ] {
            let seed = seed.map(str::as_bytes);
            history.select(&db, rev)?;
            let mut actual = history.signals(seed);
            actual.sort();
            let mut expected = live_touches(&db, rev, seed)?;
            expected.sort();
            assert_eq!(actual, expected, "{rev} {seed:?}");
            if rev == "merge" {
                let partners: Vec<_> = actual
                    .iter()
                    .filter(|(p, _, _)| p == b"c" || p == b"d")
                    .map(|(_, _, count)| *count)
                    .collect();
                assert_eq!(partners, if seed == Some(b"a") { [3, 1] } else { [1, 2] });
            }
            assert!(
                history
                    .small_by_seed
                    .values()
                    .all(|counts| counts.len() <= 2)
            );
        }
        // One indexed read per distinct commit across advances, rewinds and merges.
        assert_eq!(
            db.prepare_cached(COMMIT_PATHS)?
                .get_status(StatementStatus::Run),
            5
        );
        Ok(())
    }
}
