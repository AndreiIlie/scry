use std::collections::{BTreeSet, HashMap};

use anyhow::{Context, Result};
use rusqlite::Connection;

use super::PathTouch;
use crate::git::Commit;

const COMMIT_PATHS: &str = "SELECT path FROM commit_paths WHERE commit_hash = ? ORDER BY path";

struct Node<'a> {
    commit: &'a Commit,
    // Count active child edges and the reference from the current revision.
    references: usize,
    paths: Option<Vec<Vec<u8>>>,
}

/// Derived from store::reachable's mined graph, including its shallow boundaries.
/// Touch rows enter the cache only when ranking a revision that can reach them.
pub(super) struct TouchHistory<'a> {
    nodes: Vec<Node<'a>>,
    by_hash: HashMap<&'a str, usize>,
    current: Option<usize>,
    by_path: HashMap<Vec<u8>, BTreeSet<(i64, usize)>>,
    seed: Option<Vec<u8>>,
    shared: HashMap<Vec<u8>, i64>,
}

impl<'a> TouchHistory<'a> {
    pub fn new(commits: &'a [Commit]) -> Self {
        Self {
            nodes: commits
                .iter()
                .map(|commit| Node {
                    commit,
                    references: 0,
                    paths: None,
                })
                .collect(),
            by_hash: commits
                .iter()
                .enumerate()
                .map(|(i, commit)| (commit.hash.as_str(), i))
                .collect(),
            current: None,
            by_path: HashMap::new(),
            seed: None,
            shared: HashMap::new(),
        }
    }

    pub fn select(&mut self, db: &Connection, revision: &str) -> Result<()> {
        let next = *self
            .by_hash
            .get(revision)
            .context("unmined benchmark revision")?;
        if self.current == Some(next) {
            return Ok(());
        }
        // Acquire the new reference first so shared ancestors stay active even
        // on a rewind or when switching between parents of a merge.
        self.change_reference(db, next, true)?;
        if let Some(old) = self.current {
            self.change_reference(db, old, false)?;
        }
        self.current = Some(next);
        Ok(())
    }

    fn change_reference(&mut self, db: &Connection, start: usize, add: bool) -> Result<()> {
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
            if node.paths.is_none() {
                let paths = db
                    .prepare_cached(COMMIT_PATHS)?
                    .query_map([&node.commit.hash], |row| row.get(0))?
                    .collect::<rusqlite::Result<_>>()?;
                node.paths = Some(paths);
            }
            let paths = node.paths.as_ref().unwrap();
            let stamp = (node.commit.committed_at, i);
            for path in paths {
                if add {
                    self.by_path.entry(path.clone()).or_default().insert(stamp);
                } else {
                    let touches = self.by_path.get_mut(path).unwrap();
                    touches.remove(&stamp);
                    if touches.is_empty() {
                        self.by_path.remove(path);
                    }
                }
            }
            if self
                .seed
                .as_ref()
                .is_some_and(|seed| paths.binary_search(seed).is_ok())
            {
                update_counts(&mut self.shared, paths, add);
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
        if self.seed.as_deref() != seed {
            self.shared.clear();
            if let Some(commits) = seed.and_then(|path| self.by_path.get(path)) {
                for &(_, i) in commits {
                    update_counts(
                        &mut self.shared,
                        self.nodes[i].paths.as_ref().unwrap(),
                        true,
                    );
                }
            }
            self.seed = seed.map(<[u8]>::to_vec);
        }
        self.by_path
            .iter()
            .map(|(path, commits)| {
                (
                    path.clone(),
                    commits.last().unwrap().0,
                    self.shared.get(path).copied().unwrap_or(0),
                )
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
            INSERT INTO commits VALUES ('root', 4, ''), ('left', 2, ''), ('right', 5, ''), ('merge', 1, '');
            INSERT INTO commit_parents VALUES ('left', 0, 'root'), ('right', 0, 'root'),
                ('merge', 0, 'left'), ('merge', 1, 'right');
            INSERT INTO commit_paths VALUES ('root', X'61'), ('root', X'62'),
                ('left', X'61'), ('left', X'63'), ('right', X'62'), ('merge', X'63');
        ")?;
        let graph = store::reachable(&db, "merge")?;
        let mut history = TouchHistory::new(&graph);
        for rev in ["root", "left", "merge", "right", "root", "merge"] {
            history.select(&db, rev)?;
            for seed in [
                Some(b"a".as_slice()),
                None,
                Some(b"b".as_slice()),
                Some(b"a".as_slice()),
            ] {
                let mut actual = history.signals(seed);
                actual.sort();
                let mut expected = live_touches(&db, rev, seed)?;
                expected.sort();
                assert_eq!(actual, expected, "{rev} {seed:?}");
            }
        }
        // One indexed read per distinct commit across advances, rewinds and merges.
        assert_eq!(
            db.prepare_cached(COMMIT_PATHS)?
                .get_status(StatementStatus::Run),
            4
        );
        Ok(())
    }
}
