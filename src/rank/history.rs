use std::collections::{BTreeMap, BTreeSet};

use anyhow::Result;
use rusqlite::{Connection, params};

use crate::history::FixLinks;

pub(super) fn create_index(db: &Connection) -> Result<()> {
    db.execute_batch(
        "CREATE VIRTUAL TABLE IF NOT EXISTS temp.change_fts USING fts5(hash UNINDEXED, content)",
    )?;
    Ok(())
}

pub(super) struct ChangeHistory<'a> {
    links: FixLinks<'a>,
    wording: BTreeMap<String, Vec<String>>,
    cutoff: Option<i64>,
}

impl<'a> ChangeHistory<'a> {
    pub fn new(links: FixLinks<'a>) -> Self {
        Self {
            links,
            wording: BTreeMap::new(),
            cutoff: None,
        }
    }

    pub fn select(
        &mut self,
        index: &Connection,
        cutoff: Option<i64>,
        changes: impl IntoIterator<Item = (usize, bool)>,
        reachable: impl Fn(usize) -> bool,
    ) -> Result<()> {
        let mut changes = changes.into_iter().peekable();
        if changes.peek().is_none() && cutoff == self.cutoff {
            return Ok(());
        }
        let mut dirty = BTreeSet::new();
        let mut delete = index.prepare_cached("DELETE FROM change_fts WHERE rowid = ?")?;
        for (i, added) in changes {
            if added {
                dirty.insert(i);
            } else {
                delete.execute([i as i64])?;
                self.wording.remove(&self.links.commits[i].hash);
            }
        }

        // A newly visible snapshot or closing reference can relink an older commit.
        let wording = self.links.resolve(cutoff, reachable)?.by_fix;
        for hash in self.wording.keys().chain(wording.keys()) {
            if self.wording.get(hash) != wording.get(hash) {
                dirty.insert(self.links.by_hash[hash.as_str()]);
            }
        }
        let mut write = index.prepare_cached(
            "INSERT OR REPLACE INTO change_fts(rowid, hash, content) VALUES (?, ?, ?)",
        )?;
        for i in dirty {
            let commit = &self.links.commits[i];
            let mut document = commit.message.clone();
            if let Some(reports) = wording.get(&commit.hash) {
                for report in reports {
                    document.push('\n');
                    document.push_str(report);
                }
            }
            write.execute(params![i as i64, commit.hash, document])?;
        }
        self.wording = wording;
        self.cutoff = cutoff;
        Ok(())
    }
}

pub(super) fn scores(
    index: &Connection,
    history: &Connection,
    expression: &str,
) -> Result<BTreeMap<Vec<u8>, f64>> {
    // Accumulate in strength order so equal contributions sum identically across paths.
    let mut matches = index.prepare_cached(
        "SELECT hash, rank FROM change_fts WHERE change_fts MATCH ? ORDER BY rank",
    )?;
    let mut paths =
        history.prepare_cached("SELECT path FROM commit_paths WHERE commit_hash = ?")?;
    let mut scores = BTreeMap::new();
    let mut rows = matches.query([expression])?;
    while let Some(row) = rows.next()? {
        let hash: String = row.get(0)?;
        let strength = -row.get::<_, f64>(1)?;
        for path in paths.query_map([hash], |row| row.get::<_, Vec<u8>>(0))? {
            *scores.entry(path?).or_default() += strength;
        }
    }
    Ok(scores)
}
