use std::collections::{BTreeMap, BTreeSet, HashMap};

use anyhow::Result;
use rusqlite::{Connection, params};

use super::touches::TouchHistory;
use crate::history::{FixLinks, Resolution};

pub(super) fn create_index(db: &Connection) -> Result<()> {
    db.execute_batch(
        "CREATE VIRTUAL TABLE IF NOT EXISTS change_fts USING fts5(hash UNINDEXED, content)",
    )?;
    Ok(())
}

pub(super) fn refresh_live(db: &Connection, head: &str) -> Result<()> {
    // A cache built before the triggers were installed could have missed an older CLI's writes.
    let current: bool = db.query_row(
        "SELECT EXISTS(SELECT 1 FROM change_index_state WHERE revision = ?)
            AND EXISTS(SELECT 1 FROM sqlite_schema WHERE name = 'invalidate_history_on_stale_tip')",
        [head],
        |r| r.get(0),
    )?;
    if current {
        return Ok(());
    }

    create_index(db)?;
    // Install these in the same transaction that publishes the first protected cache.
    db.execute_batch(
        "CREATE TRIGGER IF NOT EXISTS invalidate_history_on_snapshot_insert
         AFTER INSERT ON issue_history BEGIN DELETE FROM change_index_state; END;
         CREATE TRIGGER IF NOT EXISTS invalidate_history_on_snapshot_update
         AFTER UPDATE ON issue_history
         WHEN OLD.title IS NOT NEW.title OR OLD.body IS NOT NEW.body
              OR OLD.fix_commit IS NOT NEW.fix_commit
         BEGIN DELETE FROM change_index_state; END;
         CREATE TRIGGER IF NOT EXISTS invalidate_history_on_stale_tip
         AFTER INSERT ON stale_ancestry
         BEGIN DELETE FROM change_index_state WHERE revision = NEW.hash; END;",
    )?;
    db.execute("DELETE FROM change_fts", [])?;
    let commits = crate::store::reachable(db, head)?;
    let reports = crate::history::resolve(db, &commits)?.by_fix;
    let mut write = db.prepare("INSERT INTO change_fts(hash, content) VALUES (?, ?)")?;
    for commit in &commits {
        let wording = reports.get(&commit.hash).into_iter().flatten();
        write.execute(params![commit.hash, document(&commit.message, wording)])?;
    }
    db.execute("DELETE FROM change_index_state", [])?;
    // Another worktree may have marked this tip stale since mining finished.
    db.execute(
        "INSERT INTO change_index_state(revision)
         SELECT ?1 WHERE NOT EXISTS(SELECT 1 FROM stale_ancestry WHERE hash = ?1)",
        [head],
    )?;
    Ok(())
}

fn document<'a>(message: &str, reports: impl IntoIterator<Item = &'a String>) -> String {
    let mut document = message.to_owned();
    for report in reports {
        document.push('\n');
        document.push_str(report);
    }
    document
}

pub(super) struct ChangeHistory<'a> {
    links: &'a FixLinks<'a>,
    record_fixes: HashMap<usize, usize>,
    wording: HashMap<usize, BTreeMap<usize, String>>,
    cutoff: i64,
}

impl<'a> ChangeHistory<'a> {
    pub fn new(links: &'a FixLinks<'a>) -> Self {
        Self {
            links,
            record_fixes: HashMap::new(),
            wording: HashMap::new(),
            cutoff: i64::MIN,
        }
    }

    pub fn select(
        &mut self,
        index: &Connection,
        cutoff: i64,
        changes: &[usize],
        reachable: impl Fn(usize) -> bool,
    ) -> Result<()> {
        if changes.is_empty() && cutoff == self.cutoff {
            return Ok(());
        }
        let mut dirty: BTreeSet<_> = changes.iter().copied().collect();
        for record in self.links.changed_records(self.cutoff, cutoff, changes) {
            let resolution = self.links.resolve_record(record, cutoff, &reachable)?;
            if let Some(&old) = self.record_fixes.get(&record) {
                let reports = self.wording.get_mut(&old).unwrap();
                if let Resolution::Linked(c, text) = &resolution
                    && *c == old
                    && reports.get(&record) == Some(text)
                {
                    continue;
                }
                reports.remove(&record);
                if reports.is_empty() {
                    self.wording.remove(&old);
                }
                self.record_fixes.remove(&record);
                dirty.insert(old);
            }
            if let Resolution::Linked(c, text) = resolution {
                self.wording.entry(c).or_default().insert(record, text);
                self.record_fixes.insert(record, c);
                dirty.insert(c);
            }
        }

        let mut delete = index.prepare_cached("DELETE FROM change_fts WHERE rowid = ?")?;
        let mut write = index.prepare_cached(
            "INSERT OR REPLACE INTO change_fts(rowid, hash, content) VALUES (?, ?, ?)",
        )?;
        for c in dirty {
            if reachable(c) {
                let commit = &self.links.commits[c];
                let reports = self
                    .wording
                    .get(&c)
                    .into_iter()
                    .flat_map(|records| records.values());
                write.execute(params![
                    c as i64,
                    commit.hash,
                    document(&commit.message, reports)
                ])?;
            } else {
                delete.execute([c as i64])?;
            }
        }
        self.cutoff = cutoff;
        Ok(())
    }
}

pub(super) fn live_scores(db: &Connection, expression: &str) -> Result<BTreeMap<Vec<u8>, f64>> {
    let mut matches = db.prepare_cached(
        "SELECT p.path, rank FROM change_fts JOIN commit_paths p ON p.commit_hash = change_fts.hash
         WHERE change_fts MATCH ? ORDER BY rank",
    )?;
    let mut scores = BTreeMap::new();
    let mut rows = matches.query([expression])?;
    while let Some(row) = rows.next()? {
        *scores.entry(row.get(0)?).or_default() -= row.get::<_, f64>(1)?;
    }
    Ok(scores)
}

pub(super) fn benchmark_scores(
    db: &Connection,
    touches: &TouchHistory,
    expression: &str,
) -> Result<BTreeMap<Vec<u8>, f64>> {
    let mut matches = db.prepare_cached(
        "SELECT rowid, rank FROM change_fts WHERE change_fts MATCH ? ORDER BY rank",
    )?;
    let mut rows = matches.query([expression])?;
    let mut scores = BTreeMap::new();
    while let Some(row) = rows.next()? {
        let c = row.get::<_, i64>(0)? as usize;
        let strength = -row.get::<_, f64>(1)?;
        for path in touches.paths(c) {
            *scores.entry(path.clone()).or_default() += strength;
        }
    }
    Ok(scores)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        git::Commit,
        history::{LATEST_WORDING, SCHEMA},
    };
    use rusqlite::StatementStatus;

    #[test]
    fn longer_references_and_same_id_records_change_only_after_their_snapshot() -> Result<()> {
        let db = Connection::open_in_memory()?;
        db.execute_batch(SCHEMA)?;
        db.execute_batch(
            "INSERT INTO issue_history VALUES
            ('issue','ticket',1,'','short','',NULL),
            ('issue','ticket 12',3,'','long','',NULL),
            ('pr','ticket 12',5,'','shared','',NULL)",
        )?;
        let commits = [Commit {
            hash: "a".into(),
            parents: Vec::new(),
            committed_at: 10,
            message: "Closes ticket 12".into(),
        }];
        let links = FixLinks::new(&db, &commits)?;
        let mut history = ChangeHistory::new(&links);
        let index = Connection::open_in_memory()?;
        create_index(&index)?;
        history.select(&index, 2, &[0], |_| true)?;
        for (cutoff, wording) in [
            (3, "short"),
            (4, "long"),
            (6, ""),
            (5, "long"),
            (2, "short"),
        ] {
            history.select(&index, cutoff, &[], |_| true)?;
            let doc: String =
                index.query_row("SELECT content FROM change_fts", [], |row| row.get(0))?;
            assert_eq!(
                doc,
                format!("Closes ticket 12\n{wording}").trim_end(),
                "cutoff {cutoff}"
            );
        }
        Ok(())
    }

    #[test]
    fn advancing_history_reads_each_stable_report_and_path_list_once() -> Result<()> {
        const COUNT: usize = 32;
        let db = Connection::open_in_memory()?;
        db.execute_batch(SCHEMA)?;
        db.execute_batch(
            "CREATE TABLE commit_paths(commit_hash TEXT, path BLOB, PRIMARY KEY(commit_hash,path))",
        )?;
        let mut commits = Vec::new();
        for i in 0..COUNT {
            let hash = format!("{i:040x}");
            db.execute(
                "INSERT INTO commit_paths VALUES (?, ?)",
                params![hash, b"file".as_slice()],
            )?;
            db.execute(
                "INSERT INTO issue_history VALUES ('issue', ?, ?, '', 'common', '', ?)",
                params![hash, i as i64, hash],
            )?;
            commits.push(Commit {
                hash,
                committed_at: i as i64 + 1,
                message: String::new(),
                parents: commits
                    .last()
                    .map(|c: &Commit| c.hash.clone())
                    .into_iter()
                    .collect(),
            });
        }
        let links = FixLinks::new(&db, &commits)?;
        let mut history = ChangeHistory::new(&links);
        let mut touches = TouchHistory::new(&commits, &links.by_hash);
        let index = Connection::open_in_memory()?;
        create_index(&index)?;
        for (i, commit) in commits.iter().enumerate() {
            let changes = touches.select(&db, &commit.hash)?;
            history.select(&index, commit.committed_at + 1, &changes, |c| {
                touches.contains(c)
            })?;
            // Only the path cache now has this match's path.
            db.execute(
                "DELETE FROM commit_paths WHERE commit_hash = ?",
                [&commit.hash],
            )?;
            let scores = benchmark_scores(&index, &touches, "common")?;
            // Each equal-length document matches this ubiquitous term with strength 1e-6.
            assert!((scores[b"file".as_slice()] - (i + 1) as f64 * 1e-6).abs() < 1e-12);
        }
        assert_eq!(
            db.prepare_cached(LATEST_WORDING)?
                .get_status(StatementStatus::Run),
            COUNT as i32
        );
        assert_eq!(
            db.prepare_cached(super::super::touches::COMMIT_PATHS)?
                .get_status(StatementStatus::Run),
            COUNT as i32
        );
        Ok(())
    }
}
