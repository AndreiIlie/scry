use std::{collections::HashSet, env, fs, path::Path};

use anyhow::{Context, Result};
use rusqlite::{Connection, TransactionBehavior, params};
use sha2::{Digest, Sha256};

use crate::git::{Commit, Repository};

#[cfg(test)]
mod tests;

pub fn open(repo: &Repository) -> Result<Connection> {
    let home = env::var_os("HOME").context("HOME is unset")?;
    open_at(repo, &Path::new(&home).join(".local/share/scry"))
}

fn open_at(repo: &Repository, data: &Path) -> Result<Connection> {
    let key = Sha256::digest(repo.common_dir().as_os_str().as_encoded_bytes());
    let directory = data.join(format!("{key:x}"));
    fs::create_dir_all(&directory)
        .with_context(|| format!("creating database directory {}", directory.display()))?;
    let path = directory.join("scry.sqlite3");
    let db = Connection::open(&path).with_context(|| format!("opening {}", path.display()))?;
    // Keep the benchmark's history snapshot open while live lookups and imports write.
    db.pragma_update(None, "journal_mode", "WAL")?;
    db.execute_batch(
        "CREATE TABLE IF NOT EXISTS commits (
             hash TEXT PRIMARY KEY NOT NULL, committed_at INTEGER NOT NULL, message TEXT NOT NULL
         );
         CREATE TABLE IF NOT EXISTS commit_parents (
             commit_hash TEXT NOT NULL, position INTEGER NOT NULL, parent_hash TEXT NOT NULL,
             PRIMARY KEY (commit_hash, position)
         ) WITHOUT ROWID;
         CREATE TABLE IF NOT EXISTS commit_paths (
             commit_hash TEXT NOT NULL, path BLOB NOT NULL,
             PRIMARY KEY (commit_hash, path)
         ) WITHOUT ROWID;
         CREATE TABLE IF NOT EXISTS shallow_roots (
             hash TEXT PRIMARY KEY
         ) WITHOUT ROWID;",
    )?;
    db.execute_batch(crate::history::SCHEMA)?;
    Ok(db)
}

fn cached(db: &Connection, hash: &str) -> Result<bool> {
    Ok(db
        .prepare_cached("SELECT EXISTS(SELECT 1 FROM commits WHERE hash = ?)")?
        .query_row([hash], |row| row.get(0))?)
}

fn needs_revision_walk(
    db: &Connection,
    tip: &str,
    shallow: &HashSet<String>,
    stored: &HashSet<String>,
) -> Result<bool> {
    let mut contains = ancestry_query(db, "SELECT EXISTS(SELECT 1 FROM ancestry WHERE hash = ?2)")?;
    for root in stored.symmetric_difference(shallow) {
        // Only a previously mined boundary change can invalidate a cached walk.
        // An unmined tip can lead into any of the affected cached branches.
        if cached(db, root)?
            && (!cached(db, tip)?
                || contains.query_row([tip, root], |row| row.get::<_, bool>(0))?)
        {
            return Ok(true);
        }
    }
    Ok(false)
}

/// A cached commit and its entire ancestry become visible together.
pub fn mine(db: &mut Connection, repo: &Repository, tip: &str) -> Result<()> {
    let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
    let shallow = repo.shallow_roots()?;
    let stored = tx
        .prepare("SELECT hash FROM shallow_roots")?
        .query_map([], |row| row.get::<_, String>(0))?
        .collect::<rusqlite::Result<HashSet<_>>>()?;
    // A cached descendant can span a boundary that has since moved. Consult
    // Git's walk on that transition, retaining the rows for unaffected commits.
    let rewalk = needs_revision_walk(&tx, tip, &shallow, &stored)?;
    let mut pending = if rewalk {
        repo.revision_list(tip)?
    } else {
        vec![tip.to_owned()]
    };
    while let Some(hash) = pending.pop() {
        let is_shallow = shallow.contains(&hash);
        if cached(&tx, &hash)? {
            if !rewalk || is_shallow == stored.contains(&hash) {
                continue;
            }
            tx.execute("DELETE FROM commit_paths WHERE commit_hash = ?", [&hash])?;
            tx.execute("DELETE FROM commit_parents WHERE commit_hash = ?", [&hash])?;
            tx.execute("DELETE FROM shallow_roots WHERE hash = ?", [&hash])?;
        }
        let mut commit = repo.commit(&hash)?;
        if is_shallow {
            commit.parents.clear();
            tx.execute("INSERT INTO shallow_roots(hash) VALUES (?)", [&hash])?;
        }
        let touched = repo.touched_paths(commit.parents.first().map(String::as_str), &hash)?;
        tx.prepare_cached(
            "INSERT OR IGNORE INTO commits(hash, committed_at, message) VALUES (?, ?, ?)",
        )?
        .execute(params![hash, commit.committed_at, commit.message])?;
        let mut paths = tx.prepare_cached(
            "INSERT OR IGNORE INTO commit_paths(commit_hash, path) VALUES (?, ?)",
        )?;
        for path in touched {
            paths.execute(params![hash, path])?;
        }
        let mut parents = tx.prepare_cached(
            "INSERT INTO commit_parents(commit_hash, position, parent_hash) VALUES (?, ?, ?)",
        )?;
        for (position, parent) in (0_i64..).zip(commit.parents) {
            parents.execute(params![hash, position, parent])?;
            if !rewalk {
                pending.push(parent);
            }
        }
    }
    tx.commit()?;
    Ok(())
}

/// Bind ?1 to the mined revision. Both selection and scoring use this inclusive walk.
pub(crate) fn ancestry_query<'a>(
    db: &'a Connection,
    select: &str,
) -> rusqlite::Result<rusqlite::Statement<'a>> {
    db.prepare(&format!(
        "WITH RECURSIVE ancestry(hash) AS (
             SELECT hash FROM commits WHERE hash = ?1
             UNION
             SELECT p.parent_hash FROM commit_parents p JOIN ancestry a ON a.hash = p.commit_hash
         ) {select}"
    ))
}

/// Read only commits reachable from this mined revision, including the revision itself.
pub fn reachable(db: &Connection, tip: &str) -> Result<Vec<Commit>> {
    let mut stmt = ancestry_query(
        db,
        "SELECT c.hash, c.committed_at, c.message, p.parent_hash
         FROM ancestry a JOIN commits c ON c.hash = a.hash
         LEFT JOIN commit_parents p ON c.hash = p.commit_hash
         ORDER BY c.hash, p.position",
    )?;
    let mut rows = stmt.query([tip])?;
    let mut commits: Vec<Commit> = Vec::new();
    while let Some(row) = rows.next()? {
        let hash: String = row.get(0)?;
        if commits.last().is_none_or(|last| last.hash != hash) {
            commits.push(Commit {
                hash,
                committed_at: row.get(1)?,
                message: row.get(2)?,
                parents: Vec::new(),
            });
        }
        if let Some(parent) = row.get(3)? {
            commits.last_mut().unwrap().parents.push(parent);
        }
    }
    Ok(commits)
}
