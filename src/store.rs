use std::{env, fs, path::Path};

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

/// A cached commit and its entire ancestry become visible together.
pub fn mine(db: &mut Connection, repo: &Repository, tip: &str) -> Result<()> {
    if cached(db, tip)? {
        return Ok(());
    }
    let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
    let mut pending = vec![tip.to_owned()];
    while let Some(hash) = pending.pop() {
        if cached(&tx, &hash)? {
            continue;
        }
        let commit = repo.commit(&hash)?;
        let changes = repo.changes(commit.parents.first().map(String::as_str), &hash)?;
        tx.prepare_cached("INSERT INTO commits(hash, committed_at, message) VALUES (?, ?, ?)")?
            .execute(params![hash, commit.committed_at, commit.message])?;
        let mut paths = tx.prepare_cached(
            "INSERT OR IGNORE INTO commit_paths(commit_hash, path) VALUES (?, ?)",
        )?;
        for change in changes {
            for entry in change.old.into_iter().chain(change.new) {
                paths.execute(params![hash, entry.path])?;
            }
        }
        let mut parents = tx.prepare_cached(
            "INSERT INTO commit_parents(commit_hash, position, parent_hash) VALUES (?, ?, ?)",
        )?;
        for (position, parent) in (0_i64..).zip(commit.parents) {
            parents.execute(params![hash, position, parent])?;
            pending.push(parent);
        }
    }
    tx.commit()?;
    Ok(())
}

/// Read only commits reachable from this mined revision, including the revision itself.
pub fn reachable(db: &Connection, tip: &str) -> Result<Vec<Commit>> {
    let mut stmt = db.prepare(
        "WITH RECURSIVE ancestry(hash) AS (
             SELECT hash FROM commits WHERE hash = ?1
             UNION
             SELECT p.parent_hash FROM commit_parents p JOIN ancestry a ON a.hash = p.commit_hash
         )
         SELECT c.hash, c.committed_at, c.message, p.parent_hash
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
