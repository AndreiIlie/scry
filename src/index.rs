use anyhow::{Context, Result};
use rusqlite::{Connection, OptionalExtension, params};

use crate::git::{Repository, TreeDelta};

/// The caller holds a transaction across refresh and scoring. Benchmark callers
/// supply their own index connection, separate from the live database.
pub(super) fn refresh(
    db: &Connection,
    repo: &Repository,
    revision: &str,
    delta: Option<TreeDelta<'_>>,
) -> Result<()> {
    db.execute_batch(
        "CREATE TABLE IF NOT EXISTS files (
             id INTEGER PRIMARY KEY, path BLOB NOT NULL UNIQUE, blob TEXT
         );
         CREATE VIRTUAL TABLE IF NOT EXISTS file_fts USING fts5(content);
         CREATE TABLE IF NOT EXISTS index_state (
             id INTEGER PRIMARY KEY CHECK(id = 1), revision TEXT NOT NULL
         );",
    )?;
    let previous: Option<String> = db
        .query_row("SELECT revision FROM index_state WHERE id = 1", [], |row| {
            row.get(0)
        })
        .optional()?;
    if previous.as_deref() == Some(revision) {
        return Ok(());
    }

    let fetched;
    let changes = if let Some(delta) =
        delta.filter(|d| Some(d.base) == previous.as_deref() && d.tip == revision)
    {
        delta.changes
    } else {
        fetched = match repo.changes(previous.as_deref(), revision) {
            Err(error) if previous.is_some() => {
                // A rebase and garbage collection can remove the cached tree from Git.
                let tree = repo.changes(None, revision).with_context(|| error)?;
                db.execute_batch("DELETE FROM file_fts; DELETE FROM files;")?;
                tree
            }
            changes => changes?,
        };
        &fetched
    };
    // Remove all source paths before inserting any rename destinations.
    for source in changes.iter().filter_map(|change| change.old.as_ref()) {
        remove(db, &source.path)?;
    }
    let blobs = changes
        .iter()
        .filter_map(|change| change.new.as_ref())
        .filter(|entry| entry.is_blob);
    repo.read_blobs(blobs, |entry, contents| {
        insert(db, &entry.path, Some(&entry.oid), contents)
    })?;
    db.execute(
        "INSERT OR REPLACE INTO index_state(id, revision) VALUES (1, ?)",
        [revision],
    )?;
    Ok(())
}

pub(super) fn overlay(db: &Connection, repo: &Repository, head: &str) -> Result<()> {
    for (path, contents) in repo.worktree_changes(head)? {
        remove(db, &path)?;
        if let Some(contents) = contents {
            insert(db, &path, None, &contents)?;
        }
    }
    Ok(())
}

fn remove(db: &Connection, path: &[u8]) -> Result<()> {
    db.prepare_cached("DELETE FROM file_fts WHERE rowid = (SELECT id FROM files WHERE path = ?)")?
        .execute([path])?;
    db.prepare_cached("DELETE FROM files WHERE path = ?")?
        .execute([path])?;
    Ok(())
}

fn insert(db: &Connection, path: &[u8], blob: Option<&str>, contents: &[u8]) -> Result<()> {
    db.prepare_cached("INSERT INTO files(path, blob) VALUES (?, ?)")?
        .execute(params![path, blob])?;
    if let Ok(text) = str::from_utf8(contents)
        && !text.contains('\0')
    {
        db.prepare_cached("INSERT INTO file_fts(rowid, content) VALUES (?, ?)")?
            .execute(params![db.last_insert_rowid(), text])?;
    }
    Ok(())
}
