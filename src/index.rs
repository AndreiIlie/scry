use anyhow::{Context, Result, ensure};
use rusqlite::{Connection, OptionalExtension, params};

use crate::git::{Change, Repository, TreeDelta, WorktreeChanges};

pub(super) fn create_schema(db: &Connection) -> Result<()> {
    db.execute_batch(
        "CREATE TABLE IF NOT EXISTS files (
             id INTEGER PRIMARY KEY, path BLOB NOT NULL UNIQUE, blob TEXT
         );
         CREATE VIRTUAL TABLE IF NOT EXISTS file_fts USING fts5(content);
         CREATE TABLE IF NOT EXISTS index_state (
             id INTEGER PRIMARY KEY CHECK(id = 1), revision TEXT NOT NULL
         );",
    )?;
    Ok(())
}

pub(super) enum RefreshChanges<'a> {
    Borrowed(&'a [Change]),
    Owned(Vec<Change>),
}

impl RefreshChanges<'_> {
    pub fn as_slice(&self) -> &[Change] {
        match self {
            Self::Borrowed(changes) => changes,
            Self::Owned(changes) => changes,
        }
    }
}

pub(super) enum Refresh<'a> {
    Unchanged,
    /// A missing blob is covered by the overlay. Roll back this refresh after scoring.
    Incomplete,
    /// A reset replaces the previous tree, including paths absent from the delta.
    Applied {
        reset: bool,
        changes: RefreshChanges<'a>,
    },
}

pub(super) fn refresh<'a>(
    db: &Connection,
    repo: &Repository,
    revision: &str,
    delta: Option<TreeDelta<'a>>,
    worktree: Option<&WorktreeChanges>,
) -> Result<Refresh<'a>> {
    let previous: Option<String> = db
        .query_row("SELECT revision FROM index_state WHERE id = 1", [], |row| {
            row.get(0)
        })
        .optional()?;
    if previous.as_deref() == Some(revision) {
        return Ok(Refresh::Unchanged);
    }

    let mut reset = previous.is_none();
    let changes = if let Some(delta) =
        delta.filter(|d| Some(d.base) == previous.as_deref() && d.tip == revision)
    {
        RefreshChanges::Borrowed(delta.changes)
    } else {
        let fetched = match repo.compare_trees(previous.as_deref(), revision, false) {
            Err(error) if previous.is_some() => {
                // A rebase and garbage collection can remove the cached tree from Git.
                let tree = repo
                    .compare_trees(None, revision, false)
                    .with_context(|| error)?;
                db.execute_batch("DELETE FROM file_fts; DELETE FROM files;")?;
                reset = true;
                tree
            }
            changes => changes?,
        };
        RefreshChanges::Owned(fetched)
    };
    // Remove all source paths before inserting any rename destinations.
    for source in changes
        .as_slice()
        .iter()
        .filter_map(|change| change.old.as_ref())
    {
        remove(db, &source.path)?;
    }
    let blobs = changes
        .as_slice()
        .iter()
        .filter_map(|change| change.new.as_ref())
        .filter(|entry| entry.is_blob);
    let mut complete = true;
    repo.read_blobs(blobs, |entry, contents| {
        if let Some(contents) = contents {
            return insert(db, &entry.path, Some(&entry.oid), contents);
        }
        ensure!(
            worktree.is_some_and(|paths| paths.contains_key(&entry.path)),
            "missing Git blob {} for {}",
            entry.oid,
            String::from_utf8_lossy(&entry.path)
        );
        complete = false;
        Ok(())
    })?;
    if !complete {
        return Ok(Refresh::Incomplete);
    }
    db.execute(
        "INSERT OR REPLACE INTO index_state(id, revision) VALUES (1, ?)",
        [revision],
    )?;
    Ok(Refresh::Applied { reset, changes })
}

pub(super) fn overlay(db: &Connection, changes: &WorktreeChanges) -> Result<()> {
    for (path, contents) in changes {
        remove(db, path)?;
        if let Some(contents) = contents {
            insert(db, path, None, contents)?;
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

pub(crate) fn text(bytes: &[u8]) -> Option<&str> {
    str::from_utf8(bytes).ok().filter(|s| !s.contains('\0'))
}

fn insert(db: &Connection, path: &[u8], blob: Option<&str>, contents: &[u8]) -> Result<()> {
    db.prepare_cached("INSERT INTO files(path, blob) VALUES (?, ?)")?
        .execute(params![path, blob])?;
    if let Some(text) = text(contents) {
        db.prepare_cached("INSERT INTO file_fts(rowid, content) VALUES (?, ?)")?
            .execute(params![db.last_insert_rowid(), text])?;
    }
    Ok(())
}
