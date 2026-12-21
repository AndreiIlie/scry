use std::{
    collections::HashSet,
    env, fs, io,
    ops::ControlFlow,
    path::{Path, PathBuf},
    process, thread,
    time::{Duration, Instant},
};

use anyhow::{Context, Result, bail, ensure};
use rusqlite::{Connection, ErrorCode, OptionalExtension, TransactionBehavior, params};
use sha2::{Digest, Sha256};

use crate::git::{Commit, Repository};

#[cfg(test)]
mod tests;

pub fn open(repo: &Repository) -> Result<Connection> {
    open_at(repo, &data_root()?)
}

pub fn data_root() -> Result<PathBuf> {
    let home = env::var_os("HOME").context("HOME is unset")?;
    Ok(Path::new(&home).join(".local/share/scry"))
}

pub fn repo_data_dir(repo: &Repository, data: &Path) -> Result<PathBuf> {
    let key = Sha256::digest(repo.common_dir().as_os_str().as_encoded_bytes());
    let directory = data.join(format!("{key:x}"));
    fs::create_dir_all(&directory)
        .with_context(|| format!("creating database directory {}", directory.display()))?;
    Ok(directory)
}

/// Write a file through a unique sibling temporary file, fsync, and atomic rename.
pub(crate) fn write_atomic(
    path: &Path,
    write_fn: impl FnOnce(&mut fs::File) -> Result<()>,
) -> Result<()> {
    let directory = path.parent().context("missing parent directory")?;
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("output");
    let (temporary, mut file) = (0..)
        .find_map(|n| {
            let candidate = directory.join(format!(".{name}.{}.{n}.tmp", process::id()));
            match fs::File::options()
                .write(true)
                .create_new(true)
                .open(&candidate)
            {
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => None,
                file => Some(file.map(|file| (candidate, file))),
            }
        })
        .unwrap()
        .with_context(|| format!("creating a temporary file in {}", directory.display()))?;
    let result = write_fn(&mut file)
        .and_then(|()| file.sync_all().map_err(Into::into))
        .and_then(|()| fs::rename(&temporary, path).map_err(Into::into));
    if let Err(error) = result {
        let _ = fs::remove_file(&temporary);
        return Err(error).with_context(|| format!("writing {}", path.display()));
    }
    Ok(())
}

pub fn open_at(repo: &Repository, data: &Path) -> Result<Connection> {
    let path = repo_data_dir(repo, data)?.join("scry.sqlite3");
    let schema = "CREATE TABLE IF NOT EXISTS commits (
             hash TEXT PRIMARY KEY NOT NULL, committed_at INTEGER NOT NULL, message TEXT NOT NULL
         );
         CREATE TABLE IF NOT EXISTS commit_parents (
             commit_hash TEXT NOT NULL, position INTEGER NOT NULL, parent_hash TEXT NOT NULL,
             PRIMARY KEY (commit_hash, position)
         ) WITHOUT ROWID;
         CREATE INDEX IF NOT EXISTS commit_children ON commit_parents(parent_hash);
         CREATE TABLE IF NOT EXISTS commit_paths (
             commit_hash TEXT NOT NULL, path BLOB NOT NULL,
             PRIMARY KEY (commit_hash, path)
         ) WITHOUT ROWID;
         CREATE TABLE IF NOT EXISTS shallow_roots (
             hash TEXT PRIMARY KEY
         ) WITHOUT ROWID;
         CREATE TABLE IF NOT EXISTS stale_ancestry (
             hash TEXT PRIMARY KEY, refresh_root INTEGER NOT NULL
         ) WITHOUT ROWID;";
    open_wal(&path, &[schema, crate::history::SCHEMA])
}

fn initialize(db: &Connection, schemas: &[&str]) -> rusqlite::Result<bool> {
    let read_mode = |sql| db.query_row(sql, [], |row| row.get::<_, String>(0));
    if !read_mode("PRAGMA journal_mode")?.eq_ignore_ascii_case("wal")
        && !read_mode("PRAGMA journal_mode = WAL")?.eq_ignore_ascii_case("wal")
    {
        return Ok(false);
    }
    for sql in schemas {
        db.execute_batch(sql)?;
    }
    Ok(true)
}

pub(crate) fn open_wal(path: &Path, schemas: &[&str]) -> Result<Connection> {
    const TIMEOUT: Duration = Duration::from_secs(30);
    // Two first openers of an empty database can both try to unlink its new WAL.
    // Hold a separate lock until SQLite has written the schema and the first page.
    #[cfg(unix)]
    let lock = fs::File::open(path.parent().context("missing database directory")?);
    #[cfg(not(unix))]
    let lock = fs::File::options()
        .create(true)
        .truncate(false)
        .write(true)
        .open(path.with_extension("lock"));
    let lock =
        lock.with_context(|| format!("opening initialization lock for {}", path.display()))?;
    lock.lock()
        .with_context(|| format!("locking initialization of {}", path.display()))?;

    let db = Connection::open(path).with_context(|| format!("opening {}", path.display()))?;
    // An existing connection can still hold SQLite locks during initialization.
    db.busy_timeout(Duration::ZERO)?;
    let deadline = Instant::now() + TIMEOUT;
    let mut pause = Duration::from_millis(2);
    loop {
        match initialize(&db, schemas) {
            Ok(true) => break,
            Ok(false) => {}
            Err(error)
                if matches!(
                    error.sqlite_error_code(),
                    Some(ErrorCode::DatabaseBusy | ErrorCode::DatabaseLocked)
                ) => {}
            Err(error) => {
                return Err(error).with_context(|| format!("initializing {}", path.display()));
            }
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        ensure!(
            !remaining.is_zero(),
            "timed out initializing {} in WAL mode",
            path.display()
        );
        thread::sleep(pause.min(remaining));
        pause = (pause * 2).min(Duration::from_millis(50));
    }
    db.busy_timeout(TIMEOUT)?;
    drop(lock);
    Ok(db)
}

fn cached(db: &Connection, hash: &str) -> Result<bool> {
    Ok(db
        .prepare_cached("SELECT EXISTS(SELECT 1 FROM commits WHERE hash = ?)")?
        .query_row([hash], |row| row.get(0))?)
}

// Record the global shallow file once. Only cached descendants of a changed
// boundary need their parent chains checked again when a caller selects them.
fn reconcile_shallow_roots(db: &Connection, shallow: &HashSet<String>) -> Result<()> {
    let stored = db
        .prepare("SELECT hash FROM shallow_roots")?
        .query_map([], |row| row.get::<_, String>(0))?
        .collect::<rusqlite::Result<HashSet<_>>>()?;
    for root in stored.symmetric_difference(shallow) {
        db.execute(
            "WITH RECURSIVE affected(hash) AS (
                 SELECT hash FROM commits WHERE hash = ?1
                 UNION
                 SELECT p.commit_hash FROM commit_parents p JOIN affected a ON p.parent_hash = a.hash
             )
             INSERT OR IGNORE INTO stale_ancestry(hash, refresh_root) SELECT hash, 0 FROM affected",
            [root],
        )?;
        db.execute(
            "UPDATE stale_ancestry SET refresh_root = 1 WHERE hash = ?",
            [root],
        )?;
        if shallow.contains(root) {
            db.execute("INSERT INTO shallow_roots(hash) VALUES (?)", [root])?;
        } else {
            db.execute("DELETE FROM shallow_roots WHERE hash = ?", [root])?;
        }
    }
    Ok(())
}

/// Add the commits Git must read before this hash's ancestry is complete.
fn require(db: &Connection, hash: String, needed: &mut HashSet<String>) -> Result<()> {
    let mut pending = vec![hash];
    while let Some(hash) = pending.pop() {
        let refresh_root: Option<bool> = db
            .prepare_cached("DELETE FROM stale_ancestry WHERE hash = ? RETURNING refresh_root")?
            .query_row([&hash], |row| row.get(0))
            .optional()?;
        match refresh_root {
            Some(false) => {
                // This commit's facts are complete. Follow its already cached edges.
                let mut parents = db.prepare_cached(
                    "SELECT parent_hash FROM commit_parents WHERE commit_hash = ?",
                )?;
                for parent in parents.query_map([&hash], |row| row.get::<_, String>(0))? {
                    pending.push(parent?);
                }
                continue;
            }
            Some(true) => {
                db.execute("DELETE FROM commit_paths WHERE commit_hash = ?", [&hash])?;
                db.execute("DELETE FROM commit_parents WHERE commit_hash = ?", [&hash])?;
            }
            None if cached(db, &hash)? => continue,
            None => {}
        }
        needed.insert(hash);
    }
    Ok(())
}

fn insert_commit(db: &Connection, commit: &Commit, touched: &[Vec<u8>]) -> Result<()> {
    db.prepare_cached(
        "INSERT OR IGNORE INTO commits(hash, committed_at, message) VALUES (?, ?, ?)",
    )?
    .execute(params![commit.hash, commit.committed_at, commit.message])?;
    let mut paths =
        db.prepare_cached("INSERT OR IGNORE INTO commit_paths(commit_hash, path) VALUES (?, ?)")?;
    for path in touched {
        paths.execute(params![commit.hash, path])?;
    }
    let mut parents = db.prepare_cached(
        "INSERT INTO commit_parents(commit_hash, position, parent_hash) VALUES (?, ?, ?)",
    )?;
    for (position, parent) in (0_i64..).zip(&commit.parents) {
        parents.execute(params![commit.hash, position, parent])?;
    }
    Ok(())
}

/// A cached commit and its entire ancestry become visible together.
pub fn mine(db: &mut Connection, repo: &Repository, tip: &str) -> Result<()> {
    mine_with(db, repo, tip, || repo.shallow_roots())
}

fn mine_with(
    db: &mut Connection,
    repo: &Repository,
    tip: &str,
    mut shallow_roots: impl FnMut() -> Result<HashSet<String>>,
) -> Result<()> {
    loop {
        let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let shallow = shallow_roots()?;
        reconcile_shallow_roots(&tx, &shallow)?;
        let mut needed = HashSet::new();
        require(&tx, tip.to_owned(), &mut needed)?;
        if !needed.is_empty() {
            let starts: Vec<_> = needed.iter().cloned().collect();
            repo.read_history(&starts, |commit, touched| {
                if needed.remove(&commit.hash) {
                    insert_commit(&tx, &commit, &touched)?;
                    for parent in commit.parents {
                        require(&tx, parent, &mut needed)?;
                    }
                }
                Ok(if needed.is_empty() {
                    ControlFlow::Break(())
                } else {
                    ControlFlow::Continue(())
                })
            })?;
            if let Some(hash) = needed.iter().next() {
                bail!("git log did not return commit {hash}");
            }
            // Git reads the shallow file itself. Start again if it changed in between.
            if shallow_roots()? != shallow {
                continue;
            }
        }
        tx.commit()?;
        return Ok(());
    }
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
