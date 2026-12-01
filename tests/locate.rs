use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

use anyhow::{Context, Result, ensure};
use rusqlite::Connection;
use tempfile::{TempDir, tempdir};

struct Fixture {
    _dir: TempDir,
    repo: PathBuf,
    home: PathBuf,
}

impl Fixture {
    fn new() -> Result<Self> {
        let dir = tempdir()?;
        let repo = dir.path().join("repo");
        let home = dir.path().join("home");
        fs::create_dir(&repo)?;
        fs::create_dir(&home)?;
        let fixture = Self {
            _dir: dir,
            repo,
            home,
        };
        fixture.git(&["init", "-b", "main"], 1)?;
        Ok(fixture)
    }

    fn git(&self, args: &[&str], day: u8) -> Result<()> {
        let date = format!("2001-01-{day:02}T00:00:00+00:00");
        let output = Command::new("git")
            .current_dir(&self.repo)
            .env("HOME", &self.home)
            .env("GIT_AUTHOR_DATE", &date)
            .env("GIT_COMMITTER_DATE", &date)
            .args([
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@example.invalid",
                "-c",
                "commit.gpgSign=false",
            ])
            .args(args)
            .output()?;
        ensure!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        Ok(())
    }

    fn write(&self, path: &str, bytes: &[u8]) -> Result<()> {
        let path = self.repo.join(path);
        fs::create_dir_all(path.parent().unwrap())?;
        Ok(fs::write(path, bytes)?)
    }

    fn commit(&self, day: u8) -> Result<()> {
        self.git(&["add", "."], day)?;
        self.git(&["commit", "-m", "Record changes"], day)
    }

    fn locate(&self, repo: &Path, query: &str) -> Result<Vec<(String, f64)>> {
        let output = Command::new(env!("CARGO_BIN_EXE_scry"))
            .env("HOME", &self.home)
            .arg("--repo")
            .arg(repo)
            .args(["locate", query])
            .output()?;
        ensure!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        String::from_utf8(output.stdout)?
            .lines()
            .map(|line| {
                let (score, path) = line.split_once('\t').context("missing score")?;
                Ok((path.to_owned(), score.parse()?))
            })
            .collect()
    }

    fn db(&self) -> Result<Connection> {
        let data = self.home.join(".local/share/scry");
        let key = fs::read_dir(data)?
            .next()
            .context("missing repository database")??;
        Ok(Connection::open(key.path().join("scry.sqlite3"))?)
    }
}

fn score(paths: &[(String, f64)], path: &str) -> f64 {
    paths.iter().find(|(p, _)| p == path).unwrap().1
}

#[test]
fn four_signals_share_ranks_and_follow_the_index_through_a_rewind() -> Result<()> {
    let fixture = Fixture::new()?;
    fixture.write("docs/core.rs", b"quasar")?;
    fixture.write("peer.bin", b"\0quasar")?;
    fixture.commit(1)?;
    let query = "quasar docs/core.rs";
    let root = fixture.locate(&fixture.repo, query)?;
    let db = fixture.db()?;
    // Any attempt to reinsert an already indexed file fails this lookup.
    db.execute_batch("CREATE TRIGGER reject_insert BEFORE INSERT ON files BEGIN SELECT RAISE(FAIL, 'unexpected refresh'); END")?;
    assert_eq!(fixture.locate(&fixture.repo, query)?, root);
    db.execute_batch("DROP TRIGGER reject_insert")?;

    fixture.write("src/core.rs", b"copper")?;
    fixture.write("docs/ref.txt", b"nickel")?;
    fixture.write("notes.txt", b"quasar copper nickel cobalt iron titanium")?;
    fixture.commit(2)?;
    fixture.write("newest", b"unrelated")?;
    fixture.commit(3)?;
    let paths = fixture.locate(&fixture.repo, query)?;
    assert_eq!(paths[0].0, "docs/core.rs");
    let r = |rank: u8| 1.0 / (60.0 + f64::from(rank));
    for (path, expected) in [
        ("docs/core.rs", r(1) + r(1) + r(5)), // BM25, full path, recency.
        ("src/core.rs", r(2) + r(2)),         // Basename and recency.
        ("docs/ref.txt", r(3) + r(2)),        // Shared path term and recency.
        ("notes.txt", r(2) + r(2)),           // Weaker BM25 and recency.
        ("peer.bin", r(5) + r(1)),            // Recency and co-change only.
        ("newest", r(1)),                     // Most recent touch.
    ] {
        assert!(
            (score(&paths, path) - expected).abs() < 1e-9,
            "{path}: {paths:?}"
        );
    }
    let ties: Vec<_> = paths
        .iter()
        .filter(|(name, _)| name == "notes.txt" || name == "src/core.rs")
        .map(|(name, _)| name.as_str())
        .collect();
    assert_eq!(ties, ["notes.txt", "src/core.rs"]);
    fixture.git(&["switch", "--detach", "HEAD~2"], 3)?;
    assert_eq!(fixture.locate(&fixture.repo, query)?, root);
    let count: i64 = db.query_row("SELECT count(*) FROM file_fts", [], |row| row.get(0))?;
    assert_eq!(count, 1);
    Ok(())
}

#[test]
fn working_tree_edits_are_query_local_and_reverts_restore_scores() -> Result<()> {
    let fixture = Fixture::new()?;
    fixture.write("a", b"helium")?;
    fixture.write("b", b"neon")?;
    fixture.write(".gitignore", b"ignored\n")?;
    fixture.commit(1)?;
    let linked = fixture.repo.with_file_name("linked");
    fixture.git(&["worktree", "add", "--detach", "../linked"], 1)?;
    let clean = fixture.locate(&fixture.repo, "helium")?;
    fixture.write("a", b"neon")?;
    fs::remove_file(fixture.repo.join("b"))?;
    fixture.write("new", b"helium")?;
    fixture.write("ignored", b"helium")?;
    let dirty = fixture.locate(&fixture.repo, "helium")?;
    let r = 1.0 / 61.0;
    assert!((score(&dirty, "new") - r).abs() < 1e-9);
    assert!((score(&dirty, "a") - r).abs() < 1e-9);
    assert!(dirty.iter().all(|(p, _)| p != "b" && p != "ignored"));
    assert_eq!(fixture.locate(&linked, "helium")?, clean);
    fixture.git(&["restore", "a", "b"], 1)?;
    fs::remove_file(fixture.repo.join("new"))?;
    assert_eq!(fixture.locate(&fixture.repo, "helium")?, clean);
    Ok(())
}
