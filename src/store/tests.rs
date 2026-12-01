use std::process::Command;

use super::*;
use anyhow::ensure;
use tempfile::tempdir;

fn git(path: &Path, args: &[&str]) -> Result<String> {
    let output = Command::new("git")
        .current_dir(path)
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
    Ok(String::from_utf8(output.stdout)?.trim_end().to_owned())
}

fn init(path: &Path) -> Result<()> {
    fs::create_dir_all(path)?;
    git(path, &["init", "-b", "main"])?;
    fs::write(path.join("one"), "first\n")?;
    git(path, &["add", "one"])?;
    git(path, &["commit", "-m", "Create one"])?;
    Ok(())
}

#[test]
fn repository_keys_separate_clones_and_share_linked_worktrees() -> Result<()> {
    let fixture = tempdir()?;
    let a = fixture.path().join("a/project");
    let b = fixture.path().join("b/project");
    let data = fixture.path().join("data");
    init(&a)?;
    init(&b)?;
    git(&a, &["worktree", "add", "--detach", "../linked"])?;
    let linked = a.with_file_name("linked");
    let db = open_at(&Repository::open(&a)?, &data)?;
    let separate = open_at(&Repository::open(&b)?, &data)?;
    let shared = open_at(&Repository::open(&linked)?, &data)?;
    assert_ne!(db.path(), separate.path());
    assert_eq!(db.path(), shared.path());
    assert!(Path::new(db.path().unwrap()).starts_with(data));
    Ok(())
}

#[test]
fn cached_ancestry_follows_the_pinned_branch_and_keeps_parent_order() -> Result<()> {
    let fixture = tempdir()?;
    let dir = fixture.path().join("repo");
    init(&dir)?;
    let repo = Repository::open(&dir)?;
    let mut db = open_at(&repo, &fixture.path().join("data"))?;
    let root = repo.head()?;
    git(&dir, &["switch", "-c", "side"])?;
    git(&dir, &["mv", "one", "renamed"])?;
    git(&dir, &["commit", "-m", "Rename one"])?;
    let side = repo.head()?;
    mine(&mut db, &repo, &side)?;
    let renamed = repo.changes(Some(&root), &side)?;
    assert_eq!(renamed.len(), 1);
    assert_eq!(renamed[0].old.as_ref().unwrap().path, b"one");
    assert_eq!(renamed[0].new.as_ref().unwrap().path, b"renamed");
    git(&dir, &["switch", "main"])?;
    fs::write(dir.join("file"), b"main")?;
    git(&dir, &["add", "file"])?;
    git(&dir, &["commit", "-m", "Add main file"])?;
    let main = repo.head()?;
    mine(&mut db, &repo, &main)?;
    let history = reachable(&db, &main)?;
    assert_eq!(history.len(), 2);
    assert!(history.iter().all(|commit| commit.hash != side));
    git(&dir, &["merge", "side", "-m", "Merge side"])?;
    let merged = repo.head()?;
    mine(&mut db, &repo, &merged)?;
    let history = reachable(&db, &merged)?;
    assert_eq!(history.len(), 4);
    let merge = history.iter().find(|c| c.hash == merged).unwrap();
    assert_eq!(merge.parents, [main, side]);
    assert_eq!(merge.message, "Merge side\n");
    let touched = db
        .prepare("SELECT path FROM commit_paths WHERE commit_hash = ? ORDER BY path")?
        .query_map([&merged], |r| r.get::<_, Vec<u8>>(0))?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    assert_eq!(touched, [b"one".as_slice(), b"renamed"]);
    let mut blobs = Vec::new();
    repo.read_blobs(repo.tree(&root)?.iter(), |_, contents| {
        blobs.push(contents.context("missing fixture blob")?.to_vec());
        Ok(())
    })?;
    assert_eq!(blobs, [b"first\n"]);
    // Even the Git objects can go offline once this ancestry has been mined.
    fs::rename(dir.join(".git"), dir.join("offline"))?;
    let before = db.total_changes();
    mine(&mut db, &repo, &merged)?;
    assert_eq!(db.total_changes(), before);
    Ok(())
}

#[test]
fn another_branch_can_deepen_while_the_selected_tip_stays_cached() -> Result<()> {
    let fixture = tempdir()?;
    let dir = fixture.path().join("repo");
    init(&dir)?;
    let repo = Repository::open(&dir)?;
    let mut db = open_at(&repo, &fixture.path().join("data"))?;
    let main = repo.head()?;
    git(&dir, &["switch", "-c", "maintenance"])?;
    git(&dir, &["commit", "--allow-empty", "-m", "Maintain parser"])?;
    let boundary = repo.head()?;
    git(&dir, &["commit", "--allow-empty", "-m", "Repair parser"])?;
    let maintenance = repo.head()?;
    let shallow = repo.common_dir().join("shallow");
    fs::write(&shallow, format!("{boundary}\n"))?;
    mine(&mut db, &repo, &maintenance)?;
    mine(&mut db, &repo, &main)?;
    assert_eq!(reachable(&db, &maintenance)?.len(), 2);

    fs::remove_file(shallow)?;
    mine(&mut db, &repo, &main)?;
    let boundaries: i64 = db.query_row("SELECT count(*) FROM shallow_roots", [], |r| r.get(0))?;
    assert_eq!(boundaries, 0);
    let writes = db.total_changes();
    mine(&mut db, &repo, &main)?;
    assert_eq!(db.total_changes(), writes);
    mine(&mut db, &repo, &maintenance)?;
    assert_eq!(reachable(&db, &maintenance)?.len(), 3);
    Ok(())
}

#[test]
fn working_tree_reads_disk_contents_without_refreshing_the_git_index() -> Result<()> {
    let fixture = tempdir()?;
    let dir = fixture.path();
    init(dir)?;
    fs::write(dir.join("one"), b"staged")?;
    git(dir, &["add", "one"])?;
    fs::write(dir.join("one"), b"unstaged")?;
    fs::write(dir.join("new"), b"new")?;
    fs::write(dir.join(".git/info/exclude"), b"ignored\n")?;
    fs::write(dir.join("ignored"), b"ignored")?;
    let repo = Repository::open(dir)?;
    let head = repo.head()?;
    let index = fs::read(dir.join(".git/index"))?;
    let overlay = repo.worktree_changes(&head)?;
    assert_eq!(overlay.len(), 2);
    assert_eq!(
        overlay[b"one".as_slice()].as_deref(),
        Some(b"unstaged".as_slice())
    );
    assert_eq!(
        overlay[b"new".as_slice()].as_deref(),
        Some(b"new".as_slice())
    );
    fs::remove_file(dir.join("one"))?;
    assert_eq!(repo.worktree_changes(&head)?[b"one".as_slice()], None);
    assert_eq!(fs::read(dir.join(".git/index"))?, index);
    Ok(())
}
