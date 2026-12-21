use std::{
    collections::BTreeSet,
    io::Write,
    process::{Command, Stdio},
};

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

fn git_bytes(path: &Path, args: &[&str], input: &[u8]) -> Result<Vec<u8>> {
    let mut child = Command::new("git")
        .current_dir(path)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    child.stdin.take().unwrap().write_all(input)?;
    let output = child.wait_with_output()?;
    ensure!(output.status.success(), "git {args:?} failed");
    Ok(output.stdout)
}

fn object(path: &Path, args: &[&str], input: &[u8]) -> Result<String> {
    Ok(String::from_utf8(git_bytes(path, args, input)?)?
        .trim_end()
        .to_owned())
}

/// Write a tree of files from raw names, so no name depends on the file system.
fn tree(path: &Path, files: &[(&[u8], &str)]) -> Result<String> {
    let mut input = Vec::new();
    for (name, contents) in files {
        let blob = object(path, &["hash-object", "-w", "--stdin"], contents.as_bytes())?;
        input.extend_from_slice(format!("100644 blob {blob}\t").as_bytes());
        input.extend_from_slice(name);
        input.push(0);
    }
    object(path, &["mktree", "-z"], &input)
}

/// Write a commit from its raw message and any extra headers.
fn commit(
    path: &Path,
    tree: &str,
    parents: &[&str],
    time: i64,
    headers: &str,
    message: &[u8],
) -> Result<String> {
    let mut raw = format!("tree {tree}\n");
    for parent in parents {
        raw += &format!("parent {parent}\n");
    }
    let person = format!("Test <test@example.invalid> {time} +0000");
    raw += &format!("author {person}\ncommitter {person}\n{headers}\n");
    let mut raw = raw.into_bytes();
    raw.extend_from_slice(message);
    object(
        path,
        &["hash-object", "-t", "commit", "-w", "--stdin"],
        &raw,
    )
}

fn nul_fields(raw: &[u8]) -> impl Iterator<Item = Vec<u8>> {
    raw.split(|b| *b == 0)
        .filter(|field| !field.is_empty())
        .map(<[u8]>::to_vec)
}

type Commits = BTreeSet<(String, i64, String)>;
type Parents = BTreeSet<(String, i64, String)>;
type Paths = BTreeSet<(String, Vec<u8>)>;
type Rows = (Commits, Parents, Paths);

fn rows(db: &Connection) -> Result<Rows> {
    let commits = db
        .prepare("SELECT hash, committed_at, message FROM commits")?
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?
        .collect::<rusqlite::Result<_>>()?;
    let parents = db
        .prepare("SELECT commit_hash, position, parent_hash FROM commit_parents")?
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?
        .collect::<rusqlite::Result<_>>()?;
    let paths = db
        .prepare("SELECT commit_hash, path FROM commit_paths")?
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
        .collect::<rusqlite::Result<_>>()?;
    Ok((commits, parents, paths))
}

/// Read the same rows one commit at a time from raw objects and plumbing.
fn reference(dir: &Path, repo: &Repository, tip: &str) -> Result<Rows> {
    let shallow = repo.shallow_roots()?;
    let (mut commits, mut parents, mut paths) = Rows::default();
    let mut seen = HashSet::new();
    let mut pending = vec![tip.to_owned()];
    while let Some(hash) = pending.pop() {
        if !seen.insert(hash.clone()) {
            continue;
        }
        let raw = git_bytes(dir, &["cat-file", "commit", &hash], b"")?;
        let end = raw.windows(2).position(|w| w == b"\n\n").unwrap();
        let headers = String::from_utf8_lossy(&raw[..end]);
        let mut own = Vec::new();
        let mut time = None;
        let mut encoded = false;
        for line in headers.lines() {
            if let Some(parent) = line.strip_prefix("parent ") {
                own.push(parent.to_owned());
            } else if let Some(committer) = line.strip_prefix("committer ") {
                time = Some(committer.rsplit(' ').nth(1).unwrap().parse()?);
            }
            encoded |= line.starts_with("encoding ");
        }
        let message = if encoded {
            let args = ["log", "-1", "-z", "--encoding=UTF-8", "--format=%B", &hash];
            let mut message = git_bytes(dir, &[&args[..], &["--no-patch"]].concat(), b"")?;
            assert_eq!(message.pop(), Some(0));
            message
        } else {
            raw[end + 2..].to_vec()
        };
        let message = String::from_utf8_lossy(&message).into_owned();
        commits.insert((hash.clone(), time.unwrap(), message));
        if shallow.contains(&hash) {
            own.clear();
        }
        let names = match own.first() {
            Some(base) => {
                let mut args = vec!["diff-tree", "-r", "--name-only", "--no-commit-id"];
                args.extend([
                    "--no-renames",
                    "--ignore-submodules=none",
                    "-z",
                    base,
                    &hash,
                ]);
                git_bytes(dir, &args, b"")?
            }
            None => git_bytes(dir, &["ls-tree", "-r", "-z", "--name-only", &hash], b"")?,
        };
        paths.extend(nul_fields(&names).map(|path| (hash.clone(), path)));
        for (position, parent) in (0..).zip(own) {
            parents.insert((hash.clone(), position, parent.clone()));
            pending.push(parent);
        }
    }
    Ok((commits, parents, paths))
}

fn assert_matches_reference(dir: &Path, tip: &str) -> Result<()> {
    let data = tempdir()?;
    let repo = Repository::open(dir)?;
    let mut db = open_at(&repo, data.path())?;
    mine(&mut db, &repo, tip)?;
    assert_eq!(rows(&db)?, reference(dir, &repo, tip)?);
    Ok(())
}

fn loose(dir: &Path, hash: &str) -> PathBuf {
    dir.join(".git/objects").join(&hash[..2]).join(&hash[2..])
}

/// A chain of commits that each rewrite one file, oldest first.
fn chain(dir: &Path, length: i64) -> Result<Vec<String>> {
    let mut hashes: Vec<String> = Vec::new();
    for n in 0..length {
        let files = tree(dir, &[(b"counter", &n.to_string())])?;
        let parents: Vec<_> = hashes.last().map(String::as_str).into_iter().collect();
        let hash = commit(dir, &files, &parents, 1000 + n, "", b"step\n")?;
        hashes.push(hash);
    }
    Ok(hashes)
}

#[test]
fn bulk_history_matches_single_commit_reads_for_merges() -> Result<()> {
    let fixture = tempdir()?;
    let dir = fixture.path();
    init(dir)?;
    let link = "160000,1111111111111111111111111111111111111111,module";
    git(dir, &["update-index", "--add", "--cacheinfo", link])?;
    git(dir, &["commit", "--amend", "-m", "Root with a submodule"])?;
    for (branch, file) in [("a", "a"), ("b", "b"), ("c", "c")] {
        git(dir, &["switch", "-c", branch, "main"])?;
        fs::create_dir(dir.join("dir"))?;
        fs::write(dir.join("dir").join(file), file)?;
        git(dir, &["add", "dir"])?;
        git(dir, &["commit", "-m", branch])?;
    }
    git(dir, &["switch", "main"])?;
    git(dir, &["mv", "one", "renamed"])?;
    git(dir, &["commit", "-m", "Rename one"])?;
    git(dir, &["commit", "--allow-empty", "-m", "Empty"])?;
    git(dir, &["merge", "a", "-m", "Merge a"])?;
    git(dir, &["merge", "-s", "ours", "b", "-m", "Discard b"])?;
    git(dir, &["switch", "-c", "octopus", "main~2"])?;
    git(dir, &["merge", "a", "c", "-m", "Merge a and c"])?;
    git(dir, &["merge", "main", "-m", "Merge main"])?;
    let octopus = git(dir, &["rev-list", "--parents", "-1", "HEAD^"])?;
    assert_eq!(octopus.split(' ').count(), 4);
    let head = git(dir, &["rev-parse", "HEAD"])?;
    assert_matches_reference(dir, &head)
}

#[test]
fn bulk_history_matches_single_commit_reads_for_unusual_names_and_messages() -> Result<()> {
    let fixture = tempdir()?;
    let dir = fixture.path();
    init(dir)?;
    let names: [&[u8]; 7] = [
        b"\nleading",
        b"-dash",
        b"in\nside\n",
        b"plain",
        b"quo\"ted 'name'",
        b"tab\tand space",
        b"\xff\xfe",
    ];
    let before: Vec<_> = names.iter().map(|name| (*name, "before")).collect();
    let mut tip = commit(dir, &tree(dir, &before)?, &[], 1, "", b"root\n")?;
    // Each name changes alone once, so it also appears as a first and only path.
    let mut files = before;
    for (time, index) in (2..).zip(0..names.len()) {
        files[index].1 = "after";
        tip = commit(dir, &tree(dir, &files)?, &[&tip], time, "", b"change\n")?;
    }
    let messages: [(&str, &[u8]); 7] = [
        ("encoding ISO-8859-1\n", b"caf\xe9\n"),
        ("", b"caf\xe9 undeclared\n"),
        ("", "caf\u{e9}\n".as_bytes()),
        ("", b""),
        ("", b"\n\n  leading blank lines\n\n\n"),
        ("", b"no final newline"),
        ("", b"subject\r\n\r\nbody\r\n"),
    ];
    for (n, (headers, message)) in (20..).zip(messages) {
        // Alternate commits with and without paths after each message.
        files[0].1 = if n % 2 == 0 { "even" } else { "odd" };
        tip = commit(dir, &tree(dir, &files)?, &[&tip], n, headers, message)?;
        tip = commit(dir, &tree(dir, &files)?, &[&tip], n, headers, message)?;
    }
    assert_matches_reference(dir, &tip)
}

#[test]
fn repository_settings_do_not_change_mined_history() -> Result<()> {
    let fixture = tempdir()?;
    let dir = fixture.path();
    init(dir)?;
    let hashes = chain(dir, 4)?;
    git(dir, &["config", "diff.orderFile", "missing-order-file"])?;
    git(dir, &["config", "log.showSignature", "true"])?;
    git(dir, &["config", "color.ui", "always"])?;
    fs::create_dir_all(dir.join(".git/info"))?;
    let graft = format!("{} {}\n", hashes[3], hashes[0]);
    fs::write(dir.join(".git/info/grafts"), graft)?;
    assert_matches_reference(dir, &hashes[3])
}

#[test]
fn moving_the_shallow_boundary_matches_a_fresh_read() -> Result<()> {
    let fixture = tempdir()?;
    let origin = fixture.path().join("origin");
    init(&origin)?;
    for n in 0..6 {
        fs::write(origin.join("one"), n.to_string())?;
        fs::write(origin.join(format!("file{n}")), "new")?;
        git(&origin, &["add", "."])?;
        git(&origin, &["commit", "-m", "Change one"])?;
        if n == 2 {
            git(&origin, &["branch", "side"])?;
        }
    }
    git(&origin, &["merge", "--no-ff", "side", "-m", "Up to date"])?;
    let url = format!("file://{}", origin.display());
    git(fixture.path(), &["clone", "--depth=2", &url, "clone"])?;
    let dir = fixture.path().join("clone");
    let repo = Repository::open(&dir)?;
    let mut db = open_at(&repo, &fixture.path().join("data"))?;
    let tip = repo.head()?;
    // Compare what the tip reaches. Commits outside a new boundary stay cached.
    let mut depths = Vec::new();
    for depth in ["2", "4", "3", "1", "100"] {
        git(&dir, &["fetch", "--depth", depth])?;
        mine(&mut db, &repo, &tip)?;
        let (commits, parents, paths) = reference(&dir, &repo, &tip)?;
        let reached: HashSet<_> = commits.iter().map(|c| c.0.clone()).collect();
        depths.push(reached.len());
        let mut actual = rows(&db)?;
        actual.0.retain(|row| reached.contains(&row.0));
        actual.1.retain(|row| reached.contains(&row.0));
        actual.2.retain(|row| reached.contains(&row.0));
        assert_eq!(actual, (commits, parents, paths), "depth {depth}");
        assert_eq!(reachable(&db, &tip)?.len(), reached.len());
    }
    assert_eq!(depths, [2, 4, 3, 1, 7]);
    Ok(())
}

#[test]
fn a_boundary_that_moves_during_the_read_restarts_mining() -> Result<()> {
    let fixture = tempdir()?;
    let dir = fixture.path().join("repo");
    init(&dir)?;
    let hashes = chain(&dir, 4)?;
    let repo = Repository::open(&dir)?;
    fs::write(
        repo.common_dir().join("shallow"),
        format!("{}\n", hashes[2]),
    )?;
    let mut db = open_at(&repo, &fixture.path().join("data"))?;
    let mut reads = 0;
    mine_with(&mut db, &repo, &hashes[3], || {
        reads += 1;
        if reads == 1 {
            Ok(HashSet::new()) // The boundary as it was before Git started.
        } else {
            repo.shallow_roots()
        }
    })?;
    assert_eq!(reads, 4);
    assert_eq!(rows(&db)?, reference(&dir, &repo, &hashes[3])?);
    let boundary: String = db.query_row("SELECT hash FROM shallow_roots", [], |r| r.get(0))?;
    assert_eq!(boundary, hashes[2]);
    Ok(())
}

#[test]
fn interrupted_mining_keeps_no_partial_history() -> Result<()> {
    let fixture = tempdir()?;
    let dir = fixture.path().join("repo");
    init(&dir)?;
    let hashes = chain(&dir, 6)?;
    let repo = Repository::open(&dir)?;
    let mut db = open_at(&repo, &fixture.path().join("data"))?;
    let hidden = fixture.path().join("hidden");
    fs::rename(loose(&dir, &hashes[1]), &hidden)?;
    assert!(mine(&mut db, &repo, &hashes[5]).is_err());
    assert_eq!(rows(&db)?, Rows::default());
    fs::rename(&hidden, loose(&dir, &hashes[1]))?;

    db.execute_batch(&format!(
        "CREATE TEMP TRIGGER fail BEFORE INSERT ON commits WHEN NEW.hash = '{}'
         BEGIN SELECT RAISE(ABORT, 'disk trouble'); END",
        hashes[2]
    ))?;
    let error = mine(&mut db, &repo, &hashes[5]).unwrap_err();
    assert!(format!("{error:#}").contains("disk trouble"));
    assert_eq!(rows(&db)?, Rows::default());
    db.execute_batch("DROP TRIGGER fail")?;

    mine(&mut db, &repo, &hashes[5])?;
    assert_eq!(rows(&db)?, reference(&dir, &repo, &hashes[5])?);
    Ok(())
}

#[test]
fn new_commits_are_mined_without_rereading_cached_history() -> Result<()> {
    let fixture = tempdir()?;
    let dir = fixture.path().join("repo");
    init(&dir)?;
    let hashes = chain(&dir, 8)?;
    let repo = Repository::open(&dir)?;
    let mut db = open_at(&repo, &fixture.path().join("data"))?;
    mine(&mut db, &repo, &hashes[6])?;
    // A read that went on into cached history would fail here.
    let hidden = fixture.path().join("hidden");
    fs::rename(loose(&dir, &hashes[2]), &hidden)?;
    mine(&mut db, &repo, &hashes[7])?;
    fs::rename(&hidden, loose(&dir, &hashes[2]))?;
    assert_eq!(rows(&db)?, reference(&dir, &repo, &hashes[7])?);
    Ok(())
}
