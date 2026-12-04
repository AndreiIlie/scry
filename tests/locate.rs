mod common;

use std::fs;

use anyhow::Result;
use common::Fixture;

fn score(paths: &[(String, f64)], path: &str) -> f64 {
    paths.iter().find(|(p, _)| p == path).unwrap().1
}

#[test]
fn four_signals_share_ranks_and_follow_the_index_through_a_rewind() -> Result<()> {
    let fixture = Fixture::new()?;
    fixture.write("docs/core.rs", b"quasar")?;
    fixture.write("peer.bin", b"\0quasar")?;
    fixture.commit(1, "Record changes")?;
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
    fixture.commit(2, "Record changes")?;
    fixture.write("newest", b"unrelated")?;
    fixture.commit(3, "Record changes")?;
    let paths = fixture.locate(&fixture.repo, query)?;
    assert_eq!(paths[0].0, "docs/core.rs");
    let r = |rank: u8| 1.0 / (60.0 + f64::from(rank));
    for (path, expected) in [
        ("docs/core.rs", r(1) + r(1) + r(5) + 6.0 / 61.0), // BM25, full path, recency, lift.
        ("src/core.rs", r(2) + r(2) + 3.0 / 61.0),         // Basename, recency, half the lift.
        ("docs/ref.txt", r(3) + r(2)),                     // Shared path term and recency.
        ("notes.txt", r(2) + r(2)),                        // Weaker BM25 and recency.
        ("peer.bin", r(5) + r(1)),                         // Recency and co-change only.
        ("newest", r(1)),                                  // Most recent touch.
    ] {
        assert!(
            (score(&paths, path) - expected).abs() < 1e-9,
            "{path}: {paths:?}"
        );
    }
    fixture.git(&["switch", "--detach", "HEAD~2"], 3)?;
    assert_eq!(fixture.locate(&fixture.repo, query)?, root);
    let count: i64 = db.query_row("SELECT count(*) FROM file_fts", [], |row| row.get(0))?;
    assert_eq!(count, 1);
    Ok(())
}

#[test]
fn named_files_gain_untrained_votes_split_among_files_sharing_the_name() -> Result<()> {
    let f = Fixture::new()?;
    for (path, text) in [
        ("lib/alpha.txt", "one"),
        ("doc/alpha.txt", "two"),
        ("src/widget.rs", "three"),
        ("src/gauge.rs", "four"),
        ("ui/gauge.ts", "five"),
        ("build/Makefile", "six"),
        ("decoy", "seven"),
    ] {
        f.write(path, text.as_bytes())?;
    }
    f.commit(1, "Add files")?;
    f.write("decoy", b"eight")?;
    f.commit(2, "alpha repaired")?;

    // The decoy wins recency, co-change with the full-path match, and its past fix.
    let full = f.locate(&f.repo, "lib/alpha.txt")?;
    assert_eq!(full[0].0, "lib/alpha.txt");
    let r = |rank: u8| 1.0 / (60.0 + f64::from(rank));
    // Path, recency, then co-change with the leading path match, past fixes and the lift.
    for (query, path, expected) in [
        ("lib/alpha.txt", "lib/alpha.txt", r(1) + r(2) + 6.0 / 61.0),
        (
            "lib/alpha.txt",
            "doc/alpha.txt",
            r(2) + r(2) + r(1) + 3.0 / 61.0,
        ),
        ("lib/alpha.txt", "decoy", r(1) + r(1) + r(1)),
        ("alpha.txt", "doc/alpha.txt", r(1) + r(2) + 3.0 / 61.0),
        (
            "alpha.txt",
            "lib/alpha.txt",
            r(1) + r(2) + r(1) + 3.0 / 61.0,
        ),
        ("Widget::run", "src/widget.rs", r(1) + r(2) + 1.0 / 61.0),
        ("Gauge::read", "src/gauge.rs", r(1) + r(2) + 1.0 / 122.0),
        (
            "Gauge::read",
            "ui/gauge.ts",
            r(1) + r(2) + r(1) + 1.0 / 122.0,
        ),
        ("widget.py", "src/widget.rs", r(1) + r(2)), // A shared term, not the stem.
        ("the Makefile", "build/Makefile", r(1) + r(2) + 1.0 / 61.0),
    ] {
        let paths = f.locate(&f.repo, query)?;
        assert!(
            (score(&paths, path) - expected).abs() < 1e-9,
            "{query}, {path}: {paths:?}"
        );
    }
    // Equal scores rank by path.
    let ties: Vec<_> = full
        .iter()
        .filter(|(_, score)| (score - r(2) - r(1)).abs() < 1e-9)
        .map(|(name, _)| name.as_str())
        .collect();
    assert_eq!(
        ties,
        [
            "build/Makefile",
            "src/gauge.rs",
            "src/widget.rs",
            "ui/gauge.ts"
        ]
    );
    Ok(())
}

#[test]
fn working_tree_edits_are_query_local_and_reverts_restore_scores() -> Result<()> {
    let fixture = Fixture::new()?;
    fixture.write("a", b"helium")?;
    fixture.write("b", b"neon")?;
    fixture.write(".gitignore", b"ignored\n")?;
    fixture.commit(1, "Record changes")?;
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

#[test]
fn current_directory_prefix_preserves_the_full_path_match() -> Result<()> {
    let f = Fixture::new()?;
    f.write("docs/core.rs", b"alpha")?;
    f.commit(1, "Document alpha")?;
    f.write("src/core.rs", b"beta")?;
    f.commit(1, "Implement beta")?;
    let plain = f.locate(&f.repo, "src/core.rs")?;
    assert_eq!(plain[0].0, "src/core.rs");
    assert_eq!(f.locate(&f.repo, "./src/core.rs")?, plain);
    Ok(())
}

#[test]
fn offline_sparse_lookup_preserves_the_complete_index_until_expansion() -> Result<()> {
    let f = Fixture::new()?;
    f.git(&["config", "uploadpack.allowFilter", "true"], 1)?;
    f.write("src/main", b"iris")?;
    f.commit(1, "Initial parser")?;
    let root = f.git(&["rev-parse", "HEAD"], 1)?;
    f.write("docs/guide", b"nebula")?;
    f.commit(2, "Document the parser")?;
    f.write("src/main", b"iris syntax")?;
    f.commit(3, "Repair iris processing")?;
    let tip = f.git(&["rev-parse", "HEAD"], 3)?;
    let excluded = f.git(&["rev-parse", "HEAD:docs/guide"], 3)?;

    let remote = format!("file://{}", f.repo.display());
    let clone = f.repo.with_file_name("partial");
    let path = clone.to_str().unwrap();
    f.git(
        &[
            "clone",
            "--filter=blob:none",
            "--no-checkout",
            &remote,
            path,
        ],
        3,
    )?;
    let git = |args: &[&str]| {
        let mut command = vec!["-C", path];
        command.extend_from_slice(args);
        f.git(&command, 3)
    };
    git(&["sparse-checkout", "set", "--cone", "src"])?;
    git(&["checkout", "--detach", &root])?;
    git(&["checkout", "--detach", &tip])?;
    git(&["remote", "set-url", "origin", "../offline"])?;
    assert!(!clone.join("docs/guide").exists());
    assert!(git(&["--no-lazy-fetch", "cat-file", "-e", &excluded]).is_err());
    let cold = f.locate(&clone, "iris")?;
    assert_eq!(cold, [("src/main".to_owned(), 3.0 / 61.0)]);

    git(&["checkout", "--detach", &root])?;
    f.locate(&clone, "iris")?;
    let db = f.db()?;
    let indexed = || {
        db.query_row("SELECT revision FROM index_state", [], |r| {
            r.get::<_, String>(0)
        })
    };
    assert_eq!(indexed()?, root);

    git(&["checkout", "--detach", &tip])?;
    assert_eq!(f.locate(&clone, "iris")?, cold);
    assert_eq!(indexed()?, root);
    let cached: String = db.query_row("SELECT content FROM file_fts", [], |r| r.get(0))?;
    assert_eq!(cached, "iris");
    assert!(
        f.benchmark_output(&clone, &scry::semantic::DisabledEncoder)
            .unwrap_err()
            .to_string()
            .contains(&excluded)
    );

    git(&["remote", "set-url", "origin", &remote])?;
    git(&["sparse-checkout", "add", "docs"])?;
    git(&["remote", "set-url", "origin", "../offline"])?;
    assert_eq!(git(&["rev-parse", "HEAD"])?, tip);
    let paths = f.locate(&clone, "nebula")?;
    assert_eq!(paths[0].0, "docs/guide");
    assert_eq!(paths.len(), 2);
    assert_eq!(indexed()?, tip);
    assert!(
        f.benchmark_output(&clone, &scry::semantic::DisabledEncoder)?
            .contains("Git-message cases: 1")
    );
    Ok(())
}

#[test]
fn historical_changes_accumulate_on_working_tree_candidates() -> Result<()> {
    let f = Fixture::new()?;
    f.write("b", b"one")?;
    f.commit(4, "turbine turbine")?;
    f.write("c", b"two")?;
    f.commit(4, "turbine ballast")?;
    f.write("z", b"three")?;
    f.commit(4, "Closes #91")?;
    let once = f.locate(&f.repo, "turbine")?;
    assert!(score(&once, "b") > score(&once, "c"));
    assert!(score(&once, "c") > score(&once, "z"));

    f.write("c", b"four")?;
    f.commit(4, "turbine ballast")?;
    let twice = f.locate(&f.repo, "turbine")?;
    assert!(score(&twice, "c") > score(&twice, "b"));

    let before = f.locate(&f.repo, "isotope")?;
    let history = f.repo.with_file_name("history.jsonl");
    fs::write(
        &history,
        r##"{"kind":"pr","id":"#91","text_at":"2001-01-03T00:00:00Z","title":"","body":"isotope"}"##,
    )?;
    f.scry(&f.repo, &["import", history.to_str().unwrap()])?;
    let after = f.locate(&f.repo, "isotope")?;
    assert_eq!(after[0].0, "z");
    assert_eq!(score(&after, "z"), score(&before, "z") + 1.0 / 61.0);

    // Older importers update an existing snapshot even when its wording is identical.
    let db = f.db()?;
    db.execute("UPDATE issue_history SET body = body", [])?;
    let warm: bool = db.query_row("SELECT EXISTS(SELECT 1 FROM change_index_state)", [], |r| {
        r.get(0)
    })?;
    assert!(warm);
    db.execute("UPDATE issue_history SET body = ''", [])?;
    assert_eq!(f.locate(&f.repo, "isotope")?, before);

    fs::remove_file(f.repo.join("c"))?;
    let remaining = f.locate(&f.repo, "turbine")?;
    assert_eq!(remaining[0].0, "b");
    assert_eq!(score(&remaining, "b"), score(&twice, "c"));
    assert!(remaining.iter().all(|(path, _)| path != "c"));
    Ok(())
}

#[test]
fn live_change_index_is_reused_and_tracks_worktrees_and_shallow_boundaries() -> Result<()> {
    let f = Fixture::new()?;
    f.write("a", b"first")?;
    f.commit(1, "quartz")?;
    f.write("b", b"second")?;
    f.commit(2, "update")?;
    let boundary = f.git(&["rev-parse", "HEAD"], 2)?;
    f.write("b", b"third")?;
    f.commit(3, "opal")?;
    let full = f.locate(&f.repo, "quartz")?;
    assert_eq!(full[0].0, "a");

    let db = f.db()?;
    db.execute_batch(
        "CREATE TRIGGER reject_refresh BEFORE INSERT ON change_index_state
                      BEGIN SELECT RAISE(FAIL, 'unexpected historical refresh'); END",
    )?;
    assert_eq!(f.locate(&f.repo, "quartz")?, full);
    db.execute_batch("DROP TRIGGER reject_refresh")?;

    let tip = f.locate(&f.repo, "opal")?;
    assert_eq!(score(&tip, "b"), 2.0 / 61.0);
    f.git(&["worktree", "add", "--detach", "../linked", "HEAD~1"], 3)?;
    let ancestor = f.locate(&f.repo.with_file_name("linked"), "opal")?;
    assert_eq!(score(&ancestor, "b"), 1.0 / 61.0);
    assert_eq!(f.locate(&f.repo, "opal")?, tip);

    let shallow = f.repo.join(".git/shallow");
    fs::write(&shallow, format!("{boundary}\n"))?;
    assert_eq!(f.locate(&f.repo, "quartz")?[0].0, "b");
    fs::remove_file(shallow)?;
    assert_eq!(f.locate(&f.repo, "quartz")?, full);
    Ok(())
}
