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
