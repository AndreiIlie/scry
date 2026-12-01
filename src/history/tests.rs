use std::io::Write;

use super::*;
use serde_json::{Value, json};
use tempfile::NamedTempFile;

const A: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const B: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
const BEFORE: &str = "1970-01-01T00:00:01Z";
const AT_FIX: &str = "1970-01-01T00:00:02Z";
const AFTER: &str = "1970-01-01T00:00:03Z";

fn database() -> Result<Connection> {
    let db = Connection::open_in_memory()?;
    db.execute_batch(SCHEMA)?;
    Ok(db)
}

fn issue(id: &str, at: &str, title: &str) -> Value {
    json!({"kind": "issue", "id": id, "text_at": at, "title": title})
}

fn linked(mut row: Value, hash: &str) -> Value {
    row["fix_commit"] = json!(hash);
    row
}

fn load(db: &mut Connection, records: &[Value]) -> Result<()> {
    let mut file = NamedTempFile::new()?;
    for record in records {
        writeln!(file, "{record}")?;
    }
    import(db, file.path())
}

fn commit(hash: &str, message: &str) -> Commit {
    Commit {
        hash: hash.into(),
        parents: Vec::new(),
        committed_at: 2,
        message: message.into(),
    }
}

#[test]
fn import_updates_only_the_matching_instant_and_rolls_back_a_failed_file() -> Result<()> {
    let mut db = database()?;
    load(
        &mut db,
        &[
            issue("#1", BEFORE, "first"),
            issue("#1", "1970-01-01T00:00:01.1234567891Z", "second"),
            issue("#1", "1970-01-01T00:00:01.1234567892Z", "third"),
        ],
    )?;
    let updated = issue("#1", "1970-01-01T01:00:01.12345678920+01:00", "updated");
    load(&mut db, std::slice::from_ref(&updated))?;
    load(&mut db, &[updated])?;
    let error = load(
        &mut db,
        &[
            issue("#1", BEFORE, "would overwrite first"),
            issue("#1", "yesterday", "invalid"),
        ],
    )
    .unwrap_err();
    assert!(error.to_string().contains("line 2"));
    let titles = db
        .prepare("SELECT title FROM issue_history ORDER BY text_at, subsecond")?
        .query_map([], |row| row.get::<_, String>(0))?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    assert_eq!(titles, ["first", "second", "updated"]);
    Ok(())
}

#[test]
fn links_require_distinct_reachable_hashes_or_unique_complete_closing_references() -> Result<()> {
    let mut db = database()?;
    let mut shared_pr = issue("#42", BEFORE, "shared ID");
    shared_pr["kind"] = json!("pr");
    load(
        &mut db,
        &[
            linked(issue("#42", BEFORE, "explicit wins"), A),
            linked(issue("#42", AFTER, "later"), A),
            shared_pr,
            linked(
                issue("APP-7", BEFORE, "unique reference"),
                "cccccccccccccccccccccccccccccccccccccccc",
            ),
            issue("#4", BEFORE, "partial ID"),
            issue("#100", BEFORE, "bare mention"),
            issue("#19", BEFORE, "two closing commits"),
            linked(issue("#9", BEFORE, "conflict"), A),
            linked(issue("#9", AFTER, "conflict"), B),
            issue("#8", BEFORE, "only qualified ID was closed"),
            issue("ticket", BEFORE, "shorter ID"),
            issue("ticket 12", BEFORE, "longer ID"),
        ],
    )?;
    let commits = [
        commit(
            A,
            "Mention #100. Closes #19; fixes #9. Fixes repo/project#8. Closes ticket 12.",
        ),
        commit(B, "Fixes #42. RESOLVED APP-7, fixes APP-7. Closed #19"),
    ];
    let cases = resolve(&db, &commits)?;
    assert_eq!(cases.by_fix[A], ["explicit wins", "longer ID"]);
    assert_eq!(cases.by_fix[B], ["unique reference"]);
    assert_eq!(cases.missing_link, 4);
    assert_eq!(cases.ambiguous_link, 3);
    assert_eq!(cases.missing_pre_fix_text, 0);
    Ok(())
}

#[test]
fn closing_references_accept_colons_at_the_verb_and_after_a_complete_id() -> Result<()> {
    let mut db = database()?;
    load(
        &mut db,
        &[
            issue("#42", BEFORE, "empty search"),
            issue("#420", BEFORE, "another issue"),
            issue("#4", BEFORE, "shorter ID"),
        ],
    )?;
    let cases = resolve(
        &db,
        &[
            commit(A, "Fixes #42: empty search"),
            commit(B, "Closes:#420. Fixes #42:part and closes #4suffix"),
        ],
    )?;
    assert_eq!(cases.by_fix.get(A).unwrap(), &["empty search"]);
    assert_eq!(cases.by_fix.get(B).unwrap(), &["another issue"]);
    assert_eq!(cases.missing_link, 1);
    assert_eq!(cases.ambiguous_link, 0);
    Ok(())
}

#[test]
fn a_url_fragment_does_not_close_an_issue() -> Result<()> {
    let mut db = database()?;
    load(&mut db, &[issue("#42", BEFORE, "empty search")])?;
    let cases = resolve(
        &db,
        &[commit(A, "See https://support.example.invalid/fix#42")],
    )?;
    assert_eq!(cases.missing_link, 1);
    assert!(cases.by_fix.is_empty());
    Ok(())
}

#[test]
fn a_revert_can_close_another_issue_in_its_own_prose() -> Result<()> {
    let mut db = database()?;
    load(
        &mut db,
        &[
            issue("#42", BEFORE, "original"),
            issue("#8", BEFORE, "regression"),
        ],
    )?;
    for revert in [
        "Revert \"Fixes #42 by guarding empty input\"\n\nFixes #8 by restoring validation.",
        "Fixes #8 by restoring validation\n\nThis reverts commit aaaaaaa (Fixes #42 by guarding empty input, 2025-03-10).",
        "Restore validation\n\nThis reverts commit abcdef0 (Merge, 2025-03-12), reversing\nchanges made to aaaaaaa (Fixes #42 by guarding empty input, 2025-03-10).\n\nCloses:#8",
    ] {
        let cases = resolve(
            &db,
            &[
                commit(A, "Fixes #42 by guarding empty input"),
                commit(B, revert),
            ],
        )?;
        assert_eq!(cases.ambiguous_link, 0, "{revert}");
        assert_eq!(cases.by_fix[A], ["original"]);
        assert_eq!(cases.by_fix[B], ["regression"]);
    }
    Ok(())
}

#[test]
fn latest_strictly_pre_fix_wording_can_be_blank_or_body_only() -> Result<()> {
    let mut db = database()?;
    let mut body_only = issue("#1", "1970-01-01T00:00:01.9999999999Z", "");
    body_only["body"] = json!("pre-fix description");
    load(
        &mut db,
        &[
            issue("#1", BEFORE, "old description"),
            body_only,
            issue("#1", AT_FIX, "description at fix time"),
            linked(issue("#1", AFTER, "later fix link"), A),
            issue("#2", BEFORE, "old description"),
            linked(issue("#2", "1970-01-01T00:00:01.5Z", " \t"), A),
            linked(issue("#3", AT_FIX, "only simultaneous text"), A),
        ],
    )?;
    let cases = resolve(&db, &[commit(A, "change")])?;
    assert_eq!(cases.by_fix[A], ["pre-fix description"]);
    assert_eq!(cases.missing_pre_fix_text, 2);
    Ok(())
}
