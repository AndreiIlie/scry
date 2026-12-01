mod common;

use std::fs;

use anyhow::Result;
use common::Fixture;
use serde_json::{Value, json};

impl Fixture {
    fn benchmark(&self) -> Result<String> {
        self.benchmark_output(&self.repo, &scry::semantic::DisabledEncoder)
    }

    fn import(&self, rows: &[Value]) -> Result<()> {
        let path = self.repo.with_file_name("history.jsonl");
        fs::write(
            &path,
            rows.iter()
                .map(Value::to_string)
                .collect::<Vec<_>>()
                .join("\n"),
        )?;
        self.scry(&self.repo, &["import", path.to_str().unwrap()])?;
        Ok(())
    }

    fn head(&self) -> Result<String> {
        self.git(&["rev-parse", "HEAD"], 1)
    }
}

fn snapshot(id: &str, day: u8, title: &str, fix: &str) -> Value {
    json!({"kind":"issue", "id":id, "text_at":format!("2001-01-{day:02}T00:00:00Z"),
           "title":title, "fix_commit":fix})
}

fn field<'a>(report: &'a str, name: &str) -> &'a str {
    report
        .lines()
        .filter_map(|line| line.trim().split_once(": "))
        .find(|(key, _)| *key == name)
        .unwrap_or_else(|| panic!("missing {name} in {report}"))
        .1
}

fn assert_counts(report: &str, expected: &[(&str, usize)]) {
    for &(key, value) in expected {
        assert_eq!(field(report, key), value.to_string(), "{report}");
    }
}

// Independently score the clean checkout's locate output for this fix's three parent paths.
fn clean_metrics(ranked: &[(String, f64)]) -> [f64; 3] {
    let labels = ["p11", "p06", "p09"];
    let hits: Vec<_> = ranked
        .iter()
        .enumerate()
        .filter(|(_, (path, _))| labels.contains(&path.as_str()))
        .map(|(i, _)| i + 1)
        .collect();
    [
        hits.iter().filter(|&&i| i <= 5).count() as f64 / 3.0,
        hits.len() as f64 / 3.0,
        1.0 / hits[0] as f64,
    ]
}

fn assert_metrics(report: &str, expected: [f64; 3]) {
    for (name, value) in ["Recall@5", "Recall@10", "MRR"].into_iter().zip(expected) {
        assert_eq!(field(report, name), format!("{value:.6}"), "{report}");
    }
}

#[test]
fn dirty_future_and_backdated_history_preserve_clean_parent_scores() -> Result<()> {
    let f = Fixture::new()?;
    for n in 0..12 {
        let name = format!("p{n:02}");
        let term = match n {
            0..=3 | 6 | 9 => "iris",
            5 | 7 => "amber",
            _ => "",
        };
        f.write(&name, format!("{name} {term}").as_bytes())?;
    }
    f.commit(1, "Initial files")?;
    f.write("p04", b"p04 edit")?;
    f.commit(4, "update")?;
    let message = "repair\n\nRelated-to: p11";
    let clean_git = clean_metrics(&f.locate(&f.repo, message)?);
    let imported_query = "iris amber";
    let clean_import = clean_metrics(&f.locate(&f.repo, imported_query)?);
    assert_ne!(clean_git, clean_import);
    assert_ne!(clean_git, clean_metrics(&f.locate(&f.repo, "repair")?));

    f.git(&["mv", "p11", "renamed"], 8)?;
    fs::remove_file(f.repo.join("p06"))?;
    f.write("p09", b"changed")?;
    f.write("addition", b"new file")?;
    f.commit(8, message)?;
    let fix = f.head()?;
    // The descendant predates the fix and its parent. It changes co-touches and
    // reverses the relative document frequencies for the imported query.
    f.write("p00", b"unrelated")?;
    f.write("p09", b"iris")?;
    for n in 0..8 {
        f.write(&format!("later{n}"), b"amber")?;
    }
    f.commit(3, "fix")?;
    // Sorted first, this add-only case warms the scratch index past the fix.
    f.write("extra", b"later")?;
    f.commit(2, "Include an example")?;
    let head = f.head()?;
    f.write("p09", b"amber amber amber")?;
    f.write("dirty", b"iris p11")?;
    f.locate(&f.repo, imported_query)?;

    let git = f.benchmark()?;
    assert_counts(
        &git,
        &[
            ("Git-message cases", 1),
            ("Imported cases", 0),
            ("Added paths", 2),
        ],
    );
    assert_metrics(&git, clean_git);

    f.import(&[
        snapshot("#8", 2, imported_query, &fix),
        snapshot("#8", 9, "p11", &fix),
    ])?;
    let imported = f.benchmark()?;
    assert_counts(
        &imported,
        &[
            ("Imported cases", 1),
            ("Git-message cases", 0),
            ("Added paths", 2),
        ],
    );
    assert_metrics(&imported, clean_import);

    f.import(&[snapshot("#9", 3, "p11", &fix)])?;
    let both = f.benchmark()?;
    assert_counts(
        &both,
        &[
            ("Imported cases", 2),
            ("Git-message cases", 0),
            ("Added paths", 3),
        ],
    );
    assert_metrics(
        &both,
        std::array::from_fn(|i| (clean_git[i] + clean_import[i]) / 2.0),
    );

    f.import(&[snapshot("#8", 7, " ", &fix)])?;
    let remaining = f.benchmark()?;
    assert_counts(
        &remaining,
        &[
            ("missing pre-fix text", 1),
            ("Imported cases", 1),
            ("Git-message cases", 0),
        ],
    );
    assert_metrics(&remaining, clean_git);
    f.import(&[snapshot("#9", 7, "", &fix)])?;
    let blank = f.benchmark()?;
    assert_counts(
        &blank,
        &[
            ("missing pre-fix text", 2),
            ("Git-message cases", 1),
            ("Imported cases", 0),
        ],
    );
    assert_metrics(&blank, clean_git);
    let revision: String = f
        .db()?
        .query_row("SELECT revision FROM index_state", [], |row| row.get(0))?;
    assert_eq!(revision, head);
    Ok(())
}

#[test]
fn review_fields_in_an_empty_subject_are_trivial() -> Result<()> {
    let f = Fixture::new()?;
    f.write("parser", b"initial")?;
    f.commit(1, "Initial parser")?;
    for (day, message) in [
        (2, "Reviewed-by: A Reviewer"),
        (3, "Signed-off-by: Author\nReviewed-by: A Reviewer"),
        (
            4,
            "Change-Id: I42\nTested-by: Tester\n <test@example.invalid>",
        ),
    ] {
        f.write("parser", &[day])?;
        f.commit(day, message)?;
    }
    assert_counts(
        &f.benchmark()?,
        &[("Git-message cases", 0), ("trivial commit message", 3)],
    );
    let cc = "Cc: Reader <reader@example.invalid>";
    let reviewed = "Reviewed-by: A Reviewer <reviewer@example.invalid>";
    let change_id = "Change-Id: I0123456789abcdef0123456789abcdef01234567";
    let mut scores = Vec::new();
    for (day, trailers) in [
        (5, &[cc, reviewed][..]),
        (6, &[reviewed, cc]),
        (7, &[change_id]),
        (8, &[cc]),
    ] {
        f.write("parser", &[day])?;
        let mut args = vec!["commit", "-a", "--allow-empty-message", "-m", ""];
        for trailer in trailers {
            args.extend(["--trailer", trailer]);
        }
        f.git(&args, day)?;
        scores.push(field(&f.benchmark()?, "Git-message cases").parse::<usize>()?);
    }
    assert_eq!(scores, [0, 0, 0, 0]);
    for (day, message) in [
        (9, "parser: handle empty input\n\nReviewed-by: A Reviewer"),
        (10, "order-by: handle null values"),
        (
            11,
            "group-by: retain null groups\n\nReviewed-by: A Reviewer",
        ),
    ] {
        f.write("parser", &[day])?;
        f.commit(day, message)?;
    }
    assert_counts(
        &f.benchmark()?,
        &[("Git-message cases", 3), ("trivial commit message", 7)],
    );
    Ok(())
}

#[test]
fn closing_references_and_signoffs_leave_only_the_query_prose() -> Result<()> {
    let f = Fixture::new()?;
    f.write("parser", b"initial")?;
    f.commit(1, "Initial parser")?;
    let signoff = "Signed-off-by: Test <test@example.invalid>";
    for (day, message) in [
        (2, format!("{signoff}\nFixes: #42")),
        (3, format!("Closes #43\n{signoff}")),
        (4, format!("{signoff}\nFixes: #44 by handling empty input")),
    ] {
        f.write("parser", &[day])?;
        f.commit(day, &message)?;
    }
    assert_counts(
        &f.benchmark()?,
        &[("Git-message cases", 1), ("trivial commit message", 2)],
    );
    f.import(&[
        json!({"kind":"issue", "id":"#42", "text_at":"2001-01-01T00:00:00Z",
                      "title":"Unexpected empty input"}),
    ])?;
    assert_counts(
        &f.benchmark()?,
        &[
            ("Imported cases", 1),
            ("Git-message cases", 1),
            ("trivial commit message", 1),
        ],
    );
    Ok(())
}

#[test]
fn a_review_field_in_the_body_contributes_query_prose() -> Result<()> {
    let f = Fixture::new()?;
    let review = "Reviewed-by: preserve accents when rendering reviewer names";
    f.write("names", b"initial")?;
    f.commit(1, "Initial names")?;
    f.write("names", b"accented names")?;
    f.commit(2, &format!("fix\n\n{review}\n\nFixes #42"))?;
    assert_counts(
        &f.benchmark()?,
        &[("Git-message cases", 1), ("Skipped cases", 1)],
    );

    f.write("names", b"more names")?;
    f.commit(3, &format!("fix\n\nFixes #43\n\n{review}"))?;
    assert_counts(
        &f.benchmark()?,
        &[
            ("Git-message cases", 1),
            ("trivial commit message", 1),
            ("no first parent", 1),
        ],
    );
    Ok(())
}

#[test]
fn first_hit_beyond_ten_contributes_only_to_reciprocal_rank() -> Result<()> {
    let f = Fixture::new()?;
    for n in 0..12 {
        f.write(&format!("p{n:02}"), b"same content")?;
    }
    f.commit(1, "Initial files")?;
    f.write("p11", b"changed")?;
    f.commit(2, "Repair timeout")?;
    assert_metrics(&f.benchmark()?, [0.0, 0.0, 1.0 / 12.0]);
    Ok(())
}

#[test]
fn git_filters_count_renames_once_and_apply_only_to_fallback_cases() -> Result<()> {
    let f = Fixture::new()?;
    for n in 0..31 {
        f.write(&format!("f{n}"), format!("original {n}").as_bytes())?;
    }
    f.commit(1, "Initial files")?;
    let root = f.benchmark()?;
    assert_counts(&root, &[("Scored cases", 0), ("no first parent", 1)]);
    for name in ["MRR", "Recall@5", "Recall@10"] {
        assert_eq!(field(&root, name), "unavailable");
    }
    f.git(&["mv", "f0", "renamed"], 2)?;
    for n in 1..30 {
        f.write(&format!("f{n}"), b"small change")?;
    }
    f.commit(2, "Tighten the parser")?;
    for n in 1..31 {
        f.write(&format!("f{n}"), b"wide change")?;
    }
    f.write("renamed", b"wide change")?;
    f.commit(3, "Update the parser")?;
    let wide = f.head()?;

    f.git(&["switch", "-c", "side"], 4)?;
    f.write("f30", b"side change")?;
    f.commit(4, "fix\n\nSigned-off-by: Example <example@example.invalid>")?;
    let trivial = f.head()?;
    f.git(&["switch", "main"], 4)?;
    for message in ["Closes:#42", "Closes owner/repo#42", "Resolves KEY-42"] {
        f.write("f1", message.as_bytes())?;
        f.commit(5, message)?;
    }
    f.write("f1", b"signed change")?;
    f.git(&["add", "f1"], 5)?;
    f.git(&["commit", "-s", "--allow-empty-message", "-m", ""], 5)?;
    f.git(&["merge", "side", "-m", "Merge parser work"], 6)?;
    let merge = f.head()?;
    f.write("fresh", b"entirely new")?;
    f.commit(7, "Add a file")?;

    let git = f.benchmark()?;
    assert_counts(
        &git,
        &[
            ("Git-message cases", 1),
            ("Imported cases", 0),
            ("more than 30 changed files", 1),
            ("merge commit", 1),
            ("trivial commit message", 5),
            ("no eligible parent paths", 1),
            ("Added paths", 1),
        ],
    );
    f.import(&[
        snapshot("#1", 1, "parser", &wide),
        snapshot("#2", 1, "parser", &merge),
        snapshot("#3", 1, "parser", &trivial),
        json!({"kind":"issue", "id":"#42", "text_at":"2001-01-01T00:00:00Z", "title":"parser"}),
    ])?;
    let imported = f.benchmark()?;
    assert_counts(
        &imported,
        &[
            ("Imported cases", 4),
            ("Git-message cases", 1),
            ("Scored cases", 5),
            ("trivial commit message", 3),
            ("Skipped cases", 5),
        ],
    );
    Ok(())
}

#[test]
fn past_change_lookup_uses_the_parent_corpus_and_strict_link_cutoff() -> Result<()> {
    let f = Fixture::new()?;
    let query = "ochre teal";
    for (path, message) in [
        ("base", "initial"),
        ("a", "ochre"),
        ("b", "teal"),
        ("x", "ochre"),
        ("c", "update"),
    ] {
        f.write(path, b"plain")?;
        f.commit(4, message)?;
    }
    let historical = f.git(&["rev-parse", "HEAD~3"], 4)?;
    let parent = f.head()?;
    let rank_of_a = || -> Result<usize> {
        Ok(f.locate(&f.repo, query)?
            .iter()
            .position(|(name, _)| name == "a")
            .unwrap()
            + 1)
    };
    let clean_rank = rank_of_a()?;
    assert_eq!(clean_rank, 2);

    f.write("a", b"repaired")?;
    f.commit(8, query)?;
    // These descendants reverse the terms' relative frequencies. The last one's
    // earlier timestamp warms the ranker's index past the target before the rewind.
    for n in 0..3 {
        f.write(&format!("extra{n}"), b"plain")?;
        f.commit(2, "teal")?;
    }
    let tip = f.head()?;
    let mut link = snapshot("#42", 8, "edited after the historical fix", &historical);
    f.import(&[
        json!({"kind":"issue","id":"#42","text_at":"2001-01-03T00:00:00Z","title":"teal"}),
        link.clone(),
        snapshot("#42", 9, "later wording", &historical),
    ])?;
    let report = f.benchmark()?;
    assert_counts(&report, &[("Scored cases", 1)]);
    assert_metrics(&report, [1.0, 1.0, 1.0 / clean_rank as f64]);

    // At the parent, unrestricted link metadata supplies the positive control.
    f.git(&["switch", "--detach", &parent], 8)?;
    let linked_rank = rank_of_a()?;
    assert_eq!(linked_rank, 1);
    f.git(&["switch", "--detach", &tip], 8)?;
    link["text_at"] = json!("2001-01-07T23:59:59.999999999Z");
    f.import(&[link])?;
    let report = f.benchmark()?;
    assert_counts(&report, &[("Scored cases", 1)]);
    assert_metrics(&report, [1.0, 1.0, 1.0 / linked_rank as f64]);
    Ok(())
}

#[test]
fn past_wording_is_cut_off_even_when_the_link_is_already_known() -> Result<()> {
    let f = Fixture::new()?;
    f.write("a", b"first")?;
    f.commit(12, "initial")?;
    f.write("b", b"second")?;
    f.commit(12, "update")?;
    let historical = f.head()?;
    f.write("b", b"repaired")?;
    f.commit(8, "quartz")?;

    f.import(&[
        snapshot("#12", 3, "other symptom", &historical),
        snapshot("#12", 9, "quartz", &historical),
    ])?;
    let report = f.benchmark()?;
    assert_counts(&report, &[("Scored cases", 1)]);
    assert_metrics(&report, [1.0, 1.0, 0.5]);

    f.import(&[snapshot("#12", 7, "quartz", &historical)])?;
    assert_metrics(&f.benchmark()?, [1.0, 1.0, 1.0]);
    Ok(())
}
