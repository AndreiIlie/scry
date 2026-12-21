mod common;

use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::{Condvar, Mutex},
    thread,
    time::Duration,
};

use anyhow::{Context, Result, bail, ensure};
use common::Fixture;
use ndarray::{Array2, array};
use rusqlite::Connection;
use scry::{git::Repository, semantic::SemanticEncoder, store};

struct Gate {
    parties: usize,
    state: Mutex<(usize, bool, bool)>, // arrived, released, aborted
    ready: Condvar,
}

impl Gate {
    fn new(parties: usize) -> Self {
        Self {
            parties,
            state: Mutex::new((0, false, false)),
            ready: Condvar::new(),
        }
    }

    fn wait(&self, timeout: Duration) -> Result<()> {
        let mut state = self.state.lock().unwrap();
        let (arrived, released, aborted) = &mut *state;
        if *released {
            return Ok(());
        }
        ensure!(!*aborted, "lookup gate was aborted");
        *arrived += 1;
        if *arrived == self.parties {
            *released = true;
            self.ready.notify_all();
            return Ok(());
        }
        let (mut state, _) = self
            .ready
            .wait_timeout_while(state, timeout, |(_, released, aborted)| {
                !*released && !*aborted
            })
            .unwrap();
        let (arrived, released, aborted) = &mut *state;
        if *released {
            return Ok(());
        }
        *aborted = true;
        self.ready.notify_all();
        bail!(
            "lookup gate closed after {arrived} of {} arrivals",
            self.parties
        )
    }

    fn abort(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let (_, released, aborted) = &mut *state;
        if !*released {
            *aborted = true;
            self.ready.notify_all();
        }
    }
}

struct AbortOnDrop<'a>(&'a Gate);

impl Drop for AbortOnDrop<'_> {
    fn drop(&mut self) {
        self.0.abort();
    }
}

#[derive(Default)]
struct FakeEncoder {
    documents: Mutex<BTreeMap<String, usize>>,
    writer_probe: Option<PathBuf>,
    first_lookups: Option<Gate>,
}

impl FakeEncoder {
    fn probe(&self) -> Result<()> {
        if let Some(path) = &self.writer_probe {
            let other = Connection::open(path)?;
            other.busy_timeout(Duration::ZERO)?;
            other.execute_batch(
                "BEGIN IMMEDIATE; UPDATE commits SET message = message WHERE 0; ROLLBACK",
            )?;
        }
        Ok(())
    }

    fn counts(&self) -> BTreeMap<String, usize> {
        self.documents.lock().unwrap().clone()
    }
}

impl SemanticEncoder for FakeEncoder {
    fn model_key(&self) -> Option<&str> {
        Some("fixture-model")
    }

    fn encode_query(&self, query: &str) -> Result<Array2<f32>> {
        self.probe()?;
        if let Some(ready) = &self.first_lookups {
            ready.wait(Duration::from_secs(5))?;
        }
        if query == "empty embedding" {
            return Ok(Array2::zeros((0, 2)));
        }
        Ok(array![[1., 0.], [0., 1.]])
    }

    fn encode_documents(&self, texts: &[&str]) -> Result<Vec<Array2<f32>>> {
        self.probe()?;
        assert!((1..=64).contains(&texts.len()));
        let mut counts = self.documents.lock().unwrap();
        Ok(texts
            .iter()
            .map(|text| {
                *counts.entry((*text).to_owned()).or_default() += 1;
                let (_, body) = text.split_once("\n\n").unwrap();
                let strength = if body.contains("paired") {
                    4.
                } else if body.contains("mild") {
                    2.
                } else {
                    1.
                };
                array![[strength, 0.], [0., strength]]
            })
            .collect())
    }
}

fn db_path(f: &Fixture, repo: &Path, name: &str) -> Result<PathBuf> {
    Ok(store::repo_data_dir(&Repository::open(repo)?, &f.data_root())?.join(name))
}

#[test]
fn semantic_vote_uses_best_chunk_competition_ties_and_the_lexical_seed() -> Result<()> {
    let f = Fixture::new()?;
    f.write("anchor", b"elsewhere")?;
    f.write("peer.bin", &[0])?;
    f.commit(1, "initial")?;
    f.write("x.rs", b"fn paired() {}")?;
    f.write("y.py", b"def paired(): pass")?;
    // Summing these mildly matching chunks would put this file ahead of both strong matches.
    let long = (0..100)
        .map(|i| format!("mild {i} {}\n\n", "w".repeat(1150)))
        .collect::<String>();
    f.write("many.txt", long.as_bytes())?;
    f.commit(1, "update")?;
    let enc = FakeEncoder::default();
    for query in ["symptom", "anchor"] {
        let baseline = BTreeMap::from_iter(f.locate(&f.repo, query)?);
        let ranked = f.locate_with_encoder(&f.repo, query, &enc)?;
        if query == "symptom" {
            assert_eq!(ranked[0].0, "x.rs");
            assert_eq!(ranked[1].0, "y.py");
        }
        for (path, actual) in ranked {
            let vote = match path.as_str() {
                "x.rs" | "y.py" => 1. / 61.,
                "many.txt" => 1. / 63.,
                "anchor" => 1. / 64.,
                "peer.bin" => 0.,
                _ => unreachable!(),
            };
            assert!(
                (actual - (baseline[&path] + vote)).abs() < 1e-14,
                "{query} {path} {actual}"
            );
        }
    }
    let counts = enc.counts();
    assert!(
        counts
            .keys()
            .filter(|s| s.starts_with("File: many.txt\n"))
            .count()
            > 64
    );
    assert!(counts.values().all(|n| *n == 1));
    Ok(())
}

#[test]
fn committed_vectors_follow_blob_and_path_across_worktrees_and_rewinds() -> Result<()> {
    let f = Fixture::new()?;
    f.write("one", b"original")?;
    f.write("two", b"paired")?;
    for (name, body) in [
        ("binary", &b"x\0y"[..]),
        ("invalid", &[0xff]),
        ("blank", b" \n"),
    ] {
        f.write(name, body)?;
    }
    f.commit(1, "initial")?;
    let root = f.git(&["rev-parse", "HEAD"], 1)?;
    let enc = FakeEncoder {
        writer_probe: Some(db_path(&f, &f.repo, "scry.sqlite3")?),
        ..Default::default()
    };
    let locate = |repo: &Path| f.locate_with_encoder(repo, "symptom", &enc);
    let semantic = db_path(&f, &f.repo, "semantic.sqlite3")?;
    for query in ["  ", "empty embedding"] {
        assert_eq!(
            f.locate_with_encoder(&f.repo, query, &enc)?,
            f.locate(&f.repo, query)?
        );
        assert!(enc.counts().is_empty());
        assert!(!semantic.exists());
    }
    let clean = locate(&f.repo)?;
    assert_eq!(locate(&f.repo)?, clean);
    let db = Connection::open(semantic)?;
    let count = || {
        db.query_row("SELECT count(*) FROM semantic_files", [], |row| {
            row.get::<_, i64>(0)
        })
    };
    assert_eq!(count()?, 5);
    assert_eq!(
        db.query_row(
            "SELECT count(*) FROM semantic_files WHERE chunks = X'00000000'",
            [],
            |r| r.get::<_, i64>(0)
        )?,
        3
    );
    f.git(&["worktree", "add", "--detach", "../linked"], 1)?;
    let linked = f.repo.with_file_name("linked");
    f.git(&["mv", "one", "renamed"], 2)?;
    f.write("two", b"mild")?;
    f.commit(2, "update")?;
    locate(&f.repo)?;
    assert_eq!(count()?, 7);
    let cached = enc.counts();
    assert_eq!(cached.len(), 4);
    assert!(cached.values().all(|n| *n == 1));
    assert!(
        cached
            .keys()
            .any(|s| s.starts_with("File: renamed\n") && s.ends_with("original"))
    );
    assert_eq!(locate(&linked)?, clean);
    f.git(&["switch", "--detach", &root], 2)?;
    assert_eq!(locate(&f.repo)?, clean);
    assert_eq!(enc.counts(), cached);

    f.write("one", b"paired dirty")?;
    fs::remove_file(f.repo.join("two"))?;
    f.write("untracked", b"mild temporary")?;
    let dirty = BTreeMap::from_iter(locate(&f.repo)?);
    assert_eq!(dirty["one"], 2. / 61.);
    assert_eq!(dirty["untracked"], 1. / 62.);
    assert_eq!(
        BTreeMap::from_iter(f.locate(&f.repo, "symptom")?)["untracked"],
        0.
    );
    assert!(!dirty.contains_key("two"));
    assert_eq!(count()?, 9); // The two edits are stored beside the committed files.
    assert_eq!(locate(&linked)?, clean);
    assert_eq!(enc.counts().len(), cached.len() + 2);
    // Inspect the lexical cache too: its committed snapshot survived the dirty lookup.
    assert_eq!(
        f.db()?
            .query_row("SELECT count(*) FROM files WHERE blob IS NULL", [], |r| {
                r.get::<_, i64>(0)
            })?,
        0
    );
    Ok(())
}

#[test]
fn linked_worktrees_can_open_a_fresh_cache_together() -> Result<()> {
    let f = Fixture::new()?;
    f.write("app.rs", b"fn paired() {}")?;
    f.commit(1, "initial")?;
    f.git(&["worktree", "add", "--detach", "../linked"], 1)?;
    let repos = [
        Repository::open(&f.repo)?,
        Repository::open(&f.repo.with_file_name("linked"))?,
    ];
    let root = f.data_root();
    let lookup = |repo: &Repository, root: &Path, enc: &FakeEncoder| -> Result<()> {
        let mut out = Vec::new();
        scry::run_locate(repo, root, "symptom", enc, &mut out)?;
        assert_eq!(String::from_utf8(out)?, format!("{}\tapp.rs\n", 2. / 61.));
        Ok(())
    };

    // Reserve the writer slot in DELETE mode. A connection switching to WAL must
    // upgrade its read transaction, which can return BUSY without a busy-handler wait.
    let contended_root = f.home.join("contended");
    let cache = store::repo_data_dir(&repos[0], &contended_root)?.join("semantic.sqlite3");
    let blocker = Connection::open(&cache)?;
    let mode: String = blocker.query_row("PRAGMA journal_mode", [], |row| row.get(0))?;
    assert_eq!(mode, "delete");
    blocker.execute_batch("BEGIN IMMEDIATE; SELECT count(*) FROM sqlite_master")?;
    let enc = FakeEncoder {
        first_lookups: Some(Gate::new(2)),
        ..Default::default()
    };
    let gate = enc.first_lookups.as_ref().unwrap();
    thread::scope(|scope| -> Result<()> {
        let release = scope.spawn(move || {
            if gate.wait(Duration::from_secs(5)).is_ok() {
                thread::sleep(Duration::from_millis(100));
            }
            blocker.execute_batch("ROLLBACK")
        });
        let ranked = {
            let _abort = AbortOnDrop(gate);
            lookup(&repos[1], &contended_root, &enc)
        };
        release.join().unwrap()?;
        ranked.context("switching the contended cache to WAL")
    })?;
    let db = Connection::open(cache)?;
    assert_eq!(
        db.query_row("SELECT count(*) FROM semantic_files", [], |r| r
            .get::<_, i64>(0))?,
        1
    );

    const CALLERS: usize = 8;
    let cache = store::repo_data_dir(&repos[0], &root)?.join("semantic.sqlite3");
    for attempt in 1..=24 {
        assert!(!cache.exists());
        let enc = FakeEncoder {
            first_lookups: Some(Gate::new(CALLERS)),
            ..Default::default()
        };
        let gate = enc.first_lookups.as_ref().unwrap();
        thread::scope(|scope| -> Result<()> {
            let jobs: Vec<_> = repos
                .iter()
                .cycle()
                .take(CALLERS)
                .map(|repo| {
                    scope.spawn(|| {
                        let _abort = AbortOnDrop(gate);
                        lookup(repo, &root, &enc)
                    })
                })
                .collect();
            for job in jobs {
                job.join().unwrap()?;
            }
            Ok(())
        })
        .with_context(|| format!("concurrent cache initialization {attempt}"))?;
        fs::remove_file(&cache)?;
    }
    Ok(())
}

#[test]
fn sparse_lookup_skips_an_unavailable_committed_blob() -> Result<()> {
    let f = Fixture::new()?;
    f.write("src/visible", b"mild")?;
    f.write("docs/hidden", b"paired")?;
    f.commit(1, "initial")?;
    let oid = f.git(&["rev-parse", "HEAD:docs/hidden"], 1)?;
    f.git(&["sparse-checkout", "set", "--cone", "src"], 1)?;
    assert!(!f.repo.join("docs/hidden").exists());
    let object = f.repo.join(".git/objects").join(&oid[..2]).join(&oid[2..]);
    fs::rename(object, f.home.join("offline-blob"))?;
    let enc = FakeEncoder::default();
    let ranked = f.locate_with_encoder(&f.repo, "symptom", &enc)?;
    assert_eq!(ranked, [("src/visible".to_owned(), 2. / 61.)]);
    assert_eq!(enc.counts().len(), 1);
    let db = Connection::open(db_path(&f, &f.repo, "semantic.sqlite3")?)?;
    assert_eq!(
        db.query_row("SELECT count(*) FROM semantic_files", [], |r| r
            .get::<_, i64>(0))?,
        1
    );
    Ok(())
}

#[test]
fn benchmark_semantic_weight_matches_live_on_both_sides_of_a_tie() -> Result<()> {
    // Both paths share the recency rank. One gets a path vote and the other a semantic vote.
    // Reversing the path order makes either a heavier or a lighter semantic vote observable.
    // The path vote comes from a shared term, which names no file and gets no lift.
    for (query, semantic) in [("alpha", "z_sem"), ("zulu", "a_sem")] {
        let lexical = &format!("{query}_doc");
        let f = Fixture::new()?;
        f.write(lexical, b"")?;
        f.commit(1, "initial")?;
        f.write(semantic, b"paired")?;
        f.commit(1, "update")?;
        let enc = FakeEncoder::default();
        let mut order = [lexical.as_str(), semantic];
        order.sort_unstable();
        let live = f.locate_with_encoder(&f.repo, query, &enc)?;
        assert_eq!(live, order.map(|path| (path.to_owned(), 2. / 61.)));
        f.write(order[0], b"repaired")?;
        f.commit(2, query)?;
        let report = f.benchmark_output(&f.repo, &enc)?;
        assert!(
            report.lines().any(|line| line == "Scored cases: 1"),
            "{report}"
        );
        assert!(
            report.lines().any(|line| line == "MRR: 1.000000"),
            "{report}"
        );
    }
    Ok(())
}

#[test]
fn benchmark_uses_only_the_parent_vectors_after_a_backdated_descendant() -> Result<()> {
    let f = Fixture::new()?;
    for i in 0..6 {
        f.write(&format!("a{i}"), b"plain")?;
    }
    f.write("z", b"paired")?;
    f.commit(1, "initial")?;
    let parent = f.git(&["rev-parse", "HEAD"], 1)?;
    let enc = FakeEncoder::default();
    let query = "symptom";
    let clean = f.locate_with_encoder(&f.repo, query, &enc)?;
    assert_eq!(clean[0], ("z".to_owned(), 2. / 61.));
    assert_eq!(f.locate(&f.repo, query)?[6].0, "z");

    f.write("z", b"plain repaired")?;
    f.commit(6, query)?;
    f.write("future", b"paired future")?;
    f.commit(7, "update")?;
    f.write("added", b"later")?;
    f.commit(2, "historical regression")?; // Scores the future tree first, then skips its added path.
    f.write("z", b"dirty now")?;
    f.write("untracked", b"paired dirty")?;
    let report = f.benchmark_output(&f.repo, &enc)?;
    for line in [
        "Scored cases: 1",
        "Recall@5: 1.000000",
        "Recall@10: 1.000000",
        "MRR: 1.000000",
        "  no eligible parent paths: 1",
    ] {
        assert!(report.lines().any(|s| s == line), "{report}");
    }
    let counts = enc.counts();
    assert_eq!(counts.len(), 9); // Seven parent blobs, plus the replacement and future path.
    assert!(counts.values().all(|n| *n == 1));
    assert!(counts.keys().all(|s| !s.contains("dirty")));
    f.git(&["worktree", "add", "--detach", "../linked", &parent], 7)?;
    assert_eq!(
        f.locate_with_encoder(&f.repo.with_file_name("linked"), query, &enc)?,
        clean
    );
    assert_eq!(enc.counts(), counts);
    Ok(())
}

#[test]
fn semantic_votes_preserve_the_benchmark_wording_cutoff() -> Result<()> {
    let f = Fixture::new()?;
    f.write("a", b"one")?;
    f.commit(12, "initial")?;
    f.write("b", b"two")?;
    f.commit(12, "update")?;
    let parent = f.git(&["rev-parse", "HEAD"], 12)?;
    f.write("b", b"repaired")?;
    f.commit(8, "quartz")?;
    f.git(&["worktree", "add", "--detach", "../linked", &parent], 8)?;
    let linked = f.repo.with_file_name("linked");
    let enc = FakeEncoder::default();
    let snapshots = f.home.join("wording.jsonl");
    let import = |day: u8, title: &str| -> Result<()> {
        let record = serde_json::json!({
            "kind": "issue", "id": "#12", "fix_commit": parent,
            "text_at": format!("2001-01-{day:02}T00:00:00Z"), "title": title,
        });
        fs::write(&snapshots, record.to_string())?;
        f.scry(&f.repo, &["import", snapshots.to_str().unwrap()])?;
        Ok(())
    };
    import(3, "other symptom")?;
    import(9, "quartz")?;
    // Both files receive the same semantic vote. Only live history sees day nine's wording.
    let live = f.locate_with_encoder(&linked, "quartz", &enc)?;
    assert_eq!(live[0].0, "b");
    for (path, baseline) in f.locate(&linked, "quartz")? {
        let actual = live.iter().find(|(p, _)| p == &path).unwrap().1;
        assert!((actual - baseline - 1. / 61.).abs() < 1e-14);
    }
    assert!(f.benchmark_output(&f.repo, &enc)?.contains("MRR: 0.500000"));
    import(7, "quartz")?;
    assert!(f.benchmark_output(&f.repo, &enc)?.contains("MRR: 1.000000"));
    assert!(enc.counts().values().all(|n| *n == 1));
    Ok(())
}

#[test]
fn strict_commands_report_the_missing_cpu_runtime_before_model_download() -> Result<()> {
    let f = Fixture::new()?;
    let missing = f.home.join("missing-runtime.so");
    let hf = f.home.join("hf");
    let import = f.home.join("empty.jsonl");
    fs::write(&import, "")?;
    f.scry(&f.repo, &["import", import.to_str().unwrap()])?;
    let export_dir = f.home.join("export");
    let export_arg = export_dir.to_str().unwrap();
    for args in [
        &["benchmark"][..],
        &["init"],
        &["init", "--background"],
        &["train"],
        &["export-adapter", export_arg],
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_scry"))
            .env("HOME", &f.home)
            .env("HF_HOME", &hf)
            .env("ORT_DYLIB_PATH", &missing)
            .arg("--repo")
            .arg(&f.repo)
            .args(args)
            .output()?;
        assert!(!output.status.success());
        let error = String::from_utf8(output.stderr)?;
        for required in [
            "ORT_DYLIB_PATH",
            "libonnxruntime.so",
            missing.to_str().unwrap(),
        ] {
            assert!(error.contains(required), "{error}");
        }
        assert!(!error.contains("panicked"), "{error}");
        assert!(!hf.exists());
    }
    Ok(())
}

#[test]
fn json_locate_reports_the_winning_chunk_from_the_scored_snapshot() -> Result<()> {
    let f = Fixture::new()?;
    let source = "fn first() {}\n\nfn paired() {\n    work();\n}\nfn paired_tie() {}\n";
    f.write("code.rs", source.as_bytes())?;
    f.write("notes.txt", b"mild clue\n")?;
    f.write("binary", b"x\0")?;
    f.commit(1, "initial")?;
    let repo = Repository::open(&f.repo)?;
    let enc = FakeEncoder::default();
    let locate = || -> Result<Vec<serde_json::Value>> {
        let mut out = Vec::new();
        scry::run_locate_output(&repo, &f.data_root(), "symptom", &enc, true, &mut out)?;
        Ok(serde_json::from_slice(&out)?)
    };

    let clean = locate()?;
    let counts = enc.counts();
    assert_eq!(locate()?, clean);
    let plain = f.locate_with_encoder(&f.repo, "symptom", &enc)?;
    assert_eq!(clean.len(), plain.len());
    for (hit, (path, score)) in clean.iter().zip(plain) {
        assert_eq!(hit["path"], path);
        assert!((hit["score"].as_f64().unwrap() - score).abs() < 1e-14);
    }
    assert_eq!(enc.counts(), counts);
    assert_eq!(
        clean[0]["span"],
        serde_json::json!({
            "location": "code.rs:3-5", "start_line": 3, "end_line": 5,
            "scope": "paired", "signature": "fn paired()"
        })
    );
    assert_eq!(
        clean[1]["span"],
        serde_json::json!({
            "location": "notes.txt:1-1", "start_line": 1, "end_line": 1,
            "scope": null, "signature": null
        })
    );
    assert!(clean[2]["span"].is_null());
    f.write("code.rs", format!("\n\n{source}").as_bytes())?;
    let dirty = locate()?;
    assert_eq!(dirty[0]["span"]["location"], "code.rs:5-7");
    assert_eq!(
        f.scry(&f.repo, &["slice", "code.rs", "--lines", "5-7"])?,
        "fn paired() {\n    work();\n}\n"
    );
    Ok(())
}
