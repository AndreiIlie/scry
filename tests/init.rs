#[allow(dead_code)] // Other test files use the rest of the shared fixture.
mod common;

use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::{
        Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

use anyhow::{Result, anyhow, bail, ensure};
use common::Fixture;
use ndarray::{Array2, array};
use rusqlite::Connection;
use scry::{
    BackgroundJob, Init,
    git::Repository,
    semantic::{DisabledEncoder, SemanticEncoder},
};

const START: i64 = 978_307_200; // 2001-01-01T00:00:00Z

type Hook<'a> = Box<dyn FnOnce() + Send + 'a>;

/// Counts encoded documents, runs `during` inside its first document batch and fails
/// after `batches` of them.
struct FakeEncoder<'a> {
    model: &'static str,
    documents: &'a AtomicUsize,
    during: Mutex<Option<Hook<'a>>>,
    batches: AtomicUsize,
}

impl<'a> FakeEncoder<'a> {
    fn new(documents: &'a AtomicUsize) -> Self {
        Self {
            model: "fake-model",
            documents,
            during: Mutex::new(None),
            batches: AtomicUsize::new(usize::MAX),
        }
    }
}

impl SemanticEncoder for FakeEncoder<'_> {
    fn model_key(&self) -> Option<&str> {
        Some(self.model)
    }

    fn encode_query(&self, _: &str) -> Result<Array2<f32>> {
        Ok(array![[1., 0.]])
    }

    fn encode_documents(&self, texts: &[&str]) -> Result<Vec<Array2<f32>>> {
        if let Some(during) = self.during.lock().unwrap().take() {
            during();
        }
        ensure!(
            self.batches.fetch_sub(1, Ordering::SeqCst) > 0,
            "encoder\nstopped"
        );
        self.documents.fetch_add(texts.len(), Ordering::SeqCst);
        Ok(texts.iter().map(|_| array![[1., 0.]]).collect())
    }
}

/// Twelve fixes, each changing a file its earlier commits added, one minute apart.
fn history() -> Result<Fixture> {
    let f = Fixture::new()?;
    let mut minute = 0;
    let mut commit = |message: &str| -> Result<()> {
        minute += 1;
        let date = format!("{} +0000", START + 60 * minute);
        for args in [&["add", "-A"][..], &["commit", "-m", message]] {
            let output = Command::new("git")
                .current_dir(&f.repo)
                .env("HOME", &f.home)
                .env("GIT_AUTHOR_DATE", &date)
                .env("GIT_COMMITTER_DATE", &date)
                .args([
                    "-c",
                    "user.name=Test",
                    "-c",
                    "user.email=test@example.invalid",
                ])
                .args(["-c", "commit.gpgSign=false"])
                .args(args)
                .output()?;
            ensure!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
        Ok(())
    };
    f.write("README", b"project overview")?;
    commit("Initial import")?;
    for n in 0..12 {
        let word = format!("w{n:02}x");
        f.write(
            &format!("{word}/t.txt"),
            format!("{word} {word}").as_bytes(),
        )?;
        commit(&format!("{word} draft"))?;
        f.write(&format!("{word}/d.txt"), format!("{word} plain").as_bytes())?;
        commit(&format!("{word} draft"))?;
        f.write(
            &format!("{word}/t.txt"),
            format!("{word} repaired").as_bytes(),
        )?;
        commit(&word)?;
    }
    Ok(f)
}

fn init(f: &Fixture, mode: Init, encoder: impl SemanticEncoder) -> Result<(String, String)> {
    let (mut out, mut err) = (Vec::new(), Vec::new());
    scry::run_init(
        &Repository::open(&f.repo)?,
        &f.data_root(),
        mode,
        || Ok(encoder),
        &mut out,
        &mut err,
    )?;
    Ok((String::from_utf8(out)?, String::from_utf8(err)?))
}

/// What a lookup printed, and whether it loaded the encoder and started a job.
#[derive(Debug, PartialEq)]
struct Located {
    out: String,
    err: String,
    loaded: bool,
    started: bool,
}

fn locate(
    f: &Fixture,
    query: &str,
    json: bool,
    encoder: Result<FakeEncoder>,
    start: impl FnOnce(BackgroundJob) -> Result<()>,
) -> Result<Located> {
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let (loaded, started) = (AtomicBool::new(false), AtomicBool::new(false));
    scry::run_locate_command(
        &Repository::open(&f.repo)?,
        &f.data_root(),
        query,
        json,
        || {
            loaded.store(true, Ordering::SeqCst);
            encoder
        },
        |job| {
            started.store(true, Ordering::SeqCst);
            start(job)
        },
        &mut out,
        &mut err,
    )?;
    Ok(Located {
        out: String::from_utf8(out)?,
        err: String::from_utf8(err)?,
        loaded: loaded.into_inner(),
        started: started.into_inner(),
    })
}

const QUERY: &str = "w03x repaired";

/// The lookup of a repository that must already have its full ranking.
fn full(f: &Fixture, documents: &AtomicUsize) -> Result<String> {
    let found = locate(f, QUERY, false, Ok(FakeEncoder::new(documents)), |_| {
        bail!("a prepared repository started a job")
    })?;
    assert_eq!(found.err, "");
    assert!(found.loaded && !found.started);
    Ok(found.out)
}

/// The five-signal output, ranked without touching any stored vectors.
fn five_signals(f: &Fixture) -> Result<String> {
    let mut out = Vec::new();
    scry::run_locate(
        &Repository::open(&f.repo)?,
        &f.data_root(),
        QUERY,
        &DisabledEncoder,
        &mut out,
    )?;
    Ok(String::from_utf8(out)?)
}

/// Do a started job's work in this process.
fn run(f: &Fixture, job: &BackgroundJob, encoder: FakeEncoder) -> Result<(String, String)> {
    let head = job.head().to_owned();
    init(
        f,
        Init::BackgroundChild {
            head,
            keep_ranker: true,
        },
        encoder,
    )
}

fn data_file(f: &Fixture, name: &str) -> Result<PathBuf> {
    Ok(scry::store::repo_data_dir(&Repository::open(&f.repo)?, &f.data_root())?.join(name))
}

/// About `chunks` text chunks.
fn text(word: &str, chunks: usize) -> Vec<u8> {
    format!("{word} ")
        .repeat(chunks * 1900 / (word.len() + 1))
        .into_bytes()
}

const NOTICE: &str = "scry: warming up; ranked by text and Git history until it finishes";

/// The fallback span of the top result, w03x/t.txt's one line.
fn top_span() -> serde_json::Value {
    serde_json::json!({
        "location": "w03x/t.txt:1-1", "start_line": 1, "end_line": 1,
        "scope": null, "signature": null
    })
}

#[test]
fn init_reports_progress_trains_and_leaves_no_committed_file_to_encode() -> Result<()> {
    let f = history()?;
    let documents = AtomicUsize::new(0);
    let (out, err) = init(&f, Init::Foreground, FakeEncoder::new(&documents))?;
    let files = 25; // README and two files per fix.
    let mut expected = vec![
        "scry: reading Git history".to_owned(),
        format!("scry: indexing {files} files"),
    ];
    // All 25 one-chunk files fit one batch of 64.
    expected.extend([0, files].map(|n| format!("scry: encoding {n}/{files} files")));
    expected.push("scry: training 0/200 cases".to_owned());
    expected.push("scry: ready".to_owned());
    assert_eq!(err.lines().collect::<Vec<_>>(), expected, "{err}");
    assert!(out.contains("Status: trained"), "{out}");
    assert!(out.contains("Training cases: 12"), "{out}");
    let repo = Repository::open(&f.repo)?;
    let model: serde_json::Value = serde_json::from_slice(&fs::read(
        scry::store::repo_data_dir(&repo, &f.data_root())?.join("ranker.json"),
    )?)?;
    assert_eq!(model["model_key"], "fake-model");

    let encoded = documents.load(Ordering::SeqCst);
    let out = full(&f, &documents)?;
    assert!(out.lines().next().unwrap().ends_with("w03x/t.txt"), "{out}");
    assert_eq!(documents.load(Ordering::SeqCst), encoded);
    Ok(())
}

/// What lookups and a second init saw during a warm-up.
struct During {
    lexical: Result<Located>,
    named: Result<Located>,
    json: Result<Located>,
    second: Result<(String, String)>,
}

#[test]
fn lookups_during_a_warm_up_rank_by_five_signals_and_start_nothing() -> Result<()> {
    let f = history()?;
    let documents = AtomicUsize::new(0);
    let during = Mutex::new(None);
    let encoder = FakeEncoder::new(&documents);
    *encoder.during.lock().unwrap() = Some(Box::new(|| {
        let unused = AtomicUsize::new(0);
        let look = |query, json| {
            locate(&f, query, json, Ok(FakeEncoder::new(&unused)), |_| {
                bail!("a warm-up is running")
            })
        };
        *during.lock().unwrap() = Some(During {
            lexical: look(QUERY, false),
            named: look("w03x/d.txt repaired", false),
            json: look(QUERY, true),
            second: init(&f, Init::Foreground, FakeEncoder::new(&unused)),
        });
    }));
    init(&f, Init::Foreground, encoder)?;

    let during = during
        .into_inner()
        .unwrap()
        .expect("the warm-up encoded files");
    let lexical = during.lexical?;
    assert!(!lexical.loaded && !lexical.started);
    assert_eq!(lexical.err.trim_end(), NOTICE);
    let first = lexical.out.lines().next().unwrap();
    assert!(first.ends_with("w03x/t.txt"), "{first}");
    let named = during.named?.out;
    let first = named.lines().next().unwrap();
    assert!(first.ends_with("\tw03x/d.txt"), "{first}");
    let hits: Vec<serde_json::Value> = serde_json::from_str(&during.json?.out)?;
    assert_eq!(hits[0]["path"], "w03x/t.txt");
    assert_eq!(hits[0]["span"], top_span());
    for hit in &hits {
        // Every t.txt holds "repaired" and w03x/d.txt holds "w03x"; other files hold neither.
        let path = hit["path"].as_str().unwrap();
        let matches = path.ends_with("/t.txt") || path == "w03x/d.txt";
        assert_eq!(hit["span"].is_null(), !matches, "{hit}");
    }
    let (out, err) = during.second?;
    assert_eq!(out, "");
    assert_eq!(
        err.trim_end(),
        "scry: a warm-up is already running for this repository"
    );
    full(&f, &documents)?;
    Ok(())
}

#[test]
fn first_lookup_answers_from_five_signals_and_its_job_gives_the_ranking_of_init() -> Result<()> {
    let prepared = history()?;
    init(
        &prepared,
        Init::Foreground,
        FakeEncoder::new(&AtomicUsize::new(0)),
    )?;
    let expected = full(&prepared, &AtomicUsize::new(0))?;

    let f = history()?;
    let documents = AtomicUsize::new(0);
    let first = locate(&f, QUERY, false, Ok(FakeEncoder::new(&documents)), |job| {
        let (out, _) = run(&f, &job, FakeEncoder::new(&documents))?;
        assert!(out.contains("Status: trained"), "{out}");
        Ok(())
    })?;
    assert!(first.started && !first.loaded);
    assert_eq!(first.err.trim_end(), NOTICE);
    assert_eq!(first.out, five_signals(&f)?);
    assert_ne!(first.out, expected);

    let encoded = documents.load(Ordering::SeqCst);
    assert_eq!(full(&f, &documents)?, expected);

    // A lookup that judged the repository unprepared can start a job after another finished.
    let head = f.git(&["rev-parse", "HEAD"], 1)?;
    let late = Init::BackgroundChild {
        head,
        keep_ranker: true,
    };
    let (out, err) = init(&f, late, FakeEncoder::new(&documents))?;
    assert_eq!((out.as_str(), err.as_str()), ("", "scry: ready\n"));
    assert_eq!(documents.load(Ordering::SeqCst), encoded);

    // Repositories prepared before preparations were recorded have only their ranker.
    Connection::open(data_file(&f, "semantic.sqlite3")?)?
        .execute_batch("DROP TABLE preparation")?;
    assert_eq!(full(&f, &documents)?, expected);
    assert_eq!(documents.load(Ordering::SeqCst), encoded);
    Ok(())
}

#[test]
fn lookups_arriving_together_start_one_job() -> Result<()> {
    const LOOKUPS: usize = 6;
    let f = history()?;
    let (documents, finished) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let found = thread::scope(|scope| {
        let lookups: Vec<_> = (0..LOOKUPS)
            .map(|_| {
                scope.spawn(|| {
                    let found = locate(&f, QUERY, false, Ok(FakeEncoder::new(&documents)), |_| {
                        // Hold the job until every other lookup has answered.
                        let deadline = Instant::now() + Duration::from_secs(30);
                        while finished.load(Ordering::SeqCst) < LOOKUPS - 1 {
                            ensure!(Instant::now() < deadline, "another lookup waited");
                            thread::sleep(Duration::from_millis(5));
                        }
                        Ok(())
                    });
                    finished.fetch_add(1, Ordering::SeqCst);
                    found
                })
            })
            .collect();
        lookups
            .into_iter()
            .map(|lookup| lookup.join().unwrap())
            .collect::<Result<Vec<_>>>()
    })?;
    assert_eq!(found.iter().filter(|found| found.started).count(), 1);
    for lookup in &found {
        assert_eq!(lookup.err.trim_end(), NOTICE);
        assert_eq!(lookup.out, found[0].out);
    }
    Ok(())
}

#[test]
fn small_changes_are_encoded_once_before_answering() -> Result<()> {
    let f = history()?;
    let documents = AtomicUsize::new(0);
    init(&f, Init::Foreground, FakeEncoder::new(&documents))?;
    let newly_encoded = || -> Result<usize> {
        let before = documents.load(Ordering::SeqCst);
        full(&f, &documents)?;
        Ok(documents.load(Ordering::SeqCst) - before)
    };
    // Many files can still be little code.
    for n in 0..100 {
        f.write(&format!("small/{n}.txt"), format!("tiny {n}").as_bytes())?;
    }
    f.commit(2, "small files")?;
    assert_eq!([newly_encoded()?, newly_encoded()?], [100, 0]);

    f.write("w03x/t.txt", b"w03x repaired again")?;
    f.write("new.txt", b"untracked")?;
    assert_eq!([newly_encoded()?, newly_encoded()?], [2, 0]);
    f.commit(3, "commit the same bytes")?;
    assert_eq!(newly_encoded()?, 0);
    Ok(())
}

#[test]
fn large_changes_answer_first_and_catch_up_without_retraining() -> Result<()> {
    let f = history()?;
    let documents = AtomicUsize::new(0);
    init(&f, Init::Foreground, FakeEncoder::new(&documents))?;
    let ranker = fs::read(data_file(&f, "ranker.json")?)?;
    let catches_up = || -> Result<()> {
        let before = documents.load(Ordering::SeqCst);
        let found = locate(&f, QUERY, false, Ok(FakeEncoder::new(&documents)), |job| {
            assert_eq!(documents.load(Ordering::SeqCst), before);
            let (out, _) = run(&f, &job, FakeEncoder::new(&documents))?;
            assert_eq!(out, "", "a catch-up trained again");
            Ok(())
        })?;
        assert!(found.started && !found.loaded);
        assert_eq!(found.err.trim_end(), NOTICE);
        assert_eq!(found.out, five_signals(&f)?);
        let encoded = documents.load(Ordering::SeqCst);
        assert!(encoded > before);
        full(&f, &documents)?;
        assert_eq!(documents.load(Ordering::SeqCst), encoded);
        Ok(())
    };
    f.write("committed.txt", &text("alpha", 100))?;
    f.commit(2, "a large file")?;
    catches_up()?;

    f.write("committed.txt", &text("beta", 100))?;
    f.write("untracked.txt", &text("gamma", 100))?;
    catches_up()?;
    let encoded = documents.load(Ordering::SeqCst);
    f.commit(3, "commit the same bytes")?;
    full(&f, &documents)?;
    assert_eq!(documents.load(Ordering::SeqCst), encoded);
    assert_eq!(fs::read(data_file(&f, "ranker.json")?)?, ranker);
    Ok(())
}

#[test]
fn a_repository_with_too_few_fixes_is_prepared_after_one_training() -> Result<()> {
    let f = Fixture::new()?;
    f.write("w03x.txt", b"w03x repaired")?;
    f.commit(1, "initial")?;
    let documents = AtomicUsize::new(0);
    let first = locate(&f, QUERY, false, Ok(FakeEncoder::new(&documents)), |job| {
        let (out, _) = run(&f, &job, FakeEncoder::new(&documents))?;
        assert!(out.contains("Status: baseline fallback"), "{out}");
        Ok(())
    })?;
    assert!(first.started);
    assert!(!data_file(&f, "ranker.json")?.exists());
    full(&f, &documents)?;
    Ok(())
}

#[test]
fn a_clone_without_old_file_contents_is_prepared_without_a_ranker() -> Result<()> {
    for rename in [false, true] {
        let mut f = history()?;
        if rename {
            // Git reads both files to pair them, so listing this fix's changes fails first.
            fs::remove_file(f.repo.join("w03x/d.txt"))?;
            f.write("w03x/e.txt", b"w03x plainly")?;
            f.commit(2, "Rename the w03x notes")?;
        }
        let origin = format!("file://{}", f.repo.display());
        let clone = f.repo.with_file_name("partial");
        f.git(&["config", "uploadpack.allowFilter", "true"], 2)?;
        let path = clone.to_str().unwrap();
        f.git(&["clone", "--filter=blob:none", &origin, path], 2)?;
        f.repo = clone;

        let documents = AtomicUsize::new(0);
        let error = init(&f, Init::Foreground, FakeEncoder::new(&documents)).unwrap_err();
        assert!(format!("{error:#}").contains("missing Git blob"));
        let first = locate(&f, QUERY, false, Ok(FakeEncoder::new(&documents)), |job| {
            let (_, err) = run(&f, &job, FakeEncoder::new(&documents))?;
            assert!(err.contains("scry: ranker not trained: "), "{err}");
            Ok(())
        })?;
        assert!(first.started);
        assert!(!data_file(&f, "ranker.json")?.exists());
        assert_ne!(full(&f, &documents)?, first.out);
    }
    Ok(())
}

#[test]
fn an_interrupted_job_keeps_its_files_and_the_next_lookup_continues() -> Result<()> {
    let f = history()?;
    for n in 0..100 {
        f.write(&format!("small/{n}.txt"), format!("tiny {n}").as_bytes())?;
    }
    f.commit(2, "small files")?;
    let documents = AtomicUsize::new(0);
    let first = locate(&f, QUERY, false, Ok(FakeEncoder::new(&documents)), |job| {
        let encoder = FakeEncoder::new(&documents);
        encoder.batches.store(1, Ordering::SeqCst);
        assert!(run(&f, &job, encoder).is_err());
        Ok(())
    })?;
    assert_eq!(first.err.trim_end(), NOTICE);
    assert_eq!(documents.load(Ordering::SeqCst), 64);

    // The failure explains the notice and does not stop another attempt.
    let second = locate(&f, QUERY, false, Ok(FakeEncoder::new(&documents)), |job| {
        let (_, err) = run(&f, &job, FakeEncoder::new(&documents))?;
        assert!(err.contains("scry: encoding 0/61 files"), "{err}");
        Ok(())
    })?;
    assert!(second.started);
    assert_eq!(
        second.err.trim_end(),
        format!("{NOTICE}; last attempt failed: encoder stopped")
    );
    assert_eq!(second.out, first.out);
    full(&f, &documents)?;
    Ok(())
}

#[test]
fn a_prepared_repository_falls_back_when_its_model_fails_or_changes() -> Result<()> {
    let f = history()?;
    let documents = AtomicUsize::new(0);
    init(&f, Init::Foreground, FakeEncoder::new(&documents))?;
    let expected = five_signals(&f)?;
    let missing = locate(&f, QUERY, false, Err(anyhow!("no model")), |_| Ok(()))?;
    assert!(missing.started);
    assert_eq!(missing.err.trim_end(), format!("{NOTICE}; no model"));
    assert_eq!(missing.out, expected);

    let unstarted = locate(&f, QUERY, false, Err(anyhow!("no model")), |_| {
        bail!("cannot start")
    })?;
    assert_eq!(
        unstarted.err.trim_end(),
        "scry: ranked by text and Git history alone: cannot start"
    );
    assert_eq!(unstarted.out, expected);

    f.write("new.txt", b"small edit")?;
    let encoder = FakeEncoder::new(&documents);
    encoder.batches.store(0, Ordering::SeqCst);
    let failing = locate(&f, QUERY, false, Ok(encoder), |_| Ok(()))?;
    assert_eq!(failing.err.trim_end(), format!("{NOTICE}; encoder stopped"));

    let other = || FakeEncoder {
        model: "other-model",
        ..FakeEncoder::new(&documents)
    };
    let changed = locate(&f, QUERY, false, Ok(other()), |job| {
        let (out, _) = run(&f, &job, other())?;
        assert!(out.contains("Status: trained"), "{out}");
        Ok(())
    })?;
    assert!(changed.started);
    assert_eq!(changed.err.trim_end(), NOTICE);
    let after = locate(&f, QUERY, false, Ok(other()), |_| Ok(()))?;
    assert!(!after.started);
    assert_eq!(after.err, "");
    Ok(())
}

#[test]
fn the_cli_answers_without_a_runtime_and_keeps_retrying_in_the_background() -> Result<()> {
    let f = history()?;
    let hf = f.home.join("hf");
    let missing = f.home.join("missing-runtime.so");
    let (mut results, mut notices) = (Vec::new(), Vec::new());
    for _ in 0..2 {
        let log = data_file(&f, "warmup.log")?;
        let _ = fs::remove_file(&log);
        let output = Command::new(env!("CARGO_BIN_EXE_scry"))
            .env("HOME", &f.home)
            .env("HF_HOME", &hf)
            .env("ORT_DYLIB_PATH", &missing)
            .arg("--repo")
            .arg(&f.repo)
            .args(["locate", QUERY])
            .output()?;
        let notice = String::from_utf8(output.stderr)?;
        assert!(output.status.success(), "{notice}");
        results.push(String::from_utf8(output.stdout)?);
        notices.push(notice);

        // The job holds the lock until it exits.
        let lock = fs::File::open(data_file(&f, "warmup.lock")?)?;
        let deadline = Instant::now() + Duration::from_secs(30);
        while lock.try_lock_shared().is_err() {
            ensure!(Instant::now() < deadline, "the job is still running");
            thread::sleep(Duration::from_millis(10));
        }
        let log = fs::read_to_string(log)?;
        assert!(log.contains("missing-runtime.so"), "{log}");
        assert!(!hf.exists());
    }
    // Asked only now, so that the first command above read the history itself.
    let expected = five_signals(&f)?;
    assert_eq!(results, [expected.as_str(), &expected]);
    assert_eq!(notices[0].trim_end(), NOTICE);
    let reason = format!("{NOTICE}; last attempt failed: ");
    assert!(notices[1].starts_with(&reason), "{}", notices[1]);
    assert!(notices[1].contains(missing.to_str().unwrap()));
    assert_eq!(notices[1].lines().count(), 1);
    Ok(())
}
