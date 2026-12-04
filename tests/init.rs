#[allow(dead_code)] // Other test files use the rest of the shared fixture.
mod common;

use std::{
    fs, io,
    process::{Command, Output},
    sync::{
        Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc,
    },
    thread,
    time::Duration,
};

use anyhow::{Result, bail, ensure};
use common::Fixture;
use ndarray::{Array2, array};
use scry::{Init, git::Repository, semantic::SemanticEncoder};

const START: i64 = 978_307_200; // 2001-01-01T00:00:00Z

type Hook<'a> = Box<dyn FnOnce() + Send + 'a>;

/// Counts encoded documents and runs `during` inside its first document batch.
struct FakeEncoder<'a> {
    documents: &'a AtomicUsize,
    during: Mutex<Option<Hook<'a>>>,
}

impl<'a> FakeEncoder<'a> {
    fn new(documents: &'a AtomicUsize) -> Self {
        Self {
            documents,
            during: Mutex::new(None),
        }
    }
}

impl SemanticEncoder for FakeEncoder<'_> {
    fn model_key(&self) -> Option<&str> {
        Some("fake-model")
    }

    fn encode_query(&self, _: &str) -> Result<Array2<f32>> {
        Ok(array![[1., 0.]])
    }

    fn encode_documents(&self, texts: &[&str]) -> Result<Vec<Array2<f32>>> {
        if let Some(during) = self.during.lock().unwrap().take() {
            during();
        }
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

/// Locate's stdout and stderr, and whether it loaded the full encoder.
fn locate(
    f: &Fixture,
    query: &str,
    json: bool,
    check_runtime: impl FnOnce() -> Result<()>,
    encoder: impl SemanticEncoder,
) -> Result<(String, String, bool)> {
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let loaded = AtomicBool::new(false);
    scry::run_locate_command(
        &Repository::open(&f.repo)?,
        &f.data_root(),
        query,
        json,
        check_runtime,
        || {
            loaded.store(true, Ordering::SeqCst);
            Ok(encoder)
        },
        &mut out,
        &mut err,
    )?;
    Ok((
        String::from_utf8(out)?,
        String::from_utf8(err)?,
        loaded.into_inner(),
    ))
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
    let (out, err, loaded) = locate(
        &f,
        "w03x repaired",
        false,
        || bail!("no runtime check"),
        FakeEncoder::new(&documents),
    )?;
    assert!(loaded);
    assert_eq!(err, "");
    assert!(out.lines().next().unwrap().ends_with("w03x/t.txt"), "{out}");
    assert_eq!(documents.load(Ordering::SeqCst), encoded);
    Ok(())
}

/// What a lookup, a broken runtime, the CLI and a second init saw during a warm-up.
struct During {
    lexical: Result<(String, String, bool)>,
    named: Result<(String, String, bool)>,
    json: Result<(String, String, bool)>,
    broken: Result<(String, String, bool)>,
    cli: io::Result<Output>,
    second: Result<(String, String)>,
}

#[test]
fn lookups_during_a_warm_up_rank_without_the_encoder_but_check_the_runtime() -> Result<()> {
    let f = history()?;
    let documents = AtomicUsize::new(0);
    let during = Mutex::new(None);
    let encoder = FakeEncoder::new(&documents);
    *encoder.during.lock().unwrap() = Some(Box::new(|| {
        let unused = AtomicUsize::new(0);
        *during.lock().unwrap() = Some(During {
            lexical: locate(
                &f,
                "w03x repaired",
                false,
                || Ok(()),
                FakeEncoder::new(&unused),
            ),
            named: locate(
                &f,
                "w03x/d.txt repaired",
                false,
                || Ok(()),
                FakeEncoder::new(&unused),
            ),
            json: locate(
                &f,
                "w03x repaired",
                true,
                || Ok(()),
                FakeEncoder::new(&unused),
            ),
            broken: locate(
                &f,
                "w03x repaired",
                false,
                || bail!("broken runtime"),
                FakeEncoder::new(&unused),
            ),
            cli: Command::new(env!("CARGO_BIN_EXE_scry"))
                .env("HOME", &f.home)
                .env("ORT_DYLIB_PATH", f.home.join("missing-runtime.so"))
                .arg("--repo")
                .arg(&f.repo)
                .args(["locate", "w03x repaired"])
                .output(),
            second: init(&f, Init::Foreground, FakeEncoder::new(&unused)),
        });
    }));
    init(&f, Init::Foreground, encoder)?;

    let during = during
        .into_inner()
        .unwrap()
        .expect("the warm-up encoded files");
    let (out, err, loaded) = during.lexical?;
    assert!(!loaded);
    assert_eq!(err.trim_end(), NOTICE);
    assert!(out.lines().next().unwrap().ends_with("w03x/t.txt"), "{out}");
    let out = during.named?.0;
    assert!(
        out.lines().next().unwrap().ends_with("\tw03x/d.txt"),
        "{out}"
    );
    let hits: Vec<serde_json::Value> = serde_json::from_str(&during.json?.0)?;
    assert_eq!(hits[0]["path"], "w03x/t.txt");
    assert_eq!(hits[0]["span"], top_span());
    assert_eq!(during.broken.unwrap_err().to_string(), "broken runtime");
    let cli = during.cli?;
    let stderr = String::from_utf8(cli.stderr)?;
    assert!(!cli.status.success());
    assert!(stderr.contains("ORT_DYLIB_PATH"), "{stderr}");
    assert!(stderr.contains("missing-runtime.so"), "{stderr}");
    assert!(cli.stdout.is_empty());
    let (out, err) = during.second?;
    assert_eq!(out, "");
    assert_eq!(
        err.trim_end(),
        "scry: a warm-up is already running for this repository"
    );

    let (_, err, loaded) = locate(
        &f,
        "w03x repaired",
        false,
        || bail!("no runtime check"),
        FakeEncoder::new(&documents),
    )?;
    assert!(loaded);
    assert_eq!(err, "");
    Ok(())
}

#[test]
fn overlapping_cold_lookups_encode_committed_files_once() -> Result<()> {
    let f = &history()?;
    let repo = Repository::open(&f.repo)?;
    let documents = AtomicUsize::new(0);
    let contender_documents = AtomicUsize::new(0);
    let (encoding, started) = mpsc::channel();
    let (release, resume) = mpsc::channel();
    let encoder = FakeEncoder::new(&documents);
    *encoder.during.lock().unwrap() = Some(Box::new(move || {
        encoding.send(()).unwrap();
        resume.recv_timeout(Duration::from_secs(10)).unwrap();
    }));

    let (mut out, mut err) = (Vec::new(), Vec::new());
    let (first_out, first_err, loaded) = thread::scope(|scope| -> Result<_> {
        let mut first = None;
        let contender = scry::run_locate_command(
            &repo,
            &f.data_root(),
            "w03x repaired",
            true,
            || bail!("the contender already passed the initial warm-up probe"),
            || {
                // Start the holder after the contender passes the initial probe.
                first = Some(scope.spawn(move || {
                    locate(
                        f,
                        "w03x repaired",
                        false,
                        || bail!("no runtime check"),
                        encoder,
                    )
                }));
                started.recv()?;
                Ok(FakeEncoder::new(&contender_documents))
            },
            &mut out,
            &mut err,
        );
        let _ = release.send(());
        contender?;
        first
            .expect("the contender loaded the encoder")
            .join()
            .unwrap()
    })?;
    assert!(loaded);
    assert!(first_err.is_empty(), "{first_err}");
    assert_eq!(String::from_utf8(err)?.trim_end(), NOTICE);
    let hits: Vec<serde_json::Value> = serde_json::from_slice(&out)?;
    assert_eq!(hits[0]["path"], "w03x/t.txt");
    assert_eq!(hits[0]["span"], top_span());
    for hit in &hits {
        // Every t.txt holds "repaired" and w03x/d.txt holds "w03x"; other files hold neither.
        let path = hit["path"].as_str().unwrap();
        let matches = path.ends_with("/t.txt") || path == "w03x/d.txt";
        assert_eq!(hit["span"].is_null(), !matches, "{hit}");
    }
    assert_eq!(contender_documents.load(Ordering::SeqCst), 0);
    assert_eq!(documents.load(Ordering::SeqCst), 25);

    let (warm_out, warm_err, loaded) = locate(
        f,
        "w03x repaired",
        false,
        || bail!("the cold holder should have released the lock"),
        FakeEncoder::new(&documents),
    )?;
    assert!(loaded);
    assert!(warm_err.is_empty(), "{warm_err}");
    assert_eq!(warm_out, first_out);
    assert_eq!(documents.load(Ordering::SeqCst), 25);
    Ok(())
}
