#[allow(dead_code)] // Other test files use the rest of the shared fixture.
mod common;

use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::Mutex,
};

use anyhow::{Context, Result, ensure};
use common::Fixture;
use ndarray::{Array2, array};
use scry::{
    git::Repository,
    semantic::{DisabledEncoder, SemanticEncoder},
};
use serde_json::{Value, json};

const START: i64 = 978_307_200; // 2001-01-01T00:00:00Z

/// Chunks that mention a spike match the query five times as strongly.
#[derive(Default)]
struct SpikeEncoder {
    documents: Mutex<Vec<String>>,
}

impl SemanticEncoder for SpikeEncoder {
    fn model_key(&self) -> Option<&str> {
        Some("spike-model")
    }

    fn encode_query(&self, _: &str) -> Result<Array2<f32>> {
        Ok(array![[1., 0.], [0., 1.]])
    }

    fn encode_documents(&self, texts: &[&str]) -> Result<Vec<Array2<f32>>> {
        let mut documents = self.documents.lock().unwrap();
        Ok(texts
            .iter()
            .map(|text| {
                documents.push((*text).to_owned());
                let strength = if text.contains("spike") { 5. } else { 1. };
                array![[strength, 0.], [0., strength]]
            })
            .collect())
    }
}

#[derive(Clone, Copy)]
enum Spike {
    Lexical,
    Semantic,
}

/// Commits one minute apart.
struct History {
    f: Fixture,
    minute: i64,
}

impl History {
    fn new() -> Result<Self> {
        let f = Fixture::new()?;
        f.write("README", b"project overview")?;
        let mut history = Self { f, minute: 0 };
        history.commit("Initial import")?;
        Ok(history)
    }

    fn git_in(&self, repo: &Path, args: &[&str]) -> Result<String> {
        let date = format!("{} +0000", START + 60 * self.minute);
        let output = Command::new("git")
            .current_dir(repo)
            .env("HOME", &self.f.home)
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
        Ok(String::from_utf8(output.stdout)?.trim_end().to_owned())
    }

    fn commit(&mut self, message: &str) -> Result<String> {
        self.minute += 1;
        self.git_in(&self.f.repo, &["add", "-A"])?;
        self.git_in(
            &self.f.repo,
            &["commit", "--allow-empty-message", "-m", message],
        )?;
        self.git_in(&self.f.repo, &["rev-parse", "HEAD"])
    }

    /// Two files match the word equally by path and past message, and the decoy
    /// is more recent. Only the target's spike tells them apart, so the
    /// equal-weight score ties and the decoy wins by path.
    fn unit(&mut self, word: &str, spike: Spike) -> Result<()> {
        let (target, decoy) = match spike {
            Spike::Lexical => (
                format!("{word} {word} {word} {word}"),
                format!("{word} {}", ["plain"; 30].join(" ")),
            ),
            Spike::Semantic => (format!("{word} spike"), format!("{word} plain")),
        };
        self.f.write(&format!("{word}/t.txt"), target.as_bytes())?;
        self.commit(&format!("{word} draft"))?;
        self.f.write(&format!("{word}/d.txt"), decoy.as_bytes())?;
        self.commit(&format!("{word} draft"))?;
        Ok(())
    }

    /// Change one of the unit's files, named by the word alone.
    fn fix(&mut self, word: &str, file: &str, message: &str) -> Result<String> {
        self.f.write(
            &format!("{word}/{file}.txt"),
            format!("{word} repaired").as_bytes(),
        )?;
        self.commit(message)
    }

    fn units(&mut self, words: impl IntoIterator<Item = (String, Spike)>) -> Result<()> {
        for (word, spike) in words {
            self.unit(&word, spike)?;
            self.fix(&word, "t", &word)?;
        }
        Ok(())
    }

    fn train(&self, encoder: &dyn SemanticEncoder, max_cases: usize) -> Result<String> {
        let mut out = Vec::new();
        scry::run_train(
            &Repository::open(&self.f.repo)?,
            &self.f.data_root(),
            encoder,
            max_cases,
            &mut out,
        )?;
        Ok(String::from_utf8(out)?)
    }

    fn top(&self, repo: &Path, query: &str, encoder: &dyn SemanticEncoder) -> Result<String> {
        let ranked = self.f.locate_with_encoder(repo, query, encoder)?;
        Ok(ranked.first().context("no results")?.0.clone())
    }

    fn model_path(&self) -> Result<PathBuf> {
        let repo = Repository::open(&self.f.repo)?;
        Ok(scry::store::repo_data_dir(&repo, &self.f.data_root())?.join("ranker.json"))
    }

    fn model(&self) -> Result<Value> {
        Ok(serde_json::from_slice(&fs::read(self.model_path()?)?)?)
    }

    fn benchmark(&self) -> Result<String> {
        self.f.benchmark_output(&self.f.repo, &DisabledEncoder)
    }

    fn import(&self, rows: &[Value]) -> Result<()> {
        let path = self.f.home.join("history.jsonl");
        let lines: Vec<_> = rows.iter().map(Value::to_string).collect();
        fs::write(&path, lines.join("\n"))?;
        self.f
            .scry(&self.f.repo, &["import", path.to_str().unwrap()])?;
        Ok(())
    }

    /// The RFC 3339 time of a commit minute.
    fn at(minute: i64) -> String {
        format!("2001-01-01T{:02}:{:02}:30Z", minute / 60, minute % 60)
    }
}

fn words(prefix: &str, count: usize) -> Vec<String> {
    (0..count).map(|n| format!("{prefix}{n:02}x")).collect()
}

fn field<'a>(report: &'a str, name: &str) -> &'a str {
    report
        .lines()
        .filter_map(|line| line.trim().split_once(": "))
        .find(|(key, _)| *key == name)
        .unwrap_or_else(|| panic!("missing {name} in {report}"))
        .1
}

fn lexical(prefix: &str, count: usize) -> impl Iterator<Item = (String, Spike)> {
    words(prefix, count)
        .into_iter()
        .map(|w| (w, Spike::Lexical))
}

/// Each metric's trained minus baseline value, summed over the scored cases.
fn gains(report: &str) -> Vec<f64> {
    let scored: f64 = field(report, "Scored cases").parse().unwrap();
    ["Recall@5", "Recall@10", "MRR"]
        .into_iter()
        .map(|name| {
            let value = |key: &str| field(report, key).parse::<f64>().unwrap();
            (value(&format!("Trained {name}")) - value(name)) * scored
        })
        .collect()
}

fn assert_same_gains(actual: &str, expected: &str) {
    for (a, e) in gains(actual).into_iter().zip(gains(expected)) {
        assert!((a - e).abs() < 1e-4, "{actual}\n{expected}");
    }
    assert_eq!(
        field(actual, "Trained cases"),
        field(expected, "Trained cases")
    );
}

#[test]
fn small_histories_keep_or_restore_the_equal_weight_ranking() -> Result<()> {
    let mut h = History::new()?;
    h.units(lexical("w", 9))?;
    h.unit("pending", Spike::Lexical)?;
    let small = h.git_in(&h.f.repo, &["rev-parse", "HEAD"])?;
    let baseline = h.f.locate(&h.f.repo, "pending")?;
    assert_eq!(baseline[0].0, "pending/d.txt");

    let report = h.train(&DisabledEncoder, 200)?;
    assert_eq!(
        field(&report, "Status"),
        "baseline fallback (need at least 10 training cases)"
    );
    assert_eq!(field(&report, "Training cases"), "9");
    assert!(!report.contains("Model:"), "{report}");
    assert!(!h.model_path()?.exists());
    assert_eq!(h.f.locate(&h.f.repo, "pending")?, baseline);

    h.fix("pending", "t", "pending")?;
    h.unit("later", Spike::Lexical)?;
    let report = h.train(&DisabledEncoder, 200)?;
    assert_eq!(field(&report, "Status"), "trained");
    assert_eq!(field(&report, "Training cases"), "10");
    assert_eq!(field(&report, "Model"), h.model_path()?.to_str().unwrap());
    assert_eq!(h.top(&h.f.repo, "later", &DisabledEncoder)?, "later/t.txt");

    // Retraining on the shorter history removes the stale model.
    h.git_in(&h.f.repo, &["checkout", "--detach", &small])?;
    let report = h.train(&DisabledEncoder, 200)?;
    assert_eq!(field(&report, "Training cases"), "9");
    assert!(!h.model_path()?.exists());
    assert_eq!(h.f.locate(&h.f.repo, "pending")?, baseline);
    Ok(())
}

#[test]
fn trained_lookups_rank_spiked_matches_above_tied_decoys() -> Result<()> {
    let mut h = History::new()?;
    let spikes = [Spike::Lexical, Spike::Semantic].into_iter().cycle();
    h.units(words("w", 12).into_iter().zip(spikes))?;
    h.unit("lexical", Spike::Lexical)?;
    let enc = SpikeEncoder::default();
    assert_eq!(h.top(&h.f.repo, "lexical", &enc)?, "lexical/d.txt");
    let unencoded = h.f.locate(&h.f.repo, "lexical")?;

    // Uncommitted files that match every query strongly.
    let everything = words("w", 12).join(" ");
    h.f.write("README", everything.as_bytes())?;
    h.f.write("dirty/u.txt", format!("{everything} dirtyword").as_bytes())?;
    let report = h.train(&enc, 200)?;
    assert_eq!(field(&report, "Status"), "trained");
    assert_eq!(field(&report, "Training cases"), "12");
    assert_eq!(field(&report, "Git-message cases"), "12");
    let model = h.model()?;
    assert_eq!(model["model_key"], "spike-model");
    assert_eq!(model["trained_cases"], 12);
    assert_eq!(model["weights"].as_object().unwrap().len(), 6);
    assert_eq!(h.top(&h.f.repo, "dirtyword", &enc)?, "dirty/u.txt");
    assert_eq!(h.top(&h.f.repo, "lexical", &enc)?, "lexical/t.txt");

    h.git_in(&h.f.repo, &["checkout", "README"])?;
    fs::remove_dir_all(h.f.repo.join("dirty"))?;
    h.train(&enc, 200)?;
    assert_eq!(h.model()?, model);

    // Another encoder's lookups ignore this model.
    assert_eq!(h.f.locate(&h.f.repo, "lexical")?, unencoded);
    let linked = h.f.repo.with_file_name("linked");
    h.git_in(
        &h.f.repo,
        &["worktree", "add", "--detach", linked.to_str().unwrap()],
    )?;
    assert_eq!(
        h.f.locate_with_encoder(&linked, "lexical", &enc)?,
        h.f.locate_with_encoder(&h.f.repo, "lexical", &enc)?
    );

    h.unit("semantic", Spike::Semantic)?;
    assert_eq!(h.top(&h.f.repo, "semantic", &enc)?, "semantic/t.txt");
    fs::remove_file(h.model_path()?)?;
    assert_eq!(h.top(&h.f.repo, "semantic", &enc)?, "semantic/d.txt");
    Ok(())
}

#[test]
fn max_cases_trains_the_newest_cases_with_their_full_history() -> Result<()> {
    let mut h = History::new()?;
    h.f.write("ancient/old.txt", b"ancient relic")?;
    h.commit("Add the old module")?;
    h.units(lexical("old", 3))?;
    fs::remove_dir_all(h.f.repo.join("ancient"))?;
    h.commit("update")?;
    // Commits older than every trained case touch each target with a companion
    // and mention its word, for co-change and past-change lookup.
    let recent = words("w", 10);
    for word in &recent {
        h.f.write(
            &format!("{word}/t.txt"),
            format!("{word} {word} {word} {word}").as_bytes(),
        )?;
        h.f.write(&format!("{word}/c.txt"), b"companion")?;
        h.commit(&format!("{word} groundwork"))?;
    }
    for word in &recent {
        h.f.write(
            &format!("{word}/d.txt"),
            format!("{word} {}", ["plain"; 30].join(" ")).as_bytes(),
        )?;
        h.commit(&format!("{word} draft"))?;
        h.fix(word, "t", word)?;
    }

    let enc = SpikeEncoder::default();
    let report = h.train(&enc, 10)?;
    assert_eq!(field(&report, "Training cases"), "10");
    assert!(
        !enc.documents
            .lock()
            .unwrap()
            .iter()
            .any(|d| d.contains("ancient"))
    );
    let weights = &h.model()?["weights"];
    for signal in ["git_cochange", "history_lookup"] {
        let prior = json!({"rrf": 1.0, "sharp": 0.0, "raw": 0.0, "present": 0.0});
        assert_ne!(weights[signal], prior, "{signal}");
    }

    let report = h.train(&enc, 200)?;
    assert_eq!(field(&report, "Training cases"), "13");
    assert!(
        enc.documents
            .lock()
            .unwrap()
            .iter()
            .any(|d| d.contains("ancient"))
    );

    assert!(h.train(&enc, 0).is_err());
    let error =
        h.f.scry(&h.f.repo, &["train", "--max-cases", "0"])
            .unwrap_err()
            .to_string();
    assert!(error.contains("--max-cases"), "{error}");
    Ok(())
}

#[test]
fn walk_forward_trains_after_warmup_and_ignores_the_saved_model() -> Result<()> {
    let mut h = History::new()?;
    h.units(lexical("w", 10))?;
    let warmup = h.benchmark()?;
    assert_eq!(field(&warmup, "Scored cases"), "10");
    assert_eq!(field(&warmup, "Trained cases"), "0");
    for name in ["Recall@5", "Recall@10", "MRR"] {
        assert_eq!(
            field(&warmup, &format!("Trained {name}")),
            field(&warmup, name)
        );
    }

    h.units(lexical("x", 4))?;
    let report = h.benchmark()?;
    assert_eq!(field(&report, "Trained cases"), "4");
    assert_eq!(field(&report, "MRR"), "0.500000");
    assert_eq!(field(&report, "Trained MRR"), format!("{:.6}", 9.0 / 14.0));

    h.train(&DisabledEncoder, 200)?;
    assert!(h.model_path()?.exists());
    assert_eq!(h.benchmark()?, report);
    fs::write(h.model_path()?, "not a model")?;
    assert_eq!(h.benchmark()?, report);

    // Descendants dated before every case invert the pattern. Each later case's
    // first parent cannot reach them, so only their own warmup scores are added.
    h.minute = -100;
    for word in words("back", 6) {
        h.unit(&word, Spike::Lexical)?;
        h.fix(&word, "d", &word)?;
    }
    let backdated = h.benchmark()?;
    assert_eq!(field(&backdated, "Scored cases"), "20");
    assert_same_gains(&backdated, &report);
    Ok(())
}

#[test]
fn walk_forward_uses_an_imported_case_only_once_its_link_is_known() -> Result<()> {
    let mut h = History::new()?;
    // Imported records will link to these inverted fixes, whose messages supply no case.
    let mut records = Vec::new();
    for (n, word) in words("issue", 6).into_iter().enumerate() {
        h.unit(&word, Spike::Lexical)?;
        let wording = History::at(h.minute);
        let fix = h.fix(&word, "d", "update")?;
        records.push((format!("#{n}"), word, wording, fix));
    }
    h.units(lexical("w", 14))?;
    let unlinked = h.benchmark()?;
    assert_eq!(field(&unlinked, "trivial commit message"), "6");
    assert_eq!(field(&unlinked, "Trained cases"), "4");

    let late = History::at(h.minute + 1);
    let snapshots = |linked_at: &str| -> Vec<Value> {
        records
            .iter()
            .flat_map(|(id, word, wording, fix)| {
                [
                    json!({"kind": "issue", "id": id, "text_at": wording, "title": word}),
                    json!({"kind": "issue", "id": id, "text_at": linked_at.replace(":30Z", ":45Z"),
                           "title": word, "fix_commit": fix}),
                ]
            })
            .collect()
    };
    h.import(&snapshots(&late))?;
    let linked_late = h.benchmark()?;
    assert_eq!(field(&linked_late, "Imported cases"), "6");
    assert_same_gains(&linked_late, &unlinked);

    // Links known from the start make the inverted cases train later fixes.
    let early = History::at(0);
    h.import(&snapshots(&early))?;
    let linked_early = h.benchmark()?;
    assert_eq!(field(&linked_early, "Imported cases"), "6");
    assert_eq!(field(&linked_early, "Trained cases"), "10");
    Ok(())
}
