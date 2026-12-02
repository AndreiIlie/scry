#[allow(dead_code)] // Other test files use the rest of the shared fixture.
mod common;

use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result};
use common::Fixture;
use half::f16;
use ndarray::Array2;
use scry::{
    git::Repository,
    semantic::{ChunkEmbedding, DisabledEncoder, SemanticEncoder, maxsim::maxsim_chunk},
    store,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const DIM: usize = 48;

/// 48-dim unit-norm encoder where raw queries point along axis 0,
/// files containing "target" point along axis 1, "decoy" along axis 0,
/// "warm" along [0.8, 0.6, 0...], and everything else along axis 2.
struct Axis48Encoder {
    key: &'static str,
}

impl Default for Axis48Encoder {
    fn default() -> Self {
        Self {
            key: "lateon-48-fixture",
        }
    }
}

fn unit_row(coords: &[(usize, f32)]) -> Array2<f32> {
    let mut matrix = Array2::<f32>::zeros((1, DIM));
    for &(col, val) in coords {
        matrix[[0, col]] = val;
    }
    matrix
}

impl SemanticEncoder for Axis48Encoder {
    fn model_key(&self) -> Option<&str> {
        Some(self.key)
    }

    fn encode_query(&self, query: &str) -> Result<Array2<f32>> {
        if query.trim().is_empty() {
            return Ok(Array2::zeros((0, DIM)));
        }
        Ok(unit_row(&[(0, 1.0)]))
    }

    fn encode_documents(&self, texts: &[&str]) -> Result<Vec<Array2<f32>>> {
        Ok(texts
            .iter()
            .map(|text| {
                let (_, body) = text.split_once("\n\n").unwrap_or(("", text));
                if body.contains("target") {
                    unit_row(&[(1, 1.0)])
                } else if body.contains("decoy") {
                    unit_row(&[(0, 1.0)])
                } else if body.contains("warm") {
                    unit_row(&[(0, 0.8), (1, 0.6)])
                } else {
                    unit_row(&[(2, 1.0)])
                }
            })
            .collect())
    }
}

/// Residual 48x48 adapter rotating axis 0 -> axis 1 (canceling axis 0).
fn rotate_0_to_1_adapter(model_key: &str, cutoff: Option<(&str, i64)>) -> Value {
    let mut weight = vec![vec![0.0_f32; DIM]; DIM];
    weight[0][0] = -1.0;
    weight[1][0] = 1.0;
    let mut obj = json!({
        "schema_version": 1,
        "model_key": model_key,
        "dim": DIM,
        "l2_normalize": true,
        "weight": weight,
        "bias": vec![0.0_f32; DIM],
    });
    if let Some((commit, committed_at)) = cutoff {
        obj["cutoff_commit"] = json!(commit);
        obj["cutoff_committed_at"] = json!(committed_at);
    }
    obj
}

fn repo_adapter_path(f: &Fixture, repo: &Path) -> Result<PathBuf> {
    Ok(store::repo_data_dir(&Repository::open(repo)?, &f.data_root())?.join("adapter.json"))
}

fn field<'a>(report: &'a str, name: &str) -> &'a str {
    report
        .lines()
        .filter_map(|line| line.trim().split_once(": "))
        .find(|(key, _)| *key == name)
        .unwrap_or_else(|| panic!("missing {name} in {report}"))
        .1
}

#[test]
fn locate_applies_repo_adapter_across_worktrees_and_falls_back_cleanly() -> Result<()> {
    let f = Fixture::new()?;
    f.write("a_decoy.rs", b"fn decoy() {}")?;
    f.write("z_target.rs", b"fn target() {}")?;
    f.commit(1, "initial")?;

    let enc = Axis48Encoder::default();
    let baseline = f.locate_with_encoder(&f.repo, "symptom", &enc)?;
    assert_eq!(baseline[0].0, "a_decoy.rs");
    assert_eq!(baseline[1].0, "z_target.rs");

    // Installing a compatible repo-local adapter flips the semantic ranking.
    let adapter_path = repo_adapter_path(&f, &f.repo)?;
    fs::write(
        &adapter_path,
        rotate_0_to_1_adapter("lateon-48-fixture", None).to_string(),
    )?;
    let adapted = f.locate_with_encoder(&f.repo, "symptom", &enc)?;
    assert_eq!(adapted[0].0, "z_target.rs");
    assert_eq!(adapted[1].0, "a_decoy.rs");

    // Linked worktrees share the same adapter.json.
    f.git(&["worktree", "add", "--detach", "../linked"], 1)?;
    let linked = f.repo.with_file_name("linked");
    assert_eq!(f.locate_with_encoder(&linked, "symptom", &enc)?, adapted);

    // Mismatched model_key falls back cleanly to identity.
    let other_enc = Axis48Encoder {
        key: "different-model",
    };
    assert_eq!(
        f.locate_with_encoder(&f.repo, "symptom", &other_enc)?,
        baseline
    );

    // Unknown schema_version falls back cleanly to identity.
    fs::write(&adapter_path, r#"{"schema_version": 2, "weights": []}"#)?;
    assert_eq!(f.locate_with_encoder(&f.repo, "symptom", &enc)?, baseline);

    // Malformed adapter.json fails loudly.
    fs::write(&adapter_path, "{not-json")?;
    assert!(f.locate_with_encoder(&f.repo, "symptom", &enc).is_err());

    // Removing adapter.json restores identity.
    fs::remove_file(&adapter_path)?;
    assert_eq!(f.locate_with_encoder(&f.repo, "symptom", &enc)?, baseline);
    Ok(())
}

#[test]
fn export_adapter_writes_chronological_fix_minus_one_datasets_and_enforces_until_cutoff()
-> Result<()> {
    let f = Fixture::new()?;
    f.write("target.rs", b"fn target() {}")?;
    f.write("decoy.rs", b"fn decoy() {}")?;
    f.write("warm.rs", b"fn warm() {}")?;
    f.write("cold.rs", b"fn cold() {}")?;
    f.commit(1, "initial")?;

    // Commit 2 (day 2): fix on target.rs with a trivial message, later linked by an imported issue.
    f.write("target.rs", b"fn target() { /* v2 */ }")?;
    f.commit(2, "update")?;
    let c2 = f.git(&["rev-parse", "HEAD"], 2)?;

    // Commit 3 (day 3): descriptive fix replacing target.rs content from "target" (axis 1)
    // to "decoy" (axis 0), so fix~1 and fix have distinct blob OIDs and chunk embeddings.
    f.write("target.rs", b"fn decoy() { /* v3 */ }")?;
    f.commit(3, "Resolve scheduler stall")?;
    let c3 = f.git(&["rev-parse", "HEAD"], 3)?;
    let c3_parent_target_oid = f.git(&["rev-parse", &format!("{c3}~1:target.rs")], 3)?;
    let c3_fix_target_oid = f.git(&["rev-parse", &format!("{c3}:target.rs")], 3)?;
    assert_ne!(c3_parent_target_oid, c3_fix_target_oid);

    // Commit 4 (day 4): descriptive fix on cold.rs.
    f.write("cold.rs", b"fn cold() { /* v4 */ }")?;
    f.commit(4, "Fix cold path timeout")?;
    let c4 = f.git(&["rev-parse", "HEAD"], 4)?;

    // Imported issue #1 has pre-fix text on day 1, and a fix_commit link recorded
    // half a second after c3 (day 3 00:00:00.500Z), which must be excluded by --until c3.
    let history = f.home.join("history.jsonl");
    fs::write(
        &history,
        [
            json!({
                "kind": "issue",
                "id": "#1",
                "text_at": "2001-01-01T12:00:00Z",
                "title": "Early target failure",
            })
            .to_string(),
            json!({
                "kind": "issue",
                "id": "#1",
                "text_at": "2001-01-03T00:00:00.500Z",
                "title": "Early target failure",
                "fix_commit": c2,
            })
            .to_string(),
        ]
        .join("\n"),
    )?;
    f.scry(&f.repo, &["import", history.to_str().unwrap()])?;

    // Uncommitted dirty edits and untracked files must never leak into fix~1 export.
    f.write("target.rs", b"fn dirty_uncommitted() {}")?;
    f.write("untracked.rs", b"fn decoy_untracked() {}")?;

    let enc = Axis48Encoder::default();
    let repo = Repository::open(&f.repo)?;
    let out_dir = f.home.join("export-head");
    let mut report = Vec::new();
    scry::run_export_adapter(
        &repo,
        &f.data_root(),
        &enc,
        &out_dir,
        2,
        2,
        None,
        &mut report,
    )?;
    let report = String::from_utf8(report)?;
    assert_eq!(field(&report, "Exported cases"), "2");
    assert_eq!(field(&report, "Git-message cases"), "2");
    assert_eq!(field(&report, "Imported cases"), "0");
    assert_eq!(field(&report, "Cutoff commit"), c4);

    let manifest: Value = serde_json::from_slice(&fs::read(out_dir.join("manifest.json"))?)?;
    let vectors_file = manifest["vectors_file"].as_str().unwrap().to_owned();
    let vectors = fs::read(out_dir.join(&vectors_file))?;
    let expected_sha = format!("{:x}", Sha256::digest(&vectors));
    assert_eq!(vectors_file, format!("vectors-{expected_sha}.bin"));
    assert_eq!(manifest["vectors_sha256"], expected_sha);

    // No temp files or stale vector files left behind.
    let mut entries: Vec<_> = fs::read_dir(&out_dir)?
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    entries.sort();
    let mut expected_entries = vec!["manifest.json".to_owned(), vectors_file.clone()];
    expected_entries.sort();
    assert_eq!(entries, expected_entries);

    assert_eq!(manifest["schema_version"], 1);
    assert_eq!(manifest["model_key"], "lateon-48-fixture");
    assert_eq!(manifest["dim"], DIM);
    assert_eq!(manifest["cutoff_commit"], c4);

    let files = manifest["files"].as_array().unwrap();
    let cases = manifest["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 2);
    // Chronological order: c3 (older) before c4 (newer).
    assert_eq!(cases[0]["commit"], c3);
    assert_eq!(cases[1]["commit"], c4);
    assert!(
        cases[0]["committed_at"].as_i64().unwrap() < cases[1]["committed_at"].as_i64().unwrap()
    );

    // Verify c3's positive file came strictly from c3~1 (blob OID and axis-1 chunk vector, not c3).
    let pos_ids = cases[0]["positives"].as_array().unwrap();
    assert_eq!(pos_ids.len(), 1);
    let pos_entry = &files[pos_ids[0].as_u64().unwrap() as usize];
    assert_eq!(pos_entry["path"], "target.rs");
    assert_eq!(pos_entry["blob_oid"], c3_parent_target_oid);
    let pos_chunk = &pos_entry["chunks"][0];
    let p_off = pos_chunk["offset"].as_u64().unwrap() as usize;
    let p_rows = pos_chunk["rows"].as_u64().unwrap() as usize;
    let p_bits: Vec<u16> = vectors[p_off..p_off + p_rows * DIM * 2]
        .as_chunks::<2>()
        .0
        .iter()
        .copied()
        .map(u16::from_le_bytes)
        .collect();
    assert_eq!(f16::from_bits(p_bits[0]).to_f32(), 0.0);
    assert_eq!(f16::from_bits(p_bits[1]).to_f32(), 1.0);

    // Verify no untracked or dirty blob leaked and unchanged decoy/warm blobs were deduplicated.
    let mut path_counts: BTreeMap<String, usize> = BTreeMap::new();
    for entry in files {
        let p = entry["path"].as_str().unwrap().to_owned();
        assert_ne!(p, "untracked.rs");
        *path_counts.entry(p).or_default() += 1;
    }
    assert_eq!(path_counts["decoy.rs"], 1);
    assert_eq!(path_counts["warm.rs"], 1);

    // Top-2 hard negatives for c3 are decoy.rs (1.0) and warm.rs (0.8);
    // for c4 target.rs was changed to "decoy" in c3 (c4~1), so decoy.rs and target.rs tie at 1.0.
    let c3_neg_paths: Vec<&str> = cases[0]["negatives"]
        .as_array()
        .unwrap()
        .iter()
        .map(|id| {
            files[id.as_u64().unwrap() as usize]["path"]
                .as_str()
                .unwrap()
        })
        .collect();
    assert_eq!(c3_neg_paths, ["decoy.rs", "warm.rs"]);
    let c4_neg_paths: Vec<&str> = cases[1]["negatives"]
        .as_array()
        .unwrap()
        .iter()
        .map(|id| {
            files[id.as_u64().unwrap() as usize]["path"]
                .as_str()
                .unwrap()
        })
        .collect();
    assert_eq!(c4_neg_paths, ["decoy.rs", "target.rs"]);

    // Verify binary f32 query + f16 chunk round-trip matches exact maxsim_chunk.
    let q_slice = &cases[0]["query"];
    let q_off = q_slice["offset"].as_u64().unwrap() as usize;
    let q_rows = q_slice["rows"].as_u64().unwrap() as usize;
    let q_vals: Vec<f32> = vectors[q_off..q_off + q_rows * DIM * 4]
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect();
    let query = Array2::from_shape_vec((q_rows, DIM), q_vals)?;
    assert_eq!(query, unit_row(&[(0, 1.0)]));

    let decoy_id = cases[0]["negatives"][0].as_u64().unwrap() as usize;
    let decoy_chunk = &files[decoy_id]["chunks"][0];
    let c_off = decoy_chunk["offset"].as_u64().unwrap() as usize;
    let c_rows = decoy_chunk["rows"].as_u64().unwrap() as usize;
    let c_bits: Vec<u16> = vectors[c_off..c_off + c_rows * DIM * 2]
        .as_chunks::<2>()
        .0
        .iter()
        .copied()
        .map(u16::from_le_bytes)
        .collect();
    let decoded = ChunkEmbedding {
        rows: c_rows,
        dim: DIM,
        data: c_bits,
    };
    assert!((maxsim_chunk(&query.view(), &decoded) - 1.0).abs() < 1e-3);
    assert_eq!(f16::from_bits(decoded.data[0]).to_f32(), 1.0);

    // Export --until c3 must exclude c4 AND ignore #1's day-5 fix_commit link to c2.
    let cutoff_dir = f.home.join("export-until-c3");
    let mut cutoff_report = Vec::new();
    scry::run_export_adapter(
        &repo,
        &f.data_root(),
        &enc,
        &cutoff_dir,
        200,
        16,
        Some(&c3),
        &mut cutoff_report,
    )?;
    let cutoff_report = String::from_utf8(cutoff_report)?;
    assert_eq!(field(&cutoff_report, "Exported cases"), "1");
    assert_eq!(field(&cutoff_report, "Imported cases"), "0");
    assert_eq!(field(&cutoff_report, "Cutoff commit"), c3);
    let cutoff_manifest: Value =
        serde_json::from_slice(&fs::read(cutoff_dir.join("manifest.json"))?)?;
    assert_eq!(cutoff_manifest["cases"].as_array().unwrap().len(), 1);
    assert_eq!(cutoff_manifest["cases"][0]["commit"], c3);

    // Re-exporting into the same directory replaces manifest.json and removes superseded vectors;
    // concurrent exports serialize cleanly and leave a consistent manifest + vectors pair.
    let shared_dir = f.home.join("export-reexport");
    scry::run_export_adapter(
        &repo,
        &f.data_root(),
        &enc,
        &shared_dir,
        2,
        2,
        None,
        Vec::new(),
    )?;
    let first_manifest: Value =
        serde_json::from_slice(&fs::read(shared_dir.join("manifest.json"))?)?;
    let first_vectors = first_manifest["vectors_file"].as_str().unwrap().to_owned();
    scry::run_export_adapter(
        &repo,
        &f.data_root(),
        &enc,
        &shared_dir,
        200,
        16,
        Some(&c3),
        Vec::new(),
    )?;
    let second_manifest: Value =
        serde_json::from_slice(&fs::read(shared_dir.join("manifest.json"))?)?;
    let second_vectors = second_manifest["vectors_file"].as_str().unwrap().to_owned();
    assert_ne!(first_vectors, second_vectors);
    assert!(!shared_dir.join(&first_vectors).exists());
    assert!(shared_dir.join(&second_vectors).exists());

    std::thread::scope(|scope| -> Result<()> {
        let h1 = scope.spawn(|| -> Result<()> {
            let r = Repository::open(&f.repo)?;
            let e = Axis48Encoder::default();
            scry::run_export_adapter(&r, &f.data_root(), &e, &shared_dir, 2, 2, None, Vec::new())
        });
        let h2 = scope.spawn(|| -> Result<()> {
            let r = Repository::open(&f.repo)?;
            let e = Axis48Encoder::default();
            scry::run_export_adapter(
                &r,
                &f.data_root(),
                &e,
                &shared_dir,
                200,
                16,
                Some(&c3),
                Vec::new(),
            )
        });
        h1.join().expect("export thread 1 panicked")?;
        h2.join().expect("export thread 2 panicked")?;
        Ok(())
    })?;
    let final_manifest: Value =
        serde_json::from_slice(&fs::read(shared_dir.join("manifest.json"))?)?;
    let final_vectors_name = final_manifest["vectors_file"].as_str().unwrap();
    let final_vectors = fs::read(shared_dir.join(final_vectors_name))?;
    assert_eq!(
        final_manifest["vectors_sha256"],
        format!("{:x}", Sha256::digest(&final_vectors))
    );

    // Invalid parameters and DisabledEncoder are rejected cleanly.
    assert!(
        scry::run_export_adapter(
            &repo,
            &f.data_root(),
            &enc,
            &out_dir,
            0,
            16,
            None,
            Vec::new()
        )
        .is_err()
    );
    assert!(
        scry::run_export_adapter(
            &repo,
            &f.data_root(),
            &enc,
            &out_dir,
            10,
            0,
            None,
            Vec::new()
        )
        .is_err()
    );
    assert!(
        scry::run_export_adapter(
            &repo,
            &f.data_root(),
            &DisabledEncoder,
            &out_dir,
            10,
            16,
            None,
            Vec::new()
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn benchmark_adapter_enforces_cutoff_reachability_and_compares_holdout_metrics() -> Result<()> {
    let f = Fixture::new()?;
    f.write("a_decoy.rs", b"fn decoy() {}")?;
    f.write("z_target.rs", b"fn target() {}")?;
    f.commit(1, "initial")?;
    let c1 = f.git(&["rev-parse", "HEAD"], 1)?;

    // Pre-cutoff commit on main (day 3).
    f.write("z_target.rs", b"fn target() { /* cutoff */ }")?;
    f.commit(3, "Prepare cutoff state")?;
    let cutoff_commit = f.git(&["rev-parse", "HEAD"], 3)?;
    let cutoff_time: i64 = f
        .git(&["show", "-s", "--format=%ct", &cutoff_commit], 3)?
        .parse()
        .context("parsing cutoff committer time")?;

    // Strictly post-cutoff holdout commit (day 4, child of cutoff): fixes z_target.rs.
    // Raw semantic favors a_decoy.rs (MRR 0.5); rotated adapter favors z_target.rs (MRR 1.0).
    f.write("z_target.rs", b"fn target() { /* holdout fix */ }")?;
    f.commit(4, "Fix holdout regression")?;

    // Backdated descendant (day 2 <= cutoff day 3): must be excluded from Adapter cases.
    f.write("a_decoy.rs", b"fn decoy() { /* backdated */ }")?;
    f.commit(2, "Backdated cleanup")?;

    // Side branch off c1 (does not reach cutoff_commit) committed on day 6 > day 3, merged on day 7.
    f.git(&["checkout", "-b", "side", &c1], 6)?;
    f.write("side.rs", b"fn cold() {}")?;
    f.commit(6, "Add side file")?;
    f.write("side.rs", b"fn cold() { /* side fix */ }")?;
    f.commit(6, "Fix side module")?;
    f.git(&["checkout", "main"], 7)?;
    f.git(&["merge", "--no-ff", "side", "-m", "Merge side"], 7)?;

    let enc = Axis48Encoder::default();

    // Default benchmark never reads repo-local adapter.json, even if corrupted.
    let repo_adapter = repo_adapter_path(&f, &f.repo)?;
    fs::write(&repo_adapter, "{corrupted")?;
    let default_report = f.benchmark_output(&f.repo, &enc)?;
    assert!(
        !default_report.contains("Adapter cases:"),
        "{default_report}"
    );

    // Explicit --adapter with valid cutoff scores ONLY the single strictly post-cutoff reachable case.
    let eval_adapter = f.home.join("eval-adapter.json");
    fs::write(
        &eval_adapter,
        rotate_0_to_1_adapter("lateon-48-fixture", Some((&cutoff_commit, cutoff_time))).to_string(),
    )?;
    let report = f.benchmark_output_with_adapter(&f.repo, &enc, Some(&eval_adapter))?;
    assert_eq!(field(&report, "Adapter cases"), "1");
    assert_eq!(field(&report, "Adapter baseline MRR"), "0.500000");
    assert_eq!(field(&report, "Adapter MRR"), "1.000000");
    assert_eq!(field(&report, "Adapter baseline Recall@5"), "1.000000");
    assert_eq!(field(&report, "Adapter Recall@5"), "1.000000");

    // Model-key mismatch falls back cleanly to identity on the holdout case.
    let mismatched = f.home.join("mismatched-adapter.json");
    fs::write(
        &mismatched,
        rotate_0_to_1_adapter("other-model", Some((&cutoff_commit, cutoff_time))).to_string(),
    )?;
    let mismatch_report = f.benchmark_output_with_adapter(&f.repo, &enc, Some(&mismatched))?;
    assert_eq!(field(&mismatch_report, "Adapter cases"), "1");
    assert_eq!(field(&mismatch_report, "Adapter baseline MRR"), "0.500000");
    assert_eq!(field(&mismatch_report, "Adapter MRR"), "0.500000");

    // Adapter missing cutoff metadata is refused in benchmark.
    let no_cutoff = f.home.join("no-cutoff-adapter.json");
    fs::write(
        &no_cutoff,
        rotate_0_to_1_adapter("lateon-48-fixture", None).to_string(),
    )?;
    let err = f
        .benchmark_output_with_adapter(&f.repo, &enc, Some(&no_cutoff))
        .unwrap_err()
        .to_string();
    assert!(err.contains("cutoff_commit"), "{err}");

    // Unknown schema_version without cutoff is refused, while with cutoff it falls back to identity.
    let unknown_no_cutoff = f.home.join("unknown-no-cutoff.json");
    fs::write(&unknown_no_cutoff, r#"{"schema_version": 2}"#)?;
    assert!(
        f.benchmark_output_with_adapter(&f.repo, &enc, Some(&unknown_no_cutoff))
            .is_err()
    );
    let unknown_with_cutoff = f.home.join("unknown-with-cutoff.json");
    fs::write(
        &unknown_with_cutoff,
        json!({
            "schema_version": 2,
            "cutoff_commit": cutoff_commit,
            "cutoff_committed_at": cutoff_time,
        })
        .to_string(),
    )?;
    let unknown_report =
        f.benchmark_output_with_adapter(&f.repo, &enc, Some(&unknown_with_cutoff))?;
    assert_eq!(field(&unknown_report, "Adapter cases"), "1");
    assert_eq!(field(&unknown_report, "Adapter baseline MRR"), "0.500000");
    assert_eq!(field(&unknown_report, "Adapter MRR"), "0.500000");

    // Epoch-0 exact-identity adapter (l2_normalize: false, zero weights/bias) reuses baseline
    // scores without re-scoring while still enforcing query dimension validation.
    let exact_identity = f.home.join("exact-identity-adapter.json");
    fs::write(
        &exact_identity,
        json!({
            "schema_version": 1,
            "model_key": "lateon-48-fixture",
            "dim": DIM,
            "l2_normalize": false,
            "weight": vec![vec![0.0_f32; DIM]; DIM],
            "bias": vec![0.0_f32; DIM],
            "cutoff_commit": cutoff_commit,
            "cutoff_committed_at": cutoff_time,
        })
        .to_string(),
    )?;
    let identity_report = f.benchmark_output_with_adapter(&f.repo, &enc, Some(&exact_identity))?;
    assert_eq!(field(&identity_report, "Adapter cases"), "1");
    assert_eq!(field(&identity_report, "Adapter baseline MRR"), "0.500000");
    assert_eq!(field(&identity_report, "Adapter MRR"), "0.500000");

    let wrong_dim_identity = f.home.join("wrong-dim-identity.json");
    fs::write(
        &wrong_dim_identity,
        json!({
            "schema_version": 1,
            "model_key": "lateon-48-fixture",
            "dim": 4,
            "l2_normalize": false,
            "weight": vec![vec![0.0_f32; 4]; 4],
            "bias": vec![0.0_f32; 4],
            "cutoff_commit": cutoff_commit,
            "cutoff_committed_at": cutoff_time,
        })
        .to_string(),
    )?;
    assert!(
        f.benchmark_output_with_adapter(&f.repo, &enc, Some(&wrong_dim_identity))
            .is_err()
    );

    // Non-existent --adapter path fails loudly.
    assert!(
        f.benchmark_output_with_adapter(&f.repo, &enc, Some(&f.home.join("missing.json")))
            .is_err()
    );
    Ok(())
}

#[cfg(unix)]
#[test]
fn export_manifest_preserves_distinct_non_utf8_paths() -> Result<()> {
    use std::{ffi::OsStr, os::unix::ffi::OsStrExt};

    let f = Fixture::new()?;
    let path_a = f.repo.join(OsStr::from_bytes(b"x\xfe.rs"));
    let path_b = f.repo.join(OsStr::from_bytes(b"x\xff.rs"));
    fs::write(&path_a, b"fn target() {}")?;
    fs::write(&path_b, b"fn target() {}")?;
    f.commit(1, "initial")?;

    fs::write(&path_a, b"fn target() { /* changed */ }")?;
    f.commit(2, "Fix non-utf8 module")?;

    let enc = Axis48Encoder::default();
    let repo = Repository::open(&f.repo)?;
    let out_dir = f.home.join("export-non-utf8");
    scry::run_export_adapter(
        &repo,
        &f.data_root(),
        &enc,
        &out_dir,
        10,
        4,
        None,
        Vec::new(),
    )?;

    let manifest: Value = serde_json::from_slice(&fs::read(out_dir.join("manifest.json"))?)?;
    let files = manifest["files"].as_array().unwrap();
    assert_eq!(files.len(), 2);
    assert_eq!(files[0]["path"], files[1]["path"]);
    assert_ne!(files[0]["path_bytes"], files[1]["path_bytes"]);
    let raw_paths: Vec<Vec<u8>> = files
        .iter()
        .map(|entry| {
            entry["path_bytes"]
                .as_array()
                .unwrap()
                .iter()
                .map(|b| b.as_u64().unwrap() as u8)
                .collect()
        })
        .collect();
    assert!(raw_paths.contains(&b"x\xfe.rs".to_vec()));
    assert!(raw_paths.contains(&b"x\xff.rs".to_vec()));
    Ok(())
}
