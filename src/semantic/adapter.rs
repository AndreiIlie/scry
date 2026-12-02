//! Per-repository query-side residual adapter over frozen semantic vectors.

use std::{
    borrow::Cow,
    fs, io,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, ensure};
use ndarray::{Array1, Array2, Axis};
use serde::{Deserialize, Serialize};

use crate::{git::Repository, store};

pub const SCHEMA_VERSION: u64 = 1;
const NORM_EPS: f32 = 1e-12;

fn default_l2_normalize() -> bool {
    true
}

#[derive(Debug, Deserialize, Serialize)]
struct AdapterFile {
    schema_version: u64,
    model_key: String,
    dim: usize,
    #[serde(default = "default_l2_normalize")]
    l2_normalize: bool,
    weight: Vec<Vec<f32>>,
    bias: Vec<f32>,
    #[serde(default)]
    cutoff_commit: Option<String>,
    #[serde(default)]
    cutoff_committed_at: Option<i64>,
    #[serde(default)]
    train_cases: Option<usize>,
    #[serde(default)]
    val_cases: Option<usize>,
    #[serde(default)]
    best_epoch: Option<usize>,
    #[serde(default)]
    best_val_loss: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdapterCutoff {
    pub commit: String,
    pub committed_at: i64,
}

#[derive(Debug, Clone)]
pub struct QueryAdapter {
    dim: usize,
    l2_normalize: bool,
    is_identity: bool,
    weight: Array2<f32>,
    bias: Array1<f32>,
}

#[derive(Debug, Clone)]
pub struct BenchmarkAdapter {
    pub cutoff: AdapterCutoff,
    pub adapter: Option<QueryAdapter>,
}

impl QueryAdapter {
    fn from_file(file: &AdapterFile, path: &Path) -> Result<Self> {
        ensure!(
            file.dim > 0,
            "invalid adapter {}: dim must be positive",
            path.display()
        );
        ensure!(
            file.weight.len() == file.dim && file.weight.iter().all(|row| row.len() == file.dim),
            "invalid adapter {}: weight must have shape {}x{}",
            path.display(),
            file.dim,
            file.dim
        );
        ensure!(
            file.bias.len() == file.dim,
            "invalid adapter {}: bias must have length {}",
            path.display(),
            file.dim
        );
        let mut flat = Vec::with_capacity(file.dim * file.dim);
        for row in &file.weight {
            for &value in row {
                ensure!(
                    value.is_finite(),
                    "invalid adapter {}: weight contains non-finite value",
                    path.display()
                );
                flat.push(value);
            }
        }
        for &value in &file.bias {
            ensure!(
                value.is_finite(),
                "invalid adapter {}: bias contains non-finite value",
                path.display()
            );
        }
        let weight = Array2::from_shape_vec((file.dim, file.dim), flat)
            .with_context(|| format!("invalid adapter {}", path.display()))?;
        let bias = Array1::from_vec(file.bias.clone());
        let is_identity = !file.l2_normalize
            && weight.iter().all(|&v| v == 0.0)
            && bias.iter().all(|&v| v == 0.0);
        Ok(Self {
            dim: file.dim,
            l2_normalize: file.l2_normalize,
            is_identity,
            weight,
            bias,
        })
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Apply `q' = L2Norm(q + q @ W^T + b)` row-wise to a query token matrix.
    /// Returns `Cow::Borrowed` when the query is empty or this adapter is exact identity.
    pub fn transform<'a>(&self, query: &'a Array2<f32>) -> Result<Cow<'a, Array2<f32>>> {
        ensure!(
            query.ncols() == self.dim,
            "adapter dimension {} does not match query dimension {}",
            self.dim,
            query.ncols()
        );
        if query.nrows() == 0 || self.is_identity {
            return Ok(Cow::Borrowed(query));
        }
        let mut out = query.dot(&self.weight.t());
        out += query;
        for mut row in out.axis_iter_mut(Axis(0)) {
            for (value, &b) in row.iter_mut().zip(&self.bias) {
                *value += b;
            }
            if self.l2_normalize {
                let norm = row.iter().map(|&v| v * v).sum::<f32>().sqrt().max(NORM_EPS);
                for value in row.iter_mut() {
                    *value /= norm;
                }
            }
        }
        Ok(Cow::Owned(out))
    }
}

pub fn path(repo: &Repository, data: &Path) -> Result<PathBuf> {
    Ok(store::repo_data_dir(repo, data)?.join("adapter.json"))
}

fn load_from_bytes(
    bytes: &[u8],
    path: &Path,
    model_key: Option<&str>,
) -> Result<Option<QueryAdapter>> {
    #[derive(Deserialize)]
    struct Version {
        schema_version: u64,
    }
    let invalid = || format!("invalid adapter {}", path.display());
    let version: Version = serde_json::from_slice(bytes).with_context(invalid)?;
    if version.schema_version != SCHEMA_VERSION {
        return Ok(None);
    }
    let file: AdapterFile = serde_json::from_slice(bytes).with_context(invalid)?;
    let adapter = QueryAdapter::from_file(&file, path)?;
    Ok((model_key == Some(file.model_key.as_str())).then_some(adapter))
}

/// Load an optional repo-local adapter for `scry locate`.
/// Missing files, unknown schema versions, or mismatched `model_key` fall back to identity (`None`).
pub fn load(path: &Path, model_key: Option<&str>) -> Result<Option<QueryAdapter>> {
    let bytes = match fs::read(path) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        bytes => bytes.with_context(|| format!("reading {}", path.display()))?,
    };
    load_from_bytes(&bytes, path, model_key)
}

/// Load an explicit adapter for `scry benchmark --adapter <PATH>`.
/// Requires a readable file and cutoff metadata for every schema version; falls back to
/// identity on unknown schema version or `model_key` mismatch while preserving the cutoff.
pub fn load_for_benchmark(path: &Path, model_key: Option<&str>) -> Result<BenchmarkAdapter> {
    #[derive(Deserialize)]
    struct CutoffHeader {
        #[serde(default)]
        cutoff_commit: Option<String>,
        #[serde(default)]
        cutoff_committed_at: Option<i64>,
    }

    let bytes = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let invalid = || format!("invalid adapter {}", path.display());
    let header: CutoffHeader = serde_json::from_slice(&bytes).with_context(invalid)?;
    let commit = header
        .cutoff_commit
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .with_context(|| {
            format!(
                "adapter {} is missing cutoff_commit required for benchmark evaluation",
                path.display()
            )
        })?
        .to_owned();
    let committed_at = header.cutoff_committed_at.with_context(|| {
        format!(
            "adapter {} is missing cutoff_committed_at required for benchmark evaluation",
            path.display()
        )
    })?;
    let adapter = load_from_bytes(&bytes, path, model_key)?;
    Ok(BenchmarkAdapter {
        cutoff: AdapterCutoff {
            commit,
            committed_at,
        },
        adapter,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;
    use serde_json::json;

    fn zero_adapter_json(model_key: &str, dim: usize, with_cutoff: bool) -> serde_json::Value {
        let mut obj = json!({
            "schema_version": 1,
            "model_key": model_key,
            "dim": dim,
            "l2_normalize": true,
            "weight": vec![vec![0.0_f32; dim]; dim],
            "bias": vec![0.0_f32; dim],
        });
        if with_cutoff {
            obj["cutoff_commit"] = json!("0123456789abcdef0123456789abcdef01234567");
            obj["cutoff_committed_at"] = json!(1_700_000_000_i64);
        }
        obj
    }

    #[test]
    fn residual_transform_preserves_unit_identity_and_applies_48x48_rotation_and_bias() -> Result<()>
    {
        let dir = tempfile::tempdir()?;
        let file = dir.path().join("adapter.json");

        // Zero weights + zero bias keep unit-norm 48-dim vectors identical.
        fs::write(&file, zero_adapter_json("m1", 48, false).to_string())?;
        let identity = load(&file, Some("m1"))?.unwrap();
        assert_eq!(identity.dim(), 48);
        let mut unit = Array2::<f32>::zeros((2, 48));
        unit[[0, 0]] = 0.6;
        unit[[0, 1]] = 0.8;
        unit[[1, 47]] = -1.0;
        let out = identity.transform(&unit)?;
        for (a, b) in out.iter().zip(unit.iter()) {
            assert!((a - b).abs() < 1e-6, "{a} != {b}");
        }

        // Zero rows stay finite (zeros), empty matrices stay empty, dim mismatch errors.
        let zeros = Array2::<f32>::zeros((1, 48));
        assert_eq!(identity.transform(&zeros)?.as_ref(), &zeros);
        let empty = Array2::<f32>::zeros((0, 48));
        let empty_out = identity.transform(&empty)?;
        assert!(matches!(empty_out, Cow::Borrowed(_)));
        assert_eq!(empty_out.shape(), &[0, 48]);
        assert!(identity.transform(&Array2::<f32>::zeros((1, 4))).is_err());

        // Non-trivial 48x48 residual: rotate coordinate 0 into coordinate 1 and add bias on 2.
        let mut weight = vec![vec![0.0_f32; 48]; 48];
        weight[0][0] = -1.0; // cancels q[0]
        weight[1][0] = 3.0; // moves 3 * q[0] into coord 1
        let mut bias = vec![0.0_f32; 48];
        bias[2] = 4.0;
        let payload = json!({
            "schema_version": 1,
            "model_key": "m1",
            "dim": 48,
            "l2_normalize": true,
            "weight": weight,
            "bias": bias,
        });
        fs::write(&file, payload.to_string())?;
        let adapter = load(&file, Some("m1"))?.unwrap();
        let mut q = Array2::<f32>::zeros((1, 48));
        q[[0, 0]] = 1.0;
        let transformed = adapter.transform(&q)?;
        // Pre-norm: [0, 3, 4, 0, ...], norm = 5 -> [0, 0.6, 0.8, 0, ...]
        assert!(transformed[[0, 0]].abs() < 1e-6);
        assert!((transformed[[0, 1]] - 0.6).abs() < 1e-6);
        assert!((transformed[[0, 2]] - 0.8).abs() < 1e-6);

        // Epoch-0 exact identity (zero weights/bias, l2_normalize: false) short-circuits without
        // arithmetic or renormalization, preserving both rounding-sensitive values and -0.0 bits.
        let mut exact_identity_json = zero_adapter_json("m1", 48, false);
        exact_identity_json["l2_normalize"] = json!(false);
        fs::write(&file, exact_identity_json.to_string())?;
        let exact_identity = load(&file, Some("m1"))?.unwrap();
        let mut half_sqrt = Array2::<f32>::zeros((1, 48));
        half_sqrt[[0, 0]] = 0.70710677;
        half_sqrt[[0, 1]] = 0.70710677;
        half_sqrt[[0, 2]] = -0.0_f32;
        // Normalizing zero-weight adapter returns Owned, alters 0.70710677, and drops -0.0 sign bit.
        let normalized = identity.transform(&half_sqrt)?;
        assert!(matches!(normalized, Cow::Owned(_)));
        assert_ne!(normalized[[0, 0]].to_bits(), half_sqrt[[0, 0]].to_bits());
        assert_ne!(normalized[[0, 2]].to_bits(), half_sqrt[[0, 2]].to_bits());
        // Exact-identity adapter returns Borrowed and preserves every bit, including -0.0.
        let unchanged = exact_identity.transform(&half_sqrt)?;
        assert!(matches!(unchanged, Cow::Borrowed(_)));
        for (a, b) in unchanged.iter().zip(half_sqrt.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        // l2_normalize: false with non-zero weights skips normalization and returns Owned.
        let raw_payload = json!({
            "schema_version": 1,
            "model_key": "m1",
            "dim": 2,
            "l2_normalize": false,
            "weight": [[1.0, 0.0], [0.0, 0.0]],
            "bias": [0.5, -1.0],
        });
        fs::write(&file, raw_payload.to_string())?;
        let raw = load(&file, Some("m1"))?.unwrap();
        let raw_input = array![[2.0, 3.0]];
        let raw_out = raw.transform(&raw_input)?;
        assert!(matches!(raw_out, Cow::Owned(_)));
        assert_eq!(raw_out.as_ref(), &array![[4.5, 2.0]]);
        Ok(())
    }

    #[test]
    fn locate_and_benchmark_loaders_enforce_fallback_validation_and_cutoff() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let file = dir.path().join("adapter.json");

        // Missing file: identity fallback in locate, error in benchmark.
        assert!(load(&file, Some("m1"))?.is_none());
        assert!(load_for_benchmark(&file, Some("m1")).is_err());

        // Valid without cutoff: loads in locate, refused in benchmark.
        fs::write(&file, zero_adapter_json("m1", 4, false).to_string())?;
        assert!(load(&file, Some("m1"))?.is_some());
        assert!(load(&file, Some("other"))?.is_none());
        assert!(load(&file, None)?.is_none());
        assert!(load_for_benchmark(&file, Some("m1")).is_err());

        // Valid with cutoff: active on match, identity fallback with cutoff on model_key mismatch.
        fs::write(&file, zero_adapter_json("m1", 4, true).to_string())?;
        let active = load_for_benchmark(&file, Some("m1"))?;
        assert!(active.adapter.is_some());
        let expected_cutoff = AdapterCutoff {
            commit: "0123456789abcdef0123456789abcdef01234567".to_owned(),
            committed_at: 1_700_000_000,
        };
        assert_eq!(active.cutoff, expected_cutoff);
        let mismatched = load_for_benchmark(&file, Some("other"))?;
        assert!(mismatched.adapter.is_none());
        assert_eq!(mismatched.cutoff, expected_cutoff);

        // Unknown schema_version falls back in locate, requires cutoff in benchmark,
        // and preserves cutoff with identity fallback when cutoff is present.
        fs::write(&file, r#"{"schema_version": 2, "future": true}"#)?;
        assert!(load(&file, Some("m1"))?.is_none());
        assert!(load_for_benchmark(&file, Some("m1")).is_err());

        fs::write(
            &file,
            json!({
                "schema_version": 2,
                "cutoff_commit": expected_cutoff.commit,
                "cutoff_committed_at": expected_cutoff.committed_at,
                "future": true,
            })
            .to_string(),
        )?;
        assert!(load(&file, Some("m1"))?.is_none());
        let future = load_for_benchmark(&file, Some("m1"))?;
        assert!(future.adapter.is_none());
        assert_eq!(future.cutoff, expected_cutoff);

        // Malformed JSON, wrong dimensions, zero dim, and non-finite values fail loudly.
        for bad in [
            "{".to_owned(),
            r#"{"schema_version": 1}"#.to_owned(),
            json!({
                "schema_version": 1, "model_key": "m1", "dim": 0,
                "weight": [], "bias": []
            })
            .to_string(),
            json!({
                "schema_version": 1, "model_key": "m1", "dim": 2,
                "weight": [[0.0, 0.0]], "bias": [0.0, 0.0]
            })
            .to_string(),
            json!({
                "schema_version": 1, "model_key": "m1", "dim": 2,
                "weight": [[0.0, 0.0], [0.0]], "bias": [0.0, 0.0]
            })
            .to_string(),
            json!({
                "schema_version": 1, "model_key": "m1", "dim": 2,
                "weight": [[0.0, 0.0], [0.0, 0.0]], "bias": [0.0]
            })
            .to_string(),
        ] {
            fs::write(&file, bad)?;
            assert!(load(&file, Some("m1")).is_err());
            assert!(load_for_benchmark(&file, Some("m1")).is_err());
        }

        // Non-finite weights and bias (overflowed f32 in JSON and direct NaN/Inf) are rejected.
        for (label, weight, bias) in [
            ("weight +inf", "[[1e39, 0.0], [0.0, 0.0]]", "[0.0, 0.0]"),
            ("weight -inf", "[[-1e39, 0.0], [0.0, 0.0]]", "[0.0, 0.0]"),
            ("bias +inf", "[[0.0, 0.0], [0.0, 0.0]]", "[1e39, 0.0]"),
            ("bias -inf", "[[0.0, 0.0], [0.0, 0.0]]", "[0.0, -1e39]"),
        ] {
            let raw_json = format!(
                r#"{{"schema_version":1,"model_key":"m1","dim":2,"weight":{weight},"bias":{bias},"cutoff_commit":"{}","cutoff_committed_at":1}}"#,
                expected_cutoff.commit
            );
            fs::write(&file, raw_json)?;
            let err = load(&file, Some("m1")).unwrap_err().to_string();
            assert!(err.contains("non-finite"), "{label}: {err}");
            let bench_err = load_for_benchmark(&file, Some("m1"))
                .unwrap_err()
                .to_string();
            assert!(bench_err.contains("non-finite"), "{label}: {bench_err}");
        }
        for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let bad_weight = AdapterFile {
                schema_version: 1,
                model_key: "m1".to_owned(),
                dim: 2,
                l2_normalize: true,
                weight: vec![vec![bad_val, 0.0], vec![0.0, 0.0]],
                bias: vec![0.0, 0.0],
                cutoff_commit: None,
                cutoff_committed_at: None,
                train_cases: None,
                val_cases: None,
                best_epoch: None,
                best_val_loss: None,
            };
            assert!(
                QueryAdapter::from_file(&bad_weight, &file)
                    .unwrap_err()
                    .to_string()
                    .contains("non-finite")
            );
            let bad_bias = AdapterFile {
                weight: vec![vec![0.0, 0.0], vec![0.0, 0.0]],
                bias: vec![0.0, bad_val],
                ..bad_weight
            };
            assert!(
                QueryAdapter::from_file(&bad_bias, &file)
                    .unwrap_err()
                    .to_string()
                    .contains("non-finite")
            );
        }
        Ok(())
    }
}
