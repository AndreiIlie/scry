use super::SemanticEncoder;
use crate::chunk::CHUNKER_VERSION;
use anyhow::{Context, Result};
use hf_hub::{Cache, Repo, RepoType, api::sync::ApiBuilder};
use ndarray::Array2;
use next_plaid_onnx::{Colbert, ExecutionProvider};
use sha2::{Digest, Sha256};
use std::env;
use std::fs::{self, File};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};

const MODEL: &str = "lightonai/LateOn-Code-edge";
const TOKENIZER: &str = "tokenizer.json";
const CONFIG: &str = "onnx_config.json";
const INT8: &str = "model_int8.onnx";
const FP32: &str = "model.onnx";
const WEIGHTS: [&str; 2] = [INT8, FP32];
const MAX_CPU_THREADS: usize = 4;
const RUNTIME_HELP: &str =
    "Set ORT_DYLIB_PATH to the Linux ONNX Runtime 1.23.x CPU library (libonnxruntime.so).";

fn load_library(path: &Path) -> Result<()> {
    ort::init_from(path)?.commit();
    Ok(())
}

/// Whether `path` is an ONNX Runtime that ort accepts, checked without ort's
/// own load: ort records its library as loaded even when loading fails.
#[cfg(not(feature = "bundled-ort"))]
fn usable(path: &Path) -> bool {
    use std::ffi::CStr;
    // SAFETY: opening the library runs its initialisers, as ort's own load does,
    // and its entry point and version string follow ONNX Runtime's C API.
    unsafe {
        let Ok(library) = libloading::Library::new(path) else {
            return false;
        };
        let Ok(get_base) = library
            .get::<unsafe extern "system" fn() -> *const ort::sys::OrtApiBase>(b"OrtGetApiBase")
        else {
            return false;
        };
        let base = get_base();
        if base.is_null() {
            return false;
        }
        CStr::from_ptr(((*base).GetVersionString)())
            .to_str()
            .ok()
            .and_then(|version| version.split('.').nth(1)?.parse::<u32>().ok())
            .is_some_and(|minor| minor >= ort::MINOR_VERSION)
    }
}

#[cfg(not(feature = "bundled-ort"))]
fn probe_prefix(prefix: &Path, pattern: &str) -> Option<PathBuf> {
    let pattern = format!("{}/{}", glob::Pattern::escape(prefix.to_str()?), pattern);
    glob::glob(&pattern)
        .expect("fixed library glob")
        .flatten()
        .find(|path| path.is_file() && usable(path))
}

fn init_runtime(explicit: Option<&Path>) -> Result<()> {
    if let Some(path) = explicit.filter(|p| !p.as_os_str().is_empty()) {
        return load_library(path).with_context(|| {
            format!(
                "Cannot load ORT_DYLIB_PATH '{}'. {RUNTIME_HELP}",
                path.display()
            )
        });
    }
    init_default_runtime()
}

/// Load ONNX Runtime alone, at most once per process.
///
/// ort records its library as loaded even when loading fails, so a second
/// attempt would report success with nothing loaded. Later calls repeat the
/// first outcome instead of trying again.
fn check_runtime() -> Result<()> {
    static LOADED: Mutex<Option<bool>> = Mutex::new(None);
    let mut loaded = LOADED.lock().unwrap_or_else(PoisonError::into_inner);
    match *loaded {
        Some(true) => Ok(()),
        Some(false) => anyhow::bail!("ONNX Runtime failed to load earlier in this process."),
        None => {
            let result = init_runtime(env::var_os("ORT_DYLIB_PATH").as_deref().map(Path::new));
            *loaded = Some(result.is_ok());
            result
        }
    }
}

/// Load the ONNX Runtime embedded at build time from a copy in Scry's data folder.
#[cfg(feature = "bundled-ort")]
fn init_default_runtime() -> Result<()> {
    const BUNDLED: &[u8] = include_bytes!(env!(
        "SCRY_ORT_LIB",
        "Set SCRY_ORT_LIB to the absolute path of the ONNX Runtime library to embed with bundled-ort."
    ));
    let dir = crate::store::data_root()?
        .join("onnxruntime")
        .join(format!("1.{}", ort::MINOR_VERSION));
    let path = write_library(&dir, BUNDLED)?;
    load_library(&path).with_context(|| {
        format!(
            "Cannot load the bundled ONNX Runtime from '{}'.",
            path.display()
        )
    })
}

/// Write `bytes` as the runtime library in `dir`, keeping an identical existing copy.
#[cfg(any(feature = "bundled-ort", test))]
fn write_library(dir: &Path, bytes: &[u8]) -> Result<PathBuf> {
    const NAME: &str = if cfg!(target_os = "macos") {
        "libonnxruntime.dylib"
    } else {
        "libonnxruntime.so"
    };
    let path = dir.join(NAME);
    if fs::metadata(&path).is_ok_and(|m| m.len() == bytes.len() as u64)
        && fs::read(&path).is_ok_and(|existing| existing == bytes)
    {
        return Ok(path);
    }
    fs::create_dir_all(dir)
        .map_err(anyhow::Error::from)
        .and_then(|()| {
            crate::store::write_atomic(&path, |file| Ok(io::Write::write_all(file, bytes)?))
        })
        .with_context(|| {
            format!(
                "Cannot write the bundled ONNX Runtime to '{}'.",
                path.display()
            )
        })?;
    Ok(path)
}

/// Load the first compatible ONNX Runtime found on this system.
#[cfg(not(feature = "bundled-ort"))]
fn init_default_runtime() -> Result<()> {
    let path = find_default_runtime()
        .with_context(|| format!("Cannot find a compatible ONNX Runtime. {RUNTIME_HELP}"))?;
    load_library(&path).with_context(|| {
        format!(
            "Cannot load ONNX Runtime from '{}'. {RUNTIME_HELP}",
            path.display()
        )
    })
}

#[cfg(not(feature = "bundled-ort"))]
fn find_default_runtime() -> Option<PathBuf> {
    for name in ["libonnxruntime.so", "libonnxruntime.so.1"] {
        // As ort resolves a bare name: beside the executable when there, else the loader's search.
        let path = env::current_exe()
            .ok()
            .and_then(|exe| Some(exe.parent()?.join(name)))
            .filter(|beside| beside.exists())
            .unwrap_or_else(|| PathBuf::from(name));
        if usable(&path) {
            return Some(path);
        }
    }

    let mut prefixes: Vec<PathBuf> = ["VIRTUAL_ENV", "CONDA_PREFIX"]
        .iter()
        .filter_map(env::var_os)
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .collect();
    if let Some(home) = env::home_dir() {
        prefixes
            .extend([".local", ".venv", "venv", "anaconda3", "miniconda3"].map(|p| home.join(p)));
    }
    prefixes.extend(["/usr", "/usr/local"].map(PathBuf::from));
    for prefix in &prefixes {
        let found = probe_prefix(prefix, "lib/libonnxruntime.so*").or_else(|| {
            probe_prefix(
                prefix,
                "lib/python*/site-packages/onnxruntime/capi/libonnxruntime.so*",
            )
        });
        if found.is_some() {
            return found;
        }
    }
    let uv = env::var_os("UV_CACHE_DIR")
        .map(PathBuf::from)
        .or_else(|| env::var_os("XDG_CACHE_HOME").map(|p| PathBuf::from(p).join("uv")))
        .or_else(|| env::home_dir().map(|p| p.join(".cache/uv")));
    probe_prefix(&uv?, "archive-v*/*/onnxruntime/capi/libonnxruntime.so*")
}

struct ModelFiles {
    dir: PathBuf,
    weights: &'static str,
}

impl ModelFiles {
    fn in_snapshot(dir: PathBuf) -> Option<Self> {
        if !dir.join(TOKENIZER).is_file() || !dir.join(CONFIG).is_file() {
            return None;
        }
        let weights = WEIGHTS.into_iter().find(|name| dir.join(name).is_file())?;
        Some(Self { dir, weights })
    }

    fn key(&self) -> Result<String> {
        let mut hash = Sha256::new();
        for value in [CHUNKER_VERSION, MODEL, self.weights] {
            hash.update(value.as_bytes());
            hash.update([0]);
        }
        for name in [self.weights, TOKENIZER, CONFIG] {
            let path = self.dir.join(name);
            let mut file =
                File::open(&path).with_context(|| format!("reading {}", path.display()))?;
            hash.update(file.metadata()?.len().to_le_bytes());
            io::copy(&mut file, &mut hash)?;
        }
        Ok(format!("{:x}", hash.finalize()))
    }
}

fn cached_model(repo_dir: &Path) -> Option<ModelFiles> {
    let snapshots = repo_dir.join("snapshots");
    if let Ok(revision) = fs::read_to_string(repo_dir.join("refs/main")) {
        let revision = revision.trim();
        if Path::new(revision).file_name() == Some(revision.as_ref())
            && let Some(files) = ModelFiles::in_snapshot(snapshots.join(revision))
        {
            return Some(files);
        }
    }
    let mut dirs: Vec<_> = fs::read_dir(snapshots)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .collect();
    dirs.sort_unstable();
    dirs.into_iter().find_map(ModelFiles::in_snapshot)
}

fn local_model() -> Option<ModelFiles> {
    let repo = Repo::model(MODEL.to_owned());
    cached_model(&Cache::from_env().path().join(repo.folder_name()))
}

fn resolve_model() -> Result<ModelFiles> {
    if let Some(files) = local_model() {
        return Ok(files);
    }

    let repo = Repo::model(MODEL.to_owned());
    let api = ApiBuilder::from_env()
        .with_token(None)
        .with_progress(false)
        .build()?;
    let info = api.repo(repo).info()?;
    let weights = WEIGHTS
        .into_iter()
        .find(|name| info.siblings.iter().any(|f| f.rfilename == *name))
        .context("revision contains neither model_int8.onnx nor model.onnx")?;
    let pinned = api.repo(Repo::with_revision(
        MODEL.to_owned(),
        RepoType::Model,
        info.sha,
    ));
    pinned.get(TOKENIZER)?;
    pinned.get(CONFIG)?;
    let path = pinned.get(weights)?;
    Ok(ModelFiles {
        dir: path
            .parent()
            .context("missing model snapshot directory")?
            .to_owned(),
        weights,
    })
}

fn cpu_threads(available: usize) -> usize {
    available.clamp(1, MAX_CPU_THREADS)
}

pub struct OnnxEncoder {
    model: Colbert,
    key: String,
}

impl OnnxEncoder {
    /// Load the model, downloading it when the Hugging Face cache lacks it.
    pub fn load() -> Result<Self> {
        check_runtime()?;
        Self::from_files(resolve_model().with_context(|| {
            format!("Cannot load {MODEL}. Check Hugging Face access or cache a snapshot with {TOKENIZER}, {CONFIG}, and {INT8} or {FP32}.")
        })?)
    }

    /// Load the model only if the Hugging Face cache holds it.
    pub fn load_cached() -> Result<Self> {
        check_runtime()?;
        Self::from_files(
            local_model()
                .with_context(|| format!("{MODEL} is not in the local Hugging Face cache."))?,
        )
    }

    fn from_files(files: ModelFiles) -> Result<Self> {
        let threads = std::thread::available_parallelism().map_or(MAX_CPU_THREADS, |n| n.get());
        let model = Colbert::builder(&files.dir)
            .with_execution_provider(ExecutionProvider::Cpu)
            .with_threads(cpu_threads(threads))
            .with_quantized(files.weights == INT8)
            .with_batch_size(1)
            .build()
            .with_context(|| {
                format!("Cannot initialize {MODEL} from {}. Verify the cached {} and tokenizer/config files.",
                    files.dir.display(), files.weights)
            })?;
        Ok(Self {
            model,
            key: files.key()?,
        })
    }
}

impl SemanticEncoder for OnnxEncoder {
    fn model_key(&self) -> Option<&str> {
        Some(&self.key)
    }

    fn encode_query(&self, query: &str) -> Result<Array2<f32>> {
        self.model
            .encode_queries(&[query])?
            .pop()
            .context("encoder returned no query embedding")
    }

    fn encode_documents(&self, texts: &[&str]) -> Result<Vec<Array2<f32>>> {
        self.model.encode_documents(texts, None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn cpu_sessions_use_up_to_four_available_threads() {
        assert_eq!([0, 1, 2, 4, 20].map(cpu_threads), [1, 1, 2, 4, 4]);
    }

    #[test]
    fn explicit_missing_runtime_names_the_path_and_remedy() {
        let missing = tempdir().unwrap().path().join("missing.so");
        let err = init_runtime(Some(&missing)).unwrap_err().to_string();
        for required in [
            "ORT_DYLIB_PATH",
            "1.23.x",
            "libonnxruntime.so",
            missing.to_str().unwrap(),
        ] {
            assert!(err.contains(required), "{err}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn bundled_library_is_written_once_and_replaced_when_different() {
        use std::os::unix::fs::MetadataExt;
        let temp = tempdir().unwrap();
        let dir = temp.path().join("onnxruntime/1.23");
        let path = write_library(&dir, b"runtime").unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"runtime");
        let inode = fs::metadata(&path).unwrap().ino();
        assert_eq!(write_library(&dir, b"runtime").unwrap(), path);
        assert_eq!(fs::metadata(&path).unwrap().ino(), inode);
        assert_eq!(write_library(&dir, b"changed").unwrap(), path);
        assert_eq!(fs::read(&path).unwrap(), b"changed");
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
    }

    #[test]
    fn cache_uses_one_complete_snapshot_and_hashes_its_selected_files() {
        let temp = tempdir().unwrap();
        let dir = temp.path();
        let first = dir.join("snapshots/a");
        let second = dir.join("snapshots/b");
        fs::create_dir_all(&first).unwrap();
        fs::create_dir_all(&second).unwrap();
        fs::create_dir_all(dir.join("refs")).unwrap();
        fs::write(dir.join("refs/main"), "b\n").unwrap();
        for name in [TOKENIZER, CONFIG] {
            fs::write(first.join(name), name).unwrap();
        }
        fs::write(second.join(INT8), b"model").unwrap();
        assert!(cached_model(dir).is_none());
        fs::write(first.join(FP32), b"model").unwrap();
        assert_eq!(cached_model(dir).unwrap().weights, FP32);
        for name in [TOKENIZER, CONFIG, FP32] {
            fs::write(second.join(name), name).unwrap();
        }
        let files = cached_model(dir).unwrap();
        assert_eq!(files.dir, second);
        assert_eq!(files.weights, INT8);
        let mut key = files.key().unwrap();
        for name in [TOKENIZER, CONFIG, INT8] {
            fs::write(second.join(name), b"changed").unwrap();
            let changed = files.key().unwrap();
            assert_ne!(key, changed);
            key = changed;
        }
    }
}
