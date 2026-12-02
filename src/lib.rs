mod agent;
pub use agent::run_install_agent;
mod benchmark;
pub mod chunk;
mod export;
pub mod git;
mod history;
mod index;
mod rank;
pub mod semantic;
mod slice;
pub use slice::{Slice, run_slice};
pub mod store;
mod train;
mod warmup;
pub use warmup::BACKGROUND_CHILD_FLAG;

use std::{collections::HashSet, io::Write, path::Path};

use anyhow::{Context, Result, ensure};
use git::Repository;
use semantic::{
    DisabledEncoder, SemanticEncoder, adapter,
    cache::{ActiveFiles, SemanticCache},
};

pub fn run_locate(
    repo: &Repository,
    data_dir: &Path,
    query: &str,
    encoder: &dyn SemanticEncoder,
    out: impl Write,
) -> Result<()> {
    run_locate_output(repo, data_dir, query, encoder, false, out)
}

/// Rank with the encoder `load_encoder` gives. While a warm-up runs, rank by text and
/// Git history alone instead, after `check_runtime` shows ONNX Runtime still loads.
#[allow(clippy::too_many_arguments)]
pub fn run_locate_command<E: SemanticEncoder>(
    repo: &Repository,
    data_dir: &Path,
    query: &str,
    json: bool,
    check_runtime: impl FnOnce() -> Result<()>,
    load_encoder: impl FnOnce() -> Result<E>,
    out: impl Write,
    mut err: impl Write,
) -> Result<()> {
    if warmup::running(repo, data_dir)? {
        check_runtime()?;
        writeln!(
            err,
            "scry: warming up; ranked by text and Git history until it finishes"
        )?;
        return locate_output(repo, data_dir, query, &DisabledEncoder, false, json, out);
    }
    run_locate_output(repo, data_dir, query, &load_encoder()?, json, out)
}

pub fn run_locate_output(
    repo: &Repository,
    data_dir: &Path,
    query: &str,
    encoder: &dyn SemanticEncoder,
    json: bool,
    out: impl Write,
) -> Result<()> {
    locate_output(repo, data_dir, query, encoder, true, json, out)
}

/// Without `saved`, rank with equal weights and no query adapter, reading neither file.
fn locate_output(
    repo: &Repository,
    data_dir: &Path,
    query: &str,
    encoder: &dyn SemanticEncoder,
    saved: bool,
    json: bool,
    mut out: impl Write,
) -> Result<()> {
    let mut db = store::open_at(repo, data_dir)?;
    let head = repo.head()?;
    store::mine(&mut db, repo, &head)?;
    let paths = rank::live(repo, &mut db, &head, query, data_dir, encoder, saved, json)?;
    if json {
        #[derive(serde::Serialize)]
        struct Hit<'a> {
            path: std::borrow::Cow<'a, str>,
            #[serde(skip_serializing_if = "Option::is_none")]
            path_bytes: Option<&'a [u8]>,
            score: f64,
            span: &'a Option<chunk::SourceSpan>,
        }
        let hits: Vec<_> = paths
            .iter()
            .map(|entry| Hit {
                path: String::from_utf8_lossy(&entry.path),
                path_bytes: std::str::from_utf8(&entry.path)
                    .is_err()
                    .then_some(&entry.path),
                score: entry.score,
                span: &entry.span,
            })
            .collect();
        serde_json::to_writer(&mut out, &hits)?;
        writeln!(out)?;
        return Ok(());
    }
    for entry in paths {
        write!(out, "{}\t", entry.score)?;
        if entry.path.iter().any(u8::is_ascii_control) || entry.path.starts_with(b"\"") {
            write!(out, "\"{}\"", entry.path.escape_ascii())?;
        } else {
            out.write_all(&entry.path)?;
        }
        writeln!(out)?;
    }
    Ok(())
}

pub fn run_benchmark(
    repo: &Repository,
    data_dir: &Path,
    encoder: &dyn SemanticEncoder,
    adapter_path: Option<&Path>,
    out: impl Write,
) -> Result<()> {
    let mut db = store::open_at(repo, data_dir)?;
    let head = repo.head()?;
    store::mine(&mut db, repo, &head)?;
    let cache = encoder
        .model_key()
        .map(|_| SemanticCache::open_at(repo, data_dir))
        .transpose()?;
    benchmark::evaluate(repo, &mut db, &head, cache, encoder, adapter_path)?.write(out)
}

pub const DEFAULT_TRAIN_MAX_CASES: usize = 200;
pub const DEFAULT_EXPORT_NEGATIVES: usize = 16;

/// Train on the newest usable historical cases at HEAD, at most max_cases of them.
pub fn run_train(
    repo: &Repository,
    data_dir: &Path,
    encoder: &dyn SemanticEncoder,
    max_cases: usize,
    out: impl Write,
) -> Result<()> {
    ensure!(max_cases > 0, "max cases must be at least 1");
    let mut db = store::open_at(repo, data_dir)?;
    let head = repo.head()?;
    store::mine(&mut db, repo, &head)?;
    let cache = encoder
        .model_key()
        .map(|_| SemanticCache::open_at(repo, data_dir))
        .transpose()?;
    let path = rank::model::path(repo, data_dir)?;
    train::train(
        repo,
        &mut db,
        &head,
        cache,
        encoder,
        max_cases,
        &path,
        |_| Ok(()),
    )?
    .write(out)
}

pub enum Init {
    /// Run the whole warm-up in this process.
    Foreground,
    /// Read Git history here, then continue in a background process.
    Background,
    /// Continue a warm-up whose lock this process received as its standard input,
    /// encoding and training at the commit whose history and index it prepared.
    BackgroundChild { head: String },
}

/// Mine history, index HEAD, encode its committed files and train the ranker, holding
/// the repository's warm-up throughout. Progress goes to `err`, the training report to `out`.
pub fn run_init<E: SemanticEncoder>(
    repo: &Repository,
    data_dir: &Path,
    mode: Init,
    load_encoder: impl FnOnce() -> Result<E>,
    out: impl Write,
    mut err: impl Write,
) -> Result<()> {
    let warmup = match mode {
        Init::BackgroundChild { .. } => None,
        Init::Foreground | Init::Background => match warmup::start(repo, data_dir)? {
            Some(warmup) => Some(warmup),
            None => {
                writeln!(
                    err,
                    "scry: a warm-up is already running for this repository"
                )?;
                return Ok(());
            }
        },
    };
    let encoder = load_encoder()?;
    let mut db = store::open_at(repo, data_dir)?;
    let background = matches!(mode, Init::Background);
    let (head, committed) = match mode {
        Init::BackgroundChild { head } => {
            // HEAD's blobs as index_head lists them: all but those Git lacks, which only
            // a changed or sparse path of the working tree may be.
            let changes = repo.worktree_changes(&head)?;
            let tree = repo.tree(&head)?;
            let mut missing = HashSet::new();
            repo.read_blobs(
                tree.iter()
                    .filter(|e| e.is_blob && changes.contains_key(&e.path)),
                |entry, bytes| {
                    if bytes.is_none() {
                        missing.insert(entry.path.clone());
                    }
                    Ok(())
                },
            )?;
            let committed = tree
                .into_iter()
                .filter(|e| e.is_blob && !missing.contains(&e.path))
                .collect();
            (head, committed)
        }
        Init::Foreground | Init::Background => {
            writeln!(err, "scry: reading Git history")?;
            let head = repo.head()?;
            store::mine(&mut db, repo, &head)?;
            let committed = rank::index_head(repo, &mut db, &head)?;
            writeln!(err, "scry: indexing {} files", committed.len())?;
            (head, committed)
        }
    };
    if background && let Some(warmup) = warmup {
        let log = warmup.detach(repo, data_dir, &head)?;
        writeln!(
            err,
            "scry: warming up in the background; log: {}",
            log.display()
        )?;
        return Ok(());
    }

    let mut cache = None;
    if let Some(model) = encoder.model_key() {
        let mut semantic = SemanticCache::open_at(repo, data_dir)?;
        let mut encoding = Progress::new("encoding", "files");
        semantic.load_committed_with_progress(
            repo,
            model,
            &encoder,
            committed.iter(),
            &mut ActiveFiles::new(),
            |done, total| encoding.report(&mut err, done, total),
        )?;
        cache = Some(semantic);
    }
    let mut training = Progress::new("training", "cases");
    training.report(&mut err, 0, DEFAULT_TRAIN_MAX_CASES)?;
    let path = rank::model::path(repo, data_dir)?;
    train::train(
        repo,
        &mut db,
        &head,
        cache,
        &encoder,
        DEFAULT_TRAIN_MAX_CASES,
        &path,
        |cases| training.report(&mut err, cases, DEFAULT_TRAIN_MAX_CASES),
    )?
    .write(out)?;
    writeln!(err, "scry: ready")?;
    drop(warmup);
    Ok(())
}

/// Writes `scry: <verb> <done>/<total> <unit>` at zero and at each further tenth.
struct Progress {
    verb: &'static str,
    unit: &'static str,
    tenth: Option<usize>,
}

impl Progress {
    fn new(verb: &'static str, unit: &'static str) -> Self {
        Self {
            verb,
            unit,
            tenth: None,
        }
    }

    fn report(&mut self, err: &mut impl Write, done: usize, total: usize) -> Result<()> {
        let tenth = (total > 0).then(|| done * 10 / total);
        if tenth.is_some() && tenth > self.tenth {
            self.tenth = tenth;
            writeln!(err, "scry: {} {done}/{total} {}", self.verb, self.unit)?;
        }
        Ok(())
    }
}

/// Export strictly `fix~1` query, positive, and hard-negative chunk vectors for adapter training.
#[allow(clippy::too_many_arguments)]
pub fn run_export_adapter(
    repo: &Repository,
    data_dir: &Path,
    encoder: &dyn SemanticEncoder,
    output_dir: &Path,
    max_cases: usize,
    max_negatives: usize,
    until: Option<&str>,
    out: impl Write,
) -> Result<()> {
    ensure!(max_cases > 0, "max cases must be at least 1");
    ensure!(max_negatives > 0, "negatives must be at least 1");
    ensure!(
        encoder.model_key().is_some(),
        "semantic encoder is required to export adapter training data"
    );
    let mut db = store::open_at(repo, data_dir)?;
    let target = match until {
        Some(rev) => repo
            .resolve_commit(rev)
            .with_context(|| format!("resolving --until revision '{rev}'"))?,
        None => repo.head()?,
    };
    store::mine(&mut db, repo, &target)?;
    let cache = SemanticCache::open_at(repo, data_dir)?;
    let default_adapter_path = adapter::path(repo, data_dir)?;
    export::export(
        repo,
        &mut db,
        &target,
        cache,
        encoder,
        max_cases,
        max_negatives,
        output_dir,
        &default_adapter_path,
    )?
    .write(out)
}

pub fn run_import(repo: &Repository, data_dir: &Path, file: &Path) -> Result<()> {
    history::import(&mut store::open_at(repo, data_dir)?, file)
}
