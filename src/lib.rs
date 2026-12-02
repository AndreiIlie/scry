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

use std::{io::Write, path::Path};

use anyhow::{Context, Result, ensure};
use git::Repository;
use semantic::{SemanticEncoder, adapter, cache::SemanticCache};

pub fn run_locate(
    repo: &Repository,
    data_dir: &Path,
    query: &str,
    encoder: &dyn SemanticEncoder,
    out: impl Write,
) -> Result<()> {
    run_locate_output(repo, data_dir, query, encoder, false, out)
}

pub fn run_locate_output(
    repo: &Repository,
    data_dir: &Path,
    query: &str,
    encoder: &dyn SemanticEncoder,
    json: bool,
    mut out: impl Write,
) -> Result<()> {
    let mut db = store::open_at(repo, data_dir)?;
    let head = repo.head()?;
    store::mine(&mut db, repo, &head)?;
    let paths = rank::live(repo, &mut db, &head, query, data_dir, encoder, json)?;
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
    train::train(repo, &mut db, &head, cache, encoder, max_cases, &path)?.write(out)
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
