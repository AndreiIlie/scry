mod benchmark;
pub mod chunk;
pub mod git;
mod history;
mod index;
mod rank;
pub mod semantic;
pub mod store;
mod train;

use std::{io::Write, path::Path};

use anyhow::{Result, ensure};
use git::Repository;
use semantic::{SemanticEncoder, cache::SemanticCache};

pub fn run_locate(
    repo: &Repository,
    data_dir: &Path,
    query: &str,
    encoder: &dyn SemanticEncoder,
    mut out: impl Write,
) -> Result<()> {
    let mut db = store::open_at(repo, data_dir)?;
    let head = repo.head()?;
    store::mine(&mut db, repo, &head)?;
    let paths = rank::live(repo, &mut db, &head, query, data_dir, encoder)?;
    for entry in paths.iter().take(10) {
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
    out: impl Write,
) -> Result<()> {
    let mut db = store::open_at(repo, data_dir)?;
    let head = repo.head()?;
    store::mine(&mut db, repo, &head)?;
    let cache = encoder
        .model_key()
        .map(|_| SemanticCache::open_at(repo, data_dir))
        .transpose()?;
    benchmark::evaluate(repo, &mut db, &head, cache, encoder)?.write(out)
}

pub const DEFAULT_TRAIN_MAX_CASES: usize = 200;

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

pub fn run_import(repo: &Repository, data_dir: &Path, file: &Path) -> Result<()> {
    history::import(&mut store::open_at(repo, data_dir)?, file)
}
