mod benchmark;
pub mod chunk;
pub mod git;
mod history;
mod index;
mod rank;
pub mod semantic;
pub mod store;

use std::{io::Write, path::Path};

use anyhow::Result;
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

pub fn run_import(repo: &Repository, data_dir: &Path, file: &Path) -> Result<()> {
    history::import(&mut store::open_at(repo, data_dir)?, file)
}
