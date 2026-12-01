mod benchmark;
pub mod git;
pub mod history;
mod index;
pub mod rank;
pub mod store;

use std::{
    io::{self, Write},
    path::PathBuf,
};

use anyhow::Result;
use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(version, about)]
struct Cli {
    /// Select a Git working tree.
    #[arg(long, global = true, value_name = "PATH")]
    repo: Option<PathBuf>,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Import dated issue and pull-request snapshots from JSON Lines.
    Import { file: PathBuf },
    /// Rank paths in the current working tree.
    Locate { query: String },
    /// Evaluate historical queries at their fixing commits' first parents.
    Benchmark,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let repo = match cli.repo {
        Some(path) => git::Repository::open(&path)?,
        None => git::Repository::current()?,
    };
    let mut db = store::open(&repo)?;
    match cli.command {
        Command::Import { file } => history::import(&mut db, &file),
        Command::Locate { query } => {
            let head = repo.head()?;
            store::mine(&mut db, &repo, &head)?;
            let paths = rank::live(&repo, &mut db, &head, &query)?;
            let mut out = io::stdout().lock();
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
        Command::Benchmark => {
            let head = repo.head()?;
            store::mine(&mut db, &repo, &head)?;
            benchmark::evaluate(&repo, &mut db, &head)?.write(io::stdout().lock())
        }
    }
}
