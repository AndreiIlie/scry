use std::{io, num::NonZeroUsize, path::PathBuf};

use anyhow::Result;
use clap::{Parser, Subcommand};
use scry::{git::Repository, semantic::OnnxEncoder};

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
    /// Train this repository's ranker on its newest historical queries.
    Train {
        /// Use at most this many of the newest usable cases.
        #[arg(long, value_name = "N", default_value_t = NonZeroUsize::new(scry::DEFAULT_TRAIN_MAX_CASES).unwrap())]
        max_cases: NonZeroUsize,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let repo = match cli.repo {
        Some(path) => Repository::open(&path)?,
        None => Repository::current()?,
    };
    let data_dir = scry::store::data_root()?;
    match cli.command {
        Command::Import { file } => scry::run_import(&repo, &data_dir, &file),
        Command::Locate { query } => scry::run_locate(
            &repo,
            &data_dir,
            &query,
            &OnnxEncoder::load()?,
            io::stdout().lock(),
        ),
        Command::Benchmark => {
            scry::run_benchmark(&repo, &data_dir, &OnnxEncoder::load()?, io::stdout().lock())
        }
        Command::Train { max_cases } => scry::run_train(
            &repo,
            &data_dir,
            &OnnxEncoder::load()?,
            max_cases.get(),
            io::stdout().lock(),
        ),
    }
}
