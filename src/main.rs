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
    Benchmark {
        /// Optional adapter.json to evaluate on strictly post-cutoff holdout cases.
        #[arg(long, value_name = "PATH")]
        adapter: Option<PathBuf>,
    },
    /// Train this repository's ranker on its newest historical queries.
    Train {
        /// Use at most this many of the newest usable cases.
        #[arg(long, value_name = "N", default_value_t = NonZeroUsize::new(scry::DEFAULT_TRAIN_MAX_CASES).unwrap())]
        max_cases: NonZeroUsize,
    },
    /// Export strictly fix~1 query, positive, and hard-negative chunk vectors for adapter training.
    ExportAdapter {
        /// Directory where manifest.json and the binary vectors file will be written.
        output: PathBuf,
        /// Export at most this many of the newest usable cases.
        #[arg(long, value_name = "N", default_value_t = NonZeroUsize::new(scry::DEFAULT_TRAIN_MAX_CASES).unwrap())]
        max_cases: NonZeroUsize,
        /// Export up to this many semantic hard-negative files per case.
        #[arg(long, value_name = "K", default_value_t = NonZeroUsize::new(scry::DEFAULT_EXPORT_NEGATIVES).unwrap())]
        negatives: NonZeroUsize,
        /// Restrict export to commits and imported snapshots up to this Git revision.
        #[arg(long, value_name = "REV")]
        until: Option<String>,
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
        Command::Benchmark { adapter } => scry::run_benchmark(
            &repo,
            &data_dir,
            &OnnxEncoder::load()?,
            adapter.as_deref(),
            io::stdout().lock(),
        ),
        Command::Train { max_cases } => scry::run_train(
            &repo,
            &data_dir,
            &OnnxEncoder::load()?,
            max_cases.get(),
            io::stdout().lock(),
        ),
        Command::ExportAdapter {
            output,
            max_cases,
            negatives,
            until,
        } => scry::run_export_adapter(
            &repo,
            &data_dir,
            &OnnxEncoder::load()?,
            &output,
            max_cases.get(),
            negatives.get(),
            until.as_deref(),
            io::stdout().lock(),
        ),
    }
}
