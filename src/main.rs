use std::{io, num::NonZeroUsize, path::PathBuf};

use anyhow::Result;
use clap::{Args, Parser, Subcommand};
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
    Locate {
        query: String,
        /// Output ranked paths and winning chunk spans as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Read lines, an exact definition, or a declaration skeleton from one working-tree file.
    Slice {
        path: PathBuf,
        #[command(flatten)]
        selection: Selection,
    },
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
        /// Directory where manifest.json and vectors.bin will be written.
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
    /// Install the scry skill for Claude Code, Codex and agy in your home folder.
    InstallAgent,
    /// Index, encode and train this repository so lookups use its full ranking.
    Init {
        /// Return once Git history is read and finish in the background.
        #[arg(long)]
        background: bool,
        #[arg(long = scry::BACKGROUND_CHILD_FLAG, hide = true, value_name = "COMMIT")]
        background_child: Option<String>,
        #[arg(long = scry::KEEP_RANKER_FLAG, hide = true, requires = "background_child")]
        keep_ranker: bool,
    },
}

#[derive(Args)]
#[group(required = true, multiple = false)]
struct Selection {
    /// Copy an inclusive, one-based range of lines.
    #[arg(long, value_name = "START-END")]
    lines: Option<String>,
    /// Copy a definition by its exact qualified scope.
    #[arg(long, value_name = "SCOPE")]
    symbol: Option<String>,
    /// List declaration ranges, qualified scopes and signatures in source order.
    #[arg(long)]
    skeleton: bool,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let repo = || match &cli.repo {
        Some(path) => Repository::open(path),
        None => Repository::current(),
    };
    match cli.command {
        Command::Import { file } => scry::run_import(&repo()?, &scry::store::data_root()?, &file),
        Command::Locate { query, json } => scry::run_locate_command(
            &repo()?,
            &scry::store::data_root()?,
            &query,
            json,
            OnnxEncoder::load_cached,
            |job| job.detach(),
            io::stdout().lock(),
            io::stderr(),
        ),
        Command::Slice { path, selection } => {
            let selection = match (&selection.lines, &selection.symbol) {
                (Some(range), _) => scry::Slice::Lines(range),
                (_, Some(scope)) => scry::Slice::Symbol(scope),
                _ => scry::Slice::Skeleton,
            };
            scry::run_slice(&repo()?, &path, selection, io::stdout().lock())
        }
        Command::Benchmark { adapter } => scry::run_benchmark(
            &repo()?,
            &scry::store::data_root()?,
            &OnnxEncoder::load()?,
            adapter.as_deref(),
            io::stdout().lock(),
        ),
        Command::Train { max_cases } => scry::run_train(
            &repo()?,
            &scry::store::data_root()?,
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
            &repo()?,
            &scry::store::data_root()?,
            &OnnxEncoder::load()?,
            &output,
            max_cases.get(),
            negatives.get(),
            until.as_deref(),
            io::stdout().lock(),
        ),
        Command::InstallAgent => scry::run_install_agent(io::stdout().lock()),
        Command::Init {
            background,
            background_child,
            keep_ranker,
        } => scry::run_init(
            &repo()?,
            &scry::store::data_root()?,
            match (background, background_child) {
                (_, Some(head)) => scry::Init::BackgroundChild { head, keep_ranker },
                (true, None) => scry::Init::Background,
                (false, None) => scry::Init::Foreground,
            },
            OnnxEncoder::load,
            io::stdout().lock(),
            io::stderr(),
        ),
    }
}
