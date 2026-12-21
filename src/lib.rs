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
pub use warmup::{BACKGROUND_CHILD_FLAG, BackgroundJob, KEEP_RANKER_FLAG};

use std::{collections::HashSet, io::Write, path::Path};

use anyhow::{Context, Error, Result, ensure};
use git::{Entry, MissingBlob, Repository, WorktreeChanges};
use ndarray::Array2;
use rank::{Lookup, RankedPath};
use rusqlite::Connection;
use semantic::{
    SemanticEncoder, adapter,
    cache::{ActiveFiles, Edits, SemanticCache, chunk_inline},
};
use warmup::Warmup;

pub fn run_locate(
    repo: &Repository,
    data_dir: &Path,
    query: &str,
    encoder: &dyn SemanticEncoder,
    out: impl Write,
) -> Result<()> {
    run_locate_output(repo, data_dir, query, encoder, false, out)
}

/// Rank by every signal when the repository is prepared and what changed is quick to encode.
/// Otherwise answer from text and Git history alone, say why on `err`, and hand `start` the
/// preparation to run in the background unless one is already running.
#[allow(clippy::too_many_arguments)]
pub fn run_locate_command<E: SemanticEncoder>(
    repo: &Repository,
    data_dir: &Path,
    query: &str,
    json: bool,
    load_encoder: impl FnOnce() -> Result<E>,
    start: impl FnOnce(BackgroundJob) -> Result<()>,
    out: impl Write,
    mut err: impl Write,
) -> Result<()> {
    let (head, lookup) = look_up(repo, data_dir, query)?;
    let mut cache = SemanticCache::open_at(repo, data_dir)?;
    let failure = cache.preparation()?.failure;
    let mut reason = failure
        .as_ref()
        .map(|failure| format!("last attempt failed: {failure}"));
    let mut warmup = None;
    if let Some(model) = prepared_model(repo, data_dir, &cache)? {
        match catch_up(
            repo,
            data_dir,
            &head,
            &lookup,
            &mut cache,
            &model,
            &mut warmup,
            load_encoder,
        ) {
            Ok(Some((encoder, embedding))) => {
                if failure.is_some() {
                    cache.set_failure(None)?;
                }
                drop(cache);
                let paths = lookup.full(&head, data_dir, &encoder, embedding, json)?;
                return write_locate(paths, json, out);
            }
            Ok(None) => {}
            Err(error) => reason = Some(one_line(&error)),
        }
    }
    drop(cache);
    let paths = lookup.five_signals(json)?;
    // Keep a warm-up the catch-up already holds, so that nothing takes it in between.
    let warmup = match warmup {
        Some(warmup) => Ok(Some(warmup)),
        None => warmup::start(repo, data_dir),
    };
    let started = warmup.and_then(|warmup| match warmup {
        Some(warmup) => start(BackgroundJob {
            warmup,
            repo,
            data: data_dir,
            head: &head,
        }),
        None => Ok(()),
    });
    match started {
        Ok(()) => {
            write!(
                err,
                "scry: warming up; ranked by text and Git history until it finishes"
            )?;
            if let Some(reason) = reason {
                write!(err, "; {reason}")?;
            }
            writeln!(err)?;
        }
        Err(error) => writeln!(
            err,
            "scry: ranked by text and Git history alone: {}",
            one_line(&error)
        )?,
    }
    write_locate(paths, json, out)
}

/// Encode what changed since the last lookup. None means that would take too long, another
/// process is encoding, or `model` is no longer the one that loads. Unless it succeeds,
/// a warm-up it took stays in `warmup`.
#[allow(clippy::too_many_arguments)]
fn catch_up<E: SemanticEncoder>(
    repo: &Repository,
    data_dir: &Path,
    head: &str,
    lookup: &Lookup,
    cache: &mut SemanticCache,
    model: &str,
    warmup: &mut Option<Warmup>,
    load_encoder: impl FnOnce() -> Result<E>,
) -> Result<Option<(E, Option<Array2<f32>>)>> {
    let edits = lookup.edits(head);
    let missing = if lookup.is_blank() {
        Vec::new()
    } else {
        cache.missing(model, lookup.committed.iter().chain(edits.entries()))?
    };
    let Some(mut files) = chunk_inline(repo, &missing, &edits)? else {
        return Ok(None);
    };
    if !files.is_empty() {
        *warmup = warmup::start(repo, data_dir)?;
        if warmup.is_none() {
            return Ok(None);
        }
        // A previous holder may have stored some of these since.
        let missing: HashSet<_> = cache
            .missing(model, files.iter().map(|(entry, _)| *entry))?
            .into_iter()
            .map(|entry| &entry.path)
            .collect();
        files.retain(|(entry, _)| missing.contains(&entry.path));
    }
    let encoder = load_encoder()?;
    if encoder.model_key() != Some(model) {
        return Ok(None);
    }
    cache.encode_chunked(model, &encoder, files)?;
    let embedding = lookup.embed(&encoder)?;
    *warmup = None;
    Ok(Some((encoder, embedding)))
}

/// The model this repository is prepared for. Before preparations were recorded, only a
/// saved ranker shows it.
fn prepared_model(
    repo: &Repository,
    data_dir: &Path,
    cache: &SemanticCache,
) -> Result<Option<String>> {
    match cache.preparation()?.model_key {
        Some(model) => Ok(Some(model)),
        None => rank::model::trained_for(&rank::model::path(repo, data_dir)?),
    }
}

fn one_line(error: &Error) -> String {
    format!("{error:#}").lines().collect::<Vec<_>>().join(" ")
}

/// Rank by every signal `encoder` gives, encoding whatever has no stored vectors first.
pub fn run_locate_output(
    repo: &Repository,
    data_dir: &Path,
    query: &str,
    encoder: &dyn SemanticEncoder,
    json: bool,
    out: impl Write,
) -> Result<()> {
    let (head, lookup) = look_up(repo, data_dir, query)?;
    let embedding = lookup.embed(encoder)?;
    let paths = lookup.full(&head, data_dir, encoder, embedding, json)?;
    write_locate(paths, json, out)
}

fn look_up<'a>(
    repo: &'a Repository,
    data_dir: &Path,
    query: &'a str,
) -> Result<(String, Lookup<'a>)> {
    let mut db = store::open_at(repo, data_dir)?;
    let head = repo.head()?;
    store::mine(&mut db, repo, &head)?;
    let lookup = Lookup::new(repo, &mut db, &head, query)?;
    Ok((head, lookup))
}

fn write_locate(paths: Vec<RankedPath>, json: bool, mut out: impl Write) -> Result<()> {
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
    train_and_record(repo, data_dir, &mut db, &head, encoder, max_cases, |_| {
        Ok(())
    })?
    .write(out)
}

/// Train, then mark the repository prepared for this model, whether or not there were
/// enough cases for a ranker.
fn train_and_record(
    repo: &Repository,
    data_dir: &Path,
    db: &mut Connection,
    head: &str,
    encoder: &dyn SemanticEncoder,
    max_cases: usize,
    progress: impl FnMut(usize) -> Result<()>,
) -> Result<train::Training> {
    let open = || SemanticCache::open_at(repo, data_dir);
    let cache = encoder.model_key().map(|_| open()).transpose()?;
    let path = rank::model::path(repo, data_dir)?;
    let training = train::train(repo, db, head, cache, encoder, max_cases, &path, progress)?;
    if let Some(model) = encoder.model_key() {
        open()?.set_prepared(model)?;
    }
    Ok(training)
}

pub enum Init {
    /// Run the whole warm-up in this process.
    Foreground,
    /// Read Git history here, then continue in a background process.
    Background,
    /// Continue a warm-up whose lock this process received as its standard input,
    /// encoding and training at the commit whose history and index it prepared.
    /// `keep_ranker` skips training that already finished for the loaded model, and
    /// accepts a history whose old files Git lacks as one that cannot train.
    BackgroundChild { head: String, keep_ranker: bool },
}

/// Mine history, index HEAD, encode its files and the working tree's edits and train the
/// ranker, holding the repository's warm-up throughout. Progress goes to `err`, the training
/// report to `out`. A background process also records why it failed.
pub fn run_init<E: SemanticEncoder>(
    repo: &Repository,
    data_dir: &Path,
    mode: Init,
    load_encoder: impl FnOnce() -> Result<E>,
    out: impl Write,
    mut err: impl Write,
) -> Result<()> {
    if let Init::BackgroundChild { head, keep_ranker } = &mode {
        let result = load_encoder().and_then(|encoder| {
            let mut db = store::open_at(repo, data_dir)?;
            let changes = repo.worktree_changes(head)?;
            let committed = available_files(repo, head, &changes)?;
            prepare(
                repo,
                data_dir,
                &mut db,
                head,
                (changes, committed),
                &encoder,
                *keep_ranker,
                out,
                &mut err,
            )
        });
        if let Err(error) = &result
            && let Err(unrecorded) = SemanticCache::open_at(repo, data_dir)
                .and_then(|cache| cache.set_failure(Some(&one_line(error))))
        {
            writeln!(
                err,
                "scry: cannot record the failure: {}",
                one_line(&unrecorded)
            )?;
        }
        return result;
    }

    let Some(warmup) = warmup::start(repo, data_dir)? else {
        writeln!(
            err,
            "scry: a warm-up is already running for this repository"
        )?;
        return Ok(());
    };
    let encoder = load_encoder()?;
    let mut db = store::open_at(repo, data_dir)?;
    writeln!(err, "scry: reading Git history")?;
    let head = repo.head()?;
    store::mine(&mut db, repo, &head)?;
    let changes = repo.worktree_changes(&head)?;
    let committed = rank::index_head(repo, &mut db, &head, &changes)?;
    writeln!(err, "scry: indexing {} files", committed.len())?;
    if matches!(mode, Init::Background) {
        let log = warmup.detach(repo, data_dir, &head, false)?;
        writeln!(
            err,
            "scry: warming up in the background; log: {}",
            log.display()
        )?;
        return Ok(());
    }
    prepare(
        repo,
        data_dir,
        &mut db,
        &head,
        (changes, committed),
        &encoder,
        false,
        out,
        &mut err,
    )?;
    drop(warmup);
    Ok(())
}

/// Encode what `files`, the working tree's changes and HEAD's files, still lack, then train.
#[allow(clippy::too_many_arguments)]
fn prepare(
    repo: &Repository,
    data_dir: &Path,
    db: &mut Connection,
    head: &str,
    files: (WorktreeChanges, Vec<Entry>),
    encoder: &dyn SemanticEncoder,
    keep_ranker: bool,
    out: impl Write,
    mut err: impl Write,
) -> Result<()> {
    let mut trained = false;
    if let Some(model) = encoder.model_key() {
        let (changes, committed) = files;
        let edits = Edits::new(&changes, head);
        let mut cache = SemanticCache::open_at(repo, data_dir)?;
        let mut missing = cache.missing(model, committed.iter().chain(edits.entries()))?;
        // An edit that only restores or re-modes a file stands for its committed blob.
        let mut seen = HashSet::new();
        missing.retain(|entry| seen.insert((&entry.path, &entry.oid)));
        let mut encoding = Progress::new("encoding", "files");
        cache.encode_missing(
            repo,
            model,
            encoder,
            &missing,
            &edits,
            &mut ActiveFiles::new(),
            |done, total| encoding.report(&mut err, done, total),
        )?;
        trained = keep_ranker && prepared_model(repo, data_dir, &cache)?.as_deref() == Some(model);
        if trained {
            cache.set_failure(None)?;
        }
    }
    if !trained {
        let mut training = Progress::new("training", "cases");
        training.report(&mut err, 0, DEFAULT_TRAIN_MAX_CASES)?;
        let trained = train_and_record(
            repo,
            data_dir,
            db,
            head,
            encoder,
            DEFAULT_TRAIN_MAX_CASES,
            |cases| training.report(&mut err, cases, DEFAULT_TRAIN_MAX_CASES),
        );
        match (trained, encoder.model_key()) {
            // Trying again cannot help until the old files are fetched, so a lookup's job
            // leaves the repository prepared without a ranker, as with too few cases.
            (Err(error), Some(model)) if keep_ranker && error.is::<MissingBlob>() => {
                SemanticCache::open_at(repo, data_dir)?.set_prepared(model)?;
                writeln!(err, "scry: ranker not trained: {}", one_line(&error))?;
            }
            (trained, _) => trained?.write(out)?,
        }
    }
    writeln!(err, "scry: ready")?;
    Ok(())
}

/// HEAD's files as `rank::index_head` lists them: all but those Git lacks, which only a
/// changed or sparse path of the working tree may be.
fn available_files(repo: &Repository, head: &str, changes: &WorktreeChanges) -> Result<Vec<Entry>> {
    let mut files = repo.tree(head)?;
    files.retain(|entry| entry.is_blob);
    let mut missing = HashSet::new();
    repo.read_blobs(
        files
            .iter()
            .filter(|entry| changes.contains_key(&entry.path)),
        |entry, bytes| {
            if bytes.is_none() {
                missing.insert(entry.path.clone());
            }
            Ok(())
        },
    )?;
    files.retain(|entry| !missing.contains(&entry.path));
    Ok(files)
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
