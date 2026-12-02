//! Export strictly `fix~1` query, positive, and hard-negative chunk vectors for adapter training.

use std::{
    collections::HashMap,
    fs::{self, File},
    io::{self, BufWriter, Write},
    ops::ControlFlow,
    path::{Path, PathBuf},
    process,
    sync::Arc,
};

use anyhow::{Context, Result, ensure};
use ndarray::Array2;
use rusqlite::Connection;
use serde::Serialize;

use crate::{
    benchmark::{self, Skips},
    git::Repository,
    semantic::{FileChunks, SemanticEncoder, cache::SemanticCache},
};

pub const DATASET_SCHEMA_VERSION: u64 = 1;
const VECTORS_FILENAME: &str = "vectors.bin";
const MANIFEST_FILENAME: &str = "manifest.json";

#[derive(Serialize)]
struct VectorSlice {
    offset: u64,
    rows: usize,
}

#[derive(Serialize)]
struct ManifestFile {
    path: String,
    blob_oid: String,
    chunks: Vec<VectorSlice>,
}

#[derive(Serialize)]
struct ManifestCase {
    commit: String,
    committed_at: i64,
    source: &'static str,
    query: VectorSlice,
    positives: Vec<usize>,
    negatives: Vec<usize>,
}

#[derive(Serialize)]
struct Manifest {
    schema_version: u64,
    model_key: String,
    dim: usize,
    head: String,
    cutoff_commit: String,
    cutoff_committed_at: i64,
    default_adapter_path: String,
    vectors_file: &'static str,
    files: Vec<ManifestFile>,
    cases: Vec<ManifestCase>,
}

pub(crate) struct ExportReport {
    cases: usize,
    imported: usize,
    git: usize,
    unique_files: usize,
    cutoff_commit: String,
    cutoff_committed_at: i64,
    output_dir: PathBuf,
    default_adapter_path: PathBuf,
    skips: Skips,
}

impl ExportReport {
    pub(crate) fn write(&self, mut out: impl Write) -> Result<()> {
        writeln!(out, "Exported cases: {}", self.cases)?;
        writeln!(out, "Imported cases: {}", self.imported)?;
        writeln!(out, "Git-message cases: {}", self.git)?;
        writeln!(out, "Unique files: {}", self.unique_files)?;
        writeln!(out, "Cutoff commit: {}", self.cutoff_commit)?;
        writeln!(out, "Cutoff time: {}", self.cutoff_committed_at)?;
        writeln!(out, "Output: {}", self.output_dir.display())?;
        writeln!(out, "Adapter path: {}", self.default_adapter_path.display())?;
        self.skips.write(out)
    }
}

struct FileRef {
    path: Vec<u8>,
    blob_oid: String,
    chunks: Arc<FileChunks>,
}

struct CollectedCase {
    commit: String,
    committed_at: i64,
    source: &'static str,
    query: Array2<f32>,
    positives: Vec<FileRef>,
    negatives: Vec<FileRef>,
}

fn has_nonempty_chunks(chunks: &FileChunks) -> bool {
    chunks.chunks.iter().any(|chunk| chunk.rows > 0)
}

fn create_temp_file(dir: &Path, name: &str) -> Result<(PathBuf, File)> {
    (0..)
        .find_map(|n| {
            let candidate = dir.join(format!(".{name}.{}.{n}.tmp", process::id()));
            match fs::File::options()
                .write(true)
                .create_new(true)
                .open(&candidate)
            {
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => None,
                file => Some(file.map(|file| (candidate, file))),
            }
        })
        .unwrap()
        .with_context(|| format!("creating a temporary file in {}", dir.display()))
}

fn write_atomic(
    dir: &Path,
    filename: &str,
    write_fn: impl FnOnce(&mut File) -> Result<()>,
) -> Result<()> {
    let target = dir.join(filename);
    let (temporary, mut file) = create_temp_file(dir, filename)?;
    let result = write_fn(&mut file)
        .and_then(|()| file.sync_all().map_err(Into::into))
        .and_then(|()| fs::rename(&temporary, &target).map_err(Into::into));
    if let Err(error) = result {
        let _ = fs::remove_file(&temporary);
        return Err(error).with_context(|| format!("writing {}", target.display()));
    }
    Ok(())
}

fn align4(writer: &mut impl Write, offset: &mut u64) -> Result<()> {
    let pad = (4 - (*offset % 4)) % 4;
    if pad > 0 {
        writer.write_all(&[0_u8; 4][..pad as usize])?;
        *offset += pad;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn export(
    repo: &Repository,
    db: &mut Connection,
    target: &str,
    semantic_cache: SemanticCache,
    encoder: &dyn SemanticEncoder,
    max_cases: usize,
    max_negatives: usize,
    output_dir: &Path,
    default_adapter_path: &Path,
) -> Result<ExportReport> {
    let model_key = encoder
        .model_key()
        .context("semantic encoder is required to export adapter training data")?
        .to_owned();
    let history = db.transaction()?;
    let mut collected = Vec::new();
    let mut dim: Option<usize> = None;
    let (mut imported, mut git) = (0, 0);

    let (skips, cutoff_committed_at) = benchmark::visit_cases(
        repo,
        &history,
        target,
        Some(semantic_cache),
        encoder,
        true,
        true,
        |ranker, links, case, skips| {
            let (relevant, _) = benchmark::relevant(case.changes);
            if relevant.is_empty() {
                skips.add("no eligible parent paths", 1);
                return Ok(ControlFlow::Continue(()));
            }
            let Some(query) = case.query_embedding else {
                skips.add("empty query embedding", 1);
                return Ok(ControlFlow::Continue(()));
            };
            let query_dim = query.ncols();
            ensure!(query_dim > 0, "encoder returned zero-width query embedding");
            if let Some(expected) = dim {
                ensure!(
                    query_dim == expected,
                    "inconsistent query embedding dimension: {query_dim} vs {expected}"
                );
            } else {
                dim = Some(query_dim);
            }

            let active = ranker.active_semantic();
            let mut relevant_paths: Vec<&[u8]> = relevant.iter().copied().collect();
            relevant_paths.sort_unstable();
            let mut positives = Vec::new();
            for path in relevant_paths {
                if let Some((oid, chunks)) = active.get(path)
                    && has_nonempty_chunks(chunks)
                {
                    positives.push(FileRef {
                        path: path.to_vec(),
                        blob_oid: oid.clone(),
                        chunks: chunks.clone(),
                    });
                }
            }
            if positives.is_empty() {
                skips.add("no positive chunk vectors", 1);
                return Ok(ControlFlow::Continue(()));
            }

            let mut negatives = Vec::new();
            for (path, _) in &case.semantic_matches {
                if relevant.contains(path.as_slice()) {
                    continue;
                }
                if let Some((oid, chunks)) = active.get(path)
                    && has_nonempty_chunks(chunks)
                {
                    negatives.push(FileRef {
                        path: path.clone(),
                        blob_oid: oid.clone(),
                        chunks: chunks.clone(),
                    });
                    if negatives.len() >= max_negatives {
                        break;
                    }
                }
            }
            if negatives.is_empty() {
                skips.add("no non-relevant chunk vectors", 1);
                return Ok(ControlFlow::Continue(()));
            }

            let commit = &links.commits[case.commit];
            let source = if case.record.is_some() {
                imported += 1;
                "imported"
            } else {
                git += 1;
                "git"
            };
            collected.push(CollectedCase {
                commit: commit.hash.clone(),
                committed_at: commit.committed_at,
                source,
                query,
                positives,
                negatives,
            });
            Ok(if collected.len() < max_cases {
                ControlFlow::Continue(())
            } else {
                ControlFlow::Break(())
            })
        },
    )?;
    drop(history);

    // Order cases oldest first so Python can take the newest tail as chronological validation.
    collected.reverse();
    let dim = dim.unwrap_or(0);

    let mut file_index: HashMap<(Vec<u8>, String), usize> = HashMap::new();
    let mut unique_files: Vec<FileRef> = Vec::new();
    let mut intern = |file: FileRef| -> usize {
        let key = (file.path.clone(), file.blob_oid.clone());
        if let Some(&id) = file_index.get(&key) {
            id
        } else {
            let id = unique_files.len();
            file_index.insert(key, id);
            unique_files.push(file);
            id
        }
    };

    struct IndexedCase {
        commit: String,
        committed_at: i64,
        source: &'static str,
        query: Array2<f32>,
        positives: Vec<usize>,
        negatives: Vec<usize>,
    }

    let indexed_cases: Vec<IndexedCase> = collected
        .into_iter()
        .map(|case| IndexedCase {
            commit: case.commit,
            committed_at: case.committed_at,
            source: case.source,
            query: case.query,
            positives: case.positives.into_iter().map(&mut intern).collect(),
            negatives: case.negatives.into_iter().map(&mut intern).collect(),
        })
        .collect();

    fs::create_dir_all(output_dir)
        .with_context(|| format!("creating export directory {}", output_dir.display()))?;

    let mut manifest_files = Vec::with_capacity(unique_files.len());
    let mut manifest_cases = Vec::with_capacity(indexed_cases.len());

    write_atomic(output_dir, VECTORS_FILENAME, |file| {
        let mut writer = BufWriter::new(file);
        let mut offset: u64 = 0;

        for entry in &unique_files {
            let mut slices = Vec::new();
            for chunk in &entry.chunks.chunks {
                if chunk.rows == 0 {
                    continue;
                }
                ensure!(
                    chunk.dim == dim && chunk.rows.checked_mul(chunk.dim) == Some(chunk.data.len()),
                    "chunk shape mismatch for {} (expected dim {dim}, got {}x{})",
                    String::from_utf8_lossy(&entry.path),
                    chunk.rows,
                    chunk.dim
                );
                align4(&mut writer, &mut offset)?;
                slices.push(VectorSlice {
                    offset,
                    rows: chunk.rows,
                });
                for &bits in &chunk.data {
                    writer.write_all(&bits.to_le_bytes())?;
                }
                offset += (chunk.data.len() * 2) as u64;
            }
            manifest_files.push(ManifestFile {
                path: String::from_utf8_lossy(&entry.path).into_owned(),
                blob_oid: entry.blob_oid.clone(),
                chunks: slices,
            });
        }

        for case in &indexed_cases {
            align4(&mut writer, &mut offset)?;
            let query_slice = VectorSlice {
                offset,
                rows: case.query.nrows(),
            };
            for &value in case.query.iter() {
                ensure!(
                    value.is_finite(),
                    "non-finite query embedding value for commit {}",
                    case.commit
                );
                writer.write_all(&value.to_le_bytes())?;
            }
            offset += (case.query.len() * 4) as u64;
            manifest_cases.push(ManifestCase {
                commit: case.commit.clone(),
                committed_at: case.committed_at,
                source: case.source,
                query: query_slice,
                positives: case.positives.clone(),
                negatives: case.negatives.clone(),
            });
        }

        writer.flush()?;
        Ok(())
    })?;

    let manifest = Manifest {
        schema_version: DATASET_SCHEMA_VERSION,
        model_key,
        dim,
        head: target.to_owned(),
        cutoff_commit: target.to_owned(),
        cutoff_committed_at,
        default_adapter_path: default_adapter_path.to_string_lossy().into_owned(),
        vectors_file: VECTORS_FILENAME,
        files: manifest_files,
        cases: manifest_cases,
    };
    let manifest_json = serde_json::to_vec_pretty(&manifest)?;
    write_atomic(output_dir, MANIFEST_FILENAME, |file| {
        file.write_all(&manifest_json)?;
        Ok(())
    })?;

    Ok(ExportReport {
        cases: manifest.cases.len(),
        imported,
        git,
        unique_files: manifest.files.len(),
        cutoff_commit: target.to_owned(),
        cutoff_committed_at,
        output_dir: output_dir.to_owned(),
        default_adapter_path: default_adapter_path.to_owned(),
        skips,
    })
}
