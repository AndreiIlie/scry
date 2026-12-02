//! Export strictly `fix~1` query, positive, and hard-negative chunk vectors for adapter training.

use std::{
    collections::HashMap,
    fs,
    io::{self, BufWriter, Write},
    path::{Path, PathBuf},
    sync::Arc,
};

use anyhow::{Context, Result, ensure};
use ndarray::Array2;
use rusqlite::Connection;
use serde::Serialize;
use sha2::{Digest, Sha256};

use crate::{
    benchmark::{self, EligibleCommit, Skips},
    git::{Change, Entry, Repository},
    history::FixLinks,
    semantic::{
        FileChunks, SemanticEncoder,
        cache::{ActiveFiles, SemanticCache},
        maxsim,
    },
    store,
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
    #[serde(skip_serializing_if = "Option::is_none")]
    path_bytes: Option<Vec<u8>>,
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
    vectors_sha256: String,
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
    positives: Vec<usize>,
    negatives: Vec<usize>,
}

struct HashingWriter<W> {
    inner: W,
    hasher: Sha256,
}

impl<W: Write> HashingWriter<W> {
    fn new(inner: W) -> Self {
        Self {
            inner,
            hasher: Sha256::new(),
        }
    }

    fn finish(mut self) -> io::Result<String> {
        self.inner.flush()?;
        Ok(format!("{:x}", self.hasher.finalize()))
    }
}

impl<W: Write> Write for HashingWriter<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let written = self.inner.write(buf)?;
        self.hasher.update(&buf[..written]);
        Ok(written)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

fn has_nonempty_chunks(chunks: &FileChunks) -> bool {
    chunks.chunks.iter().any(|chunk| chunk.rows > 0)
}

fn align4(writer: &mut impl Write, offset: &mut u64) -> Result<()> {
    let pad = (4 - (*offset % 4)) % 4;
    if pad > 0 {
        writer.write_all(&[0_u8; 4][..pad as usize])?;
        *offset += pad;
    }
    Ok(())
}

/// Update `active` to match `revision`'s committed blobs without touching any lexical index.
/// Retains unchanged `(path, oid)` entries across branch switches and reuses already-interned chunks.
#[allow(clippy::too_many_arguments)]
fn refresh_semantic_tree(
    repo: &Repository,
    cache: &mut SemanticCache,
    model_key: &str,
    encoder: &dyn SemanticEncoder,
    current_tree: &mut Option<String>,
    prior_delta: Option<(&str, &str, &[Change])>,
    revision: &str,
    active: &mut ActiveFiles,
    interned: &HashMap<(Vec<u8>, String), usize>,
    pool: &[FileRef],
) -> Result<()> {
    if current_tree.as_deref() == Some(revision) {
        return Ok(());
    }

    let entries =
        if let Some((base, tip, changes)) = prior_delta
            && current_tree.as_deref() == Some(tip)
            && base == revision
        {
            let mut added = Vec::new();
            for change in changes {
                if let Some(new) = &change.new
                    && !change.old.as_ref().is_some_and(|old| {
                        old.is_blob && old.path == new.path && old.oid == new.oid
                    })
                {
                    active.remove(&new.path);
                }
                if let Some(old) = &change.old
                    && old.is_blob
                {
                    added.push(Entry {
                        path: old.path.clone(),
                        oid: old.oid.clone(),
                        is_blob: true,
                    });
                }
            }
            added
        } else if let Some((base, tip, changes)) = prior_delta
            && current_tree.as_deref() == Some(base)
            && tip == revision
        {
            let mut added = Vec::new();
            for change in changes {
                if let Some(old) = &change.old
                    && !change.new.as_ref().is_some_and(|new| {
                        new.is_blob && new.path == old.path && new.oid == old.oid
                    })
                {
                    active.remove(&old.path);
                }
                if let Some(new) = &change.new
                    && new.is_blob
                {
                    added.push(Entry {
                        path: new.path.clone(),
                        oid: new.oid.clone(),
                        is_blob: true,
                    });
                }
            }
            added
        } else {
            let entries = repo.tree(revision)?;
            let desired: HashMap<&[u8], &str> = entries
                .iter()
                .filter(|entry| entry.is_blob)
                .map(|entry| (entry.path.as_slice(), entry.oid.as_str()))
                .collect();
            active.retain(|path, (oid, _)| {
                desired
                    .get(path.as_slice())
                    .is_some_and(|&expected| expected == oid.as_str())
            });
            entries
        };

    let mut missing = Vec::new();
    for entry in &entries {
        if !entry.is_blob {
            continue;
        }
        if active
            .get(&entry.path)
            .is_some_and(|(oid, _)| oid == &entry.oid)
        {
            continue;
        }
        if let Some(&id) = interned.get(&(entry.path.clone(), entry.oid.clone())) {
            active.insert(
                entry.path.clone(),
                (entry.oid.clone(), pool[id].chunks.clone()),
            );
        } else {
            missing.push(entry);
        }
    }
    if !missing.is_empty() {
        cache.load_committed(repo, model_key, encoder, missing.into_iter(), active)?;
    }

    *current_tree = Some(revision.to_owned());
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn export(
    repo: &Repository,
    db: &mut Connection,
    target: &str,
    mut semantic_cache: SemanticCache,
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
    let commits = benchmark::chronological(&history, target)?;
    let target_commit = commits
        .iter()
        .find(|commit| commit.hash == target)
        .with_context(|| format!("cutoff commit {target} missing from mined history"))?;
    let cutoff_committed_at = commits
        .iter()
        .map(|commit| commit.committed_at)
        .max()
        .unwrap_or(target_commit.committed_at);

    // Restrict imported links strictly before the selected target revision's committer time.
    let links = FixLinks::new(&history, &commits)?;
    let imports = links.resolve_before(target_commit.committed_at)?;
    let mut skips = Skips::default();
    skips.add("missing fix link", imports.missing_link);
    skips.add("ambiguous fix link", imports.ambiguous_link);
    skips.add("missing pre-fix text", imports.missing_pre_fix_text);

    let mut touched_paths =
        history.prepare("SELECT count(*) FROM commit_paths WHERE commit_hash = ?")?;

    let mut active_semantic = ActiveFiles::new();
    let mut current_tree: Option<String> = None;
    let mut previous: Option<(&str, &str, Vec<Change>)> = None;

    let mut pool_index: HashMap<(Vec<u8>, String), usize> = HashMap::new();
    let mut pool: Vec<FileRef> = Vec::new();
    let mut collected = Vec::new();
    let mut dim: Option<usize> = None;
    let (mut imported, mut git) = (0, 0);

    'walk: for commit in commits.iter().rev() {
        let Some(EligibleCommit {
            parent,
            queries,
            changes,
        }) = benchmark::eligible_commit(
            repo,
            &mut touched_paths,
            &imports,
            commit,
            true,
            &mut skips,
        )?
        else {
            continue;
        };

        let delta = match changes {
            Some(delta) => delta,
            None => repo.changes(Some(parent), &commit.hash)?,
        };
        let (relevant, _) = benchmark::relevant(&delta);
        if relevant.is_empty() {
            skips.add("no eligible parent paths", queries.len());
            continue;
        }

        let prior_delta = previous
            .as_ref()
            .map(|(base, tip, changes)| (*base, *tip, changes.as_slice()));
        refresh_semantic_tree(
            repo,
            &mut semantic_cache,
            &model_key,
            encoder,
            &mut current_tree,
            prior_delta,
            parent,
            &mut active_semantic,
            &pool_index,
            &pool,
        )?;

        let mut relevant_paths: Vec<&[u8]> = relevant.iter().copied().collect();
        relevant_paths.sort_unstable();
        let mut positive_keys = Vec::new();
        for path in &relevant_paths {
            if let Some((oid, chunks)) = active_semantic.get(*path)
                && has_nonempty_chunks(chunks)
            {
                positive_keys.push((path.to_vec(), oid.clone(), chunks.clone()));
            }
        }
        if positive_keys.is_empty() {
            skips.add("no positive chunk vectors", queries.len());
            previous = Some((parent, commit.hash.as_str(), delta));
            continue;
        }

        let negative_candidates: Vec<(Vec<u8>, Arc<FileChunks>)> = active_semantic
            .iter()
            .filter(|(path, (_, chunks))| {
                !relevant.contains(path.as_slice()) && has_nonempty_chunks(chunks)
            })
            .map(|(path, (_, chunks))| (path.clone(), chunks.clone()))
            .collect();
        if negative_candidates.is_empty() {
            skips.add("no non-relevant chunk vectors", queries.len());
            previous = Some((parent, commit.hash.as_str(), delta));
            continue;
        }

        for (record, query_text) in queries {
            if query_text.trim().is_empty() {
                skips.add("empty query embedding", 1);
                continue;
            }
            let query = encoder.encode_query(query_text)?;
            if query.nrows() == 0 {
                skips.add("empty query embedding", 1);
                continue;
            }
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

            let mut scored = maxsim::score_files(&query.view(), &negative_candidates);
            scored.sort_unstable_by(|(pa, a), (pb, b)| b.total_cmp(a).then_with(|| pa.cmp(pb)));

            let mut intern = |path: Vec<u8>, oid: String, chunks: Arc<FileChunks>| -> usize {
                let key = (path.clone(), oid.clone());
                if let Some(&id) = pool_index.get(&key) {
                    id
                } else {
                    let id = pool.len();
                    pool_index.insert(key, id);
                    pool.push(FileRef {
                        path,
                        blob_oid: oid,
                        chunks,
                    });
                    id
                }
            };

            let negatives: Vec<usize> = scored
                .iter()
                .take(max_negatives)
                .map(|(path, _)| {
                    let (oid, chunks) = active_semantic.get(path).expect("active negative file");
                    intern(path.clone(), oid.clone(), chunks.clone())
                })
                .collect();

            let positives: Vec<usize> = positive_keys
                .iter()
                .map(|(path, oid, chunks)| intern(path.clone(), oid.clone(), chunks.clone()))
                .collect();

            let source = if record.is_some() {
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
            if collected.len() >= max_cases {
                break 'walk;
            }
        }
        previous = Some((parent, commit.hash.as_str(), delta));
    }
    drop(touched_paths);
    drop(history);
    drop(active_semantic);

    // Order cases oldest first so Python can take the newest tail as chronological validation.
    collected.reverse();
    let dim = dim.unwrap_or(0);

    // Reindex unique files in chronological order of first appearance without duplicating buffers.
    let mut pool_slots: Vec<Option<FileRef>> = pool.into_iter().map(Some).collect();
    let mut remap: Vec<Option<usize>> = vec![None; pool_slots.len()];
    let mut unique_files: Vec<FileRef> = Vec::with_capacity(pool_slots.len());
    let mut assign = |old_id: usize| -> usize {
        if let Some(new_id) = remap[old_id] {
            new_id
        } else {
            let new_id = unique_files.len();
            remap[old_id] = Some(new_id);
            unique_files.push(pool_slots[old_id].take().expect("unique pool entry"));
            new_id
        }
    };
    for case in &mut collected {
        for id in &mut case.positives {
            *id = assign(*id);
        }
        for id in &mut case.negatives {
            *id = assign(*id);
        }
    }

    fs::create_dir_all(output_dir)
        .with_context(|| format!("creating export directory {}", output_dir.display()))?;

    let mut manifest_files = Vec::with_capacity(unique_files.len());
    let mut manifest_cases = Vec::with_capacity(collected.len());
    let mut vectors_sha256 = String::new();

    store::write_atomic(&output_dir.join(VECTORS_FILENAME), |file| {
        let mut writer = HashingWriter::new(BufWriter::new(file));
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
            let (path, path_bytes) = match std::str::from_utf8(&entry.path) {
                Ok(valid) => (valid.to_owned(), None),
                Err(_) => (
                    String::from_utf8_lossy(&entry.path).into_owned(),
                    Some(entry.path.clone()),
                ),
            };
            manifest_files.push(ManifestFile {
                path,
                path_bytes,
                blob_oid: entry.blob_oid.clone(),
                chunks: slices,
            });
        }

        for case in &collected {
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

        vectors_sha256 = writer.finish()?;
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
        vectors_sha256,
        files: manifest_files,
        cases: manifest_cases,
    };
    let manifest_json = serde_json::to_vec_pretty(&manifest)?;
    store::write_atomic(&output_dir.join(MANIFEST_FILENAME), |file| {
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
