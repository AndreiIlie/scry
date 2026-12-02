use std::{collections::BTreeMap, path::Path, sync::Arc};

use anyhow::{Context, Result, ensure};
use rusqlite::{Connection, TransactionBehavior, params};

use super::{ChunkEmbedding, FileChunks, SemanticEncoder};
use crate::{
    chunk::chunk_file,
    git::{Change, Entry, Repository, WorktreeChanges},
    store,
};

pub(crate) type ActiveFiles = BTreeMap<Vec<u8>, (String, Arc<FileChunks>)>;

pub(crate) struct SemanticCache(Connection);

impl SemanticCache {
    pub fn open_at(repo: &Repository, root: &Path) -> Result<Self> {
        let path = store::repo_data_dir(repo, root)?.join("semantic.sqlite3");
        let db = store::open_wal(
            &path,
            &["CREATE TABLE IF NOT EXISTS semantic_files (
                 model_key TEXT NOT NULL, path BLOB NOT NULL,
                 blob_oid TEXT NOT NULL, chunks BLOB NOT NULL,
                 PRIMARY KEY (model_key, path, blob_oid)
             ) WITHOUT ROWID;"],
        )?;
        Ok(Self(db))
    }

    /// Keep a single read snapshot and use the exact primary key for every lookup.
    pub(crate) fn get_many<'a>(
        &mut self,
        model: &str,
        entries: impl Iterator<Item = &'a Entry>,
        active: &mut ActiveFiles,
    ) -> Result<Vec<&'a Entry>> {
        let mut missing = Vec::new();
        let tx = self.0.transaction()?;
        let mut read = tx.prepare_cached(
            "SELECT chunks FROM semantic_files WHERE model_key = ? AND path = ? AND blob_oid = ?",
        )?;
        for entry in entries {
            if active
                .get(&entry.path)
                .is_some_and(|(oid, _)| oid == &entry.oid)
            {
                continue;
            }
            let mut rows = read.query(params![model, entry.path, entry.oid])?;
            if let Some(row) = rows.next()? {
                let chunks = FileChunks::decode(row.get_ref(0)?.as_blob()?)?;
                active.insert(entry.path.clone(), (entry.oid.clone(), Arc::new(chunks)));
            } else {
                missing.push(entry);
            }
        }
        drop(read);
        tx.commit()?;
        Ok(missing)
    }

    fn put_many(&mut self, model: &str, files: &[((Vec<u8>, String), FileChunks)]) -> Result<()> {
        let tx = self
            .0
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        let mut write = tx.prepare_cached(
            "INSERT OR IGNORE INTO semantic_files(model_key, path, blob_oid, chunks)
             VALUES (?, ?, ?, ?)",
        )?;
        for ((path, oid), chunks) in files {
            write.execute(params![model, path, oid, chunks.encode()?])?;
        }
        drop(write);
        tx.commit()?;
        Ok(())
    }

    /// Update `active` for a tree transition, removing replaced/deleted blobs and loading new ones.
    /// `reuse` may supply already-held chunk embeddings for `(path, blob_oid)` before hitting SQLite.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_changes(
        &mut self,
        repo: &Repository,
        model: &str,
        encoder: &dyn SemanticEncoder,
        reset: bool,
        changes: &[Change],
        active: &mut ActiveFiles,
        mut reuse: impl FnMut(&[u8], &str) -> Option<Arc<FileChunks>>,
    ) -> Result<()> {
        if reset {
            active.clear();
        }
        for change in changes {
            if let Some(old) = &change.old
                && !change
                    .new
                    .as_ref()
                    .is_some_and(|new| new.is_blob && new.path == old.path && new.oid == old.oid)
            {
                active.remove(&old.path);
            }
        }
        let mut missing = Vec::new();
        for entry in changes
            .iter()
            .filter_map(|change| change.new.as_ref())
            .filter(|entry| entry.is_blob)
        {
            if active
                .get(&entry.path)
                .is_some_and(|(oid, _)| oid == &entry.oid)
            {
                continue;
            }
            if let Some(chunks) = reuse(&entry.path, &entry.oid) {
                active.insert(entry.path.clone(), (entry.oid.clone(), chunks));
            } else {
                missing.push(entry);
            }
        }
        if !missing.is_empty() {
            self.load_committed(repo, model, encoder, missing.into_iter(), active)?;
        }
        Ok(())
    }

    pub fn load_committed<'a>(
        &mut self,
        repo: &Repository,
        model: &str,
        encoder: &dyn SemanticEncoder,
        entries: impl Iterator<Item = &'a Entry>,
        active: &mut ActiveFiles,
    ) -> Result<()> {
        self.load_committed_with_progress(repo, model, encoder, entries, active, |_, _| Ok(()))
    }

    /// Report encoded and total uncached files, from zero, after each stored batch.
    pub fn load_committed_with_progress<'a>(
        &mut self,
        repo: &Repository,
        model: &str,
        encoder: &dyn SemanticEncoder,
        entries: impl Iterator<Item = &'a Entry>,
        active: &mut ActiveFiles,
        progress: impl FnMut(usize, usize) -> Result<()>,
    ) -> Result<()> {
        let missing = self.get_many(model, entries, active)?;
        self.encode_missing(repo, model, encoder, missing, active, progress)
    }

    pub(crate) fn encode_missing(
        &mut self,
        repo: &Repository,
        model: &str,
        encoder: &dyn SemanticEncoder,
        missing: Vec<&Entry>,
        active: &mut ActiveFiles,
        mut progress: impl FnMut(usize, usize) -> Result<()>,
    ) -> Result<()> {
        let (total, mut done) = (missing.len(), 0);
        progress(done, total)?;
        let mut batch = DocumentBatch::new(encoder, |files| {
            self.put_many(model, &files)?;
            done += files.len();
            progress(done, total)?;
            for ((path, oid), chunks) in files {
                active.insert(path, (oid, Arc::new(chunks)));
            }
            Ok(())
        });
        repo.read_blobs(missing.into_iter(), |entry, contents| {
            let bytes = contents.with_context(|| {
                format!(
                    "missing Git blob {} for {}",
                    entry.oid,
                    String::from_utf8_lossy(&entry.path)
                )
            })?;
            batch.push(
                (entry.path.clone(), entry.oid.clone()),
                chunk_file(&entry.path, bytes),
            )
        })?;
        batch.flush()
    }
}

pub(crate) fn encode_worktree(
    changes: &WorktreeChanges,
    encoder: &dyn SemanticEncoder,
    files: &mut Vec<(Vec<u8>, Arc<FileChunks>)>,
) -> Result<()> {
    let mut batch = DocumentBatch::new(encoder, |encoded| {
        files.extend(
            encoded
                .into_iter()
                .map(|(path, chunks)| (path, Arc::new(chunks))),
        );
        Ok(())
    });
    for (path, bytes) in changes {
        if let Some(bytes) = bytes {
            let chunks = chunk_file(path, bytes);
            batch.push(path.clone(), chunks)?;
        }
    }
    batch.flush()
}

// Group small files into one encoder call. A large file gets several calls,
// but its cache row is published only after all of its chunks are packed.
const BATCH_SIZE: usize = 64;

struct DocumentBatch<'a, K, F> {
    encoder: &'a dyn SemanticEncoder,
    publish: F,
    files: Vec<(K, usize)>,
    texts: Vec<String>,
}

impl<'a, K, F: FnMut(Vec<(K, FileChunks)>) -> Result<()>> DocumentBatch<'a, K, F> {
    fn new(encoder: &'a dyn SemanticEncoder, publish: F) -> Self {
        Self {
            encoder,
            publish,
            files: Vec::new(),
            texts: Vec::new(),
        }
    }

    fn push(&mut self, key: K, chunks: Vec<String>) -> Result<()> {
        if self.texts.len() + chunks.len() > BATCH_SIZE {
            self.flush()?;
        }
        self.files.push((key, chunks.len()));
        self.texts.extend(chunks);
        if self.texts.len() >= BATCH_SIZE || self.files.len() >= BATCH_SIZE {
            self.flush()?;
        }
        Ok(())
    }

    fn flush(&mut self) -> Result<()> {
        if self.files.is_empty() {
            return Ok(());
        }
        let mut texts = self.texts.drain(..);
        let mut packed = Vec::with_capacity(texts.len());
        while texts.len() > 0 {
            let batch: Vec<_> = texts.by_ref().take(BATCH_SIZE).collect();
            let refs: Vec<_> = batch.iter().map(String::as_str).collect();
            let vectors = self.encoder.encode_documents(&refs)?;
            ensure!(
                vectors.len() == refs.len(),
                "encoder returned {} embeddings for {} chunks",
                vectors.len(),
                refs.len()
            );
            packed.extend(vectors.into_iter().map(|v| ChunkEmbedding::from_f32(&v)));
        }
        let mut packed = packed.into_iter();
        let files = self
            .files
            .drain(..)
            .map(|(key, n)| {
                (
                    key,
                    FileChunks {
                        chunks: packed.by_ref().take(n).collect(),
                    },
                )
            })
            .collect();
        (self.publish)(files)
    }
}
