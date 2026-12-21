use std::{
    collections::{BTreeMap, HashMap},
    path::Path,
    sync::Arc,
};

use anyhow::{Context, Result, ensure};
use rusqlite::{Connection, OptionalExtension, TransactionBehavior, params};

use super::{ChunkEmbedding, FileChunks, SemanticEncoder};
use crate::{
    chunk::chunk_file,
    git::{Change, Entry, Repository, WorktreeChanges, blob_oid},
    store,
};

pub(crate) type ActiveFiles = BTreeMap<Vec<u8>, (String, Arc<FileChunks>)>;

/// Chunk text a lookup encodes before answering: about two seconds on a desktop CPU.
const INLINE_TEXT: usize = 160 * 1024;

/// Edited and untracked files, each as the blob Git would store for the same bytes,
/// so its vectors are found again once it is committed unchanged. Ordered by path.
#[derive(Default)]
pub(crate) struct Edits<'a>(Vec<(Entry, &'a [u8])>);

impl<'a> Edits<'a> {
    pub fn new(changes: &'a WorktreeChanges, head: &str) -> Self {
        Self(
            changes
                .iter()
                .filter_map(|(path, bytes)| {
                    let bytes = bytes.as_deref()?;
                    let entry = Entry {
                        path: path.clone(),
                        oid: blob_oid(bytes, head),
                        is_blob: true,
                    };
                    Some((entry, bytes))
                })
                .collect(),
        )
    }

    pub fn entries(&self) -> impl Iterator<Item = &Entry> {
        self.0.iter().map(|(entry, _)| entry)
    }

    fn bytes(&self, entry: &Entry) -> Option<&'a [u8]> {
        let index = self
            .0
            .binary_search_by(|(edit, _)| edit.path.cmp(&entry.path))
            .ok()?;
        let (edit, bytes) = &self.0[index];
        (edit.oid == entry.oid).then_some(*bytes)
    }
}

/// How far this repository's preparation has come.
#[derive(Default)]
pub(crate) struct Preparation {
    /// The model that training last finished for, even with too few cases for a ranker.
    pub model_key: Option<String>,
    /// Why the last background attempt failed.
    pub failure: Option<String>,
}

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
             ) WITHOUT ROWID;
             CREATE TABLE IF NOT EXISTS preparation (
                 id INTEGER PRIMARY KEY CHECK(id = 1), model_key TEXT, failure TEXT
             );"],
        )?;
        Ok(Self(db))
    }

    pub fn preparation(&self) -> Result<Preparation> {
        Ok(self
            .0
            .query_row(
                "SELECT model_key, failure FROM preparation WHERE id = 1",
                [],
                |row| {
                    Ok(Preparation {
                        model_key: row.get(0)?,
                        failure: row.get(1)?,
                    })
                },
            )
            .optional()?
            .unwrap_or_default())
    }

    /// Record that training finished for `model`.
    pub fn set_prepared(&self, model: &str) -> Result<()> {
        self.0.execute(
            "INSERT OR REPLACE INTO preparation(id, model_key, failure) VALUES (1, ?, NULL)",
            [model],
        )?;
        Ok(())
    }

    pub fn set_failure(&self, failure: Option<&str>) -> Result<()> {
        self.0.execute(
            "INSERT INTO preparation(id, failure) VALUES (1, ?)
             ON CONFLICT(id) DO UPDATE SET failure = excluded.failure",
            [failure],
        )?;
        Ok(())
    }

    /// The entries without stored vectors, found without reading any vectors.
    pub fn missing<'a>(
        &self,
        model: &str,
        entries: impl Iterator<Item = &'a Entry>,
    ) -> Result<Vec<&'a Entry>> {
        let mut missing: Vec<_> = entries.collect();
        if missing.is_empty() {
            return Ok(missing);
        }
        let mut lacking: HashMap<&[u8], Vec<&str>> = HashMap::new();
        for entry in &missing {
            lacking.entry(&entry.path).or_default().push(&entry.oid);
        }
        // A key search loads the vectors of every row it compares, while a scan reads only
        // the keys. The unary plus keeps SQLite from searching.
        let mut stored = self
            .0
            .prepare("SELECT path, blob_oid FROM semantic_files WHERE +model_key = ?")?;
        let mut rows = stored.query([model])?;
        while let Some(row) = rows.next()? {
            if let Some(oids) = lacking.get_mut(row.get_ref(0)?.as_blob()?) {
                let stored = row.get_ref(1)?.as_str()?;
                oids.retain(|oid| *oid != stored);
            }
        }
        missing.retain(|entry| lacking[entry.path.as_slice()].contains(&entry.oid.as_str()));
        Ok(missing)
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
        let missing = self.get_many(model, missing.into_iter(), active)?;
        self.encode_missing(
            repo,
            model,
            encoder,
            &missing,
            &Edits::default(),
            active,
            |_, _| Ok(()),
        )
    }

    /// Encode, store and activate `missing`, reporting encoded and total files, from zero,
    /// after each stored batch.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_missing(
        &mut self,
        repo: &Repository,
        model: &str,
        encoder: &dyn SemanticEncoder,
        missing: &[&Entry],
        edits: &Edits,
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
        read_files(repo, missing, edits, |entry, bytes| {
            batch.push(
                (entry.path.clone(), entry.oid.clone()),
                chunk_file(&entry.path, bytes),
            )
        })?;
        batch.flush()
    }

    /// Encode and store files already chunked by `chunk_inline`.
    pub fn encode_chunked(
        &mut self,
        model: &str,
        encoder: &dyn SemanticEncoder,
        files: Vec<ChunkedFile>,
    ) -> Result<()> {
        let mut batch = DocumentBatch::new(encoder, |files| self.put_many(model, &files));
        for (entry, chunks) in files {
            batch.push((entry.path.clone(), entry.oid.clone()), chunks)?;
        }
        batch.flush()
    }
}

pub(crate) type ChunkedFile<'a> = (&'a Entry, Vec<String>);

/// Chunk `missing` if a lookup can encode it all before answering. None means it can't;
/// the files after the one that passed the limit are left unread.
pub(crate) fn chunk_inline<'a>(
    repo: &Repository,
    missing: &[&'a Entry],
    edits: &Edits,
) -> Result<Option<Vec<ChunkedFile<'a>>>> {
    let mut files = Vec::with_capacity(missing.len().min(BATCH_SIZE));
    let mut size = 0;
    for batch in missing.chunks(BATCH_SIZE) {
        let mut chunked = BTreeMap::new();
        read_files(repo, batch, edits, |entry, bytes| {
            if size <= INLINE_TEXT {
                let chunks = chunk_file(&entry.path, bytes);
                size += chunks.iter().map(String::len).sum::<usize>();
                chunked.insert(entry.path.clone(), chunks);
            }
            Ok(())
        })?;
        if size > INLINE_TEXT {
            return Ok(None);
        }
        for entry in batch {
            let chunks = chunked.remove(&entry.path).context("unread file")?;
            files.push((*entry, chunks));
        }
    }
    Ok(Some(files))
}

/// Read each entry from the edit it stands for, else from Git.
fn read_files(
    repo: &Repository,
    entries: &[&Entry],
    edits: &Edits,
    mut visit: impl FnMut(&Entry, &[u8]) -> Result<()>,
) -> Result<()> {
    let mut committed = Vec::new();
    for &entry in entries {
        match edits.bytes(entry) {
            Some(bytes) => visit(entry, bytes)?,
            None => committed.push(entry),
        }
    }
    repo.read_blobs(committed.into_iter(), |entry, contents| {
        let bytes = contents.with_context(|| {
            format!(
                "missing Git blob {} for {}",
                entry.oid,
                String::from_utf8_lossy(&entry.path)
            )
        })?;
        visit(entry, bytes)
    })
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

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use std::process::Command;

    use ndarray::Array2;

    use super::*;

    /// Bytes this thread has read. SQLite's own page counts leave out large values.
    fn bytes_read() -> Result<usize> {
        let io = std::fs::read_to_string("/proc/thread-self/io")?;
        let count = io.lines().find_map(|line| line.strip_prefix("rchar: "));
        Ok(count.context("missing rchar")?.parse()?)
    }

    #[test]
    fn finding_missing_files_reads_no_vectors() -> Result<()> {
        let fixture = tempfile::tempdir()?;
        let dir = fixture.path().join("repo");
        ensure!(
            Command::new("git")
                .args(["init", "-q"])
                .arg(&dir)
                .status()?
                .success()
        );
        let repo = Repository::open(&dir)?;
        let data = fixture.path().join("data");
        let entry = |n: usize, oid: &str| Entry {
            path: format!("file{n:02}").into_bytes(),
            oid: oid.to_owned(),
            is_blob: true,
        };
        let vectors = || FileChunks {
            chunks: vec![ChunkEmbedding::from_f32(&Array2::zeros((400, 128)))],
        };
        let size = vectors().encode()?.len();
        let files: Vec<_> = (0..40)
            .map(|n| ((entry(n, "old").path, "old".to_owned()), vectors()))
            .collect();
        SemanticCache::open_at(&repo, &data)?.put_many("model", &files)?;

        let cache = SemanticCache::open_at(&repo, &data)?;
        let mut entries: Vec<_> = (0..40).map(|n| entry(n, "old")).collect();
        entries.extend([entry(3, "new"), entry(40, "old")]);
        let before = bytes_read()?;
        let missing = cache.missing("model", entries.iter())?;
        let read = bytes_read()? - before;
        let missing: Vec<_> = missing.iter().map(|e| (&*e.path, &*e.oid)).collect();
        assert_eq!(missing, [(&b"file03"[..], "new"), (b"file40", "old")]);

        assert!(read < size, "read {read} bytes");
        assert_eq!(cache.missing("other", entries.iter())?.len(), entries.len());
        Ok(())
    }
}
