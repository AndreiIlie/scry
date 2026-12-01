use std::{
    collections::BTreeMap,
    fs, io,
    path::{Path, PathBuf},
    process::Command,
    str,
};

use anyhow::{Context, Result, ensure};

#[derive(Debug)]
pub struct Repository {
    root: PathBuf,
    common_dir: PathBuf,
}

#[derive(Debug)]
pub struct Commit {
    pub hash: String,
    pub parents: Vec<String>,
    pub committed_at: i64,
    pub message: String,
}

#[derive(Debug)]
pub struct Entry {
    pub path: Vec<u8>,
    pub oid: String,
    pub is_blob: bool,
}

/// One changed file. A rename carries both names in the same change.
#[derive(Debug)]
pub struct Change {
    pub old: Option<Entry>,
    pub new: Option<Entry>,
}

fn git_at(root: &Path, args: &[&str]) -> Result<Vec<u8>> {
    let output = Command::new("git")
        .args([
            "--no-optional-locks",
            "--no-lazy-fetch",
            "--no-replace-objects",
            "-C",
        ])
        .arg(root)
        .args(args)
        .output()
        .context("running git")?;
    ensure!(
        output.status.success(),
        "git {} in {}: {}",
        args[0],
        root.display(),
        String::from_utf8_lossy(&output.stderr).trim_end()
    );
    Ok(output.stdout)
}

fn path_from_git(bytes: &[u8]) -> Result<&Path> {
    #[cfg(unix)]
    {
        use std::{ffi::OsStr, os::unix::ffi::OsStrExt};
        Ok(Path::new(OsStr::from_bytes(bytes)))
    }
    #[cfg(not(unix))]
    {
        Ok(Path::new(str::from_utf8(bytes)?))
    }
}

fn reported_path(root: &Path, flag: &str) -> Result<PathBuf> {
    let raw = git_at(root, &["rev-parse", "--path-format=absolute", flag])?;
    Ok(path_from_git(raw.strip_suffix(b"\n").context("missing Git path")?)?.canonicalize()?)
}

impl Repository {
    pub fn open(path: &Path) -> Result<Self> {
        Ok(Self {
            root: reported_path(path, "--show-toplevel")?,
            common_dir: reported_path(path, "--git-common-dir")?,
        })
    }

    pub fn common_dir(&self) -> &Path {
        &self.common_dir
    }

    pub fn head(&self) -> Result<String> {
        let out = git_at(&self.root, &["rev-parse", "--verify", "HEAD^{commit}"])?;
        Ok(str::from_utf8(&out)?.trim_end().to_owned())
    }

    pub fn commit(&self, hash: &str) -> Result<Commit> {
        let raw = git_at(&self.root, &["cat-file", "commit", hash])?;
        let end = raw
            .windows(2)
            .position(|w| w == b"\n\n")
            .context("missing commit headers")?;
        let mut parents = Vec::new();
        let mut committed_at = None;
        let mut encoded = false;
        for line in raw[..end].split(|b| *b == b'\n') {
            if let Some(parent) = line.strip_prefix(b"parent ") {
                parents.push(str::from_utf8(parent)?.to_owned());
            } else if let Some(committer) = line.strip_prefix(b"committer ") {
                let time = committer
                    .rsplit(|b| *b == b' ')
                    .nth(1)
                    .context("missing committer time")?;
                committed_at = Some(str::from_utf8(time)?.parse()?);
            } else if line.starts_with(b"encoding ") {
                encoded = true;
            }
        }
        let message = if encoded {
            let out = git_at(
                &self.root,
                &[
                    "log",
                    "-1",
                    "-z",
                    "--no-patch",
                    "--no-notes",
                    "--no-decorate",
                    "--no-show-signature",
                    "--encoding=UTF-8",
                    "--format=%B",
                    hash,
                    "--",
                ],
            )?;
            String::from_utf8_lossy(
                out.strip_suffix(&[0])
                    .context("missing message terminator")?,
            )
            .into_owned()
        } else {
            String::from_utf8_lossy(&raw[end + 2..]).into_owned()
        };
        Ok(Commit {
            hash: hash.to_owned(),
            parents,
            committed_at: committed_at.context("missing committer")?,
            message,
        })
    }

    /// Ask Git for its terminal trailer block, including continuation lines.
    pub fn message_without_trailers<'a>(&self, commit: &'a Commit) -> Result<&'a str> {
        let message = commit.message.trim_end();
        if !message.contains('\n') {
            return Ok(message);
        }
        let trailers = git_at(
            &self.root,
            &[
                "log",
                "-1",
                "--no-patch",
                "--no-notes",
                "--no-decorate",
                "--no-show-signature",
                "--encoding=UTF-8",
                "--format=format:%(trailers)",
                &commit.hash,
                "--",
            ],
        )?;
        let trailers = String::from_utf8_lossy(&trailers);
        Ok(message.strip_suffix(trailers.trim_end()).unwrap_or(message))
    }

    pub fn tree(&self, tip: &str) -> Result<Vec<Entry>> {
        let out = git_at(&self.root, &["ls-tree", "-r", "-z", "--full-tree", tip])?;
        nul_fields(&out)
            .map(|record| {
                let tab = record
                    .iter()
                    .position(|b| *b == b'\t')
                    .context("missing tree entry path")?;
                let mut fields = str::from_utf8(&record[..tab])?.split_whitespace();
                let kind = fields.nth(1).context("missing object type")?;
                let oid = fields.next().context("missing object ID")?;
                Ok(Entry {
                    path: record[tab + 1..].to_vec(),
                    oid: oid.to_owned(),
                    is_blob: kind == "blob",
                })
            })
            .collect()
    }

    pub fn blob(&self, oid: &str) -> Result<Vec<u8>> {
        git_at(&self.root, &["cat-file", "blob", oid])
    }

    /// Compare complete trees, including across branches. None denotes the empty tree.
    pub fn changes(&self, base: Option<&str>, tip: &str) -> Result<Vec<Change>> {
        let Some(base) = base else {
            return Ok(self
                .tree(tip)?
                .into_iter()
                .map(|entry| Change {
                    old: None,
                    new: Some(entry),
                })
                .collect());
        };
        let out = git_at(
            &self.root,
            &[
                "diff-tree",
                "-r",
                "--raw",
                "--no-abbrev",
                "--no-commit-id",
                "--no-ext-diff",
                "--no-textconv",
                "--ignore-submodules=none",
                "--find-renames",
                "-l0",
                "-z",
                base,
                tip,
                "--",
            ],
        )?;
        let mut fields = nul_fields(&out);
        let mut changes = Vec::new();
        while let Some(header) = fields.next() {
            let header = header.strip_prefix(b":").context("invalid diff header")?;
            let parts: Vec<_> = str::from_utf8(header)?.split_whitespace().collect();
            let [old_mode, new_mode, old_oid, new_oid, status] = parts.as_slice() else {
                anyhow::bail!("invalid diff fields");
            };
            let old_path = fields.next().context("missing diff path")?;
            let new_path = if status.starts_with('R') {
                fields.next().context("missing rename destination")?
            } else {
                old_path
            };
            let entry = |mode: &str, oid: &str, path: &[u8]| {
                (mode != "000000").then(|| Entry {
                    path: path.to_vec(),
                    oid: oid.to_owned(),
                    is_blob: mode != "160000",
                })
            };
            changes.push(Change {
                old: entry(old_mode, old_oid, old_path),
                new: entry(new_mode, new_oid, new_path),
            });
        }
        Ok(changes)
    }

    /// Current disk bytes for changed paths. None removes a path from the committed view.
    pub fn worktree_changes(&self, head: &str) -> Result<BTreeMap<Vec<u8>, Option<Vec<u8>>>> {
        let diff = git_at(
            &self.root,
            &[
                "diff",
                "--name-status",
                "-z",
                "--no-renames",
                "--no-ext-diff",
                "--no-textconv",
                "--ignore-submodules=none",
                head,
                "--",
            ],
        )?;
        let mut fields = nul_fields(&diff);
        let mut contents = BTreeMap::new();
        while let Some(status) = fields.next() {
            let path = fields.next().context("missing working-tree path")?;
            let bytes = if status == b"D" {
                None
            } else {
                self.disk_blob(path)?
            };
            contents.insert(path.to_vec(), bytes);
        }
        let others = git_at(
            &self.root,
            &["ls-files", "--others", "--exclude-standard", "-z", "--"],
        )?;
        for path in nul_fields(&others) {
            if let Some(bytes) = self.disk_blob(path)? {
                contents.insert(path.to_vec(), Some(bytes));
            }
        }
        Ok(contents)
    }

    fn disk_blob(&self, name: &[u8]) -> Result<Option<Vec<u8>>> {
        let path = self.root.join(path_from_git(name)?);
        let file_type = match fs::symlink_metadata(&path) {
            Ok(metadata) => metadata.file_type(),
            Err(error)
                if matches!(
                    error.kind(),
                    io::ErrorKind::NotFound | io::ErrorKind::NotADirectory
                ) =>
            {
                return Ok(None);
            }
            Err(error) => return Err(error).with_context(|| format!("reading {}", path.display())),
        };
        if file_type.is_symlink() {
            return Ok(Some(
                fs::read_link(path)?.as_os_str().as_encoded_bytes().to_vec(),
            ));
        }
        if file_type.is_file() {
            return Ok(Some(
                fs::read(&path).with_context(|| format!("reading {}", path.display()))?,
            ));
        }
        Ok(None)
    }
}

fn nul_fields(bytes: &[u8]) -> impl Iterator<Item = &[u8]> {
    bytes.split(|b| *b == 0).filter(|field| !field.is_empty())
}
