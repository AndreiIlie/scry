use std::{
    borrow::Cow,
    collections::{BTreeMap, HashSet},
    fmt, fs,
    io::{self, BufRead, Read, Write},
    ops::ControlFlow,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    str,
    sync::LazyLock,
};

use anyhow::{Context, Error, Result, bail, ensure};
use regex::Regex;
use sha1::{Digest, Sha1};
use sha2::Sha256;

#[cfg(test)]
mod tests;

#[derive(Debug)]
pub struct Repository {
    git: Git,
    shallow_file: PathBuf,
    common_dir: PathBuf,
}

pub type WorktreeChanges = BTreeMap<Vec<u8>, Option<Vec<u8>>>;

#[derive(Debug)]
pub struct Commit {
    pub hash: String,
    pub parents: Vec<String>,
    pub committed_at: i64,
    pub message: String,
}

#[derive(Debug, Clone)]
pub struct Entry {
    pub path: Vec<u8>,
    pub oid: String,
    pub is_blob: bool,
}

/// A file whose contents Git lacks, as in a partial clone.
#[derive(Debug)]
pub(crate) struct MissingBlob {
    path: Vec<u8>,
    oid: String,
}

impl MissingBlob {
    pub fn new(entry: &Entry) -> Self {
        Self {
            path: entry.path.clone(),
            oid: entry.oid.clone(),
        }
    }
}

impl fmt::Display for MissingBlob {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let path = String::from_utf8_lossy(&self.path);
        write!(f, "missing Git blob {} for {path}", self.oid)
    }
}

impl std::error::Error for MissingBlob {}

/// One changed file. A rename carries both names in the same change.
#[derive(Debug)]
pub struct Change {
    pub old: Option<Entry>,
    pub new: Option<Entry>,
}

/// A previously read two-tree comparison, including the direction of the diff.
pub(crate) struct TreeDelta<'a> {
    pub base: &'a str,
    pub tip: &'a str,
    pub changes: &'a [Change],
}

#[derive(Debug)]
struct Git {
    root: PathBuf,
    clear_env: Vec<String>,
}

impl Git {
    fn command(&self, args: &[&str]) -> Command {
        let mut command = Command::new("git");
        for name in &self.clear_env {
            command.env_remove(name);
        }
        command
            .args([
                "--no-optional-locks",
                "--no-lazy-fetch",
                "--no-replace-objects",
                "-C",
            ])
            .arg(&self.root)
            .args(args);
        command
    }

    fn run(&self, args: &[&str]) -> Result<Vec<u8>> {
        let output = self.command(args).output().context("running git")?;
        ensure!(
            output.status.success(),
            "git {} in {}: {}",
            args[0],
            self.root.display(),
            String::from_utf8_lossy(&output.stderr).trim_end()
        );
        Ok(output.stdout)
    }

    fn path(&self, args: &[&str]) -> Result<PathBuf> {
        let mut query = vec!["rev-parse", "--path-format=absolute"];
        query.extend_from_slice(args);
        let raw = self.run(&query)?;
        Ok(path_from_git(raw.strip_suffix(b"\n").context("missing Git path")?)?.to_owned())
    }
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

impl Repository {
    pub fn open(path: &Path) -> Result<Self> {
        Self::discover(path, true)
    }

    pub fn current() -> Result<Self> {
        Self::discover(Path::new("."), false)
    }

    fn discover(path: &Path, explicit: bool) -> Result<Self> {
        let mut git = Git {
            root: path.to_owned(),
            clear_env: Vec::new(),
        };
        if explicit {
            // Git lists the repository-local environment a hook or alias can inherit.
            git.clear_env = str::from_utf8(&git.run(&["rev-parse", "--local-env-vars"])?)?
                .lines()
                .map(str::to_owned)
                .collect();
        }
        let common_dir = git.path(&["--git-common-dir"])?.canonicalize()?;
        let shallow_file = git.path(&["--git-path", "shallow"])?;
        git.root = git.path(&["--show-toplevel"])?.canonicalize()?;
        Ok(Self {
            git,
            common_dir,
            shallow_file,
        })
    }

    pub fn shallow_roots(&self) -> Result<HashSet<String>> {
        match fs::read_to_string(&self.shallow_file) {
            Ok(raw) => Ok(raw.lines().map(str::to_owned).collect()),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(HashSet::new()),
            Err(error) => {
                Err(error).with_context(|| format!("reading {}", self.shallow_file.display()))
            }
        }
    }

    pub fn common_dir(&self) -> &Path {
        &self.common_dir
    }

    /// Whether `open` found it from a path, ignoring Git's repository environment.
    pub(crate) fn opened_by_path(&self) -> bool {
        !self.git.clear_env.is_empty()
    }

    /// The working tree's top-level folder.
    pub fn root(&self) -> &Path {
        &self.git.root
    }

    pub fn head(&self) -> Result<String> {
        self.resolve_commit("HEAD")
    }

    pub fn resolve_commit(&self, rev: &str) -> Result<String> {
        let spec = format!("{rev}^{{commit}}");
        let out = self
            .git
            .run(&["rev-parse", "--verify", "--end-of-options", &spec])?;
        Ok(str::from_utf8(&out)?.trim_end().to_owned())
    }

    /// Stream the starting commits and their ancestors, each with the paths it changed
    /// against its first parent. A root commit lists its whole tree, and a rename lists
    /// both names. Every commit other than a start follows at least one of its children.
    pub fn read_history(
        &self,
        starts: &[String],
        visit: impl FnMut(Commit, Vec<Vec<u8>>) -> Result<ControlFlow<()>>,
    ) -> Result<()> {
        let mut child = self
            .git
            .command(&[
                "-c",
                "advice.graftFileDeprecated=false", // GIT_GRAFT_FILE below triggers this hint.
                "log",
                "--stdin",
                "-z",
                "--name-only",
                "--root",
                "--diff-merges=first-parent",
                "--no-renames",
                "--ignore-submodules=none",
                "--no-ext-diff",
                "--no-textconv",
                "-O/dev/null", // Cancel diff.orderFile.
                "--no-notes",
                "--no-decorate",
                "--no-show-signature",
                "--encoding=UTF-8",
                "--format=format:%H%x00%P%x00%ct%x00%B%x00",
            ])
            .env("GIT_GRAFT_FILE", "/dev/null")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .context("starting git log")?;
        let result = (|| {
            // Git reads every start before writing, so closing stdin first cannot deadlock.
            let mut input = io::BufWriter::new(child.stdin.take().unwrap());
            for start in starts {
                writeln!(input, "{start}")?;
            }
            input.flush()?;
            drop(input);
            read_commits(io::BufReader::new(child.stdout.take().unwrap()), visit)
        })();
        if !matches!(result, Ok(ControlFlow::Continue(()))) {
            let _ = child.kill();
        }
        let status = child.wait()?;
        if result?.is_continue() {
            ensure!(status.success(), "git log exited with {status}");
        }
        Ok(())
    }

    /// Ask Git for its terminal trailer block, including continuation lines.
    pub fn message_without_trailers<'a>(&self, commit: &'a Commit) -> Result<Cow<'a, str>> {
        let mut message = commit.message.trim();
        if message.contains('\n') {
            let trailers = self.git.run(&[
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
            ])?;
            let trailers = String::from_utf8_lossy(&trailers);
            message = message
                .strip_suffix(trailers.trim_end())
                .unwrap_or(message)
                .trim_end();
        }
        Ok(without_subject_review_fields(message))
    }

    pub fn tree(&self, tip: &str) -> Result<Vec<Entry>> {
        let out = self.git.run(&["ls-tree", "-r", "-z", "--full-tree", tip])?;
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

    /// Stream one exact-length response at a time, keeping at most one blob in memory.
    pub(crate) fn read_blobs<'a>(
        &self,
        entries: impl Iterator<Item = &'a Entry>,
        mut visit: impl FnMut(&Entry, Option<&[u8]>) -> Result<()>,
    ) -> Result<()> {
        let mut entries = entries.peekable();
        if entries.peek().is_none() {
            return Ok(());
        }
        let mut child = self
            .git
            .command(&["cat-file", "--batch"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .context("starting git cat-file --batch")?;
        let result = (|| {
            let mut input = child.stdin.take().unwrap();
            let mut output = io::BufReader::new(child.stdout.take().unwrap());
            let mut header = String::new();
            let mut body = Vec::new();
            for entry in entries {
                writeln!(input, "{}", entry.oid)?;
                header.clear();
                output.read_line(&mut header)?;
                let mut fields = header.split_whitespace();
                let oid = fields.next();
                let kind = fields.next();
                if oid == Some(entry.oid.as_str()) && kind == Some("missing") {
                    visit(entry, None)?;
                    continue;
                }
                ensure!(
                    oid == Some(entry.oid.as_str()) && kind == Some("blob"),
                    "expected blob {}, git returned {}",
                    entry.oid,
                    header.trim_end()
                );
                let size = fields.next().context("missing Git blob size")?.parse()?;
                body.resize(size, 0);
                output.read_exact(&mut body)?;
                let mut end = [0];
                output.read_exact(&mut end)?;
                ensure!(end[0] == b'\n', "invalid Git blob terminator");
                visit(entry, Some(&body))?;
            }
            Ok(())
        })();
        let status = child.wait()?;
        result?;
        ensure!(
            status.success(),
            "git cat-file --batch exited with {status}"
        );
        Ok(())
    }

    /// Compare complete trees, including across branches. None denotes the empty tree.
    pub fn changes(&self, base: Option<&str>, tip: &str) -> Result<Vec<Change>> {
        self.compare_trees(base, tip, true).or_else(|error| {
            // Finding renames reads the files on both sides, which Git may lack.
            let changes = self.compare_trees(base, tip, false)?;
            let files = changes.iter().flat_map(|c| [&c.old, &c.new]).flatten();
            let mut missing = None;
            self.read_blobs(files.filter(|entry| entry.is_blob), |entry, contents| {
                if contents.is_none() && missing.is_none() {
                    missing = Some(MissingBlob::new(entry));
                }
                Ok(())
            })?;
            Err(match missing {
                Some(missing) => Error::new(missing).context(error),
                None => error,
            })
        })
    }

    /// The mined path count includes both sides of each rename. When that count
    /// leaves the limit in doubt, count possible pairs before comparing blobs.
    pub(crate) fn limited_changes(
        &self,
        base: &str,
        tip: &str,
        touched_paths: usize,
        limit: usize,
    ) -> Result<Option<Vec<Change>>> {
        if touched_paths.div_ceil(2) > limit {
            return Ok(None);
        }
        if touched_paths > limit {
            let unpaired = self.compare_trees(Some(base), tip, false)?;
            let added = unpaired
                .iter()
                .filter(|change| change.old.is_none())
                .count();
            let deleted = unpaired
                .iter()
                .filter(|change| change.new.is_none())
                .count();
            if unpaired.len() - added.min(deleted) > limit {
                return Ok(None);
            }
        }
        let changes = self.changes(Some(base), tip)?;
        Ok((changes.len() <= limit).then_some(changes))
    }

    pub(crate) fn compare_trees(
        &self,
        base: Option<&str>,
        tip: &str,
        renames: bool,
    ) -> Result<Vec<Change>> {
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
        let out = self.git.run(&[
            "diff-tree",
            "-r",
            "--raw",
            "--no-abbrev",
            "--no-commit-id",
            "--no-ext-diff",
            "--no-textconv",
            "--ignore-submodules=none",
            if renames {
                "--find-renames"
            } else {
                "--no-renames"
            },
            "-l0",
            "-z",
            base,
            tip,
            "--",
        ])?;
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
    pub fn worktree_changes(&self, head: &str) -> Result<WorktreeChanges> {
        let diff = self.git.run(&[
            "diff",
            "--name-status",
            "-z",
            "--no-renames",
            "--no-ext-diff",
            "--no-textconv",
            "--ignore-submodules=none",
            head,
            "--",
        ])?;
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
        let files = self.git.run(&[
            "ls-files",
            "-t",
            "-z",
            "--cached",
            "--others",
            "--exclude-standard",
            "--",
        ])?;
        for record in nul_fields(&files) {
            // Sparse paths can be absent on disk without a deletion in diff.
            if let Some(path) = record.strip_prefix(b"S ") {
                contents.insert(path.to_vec(), self.disk_blob(path)?);
            } else if let Some(path) = record.strip_prefix(b"? ")
                && let Some(bytes) = self.disk_blob(path)?
            {
                contents.insert(path.to_vec(), Some(bytes));
            }
        }
        Ok(contents)
    }

    pub(crate) fn read_worktree_file(&self, path: &Path) -> Result<Vec<u8>> {
        ensure!(
            path.components().all(|c| matches!(
                c,
                std::path::Component::Normal(_) | std::path::Component::CurDir
            )),
            "expected a repository-relative path"
        );
        self.disk_blob(path.as_os_str().as_encoded_bytes())?
            .with_context(|| format!("working-tree file unavailable: {}", path.display()))
    }

    fn disk_blob(&self, name: &[u8]) -> Result<Option<Vec<u8>>> {
        let mut path = self.git.root.clone();
        let mut components = path_from_git(name)?.iter().peekable();
        while let Some(component) = components.next() {
            path.push(component);
            // An omitted sparse directory can be replaced by a symlink.
            if components.peek().is_some() && path.is_symlink() {
                return Ok(None);
            }
        }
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

// Git can put review fields in the subject alongside prose or closing references.
fn without_subject_review_fields(message: &str) -> Cow<'_, str> {
    let subject_end = message
        .split_inclusive('\n')
        .take_while(|line| !line.trim_ascii().is_empty())
        .map(str::len)
        .sum();
    let (subject, body) = message.split_at(subject_end);
    if !subject.lines().any(|line| review_field(line) == Some(true)) {
        return Cow::Borrowed(message);
    }
    let mut in_field = false;
    let mut prose: String = subject
        .split_inclusive('\n')
        .filter(|line| {
            if !line.starts_with([' ', '\t']) {
                in_field = review_field(line).is_some();
            }
            !in_field // Indented continuation lines belong to the preceding field.
        })
        .collect();
    prose.push_str(body);
    Cow::Owned(prose)
}

// Some(false) marks a companion field whose value alone cannot identify a review.
fn review_field(line: &str) -> Option<bool> {
    let (key, value) = line.split_once(':')?;
    let value = value.trim();
    Some(match key.trim_end().to_ascii_lowercase().as_str() {
        "acked-by"
        | "approved-by"
        | "co-authored-by"
        | "co-developed-by"
        | "helped-by"
        | "mentored-by"
        | "reported-by"
        | "reported-and-tested-by"
        | "reviewed-by"
        | "reviewed-on"
        | "signed-off-by"
        | "suggested-by"
        | "tested-by" => true,
        "cc" => {
            static MAILBOX: LazyLock<Regex> = LazyLock::new(|| {
                Regex::new(r"^(?:[^<>]*<[^@\s<>]+@[^@\s<>]+>|[^@\s<>]+@[^@\s<>]+)$").unwrap()
            });
            MAILBOX.is_match(value)
        }
        "change-id" => value
            .strip_prefix(['I', 'i'])
            .is_some_and(|id| id.len() == 40 && id.bytes().all(|b| b.is_ascii_hexdigit())),
        _ => return None,
    })
}

/// The ID Git gives `bytes` stored unconverted as a blob, in the object format of the ID `like`.
pub(crate) fn blob_oid(bytes: &[u8], like: &str) -> String {
    let header = format!("blob {}\0", bytes.len());
    if like.len() == 64 {
        let hash = Sha256::new().chain_update(header).chain_update(bytes);
        format!("{:x}", hash.finalize())
    } else {
        let hash = Sha1::new().chain_update(header).chain_update(bytes);
        format!("{:x}", hash.finalize())
    }
}

fn nul_fields(bytes: &[u8]) -> impl Iterator<Item = &[u8]> {
    bytes.split(|b| *b == 0).filter(|field| !field.is_empty())
}

/// Read a NUL-terminated field without its terminator. Returns false at the end of input.
fn read_field(input: &mut impl BufRead, field: &mut Vec<u8>) -> Result<bool> {
    field.clear();
    if input.read_until(0, field)? == 0 {
        return Ok(false);
    }
    ensure!(field.pop() == Some(0), "truncated git log output");
    Ok(true)
}

/// Parse `git log -z --name-only` records whose format ends each header field with a NUL.
fn read_commits(
    mut input: impl BufRead,
    mut visit: impl FnMut(Commit, Vec<Vec<u8>>) -> Result<ControlFlow<()>>,
) -> Result<ControlFlow<()>> {
    let mut field = Vec::new();
    while read_field(&mut input, &mut field)? {
        let hash = str::from_utf8(&field)?.to_owned();
        let mut header = |name| {
            ensure!(
                read_field(&mut input, &mut field)?,
                "git log output ends before the {name} of {hash}"
            );
            Ok(String::from_utf8_lossy(&field).into_owned())
        };
        let parents = header("parents")?
            .split_whitespace()
            .map(str::to_owned)
            .collect();
        let committed_at = match header("commit time")?.as_str() {
            "" => 0, // Git prints nothing for a malformed date.
            time => time.parse()?,
        };
        let message = header("message")?;

        // A newline introduces the paths. A bare NUL separates a commit that has none.
        let mut paths = Vec::new();
        match input.fill_buf()?.first() {
            None => {}
            Some(0) => input.consume(1),
            Some(b'\n') => {
                input.consume(1);
                while read_field(&mut input, &mut field)? && !field.is_empty() {
                    paths.push(field.clone());
                }
            }
            Some(_) => bail!("unexpected git log output after the message of {hash}"),
        }
        let commit = Commit {
            hash,
            parents,
            committed_at,
            message,
        };
        if visit(commit, paths)?.is_break() {
            return Ok(ControlFlow::Break(()));
        }
    }
    Ok(ControlFlow::Continue(()))
}
