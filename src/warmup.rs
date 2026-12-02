//! An explicit warm-up or a cold lookup filling the semantic cache holds an
//! exclusive lock on warmup.lock. The OS releases it when its last holder exits.

use std::{
    env,
    fs::{File, TryLockError},
    io,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

use anyhow::{Context, Result};

use crate::{git::Repository, store};

/// The hidden `init` flag of a background warm-up's own process.
pub const BACKGROUND_CHILD_FLAG: &str = "background-child";

/// This process's hold on a repository's warm-up.
pub(crate) struct Warmup(File);

fn lock_path(repo: &Repository, data: &Path) -> Result<PathBuf> {
    Ok(store::repo_data_dir(repo, data)?.join("warmup.lock"))
}

/// A shared probe fails only while a warm-up holds the lock, never because of another probe.
fn held(file: &File, path: &Path) -> Result<bool> {
    match file.try_lock_shared() {
        Ok(()) => Ok(false),
        Err(TryLockError::WouldBlock) => Ok(true),
        Err(TryLockError::Error(error)) => {
            Err(error).with_context(|| format!("probing {}", path.display()))
        }
    }
}

/// Whether a warm-up of this repository is running now.
pub(crate) fn running(repo: &Repository, data: &Path) -> Result<bool> {
    let path = lock_path(repo, data)?;
    match File::open(&path) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(false),
        file => held(
            &file.with_context(|| format!("opening {}", path.display()))?,
            &path,
        ),
    }
}

/// Take this repository's warm-up without waiting for another cache fill.
pub(crate) fn start(repo: &Repository, data: &Path) -> Result<Option<Warmup>> {
    let path = lock_path(repo, data)?;
    let file = File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&path)
        .with_context(|| format!("opening {}", path.display()))?;
    loop {
        match file.try_lock() {
            Ok(()) => return Ok(Some(Warmup(file))),
            Err(TryLockError::WouldBlock) => {
                if held(&file, &path)? {
                    return Ok(None);
                }
                // A shared probe can briefly block acquisition. Retry once we release ours.
                file.unlock()
                    .with_context(|| format!("unlocking {}", path.display()))?;
            }
            Err(TryLockError::Error(error)) => {
                return Err(error).with_context(|| format!("locking {}", path.display()));
            }
        }
    }
}

impl Warmup {
    /// Continue at `head` in a new `scry init` process that holds this lock as its standard
    /// input, so no lookup can miss the warm-up while it starts. Returns the process's log.
    pub(crate) fn detach(self, repo: &Repository, data: &Path, head: &str) -> Result<PathBuf> {
        let log_path = store::repo_data_dir(repo, data)?.join("warmup.log");
        let log =
            File::create(&log_path).with_context(|| format!("creating {}", log_path.display()))?;
        let mut command = Command::new(env::current_exe().context("finding the scry executable")?);
        // A repository found from the environment is found again from the same one.
        if repo.opened_by_path() {
            command.arg("--repo").arg(repo.root());
        }
        command
            .arg("init")
            .arg(format!("--{BACKGROUND_CHILD_FLAG}={head}"))
            .stdin(Stdio::from(self.0))
            .stdout(log.try_clone()?)
            .stderr(log);
        // Keep the terminal's Ctrl-C away from it.
        #[cfg(unix)]
        std::os::unix::process::CommandExt::process_group(&mut command, 0);
        // It outlives this process, which never waits for it.
        #[allow(clippy::zombie_processes)]
        command.spawn().context("starting the background warm-up")?;
        Ok(log_path)
    }
}
