//! A preparation, or a lookup encoding a small change, holds an exclusive lock on
//! warmup.lock. The OS releases it when its last holder exits.

use std::{
    env,
    fs::{File, TryLockError},
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

use anyhow::{Context, Result};

use crate::{git::Repository, store};

/// The hidden `init` flag of a background preparation's own process.
pub const BACKGROUND_CHILD_FLAG: &str = "background-child";
/// The hidden `init` flag that keeps a ranking already trained with the loaded model.
pub const KEEP_RANKER_FLAG: &str = "keep-ranker";

/// This process's hold on a repository's warm-up.
pub(crate) struct Warmup(File);

/// Take this repository's warm-up, or None while another process holds it.
pub(crate) fn start(repo: &Repository, data: &Path) -> Result<Option<Warmup>> {
    let path = store::repo_data_dir(repo, data)?.join("warmup.lock");
    let file = File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&path)
        .with_context(|| format!("opening {}", path.display()))?;
    match file.try_lock() {
        Ok(()) => Ok(Some(Warmup(file))),
        Err(TryLockError::WouldBlock) => Ok(None),
        Err(TryLockError::Error(error)) => {
            Err(error).with_context(|| format!("locking {}", path.display()))
        }
    }
}

/// A preparation that a lookup needs, holding the repository's warm-up.
pub struct BackgroundJob<'a> {
    pub(crate) warmup: Warmup,
    pub(crate) repo: &'a Repository,
    pub(crate) data: &'a Path,
    pub(crate) head: &'a str,
}

impl BackgroundJob<'_> {
    /// The commit whose history and index the lookup prepared.
    pub fn head(&self) -> &str {
        self.head
    }

    /// Continue in a process of its own, which trains only if this model has no training yet.
    pub fn detach(self) -> Result<()> {
        self.warmup
            .detach(self.repo, self.data, self.head, true)
            .map(drop)
    }
}

impl Warmup {
    /// Continue at `head` in a new `scry init` process that holds this lock as its standard
    /// input, so no lookup can miss the warm-up while it starts. Returns the process's log.
    pub(crate) fn detach(
        self,
        repo: &Repository,
        data: &Path,
        head: &str,
        keep_ranker: bool,
    ) -> Result<PathBuf> {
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
            .arg(format!("--{BACKGROUND_CHILD_FLAG}={head}"));
        if keep_ranker {
            command.arg(format!("--{KEEP_RANKER_FLAG}"));
        }
        command
            .stdin(Stdio::from(self.0))
            .stdout(log.try_clone()?)
            .stderr(log);
        // Keep the terminal's Ctrl-C away from it.
        #[cfg(unix)]
        std::os::unix::process::CommandExt::process_group(&mut command, 0);
        lower_priority(&mut command);
        // It outlives this process, which never waits for it.
        #[allow(clippy::zombie_processes)]
        command.spawn().context("starting the background warm-up")?;
        Ok(log_path)
    }
}

/// Run `command` and its children at the lowest CPU priority.
fn lower_priority(command: &mut Command) {
    // SAFETY: the closure makes one system call between fork and exec.
    #[cfg(unix)]
    unsafe {
        std::os::unix::process::CommandExt::pre_exec(command, || {
            libc::nice(19);
            Ok(())
        });
    }
    #[cfg(not(unix))]
    let _ = command;
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn background_commands_run_at_the_lowest_priority() {
        let mut command = Command::new("nice");
        lower_priority(&mut command);
        let output = command.output().unwrap();
        assert_eq!(String::from_utf8(output.stdout).unwrap().trim(), "19");
    }
}
