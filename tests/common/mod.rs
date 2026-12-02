use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

use anyhow::{Context, Result, ensure};
use rusqlite::Connection;
use scry::{
    git::Repository,
    semantic::{DisabledEncoder, SemanticEncoder},
};
use tempfile::{TempDir, tempdir};

pub struct Fixture {
    _dir: TempDir,
    pub repo: PathBuf,
    pub home: PathBuf,
}

impl Fixture {
    pub fn new() -> Result<Self> {
        let dir = tempdir()?;
        let repo = dir.path().join("repo");
        let home = dir.path().join("home");
        fs::create_dir(&repo)?;
        fs::create_dir(&home)?;
        let fixture = Self {
            _dir: dir,
            repo,
            home,
        };
        fixture.git(&["init", "-b", "main"], 1)?;
        Ok(fixture)
    }

    pub fn git(&self, args: &[&str], day: u8) -> Result<String> {
        let date = format!("2001-01-{day:02}T00:00:00+00:00");
        let output = Command::new("git")
            .current_dir(&self.repo)
            .env("HOME", &self.home)
            .env("GIT_AUTHOR_DATE", &date)
            .env("GIT_COMMITTER_DATE", &date)
            .args([
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@example.invalid",
                "-c",
                "commit.gpgSign=false",
            ])
            .args(args)
            .output()?;
        ensure!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        Ok(String::from_utf8(output.stdout)?.trim_end().to_owned())
    }

    pub fn write(&self, path: &str, bytes: &[u8]) -> Result<()> {
        let path = self.repo.join(path);
        fs::create_dir_all(path.parent().unwrap())?;
        Ok(fs::write(path, bytes)?)
    }

    pub fn commit(&self, day: u8, message: &str) -> Result<()> {
        self.git(&["add", "."], day)?;
        self.git(&["commit", "-m", message], day)?;
        Ok(())
    }

    pub fn scry(&self, repo: &Path, args: &[&str]) -> Result<String> {
        let output = Command::new(env!("CARGO_BIN_EXE_scry"))
            .env("HOME", &self.home)
            .env("ORT_DYLIB_PATH", self.home.join("missing-runtime.so"))
            .arg("--repo")
            .arg(repo)
            .args(args)
            .output()?;
        ensure!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        Ok(String::from_utf8(output.stdout)?)
    }

    pub fn data_root(&self) -> PathBuf {
        self.home.join(".local/share/scry")
    }

    pub fn locate_with_encoder(
        &self,
        repo: &Path,
        query: &str,
        encoder: &dyn SemanticEncoder,
    ) -> Result<Vec<(String, f64)>> {
        let mut out = Vec::new();
        scry::run_locate(
            &Repository::open(repo)?,
            &self.data_root(),
            query,
            encoder,
            &mut out,
        )?;
        String::from_utf8(out)?
            .lines()
            .map(|line| {
                let (score, path) = line.split_once('\t').context("missing score")?;
                Ok((path.to_owned(), score.parse()?))
            })
            .collect()
    }

    pub fn benchmark_output(&self, repo: &Path, encoder: &dyn SemanticEncoder) -> Result<String> {
        self.benchmark_output_with_adapter(repo, encoder, None)
    }

    #[allow(dead_code)]
    pub fn benchmark_output_with_adapter(
        &self,
        repo: &Path,
        encoder: &dyn SemanticEncoder,
        adapter: Option<&Path>,
    ) -> Result<String> {
        let mut out = Vec::new();
        scry::run_benchmark(
            &Repository::open(repo)?,
            &self.data_root(),
            encoder,
            adapter,
            &mut out,
        )?;
        Ok(String::from_utf8(out)?)
    }

    pub fn locate(&self, repo: &Path, query: &str) -> Result<Vec<(String, f64)>> {
        self.locate_with_encoder(repo, query, &DisabledEncoder)
    }

    pub fn db(&self) -> Result<Connection> {
        let data = self.home.join(".local/share/scry");
        let key = fs::read_dir(data)?
            .next()
            .context("missing repository database")??;
        Ok(Connection::open(key.path().join("scry.sqlite3"))?)
    }
}
