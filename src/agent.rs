use std::{env, fs, io::Write, path::Path};

use anyhow::{Context, Result};

const SKILL: &str = include_str!("../skills/scry/SKILL.md");

/// Write the scry skill where Codex and agy (`~/.agents/skills`) and Claude Code (`~/.claude/skills`) read it.
pub fn run_install_agent(mut out: impl Write) -> Result<()> {
    let home = env::var_os("HOME").context("HOME is unset")?;
    for dir in [".agents/skills/scry", ".claude/skills/scry"] {
        let dir = Path::new(&home).join(dir);
        let path = dir.join("SKILL.md");
        fs::create_dir_all(&dir)
            .and_then(|()| fs::write(&path, SKILL))
            .with_context(|| format!("writing {}", path.display()))?;
        writeln!(out, "{}", path.display())?;
    }
    Ok(())
}
