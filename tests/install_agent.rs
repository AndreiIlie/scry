use std::{fs, process::Command};

use tempfile::tempdir;

const SKILL: &str = include_str!("../skills/scry/SKILL.md");

#[test]
fn install_agent_writes_the_skill_for_every_agent_outside_a_repository() {
    let temp = tempdir().unwrap();
    let home = temp.path().join("home");
    let cwd = temp.path().join("not-a-repo");
    fs::create_dir_all(&cwd).unwrap();
    let paths = [
        ".agents/skills/scry/SKILL.md",
        ".claude/skills/scry/SKILL.md",
    ]
    .map(|p| home.join(p));
    let install = || {
        let output = Command::new(env!("CARGO_BIN_EXE_scry"))
            .arg("install-agent")
            .current_dir(&cwd)
            .env("HOME", &home)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let printed = paths
            .iter()
            .map(|p| format!("{}\n", p.display()))
            .collect::<String>();
        assert_eq!(String::from_utf8(output.stdout).unwrap(), printed);
        for path in &paths {
            assert_eq!(fs::read_to_string(path).unwrap(), SKILL);
        }
    };
    install();
    fs::write(&paths[1], "stale").unwrap();
    install();
}
