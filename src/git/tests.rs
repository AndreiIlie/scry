use std::{cell::Cell, io::BufReader};

use super::*;

fn parse(raw: &[u8]) -> Result<Vec<(Commit, Vec<Vec<u8>>)>> {
    let mut commits = Vec::new();
    let flow = read_commits(raw, |commit, paths| {
        commits.push((commit, paths));
        Ok(ControlFlow::Continue(()))
    })?;
    assert!(flow.is_continue());
    Ok(commits)
}

#[test]
fn history_records_keep_commits_without_paths_apart_from_unusual_paths() -> Result<()> {
    let raw = b"c\0b a\x003\0merge\n\0\0b\0a\x002\0\0\n\nodd\n\0two\0\0a\0\0\0root\0";
    let commits = parse(raw)?;
    assert_eq!(commits.len(), 3);
    let (merge, paths) = &commits[0];
    assert_eq!(merge.parents, ["b", "a"]);
    assert_eq!((merge.committed_at, merge.message.as_str()), (3, "merge\n"));
    assert!(paths.is_empty());
    let (empty_message, paths) = &commits[1];
    assert_eq!(empty_message.message, "");
    assert_eq!(paths, &[b"\nodd\n".to_vec(), b"two".to_vec()]);
    let (root, paths) = &commits[2];
    assert_eq!(root.committed_at, 0);
    assert!(root.parents.is_empty() && paths.is_empty());

    for cut in [
        &b"c\0b"[..],
        b"c\0b\0",
        b"c\0b\x003\0mess",
        b"c\0\x003\0m\0\npath",
    ] {
        assert!(parse(cut).is_err());
    }
    Ok(())
}

struct Generated<'a> {
    remaining: usize,
    record: &'a [u8],
    offset: usize,
    produced: &'a Cell<usize>,
}

impl Read for Generated<'_> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        if self.remaining == 0 {
            return Ok(0);
        }
        let n = (&self.record[self.offset..]).read(buffer)?;
        self.offset += n;
        if self.offset == self.record.len() {
            self.offset = 0;
            self.remaining -= 1;
        }
        self.produced.set(self.produced.get() + n);
        Ok(n)
    }
}

#[test]
fn a_long_history_is_visited_without_reading_ahead() -> Result<()> {
    const COMMITS: usize = 100_000;
    const BUFFER: usize = 1024;
    let record = b"hash\0parent\x001\0message\n\0\nsrc/one\0src/two\0\0";
    let produced = Cell::new(0);
    let input = Generated {
        remaining: COMMITS,
        record,
        offset: 0,
        produced: &produced,
    };
    let mut visited = 0;
    let _ = read_commits(BufReader::with_capacity(BUFFER, input), |_, paths| {
        visited += 1;
        assert_eq!(paths.len(), 2);
        assert!(produced.get() <= visited * record.len() + BUFFER);
        Ok(ControlFlow::Continue(()))
    })?;
    assert_eq!(visited, COMMITS);
    Ok(())
}

#[test]
fn blob_ids_match_git_in_both_object_formats() {
    for format in ["sha1", "sha256"] {
        let dir = tempfile::tempdir().unwrap();
        let git = |args: &[&str]| {
            let output = Command::new("git")
                .current_dir(dir.path())
                .args(args)
                .output()
                .unwrap();
            assert!(output.status.success());
            String::from_utf8(output.stdout).unwrap().trim().to_owned()
        };
        git(&["init", "-q", &format!("--object-format={format}")]);
        for bytes in [&b""[..], b"text\r\n", b"\0\xff"] {
            fs::write(dir.path().join("file"), bytes).unwrap();
            let id = git(&["hash-object", "--no-filters", "file"]);
            assert_eq!(blob_oid(bytes, &id), id);
        }
    }
}
