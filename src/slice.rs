use std::{io::Write, path::Path};

use crate::{
    chunk::{parse_tree, symbol},
    git::Repository,
    index,
};
use anyhow::{Context, Result, bail, ensure};

pub enum Slice<'a> {
    Lines(&'a str),
    Symbol(&'a str),
    Skeleton,
}

pub fn run_slice(
    repo: &Repository,
    path: &Path,
    selection: Slice<'_>,
    mut out: impl Write,
) -> Result<()> {
    let bytes = repo.read_worktree_file(path)?;
    let text = index::text(&bytes).context("slice requires UTF-8 text without NUL bytes")?;
    if let Slice::Lines(range) = selection {
        let (start, end) = range
            .split_once('-')
            .context("expected --lines START-END")?;
        let start = start.parse::<usize>().context("invalid start line")?;
        let end = end.parse::<usize>().context("invalid end line")?;
        ensure!(start > 0 && end >= start, "expected 1 <= START <= END");
        let mut offset = 0;
        let mut begin = None;
        for (i, line) in text.split_inclusive('\n').enumerate() {
            if i + 1 == start {
                begin = Some(offset);
            }
            offset += line.len();
            if i + 1 == end {
                break;
            }
        }
        let begin = begin.with_context(|| format!("line range {range} outside file"))?;
        out.write_all(&bytes[begin..offset])?;
        return Ok(());
    }

    let tree = parse_tree(&path.to_string_lossy(), text)
        .context("no syntax tree available for this file")?;
    let attached = symbol::attached_attributes(&tree);
    let (mut exact, mut shown) = (Vec::new(), Vec::new());
    symbol::visit(&tree, text, |node, scope| {
        if !symbol::declares(node) {
            return Ok(());
        }
        match selection {
            Slice::Skeleton => {
                let def = symbol::definition(node, text, &attached);
                writeln!(
                    out,
                    "{}-{}\t{}\t{}",
                    def.first_line,
                    def.last_line,
                    symbol::one_line(scope),
                    symbol::one_line(&symbol::signature(node, text))
                )?;
            }
            Slice::Symbol(target) if scope == target => {
                exact.push(symbol::definition(node, text, &attached))
            }
            // The scope as the skeleton shows it, for names with line breaks or tabs.
            Slice::Symbol(target) if symbol::one_line(scope) == target => {
                shown.push(symbol::definition(node, text, &attached))
            }
            _ => (),
        }
        Ok(())
    })?;
    let matches = if exact.is_empty() { shown } else { exact };
    if let Slice::Symbol(scope) = selection {
        match &matches[..] {
            [found] => out.write_all(&bytes[found.bytes.clone()])?,
            [] => bail!("symbol {scope:?} not found"),
            candidates => {
                let ranges: Vec<_> = candidates
                    .iter()
                    .map(|d| format!("{}-{}", d.first_line, d.last_line))
                    .collect();
                bail!(
                    "ambiguous symbol {scope:?}, candidate line ranges: {}",
                    ranges.join(", ")
                );
            }
        }
    }
    Ok(())
}
