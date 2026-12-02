---
name: scry
description: Find the files and definitions an issue, bug report or task touches with the scry CLI, then read only those spans. Use before opening whole files in a Git repository.
---

# Scry

`scry` ranks the files of a Git checkout for a task and reads exact spans from them.
Locate first, then slice what it found instead of reading whole files.

## 1. Locate

Run it in the checkout, or add `--repo PATH`, with the task's own wording:

```sh
scry locate --json "<the issue or task text>"
```

It prints a JSON array of up to ten results, best first:

```json
[{"path":"src/cache.rs","score":0.0645,"span":{"location":"src/cache.rs:24-31","start_line":24,"end_line":31,"scope":"Cache::refresh","signature":"pub fn refresh(&mut self) -> Result<()>"}}]
```

- `path` is relative to the repository root.
- `span` is the chunk that best matched the query; its lines are one-based and inclusive.
- `scope` and `signature` name the enclosing declaration, and are `null` for plain text or code outside any declaration.
- `span` is `null` when no chunk matched, for example in a binary file.
- `path_bytes` appears only when the path is not valid UTF-8.
- Ranks are leads, not proof: check the top results before concluding.

The first lookup in a repository builds its index and may download the model, so it can be slow.
Lookups include uncommitted edits and untracked files that Git does not ignore.

## 2. Slice

Read the span `locate` reported, or survey a file first:

```sh
scry slice src/cache.rs --symbol Cache::refresh   # the complete definition
scry slice src/cache.rs --lines 24-31             # one-based, inclusive lines
scry slice src/cache.rs --skeleton                # declarations in source order
```

- `PATH` is relative to the repository root, not the current directory.
- Pass exactly one of `--symbol`, `--lines` or `--skeleton`.
- `--symbol` matches the qualified scope exactly, joined with `::` in every language.
- When several definitions share a scope, the error lists their line ranges: slice one with `--lines`.
- `--skeleton` prints one declaration per line: its range, scope and signature, separated by tabs.
- `--symbol` and `--skeleton` need a language scry parses; `--lines` works on any UTF-8 text file.
- `slice` reads the file as it is now, while `locate` lines describe the contents it scored: after an edit, take ranges from `--skeleton` again.

## When scry is unavailable

If `scry` is missing, or reports that ONNX Runtime or the model cannot load, tell the user its message and read the files directly.
`slice` needs neither the runtime nor the model.
