---
name: scry
description: Get a second opinion on which files and definitions an issue, bug report or task may touch. Use the scry CLI after exploring the Git repository independently.
---

# Scry

First explore the checkout with your usual tools and form your own view of where the task fits.
Then use `scry` for a second opinion. The results are optional leads. You can ignore any or all of them.

## 1. Locate

Use the original task wording so your initial guesses don't steer the ranking.
Run this in the checkout or add `--repo PATH`.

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

No setup is needed.
The first lookup in a repository, or one after a large change, answers at once from text and Git history and prepares the full ranking in the background.
It then prints `scry: warming up; ...` to stderr, with the reason if the last attempt failed.
Use those results as they are. Don't wait or run `scry init`; a later lookup gets the full ranking once the preparation finishes.
Lookups include uncommitted edits and untracked files that Git does not ignore.

## 2. Slice

If a result looks useful, you can read its span or survey the file.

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
- `slice` reads the file as it is now, while `locate` lines describe the contents it scored: after an edit, run `locate` again before slicing by line.

## If scry can't help

If `scry` is unavailable, a command fails or the results are unhelpful, continue the task with your usual tools.
