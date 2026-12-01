# Scry

Repo-trained issue localizer CLI.

## Locate files

Run `scry locate "empty search in src/parser.rs"` in the target checkout, or select a checkout with `scry --repo /path/to/repo locate "empty search"`. It prints up to ten results in descending score order, with ties ordered by path. Each line gives the score and repository-relative path separated by a tab. Paths containing control characters or beginning with a double quote are quoted and escaped.

Scry keeps the committed index under `~/.local/share/scry` and refreshes it when HEAD changes. Each lookup reads current tracked edits and deletions and includes non-ignored untracked files. Linked worktrees share the committed cache and use their own working files.

Content search uses SQLite FTS5 BM25 on UTF-8 files without NUL bytes. Path matches favor full paths, then basenames, then shared terms. Git history contributes each file's latest reachable touch and the number of commits it shares with the leading text and path match. Each signal adds `1 / (60 + rank)` to the score. Equal signal values receive the same rank.

## Import issue and pull-request history

Run `scry --repo /path/to/repo import history.jsonl`, or run `scry import history.jsonl` from the target checkout. Convert your local board or pull-request export to one JSON object per line. Each line records the wording available at its RFC 3339 `text_at` timestamp.

```jsonl
{"kind":"issue","id":"#42","text_at":"2025-03-10T09:00:00Z","title":"Empty search returns an error","body":"Submitting a blank query shows a server error."}
{"kind":"issue","id":"#42","text_at":"2025-03-12T14:30:00Z","title":"Empty search returns an error","fix_commit":"436524961a84c2ed90e0bf83a3a1214e19a00d7b"}
{"kind":"pr","id":"APP-17","text_at":"2025-03-14T11:00:00+02:00","title":"Keep the selected tab after refresh"}
```

`kind` is `issue` or `pr`. Supply `id` as a string with its exact reference spelling. Both `body` and `fix_commit` are optional. Importing the same kind, ID, and instant replaces that snapshot. Other revisions stay in history. If any line fails, the entire file rolls back.

For each record, one distinct full fixing hash reachable from HEAD across all its snapshots selects the fix. Conflicting reachable hashes make the link ambiguous. With no reachable explicit hash, a closing verb such as `Fixes #42`, `Closed APP-17`, or `Resolves owner/repo#42` must identify a single record and a single reachable commit. An ordinary mention supplies no link.

The benchmark uses the latest snapshot strictly before the fix's committer time, even when a later revision supplies the fixing hash. If both text fields in that snapshot are blank, the record counts as missing pre-fix text.
