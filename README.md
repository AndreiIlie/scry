# Scry

Scry finds the files an issue touches in a Git repository and reads back only the code that matters. It ranks files with text search, paths, Git history, past fixes and a code embedding model, then reorders them with a ranker trained on the repository's own history. It runs locally as one binary.

## Results

Across 186 held-out queries, Scry placed a relevant file in the top five more often than colgrep on each of the six repositories. Each score pair below shows **colgrep 1.8.5 / Scry at `3738b12`**.

| Repository | Pinned commit | Test queries | Hit@5 (%) | Recall@5 (%) | Recall@10 (%) | MRR@10 |
|---|---|---|---:|---:|---:|---:|
| snag | `b5407b2` | 10 commits | 90.0 / 100.0 | 59.2 / 87.5 | 69.2 / 90.0 | 0.750 / 0.883 |
| mork | `4c134ef` | 40 commits | 57.5 / 85.0 | 25.2 / 45.8 | 37.6 / 56.8 | 0.378 / 0.664 |
| ripgrep | `3e85c6c` | 34 issues, 5 PRs | 59.0 / 66.7 | 48.8 / 55.7 | 56.2 / 69.7 | 0.386 / 0.454 |
| caddy | `679806f` | 40 issues | 65.0 / 80.0 | 39.4 / 56.7 | 47.9 / 68.1 | 0.327 / 0.599 |
| zod | `d40c329` | 22 issues | 54.5 / 90.9 | 18.5 / 52.8 | 29.0 / 65.6 | 0.492 / 0.774 |
| flask | `49943b5` | 32 issues, 3 PRs | 88.6 / 100.0 | 63.6 / 84.8 | 74.8 / 92.9 | 0.585 / 0.826 |

How these were measured, and what each signal adds: [Benchmark method](#benchmark-method).

## Quick start

```sh
curl -fsSL https://raw.githubusercontent.com/AndreiIlie/scry/main/install.sh | sh
scry install-agent        # skill for Claude Code, Codex and agy
cd your-repo
scry locate "empty search returns an error"
scry slice src/cache.rs --symbol Cache::refresh
```

- `install.sh` installs a prebuilt binary for Linux x86_64 and aarch64 or macOS arm64, with ONNX Runtime embedded. It installs to `~/.local/bin` (`SCRY_INSTALL_DIR` overrides) and warns when that folder is not on `PATH`.
- Elsewhere, or from source: `cargo install --git https://github.com/AndreiIlie/scry`. This build needs the ONNX Runtime 1.23.x CPU library: Scry looks in the usual Linux library and Python environment locations, or set `ORT_DYLIB_PATH` to its full path.
- There is nothing to set up per repository. The first `locate` answers at once from text and Git history and prepares the full ranking in the background. `scry init` prepares ahead.
- The first preparation downloads the `lightonai/LateOn-Code-edge` model into the Hugging Face cache.

## Commands

Every command but `install-agent` runs in the current checkout, or in another one with `--repo PATH`.

### `scry init`

Prepares a repository ahead of time, so even the first lookup gets the full ranking. It is optional: [`scry locate`](#scry-locate-query) prepares a repository by itself.

- Reads Git history, indexes HEAD, encodes its committed files and the working tree's edits, and trains the ranker on up to 200 past fixes, as `scry train` does.
- It loads ONNX Runtime and the model first, so a broken setup fails before any work.
- Progress goes to stderr, with counts at each tenth; the training report goes to stdout:

  ```text
  scry: reading Git history
  scry: indexing N files
  scry: encoding k/N files
  scry: training k/200 cases
  scry: ready
  ```

- `--background` reads history and indexes HEAD in the foreground, prints `scry: warming up in the background; log: <path>` and finishes in a background process at the lowest CPU priority. The log is `warmup.log` in the repository's data folder.
- If the repository is already being prepared, `init` prints `scry: a warm-up is already running for this repository` and exits.

### `scry locate QUERY`

- Prints up to ten results, best first, ties ordered by path: the score, a tab, and the repository-relative path. Paths containing control characters or beginning with a double quote are quoted and escaped.
- `--json` prints one array of objects with `path`, `score` and `span`:

  ```json
  [{"path":"src/cache.rs","score":0.0645,"span":{"location":"src/cache.rs:24-31","start_line":24,"end_line":31,"scope":"Cache::refresh","signature":"pub fn refresh(&mut self) -> Result<()>"}}]
  ```

  - `span` is the chunk that gave the file its semantic score: `location` (`path:start-end`), one-based inclusive `start_line` and `end_line`, and the enclosing declaration's qualified `scope` and `signature`.
  - `scope` and `signature` are `null` for plain-text chunks and code outside any declaration. `span` is `null` when no chunk scored, such as for a binary file.
  - When a lookup ranks without the semantic signal, `span` is the first chunk whose lines hold the most distinct query words, matched as whole words regardless of case. It is `null` when no line holds one.
  - A path that is not valid UTF-8 is decoded lossily in `path`, with its raw bytes as a byte array in `path_bytes`.
- Lookups include tracked edits and deletions and untracked files that Git doesn't ignore. The committed index refreshes when HEAD changes.

A lookup never waits for a long preparation:

| Repository | Answer |
|---|---|
| Not prepared yet | The five text and Git signals at once. A background process encodes the files and trains the ranker. |
| Prepared, with at most 160 KiB of chunk text to encode | The full ranking, after encoding what changed. That takes about two seconds at most on a desktop CPU. |
| Prepared, with more to encode | The five signals at once. A background process catches up without training again, and the next lookup after it finishes gets the full ranking. |

- What is left to encode includes uncommitted edits. Their vectors are stored too, so an edit is encoded once, and not again when the same bytes are committed.
- One process at a time prepares a repository, at the lowest CPU priority. It stores encoded files as it goes, and if it is interrupted, a later lookup continues from there. Its log is `warmup.log` in the repository's data folder.
- A repository with too few past fixes to train counts as prepared once training has been tried. So does one whose old file contents Git lacks, such as a `--filter=blob:none` clone. Run `scry init` after fetching them to train the ranker.
- A five-signal answer prints `scry: warming up; ranked by text and Git history until it finishes` to stderr, followed by the reason when the last attempt failed or the model did not load. Stdout keeps its format.
- A missing runtime or model never fails a lookup. Each lookup tries the preparation again, so fixing the cause is enough.

### `scry slice PATH`

Prints part of one file as it is on disk. `PATH` is relative to the repository root. Pass exactly one selection. Slicing loads no model.

- `--lines START-END` copies one-based, inclusive lines with their original line endings. START must be within the file and END must be at least START. An END past the file stops at EOF. It works on any UTF-8 file without NUL bytes.
- `--symbol SCOPE` copies the complete definition whose qualified scope matches exactly. Nested names are joined with `::` in every language, as in `Cache::refresh`. When several definitions share the scope, the command fails and lists their line ranges.
- `--skeleton` lists every recognized declaration, nested ones included, in source order. Each line gives the line range, qualified scope, and signature separated by tabs.
- `--symbol` and `--skeleton` need a file that Scry parses with tree-sitter.
- Line numbers from `locate --json` describe the contents scored for that lookup, so they can shift once the file changes.

### `scry install-agent`

- Writes the bundled skill to `~/.agents/skills/scry/SKILL.md` (Codex, agy) and `~/.claude/skills/scry/SKILL.md` (Claude Code), replacing older copies, and prints both paths. It works from any folder.
- After exploring the repository independently, the agent runs `scry locate --json` for a second opinion. It can follow any useful leads and continue normally if Scry is unavailable.
- Invoke it with `/scry` in Claude Code and agy, or `$scry` in Codex. Each agent also loads it on its own when a task matches its description.

### `scry train`

- Builds the benchmark's historical queries from commits reachable from HEAD, newest first. Each query is ranked at its fix's first parent, with only the history before it. Working-tree edits are ignored.
- Uses the newest 200 usable queries; `--max-cases N` sets another limit. A usable query has at least one eligible parent path and at least one other file.
- With at least 10 usable queries, it writes `ranker.json` and reports `Status: trained`, the query counts, the model path, and skipped cases by reason.
- With fewer, it removes any saved model and reports `Status: baseline fallback (need at least 10 training cases)`.
- `locate` uses a saved model only if it was trained with the same semantic model, and equal weights otherwise. A saved model that cannot be parsed is an error.

### `scry import FILE`

Imports issue and pull-request snapshots as JSON Lines. Each line records the wording available at its RFC 3339 `text_at` timestamp.

```jsonl
{"kind":"issue","id":"#42","text_at":"2025-03-10T09:00:00Z","title":"Empty search returns an error","body":"Submitting a blank query shows a server error."}
{"kind":"issue","id":"#42","text_at":"2025-03-12T14:30:00Z","title":"Empty search returns an error","fix_commit":"436524961a84c2ed90e0bf83a3a1214e19a00d7b"}
{"kind":"pr","id":"APP-17","text_at":"2025-03-14T11:00:00+02:00","title":"Keep the selected tab after refresh"}
```

- `kind` is `issue` or `pr`, and `id` is a string with its exact reference spelling. `body` and `fix_commit` are optional.
- Importing the same kind, ID, and instant replaces that snapshot; other revisions stay. If any line fails, the whole file rolls back.
- A record's fix is the one distinct full hash reachable from HEAD across its snapshots. Conflicting reachable hashes make the link ambiguous.
- Without a reachable hash, a closing verb such as `Fixes #42`, `Closed APP-17`, or `Resolves owner/repo#42` must identify a single record and a single reachable commit. An ordinary mention links nothing.
- The benchmark uses the latest snapshot strictly before the fix's committer time, even when a later revision supplies the hash. If its title and body are both blank, the record counts as missing pre-fix text.

### `scry benchmark`

Replays past fixes as queries and scores the ranking against the files each fix changed.

- It visits commits reachable from HEAD in committer-time order. Each query ranks the tracked files of the fix's first-parent tree (`fix~1`) with that tree's BM25 corpus and Git ancestry, and searches past commits reachable from that parent.
- Only snapshots recorded strictly before the evaluated fix can establish a link or supply wording, and the wording must also predate its linked commit.
- Each linked issue or pull request with usable pre-fix wording supplies one query. Otherwise the commit message does, if the commit has one parent, changes at most 30 files (a rename counts once), and contains descriptive prose.
- Descriptive prose is an alphanumeric word left after stripping the Git trailer block and issue references (`#42`, `owner/repo#42`, `KEY-42`) with their closing verbs, other than `bug`, `bugs`, `change`, `changes`, `chore`, `cleanup`, `fix`, `fixed`, `fixes`, `fmt`, `format`, `formatting`, `reformat`, `update`, `updated`, `updates`, and `wip`, in any capitalization.
- Relevant files are the fix's changed paths from its first parent, using old paths for renames and deletions. Additions are counted separately. A query with no eligible parent path is skipped.
- It uses its own in-memory index, reuses frozen vectors only for `fix~1` paths and blobs, and never reads or writes `ranker.json`. It ignores the repository's `adapter.json` and evaluates an adapter only from `--adapter PATH`.

It reports:

- **Recall@5 and Recall@10**: the average fraction of eligible paths found in the first five and ten results.
- **MRR**: the average reciprocal rank of the first relevant path in the full ranking; a query with no hit contributes zero.
- **Trained Recall@5, Trained Recall@10, and Trained MRR**: each query ranked by a model fitted only on earlier queries, whose fixes are reachable from its first parent, were committed before it, and, for imported records, were linked by snapshots strictly before its committer time. Below 10 such queries, the equal-weight ranking stands in. `Trained cases` counts the queries a fitted model ranked; the averages cover all scored queries.
- **Adapter holdout**, with `--adapter PATH`: `Adapter baseline` and `Adapter` Recall@5, Recall@10, and MRR on the scored cases after the adapter's export cutoff (first parent reaches `cutoff_commit`, committer time strictly later than `cutoff_committed_at`), counted in `Adapter cases`. A mismatched `model_key` falls back to identity.
- **Counts**: scored queries by source and skipped cases by reason. An imported record with missing pre-fix text can count as a skip while its fix supplies a Git-message case. With zero scored queries, the metrics are unavailable.

## How it ranks

Each lookup scores every file by six signals:

- **Content**: SQLite FTS5 BM25 over UTF-8 files without NUL bytes.
- **Path**: matches on the full path, then the basename, then shared terms.
- **Recency**: each file's latest reachable touch.
- **Co-change**: commits a file shares with the leading text and path matches.
- **Past fixes**: BM25 over one document per reachable commit, its message plus the latest pre-fix wording of each linked issue or pull request. Each matching commit credits every current file it touched.
- **Semantic**: tree-sitter chunks with file and scope headers (plain-text chunks otherwise), encoded with frozen `lightonai/LateOn-Code-edge` via `next-plaid-onnx` and scored by exact MaxSim. The best chunk ranks its file.

In a five-signal answer or when no usable trained model is available, the signals are fused by reciprocal rank with equal weights. A file the query names gets six more rank-one votes for its full path or basename with extension, or one for its bare stem (the basename without its last extension, so `Cache::refresh` names `src/cache.rs`), split evenly among the files sharing that name. A trained model scores the files without these extra votes when it is used.

## Files and settings

- Each repository's data lives in `~/.local/share/scry/<sha256 of its Git common directory>/`, shared by its linked worktrees: `scry.sqlite3` (history and index), `semantic.sqlite3` (chunk vectors of committed files and uncommitted edits, and the preparation's state), `ranker.json`, `adapter.json`, and `warmup.log`.
- Release binaries write their embedded ONNX Runtime once to `~/.local/share/scry/onnxruntime/` and load it from there.
- `ORT_DYLIB_PATH` names an ONNX Runtime 1.23.x library to load instead, in any build.
- The model comes from the Hugging Face cache (`$HF_HOME/hub`, by default `~/.cache/huggingface/hub`). On a miss, Scry downloads `tokenizer.json`, `onnx_config.json`, and the INT8 or FP32 weights from one model revision.
- `init`, `train`, `benchmark`, and `export-adapter` need the runtime and the model, and exit with setup instructions if either cannot load. `locate` works without them, and only its background preparation downloads the model.

## Benchmark method

- Each repository contributed its newest 20% of eligible cases, with a minimum of 10 commit queries or 15 issue/PR queries when available, and a maximum of 40.
- Scry trained one ranker per repository on history that excluded every test fix. For ripgrep the training cutoff was `3a570990c4cf`.
- Both tools searched each fix's first-parent checkout (`fix~1`) with the same commit subject or issue/PR title and body, limited to 1,500 characters. Issue and PR records predate their fixes, but their text was collected later and may include edits.
- Scry returned ranked paths with `locate`. For colgrep, the first occurrence of each path in its top 50 results determined the file ranking.
- Relevant files were paths changed by the fix that existed in its parent, using the old path for renames and deletions.
- Hit@5 counts queries with at least one relevant file in the top five. Recall@5 and Recall@10 measure the fraction of relevant files retrieved per query. MRR@10 uses the reciprocal rank of the first relevant file, scoring zero when all top ten miss. Each row averages over that repository's queries.

**Ablation across revisions.** Mean MRR@10, giving each repository equal weight, on the same test queries:

| Revision | Ranking | Mean MRR@10 |
|---|---|---:|
| `bf5b74f` | BM25, path and Git signals | 0.384 |
| `57e1f64` | + historical issue and commit lookup | 0.408 |
| `a3b944b` | + semantic retrieval | 0.500 |
| `3738b12` | + trained per-repository ranker | 0.700 |

## Query adapter (experimental)

The 48x48 residual query adapter is opt-in. Adding the query adapter to the trained ranker lowered nearly every score. Each pair below shows **Scry at `3738b12` / Scry with the adapter at `56e23a8`** on the same 186 test queries.

| Repository | Recall@5 (%) | MRR@10 |
|---|---:|---:|
| snag | 87.5 / 71.7 | 0.883 / 0.867 |
| mork | 45.8 / 46.4 | 0.664 / 0.580 |
| ripgrep | 55.7 / 49.8 | 0.454 / 0.417 |
| caddy | 56.7 / 34.2 | 0.599 / 0.303 |
| zod | 52.8 / 41.2 | 0.774 / 0.647 |
| flask | 84.8 / 73.1 | 0.826 / 0.683 |

Giving each repository equal weight, mean MRR@10 fell from 0.700 to 0.583. MRR@10 fell on all six repositories, and Recall@5 fell on five; only mork's rose, by 0.6 percentage points. At `56e23a8`, each repository trained its ranker and adapter on at most 200 cases from history that excluded every test fix. These MRR@10 values come from the method above and are not comparable with the full-ranking MRR printed by `scry benchmark`.

To try it:

1. `scry export-adapter ./adapter-data` writes `manifest.json` and `vectors.bin` from strictly `fix~1` cases and prints the `Adapter path`. `--max-cases N` (default 200) bounds the cases, `--negatives K` (default 16) sets hard-negative files per case, and `--until REV` restricts commits and imported links to an earlier revision for holdout evaluation. Working-tree edits are ignored.
2. `python3 python/train_adapter.py ./adapter-data --output <adapter.json>` trains it with PyTorch alone, on CUDA when available, otherwise CPU, and writes the file atomically.
3. Save it at the printed `Adapter path` to activate it in `locate`; delete it to restore the identity transform. A mismatched `model_key` falls back to identity, and a file that cannot be parsed or has an invalid shape is an error. Lookups stay pure Rust.
4. `scry benchmark --adapter PATH` evaluates it on the cases after its export cutoff.
