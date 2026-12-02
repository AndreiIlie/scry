# Scry

Repo-trained issue localizer CLI.

## Locate files

Run `scry locate "empty search in src/parser.rs"` in the target checkout, or select a checkout with `scry --repo /path/to/repo locate "empty search"`. It prints up to ten results in descending score order, with ties ordered by path. Each line gives the score and repository-relative path separated by a tab. Paths containing control characters or beginning with a double quote are quoted and escaped.

Scry keeps the committed index under `~/.local/share/scry` and refreshes it when HEAD changes. Each lookup reads current tracked edits and deletions and includes non-ignored untracked files. Linked worktrees share the committed cache and use their own working files.

Content search uses SQLite FTS5 BM25 on UTF-8 files without NUL bytes. Path matches favor full paths, then basenames, then shared terms. Git history contributes each file's latest reachable touch and the number of commits it shares with the leading text and path match. Scry also searches one BM25 document per reachable commit, combining its message with the latest pre-fix wording of each linked issue or pull request. Each matching commit contributes its BM25 strength once to every current candidate path it touched. The sum ranks files for this fifth signal, so several weaker matches can outweigh a stronger one. Each signal adds `1 / (60 + rank)` to the score. Equal signal values receive the same rank. Once `scry train` has saved a compatible model, `locate` prints that model's score instead.

The sixth signal uses tree-sitter to split source into chunks with file and scope headers. Unsupported formats and files unsuitable for parsing use plain-text chunks. Scry encodes the query and chunks with frozen `lightonai/LateOn-Code-edge` via `next-plaid-onnx`. Each query token contributes its best token match in a chunk (exact MaxSim). The highest-scoring chunk ranks its file. Committed vectors are packed as f16 in each repository's `semantic.sqlite3`, keyed by model, path, and Git blob ID. Edited and untracked files are encoded in memory for that lookup. When a compatible `adapter.json` exists in the repository's directory under `~/.local/share/scry`, `locate` applies its 48x48 residual query transform in pure Rust before MaxSim scoring, falling back to identity when absent or when `model_key` mismatches.

The `locate`, `benchmark`, `train`, and `export-adapter` commands require the Linux ONNX Runtime 1.23.x CPU library. Set `ORT_DYLIB_PATH` to the full path of `libonnxruntime.so` if automatic discovery misses it. Scry first checks the Hugging Face cache (`$HF_HOME/hub`, by default `~/.cache/huggingface/hub`). On a cache miss it downloads `tokenizer.json`, `onnx_config.json`, and the INT8 or FP32 weights from one model revision. If the runtime or model cannot load, the command exits with setup instructions. History import runs independently of the model.

## Train a query adapter

Export a strictly `fix~1` training dataset with `scry export-adapter ./adapter-data`, or `scry --repo /path/to/repo export-adapter ./adapter-data`. It writes `manifest.json` and a deduplicated content-addressed binary vectors file (`vectors-<sha256>.bin`, referenced by `manifest.json`) containing chronological query vectors (`f32`), positive parent-file chunk vectors (`f16`), and up to 16 semantic hard-negative files per case (`--negatives K`). Use `--max-cases N` (default 200) to bound exported cases and `--until REV` to restrict commits and imported snapshot links to an earlier revision for holdout evaluation. Working-tree edits are ignored.

Train the 48x48 residual query adapter (`q' = L2Norm(q + q W^T + b)`) outside Rust with `python3 python/train_adapter.py ./adapter-data --output <adapter.json>`. The script requires only PyTorch and the Python standard library, automatically uses CUDA when available (falling back to CPU), splits the newest cases chronologically for early stopping starting from epoch 0 identity, and writes `adapter.json` atomically. Copy or output directly to the `Adapter path` printed by `export-adapter` (shared across linked worktrees) to activate it in `scry locate`. Daily `locate` queries remain 100% pure Rust with no Python dependency. A saved `adapter.json` that cannot be parsed or has an invalid shape is an error.

## Train a ranker

Run `scry train` in the checkout, or `scry --repo /path/to/repo train`. It visits commits reachable from HEAD, newest first, and builds the same historical queries as the benchmark. Each query is ranked at its fix's first parent, with all history before that parent. Working-tree edits are ignored. Training uses the newest 200 usable queries; set another limit with `--max-cases N` (at least 1). A usable query has at least one eligible parent path and at least one other file.

The model scores each file linearly from four features per signal: `61 / (60 + rank)`, `2 / (1 + rank)`, the signal's strength scaled to 0-1 within the query, and whether the file matched. Training starts from equal weights and is regularized toward them. Rank and strength weights cannot go below zero. Larger repositories keep each query's leading files and a weighted sample of the rest.

With at least 10 usable queries, Scry writes `ranker.json` in the repository's directory under `~/.local/share/scry`, which linked worktrees share. `train` reports `Status: trained`, the query counts, the model path, and skipped cases by reason. With fewer, it removes any saved model and reports `Status: baseline fallback (need at least 10 training cases)`. `locate` uses a saved model only if it was trained with the same semantic model. Otherwise it uses equal weights. A saved model that cannot be parsed is an error.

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

## Benchmark historical queries

Run `scry benchmark` in the checkout, or `scry --repo /path/to/repo benchmark`. It visits commits reachable from HEAD in committer-time order. Each query ranks the tracked files in the fix's first-parent tree using that tree's BM25 corpus and Git ancestry. The historical lookup searches commits reachable from that parent. Only snapshots recorded strictly before the evaluated fix can establish a link or supply wording, and the wording must also predate its linked commit. Both BM25 corpora contain only documents eligible for that query. The benchmark uses its own in-memory index. It reuses frozen vectors only for paths and blobs in the fix's first-parent tree (`fix~1`), excluding working-tree edits.

Each linked issue or pull request with usable pre-fix wording supplies one query. Otherwise the commit's full message supplies one query if the commit has one parent, changes at most 30 files (a rename counts once), and contains descriptive prose. These filters apply only to Git-message cases. Imported reports can cover merges, larger changes, and fixes with an empty message.

For message eligibility, Scry strips the terminal Git trailer block and issue references such as `#42`, `owner/repo#42`, and `KEY-42`, including their closing verbs. The remaining prose must contain an alphanumeric word beyond the generic terms. Scry treats `bug`, `bugs`, `change`, `changes`, `chore`, `cleanup`, `fix`, `fixed`, `fixes`, `fmt`, `format`, `formatting`, `reformat`, `update`, `updated`, `updates`, and `wip` as generic regardless of capitalization.

After ranking, Scry compares the results with the changed file paths from the first parent. Renames and deletions use their old paths. Additions are counted separately for each evaluated query. A query with no eligible parent paths is skipped.

- **Recall@5 and Recall@10** average each scored query's fraction of eligible paths found in the first five and ten results, respectively.
- **Mean reciprocal rank (MRR)** averages the reciprocal of the first relevant path's position in the full ranking. A query with no hit contributes zero.
- **Trained metrics** rank each query with a model fitted only on earlier queries. Those queries' fixes are reachable from the evaluated fix's first parent, were committed before it, and, for imported records, were linked by snapshots strictly before its committer time. Below 10 such queries, the equal-weight ranking stands in. `Trained cases` counts the queries ranked by a fitted model. `Trained Recall@5`, `Trained Recall@10`, and `Trained MRR` average over all scored queries, so both sets compare the same queries. The benchmark never reads or writes the saved `ranker.json` or repo-local `adapter.json`.
- **Adapter holdout metrics** run when `--adapter PATH` is passed to `scry benchmark`. The file must include the export cutoff (`cutoff_commit` and `cutoff_committed_at`). Only scored cases whose first parent reaches `cutoff_commit` and whose committer time is strictly later than `cutoff_committed_at` are included in `Adapter cases`, comparing `Adapter baseline` and `Adapter` Recall@5, Recall@10, and MRR on that exact holdout set (falling back to identity when `model_key` mismatches).
- **Counts** show scored queries by source and skipped cases by reason. An imported record with missing pre-fix text can count as a skip while its fix supplies a Git-message case. With zero scored queries, all three metrics are unavailable.

## Public benchmark results

Across 186 held-out queries, Scry placed a relevant file in the top five more often than colgrep on each of the six repositories. Each score pair below shows **colgrep 1.8.5 / Scry at `3738b12`**.

| Repository | Pinned commit | Test queries | Hit@5 (%) | Recall@5 (%) | Recall@10 (%) | MRR@10 |
|---|---|---|---:|---:|---:|---:|
| snag | `b5407b2` | 10 commits | 90.0 / 100.0 | 59.2 / 87.5 | 69.2 / 90.0 | 0.750 / 0.883 |
| mork | `4c134ef` | 40 commits | 57.5 / 85.0 | 25.2 / 45.8 | 37.6 / 56.8 | 0.378 / 0.664 |
| ripgrep | `3e85c6c` | 34 issues, 5 PRs | 59.0 / 66.7 | 48.8 / 55.7 | 56.2 / 69.7 | 0.386 / 0.454 |
| caddy | `679806f` | 40 issues | 65.0 / 80.0 | 39.4 / 56.7 | 47.9 / 68.1 | 0.327 / 0.599 |
| zod | `d40c329` | 22 issues | 54.5 / 90.9 | 18.5 / 52.8 | 29.0 / 65.6 | 0.492 / 0.774 |
| flask | `49943b5` | 32 issues, 3 PRs | 88.6 / 100.0 | 63.6 / 84.8 | 74.8 / 92.9 | 0.585 / 0.826 |

**Method.** Each repository contributed its newest 20% of eligible cases, with a minimum of 10 commit queries or 15 issue/PR queries when available, and a maximum of 40. Scry trained one ranker per repository on history that excluded every test fix. For ripgrep the training cutoff was `3a570990c4cf`.

Both tools searched each fix's first-parent checkout (`fix~1`) with the same commit subject or issue/PR title and body, limited to 1,500 characters. Issue and PR records predate their fixes, but their text was collected later and may include edits. Scry returned ranked paths with `locate`. For colgrep, the first occurrence of each path in its top 50 results determined the file ranking.

Relevant files were paths changed by the fix that existed in its parent, using the old path for renames and deletions. Hit@5 counts queries with at least one relevant file in the top five. Recall@5 and Recall@10 measure the fraction of relevant files retrieved per query. MRR@10 uses the reciprocal rank of the first relevant file, scoring zero when all top ten miss. Each row averages over that repository's queries.

**Ablation across revisions.** Giving each repository equal weight, mean MRR@10 was 0.384 with BM25, path and Git signals (`bf5b74f`), 0.408 after adding historical issue and commit lookup (`57e1f64`), 0.500 with semantic retrieval (`a3b944b`), and 0.700 with the trained per-repository ranker (`3738b12`). All four revisions used the same test queries.
