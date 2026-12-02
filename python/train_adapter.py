#!/usr/bin/env python3
"""Train a per-repository 48x48 residual query adapter for scry.

Reads a strictly fix~1 dataset exported by `scry export-adapter` (`manifest.json`
and its content-addressed binary vectors file), trains a zero-initialized residual
query transform on CUDA (with automatic CPU fallback) using multi-positive InfoNCE
over exact file-level MaxSim and chronological validation early stopping, and writes
`adapter.json` atomically.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

DATASET_SCHEMA_VERSION = 1
ADAPTER_SCHEMA_VERSION = 1
NORM_EPS = 1e-12


@dataclass(frozen=True)
class CaseRecord:
    commit: str
    committed_at: int
    source: str
    query: torch.Tensor
    positives: list[int]
    negatives: list[int]


@dataclass(frozen=True)
class AdapterDataset:
    model_key: str
    dim: int
    cutoff_commit: str
    cutoff_committed_at: int
    files: list[list[torch.Tensor]]
    cases: list[CaseRecord]


class QueryAdapter(nn.Module):
    """Residual query-side transform: q' = L2Norm(q + q @ W^T + b)."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.delta = nn.Linear(dim, dim, bias=True)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)

    def forward(self, query: torch.Tensor) -> torch.Tensor:
        adapted = query + self.delta(query)
        return F.normalize(adapted, p=2, dim=-1, eps=NORM_EPS)


def load_dataset(dataset_dir: Path) -> AdapterDataset:
    if sys.byteorder != "little":
        raise RuntimeError("big-endian hosts are not supported")

    manifest_path = dataset_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"missing dataset manifest: {manifest_path}")

    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)

    if manifest.get("schema_version") != DATASET_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported dataset schema_version: {manifest.get('schema_version')!r}"
        )

    dim = int(manifest["dim"])
    if dim <= 0:
        raise ValueError(f"invalid embedding dimension in manifest: {dim}")

    vectors_name = str(manifest["vectors_file"])
    if vectors_name in {"", ".", ".."} or Path(vectors_name).name != vectors_name:
        raise ValueError(f"invalid vectors_file in manifest: {vectors_name!r}")

    vectors_path = dataset_dir / vectors_name
    if not vectors_path.is_file():
        raise FileNotFoundError(f"missing vector binary file: {vectors_path}")

    expected_sha256 = manifest.get("vectors_sha256")
    if not isinstance(expected_sha256, str) or not expected_sha256:
        raise ValueError("manifest is missing vectors_sha256 integrity digest")

    hasher = hashlib.sha256()
    with vectors_path.open("rb") as handle:
        expected_size = os.fstat(handle.fileno()).st_size
        raw = bytearray(expected_size)
        pos = 0
        with memoryview(raw) as view:
            while pos < expected_size:
                n = handle.readinto(view[pos:])
                if not n:
                    break
                hasher.update(view[pos : pos + n])
                pos += n
        if pos < len(raw):
            del raw[pos:]
        else:
            extra = handle.read()
            if extra:
                hasher.update(extra)
                raw.extend(extra)

    actual_sha256 = hasher.hexdigest()
    if actual_sha256 != expected_sha256:
        raise ValueError(
            f"{vectors_path} SHA-256 mismatch (expected {expected_sha256}, got {actual_sha256}); "
            "re-run `scry export-adapter` to write a consistent dataset"
        )

    raw_len = len(raw)

    def read_matrix(offset: int, rows: int, dtype: torch.dtype, itemsize: int) -> torch.Tensor:
        if offset < 0 or rows <= 0:
            raise ValueError(f"invalid tensor slice: offset={offset}, rows={rows}")
        byte_len = rows * dim * itemsize
        if offset + byte_len > raw_len:
            raise ValueError(
                f"tensor slice [{offset}:{offset + byte_len}] exceeds {vectors_path} ({raw_len} bytes)"
            )
        return torch.frombuffer(
            raw, dtype=dtype, count=rows * dim, offset=offset
        ).view(rows, dim)

    files: list[list[torch.Tensor]] = []
    for file_entry in manifest["files"]:
        chunks = [
            read_matrix(int(chunk["offset"]), int(chunk["rows"]), torch.float16, 2)
            for chunk in file_entry["chunks"]
        ]
        if not chunks:
            raise ValueError(f"file entry has no chunks: {file_entry.get('path')!r}")
        files.append(chunks)

    num_files = len(files)
    cases: list[CaseRecord] = []
    for case_entry in manifest["cases"]:
        query_spec = case_entry["query"]
        query = read_matrix(
            int(query_spec["offset"]), int(query_spec["rows"]), torch.float32, 4
        )
        positives = [int(i) for i in case_entry["positives"]]
        negatives = [int(i) for i in case_entry["negatives"]]
        if not positives or not negatives:
            raise ValueError(f"case {case_entry.get('commit')!r} needs positives and negatives")
        for idx in positives + negatives:
            if idx < 0 or idx >= num_files:
                raise ValueError(f"file index {idx} out of range (0..{num_files})")
        cases.append(
            CaseRecord(
                commit=str(case_entry["commit"]),
                committed_at=int(case_entry["committed_at"]),
                source=str(case_entry["source"]),
                query=query,
                positives=positives,
                negatives=negatives,
            )
        )

    if len(cases) < 2:
        raise ValueError(
            f"need at least 2 exported cases for chronological train/val split, found {len(cases)}"
        )

    return AdapterDataset(
        model_key=str(manifest["model_key"]),
        dim=dim,
        cutoff_commit=str(manifest["cutoff_commit"]),
        cutoff_committed_at=int(manifest["cutoff_committed_at"]),
        files=files,
        cases=cases,
    )


def score_candidate_files(
    adapted_query: torch.Tensor,
    candidate_files: list[list[torch.Tensor]],
) -> torch.Tensor:
    """Exact file-level MaxSim matching src/semantic/maxsim.rs."""
    all_chunks: list[torch.Tensor] = []
    chunk_token_counts: list[int] = []
    file_chunk_counts: list[int] = []

    for chunks in candidate_files:
        file_chunk_counts.append(len(chunks))
        for chunk in chunks:
            all_chunks.append(chunk)
            chunk_token_counts.append(chunk.shape[0])

    doc_tokens = torch.cat(all_chunks, dim=0).to(
        device=adapted_query.device, dtype=torch.float32
    )
    valid_tokens = torch.isfinite(doc_tokens).all(dim=-1)
    if not valid_tokens.all():
        safe_doc = torch.where(
            valid_tokens.unsqueeze(1), doc_tokens, torch.zeros_like(doc_tokens)
        )
        sims = adapted_query @ safe_doc.T
        sims = sims.masked_fill(~valid_tokens.unsqueeze(0), float("-inf"))
    else:
        sims = adapted_query @ doc_tokens.T

    chunk_scores: list[torch.Tensor] = []
    for chunk_sims in torch.split(sims, chunk_token_counts, dim=1):
        row_max = chunk_sims.max(dim=1).values
        row_max = torch.where(torch.isfinite(row_max), row_max, torch.zeros_like(row_max))
        chunk_scores.append(row_max.sum())

    stacked_chunks = torch.stack(chunk_scores)
    file_scores = [
        scores.max() for scores in torch.split(stacked_chunks, file_chunk_counts)
    ]
    return torch.stack(file_scores)


def case_loss(
    adapter: QueryAdapter,
    case: CaseRecord,
    files: list[list[torch.Tensor]],
    temperature: float,
    device: torch.device,
    apply_adapter: bool = True,
) -> torch.Tensor:
    """Multi-positive InfoNCE loss for one fix~1 case."""
    query = case.query.to(device=device, dtype=torch.float32)
    scored_query = adapter(query) if apply_adapter else query
    candidate_files = [files[i] for i in case.positives] + [
        files[i] for i in case.negatives
    ]
    scores = score_candidate_files(scored_query, candidate_files)

    num_pos = len(case.positives)
    pos_scores = scores[:num_pos]
    neg_scores = scores[num_pos:]

    scale = 1.0 / (temperature * max(1, query.shape[0]))
    pos_logits = pos_scores * scale
    neg_logits = neg_scores * scale

    expanded_neg = neg_logits.unsqueeze(0).expand(num_pos, -1)
    logits = torch.cat([pos_logits.unsqueeze(1), expanded_neg], dim=1)
    targets = torch.zeros(num_pos, dtype=torch.long, device=device)
    return F.cross_entropy(logits, targets)


@torch.no_grad()
def evaluate_cases(
    adapter: QueryAdapter,
    cases: list[CaseRecord],
    files: list[list[torch.Tensor]],
    temperature: float,
    device: torch.device,
    apply_adapter: bool = True,
) -> float:
    adapter.eval()
    total_loss = 0.0
    for case in cases:
        loss = case_loss(
            adapter,
            case,
            files,
            temperature,
            device,
            apply_adapter=apply_adapter,
        )
        total_loss += float(loss.item())
    return total_loss / len(cases)


def copy_state_dict(module: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: tensor.detach().cpu().clone()
        for name, tensor in module.state_dict().items()
    }


def select_device(choice: str) -> torch.device:
    if choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if choice == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested (--device cuda) but no CUDA GPU is available")
        return torch.device("cuda")
    if choice == "cpu":
        return torch.device("cpu")
    raise ValueError(f"unsupported device choice: {choice!r}")


def write_adapter_atomic(output_path: Path, payload: dict[str, Any]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            dir=output_path.parent,
            prefix=f".{output_path.name}.",
            suffix=".tmp",
            delete=False,
            encoding="utf-8",
        ) as handle:
            tmp_path = Path(handle.name)
            json.dump(payload, handle, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, output_path)
    except BaseException:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def build_adapter_payload(
    dataset: AdapterDataset,
    adapter: QueryAdapter,
    train_count: int,
    val_count: int,
    best_epoch: int,
    best_val_loss: float,
) -> dict[str, Any]:
    weight = adapter.delta.weight.detach().cpu().to(torch.float32).tolist()
    bias = adapter.delta.bias.detach().cpu().to(torch.float32).tolist()

    for row in weight:
        if not all(math.isfinite(v) for v in row):
            raise ValueError("trained adapter weight contains non-finite values")
    if not all(math.isfinite(v) for v in bias):
        raise ValueError("trained adapter bias contains non-finite values")
    if not math.isfinite(best_val_loss):
        raise ValueError("best validation loss is non-finite")

    return {
        "schema_version": ADAPTER_SCHEMA_VERSION,
        "model_key": dataset.model_key,
        "dim": dataset.dim,
        # Keep epoch 0 exact bit-for-bit identity without renormalizing frozen query rows.
        "l2_normalize": best_epoch > 0,
        "weight": weight,
        "bias": bias,
        "cutoff_commit": dataset.cutoff_commit,
        "cutoff_committed_at": dataset.cutoff_committed_at,
        "train_cases": train_count,
        "val_cases": val_count,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a per-repository 48x48 residual query adapter for scry."
    )
    parser.add_argument(
        "dataset_dir",
        type=Path,
        help="Directory exported by `scry export-adapter` (containing manifest.json and its vectors file).",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        required=True,
        help="Output path for adapter.json (written atomically).",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Training device (default: auto, prefers CUDA with CPU fallback).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Maximum training epochs (default: 50).",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=5,
        help="Early-stopping patience on chronological validation loss (default: 5).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Cases accumulated per optimizer step (default: 16).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="AdamW learning rate (default: 1e-3).",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-2,
        help="AdamW weight decay pulling the residual toward identity (default: 1e-2).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.05,
        help="InfoNCE softmax temperature on per-token MaxSim (default: 0.05).",
    )
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=0.2,
        help="Fraction of newest chronological cases held out for early stopping (default: 0.2).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for training batch order (default: 0).",
    )
    args = parser.parse_args(argv)
    if args.epochs < 0:
        parser.error("--epochs must be >= 0")
    if args.patience < 1:
        parser.error("--patience must be >= 1")
    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")
    if args.lr <= 0.0:
        parser.error("--lr must be > 0")
    if args.weight_decay < 0.0:
        parser.error("--weight-decay must be >= 0")
    if args.temperature <= 0.0:
        parser.error("--temperature must be > 0")
    if not (0.0 < args.val_fraction < 1.0):
        parser.error("--val-fraction must be strictly between 0 and 1")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    device = select_device(args.device)
    dataset = load_dataset(args.dataset_dir)

    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    # Dataset cases are ordered chronologically (oldest first) by scry export-adapter.
    val_count = max(1, min(len(dataset.cases) - 1, round(len(dataset.cases) * args.val_fraction)))
    train_cases = dataset.cases[:-val_count]
    val_cases = dataset.cases[-val_count:]

    adapter = QueryAdapter(dataset.dim).to(device)
    optimizer = torch.optim.AdamW(
        adapter.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    # Evaluate epoch 0 using exact raw frozen queries so early stopping never regresses below identity.
    baseline_val_loss = evaluate_cases(
        adapter,
        val_cases,
        dataset.files,
        args.temperature,
        device,
        apply_adapter=False,
    )
    best_val_loss = baseline_val_loss
    best_epoch = 0
    best_state = copy_state_dict(adapter)
    stale_epochs = 0

    print(
        f"Device: {device} | dim: {dataset.dim} | "
        f"train: {len(train_cases)} | val: {len(val_cases)}"
    )
    print(f"Epoch 000 (identity): val_loss={baseline_val_loss:.6f}")

    generator = torch.Generator()
    generator.manual_seed(args.seed)

    for epoch in range(1, args.epochs + 1):
        adapter.train()
        order = torch.randperm(len(train_cases), generator=generator).tolist()
        train_loss_sum = 0.0

        for start in range(0, len(order), args.batch_size):
            batch_indices = order[start : start + args.batch_size]
            batch_len = len(batch_indices)
            optimizer.zero_grad(set_to_none=True)
            for idx in batch_indices:
                loss = case_loss(
                    adapter, train_cases[idx], dataset.files, args.temperature, device
                )
                (loss / batch_len).backward()
                train_loss_sum += float(loss.item())
            optimizer.step()

        train_loss = train_loss_sum / len(train_cases)
        val_loss = evaluate_cases(
            adapter, val_cases, dataset.files, args.temperature, device
        )

        improved = val_loss < best_val_loss
        if improved:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = copy_state_dict(adapter)
            stale_epochs = 0
        else:
            stale_epochs += 1

        marker = " *" if improved else ""
        print(
            f"Epoch {epoch:03d}: train_loss={train_loss:.6f} val_loss={val_loss:.6f}{marker}"
        )

        if stale_epochs >= args.patience:
            print(f"Early stopping at epoch {epoch} (best epoch: {best_epoch}).")
            break

    adapter.load_state_dict(best_state)
    payload = build_adapter_payload(
        dataset=dataset,
        adapter=adapter,
        train_count=len(train_cases),
        val_count=len(val_cases),
        best_epoch=best_epoch,
        best_val_loss=best_val_loss,
    )
    write_adapter_atomic(args.output, payload)
    print(
        f"Saved adapter (best epoch {best_epoch}, val_loss {baseline_val_loss:.6f} -> "
        f"{best_val_loss:.6f}) to {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
