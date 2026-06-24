#!/usr/bin/env python3
# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0
"""Benchmark SuffixTree.speculate() suffix-matching performance."""

from __future__ import annotations

import argparse
import json
import random
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Sequence

import numpy as np

from arctic_inference.suffix_decoding._C import SuffixTree


@dataclass
class DraftSnapshot:
    token_ids: List[int]
    parents: List[int]
    probs: List[float]
    score: float
    match_len: int


@dataclass
class ContextResult:
    context_len: int
    num_iters: int
    total_ms: float
    mean_us: float
    p50_us: float
    p95_us: float
    p99_us: float
    drafts_per_sec: float


@dataclass
class BenchmarkReport:
    label: str
    git_branch: str
    git_commit: str
    mode: str
    truncate_to_depth: bool
    max_depth: int
    num_sequences: int
    seq_len: int
    vocab_size: int
    seed: int
    use_tree_spec: bool
    max_spec_tokens: int
    max_spec_factor: float
    min_token_prob: float
    warmup_iters: int
    results: List[ContextResult]
    correctness_samples: List[dict]


def git_info(repo: Path) -> tuple[str, str]:
    branch = subprocess.check_output(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"],
        cwd=repo,
        text=True,
    ).strip()
    commit = subprocess.check_output(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=repo,
        text=True,
    ).strip()
    return branch, commit


def build_tree(
    max_depth: int,
    num_sequences: int,
    seq_len: int,
    vocab_size: int,
    seed: int,
) -> tuple[SuffixTree, List[np.ndarray]]:
    rng = random.Random(seed)
    tree = SuffixTree(max_depth)
    sequences: List[np.ndarray] = []

    for seq_id in range(num_sequences):
        # Mix shared phrases with random tokens to mimic real cache hits.
        tokens: List[int] = []
        while len(tokens) < seq_len:
            if rng.random() < 0.35 and len(tokens) + 8 <= seq_len:
                phrase = [rng.randrange(vocab_size) for _ in range(8)]
                tokens.extend(phrase)
            else:
                tokens.append(rng.randrange(vocab_size))
        arr = np.asarray(tokens[:seq_len], dtype=np.int32)
        tree.extend(seq_id, arr.tolist())
        sequences.append(arr)

    return tree, sequences


def make_contexts(
    sequences: Sequence[np.ndarray],
    context_lengths: Sequence[int],
    seed: int,
    mode: str,
) -> dict[int, List[np.ndarray]]:
    rng = random.Random(seed + 1)
    contexts: dict[int, List[np.ndarray]] = {}
    for ctx_len in context_lengths:
        samples: List[np.ndarray] = []
        for _ in range(32):
            seq = sequences[rng.randrange(len(sequences))]
            if mode == "high_match":
                # Use trailing context from a cached sequence so most suffix
                # lengths match and speculate tries many match_len values.
                actual_len = min(ctx_len, len(seq))
                samples.append(seq[-actual_len:].copy())
            else:
                if len(seq) <= ctx_len:
                    samples.append(seq.copy())
                else:
                    start = rng.randrange(0, len(seq) - ctx_len + 1)
                    samples.append(seq[start : start + ctx_len].copy())
        contexts[ctx_len] = samples
    return contexts


def snapshot_draft(draft) -> DraftSnapshot:
    return DraftSnapshot(
        token_ids=list(draft.token_ids),
        parents=list(draft.parents),
        probs=list(draft.probs),
        score=draft.score,
        match_len=draft.match_len,
    )


def benchmark_context(
    tree: SuffixTree,
    contexts: Sequence[np.ndarray],
    *,
    max_depth: int,
    truncate_to_depth: bool,
    max_spec_tokens: int,
    max_spec_factor: float,
    min_token_prob: float,
    use_tree_spec: bool,
    warmup_iters: int,
    num_iters: int,
) -> tuple[ContextResult, DraftSnapshot]:
    def prepare(ctx: np.ndarray) -> np.ndarray:
        if truncate_to_depth and len(ctx) > max_depth:
            return ctx[-max_depth:]
        return ctx

    # Warmup
    for i in range(warmup_iters):
        ctx = prepare(contexts[i % len(contexts)])
        tree.speculate_ndarray(
            ctx,
            max_spec_tokens,
            max_spec_factor,
            0.0,
            min_token_prob,
            use_tree_spec,
        )

    latencies_us: List[float] = []
    prepared = prepare(contexts[0])
    last_draft = snapshot_draft(
        tree.speculate_ndarray(
            prepared,
            max_spec_tokens,
            max_spec_factor,
            0.0,
            min_token_prob,
            use_tree_spec,
        )
    )

    for i in range(num_iters):
        ctx = prepare(contexts[i % len(contexts)])
        start = time.perf_counter()
        draft = tree.speculate_ndarray(
            ctx,
            max_spec_tokens,
            max_spec_factor,
            0.0,
            min_token_prob,
            use_tree_spec,
        )
        elapsed_us = (time.perf_counter() - start) * 1e6
        latencies_us.append(elapsed_us)
        if i == num_iters - 1:
            last_draft = snapshot_draft(draft)

    latencies_us.sort()
    total_ms = sum(latencies_us) / 1000.0
    mean_us = statistics.mean(latencies_us)

    def percentile(values: Sequence[float], pct: float) -> float:
        idx = min(len(values) - 1, int(len(values) * pct))
        return values[idx]

    result = ContextResult(
        context_len=len(prepared),
        num_iters=num_iters,
        total_ms=total_ms,
        mean_us=mean_us,
        p50_us=percentile(latencies_us, 0.50),
        p95_us=percentile(latencies_us, 0.95),
        p99_us=percentile(latencies_us, 0.99),
        drafts_per_sec=num_iters / (total_ms / 1000.0),
    )
    return result, last_draft


def run_benchmark(args: argparse.Namespace) -> BenchmarkReport:
    repo = Path(__file__).resolve().parents[1]
    branch, commit = git_info(repo)

    tree, sequences = build_tree(
        max_depth=args.max_depth,
        num_sequences=args.num_sequences,
        seq_len=args.seq_len,
        vocab_size=args.vocab_size,
        seed=args.seed,
    )

    contexts_by_len = make_contexts(
        sequences, args.context_lengths, args.seed, args.mode
    )

    results: List[ContextResult] = []
    correctness_samples: List[dict] = []

    for ctx_len in args.context_lengths:
        contexts = contexts_by_len[ctx_len]
        if not contexts:
            continue
        ctx_result, draft = benchmark_context(
            tree,
            contexts,
            max_depth=args.max_depth,
            truncate_to_depth=args.truncate_to_depth,
            max_spec_tokens=args.max_spec_tokens,
            max_spec_factor=args.max_spec_factor,
            min_token_prob=args.min_token_prob,
            use_tree_spec=args.use_tree_spec,
            warmup_iters=args.warmup_iters,
            num_iters=args.num_iters,
        )
        results.append(ctx_result)
        correctness_samples.append({
            "requested_context_len": ctx_len,
            "actual_context_len": ctx_result.context_len,
            "context_head": contexts[0][:16].tolist(),
            "draft": asdict(draft),
        })

    return BenchmarkReport(
        label=args.label or branch,
        git_branch=branch,
        git_commit=commit,
        mode=args.mode,
        truncate_to_depth=args.truncate_to_depth,
        max_depth=args.max_depth,
        num_sequences=args.num_sequences,
        seq_len=args.seq_len,
        vocab_size=args.vocab_size,
        seed=args.seed,
        use_tree_spec=args.use_tree_spec,
        max_spec_tokens=args.max_spec_tokens,
        max_spec_factor=args.max_spec_factor,
        min_token_prob=args.min_token_prob,
        warmup_iters=args.warmup_iters,
        results=results,
        correctness_samples=correctness_samples,
    )


def print_report(report: BenchmarkReport) -> None:
    print(f"\n=== Benchmark: {report.label} ===")
    print(f"branch={report.git_branch}  commit={report.git_commit}")
    print(f"mode={report.mode}  truncate_to_depth={report.truncate_to_depth}")
    print(
        f"tree: depth={report.max_depth}, seqs={report.num_sequences}, "
        f"seq_len={report.seq_len}, vocab={report.vocab_size}"
    )
    print(
        f"speculate: max_spec_tokens={report.max_spec_tokens}, "
        f"max_spec_factor={report.max_spec_factor}, "
        f"use_tree_spec={report.use_tree_spec}"
    )
    print()
    header = (
        f"{'ctx_len':>8} {'iters':>7} {'mean_us':>10} {'p50_us':>10} "
        f"{'p95_us':>10} {'p99_us':>10} {'spec/s':>10}"
    )
    print(header)
    print("-" * len(header))
    for row in report.results:
        print(
            f"{row.context_len:8d} {row.num_iters:7d} "
            f"{row.mean_us:10.2f} {row.p50_us:10.2f} "
            f"{row.p95_us:10.2f} {row.p99_us:10.2f} "
            f"{row.drafts_per_sec:10.1f}"
        )


def compare_reports(baseline: BenchmarkReport, optimized: BenchmarkReport) -> None:
    print("\n=== Comparison (optimized vs baseline) ===")
    print(f"baseline : {baseline.label} ({baseline.git_commit})")
    print(f"optimized: {optimized.label} ({optimized.git_commit})")
    print()
    print(
        f"{'ctx_len':>8} {'base_us':>10} {'opt_us':>10} "
        f"{'speedup':>8} {'base_spec/s':>12} {'opt_spec/s':>12}"
    )
    print("-" * 66)

    mismatches = 0
    for base_row, opt_row in zip(baseline.results, optimized.results):
        assert base_row.context_len == opt_row.context_len
        speedup = base_row.mean_us / opt_row.mean_us if opt_row.mean_us else float("inf")
        print(
            f"{base_row.context_len:8d} {base_row.mean_us:10.2f} "
            f"{opt_row.mean_us:10.2f} {speedup:8.2f}x "
            f"{base_row.drafts_per_sec:12.1f} {opt_row.drafts_per_sec:12.1f}"
        )

    for base_sample, opt_sample in zip(
        baseline.correctness_samples, optimized.correctness_samples
    ):
        if base_sample["draft"] != opt_sample["draft"]:
            mismatches += 1
            print(
                f"\nWARNING: draft mismatch at context_len={base_sample['context_len']}"
            )

    if mismatches == 0:
        print("\nCorrectness: all sampled drafts match between branches.")
    else:
        print(f"\nCorrectness: {mismatches} draft mismatches detected.")


def load_report(path: str | Path) -> BenchmarkReport:
    with Path(path).open(encoding="utf-8") as f:
        data = json.load(f)
    data["results"] = [ContextResult(**row) for row in data["results"]]
    return BenchmarkReport(**data)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark SuffixTree.speculate suffix matching.",
    )
    parser.add_argument("--label", type=str, default="", help="Report label")
    parser.add_argument("--output", type=str, default="", help="JSON output path")
    parser.add_argument(
        "--compare-with",
        type=str,
        default="",
        help="Path to baseline JSON report for side-by-side comparison",
    )
    parser.add_argument(
        "--compare-only",
        nargs=2,
        metavar=("BASELINE_JSON", "OPTIMIZED_JSON"),
        help="Compare two saved JSON reports",
    )
    parser.add_argument(
        "--mode",
        choices=["random", "high_match"],
        default="high_match",
        help="Context sampling mode (high_match exercises many suffix lengths)",
    )
    parser.add_argument(
        "--truncate-to-depth",
        action="store_true",
        help="Truncate context to max_depth before speculate (matches cache.py)",
    )
    parser.add_argument("--max-depth", type=int, default=64)
    parser.add_argument("--num-sequences", type=int, default=256)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--vocab-size", type=int, default=32000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-spec-tokens", type=int, default=64)
    parser.add_argument("--max-spec-factor", type=float, default=1.0)
    parser.add_argument("--min-token-prob", type=float, default=0.1)
    parser.add_argument("--use-tree-spec", action="store_true")
    parser.add_argument("--warmup-iters", type=int, default=100)
    parser.add_argument("--num-iters", type=int, default=2000)
    parser.add_argument(
        "--context-lengths",
        type=int,
        nargs="+",
        default=[32, 64, 128, 256, 512, 1024, 2048],
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.compare_only:
        baseline_path, optimized_path = args.compare_only
        baseline = load_report(baseline_path)
        optimized = load_report(optimized_path)
        compare_reports(baseline, optimized)
        return 0

    report = run_benchmark(args)
    print_report(report)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(asdict(report), f, indent=2)
        print(f"\nSaved report to {out_path}")

    if args.compare_with:
        baseline = load_report(args.compare_with)
        compare_reports(baseline, report)

    return 0


if __name__ == "__main__":
    sys.exit(main())
