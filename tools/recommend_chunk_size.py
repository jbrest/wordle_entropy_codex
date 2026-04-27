#!/usr/bin/env python3
"""
Recommend GPU chunk size from run checkpoint telemetry.

This utility is intentionally lightweight and offline:
- reads one checkpoint JSON,
- estimates fixed + per-task chunk cost from observed averages,
- prints a chunk-size sweep and a recommended value.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _avg(total: float | int | None, samples: int | None) -> float | None:
    if total is None or samples is None or samples <= 0:
        return None
    return float(total) / float(samples)


def _fmt_ms(ms: float) -> str:
    return f"{ms:,.1f} ms"


def _fmt_rate(rate: float) -> str:
    return f"{rate:,.0f}/s"


def _estimate_model(ckpt: dict) -> tuple[float, float]:
    chunk_tasks = int(ckpt["chunk_tasks"])
    avg_chunk_ms = _avg(ckpt.get("cpu_loop_ms_total"), ckpt.get("cpu_loop_samples"))
    if avg_chunk_ms is None:
        baseline = ckpt.get("baseline_chunk_ms")
        if baseline is None:
            raise ValueError("Checkpoint has no timing averages or baseline_chunk_ms.")
        avg_chunk_ms = float(baseline)

    # Fixed overhead proxy. If unavailable, use conservative small fixed cost.
    avg_overhead_ms = _avg(
        ckpt.get("cpu_overhead_ms_total"),
        ckpt.get("cpu_overhead_samples"),
    )
    if avg_overhead_ms is None:
        avg_overhead_ms = _avg(
            ckpt.get("dispatch_latency_ms_total"),
            ckpt.get("dispatch_latency_samples"),
        )
    if avg_overhead_ms is None:
        avg_overhead_ms = 3.0

    fixed_ms = max(0.0, float(avg_overhead_ms))
    per_task_ms = max(1e-12, (float(avg_chunk_ms) - fixed_ms) / float(chunk_tasks))
    return fixed_ms, per_task_ms


def _predict(chunk_tasks: int, fixed_ms: float, per_task_ms: float) -> tuple[float, float]:
    chunk_ms = fixed_ms + (per_task_ms * float(chunk_tasks))
    rate = float(chunk_tasks) / max(chunk_ms / 1000.0, 1e-12)
    return chunk_ms, rate


def main() -> int:
    parser = argparse.ArgumentParser(description="Recommend chunk size from checkpoint telemetry.")
    parser.add_argument(
        "--checkpoint",
        default=".gpu_codex_mode3_hybrid_t-1.checkpoint.json",
        help="Checkpoint JSON path.",
    )
    parser.add_argument(
        "--append-capacity",
        type=int,
        default=None,
        help="Append capacity used by the run. If omitted, defaults to current chunk_tasks.",
    )
    parser.add_argument(
        "--target-min-ms",
        type=float,
        default=2500.0,
        help="Preferred minimum chunk duration.",
    )
    parser.add_argument(
        "--target-max-ms",
        type=float,
        default=4500.0,
        help="Preferred maximum chunk duration.",
    )
    args = parser.parse_args()

    path = Path(args.checkpoint)
    if not path.exists():
        raise SystemExit(f"checkpoint not found: {path}")

    with open(path, "r", encoding="utf-8") as handle:
        ckpt = json.load(handle)

    if "chunk_tasks" not in ckpt:
        raise SystemExit("checkpoint is missing chunk_tasks")

    current_chunk = int(ckpt["chunk_tasks"])
    append_capacity = int(args.append_capacity) if args.append_capacity is not None else current_chunk
    safe_max = append_capacity
    fixed_ms, per_task_ms = _estimate_model(ckpt)

    factors = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
    candidates = sorted(
        {
            max(1, int(current_chunk * f))
            for f in factors
        }
        | {safe_max}
    )
    candidates = [c for c in candidates if c <= safe_max]

    print(f"Checkpoint: {path}")
    print(f"dispatch_mode={ckpt.get('dispatch_mode')} floor_source_mode={ckpt.get('floor_source_mode')}")
    print(f"Current chunk_tasks: {current_chunk:,}")
    print(f"Append capacity: {append_capacity:,}")
    print("")
    print("Safety:")
    print("- With current kernels, each task can emit at most one candidate.")
    print("- Therefore strict no-overflow bound is: chunk_tasks <= append_capacity.")
    print(f"- Safe max chunk_tasks under this rule: {safe_max:,}")
    print("")

    print("Model (from observed runtime):")
    print(f"- Fixed overhead/chunk: {_fmt_ms(fixed_ms)}")
    print(f"- Per-task time: {per_task_ms * 1_000_000:.6f} us")
    print("")

    print("Sweep:")
    print("chunk_tasks    pred_chunk_ms    pred_rate")
    best = None
    best_score = -1.0
    for c in candidates:
        chunk_ms, rate = _predict(c, fixed_ms, per_task_ms)
        print(f"{c:>11,}    {chunk_ms:>12,.1f}    {rate:>9,.0f}/s")
        in_window = args.target_min_ms <= chunk_ms <= args.target_max_ms
        score = rate if in_window else rate * 0.97
        if score > best_score:
            best_score = score
            best = (c, chunk_ms, rate, in_window)

    assert best is not None
    c, chunk_ms, rate, in_window = best
    print("")
    print("Recommendation:")
    print(f"- chunk_tasks: {c:,}")
    print(f"- predicted chunk time: {_fmt_ms(chunk_ms)}")
    print(f"- predicted throughput: {_fmt_rate(rate)}")
    if not in_window:
        print(
            f"- note: outside target window [{args.target_min_ms:.0f}, {args.target_max_ms:.0f}] ms; "
            "picked for throughput."
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
