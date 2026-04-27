#!/usr/bin/env python3
"""
Run live timed GPU probes across chunk sizes and report observed throughput.

This tool launches short mode-3 runs (hybrid dispatch) with separate checkpoints,
waits for a fixed duration, then inspects checkpoint metrics to compare configs.
"""

from __future__ import annotations

import argparse
import json
import math
import signal
import subprocess
import sys
import time
from pathlib import Path


def _covered_tasks(ckpt: dict) -> int:
    total = int(ckpt.get("total_tasks", 0))
    dispatch_mode = ckpt.get("dispatch_mode")
    if dispatch_mode == "hybrid":
        processed = int(ckpt.get("next_task_start", 0))
        pruned = int(ckpt.get("scheduler_pruned_total", 0))
        return int(min(total, processed + pruned))
    return int(min(total, ckpt.get("next_task_start", 0)))


def _fmt_rate(v: float) -> str:
    return f"{v:,.0f}/s"


def _run_probe(
    *,
    repo_root: Path,
    python_bin: Path,
    chunk_tasks: int,
    append_capacity: int,
    seconds: int,
    dispatch_mode: str,
    floor_source_mode: str,
    answers_file: str | None,
    allowed_file: str | None,
    wait_for_first_checkpoint: bool,
    first_checkpoint_timeout_s: int,
) -> dict:
    stamp = int(time.time())
    ckpt = repo_root / f".chunk_sweep_mode3_{chunk_tasks}_{append_capacity}_{stamp}.checkpoint.json"
    cmd = [
        str(python_bin),
        "wordle_entropy_gpu_codex.py",
        "--mode",
        "3",
        "--dispatch-mode",
        dispatch_mode,
        "--floor-source-mode",
        floor_source_mode,
        "--resume",
        "new",
        "--progress",
        "off",
        "--chunk-tasks",
        str(chunk_tasks),
        "--append-capacity",
        str(append_capacity),
        "--checkpoint-file",
        str(ckpt),
    ]
    if answers_file is not None:
        cmd.extend(["--answers-file", answers_file])
    if allowed_file is not None:
        cmd.extend(["--allowed-file", allowed_file])

    start = time.time()
    proc = subprocess.Popen(
        cmd,
        cwd=str(repo_root),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )

    timed_out = False
    checkpoint_seen = False
    stderr_tail = ""
    try:
        probe_deadline = start + float(seconds)
        first_ckpt_deadline = start + float(first_checkpoint_timeout_s)
        while True:
            rc = proc.poll()
            now = time.time()
            if rc is not None:
                _, stderr = proc.communicate()
                stderr_tail = (stderr or "")[-800:]
                break

            if ckpt.exists():
                checkpoint_seen = True

            if wait_for_first_checkpoint and not checkpoint_seen:
                if now >= first_ckpt_deadline:
                    timed_out = True
                    proc.send_signal(signal.SIGTERM)
                    try:
                        _, stderr = proc.communicate(timeout=20)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        _, stderr = proc.communicate()
                    stderr_tail = (stderr or "")[-800:]
                    break
            else:
                if now >= probe_deadline:
                    timed_out = True
                    proc.send_signal(signal.SIGTERM)
                    try:
                        _, stderr = proc.communicate(timeout=20)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        _, stderr = proc.communicate()
                    stderr_tail = (stderr or "")[-800:]
                    break
            time.sleep(0.5)
    except subprocess.TimeoutExpired:
        timed_out = True
        proc.send_signal(signal.SIGTERM)
        try:
            _, stderr = proc.communicate(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            _, stderr = proc.communicate()
        stderr_tail = (stderr or "")[-800:]
    else:
        stderr_tail = (stderr or "")[-800:]
    wall = max(0.0, time.time() - start)

    result: dict = {
        "chunk_tasks": chunk_tasks,
        "append_capacity": append_capacity,
        "wall_s": wall,
        "timed_out": timed_out,
        "checkpoint_seen": checkpoint_seen,
        "returncode": proc.returncode,
        "checkpoint_file": str(ckpt),
    }

    if ckpt.exists():
        with open(ckpt, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        elapsed = float(data.get("elapsed_s", 0.0))
        covered = _covered_tasks(data)
        rate = covered / max(elapsed, 1e-9)
        result.update(
            {
                "elapsed_s": elapsed,
                "covered_tasks": covered,
                "rate_tasks_s": rate,
                "completed": bool(data.get("completed", False)),
            }
        )
    else:
        result["error"] = "checkpoint not written"

    if stderr_tail:
        result["stderr_tail"] = stderr_tail
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Live GPU chunk-size sweep (mode 3 hybrid).")
    parser.add_argument(
        "--chunk-tasks",
        nargs="+",
        type=int,
        required=True,
        help="Chunk sizes to probe (e.g. 2000000 2500000 3000000).",
    )
    parser.add_argument(
        "--append-capacity-scale",
        type=float,
        default=1.0,
        help="append_capacity = ceil(chunk_tasks * scale). Must be >= 1.0.",
    )
    parser.add_argument(
        "--seconds",
        type=int,
        default=180,
        help="Probe duration per chunk size.",
    )
    parser.add_argument(
        "--wait-for-first-checkpoint",
        action="store_true",
        help="Do not start probe timer until the first checkpoint exists.",
    )
    parser.add_argument(
        "--first-checkpoint-timeout",
        type=int,
        default=900,
        help="Max seconds to wait for first checkpoint when --wait-for-first-checkpoint is set.",
    )
    parser.add_argument(
        "--dispatch-mode",
        choices=("hybrid", "geometric"),
        default="hybrid",
        help="Dispatch mode for probes.",
    )
    parser.add_argument(
        "--floor-source-mode",
        choices=("t", "t-1"),
        default="t-1",
        help="Floor source mode (hybrid only).",
    )
    parser.add_argument(
        "--answers-file",
        default=None,
        help="Optional answers list path.",
    )
    parser.add_argument(
        "--allowed-file",
        default=None,
        help="Optional allowed list path.",
    )
    parser.add_argument(
        "--python-bin",
        default=None,
        help="Python interpreter to use (default: current interpreter).",
    )
    args = parser.parse_args()

    if args.append_capacity_scale < 1.0:
        raise SystemExit("--append-capacity-scale must be >= 1.0")

    root = Path(__file__).resolve().parent.parent
    if args.python_bin is None:
        py = Path(sys.executable)
    else:
        py_arg = Path(args.python_bin)
        py = (root / py_arg).resolve() if not py_arg.is_absolute() else py_arg
    if not py.exists():
        raise SystemExit(f"python binary not found: {py}")

    rows: list[dict] = []
    for c in args.chunk_tasks:
        cap = int(math.ceil(c * args.append_capacity_scale))
        row = _run_probe(
            repo_root=root,
            python_bin=py,
            chunk_tasks=c,
            append_capacity=cap,
            seconds=args.seconds,
            dispatch_mode=args.dispatch_mode,
            floor_source_mode=args.floor_source_mode,
            answers_file=args.answers_file,
            allowed_file=args.allowed_file,
            wait_for_first_checkpoint=args.wait_for_first_checkpoint,
            first_checkpoint_timeout_s=args.first_checkpoint_timeout,
        )
        rows.append(row)

    print("chunk_tasks  append_cap  elapsed_s  covered_tasks       rate        status")
    best = None
    for r in rows:
        elapsed = float(r.get("elapsed_s", 0.0))
        covered = int(r.get("covered_tasks", 0))
        rate = float(r.get("rate_tasks_s", 0.0))
        status = "ok"
        rc = int(r.get("returncode", 0))
        timed = bool(r.get("timed_out", False))
        if timed and covered > 0 and elapsed > 0.0 and rc in (-15, -2, 130):
            # Expected timeout stop via signal.
            status = "ok(timed)"
        elif rc in (0, 130):
            status = "ok"
        else:
            status = f"rc={rc}"
        if "error" in r:
            if status.startswith("ok"):
                # Keep successful classification when metrics exist despite
                # missing/late checkpoint in edge cases.
                status = status
            else:
                status = f"{r['error']} (rc={r.get('returncode')})"
        print(
            f"{r['chunk_tasks']:>10,}  {r['append_capacity']:>10,}  "
            f"{elapsed:>8.1f}  {covered:>12,}  {_fmt_rate(rate):>11}  {status}"
        )
        if status.startswith("ok") and (best is None or rate > best["rate_tasks_s"]):
            best = r

    if best is not None:
        print("")
        print(
            f"Best observed: chunk_tasks={best['chunk_tasks']:,} "
            f"append_capacity={best['append_capacity']:,} "
            f"rate={_fmt_rate(best['rate_tasks_s'])}"
        )
    else:
        print("")
        print("No successful probe found.")
        print("")
        print("Failure details:")
        for r in rows:
            print(
                f"- chunk_tasks={r['chunk_tasks']:,}, rc={r.get('returncode')}, "
                f"timed_out={r.get('timed_out')}"
            )
            if "stderr_tail" in r and r["stderr_tail"].strip():
                print("  stderr tail:")
                for line in r["stderr_tail"].strip().splitlines()[-6:]:
                    print(f"    {line}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
