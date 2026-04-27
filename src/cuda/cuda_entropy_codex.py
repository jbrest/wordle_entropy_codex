"""
cuda_entropy_codex.py

Codex CUDA wrapper for GPU-native two-guess and three-guess search.
"""

import ctypes
import hashlib
import heapq
import json
import math
import os
import shutil
import subprocess
import time
import textwrap
from pathlib import Path

import numpy as np
import torch

CUDA_DIR = Path(__file__).parent
KERNEL_SOURCE = CUDA_DIR / "batched_entropy_codex.cu"
KERNEL_LIB = CUDA_DIR / "batched_entropy_codex.so"
BLOCK_THREADS = 128
CHECKPOINT_SCHEMA_VERSION = 4
BASELINE_WARMUP_CHUNKS = 3
# Conservative prune-floor safety margin for float32 + fast-math GPU scoring.
GPU_FLOOR_MARGIN_Q = 2000

_cuda_lib = None


def _entropy_q_to_bits(entropy_q: int | float | np.integer | np.floating) -> float:
    return float(entropy_q) / 1_000_000.0


def _entropy_bits_to_q(entropy_bits: float) -> int:
    return int(round(float(entropy_bits) * 1_000_000.0))


def _prune_floor_q_from_bits(entropy_bits: float) -> int:
    return _entropy_bits_to_q(entropy_bits) - GPU_FLOOR_MARGIN_Q


def _restore_heap_bits(entries, precision: str | None, expected_len: int) -> list[tuple[float, ...]]:
    restored: list[tuple[float, ...]] = []
    for raw_entry in entries or []:
        if len(raw_entry) != expected_len:
            continue
        score = raw_entry[0]
        if precision == "bits":
            score_bits = float(score)
        else:
            score_bits = _entropy_q_to_bits(score)
        restored.append((score_bits, *[int(v) for v in raw_entry[1:]]))
    return restored


def _three_guess_entropy_exact_bits(matrix_u8_cpu: np.ndarray, i_idx: int, j_idx: int, k_idx: int) -> float:
    codes = (
        matrix_u8_cpu[i_idx].astype(np.int32) * 243 * 243 +
        matrix_u8_cpu[j_idx].astype(np.int32) * 243 +
        matrix_u8_cpu[k_idx].astype(np.int32)
    )
    _, counts = np.unique(codes, return_counts=True)
    probs = counts.astype(np.float64, copy=False) / float(matrix_u8_cpu.shape[1])
    return float(-np.sum(probs * np.log2(probs)))


def _fmt_dhhmm(seconds: float) -> str:
    seconds = max(0, int(seconds))
    days = seconds // 86400
    rem = seconds % 86400
    hours = rem // 3600
    minutes = (rem % 3600) // 60
    return f"{days:02d}:{hours:02d}:{minutes:02d}"


def _fmt_hhmmss(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    hours = seconds // 3600
    rem = seconds % 3600
    minutes = rem // 60
    secs = rem % 60
    return f"{hours}:{minutes:02d}:{secs:02d}"


def _fmt_signed_dhhmm(seconds: float) -> str:
    sign = "-" if seconds < 0 else "+"
    return f"{sign}{_fmt_dhhmm(abs(seconds))}"


def _fmt_adaptive_duration(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    if seconds < 1.0:
        return f"{seconds * 1000.0:.1f} ms"
    if seconds < 60.0:
        return f"{seconds:.1f} s"
    if seconds < 3600.0:
        mm = int(seconds // 60.0)
        ss = int(seconds % 60.0)
        return f"{mm}:{ss:02d}"
    hh = int(seconds // 3600.0)
    mm = int((seconds % 3600.0) // 60.0)
    return f"{hh}:{mm:02d}"


def _fmt_adaptive_duration_labeled(seconds: float) -> str:
    base = _fmt_adaptive_duration(seconds)
    if base.endswith(" ms") or base.endswith(" s"):
        return base
    if seconds >= 3600.0:
        return f"{base} h"
    if seconds >= 60.0:
        return f"{base} m"
    return base


def _header_box(title: str, lines: list[str]) -> list[str]:
    inner_w = max(len(title), *(len(str(line)) for line in lines))
    sep = "+" + "-" * (inner_w + 2) + "+"
    out = [sep, f"| {title:^{inner_w}} |", sep]
    for line in lines:
        out.append(f"| {str(line):<{inner_w}} |")
    out.append(sep)
    return out


def _emit_progress(
    progress_mode: str,
    title: str,
    chunk_idx: int,
    n_chunks: int,
    n_chunks_original: int | None,
    pct: float,
    floor_bits: float,
    best_bits: float,
    top_k: int,
    candidate_n: int,
    full_prune_blocks: int,
    blocks_in_chunk: int,
    full_prune_pct: float,
    cumulative_full_prune_blocks: int | None,
    cumulative_blocks_considered: int | None,
    pruned_threads: int,
    active_threads: int,
    prune_thread_pct: float,
    cumulative_active_threads: int | None,
    chunk_ms: float,
    start_time: float,
    launched_tasks: int,
    launched_in_chunk: int,
    total_tasks: int,
    baseline_launch_rate: float | None,
    cumulative_pruned_threads: int,
    precompute_note: str | None = None,
    prune_count_line: str | None = None,
    queue_wait_line: str | None = None,
    show_pruning_line: bool = True,
    show_prune_n3_line: bool = True,
    prune_n3_label: str = "Prune N^3",
    chunking_label: str | None = None,
    pruning_floor_mode: str | None = None,
    prune_current_considered: int | None = None,
    cumulative_prune_considered: int | None = None,
    prune_tail_current: int | None = None,
    prune_tail_cumulative: int | None = None,
    prune_singleton_current: int | None = None,
    prune_singleton_cumulative: int | None = None,
    last_elevated_chunk_idx: int | None = None,
    last_global_max_chunk_idx: int | None = None,
    n_answers: int | None = None,
    answer_best_bits: float | None = None,
    answer_floor_bits: float | None = None,
):
    if progress_mode == "off":
        return

    # Auto-fallback: when terminal is too narrow, skip dashboard tables.
    # This keeps output readable in small tmux panes.
    min_dashboard_cols = 96
    if progress_mode == "dashboard":
        term_cols = shutil.get_terminal_size(fallback=(120, 30)).columns
        if term_cols < min_dashboard_cols:
            if not getattr(_emit_progress, "_narrow_warned", False):
                print(
                    f"Dashboard disabled: terminal width {term_cols} < {min_dashboard_cols}; "
                    "falling back to compact progress output.",
                    flush=True,
                )
                setattr(_emit_progress, "_narrow_warned", True)
            progress_mode = "line"
        else:
            setattr(_emit_progress, "_narrow_warned", False)

    elapsed_s = max(0.0, time.perf_counter() - start_time)
    done = max(1, chunk_idx)
    avg_chunk_s = elapsed_s / done
    rem_chunks = max(0, n_chunks - chunk_idx)
    eta_s = rem_chunks * avg_chunk_s
    ett_s = elapsed_s + eta_s
    chunk_s = max(chunk_ms / 1000.0, 1e-9)
    cur_rate = int(round(launched_in_chunk / chunk_s))
    avg_rate = int(round(launched_tasks / max(elapsed_s, 1e-9)))

    def _compact(v: int | float) -> str:
        fv = float(v)
        for suffix, scale in (("T", 1e12), ("B", 1e9), ("M", 1e6), ("k", 1e3)):
            if fv >= scale:
                return f"{fv/scale:.2f}{suffix}"
        return f"{int(round(fv)):,}"

    def _ratio_plain(num: int, den: int, *, compact: bool) -> str:
        if den <= 0:
            return "N/A"
        left = _compact(num) if compact else f"{int(num):,}"
        right = _compact(den) if compact else f"{int(den):,}"
        return f"{left}/{right} {100.0 * num / max(den, 1):4.1f}%"

    def _fmt_rate(rate: float | int | None, warming: bool = False) -> str:
        if warming:
            return "warming"
        if rate is None or rate <= 0:
            return "N/A"
        return f"{float(rate)/1000.0:.1f}k"

    baseline_line = "Baseline:   N/A"
    baseline_ett_s = None
    baseline_eta_s = None
    if baseline_launch_rate is not None and baseline_launch_rate > 0:
        baseline_ett_s = total_tasks / baseline_launch_rate
        baseline_eta_s = max(0.0, baseline_ett_s - elapsed_s)
        speedup = baseline_ett_s / max(ett_s, 1e-9)
        baseline_line = (
            f"Baseline:   ETT@warmup-rate {_fmt_dhhmm(baseline_ett_s)} "
            f"| speedup x{speedup:.2f}"
        )

    if progress_mode == "dashboard":
        print("\033[2J\033[H", end="")

        # ── helpers ────────────────────────────────────────────────────
        def _compact_same(num: int | float, den: int | float):
            fv = float(max(abs(num), abs(den)))
            for suffix, scale in (("T", 1e12), ("B", 1e9), ("M", 1e6), ("k", 1e3)):
                if fv >= scale:
                    return f"{float(num)/scale:.2f}{suffix}", f"{float(den)/scale:.2f}{suffix}"
            return f"{int(num)}", f"{int(den)}"

        def _prune_cell(num: int | float, den: int | float) -> str:
            if den <= 0:
                return "N/A"
            n_s, d_s = _compact_same(num, den)
            pct = 100.0 * num / den
            return f"{n_s}/{d_s} {f'{pct:.1f}%':>5}"

        avg_chunk_ms = avg_chunk_s * 1000.0

        # ── Header ─────────────────────────────────────────────────────
        max_entropy = math.log2(n_answers) if n_answers and n_answers > 1 else None
        header_info_parts = []
        if n_answers is not None:
            max_e_str = f"{max_entropy:.4f}" if max_entropy is not None else "N/A"
            header_info_parts.append(
                f"answers: {n_answers:,} | theoretical max entropy {max_e_str}"
            )
        if chunking_label is not None:
            mode_str = chunking_label
            if pruning_floor_mode is not None:
                mode_str += f" | Pruning floor: {pruning_floor_mode}"
            header_info_parts.append(mode_str)
        for line in _header_box(title, header_info_parts):
            print(line)
        print("")

        # ── Progress ───────────────────────────────────────────────────
        n_total = n_chunks_original if n_chunks_original is not None else n_chunks
        done_total_str = f"{chunk_idx:,}/{n_total:,}"
        done_revised_str = f"{chunk_idx:,}/{n_chunks:,}"
        pct_total_str = f"{100.0 * chunk_idx / max(n_total, 1):4.1f}%"
        pct_revised_str = f"{100.0 * chunk_idx / max(n_chunks, 1):4.1f}%"
        prog_rows = [
            ("Chunks", done_total_str, done_revised_str),
            ("%", pct_total_str, pct_revised_str),
        ]
        prog_widths = (13, 19, 19)
        prog_headers = ("Progress", "Done / Total", "Done / Revised")
        prog_aligns = ("left", "right", "right")
        sep_prog = "+" + "+".join("-" * (w + 2) for w in prog_widths) + "+"
        print("Progress")
        print(sep_prog)
        print("| " + " | ".join(f"{h:^{w}}" for h, w in zip(prog_headers, prog_widths)) + " |")
        print(sep_prog)
        for r in prog_rows:
            print(
                "| " + " | ".join(
                    f"{str(v):<{w}}" if a == "left" else f"{str(v):>{w}}"
                    for v, w, a in zip(r, prog_widths, prog_aligns)
                ) + " |"
            )
        print(sep_prog)

        # ── Pruning ────────────────────────────────────────────────────
        current_considered = int(prune_current_considered) if prune_current_considered is not None else int(active_threads)
        cumulative_considered_for_prune = (
            int(cumulative_prune_considered)
            if cumulative_prune_considered is not None else
            int(cumulative_active_threads if cumulative_active_threads is not None else current_considered)
        )

        # Build rows data for per-column numerator alignment
        if (
            prune_tail_current is not None and
            prune_tail_cumulative is not None and
            prune_singleton_current is not None and
            prune_singleton_cumulative is not None
        ):
            prune_rows_data = [
                (prune_tail_current, current_considered, prune_tail_cumulative, cumulative_considered_for_prune, prune_tail_cumulative, total_tasks),
                (prune_singleton_current, current_considered, prune_singleton_cumulative, cumulative_considered_for_prune, prune_singleton_cumulative, total_tasks),
                (pruned_threads, current_considered, cumulative_pruned_threads, cumulative_considered_for_prune, cumulative_pruned_threads, total_tasks),
            ]
            prune_labels = ["Tail prune", "Singleton", "Total triples"]
        else:
            prune_rows_data = [
                (pruned_threads, current_considered, cumulative_pruned_threads, cumulative_considered_for_prune, cumulative_pruned_threads, total_tasks),
            ]
            prune_labels = ["Total triples"]

        # Compute per-column numerator strings for alignment
        col_num_strs = [[], [], []]
        col_den_strs = [[], [], []]
        col_pcts = [[], [], []]
        for cur_n, cur_d, ccon_n, ccon_d, ctot_n, ctot_d in prune_rows_data:
            for col_i, (num, den) in enumerate([(cur_n, cur_d), (ccon_n, ccon_d), (ctot_n, ctot_d)]):
                if den <= 0:
                    col_num_strs[col_i].append(None)
                    col_den_strs[col_i].append(None)
                    col_pcts[col_i].append(None)
                else:
                    n_s, d_s = _compact_same(num, den)
                    col_num_strs[col_i].append(n_s)
                    col_den_strs[col_i].append(d_s)
                    col_pcts[col_i].append(100.0 * num / den)
        col_max_w = [
            max((len(s) for s in col_num_strs[ci] if s is not None), default=3)
            for ci in range(3)
        ]

        prune_widths = (13, 20, 23, 21)
        prune_headers_row = ("Rule", "Current (considered)", "Cumulative (considered)", "Cumulative (total)")
        sep_prune = "+" + "+".join("-" * (w + 2) for w in prune_widths) + "+"
        print("")
        print("Pruning")
        print(sep_prune)
        print("| " + " | ".join(f"{h:^{w}}" for h, w in zip(prune_headers_row, prune_widths)) + " |")
        print(sep_prune)
        for row_i, (label, row_d) in enumerate(zip(prune_labels, prune_rows_data)):
            cells = [label]
            for col_i in range(3):
                n_s = col_num_strs[col_i][row_i]
                d_s = col_den_strs[col_i][row_i]
                pct = col_pcts[col_i][row_i]
                num_w = col_max_w[col_i]
                if n_s is None:
                    cells.append("N/A")
                else:
                    cells.append(f"{n_s:>{num_w}}/{d_s} {f'{pct:.1f}%':>5}")
            print(
                "| " + " | ".join(
                    f"{str(v):<{w}}" if a == "left" else f"{str(v):>{w}}"
                    for v, w, a in zip(cells, prune_widths, ("left", "right", "right", "right"))
                ) + " |"
            )
        print(sep_prune)

        # ── Floor ──────────────────────────────────────────────────────
        best_s = f"{best_bits:.4f}" if best_bits >= 0.0 else "N/A"
        gate_s = f"{floor_bits:.4f}" if floor_bits >= 0.0 else "N/A"
        ans_best_s = f"{answer_best_bits:.4f}" if answer_best_bits is not None and answer_best_bits >= 0.0 else "N/A"
        ans_gate_s = f"{answer_floor_bits:.4f}" if answer_floor_bits is not None and answer_floor_bits >= 0.0 else "N/A"
        floor_rows = [
            ("Global", best_s, gate_s, "N/A", "N/A"),
            ("+++", ans_best_s, ans_gate_s, "N/A", "N/A"),
        ]
        floor_widths = (6, 7, 7, 16, 16)
        floor_headers_row = ("Heap", "Top", "Bottom", "Last Promote", "Last Top Promote")
        sep_floor = "+" + "+".join("-" * (w + 2) for w in floor_widths) + "+"
        print("")
        print("Floor")
        print(sep_floor)
        print("| " + " | ".join(f"{h:^{w}}" for h, w in zip(floor_headers_row, floor_widths)) + " |")
        print(sep_floor)
        for r in floor_rows:
            print(
                "| " + " | ".join(
                    f"{str(v):<{w}}" if a == "left" else f"{str(v):>{w}}"
                    for v, w, a in zip(r, floor_widths, ("left", "right", "right", "right", "right"))
                ) + " |"
            )
        print(sep_floor)

        # ── Timing ─────────────────────────────────────────────────────
        speed_model = float(avg_rate) if avg_rate > 0 else None
        launched_done = float(max(0, launched_tasks))
        realized_total_actual = max(launched_done, float(total_tasks - cumulative_pruned_threads))
        if speed_model is not None:
            eta_todate_s = max(0.0, realized_total_actual - launched_done) / speed_model
            ett_todate_s = elapsed_s + eta_todate_s
        else:
            eta_todate_s = None
            ett_todate_s = None

        if baseline_ett_s is not None and baseline_eta_s is not None:
            original_eta = _fmt_dhhmm(baseline_eta_s)
            original_ett = _fmt_dhhmm(baseline_ett_s)
            gains_delta_s = (ett_todate_s - baseline_ett_s) if ett_todate_s is not None else None
            gains_delta_pct = (
                100.0 * gains_delta_s / max(baseline_ett_s, 1e-9)
                if gains_delta_s is not None else None
            )
        else:
            original_eta = "N/A"
            original_ett = "N/A"
            gains_delta_s = None
            gains_delta_pct = None
        gains_delta_abs = _fmt_signed_dhhmm(gains_delta_s) if gains_delta_s is not None else "N/A"
        gains_delta_pct_s = f"{gains_delta_pct:+.1f}%" if gains_delta_pct is not None else "N/A"

        if (
            cumulative_prune_considered is not None and
            cumulative_prune_considered > 0 and
            speed_model is not None
        ):
            prune_rate = cumulative_pruned_threads / max(cumulative_prune_considered, 1)
            prune_rate = max(0.0, min(prune_rate, 0.999999))
            est_total_actual = max(launched_done, total_tasks * (1.0 - prune_rate))
            rem_actual = max(0.0, est_total_actual - launched_done)
            eta_prune_s = rem_actual / speed_model
            ett_prune_s = elapsed_s + eta_prune_s
            if baseline_ett_s is not None:
                proj_delta_s = ett_prune_s - baseline_ett_s
                proj_delta_pct = 100.0 * proj_delta_s / max(baseline_ett_s, 1e-9)
                proj_delta_abs = _fmt_signed_dhhmm(proj_delta_s)
                proj_delta_pct_s = f"{proj_delta_pct:+.1f}%"
            else:
                proj_delta_abs = "N/A"
                proj_delta_pct_s = "N/A"
            proj_eta_str = _fmt_dhhmm(eta_prune_s)
            proj_ett_str = _fmt_dhhmm(ett_prune_s)
            proj_rate = _fmt_rate(speed_model)
        else:
            proj_delta_abs = "N/A"
            proj_delta_pct_s = "N/A"
            proj_eta_str = "N/A"
            proj_ett_str = "N/A"
            proj_rate = _fmt_rate(speed_model, warming=True)

        timing_rows = [
            (
                "Original",
                _fmt_dhhmm(elapsed_s),
                original_eta,
                original_ett,
                _fmt_rate(baseline_launch_rate, warming=(baseline_ett_s is None)),
                "",
                "",
            ),
            (
                "To Date",
                _fmt_dhhmm(elapsed_s),
                _fmt_dhhmm(eta_todate_s) if eta_todate_s is not None else "N/A",
                _fmt_dhhmm(ett_todate_s) if ett_todate_s is not None else "N/A",
                _fmt_rate(avg_rate),
                gains_delta_abs,
                gains_delta_pct_s,
            ),
            (
                "Projected",
                _fmt_dhhmm(elapsed_s),
                proj_eta_str,
                proj_ett_str,
                proj_rate,
                proj_delta_abs,
                proj_delta_pct_s,
            ),
        ]
        timing_widths = (9, 8, 8, 8, 6, 9, 7)
        timing_headers_row = ("Track", "Elapsed", "ETA", "ETT", "Rate", "Delta", "Delta %")
        timing_aligns = ("left", "left", "left", "left", "left", "left", "right")
        sep_t = "+" + "+".join("-" * (w + 2) for w in timing_widths) + "+"
        print("")
        print("Timing")
        print(sep_t)
        print("| " + " | ".join(f"{h:^{w}}" for h, w in zip(timing_headers_row, timing_widths)) + " |")
        print(sep_t)
        for r in timing_rows:
            print(
                "| " + " | ".join(
                    f"{str(v):<{w}}" if a == "left" else f"{str(v):>{w}}"
                    for v, w, a in zip(r, timing_widths, timing_aligns)
                ) + " |"
            )
        print(sep_t)

        # ── Runtime ────────────────────────────────────────────────────
        warmup_rate_s = (
            _fmt_rate(baseline_launch_rate)
            if baseline_launch_rate is not None and baseline_launch_rate > 0
            else "warming"
        )
        rt_widths = (24, 45)
        sep_rtA = "+--------------------------+-----------------------------------------------+"
        sep_rtB = "+----------------+----------------+------------+----------------+----------+"

        print("")
        print("Runtime")
        print(sep_rtA)
        print(f"| {'Metric':<24} | {'Value':<45} |")
        print(sep_rtA)
        print(f"| {'Chunk time':<24} | {'cur ' + f'{chunk_ms:.1f} ms' + ' | avg ' + f'{avg_chunk_ms:.1f} ms':<45} |")
        print(f"| {'Rate (triples/sec)':<24} | {'warmup ' + warmup_rate_s + ' | all ' + _fmt_rate(avg_rate) + ' | cur ' + _fmt_rate(cur_rate):<45} |")

        if queue_wait_line:
            diag_labels = ("CPU loop", "GPU execute", "CPU build", "CPU overhead")
            parsed_metrics = []
            for line in queue_wait_line.splitlines():
                parts = [p.strip() for p in line.split("|")]
                if len(parts) >= 3 and parts[0].startswith("cur ") and parts[1].startswith("tot ") and parts[2].startswith("avg "):
                    parsed_metrics.append((parts[0][4:].strip(), parts[1][4:].strip(), parts[2][4:].strip()))
            if parsed_metrics:
                # Compute % Loop relative to CPU loop avg (first row)
                def _parse_ms(s: str) -> float | None:
                    try:
                        return float(s.replace(" ms", "").strip())
                    except (ValueError, AttributeError):
                        return None

                cpu_loop_avg_ms = _parse_ms(parsed_metrics[0][2]) if parsed_metrics else None

                print(sep_rtB)
                print(f"| {'Phase':<14} | {'Cur':<14} | {'Tot':<10} | {'Avg':<14} | {'% Loop':<8} |")
                print(sep_rtB)
                for idx, (cur_v, tot_v, avg_v) in enumerate(parsed_metrics):
                    label = diag_labels[idx] if idx < len(diag_labels) else f"Row {idx + 1}"
                    if cpu_loop_avg_ms is not None and cpu_loop_avg_ms > 0:
                        avg_ms = _parse_ms(avg_v)
                        if avg_ms is not None:
                            pct_loop = f"{avg_ms / cpu_loop_avg_ms * 100.0:.1f}%"
                        else:
                            pct_loop = "N/A"
                    else:
                        pct_loop = "N/A"
                    print(f"| {label:<14} | {cur_v:<14} | {tot_v:<10} | {avg_v:<14} | {pct_loop:>8} |")
                print(sep_rtB)
            else:
                print(sep_rtA)
        else:
            print(sep_rtA)

        print("", flush=True)
        return

    best_base = f"{best_bits:.4f}" if best_bits >= 0.0 else "N/A"
    gate_base = f"{floor_bits:.4f}" if floor_bits >= 0.0 else "N/A"
    if n_chunks_original is not None and n_chunks_original != n_chunks:
        eliminated_chunks = max(0, n_chunks_original - n_chunks)
        eliminated_pct = 100.0 * eliminated_chunks / max(1, n_chunks_original)
        base = (
            f"  Kernel chunks: {chunk_idx}/{n_chunks} ({pct:.6f}%) "
            f"(original {n_chunks_original}, eliminated {eliminated_pct:.3f}%) "
            f"max={best_base} gate#{top_k + 1}={gate_base} elevated={candidate_n:,} "
        )
    else:
        base = (
            f"  Kernel chunks: {chunk_idx}/{n_chunks} ({pct:.6f}%) "
            f"max={best_base} gate#{top_k + 1}={gate_base} elevated={candidate_n:,} "
        )
    if show_pruning_line:
        base += (
            f"full_prune_blocks={full_prune_blocks:,}/{blocks_in_chunk:,} "
            f"({full_prune_pct:.1f}%) pruned_threads={pruned_threads:,}/"
            f"{active_threads:,} ({prune_thread_pct:.3f}%) "
            f"prune_total={cumulative_pruned_threads:,}/{total_tasks:,} "
        )
    base += f"chunk_ms={chunk_ms:.1f}"
    print(base, flush=True)
    if prune_count_line:
        print(f"    {prune_count_line}", flush=True)
    if queue_wait_line:
        print(f"    {queue_wait_line}", flush=True)


def compile_cuda_kernel(force=False):
    if KERNEL_LIB.exists() and not force:
        if KERNEL_SOURCE.stat().st_mtime <= KERNEL_LIB.stat().st_mtime:
            print(f"CUDA kernel already compiled: {KERNEL_LIB}")
            return KERNEL_LIB

    print("Compiling CUDA kernel...")
    print(f"  Source: {KERNEL_SOURCE}")
    print(f"  Output: {KERNEL_LIB}")

    try:
        result = subprocess.run(
            ["nvcc", "--version"],
            capture_output=True,
            text=True,
            check=True,
        )
        print(f"  Using: {result.stdout.splitlines()[0]}")
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        raise RuntimeError(
            "nvcc not found. Please install CUDA toolkit:\n"
            "  sudo apt-get install cuda-toolkit-12-6"
        ) from e

    cmd = [
        "nvcc",
        "-shared",
        "-Xcompiler",
        "-fPIC",
        "-O3",
        "--use_fast_math",
        "-o",
        str(KERNEL_LIB),
        str(KERNEL_SOURCE),
    ]

    try:
        subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=True,
            cwd=str(CUDA_DIR),
        )
        print("  Compilation successful!")
        return KERNEL_LIB
    except subprocess.CalledProcessError as e:
        print("  Compilation failed!")
        print(f"  Command: {' '.join(cmd)}")
        if e.stdout:
            print(f"  stdout:\n{e.stdout}")
        if e.stderr:
            print(f"  stderr:\n{e.stderr}")
        raise RuntimeError("CUDA kernel compilation failed") from e


def load_cuda_kernel():
    global _cuda_lib

    if _cuda_lib is not None:
        return _cuda_lib

    # Always run staleness check so signature/source changes recompile
    # before loading an existing shared object.
    compile_cuda_kernel(force=False)

    try:
        _cuda_lib = ctypes.CDLL(str(KERNEL_LIB))

        _cuda_lib.launch_two_guess_search_codex.argtypes = [
            ctypes.c_void_p,  # d_matrix_u8
            ctypes.c_int,  # n_allowed
            ctypes.c_int,  # n_answers
            ctypes.c_void_p,  # d_sorted_indices
            ctypes.c_void_p,  # d_sorted_entropies
            ctypes.c_longlong,  # task_start
            ctypes.c_int,  # n_tasks
            ctypes.c_void_p,  # d_diag_offsets
            ctypes.c_int,  # n_diags
            ctypes.c_int,  # decode_mode (0=row, 1=antidiag)
            ctypes.c_void_p,  # d_floor_q
            ctypes.c_void_p,  # d_out_count
            ctypes.c_int,  # out_capacity
            ctypes.c_void_p,  # d_out_overflow_flag
            ctypes.c_void_p,  # d_out_overflow_dropped
            ctypes.c_void_p,  # d_out_full_prune_blocks
            ctypes.c_void_p,  # d_out_active_threads
            ctypes.c_void_p,  # d_out_bound_pass_threads
            ctypes.c_void_p,  # d_out_entropy_q
            ctypes.c_void_p,  # d_out_i
            ctypes.c_void_p,  # d_out_j
        ]
        _cuda_lib.launch_two_guess_search_codex.restype = None

        _cuda_lib.launch_three_guess_search_codex.argtypes = [
            ctypes.c_void_p,  # d_matrix_u8
            ctypes.c_int,  # n_allowed
            ctypes.c_int,  # n_answers
            ctypes.c_void_p,  # d_sorted_indices
            ctypes.c_void_p,  # d_sorted_entropies
            ctypes.c_longlong,  # task_start
            ctypes.c_int,  # n_tasks
            ctypes.c_void_p,  # d_floor_q
            ctypes.c_void_p,  # d_out_count
            ctypes.c_int,  # out_capacity
            ctypes.c_void_p,  # d_out_overflow_flag
            ctypes.c_void_p,  # d_out_overflow_dropped
            ctypes.c_void_p,  # d_out_full_prune_blocks
            ctypes.c_void_p,  # d_out_active_threads
            ctypes.c_void_p,  # d_out_bound_pass_threads
            ctypes.c_void_p,  # d_out_entropy_q
            ctypes.c_void_p,  # d_out_i
            ctypes.c_void_p,  # d_out_j
            ctypes.c_void_p,  # d_out_k
        ]
        _cuda_lib.launch_three_guess_search_codex.restype = None

        _cuda_lib.launch_three_guess_search_indexed_codex.argtypes = [
            ctypes.c_void_p,  # d_matrix_u8
            ctypes.c_int,  # n_allowed
            ctypes.c_int,  # n_answers
            ctypes.c_void_p,  # d_sorted_indices
            ctypes.c_void_p,  # d_task_i_sorted
            ctypes.c_void_p,  # d_task_j_sorted
            ctypes.c_void_p,  # d_task_k_sorted
            ctypes.c_int,  # n_tasks
            ctypes.c_void_p,  # d_floor_q
            ctypes.c_void_p,  # d_out_count
            ctypes.c_int,  # out_capacity
            ctypes.c_void_p,  # d_out_overflow_flag
            ctypes.c_void_p,  # d_out_overflow_dropped
            ctypes.c_void_p,  # d_out_full_prune_blocks
            ctypes.c_void_p,  # d_out_active_threads
            ctypes.c_void_p,  # d_out_bound_pass_threads
            ctypes.c_void_p,  # d_out_entropy_q
            ctypes.c_void_p,  # d_out_i
            ctypes.c_void_p,  # d_out_j
            ctypes.c_void_p,  # d_out_k
        ]
        _cuda_lib.launch_three_guess_search_indexed_codex.restype = None

        _cuda_lib.launch_compute_two_guess_entropy_q_codex.argtypes = [
            ctypes.c_void_p,  # d_matrix_u8
            ctypes.c_int,  # n_allowed
            ctypes.c_int,  # n_answers
            ctypes.c_void_p,  # d_sorted_indices
            ctypes.c_longlong,  # task_start
            ctypes.c_int,  # n_tasks
            ctypes.c_void_p,  # d_out_entropy_q
        ]
        _cuda_lib.launch_compute_two_guess_entropy_q_codex.restype = None
        print(f"Loaded CUDA kernel: {KERNEL_LIB}")
        return _cuda_lib
    except Exception as e:
        raise RuntimeError(f"Failed to load CUDA kernel library: {e}") from e


def build_antidiagonal_offsets(n_allowed: int) -> np.ndarray:
    """Prefix offsets for anti-diagonal enumeration of i<j pairs."""
    n_diags = 2 * n_allowed - 3
    offsets = np.zeros(n_diags + 1, dtype=np.int32)

    total = 0
    for d in range(n_diags):
        s = d + 1
        i_min = max(0, s - (n_allowed - 1))
        i_max = min(n_allowed - 2, (s - 1) // 2)
        length = max(0, i_max - i_min + 1)
        total += length
        offsets[d + 1] = total

    expected = n_allowed * (n_allowed - 1) // 2
    if total != expected:
        raise RuntimeError(
            f"Anti-diagonal offsets mismatch: built={total}, expected={expected}"
        )

    return offsets


def _save_checkpoint(checkpoint_file: str, state: dict):
    tmp = f"{checkpoint_file}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, checkpoint_file)


def _save_timestamped_checkpoint_snapshot(checkpoint_file: str, state: dict) -> str:
    """Save immutable terminal snapshot alongside live checkpoint."""
    base = Path(checkpoint_file)
    ts = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    candidate = base.with_name(f"{base.name}.final.{ts}.json")
    suffix = 1
    while candidate.exists():
        candidate = base.with_name(f"{base.name}.final.{ts}_{suffix}.json")
        suffix += 1
    _save_checkpoint(str(candidate), state)
    return str(candidate)


def _load_checkpoint(checkpoint_file: str) -> dict | None:
    if not checkpoint_file or not os.path.exists(checkpoint_file):
        return None
    with open(checkpoint_file, "r", encoding="utf-8") as f:
        return json.load(f)


def pair_row_id(i: int, j: int, n_allowed: int) -> int:
    return i * n_allowed - (i * (i + 1)) // 2 + (j - i - 1)


def load_or_build_h12_q_cache_gpu(
    matrix_u8_gpu: torch.Tensor,
    sorted_indices_gpu: torch.Tensor,
    n_answers: int,
    cache_base: str,
    chunk_tasks: int = 2_000_000,
) -> tuple[np.ndarray, str]:
    lib = load_cuda_kernel()
    n_allowed = int(matrix_u8_gpu.shape[0])
    total_pairs = n_allowed * (n_allowed - 1) // 2

    npy_path = f"{cache_base}.npy"
    meta_path = f"{cache_base}.meta.json"
    sorted_idx_cpu = sorted_indices_gpu.cpu().numpy().astype(np.int32, copy=False)
    sig = hashlib.sha1(sorted_idx_cpu.tobytes()).hexdigest()

    if os.path.exists(npy_path) and os.path.exists(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            ok = (
                int(meta.get("version", -1)) == CHECKPOINT_SCHEMA_VERSION and
                int(meta.get("n_allowed", -1)) == n_allowed and
                int(meta.get("n_answers", -1)) == n_answers and
                int(meta.get("total_pairs", -1)) == total_pairs and
                meta.get("sorted_indices_sha1", "") == sig
            )
            if ok:
                arr = np.load(npy_path, mmap_mode="r")
                if arr.dtype == np.int32 and arr.size == total_pairs:
                    build_s = meta.get("build_seconds")
                    if isinstance(build_s, (int, float)):
                        note = (
                            f"H12 precompute: {_fmt_hhmmss(float(build_s))} "
                            f"(cached; build time from prior run, excluded from this run)"
                        )
                    else:
                        note = (
                            "H12 precompute: unknown "
                            "(cached; build time from prior run, excluded from this run)"
                        )
                    print(f"Loaded H12 cache: {npy_path}")
                    print(note)
                    return arr, note
        except Exception:
            pass

    print(f"Building H12 cache on GPU ({total_pairs:,} pairs)...")
    d_out = torch.empty((total_pairs,), dtype=torch.int32, device="cuda")
    n_chunks = (total_pairs + chunk_tasks - 1) // chunk_tasks
    t0 = time.perf_counter()
    for idx, start in enumerate(range(0, total_pairs, chunk_tasks), start=1):
        n_tasks = min(chunk_tasks, total_pairs - start)
        chunk_t0 = time.perf_counter()
        lib.launch_compute_two_guess_entropy_q_codex(
            matrix_u8_gpu.data_ptr(),
            n_allowed,
            n_answers,
            sorted_indices_gpu.data_ptr(),
            int(start),
            int(n_tasks),
            d_out.data_ptr(),
        )
        torch.cuda.synchronize()
        if idx == 1 or idx % 10 == 0 or idx == n_chunks:
            pct = 100.0 * min(start + n_tasks, total_pairs) / total_pairs
            elapsed_s = time.perf_counter() - t0
            done_pairs = min(start + n_tasks, total_pairs)
            avg_rate = done_pairs / max(elapsed_s, 1e-9)
            rem_pairs = total_pairs - done_pairs
            eta_s = rem_pairs / max(avg_rate, 1e-9)
            chunk_ms = (time.perf_counter() - chunk_t0) * 1000.0
            print(
                f"  H12 cache chunks: {idx}/{n_chunks} ({pct:.1f}%) "
                f"chunk_ms={chunk_ms:.1f} avg_rate={avg_rate:,.0f}/s "
                f"elapsed={_fmt_dhhmm(elapsed_s)} ETA={_fmt_dhhmm(eta_s)}",
                flush=True,
            )

    arr = d_out.cpu().numpy()
    np.save(npy_path, arr)
    meta = {
        "version": CHECKPOINT_SCHEMA_VERSION,
        "n_allowed": n_allowed,
        "n_answers": n_answers,
        "total_pairs": total_pairs,
        "sorted_indices_sha1": sig,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f)
    build_seconds = float(time.perf_counter() - t0)
    meta["build_seconds"] = build_seconds
    meta["built_at_epoch_s"] = time.time()
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f)
    note = (
        f"H12 precompute: {_fmt_hhmmss(build_seconds)} "
        f"(built in this run; included in this run timing)"
    )
    print(f"Built H12 cache in {build_seconds:.1f}s: {npy_path}")
    print(note)
    return np.load(npy_path, mmap_mode="r"), note


def two_guess_search_cuda_codex(
    matrix_u8_gpu: torch.Tensor,
    sorted_indices_gpu: torch.Tensor,
    sorted_entropies_gpu: torch.Tensor,
    top_k: int = 50,
    chunk_tasks: int = 2_000_000,
    pair_order: str = "antidiag",
    launch_mode: str = "chunked",
    append_capacity: int = 2_000_000,
    progress_mode: str = "dashboard",
    checkpoint_file: str | None = None,
    resume: bool = True,
):
    """
    Run GPU-native two-guess search.

    Returns:
        List[(entropy_bits, i_orig, j_orig)] sorted descending.
    """
    lib = load_cuda_kernel()

    assert matrix_u8_gpu.is_cuda and matrix_u8_gpu.dtype == torch.uint8
    assert sorted_indices_gpu.is_cuda and sorted_indices_gpu.dtype == torch.int32
    assert sorted_entropies_gpu.is_cuda and sorted_entropies_gpu.dtype == torch.float32

    n_allowed, n_answers = matrix_u8_gpu.shape
    total_pairs = n_allowed * (n_allowed - 1) // 2
    n_chunks = (total_pairs + chunk_tasks - 1) // chunk_tasks

    if pair_order == "antidiag":
        decode_mode = 1
        offsets_cpu = build_antidiagonal_offsets(n_allowed)
        diag_offsets_gpu = torch.tensor(offsets_cpu, dtype=torch.int32, device="cuda")
        n_diags = len(offsets_cpu) - 1
    elif pair_order == "row":
        decode_mode = 0
        diag_offsets_gpu = torch.zeros((1,), dtype=torch.int32, device="cuda")
        n_diags = 0
    else:
        raise ValueError(f"Unknown pair_order: {pair_order}")

    floor_q = torch.tensor([-1], dtype=torch.int32, device="cuda")
    out_count = torch.zeros((1,), dtype=torch.int32, device="cuda")
    out_overflow_flag = torch.zeros((1,), dtype=torch.int32, device="cuda")
    out_overflow_dropped = torch.zeros((1,), dtype=torch.int32, device="cuda")
    out_full_prune_blocks = torch.zeros((1,), dtype=torch.int32, device="cuda")
    out_active_threads = torch.zeros((1,), dtype=torch.int64, device="cuda")
    out_bound_pass_threads = torch.zeros((1,), dtype=torch.int64, device="cuda")
    out_entropy_q = torch.empty((append_capacity,), dtype=torch.int32, device="cuda")
    out_i = torch.empty((append_capacity,), dtype=torch.int32, device="cuda")
    out_j = torch.empty((append_capacity,), dtype=torch.int32, device="cuda")

    top_heap = []  # min-heap of (entropy_q, i, j)
    current_floor_q = -1
    global_best_q = -1
    last_elevated_chunk_idx = None
    last_global_max_chunk_idx = None
    resume_task_start = 0
    resume_chunk_idx = 1
    elapsed_prev = 0.0
    baseline_launch_rate = None
    cumulative_pruned_threads = 0
    cumulative_full_prune_blocks = 0
    cumulative_blocks_considered = 0
    cumulative_active_threads = 0
    precompute_note = None

    if checkpoint_file and resume and launch_mode == "chunked":
        ckpt = _load_checkpoint(checkpoint_file)
        if ckpt is not None:
            if (
                int(ckpt.get("version", -1)) == CHECKPOINT_SCHEMA_VERSION and
                ckpt.get("kind") == "two_guess" and
                int(ckpt.get("total_tasks", -1)) == int(total_pairs) and
                int(ckpt.get("chunk_tasks", -1)) == int(chunk_tasks) and
                ckpt.get("launch_mode") == launch_mode and
                ckpt.get("pair_order") == pair_order and
                int(ckpt.get("top_k", -1)) == int(top_k)
            ):
                top_heap = [
                    (int(a), int(b), int(c))
                    for (a, b, c) in ckpt.get("top_heap", [])
                ]
                heapq.heapify(top_heap)
                current_floor_q = int(ckpt.get("current_floor_q", -1))
                global_best_q = int(ckpt.get("global_best_q", max((x[0] for x in top_heap), default=-1)))
                last_elevated_chunk_idx = ckpt.get("last_elevated_chunk_idx")
                last_global_max_chunk_idx = ckpt.get("last_global_max_chunk_idx")
                resume_task_start = int(ckpt.get("next_task_start", 0))
                resume_chunk_idx = int(ckpt.get("next_chunk_idx", 1))
                if (
                    last_global_max_chunk_idx is None
                    and global_best_q >= 0
                    and resume_chunk_idx > 1
                ):
                    # Backfill provenance for checkpoints that predate this field.
                    # Exact origin chunk is unknown; best known bound is prior chunk.
                    last_global_max_chunk_idx = int(resume_chunk_idx - 1)
                elapsed_prev = float(ckpt.get("elapsed_s", 0.0))
                baseline_launch_rate = ckpt.get("baseline_launch_rate")
                if baseline_launch_rate is not None:
                    baseline_launch_rate = float(baseline_launch_rate)
                elif bool(ckpt.get("baseline_is_warmup_safe", False)):
                    # Backward-compatible restore from older checkpoint shape.
                    baseline_chunk_ms = ckpt.get("baseline_chunk_ms")
                    if baseline_chunk_ms is not None:
                        baseline_launch_rate = float(chunk_tasks) / max(float(baseline_chunk_ms) / 1000.0, 1e-9)
                cumulative_pruned_threads = int(ckpt.get("cumulative_pruned_threads", 0))
                cumulative_full_prune_blocks = int(ckpt.get("cumulative_full_prune_blocks", 0))
                cumulative_blocks_considered = int(ckpt.get("cumulative_blocks_considered", 0))
                cumulative_active_threads = int(ckpt.get("cumulative_active_threads", 0))
            else:
                print(
                    f"Ignoring incompatible checkpoint (schema/config mismatch): {checkpoint_file}",
                    flush=True,
                )

    run_t0 = time.perf_counter() - elapsed_prev

    if launch_mode == "single":
        ranges = [(1, 0, total_pairs)]
        n_chunks = 1
    elif launch_mode == "chunked":
        ranges = [
            (idx, start, min(chunk_tasks, total_pairs - start))
            for idx, start in enumerate(
                range(resume_task_start, total_pairs, chunk_tasks),
                start=resume_chunk_idx,
            )
        ]
    else:
        raise ValueError(f"Unknown launch_mode: {launch_mode}")

    last_chunk_idx = max(0, resume_chunk_idx - 1)
    for chunk_idx, task_start, n_tasks in ranges:
        last_chunk_idx = chunk_idx
        chunk_t0 = time.perf_counter()
        floor_q.fill_(current_floor_q)
        out_count.zero_()
        out_overflow_flag.zero_()
        out_overflow_dropped.zero_()
        out_full_prune_blocks.zero_()
        out_active_threads.zero_()
        out_bound_pass_threads.zero_()

        lib.launch_two_guess_search_codex(
            matrix_u8_gpu.data_ptr(),
            n_allowed,
            n_answers,
            sorted_indices_gpu.data_ptr(),
            sorted_entropies_gpu.data_ptr(),
            int(task_start),
            n_tasks,
            diag_offsets_gpu.data_ptr(),
            n_diags,
            decode_mode,
            floor_q.data_ptr(),
            out_count.data_ptr(),
            append_capacity,
            out_overflow_flag.data_ptr(),
            out_overflow_dropped.data_ptr(),
            out_full_prune_blocks.data_ptr(),
            out_active_threads.data_ptr(),
            out_bound_pass_threads.data_ptr(),
            out_entropy_q.data_ptr(),
            out_i.data_ptr(),
            out_j.data_ptr(),
        )
        torch.cuda.synchronize()

        overflow_flag = int(out_overflow_flag.item())
        overflow_dropped = int(out_overflow_dropped.item())
        if overflow_flag != 0:
            raise RuntimeError(
                "GPU append buffer overflow: "
                f"capacity={append_capacity:,}, dropped={overflow_dropped:,}, "
                f"chunk_idx={chunk_idx}, task_start={task_start:,}, n_tasks={n_tasks:,}. "
                "Increase --append-capacity or use --launch-mode chunked."
            )

        candidate_n = int(out_count.item())
        full_prune_blocks = int(out_full_prune_blocks.item())
        active_threads = int(out_active_threads.item())
        bound_pass_threads = int(out_bound_pass_threads.item())
        if candidate_n > append_capacity:
            raise RuntimeError(
                f"Kernel produced invalid candidate count {candidate_n} > append_capacity {append_capacity}"
            )
        if candidate_n > n_tasks and launch_mode == "chunked":
            raise RuntimeError(
                f"Kernel produced invalid candidate count {candidate_n} > n_tasks {n_tasks}"
            )

        if candidate_n > 0:
            last_elevated_chunk_idx = int(chunk_idx)
            q = out_entropy_q[:candidate_n].cpu().numpy()
            ii = out_i[:candidate_n].cpu().numpy()
            jj = out_j[:candidate_n].cpu().numpy()
            for entropy_q_val, i_idx, j_idx in zip(q, ii, jj):
                entry = (int(entropy_q_val), int(i_idx), int(j_idx))
                if len(top_heap) < top_k:
                    heapq.heappush(top_heap, entry)
                elif entry[0] > top_heap[0][0]:
                    heapq.heapreplace(top_heap, entry)

            if len(top_heap) == top_k:
                current_floor_q = top_heap[0][0]
            chunk_best_q = max((entry[0] for entry in top_heap), default=-1)
            if chunk_best_q > global_best_q:
                global_best_q = int(chunk_best_q)
                last_global_max_chunk_idx = int(chunk_idx)

        blocks_in_chunk = (n_tasks + BLOCK_THREADS - 1) // BLOCK_THREADS
        full_prune_pct = (
            (100.0 * full_prune_blocks / blocks_in_chunk) if blocks_in_chunk > 0 else 100.0
        )
        prune_thread_pct = (
            100.0 * (1.0 - (bound_pass_threads / active_threads))
            if active_threads > 0 else 100.0
        )
        pruned_threads = max(0, active_threads - bound_pass_threads)
        cumulative_pruned_threads += pruned_threads
        cumulative_full_prune_blocks += full_prune_blocks
        cumulative_blocks_considered += blocks_in_chunk
        cumulative_active_threads += active_threads
        should_print = (
            progress_mode == "dashboard" or
            (candidate_n > 0) or
            (full_prune_blocks < blocks_in_chunk)
        )
        if should_print:
            pct = 100.0 * min(task_start + n_tasks, total_pairs) / total_pairs
            floor_bits = (current_floor_q / 1_000_000.0) if current_floor_q >= 0 else -1.0
            best_q = max((entry[0] for entry in top_heap), default=-1)
            best_bits = (best_q / 1_000_000.0) if best_q >= 0 else -1.0
            chunk_ms = (time.perf_counter() - chunk_t0) * 1000.0
            # Seed baseline after a short warmup to avoid first-launch distortion.
            if baseline_launch_rate is None and chunk_idx >= BASELINE_WARMUP_CHUNKS:
                baseline_launch_rate = float(n_tasks) / max(chunk_ms / 1000.0, 1e-9)
            processed_tasks = int(min(task_start + n_tasks, total_pairs))
            _emit_progress(
                progress_mode=progress_mode,
                title="GPU 2-word entropy search",
                chunk_idx=chunk_idx,
                n_chunks=n_chunks,
                n_chunks_original=None,
                pct=pct,
                floor_bits=floor_bits,
                best_bits=best_bits,
                top_k=top_k,
                candidate_n=candidate_n,
                full_prune_blocks=full_prune_blocks,
                blocks_in_chunk=blocks_in_chunk,
                full_prune_pct=full_prune_pct,
                cumulative_full_prune_blocks=cumulative_full_prune_blocks,
                cumulative_blocks_considered=cumulative_blocks_considered,
                pruned_threads=pruned_threads,
                active_threads=active_threads,
                prune_thread_pct=prune_thread_pct,
                cumulative_active_threads=cumulative_active_threads,
                chunk_ms=chunk_ms,
                start_time=run_t0,
                launched_tasks=processed_tasks,
                launched_in_chunk=n_tasks,
                total_tasks=total_pairs,
                baseline_launch_rate=baseline_launch_rate,
                cumulative_pruned_threads=cumulative_pruned_threads,
                precompute_note=precompute_note,
                prune_current_considered=active_threads,
                cumulative_prune_considered=cumulative_active_threads,
                last_elevated_chunk_idx=last_elevated_chunk_idx,
                last_global_max_chunk_idx=last_global_max_chunk_idx,
                n_answers=n_answers,
            )

        if checkpoint_file and launch_mode == "chunked":
            next_task_start = int(task_start + n_tasks)
            state = {
                "version": CHECKPOINT_SCHEMA_VERSION,
                "kind": "two_guess",
                "total_tasks": int(total_pairs),
                "chunk_tasks": int(chunk_tasks),
                "launch_mode": launch_mode,
                "pair_order": pair_order,
                "top_k": int(top_k),
                "current_floor_q": int(current_floor_q),
                "global_best_q": int(global_best_q),
                "top_heap": [list(x) for x in top_heap],
                "last_elevated_chunk_idx": (
                    int(last_elevated_chunk_idx) if last_elevated_chunk_idx is not None else None
                ),
                "last_global_max_chunk_idx": (
                    int(last_global_max_chunk_idx) if last_global_max_chunk_idx is not None else None
                ),
                "next_task_start": next_task_start,
                "next_chunk_idx": int(chunk_idx + 1),
                "elapsed_s": float(max(0.0, time.perf_counter() - run_t0)),
                "baseline_launch_rate": baseline_launch_rate,
                "baseline_is_warmup_safe": bool(baseline_launch_rate is not None),
                "cumulative_pruned_threads": int(cumulative_pruned_threads),
                "cumulative_full_prune_blocks": int(cumulative_full_prune_blocks),
                "cumulative_blocks_considered": int(cumulative_blocks_considered),
                "cumulative_active_threads": int(cumulative_active_threads),
                "completed": bool(next_task_start >= total_pairs),
            }
            _save_checkpoint(checkpoint_file, state)

    elapsed_s_final = max(0.0, time.perf_counter() - run_t0)
    if checkpoint_file and launch_mode == "chunked":
        final_state = {
            "version": CHECKPOINT_SCHEMA_VERSION,
            "kind": "two_guess",
            "total_tasks": int(total_pairs),
            "chunk_tasks": int(chunk_tasks),
            "launch_mode": launch_mode,
            "pair_order": pair_order,
            "top_k": int(top_k),
            "current_floor_q": int(current_floor_q),
            "global_best_q": int(global_best_q),
            "top_heap": [list(x) for x in top_heap],
            "last_elevated_chunk_idx": (
                int(last_elevated_chunk_idx) if last_elevated_chunk_idx is not None else None
            ),
            "last_global_max_chunk_idx": (
                int(last_global_max_chunk_idx) if last_global_max_chunk_idx is not None else None
            ),
            "next_task_start": int(total_pairs),
            "next_chunk_idx": int(last_chunk_idx + 1),
            "elapsed_s": float(elapsed_s_final),
            "baseline_launch_rate": baseline_launch_rate,
            "baseline_is_warmup_safe": bool(baseline_launch_rate is not None),
            "cumulative_pruned_threads": int(cumulative_pruned_threads),
            "cumulative_full_prune_blocks": int(cumulative_full_prune_blocks),
            "cumulative_blocks_considered": int(cumulative_blocks_considered),
            "cumulative_active_threads": int(cumulative_active_threads),
            "completed": True,
        }
        _save_checkpoint(checkpoint_file, final_state)
        _save_timestamped_checkpoint_snapshot(checkpoint_file, final_state)

    results = []
    for entropy_q_val, i_idx, j_idx in top_heap:
        results.append((float(entropy_q_val) / 1_000_000.0, int(i_idx), int(j_idx)))

    results.sort(reverse=True)
    return results


def three_guess_search_cuda_codex(
    matrix_u8_gpu: torch.Tensor,
    sorted_indices_gpu: torch.Tensor,
    sorted_entropies_gpu: torch.Tensor,
    matrix_u8_cpu: np.ndarray | None = None,
    sorted_entropies_cpu: np.ndarray | None = None,
    top_k: int = 50,
    chunk_tasks: int = 2_000_000,
    launch_mode: str = "chunked",
    append_capacity: int = 2_000_000,
    progress_mode: str = "dashboard",
    checkpoint_file: str | None = None,
    resume: bool = True,
    dispatch_mode: str = "geometric",
    h12_cache_base: str = ".gpu_h12_cache",
    floor_source_mode: str = "t-1",
    answer_mask: np.ndarray | None = None,
    top_answer_k: int = 5,
    return_stats: bool = False,
):
    """
    Run GPU-native three-guess search in row order (i < j < k).

    Returns:
        List[(entropy_bits, i_orig, j_orig, k_orig)] sorted descending, or
        (results, stats) when return_stats=True.
    """
    lib = load_cuda_kernel()

    assert matrix_u8_gpu.is_cuda and matrix_u8_gpu.dtype == torch.uint8
    assert sorted_indices_gpu.is_cuda and sorted_indices_gpu.dtype == torch.int32
    assert sorted_entropies_gpu.is_cuda and sorted_entropies_gpu.dtype == torch.float32
    if matrix_u8_cpu is None:
        raise ValueError("three_guess_search_cuda_codex requires matrix_u8_cpu for exact rescoring")

    n_allowed, n_answers = matrix_u8_gpu.shape
    total_triples = n_allowed * (n_allowed - 1) * (n_allowed - 2) // 6
    n_chunks = (total_triples + chunk_tasks - 1) // chunk_tasks

    floor_q = torch.tensor([-1], dtype=torch.int32, device="cuda")
    out_count = torch.zeros((1,), dtype=torch.int32, device="cuda")
    out_overflow_flag = torch.zeros((1,), dtype=torch.int32, device="cuda")
    out_overflow_dropped = torch.zeros((1,), dtype=torch.int32, device="cuda")
    out_full_prune_blocks = torch.zeros((1,), dtype=torch.int32, device="cuda")
    out_active_threads = torch.zeros((1,), dtype=torch.int64, device="cuda")
    out_bound_pass_threads = torch.zeros((1,), dtype=torch.int64, device="cuda")
    out_entropy_q = torch.empty((append_capacity,), dtype=torch.int32, device="cuda")
    out_i = torch.empty((append_capacity,), dtype=torch.int32, device="cuda")
    out_j = torch.empty((append_capacity,), dtype=torch.int32, device="cuda")
    out_k = torch.empty((append_capacity,), dtype=torch.int32, device="cuda")

    top_heap = []  # min-heap of (entropy_bits, i, j, k)
    top_answer_heap = []  # min-heap of (entropy_bits, i, j, k) where all are answers
    top_answer_seen = 0
    top_answer_heap_updates = 0
    current_floor_bits = -1.0
    global_best_bits = -1.0
    current_floor_q = -1
    current_answer_floor_bits = -1.0
    current_answer_floor_q = -1
    last_elevated_chunk_idx = None
    last_global_max_chunk_idx = None
    resume_task_start = 0
    resume_chunk_idx = 1
    elapsed_prev = 0.0
    baseline_launch_rate = None
    scheduler_pruned_total = 0
    scheduler_pruned_tail_total = 0
    scheduler_pruned_singleton_total = 0
    precompute_note = None
    cumulative_considered = 0
    dispatch_latency_ms_total = 0.0
    dispatch_latency_samples = 0
    cpu_loop_ms_total = 0.0
    cpu_loop_samples = 0
    cpu_build_ms_total = 0.0
    cpu_build_overhang_ms_total = 0.0
    cpu_build_samples = 0
    gpu_exec_ms_total = 0.0
    gpu_exec_samples = 0
    cpu_overhead_ms_total = 0.0
    cpu_overhead_samples = 0
    chunk_non_gpu_ms_total = 0.0
    chunk_non_gpu_samples = 0
    answer_mask_arr = None
    sorted_is_answer = None
    if answer_mask is not None:
        answer_mask_arr = np.asarray(answer_mask, dtype=np.bool_)
        if answer_mask_arr.shape != (n_allowed,):
            raise ValueError(
                f"answer_mask must have shape ({n_allowed},), got {answer_mask_arr.shape}"
            )
    top_answer_k = max(0, int(top_answer_k))

    if dispatch_mode not in ("geometric", "hybrid"):
        raise ValueError(f"Unknown dispatch_mode: {dispatch_mode}")
    if floor_source_mode not in ("t", "t-1"):
        raise ValueError(f"Unknown floor_source_mode: {floor_source_mode}")

    if dispatch_mode == "hybrid":
        if launch_mode != "chunked":
            raise ValueError("dispatch_mode=hybrid requires launch_mode=chunked")
        if sorted_entropies_cpu is None:
            raise ValueError(
                "dispatch_mode=hybrid requires sorted_entropies_cpu"
            )
        # Quantized sorted single entropies, matching kernel floor quantization.
        ent_q_sorted = np.rint(sorted_entropies_cpu.astype(np.float64) * 1_000_000.0).astype(np.int32)
        neg_ent_q = -ent_q_sorted.astype(np.int64)
        sorted_idx_cpu = sorted_indices_gpu.cpu().numpy().astype(np.int32, copy=False)
        if answer_mask_arr is not None:
            sorted_is_answer = answer_mask_arr[sorted_idx_cpu]
        h12_q_pairs, precompute_note = load_or_build_h12_q_cache_gpu(
            matrix_u8_gpu=matrix_u8_gpu,
            sorted_indices_gpu=sorted_indices_gpu,
            n_answers=n_answers,
            cache_base=h12_cache_base,
            chunk_tasks=chunk_tasks,
        )
        if sorted_is_answer is not None:
            answer_pos_sorted = np.flatnonzero(sorted_is_answer).astype(np.int32, copy=False)
            answer_neg_ent_q = -ent_q_sorted[answer_pos_sorted].astype(np.int64, copy=False)
            answer_top1_suffix_q = np.full(n_allowed + 1, -1, dtype=np.int32)
            best_answer_q = -1
            for pos in range(n_allowed - 1, -1, -1):
                if bool(sorted_is_answer[pos]):
                    ent_q_pos = int(ent_q_sorted[pos])
                    if ent_q_pos > best_answer_q:
                        best_answer_q = ent_q_pos
                answer_top1_suffix_q[pos] = best_answer_q
        else:
            answer_pos_sorted = np.empty((0,), dtype=np.int32)
            answer_neg_ent_q = np.empty((0,), dtype=np.int64)
            answer_top1_suffix_q = np.full(n_allowed + 1, -1, dtype=np.int32)
        # Scheduler scan state over sorted index geometry.
        sched_i = 0
        sched_j = 1
        sched_k = 2
    cumulative_pruned_threads = 0
    cumulative_full_prune_blocks = 0
    cumulative_blocks_considered = 0
    cumulative_active_threads = 0

    if checkpoint_file and resume and launch_mode == "chunked":
        ckpt = _load_checkpoint(checkpoint_file)
        if ckpt is not None:
            if (
                int(ckpt.get("version", -1)) == CHECKPOINT_SCHEMA_VERSION and
                ckpt.get("kind") == "three_guess" and
                int(ckpt.get("total_tasks", -1)) == int(total_triples) and
                int(ckpt.get("chunk_tasks", -1)) == int(chunk_tasks) and
                ckpt.get("launch_mode") == launch_mode and
                int(ckpt.get("top_k", -1)) == int(top_k) and
                ckpt.get("dispatch_mode", "geometric") == dispatch_mode and
                ckpt.get("floor_source_mode", "t-1") == floor_source_mode
            ):
                heap_precision = str(ckpt.get("top_heap_precision", "q"))
                answer_heap_precision = str(ckpt.get("top_answer_heap_precision", heap_precision))
                top_heap = _restore_heap_bits(ckpt.get("top_heap", []), heap_precision, 4)
                heapq.heapify(top_heap)
                top_answer_heap = _restore_heap_bits(
                    ckpt.get("top_answer_heap", []),
                    answer_heap_precision,
                    4,
                )
                heapq.heapify(top_answer_heap)
                while len(top_answer_heap) > top_answer_k:
                    heapq.heappop(top_answer_heap)
                top_answer_seen = int(ckpt.get("top_answer_seen", 0))
                top_answer_heap_updates = int(ckpt.get("top_answer_heap_updates", 0))
                current_floor_bits = float(
                    ckpt.get(
                        "current_floor_bits",
                        _entropy_q_to_bits(ckpt.get("current_floor_q", -1))
                        if ckpt.get("current_floor_q", -1) >= 0 else
                        max((x[0] for x in top_heap), default=-1.0)
                    )
                )
                global_best_bits = float(
                    ckpt.get(
                        "global_best_bits",
                        _entropy_q_to_bits(ckpt.get("global_best_q", -1))
                        if ckpt.get("global_best_q", -1) >= 0 else
                        max((x[0] for x in top_heap), default=-1.0)
                    )
                )
                current_floor_q = (
                    _prune_floor_q_from_bits(current_floor_bits)
                    if current_floor_bits >= 0.0 else -1
                )
                current_answer_floor_bits = float(
                    ckpt.get(
                        "current_answer_floor_bits",
                        max((x[0] for x in top_answer_heap), default=-1.0),
                    )
                )
                if len(top_answer_heap) == top_answer_k and current_answer_floor_bits >= 0.0:
                    current_answer_floor_q = _prune_floor_q_from_bits(current_answer_floor_bits)
                else:
                    current_answer_floor_q = int(ckpt.get("current_answer_floor_q", -1))
                    if current_answer_floor_q < 0:
                        current_answer_floor_q = -1
                last_elevated_chunk_idx = ckpt.get("last_elevated_chunk_idx")
                last_global_max_chunk_idx = ckpt.get("last_global_max_chunk_idx")
                resume_task_start = int(ckpt.get("next_task_start", 0))
                resume_chunk_idx = int(ckpt.get("next_chunk_idx", 1))
                if (
                    last_global_max_chunk_idx is None
                    and global_best_bits >= 0.0
                    and resume_chunk_idx > 1
                ):
                    # Backfill provenance for checkpoints that predate this field.
                    # Exact origin chunk is unknown; best known bound is prior chunk.
                    last_global_max_chunk_idx = int(resume_chunk_idx - 1)
                elapsed_prev = float(ckpt.get("elapsed_s", 0.0))
                baseline_launch_rate = ckpt.get("baseline_launch_rate")
                if baseline_launch_rate is not None:
                    baseline_launch_rate = float(baseline_launch_rate)
                elif bool(ckpt.get("baseline_is_warmup_safe", False)):
                    # Backward-compatible restore from older checkpoint shape.
                    baseline_chunk_ms = ckpt.get("baseline_chunk_ms")
                    if baseline_chunk_ms is not None:
                        baseline_launch_rate = float(chunk_tasks) / max(float(baseline_chunk_ms) / 1000.0, 1e-9)
                scheduler_pruned_total = int(ckpt.get("scheduler_pruned_total", 0))
                scheduler_pruned_tail_total = int(ckpt.get("scheduler_pruned_tail_total", 0))
                scheduler_pruned_singleton_total = int(ckpt.get("scheduler_pruned_singleton_total", 0))
                cumulative_pruned_threads = int(
                    ckpt.get(
                        "cumulative_pruned_threads",
                        scheduler_pruned_total if dispatch_mode == "hybrid" else 0,
                    )
                )
                cumulative_considered = int(ckpt.get("cumulative_considered", 0))
                if dispatch_mode == "hybrid" and cumulative_considered <= 0:
                    # Backward-compatible reconstruction for older checkpoints
                    # that didn't persist cumulative_considered.
                    cumulative_considered = scheduler_pruned_total + resume_task_start
                cumulative_full_prune_blocks = int(ckpt.get("cumulative_full_prune_blocks", 0))
                cumulative_blocks_considered = int(ckpt.get("cumulative_blocks_considered", 0))
                cumulative_active_threads = int(
                    ckpt.get(
                        "cumulative_active_threads",
                        cumulative_considered if dispatch_mode == "hybrid" else 0,
                    )
                )
                dispatch_latency_ms_total = float(ckpt.get("dispatch_latency_ms_total", 0.0))
                dispatch_latency_samples = int(ckpt.get("dispatch_latency_samples", 0))
                cpu_loop_ms_total = float(ckpt.get("cpu_loop_ms_total", 0.0))
                cpu_loop_samples = int(ckpt.get("cpu_loop_samples", 0))
                cpu_build_ms_total = float(ckpt.get("cpu_build_ms_total", 0.0))
                cpu_build_overhang_ms_total = float(ckpt.get("cpu_build_overhang_ms_total", 0.0))
                cpu_build_samples = int(ckpt.get("cpu_build_samples", 0))
                gpu_exec_ms_total = float(ckpt.get("gpu_exec_ms_total", 0.0))
                gpu_exec_samples = int(ckpt.get("gpu_exec_samples", 0))
                cpu_overhead_ms_total = float(ckpt.get("cpu_overhead_ms_total", 0.0))
                cpu_overhead_samples = int(ckpt.get("cpu_overhead_samples", 0))
                if cpu_loop_ms_total <= 0.0 and (gpu_exec_ms_total > 0.0 or cpu_overhead_ms_total > 0.0):
                    # Backfill for checkpoints saved before CPU-loop counters existed.
                    cpu_loop_ms_total = max(0.0, gpu_exec_ms_total + cpu_overhead_ms_total)
                    cpu_loop_samples = max(gpu_exec_samples, cpu_overhead_samples, 0)
                # Chunk non-GPU metric; keep backward compatibility with prior key names.
                chunk_non_gpu_ms_total = float(
                    ckpt.get("chunk_non_gpu_ms_total", ckpt.get("loop_minus_gpu_ms_total", 0.0))
                )
                chunk_non_gpu_samples = int(
                    ckpt.get("chunk_non_gpu_samples", ckpt.get("loop_minus_gpu_samples", 0))
                )
                if chunk_non_gpu_ms_total < 0.0 or chunk_non_gpu_samples < 0:
                    chunk_non_gpu_ms_total = 0.0
                    chunk_non_gpu_samples = 0
                if dispatch_mode == "hybrid":
                    sched_i = int(ckpt.get("sched_i", 0))
                    sched_j = int(ckpt.get("sched_j", 1))
                    sched_k = int(ckpt.get("sched_k", 2))
            else:
                print(
                    f"Ignoring incompatible checkpoint (schema/config mismatch): {checkpoint_file}",
                    flush=True,
                )

    run_t0 = time.perf_counter() - elapsed_prev

    if dispatch_mode == "hybrid":
        ranges = [(idx, -1, -1) for idx in range(resume_chunk_idx, n_chunks + 1)]
    elif launch_mode == "single":
        if total_triples > np.iinfo(np.int32).max:
            raise ValueError(
                "launch_mode=single exceeds kernel n_tasks int32 limit for triples; "
                "use --launch-mode chunked."
            )
        ranges = [(1, 0, total_triples)]
        n_chunks = 1
    elif launch_mode == "chunked":
        ranges = [
            (idx, start, min(chunk_tasks, total_triples - start))
            for idx, start in enumerate(
                range(resume_task_start, total_triples, chunk_tasks),
                start=resume_chunk_idx,
            )
        ]
    else:
        raise ValueError(f"Unknown launch_mode: {launch_mode}")

    def _build_hybrid_chunk(max_tasks: int, floor_q_cur: int, answer_floor_q_cur: int):
        nonlocal sched_i, sched_j, sched_k
        nonlocal scheduler_pruned_total, scheduler_pruned_tail_total, scheduler_pruned_singleton_total
        out_i = []
        out_j = []
        out_k = []
        additional_pruned = 0
        additional_tail = 0
        additional_singleton = 0
        n = n_allowed
        while len(out_i) < max_tasks and sched_i < n - 2:
            if sched_j >= n - 1:
                sched_i += 1
                sched_j = sched_i + 1
                sched_k = sched_j + 1
                continue
            if sched_k <= sched_j:
                sched_k = sched_j + 1
            if sched_k >= n:
                sched_j += 1
                sched_k = sched_j + 1
                continue

            h12_q = int(h12_q_pairs[pair_row_id(sched_i, sched_j, n_allowed)])
            pair_can_be_answer = (
                sorted_is_answer is not None
                and bool(sorted_is_answer[sched_i])
                and bool(sorted_is_answer[sched_j])
            )
            thresh_q = floor_q_cur - h12_q
            # ent_q_sorted is descending. pass_end is first k with ent_q <= thresh.
            pass_end = int(np.searchsorted(neg_ent_q, -int(thresh_q), side="left"))
            if pass_end > n:
                pass_end = n
            answer_pass_end = sched_k
            if pair_can_be_answer and answer_floor_q_cur >= 0:
                answer_best_q = int(answer_top1_suffix_q[sched_k])
                if answer_best_q >= 0 and h12_q + answer_best_q > answer_floor_q_cur:
                    ans_thresh_q = answer_floor_q_cur - h12_q
                    ans_ent_end = int(np.searchsorted(answer_neg_ent_q, -int(ans_thresh_q), side="left"))
                    ans_pos_start = int(np.searchsorted(answer_pos_sorted, sched_k, side="left"))
                    if ans_ent_end > ans_pos_start:
                        if ans_ent_end > answer_pos_sorted.size:
                            answer_pass_end = n
                        else:
                            answer_pass_end = int(answer_pos_sorted[ans_ent_end - 1]) + 1
            scan_end = max(pass_end, answer_pass_end)
            if scan_end <= sched_k:
                # Remaining k suffix for this pair is fully pruned.
                additional_pruned += (n - sched_k)
                additional_tail += (n - sched_k)
                scheduler_pruned_total += (n - sched_k)
                scheduler_pruned_tail_total += (n - sched_k)
                sched_j += 1
                sched_k = sched_j + 1
                continue

            take = min(scan_end - sched_k, max_tasks - len(out_i))
            if take > 0:
                ks = np.arange(sched_k, sched_k + take, dtype=np.int32)
                # Symmetric entangled pruning:
                # keep only if candidate can still beat the global floor or, for
                # answer-only triples, the answer-only floor.
                row_base_i = sched_i * n_allowed - (sched_i * (sched_i + 1)) // 2
                row_base_j = sched_j * n_allowed - (sched_j * (sched_j + 1)) // 2
                idx_13 = row_base_i + (ks - sched_i - 1)
                idx_23 = row_base_j + (ks - sched_j - 1)
                h13_q = h12_q_pairs[idx_13]
                h23_q = h12_q_pairs[idx_23]
                keep_global = (
                    (h13_q.astype(np.int64) + int(ent_q_sorted[sched_j]) > floor_q_cur) &
                    (h23_q.astype(np.int64) + int(ent_q_sorted[sched_i]) > floor_q_cur)
                )
                if pair_can_be_answer and answer_floor_q_cur >= 0:
                    answer_candidate_mask = sorted_is_answer[ks]
                    keep_answer = (
                        (h13_q.astype(np.int64) + int(ent_q_sorted[sched_j]) > answer_floor_q_cur) |
                        (h23_q.astype(np.int64) + int(ent_q_sorted[sched_i]) > answer_floor_q_cur)
                    )
                    keep_mask = keep_global | (answer_candidate_mask & keep_answer)
                else:
                    keep_mask = keep_global
                kept_ks = ks[keep_mask]
                dropped = int(ks.size - kept_ks.size)
                if dropped > 0:
                    additional_pruned += dropped
                    additional_singleton += dropped
                    scheduler_pruned_total += dropped
                    scheduler_pruned_singleton_total += dropped
                if kept_ks.size > 0:
                    out_i.extend([sched_i] * int(kept_ks.size))
                    out_j.extend([sched_j] * int(kept_ks.size))
                    out_k.extend(kept_ks.tolist())
                sched_k += int(take)

            if sched_k >= scan_end:
                tail_start = pass_end if not pair_can_be_answer else max(pass_end, answer_pass_end)
                tail = n - tail_start
                if tail > 0:
                    additional_pruned += tail
                    additional_tail += tail
                    scheduler_pruned_total += tail
                    scheduler_pruned_tail_total += tail
                sched_j += 1
                sched_k = sched_j + 1

        return (
            np.asarray(out_i, dtype=np.int32),
            np.asarray(out_j, dtype=np.int32),
            np.asarray(out_k, dtype=np.int32),
            additional_pruned,
            additional_tail,
            additional_singleton,
        )

    processed_tasks_running = resume_task_start
    pending_chunk = None
    prev_chunk_return_ts = None
    last_dispatch_gap_ms = 0.0
    if dispatch_mode == "hybrid":
        ti0, tj0, tk0, add0, tail0, sing0 = _build_hybrid_chunk(
            chunk_tasks, current_floor_q, current_answer_floor_q
        )
        if ti0.size > 0:
            pending_chunk = (ti0, tj0, tk0, add0, tail0, sing0)
    for chunk_idx, task_start, n_tasks in ranges:
        chunk_t0 = time.perf_counter()
        out_count.zero_()
        out_overflow_flag.zero_()
        out_overflow_dropped.zero_()
        out_full_prune_blocks.zero_()
        out_active_threads.zero_()
        out_bound_pass_threads.zero_()

        additional_pruned = 0
        additional_tail = 0
        additional_singleton = 0
        chunk_considered = 0
        queue_wait_line = None
        cpu_build_ms_last = 0.0
        cpu_build_overhang_ms_last = 0.0
        chunk_non_gpu_ms_last = 0.0
        gpu_chunk_ms_last = 0.0
        gpu_ev_start = None
        gpu_ev_end = None
        if dispatch_mode == "hybrid":
            if pending_chunk is None:
                break
            ti, tj, tk, additional_pruned, additional_tail, additional_singleton = pending_chunk
            n_tasks_cur = int(ti.size)
            if n_tasks_cur <= 0:
                break
            d_ti = torch.from_numpy(ti).to(device="cuda", dtype=torch.int32)
            d_tj = torch.from_numpy(tj).to(device="cuda", dtype=torch.int32)
            d_tk = torch.from_numpy(tk).to(device="cuda", dtype=torch.int32)
            dispatch_floor_q = current_floor_q
            floor_q.fill_(dispatch_floor_q)
            gpu_ev_start = torch.cuda.Event(enable_timing=True)
            gpu_ev_end = torch.cuda.Event(enable_timing=True)
            gpu_ev_start.record()
            lib.launch_three_guess_search_indexed_codex(
                matrix_u8_gpu.data_ptr(),
                n_allowed,
                n_answers,
                sorted_indices_gpu.data_ptr(),
                d_ti.data_ptr(),
                d_tj.data_ptr(),
                d_tk.data_ptr(),
                n_tasks_cur,
                floor_q.data_ptr(),
                out_count.data_ptr(),
                append_capacity,
                out_overflow_flag.data_ptr(),
                out_overflow_dropped.data_ptr(),
                out_full_prune_blocks.data_ptr(),
                out_active_threads.data_ptr(),
                out_bound_pass_threads.data_ptr(),
                out_entropy_q.data_ptr(),
                out_i.data_ptr(),
                out_j.data_ptr(),
                out_k.data_ptr(),
            )
            gpu_ev_end.record()
            dispatch_done_ts = time.perf_counter()
            if prev_chunk_return_ts is not None:
                last_dispatch_gap_ms = (dispatch_done_ts - prev_chunk_return_ts) * 1000.0
                dispatch_latency_ms_total += max(0.0, last_dispatch_gap_ms)
                dispatch_latency_samples += 1
            processed_tasks_running += n_tasks_cur
            if floor_source_mode == "t-1":
                # Build next chunk on stale floor while GPU executes current chunk.
                build_t0 = time.perf_counter()
                ti_next, tj_next, tk_next, add_next, tail_next, sing_next = _build_hybrid_chunk(
                    chunk_tasks, dispatch_floor_q, current_answer_floor_q
                )
                cpu_build_ms_last = (time.perf_counter() - build_t0) * 1000.0
                cpu_build_ms_total += max(0.0, cpu_build_ms_last)
                cpu_build_samples += 1
                pending_chunk = (
                    (ti_next, tj_next, tk_next, add_next, tail_next, sing_next)
                    if ti_next.size > 0 else None
                )
            else:
                # floor(t): must wait for current chunk completion and floor update.
                pending_chunk = None
            n_tasks = n_tasks_cur
            task_start = processed_tasks_running - n_tasks_cur
            chunk_considered = n_tasks_cur + additional_pruned
        else:
            floor_q.fill_(current_floor_q)
            lib.launch_three_guess_search_codex(
                matrix_u8_gpu.data_ptr(),
                n_allowed,
                n_answers,
                sorted_indices_gpu.data_ptr(),
                sorted_entropies_gpu.data_ptr(),
                int(task_start),
                n_tasks,
                floor_q.data_ptr(),
                out_count.data_ptr(),
                append_capacity,
                out_overflow_flag.data_ptr(),
                out_overflow_dropped.data_ptr(),
                out_full_prune_blocks.data_ptr(),
                out_active_threads.data_ptr(),
                out_bound_pass_threads.data_ptr(),
                out_entropy_q.data_ptr(),
                out_i.data_ptr(),
                out_j.data_ptr(),
                out_k.data_ptr(),
            )
            processed_tasks_running = int(min(task_start + n_tasks, total_triples))
        torch.cuda.synchronize()
        if dispatch_mode == "hybrid" and gpu_ev_start is not None and gpu_ev_end is not None:
            gpu_chunk_ms_last = float(gpu_ev_start.elapsed_time(gpu_ev_end))
            if floor_source_mode == "t-1":
                cpu_build_overhang_ms_last = max(0.0, cpu_build_ms_last - gpu_chunk_ms_last)
                cpu_build_overhang_ms_total += cpu_build_overhang_ms_last
        if dispatch_mode == "hybrid":
            curr_chunk_return_ts = time.perf_counter()
            if prev_chunk_return_ts is not None and gpu_chunk_ms_last > 0.0:
                chunk_interval_ms = max(0.0, (curr_chunk_return_ts - prev_chunk_return_ts) * 1000.0)
                chunk_non_gpu_ms_last = max(0.0, chunk_interval_ms - gpu_chunk_ms_last)
                chunk_non_gpu_ms_total += chunk_non_gpu_ms_last
                chunk_non_gpu_samples += 1
            prev_chunk_return_ts = curr_chunk_return_ts

        overflow_flag = int(out_overflow_flag.item())
        overflow_dropped = int(out_overflow_dropped.item())
        if overflow_flag != 0:
            raise RuntimeError(
                "GPU append buffer overflow (triples): "
                f"capacity={append_capacity:,}, dropped={overflow_dropped:,}, "
                f"chunk_idx={chunk_idx}, task_start={task_start:,}, n_tasks={n_tasks:,}. "
                "Increase --append-capacity or reduce --chunk-tasks."
            )

        candidate_n = int(out_count.item())
        full_prune_blocks = int(out_full_prune_blocks.item())
        active_threads = int(out_active_threads.item())
        bound_pass_threads = int(out_bound_pass_threads.item())
        if dispatch_mode != "hybrid":
            chunk_considered = active_threads
        if candidate_n > append_capacity:
            raise RuntimeError(
                f"Kernel produced invalid candidate count {candidate_n} > append_capacity {append_capacity}"
            )
        if candidate_n > n_tasks and launch_mode == "chunked":
            raise RuntimeError(
                f"Kernel produced invalid candidate count {candidate_n} > n_tasks {n_tasks}"
            )

        if candidate_n > 0:
            last_elevated_chunk_idx = int(chunk_idx)
            ii = out_i[:candidate_n].cpu().numpy()
            jj = out_j[:candidate_n].cpu().numpy()
            kk = out_k[:candidate_n].cpu().numpy()
            for i_idx, j_idx, k_idx in zip(ii, jj, kk):
                entry = (
                    _three_guess_entropy_exact_bits(matrix_u8_cpu, int(i_idx), int(j_idx), int(k_idx)),
                    int(i_idx),
                    int(j_idx),
                    int(k_idx),
                )
                if len(top_heap) < top_k:
                    heapq.heappush(top_heap, entry)
                elif entry[0] > top_heap[0][0]:
                    heapq.heapreplace(top_heap, entry)
                if (
                    answer_mask_arr is not None
                    and top_answer_k > 0
                    and answer_mask_arr[entry[1]]
                    and answer_mask_arr[entry[2]]
                    and answer_mask_arr[entry[3]]
                ):
                    top_answer_seen += 1
                    if len(top_answer_heap) < top_answer_k:
                        heapq.heappush(top_answer_heap, entry)
                        top_answer_heap_updates += 1
                    elif entry[0] > top_answer_heap[0][0]:
                        heapq.heapreplace(top_answer_heap, entry)
                        top_answer_heap_updates += 1

            if len(top_heap) == top_k:
                current_floor_bits = top_heap[0][0]
                current_floor_q = _prune_floor_q_from_bits(current_floor_bits)
            if len(top_answer_heap) == top_answer_k:
                current_answer_floor_bits = top_answer_heap[0][0]
                current_answer_floor_q = _prune_floor_q_from_bits(current_answer_floor_bits)
            else:
                current_answer_floor_bits = -1.0
                current_answer_floor_q = -1
            chunk_best_bits = max((entry[0] for entry in top_heap), default=-1.0)
            if chunk_best_bits > global_best_bits:
                global_best_bits = float(chunk_best_bits)
                last_global_max_chunk_idx = int(chunk_idx)

        if dispatch_mode == "hybrid" and floor_source_mode == "t":
            build_t0 = time.perf_counter()
            ti_next, tj_next, tk_next, add_next, tail_next, sing_next = _build_hybrid_chunk(
                chunk_tasks, current_floor_q, current_answer_floor_q
            )
            cpu_build_ms_last = (time.perf_counter() - build_t0) * 1000.0
            cpu_build_ms_total += max(0.0, cpu_build_ms_last)
            cpu_build_overhang_ms_last = max(0.0, cpu_build_ms_last)  # floor(t) build is fully serialized.
            cpu_build_overhang_ms_total += cpu_build_overhang_ms_last
            cpu_build_samples += 1
            pending_chunk = (
                (ti_next, tj_next, tk_next, add_next, tail_next, sing_next)
                if ti_next.size > 0 else None
            )

        blocks_in_chunk = (n_tasks + BLOCK_THREADS - 1) // BLOCK_THREADS
        full_prune_pct = (
            (100.0 * full_prune_blocks / blocks_in_chunk) if blocks_in_chunk > 0 else 100.0
        )
        prune_thread_pct = (
            100.0 * (1.0 - (bound_pass_threads / active_threads))
            if active_threads > 0 else 100.0
        )
        pruned_threads = max(0, active_threads - bound_pass_threads)
        if dispatch_mode == "hybrid":
            pruned_threads = additional_pruned
            active_threads = n_tasks + additional_pruned
            prune_thread_pct = (100.0 * additional_pruned / active_threads) if active_threads > 0 else 0.0
        else:
            scheduler_pruned_total += 0
        cumulative_pruned_threads += pruned_threads
        cumulative_full_prune_blocks += full_prune_blocks
        cumulative_blocks_considered += blocks_in_chunk
        cumulative_active_threads += active_threads
        cumulative_considered += chunk_considered
        if dispatch_mode == "hybrid" and dispatch_latency_samples > 0:
            queue_wait_line = None
        should_print = (
            progress_mode == "dashboard" or
            (candidate_n > 0) or
            (full_prune_blocks < blocks_in_chunk)
        )
        if should_print:
            if dispatch_mode == "hybrid":
                covered = min(total_triples, processed_tasks_running + scheduler_pruned_total)
                remaining = max(0, total_triples - covered)
                n_chunks_display = max(
                    chunk_idx,
                    chunk_idx + (remaining + max(1, chunk_tasks) - 1) // max(1, chunk_tasks),
                )
            else:
                covered = min(task_start + n_tasks, total_triples)
                n_chunks_display = n_chunks
            pct = 100.0 * covered / total_triples
            floor_bits = current_floor_bits if current_floor_bits >= 0.0 else -1.0
            best_bits = max((entry[0] for entry in top_heap), default=-1.0)
            chunk_ms = (time.perf_counter() - chunk_t0) * 1000.0
            if dispatch_mode == "hybrid" and gpu_chunk_ms_last > 0.0:
                cpu_loop_ms_total += chunk_ms
                cpu_loop_samples += 1
                gpu_exec_ms_total += gpu_chunk_ms_last
                gpu_exec_samples += 1
                cpu_overhead_ms_last = max(0.0, chunk_ms - gpu_chunk_ms_last)
                cpu_overhead_ms_total += cpu_overhead_ms_last
                cpu_overhead_samples += 1
            # Seed baseline after a short warmup to avoid first-launch distortion.
            if baseline_launch_rate is None and chunk_idx >= BASELINE_WARMUP_CHUNKS:
                baseline_launch_rate = float(n_tasks) / max(chunk_ms / 1000.0, 1e-9)
            if dispatch_mode == "hybrid" and gpu_exec_samples > 0:
                cpu_loop_current_ms = chunk_ms
                cpu_loop_total_s = cpu_loop_ms_total / 1000.0
                cpu_loop_avg_ms = cpu_loop_ms_total / max(cpu_loop_samples, 1)

                gpu_exec_current_ms = max(0.0, gpu_chunk_ms_last)
                gpu_exec_total_s = gpu_exec_ms_total / 1000.0
                gpu_exec_avg_ms = gpu_exec_ms_total / max(gpu_exec_samples, 1)

                cpu_build_current_ms = max(0.0, cpu_build_ms_last)
                cpu_build_total_s = cpu_build_ms_total / 1000.0
                cpu_build_avg_ms = cpu_build_ms_total / max(cpu_build_samples, 1) if cpu_build_samples > 0 else 0.0

                cpu_overhead_current_ms = max(0.0, cpu_loop_current_ms - gpu_exec_current_ms)
                cpu_overhead_total_s = cpu_overhead_ms_total / 1000.0
                cpu_overhead_avg_ms = (
                    cpu_overhead_ms_total / max(cpu_overhead_samples, 1)
                    if cpu_overhead_samples > 0 else 0.0
                )

                queue_wait_line = (
                    f"cur {cpu_loop_current_ms:.1f} ms | tot {_fmt_adaptive_duration_labeled(cpu_loop_total_s)} | "
                    f"avg {cpu_loop_avg_ms:.1f} ms"
                    f"\ncur {gpu_exec_current_ms:.1f} ms | tot {_fmt_adaptive_duration_labeled(gpu_exec_total_s)} | "
                    f"avg {gpu_exec_avg_ms:.1f} ms"
                    f"\ncur {cpu_build_current_ms:.1f} ms | tot {_fmt_adaptive_duration_labeled(cpu_build_total_s)} | "
                    f"avg {cpu_build_avg_ms:.1f} ms"
                    f"\ncur {cpu_overhead_current_ms:.1f} ms | tot {_fmt_adaptive_duration_labeled(cpu_overhead_total_s)} | "
                    f"avg {cpu_overhead_avg_ms:.1f} ms"
                )
            _emit_progress(
                progress_mode=progress_mode,
                title=(
                    "GPU 3-word entropy search (hybrid entangled dispatch)"
                    if dispatch_mode == "hybrid" else
                    "GPU 3-word entropy search"
                ),
                chunk_idx=chunk_idx,
                n_chunks=n_chunks_display,
                n_chunks_original=(n_chunks if dispatch_mode == "hybrid" else None),
                pct=pct,
                floor_bits=floor_bits,
                best_bits=best_bits,
                top_k=top_k,
                candidate_n=candidate_n,
                full_prune_blocks=full_prune_blocks,
                blocks_in_chunk=blocks_in_chunk,
                full_prune_pct=full_prune_pct,
                cumulative_full_prune_blocks=cumulative_full_prune_blocks,
                cumulative_blocks_considered=cumulative_blocks_considered,
                pruned_threads=pruned_threads,
                active_threads=active_threads,
                prune_thread_pct=prune_thread_pct,
                cumulative_active_threads=cumulative_active_threads,
                chunk_ms=chunk_ms,
                start_time=run_t0,
                launched_tasks=processed_tasks_running,
                launched_in_chunk=n_tasks,
                total_tasks=total_triples,
                baseline_launch_rate=baseline_launch_rate,
                cumulative_pruned_threads=cumulative_pruned_threads,
                precompute_note=precompute_note,
                prune_count_line=None,
                queue_wait_line=queue_wait_line,
                show_pruning_line=(dispatch_mode != "hybrid"),
                show_prune_n3_line=(dispatch_mode == "hybrid"),
                prune_n3_label=("Pre-dispatch N^3" if dispatch_mode == "hybrid" else "Prune N^3"),
                chunking_label=("Pruned" if dispatch_mode == "hybrid" else "Geometric"),
                pruning_floor_mode=(floor_source_mode if dispatch_mode == "hybrid" else None),
                prune_current_considered=(
                    chunk_considered if dispatch_mode == "hybrid" else active_threads
                ),
                cumulative_prune_considered=(
                    cumulative_considered if dispatch_mode == "hybrid" else cumulative_active_threads
                ),
                prune_tail_current=(additional_tail if dispatch_mode == "hybrid" else None),
                prune_tail_cumulative=(scheduler_pruned_tail_total if dispatch_mode == "hybrid" else None),
                prune_singleton_current=(additional_singleton if dispatch_mode == "hybrid" else None),
                prune_singleton_cumulative=(
                    scheduler_pruned_singleton_total if dispatch_mode == "hybrid" else None
                ),
                last_elevated_chunk_idx=last_elevated_chunk_idx,
                last_global_max_chunk_idx=last_global_max_chunk_idx,
                n_answers=n_answers,
                answer_best_bits=max((e[0] for e in top_answer_heap), default=-1.0) if top_answer_heap else None,
                answer_floor_bits=top_answer_heap[0][0] if len(top_answer_heap) > 0 else None,
            )

        if checkpoint_file and launch_mode == "chunked":
            if dispatch_mode == "hybrid":
                next_task_start = int(processed_tasks_running)
            else:
                next_task_start = int(task_start + n_tasks)
            state = {
                "version": CHECKPOINT_SCHEMA_VERSION,
                "kind": "three_guess",
                "dispatch_mode": dispatch_mode,
                "floor_source_mode": floor_source_mode,
                "total_tasks": int(total_triples),
                "chunk_tasks": int(chunk_tasks),
                "launch_mode": launch_mode,
                "top_k": int(top_k),
                "top_heap_precision": "bits",
                "top_answer_heap_precision": "bits",
                "current_floor_bits": float(current_floor_bits),
                "current_answer_floor_bits": float(current_answer_floor_bits),
                "global_best_bits": float(global_best_bits),
                "current_floor_q": int(current_floor_q),
                "current_answer_floor_q": int(current_answer_floor_q),
                "global_best_q": int(_entropy_bits_to_q(global_best_bits)) if global_best_bits >= 0.0 else -1,
                "top_heap": [list(x) for x in top_heap],
                "top_answer_k": int(top_answer_k),
                "top_answer_heap": [list(x) for x in top_answer_heap],
                "top_answer_seen": int(top_answer_seen),
                "top_answer_heap_updates": int(top_answer_heap_updates),
                "last_elevated_chunk_idx": (
                    int(last_elevated_chunk_idx) if last_elevated_chunk_idx is not None else None
                ),
                "last_global_max_chunk_idx": (
                    int(last_global_max_chunk_idx) if last_global_max_chunk_idx is not None else None
                ),
                "next_task_start": next_task_start,
                "next_chunk_idx": int(chunk_idx + 1),
                "elapsed_s": float(max(0.0, time.perf_counter() - run_t0)),
                "baseline_launch_rate": baseline_launch_rate,
                "baseline_is_warmup_safe": bool(baseline_launch_rate is not None),
                "cumulative_pruned_threads": int(cumulative_pruned_threads),
                "cumulative_full_prune_blocks": int(cumulative_full_prune_blocks),
                "cumulative_blocks_considered": int(cumulative_blocks_considered),
                "cumulative_active_threads": int(cumulative_active_threads),
                "scheduler_pruned_total": int(scheduler_pruned_total),
                "scheduler_pruned_tail_total": int(scheduler_pruned_tail_total),
                "scheduler_pruned_singleton_total": int(scheduler_pruned_singleton_total),
                "cumulative_considered": int(cumulative_considered),
                "dispatch_latency_ms_total": float(dispatch_latency_ms_total),
                "dispatch_latency_samples": int(dispatch_latency_samples),
                "cpu_loop_ms_total": float(cpu_loop_ms_total),
                "cpu_loop_samples": int(cpu_loop_samples),
                "cpu_build_ms_total": float(cpu_build_ms_total),
                "cpu_build_overhang_ms_total": float(cpu_build_overhang_ms_total),
                "cpu_build_samples": int(cpu_build_samples),
                "gpu_exec_ms_total": float(gpu_exec_ms_total),
                "gpu_exec_samples": int(gpu_exec_samples),
                "cpu_overhead_ms_total": float(cpu_overhead_ms_total),
                "cpu_overhead_samples": int(cpu_overhead_samples),
                "chunk_non_gpu_ms_total": float(chunk_non_gpu_ms_total),
                "chunk_non_gpu_samples": int(chunk_non_gpu_samples),
                "sched_i": int(sched_i) if dispatch_mode == "hybrid" else None,
                "sched_j": int(sched_j) if dispatch_mode == "hybrid" else None,
                "sched_k": int(sched_k) if dispatch_mode == "hybrid" else None,
                "completed": bool(next_task_start >= total_triples),
            }
            _save_checkpoint(checkpoint_file, state)

    if dispatch_mode == "hybrid" and dispatch_latency_samples > 0 and progress_mode != "off":
        elapsed_s = max(0.0, time.perf_counter() - run_t0)
        dispatch_latency_pct = 100.0 * dispatch_latency_ms_total / max(elapsed_s * 1000.0, 1.0)
        print(
            f"Dispatch latency summary [floor({floor_source_mode})]: "
            f"{_fmt_dhhmm(dispatch_latency_ms_total / 1000.0)} "
            f"({dispatch_latency_pct:.2f}% runtime)",
            flush=True,
        )

    results = []
    for entropy_bits_val, i_idx, j_idx, k_idx in top_heap:
        results.append(
            (
                float(entropy_bits_val),
                int(i_idx),
                int(j_idx),
                int(k_idx),
            )
        )

    results.sort(reverse=True)
    top_answer_results = [
        (
            float(entropy_bits_val),
            int(i_idx),
            int(j_idx),
            int(k_idx),
        )
        for entropy_bits_val, i_idx, j_idx, k_idx in sorted(top_answer_heap, reverse=True)
    ]
    elapsed_s_final = max(0.0, time.perf_counter() - run_t0)
    prune_considered_final = (
        int(cumulative_considered) if dispatch_mode == "hybrid" else int(cumulative_active_threads)
    )
    prune_pct_final = 100.0 * cumulative_pruned_threads / max(prune_considered_final, 1)
    dispatch_latency_pct_final = 100.0 * dispatch_latency_ms_total / max(elapsed_s_final * 1000.0, 1.0)
    stats = {
        "dispatch_mode": dispatch_mode,
        "floor_source_mode": floor_source_mode,
        "total_triples": int(total_triples),
        "floor_bits": float(current_floor_bits) if current_floor_bits >= 0.0 else -1.0,
        "answer_floor_bits": float(current_answer_floor_bits) if current_answer_floor_bits >= 0.0 else -1.0,
        "elapsed_s": float(elapsed_s_final),
        "cumulative_pruned_threads": int(cumulative_pruned_threads),
        "cumulative_considered": int(prune_considered_final),
        "cumulative_prune_pct": float(prune_pct_final),
        "cumulative_full_prune_blocks": int(cumulative_full_prune_blocks),
        "cumulative_blocks_considered": int(cumulative_blocks_considered),
        "dispatch_latency_ms_total": float(dispatch_latency_ms_total),
        "dispatch_latency_pct_runtime": float(dispatch_latency_pct_final),
        "top_answer_k": int(top_answer_k),
        "top_answer_seen": int(top_answer_seen),
        "top_answer_heap_updates": int(top_answer_heap_updates),
        "top_answer_results": top_answer_results,
    }
    if checkpoint_file and launch_mode == "chunked":
        # Persist a terminal checkpoint snapshot so completion state is explicit.
        final_state = {
            "version": CHECKPOINT_SCHEMA_VERSION,
            "kind": "three_guess",
            "dispatch_mode": dispatch_mode,
            "floor_source_mode": floor_source_mode,
            "total_tasks": int(total_triples),
            "chunk_tasks": int(chunk_tasks),
            "launch_mode": launch_mode,
            "top_k": int(top_k),
            "top_heap_precision": "bits",
            "top_answer_heap_precision": "bits",
            "current_floor_bits": float(current_floor_bits),
            "current_answer_floor_bits": float(current_answer_floor_bits),
            "global_best_bits": float(global_best_bits),
            "current_floor_q": int(current_floor_q),
            "current_answer_floor_q": int(current_answer_floor_q),
            "global_best_q": int(_entropy_bits_to_q(global_best_bits)) if global_best_bits >= 0.0 else -1,
            "top_heap": [list(x) for x in top_heap],
            "top_answer_k": int(top_answer_k),
            "top_answer_heap": [list(x) for x in top_answer_heap],
            "top_answer_seen": int(top_answer_seen),
            "top_answer_heap_updates": int(top_answer_heap_updates),
            "last_elevated_chunk_idx": (
                int(last_elevated_chunk_idx) if last_elevated_chunk_idx is not None else None
            ),
            "last_global_max_chunk_idx": (
                int(last_global_max_chunk_idx) if last_global_max_chunk_idx is not None else None
            ),
            "next_task_start": int(total_triples),
            "next_chunk_idx": int(n_chunks + 1),
            "elapsed_s": float(elapsed_s_final),
            "baseline_launch_rate": baseline_launch_rate,
            "baseline_is_warmup_safe": bool(baseline_launch_rate is not None),
            "cumulative_pruned_threads": int(cumulative_pruned_threads),
            "cumulative_full_prune_blocks": int(cumulative_full_prune_blocks),
            "cumulative_blocks_considered": int(cumulative_blocks_considered),
            "cumulative_active_threads": int(cumulative_active_threads),
            "scheduler_pruned_total": int(scheduler_pruned_total),
            "scheduler_pruned_tail_total": int(scheduler_pruned_tail_total),
            "scheduler_pruned_singleton_total": int(scheduler_pruned_singleton_total),
            "cumulative_considered": int(prune_considered_final),
            "dispatch_latency_ms_total": float(dispatch_latency_ms_total),
            "dispatch_latency_samples": int(dispatch_latency_samples),
            "cpu_loop_ms_total": float(cpu_loop_ms_total),
            "cpu_loop_samples": int(cpu_loop_samples),
            "cpu_build_ms_total": float(cpu_build_ms_total),
            "cpu_build_overhang_ms_total": float(cpu_build_overhang_ms_total),
            "cpu_build_samples": int(cpu_build_samples),
            "gpu_exec_ms_total": float(gpu_exec_ms_total),
            "gpu_exec_samples": int(gpu_exec_samples),
            "cpu_overhead_ms_total": float(cpu_overhead_ms_total),
            "cpu_overhead_samples": int(cpu_overhead_samples),
            "chunk_non_gpu_ms_total": float(chunk_non_gpu_ms_total),
            "chunk_non_gpu_samples": int(chunk_non_gpu_samples),
            "sched_i": int(sched_i) if dispatch_mode == "hybrid" else None,
            "sched_j": int(sched_j) if dispatch_mode == "hybrid" else None,
            "sched_k": int(sched_k) if dispatch_mode == "hybrid" else None,
            "completed": True,
        }
        _save_checkpoint(checkpoint_file, final_state)
        final_snapshot_file = _save_timestamped_checkpoint_snapshot(checkpoint_file, final_state)
        stats["final_checkpoint_file"] = final_snapshot_file
    if return_stats:
        return results, stats
    return results
