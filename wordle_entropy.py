"""
wordle_entropy.py

Unified CLI for Wordle entropy analysis.

Modes:
-words 1 (default): top single-guess entropy words
-words 2: top two-guess non-adaptive entropy pairs
-words 3: top three-guess non-adaptive entropy triples (very expensive, strict mode)

The -words 3 mode uses strict pruning that guarantees finding the exact top 50 triples.
It will never miss a triple that belongs in the top 50.

Optional:
-verbose: show individual entropies and first-word cost for pair/triple outputs.
-pair WORD1 WORD2: evaluate one specific two-guess pair; overrides -words.
-triple WORD1 WORD2 WORD3: evaluate one specific three-guess combo;
  overrides -words.
-force: skip confirmation prompt for -words 3.
"""

import argparse
from collections import deque
import hashlib
import heapq
import json
import multiprocessing as mp
import os
import shutil
import sys
import time

import numpy as np
from tqdm import tqdm

from src.entropy import single_guess_entropy, three_guess_entropy, two_guess_entropy
from src.patterns import load_or_build_matrix
from src.words import load_words


TOP_SINGLE = 20
TOP_PAIRS = 50
TOP_TRIPLES = 50
TOP_ANSWER_TRIPLES = 5
DEFAULT_HISTORY_SECONDS = 30.0
DASHBOARD_REFRESH_SECONDS = 1.0
INITIAL_ETT_MIN_ELAPSED_S = 90.0
INITIAL_ETT_MIN_CHECKED = 10_000_000
BASELINE_MODEL_VERSION = 2
BASELINE_SPEED_STABILITY_MAX_REL_DRIFT = 0.20
THREE_GUESS_CHECKPOINT_SCHEMA = 2
THREE_GUESS_PRUNING_MODEL = "singleton+inner-tail-v2"


_THREE_WORKER_STATE = {}
_TWO_WORKER_STATE = {}


def _pair_row_id(i: int, j: int, n_allowed: int) -> int:
    return i * n_allowed - (i * (i + 1)) // 2 + (j - i - 1)


def _load_h12_cache_for_sorted(sorted_indices: np.ndarray, n_allowed: int, n_answers: int):
    """Load GPU-built H12 cache if compatible with current sorted order."""
    npy_path = ".gpu_h12_cache.npy"
    meta_path = ".gpu_h12_cache.meta.json"
    if not (os.path.exists(npy_path) and os.path.exists(meta_path)):
        return None
    try:
        with open(meta_path, "r", encoding="utf-8") as handle:
            meta = json.load(handle)
        expected_pairs = n_allowed * (n_allowed - 1) // 2
        sorted_idx_cpu = sorted_indices.astype(np.int32, copy=False)
        sig = hashlib.sha1(sorted_idx_cpu.tobytes()).hexdigest()
        ok = (
            int(meta.get("n_allowed", -1)) == n_allowed
            and int(meta.get("n_answers", -1)) == n_answers
            and int(meta.get("total_pairs", -1)) == expected_pairs
            and meta.get("sorted_indices_sha1", "") == sig
        )
        if not ok:
            return None
        arr = np.load(npy_path, mmap_mode="r")
        if arr.dtype != np.int32 or arr.size != expected_pairs:
            return None
        return arr
    except (OSError, json.JSONDecodeError, ValueError):
        return None


def _pct(cur, total):
    if total <= 0:
        return 0.0
    return 100.0 * cur / total


def _fmt_frac(cur, total, width):
    return f"{cur:>{width},}/{total:>{width},}"


def _compact_int(value):
    v = float(value)
    for suffix, scale in (("T", 1e12), ("B", 1e9), ("M", 1e6), ("k", 1e3)):
        if v >= scale:
            return f"{v/scale:.2f}{suffix}"
    return f"{int(v)}"


def _fmt_ddhhmm(seconds):
    total = max(0, int(seconds))
    days = total // 86400
    hours = (total % 86400) // 3600
    minutes = (total % 3600) // 60
    return f"{days:02d}:{hours:02d}:{minutes:02d}"


def _fmt_signed_ddhhmm(seconds):
    sign = "-" if seconds < 0 else "+"
    return f"{sign}{_fmt_ddhhmm(abs(seconds))}"


def _fmt_pct_or_na(value):
    if value is None:
        return "  N/A "
    return f"{value:5.1f}%"


def _fmt_kps(kps, warming=False):
    if warming:
        return "warming"
    if kps is None or kps <= 0:
        return "N/A"
    return f"{kps/1000:.1f}k"


def _compact_same(num, den):
    """Format num and den with the same k/M/B/T suffix, chosen by the larger value."""
    fv = float(max(abs(num), abs(den)))
    for suffix, scale in (("T", 1e12), ("B", 1e9), ("M", 1e6), ("k", 1e3)):
        if fv >= scale:
            return f"{float(num)/scale:.2f}{suffix}", f"{float(den)/scale:.2f}{suffix}"
    return f"{int(num)}", f"{int(den)}"


def _prune_cell(num, den):
    """Format a pruning cell: num/den pct with same suffix."""
    if den <= 0:
        return "N/A"
    n_s, d_s = _compact_same(num, den)
    pct = 100.0 * num / den
    return f"{n_s}/{d_s} {f'{pct:.1f}%':>5}"


def _prune_table_section(rows_data):
    """
    Build formatted pruning cells with per-column numerator right-alignment.

    rows_data: list of (label, cur_num, cur_den, cum_cons_num, cum_cons_den, cum_total_num, cum_total_den)
    Returns: list of (label, cur_cell, cum_cons_cell, cum_total_cell)
    """
    # Compute numerator strings per column
    col_num_strs = [[], [], []]  # cur, cum_cons, cum_total
    col_den_strs = [[], [], []]
    col_pcts = [[], [], []]
    for label, cur_n, cur_d, ccon_n, ccon_d, ctot_n, ctot_d in rows_data:
        for col_idx, (num, den) in enumerate([(cur_n, cur_d), (ccon_n, ccon_d), (ctot_n, ctot_d)]):
            if den <= 0:
                col_num_strs[col_idx].append(None)
                col_den_strs[col_idx].append(None)
                col_pcts[col_idx].append(None)
            else:
                n_s, d_s = _compact_same(num, den)
                col_num_strs[col_idx].append(n_s)
                col_den_strs[col_idx].append(d_s)
                col_pcts[col_idx].append(100.0 * num / den)
    # Per column, find max numerator width
    col_max_w = []
    for col_idx in range(3):
        max_w = max((len(s) for s in col_num_strs[col_idx] if s is not None), default=3)
        col_max_w.append(max_w)
    # Build cells
    result = []
    for row_idx, (label, *_) in enumerate(rows_data):
        cells = []
        for col_idx in range(3):
            n_s = col_num_strs[col_idx][row_idx]
            d_s = col_den_strs[col_idx][row_idx]
            pct = col_pcts[col_idx][row_idx]
            num_w = col_max_w[col_idx]
            if n_s is None:
                cells.append("N/A")
            else:
                cells.append(f"{n_s:>{num_w}}/{d_s} {f'{pct:.1f}%':>5}")
        result.append((label, cells[0], cells[1], cells[2]))
    return result


def _header_box(title, lines):
    inner_w = max(len(title), *(len(str(line)) for line in lines))
    sep = "+" + "-" * (inner_w + 2) + "+"
    out = [sep, f"| {title:^{inner_w}} |", sep]
    for line in lines:
        out.append(f"| {str(line):<{inner_w}} |")
    out.append(sep)
    return out


def _render_dashboard(
    *,
    worker_count,
    chunk_size,
    elapsed,
    history_seconds,
    allowed_count,
    answer_count,
    l1_pct,
    l2_pct,
    completed_i,
    outer_total,
    current_mid_done,
    current_mid_total,
    possible_j_completed,
    possible_j_total,
    p2_singleton_last,
    p2_singleton_all,
    p2_first_singleton_j_last,
    p2_last_row_len,
    p2_relaxed_wrong_last,
    p2_relaxed_false_skip_all,
    p2_possible_j_for_wrong_all,
    lvl1_cur_pruned,
    lvl1_cur_total,
    lvl1_all_pruned,
    lvl1_all_total,
    lvl2_cur_pruned,
    lvl2_cur_total,
    lvl2_all_pruned,
    lvl2_all_total,
    lvl3_cur_pruned,
    lvl3_cur_total,
    lvl3_all_pruned,
    lvl3_all_total,
    total_triples,
    lvl1_all_k_equiv,
    lvl2_all_k_equiv,
    lvl3_all_k_equiv,
    prune_j_last,
    prune_j_all,
    prune_k_last,
    prune_k_all,
    speed_cur,
    speed_all,
    baseline_kps,
    observed_kps,
    projected_kps,
    eta_s,
    ett_s,
    eta_extrap_s,
    ett_extrap_s,
    initial_ett_s,
    checked,
    saved_k_equiv,
    tt_saved_clock_s,
    tt_saved_core_s,
    floor,
    floor_50th,
    answer_floor,
    answer_floor_5th,
    answer_heap_size,
    answer_best,
    global_best,
    answer_checked,
    max_entropy,
    last_floor_delta,
    last_floor_lift_elapsed,
    best_floor_delta,
    best_floor_lift_elapsed,
    answer_last_floor_delta,
    answer_last_floor_lift_elapsed,
    answer_best_floor_delta,
    answer_best_floor_lift_elapsed,
    recent_samples,
    sched_dispatch_last_s,
    sched_dispatch_all_s,
    worker_wait_last_s,
    worker_wait_all_s,
    result_process_last_s,
    result_process_all_s,
    pending_fill_pct,
    max_pending_cap,
    starvation_events,
    cur_saved_k_equiv,
    cur_considered_k_equiv,
):
    worker_elapsed = elapsed * worker_count
    worker_ett = ett_s * worker_count
    mid_cur_pct = _pct(current_mid_done, current_mid_total)
    original_eta_s = None if initial_ett_s is None else max(0.0, initial_ett_s - elapsed)
    original_ett_core_s = None if initial_ett_s is None else (initial_ett_s * worker_count)
    projected_ett_core_s = None if ett_extrap_s is None else (ett_extrap_s * worker_count)

    def _pct_counts(num, den):
        return 100.0 * num / den if den > 0 else 0.0

    def _ratio_with_pct(num, den):
        if den <= 0:
            return "N/A"
        return f"{int(num):,}/{int(den):,} ({_pct_counts(num, den):5.1f}%)"

    def _ratio_with_pct_compact(num, den):
        if den <= 0:
            return "N/A"
        return f"{_compact_int(num)}/{_compact_int(den)} ({_pct_counts(num, den):5.1f}%)"

    def _ratio_plain(num, den, *, compact=False):
        if den <= 0:
            return "N/A"
        left = _compact_int(num) if compact else f"{int(num):,}"
        right = _compact_int(den) if compact else f"{int(den):,}"
        return f"{left}/{right} {_pct_counts(num, den):4.1f}%"

    def _clip(text, width, align):
        text = str(text)
        if len(text) <= width:
            return f"{text:<{width}}" if align == "left" else f"{text:>{width}}"
        if width <= 3:
            return text[:width]
        if align == "left":
            return text[: width - 3] + "..."
        return "..." + text[-(width - 3):]

    def _table(title, headers, rows, widths, aligns, center_headers=True):
        if widths is None:
            widths = []
            for col_idx, header in enumerate(headers):
                col_vals = [str(row[col_idx]) for row in rows] if rows else []
                widths.append(max(len(str(header)), *(len(v) for v in col_vals)))
        sep = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
        out = [sep, f"| {title:^{len(sep) - 4}} |", sep]
        header_cells = [
            (f"{str(h):^{w}}" if center_headers else _clip(h, w, "left"))
            for h, w in zip(headers, widths)
        ]
        out.append("| " + " | ".join(header_cells) + " |")
        out.append(sep)
        for row in rows:
            cells = [_clip(v, w, a) for v, w, a in zip(row, widths, aligns)]
            out.append("| " + " | ".join(cells) + " |")
        out.append(sep)
        return out

    def _box(title, rows, width):
        sep = "+" + "-" * (width + 2) + "+"
        out = [sep, f"| {title:^{width}} |", sep]
        for row in rows:
            out.append(f"| {_clip(row, width, 'left')} |")
        out.append(sep)
        return out

    total_pruned_k_equiv = lvl1_all_k_equiv + lvl2_all_k_equiv
    considered_k_equiv = checked + saved_k_equiv

    floor_live_s = f"{floor:.4f}" if floor is not None else "N/A"
    floor_50_s = f"{floor_50th:.4f}" if floor_50th is not None else "N/A"
    floor_ans_s = f"{answer_floor:.4f}" if answer_floor is not None else "N/A"
    floor_ans5_s = f"{answer_floor_5th:.4f}" if answer_floor_5th is not None else "N/A"
    answer_best_s = f"{answer_best:.4f}" if answer_best is not None else "N/A"
    global_best_s = f"{global_best:.4f}" if global_best is not None else "N/A"
    done_total = checked + saved_k_equiv
    revised_total = max(0, total_triples - saved_k_equiv)

    out = []
    out.extend(
        _header_box(
            "Wordle 3-guess CPU Strict",
            [
                f"{allowed_count:,} allowed | {answer_count:,} answers | theoretical max entropy {max_entropy:.4f}",
                f"cores: {worker_count} | queue depth: {chunk_size} | update: {int(history_seconds)}s",
            ],
        )
    )
    out.append("")

    done_total_str = f"{_compact_int(done_total)}/{_compact_int(total_triples)}"
    done_revised_str = f"{_compact_int(done_total)}/{_compact_int(revised_total)}" if revised_total > 0 else "N/A"
    pct_total_str = f"{_pct_counts(done_total, total_triples):4.1f}%"
    pct_revised_str = f"{_pct_counts(done_total, revised_total):4.1f}%" if revised_total > 0 else "N/A"
    progress_rows = [
        ("Triples", done_total_str, done_revised_str),
        ("%", pct_total_str, pct_revised_str),
    ]
    prog_widths = (13, 19, 19)
    prog_headers = ("Progress", "Done / Total", "Done / Revised")
    prog_aligns = ("left", "right", "right")
    _sep_prog = "+" + "+".join("-" * (w + 2) for w in prog_widths) + "+"
    out.append("Progress")
    out.append(_sep_prog)
    out.append("| " + " | ".join(f"{h:^{w}}" for h, w in zip(prog_headers, prog_widths)) + " |")
    out.append(_sep_prog)
    for r in progress_rows:
        out.append(
            "| " + " | ".join(
                f"{str(v):<{w}}" if a == "left" else f"{str(v):>{w}}"
                for v, w, a in zip(r, prog_widths, prog_aligns)
            ) + " |"
        )
    out.append(_sep_prog)
    out.append("")

    prune_data = [
        ("Tail prune", lvl2_cur_pruned, lvl2_cur_total, lvl2_all_k_equiv, considered_k_equiv, lvl2_all_k_equiv, total_triples),
        ("Singleton", lvl1_cur_pruned, lvl1_cur_total, lvl1_all_k_equiv, considered_k_equiv, lvl1_all_k_equiv, total_triples),
        ("Total triples", cur_saved_k_equiv, cur_considered_k_equiv, total_pruned_k_equiv, considered_k_equiv, total_pruned_k_equiv, total_triples),
    ]
    prune_formatted = _prune_table_section(prune_data)
    prune_widths = (13, 20, 23, 21)
    _sep_prune = "+" + "+".join("-" * (w + 2) for w in prune_widths) + "+"
    prune_headers = ("Rule", "Current (considered)", "Cumulative (considered)", "Cumulative (total)")
    out.append("Pruning")
    out.append(_sep_prune)
    out.append("| " + " | ".join(f"{h:^{w}}" for h, w in zip(prune_headers, prune_widths)) + " |")
    out.append(_sep_prune)
    for label, cur_cell, cum_cons_cell, cum_total_cell in prune_formatted:
        cells = [label, cur_cell, cum_cons_cell, cum_total_cell]
        out.append(
            "| " + " | ".join(
                f"{str(v):<{w}}" if a == "left" else f"{str(v):>{w}}"
                for v, w, a in zip(cells, prune_widths, ("left", "right", "right", "right"))
            ) + " |"
        )
    out.append(_sep_prune)
    out.append("")

    def _promo(delta, elapsed_s):
        if delta is None or elapsed_s is None:
            return "N/A"
        return f"+{delta:.4f} {_fmt_ddhhmm(elapsed_s)}"

    floor_rows = [
        (
            "Global",
            global_best_s,
            floor_50_s,
            _promo(last_floor_delta, last_floor_lift_elapsed),
            _promo(best_floor_delta, best_floor_lift_elapsed),
        ),
        (
            "+++",
            answer_best_s,
            floor_ans5_s,
            _promo(answer_last_floor_delta, answer_last_floor_lift_elapsed),
            _promo(answer_best_floor_delta, answer_best_floor_lift_elapsed),
        ),
    ]
    floor_widths = (6, 7, 7, 16, 16)
    floor_headers = ("Heap", "Top", "Bottom", "Last Promote", "Last Top Promote")
    _sep_floor = "+" + "+".join("-" * (w + 2) for w in floor_widths) + "+"
    out.append("Floor")
    out.append(_sep_floor)
    out.append("| " + " | ".join(f"{h:^{w}}" for h, w in zip(floor_headers, floor_widths)) + " |")
    out.append(_sep_floor)
    for r in floor_rows:
        out.append(
            "| " + " | ".join(
                f"{str(v):<{w}}" if a == "left" else f"{str(v):>{w}}"
                for v, w, a in zip(r, floor_widths, ("left", "right", "right", "right", "right"))
            ) + " |"
        )
    out.append(_sep_floor)
    out.append("")

    current_delta_s = (ett_s - initial_ett_s) if initial_ett_s is not None else None
    projected_delta_s = (
        (ett_extrap_s - initial_ett_s)
        if (initial_ett_s is not None and ett_extrap_s is not None)
        else None
    )
    current_delta_pct = (
        (100.0 * current_delta_s / max(initial_ett_s, 1e-9))
        if current_delta_s is not None
        else None
    )
    projected_delta_pct = (
        (100.0 * projected_delta_s / max(initial_ett_s, 1e-9))
        if projected_delta_s is not None
        else None
    )

    timing_rows = [
        (
            "Original",
            _fmt_ddhhmm(elapsed),
            _fmt_ddhhmm(original_eta_s) if original_eta_s is not None else "N/A",
            _fmt_ddhhmm(initial_ett_s) if initial_ett_s is not None else "N/A",
            _fmt_kps(baseline_kps, warming=(initial_ett_s is None)),
            "",
            "",
        ),
        (
            "To Date",
            _fmt_ddhhmm(elapsed),
            _fmt_ddhhmm(eta_s),
            _fmt_ddhhmm(ett_s),
            _fmt_kps(observed_kps),
            _fmt_signed_ddhhmm(current_delta_s) if current_delta_s is not None else "N/A",
            f"{current_delta_pct:+.1f}%" if current_delta_pct is not None else "N/A",
        ),
        (
            "Projected",
            _fmt_ddhhmm(elapsed),
            _fmt_ddhhmm(eta_extrap_s) if eta_extrap_s is not None else "N/A",
            _fmt_ddhhmm(ett_extrap_s) if ett_extrap_s is not None else "N/A",
            _fmt_kps(projected_kps, warming=(initial_ett_s is None)),
            _fmt_signed_ddhhmm(projected_delta_s) if projected_delta_s is not None else "N/A",
            f"{projected_delta_pct:+.1f}%" if projected_delta_pct is not None else "N/A",
        ),
    ]
    timing_widths = (9, 8, 8, 8, 6, 9, 7)
    timing_headers = ("Track", "Elapsed", "ETA", "ETT", "Rate", "Delta", "Delta %")
    _sep_timing = "+" + "+".join("-" * (w + 2) for w in timing_widths) + "+"
    out.append("Timing")
    out.append(_sep_timing)
    out.append("| " + " | ".join(f"{h:^{w}}" for h, w in zip(timing_headers, timing_widths)) + " |")
    out.append(_sep_timing)
    for r in timing_rows:
        out.append(
            "| " + " | ".join(
                (f"{str(v)[:w]:<{w}}" if a == "left" else f"{str(v)[-w:]:>{w}}")
                for v, w, a in zip(r, timing_widths, ("left", "left", "left", "left", "left", "left", "right"))
            ) + " |"
        )
    out.append(_sep_timing)
    out.append("")

    runtime_widths = (24, 45)
    _sep_rt = "+" + "+".join("-" * (w + 2) for w in runtime_widths) + "+"
    runtime_rows = [
        ("Speed (aggregate)", f"cur {speed_cur/1000:.1f}k | all {speed_all/1000:.1f}k  triples/sec"),
        ("Saved / Checked", f"{_compact_int(saved_k_equiv)} / {_compact_int(checked)} ({100.0*saved_k_equiv/max(checked+saved_k_equiv,1):.1f}% saved)"),
        ("Dispatch / Wait / Merge", f"{_fmt_ddhhmm(sched_dispatch_all_s)} / {_fmt_ddhhmm(worker_wait_all_s)} / {_fmt_ddhhmm(result_process_all_s)}"),
        ("Queue fill / Starvation", f"{pending_fill_pct:.1f}% of {max_pending_cap} | stv {starvation_events}"),
    ]
    out.append("Runtime")
    out.append(_sep_rt)
    out.append("| " + " | ".join(f"{h:^{w}}" for h, w in zip(("Metric", "Value"), runtime_widths)) + " |")
    out.append(_sep_rt)
    for r in runtime_rows:
        out.append(
            "| " + " | ".join(
                f"{str(v):<{w}}"
                for v, w in zip(r, runtime_widths)
            ) + " |"
        )
    out.append(_sep_rt)

    return "\n".join(out)


def _render_dashboard_compact(
    *,
    width,
    elapsed,
    history_seconds,
    allowed_count,
    answer_count,
    worker_count,
    chunk_size,
    l1_pct,
    l2_pct,
    completed_i,
    outer_total,
    current_mid_done,
    current_mid_total,
    possible_j_completed,
    possible_j_total,
    lvl1_cur_pruned,
    lvl1_cur_total,
    lvl1_all_pruned,
    lvl1_all_total,
    lvl2_cur_pruned,
    lvl2_cur_total,
    lvl2_all_pruned,
    lvl2_all_total,
    lvl3_cur_pruned,
    lvl3_cur_total,
    lvl3_all_pruned,
    lvl3_all_total,
    total_triples,
    lvl1_all_k_equiv,
    lvl2_all_k_equiv,
    lvl3_all_k_equiv,
    cur_singleton_saved_k_equiv,
    cur_tail_saved_k_equiv,
    cur_saved_k_equiv,
    cur_considered_k_equiv,
    prune_j_last,
    prune_j_all,
    prune_k_last,
    prune_k_all,
    speed_cur,
    speed_all,
    worker_speed_cur_per,
    worker_speed_all_per,
    worker_fill_cur_pct,
    worker_fill_all_pct,
    overhead_cur_pct,
    overhead_all_pct,
    baseline_kps,
    observed_kps,
    projected_kps,
    eta_s,
    ett_s,
    initial_ett_s,
    eta_extrap_s,
    ett_extrap_s,
    checked,
    saved_k_equiv,
    floor,
    floor_50th,
    answer_floor,
    answer_floor_5th,
    answer_heap_size,
    answer_best,
    answer_checked,
    global_best,
    max_entropy,
    last_floor_delta,
    last_floor_lift_elapsed,
    best_floor_delta,
    best_floor_lift_elapsed,
    answer_last_floor_delta,
    answer_last_floor_lift_elapsed,
    answer_best_floor_delta,
    answer_best_floor_lift_elapsed,
    sched_dispatch_all_s,
    worker_wait_all_s,
    result_process_all_s,
    pending_fill_pct,
    max_pending_cap,
    starvation_events,
):
    def _pct_counts(num, den):
        return 100.0 * num / den if den > 0 else 0.0

    def _ratio_with_pct(num, den):
        if den <= 0:
            return "N/A"
        return f"{_compact_int(num)}/{_compact_int(den)} ({_pct_counts(num, den):5.1f}%)"

    def _ratio_short(num, den, pct_decimals=1):
        if den <= 0:
            return "N/A"

        def _k(v):
            fv = float(v)
            if fv >= 1e12:
                return f"{fv/1e12:.0f}T"
            if fv >= 1e9:
                return f"{fv/1e9:.0f}B"
            if fv >= 1e6:
                return f"{fv/1e6:.1f}M"
            if fv >= 1e3:
                return f"{fv/1e3:.1f}k"
            return f"{int(fv)}"

        pct = _pct_counts(num, den)
        pct_w = 5 if pct_decimals == 1 else max(5, pct_decimals + 3)
        return f"{_k(num)}/{_k(den)} {pct:{pct_w}.{pct_decimals}f}%"

    def _count_short(num, den):
        def _k(v):
            fv = float(v)
            if fv >= 1e9:
                return f"{fv/1e9:.0f}B"
            if fv >= 1e6:
                return f"{fv/1e6:.0f}M"
            if fv >= 1e3:
                return f"{fv/1e3:.0f}k"
            return f"{int(fv)}"
        return f"{_k(num)}/{_k(den)}"

    def _count_mixed(num, den):
        # Keep k-scale values explicit, abbreviate only large denominators.
        den_s = f"{den:,}" if den < 1_000_000 else _compact_int(den)
        return f"{num:,}/{den_s}"

    def _signed_pct(delta, base):
        if delta is None or base is None:
            return "N/A"
        return f"{(100.0 * delta / max(base, 1e-9)):+.1f}%"

    def _fmt_kps(kps, warming=False):
        if warming:
            return "warming"
        if kps is None or kps <= 0:
            return "N/A"
        return f"{kps/1000:.1f}k"

    def row(s):
        if len(s) > width:
            s = s[: width - 3] + "..."
        return f"| {s:<{width}} |"

    def _clip(text, w):
        text = str(text)
        if len(text) <= w:
            return f"{text:<{w}}"
        if w <= 3:
            return text[:w]
        return text[: w - 3] + "..."

    def _clip_center(text, w):
        text = str(text)
        if len(text) <= w:
            return f"{text:^{w}}"
        if w <= 3:
            return text[:w]
        return text[: w - 3] + "..."

    def _table(headers, widths, rows, aligns=None, stretch_from=None):
        widths = list(widths)
        # Optional stretch; default keeps each box as narrow as its own layout.
        if stretch_from is not None:
            current_inner = sum(widths) + 3 * len(widths) + 2
            if current_inner < width and widths:
                extra = width - current_inner
                start_col = max(0, min(int(stretch_from), len(widths) - 1))
                span = len(widths) - start_col
                if span <= 0:
                    widths[-1] += extra
                else:
                    per = extra // span
                    rem = extra % span
                    for idx in range(start_col, len(widths)):
                        widths[idx] += per
                        if rem > 0:
                            widths[idx] += 1
                            rem -= 1
        sep_t = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
        out = [sep_t]
        out.append("| " + " | ".join(_clip_center(h, w) for h, w in zip(headers, widths)) + " |")
        out.append(sep_t)
        if aligns is None:
            aligns = ["left"] * len(widths)

        def _cell(v, w, a):
            t = str(v)
            if len(t) > w:
                t = _clip(t, w).strip()
            if a == "right":
                return f"{t:>{w}}"
            return f"{t:<{w}}"

        for r in rows:
            out.append("| " + " | ".join(_cell(v, w, a) for v, w, a in zip(r, widths, aligns)) + " |")
        out.append(sep_t)
        return out

    lines = []
    lines.extend(
        _header_box(
            "Wordle 3-guess CPU Strict",
            [
                f"{allowed_count:,} allowed | {answer_count:,} answers | theoretical max entropy {max_entropy:.4f}",
                f"cores: {worker_count} | queue depth: {chunk_size} | update: {int(history_seconds)}s",
            ],
        )
    )
    lines.append("")

    done_total = checked + saved_k_equiv
    revised_total = max(0, total_triples - saved_k_equiv)
    done_total_str = f"{_compact_int(done_total)}/{_compact_int(total_triples)}"
    done_revised_str = f"{_compact_int(done_total)}/{_compact_int(revised_total)}" if revised_total > 0 else "N/A"
    pct_total_str = f"{_pct_counts(done_total, total_triples):4.1f}%"
    pct_revised_str = f"{_pct_counts(done_total, revised_total):4.1f}%" if revised_total > 0 else "N/A"
    progress_rows = [
        ("Triples", done_total_str, done_revised_str),
        ("%", pct_total_str, pct_revised_str),
    ]
    prog_widths = (13, 19, 19)
    prog_headers = ("Progress", "Done / Total", "Done / Revised")
    prog_aligns = ("left", "right", "right")
    _sep_prog = "+" + "+".join("-" * (w + 2) for w in prog_widths) + "+"
    lines.append("Progress")
    lines.append(_sep_prog)
    lines.append("| " + " | ".join(f"{h:^{w}}" for h, w in zip(prog_headers, prog_widths)) + " |")
    lines.append(_sep_prog)
    for r in progress_rows:
        lines.append(
            "| " + " | ".join(
                f"{str(v):<{w}}" if a == "left" else f"{str(v):>{w}}"
                for v, w, a in zip(r, prog_widths, prog_aligns)
            ) + " |"
        )
    lines.append(_sep_prog)

    total_pruned = lvl1_all_k_equiv + lvl2_all_k_equiv
    considered = checked + saved_k_equiv

    prune_data = [
        ("Tail prune", cur_tail_saved_k_equiv, cur_considered_k_equiv, lvl2_all_k_equiv, considered, lvl2_all_k_equiv, total_triples),
        ("Singleton", cur_singleton_saved_k_equiv, cur_considered_k_equiv, lvl1_all_k_equiv, considered, lvl1_all_k_equiv, total_triples),
        ("Total triples", cur_saved_k_equiv, cur_considered_k_equiv, total_pruned, considered, total_pruned, total_triples),
    ]
    prune_formatted = _prune_table_section(prune_data)
    prune_widths = (13, 20, 23, 21)
    prune_headers = ("Rule", "Current (considered)", "Cumulative (considered)", "Cumulative (total)")
    _sep_prune = "+" + "+".join("-" * (w + 2) for w in prune_widths) + "+"
    lines.append("")
    lines.append("Pruning")
    lines.append(_sep_prune)
    lines.append("| " + " | ".join(f"{h:^{w}}" for h, w in zip(prune_headers, prune_widths)) + " |")
    lines.append(_sep_prune)
    for label, cur_cell, cum_cons_cell, cum_total_cell in prune_formatted:
        cells = [label, cur_cell, cum_cons_cell, cum_total_cell]
        lines.append(
            "| " + " | ".join(
                f"{str(v):<{w}}" if a == "left" else f"{str(v):>{w}}"
                for v, w, a in zip(cells, prune_widths, ("left", "right", "right", "right"))
            ) + " |"
        )
    lines.append(_sep_prune)

    def _promo(delta, elapsed_s):
        if delta is None or elapsed_s is None:
            return "N/A"
        return f"+{delta:.4f} {_fmt_ddhhmm(elapsed_s)}"

    floor_rows = [
        (
            "Global",
            f"{global_best:.4f}" if global_best is not None else "N/A",
            f"{floor_50th:.4f}" if floor_50th is not None else "N/A",
            _promo(last_floor_delta, last_floor_lift_elapsed),
            _promo(best_floor_delta, best_floor_lift_elapsed),
        ),
        (
            "+++",
            f"{answer_best:.4f}" if answer_best is not None else "N/A",
            f"{answer_floor_5th:.4f}" if answer_floor_5th is not None else "N/A",
            _promo(answer_last_floor_delta, answer_last_floor_lift_elapsed),
            _promo(answer_best_floor_delta, answer_best_floor_lift_elapsed),
        ),
    ]
    floor_widths = (6, 7, 7, 16, 16)
    floor_headers = ("Heap", "Top", "Bottom", "Last Promote", "Last Top Promote")
    _sep_floor = "+" + "+".join("-" * (w + 2) for w in floor_widths) + "+"
    lines.append("")
    lines.append("Floor")
    lines.append(_sep_floor)
    lines.append("| " + " | ".join(f"{h:^{w}}" for h, w in zip(floor_headers, floor_widths)) + " |")
    lines.append(_sep_floor)
    for r in floor_rows:
        lines.append(
            "| " + " | ".join(
                f"{str(v):<{w}}" if a == "left" else f"{str(v):>{w}}"
                for v, w, a in zip(r, floor_widths, ("left", "right", "right", "right", "right"))
            ) + " |"
        )
    lines.append(_sep_floor)

    cur_delta = (ett_s - initial_ett_s) if initial_ett_s is not None else None
    proj_delta = (ett_extrap_s - initial_ett_s) if (ett_extrap_s is not None and initial_ett_s is not None) else None
    timing_rows = [
        (
            "Original",
            _fmt_ddhhmm(elapsed),
            _fmt_ddhhmm(max(0.0, initial_ett_s - elapsed)) if initial_ett_s is not None else "warming",
            _fmt_ddhhmm(initial_ett_s) if initial_ett_s is not None else "warming",
            _fmt_kps(baseline_kps, warming=(initial_ett_s is None)),
            "",
            "",
        ),
        (
            "To Date",
            _fmt_ddhhmm(elapsed),
            _fmt_ddhhmm(eta_s),
            _fmt_ddhhmm(ett_s),
            _fmt_kps(observed_kps),
            _fmt_signed_ddhhmm(cur_delta) if cur_delta is not None else "N/A",
            _signed_pct(cur_delta, initial_ett_s),
        ),
        (
            "Projected",
            _fmt_ddhhmm(elapsed),
            _fmt_ddhhmm(eta_extrap_s) if initial_ett_s is not None and eta_extrap_s is not None else "warming",
            _fmt_ddhhmm(ett_extrap_s) if initial_ett_s is not None and ett_extrap_s is not None else "warming",
            _fmt_kps(projected_kps, warming=(initial_ett_s is None)),
            _fmt_signed_ddhhmm(proj_delta) if proj_delta is not None else "",
            _signed_pct(proj_delta, initial_ett_s) if proj_delta is not None else "",
        ),
    ]
    timing_widths = (9, 8, 8, 8, 6, 9, 7)
    timing_headers = ("Track", "Elapsed", "ETA", "ETT", "Rate", "Delta", "Delta %")
    timing_aligns = ("left", "left", "left", "left", "left", "left", "right")
    _sep_timing = "+" + "+".join("-" * (w + 2) for w in timing_widths) + "+"
    lines.append("")
    lines.append("Timing")
    lines.append(_sep_timing)
    lines.append("| " + " | ".join(f"{h:^{w}}" for h, w in zip(timing_headers, timing_widths)) + " |")
    lines.append(_sep_timing)
    for r in timing_rows:
        lines.append(
            "| " + " | ".join(
                (f"{str(v)[:w]:<{w}}" if a == "left" else f"{str(v)[-w:]:>{w}}")
                for v, w, a in zip(r, timing_widths, timing_aligns)
            ) + " |"
        )
    lines.append(_sep_timing)

    runtime_widths = (24, 45)
    _sep_rt = "+" + "+".join("-" * (w + 2) for w in runtime_widths) + "+"
    runtime_rows = [
        ("Speed (aggregate)", f"cur {speed_cur/1000:.1f}k | all {speed_all/1000:.1f}k  triples/sec"),
        ("Speed (per worker)", f"cur {worker_speed_cur_per/1000:.1f}k | all {worker_speed_all_per/1000:.1f}k  triples/sec/worker"),
        ("Worker fill / overhead", f"cur {worker_fill_cur_pct:.1f}% / {overhead_cur_pct:.1f}% | all {worker_fill_all_pct:.1f}% / {overhead_all_pct:.1f}%"),
        ("Saved / Checked", f"{_compact_int(saved_k_equiv)} / {_compact_int(checked)} ({100.0*saved_k_equiv/max(checked+saved_k_equiv,1):.1f}% saved)"),
        ("Dispatch / Wait / Merge", f"{_fmt_ddhhmm(sched_dispatch_all_s)} / {_fmt_ddhhmm(worker_wait_all_s)} / {_fmt_ddhhmm(result_process_all_s)}"),
        ("Queue fill / Starvation", f"{pending_fill_pct:.1f}% of {max_pending_cap} | stv {starvation_events}"),
    ]
    lines.append("")
    lines.append("Runtime")
    lines.append(_sep_rt)
    lines.append("| " + " | ".join(f"{h:^{w}}" for h, w in zip(("Metric", "Value"), runtime_widths)) + " |")
    lines.append(_sep_rt)
    for r in runtime_rows:
        lines.append(
            "| " + " | ".join(f"{str(v):<{w}}" for v, w in zip(r, runtime_widths)) + " |"
        )
    lines.append(_sep_rt)
    return "\n".join(lines)


def _pid_log_path(path, pid):
    if "{pid}" in path:
        return path.replace("{pid}", str(pid))
    root, ext = os.path.splitext(path)
    if ext:
        return f"{root}.{pid}{ext}"
    return f"{path}.{pid}"


def _dataset_signature(answers, allowed):
    h = hashlib.sha256()
    h.update(f"{len(answers)}|{len(allowed)}|".encode("ascii"))
    for word in answers:
        h.update(word.encode("ascii"))
        h.update(b"\n")
    h.update(b"|")
    for word in allowed:
        h.update(word.encode("ascii"))
        h.update(b"\n")
    return h.hexdigest()


def _load_checkpoint(path):
    with open(path, "r", encoding="ascii") as handle:
        return json.load(handle)


def _write_checkpoint(path, payload):
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="ascii") as handle:
        json.dump(payload, handle, sort_keys=True, separators=(",", ":"))
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, path)


def _write_timestamped_results(prefix, payload):
    ts = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    base = f"{prefix}_{ts}.json"
    path = base
    suffix = 1
    while os.path.exists(path):
        path = f"{prefix}_{ts}_{suffix}.json"
        suffix += 1
    _write_checkpoint(path, payload)
    return path


def _confirm_resume_checkpoint(path):
    try:
        response = input(f"Checkpoint found at {path}. Resume? [Y/n]: ").strip().lower()
    except EOFError:
        return True
    if response in ("", "y", "yes"):
        return True
    if response in ("n", "no"):
        return False
    return True


def _update_shared_floor(candidate_floor):
    shared_floor = _THREE_WORKER_STATE["shared_floor"]
    with shared_floor.get_lock():
        if candidate_floor > shared_floor.value:
            shared_floor.value = candidate_floor


def _update_shared_answer_floor(candidate_floor):
    shared_answer_floor = _THREE_WORKER_STATE["shared_answer_floor"]
    with shared_answer_floor.get_lock():
        if candidate_floor > shared_answer_floor.value:
            shared_answer_floor.value = candidate_floor


def _init_two_worker(
    sorted_indices,
    sorted_entropies,
    matrix,
    matrix_u16_243,
):
    _TWO_WORKER_STATE["sorted_indices"] = sorted_indices
    _TWO_WORKER_STATE["sorted_entropies"] = sorted_entropies
    _TWO_WORKER_STATE["matrix"] = matrix
    _TWO_WORKER_STATE["matrix_u16_243"] = matrix_u16_243


def _worker_two_chunk(task):
    i, pos_i, pos_j_start, pos_j_end, floor_snapshot = task
    sorted_indices = _TWO_WORKER_STATE["sorted_indices"]
    sorted_entropies = _TWO_WORKER_STATE["sorted_entropies"]
    matrix = _TWO_WORKER_STATE["matrix"]
    matrix_u16_243 = _TWO_WORKER_STATE["matrix_u16_243"]

    h1 = sorted_entropies[pos_i]
    row1_scaled = matrix_u16_243[i]
    local_best = []

    for pos_j in range(pos_j_start, pos_j_end):
        h2 = sorted_entropies[pos_j]
        if (h1 + h2) <= floor_snapshot:
            break

        j = sorted_indices[pos_j]
        h12 = two_guess_entropy(row1_scaled, matrix[j])
        if floor_snapshot >= 0.0 and h12 <= floor_snapshot:
            continue

        if len(local_best) < TOP_PAIRS:
            heapq.heappush(local_best, (h12, i, j))
        elif h12 > local_best[0][0]:
            heapq.heapreplace(local_best, (h12, i, j))

    return local_best


def _init_k_worker(
    sorted_indices,
    sorted_entropies,
    sorted_is_answer,
    answer_entropy_suffix,
    h12_q_pairs,
    matrix_u32,
    max_entropy,
    top_triples,
    top_answer_triples,
    shared_floor,
    shared_answer_floor,
):
    _THREE_WORKER_STATE["sorted_indices"] = sorted_indices
    _THREE_WORKER_STATE["sorted_entropies"] = sorted_entropies
    _THREE_WORKER_STATE["sorted_is_answer"] = sorted_is_answer
    _THREE_WORKER_STATE["answer_entropy_suffix"] = answer_entropy_suffix
    _THREE_WORKER_STATE["h12_q_pairs"] = h12_q_pairs
    _THREE_WORKER_STATE["matrix_u32"] = matrix_u32
    _THREE_WORKER_STATE["max_entropy"] = max_entropy
    _THREE_WORKER_STATE["top_triples"] = top_triples
    _THREE_WORKER_STATE["top_answer_triples"] = top_answer_triples
    _THREE_WORKER_STATE["shared_floor"] = shared_floor
    _THREE_WORKER_STATE["shared_answer_floor"] = shared_answer_floor


def _worker_k_branch(task):
    i, pos_i, pos_j, row12_scaled, h12, pair_can_be_answer, floor_answer_snapshot = task
    sorted_indices = _THREE_WORKER_STATE["sorted_indices"]
    sorted_entropies = _THREE_WORKER_STATE["sorted_entropies"]
    sorted_is_answer = _THREE_WORKER_STATE["sorted_is_answer"]
    answer_entropy_suffix = _THREE_WORKER_STATE["answer_entropy_suffix"]
    h12_q_pairs = _THREE_WORKER_STATE["h12_q_pairs"]
    matrix_u32 = _THREE_WORKER_STATE["matrix_u32"]
    max_entropy = _THREE_WORKER_STATE["max_entropy"]
    top_triples = _THREE_WORKER_STATE["top_triples"]
    top_answer_triples = _THREE_WORKER_STATE["top_answer_triples"]
    shared_floor = _THREE_WORKER_STATE["shared_floor"]
    shared_answer_floor = _THREE_WORKER_STATE["shared_answer_floor"]
    n_allowed = len(sorted_indices)

    t0 = time.perf_counter()
    middle_possible_k = max(0, n_allowed - pos_j - 1)
    middle_actual_k = 0
    middle_actual_answer_k = 0
    local_best = []
    local_answer_best = []
    h1 = sorted_entropies[pos_i]
    h2 = sorted_entropies[pos_j]

    for pos_k in range(pos_j + 1, n_allowed):
        h3 = sorted_entropies[pos_k]
        local_floor = local_best[0][0] if len(local_best) == top_triples else -1.0
        cutoff_all = max(local_floor, shared_floor.value)

        local_answer_floor = (
            local_answer_best[0][0] if len(local_answer_best) == top_answer_triples else -1.0
        )
        cutoff_answer = floor_answer_snapshot
        cutoff_answer = max(cutoff_answer, shared_answer_floor.value)
        cutoff_answer = max(cutoff_answer, local_answer_floor)

        upper_bound = min(max_entropy, h12 + h3)
        answer_k_possible = pair_can_be_answer and bool(sorted_is_answer[pos_k])

        if cutoff_all >= 0.0 and upper_bound <= cutoff_all:
            if not pair_can_be_answer:
                break
            if cutoff_answer < 0.0:
                if not answer_k_possible:
                    continue
            else:
                answer_tail_h3 = answer_entropy_suffix[pos_k]
                if answer_tail_h3 < 0.0:
                    break
                if min(max_entropy, h12 + answer_tail_h3) <= cutoff_answer:
                    break
            if upper_bound <= cutoff_answer:
                continue

        # Two-sided singleton pruning (when pair cache is available):
        # if both H(i,k)+H(j) and H(j,k)+H(i) upper bounds are below required floors,
        # this candidate k cannot improve needed objectives.
        if h12_q_pairs is not None:
            idx_ik = _pair_row_id(pos_i, pos_k, n_allowed)
            idx_jk = _pair_row_id(pos_j, pos_k, n_allowed)
            h_ik = float(h12_q_pairs[idx_ik]) / 1_000_000.0
            h_jk = float(h12_q_pairs[idx_jk]) / 1_000_000.0
            ub_ik = min(max_entropy, h_ik + h2)
            ub_jk = min(max_entropy, h_jk + h1)
            cannot_beat_all = (cutoff_all >= 0.0) and (ub_ik <= cutoff_all) and (ub_jk <= cutoff_all)
            if cannot_beat_all:
                if not answer_k_possible:
                    continue
                if cutoff_answer >= 0.0:
                    cannot_beat_answer = (ub_ik <= cutoff_answer) and (ub_jk <= cutoff_answer)
                    if cannot_beat_answer:
                        continue

        k = sorted_indices[pos_k]
        h123 = three_guess_entropy(row12_scaled, matrix_u32[k])
        middle_actual_k += 1

        if len(local_best) < top_triples:
            heapq.heappush(local_best, (h123, i, sorted_indices[pos_j], k))
            if len(local_best) == top_triples:
                _update_shared_floor(local_best[0][0])
        elif h123 > local_best[0][0]:
            heapq.heapreplace(local_best, (h123, i, sorted_indices[pos_j], k))
            _update_shared_floor(local_best[0][0])

        if answer_k_possible:
            middle_actual_answer_k += 1
            if len(local_answer_best) < top_answer_triples:
                heapq.heappush(local_answer_best, (h123, i, sorted_indices[pos_j], k))
                if len(local_answer_best) == top_answer_triples:
                    _update_shared_answer_floor(local_answer_best[0][0])
            elif h123 > local_answer_best[0][0]:
                heapq.heapreplace(local_answer_best, (h123, i, sorted_indices[pos_j], k))
                _update_shared_answer_floor(local_answer_best[0][0])

    return {
        "pos_j": pos_j,
        "possible_k": middle_possible_k,
        "actual_k": middle_actual_k,
        "actual_answer_k": middle_actual_answer_k,
        "local_best": local_best,
        "local_answer_best": local_answer_best,
        "worker_compute_s": max(0.0, time.perf_counter() - t0),
    }


def run_single_guess(answers, allowed, matrix):
    answer_set = set(answers)

    print("Computing single-guess entropies...")
    entropies = np.array([single_guess_entropy(matrix[i]) for i in range(len(allowed))])
    top_indices = np.argsort(entropies)[-TOP_SINGLE:][::-1]

    print("\nTop single guesses:")
    print("Legend: word [flag]: entropy bits")
    print("flag: [+] in answers.txt, [-] guess-only in allowed.txt")
    for idx in top_indices:
        word = allowed[idx]
        answer_flag = "+" if word in answer_set else "-"
        print(f"{word} [{answer_flag}]: {entropies[idx]:.4f} bits")


def run_two_guess(answers, allowed, matrix, verbose, workers=None):
    answer_set = set(answers)
    n_allowed = len(allowed)

    print("Computing single guess entropies...")
    single_entropies = np.array(
        [single_guess_entropy(matrix[i]) for i in range(n_allowed)]
    )
    best_single_entropy = float(np.max(single_entropies))
    matrix_u16_243 = matrix.astype(np.uint16) * 243
    sorted_indices = np.argsort(single_entropies)[::-1]
    sorted_entropies = single_entropies[sorted_indices]

    best_pairs = []
    start_time = time.time()
    early_exit_reason = None
    worker_count = workers if workers is not None else 1
    worker_count = max(1, int(worker_count))

    if worker_count == 1:
        print("Starting optimized full two guess search...\n")
        for pos_i in tqdm(range(n_allowed), desc="First guess"):
            i = sorted_indices[pos_i]
            row1_scaled = matrix_u16_243[i]
            h1 = sorted_entropies[pos_i]

            if len(best_pairs) == TOP_PAIRS and pos_i + 1 < n_allowed:
                next_h2 = sorted_entropies[pos_i + 1]
                cutoff = best_pairs[0][0]
                upper_bound = h1 + next_h2
                if upper_bound <= cutoff:
                    early_exit_reason = (
                        f"Early exit at outer index {pos_i}: "
                        f"best possible remaining pair upper bound "
                        f"{upper_bound:.6f} <= current floor {cutoff:.6f}."
                    )
                    break

            for pos_j in range(pos_i + 1, n_allowed):
                j = sorted_indices[pos_j]
                h2 = sorted_entropies[pos_j]

                if len(best_pairs) == TOP_PAIRS and (h1 + h2) <= best_pairs[0][0]:
                    break

                h12 = two_guess_entropy(row1_scaled, matrix[j])

                if len(best_pairs) < TOP_PAIRS:
                    heapq.heappush(best_pairs, (h12, i, j))
                elif h12 > best_pairs[0][0]:
                    heapq.heapreplace(best_pairs, (h12, i, j))

            if pos_i % 50 == 0 and pos_i > 0:
                elapsed = time.time() - start_time
                rate = pos_i / elapsed
                remaining = (n_allowed - pos_i) / rate if rate > 0 else 0
                tqdm.write(
                    f"Processed {pos_i}/{n_allowed} first guesses. "
                    f"Elapsed: {elapsed/60:.1f} min, ETA: {remaining/60:.1f} min"
                )
    else:
        print(
            f"Starting optimized full two guess search with {worker_count} worker(s)...\n"
        )
        ctx = mp.get_context("fork")
        with ctx.Pool(
            processes=worker_count,
            initializer=_init_two_worker,
            initargs=(sorted_indices, sorted_entropies, matrix, matrix_u16_243),
        ) as pool:
            for pos_i in tqdm(range(n_allowed), desc="First guess"):
                i = sorted_indices[pos_i]
                h1 = sorted_entropies[pos_i]

                floor_snapshot = best_pairs[0][0] if len(best_pairs) == TOP_PAIRS else -1.0
                if len(best_pairs) == TOP_PAIRS and pos_i + 1 < n_allowed:
                    next_h2 = sorted_entropies[pos_i + 1]
                    upper_bound = h1 + next_h2
                    if upper_bound <= floor_snapshot:
                        early_exit_reason = (
                            f"Early exit at outer index {pos_i}: "
                            f"best possible remaining pair upper bound "
                            f"{upper_bound:.6f} <= current floor {floor_snapshot:.6f}."
                        )
                        break

                if floor_snapshot > -1.0:
                    cutoff_h2 = floor_snapshot - h1
                    pos_j_end = int(
                        np.searchsorted(
                            -sorted_entropies,
                            -cutoff_h2,
                            side="left",
                        )
                    )
                else:
                    pos_j_end = n_allowed

                pos_j_start = pos_i + 1
                if pos_j_end <= pos_j_start:
                    continue
                pos_j_end = min(pos_j_end, n_allowed)

                span = pos_j_end - pos_j_start
                target_tasks = max(1, worker_count * 4)
                chunk_len = max(128, (span + target_tasks - 1) // target_tasks)

                tasks = []
                for chunk_start in range(pos_j_start, pos_j_end, chunk_len):
                    chunk_end = min(chunk_start + chunk_len, pos_j_end)
                    tasks.append((i, pos_i, chunk_start, chunk_end, floor_snapshot))

                for local_best in pool.imap_unordered(_worker_two_chunk, tasks, chunksize=1):
                    for candidate in local_best:
                        if len(best_pairs) < TOP_PAIRS:
                            heapq.heappush(best_pairs, candidate)
                        elif candidate[0] > best_pairs[0][0]:
                            heapq.heapreplace(best_pairs, candidate)

                if pos_i % 50 == 0 and pos_i > 0:
                    elapsed = time.time() - start_time
                    rate = pos_i / elapsed
                    remaining = (n_allowed - pos_i) / rate if rate > 0 else 0
                    tqdm.write(
                        f"Processed {pos_i}/{n_allowed} first guesses. "
                        f"Elapsed: {elapsed/60:.1f} min, ETA: {remaining/60:.1f} min"
                    )

    best_pairs.sort(reverse=True)

    if early_exit_reason is not None:
        print(early_exit_reason)

    print("\nTop two guess pairs (non-adaptive, exact):")
    if verbose:
        print(
            "Legend: word1 + word2 [flags]: H12 bits (H1, H2) | "
            "Cost: (H_best_single - H1) bits"
        )
    else:
        print("Legend: word1 + word2 [flags]: H12 bits")
    print("flags: [++] both answers, [+-] first only, [-+] second only, [--] neither")

    for h12, i, j in best_pairs:
        word_i = allowed[i]
        word_j = allowed[j]
        flag_i = "+" if word_i in answer_set else "-"
        flag_j = "+" if word_j in answer_set else "-"

        if verbose:
            h1 = single_entropies[i]
            h2 = single_entropies[j]
            cost = best_single_entropy - h1
            print(
                f"{word_i} + {word_j} [{flag_i}{flag_j}]: {h12:.4f} bits "
                f"({h1:.4f}, {h2:.4f}) | Cost: {cost:.4f} bits"
            )
        else:
            print(f"{word_i} + {word_j} [{flag_i}{flag_j}]: {h12:.4f} bits")


def run_specific_pair(answers, allowed, matrix, word1, word2, verbose):
    answer_set = set(answers)

    try:
        i = allowed.index(word1)
    except ValueError as exc:
        raise ValueError(f"word not found in allowed list: {word1}") from exc

    try:
        j = allowed.index(word2)
    except ValueError as exc:
        raise ValueError(f"word not found in allowed list: {word2}") from exc

    single_entropies = np.array([single_guess_entropy(matrix[k]) for k in range(len(allowed))])
    best_single_entropy = float(np.max(single_entropies))
    h1 = float(single_entropies[i])
    h2 = float(single_entropies[j])
    row1_scaled = matrix[i].astype(np.uint16) * 243
    h12 = two_guess_entropy(row1_scaled, matrix[j])
    cost = best_single_entropy - h1

    flag_i = "+" if word1 in answer_set else "-"
    flag_j = "+" if word2 in answer_set else "-"

    print("\nSpecific two guess pair (non-adaptive, exact):")
    if verbose:
        print(
            "Legend: word1 + word2 [flags]: H12 bits (H1, H2) | "
            "Cost: (H_best_single - H1) bits"
        )
    else:
        print("Legend: word1 + word2 [flags]: H12 bits")
    print("flags: [++] both answers, [+-] first only, [-+] second only, [--] neither")
    if verbose:
        print(
            f"{word1} + {word2} [{flag_i}{flag_j}]: {h12:.4f} bits "
            f"({h1:.4f}, {h2:.4f}) | Cost: {cost:.4f} bits"
        )
    else:
        print(f"{word1} + {word2} [{flag_i}{flag_j}]: {h12:.4f} bits")


def run_three_guess(
    answers,
    allowed,
    matrix,
    verbose,
    workers=None,
    chunk_size=2,
    progress_mode="dashboard",
    stats_file=None,
    debug_prune_file=None,
    checkpoint_file=None,
    resume_mode="ask",
    history_seconds=DEFAULT_HISTORY_SECONDS,
):
    """
    Find top three-guess non-adaptive entropy triples.

    This function uses strict pruning logic that guarantees finding the exact
    top 50 triples. It will never miss a triple that belongs in the top 50.

    Pruning strategy:
    - Pre-H12: Uses h1 + h2 + h3_best bound (monotonic, can prune entire suffix)
    - Post-H12: Uses h12 + h3_best bound (non-monotonic, prunes individual j only)
    - Inner loop: Uses h12 + h3 bound (monotonic, can prune suffix)
    """
    answer_set = set(answers)
    answer_mask = np.array([word in answer_set for word in allowed], dtype=np.bool_)
    n_allowed = len(allowed)

    print("Computing single guess entropies...")
    single_entropies = np.array(
        [single_guess_entropy(matrix[i]) for i in range(n_allowed)]
    )
    best_single_entropy = float(np.max(single_entropies))
    matrix_u32 = matrix.astype(np.uint32)
    sorted_indices = np.argsort(single_entropies)[::-1]
    sorted_entropies = single_entropies[sorted_indices]
    sorted_is_answer = answer_mask[sorted_indices]
    max_entropy = float(np.log2(len(answers)))
    h12_q_pairs = _load_h12_cache_for_sorted(sorted_indices, n_allowed, len(answers))
    if h12_q_pairs is None:
        print("H12 cache unavailable/incompatible: running one-sided singleton pruning on CPU.")
    else:
        print("Loaded compatible H12 cache: enabling two-sided singleton pruning on CPU.")
    answer_entropy_suffix = np.full(n_allowed + 1, -1.0, dtype=np.float64)
    answer_count_suffix = np.zeros(n_allowed + 1, dtype=np.int64)
    answer_top1_suffix = np.full(n_allowed + 1, -1.0, dtype=np.float64)
    answer_top2_suffix = np.full(n_allowed + 1, -1.0, dtype=np.float64)

    best1 = -1.0
    best2 = -1.0
    count = 0
    for pos in range(n_allowed - 1, -1, -1):
        answer_entropy_suffix[pos] = answer_entropy_suffix[pos + 1]
        answer_count_suffix[pos] = answer_count_suffix[pos + 1]
        answer_top1_suffix[pos] = answer_top1_suffix[pos + 1]
        answer_top2_suffix[pos] = answer_top2_suffix[pos + 1]
        if sorted_is_answer[pos]:
            h = float(sorted_entropies[pos])
            answer_entropy_suffix[pos] = max(answer_entropy_suffix[pos], h)
            answer_count_suffix[pos] += 1
            if h >= best1:
                best2 = best1
                best1 = h
            elif h > best2:
                best2 = h
            count = int(answer_count_suffix[pos])
            answer_top1_suffix[pos] = best1
            answer_top2_suffix[pos] = best2 if count >= 2 else -1.0

    best_triples = []
    best_answer_triples = []
    start_time = time.time()
    early_exit_count = 0
    outer_total = n_allowed - 2
    worker_count = workers if workers is not None else (os.cpu_count() or 1)
    worker_count = max(1, int(worker_count))
    chunk_size = max(1, int(chunk_size))
    debug_prune = os.getenv("WORDLE_DEBUG_PRUNE", "0") == "1"
    debug_prune_log = os.getenv("WORDLE_DEBUG_PRUNE_LOG", "/tmp/wordle_p2_debug.log")
    debug_stop_on_first_p2_i0 = os.getenv("WORDLE_DEBUG_STOP_ON_FIRST_P2_I0", "0") == "1"
    debug_prune_handle = None
    run_first_p2_i = None
    run_first_p2_j = None
    run_first_p2_elapsed_s = None
    dataset_sig = _dataset_signature(answers, allowed)
    resume_pos_i = 0
    elapsed_offset_s = 0.0
    last_completed_i_p2_pct = None
    last_completed_j_p3_pct = None
    checkpoint_last_floor_lift_elapsed_s = None
    checkpoint_last_floor_lift_delta = 0.0
    checkpoint_best_floor_lift_elapsed_s = None
    checkpoint_best_floor_lift_delta = 0.0
    checkpoint_answer_last_floor_lift_elapsed_s = None
    checkpoint_answer_last_floor_lift_delta = None
    checkpoint_answer_best_floor_lift_elapsed_s = None
    checkpoint_answer_best_floor_lift_delta = None
    checkpoint_global_promote_count = 0
    checkpoint_global_promote_bits = 0.0
    checkpoint_answer_promote_count = 0
    checkpoint_answer_promote_bits = 0.0

    progress = {
        "completed_i": 0,
        "possible_j_completed": 0,
        "actual_j_completed": 0,
        "possible_k_completed": 0,
        "skipped_k_completed": 0,
        "actual_k_completed": 0,
        "p2_skipped_k_equiv": 0,
        "p2_singleton_k_equiv": 0,
        "p2_relaxed_false_skip": 0,
        "p2_singleton_total": 0,
        "actual_answer_k_completed": 0,
        "worker_compute_s_total": 0.0,
        "floor": None,
        "answer_floor": None,
    }
    current_mid_done = 0
    current_mid_total = 1
    snapshots = []
    possible_j_total = (n_allowed - 1) * (n_allowed - 2) // 2
    possible_k_total = n_allowed * (n_allowed - 1) * (n_allowed - 2) // 6
    last_cur_time = start_time
    last_cur_checked = 0
    initial_ett_s = None
    baseline_capture_speed = None
    baseline_capture_elapsed_s = None
    baseline_capture_checked = None
    cur_window = deque()
    worker_compute_window = deque()
    saved_window = deque()
    saved_singleton_window = deque()
    saved_tail_window = deque()
    max_pending_cap = max(1, worker_count * chunk_size)
    sched_dispatch_s_total = 0.0
    sched_dispatch_last_s = 0.0
    worker_wait_s_total = 0.0
    worker_wait_last_s = 0.0
    result_process_s_total = 0.0
    result_process_last_s = 0.0
    pending_depth_sum = 0
    pending_depth_samples = 0
    starvation_events = 0
    current_i_classified_j = 0
    current_i_skipped_j = 0
    prev_i_index = None
    prev_i_classified_j = 0
    prev_i_skipped_j = 0
    current_j_index = None
    current_j_possible_k = 0
    current_j_skipped_k = 0
    prev_j_index = None
    prev_j_possible_k = 0
    prev_j_skipped_k = 0
    p2_singleton_count = 0
    p2_first_singleton_j = None
    p2_relaxed_false_skip_i = 0
    p2_encountered_skip_this_i = False
    p2_first_singleton_offset = None
    p2_last_row_len = 0
    p2_last_singleton = 0
    p2_last_relaxed_wrong = 0
    p2_last_first_singleton_offset = None

    if checkpoint_file is not None and os.path.exists(checkpoint_file):
        do_resume = True
        if resume_mode == "new":
            do_resume = False
            print(f"Ignoring existing checkpoint due to -resume new: {checkpoint_file}")
        elif resume_mode == "ask":
            if sys.stdin.isatty():
                do_resume = _confirm_resume_checkpoint(checkpoint_file)
            else:
                do_resume = True
        if do_resume:
            ckpt = _load_checkpoint(checkpoint_file)
            ckpt_schema = int(ckpt.get("schema", 1))
            if ckpt_schema != THREE_GUESS_CHECKPOINT_SCHEMA:
                raise SystemExit(
                    f"Checkpoint schema {ckpt_schema} is not compatible with current schema "
                    f"{THREE_GUESS_CHECKPOINT_SCHEMA} ({THREE_GUESS_PRUNING_MODEL}). "
                    "Use -resume new to start a fresh run."
                )
            ckpt_sig = ckpt.get("dataset_sig")
            if ckpt_sig is not None and ckpt_sig != dataset_sig:
                raise SystemExit(
                    "Checkpoint dataset signature does not match current word lists; "
                    "refusing to resume."
                )
            resume_pos_i = int(ckpt.get("next_pos_i", 0))
            if resume_pos_i < 0 or resume_pos_i > outer_total:
                raise SystemExit(
                    f"Checkpoint next_pos_i out of range: {resume_pos_i} (outer_total={outer_total})"
                )
            loaded_progress = ckpt.get("progress", {})
            for key in progress:
                if key in loaded_progress:
                    progress[key] = loaded_progress[key]
            loaded_initial_ett_s = ckpt.get("initial_ett_s")
            loaded_baseline_model_version = int(ckpt.get("baseline_model_version", 1))
            if loaded_initial_ett_s is not None and loaded_baseline_model_version == BASELINE_MODEL_VERSION:
                initial_ett_s = float(loaded_initial_ett_s)
                loaded_baseline_capture_speed = ckpt.get("baseline_capture_speed")
                if loaded_baseline_capture_speed is not None:
                    baseline_capture_speed = float(loaded_baseline_capture_speed)
                loaded_baseline_capture_elapsed_s = ckpt.get("baseline_capture_elapsed_s")
                if loaded_baseline_capture_elapsed_s is not None:
                    baseline_capture_elapsed_s = float(loaded_baseline_capture_elapsed_s)
                loaded_baseline_capture_checked = ckpt.get("baseline_capture_checked")
                if loaded_baseline_capture_checked is not None:
                    baseline_capture_checked = float(loaded_baseline_capture_checked)
            loaded_elapsed_total_s = ckpt.get("elapsed_total_s")
            if loaded_elapsed_total_s is not None:
                elapsed_offset_s = float(loaded_elapsed_total_s)
            loaded_last_i_p2 = ckpt.get("last_completed_i_p2_pct")
            if loaded_last_i_p2 is not None:
                last_completed_i_p2_pct = float(loaded_last_i_p2)
            loaded_last_j_p3 = ckpt.get("last_completed_j_p3_pct")
            if loaded_last_j_p3 is not None:
                last_completed_j_p3_pct = float(loaded_last_j_p3)
            loaded_last_floor_lift_elapsed_s = ckpt.get("last_floor_lift_elapsed_s")
            if loaded_last_floor_lift_elapsed_s is not None:
                checkpoint_last_floor_lift_elapsed_s = float(loaded_last_floor_lift_elapsed_s)
            loaded_last_floor_lift_delta = ckpt.get("last_floor_lift_delta")
            if loaded_last_floor_lift_delta is not None:
                checkpoint_last_floor_lift_delta = float(loaded_last_floor_lift_delta)
            loaded_best_floor_lift_elapsed_s = ckpt.get("best_floor_lift_elapsed_s")
            if loaded_best_floor_lift_elapsed_s is not None:
                checkpoint_best_floor_lift_elapsed_s = float(loaded_best_floor_lift_elapsed_s)
            loaded_best_floor_lift_delta = ckpt.get("best_floor_lift_delta")
            if loaded_best_floor_lift_delta is not None:
                checkpoint_best_floor_lift_delta = float(loaded_best_floor_lift_delta)
            loaded_answer_last_floor_lift_elapsed_s = ckpt.get("answer_last_floor_lift_elapsed_s")
            if loaded_answer_last_floor_lift_elapsed_s is not None:
                checkpoint_answer_last_floor_lift_elapsed_s = float(loaded_answer_last_floor_lift_elapsed_s)
            loaded_answer_last_floor_lift_delta = ckpt.get("answer_last_floor_lift_delta")
            if loaded_answer_last_floor_lift_delta is not None:
                checkpoint_answer_last_floor_lift_delta = float(loaded_answer_last_floor_lift_delta)
            loaded_answer_best_floor_lift_elapsed_s = ckpt.get("answer_best_floor_lift_elapsed_s")
            if loaded_answer_best_floor_lift_elapsed_s is not None:
                checkpoint_answer_best_floor_lift_elapsed_s = float(loaded_answer_best_floor_lift_elapsed_s)
            loaded_answer_best_floor_lift_delta = ckpt.get("answer_best_floor_lift_delta")
            if loaded_answer_best_floor_lift_delta is not None:
                checkpoint_answer_best_floor_lift_delta = float(loaded_answer_best_floor_lift_delta)
            loaded_global_promote_count = ckpt.get("global_promote_count")
            if loaded_global_promote_count is not None:
                checkpoint_global_promote_count = int(loaded_global_promote_count)
            loaded_global_promote_bits = ckpt.get("global_promote_bits")
            if loaded_global_promote_bits is not None:
                checkpoint_global_promote_bits = float(loaded_global_promote_bits)
            loaded_answer_promote_count = ckpt.get("answer_promote_count")
            if loaded_answer_promote_count is not None:
                checkpoint_answer_promote_count = int(loaded_answer_promote_count)
            loaded_answer_promote_bits = ckpt.get("answer_promote_bits")
            if loaded_answer_promote_bits is not None:
                checkpoint_answer_promote_bits = float(loaded_answer_promote_bits)
            loaded_triples = ckpt.get("best_triples", [])
            best_triples = []
            for triple in loaded_triples:
                if not isinstance(triple, list) or len(triple) != 4:
                    continue
                h123, i, j, k = triple
                best_triples.append((float(h123), int(i), int(j), int(k)))
            heapq.heapify(best_triples)
            if len(best_triples) > TOP_TRIPLES:
                best_triples = heapq.nlargest(TOP_TRIPLES, best_triples)
                heapq.heapify(best_triples)
            if best_triples and progress["floor"] is None:
                progress["floor"] = float(best_triples[0][0])
            loaded_answer_triples = ckpt.get("best_answer_triples", [])
            best_answer_triples = []
            for triple in loaded_answer_triples:
                if not isinstance(triple, list) or len(triple) != 4:
                    continue
                h123, i, j, k = triple
                best_answer_triples.append((float(h123), int(i), int(j), int(k)))
            heapq.heapify(best_answer_triples)
            if len(best_answer_triples) > TOP_ANSWER_TRIPLES:
                best_answer_triples = heapq.nlargest(TOP_ANSWER_TRIPLES, best_answer_triples)
                heapq.heapify(best_answer_triples)
            if best_answer_triples and progress["answer_floor"] is None:
                progress["answer_floor"] = float(best_answer_triples[0][0])
            early_exit_count = int(ckpt.get("early_exit_count", 0))
            print(
                f"Resuming from checkpoint {checkpoint_file}: "
                f"next i={resume_pos_i}/{outer_total}, completed_i={progress['completed_i']}, "
                f"elapsed={_fmt_ddhhmm(elapsed_offset_s)}"
            )
        else:
            print(f"Starting fresh and overwriting checkpoint: {checkpoint_file}")
    elif checkpoint_file is not None:
        print(f"Checkpointing enabled: writing to {checkpoint_file}")

    print(
        f"Starting optimized full three guess search using {worker_count} worker(s), "
        f"chunk size {chunk_size} (strict mode: guaranteed exact top {TOP_TRIPLES})...\n"
    )
    print("Initializing dashboard and worker pool...", flush=True)
    prev_floor_for_checkpoint = progress["floor"]
    prev_answer_floor_for_checkpoint = progress["answer_floor"]

    def build_checkpoint_payload(next_pos_i):
        elapsed_total_s = elapsed_offset_s + (time.time() - start_time)
        return {
            "schema": int(THREE_GUESS_CHECKPOINT_SCHEMA),
            "pruning_model": THREE_GUESS_PRUNING_MODEL,
            "dataset_sig": dataset_sig,
            "outer_total": outer_total,
            "next_pos_i": int(next_pos_i),
            "saved_at_epoch_s": time.time(),
            "baseline_model_version": int(BASELINE_MODEL_VERSION),
            "elapsed_total_s": float(elapsed_total_s),
            "initial_ett_s": (
                None
                if initial_ett_s is None
                else float(initial_ett_s)
            ),
            "baseline_capture_speed": (
                None if baseline_capture_speed is None else float(baseline_capture_speed)
            ),
            "baseline_capture_elapsed_s": (
                None if baseline_capture_elapsed_s is None else float(baseline_capture_elapsed_s)
            ),
            "baseline_capture_checked": (
                None if baseline_capture_checked is None else float(baseline_capture_checked)
            ),
            "last_completed_i_p2_pct": (
                None
                if last_completed_i_p2_pct is None
                else float(last_completed_i_p2_pct)
            ),
            "last_completed_j_p3_pct": (
                None
                if last_completed_j_p3_pct is None
                else float(last_completed_j_p3_pct)
            ),
            "last_floor_lift_elapsed_s": (
                None
                if checkpoint_last_floor_lift_elapsed_s is None
                else float(checkpoint_last_floor_lift_elapsed_s)
            ),
            "last_floor_lift_delta": float(checkpoint_last_floor_lift_delta),
            "best_floor_lift_elapsed_s": (
                None
                if checkpoint_best_floor_lift_elapsed_s is None
                else float(checkpoint_best_floor_lift_elapsed_s)
            ),
            "best_floor_lift_delta": float(checkpoint_best_floor_lift_delta),
            "answer_last_floor_lift_elapsed_s": (
                None
                if checkpoint_answer_last_floor_lift_elapsed_s is None
                else float(checkpoint_answer_last_floor_lift_elapsed_s)
            ),
            "answer_last_floor_lift_delta": (
                None
                if checkpoint_answer_last_floor_lift_delta is None
                else float(checkpoint_answer_last_floor_lift_delta)
            ),
            "answer_best_floor_lift_elapsed_s": (
                None
                if checkpoint_answer_best_floor_lift_elapsed_s is None
                else float(checkpoint_answer_best_floor_lift_elapsed_s)
            ),
            "answer_best_floor_lift_delta": (
                None
                if checkpoint_answer_best_floor_lift_delta is None
                else float(checkpoint_answer_best_floor_lift_delta)
            ),
            "global_promote_count": int(checkpoint_global_promote_count),
            "global_promote_bits": float(checkpoint_global_promote_bits),
            "answer_promote_count": int(checkpoint_answer_promote_count),
            "answer_promote_bits": float(checkpoint_answer_promote_bits),
            "progress": {
                "completed_i": int(progress["completed_i"]),
                "possible_j_completed": int(progress["possible_j_completed"]),
                "actual_j_completed": int(progress["actual_j_completed"]),
                "possible_k_completed": int(progress["possible_k_completed"]),
                "skipped_k_completed": int(progress["skipped_k_completed"]),
                "actual_k_completed": int(progress["actual_k_completed"]),
                "p2_skipped_k_equiv": int(progress["p2_skipped_k_equiv"]),
                "p2_singleton_k_equiv": int(progress["p2_singleton_k_equiv"]),
                "p2_relaxed_false_skip": int(progress["p2_relaxed_false_skip"]),
                "p2_singleton_total": int(progress["p2_singleton_total"]),
                "actual_answer_k_completed": int(progress["actual_answer_k_completed"]),
                "worker_compute_s_total": float(progress["worker_compute_s_total"]),
                "floor": (
                    None
                    if progress["floor"] is None
                    else float(progress["floor"])
                ),
                "answer_floor": (
                    None
                    if progress["answer_floor"] is None
                    else float(progress["answer_floor"])
                ),
            },
            "best_triples": [
                [float(h123), int(i), int(j), int(k)]
                for (h123, i, j, k) in best_triples
            ],
            "best_answer_triples": [
                [float(h123), int(i), int(j), int(k)]
                for (h123, i, j, k) in best_answer_triples
            ],
            "early_exit_count": int(early_exit_count),
        }

    if checkpoint_file is not None:
        _write_checkpoint(checkpoint_file, build_checkpoint_payload(resume_pos_i))

    start_methods = mp.get_all_start_methods()
    start_method = "fork" if "fork" in start_methods else "spawn"
    ctx = mp.get_context(start_method)
    shared_floor = ctx.Value("d", -1.0)
    shared_answer_floor = ctx.Value("d", -1.0)

    with ctx.Pool(
        processes=worker_count,
        initializer=_init_k_worker,
        initargs=(
            sorted_indices,
            sorted_entropies,
            sorted_is_answer,
            answer_entropy_suffix,
            h12_q_pairs,
            matrix_u32,
            max_entropy,
            TOP_TRIPLES,
            TOP_ANSWER_TRIPLES,
            shared_floor,
            shared_answer_floor,
        ),
    ) as pool:
        if progress["floor"] is not None:
            with shared_floor.get_lock():
                shared_floor.value = float(progress["floor"])
        if progress["answer_floor"] is not None:
            with shared_answer_floor.get_lock():
                shared_answer_floor.value = float(progress["answer_floor"])
        if debug_prune_file is not None:
            debug_prune_file = _pid_log_path(debug_prune_file, os.getpid())
            print(f"Writing prune diagnostics to {debug_prune_file}")
            debug_prune_handle = open(debug_prune_file, "w", encoding="ascii", buffering=1)
            debug_prune_handle.write(
                f"# pid={os.getpid()} start_epoch_s={start_time:.3f}\n"
            )
            debug_prune_handle.write(
                "event,elapsed_s,i,j,pct_bucket,i_loop_len,"
                "i_classified_j,i_skipped_j,first_prune_j,first_prune_offset,"
                "tail_len,total_prunes,tail_prune_ratio,"
                "all_possible_j,all_skipped_j,all_possible_k,all_skipped_k\n"
            )
        next_snapshot_time = history_seconds
        next_render_time = 0.0

        def emit_status(now):
            nonlocal next_snapshot_time
            nonlocal next_render_time
            nonlocal last_cur_time
            nonlocal last_cur_checked
            nonlocal initial_ett_s
            nonlocal baseline_capture_speed
            nonlocal baseline_capture_elapsed_s
            nonlocal baseline_capture_checked
            nonlocal last_completed_i_p2_pct
            nonlocal last_completed_j_p3_pct
            nonlocal current_i_classified_j
            nonlocal current_i_skipped_j
            nonlocal prev_i_index
            nonlocal prev_i_classified_j
            nonlocal prev_i_skipped_j
            nonlocal current_j_index
            nonlocal current_j_possible_k
            nonlocal current_j_skipped_k
            nonlocal prev_j_index
            nonlocal prev_j_possible_k
            nonlocal prev_j_skipped_k
            nonlocal p2_singleton_count
            nonlocal p2_first_singleton_j
            nonlocal checkpoint_last_floor_lift_elapsed_s
            nonlocal checkpoint_last_floor_lift_delta
            nonlocal sched_dispatch_s_total
            nonlocal sched_dispatch_last_s
            nonlocal worker_wait_s_total
            nonlocal worker_wait_last_s
            nonlocal result_process_s_total
            nonlocal result_process_last_s
            nonlocal pending_depth_sum
            nonlocal pending_depth_samples
            nonlocal starvation_events
            elapsed = elapsed_offset_s + (now - start_time)
            prune_total_j = progress["possible_j_completed"]
            actual_total_j = progress["actual_j_completed"]
            prune_skipped_j = max(0, prune_total_j - actual_total_j)
            prune_total_k = progress["possible_k_completed"]
            prune_skipped_k = progress["skipped_k_completed"]
            checked = progress["actual_k_completed"]

            cur_elapsed = max(1e-9, now - last_cur_time)
            delta_checked = checked - last_cur_checked

            prune_j_all = 0.0
            if prune_total_j > 0:
                prune_j_all = 100.0 * (prune_skipped_j / prune_total_j)
            prune_k_all = 0.0
            if prune_total_k > 0:
                prune_k_all = 100.0 * (prune_skipped_k / prune_total_k)

            cur_window.append(
                (
                    now,
                    checked,
                )
            )
            while len(cur_window) >= 2 and now - cur_window[0][0] > history_seconds:
                cur_window.popleft()

            base_t, base_checked = cur_window[0]
            win_elapsed = max(1e-9, now - base_t)
            win_delta_checked = checked - base_checked

            prune_j_cur = 0.0
            if current_i_classified_j > 0:
                prune_j_cur = 100.0 * (current_i_skipped_j / current_i_classified_j)

            prune_k_cur = prune_k_all
            if current_j_index is not None and current_j_possible_k > 0:
                prune_k_cur = 100.0 * (current_j_skipped_k / current_j_possible_k)

            p2_single_all = _pct(progress["p2_singleton_total"], prune_total_j)
            p2_single_last = _pct(p2_last_singleton, p2_last_row_len) if p2_last_row_len > 0 else None
            p2_relaxed_wrong_last = (
                _pct(p2_last_relaxed_wrong, p2_last_row_len) if p2_last_row_len > 0 else None
            )

            p2_i_prev_pct = 0.0
            prune_j_last = last_completed_i_p2_pct
            if prev_i_classified_j > 0:
                p2_i_prev_pct = 100.0 * (prev_i_skipped_j / prev_i_classified_j)
                prune_j_last = p2_i_prev_pct
            p3_j_cur_pct = 0.0
            if current_j_index is not None and current_j_possible_k > 0:
                p3_j_cur_pct = 100.0 * (current_j_skipped_k / current_j_possible_k)
            prune_k_last = last_completed_j_p3_pct
            if prev_j_index is not None and prev_j_possible_k > 0:
                p3_j_prev_pct = 100.0 * (prev_j_skipped_k / prev_j_possible_k)
                prune_k_last = p3_j_prev_pct

            lvl1_cur_pruned = p2_last_singleton
            lvl1_cur_total = p2_last_row_len
            lvl1_all_pruned = progress["p2_singleton_total"]
            lvl1_all_total = prune_total_j

            lvl2_cur_pruned = prev_j_skipped_k if prev_j_index is not None else 0
            lvl2_cur_total = prev_j_possible_k if prev_j_index is not None else 0
            lvl2_all_pruned = prune_skipped_k
            lvl2_all_total = prune_total_k

            # Axis-kbest removed in strict CPU path. Keep L3 placeholders as zeros
            # to preserve renderer call signatures.
            lvl3_cur_pruned = 0
            lvl3_cur_total = 0
            lvl3_all_pruned = 0
            lvl3_all_total = 0
            lvl1_all_k_equiv = progress["p2_singleton_k_equiv"]
            lvl2_all_k_equiv = progress["skipped_k_completed"]
            lvl3_all_k_equiv = 0

            speed_all = checked / elapsed if elapsed > 0 else 0.0
            speed_cur = win_delta_checked / win_elapsed if win_delta_checked > 0 else (
                delta_checked / cur_elapsed
            )
            worker_compute_total_s = float(progress["worker_compute_s_total"])
            worker_compute_window.append((now, worker_compute_total_s))
            while (
                len(worker_compute_window) >= 2
                and now - worker_compute_window[0][0] > history_seconds
            ):
                worker_compute_window.popleft()
            _, base_worker_compute_s = worker_compute_window[0]
            win_delta_worker_compute_s = max(0.0, worker_compute_total_s - base_worker_compute_s)
            worker_speed_all_per = (
                checked / worker_compute_total_s if worker_compute_total_s > 0.0 else 0.0
            )
            worker_speed_cur_per = (
                win_delta_checked / win_delta_worker_compute_s
                if win_delta_worker_compute_s > 0.0
                else worker_speed_all_per
            )
            worker_fill_all_pct = (
                100.0
                * worker_compute_total_s
                / max(1e-9, elapsed * worker_count)
                if elapsed > 0.0
                else 0.0
            )
            worker_fill_cur_pct = (
                100.0
                * win_delta_worker_compute_s
                / max(1e-9, win_elapsed * worker_count)
                if win_elapsed > 0.0
                else 0.0
            )
            worker_fill_all_pct = max(0.0, min(worker_fill_all_pct, 100.0))
            worker_fill_cur_pct = max(0.0, min(worker_fill_cur_pct, 100.0))
            overhead_all_pct = max(0.0, 100.0 - worker_fill_all_pct)
            overhead_cur_pct = max(0.0, 100.0 - worker_fill_cur_pct)
            saved_k_equiv = progress["skipped_k_completed"] + progress["p2_skipped_k_equiv"]
            saved_singleton_k_equiv = progress["p2_singleton_k_equiv"]
            saved_tail_k_equiv = progress["skipped_k_completed"]
            saved_window.append((now, saved_k_equiv))
            saved_singleton_window.append((now, saved_singleton_k_equiv))
            saved_tail_window.append((now, saved_tail_k_equiv))
            while len(saved_window) >= 2 and now - saved_window[0][0] > history_seconds:
                saved_window.popleft()
            while len(saved_singleton_window) >= 2 and now - saved_singleton_window[0][0] > history_seconds:
                saved_singleton_window.popleft()
            while len(saved_tail_window) >= 2 and now - saved_tail_window[0][0] > history_seconds:
                saved_tail_window.popleft()
            base_saved_t, base_saved = saved_window[0]
            _ = base_saved_t
            win_delta_saved = max(0, saved_k_equiv - base_saved)
            _, base_saved_singleton = saved_singleton_window[0]
            _, base_saved_tail = saved_tail_window[0]
            cur_singleton_saved_k_equiv = max(0, saved_singleton_k_equiv - base_saved_singleton)
            cur_tail_saved_k_equiv = max(0, saved_tail_k_equiv - base_saved_tail)
            cur_considered_k_equiv = max(0, win_delta_checked + win_delta_saved)
            cur_saved_k_equiv = win_delta_saved
            tt_saved_clock_s = saved_k_equiv / speed_all if speed_all > 0 else 0.0
            tt_saved_core_s = tt_saved_clock_s * worker_count

            # Consistent baseline model (all values in naive k-eval units):
            # - baseline_total: full N^3 triangle.
            # - considered_baseline: checked + pruned-to-date (k-equivalent).
            # - prune_eff_considered: observed pruning over considered work.
            baseline_total = float(possible_k_total)
            considered_baseline = float(checked + saved_k_equiv)
            considered_baseline = max(0.0, min(considered_baseline, baseline_total))
            prune_eff_considered = (
                max(0.0, min(float(saved_k_equiv) / considered_baseline, 0.999999))
                if considered_baseline > 0.0
                else 0.0
            )
            # "Current": credit only pruning actually realized so far.
            # This is conservative because it assumes no additional pruning from now on.
            est_total_actual_current = baseline_total - float(saved_k_equiv)
            remaining_actual_current = max(0.0, est_total_actual_current - checked)

            speed_for_eta = speed_cur if speed_cur > 0 else speed_all
            eta_s = remaining_actual_current / speed_for_eta if speed_for_eta > 0 else 0.0
            ett_s = elapsed + eta_s

            # "Projected": assume the currently observed prune efficiency continues.
            # This should be <= Current total work at the same throughput.
            est_total_actual_proj = baseline_total * (1.0 - prune_eff_considered)
            eta_extrap_s = None
            ett_extrap_s = None
            projected_kps = None
            if speed_for_eta > 0:
                remaining_actual_proj = max(0.0, est_total_actual_proj - checked)
                eta_extrap_s = remaining_actual_proj / speed_for_eta
                ett_extrap_s = elapsed + eta_extrap_s
                projected_kps = speed_for_eta
            speed_rel_drift = (
                abs(speed_cur - speed_all) / max(speed_all, 1e-9)
                if speed_all > 0 and speed_cur > 0
                else 1.0
            )
            if (
                initial_ett_s is None
                and speed_all > 0
                and elapsed >= INITIAL_ETT_MIN_ELAPSED_S
                and checked >= INITIAL_ETT_MIN_CHECKED
                and win_elapsed >= min(history_seconds, 30.0)
                and (
                    speed_rel_drift <= BASELINE_SPEED_STABILITY_MAX_REL_DRIFT
                    or elapsed >= max(300.0, 3.0 * INITIAL_ETT_MIN_ELAPSED_S)
                )
            ):
                baseline_capture_speed = speed_all
                baseline_capture_elapsed_s = elapsed
                baseline_capture_checked = float(checked)
                # t=0 baseline estimate: no-pruning total N^3 work at warmed/stable throughput.
                initial_ett_s = baseline_total / baseline_capture_speed
            # Keep displayed current throughput consistent with ETA/ETT model.
            observed_kps = speed_for_eta if speed_for_eta > 0 else speed_all
            baseline_kps = baseline_capture_speed if initial_ett_s is not None else None
            l1_pct = _pct(progress["completed_i"], outer_total)
            l2_pct = _pct(prune_total_j, possible_j_total)
            l3_pct = _pct(prune_total_k, possible_k_total)

            did_snapshot = False
            if elapsed >= next_snapshot_time:
                snapshots.append(
                    {
                        "elapsed_s": elapsed,
                        "completed_i": progress["completed_i"],
                        "possible_j": prune_total_j,
                        "actual_j": max(0, prune_total_j - prune_skipped_j),
                        "possible_k": prune_total_k,
                        "actual_k": checked,
                        "prune_j_pct": prune_j_all,
                        "prune_k_pct": prune_k_all,
                        "prune_j_cur_pct": prune_j_cur,
                        "prune_k_cur_pct": prune_k_cur,
                        "speed": speed_all,
                        "speed_cur": speed_cur,
                        "eta_s": eta_s,
                        "ett_s": ett_s,
                        "l1_pct": l1_pct,
                        "l2_pct": l2_pct,
                        "l3_pct": l3_pct,
                        "floor": progress["floor"] if progress["floor"] is not None else 0.0,
                        "answer_floor": progress["answer_floor"],
                        "considered_frac": (
                            max(0.0, min(considered_baseline / baseline_total, 1.0))
                            if baseline_total > 0.0
                            else 0.0
                        ),
                        "prune_eff_considered": prune_eff_considered,
                    }
                )
                next_snapshot_time += history_seconds
                did_snapshot = True

            last_floor_delta = 0.0
            last_floor_lift_elapsed = None
            best_floor_delta = 0.0
            best_floor_lift_elapsed = None
            answer_last_floor_delta = None
            answer_last_floor_lift_elapsed = None
            answer_best_floor_delta = None
            answer_best_floor_lift_elapsed = None
            prev_floor = None
            prev_answer_floor = None
            for s in snapshots:
                cur_floor = s["floor"]
                if prev_floor is not None and cur_floor > prev_floor:
                    delta = cur_floor - prev_floor
                    last_floor_delta = delta
                    last_floor_lift_elapsed = s["elapsed_s"]
                    if delta > best_floor_delta:
                        best_floor_delta = delta
                        best_floor_lift_elapsed = s["elapsed_s"]
                prev_floor = cur_floor
                cur_answer_floor = s.get("answer_floor")
                if (
                    prev_answer_floor is not None and
                    cur_answer_floor is not None and
                    cur_answer_floor > prev_answer_floor
                ):
                    a_delta = cur_answer_floor - prev_answer_floor
                    answer_last_floor_delta = a_delta
                    answer_last_floor_lift_elapsed = s["elapsed_s"]
                    if answer_best_floor_delta is None or a_delta > answer_best_floor_delta:
                        answer_best_floor_delta = a_delta
                        answer_best_floor_lift_elapsed = s["elapsed_s"]
                prev_answer_floor = cur_answer_floor
            if last_floor_lift_elapsed is None and checkpoint_last_floor_lift_elapsed_s is not None:
                last_floor_lift_elapsed = checkpoint_last_floor_lift_elapsed_s
                last_floor_delta = checkpoint_last_floor_lift_delta
            if best_floor_lift_elapsed is None and checkpoint_best_floor_lift_elapsed_s is not None:
                best_floor_lift_elapsed = checkpoint_best_floor_lift_elapsed_s
                best_floor_delta = checkpoint_best_floor_lift_delta
            if (
                answer_last_floor_lift_elapsed is None
                and checkpoint_answer_last_floor_lift_elapsed_s is not None
            ):
                answer_last_floor_lift_elapsed = checkpoint_answer_last_floor_lift_elapsed_s
                answer_last_floor_delta = checkpoint_answer_last_floor_lift_delta
            if (
                answer_best_floor_lift_elapsed is None
                and checkpoint_answer_best_floor_lift_elapsed_s is not None
            ):
                answer_best_floor_lift_elapsed = checkpoint_answer_best_floor_lift_elapsed_s
                answer_best_floor_delta = checkpoint_answer_best_floor_lift_delta

            recent_samples = snapshots[-6:]
            floor_display = progress["floor"] if progress["floor"] is not None else 0.0
            floor_50th = (
                best_triples[0][0] if len(best_triples) == TOP_TRIPLES else None
            )
            answer_floor_live = (
                progress["answer_floor"] if progress["answer_floor"] is not None else None
            )
            answer_floor_5th = (
                best_answer_triples[0][0]
                if len(best_answer_triples) == TOP_ANSWER_TRIPLES
                else None
            )
            answer_best_live = (
                max(t[0] for t in best_answer_triples)
                if best_answer_triples
                else None
            )
            global_best_live = (
                max(t[0] for t in best_triples)
                if best_triples
                else None
            )
            answer_heap_size = len(best_answer_triples)
            answer_checked = int(progress["actual_answer_k_completed"])
            pending_fill_pct = (
                100.0
                * (pending_depth_sum / max(1, pending_depth_samples))
                / max(1, max_pending_cap)
            )

            if now >= next_render_time:
                if progress_mode in ("dashboard", "live"):
                    size = shutil.get_terminal_size((80, 24))
                    if size.columns < 80 or size.lines < 12:
                        output = (
                            "Expand terminal for diagnostics "
                            f"(need >=80x12, current {size.columns}x{size.lines})"
                        )
                    elif size.columns < 120:
                        # Compact mode targets the historical 96-column layout when available.
                        compact_width = max(80, min(size.columns - 2, 96))
                        output = _render_dashboard_compact(
                            width=compact_width,
                            elapsed=elapsed,
                            history_seconds=history_seconds,
                            allowed_count=n_allowed,
                            answer_count=len(answers),
                            worker_count=worker_count,
                            chunk_size=chunk_size,
                            l1_pct=l1_pct,
                            l2_pct=l2_pct,
                            completed_i=progress["completed_i"],
                            outer_total=outer_total,
                            current_mid_done=current_mid_done,
                            current_mid_total=current_mid_total,
                            possible_j_completed=prune_total_j,
                            possible_j_total=possible_j_total,
                            lvl1_cur_pruned=lvl1_cur_pruned,
                            lvl1_cur_total=lvl1_cur_total,
                            lvl1_all_pruned=lvl1_all_pruned,
                            lvl1_all_total=lvl1_all_total,
                            lvl2_cur_pruned=lvl2_cur_pruned,
                            lvl2_cur_total=lvl2_cur_total,
                            lvl2_all_pruned=lvl2_all_pruned,
                            lvl2_all_total=lvl2_all_total,
                            lvl3_cur_pruned=lvl3_cur_pruned,
                            lvl3_cur_total=lvl3_cur_total,
                            lvl3_all_pruned=lvl3_all_pruned,
                            lvl3_all_total=lvl3_all_total,
                            total_triples=possible_k_total,
                            lvl1_all_k_equiv=lvl1_all_k_equiv,
                            lvl2_all_k_equiv=lvl2_all_k_equiv,
                            lvl3_all_k_equiv=lvl3_all_k_equiv,
                            cur_singleton_saved_k_equiv=cur_singleton_saved_k_equiv,
                            cur_tail_saved_k_equiv=cur_tail_saved_k_equiv,
                            cur_saved_k_equiv=cur_saved_k_equiv,
                            cur_considered_k_equiv=cur_considered_k_equiv,
                            prune_j_last=prune_j_last,
                            prune_j_all=prune_j_all,
                            prune_k_last=prune_k_last,
                            prune_k_all=prune_k_all,
                            speed_cur=speed_cur,
                            speed_all=speed_all,
                            worker_speed_cur_per=worker_speed_cur_per,
                            worker_speed_all_per=worker_speed_all_per,
                            worker_fill_cur_pct=worker_fill_cur_pct,
                            worker_fill_all_pct=worker_fill_all_pct,
                            overhead_cur_pct=overhead_cur_pct,
                            overhead_all_pct=overhead_all_pct,
                            baseline_kps=baseline_kps,
                            observed_kps=observed_kps,
                            projected_kps=projected_kps,
                            eta_s=eta_s,
                            ett_s=ett_s,
                            initial_ett_s=initial_ett_s,
                            eta_extrap_s=eta_extrap_s,
                            ett_extrap_s=ett_extrap_s,
                            checked=checked,
                            saved_k_equiv=saved_k_equiv,
                            floor=floor_display,
                            floor_50th=floor_50th,
                            answer_floor=answer_floor_live,
                            answer_floor_5th=answer_floor_5th,
                            answer_heap_size=answer_heap_size,
                            answer_best=answer_best_live,
                            answer_checked=answer_checked,
                            global_best=global_best_live,
                            max_entropy=max_entropy,
                            last_floor_delta=last_floor_delta,
                            last_floor_lift_elapsed=last_floor_lift_elapsed,
                            best_floor_delta=best_floor_delta,
                            best_floor_lift_elapsed=best_floor_lift_elapsed,
                            answer_last_floor_delta=answer_last_floor_delta,
                            answer_last_floor_lift_elapsed=answer_last_floor_lift_elapsed,
                            answer_best_floor_delta=answer_best_floor_delta,
                            answer_best_floor_lift_elapsed=answer_best_floor_lift_elapsed,
                            sched_dispatch_all_s=sched_dispatch_s_total,
                            worker_wait_all_s=worker_wait_s_total,
                            result_process_all_s=result_process_s_total,
                            pending_fill_pct=pending_fill_pct,
                            max_pending_cap=max_pending_cap,
                            starvation_events=starvation_events,
                        )
                    else:
                        output = _render_dashboard(
                            worker_count=worker_count,
                            chunk_size=chunk_size,
                            elapsed=elapsed,
                            history_seconds=history_seconds,
                            allowed_count=n_allowed,
                            answer_count=len(answers),
                            l1_pct=l1_pct,
                            l2_pct=l2_pct,
                            completed_i=progress["completed_i"],
                            outer_total=outer_total,
                            current_mid_done=current_mid_done,
                            current_mid_total=current_mid_total,
                            possible_j_completed=prune_total_j,
                            possible_j_total=possible_j_total,
                            p2_singleton_last=p2_single_last,
                            p2_singleton_all=p2_single_all,
                            p2_first_singleton_j_last=p2_last_first_singleton_offset,
                            p2_last_row_len=p2_last_row_len,
                            p2_relaxed_wrong_last=p2_relaxed_wrong_last,
                            p2_relaxed_false_skip_all=progress["p2_relaxed_false_skip"],
                            p2_possible_j_for_wrong_all=prune_total_j,
                            lvl1_cur_pruned=lvl1_cur_pruned,
                            lvl1_cur_total=lvl1_cur_total,
                            lvl1_all_pruned=lvl1_all_pruned,
                            lvl1_all_total=lvl1_all_total,
                            lvl2_cur_pruned=lvl2_cur_pruned,
                            lvl2_cur_total=lvl2_cur_total,
                            lvl2_all_pruned=lvl2_all_pruned,
                            lvl2_all_total=lvl2_all_total,
                            lvl3_cur_pruned=lvl3_cur_pruned,
                            lvl3_cur_total=lvl3_cur_total,
                            lvl3_all_pruned=lvl3_all_pruned,
                            lvl3_all_total=lvl3_all_total,
                            total_triples=possible_k_total,
                            lvl1_all_k_equiv=lvl1_all_k_equiv,
                            lvl2_all_k_equiv=lvl2_all_k_equiv,
                            lvl3_all_k_equiv=lvl3_all_k_equiv,
                            prune_j_last=prune_j_last,
                            prune_j_all=prune_j_all,
                            prune_k_last=prune_k_last,
                            prune_k_all=prune_k_all,
                            speed_cur=speed_cur,
                            speed_all=speed_all,
                            baseline_kps=baseline_kps,
                            observed_kps=observed_kps,
                            projected_kps=projected_kps,
                            eta_s=eta_s,
                            ett_s=ett_s,
                            eta_extrap_s=eta_extrap_s,
                            ett_extrap_s=ett_extrap_s,
                            initial_ett_s=initial_ett_s,
                            checked=checked,
                            saved_k_equiv=saved_k_equiv,
                            tt_saved_clock_s=tt_saved_clock_s,
                            tt_saved_core_s=tt_saved_core_s,
                            floor=floor_display,
                            floor_50th=floor_50th,
                            answer_floor=answer_floor_live,
                            answer_floor_5th=answer_floor_5th,
                            answer_heap_size=answer_heap_size,
                            answer_best=answer_best_live,
                            global_best=global_best_live,
                            answer_checked=answer_checked,
                            max_entropy=max_entropy,
                            last_floor_delta=last_floor_delta,
                            last_floor_lift_elapsed=last_floor_lift_elapsed,
                            best_floor_delta=best_floor_delta,
                            best_floor_lift_elapsed=best_floor_lift_elapsed,
                            answer_last_floor_delta=answer_last_floor_delta,
                            answer_last_floor_lift_elapsed=answer_last_floor_lift_elapsed,
                            answer_best_floor_delta=answer_best_floor_delta,
                            answer_best_floor_lift_elapsed=answer_best_floor_lift_elapsed,
                            recent_samples=recent_samples,
                            sched_dispatch_last_s=sched_dispatch_last_s,
                            sched_dispatch_all_s=sched_dispatch_s_total,
                            worker_wait_last_s=worker_wait_last_s,
                            worker_wait_all_s=worker_wait_s_total,
                            result_process_last_s=result_process_last_s,
                            result_process_all_s=result_process_s_total,
                            pending_fill_pct=pending_fill_pct,
                            max_pending_cap=max_pending_cap,
                            starvation_events=starvation_events,
                            cur_saved_k_equiv=cur_saved_k_equiv,
                            cur_considered_k_equiv=cur_considered_k_equiv,
                        )
                    sys.stdout.write("\033[2J\033[H")
                    sys.stdout.write(output + "\n")
                    sys.stdout.flush()
                elif progress_mode == "log" and did_snapshot:
                    p2_last_str = _fmt_pct_or_na(prune_j_last).strip()
                    p3_last_str = _fmt_pct_or_na(prune_k_last).strip()
                    print(
                        f"[{elapsed/3600:6.2f}h] "
                        f"L1 {l1_pct:5.1f}% ({progress['completed_i']:,}/{outer_total:,}) | "
                        f"L2 {l2_pct:5.1f}% ({prune_total_j:,}/{possible_j_total:,})"
                    )
                    print(
                        f"           P2 last/all {p2_last_str}/{prune_j_all:5.1f}% | "
                        f"P3 last/all {p3_last_str}/{prune_k_all:5.1f}% | "
                        f"spd {speed_cur:,.0f}/{speed_all:,.0f}/s | eta {_fmt_ddhhmm(eta_s)} | "
                        f"ett {_fmt_ddhhmm(ett_s)} | "
                        f"floor {floor_display:.4f}"
                    )
                last_cur_time = now
                last_cur_checked = checked
                next_render_time = now + DASHBOARD_REFRESH_SECONDS

        # Immediate first paint so startup does not look stalled.
        emit_status(time.time())

        for pos_i in range(resume_pos_i, outer_total):
            i = sorted_indices[pos_i]
            h1 = sorted_entropies[pos_i]
            outer_possible_j = max(0, n_allowed - pos_i - 2)
            current_mid_total = max(1, outer_possible_j)
            current_mid_done = 0
            current_i_classified_j = 0
            current_i_skipped_j = 0
            current_j_index = None
            current_j_possible_k = 0
            current_j_skipped_k = 0
            prev_j_index = None
            prev_j_possible_k = 0
            prev_j_skipped_k = 0
            next_pct_bucket = 1
            p2_singleton_count = 0
            p2_first_singleton_j = None
            p2_first_singleton_offset = None
            p2_encountered_skip_this_i = False
            p2_relaxed_false_skip_i = 0
            row_i = matrix_u32[i]
            row_i_243 = row_i * 243

            def maybe_log_pct_crossings(now):
                nonlocal next_pct_bucket
                if debug_prune_handle is None or current_mid_total <= 0:
                    return
                pct_floor = int((current_i_classified_j * 100) // current_mid_total)
                if pct_floor < next_pct_bucket:
                    return
                all_possible_j = progress["possible_j_completed"]
                all_skipped_j = all_possible_j - progress["actual_j_completed"]
                all_possible_k = progress["possible_k_completed"]
                all_skipped_k = progress["skipped_k_completed"]
                while next_pct_bucket <= pct_floor and next_pct_bucket <= 100:
                    debug_prune_handle.write(
                        f"pct,{now-start_time:.3f},{pos_i},,{next_pct_bucket},"
                        f"{current_mid_total},{current_i_classified_j},{current_i_skipped_j},"
                        ",,,,,"  # first-prune and tail-cutoff fields are loop-end only
                        f"{all_possible_j},{all_skipped_j},"
                        f"{all_possible_k},{all_skipped_k}\n"
                    )
                    next_pct_bucket += 1


            if len(best_triples) == TOP_TRIPLES and pos_i + 2 < n_allowed:
                cutoff_all = max(best_triples[0][0], shared_floor.value)
                upper_all = min(
                    max_entropy,
                    h1 + sorted_entropies[pos_i + 1] + sorted_entropies[pos_i + 2],
                )
                can_exit_all = upper_all <= cutoff_all

                can_exit_answer = True
                if sorted_is_answer[pos_i]:
                    cutoff_answer = max(
                        best_answer_triples[0][0] if len(best_answer_triples) == TOP_ANSWER_TRIPLES else -1.0,
                        shared_answer_floor.value,
                    )
                    if cutoff_answer < 0.0:
                        can_exit_answer = False
                    elif answer_count_suffix[pos_i + 1] >= 2:
                        upper_answer = min(
                            max_entropy,
                            h1 + answer_top1_suffix[pos_i + 1] + answer_top2_suffix[pos_i + 1],
                        )
                        can_exit_answer = upper_answer <= cutoff_answer

                if can_exit_all and can_exit_answer:
                    early_exit_count += outer_total - pos_i
                    if checkpoint_file is not None:
                        _write_checkpoint(checkpoint_file, build_checkpoint_payload(outer_total))
                    break

            pending = deque()
            next_pos_j = pos_i + 1
            first_p2_prune_j = None
            first_p2_prune_reported = False
            # Keep dispatch serial in order while allowing enough in-flight work
            # to saturate workers.
            max_pending = max_pending_cap

            while next_pos_j < n_allowed - 1 or pending:
                dispatch_block_t0 = time.perf_counter()
                while next_pos_j < n_allowed - 1 and len(pending) < max_pending:
                    pos_j = next_pos_j
                    j = sorted_indices[pos_j]
                    cutoff_all = (
                        max(best_triples[0][0], shared_floor.value)
                        if len(best_triples) == TOP_TRIPLES
                        else -1.0
                    )
                    cutoff_answer = max(
                        best_answer_triples[0][0] if len(best_answer_triples) == TOP_ANSWER_TRIPLES else -1.0,
                        shared_answer_floor.value,
                    )
                    pair_can_be_answer = bool(sorted_is_answer[pos_i] and sorted_is_answer[pos_j])

                    h12 = two_guess_entropy(row_i_243, matrix_u32[j])
                    if cutoff_all >= 0.0 and pos_j + 1 < n_allowed:
                        upper_bound = min(max_entropy, h12 + sorted_entropies[pos_j + 1])
                        can_skip_all = upper_bound <= cutoff_all
                        can_skip_answer = True
                        if pair_can_be_answer:
                            if cutoff_answer < 0.0:
                                can_skip_answer = False
                            elif answer_count_suffix[pos_j + 1] >= 1:
                                upper_answer_j = min(
                                    max_entropy,
                                    h12 + answer_top1_suffix[pos_j + 1],
                                )
                                can_skip_answer = upper_answer_j <= cutoff_answer
                        if can_skip_all and can_skip_answer:
                            # Strict mode: Post-H12 bound is non-monotonic in j, so we can
                            # only safely skip THIS j, not all remaining j's. Continue scanning.
                            if not p2_encountered_skip_this_i:
                                p2_encountered_skip_this_i = True
                            saved_here = max(0, n_allowed - pos_j - 1)
                            progress["p2_skipped_k_equiv"] += saved_here
                            progress["p2_singleton_k_equiv"] += saved_here
                            progress["possible_j_completed"] += 1
                            current_i_classified_j += 1
                            current_i_skipped_j += 1
                            p2_singleton_count += 1
                            progress["p2_singleton_total"] += 1
                            if p2_first_singleton_j is None:
                                p2_first_singleton_j = pos_j
                                p2_first_singleton_offset = max(0, pos_j - (pos_i + 1))
                            current_mid_done = current_i_classified_j
                            maybe_log_pct_crossings(time.time())
                            if first_p2_prune_j is None:
                                first_p2_prune_j = pos_j
                            if (
                                debug_prune
                                and pos_i == 0
                                and not first_p2_prune_reported
                            ):
                                line = (
                                    f"[DEBUG-FIRST-P2] i=0 first_prune_j={pos_j} "
                                    f"classified_j={current_i_classified_j:,} "
                                    f"skipped_j={current_i_skipped_j:,}"
                                )
                                print(line, flush=True)
                                try:
                                    with open(debug_prune_log, "a", encoding="ascii") as dbg:
                                        dbg.write(line + "\\n")
                                except OSError:
                                    pass
                                first_p2_prune_reported = True
                                if debug_stop_on_first_p2_i0:
                                    return
                            next_pos_j += 1
                            emit_status(time.time())
                            continue

                    row12_scaled = row_i * 59049 + matrix_u32[j] * 243
                    # Track false skips: if we skipped a j earlier but then process a later j,
                    # it means the post-H12 pruning heuristic wasn't perfect (h12 wasn't monotonic)
                    if p2_encountered_skip_this_i:
                        p2_relaxed_false_skip_i += 1
                    async_result = pool.apply_async(
                        _worker_k_branch,
                        ((i, pos_i, pos_j, row12_scaled, h12, pair_can_be_answer, cutoff_answer),),
                    )
                    pending.append(async_result)
                    next_pos_j += 1
                    emit_status(time.time())

                dispatch_block_s = max(0.0, time.perf_counter() - dispatch_block_t0)
                sched_dispatch_last_s = dispatch_block_s
                sched_dispatch_s_total += dispatch_block_s
                pending_depth_sum += len(pending)
                pending_depth_samples += 1

                if pending:
                    wait_t0 = time.perf_counter()
                    result = pending.popleft().get()
                    wait_s = max(0.0, time.perf_counter() - wait_t0)
                    worker_wait_last_s = wait_s
                    worker_wait_s_total += wait_s

                    process_t0 = time.perf_counter()
                    progress["possible_j_completed"] += 1
                    progress["actual_j_completed"] += 1
                    current_i_classified_j += 1
                    current_mid_done = current_i_classified_j
                    maybe_log_pct_crossings(time.time())
                    progress["possible_k_completed"] += result["possible_k"]
                    progress["actual_k_completed"] += result["actual_k"]
                    progress["actual_answer_k_completed"] += result.get("actual_answer_k", 0)
                    progress["worker_compute_s_total"] += result.get("worker_compute_s", 0.0)
                    progress["skipped_k_completed"] += result["possible_k"] - result["actual_k"]
                    prev_j_index = current_j_index
                    prev_j_possible_k = current_j_possible_k
                    prev_j_skipped_k = current_j_skipped_k
                    current_j_index = result["pos_j"]
                    current_j_possible_k = result["possible_k"]
                    current_j_skipped_k = result["possible_k"] - result["actual_k"]
                    if current_j_possible_k > 0:
                        last_completed_j_p3_pct = (
                            100.0 * (current_j_skipped_k / current_j_possible_k)
                        )

                    for triple in result["local_best"]:
                        if len(best_triples) < TOP_TRIPLES:
                            heapq.heappush(best_triples, triple)
                        elif triple[0] > best_triples[0][0]:
                            heapq.heapreplace(best_triples, triple)
                    for triple in result["local_answer_best"]:
                        if len(best_answer_triples) < TOP_ANSWER_TRIPLES:
                            heapq.heappush(best_answer_triples, triple)
                        elif triple[0] > best_answer_triples[0][0]:
                            heapq.heapreplace(best_answer_triples, triple)
                    if len(best_triples) == TOP_TRIPLES:
                        progress["floor"] = best_triples[0][0]
                        with shared_floor.get_lock():
                            if best_triples[0][0] > shared_floor.value:
                                shared_floor.value = best_triples[0][0]
                    if len(best_answer_triples) == TOP_ANSWER_TRIPLES:
                        progress["answer_floor"] = best_answer_triples[0][0]
                        with shared_answer_floor.get_lock():
                            if best_answer_triples[0][0] > shared_answer_floor.value:
                                shared_answer_floor.value = best_answer_triples[0][0]
                    now_elapsed_for_floor = elapsed_offset_s + (time.time() - start_time)
                    if progress["floor"] is not None:
                        if (
                            prev_floor_for_checkpoint is not None
                            and progress["floor"] > prev_floor_for_checkpoint
                        ):
                            floor_delta = progress["floor"] - prev_floor_for_checkpoint
                            checkpoint_global_promote_count += 1
                            checkpoint_global_promote_bits += floor_delta
                            checkpoint_last_floor_lift_delta = floor_delta
                            checkpoint_last_floor_lift_elapsed_s = now_elapsed_for_floor
                            if floor_delta > checkpoint_best_floor_lift_delta:
                                checkpoint_best_floor_lift_delta = floor_delta
                                checkpoint_best_floor_lift_elapsed_s = now_elapsed_for_floor
                        prev_floor_for_checkpoint = progress["floor"]
                    if progress["answer_floor"] is not None:
                        if (
                            prev_answer_floor_for_checkpoint is not None
                            and progress["answer_floor"] > prev_answer_floor_for_checkpoint
                        ):
                            answer_floor_delta = progress["answer_floor"] - prev_answer_floor_for_checkpoint
                            checkpoint_answer_promote_count += 1
                            checkpoint_answer_promote_bits += answer_floor_delta
                            checkpoint_answer_last_floor_lift_delta = answer_floor_delta
                            checkpoint_answer_last_floor_lift_elapsed_s = now_elapsed_for_floor
                            if (
                                checkpoint_answer_best_floor_lift_delta is None
                                or answer_floor_delta > checkpoint_answer_best_floor_lift_delta
                            ):
                                checkpoint_answer_best_floor_lift_delta = answer_floor_delta
                                checkpoint_answer_best_floor_lift_elapsed_s = now_elapsed_for_floor
                        prev_answer_floor_for_checkpoint = progress["answer_floor"]
                    process_s = max(0.0, time.perf_counter() - process_t0)
                    result_process_last_s = process_s
                    result_process_s_total += process_s
                    emit_status(time.time())
                else:
                    starvation_events += 1

            skipped_j = outer_possible_j - current_i_classified_j
            if skipped_j > 0:
                progress["possible_j_completed"] += skipped_j
                current_i_classified_j += skipped_j
                current_mid_done = current_i_classified_j
                maybe_log_pct_crossings(time.time())

            if first_p2_prune_j is not None and run_first_p2_i is None:
                run_first_p2_i = pos_i
                run_first_p2_j = first_p2_prune_j
                run_first_p2_elapsed_s = time.time() - start_time
                if debug_prune_handle is not None:
                    debug_prune_handle.write(
                        f"run_first_p2,{run_first_p2_elapsed_s:.3f},{run_first_p2_i},{run_first_p2_j},"
                        ",,,,,,,,,,,,\n"
                    )

            if debug_prune_handle is not None:
                first_offset = -1
                tail_len = 0
                tail_prune_ratio = ""
                if first_p2_prune_j is not None:
                    first_offset = max(0, first_p2_prune_j - (pos_i + 1))
                    tail_len = max(0, current_mid_total - first_offset)
                    if tail_len > 0:
                        tail_prune_ratio = f"{(current_i_skipped_j / tail_len):.6f}"
                all_possible_j = progress["possible_j_completed"]
                all_skipped_j = max(0, all_possible_j - progress["actual_j_completed"])
                all_possible_k = progress["possible_k_completed"]
                all_skipped_k = progress["skipped_k_completed"]
                debug_prune_handle.write(
                    f"loop_i,{time.time()-start_time:.3f},{pos_i},,"
                    f",{current_mid_total},{current_i_classified_j},{current_i_skipped_j},"
                    f"{'' if first_p2_prune_j is None else first_p2_prune_j},"
                    f"{'' if first_offset < 0 else first_offset},"
                    f"{tail_len},{current_i_skipped_j},{tail_prune_ratio},"
                    f"{all_possible_j},{all_skipped_j},{all_possible_k},{all_skipped_k}\n"
                )


            progress["completed_i"] += 1
            progress["p2_relaxed_false_skip"] += p2_relaxed_false_skip_i
            p2_last_row_len = current_i_classified_j
            p2_last_singleton = p2_singleton_count
            p2_last_relaxed_wrong = p2_relaxed_false_skip_i
            p2_last_first_singleton_offset = p2_first_singleton_offset
            prev_i_index = pos_i
            prev_i_classified_j = current_i_classified_j
            prev_i_skipped_j = current_i_skipped_j
            if current_i_classified_j > 0:
                last_completed_i_p2_pct = (
                    100.0 * (current_i_skipped_j / current_i_classified_j)
                )
            if debug_prune and pos_i <= 2:
                p2_i = (
                    100.0 * current_i_skipped_j / current_i_classified_j
                    if current_i_classified_j > 0
                    else 0.0
                )
                first_marker = "none" if first_p2_prune_j is None else str(first_p2_prune_j)
                line = (
                    f"[DEBUG] i={pos_i} classified_j={current_i_classified_j:,} "
                    f"skipped_j={current_i_skipped_j:,} p2_i={p2_i:.1f}% first_prune_j={first_marker}"
                )
                print(line, flush=True)
                try:
                    with open(debug_prune_log, "a", encoding="ascii") as dbg:
                        dbg.write(line + "\\n")
                except OSError:
                    pass
            current_mid_done = current_mid_total
            if checkpoint_file is not None:
                _write_checkpoint(checkpoint_file, build_checkpoint_payload(pos_i + 1))
            emit_status(time.time())

        if debug_prune_handle is not None:
            debug_prune_handle.close()

    best_triples.sort(reverse=True)

    if progress["completed_i"] < outer_total and progress["floor"] is not None:
        print(
            "Outer-level early exits occurred once remaining branch upper bounds "
            f"fell under floor (count: {early_exit_count:,})."
        )

    if snapshots:
        print("\nSearch history summary (sampled):")
        print(
            f"P2 all: {snapshots[0]['prune_j_pct']:.1f}% -> {snapshots[-1]['prune_j_pct']:.1f}% | "
            f"P3 all: {snapshots[0]['prune_k_pct']:.1f}% -> {snapshots[-1]['prune_k_pct']:.1f}%"
        )
        print(
            f"Speed all: {snapshots[0]['speed']:,.0f} -> {snapshots[-1]['speed']:,.0f} triple-evals/s"
        )
        print(
            f"Floor: {snapshots[0]['floor']:.4f} -> {snapshots[-1]['floor']:.4f} bits"
        )

    if stats_file is not None and snapshots:
        with open(stats_file, "w", encoding="ascii") as handle:
            handle.write(
                "elapsed_s,completed_i,possible_j,actual_j,possible_k,actual_k,"
                "prune_j_pct,prune_k_pct,prune_j_cur_pct,prune_k_cur_pct,"
                "speed,speed_cur,eta_s,l1_pct,l2_pct,l3_pct,floor\n"
            )
            for snap in snapshots:
                handle.write(
                    f"{snap['elapsed_s']:.3f},{snap['completed_i']},{snap['possible_j']},"
                    f"{snap['actual_j']},{snap['possible_k']},{snap['actual_k']},"
                    f"{snap['prune_j_pct']:.5f},{snap['prune_k_pct']:.5f},"
                    f"{snap['prune_j_cur_pct']:.5f},{snap['prune_k_cur_pct']:.5f},"
                    f"{snap['speed']:.5f},{snap['speed_cur']:.5f},{snap['eta_s']:.3f},"
                    f"{snap['l1_pct']:.5f},{snap['l2_pct']:.5f},{snap['l3_pct']:.5f},"
                    f"{snap['floor']:.6f}\n"
                )
        print(f"Saved sampled run statistics to {stats_file}.")

    best_answer_triples.sort(reverse=True)
    print(f"\nTop [+++] triples (non-adaptive, exact top {TOP_ANSWER_TRIPLES}):")
    if not best_answer_triples:
        print("none")
    else:
        for h123, i, j, k in best_answer_triples:
            print(f"{allowed[i]} + {allowed[j]} + {allowed[k]} [+++]: {h123:.4f} bits")

    print("\nTop three guess triples (non-adaptive, exact):")
    if verbose:
        print(
            "Legend: word1 + word2 + word3 [flags]: H123 bits (H1, H2, H3) | "
            "Cost: (H_best_single - H1) bits"
        )
    else:
        print("Legend: word1 + word2 + word3 [flags]: H123 bits")
    print("flags: [+++] all answers, mixed +/- indicate answer membership by position")

    for h123, i, j, k in best_triples:
        word_i = allowed[i]
        word_j = allowed[j]
        word_k = allowed[k]
        flag_i = "+" if word_i in answer_set else "-"
        flag_j = "+" if word_j in answer_set else "-"
        flag_k = "+" if word_k in answer_set else "-"

        if verbose:
            h1 = single_entropies[i]
            h2 = single_entropies[j]
            h3 = single_entropies[k]
            cost = best_single_entropy - h1
            print(
                f"{word_i} + {word_j} + {word_k} [{flag_i}{flag_j}{flag_k}]: "
                f"{h123:.4f} bits ({h1:.4f}, {h2:.4f}, {h3:.4f}) | Cost: {cost:.4f} bits"
            )
        else:
            print(f"{word_i} + {word_j} + {word_k} [{flag_i}{flag_j}{flag_k}]: {h123:.4f} bits")

    final_payload = build_checkpoint_payload(progress["completed_i"])
    final_payload["run_completed"] = True
    final_payload["finished_at_epoch_s"] = time.time()
    final_payload["top_triples_words"] = [
        {
            "entropy": float(h123),
            "i": int(i),
            "j": int(j),
            "k": int(k),
            "word_i": allowed[i],
            "word_j": allowed[j],
            "word_k": allowed[k],
        }
        for (h123, i, j, k) in best_triples
    ]
    final_payload["top_answer_triples_words"] = [
        {
            "entropy": float(h123),
            "i": int(i),
            "j": int(j),
            "k": int(k),
            "word_i": allowed[i],
            "word_j": allowed[j],
            "word_k": allowed[k],
        }
        for (h123, i, j, k) in best_answer_triples
    ]
    results_path = _write_timestamped_results(".wordle3_results", final_payload)
    print(f"\nSaved final results to {results_path}")


def run_specific_triple(answers, allowed, matrix, word1, word2, word3, verbose):
    answer_set = set(answers)

    try:
        i = allowed.index(word1)
    except ValueError as exc:
        raise ValueError(f"word not found in allowed list: {word1}") from exc

    try:
        j = allowed.index(word2)
    except ValueError as exc:
        raise ValueError(f"word not found in allowed list: {word2}") from exc

    try:
        k = allowed.index(word3)
    except ValueError as exc:
        raise ValueError(f"word not found in allowed list: {word3}") from exc

    single_entropies = np.array(
        [single_guess_entropy(matrix[idx]) for idx in range(len(allowed))]
    )
    best_single_entropy = float(np.max(single_entropies))
    h1 = float(single_entropies[i])
    h2 = float(single_entropies[j])
    h3 = float(single_entropies[k])

    matrix_u32 = matrix.astype(np.uint32)
    row12_scaled = matrix_u32[i] * 59049 + matrix_u32[j] * 243
    h123 = three_guess_entropy(row12_scaled, matrix_u32[k])
    cost = best_single_entropy - h1

    flag_i = "+" if word1 in answer_set else "-"
    flag_j = "+" if word2 in answer_set else "-"
    flag_k = "+" if word3 in answer_set else "-"

    print("\nSpecific three guess triple (non-adaptive, exact):")
    if verbose:
        print(
            "Legend: word1 + word2 + word3 [flags]: H123 bits (H1, H2, H3) | "
            "Cost: (H_best_single - H1) bits"
        )
    else:
        print("Legend: word1 + word2 + word3 [flags]: H123 bits")
    print("flags: [+++] all answers, mixed +/- indicate answer membership by position")
    if verbose:
        print(
            f"{word1} + {word2} + {word3} [{flag_i}{flag_j}{flag_k}]: "
            f"{h123:.4f} bits ({h1:.4f}, {h2:.4f}, {h3:.4f}) | Cost: {cost:.4f} bits"
        )
    else:
        print(f"{word1} + {word2} + {word3} [{flag_i}{flag_j}{flag_k}]: {h123:.4f} bits")


def confirm_three_guess(force):
    if force:
        return True

    print("WARNING: -words 3 is extremely expensive and may run for a very long time.")
    print("Use -force to skip this confirmation in non-interactive runs.")
    try:
        response = input("Type YES to continue: ").strip()
    except EOFError:
        print("Aborted: no interactive input available. Re-run with -force.")
        return False

    if response != "YES":
        print("Aborted.")
        return False

    return True


def parse_args():
    parser = argparse.ArgumentParser(
        description="Wordle entropy analyzer for one-, two-, and three-guess modes."
    )
    parser.add_argument(
        "-words",
        type=int,
        choices=(1, 2, 3),
        default=1,
        help="Number of opening words to optimize (default: 1).",
    )
    parser.add_argument(
        "-verbose",
        action="store_true",
        help="For pair/triple modes, show individual entropies and first-word cost.",
    )
    specific_group = parser.add_mutually_exclusive_group()
    specific_group.add_argument(
        "-pair",
        nargs=2,
        metavar=("WORD1", "WORD2"),
        help="Evaluate one specific pair; overrides -words.",
    )
    specific_group.add_argument(
        "-triple",
        nargs=3,
        metavar=("WORD1", "WORD2", "WORD3"),
        help="Evaluate one specific triple; overrides -words.",
    )
    parser.add_argument(
        "-force",
        action="store_true",
        help="Skip confirmation prompt for expensive -words 3 searches.",
    )
    parser.add_argument(
        "-workers",
        type=int,
        default=None,
        help="Worker processes for -words 2/-words 3 (default: 1 for -words 2, CPU count for -words 3).",
    )
    parser.add_argument(
        "-chunk-size",
        type=int,
        default=2,
        help="In-flight task multiplier per worker in -words 3 mode (default: 2).",
    )
    parser.add_argument(
        "-progress",
        choices=("dashboard", "live", "log", "off"),
        default="dashboard",
        help="Progress output style for -words 3 (default: dashboard).",
    )
    parser.add_argument(
        "-stats-file",
        type=str,
        default=None,
        help="Optional CSV path for sampled -words 3 run statistics.",
    )
    parser.add_argument(
        "-debug-prune-file",
        type=str,
        default=None,
        help="Optional line-buffered CSV path for prune diagnostics (1%% crossings + per-i first-prune/total-prunes records).",
    )
    parser.add_argument(
        "-checkpoint-file",
        type=str,
        default=None,
        help="Checkpoint JSON path for -words 3 (default: .wordle3_checkpoint.json).",
    )
    parser.add_argument(
        "-resume",
        choices=("ask", "auto", "new"),
        default="ask",
        help="Checkpoint behavior when file exists: ask (default), auto, or new (ignore old checkpoint).",
    )
    parser.add_argument(
        "-history-seconds",
        type=float,
        default=DEFAULT_HISTORY_SECONDS,
        help="Sampling period in seconds for run-history summaries in -words 3 mode.",
    )
    parser.add_argument(
        "--answers-file",
        type=str,
        default=None,
        help="Path to newline-separated answers word list (default: data/answers.txt).",
    )
    parser.add_argument(
        "--allowed-file",
        type=str,
        default=None,
        help="Path to newline-separated allowed word list (default: data/allowed.txt).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    answers, allowed = load_words(
        answers_path=args.answers_file,
        allowed_path=args.allowed_file,
    )
    matrix = load_or_build_matrix(
        allowed,
        answers,
        answers_path=args.answers_file,
        allowed_path=args.allowed_file,
    )

    if args.pair is not None:
        word1, word2 = (w.lower() for w in args.pair)
        try:
            run_specific_pair(answers, allowed, matrix, word1, word2, args.verbose)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        return

    if args.triple is not None:
        word1, word2, word3 = (w.lower() for w in args.triple)
        try:
            run_specific_triple(answers, allowed, matrix, word1, word2, word3, args.verbose)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        return

    if args.words == 1:
        run_single_guess(answers, allowed, matrix)
        return

    if args.words == 3:
        if not confirm_three_guess(args.force):
            return
        checkpoint_file = (
            args.checkpoint_file
            if args.checkpoint_file is not None
            else ".wordle3_checkpoint.json"
        )
        run_three_guess(
            answers,
            allowed,
            matrix,
            args.verbose,
            workers=args.workers,
            chunk_size=args.chunk_size,
            progress_mode=args.progress,
            stats_file=args.stats_file,
            debug_prune_file=args.debug_prune_file,
            checkpoint_file=checkpoint_file,
            resume_mode=args.resume,
            history_seconds=args.history_seconds,
        )
        return

    run_two_guess(answers, allowed, matrix, args.verbose, workers=args.workers)


if __name__ == "__main__":
    main()
