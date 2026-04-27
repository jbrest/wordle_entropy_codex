# Wordle 3-Guess Entropy Solver — Project Memory

## Project Overview
- CPU solver: `wordle_entropy.py` (multiprocessing, 24 workers)
- GPU solver: `src/cuda/cuda_entropy_codex.py` (CUDA via cupy)
- Spec doc: `docs/tui_homogenization_review.md`

## TUI Dashboard Spec (completed)
Both dashboards now follow `docs/tui_homogenization_review.md`.
Section order: Header → Progress → Pruning → Floor → Timing → Runtime

### Key formatting invariants
- Every `|` row must be padded to exactly same inner width as separator
- Percentage: 5-char string field `{f'{pct:.1f}%':>5}` (NOT `{pct:>5.1f}%` which is 6 chars)
- Time format: `DD:HH:MM` (no seconds)
- Count format: compact k/M/B/T, exactly 2 decimal places
- Rate: triples/sec in `k` with 1 decimal place
- Timing value clipping: `str(v)[-w:]` for right-aligned, `str(v)[:w]` for left-aligned
- Pruning: `_compact_same(num, den)` uses same suffix for both; `_prune_table_section` two-pass alignment
- Max entropy constant: `log2(2315) ≈ 11.1768`

### Table widths (separator dashes = inner_width + 2)
- Header: inner 64 (66 dashes)
- Pruning: cols (13, 20, 23, 21)
- Floor: cols (6, 7, 7, 16, 16), column named "Heap" not "Floor"
- Timing: cols (9, 8, 8, 8, 6, 9, 7)
- CPU Runtime: cols (24, 45), total 76
- GPU Runtime: upper (24, 45) → lower Phase mini-table (14, 14, 10, 14, 8), both 76 wide

## Key Helpers
- `_compact_same(num, den)` in `wordle_entropy.py` — same suffix for both values
- `_prune_cell(num, den)` — formats one pruning cell
- `_prune_table_section(rows_data)` — two-pass per-column alignment
- `_fmt_dhhmm` in `cuda_entropy_codex.py` — `DD:HH:MM` format

## Known Pending Items
- GPU `_emit_progress` doesn't receive `max_entropy` — header lacks theoretical max entropy
- GPU Floor section uses `best_bits`/`floor_bits` as placeholders (no answer heap data)
- `_render_dashboard` (full ≥120 col version) Runtime section is partial vs compact version
