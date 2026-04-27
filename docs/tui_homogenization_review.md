# TUI Homogenization Review

This review is organized section by section, with CPU and GPU shown side by side for each section.

The goal is:

- same section order
- same labels where the semantics are the same
- same time and percentage formatting
- stable column widths
- no avoidable truncation
- no malformed right borders

There should be one primary layout model for both engines. Compact mode should be the same semantic layout with fewer decimals and more compact counts, not a different dashboard.

## Renderer Invariants

These are non-negotiable.

1. Every interior row of a box must be padded to exactly the same inner width.
2. Wrapped header lines must be split first, then box width chosen from the longest wrapped line.
3. No row should decide its own width independently.
4. No label should be truncated until numeric precision and count compaction have already been reduced.
5. `Projected`, `Current (considered)`, and `Cumulative (considered)` must never be truncated.

If a box has inner width `W`, every row must be emitted as:

```text
| <content padded to W> |
```

not "print the content and then a border whenever it lands."

## Global Format Rules

### Time format

All time fields in all sections use `DD:HH:MM` — two-digit days, two-digit hours, two-digit minutes:

```text
%02d:%02d:%02d  →  00:05:20  (5 hours, 20 minutes)
                    03:17:43  (3 days, 17 hours, 43 minutes)
```

Seconds are dropped. Signed deltas prefix with `-`:

```text
-00:01:43  (negative 1 hour 43 minutes)
```

### Count format

All counts use compact decimal suffixes `k / M / B / T` with two decimal places. Numerator and denominator of a ratio always use the same suffix, chosen by the larger value:

```text
30.66B/244.79B    (not 30660.00M/244790.00M)
```

### Percentage format

Percentages in pruning and progress use one decimal place, right-aligned in a fixed 5-char field:

```text
" 5.6%"   (single digit — leading space)
"13.6%"   (double digit — no leading space)
"99.9%"   (triple digit — no leading space)
```

### Rate format

Rates (triples/sec) are expressed in `k` with one decimal place:

```text
838.5k    506.9k    632.5k
```

## Section Order

Use this order for both CPU and GPU:

1. Header
2. Progress
3. Pruning
4. Floor
5. Timing
6. Runtime

## Header

### Recommendation

- Both use the same box style.
- Content-fit width only (inner width = longest metadata line).
- Title centered.
- Metadata wrapped only at `|` separators.
- Every wrapped line padded to the same inner width.
- Answers line includes theoretical max entropy: `log₂(N_answers)` = `log₂(2315)` ≈ `11.1768` bits (constant; used as branch-and-bound ceiling).

### CPU

```text
+------------------------------------------------------------------+
|                    Wordle 3-guess CPU Strict                     |
+------------------------------------------------------------------+
| 14,855 allowed | 2,315 answers | theoretical max entropy 11.1768 |
| cores: 24 | queue depth: 2 | update: 30s                         |
+------------------------------------------------------------------+
```

### GPU

```text
+------------------------------------------------------------------+
|                    Wordle 3-guess GPU Strict                     |
+------------------------------------------------------------------+
| 14,855 allowed | 2,315 answers | theoretical max entropy 11.1768 |
| mode: 3 hybrid t-1 | chunk: 2,000,000 | update: 1s               |
+------------------------------------------------------------------+
```

## Progress

### Recommendation

- Same semantic columns in both engines: `Done / Total` and `Done / Revised`.
- CPU row label: `Triples` (checked + saved triple-equivalent).
- GPU row label: `Chunks`.
- Loop coordinates (`i/j/k`) must not appear in the main progress display.
- Pruning effects appear only through the revised denominator.

### CPU

```text
Progress
+---------------+---------------------+---------------------+
| Progress      | Done / Total        | Done / Revised      |
+---------------+---------------------+---------------------+
| Triples       | 387.78B/546.23B     | 387.78B/446.35B     |
| %             | 71.0%               | 86.9%               |
+---------------+---------------------+---------------------+
```

### GPU

```text
Progress
+---------------+---------------------+---------------------+
| Progress      | Done / Total        | Done / Revised      |
+---------------+---------------------+---------------------+
| Chunks        | 102.23k/273.12k     | 102.23k/252.95k     |
| %             | 37.4%               | 40.4%               |
+---------------+---------------------+---------------------+
```

## Pruning

### Terminology

`k-equiv` is an internal term and must not appear in the user-facing TUI. Both CPU and GPU pruning counts are triple-equivalent work; the TUI normalizes on `triples`.

### Recommendation

- Same three rows in both engines: `Tail prune`, `Singleton`, `Total triples`.
- Same three data columns in both engines:
  - `Current (considered)` — pruned triples / triples considered in the current window
  - `Cumulative (considered)` — pruned triples / total triples considered so far
  - `Cumulative (total)` — pruned triples / original total triples
- Cell format: `{num:>W}/{den} {pct:>5}` — numerator right-aligned to widest numerator in that
  column so the `/` stacks vertically; percentage right-aligned to 5 chars.
- Both count fields in a cell use the same suffix (chosen by the larger value).
- Optional GPU-only mix rows move to Runtime if retained.

### CPU

```text
Pruning
+---------------+----------------------+-------------------------+-----------------------+
| Rule          | Current (considered) | Cumulative (considered) | Cumulative (total)    |
+---------------+----------------------+-------------------------+-----------------------+
| Tail prune    |  8.00M/34.00M 22.9%  |  66.00B/489.00B 13.6%   |  66.00B/546.00B 12.1% |
| Singleton     |  9.00M/34.00M 26.4%  |  34.00B/489.00B  7.0%   |  34.00B/546.00B  6.3% |
| Total triples | 17.00M/34.00M 49.3%  | 100.00B/489.00B 20.6%   | 100.00B/546.00B 18.4% |
+---------------+----------------------+-------------------------+-----------------------+
```

### GPU

```text
Pruning
+---------------+----------------------+-------------------------+-----------------------+
| Rule          | Current (considered) | Cumulative (considered) | Cumulative (total)    |
+---------------+----------------------+-------------------------+-----------------------+
| Tail prune    | 0.31M/2.35M 13.2%    | 30.66B/244.79B 12.5%    | 30.66B/546.23B  5.6%  |
| Singleton     | 0.04M/2.35M  1.8%    |  9.67B/244.79B  3.9%    |  9.67B/546.23B  1.8%  |
| Total triples | 0.35M/2.35M 15.0%    | 40.33B/244.79B 16.5%    | 40.33B/546.23B  7.4%  |
+---------------+----------------------+-------------------------+-----------------------+
```

## Floor

### Recommendation

- Same table in both engines.
- Use `Heap`, `Top`, `Bottom`, `Last Promote`, `Last Top Promote`.
- `Top` and `Bottom` always `%.4f`.
- Promote cells always: `+D.DDDD DD:HH:MM` (delta bits then elapsed time since promote).
- No `@`, no `init`.

### CPU and GPU

```text
Floor
+--------+---------+---------+------------------+------------------+
| Heap   | Top     | Bottom  | Last Promote     | Last Top Promote |
+--------+---------+---------+------------------+------------------+
| Global | 10.8363 | 10.8229 | +0.0001 00:00:17 | +0.0014 00:00:17 |
| +++    | 10.8228 | 10.8126 | +0.0012 00:00:05 | +0.0052 00:00:00 |
+--------+---------+---------+------------------+------------------+
```

## Timing

### Recommendation

- Same rows in both engines: `Original`, `To Date`, `Projected`.
- Same columns in both engines: `Track`, `Elapsed`, `ETA`, `ETT`, `Rate`, `Delta`, `Delta %`.
- All time fields use `DD:HH:MM`.
- `Rate` uses one decimal place in `k` (triples/sec for both CPU and GPU).
- `Delta` is signed elapsed time in `DD:HH:MM`; `Delta %` is right-aligned in its cell.
- `Original` row leaves `Delta` and `Delta %` blank.

### CPU

```text
Timing
+-----------+----------+----------+----------+--------+-----------+---------+
| Track     | Elapsed  | ETA      | ETT      | Rate   | Delta     | Delta % |
+-----------+----------+----------+----------+--------+-----------+---------+
| Original  | 00:05:20 | 00:02:08 | 00:08:05 | 838.5k |           |         |
| To Date   | 00:05:20 | 00:01:08 | 00:07:04 | 506.9k | -00:01:00 |  -12.5% |
| Projected | 00:05:20 | 00:01:01 | 00:06:21 | 506.9k | -00:01:43 |  -21.2% |
+-----------+----------+----------+----------+--------+-----------+---------+
```

### GPU

```text
Timing
+-----------+----------+----------+----------+--------+-----------+---------+
| Track     | Elapsed  | ETA      | ETT      | Rate   | Delta     | Delta % |
+-----------+----------+----------+----------+--------+-----------+---------+
| Original  | 00:03:18 | 00:06:09 | 00:10:03 | 630.6k |           |         |
| To Date   | 00:03:18 | 00:05:12 | 00:09:06 | 632.5k | -00:00:56 |   -8.6% |
| Projected | 00:03:18 | 00:04:14 | 00:08:08 | 632.5k | -00:01:54 |  -17.6% |
+-----------+----------+----------+----------+--------+-----------+---------+
```

## Runtime

### Recommendation

- Same two-column `Metric | Value` table in both engines.
- Same section name: `Runtime`.
- Row content is engine-native (do not force the same row set).
- All total time values use `DD:HH:MM`.
- Align the style, not the content schema.

**CPU row notes:**

- `Speed (aggregate)`: wall-clock triples/sec including all overhead. Units: `triples/sec`.
- `Speed (per worker)`: per-worker throughput. Units: `triples/sec/worker`.
- `Dispatch / Wait / Merge`: cumulative scheduler-thread overhead. Dispatch = time building
  the job queue; Wait = time blocked on FIFO `result.get()`; Merge = time recording each
  completed result (heap updates, pruning bookkeeping).
- `Queue fill / Starvation`: `99.7% of 48` = average queue occupancy as % of configured max
  capacity (workers × chunk_size = 48 slots); `stv 0` = no starvation events (queue never
  empty when a result was needed).

**GPU row notes:**

- The four timing rows use fixed sub-column format: `cur {ms:>6} ms | tot DD:HH:MM | avg {ms:>6} ms`
  so that `cur`, `tot`, and `avg` align vertically across all four rows.
- `% loop` column: each phase's avg time divided by `CPU loop` avg. Phases overlap (build runs
  concurrently with the previous GPU execute), so they need not sum to 100%. `Chunk time` and
  `Rate` rows leave this column blank. A `Phase` sub-header row labels the value sub-columns.
- `Rate (triples/sec)`: warmup period excluded from `all`; same triples/sec unit as Timing table.

### CPU

```text
Runtime
+--------------------------+-----------------------------------------------+
| Metric                   | Value                                         |
+--------------------------+-----------------------------------------------+
| Speed (aggregate)        | cur 506.9k | all 766.9k  triples/sec          |
| Speed (per worker)       | cur 21.1k | all 31.9k  triples/sec/worker     |
| Worker fill / overhead   | cur 99.7% / 0.3% | all 98.9% / 1.1%           |
| Saved / Checked          | 99.88B / 387.78B (20.4% saved)                |
| Dispatch / Wait / Merge  | 00:01:15 / 00:02:16 / 00:00:01                |
| Queue fill / Starvation  | 99.7% of 48 | stv 0                           |
+--------------------------+-----------------------------------------------+
```

### GPU

```text
Runtime
+--------------------------+-----------------------------------------------+
| Metric                   | Value                                         |
+--------------------------+-----------------------------------------------+
| Chunk time               | cur 3161.9 ms | avg 3171.7 ms                 |
| Rate (triples/sec)       | warmup 622.2k | all 630.6k | cur 632.5k       |
+----------------+----------------+------------+----------------+----------+
| Phase          | Cur            | Tot        | Avg            | % Loop   |
+----------------+----------------+------------+----------------+----------+
| CPU loop       | 3161.9 ms      | 03:17:51   | 3164.1 ms      |   100.0% |
| GPU execute    | 3158.7 ms      | 03:17:43   | 3159.8 ms      |    99.9% |
| CPU build      |  155.5 ms      | 00:06:56   |  244.4 ms      |     4.9% |
| CPU overhead   |    3.2 ms      | 00:00:07   |    4.4 ms      |     0.1% |
+----------------+----------------+------------+----------------+----------+
```

## Field-by-Field Width Rules

Column widths are content widths (excluding the one-space border padding on each side). Every row in a table must be padded to exactly its column's content width. The separator dash count for each column is `content_width + 2`.

### Header

- Content-fit: inner width = max length of all metadata lines after wrapping.
- Title centered; all metadata rows left-aligned and padded to the same inner width.

### Progress

| Column        | Content width | Separator dashes |
|---------------|---------------|-----------------|
| Progress      | 13            | 15              |
| Done / Total  | 19            | 21              |
| Done / Revised| 19            | 21              |

### Pruning

| Column                  | Content width | Separator dashes | Basis                              |
|-------------------------|---------------|------------------|------------------------------------|
| Rule                    | 13            | 15               | "Total triples" = 13 chars         |
| Current (considered)    | 20            | 22               | header = 20 chars (longest string) |
| Cumulative (considered) | 23            | 25               | header = 23 chars (longest string) |
| Cumulative (total)      | 21            | 23               | max data = 21 chars                |

### Floor

| Column           | Content width | Separator dashes | Basis                           |
|------------------|---------------|------------------|---------------------------------|
| Heap             | 6             | 8                | "Global" = 6 chars              |
| Top              | 7             | 9                | "10.8363" = 7 chars (%.4f)      |
| Bottom           | 7             | 9                | same                            |
| Last Promote     | 16            | 18               | "+0.0001 00:00:17" = 16 chars   |
| Last Top Promote | 16            | 18               | header = 16 chars               |

### Timing

| Column  | Content width | Separator dashes | Basis                              | Alignment    |
|---------|---------------|------------------|------------------------------------|--------------|
| Track   | 9             | 11               | "Projected" = 9 chars              | left         |
| Elapsed | 8             | 10               | "DD:HH:MM" = 8 chars               | left         |
| ETA     | 8             | 10               | same                               | left         |
| ETT     | 8             | 10               | same                               | left         |
| Rate    | 6             | 8                | "838.5k" = 6 chars                 | left         |
| Delta   | 9             | 11               | "-DD:HH:MM" = 9 chars              | left         |
| Delta % | 7             | 9                | "-100.0%" = 7 chars                | right        |

### Runtime

Upper section (Metric / Value):

| Column | Content width | Separator dashes | Basis                                    |
|--------|---------------|------------------|------------------------------------------|
| Metric | 24            | 26               | "Dispatch / Wait / Merge" = 23 chars     |
| Value  | 45            | 47               | max GPU value ≤ 44 chars; 1 char padding |

GPU Phase mini-table (shares outer 76-char width):

| Column | Content width | Separator dashes | Basis                        |
|--------|---------------|------------------|------------------------------|
| Phase  | 14            | 16               | "CPU overhead" = 12 chars    |
| Cur    | 14            | 16               | "3161.9 ms" = 9 chars        |
| Tot    | 10            | 12               | "DD:HH:MM" = 8 chars         |
| Avg    | 14            | 16               | same as Cur                  |
| % Loop | 8             | 10               | "100.0%" = 6 chars; 2 margin |

## Main Conclusions

1. CPU and GPU do not need identical values, but they must have the same section order and labels.
2. The current renderer problems are mostly formatting-policy problems, not data-model problems.
3. Border correctness must be treated as a renderer invariant, not something fixed ad hoc per section.
4. The current code should be refactored to use one shared table-formatting policy for both engines.
5. All time values everywhere use `DD:HH:MM`; no mixed formats (`h`, `m`, `HH:MM:SS`) in any section.
