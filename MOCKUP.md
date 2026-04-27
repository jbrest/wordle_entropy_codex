# Execution Modes Normalization Mockup

## 0) Goal

Normalize reporting/checkpointing across CPU/GPU and 2-guess/3-guess modes so we can:

- compare runs apples-to-apples,
- preserve final cumulative statistics,
- resume without losing cumulative context,
- keep UI structure consistent while allowing mode-specific metrics.

---

## 1) Current Functionality (Readable Summary)

## 1.1 CPU 2-guess

- Entry: `wordle_entropy.py` -> `run_two_guess`
- Geometry: pair search (`i<j`) in entropy-sorted order.
- Pruning: upper-bound prune (`h1+h2 <= floor`).
- Scheduling approach:
  - Single-process mode: nested Python loops over sorted `i,j`.
  - Multi-process mode: outer `i` in main process, middle `j` split into chunks per `i` and distributed to pool workers (`imap_unordered`), then merged in main heap.
- Diagnostics:
  - progress,
  - basic ETA/rate,
  - top-k maintenance.
- Checkpoint: no.

## 1.2 CPU 3-guess (strict)

- Entry: `wordle_entropy.py` -> `run_three_guess`
- Geometry: triple search (`i<j<k`) in entropy-sorted order.
- Pruning (strict exact top-50):
  - pre-H12 suffix prune,
  - post-H12 singleton prune,
  - inner-k bound prune.
- Diagnostics:
  - rich dashboard,
  - P2/P3 pruning breakdown,
  - ETA/ETT,
  - floor-lift tracking,
  - scheduler diagnostics (dispatch/wait/merge + pending fill).
- Checkpoint: yes (`.wordle3_checkpoint.json`).
- Scheduling approach:
  - Python `multiprocessing.Pool` (`fork` if available, else `spawn`).
  - Main process runs outer `i` and middle `j` scheduler, applies strict P2 pruning, and dispatches non-pruned branches asynchronously.
  - Dispatch unit is one `(i,j)` branch carrying `row12_scaled` + `h12`; worker executes inner `k` scan and returns local best/counters.
  - Bounded in-flight queue (`max_pending = worker_count * chunk_size`) with continuous fill/drain.
  - Shared floor synchronization (`shared_floor`) enables worker-side bound checks with near-current global floor.

## 1.3 GPU 2-guess

- Entry: `wordle_entropy_gpu_codex.py` -> `two_guess_search_cuda_codex`
- Geometry: pair ID decode by row or antidiagonal.
- Pruning: kernel thread/block prune against floor.
- Scheduling approach:
  - Host launches fixed-size task chunks to CUDA kernel.
  - Kernel computes bounds/entropy and emits only candidates beating floor.
  - Host merges emitted candidates into top heap and advances chunk cursor/checkpoint.
- Diagnostics:
  - dashboard panelized output,
  - considered/pruned current+cumulative,
  - timing and rate.
- Checkpoint: yes.

## 1.4 GPU 3-guess (geometric)

- Entry: `wordle_entropy_gpu_codex.py` -> `three_guess_search_cuda_codex(dispatch_mode=geometric)`
- Geometry: geometric chunking over triple task IDs.
- Pruning: kernel prune against floor.
- Scheduling approach:
  - Host enumerates geometric triple task ranges by chunk.
  - Each chunk is launched to CUDA kernel; kernel applies prune and emits survivors.
  - Host performs heap merge/floor update between chunk launches.
- Diagnostics:
  - panelized progress/pruning/timing.
- Checkpoint: yes.

## 1.5 GPU 3-guess (hybrid)

- Entry: `wordle_entropy_gpu_codex.py` -> `three_guess_search_cuda_codex(dispatch_mode=hybrid)`
- Geometry: CPU pre-dispatch scheduler over sorted `(i,j,k)` + GPU indexed kernel launch.
- Pruning:
  - pre-dispatch prune (tail + singleton),
  - kernel prune.
- Scheduling approach:
  - CPU pre-dispatch scheduler builds indexed `(i,j,k)` payload for next chunk using floor-driven bounds.
  - Scheduler can drop singleton branches and tail suffixes before GPU launch.
  - GPU runs indexed kernel on reduced payload; host merges emitted candidates and updates floor.
  - Pipeline behavior depends on floor source:
    - `t`: serialized build after result merge,
    - `t-1`: overlap-friendly build against prior floor.
- Diagnostics:
  - panelized progress,
  - prune mix,
  - timing (original/to-date/extrapolated),
  - runtime decomposition (CPU loop/GPU execute/CPU build/CPU overhead),
  - last elevated chunk + last global-max chunk.
- Checkpoint: yes, with scheduler cursor and cumulative runtime/prune counters.

---

## 2) Normalized Semantic Model (Cross-Mode)

Use these semantic groups everywhere (missing values allowed where not applicable):

## 2.1 Progress

- `progress.current`
- `progress.total`
- `progress.percent`

## 2.2 Entropy State

- `entropy.best_bits` (current #1)
- `entropy.gate_bits` (current `#(top_k+1)` gate)
- `state.last_elevated_chunk`
- `state.last_global_max_chunk`

## 2.3 Work / Pruning

- `work.considered.current`
- `work.considered.cumulative`
- `work.pruned.current`
- `work.pruned.cumulative`
- `work.pruned_pct.current`
- `work.pruned_pct.cumulative`

Optional extensions:

- `prune_mix.tail.current/cumulative`
- `prune_mix.singleton.current/cumulative`
- `prune_mix.singleton_pct.current/cumulative`

## 2.4 Timing

- `timing.elapsed`
- `timing.eta.original`
- `timing.ett.original`
- `timing.eta.to_date`
- `timing.ett.to_date`
- `timing.delta_ett.to_date` (abs + %)
- `timing.eta.extrapolated`
- `timing.ett.extrapolated`
- `timing.delta_ett.extrapolated` (abs + %)

## 2.5 Performance

- `rate.current_eval_per_sec`
- `rate.avg_eval_per_sec`
- `chunk_time.current_ms`
- `chunk_time.avg_ms`

Optional runtime decomposition:

- `runtime.cpu_loop.{current,total,avg}`
- `runtime.gpu_execute.{current,total,avg}`
- `runtime.cpu_build.{current,total,avg}`
- `runtime.cpu_overhead.{current,total,avg}`
- `scheduler.dispatch.{current,total,avg}`
- `scheduler.wait.{current,total,avg}`
- `scheduler.merge.{current,total,avg}`

---

## 3) Final Summary Requirements (All Modes)

Always print at completion:

- `Search completed in ...`
- `Task space total ...`
- `Considered cumulative ...`
- `Pruned cumulative ... (% of considered)`
- `Best entropy (#1)`
- `Gate entropy (#(top_k+1))`
- `Average rate`

If checkpointed mode:

- `Checkpoint completed=true`

If available (hybrid/CPU3):

- prune mix final,
- runtime decomposition totals,
- last elevated/global-max chunk IDs.

---

## 4) Checkpoint Data Dictionary (Normalized)

## 4.1 Core resume fields

- `schema/version`:
  - checkpoint format version.
- `kind`:
  - mode identity (`two_guess`, `three_guess`).
- `next cursor`:
  - `next_task_start` / `next_chunk_idx` / `next_pos_i`.
- `top_k`:
  - rank cutoff target.
- `top state`:
  - `top_heap` or `best_triples`.
- `floor/gate`:
  - `current_floor_q` or `progress.floor`.
- `elapsed cumulative`:
  - `elapsed_s` or `elapsed_total_s`.
- `completed`:
  - boolean completion marker.

## 4.2 Cumulative stats fields (recommended required where available)

- `cumulative.considered`
- `cumulative.pruned`
- `cumulative.prune.tail`
- `cumulative.prune.singleton`
- `runtime.dispatch_ms_total`
- `runtime.cpu_loop_ms_total`
- `runtime.gpu_exec_ms_total`
- `runtime.cpu_build_ms_total`
- `runtime.cpu_overhead_ms_total`
- `state.global_best_q`
- `state.last_elevated_chunk_idx`
- `state.last_global_max_chunk_idx`

---

## 5) Proposed Screens

## 5.1 CPU 2-guess

```text
CPU 2-word entropy search

Progress & State
- Progress: chunk 412/8,642 (4.768%)
- Max entropy: #1 8.2144 bits | #51 gate 8.1021 bits
- Last update chunk: elevated 411 | global max 397
- Elevated this chunk: 12 candidates
- Chunk time: current 182.1 ms, average 176.9 ms
- Rate: current 1,230,000 eval/s, average 1,201,000 eval/s

Pruning Results
- Considered: current 2,000,000 | cumulative 824,000,000
- Pruned: current 92,145 | cumulative 30,004,552
- % pruned of considered: current 4.607% | cumulative 3.641%

Timing (dd:hh:mm)
- Original: elapsed 0:00:12 | ETA 0:03:14 | ETT 0:03:26
- To Date: elapsed 0:00:12 | ETA 0:03:02 | ETT 0:03:14 | ΔETT -0:00:12 (-5.8%)
- Extrapolated: elapsed 0:00:12 | ETA 0:02:57 | ETT 0:03:09 | ΔETT -0:00:17 (-8.3%)
```

## 5.2 CPU 3-guess (strict)

```text
CPU 3-word entropy search (strict)

Progress & State
- Progress: outer i 1,320/12,970 (10.177%)
- Max entropy: #1 10.8112 bits | #51 gate 10.7328 bits
- Last update chunk: elevated 1,319 | global max 1,114
- Classified j: 422,114,991 / 1,023,114,991 (41.3%)
- Actual k evals: 98,103,881,222 / 546,234,348,835 (18.0%)
- Rate: current 660,442 eval/s, average 621,110 eval/s

Pruning Results
- P2 singleton prune: current-i 12,882 | cumulative 30,112,552
- P2 hard-tail prune: current-i 5,201 | cumulative 11,442,711
- P3 (k-loop) prune %: current-j 92.4% | cumulative 81.2%
- False-skip tracking: current-i 0.0% | cumulative 0.0%

Scheduler Diagnostics
- Dispatch: last 11.3 ms | cumulative 0:12:44 (2.34% runtime)
- Worker wait: last 0.8 ms | cumulative 0:01:49 (0.34% runtime)
- Merge: last 1.9 ms | cumulative 0:05:12 (0.96% runtime)
- Pending fill avg: 87.4% of cap 48 | starvation events 2,118
```

## 5.3 GPU 2-guess

```text
GPU 2-word entropy search

Progress & State
- Progress: chunk 891/8,642 (10.311%)
- Max entropy: #1 8.2317 bits | #51 gate 8.2022 bits
- Last update chunk: elevated 889 | global max 870
- Elevated this chunk: 4 candidates
- Chunk time: current 74.1 ms, average 83.2 ms
- Rate: current 26,000,000 eval/s, average 24,800,000 eval/s

Pruning Results
- Considered: current 2,000,000 | cumulative 1,782,000,000
- Pruned: current 88,221 | cumulative 73,551,118
- % pruned of considered: current 4.411% | cumulative 4.127%
```

## 5.4 GPU 3-guess geometric

```text
GPU 3-word entropy search
Chunking: Geometric

Progress & State
- Progress: chunk 401/1,033 (38.819%)
- Max entropy: #1 10.7902 bits | #51 gate 10.7811 bits
- Last update chunk: elevated 401 | global max 398
- Elevated this chunk: 2 candidates
- Chunk time: current 2939.1 ms, average 2948.5 ms
- Rate: current 680,411 eval/s, average 677,225 eval/s

Pruning Results
- Considered: current 2,000,000 | cumulative 802,000,000
- Pruned: current 367 | cumulative 55,011
- % pruned of considered: current 0.018% | cumulative 0.007%
```

## 5.5 GPU 3-guess hybrid

```text
GPU 3-word entropy search (hybrid entangled dispatch)
Chunking: Pruned | Pruning floor: t-1

Progress & State
- Progress: chunk 58,108/264,507 (24.429%)
- Pruned chunks: 8,611 (3.153%) from original 273,118
- Max entropy: #1 10.8346 bits | #51 gate 10.8210 bits
- Last update chunk: elevated 58,108 | global max 57,442
- Elevated this chunk: 0 candidates
- Chunk time: current 3094.5 ms, average 3184.0 ms
- Rate: current 667,351 triples/sec, average 721,215 triples/sec

Pruning Results
- Considered: current 2,468,587 | cumulative 133,432,127,342
- Pruned: current 468,587 | cumulative 17,216,127,342
- % pruned of considered: current 18.982% | cumulative 12.903%
- Prune mix tail: current 392,768 | cumulative 11,123,424,293
- Prune mix singleton: current 75,819 | cumulative 3,016,031,914
- Prune mix % singleton: current 16.180% | cumulative 17.519%

Runtime Notes
- CPU Loop: current 3094.5 ms | total 3:43 h | average 3166.8 ms
- GPU Execute: current 3090.9 ms | total 3:43 h | average 3163.4 ms
- CPU Build: current 155.0 ms | total 2:20 h | average 154.0 ms
- CPU Overhead: current 3.6 ms | total 14.5 s | average 3.4 ms
```

---

## 6) Implementation Queue (from this mockup)

- Standardize final completion summary across all modes.
- Ensure all checkpointed modes persist cumulative considered/pruned and last-update chunk IDs.
- Keep mode-specific extras but map them to normalized semantic names.
- Keep UI panel ordering consistent:
  - `Progress & State`
  - `Pruning Results`
  - `Timing`
  - `Runtime Notes` / `Scheduler Diagnostics` (if available)
