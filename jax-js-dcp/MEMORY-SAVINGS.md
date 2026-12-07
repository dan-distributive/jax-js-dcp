# jax-js on DCP: memory log

Companion to SPEEDUPS.md: one row per memory change, measured the same way. Goal: run the fine-tune
sandbox on 8 GB machines (laptops, classroom boards) where the GPU shares system RAM, without losing speed.

## Setup

- Hardware: 2x AWS g4dn.xlarge (T4 16 GB, 16 GB RAM), dcp-worker 8.0.1, `--max-sandboxes=1`.
- Benchmark: Qwen3-0.6B LoRA fine-tune, one 400-step train-only slice per change, same 400 examples
  (`fl-host.js --fast --bucket-step 64 --shards 1 --max-examples 400 --train-only`, scratchpad
  `memseries2.sh`). Workers restarted before each pair. Loss must stay 2.82663.
- GPU: in-sandbox counters (`globalThis.__jaxMem`: live, peak, pinned plan, idle pool) plus the frozen-layer
  cache. Host: dcp-evaluator child RSS sampled every 2 s on the VM (`~/mem-pid.log`).
- Library changes are in patches.js (eager-jit condition, jit-plan-malloc/jit-plan-fn arena + rank, pool-best-fit,
  pool-real-size, mem-counters) and PUBLISHED as jax-js@0.1.32 on 2026-12-05, all on by default (off switches:
  `__jaxEagerPrepare`, `__jaxEagerFirst`, `__jaxPlanShare`, `__jaxBestFit` = false). `--flat`, `--stream`,
  `--embed-cpu`, `--warm-longest`, `--cache-mb` are fine-tune work-function choices (the federated fine-tune's fl-work.js).
- 0.1.32 checks (local Dawn/Metal): seeded two-slices repro identical to 0.1.31 to 4 decimals, also with every new
  switch off; real width, 4 frozen layers, 400 steps: process RSS 8.8 -> 1.85 GB, 379 -> 307 ms/step, losses identical.

## Changes (cumulative, measured 2026-12-05 05:58-06:14 UTC)

| # | Change | Flag | GPU at end | Host at end (peak) | Total | ms/step |
|---|---|---|---|---|---|---|
| 0 | jax-js-dcp 0.1.31 | `__jaxEagerPrepare: false` | 7.95 GB (pool 4.04, plan 1.23) | 3.28 (3.38) | 11.2 | 164 |
| 1 | eager jit for fresh (unprepared) inputs | default on | 7.93 | 2.44 (3.29) | 10.4 | 154 |
| 2 | LoRA params as one flat vector | fl-work `--flat` | 8.02 | 2.19 (3.63) | 10.2 | 153 |
| 3 | best-fit pool 2.5x, longest bucket warmed first | `__jaxBestFit: 2.5`, `--warm-longest` | 6.88 (pool 2.60) | 2.22 (3.55) | 9.1 | 156 |
| 4 | eager first calls + shared pinned arena | `__jaxEagerFirst`, `__jaxPlanShare` | 3.73 (pool 0.40, plan 0.59) | 2.27 (3.99) | 6.0 | 165 |
| 5 | streaming load + embedding on the host (fp16) | fl-work `--stream --embed-cpu` | 3.15 | 1.32 (2.53) | 4.5 | 163 |
| 6 | frozen-layer cache capped at 300 MB | `--cache-mb 300` | 3.05 | 1.26 (2.53) | 4.3 | 166 |
| - | fp16 weights (projected, needs `Float16Array`) | | ~2.2 | ~1.3 | ~3.5 | |

- Host peak is during the weight load; "at end" is the training steady state. Before #1, host RSS grows
  ~1 GB/min while training (5.8 GB at the end of a full federated round); a 400-step slice understates it.
- ms/step on a 400-step slice includes first-call compiles (#4 moves them up front, ~4 s per slice). Full
  3-round federated run (run 6, all options): round 2 at 133/112/109 ms/step vs 149/125/119 before #1.
- Accuracy unchanged: run 6 dev 87.0 -> 96.3 -> 97.3%, same as runs 4 and 5.
- Rejected: jit plan off (GPU -1 GB but 1,370 slow dispatches/step, 5-14% slower, host leak back);
  size-class pool (bucket lengths 12-25% apart, no reuse).

## Full-run check of the cache budget (2026-12-05)

- 3-round federated run, all options, with vs without `--cache-mb 300`: accuracy identical (97.3%), GPU peak
  3.6-3.9 -> 3.06-3.16 GB, compute 975 -> 1,111 s (+14%). Host RSS reaches ~1.6-2.1 GB by the end (slow growth
  from evaluator-held encoders), so a full run with the budget is ~5 GB total.
