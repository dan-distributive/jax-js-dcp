# jax-js on DCP: speedup log

Raw material for a short blog page on Dan's people page ("we're speeding up jax-js").
One row per change, measured on the same hardware. Patches live in patches.js, built by make.js.

## Setup

- Hardware: AWS g4dn.2xlarge, NVIDIA T4 (~8.1 TFLOPS fp32), ca-central-1, one DCP worker, one sandbox.
- Library: jax-js 0.1.28 (DCP package jax-js@0.1.28), WebGPU backend via Dawn in the DCP evaluator.
- Benchmark of record: Qwen3-0.6B LoRA-style fine-tune, 247 synthetic notes x 2 epochs
  (`fl-host.js --fast --profile --shards 1 --epochs 2 --train-only --job-per-round`), harness bench/run-aws.sh
  (clean GPU, fresh worker). Loss must stay 2.5378.
- Micro-benchmarks: bench/bench-host.js (Qwen3-0.6B layer shapes, seq 320), `--verify` checks results vs CPU.
- Reference: PyTorch CUDA on the same T4: fine-tune ~36 s (vs DCP 176 s stock).

## Where the time went (stock)

- Not the GPU utilization setting: worker `utilization.gpu` 0.75 -> 1.0 gave 176.0 -> 176.4 s (it only
  throttles between slices).
- Not dispatch overhead: GPU busy ~70% of compute time; gaps between kernels 3-4 ms per layer.
- Kernels, chiefly matmul: jax-js generates matmul as a generic reduction reading straight from global
  memory: 530-930 GFLOPS (7-11% of T4 peak) vs PyTorch ~4,600.

## Changes

| # | Date | Change | matmul up/down | 2048^3 | layer fwd+bwd GPU busy | Fine-tune compute | Loss |
|---|---|---|---|---|---|---|---|
| 0 | 2026-12-03 | stock jax-js 0.1.28 | 530 GFLOPS | 929 | 38 ms | 176 s (frozen pass 66.2 s + steps 109.5 s) | 2.53779 |
| 1 | 2026-12-04 | tiled matmul: 64x64 tile in shared memory, 4x4 outputs/thread | 1,118 | 1,636 | 29 ms | 152 s (-14%): frozen pass 66.2 -> 54.9 s, steps 109.5 -> 97.3 s | 2.53780 |
| 2 | 2026-12-04 | tile shape from a raw kernel sweep: 64x128 (128x128 on big grids), interleaved outputs, padded shared memory | raw 2,650-2,840 (v1 raw ~2,100) | raw 3,420 | 30 ms | 158 s (no gain: the slow matmuls never reached the fast path) | 2.53780 |
| 3 | 2026-12-04 | fusion coverage: elementwise maths fused into a matmul input (SiLU/RMSNorm backward) computed while loading the tile; epilogues (+ residual); reshaped/transposed inputs; loads along the stride-1 axis | | | 12.9 ms (gaps 11.9 ms) | **131.5 s (-25%)**: frozen pass 42.7 s, steps 88.7 s | 2.53780 |
| 4 | 2026-12-04 | batched submission: one open command encoder, submitted every 32 kernels or at the end of the task; flushed before any other queue operation or buffer destruction | | | 13.4 ms busy, gaps 11.9 -> 0.3 ms | **116.8 s (-34%)**: frozen pass 41.3 s, steps 75.4 s | 2.53780 |
| 5 | 2026-12-04 | one compute pass for consecutive kernels + cached bind groups (as TF.js/ORT-web do) | | | | 116.9 s (no gain: not where the time was) | 2.53780 |
| 6 | 2026-12-04 | eager dispatch at jit-call time on WebGPU (first call of a program stays lazy so pipelines compile async): jax-js copied every argument's pending-kernel set into each output, 168 x ~500 per Adam step = 29 ms of JS per step | | | | **98.1 s (-44%)**: frozen pass 40.7 s, steps 57.4 s | 2.53780 |
| 7 | 2026-12-04 | eager-dispatch fixes: stay lazy while an argument waits on uncompiled kernels (5 steps x 3.7 s of synchronous compiles), and start async compiles on lazy calls so later calls go eager again | | | | **90.5 s (-49%)**: frozen pass 41.2 s, steps 49.3 s | 2.53780 |
| 8 | 2026-12-04 | pad the B tile in shared memory (row 129 not 128): matmuls whose B is transposed (most of the backward pass) stored 8-16 values to the same bank; now as fast as untransposed (0.79 -> 0.52 ms) | | | 13.4 -> 12.45 ms busy | 88.2 s (-50%): frozen pass 40.8 s, steps 47.4 s | 2.53780 |
| 9 | 2026-12-04 | fused-input addressing: the maths fused into a matmul input rebuilt every address from the flat output index (integer div/mod per load); passing tile coordinates as ranged indices lets jax-js simplify fold it to plain row*stride+k (2-input fused matmul 0.98 -> 0.66 ms, same as unfused) | | | 12.45 -> 11.34 ms busy | 86.5 s (-51%): frozen pass 40.0 s, steps 46.4 s | 2.53780 |
| 10 | 2026-12-04 | matmul sizes in a uniform, not baked into the shader: one compiled pipeline (~100 ms each on a T4) serves every padded prompt length, so first-use compiles drop 16.9 -> 7.8 s. Needed thin-dim tiles alongside (LoRA rank 16 got a 128-wide tile; with N a constant the compiler had been deleting the 7/8 dead columns itself, with N in a uniform it could not: +10 ms/step until the tile fit) | | | | **78.8 s (-55%)**: frozen pass 38.6 s, steps 40.1 s | 2.53780 |
| 11 | 2026-12-04 | vec4 matmul: B staged and multiplied as vec4 when its columns are contiguous and 4-aligned (raw sweep +4-7% on model shapes) | raw 2,980-3,004 | | | **75.9 s (-57%)**: frozen pass 36.4 s (120 ms/prompt, was 129), steps 39.4 s | 2.53780 |
| 12 | 2026-12-04 | jit buffer plan (the idea behind CUDA graphs): an eager jitted call gives its intermediates fixed buffers, planned once per program and shared by lifetime, and keeps each step's compiled kernel; every bind group now repeats call to call (227 new ones per 4-layer call -> 0) and JS per call drops 17-19 -> 6-8 ms | | | | **71.4 s (-59%)**: frozen pass 36.4 s, steps 34.9 s (~59 ms/step, was ~72) | 2.53780 |
| 13 | 2026-12-04 | matmul A operand loaded from global memory as vec4 (along k, or m when transposed) and staged as vec4. A raw sweep first ruled out occupancy (40 workgroups on 40 SMs ran as fast as 120; split-K and smaller tiles were slower) and vec4 staging alone (no gain): the wide global load is what helps | raw +12-15% (down 288x3072x1024: 2,733 -> 3,132) | | layer fwd 3.87 -> 3.54 ms busy (fwd+bwd unchanged: backward matmuls mostly read fused inputs) | **69.4 s (-61%)**: frozen pass 34.5 s (109 ms/prompt, was 119), steps 34.9 s | 2.53780 |
| 14 | 2026-12-04 | vec4 loads for a B stored k-contiguous (x @ W^T, the backward pass's input gradients), scattered into the same tile | | | fwd+bwd 10.62 -> 10.42 ms busy | 68.6 s (-61%, ~1%: near run-to-run noise): frozen pass 34.2 s, steps 34.4 s; step median unchanged at 60 ms (steps are now ~29 ms of JS + readback wait, not matmul-bound) | 2.53780 |
| 15 | 2026-12-04 | jit replay: an eager call dispatches each kernel directly in program order (no per-kernel bookkeeping objects), through a lean path that caches pipeline, grid, uniform and bind group per program step; program outputs prefer the pooled buffers they used on recent calls (bind-group misses in the gradient call 141k -> 106k); compiled programs looked up by jaxpr identity before hashing. Synchronous JS per run 14.1 -> 12.5 s, but the steps barely moved: while JS encodes a step the GPU is already running it, and a step is ~4 trained layers x ~10.4 ms of GPU | | | | 67.5 s (-62%, ~1.6%): frozen pass 34.5 s, steps 33.0 s (58 ms/step) | 2.53780 |
| 16 | 2026-12-04 | no weight copies in the training step (what PyTorch does with cuBLAS transpose flags): `valueAndGrad` wraps non-differentiated arguments (the frozen weights) in `stop_gradient`, which jax-js's graph split materialized, a full copy of every frozen weight per step; the compiled program now drops it. The transposed weight views used by both the forward and backward matmuls were also materialized (a node with several consumers is computed once); a pure view of a program input is now read in place by each consumer. Step GPU 52.8 -> 45.6 ms, 1,018 -> 888 kernels | | | | **65.7 s (-63%)**: frozen pass 35.3 s, steps 30.1 s (48 ms/step, was 57) | 2.53780 |
| 17 | 2026-12-04 | split-K for skinny matmuls (what cuBLAS does): the LoRA down-projections (288 x 16 outputs, K = 1,024-3,072) and LoRA gradients (16 x 1,024) gave the 64x128 tile only 5-8 workgroups for 40 SMs, each walking all of K at ~100 GFLOPS. Outputs with a side <= 32 and fewer than 40 tiles now use 16x16 tiles with four k-slices of 64 threads, partial sums added in a fixed order in shared memory: one pass, deterministic. Off: `__jaxMmSplitK = false`. A first version also caught 256-row padding buckets of ordinary matmuls (32 tiles) and slowed the frozen pass 2.5 s | | | step GPU 45.6 -> 39.4 ms; the 288x16 down-projections 10.6 -> 5.1 ms per step | **61.2 s (-65%)**: frozen pass 34.5 s, steps 26.5 s | 2.53779 (summation order changed: 2.5377889 vs 2.5378014, 5e-6 relative after 494 steps) |
| 18 | 2026-12-04 | cooperative row reductions (what PyTorch and CUB do): jax-js reduces each output with one thread unless it is a large Add with few outputs, so softmax max and sum, RMSNorm sums of squares and per-head q/k norms had a warp reading 32 different rows. Float Add/Max/Min reductions of 64+ elements along a contiguous axis, with up to 65,536 outputs, now give each row 32-128 lanes reading it coalesced, combined in shared memory in a fixed tree order. Off: `__jaxRowReduce = false` | | | frozen pass GPU 90.4 -> 87.3 ms/prompt (softmax/norm reductions 5.8 -> 2.6 ms), step GPU 39.4 -> 37.3 ms | 60.7 s (-66%, ~1%): frozen pass 34.0 s, steps 26.5 s | 2.53779 |
| 19 | 2026-12-04 | (fine-tune code, not jax-js) the frozen-pass cache stored a still-pending jax-js array, recomputed by every later use: without --profile's sync the fine-tune took 109.9 s. fl-work.js now realizes it once on the cache miss. All rows above were measured with --profile (two syncs per example) | | | | **56.7 s without --profile** (profiled: 60.0 s with a sync per example) | 2.53779 |
| 20 | 2026-12-04 | fast hashing: jax-js hashes every expression, kernel and jaxpr (cache keys for simplify, shaders, jit) with BigInt multiply and modulo per character, ~24% of tracing a new shape on a CPU profile. Two murmur3-style 32-bit lanes folded to a 53-bit integer (stock modulus ~51 bits, so collision odds unchanged). First-use cost per run 7.35 -> 6.0 s, step encoding 12.3 -> 11.4 s, frozen-pass encoding 3.9 -> 2.9 s | | | | **58.2 s profiled (-67%)**: frozen pass 32.6 s, steps 25.5 s; **55.1 s without --profile** (was 56.7) | 2.53779 |
| 21 | 2026-12-04 | first-use JS, found by profiling the real WebGPU path locally (Dawn on Metal in plain Node, the fine-tune's graph at small dims): AluExp.simplify memoized by hash only within one call, so every kernel of the 24 identical frozen layers re-simplified the same index expressions; one shared cache now (capped, off: `__jaxSimplifyCache = false`). And insertFreeSteps was quadratic (findLastIndex + splice per buffer); now one pass (off: `__jaxFastFree = false`). Locally a new length's frozen pass -18%, step -10%. On the T4 first-use 6.0 -> 5.5 s, encoding 14.3 -> 13.3 s | | | | **57.1 s profiled (-68%)**: frozen pass 32.1 s, steps 25.0 s; **54.5 s without --profile** | 2.53779 |

Loss differs from stock in the 6th digit (float32 summation order), as expected.

Correctness (change 1): 8 matmul shapes (odd sizes, batched, transposed A or B) match a float64 CPU
reference to relative error <= 2.2e-6; tiny matmuls (M*N < 4096) keep jax-js's own kernel.

After change 3, a layer forward+backward on the T4 is 12.9 ms of GPU work (from 38; PyTorch: 6.9 ms in total)
plus 11.9 ms of idle gaps between kernels: the gaps are now as large as the work, so submit batching was next
(change 4: gaps 0.3 ms).

Now: dispatch costs ~39 us per kernel (the literature's range, 24-36 us), encoding overlaps GPU work, and both the
frozen pass and the steps are GPU-bound plus one readback each (~13 ms sandbox timer hop). Next levers are GPU
kernels again: attention, elementwise/reduction kernels, vec4 matmul loads.

Lessons so far:
- Profile the real run, not just kernels: after change 4, 38 ms of every step was JavaScript bookkeeping in jax-js's
  laziness (Set copies of pending kernels), invisible locally because there the lists were short.
- Kernel speed alone did not move the real run (change 2); what mattered was how many of the model's matmuls
  reach the fast path (change 3). jax-js fuses elementwise maths into matmuls, mostly in the backward pass, so a
  matcher for plain matmuls missed the slowest kernels (one at 9.6 ms per layer).
- Measure kernels with a raw WebGPU sweep, alternating variants in one sandbox, each measurement ~0.5 s: the
  sandbox's ~18 ms timer hop quantizes short timings, and single runs vary +-20%.
- Same kernel, transposed operand, 40% slower: a shared-memory bank conflict. Pad every tile row by one, not just
  the one you thought about.
- Count compiles, not just kernels: with 10 padded prompt lengths, every new length recompiled ~150 shaders at
  ~100 ms each (18% of the run). Keep shapes out of shader text.
- Trace the real workload, not a stand-in: the per-layer benchmark computes full weight gradients, the fine-tune
  only LoRA ones; tracing one real step (fl-host.js --trace-step) found 6 ms/step of weight copies the benchmark hid.
- Once dispatch is batched and eager, cutting JS stops paying when the GPU is the longer of the two: the gradient
  step's JS (~26 ms) runs while the GPU executes the same step (~42 ms), so three JS reductions moved steps ~1 s.
  Check which side is longer before optimizing it.
- A shader over the device's workgroup-storage limit (16 KB unless requested; 48 KB on the T4 when asked for, as
  jax-js does) does not fail validation in the DCP evaluator: it kills the evaluator natively and the slice hangs.
  Check the shared-memory size against `device.limits` before sending any variant.
- Correctness checks per change: matmul shapes vs float64 CPU, and full-layer gradients (weights and input) vs
  stock jax-js: identical to float32 precision.

## Tried and dropped

- Microtask setImmediate (sandbox timer hop is ~18 ms): helps short calls, made the real fine-tune 9%
  slower; left alone by decision (long GPU jobs are the target).
- Capping jax-js's buffer pool: slower.
- Overlapping loss readback (`--overlap`): no gain, and overlap 10 ran the T4 out of memory.
- Sharing elementwise/reduction shaders across prompt lengths (thread count and grid width in a uniform): new shaders
  per new length 66 -> 29, but the fine-tune did not move (76.0 vs 75.9 s): the ~0.6 s per new length is mostly JS
  (tracing and building the program in the sandbox), not compiles. Kept in patches.js.lift-bounds-dropped.
  Retested 2026-12-04 after rows 20-21 (Dawn on Metal locally, warm shader cache): no change either; new lengths
  still create ~90 shaders, but with the driver's on-disk cache their cost is Tint parsing, a small share.
- Matmul prefetch (next k tile loaded into registers during compute): no gain on the T4 (the driver already hides
  the latency); plain vec4 stays best at ~3.0 TFLOPS raw, about 65% of cuBLAS.
  Retested in the model on the a4/bT tiles (2026-12-04): big matmuls 2-4% faster, split-K tiles slower, fine-tune
  61.6 vs 61.2 s. Kept in tiled-matmul.inc.js.prefetch-dropped.
- Bigger matmul tiles with more shared memory (the T4 allows 48 KB, which jax-js already requests): BK 32 and
  128x128 tiles were 3-30% slower on every 288-row shape; only the 1024x288x3072 weight gradient gained (+2.5% at
  BK 16 over the BK 8 already used, noise). The tiled matmul is at its tiling optimum (~3.0-3.4 TFLOPS raw); the
  rest of the gap to cuBLAS is code generation (WGSL through Tint: no control of registers or shared-memory loads).
- Allocation-free dispatch fast path and a bigger bind-group cache: no change. A jitted 4-layer call is ~17 ms of JS
  for 433 dispatches (~39 us each): WebGPU calls ~5 us, a new bind group 11 us (about half miss, because pooled
  buffers come back in a different order every call), the rest jax-js bookkeeping. Kept in
  patches.js.fast-submit-dropped. The real fix was upstream of the cache: fixed buffers per program (change 12).

## Blog update to-do (Dan, 2026-12-04)

- Chart: label the current point (90.5 s) with its date, 2026-12-04 morning; move the pulsing "we are here" to the latest result.
- Add rows 8+ to the helped list (padded B tile, fused-input addressing, shapes in a uniform + thin tiles, vec4 if it lands).
- Add a section "Why PyTorch is faster on the same GPU" (hand-tuned cuBLAS vs generated WGSL through two compilers; no
  tensor cores / async copies in WebGPU yet, subgroup-matrix coming; bounds checks + validation = ~25-40 us per dispatch
  vs ~5 us CUDA, the price of sandboxing; hand-fused attention/norm/optimizer kernels; compile ahead vs at runtime;
  sandbox event-loop tick). Frame it kindly to the WebGPU and jax-js teams.

## 2026-12-06: correctness fix, wrong matmuls on Apple GPUs (0.1.30-0.1.32)

- Symptom: fine-tuned 0.6B scored 27% dev locally on an M2 vs 96% on the T4 fleet; plain `np.matmul` at model
  shapes had ~75% of entries wrong (mmcheck.js). `__jaxTiledMatmul = false` or `__jaxMmA4 = false` fixed it.
- Cause: the a4 (A k-major) and bT (B stored k-contiguous) paths staged tiles with per-component stores into a
  workgroup `array<vec4<f32>>` from four different threads (`As[i][e] = x[t]`). Metal compiles a component store
  as a read-modify-write of the whole vec4, so the threads race. NVIDIA/Vulkan happen to store per component.
- Fix (`tiled-matmul.inc.js`): those tiles are staged as scalar `array<f32>` with the same layout and read back as
  `vec4(s[i], s[i+1], s[i+2], s[i+3])`. All model shapes and the B^T path now match the CPU to ~6e-6 on Metal;
  0.6B dev 288/300 locally (= fleet). T4 speed not yet re-measured (fleet down). Built as publish-0.1.33.
- Lesson: check every new WGSL path on Metal against a CPU reference, not only GPU-vs-GPU.

## 2026-12-06: fused attention (jbemmel's PR, ported), published as 0.1.34

- `attention.inc.js` + the fused-attention patch: a tiled WebGPU attention routine as a `dot_product_attention`
  primitive, used only for head size 128 and L, S >= 128, never under `grad`. Off: `globalThis.__jaxFusedAttention = false`.
- Correctness: max error vs a float64 CPU reference 1.4e-7 (M1, M2), 7.7e-8 to 1.1e-7 on a T4.
- Per Qwen3 layer, fused vs composition: T4 0.6B 1.00x (256 tokens), 1.12x (448), 1.29x (512); T4 8B layer 1.08x
  (70 -> 65 ms). M2 0.6B 1.07-1.14x, M1 0.6B 1.09-1.42x, 8B layer 1.04x (M2) / 1.12x (M1).
- 0.6B eval on the M2: 167.7 -> 131.5 s (22%), same 288/300, peak 846 -> 827 MB.
- Head size 64 was slower than the existing path on the M2, hence the gate.

## 2026-12-07: correctness fix, large constants read as 0 (0.1.30-0.1.34), published as 0.1.35

- Symptom: after any kernel with the constant 0, a constant FLT_MAX, -FLT_MAX or 2^75 in the same place came back
  as 0 (eager and jit, wasm and WebGPU). Found by novamac's per-equation parity check.
- Cause: the `fast-hash` patch hashed every integer-valued float as an integer, keeping only its low 64 bits, so
  all multiples of 2^64 hashed like 0; the simplify, wasm program and WebGPU shader caches trust the hash.
  Upstream #263 had it right (`Number.isSafeInteger`); our patch kept `Number.isInteger`.
- Fix: `Number.isSafeInteger`. Also in 0.1.35: `wgsl-float-literal` (integer-valued floats >= 1e21 printed
  without ".0" made invalid WGSL) and `core-exports`. novamac kernels: 12 of 13 bit-identical before and after.

## 2026-12-07: jit compile fast path, published as 0.1.36

- Fusing a jaxpr rewrote the whole accumulated expression tree once per equation (`reshapeViews` in
  broadcastedJit, `reindexGids`), quadratic in fusion length with a fresh tree each time. Both are skipped when
  they cannot change anything (operand already has the output shape; identity gid map). Checked no-op on 168k
  novamac calls; outputs bit-identical to 0.1.35 (wasm and WebGPU test workload, novamac 128 px run).
- novamac 128 px on a T4: sampler loop 120.0 -> 79.8 s, first compile of the main kernel 29.7 -> 12.7 s, peak
  RSS 4.5 -> 4.0 GB. Also exports `idiv` in `jax.core`.

## 2026-12-07: shared jit constants and cheaper compile/dispatch, published as 0.1.37

- `jit-const-share`: constants built inside a traced function (`np.zeros(shape)`, iota) were realized into a
  full buffer per jit and held by its cache; novamac 128 px kept 2118 of them (6.3 GB, 40 distinct values).
  Input-free expressions now share one read-only buffer per (backend, dtype, shape, exact expression); off:
  `__jaxConstShare = false`.
- Also in this release: `fft-twiddles` (precomputed tables), `scatter-odometer`, `async-cache-inflight`,
  `wasm-instance-cache` (one wasm instance per program, not per call), `jit-ctx-liveness` (fused expressions
  dropped after their last use).
- novamac 128 px on a T4 (WebGPU): GPU live 8.9 -> 1.27 GB (1.1 GB of it the jit plan), loop 82 -> 81 s, same
  final state. 32 px on wasm: 1723 -> 958 s, peak RSS 3.62 -> 3.23 GB, final state byte-identical to 0.1.36.
  Test workload hashes identical to 0.1.36 on wasm and WebGPU.

## 2026-12-07: same Wasm rounding on every CPU, published as 0.1.38

- Patch `wasm-exact-madd`: Wasm reductions of products used `f32x4.relaxed_madd`, which an engine may fuse or
  not depending on the CPU, so two workers could round the same slice differently. Now plain mul then add,
  exact IEEE everywhere. Opt back in with `globalThis.__jaxRelaxedMadd = true`.
- Cost: novamac 16 px on Wasm (laptop), 75.4 -> 76.1 s end to end (noise). Results change in the last bits
  only (final positions vs Python 2.36e-6 -> 2.44e-6 of chain spread).
- WebGPU unchanged (Wasm code generation only).

## 2026-12-08: jit no longer overflows the stack on long kernel queues, published as 0.1.39

- `jit` patch: `pending.splice(0, 0, ...prevPending)` spread the queued kernels as call arguments and threw
  "Maximum call stack size exceeded" once a segment queued enough eager kernels (novamac's x86 FFT port on
  Wasm at 32 px). Now a push loop; kernel order unchanged.
- Checked with the published novamac-dcp 0.1.0 launcher on T4 WebGPU, live data: 32 px object 7
  [98747.3046875, 91698.6640625] = 0.1.38. 128 px object 2: 0.1.38 itself is not repeatable on that GPU
  (chain 2 628473.875 or 628559.3125 run to run), and 0.1.39 gives the same two values.

## 2026-12-08: deterministic float32 scatter-add on WebGPU, published as 0.1.40

- Patch `scatter-det` (scatter-det.inc.js): upstream adds scatter updates with an atomic compare-and-swap loop,
  so the float sum order depends on thread scheduling and the same run gave different results every time
  (novamac 128 px chains, also 32 px). Now: integer counts, a block prefix sum, placement, then each output's
  updates in index order (parallel rank for <= 64 per output, a workgroup bitonic sort above) summed from 0.
  Same order as XLA CPU and the wasm backend: bit-identical to wasm. Old path: `__jaxScatterAtomic = true`.
- Scatter alone, 50 per call on the T4 (0.1.39 in brackets): [2,8,66564]->[2,8,9,9] 155 ms (534),
  [2,8,18496]->[2,128,128] 22 ms (10), [2,8,4356]->[2,8,9,9] 12 ms (18).
- Published novamac-dcp 0.1.1 launcher, T4 WebGPU, live data, 3 runs each: 32 px [98747.3046875,
  91698.6640625] 3/3 identical, 72.6-73.0 s, 2.52-2.55 GB (0.1.39: 71.5 s, 2.50 GB, varies run to run);
  128 px [698377.3125, 628559.375] 3/3 identical, 105.9-108.2 s, 3.39-3.49 GB (0.1.39 same VM: 97-107 s,
  3.39-3.47 GB, varies).

## 2026-12-08: scatter-det fits every WebGPU device, published as 0.1.41

- 0.1.40 bound five scratch buffers: a float scatter-add with 4 index arrays needed 11 storage buffers, past
  Apple's limit of 10, so that pipeline was invalid on Metal and novamac gave wrong results on Macs (the T4
  allows more, which is where 0.1.40 was checked). Scratch is now one storage buffer with regions (atomicLoad /
  atomicStore), 7 buffers in the worst novamac case; a first pass clears the counts; above the device's limit
  (WebGPU guarantees 8) the atomic kernel is used instead (`__jaxScatterMaxBuffers` lowers the budget to test).
- Checks: novamac 16 px on Metal no WebGPU errors and final log density = Python (0.1.40: 32218.5 / 34304.0);
  every novamac scatter shape bit-identical to wasm at the device limit and at a forced limit of 8, the atomic
  fallback within 6.4e-5 (novamac-dcp tools/repro/scatter-limits.js); T4 pkg-live with novamac-dcp 0.1.1: 32
  and 128 px 3/3 identical.
- Cost (idle T4, 128 px): 120 s / 4.31 GB vs 0.1.40 103 s / 3.88 GB, identical results. To win back in 0.1.42.

## 2026-12-09: scatter-det scratch without atomics, published as 0.1.42

- Two scratch bindings (atomic counts, plain u32 for offsets/slots/sums/sorted) instead of 0.1.41's single atomic
  buffer; the clear pass is gone again. 4 index arrays: 8 storage buffers (WebGPU's guaranteed minimum).
- Idle T4, novamac-dcp 0.1.1 launcher, live data: 128 px 3/3 identical [698377.3125, 628559.375], 102-110 s
  (first process on a fresh VM 135 s), 3.9-4.2 GB; same VM 0.1.40 101-102 s 3.6-3.8 GB, 0.1.41 105-106 s
  4.0 GB, all identical results. 32 px 3/3 identical, 65 s, 2.4-2.5 GB. scatter-limits ok at the device limit
  (16) and at 8. The ~0.3 GB above 0.1.40 is not scratch (13 MB at most); open.

## 2026-12-09: jbemmel's WebGPU kernels, published as 0.1.43

- Contributed by jbemmel (Jeroen) in novamac-dcp PRs #1 and #2, ported unchanged as jbemmel.patches.json: overlapping
  convolution windows computed once; tiled gathered convolutions and their gradients (hoisted index arithmetic,
  prefetched tiles, vectorized workgroup storage); long reductions with few outputs split across workgroups;
  unsigned index arithmetic where range analysis proves it safe; FFT butterflies unrolled with float64-rounded
  twiddles cached per device and transform. Added: `globalThis.__jaxConvReuse` beside `JAX_CONV_REUSE`.
- His FFT replaced the twiddle table drafted in be97a4d (more accurate and faster): vs a float64 DFT, n=69
  30.2 -> 1.8 eps (table 3.0), n=136 11.1 -> 1.6 (table 1.9); FFT per op vs XLA in novamac 203.9 -> 12.4 eps
  at 128 px, 21.4 -> 3.0 at 32 px.
- Idle T4, novamac-dcp 0.1.1 launcher, live data, 3 runs each: 128 px identical, 86-88 s, 3.2-3.6 GB (0.1.42:
  102-110 s, 3.9-4.2 GB); 32 px identical, 61-62 s, 2.4-2.7 GB (0.1.42: 65 s). Seeds 1-6 at 32 px 12/12 equal
  Python; 128 px vs Python chain 2 now exact (4372652.0), positions 3.1e-4 -> 9.2e-5 of the spread.
