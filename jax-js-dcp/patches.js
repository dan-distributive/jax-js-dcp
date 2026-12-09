/**
 * @file    patches.js
 *          DCP performance patches for the jax-js 0.1.28 bundle, as { name, find, replace } exact-match
 *          replacements or { name, prelude } code run before the bundle, applied by make.js. prof = true adds timing counters (globalThis.__jaxProf).
 * @author  Dan Desjardins (with Claude)
 * @date    2026-12-03
 */
'use strict';
module.exports = function patches(prof)
{
  const P = [];
  /* fast-immediate (opt-in: set globalThis.__jaxFastImmediate = true before loading; it made short GPU calls
     up to 30x faster to read back but our fine-tune benchmark 9% slower): in the DCP sandbox, setImmediate and setTimeout(0) take ~18 ms (the evaluator's reactor sleeps
     at least 4 ms per timer and the sandbox's timer virtualisation adds hops). Dawn polls for GPU completion
     through setImmediate, so every readback and pipeline compile waits in 18 ms steps. Run those polls as
     microtasks instead, yielding to the real event loop after 200 ms of waiting so the sandbox still services
     its sockets (each real yield costs ~18 ms, so a short budget eats the gain on long GPU waits) */
  P.push({ name: 'fast-immediate', prelude: `var __realSetImmediate = globalThis.setImmediate;
if (typeof __realSetImmediate === "function" && globalThis.__jaxFastImmediate === true) {
  let spinStart = 0, lastCall = 0;
  globalThis.setImmediate = function jaxDcp$setImmediate(cb, ...args) {
    const now = performance.now();
    if (now - lastCall > 2) spinStart = now;
    lastCall = now;
    if (now - spinStart >= 200) {
      spinStart = lastCall = 0;
      return __realSetImmediate(cb, ...args);
    }
    queueMicrotask(() => cb(...args));
    return void 0;
  };
}
` });
  /* tiled-matmul: see tiled-matmul.inc.js, spliced in front of pipelineSource */
  P.push({ name: 'tiled-matmul', find: `function pipelineSource(device, kernel) {
  const nullaryKernel = nullaryKernelSource(device, kernel);
  if (nullaryKernel) return nullaryKernel;`,
  replace: require('fs').readFileSync(require('path').join(__dirname, 'tiled-matmul.inc.js'), 'utf8') +
    require('fs').readFileSync(require('path').join(__dirname, 'row-reduce.inc.js'), 'utf8') + `function pipelineSource(device, kernel) {
  const nullaryKernel = nullaryKernelSource(device, kernel);
  if (nullaryKernel) return nullaryKernel;
  const dcpMm = globalThis.__jaxTiledMatmul !== false && dcpMatmulSpec(kernel);
  if (globalThis.__jaxMmLog && kernel.reduction && kernel.reduction.size >= 256)
    globalThis.__jaxMmLog.push({ why: dcpMm ? 0 : dcpMmWhy, size: kernel.size, red: kernel.reduction.size, exp: kernel.exp.toString(), epi: kernel.reduction.epilogue.toString() });
  if (dcpMm) return dcpTiledMatmulSource(device, kernel, dcpMm);
  const dcpRr = globalThis.__jaxRowReduce !== false && dcpRowReduceSpec(kernel);
  if (dcpRr) return dcpRowReduceSource(device, kernel, dcpRr);` });
  /* batch-submit: jax-js submits one command buffer per kernel; with fast matmuls the T4 then sits idle about as
     long as it computes (layer fwd+bwd: 12.9 ms busy, 11.9 ms gaps). Keep one open encoder per device, append each
     kernel's passes to it, and submit every 32 kernels or when the current task ends (microtask). Every other
     queue operation (writeBuffer, another submit, e.g. a readback copy) and buffer destruction flush it first, so
     ordering is unchanged. Off: globalThis.__jaxBatchSubmit = false */
  P.push({ name: 'batch-submit', find: `function pipelineSubmit(device, exe, inputs, outputs) {
  const { data: pipelines, source } = exe;
  const commandEncoder = device.createCommandEncoder();`, replace: `function dcpBatch(device) {
  let st = device.__dcpBatch;
  if (st) return st;
  st = device.__dcpBatch = { enc: null, n: 0, scheduled: false };
  const q = device.queue, submit = q.submit.bind(q), writeBuffer = q.writeBuffer.bind(q);
  st.flush = () => {
    if (!st.enc) return;
    const e = st.enc;
    st.enc = null;
    st.n = 0;
    submit([e.finish()]);
  };
  q.submit = (cbs) => { st.flush(); return submit(cbs); };
  q.writeBuffer = (...a) => { st.flush(); return writeBuffer(...a); };
  return st;
}
function dcpFlush(device) {
  if (device.__dcpBatch) device.__dcpBatch.flush();
}
function pipelineSubmit(device, exe, inputs, outputs) {
  const { data: pipelines, source } = exe;
  const dcpSt = globalThis.__jaxBatchSubmit === false ? null : dcpBatch(device);
  const commandEncoder = dcpSt ? (dcpSt.enc ??= device.createCommandEncoder()) : device.createCommandEncoder();` });
  P.push({ name: 'batch-submit-end', find: `    if (slot) recordTrace(device, slot, source, filteredPasses.length, shader.code);
  }
  device.queue.submit([commandEncoder.finish()]);
}`, replace: `    if (slot) recordTrace(device, slot, source, filteredPasses.length, shader.code);
  }
  if (!dcpSt) {
    device.queue.submit([commandEncoder.finish()]);
    return;
  }
  if (++dcpSt.n >= 32) dcpSt.flush();
  else if (!dcpSt.scheduled) {
    dcpSt.scheduled = true;
    queueMicrotask(() => { dcpSt.scheduled = false; dcpSt.flush(); });
  }
}` });
  P.push({ name: 'batch-submit-release', find: `      #releaseBuffer(buffer, size2) {
        if (size2 > MAX_REUSABLE_BUFFER_BYTES) {
          buffer.destroy();
          return;
        }
        const bucket = this.#bufferPool.get(size2);
        if (!bucket) {
          this.#bufferPool.set(size2, [buffer]);
          return;
        }
        if (bucket.length >= MAX_REUSABLE_BUFFERS_PER_SIZE) {
          buffer.destroy();`, replace: `      #releaseBuffer(buffer, size2) {
        if (size2 > MAX_REUSABLE_BUFFER_BYTES) {
          dcpFlush(this.device);
          buffer.destroy();
          return;
        }
        const bucket = this.#bufferPool.get(size2);
        if (!bucket) {
          this.#bufferPool.set(size2, [buffer]);
          return;
        }
        if (bucket.length >= MAX_REUSABLE_BUFFERS_PER_SIZE) {
          dcpFlush(this.device);
          buffer.destroy();` });
  /* shared-pass + bindgroup-cache (with batch-submit): jax-js opens a compute pass and creates a bind group for
     every dispatch (~75 us of CPU per kernel in the DCP sandbox, ~500 kernels per fine-tune step, during which
     the GPU idles). Consecutive kernels now share one compute pass (WebGPU makes each dispatch's writes visible
     to the next), and bind groups are cached per pipeline and buffer set (pooled buffers recur every step).
     Passes stay separate when profiler timestamps are on */
  P.push({ name: 'shared-pass', find: `    if (shader.clearOutputs) for (const output of outputs) commandEncoder.clearBuffer(output);`,
    replace: `    if (shader.clearOutputs && dcpSt && dcpSt.pass) { dcpSt.pass.end(); dcpSt.pass = null; }
    if (shader.clearOutputs) for (const output of outputs) commandEncoder.clearBuffer(output);` });
  P.push({ name: 'bindgroup-cache', find: `    const bindGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),`, replace: `    const bindGroup = dcpBindGroup(device, pipeline, inputs, outputs) || device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),` });
  P.push({ name: 'shared-pass-dispatch', find: `      const passEncoder = commandEncoder.beginComputePass({ timestampWrites });
      passEncoder.setPipeline(pipeline);
      passEncoder.setBindGroup(0, bindGroup);
      if (uniformBindGroup) passEncoder.setBindGroup(1, uniformBindGroup, [i * uniformAlignment]);
      passEncoder.dispatchWorkgroups(grid[0], grid[1]);
      passEncoder.end();`, replace: `      const shared = dcpSt && !timestampWrites;
      if (!shared && dcpSt && dcpSt.pass) { dcpSt.pass.end(); dcpSt.pass = null; }
      const passEncoder = shared ? (dcpSt.pass ??= commandEncoder.beginComputePass()) : commandEncoder.beginComputePass({ timestampWrites });
      passEncoder.setPipeline(pipeline);
      passEncoder.setBindGroup(0, bindGroup);
      if (uniformBindGroup) passEncoder.setBindGroup(1, uniformBindGroup, [i * uniformAlignment]);
      passEncoder.dispatchWorkgroups(grid[0], grid[1]);
      if (!shared) passEncoder.end();` });
  P.push({ name: 'shared-pass-flush', find: `  st.flush = () => {
    if (!st.enc) return;
    const e = st.enc;`, replace: `  st.flush = () => {
    if (!st.enc) return;
    if (st.pass) { st.pass.end(); st.pass = null; }
    const e = st.enc;` });
  P.push({ name: 'bindgroup-cache-fn', find: `function dcpFlush(device) {`, replace: `const dcpBufIds = new WeakMap();
let dcpNextBufId = 1;
const dcpBgCache = new WeakMap();
var dcpBgHint = null;
function dcpBindGroup(device, pipeline, inputs, outputs) {
  if (globalThis.__jaxBindGroupCache === false) return null;
  const h = dcpBgHint, ni = inputs.length;
  if (h && h.p === pipeline && h.b.length === ni + outputs.length) {
    let ok = true;
    for (let i = 0; ok && i < ni; i++) ok = h.b[i] === inputs[i];
    for (let i = 0; ok && i < outputs.length; i++) ok = h.b[ni + i] === outputs[i];
    if (ok) return h.bg;
  }
  const all = [...inputs, ...outputs];
  let key = "";
  for (const b of all) {
    let id = dcpBufIds.get(b);
    if (!id) { id = dcpNextBufId++; dcpBufIds.set(b, id); }
    key += id + ",";
  }
  let m = dcpBgCache.get(pipeline);
  if (!m) { m = new Map(); dcpBgCache.set(pipeline, m); }
  let bg = m.get(key);
  if (!bg) {
    if (m.size >= 512) m.clear();
    bg = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: all.map((buffer, i) => ({ binding: i, resource: { buffer } })) });
    m.set(key, bg);
  }
  if (h) { h.p = pipeline; h.b = all; h.bg = bg; }
  return bg;
}
function dcpFlush(device) {` });
  /* uniform-cache: a kernel's uniform bytes never change (the tiled matmul keeps its sizes there), so its uniform
     buffer and bind group are made once instead of on every dispatch */
  P.push({ name: 'uniform-cache', find: `    if (shader.hasUniform) {
      const [uniformBuffer, alignment] = combineUniforms(`, replace: `    const dcpU = shader.hasUniform && filteredPasses.length === 1 ? dcpUniformBg(device, pipeline, filteredPasses[0].uniform) : null;
    if (dcpU) { uniformBindGroup = dcpU[0]; uniformAlignment = dcpU[1]; }
    else if (shader.hasUniform) {
      const [uniformBuffer, alignment] = combineUniforms(` });
  P.push({ name: 'uniform-cache-fn', find: `function dcpFlush(device) {`, replace: `const dcpUniCache = new WeakMap();
function dcpUniformBg(device, pipeline, bytes) {
  if (!bytes || globalThis.__jaxBindGroupCache === false) return null;
  let u = dcpUniCache.get(bytes);
  if (!u) {
    const [buffer, alignment] = combineUniforms(device, [bytes]);
    u = { buffer, alignment, bgs: new Map() };
    dcpUniCache.set(bytes, u);
  }
  let bg = u.bgs.get(pipeline);
  if (!bg) {
    bg = device.createBindGroup({ layout: pipeline.getBindGroupLayout(1), entries: [{ binding: 0, resource: { buffer: u.buffer, size: u.alignment } }] });
    u.bgs.set(pipeline, bg);
  }
  return [bg, u.alignment];
}
/* dcpReplay: the lean dispatch for one step of an eager jit replay. Per step it caches the pipeline, grid and uniform
   bind group, and the bind group with the buffers it was made for; then records straight into the shared pass. Anything
   unusual (several passes, cleared outputs, profiler tracing, batching or caching off) returns false: normal path */
function dcpReplay(device, exe, bufs, ni, c) {
  if (c.ok === void 0) {
    const sh = exe.data.length === 1 ? exe.data[0] : null;
    const passes = sh ? sh.passes.filter(({ grid }) => prod(grid) > 0) : [];
    c.ok = !!sh && !sh.clearOutputs && passes.length === 1 && bufs.length === sh.numInputs + sh.numOutputs &&
      globalThis.__jaxBatchSubmit !== false && globalThis.__jaxBindGroupCache !== false && globalThis.__jaxReplayFast !== false;
    if (c.ok) {
      c.pipeline = sh.pipeline; c.grid = passes[0].grid; c.ubg = null; c.off = [0]; c.bb = null; c.bg = null;
      if (sh.hasUniform) { const u = dcpUniformBg(device, sh.pipeline, passes[0].uniform); if (u) c.ubg = u[0]; else c.ok = false; }
    }
  }
  if (!c.ok || isTracing()) return false;
  let same = c.bb !== null && c.bb.length === bufs.length;
  for (let i = 0; same && i < bufs.length; i++) same = c.bb[i] === bufs[i];
  if (!same) { c.bg = dcpBindGroup(device, c.pipeline, bufs.slice(0, ni), bufs.slice(ni)); c.bb = bufs.slice(); }
  const st = dcpBatch(device);
  const enc = st.enc ??= device.createCommandEncoder();
  const pass = st.pass ??= enc.beginComputePass();
  pass.setPipeline(c.pipeline);
  pass.setBindGroup(0, c.bg);
  if (c.ubg) pass.setBindGroup(1, c.ubg, c.off);
  pass.dispatchWorkgroups(c.grid[0], c.grid[1]);
  if (++st.n >= 32) st.flush();
  else if (!st.scheduled) { st.scheduled = true; queueMicrotask(() => { st.scheduled = false; st.flush(); }); }
  return true;
}
function dcpFlush(device) {` });
  /* eager-jit: every jitted call copies the pending-kernel set of all its arguments into each output (the Adam
     update: 168 arguments x ~500 pending kernels into 168 outputs per step, 29 ms of the sandbox's JS per step).
     On WebGPU, dispatch at call time instead: submit the arguments' pending kernels, then the program's own (they
     queue in the batch-submit encoder), and return outputs with nothing pending. The GPU also starts as soon as
     a step is called rather than at the next readback. A program's first call stays lazy, so its GPU pipelines
     compile asynchronously at readback (sync compiles cost ~20 s in the fine-tune); so does any call whose
     arguments still wait on uncompiled kernels (e.g. Adam right after a new prompt length's first step); a lazy call starts compiling its kernels
     asynchronously so that later calls can be eager again. Off: globalThis.__jaxEagerJit = false */
  P.push({ name: 'eager-jit', find: `        const { outputs, pending } = jitCompile(backend, jaxpr).execute(args.map((x) => x._realizeSource()));
        for (const exe of pending) exe.updateRc(+outputs.length - 1);
        const prevPending = [...new Set(args.flatMap((x) => x.#pending))];
        for (const exe of prevPending) exe.updateRc(+outputs.length);
        pending.splice(0, 0, ...prevPending);`, replace: `        const dcpProg = jitCompile(backend, jaxpr);
        /* realize arguments first: a lazy argument (fresh array, constant) gets its filling kernel here, and that
           kernel must be submitted before an eager replay dispatches the program (else it reads unfilled buffers) */
        for (const x of args) x._realizeSource();
        /* eager-prepare (off: __jaxEagerPrepare = false): a pending argument whose kernel is not compiled yet (a fresh
           embedding lookup) no longer sends the program down the lazy path, where every dispatch makes new buffers and
           bind groups; it is compiled synchronously below. eager-first (off: __jaxEagerFirst = false): a program's
           first call is eager too; the lazy first call kept every temporary alive until submit (a 5 GB spike) */
        const dcpEager = globalThis.__jaxEagerJit !== false && backend.type === "webgpu" &&
          (dcpProg.__dcpSeen === true || globalThis.__jaxEagerFirst !== false) &&
          (globalThis.__jaxEagerPrepare !== false || args.every((x) => x.#pending.every((e) => e.prepared)));
        dcpProg.__dcpSeen = true;
        if (dcpEager) for (const x of args) for (const exe of x.#pending) { exe.prepareSync(); exe.submit(); }
        const { outputs, pending } = dcpProg.execute(args.map((x) => x._realizeSource()));
        if (dcpEager) {
          for (const x of args) for (const exe of x.#pending) { exe.prepareSync(); exe.submit(); }
          for (const exe of pending) { exe.prepareSync(); exe.submit(); }
          pending.length = 0;
        } else {
          if (globalThis.__jaxEagerJit !== false && backend.type === "webgpu")
            for (const exe of [...pending, ...args.flatMap((x) => x.#pending)]) exe.prepare().catch(() => {});
          for (const exe of pending) exe.updateRc(+outputs.length - 1);
          const prevPending = [...new Set(args.flatMap((x) => x.#pending))];
          for (const exe of prevPending) exe.updateRc(+outputs.length);
          // not splice(0, 0, ...prevPending): a long list overflows the call stack (x86 FFT port at 32 px)
          const tail = pending.splice(0);
          for (const exe of prevPending) pending.push(exe);
          for (const exe of tail) pending.push(exe);
        }` });
  /* jit-plan (CUDA-graph-style): an eager jitted call gives its intermediates (allocated and freed inside the
     program) fixed buffers, planned once per program with reuse by liveness, so every kernel's bind group is the
     same each call (pooled buffers came back in a different order, ~half of bind groups missed the cache), and
     reuses each step's prepared kernel (no per-call kernel hashing). Off: globalThis.__jaxJitPlan = false */
  P.push({ name: 'jit-plan-zsb', find: `          if (buffer.buffer !== this.#reusableZsb) this.#releaseBuffer(buffer.buffer, buffer.allocatedSize);`,
    replace: `          if (buffer.buffer !== this.#reusableZsb && !buffer.pinned) this.#releaseBuffer(buffer.buffer, buffer.allocatedSize);` });
  P.push({ name: 'jit-plan-malloc', find: `      async read(slot, start, count) {
        const { buffer, size: size2 } = this.#getBuffer(slot);
        if (buffer === this.#reusableZsb)`, replace: `      dcpReplayDispatch(exe, inputs, outputs, c) {
        const b = c.tmp ??= [];
        let k = 0;
        for (const s of inputs) b[k++] = this.#getBuffer(s).buffer;
        for (const s of outputs) b[k++] = this.#getBuffer(s).buffer;
        b.length = k;
        if (!dcpReplay(this.device, exe, b, inputs.length, c)) this.dispatch(exe, inputs, outputs);
      }
      dcpMallocPrefer(size2, hist) {
        const allocatedSize = Math.ceil(size2 / 4) * 4 || 4;
        if (size2 === 0 || allocatedSize > MAX_REUSABLE_BUFFER_BYTES || globalThis.__jaxPoolPrefer === false) return this.malloc(size2);
        let buffer = null;
        const bucket = this.#bufferPool.get(allocatedSize);
        if (bucket) for (let h = 0; h < hist.length; h++) {
          const i = bucket.lastIndexOf(hist[h]);
          if (i < 0) continue;
          buffer = hist[h];
          bucket.splice(i, 1);
          if (bucket.length === 0) this.#bufferPool.delete(allocatedSize);
          hist.splice(h, 1);
          break;
        }
        buffer ??= this.#acquireBuffer(allocatedSize);
        hist.push(buffer);
        if (hist.length > 4) hist.shift();
        const slot = this.nextSlot++;
        this.buffers.set(slot, { buffer, size: size2, allocatedSize: buffer.size, ref: 1 });
        return slot;
      }
      dcpMallocPinned(size2, plan, b) {
        const allocatedSize = plan.sizes[b];
        const mm = dcpMem();
        let buffer;
        /* plan-share (off: __jaxPlanShare = false): pinned buffers are temporaries of one program, and programs run
           one after another on one queue, so rank r (by size) of every program uses one shared buffer, grown to the
           largest size asked for: the sum over programs becomes a max */
        if (globalThis.__jaxPlanShare !== false && plan.rank) {
          const arena = this.dcpArena ??= [], r = plan.rank[b];
          let e = arena[r];
          if (!e || e.size < allocatedSize) {
            if (e) { dcpFlush(this.device); e.buffer.destroy(); mm.plan -= e.size; }
            e = arena[r] = { buffer: this.#createBuffer(allocatedSize), size: allocatedSize };
            mm.plan += allocatedSize;
          }
          buffer = e.buffer;
        } else buffer = plan.bufs[b] ??= (mm.plan += allocatedSize, this.#createBuffer(allocatedSize));
        const slot = this.nextSlot++;
        this.buffers.set(slot, { buffer, size: size2, allocatedSize, ref: 1, pinned: true });
        return slot;
      }
      async read(slot, start, count) {
        const { buffer, size: size2 } = this.#getBuffer(slot);
        if (buffer === this.#reusableZsb)` });
  P.push({ name: 'jit-plan-exec', find: `  execute(inputs) {
    const scope = /* @__PURE__ */ new Map();
    if (inputs.length !== this.inputs.length) throw new TypeError(\`Expected \${this.inputs.length} inputs, got \${inputs.length}\`);
    for (const [i, id] of this.inputs.entries()) scope.set(id, inputs[i]);
    const pending = [];
    for (const step of this.steps) switch (step.type) {
      case "execute": {
        const inputs2 = step.inputs.map((id) => scope.get(id));
        const outputs = step.outputs.map((id) => scope.get(id));
        if (inputs2.some((s) => s === void 0) || outputs.some((s) => s === void 0)) throw new Error(\`internal: JitProgram scope undefined\`);
        pending.push(new PendingExecute(this.backend, step.source, inputs2, outputs));
        break;
      }
      case "malloc": {
        const slot = this.backend.malloc(step.size);`, replace: `  execute(inputs, dcpEager) {
    const scope = /* @__PURE__ */ new Map();
    if (inputs.length !== this.inputs.length) throw new TypeError(\`Expected \${this.inputs.length} inputs, got \${inputs.length}\`);
    for (const [i, id] of this.inputs.entries()) scope.set(id, inputs[i]);
    const pending = [];
    const plan = dcpEager && globalThis.__jaxJitPlan !== false && this.backend.dcpMallocPinned ? (this.__dcpPlan ??= dcpJitPlan(this)) : null;
    let si = -1;
    for (const step of this.steps) switch (++si, step.type) {
      case "execute": {
        const inputs2 = step.inputs.map((id) => scope.get(id));
        const outputs = step.outputs.map((id) => scope.get(id));
        if (inputs2.some((s) => s === void 0) || outputs.some((s) => s === void 0)) throw new Error(\`internal: JitProgram scope undefined\`);
        if (plan) {
          /* eager replay: arguments' kernels are already submitted and every slot stays alive until its free step,
             so dispatch now, in program order, without PendingExecute bookkeeping */
          const exe = plan.exe[si] ??= step.source instanceof Kernel ? this.backend.prepareKernelSync(step.source) : this.backend.prepareRoutineSync(step.source);
          const c = plan.bg[si] ??= { p: null, b: [], bg: null };
          if (this.backend.dcpReplayDispatch) this.backend.dcpReplayDispatch(exe, inputs2, outputs, c);
          else { dcpBgHint = c; try { this.backend.dispatch(exe, inputs2, outputs); } finally { dcpBgHint = null; } }
          break;
        }
        pending.push(new PendingExecute(this.backend, step.source, inputs2, outputs));
        break;
      }
      case "malloc": {
        const slot = plan && plan.at[si] !== void 0 ? this.backend.dcpMallocPinned(step.size, plan, plan.at[si]) :
          plan && this.backend.dcpMallocPrefer ? this.backend.dcpMallocPrefer(step.size, plan.hist[si] ??= []) : this.backend.malloc(step.size);` });
  P.push({ name: 'jit-plan-fn', find: `var JitProgramBuilder = class {`, replace: `let dcpPlanBytes = 0;
function dcpJitPlan(prog) {
  const outs = new Set(prog.outputs), freed = new Set(), keep = new Set();
  for (const s of prog.steps) if (s.type === "free") freed.add(s.input); else if (s.type === "incref") keep.add(s.input);
  const at = [], sizes = [], bufOf = new Map(), free = new Map();
  let bytes = 0;
  prog.steps.forEach((s, i) => {
    if (s.type === "malloc" && s.size > 0 && freed.has(s.output) && !outs.has(s.output) && !keep.has(s.output)) {
      const a = Math.ceil(s.size / 4) * 4, l = free.get(a);
      let b = l && l.length ? l.pop() : -1;
      if (b < 0) { b = sizes.push(a) - 1; bytes += a; }
      at[i] = b; bufOf.set(s.output, b);
    } else if (s.type === "free" && bufOf.has(s.input)) {
      const b = bufOf.get(s.input);
      bufOf.delete(s.input);
      if (!free.has(sizes[b])) free.set(sizes[b], []);
      free.get(sizes[b]).push(b);
    }
  });
  const rank = [];
  sizes.map((a, b) => [a, b]).sort((x, y) => y[0] - x[0] || x[1] - y[1]).forEach(([, b], r) => { rank[b] = r; });
  if (globalThis.__jaxPlanShare === false) {
    if (dcpPlanBytes + bytes > (globalThis.__jaxJitPlanCap || 2 ** 31)) return { at: [], sizes: [], bufs: [], exe: [], bg: [], hist: [] };
    dcpPlanBytes += bytes;
  }
  return { at, sizes, rank, bufs: [], exe: [], bg: [], hist: [], bytes };
}
var JitProgramBuilder = class {` });
  P.push({ name: 'jit-plan-call', find: `        const { outputs, pending } = dcpProg.execute(args.map((x) => x._realizeSource()));`,
    replace: `        const { outputs, pending } = dcpProg.execute(args.map((x) => x._realizeSource()), dcpEager);` });
  /* pool-best-fit (off: __jaxBestFit = false; a number sets the slack, default 2.5): with no free buffer of the exact
     size, reuse the smallest free one up to 2.5x larger, so programs compiled for different padded lengths share one
     set of idle buffers instead of each keeping its own (no kernel reads a buffer's length). Slots record the
     buffer's real size so it goes back to the pool under that size */
  P.push({ name: 'pool-best-fit', find: `      #acquireBuffer(size2) {
        if (size2 > MAX_REUSABLE_BUFFER_BYTES) return this.#createBuffer(size2);
        const bucket = this.#bufferPool.get(size2);`, replace: `      #acquireBuffer(size2) {
        if (size2 > MAX_REUSABLE_BUFFER_BYTES) return this.#createBuffer(size2);
        let bucket = this.#bufferPool.get(size2);
        if (!bucket && globalThis.__jaxBestFit !== false) {
          const slack = typeof globalThis.__jaxBestFit === "number" ? globalThis.__jaxBestFit : 2.5;
          let best = 0;
          for (const k of this.#bufferPool.keys()) if (k > size2 && k <= slack * size2 && (!best || k < best)) best = k;
          if (best) { size2 = best; bucket = this.#bufferPool.get(best); }
        }` });
  P.push({ name: 'pool-real-size', find: `          size: size2,
          allocatedSize,
          ref: 1
        });
        return slot;
      }
      incRef(slot) {`, replace: `          size: size2,
          allocatedSize: buffer === this.#reusableZsb ? allocatedSize : buffer.size,
          ref: 1
        });
        return slot;
      }
      incRef(slot) {` });
  /* mem-counters: globalThis.__jaxMem = { live, peak, plan } bytes of GPU buffers this backend holds (live includes
     pinned plan buffers and idle pooled buffers), for budgeting on small-memory devices */
  P.push({ name: 'mem-counters', find: `        return this.device.createBuffer({
          size: size2,
          usage: read ? GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST : GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
          mappedAtCreation: mapped
        });`, replace: `        const gb = this.device.createBuffer({
          size: size2,
          usage: read ? GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST : GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
          mappedAtCreation: mapped
        });
        const mm = dcpMem();
        mm.live += size2;
        if (mm.live > mm.peak) mm.peak = mm.live;
        const destroy0 = gb.destroy.bind(gb);
        gb.destroy = () => { if (!gb.dcpGone) { gb.dcpGone = true; mm.live -= size2; } destroy0(); };
        return gb;` });
  P.push({ name: 'mem-counters-fn', prelude: `function dcpMem() { return globalThis.__jaxMem ??= { live: 0, peak: 0, plan: 0 }; }
` });
  /* jit-lookup: jitCompile hashed the whole jaxpr on every call to find its cached program (~2.4 ms per call of
     the fine-tune's gradient program); the same jaxpr object recurs, so look it up by identity first */
  /* fast-hash: jax-js hashes every expression, kernel and jaxpr with BigInt arithmetic per character, ~25% of
     tracing a new shape. Off: rebuild without this patch */
  P.push({ name: 'fast-hash', find: `    FpHash = class FpHash2 {
      value = 8773157n;
      #update(x) {
        const base = 873192869n;
        const modulus = 3189051996290219n;
        this.value = (this.value * base + x) % modulus;
      }
      update(x) {
        if (typeof x === "string") {
          this.#update(BigInt(x.length));
          for (let i = 0; i < x.length; i++) this.#update(BigInt(199 + x.charCodeAt(i)));
        } else if (typeof x === "number") if (Number.isInteger(x)) this.#update(68265653n ^ BigInt(x));
        else {
          _stagingbuf.setFloat64(0, x, true);
          this.#update(_stagingbuf.getBigUint64(0, true));
        }
        else if (typeof x === "boolean") this.#update(x ? 69069841n : 63640693n);
        else if (typeof x === "bigint") this.#update(x ^ 71657401n);
        else if (x === null) this.#update(37832657n);
        else if (x === void 0) this.#update(18145117n);
        else x.hash(this);
        return this;
      }
      static hash(...values) {
        const h = new FpHash2();
        for (const x of values) h.update(x);
        return h.value;
      }
    };
`, replace: `    /* dcp fast-hash: two murmur3-style 32-bit lanes folded to a 53-bit integer (stock: BigInt multiply and
       modulo per character, ~51 bits) */
    FpHash = class FpHash2 {
      a = 8773157;
      b = 0x9e3779b9;
      #w(x) {
        let k = Math.imul(x, 0xcc9e2d51);
        k = (k << 15) | (k >>> 17);
        k = Math.imul(k, 0x1b873593);
        let a = this.a ^ k;
        a = (a << 13) | (a >>> 19);
        this.a = (Math.imul(a, 5) + 0xe6546b64) | 0;
        let b = (this.b + Math.imul(x ^ 0x7f4a7c15, 0x85ebca6b)) | 0;
        b ^= b >>> 15;
        this.b = Math.imul(b, 0xc2b2ae35) ^ this.a;
      }
      #int(x) {
        this.#w(x >>> 0);
        this.#w(Math.floor(x / 4294967296) | 0);
      }
      update(x) {
        if (typeof x === "string") {
          this.#w(0x51ed27 ^ x.length);
          for (let i = 0; i < x.length; i++) this.#w(x.charCodeAt(i));
        } else if (typeof x === "number") if (Number.isSafeInteger(x) && !Object.is(x, -0)) { this.#w(0x2f9be6cc); this.#int(x); }
        else {
          _stagingbuf.setFloat64(0, x, true);
          this.#w(0x3c6ef372);
          this.#w(_stagingbuf.getUint32(0, true));
          this.#w(_stagingbuf.getUint32(4, true));
        }
        else if (typeof x === "boolean") this.#w(x ? 69069841 : 63640693);
        else if (typeof x === "bigint") { this.#w(0x71657401); this.#int(Number(BigInt.asIntN(53, x))); this.#int(Number(x >> 53n)); }
        else if (x === null) this.#w(37832657);
        else if (x === void 0) this.#w(18145117);
        else x.hash(this);
        return this;
      }
      static #fmix(h) {
        h ^= h >>> 16; h = Math.imul(h, 0x85ebca6b); h ^= h >>> 13; h = Math.imul(h, 0xc2b2ae35); h ^= h >>> 16;
        return h >>> 0;
      }
      get value() {
        return (FpHash2.#fmix(this.a) & 0x1fffff) * 4294967296 + FpHash2.#fmix(this.b ^ this.a);
      }
      static hash(...values) {
        const h = new FpHash2();
        for (const x of values) h.update(x);
        return h.value;
      }
    };
` });
  /* simplify-cache: AluExp.simplify() memoizes by hash only within one call (a fresh Map per call), so every kernel
     of the 24 identical frozen layers re-simplified the same index expressions. Share one cache (capped) across
     calls: equal hashes already mean equal expressions inside a call. Off: globalThis.__jaxSimplifyCache = false */
  P.push({ name: 'simplify-cache', find: `      simplify(cache = /* @__PURE__ */ new Map()) {
        if (this.#simplified !== void 0) return this.#simplified;`, replace: `      simplify(cache = globalThis.__jaxSimplifyCache === false ? new Map() : dcpSimplifyCache()) {
        if (this.#simplified !== void 0) return this.#simplified;` });
  P.push({ name: 'simplify-cache-fn', find: `    FpHash = class FpHash2 {`, replace: `    var dcpSimplifyMap = null;
    var dcpSimplifyCache = () => {
      if (!dcpSimplifyMap || dcpSimplifyMap.size > 400000) dcpSimplifyMap = new Map();
      return dcpSimplifyMap;
    };
    FpHash = class FpHash2 {` });
  /* free-steps: insertFreeSteps scanned every step for every buffer (findLastIndex + splice: quadratic in program
     size). One pass finds each buffer's last use; frees land in the same places and order */
  P.push({ name: 'free-steps', find: `  insertFreeSteps(outputIds) {
    const ids = this.steps.filter((s) => s.type === "malloc").map((s) => s.output);`, replace: `  insertFreeSteps(outputIds) {
    if (globalThis.__jaxFastFree !== false) {
      const last = new Map(), order = [];
      this.steps.forEach((s, i) => {
        if (s.type === "malloc") { order.push(s.output); last.set(s.output, i); }
        else if (s.type === "execute") { for (const id of s.inputs) if (last.has(id)) last.set(id, i); for (const id of s.outputs) if (last.has(id)) last.set(id, i); }
      });
      const after = new Map();
      for (const id of order) {
        if (outputIds.includes(id)) continue;
        const at = last.get(id);
        if (!after.has(at)) after.set(at, []);
        after.get(at).unshift({ type: "free", input: id });
      }
      const out = [];
      this.steps.forEach((s, i) => { out.push(s); const f = after.get(i); if (f) out.push(...f); });
      this.steps.length = 0;
      for (const x of out) this.steps.push(x);
      return;
    }
    const ids = this.steps.filter((s) => s.type === "malloc").map((s) => s.output);` });
  P.push({ name: 'jit-lookup', find: `function jitCompile(backend, jaxpr) {
  const cacheKey = backend.type + "," + FpHash.hash(jaxpr);
  const cached = jitCompileCache.get(cacheKey);
  if (cached) return cached;`, replace: `const dcpJitByJaxpr = new WeakMap();
function jitCompile(backend, jaxpr) {
  const dcpW = dcpJitByJaxpr.get(jaxpr);
  if (dcpW && dcpW.backend === backend) return dcpW.prog;
  const dcpJ = jaxpr;
  const cacheKey = backend.type + "," + FpHash.hash(jaxpr);
  const cached = jitCompileCache.get(cacheKey);
  if (cached) { dcpJitByJaxpr.set(dcpJ, { backend, prog: cached }); return cached; }` });
  /* jit-drop-stop-gradient: valueAndGrad wraps every argument it does not differentiate in stop_gradient, an identity
     once differentiation is done. jax-js's graph split treated it as real work, so every frozen weight was copied on
     every step, then copied again transposed for the backward matmuls (~6 ms of a 53 ms fine-tune step on a T4).
     A jitted program is already differentiated, so its compiled form drops stop_gradient and reads the input in place
     (PyTorch hands cuBLAS a transpose flag rather than copying). Off: globalThis.__jaxDropStopGradient = false */
  P.push({ name: 'jit-drop-stop-gradient', find: `  jaxpr = jaxpr.flatten().simplify();
  const nargs = jaxpr.inBinders.length;`, replace: `  jaxpr = dcpDropStopGradient(jaxpr.flatten().simplify());
  const nargs = jaxpr.inBinders.length;` });
  P.push({ name: 'jit-drop-stop-gradient-fn', find: `function jitCompile(backend, jaxpr) {`, replace: `function dcpDropStopGradient(j) {
  if (globalThis.__jaxDropStopGradient === false || !j.eqns.some((e) => e.primitive === "stop_gradient")) return j;
  const ctx = new Map(), eqns = [];
  for (const e of j.eqns) {
    const inputs = e.inputs.map((x) => (x instanceof Var ? ctx.get(x) ?? x : x));
    if (e.primitive === "stop_gradient") { ctx.set(e.outBinders[0], inputs[0]); continue; }
    eqns.push(new JaxprEqn(e.primitive, inputs, e.params, e.outBinders));
  }
  return new Jaxpr(j.inBinders, eqns, j.outs.map((x) => (x instanceof Var ? ctx.get(x) ?? x : x)));
}
function jitCompile(backend, jaxpr) {` });
  /* split-free-views: a node read by several kernels is materialized so it is computed once; a pure view (transpose,
     reshape, broadcast) of a program input costs nothing to recompute, so each consumer reads the input through the
     view instead (the frozen weights' transposes, used by the forward and the backward matmul, were copied every step).
     Off: globalThis.__jaxFreeViews = false */
  P.push({ name: 'split-free-views', find: `    if (reach.size > 1) for (const v of eqn.outBinders) {`, replace: `    if (reach.size > 1 && globalThis.__jaxFreeViews !== false && dcpViewOfInput(eqn)) continue;
    if (reach.size > 1) for (const v of eqn.outBinders) {` });
  P.push({ name: 'split-free-views-fn', find: `  const blackNodes = /* @__PURE__ */ new Set();
  const p1NextBlack = /* @__PURE__ */ new Map();`, replace: `  const dcpViewOfInput = (eqn) => {
    for (let e = eqn; ; ) {
      if (!["transpose", "reshape", "broadcast"].includes(e.primitive)) return false;
      const input = e.inputs[0];
      if (!(input instanceof Var)) return false;
      const d = varToDefn.get(input);
      if (d === void 0) return jaxpr.inBinders.includes(input);
      e = jaxpr.eqns[d];
    }
  };
  const blackNodes = /* @__PURE__ */ new Set();
  const p1NextBlack = /* @__PURE__ */ new Map();` });
  /* fused-attention: tiled WebGPU attention routine (attention.inc.js) as a new primitive, used by
     nn.dotProductAttention for float32 prefill outside gradients (eval and jit traces only), so frozen layers get
     it and LoRA layers keep the differentiable composition. Off: globalThis.__jaxFusedAttention = false */
  const fsA = require('fs'), pathA = require('path');
  P.push({ name: 'attn-routine-enum', find: `      Routines2["Fft"] = "Fft";`, replace: `      Routines2["Fft"] = "Fft";
      Routines2["Attention"] = "Attention";` });
  P.push({ name: 'attn-routine-prim', find: `  ["fft", "Fft"]
]);`, replace: `  ["fft", "Fft"],
  ["dot_product_attention", "Attention"]
]);` });
  P.push({ name: 'attn-shader', find: `function createRoutineShader(device, routine) {`,
    replace: fsA.readFileSync(pathA.join(__dirname, 'attention.inc.js'), 'utf8') + `function createRoutineShader(device, routine) {` });
  P.push({ name: 'attn-shader-case', find: `    case "Fft":
      return createFft(device, routine.type, routine.params);`, replace: `    case "Fft":
      return createFft(device, routine.type, routine.params);
    case "Attention":
      return createAttentionShader(device, routine);` });
  P.push({ name: 'attn-bind', find: `function bind1(prim, args, params = {}) {`, replace: `function dcpAttentionPrim(query, key, value, params) {
  return bind1("dot_product_attention", [query, key, value], params);
}
function bind1(prim, args, params = {}) {` });
  P.push({ name: 'attn-trace-base', find: `var Trace = class {`, replace: `var Trace = class {
  allowsFusedAttention() {
    return false;
  }` });
  P.push({ name: 'attn-trace-eval', find: `var EvalTrace = class extends Trace {`, replace: `var EvalTrace = class extends Trace {
  allowsFusedAttention() {
    return true;
  }` });
  P.push({ name: 'attn-trace-jaxpr', find: `var JaxprTrace = class extends Trace {`, replace: `var JaxprTrace = class extends Trace {
  allowsFusedAttention() {
    return true;
  }` });
  P.push({ name: 'attn-abstract', find: `var abstractEvalRules = {`, replace: `var abstractEvalRules = {
  ["dot_product_attention"]([query, key, value]) {
    if (query.ndim !== 4 || key.ndim !== 4 || value.ndim !== 4 || query.shape[3] !== key.shape[3] || query.shape[2] % key.shape[2] !== 0)
      throw new TypeError(\`dot_product_attention: expected query [B,L,N,H] and matching key/value, got \${query}, \${key}, \${value}\`);
    return [new ShapedArray(query.shape, query.dtype, false)];
  },` });
  P.push({ name: 'attn-jit', find: `  ["fft"]: routineNoJit(),`, replace: `  ["fft"]: routineNoJit(),
  ["dot_product_attention"]: routineNoJit(),` });
  P.push({ name: 'attn-impl', find: `      ["fft"]: Array$12.#routine("fft"),`, replace: `      ["fft"]: Array$12.#routine("fft"),
      ["dot_product_attention"]: Array$12.#routine("dot_product_attention"),` });
  P.push({ name: 'attn-jvp', find: `  ["fft"]: linearTangentsJvp("fft"),`, replace: `  ["fft"]: linearTangentsJvp("fft"),
  ["dot_product_attention"]() {
    throw new Error("dot_product_attention is expanded before differentiation");
  },` });
  P.push({ name: 'attn-nn', find: `  const G = N / K;
  key2 = repeat(key2, G, 2);
  value = repeat(value, G, 2);
  const scale2 = opts.scale ?? 1 / Math.sqrt(H);`, replace: `  const G = N / K;
  const scale2 = opts.scale ?? 1 / Math.sqrt(H);
  if (dcpCanFuseAttention(query, key2, value, opts)) {
    const out = dcpAttentionPrim(query, key2, value, { scale: scale2, causal: opts.isCausal === true });
    return isRank3 ? out.reshape([L, N, H]) : out;
  }
  key2 = repeat(key2, G, 2);
  value = repeat(value, G, 2);` });
  P.push({ name: 'attn-nn-gate', find: `function dotProductAttention(query, key2, value, opts = {}) {`, replace: `/* PR #1 routing: float32 prefill, no bias/mask/window/lengths,
   on WebGPU, and only where the trace allows it (not under grad) */
function dcpCanFuseAttention(query, key2, value, opts) {
  if (globalThis.__jaxFusedAttention === false || opts.implementation === "score-matrix") return false;
  if (opts.bias !== void 0 || opts.mask !== void 0 || opts.localWindowSize !== void 0 || opts.querySeqLengths !== void 0 || opts.keyValueSeqLengths !== void 0) return false;
  if (query.dtype !== "float32" || key2.dtype !== "float32" || value.dtype !== "float32") return false;
  const H = query.shape[3], L = query.shape[1], S = key2.shape[1];
  if (!(H >= 1 && H <= 256 && L >= 1 && S >= 1)) return false;
  /* auto only where measured faster: head dim 128 prefill (Apple M2 and T4); the PR's head dim <= 64 route used
     the untiled kernel, 3x slower than the composition on an M2, so it needs implementation: "fused" */
  const auto = H === 128 && L >= 128 && S >= 128;
  if (opts.implementation !== "fused" && !auto) return false;
  if (!findTopTrace([query, key2, value]).allowsFusedAttention()) return false;
  const concrete = [query, key2, value].filter((x) => x instanceof Array$1);
  return concrete.length ? concrete.every((x) => x.device === "webgpu") : defaultDevice() === "webgpu";
}
function dotProductAttention(query, key2, value, opts = {}) {` });
  if (prof)
  {
    const T = (k, body) => `{ const __t = performance.now(); try { ${body} } finally { const __p = globalThis.__jaxProf; __p.${k} = (__p.${k} || 0) + performance.now() - __t; } }`;
    P.push({ name: 'prof-data', find: `    this.#realize();
    const pending = this.#pending;
    if (pending) {
      await Promise.all(pending.map((p) => p.prepare()));
      for (const p of pending) p.submit();
    }
    const byteCount = byteWidth(this.#dtype) * this.size;
    const buf = await this.#backend.read(this.#source, 0, byteCount);`,
    replace: `    ${T('realizeMs', 'this.#realize();')}
    let __t0 = performance.now();
    const pending = this.#pending;
    globalThis.__jaxProf.pendingMs = (globalThis.__jaxProf.pendingMs || 0) + performance.now() - __t0;
    globalThis.__jaxProf.kernels = (globalThis.__jaxProf.kernels || 0) + (pending ? pending.length : 0);
    if (pending) {
      __t0 = performance.now();
      await Promise.all(pending.map((p) => p.prepare()));
      globalThis.__jaxProf.prepareMs = (globalThis.__jaxProf.prepareMs || 0) + performance.now() - __t0;
      __t0 = performance.now();
      for (const p of pending) p.submit();
      globalThis.__jaxProf.submitMs = (globalThis.__jaxProf.submitMs || 0) + performance.now() - __t0;
    }
    const byteCount = byteWidth(this.#dtype) * this.size;
    __t0 = performance.now();
    const buf = await this.#backend.read(this.#source, 0, byteCount);
    globalThis.__jaxProf.readMs = (globalThis.__jaxProf.readMs || 0) + performance.now() - __t0;` });
    /* prof-eager: where the synchronous time of an eager jit call goes */
    const TP = (k) => `globalThis.__jaxProf.${k} = (globalThis.__jaxProf.${k} || 0) + performance.now() - __e0; __e0 = performance.now();`;
    P.push({ name: 'prof-eager', find: `        const dcpProg = jitCompile(backend, jaxpr);`, replace: `        let __e0 = performance.now();
        const dcpProg = jitCompile(backend, jaxpr);
        ${TP('jitLookupMs')}` });
    P.push({ name: 'prof-eager-exec', find: `        const { outputs, pending } = dcpProg.execute(args.map((x) => x._realizeSource()), dcpEager);
        if (dcpEager) {
          for (const x of args) for (const exe of x.#pending) { exe.prepareSync(); exe.submit(); }
          for (const exe of pending) { exe.prepareSync(); exe.submit(); }`, replace: `        ${TP('eagerCheckMs')}
        const { outputs, pending } = dcpProg.execute(args.map((x) => x._realizeSource()), dcpEager);
        ${TP('executeMs')}
        if (dcpEager) {
          for (const x of args) for (const exe of x.#pending) { exe.prepareSync(); exe.submit(); }
          ${TP('argSubmitMs')}
          for (const exe of pending) exe.prepareSync();
          ${TP('prepareSyncMs')}
          for (const exe of pending) exe.submit();
          ${TP('submitAllMs')}
          globalThis.__jaxProf.eagerKernels = (globalThis.__jaxProf.eagerKernels || 0) + pending.length;` });
    /* prof-jit-impl: time inside the jit primitive's implementation (the rest of a jitted call is tracing, pytree and cache-key work) */
    P.push({ name: 'prof-jit-impl', find: `      ["jit"](args, { jaxpr }) {
        if (jaxpr.inBinders.length`, replace: `      ["jit"](args, params) { const __j0 = performance.now(); try { return this.dcpJitImpl(args, params); } finally { const __p = globalThis.__jaxProf; __p.jitImplMs = (__p.jitImplMs || 0) + performance.now() - __j0; __p.jitImplN = (__p.jitImplN || 0) + 1; } },
      dcpJitImpl(args, { jaxpr }) {
        if (jaxpr.inBinders.length` });
    /* prof-replay: per-kernel split of an eager replay dispatch */
    const A = (k) => `globalThis.__jaxProf.${k} = (globalThis.__jaxProf.${k} || 0) + performance.now() - __q0; __q0 = performance.now();`;
    P.push({ name: 'prof-replay', find: `          if (this.backend.dcpReplayDispatch) this.backend.dcpReplayDispatch(exe, inputs2, outputs, c);`,
      replace: `          const __r0 = performance.now();
          if (this.backend.dcpReplayDispatch) { this.backend.dcpReplayDispatch(exe, inputs2, outputs, c);
          globalThis.__jaxProf.replayMs = (globalThis.__jaxProf.replayMs || 0) + performance.now() - __r0; globalThis.__jaxProf.replayN = (globalThis.__jaxProf.replayN || 0) + 1; }` });
    P.push({ name: 'prof-ps-bg', find: `    const bindGroup = dcpBindGroup(device, pipeline, inputs, outputs) || device.createBindGroup({`,
      replace: `    let __q0 = performance.now();
    const bindGroup = dcpBindGroup(device, pipeline, inputs, outputs) || device.createBindGroup({` });
    P.push({ name: 'prof-ps-uni', find: `    let uniformBindGroup = null;
    let uniformAlignment = 0;`, replace: `    ${A('psBgMs')}
    let uniformBindGroup = null;
    let uniformAlignment = 0;` });
    P.push({ name: 'prof-ps-enc', find: `    for (let i = 0; i < filteredPasses.length; i++) {
      const { grid } = filteredPasses[i];`, replace: `    ${A('psUniMs')}
    for (let i = 0; i < filteredPasses.length; i++) {
      const { grid } = filteredPasses[i];` });
    P.push({ name: 'prof-ps-end', find: `    if (slot) recordTrace(device, slot, source, filteredPasses.length, shader.code);`,
      replace: `    ${A('psEncMs')}
    if (slot) recordTrace(device, slot, source, filteredPasses.length, shader.code);` });
    P.push({ name: 'prof-bgmiss', find: `    bg = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: all.map((buffer, i) => ({ binding: i, resource: { buffer } })) });`,
      replace: `    globalThis.__jaxProf.bgMiss = (globalThis.__jaxProf.bgMiss || 0) + 1;
    bg = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: all.map((buffer, i) => ({ binding: i, resource: { buffer } })) });` });
    P.push({ name: 'prof-bgcall', find: `  if (!same) { c.bg = dcpBindGroup(`, replace: `  if (!same) globalThis.__jaxProf.bgRebind = (globalThis.__jaxProf.bgRebind || 0) + 1;
  if (!same) { c.bg = dcpBindGroup(` });
    P.push({ name: 'prof-dispatch', find: `    this.backend.dispatch(this.prepared, this.inputs, this.outputs);`, replace: `    { let __e0 = performance.now(); this.backend.dispatch(this.prepared, this.inputs, this.outputs); ${TP('dispatchMs')} }` });
    P.push({ name: 'prof-hash', find: `      #cachedShader(kernel) {
        const cacheKey = FpHash.hash(kernel);`,
    replace: `      #cachedShader(kernel) {
        let cacheKey;
        ${T('hashMs', 'cacheKey = FpHash.hash(kernel);')}` });
  }
  // novamac-dcp jaxpr interpreter: the core primitives (XLA-style gather/scatter, raw conv, bits) as jax.core
  P.push({ name: 'core-exports', find: `__export(dist_exports, {
  Array: () => Array$1,`, replace: `__export(dist_exports, {
  core: () => (globalThis.__dcpJaxCore ??= { cast, bitcast, reduce, dot: dot$2, conv: conv$1, compare, where: where$1,
    concatenate: concatenate$1, split: split$2, randomBits, gather, transpose: transpose$1, broadcast, reshape: reshape$1,
    flip: flip$1, shrink, pad: pad$1, scatter, neg, reciprocal: reciprocal$1, floor: floor$1, ceil: ceil$1,
    sin: sin$1, cos: cos$1, asin: asin$1, atan: atan$1, exp: exp$1, log: log$1, erf: erf$1, erfc: erfc$1, sqrt: sqrt$1,
    stopGradient: stopGradient$1, idiv }),
  Array: () => Array$1,` });
  // WGSL float literals need a '.' or exponent: 2**63 printed as f32(9223372036854776000) is an abstract-int
  // that overflows, and the whole shader fails to compile (novamac chunk runner: float -> int conversions)
  P.push({ name: 'wgsl-float-literal', find: `    return "f32(" + value.toString() + ")";`,
    replace: `    return "f32(" + dcpFloatLit(value) + ")";` });
  P.push({ name: 'wgsl-float-literal-f16', find: `    return "f16(" + value.toString() + ")";`,
    replace: `    return "f16(" + dcpFloatLit(value) + ")";` });
  P.push({ name: 'wgsl-float-literal-fn', find: `function constToWgsl(dtype, value) {`,
    replace: `function dcpFloatLit(value) {
  const s = value.toString();
  return /[.eE]/.test(s) ? s : s + ".0";
}
function constToWgsl(dtype, value) {` });
  // jit fusion rewrote the whole accumulated expression tree per equation (quadratic, a new tree each time):
  // skip the rewrite when it cannot change anything. Verified no-op on 168k novamac calls; -24% CPU time.
  P.push({ name: 'jit-reindex-identity', find: `      reindexGids(newGids) {
        return this.rewrite((exp3) => {`, replace: `      reindexGids(newGids) {
        if (newGids.every((g, i) => g === i)) return this;
        return this.rewrite((exp3) => {` });
  P.push({ name: 'jit-broadcast-same-shape', find: `    exps = exps.map((exp3, i) => {
      exp3 = reshapeViews(exp3, (st) => {`, replace: `    exps = exps.map((exp3, i) => {
      if (!deepEqual(avals[i].shape, newShape)) exp3 = reshapeViews(exp3, (st) => {` });
  // wasm/cpu FFT: twiddles once per call instead of Math.cos/sin per row and element; same angle expressions,
  // so bit-identical (novamac kernels: identical output, 5-9% faster at 16 px)
  P.push({ name: 'fft-twiddles', find: `  const scratchReal = new Array(Math.max(1, ...factors));
  const scratchImag = new Array(scratchReal.length);
  for (let offset = 0; offset < real.length; offset += n) {`, replace: `  const scratchReal = new Array(Math.max(1, ...factors));
  const scratchImag = new Array(scratchReal.length);
  const tw = [];
  {
    let prev = 1;
    for (const radix of factors) {
      const span = prev * radix;
      const t1c = new Float64Array(radix * prev), t1s = new Float64Array(radix * prev);
      for (let j = 0; j < prev; j++) for (let q = 0; q < radix; q++) {
        const angle = angleScale * q * j / span;
        t1c[j * radix + q] = Math.cos(angle);
        t1s[j * radix + q] = Math.sin(angle);
      }
      const t2c = new Float64Array(radix * radix), t2s = new Float64Array(radix * radix);
      for (let p = 0; p < radix; p++) for (let q = 0; q < radix; q++) {
        const angle = angleScale * q * p / radix;
        t2c[p * radix + q] = Math.cos(angle);
        t2s[p * radix + q] = Math.sin(angle);
      }
      tw.push({ t1c, t1s, t2c, t2s });
      prev = span;
    }
  }
  for (let offset = 0; offset < real.length; offset += n) {` });
  P.push({ name: 'fft-twiddles-stage', find: `        for (let q = 0; q < radix; q++) {
          const idx = offset + group + j + q * prev;
          const angle = angleScale * q * j / span;
          const c = Math.cos(angle);
          const s = Math.sin(angle);`, replace: `        const { t1c, t1s } = tw[stage];
        for (let q = 0; q < radix; q++) {
          const idx = offset + group + j + q * prev;
          const c = t1c[j * radix + q];
          const s = t1s[j * radix + q];` });
  P.push({ name: 'fft-twiddles-radix', find: `          for (let q = 0; q < radix; q++) {
            const angle = angleScale * q * p / radix;
            const c = Math.cos(angle);
            const s = Math.sin(angle);`, replace: `          const { t2c, t2s } = tw[stage];
          for (let q = 0; q < radix; q++) {
            const c = t2c[p * radix + q];
            const s = t2s[p * radix + q];` });
  // wasm/cpu scatter: update coordinates by an odometer instead of a divide and modulo per axis per element; same
  // coordinates in the same order, so bit-identical
  P.push({ name: 'scatter-odometer', find: `  const freeUpdateDims = updateShape.map((_, i) => i).filter((i) => i < outDim || i >= outDim + indexRank);
  for (let i = 0; i < updates.length; i++) {
    let outputIndex = 0;`, replace: `  const freeUpdateDims = updateShape.map((_, i) => i).filter((i) => i < outDim || i >= outDim + indexRank);
  const ucoord = new Array(updateShape.length).fill(0);
  for (let i = 0; i < updates.length; i++) {
    if (i > 0) for (let d = updateShape.length - 1; d >= 0; d--) {
      if (++ucoord[d] < updateShape[d]) break;
      ucoord[d] = 0;
    }
    let outputIndex = 0;` });
  P.push({ name: 'scatter-odometer-free', find: `        const updateDim = freeUpdateDims[freeDim++];
        coord = Math.floor(i / updateStrides[updateDim]) % updateShape[updateDim];`, replace: `        const updateDim = freeUpdateDims[freeDim++];
        coord = ucoord[updateDim];` });
  P.push({ name: 'scatter-odometer-index', find: `          const updateDim = firstUpdateDim + j;
          const updateCoord = Math.floor(i / updateStrides[updateDim]) % updateShape[updateDim];`, replace: `          const updateDim = firstUpdateDim + j;
          const updateCoord = ucoord[updateDim];` });
  // the async cache stored a value only after its thunk resolved, so concurrent requests for one kernel each
  // compiled it (novamac chunk runner: 11280 wasm compiles for 744 kernels); share the in-flight promise
  // (kept apart from the cache, which the sync path reads)
  P.push({ name: 'async-cache-inflight', find: `async function runWithCacheAsync(cache, key2, thunk) {
  const keyStr = JSON.stringify(key2);
  if (cache.has(keyStr)) return cache.get(keyStr);
  else {
    const value = await thunk();
    cache.set(keyStr, value);
    return value;
  }
}`, replace: `const dcpInflight = new WeakMap();
async function runWithCacheAsync(cache, key2, thunk) {
  const keyStr = JSON.stringify(key2);
  if (cache.has(keyStr)) return cache.get(keyStr);
  let pending = dcpInflight.get(cache);
  if (!pending) dcpInflight.set(cache, pending = new Map());
  let p = pending.get(keyStr);
  if (!p) {
    p = (async () => {
      try {
        const value = await thunk();
        cache.set(keyStr, value);
        return value;
      } finally {
        pending.delete(keyStr);
      }
    })();
    pending.set(keyStr, p);
  }
  return p;
}` });
  // single-threaded dispatch instantiated the module on every call (novamac chunk runner: 48885 instances for 744
  // modules); the instance only binds the one shared memory, so keep it on the program
  P.push({ name: 'wasm-instance-cache', find: `            const func = new WebAssembly.Instance(program.module, { env: { memory: this.#memory } }).exports.kernel;
            func(...ptrs, 0, program.workSize);`, replace: `            if (program.dcpMemory !== this.#memory) {
              program.dcpFunc = new WebAssembly.Instance(program.module, { env: { memory: this.#memory } }).exports.kernel;
              program.dcpMemory = this.#memory;
            }
            program.dcpFunc(...ptrs, 0, program.workSize);` });
  // jitCompile kept every intermediate's fused expression in ctx until the end (novamac chunk runner: ~1M live
  // AluExp nodes); drop each after its last consumer. Peak RSS 845 -> 548 MB, runs in a 150 MB heap
  P.push({ name: 'jit-ctx-liveness', find: `  for (let i = 0; i < jaxpr.eqns.length; i++) {
    const eqn = jaxpr.eqns[i];
    if (routinePrimitives.has(eqn.primitive)) {`, replace: `  const dcpDieAt = new Map();
  {
    const last = new Map();
    jaxpr.eqns.forEach((e, i) => { for (const x of e.inputs) if (x instanceof Var) last.set(x, i); });
    for (const o of jaxpr.outs) if (o instanceof Var) last.set(o, Infinity);
    for (const [v, i] of last) if (i !== Infinity) { const l = dcpDieAt.get(i); if (l) l.push(v); else dcpDieAt.set(i, [v]); }
  }
  for (let i = 0; i < jaxpr.eqns.length; i++) {
    for (const v of dcpDieAt.get(i - 1) ?? []) ctx.delete(v);
    const eqn = jaxpr.eqns[i];
    if (routinePrimitives.has(eqn.primitive)) {` });
  // a constant built inside a traced function (np.zeros(shape)) becomes a jaxpr const, realized into a full buffer on
  // the jit's first call and held by its cache: novamac 128 px kept 2118 such buffers, 6.3 GB, all zeros/ones of 40
  // shapes. Input-free expressions share one read-only buffer per (backend, dtype, shape, expression); off: __jaxConstShare = false
  P.push({ name: 'jit-const-share', find: `        for (const x of args) x._realizeSource();
        /* eager-prepare`, replace: `        if (globalThis.__jaxConstShare !== false) for (let i = 0; i < args.length; i++) {
          const x = args[i];
          if (!(x.#source instanceof AluExp) || !x.#st.contiguous || x.#st.size < 1024) continue;
          /* exact structural key: op, dtype and argument of every node (-0 kept apart from 0) */
          const key = x.#dtype + "|" + x.#st.shape.join("x") + "|" + x.#source.fold((n, parts) => n.op + ":" + n.dtype + ":" +
            (Object.is(n.arg, -0) ? "-0" : typeof n.arg === "number" ? String(n.arg) : JSON.stringify(n.arg ?? null)) + "(" + parts.join(",") + ")");
          if (key.length > 4096) continue;
          const m = dcpConstShare.get(backend) ?? (dcpConstShare.set(backend, new Map()), dcpConstShare.get(backend));
          const hit = m.get(key);
          if (hit) {
            /* the fill kernel has no inputs: submitting it now is always safe */
            for (const exe of hit.#pending) { exe.prepareSync(); exe.submit(); }
            backend.incRef(hit.#source);
            x.#source = hit.#source;
            x.#st = hit.#st;
          } else {
            x.#realize();
            m.set(key, x.ref);
          }
        }
        for (const x of args) x._realizeSource();
        /* eager-prepare` });
  P.push({ name: 'jit-const-share-map', prelude: `var dcpConstShare = new Map();
` });
  /* wasm-exact-madd: wasm reductions of products used f32x4.relaxed_madd, which the engine may fuse or not
     depending on the CPU, so the same slice could round differently on two workers. Plain mul then add is
     IEEE-exact everywhere. Opt back in with globalThis.__jaxRelaxedMadd = true */
  P.push({ name: 'wasm-exact-madd', find: `  const useRelaxedMadd = hasWasmFeature("relaxed-madd") && re?.op === "Add" && tune.exp.dtype === "float32" && tune.exp.op === "Mul";
  const cg = new CodeGenerator();
  cg.memory.import("env", "memory");`, replace: `  const useRelaxedMadd = globalThis.__jaxRelaxedMadd === true && hasWasmFeature("relaxed-madd") && re?.op === "Add" && tune.exp.dtype === "float32" && tune.exp.op === "Mul";
  const cg = new CodeGenerator();
  cg.memory.import("env", "memory");` });
  /* scatter-det: float32 scatter-add on WebGPU summed per output in update-index order instead of atomic
     compare-and-swap (run-to-run differences in the novamac 128 px sampler). Old path: __jaxScatterAtomic = true */
  P.push({ name: 'scatter-det', find: `function createScatter(device, type, { op, shape: outputShape, axis: indexedAxes, outDim, uniqueIndices }) {
  const dtype = type.inputDtypes[0];`, replace: require('fs').readFileSync(require('path').join(__dirname, 'scatter-det.inc.js'), 'utf8') +
    `function createScatter(device, type, { op, shape: outputShape, axis: indexedAxes, outDim, uniqueIndices }) {
  const dtype = type.inputDtypes[0];
  if (op === "add" && !uniqueIndices && dtype === "float32" && globalThis.__jaxScatterAtomic !== true &&
    /* updates + index arrays + output + 2 scratch must fit the device's storage-buffer limit (WebGPU guarantees 8);
       __jaxScatterMaxBuffers lowers the budget to test the atomic fallback */
    type.inputShapes.length + 3 <= Math.min(device.limits.maxStorageBuffersPerShaderStage, globalThis.__jaxScatterMaxBuffers ?? Infinity))
    return dcpScatterDet(device, type, { shape: outputShape, axis: indexedAxes, outDim });` });
  P.push({ name: 'scatter-det-layout', find: `        if (shader.hasUniform) bindGroupLayouts.push(this.device.createBindGroupLayout({ entries: [{
          binding: 0,
          visibility: GPUShaderStage.COMPUTE,
          buffer: {
            type: "uniform",
            hasDynamicOffset: true
          }
        }] }));
        return this.device.createPipelineLayout({ bindGroupLayouts });`, replace: `        if (shader.hasUniform) bindGroupLayouts.push(this.device.createBindGroupLayout({ entries: [{
          binding: 0,
          visibility: GPUShaderStage.COMPUTE,
          buffer: {
            type: "uniform",
            hasDynamicOffset: true
          }
        }] }));
        if (shader.dcpScratch) bindGroupLayouts.push(this.device.createBindGroupLayout({ entries: shader.dcpScratch.map((_, i) => ({
          binding: i, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } })) }));
        return this.device.createPipelineLayout({ bindGroupLayouts });` });
  P.push({ name: 'scatter-det-bind', find: `      if (uniformBindGroup) passEncoder.setBindGroup(1, uniformBindGroup, [i * uniformAlignment]);
      passEncoder.dispatchWorkgroups(grid[0], grid[1]);`, replace: `      if (uniformBindGroup) passEncoder.setBindGroup(1, uniformBindGroup, [i * uniformAlignment]);
      if (shader.dcpScratch) passEncoder.setBindGroup(shader.hasUniform ? 2 : 1, dcpScratchBg(device, exe, pipeline, shader.dcpScratch));
      passEncoder.dispatchWorkgroups(grid[0], grid[1]);` });
  /* fft-gpu-table: the WebGPU FFT computed every twiddle as cos/sin of a float32 angle on the GPU, where relaxed
     precision gives up to 204 eps of error at 136 points (novamac 128 px, notes/PARITY.md in novamac-dcp). Every
     angle is +-2 pi k / n for an integer k, so one table of n values, computed in float64 and rounded once, is
     baked into the shader (n <= 4096; larger sizes keep cos/sin). Off: globalThis.__jaxFftTable = false */
  P.push({ name: 'fft-gpu-table', find: `  const angleScale = params.inverse ? "6.283185307179586" : "-6.283185307179586";`,
    replace: `  const angleScale = params.inverse ? "6.283185307179586" : "-6.283185307179586";
  const dcpTab = globalThis.__jaxFftTable !== false && n <= 4096;
  const dcpTabDecl = dcpTab ? "const TWC = array<f32, " + n + ">(" + Array.from({ length: n }, (_, k) => dcpF32Lit(Math.cos(2 * Math.PI * k / n))).join(", ") + ");\\n" +
    "const TWS = array<f32, " + n + ">(" + Array.from({ length: n }, (_, k) => dcpF32Lit(Math.sin(2 * Math.PI * k / n))).join(", ") + ");\\n" : "";
  const dcpSgn = params.inverse ? "" : "-";` });
  P.push({ name: 'fft-gpu-table-decl', find: `@group(1) @binding(0) var<uniform> fft_params: FftParams;

fn digit_reversed_index(index: u32) -> u32 {`, replace: `@group(1) @binding(0) var<uniform> fft_params: FftParams;
\${dcpTabDecl}
fn digit_reversed_index(index: u32) -> u32 {` });
  P.push({ name: 'fft-gpu-table-stage', find: `    let angle = \${angleScale} * f32(q * j) / f32(span);
    let c = cos(angle);
    let s = sin(angle);`, replace: `\${dcpTab ? \`    let k = (q * j * (\${n}u / span)) % \${n}u;
    let c = TWC[k];
    let s = \${dcpSgn}TWS[k];\` : \`    let angle = \${angleScale} * f32(q * j) / f32(span);
    let c = cos(angle);
    let s = sin(angle);\`}` });
  P.push({ name: 'fft-gpu-table-radix', find: `      let angle = \${angleScale} * f32(q * p) / f32(fft_params.radix);
      let c = cos(angle);
      let s = sin(angle);`, replace: `\${dcpTab ? \`      let k = (q * p * (\${n}u / fft_params.radix)) % \${n}u;
      let c = TWC[k];
      let s = \${dcpSgn}TWS[k];\` : \`      let angle = \${angleScale} * f32(q * p) / f32(fft_params.radix);
      let c = cos(angle);
      let s = sin(angle);\`}` });
  P.push({ name: 'fft-gpu-table-lit', prelude: `function dcpF32Lit(v) { const f = Math.fround(v); return Object.is(f, -0) ? "-0.0" : (Number.isInteger(f) ? f.toFixed(1) : f.toPrecision(9)); }
` });
  return P;
};
