/**
 * @file    gpu-profile.inc.js
 *          Opt-in WebGPU efficiency profile: measured GPU compute time and an FP32 operation count, per
 *          kernel, for "how many TFLOPS did this run sustain". On with globalThis.__jaxGpuProfile = {} (an
 *          object the profile is written into; off by default, results unchanged).
 *          - Time: every dispatch's pass gets timestampWrites (jax-js's own tracing batches, which need the
 *            "timestamp-query" feature jax-js already requests); fast replay is bypassed while profiling so
 *            every dispatch is timed. Without the feature, gpuSeconds stays null (reported as such).
 *          - Operations: counted on the kernel IR each WGSL shader is generated from (AluExp, typed), not by
 *            parsing WGSL: per output element, the element expression's float arithmetic nodes times the
 *            reduction length, plus the reduction's combine and the epilogue. Shared subexpressions count
 *            once, as the code generator emits them once. Convention: add, sub, mul, min, max, reciprocal,
 *            sqrt, floor, ceil and every transcendental (exp, log, sin, cos, erf, atan...) count 1; a fused
 *            multiply-add counts 2 (it is a Mul and an Add in the IR). Index, compare, select and cast
 *            nodes are not counted. Routines (scatter, sort, triangular solve, fused attention...) are not
 *            counted; their calls and GPU time are listed separately.
 * @author  Dan Desjardins (with Claude)
 * @date    2026-12-08
 */
const DCP_FLOP_OPS = new Set(["Add", "Sub", "Mul", "Min", "Max", "Reciprocal", "Sqrt", "Floor", "Ceil", "Exp", "Log",
  "Sin", "Cos", "Erf", "Erfc", "Atan", "Asin"]);
function dcpFloatOps(exp) {
  if (!exp) return 0;
  const seen = new Set();
  let n = 0;
  exp.fold((e) => {
    if (seen.has(e)) return;
    seen.add(e);
    if (DCP_FLOP_OPS.has(e.op) && (e.dtype === "float32" || e.dtype === "float16")) n++;
  });
  return n;
}
/* FP32 operations of one execution of a kernel: cached per Kernel object */
const dcpKernelFlops = new WeakMap();
function dcpFlopsOf(source) {
  if (!(source instanceof Kernel)) return null;
  let f = dcpKernelFlops.get(source);
  if (f === undefined) {
    const re = source.reduction;
    const elem = dcpFloatOps(source.exp);
    const perOut = re ? elem * re.size + (re.size - 1) + dcpFloatOps(re.epilogue) : elem;
    f = perOut * source.size;
    dcpKernelFlops.set(source, f);
  }
  return f;
}
function dcpProfOn() {
  const p = globalThis.__jaxGpuProfile;
  return p && typeof p === "object" ? p : null;
}
/* one dispatch: its kernel's operation count now, its GPU time when the timestamp batch resolves */
function dcpProfRecord(device, slot, source, code) {
  const p = dcpProfOn();
  const flops = dcpFlopsOf(source);
  const key = source instanceof Kernel ? "kernel" : (source.name || "routine");
  p.kernels ??= new Map();
  p.calls = (p.calls || 0) + 1;
  if (flops === null) p.routineCalls = (p.routineCalls || 0) + 1;
  else p.flops = (p.flops || 0) + flops;
  const k = p.kernels.get(code) ?? { label: key, calls: 0, flops: 0, ns: 0, size: source.size ?? null };
  k.calls++;
  if (flops !== null) k.flops += flops;
  p.kernels.set(code, k);
  if (slot) { slot.batch.entries.push({ dcpProf: k, beginIndex: slot.beginIndex, endIndex: slot.endIndex }); scheduleAutoFlush(device); }
  else p.untimed = (p.untimed || 0) + 1;
}
/* summary: total operations, GPU seconds, and the 20 kernels with the most GPU time */
function dcpProfSummary(peakTflops) {
  const p = dcpProfOn();
  if (!p) return null;
  const ks = [...(p.kernels?.values() ?? [])];
  const ns = ks.reduce((a, k) => a + k.ns, 0);
  const routines = ks.filter((k) => k.label !== "kernel");
  const gpuSeconds = p.untimed ? null : ns / 1e9;
  const tflops = gpuSeconds ? (p.flops || 0) / gpuSeconds / 1e12 : null;
  return {
    flops: p.flops || 0, gpuSeconds, tflops, peakTflops: peakTflops ?? null,
    percentOfPeak: tflops && peakTflops ? (100 * tflops) / peakTflops : null,
    dispatches: p.calls || 0, untimedDispatches: p.untimed || 0,
    routines: routines.map((k) => ({ name: k.label, calls: k.calls, gpuSeconds: k.ns / 1e9 })),
    top: ks.sort((a, b) => b.ns - a.ns).slice(0, 20).map((k) => ({ label: k.label, size: k.size, calls: k.calls,
      gflop: k.flops / 1e9, gpuSeconds: k.ns / 1e9, tflops: k.ns ? k.flops / k.ns / 1e3 : null })),
    convention: "FP32 ops from the kernel IR: add/sub/mul/min/max/recip/sqrt/floor/ceil/transcendentals = 1, fma = 2; routines not counted",
  };
}
globalThis.__jaxGpuProfileSummary = dcpProfSummary;
