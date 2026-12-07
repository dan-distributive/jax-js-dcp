/* row-reduce (spliced into the jax-js bundle in front of pipelineSource by patches.js, after tiled-matmul).
   jax-js reduces each output with one thread unless the reduction is a large float Add with few outputs, so a row
   reduction over a contiguous axis (softmax max and sum, RMSNorm sums of squares, per-head q/k norms) has the 32
   threads of a warp reading 32 different rows: uncoalesced, ~40 GB/s on a T4, and often only a few workgroups.
   Here, as in PyTorch's and CUB's block reductions, L lanes share a row: lane l reads elements l, l + L, ...
   (coalesced), then the lanes combine in shared memory in a fixed tree order (deterministic). 256 threads per
   workgroup = 256 / L rows. Off: globalThis.__jaxRowReduce = false */
function dcpRowReduceSpec(kernel) {
  const re = kernel.reduction;
  if (!re || !["Add", "Max", "Min"].includes(re.op) || re.dtype !== "float32" || kernel.dtype !== "float32") return null;
  if (re.size < 64 || kernel.size > 65536) return null;
  if (kernel.exp.some((e) => e.op === "Special" || e.op === "GlobalIndex")) return null;
  const gvs = kernel.exp.collect((e) => e.op === "GlobalView");
  if (!gvs.length) return null;
  /* every input row contiguous (or broadcast) along the reduced axis, and at least one actually read along it */
  let contiguous = false;
  for (const g of gvs) {
    const vs = g.arg[1].views;
    if (vs.length !== 1) return null;
    const v = vs[0], n = v.shape.length;
    if (v.shape[n - 1] !== re.size || g.src.length !== n) return null;
    const last = g.src[n - 1];
    if (last.op !== "Variable" || last.arg !== "ridx") return null;
    const s = v.strides[n - 1];
    if (s !== 0 && s !== 1) return null;
    if (v.mask && (v.mask[n - 1][0] !== 0 || v.mask[n - 1][1] !== re.size)) return null;
    if (s === 1) contiguous = true;
  }
  if (!contiguous) return null;
  if (re.epilogue.some((e) => e.op === "Special" || (e.op === "Variable" && e.arg !== "acc" && e.arg !== "gidx"))) return null;
  return { L: re.size >= 2048 ? 128 : re.size >= 512 ? 64 : 32 };
}
function dcpRowReduceSource(device, kernel, rr) {
  const re = kernel.reduction, nargs = kernel.nargs, L = rr.L, G = 256 / L;
  const args = Array.from({ length: nargs }, (_, i) => `in${i}`);
  const pg = AluExp.variable("int32", "pg");
  const ex = kernel.exp.substitute({ gidx: pg, ridx: AluExp.variable("int32", "pr") }).rewriteGlobalViews().simplify();
  const ep = re.epilogue.substitute({ gidx: pg, acc: AluExp.variable("float32", "pacc") }).rewriteGlobalViews().simplify();
  const wgs = Math.ceil(kernel.size / G);
  const [gridX, gridY] = calculateGrid(wgs);
  const wb = new WgslBuilder();
  wb.emitPreamble(device, [ex, ep]);
  const used = Array.from({ length: nargs }, () => null);
  for (const e of [ex, ep]) e.fold((x) => { if (x.op === "GlobalIndex") used[x.arg[0]] = x.dtype; });
  for (let i = 0; i < nargs; i++) wb.emit(`@group(0) @binding(${i}) var<storage, read> ${args[i]} : array<${dtypeToWgsl(used[i] ?? "float32", true)}>;`);
  wb.emit(`@group(0) @binding(${nargs}) var<storage, read_write> result : array<f32>;`);
  wb.emit("var<workgroup> red : array<f32, 256>;");
  for (const [name, e, sig] of [["dcpRx", ex, "pg : i32, pr : i32"], ["dcpRe", ep, "pg : i32, pacc : f32"]]) {
    wb.emit("", `fn ${name}(${sig}) -> f32 {`, wb.pushIndent);
    const gen = new WgslExpCodegen(wb, args);
    gen.countReferences(e);
    wb.emit(`return f32(${strip1(gen.run(e))});`, wb.popIndent, "}");
  }
  const op = (a, b) => reduceOpWgsl(re.op, re.dtype, a, b);
  wb.emit("", "@compute @workgroup_size(256)");
  wb.emit("fn main(@builtin(workgroup_id) wg : vec3<u32>, @builtin(local_invocation_index) li : u32) {", wb.pushIndent);
  wb.emitPhonyAssignments(args);
  wb.emit(`let lane = li % ${L}u;`, `let rrow = (wg.y * ${gridX}u + wg.x) * ${G}u + li / ${L}u;`, `let rok = rrow < ${kernel.size}u;`);
  wb.emit(`var acc : f32 = ${constToWgsl(re.dtype, re.identity)};`);
  wb.emit(`if (rok) { for (var r = lane; r < ${re.size}u; r += ${L}u) { acc = ${op("acc", "dcpRx(i32(rrow), i32(r))")}; } }`);
  wb.emit("red[li] = acc;", "workgroupBarrier();");
  for (let s = L / 2; s >= 1; s /= 2) wb.emit(`if (lane < ${s}u) { red[li] = ${op("red[li]", `red[li + ${s}u]`)}; }`, "workgroupBarrier();");
  wb.emit("if (rok && lane == 0u) { result[rrow] = dcpRe(i32(rrow), red[li]); }");
  wb.emit(wb.popIndent, "}");
  return { code: wb.toString(), numInputs: nargs, numOutputs: 1, hasUniform: false, passes: [{ grid: [gridX, gridY] }] };
}
