/**
 * @file    scatter-det.inc.js
 *          Deterministic float32 scatter-add for WebGPU. jax-js adds every update into the output with an
 *          atomic compare-and-swap loop, so the order of the float additions (and the result bits) depends on
 *          which threads win: the novamac 128 px sampler gave a different chain every run (notes/PARITY.md in
 *          novamac-dcp). Instead, all in integers until the final sum: count the updates landing on each
 *          output; exclusive prefix sum into offsets (two passes, blocks of 1024); place each update's index in
 *          its output's slot range (atomic cursor, order not yet fixed); then fix the order by update index and
 *          add each output's updates from 0 in that order (XLA CPU's order: updates in index order). With 64
 *          or fewer updates per output on average, a parallel rank pass (each update counts the smaller
 *          indices in its range, cost k per update) and a per-output sum; above that, one workgroup per output
 *          bitonic-sorts its range in workgroup memory and sums it (cost k log^2 k over 256 threads). A first
 *          pass clears the counts (the scratch region is shared with other shapes). Scratch is one storage buffer in its
 *          own bind group (dcpScratch; regions for counts, offsets, slots, block sums and the sorted indices,
 *          accessed with atomicLoad/atomicStore so one binding serves every type; one grow-only buffer per
 *          device, see below): Apple GPUs allow 10 storage buffers per stage, and with five scratch bindings a
 *          scatter with 4 index arrays needed 11 (invalid pipeline on Metal in 0.1.40). Old path:
 *          globalThis.__jaxScatterAtomic = true.
 * @author  Dan Desjardins (with Claude)
 * @date    2026-12-08
 */
function dcpScatterDet(device, type, { shape: outputShape, axis: indexedAxes, outDim }) {
  if (Array.isArray(globalThis.__jaxScatterLog)) globalThis.__jaxScatterLog.push({ updates: type.inputShapes[0], out: outputShape });
  const updateView = View.create(type.inputShapes[0]);
  const indexViews = type.inputShapes.slice(1).map((shape2) => View.create(shape2));
  const indexRank = Math.max(...indexViews.map((view) => view.ndim));
  const N = updateView.size, M = prod(outputShape), WG = 256, NB = Math.ceil(M / 1024);
  const freeUpdateDims = [...range(outDim), ...range(outDim + indexRank, updateView.ndim)];
  const outputView = View.create(outputShape);
  let freeDim = 0;
  const outputIndex = range(outputShape.length).map((outputAxis) => {
    const indexInput = indexedAxes.indexOf(outputAxis);
    let coord;
    if (indexInput === -1) coord = wgslCoordinate("g", updateView, freeUpdateDims[freeDim++]);
    else coord = `u32(s${indexInput})`;
    return outputView.strides[outputAxis] === 1 ? coord : `(${coord} * ${outputView.strides[outputAxis]}u)`;
  }).join(" + ");
  const loads = indexViews.map((indexView, i) =>
    `  let s${i} = i32(index_${i}[${wgslBroadcastIndex("g", updateView, indexView, outDim, indexRank)}]);`);
  const bounds = indexedAxes.map((outputAxis, i) => `s${i} < 0 || s${i} >= ${outputShape[outputAxis]}`);
  const head = `
${headerWgsl}
@group(0) @binding(0) var<storage, read> updates: array<f32>;
${indexViews.map((_, i) => `@group(0) @binding(${i + 1}) var<storage, read> index_${i}: array<${dtypeToWgsl(type.inputDtypes[i + 1], true)}>;`).join("\n")}
@group(0) @binding(${type.inputShapes.length}) var<storage, read_write> output: array<f32>;
@group(1) @binding(0) var<storage, read_write> sc: array<atomic<u32>>;
const CNT = 0u;
const OFF = ${M}u;
const SLOT = ${2 * M + 1}u;
const BSUM = ${2 * M + 1 + N}u;
const SORT = ${2 * M + 1 + N + NB}u;
fn ld(i: u32) -> u32 { return atomicLoad(&sc[i]); }
fn st(i: u32, v: u32) { atomicStore(&sc[i], v); }
fn oidx(g: u32) -> i32 {
${loads.join("\n")}
  if (${bounds.join(" || ")}) { return -1; }
  return i32(${outputIndex});
}
`;
  const main = (count, body) => `${head}
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let g = gid.x + gid.y * ${gridOffsetY * WG}u;
  if (g >= ${count}u) { return; }
${body}
}`;
  // prefix sum over the M counts in blocks of 1024 (4 per thread): one pass writes each block's total, the
  // next adds the totals of the blocks before it and scans inside the block (coalesced loads, 8 tree steps)
  const blockHead = `${head}
var<workgroup> part: array<u32, ${WG}>;
@compute @workgroup_size(${WG})
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  let blk = wg.x + wg.y * ${gridOffsetY}u;
  if (blk >= ${NB}u) { return; }
  let base = blk * 1024u + t * 4u;
  var v: array<u32, 4>;
  var s = 0u;
  for (var j = 0u; j < 4u; j++) { let i = base + j; v[j] = select(0u, ld(CNT + i), i < ${M}u); s += v[j]; }
  part[t] = s;
  workgroupBarrier();`;
  const blockSum = `${blockHead}
  for (var w = ${WG / 2}u; w >= 1u; w = w / 2u) { if (t < w) { part[t] += part[t + w]; } workgroupBarrier(); }
  if (t == 0u) { st(BSUM + blk, part[0]); }
}`;
  const scan = `${blockHead}
  // inclusive Hillis-Steele scan of the per-thread sums
  for (var w = 1u; w < ${WG}u; w = w * 2u) {
    let x = select(0u, part[t - w], t >= w);
    workgroupBarrier();
    part[t] += x;
    workgroupBarrier();
  }
  var run = part[t] - s;
  for (var k = 0u; k < blk; k++) { run += ld(BSUM + k); }
  for (var j = 0u; j < 4u; j++) {
    let i = base + j;
    if (i < ${M}u) { st(OFF + i, run); run += v[j]; st(CNT + i, 0u); }
  }
  if (blk == ${NB - 1}u && t == ${WG - 1}u) { st(OFF + ${M}u, run); }
}`;
  const SMAX = 4096;
  const sortSum = `${head}
var<workgroup> keys: array<u32, ${SMAX}>;
var<workgroup> kk: u32;
@compute @workgroup_size(${WG})
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  let o = wg.x + wg.y * ${gridOffsetY}u;
  if (o >= ${M}u) { return; }
  let a = ld(OFF + o);
  if (t == 0u) { kk = ld(OFF + o + 1u) - a; }
  let k = workgroupUniformLoad(&kk);
  if (k <= ${SMAX}u) {
    var p = 1u;
    while (p < k) { p = p * 2u; }
    for (var i = t; i < p; i += ${WG}u) { keys[i] = select(0xffffffffu, ld(SLOT + a + i), i < k); }
    workgroupBarrier();
    for (var size = 2u; size <= p; size = size * 2u) {
      for (var stride = size / 2u; stride > 0u; stride = stride / 2u) {
        for (var i = t; i < p; i += ${WG}u) {
          let j = i ^ stride;
          if (j > i) {
            let x = keys[i];
            let y = keys[j];
            if (((i & size) == 0u) == (x > y)) { keys[i] = y; keys[j] = x; }
          }
        }
        workgroupBarrier();
      }
    }
    if (t == 0u) {
      var acc = 0.0;
      for (var i = 0u; i < k; i++) { acc = acc + updates[keys[i]]; }
      output[o] = acc;
      st(CNT + o, 0u);
    }
  } else {
    // longer than workgroup memory: the same bitonic sort in global scratch, in this output's own region
    // [2a, 2a + 2k) of sorted (p < 2k, so the padded range fits)
    var p = 1u;
    while (p < k) { p = p * 2u; }
    let z = 2u * a;
    for (var i = t; i < p; i += ${WG}u) { st(SORT + z + i, select(0xffffffffu, ld(SLOT + a + i), i < k)); }
    storageBarrier();
    workgroupBarrier();
    for (var size = 2u; size <= p; size = size * 2u) {
      for (var stride = size / 2u; stride > 0u; stride = stride / 2u) {
        for (var i = t; i < p; i += ${WG}u) {
          let j = i ^ stride;
          if (j > i) {
            let x = ld(SORT + z + i);
            let y = ld(SORT + z + j);
            if (((i & size) == 0u) == (x > y)) { st(SORT + z + i, y); st(SORT + z + j, x); }
          }
        }
        storageBarrier();
        workgroupBarrier();
      }
    }
    if (t == 0u) {
      var acc = 0.0;
      for (var i = 0u; i < k; i++) { acc = acc + updates[ld(SORT + z + i)]; }
      output[o] = acc;
      st(CNT + o, 0u);
    }
  }
}`;
  const grid = (n) => calculateGrid(Math.max(1, Math.ceil(n / WG)));
  const sh = (code, g) => ({ code: code.trim(), numInputs: type.inputShapes.length, numOutputs: 1, hasUniform: false,
    passes: [{ grid: g }], dcpScratch: [4 * (2 * M + 1 + N + NB + 2 * Math.max(N, 1))] });
  return [
    // 0. clear the counts: the scratch buffer is shared by every scatter shape, so this region may hold
    //    another shape's offsets or slots
    sh(main(M, "  st(CNT + g, 0u);"), grid(M)),
    // 1. count the updates landing on each output (integer atomics: order-independent)
    sh(main(N, "  let o = oidx(g);\n  if (o >= 0) { atomicAdd(&sc[CNT + u32(o)], 1u); }"), grid(N)),
    // 2. exclusive prefix sum of the counts into off, in blocks of 1024; counts reset to 0 for use as cursors
    sh(blockSum, calculateGrid(NB)),
    sh(scan, calculateGrid(NB)),
    // 3. place each update's index somewhere in its output's range (order within the range not yet fixed)
    sh(main(N, "  let o = oidx(g);\n  if (o >= 0) { let p = ld(OFF + u32(o)) + atomicAdd(&sc[CNT + u32(o)], 1u); st(SLOT + p, g); }"), grid(N)),
    // 4. many updates per output (average > 64), one workgroup per output: sort the range's update indices
    //    (bitonic, in workgroup memory up to 4096, in global scratch beyond), then add the updates from 0 in that order
    //    (XLA CPU's order) and re-zero the count. Cost k log^2 k per output over 256 threads, where a rank
    //    pass costs k^2 (novamac 128 px: ~820 updates per output, 1065024 updates -> 1296 outputs)
    ...(N / Math.max(M, 1) > 64 ? [sh(sortSum, calculateGrid(M))] : [
      // 4'. few updates per output: rank each update by the smaller indices in its range (cost k per update)
      sh(main(N, `  let o = oidx(g);
  if (o < 0) { return; }
  let a = ld(OFF + u32(o));
  let b = ld(OFF + u32(o) + 1u);
  var r = 0u;
  for (var k = a; k < b; k++) { if (ld(SLOT + k) < g) { r += 1u; } }
  st(SORT + a + r, g);`), grid(N)),
      // 5'. per output, add its updates from 0 in index order and re-zero the count
      sh(main(M, `  let a = ld(OFF + g);
  let b = ld(OFF + g + 1u);
  var acc = 0.0;
  for (var k = a; k < b; k++) { acc = acc + updates[ld(SORT + k)]; }
  output[g] = acc;
  st(CNT + g, 0u);`), grid(M)),
    ]),
  ];
}
/* Scratch: one grow-only set per device, shared by every scatter-det execution. Safe because the queue runs
   dispatches in order and pass 1 clears the counts every time (off and slot are fully rewritten). Keyed per
   executable it reallocated ~1.3 MB and a bind group on every call (novamac: +40% time, +1.4 GB). Each
   pipeline keeps its bind group until the set grows. */
function dcpScratchBg(device, exe, pipeline, sizes) {
  let sc = device.__dcpScratch;
  if (!sc || sizes.some((n, i) => n > sc.sizes[i])) {
    const grown = sizes.map((n, i) => Math.max(4, Math.ceil(n / 4) * 4, sc ? sc.sizes[i] : 0));
    /* the old set is not destroyed here: passes already encoded in the open command encoder still bind it */
    sc = device.__dcpScratch = { sizes: grown, bufs: grown.map((n) => device.createBuffer({ size: n, usage: GPUBufferUsage.STORAGE })) };
  }
  if (pipeline.__dcpScratchBufs !== sc.bufs) {
    pipeline.__dcpScratchBg = device.createBindGroup({ layout: pipeline.getBindGroupLayout(1),
      entries: sc.bufs.map((buffer, i) => ({ binding: i, resource: { buffer } })) });
    pipeline.__dcpScratchBufs = sc.bufs;
  }
  return pipeline.__dcpScratchBg;
}
