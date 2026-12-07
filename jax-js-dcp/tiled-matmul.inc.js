/* tiled-matmul (spliced into the jax-js bundle in front of pipelineSource by patches.js; uses bundle internals).
   jax-js 0.1.28 compiles matmul as a generic reduction that re-reads (and re-computes) every input from global
   memory per multiply-add: 530-930 GFLOPS on a T4 (peak ~8,100; PyTorch ~4,600). A float32 Add-reduction over k
   whose expression is a product of an "A side" (depends on m, k only) and a "B side" (n, k only) gets a tiled
   shader instead. Each side is either one strided input, loaded directly, or any elementwise expression of such
   inputs (a prologue, e.g. the SiLU or RMSNorm backward), evaluated by jax-js's own WGSL codegen once per tile
   element as it is staged into shared memory. Tile shape from a raw sweep on a T4 (mm-sweep-work.js):
   256 threads, 64x128 output tile (128x128 when the grid still has >= 160 workgroups), interleaved outputs,
   A tile k-major with one float of padding, loads ordered along whichever stride is 1. An elementwise epilogue
   on the sum (e.g. + residual) is applied as each output is written. Inputs may be reshaped/transposed views.
   Off: globalThis.__jaxTiledMatmul = false */
let dcpMmWhy = 0;
const dcpNo = (n) => ((dcpMmWhy = n), null);
function dcpMatmulSpec(kernel) {
  const re = kernel.reduction;
  if (!re || re.op !== "Add" || re.dtype !== "float32" || kernel.dtype !== "float32") return dcpNo(1);
  const epi = re.epilogue;
  if (epi.dtype !== "float32" || epi.some((e) => e.op === "Variable" && e.arg === "ridx")) return dcpNo(2);
  const epiBare = epi.rewrite((e) => (e.op === "GlobalView" ? AluExp.const(e.dtype, 0) : void 0));
  if (epiBare.some((e) => e.op === "Special" || (e.op === "Variable" && e.arg !== "acc"))) return dcpNo(3);
  if (kernel.exp.dtype !== "float32") return dcpNo(4);
  const gvs = kernel.exp.collect((e) => e.op === "GlobalView");
  if (gvs.length === 0) return dcpNo(5);
  const last = (g) => g.arg[1].views[g.arg[1].views.length - 1];
  const shape = last(gvs[0]) && last(gvs[0]).shape;
  if (!shape) return dcpNo(6);
  const n = shape.length;
  if (n < 3 || shape[n - 1] !== re.size) return dcpNo(7);
  const expectedSrc = [...unravelAlu(shape.slice(0, -1), AluVar.gidx), AluVar.ridx].map((x) => x.simplify());
  const side = new Map();
  for (const g of gvs) {
    /* the last view is the logical [..., m, n, k] one; earlier views remap its flat index into memory */
    const v = last(g);
    if (!deepEqual(v.shape, shape) || !deepEqual(g.src, expectedSrc)) return dcpNo(8);
    const st = v.strides;
    const full = (d) => !v.mask || (v.mask[d][0] === 0 && v.mask[d][1] === shape[d]);
    const a = st[n - 2] === 0 && full(n - 2), b = st[n - 3] === 0 && full(n - 3);
    side.set(g, a && b ? "both" : a ? "A" : b ? "B" : null);
    if (!side.get(g)) return dcpNo(9);
  }
  /* no gidx/ridx outside the inputs' own index expressions (iota, masks built from indices) */
  const bare = kernel.exp.rewrite((e) => (e.op === "GlobalView" ? AluExp.const(e.dtype, 0) : void 0));
  if (bare.some((e) => e.op === "Variable" || e.op === "Special")) return dcpNo(10);
  const factors = [];
  const flat = (e) => (e.op === "Mul" ? (flat(e.src[0]), flat(e.src[1])) : factors.push(e));
  flat(kernel.exp);
  const sideOf = (e) => {
    const s = new Set(e.collect((x) => x.op === "GlobalView").map((g) => side.get(g)));
    s.delete("both");
    return s.size === 0 ? "C" : s.size === 1 ? [...s][0] : null;
  };
  const fa = [], fb = [];
  for (const f of factors) {
    const s = sideOf(f);
    if (!s) return dcpNo(11);
    (s === "B" ? fb : fa).push(f);
  }
  if (!fb.length || !fa.some((f) => sideOf(f) === "A")) return dcpNo(12);
  const M = shape[n - 3], N = shape[n - 2], K = shape[n - 1];
  if (M * N < 4096 || K < 16) return dcpNo(13);
  const mul = (fs) => fs.reduce((x, y) => AluExp.mul(x, y));
  const describe = (fs) => {
    const e = mul(fs);
    if (e.op === "GlobalView" && e.arg[1].views.length === 1 && !e.arg[1].views[0].mask && e.arg[1].views[0].strides.every((x) => x >= 0)) {
      const v = e.arg[1].views[0];
      return { direct: true, gid: e.arg[0], strides: v.strides, offset: v.offset, kFast: v.strides[n - 1] === 1 };
    }
    const g = e.collect((x) => x.op === "GlobalView")[0];
    return { direct: false, exp: e, kFast: last(g).strides[n - 1] === 1 };
  };
  const isAcc = epi.op === "Variable" && epi.arg === "acc";
  return { M, N, K, batch: shape.slice(0, n - 3), A: describe(fa), B: describe(fb), epi: isAcc ? null : epi };
}
function dcpTiledMatmulSource(device, kernel, mm) {
  const { M, N, K, batch, A, B, epi } = mm;
  const nb = batch.length, nargs = kernel.nargs;
  const NB = batch.reduce((a, b) => a * b, 1);
  const big = Math.ceil(M / 128) * Math.ceil(N / 128) * NB >= 160;
  /* thin dims (e.g. LoRA rank 16) get a tile that fits: 16 x R outputs per row of threads, R a power of 2 */
  const fit = (d, r) => Math.min(r, 2 ** Math.ceil(Math.log2(Math.max(1, Math.ceil(d / 16)))));
  let RM = fit(M, big ? 8 : 4), RN = fit(N, 8), BM = 16 * RM, BN = 16 * RN;
  let BK = Math.max(big ? 8 : 16, 256 / BM, 256 / BN);
  /* sk: skinny outputs (e.g. 288 x 16 for a LoRA down-projection) fill only a handful of the GPU's 40 SMs, each
     walking all of K. Split-K as cuBLAS does, but inside the workgroup so it stays one deterministic pass: 16x16
     tiles, four k-slices of 64 threads, partial sums added in a fixed order through shared memory */
  const tiles = Math.ceil(M / BM) * Math.ceil(N / BN) * NB;
  const sk = globalThis.__jaxMmSplitK !== false && Math.min(M, N) <= 32 && tiles < 40 && K >= 256 && Math.ceil(M / 16) * Math.ceil(N / 16) * NB > tiles;
  if (sk) { RM = RN = 1; BM = BN = 16; BK = 64; }
  const AP = BM + 1, BP = BN + 1;
  const TM = Math.ceil(M / BM), TN = Math.ceil(N / BN);
  const total = TM * TN * NB;
  const [gridX, gridY] = calculateGrid(total);
  const args = Array.from({ length: nargs }, (_, i) => `in${i}`);
  /* Sizes, strides and the fused maths' constants come from a uniform, so the shader text does not depend on the
     sequence length: one compiled pipeline (~100 ms each on a T4) serves every padding bucket */
  const uni = [];
  const U = (value, dtype = "uint32") => {
    const u = { name: `c${uni.length}`, dtype, uniformDtype: uniformDtype(dtype), value };
    uni.push(u);
    return u;
  };
  const inline = globalThis.__jaxMmUniform === false;
  const Uu = (value) => (inline ? `${value}u` : `uniforms.${U(value).name}`);
  const inlineS = inline || globalThis.__jaxMmUniformStrides === false;
  const Us = (value) => (inlineS ? `${value}u` : Uu(value));
  const lift = (e) => inlineS ? e : e.rewrite((x) => {
    if (x.op !== "Const" || x.arg === 0 || x.arg === 1 || !["int32", "uint32", "float32"].includes(x.dtype)) return;
    return replacementFor(U(x.arg, x.dtype));
  });
  /* prologue sides: gidx becomes output (b, m, 0) for A or (b, 0, n) for B, ridx = k; ranged specials let simplify
     fold the flat-index div/mod into plain addressing */
  const pro = {};
  const sp = (nm, n) => AluExp.special("int32", nm, n), c32 = (v) => AluExp.const("int32", v);
  const pbM = AluExp.mul(sp("pb", NB), c32(M));
  for (const [name, s] of [["A", A], ["B", B]]) {
    if (s.direct) continue;
    const pg = name === "A" ? AluExp.mul(AluExp.add(pbM, sp("pi", M)), c32(N)) : AluExp.add(AluExp.mul(pbM, c32(N)), sp("pi", N));
    pro[name] = lift(s.exp.substitute({ gidx: pg, ridx: sp("pk", K) }).rewriteGlobalViews().simplify());
  }
  /* epilogue: elementwise maths on the sum (e.g. + residual), gidx = flat output index */
  if (epi) pro.E = lift(epi.substitute({ gidx: AluExp.variable("int32", "pg"), acc: AluExp.variable("float32", "pacc") }).rewriteGlobalViews().simplify());
  const nd = nb + 3;
  const uM = Uu(M), uN = Uu(N), uK = globalThis.__jaxMmUniformK === false ? `${K}u` : Uu(K), uTN = Uu(TN), uTM = Uu(TM), uTotal = Uu(total), uGX = Uu(gridX), uMN = Uu(M * N);
  const uOffA = Us(A.direct ? A.offset : 0), uOffB = Us(B.direct ? B.offset : 0);
  const uAm = A.direct ? Us(A.strides[nd - 3]) : "", uAk = A.direct ? Us(A.strides[nd - 1]) : "";
  const uBk = B.direct ? Us(B.strides[nd - 1]) : "", uBn = B.direct ? Us(B.strides[nd - 2]) : "";
  const uBatch = batch.map((size, d) => [Uu(size), Us(A.direct ? A.strides[d] : 0), Us(B.direct ? B.strides[d] : 0)]);
  /* vec4 path: B loaded, staged and multiplied as vec4 when its n axis is contiguous and every offset is 4-aligned;
     each thread then owns columns 4tx..4tx+3 and 64+4tx..64+4tx+3 (raw sweep on a T4: +4-7% on model shapes) */
  const proUses = new Set();
  for (const e of Object.values(pro)) e.fold((x) => { if (x.op === "GlobalIndex") proUses.add(x.arg[0]); });
  /* bT: B stored k-contiguous (x @ W^T in the backward pass): loaded as vec4 along k and scattered into the same tile */
  const bT = B.kFast && globalThis.__jaxMmVec4T !== false;
  const v4 = globalThis.__jaxMmVec4 !== false && B.direct && (!B.kFast || bT) && RN === 8 && B.offset % 4 === 0 &&
    (B.kFast ? K % 4 === 0 && B.strides[nd - 2] % 4 === 0 : N % 4 === 0 && B.strides[nd - 1] % 4 === 0) && batch.every((_, d) => B.strides[d] % 4 === 0) && !proUses.has(B.gid) && !(A.direct && A.gid === B.gid);
  /* a4 (with v4): A also loaded from global memory as vec4 (along k, or along m when m is its stride-1 axis) and
     staged as vec4, each thread owning rows 64i + 4ty..+3 (raw sweep on a T4: +12-15% on model shapes) */
  const aMf = A.direct && A.strides[nd - 3] === 1;
  const a4 = v4 && globalThis.__jaxMmA4 !== false && A.direct && (RM === 4 || RM === 8) && !proUses.has(A.gid) && A.offset % 4 === 0 &&
    batch.every((_, d) => A.strides[d] % 4 === 0) &&
    (A.kFast ? K % 4 === 0 && A.strides[nd - 3] % 4 === 0 : aMf && M % 4 === 0 && A.strides[nd - 1] % 4 === 0);
  const WA = BM / 4;
  /* A k-major or B^T tiles are transposed while staged: four threads fill one vec4. Component stores to a shared
     vec4 race on Metal (each is a read-modify-write of the whole vector; 75% wrong sums on Apple M2), so those
     tiles are staged as scalars with the same layout and read back four at a time */
  const aS = a4 && A.kFast, bS = v4 && B.kFast;
  const wb = new WgslBuilder();
  wb.emitPreamble(device, Object.values(pro));
  if (uni.length) {
    wb.emit("struct Uniforms {", wb.pushIndent, ...uni.map((u) => `${u.name}: ${dtypeToWgsl(u.uniformDtype)},`), wb.popIndent, "}");
    wb.emit("@group(1) @binding(0) var<uniform> uniforms: Uniforms;");
  }
  const used = Array.from({ length: nargs }, () => null);
  for (const e of Object.values(pro)) e.fold((x) => { if (x.op === "GlobalIndex") used[x.arg[0]] = x.dtype; });
  for (const s of [A, B]) if (s.direct) used[s.gid] = "float32";
  for (let i = 0; i < nargs; i++) wb.emit(`@group(0) @binding(${i}) var<storage, read> ${args[i]} : array<${(v4 && i === B.gid) || (a4 && i === A.gid) ? "vec4<f32>" : dtypeToWgsl(used[i] ?? "float32", true)}>;`);
  wb.emit(`@group(0) @binding(${nargs}) var<storage, read_write> result : array<f32>;`);
  wb.emit(aS ? `var<workgroup> As : array<f32, ${BK * BM}>;` : a4 ? `var<workgroup> As : array<vec4<f32>, ${BK * WA}>;` : `var<workgroup> As : array<f32, ${BK * AP}>;`,
    bS ? `var<workgroup> Bs : array<f32, ${BK * 128}>;` : v4 ? `var<workgroup> Bs : array<vec4<f32>, ${BK * 32}>;` : `var<workgroup> Bs : array<f32, ${BK * BP}>;`);
  for (const [name, e] of Object.entries(pro)) {
    wb.emit("", name === "E" ? "fn proE(pg : i32, pacc : f32) -> f32 {" : `fn pro${name}(pb : i32, pi : i32, pk : i32) -> f32 {`, wb.pushIndent);
    const gen = new WgslExpCodegen(wb, args);
    gen.countReferences(e);
    wb.emit(`return ${strip1(gen.run(e))};`, wb.popIndent, "}");
  }
  wb.emit("", "@compute @workgroup_size(256)");
  wb.emit("fn main(@builtin(workgroup_id) wg : vec3<u32>, @builtin(local_invocation_index) li : u32) {", wb.pushIndent);
  wb.emit(`let wid = wg.y * ${uGX} + wg.x;`, `if (wid >= ${uTotal}) { return; }`);
  wb.emit(`let tn = wid % ${uTN};`, `let tm = (wid / ${uTN}) % ${uTM};`, `let bflat = wid / (${uTN} * ${uTM});`, "var bt = bflat;");
  wb.emit(`var offA = ${uOffA};`, `var offB = ${uOffB};`, `let offC = bflat * ${uMN};`);
  for (let d = nb - 1; d >= 0; d--) {
    const [size, sa, sb] = uBatch[d];
    wb.emit(`{ let i = bt % ${size}; bt = bt / ${size}; offA += i * ${sa}; offB += i * ${sb}; }`);
  }
  wb.emit("let tx = li % 16u;", "let ty = li / 16u;", v4 ? `var acc : array<vec4<f32>, ${RM * 2}>;` : `var acc : array<f32, ${sk ? 4 : RM * RN}>;`);
  if (sk) wb.emit("let ks = ty / 4u;", "let sy = ty % 4u;");
  wb.emit(`for (var k0 = 0u; k0 < ${uK}; k0 += ${BK}u) {`, wb.pushIndent);
  /* A tile: BM rows (m) x BK (k); B tile: BK (k) x BN cols (n). Consecutive threads walk the stride-1 axis */
  const loadA = (i) => {
    const idx = `li + ${i * 256}u`;
    const [r, c] = A.kFast ? [`(${idx}) / ${BK}u`, `(${idx}) % ${BK}u`] : [`(${idx}) % ${BM}u`, `(${idx}) / ${BM}u`];
    const val = A.direct ? `in${A.gid}[offA + gm * ${uAm} + gk * ${uAk}]` : "proA(i32(bflat), i32(gm), i32(gk))";
    return [`{ let r = ${r}; let c = ${c}; let gm = tm * ${BM}u + r; let gk = k0 + c;`,
            `  var x = 0.0; if (gm < ${uM} && gk < ${uK}) { x = ${val}; } As[c * ${AP}u + r] = x; }`];
  };
  const loadB = (i) => {
    const idx = `li + ${i * 256}u`;
    const [r, c] = B.kFast ? [`(${idx}) % ${BK}u`, `(${idx}) / ${BK}u`] : [`(${idx}) / ${BN}u`, `(${idx}) % ${BN}u`];
    const val = B.direct ? `in${B.gid}[offB + gk * ${uBk} + gn * ${uBn}]` : "proB(i32(bflat), i32(gn), i32(gk))";
    return [`{ let r = ${r}; let c = ${c}; let gk = k0 + r; let gn = tn * ${BN}u + c;`,
            `  var x = 0.0; if (gk < ${uK} && gn < ${uN}) { x = ${val}; } Bs[r * ${BP}u + c] = x; }`];
  };
  const loadA4 = (i) => {
    const idx = `li + ${i * 256}u`;
    if (A.kFast) return [`{ let idx = ${idx}; let r = idx / ${BK / 4}u; let c = (idx % ${BK / 4}u) * 4u; let gm = tm * ${BM}u + r; let gk = k0 + c;`,
      `  var x = vec4<f32>(0.0); if (gm < ${uM} && gk < ${uK}) { x = in${A.gid}[(offA + gm * ${uAm} + gk) / 4u]; }`,
      ...[0, 1, 2, 3].map((t) => `  As[(c + ${t}u) * ${BM}u + r] = x[${t}];`), "}"];
    return [`{ let idx = ${idx}; let c = idx / ${WA}u; let q = idx % ${WA}u; let gm = tm * ${BM}u + q * 4u; let gk = k0 + c;`,
      `  var x = vec4<f32>(0.0); if (gm < ${uM} && gk < ${uK}) { x = in${A.gid}[(offA + gm + gk * ${uAk}) / 4u]; } As[c * ${WA}u + q] = x; }`];
  };
  if (a4) for (let i = 0; i < BM * BK / 4 / 256; i++) wb.emit(...loadA4(i));
  else for (let i = 0; i < BM * BK / 256; i++) wb.emit(...loadA(i));
  const loadB4 = (i) => [`{ let idx = li + ${i * 256}u; let r = idx / 32u; let c = idx % 32u; let gk = k0 + r; let gn = tn * 128u + c * 4u;`,
    `  var x = vec4<f32>(0.0); if (gk < ${uK} && gn < ${uN}) { x = in${B.gid}[(offB + gk * ${uBk} + gn) / 4u]; } Bs[r * 32u + c] = x; }`];
  const loadB4T = (i) => [`{ let idx = li + ${i * 256}u; let nn = idx / ${BK / 4}u; let c = (idx % ${BK / 4}u) * 4u; let gk = k0 + c; let gn = tn * 128u + nn;`,
    `  var x = vec4<f32>(0.0); if (gk < ${uK} && gn < ${uN}) { x = in${B.gid}[(offB + gn * ${uBn} + gk) / 4u]; }`,
    ...[0, 1, 2, 3].map((t) => `  Bs[(c + ${t}u) * 128u + nn] = x[${t}];`), "}"];
  if (v4 && B.kFast) for (let i = 0; i < BK * 32 / 256; i++) wb.emit(...loadB4T(i));
  else if (v4) for (let i = 0; i < BK * 32 / 256; i++) wb.emit(...loadB4(i));
  else for (let i = 0; i < BK * BN / 256; i++) wb.emit(...loadB(i));
  if (sk) {
    wb.emit("workgroupBarrier();", "for (var j = 0u; j < 16u; j++) {", wb.pushIndent, "let kk = ks * 16u + j;", "let b = Bs[kk * 17u + tx];");
    for (let i = 0; i < 4; i++) wb.emit(`acc[${i}] = fma(As[kk * 17u + sy + ${4 * i}u], b, acc[${i}]);`);
    wb.emit(wb.popIndent, "}", "workgroupBarrier();", wb.popIndent, "}");
    for (let i = 0; i < 4; i++) wb.emit(`As[ks * 256u + (sy + ${4 * i}u) * 16u + tx] = acc[${i}];`);
    wb.emit("workgroupBarrier();", "{ let s = As[li] + As[256u + li] + As[512u + li] + As[768u + li];",
      `  let m = tm * 16u + ty; let n = tn * 16u + tx; if (m < ${uM} && n < ${uN}) { let o = offC + m * ${uN} + n; result[o] = ${epi ? "proE(i32(o), s)" : "s"}; } }`);
    wb.emit(wb.popIndent, "}");
    return { code: wb.toString(), numInputs: nargs, numOutputs: 1, hasUniform: uni.length > 0, passes: [{ grid: [gridX, gridY], uniform: uni.length ? uniformsData(uni) : void 0 }] };
  }
  wb.emit("workgroupBarrier();", `for (var kk = 0u; kk < ${BK}u; kk++) {`, wb.pushIndent);
  if (v4) {
    const v4at = (arr, base) => `vec4<f32>(${[0, 1, 2, 3].map((t) => `${arr}[${base} + ${t}u]`).join(', ')})`;
    if (bS) wb.emit(`let b0 = ${v4at('Bs', 'kk * 128u + tx * 4u')};`, `let b1 = ${v4at('Bs', 'kk * 128u + 64u + tx * 4u')};`);
    else wb.emit("let b0 = Bs[kk * 32u + tx];", "let b1 = Bs[kk * 32u + 16u + tx];");
    if (a4) {
      for (let g = 0; g < RM / 4; g++)
        wb.emit(aS ? `let a${g} = ${v4at('As', `kk * ${BM}u + ${64 * g}u + ty * 4u`)};` : `let a${g} = As[kk * ${WA}u + ${16 * g}u + ty];`);
      for (let i = 0; i < RM; i++)
        wb.emit(`{ let a = vec4<f32>(a${i >> 2}[${i & 3}]); acc[${2 * i}] = fma(a, b0, acc[${2 * i}]); acc[${2 * i + 1}] = fma(a, b1, acc[${2 * i + 1}]); }`);
    } else
    for (let i = 0; i < RM; i++)
      wb.emit(`{ let a = vec4<f32>(As[kk * ${AP}u + ty + ${16 * i}u]); acc[${2 * i}] = fma(a, b0, acc[${2 * i}]); acc[${2 * i + 1}] = fma(a, b1, acc[${2 * i + 1}]); }`);
  } else {
    wb.emit(`var a : array<f32, ${RM}>;`, `var b : array<f32, ${RN}>;`);
    for (let i = 0; i < RM; i++) wb.emit(`a[${i}] = As[kk * ${AP}u + ty + ${16 * i}u];`);
    for (let j = 0; j < RN; j++) wb.emit(`b[${j}] = Bs[kk * ${BP}u + tx + ${16 * j}u];`);
    for (let i = 0; i < RM; i++)
      for (let j = 0; j < RN; j++) wb.emit(`acc[${i * RN + j}] = fma(a[${i}], b[${j}], acc[${i * RN + j}]);`);
  }
  wb.emit(wb.popIndent, "}", "workgroupBarrier();", wb.popIndent, "}");
  for (let i = 0; i < RM; i++)
    for (let j = 0; j < RN; j++) {
      const col = v4 ? `${64 * (j >> 2)}u + tx * 4u + ${j & 3}u` : `tx + ${16 * j}u`;
      const av = v4 ? `acc[${2 * i + (j >> 2)}][${j & 3}]` : `acc[${i * RN + j}]`;
      const row = a4 ? `${64 * (i >> 2)}u + ty * 4u + ${i & 3}u` : `ty + ${16 * i}u`;
      wb.emit(`{ let m = tm * ${BM}u + ${row}; let n = tn * ${BN}u + ${col}; if (m < ${uM} && n < ${uN}) { let o = offC + m * ${uN} + n; result[o] = ${epi ? `proE(i32(o), ${av})` : av}; } }`);
    }
  wb.emit(wb.popIndent, "}");
  return { code: wb.toString(), numInputs: nargs, numOutputs: 1, hasUniform: uni.length > 0, passes: [{ grid: [gridX, gridY], uniform: uni.length ? uniformsData(uni) : void 0 }] };
}
