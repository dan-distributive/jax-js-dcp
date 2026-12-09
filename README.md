# jax-js-dcp

[jax-js](https://github.com/ekzhang/jax-js) packaged for [DCP](https://dcp.dev/) work functions, with patches for
speed, memory and correctness on WebGPU and wasm. Published on DCP as the package `jax-js` (current: 0.1.41).

Write-ups: [Fine-tuning an LLM in a web sandbox](https://people.distributive.network/dandesjardins/jax-js-webgpu/)
and [From JAX to JavaScript: a supernova sampler on DCP](https://people.distributive.network/dandesjardins/jax-to-javascript/).

## What the patches do

Measured on an NVIDIA T4, against stock @jax-js/jax 0.1.28:

- Qwen3-0.6B LoRA fine-tune: 176 s to 57 s per 400-step slice, sandbox GPU memory 11.2 GB to 4.3 GB, same loss.
- novamac (a JAX supernova sampler, run through [novamac-dcp](https://github.com/dan-distributive/novamac-dcp)):
  GPU memory per run 8.9 GB to 1.3 GB, results unchanged.
- Correctness: WGSL float literals, Apple-GPU matmul races, hash collisions on large constants, and others; see
  `SPEEDUPS.md`.

Every patch is an exact-match string replacement on the bundled jax-js, so a new upstream version fails the build
loudly instead of dropping a patch. Several have been merged upstream or are open as PRs on jax-js.

## Layout

- `jax-js/build.js`: bundles @jax-js/jax, optax and loaders (versions pinned in `jax-js/package.json`) into one
  CommonJS file, `jax-js/jax-js.js`.
- `jax-js-dcp/patches.js`: the patches, each with a comment saying what it fixes and what it measured.
  `tiled-matmul.inc.js`, `row-reduce.inc.js`, `attention.inc.js`: WGSL kernels the patches install.
- `jax-js-dcp/make.js`: applies the patches and writes `jax-js-dcp/jax-js-dcp.js` (plain CommonJS, for Node and
  `job.requires`), or with `--declare` the DCP package module.
- `jax-js-dcp/SPEEDUPS.md`, `MEMORY-SAVINGS.md`: the measurement log, including what was tried and dropped.

## Building

```sh
cd jax-js && npm install && node build.js        # base bundle
cd ../jax-js-dcp && node make.js                 # jax-js-dcp.js
node make.js --prof                              # with timing counters in globalThis.__jaxProf
```

Publishing a new DCP package version (Node 22):

```sh
mkdir ../jax-js/publish-X.Y.Z
node make.js --declare --out ../jax-js/publish-X.Y.Z/jax-js.js     # always pass --out with --declare
# write publish-X.Y.Z/package.dcp: { "name": "jax-js", "version": "X.Y.Z", "files": { "jax-js.js": "jax-js.js" } }
# then publish package.dcp from that directory
```

In a work function: `const { jax, optax, loaders } = require('jax-js.js'); await jax.init();` then
`jax.defaultDevice('webgpu')` when the worker lists it.

## Licence

MIT (see `LICENSE`). jax-js is MIT licensed by its authors.
