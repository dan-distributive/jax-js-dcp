#!/usr/bin/env node
/**
 * @file    make.js
 *          Build jax-js-dcp.js: the published jax-js package bundle (../jax-js/jax-js.js, @jax-js/jax 0.1.28)
 *          with DCP performance patches applied as exact string replacements, unwrapped to plain CommonJS so a
 *          job can load it with job.requires('./jax-js-dcp'). Each patch must match exactly once, so a new
 *          upstream version fails loudly instead of silently dropping a patch.
 *          Usage: node make.js [--prof] [--declare] [--out path]   --prof adds timing counters in globalThis.__jaxProf;
 *          --declare wraps the result in module.declare again, as the DCP package jax-js.js (published as jax-js@0.1.29)
 * @author  Dan Desjardins (with Claude)
 * @date    2026-12-03
 */
'use strict';
const fs = require('fs');
const path = require('path');
const argv = process.argv.slice(2);
const prof = argv.includes('--prof');
const declare = argv.includes('--declare');
const out = argv.includes('--out') ? argv[argv.indexOf('--out') + 1] : path.join(__dirname, 'jax-js-dcp.js');

let src = fs.readFileSync(path.join(__dirname, '../jax-js/jax-js.js'), 'utf8');
const open = 'module.declare([], function (require, exports, module) {\n';
src = src.slice(src.indexOf(open) + open.length).replace(/\n\}\);\n$/, '\n');

const patches = require('./patches')(prof);
let prelude = '';
for (const p of patches)
{
  if (p.prelude)
  {
    prelude += p.prelude;
    continue;
  }
  const n = src.split(p.find).length - 1;
  if (n !== 1)
    throw new Error(`patch ${p.name}: expected 1 match, found ${n}`);
  src = src.replace(p.find, () => p.replace);
}
const head = `// jax-js-dcp.js: @jax-js/jax 0.1.28 bundle with DCP patches: ${patches.map((p) => p.name).join(', ')}${prof ? ' (+prof)' : ''}\n`;
let body = (prof ? 'globalThis.__jaxProf = globalThis.__jaxProf || {};\n' : '') + prelude + src;
if (declare)
  body = "// Usage: const { jax, optax, loaders } = require('jax-js.js'); then await jax.init() and jax.defaultDevice('webgpu')\n" +
    '// when it is listed. MIT licensed (github.com/ekzhang/jax-js). Patches and measurements: people.distributive.network/dandesjardins/jax-js-webgpu/\n' +
    open + body + '\n});\n';
fs.writeFileSync(out, head + body);
console.log('wrote', out, (fs.statSync(out).size / 1e3).toFixed(0), 'KB,', patches.length, 'patches');
