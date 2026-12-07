#!/usr/bin/env node
/**
 * @file    build.js
 *          Build the `jax-js` DCP package: @jax-js/jax, @jax-js/optax and @jax-js/loaders (versions pinned
 *          in package.json) bundled by esbuild into one CommonJS file, wrapped as a module.declare()
 *          module so a work function can `require('jax-js.js')`. Writes jax-js.js and package.dcp.
 *          Usage: node build.js   (then publish package.dcp with Node 22)
 * @author  Dan Desjardins (with Claude)
 * @date    2026-12-03
 */
'use strict';
const fs = require('fs');
const path = require('path');
const { execFileSync } = require('child_process');

const pin = JSON.parse(fs.readFileSync(path.join(__dirname, 'package.json'), 'utf8')).dependencies;
const version = pin['@jax-js/jax'];
const entry = path.join(__dirname, '.entry.mjs');
const tmp = path.join(__dirname, '.bundle.cjs');
/* ESM entry so esbuild resolves the "import" condition (sentencepiece-buf/model is ESM-only); output stays CJS */
fs.writeFileSync(entry, "import * as jax from '@jax-js/jax';\nimport * as optax from '@jax-js/optax';\n"
  + "import * as loaders from '@jax-js/loaders';\nexport { jax, optax, loaders };\n");
execFileSync('npx', ['--yes', 'esbuild@0.25.0', entry, '--bundle', '--format=cjs', '--platform=neutral',
  '--main-fields=module,main', '--outfile=' + tmp, '--log-level=warning'], { stdio: 'inherit', cwd: __dirname });
const body = fs.readFileSync(tmp, 'utf8');

/* The sandbox has no Node builtins; a bundle that still requires one would fail at load time */
const builtins = body.match(/require\("(fs|path|os|crypto|child_process|worker_threads|url)"\)/g);
if (builtins)
  throw new Error('bundle requires Node builtins: ' + [...new Set(builtins)].join(', '));

const header = `// jax-js.js: @jax-js/jax ${version}, @jax-js/optax ${pin['@jax-js/optax']}, @jax-js/loaders ${pin['@jax-js/loaders']}\n`
  + "// packaged for DCP work functions by build.js. Usage: const { jax, optax, loaders } = require('jax-js.js');\n"
  + "// then await jax.init() and jax.defaultDevice('webgpu') when it is listed. MIT licensed (github.com/ekzhang/jax-js).\n";
fs.writeFileSync(path.join(__dirname, 'jax-js.js'),
  header + 'module.declare([], function (require, exports, module) {\n' + body + '\n});\n');
fs.writeFileSync(path.join(__dirname, 'package.dcp'),
  JSON.stringify({ name: 'jax-js', version, files: { 'jax-js.js': 'jax-js.js' } }, null, 4) + '\n');
fs.unlinkSync(entry); fs.unlinkSync(tmp);
console.log('package.dcp jax-js@' + version, (fs.statSync(path.join(__dirname, 'jax-js.js')).size / 1e3).toFixed(0), 'KB');
