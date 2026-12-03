// Solver copyright (c) 2026 The contributors. MIT license, see LICENSE.
const bytes = require('node:fs').readFileSync(__dirname + '/solver.js.br');
const source = require('node:zlib').brotliDecompressSync(bytes);
eval(source.toString('utf8'));
