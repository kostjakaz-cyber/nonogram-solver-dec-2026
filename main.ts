"use strict";

const fs = require("node:fs");

function parse(text) {
  const [[width, height], ...clues] = text.trim().split(/\r?\n/).map(s => s.trim().split(/\s+/).map(Number));
  const lines = clues.map((a, k) => {
    const row = k < height, length = row ? width : height, cells = Array.from({
      length: length
    }, (_, i) => row ? k * width + i : i * width + k - height);
    const runs = a.filter(Boolean), base = [];
    let min = 0;
    for (const r of runs) {
      base.push(min);
      min += r + 1;
    }
    const spaces = length + 1 - min, stride = spaces + 1;
    return {
      cells: cells,
      runs: runs,
      base: base,
      stride: stride,
      prefix: new Float64Array(length + 1),
      diff: new Float64Array(length + 1),
      mass: new Float64Array(runs.length * stride),
      gain: new Float64Array(runs.length * stride),
      tail: new Float64Array(stride)
    };
  });
  return {
    width: width,
    height: height,
    lines: lines,
    size: width * height
  };
}

function valid(line, g) {
  let j = 0, run = 0;
  for (const i of line.cells) {
    if (g[i]) run++; else if (run) {
      if (line.runs[j++] !== run) return false;
      run = 0;
    }
  }
  return (!run || line.runs[j++] === run) && j === line.runs.length;
}

// Enumerate possible starts of each black run. Prefix and suffix weights give
// the posterior mass of every start; a difference array totals them per cell.
function pass(line, incoming, out, bias, reinforce, damping) {
  const {cells: cells, runs: runs, base: base, stride: stride, prefix: prefix, diff: diff, mass: mass, gain: gain, tail: tail} = line;
  for (let i = 0; i < cells.length; i++) {
    const p = cells[i], w = incoming[p] + reinforce * (incoming[p] + out[p]) + bias[p];
    prefix[i + 1] = prefix[i] + Math.max(-8, Math.min(8, w));
  }
  let total = 1;
  for (let k = 0; k < runs.length; k++) {
    const slot = k * stride;
    let cumulative = k ? 0 : 1;
    total = 0;
    for (let j = 0; j < stride; j++) {
      if (k) cumulative += mass[slot - stride + j];
      const left = base[k] + j;
      gain[slot + j] = Math.exp(prefix[left + runs[k]] - prefix[left]);
      total += mass[slot + j] = cumulative * gain[slot + j];
    }
  }
  tail.fill(1);
  diff.fill(0);
  for (let k = runs.length - 1; k >= 0; k--) {
    const slot = k * stride;
    let sum = 0;
    for (let j = stride - 1; j >= 0; j--) {
      const left = base[k] + j;
      const marginal = mass[slot + j] * tail[j] / total;
      diff[left] += marginal;
      diff[left + runs[k]] -= marginal;
      sum += gain[slot + j] * tail[j];
      tail[j] = sum;
    }
  }
  let black = 0;
  for (let i = 0; i < cells.length; i++) {
    const p = cells[i];
    black += diff[i];
    const msg = Math.log(Math.max(1e-15, black) / Math.max(1e-15, 1 - black)) - (prefix[i + 1] - prefix[i]);
    out[p] += damping * (Math.max(-12, Math.min(12, msg)) - out[p]);
  }
}

function run(p, bias, config, start) {
  const {size: size, lines: lines, height: height} = p, a = start ? start.a.slice() : new Float64Array(size), b = start ? start.b.slice() : new Float64Array(size);
  let best;
  const grid = new Uint8Array(size);
  for (let iter = 0; iter < config.steps; iter++) {
    const alpha = Math.min(config.limit ?? .4, iter * config.rate);
    for (let l = 0; l < lines.length; l++) pass(lines[l], l < height ? b : a, l < height ? a : b, bias, alpha, config.damping);
    if (iter % 3 && iter + 1 < config.steps) continue;
    for (let i = 0; i < size; i++) grid[i] = +(a[i] + b[i] + bias[i] > 0);
    const broken = lines.filter(l => !valid(l, grid));
    if (!best || broken.length < best.broken.length) best = {
      grid: grid.slice(),
      broken: broken,
      a: a.slice(),
      b: b.slice()
    };
    if (!broken.length) break;
  }
  return best;
}

// Project the real-valued grid onto the valid patterns of a single line.
// The same run offsets used for posterior probabilities also support
// maximum-weight placement, with one predecessor per run and position.
function project(line, weights, grid) {
  const {cells: cells, runs: runs, stride: stride, base: base, prefix: prefix, tail: tail, gain: gain} = line;
  for (let i = 0; i < cells.length; i++) {
    prefix[i + 1] = prefix[i] + weights[cells[i]];
    grid[cells[i]] = 0;
  }
  tail.fill(0);
  for (let k = 0; k < runs.length; k++) {
    let high = -Infinity, best = 0;
    for (let j = 0; j < stride; j++) {
      const left = base[k] + j, v = tail[j] + prefix[left + runs[k]] - prefix[left];
      if (v > high) {
        high = v;
        best = j;
      }
      tail[j] = high;
      gain[k * stride + j] = best;
    }
  }
  let j = stride - 1;
  for (let k = runs.length - 1; k >= 0; k--) {
    j = gain[k * stride + j];
    const first = base[k] + j;
    for (let t = 0; t < runs[k]; t++) grid[cells[first + t]] = 1;
  }
}

function consensus(p, initial, steps, beta, asyncUpdate, seed = 1) {
  const a = Float64Array.from({
    length: p.size
  }, (_, i) => {
    seed = Math.imul(seed, 1664525) + 1013904223 >>> 0;
    return initial ? initial[i] + seed / 4294967296 * .1 : seed / 4294967296;
  });
  const b = a.slice(), rows = new Uint8Array(p.size), cols = rows.slice();
  for (let s = 0; s < steps; s++) {
    for (let k = 0; k < p.lines.length; k++) project(p.lines[k], k < p.height ? a : b, k < p.height ? rows : cols);
    let bad = 0;
    for (let i = 0; i < p.size; i++) {
      const mean = (a[i] + b[i]) / 2, change = beta * (cols[i] - mean);
      a[i] += change;
      b[i] += beta * (rows[i] - mean - asyncUpdate * change / 2);
      bad += rows[i] !== cols[i];
    }
    if (!bad) return rows;
  }
}

// Near a complete solution, try repairs that move at most two cells in a
// defective line. Recheck the crossing lines recursively after every edit.
function mend(p, start, limit) {
  const grid = start.slice(), locked = new Uint8Array(p.size);
  function visit(depth) {
    const line = p.lines.find(l => !valid(l, grid));
    if (!line) return grid;
    if (depth > 10 || --limit < 0) return;
    const cells = line.cells;
    for (let x = 0; x < cells.length && limit > 0; x++) {
      const i = cells[x];
      if (locked[i]) continue;
      grid[i] ^= 1;
      locked[i] = 1;
      for (let k = x; k < cells.length && limit > 0; k++) {
        const j = cells[k], two = k !== x;
        if (two) {
          if (locked[j]) continue;
          grid[j] ^= 1;
          locked[j] = 1;
        }
        if (valid(line, grid) && visit(depth + 1)) return grid;
        if (two) {
          grid[j] ^= 1;
          locked[j] = 0;
        }
      }
      grid[i] ^= 1;
      locked[i] = 0;
    }
  }
  return visit(0);
}

function* search(p, best, zero) {
  let states = [ {
    e: best,
    bias: zero,
    tried: new Set,
    count: 0
  } ];
  let seed = 5;
  function random() {
    seed = Math.imul(seed, 1664525) + 1013904223 >>> 0;
    return seed / 4294967296;
  }
  for (let k = 0; best.broken.length; k++) {
    const state = states[0], e = state.e;
    const pressure = new Float64Array(p.size), flag = new Uint8Array(p.size);
    const field = Float64Array.from(e.grid, x => x ? 4 : -4);
    for (const l of e.broken) {
      const out = new Float64Array(p.size);
      pass(l, field, out, zero, 0, 1);
      for (const i of l.cells) {
        const s = e.grid[i] ? 1 : -1;
        pressure[i] += 1 / (1 + Math.exp((out[i] + field[i]) * s));
        flag[i]++;
      }
    }
    let highest = -1, chosen = -1;
    for (let i = 0; i < p.size; i++) if (flag[i] && !state.tried.has(i) && !state.bias[i]) {
      const v = (pressure[i] + .002) * (.5 + random()) * (flag[i] === 2 ? 1.5 : 1);
      if (v > highest) {
        chosen = i;
        highest = v;
      }
    }
    if (chosen < 0) break;
    state.tried.add(chosen);
    state.count++;
    const bias = state.bias.slice();
    bias[chosen] = (e.grid[chosen] ? -1 : 1) * 12;
    const r = run(p, bias, {
      steps: 95,
      rate: .002,
      damping: .8
    }, k % 3 ? e : undefined);
    if (!r.broken.length) return r.grid;
    if (r.broken.length < best.broken.length) {
      best = r;
      if (r.broken.length <= 9) {
        const solution = consensus(p, r.grid, 1300, .65, 0);
        if (solution) return solution;
      }
    }
    states.push({
      e: r,
      bias: bias,
      tried: new Set,
      count: 0
    });
    states.sort((a, b) => a.e.broken.length - b.e.broken.length + 4 * (a.count - b.count));
    states.length = Math.min(9, states.length);
    yield;
  }
  return best.grid;
}

// Give all puzzles a short attempt before sharing the remaining work among
// the unfinished boards. Scheduling by iterations keeps runs reproducible.
const input = process.env.MAKEFUN_INPUT_DIR || "/input", output = process.env.MAKEFUN_OUTPUT_DIR || "/output";

const jobs = [];

for (const id of fs.readdirSync(input).sort()) {
  const p = parse(fs.readFileSync(input + "/" + id + "/puzzle.txt", "utf8"));
  const zero = new Float64Array(p.size), e = run(p, zero, {
    steps: 250,
    rate: .003,
    damping: .73
  });
  let answer = e.broken.length ? consensus(p, e.grid, 850, .65, 0) || consensus(p, null, 2100, .8, 1) : e.grid;
  if (!answer) answer = consensus(p, null, 1500, .5, 1);
  for (const [steps, damping, limit] of [ [ 260, 1, .4 ], [ 400, .9, .2 ] ]) {
    if (answer) break;
    const alt = run(p, zero, {
      steps: steps,
      rate: .001,
      damping: damping,
      limit: limit
    });
    answer = alt.broken.length ? alt.broken.length <= 9 && mend(p, alt.grid, 250) || consensus(p, alt.grid, 1400, .65, 0) : alt.grid;
  }
  jobs.push({
    id: id,
    p: p,
    e: e,
    answer: answer,
    iterator: search(p, e, zero)
  });
}

for (let budget = 0; budget < 100; ) {
  let progressed = false;
  for (const j of jobs) if (!j.answer && budget < 100) {
    const step = j.iterator.next();
    budget++;
    progressed = true;
    if (step.done) j.answer = step.value || j.e.grid;
  }
  if (!progressed) break;
}

for (const {id: id, p: p, e: e, answer: answer} of jobs) {
  const grid = answer || e.grid, dir = output + "/" + id;
  fs.mkdirSync(dir, {
    recursive: true
  });
  fs.writeFileSync(dir + "/solution.txt", p.lines.slice(0, p.height).map(l => l.cells.map(i => grid[i] ? "#" : ".").join("")).join("\n") + "\n");
}
