'use strict';

const fs = require('node:fs');
const path = require('node:path');
const UNKNOWN = 0, WHITE = 1, BLACK = 2;

function readPuzzle(text) {
  const lines = text.trimEnd().split(/\r?\n/);
  const [width, height] = lines.shift().trim().split(/\s+/).map(Number);
  const clues = lines.map(line => line.trim().split(/\s+/).map(Number).filter(n => n > 0));
  const rows = Array.from({length: height}, (_, y) =>
    makeLine(Array.from({length: width}, (_, x) => y * width + x), clues[y]));
  const columns = Array.from({length: width}, (_, x) =>
    makeLine(Array.from({length: height}, (_, y) => y * width + x), clues[height + x]));
  return {width, height, rows, columns, lines: [...rows, ...columns]};
}

function makeLine(cells, clues) {
  const tokens = [0];
  for (const length of clues) {
    for (let k = 0; k < length; k++) tokens.push(1);
    tokens.push(0);
  }
  const length = cells.length + 1;
  const slack = length - tokens.length + 1;
  const stride = slack + 1;
  const tableSize = tokens.length * stride;
  return {
    cells, clues, tokens, slack, stride,
    prefix: new Float64Array(tableSize), suffix: new Float64Array(tableSize),
    fill: new Float64Array(length), empty: new Float64Array(length),
    yes: new Float64Array(length), no: new Float64Array(length),
  };
}

// Each valid path spells the clue's runs with a mandatory space after each run.
// The trailing virtual empty cell makes the last run behave like every other run.
function pass(line, incoming, outgoing, fixed, reinforcement, damping) {
  const {cells, tokens, slack, stride, prefix, suffix, yes, no, fill, empty} = line;
  const count = cells.length;
  for (let i = 0; i < count; i++) {
    const cell = cells[i];
    if (fixed[cell]) {
      yes[i] = fixed[cell] === BLACK ? 1 : 0;
      no[i] = 1 - yes[i];
    } else {
      const logOdds = incoming[cell] + reinforcement * (incoming[cell] + outgoing[cell]);
      yes[i] = 1 / (1 + Math.exp(-Math.max(-8, Math.min(8, logOdds))));
      no[i] = 1 - yes[i];
    }
  }
  yes[count] = 0; no[count] = 1;
  for (let j = 0; j < tokens.length; j++) {
    const base = j * stride;
    const weight = tokens[j] ? yes : no;
    for (let t = 0; t <= slack; t++) {
      const i = j + t - 1;
      let value = j ? prefix[base - stride + t] * weight[i] : Number(t === 0);
      if (!tokens[j] && t) value += prefix[base + t - 1] * no[i];
      prefix[base + t] = value;
    }
  }
  if (!prefix[prefix.length - 1]) return false;
  fill.fill(0); empty.fill(0);
  for (let j = tokens.length - 1; j >= 0; j--) {
    const base = j * stride;
    const hasNext = j + 1 < tokens.length;
    const nextFill = tokens[j + 1] === 1;
    const mass = nextFill ? fill : empty;
    const weight = nextFill ? yes : no;
    for (let t = slack; t >= 0; t--) {
      const i = j + t;
      let value = Number(!hasNext && t === slack);
      if (hasNext) {
        const tail = suffix[base + stride + t];
        value += tail * weight[i];
        mass[i] += prefix[base + t] * tail;
      }
      if (!tokens[j] && t < slack) {
        const tail = suffix[base + t + 1];
        value += tail * no[i];
        empty[i] += prefix[base + t] * tail;
      }
      suffix[base + t] = value;
    }
  }
  for (let i = 0; i < count; i++) {
    const cell = cells[i];
    if (fixed[cell]) continue;
    if (empty[i] === 0 || fill[i] === 0) {
      fixed[cell] = fill[i] ? BLACK : WHITE;
    } else {
      const msg = Math.max(-12, Math.min(12, Math.log(fill[i] / empty[i])));
      outgoing[cell] += damping * (msg - outgoing[cell]);
    }
  }
  return true;
}

function matches(line, grid) {
  let run = 0, index = 0;
  for (const cell of line.cells) {
    if (grid[cell] === BLACK) {
      run++;
    } else if (run) {
      if (line.clues[index++] !== run) return false;
      run = 0;
    }
  }
  if (run && line.clues[index++] !== run) return false;
  return index === line.clues.length;
}

// Each line tells the crossing lines how strongly its clues favor either color.
// The damped messages exclude the evidence just received from the crossing line.
function approximate(puzzle, rate, damping) {
  const size = puzzle.width * puzzle.height;
  const rows = new Float64Array(size), columns = new Float64Array(size);
  const fixed = new Uint8Array(size);
  let best;
  for (let iteration = 0; iteration < 250; iteration++) {
    const reinforcement = Math.min(0.4, iteration * rate);
    for (const line of puzzle.rows) pass(line, columns, rows, fixed, reinforcement, damping);
    for (const line of puzzle.columns) pass(line, rows, columns, fixed, reinforcement, damping);
    const grid = Uint8Array.from(fixed, (color, i) => color || (rows[i] + columns[i] > 0 ? BLACK : WHITE));
    const broken = puzzle.lines.filter(line => !matches(line, grid));
    if (!best || broken.length < best.broken.length) {
      const confidence = rows.map((value, i) => Math.abs(value + columns[i]));
      best = {grid, broken, confidence, fixed};
    }
    if (broken.length === 0) break;
  }
  return best;
}

function repair(puzzle, estimate) {
  const {grid, broken, confidence, fixed} = estimate;
  const {width, height} = puzzle;
  const size = grid.length;
  const neutral = new Float64Array(size), rows = new Float64Array(size), columns = new Float64Array(size);
  const preferred = Float64Array.from(grid, color => color === BLACK ? 4 : -4);
  const repairOdds = new Float64Array(size), free = new Uint8Array(size);
  const suspect = new Uint8Array(size), seeds = [];

  // Locate the cells most likely to flip in each inconsistent line when all
  // its proposed colors are weak preferences instead of hard constraints.
  for (const line of broken) {
    pass(line, preferred, repairOdds, free, 0, 1);
    for (const cell of line.cells) {
      suspect[cell] = 1;
      const agreement = (repairOdds[cell] + preferred[cell]) * (grid[cell] === BLACK ? 1 : -1);
      if (agreement < 4.2) seeds.push(cell);
    }
  }

  let nodes = 0, sweeps = 0;
  function exactLine(line, beliefs, board) {
    for (const cell of line.cells) {
      if (board[cell] === UNKNOWN) return pass(line, neutral, beliefs, board, 0, 1);
    }
    return matches(line, board);
  }
  function search(board) {
    if (++nodes > 100) return null;
    let remaining = size + 1;
    for (;;) {
      // Deterministic work per estimate bounds the cost of an unproductive restart.
      if (++sweeps > 320) return null;
      for (const line of puzzle.rows) if (!exactLine(line, rows, board)) return null;
      for (const line of puzzle.columns) if (!exactLine(line, columns, board)) return null;
      let unknown = 0;
      for (const value of board) if (value === UNKNOWN) unknown++;
      if (unknown === 0) return puzzle.rows.every(line => matches(line, board)) ? board : null;
      if (unknown === remaining) break;
      remaining = unknown;
    }
    let chosen = -1, largest = -1;
    for (let cell = 0; cell < size; cell++) {
      if (board[cell] !== UNKNOWN) continue;
      const score = Math.abs(rows[cell] + columns[cell]) + 0.02 * confidence[cell];
      if (score > largest) {
        largest = score;
        chosen = cell;
      }
    }
    for (const value of [grid[chosen], WHITE + BLACK - grid[chosen]]) {
      const child = board.slice();
      child[chosen] = value;
      const result = search(child);
      if (result || nodes >= 100 || sweeps >= 320) return result;
    }
    return null;
  }

  for (const radius of [1, 2, 4, 7, 10, 15]) {
    const board = grid.slice();
    for (const cell of seeds) {
      const x = cell % width, y = Math.floor(cell / width);
      for (let yy = Math.max(0, y - radius); yy <= Math.min(height - 1, y + radius); yy++) {
        for (let xx = Math.max(0, x - radius); xx <= Math.min(width - 1, x + radius); xx++) {
          board[yy * width + xx] = fixed[yy * width + xx];
        }
      }
    }
    nodes = 0;
    const result = search(board);
    if (result || sweeps >= 320) return result;
  }

  for (const threshold of [0.3, 1, 2.5, 4, 6, 9, 13, 22]) {
    const board = Uint8Array.from(grid, (color, cell) => {
      if (fixed[cell]) return fixed[cell];
      if (suspect[cell] || confidence[cell] < threshold) return UNKNOWN;
      return color;
    });
    nodes = 0;
    const result = search(board);
    if (result || sweeps >= 320) return result;
  }
  return null;
}

// Compute the nearest valid line. All arrangements have the same number
// of black cells, so minimizing squared distance maximizes their weight sum.
function makeProjector({cells, clues, slack}) {
  const prefix = new Float64Array(cells.length + 1);
  const score = new Float64Array(slack + 1);
  const offsets = clues.map(() => new Uint8Array(slack + 1));
  return (weights, result) => {
    for (let i = 0; i < cells.length; i++) {
      prefix[i + 1] = prefix[i] + weights[cells[i]];
      result[cells[i]] = 0;
    }
    score.fill(0);
    let first = 0;
    for (let run = 0; run < clues.length; run++) {
      const length = clues[run];
      let highest = -Infinity, best = 0;
      for (let extra = 0; extra <= slack; extra++) {
        const left = first + extra;
        const gain = score[extra] + prefix[left + length] - prefix[left];
        if (gain > highest) {
          highest = gain;
          best = extra;
        }
        score[extra] = highest;
        offsets[run][extra] = best;
      }
      first += length + 1;
    }
    let extra = slack;
    for (let run = clues.length - 1; run >= 0; run--) {
      const length = clues[run];
      first -= length + 1;
      extra = offsets[run][extra];
      for (let j = 0; j < length; j++) result[cells[first + extra + j]] = 1;
    }
  };
}

// Keep two real-valued copies of the board. A row projection always honors
// every row clue, and a column projection honors every column clue. Agreement
// is therefore a complete solution, even when the planted board isn't unique.
function reconcile(puzzle, estimate, steps, warm, beta) {
  const {grid} = estimate, size = grid.length;
  const rowWeights = new Float64Array(size), columnWeights = new Float64Array(size);
  const rows = new Uint8Array(size), columns = new Uint8Array(size);
  const rowProjections = puzzle.rows.map(makeProjector);
  const columnProjections = puzzle.columns.map(makeProjector);
  let state = 1;
  for (let i = 0; i < size; i++) {
    state = Math.imul(1664525, state) + 1013904223 >>> 0;
    const variation = state / 4294967296;
    rowWeights[i] = columnWeights[i] = variation * (1 - 0.9 * warm) + warm * (grid[i] - WHITE);
  }
  for (let step = 0; step < steps; step++) {
    for (const project of rowProjections) project(rowWeights, rows);
    for (const project of columnProjections) project(columnWeights, columns);
    let mismatch = 0;
    for (let i = 0; i < size; i++) {
      const center = rows[i] + columns[i] - (rowWeights[i] + columnWeights[i]) / 2;
      rowWeights[i] += beta * (center - rows[i]);
      columnWeights[i] += beta * (center - columns[i]);
      if (rows[i] !== columns[i]) mismatch++;
    }
    if (!mismatch) return rows.map(cell => cell + WHITE);
  }
  return null;
}

function solve(puzzle) {
  let best;
  for (const [rate, damping, warm, beta, steps] of [[0.003, 0.8, 1, 0.63, 850], [0, 0.85, 0, 0.8, 1950], [0.001, 0.55, 1, 0.82, 1600]]) {
    const estimate = approximate(puzzle, rate, damping);
    if (estimate.broken.length === 0) return estimate.grid;
    const corrected = repair(puzzle, estimate);
    if (corrected) return corrected;
    const consensus = reconcile(puzzle, estimate, steps, warm, beta);
    if (consensus) return consensus;
    if (!best || estimate.broken.length < best.broken.length) best = estimate;
  }
  return best.grid;
}

const input = process.env.MAKEFUN_INPUT_DIR || '/input';
const output = process.env.MAKEFUN_OUTPUT_DIR || '/output';
const entries = fs.readdirSync(input, {withFileTypes: true}).filter(entry => entry.isDirectory());
for (const id of entries.map(entry => entry.name).sort()) {
  const puzzle = readPuzzle(fs.readFileSync(path.join(input, id, 'puzzle.txt'), 'utf8'));
  const grid = solve(puzzle);
  const result = puzzle.rows.map(line => line.cells.map(i => grid[i] === BLACK ? '#' : '.').join(''));
  fs.mkdirSync(path.join(output, id), {recursive: true});
  fs.writeFileSync(path.join(output, id, 'solution.txt'), result.join('\n') + '\n');
}

