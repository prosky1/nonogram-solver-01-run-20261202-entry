// Nonogram solver entry (Node 22, plain JavaScript in a .ts file).
// Reads every instance under the input dir (puzzle.txt) and writes a grid to
// the output dir (solution.txt). Copy-mode: the only writes go to the output
// dir; nothing is written to the program's own folder, so a read-only grader
// filesystem is fine. Deterministic: all budgets count line solves (work),
// never the clock; no randomness, no environment-based variation.
//
// Method: exact per-line solving by dynamic programming (forward/backward
// feasibility), propagation to a fixed point, single-cell probing (both values
// tried, contradictions ruled out, agreements adopted), then depth-first
// search branching on a cell of the most constrained line, trying the value
// that most placements of that line prefer first. A puzzle that exhausts its
// work budget is answered with the best partial grid (unknown cells empty),
// which keeps every instance answered in the stated format.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Work budgets, in line solves. Tuned so the whole set stays well inside the
// 60 s wall on a slower grader CPU: the global cap is the hard bound on all
// work spent across both passes. Pass 1 gives every instance a modest budget
// (enough for the small and medium tiers); pass 2 spends what is left on the
// instances still unsolved, so one hard puzzle cannot starve the rest.
const GLOBAL_WORK = 200000;
const PASS1_SMALL = 30000;   // side <= 30
const PASS1_MEDIUM = 100000; // side <= 50
const PASS1_LARGE = 15000;   // side > 50
const PASS2_CAP = 150000;
const PROBE_AT_NODE_MAX_UNKNOWNS = 120;

/** Parse puzzle.txt text into {width, height, rows, cols}. Throws on bad input. */
function parsePuzzle(text) {
  const lines = text.split('\n').map((s) => s.trim()).filter((s) => s.length > 0);
  if (lines.length < 1) throw new Error('empty puzzle');
  const head = lines[0].split(/\s+/).map(Number);
  const width = head[0];
  const height = head[1];
  if (!Number.isInteger(width) || !Number.isInteger(height) || width <= 0 || height <= 0) {
    throw new Error('bad puzzle size');
  }
  if (lines.length < 1 + height + width) throw new Error('puzzle clues truncated');
  const clue = (s) => (s === '0' ? [] : s.split(/\s+/).map(Number));
  const rows = [];
  const cols = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  for (const c of [...rows, ...cols]) {
    for (const v of c) if (!Number.isInteger(v) || v <= 0) throw new Error('bad clue value');
  }
  return { width, height, rows, cols };
}

/** A solver bound to one puzzle, with reusable scratch buffers. */
function makeSolver(puzzle) {
  const W = puzzle.width;
  const H = puzzle.height;
  const maxL = Math.max(W, H);
  let maxK = 1;
  for (const c of [...puzzle.rows, ...puzzle.cols]) if (c.length > maxK) maxK = c.length;

  const emptyBefore = new Int32Array(maxL + 1);
  const filledBefore = new Int32Array(maxL + 1);
  const fwd = new Uint8Array((maxK + 1) * (maxL + 1));
  const bwd = new Uint8Array((maxK + 1) * (maxL + 2));
  const canEmpty = new Uint8Array(maxL);
  const fillMark = new Int32Array(maxL + 1);
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  const fwdC = new Float64Array((maxK + 1) * (maxL + 1));
  const bwdC = new Float64Array((maxK + 1) * (maxL + 2));
  const filledCnt = new Float64Array(maxL);

  /**
   * Solve one line exactly: write into `out` the cells every valid placement
   * agrees on. Returns false when no placement fits (contradiction).
   */
  function solveLine(line, clue, out) {
    const L = line.length;
    const k = clue.length;
    emptyBefore[0] = 0;
    filledBefore[0] = 0;
    for (let i = 0; i < L; i++) {
      emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
      filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
    const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
    const W1 = L + 1;
    const W2 = L + 2;
    // Scratch buffers are reused across calls: clear the region this call
    // reads, including the border cells the DP loops never write (fwd[j][0]
    // for j >= 1, bwd[j][L] for j < k), or stale values corrupt feasibility.
    fwd.fill(0, 0, (k + 1) * W1);
    bwd.fill(0, 0, (k + 1) * W2);
    for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
        const s = i - len;
        if (!ok && s >= 0 && noEmpty(s, i)) {
          if (j === 1) ok = fwd[s] === 1;
          else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
        }
        fwd[base + i] = ok ? 1 : 0;
      }
    }
    if (fwd[k * W1 + L] !== 1) return false;
    const kBase = k * W2;
    for (let i = 0; i <= L; i++) bwd[kBase + i] = noFilled(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
        const e = i + len;
        if (!ok && e <= L && noEmpty(i, e)) {
          if (j === k - 1) ok = bwd[next + e] === 1;
          else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
        }
        bwd[base + i] = ok ? 1 : 0;
      }
    }
    for (let c = 0; c < L; c++) {
      canEmpty[c] = 0;
      if (line[c] === FILLED) continue;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
          canEmpty[c] = 1;
          break;
        }
      }
    }
    fillMark.fill(0, 0, L + 1);
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        if (!noEmpty(s, s + len)) continue;
        const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right = j === k - 1 ? bwd[kBase + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
        if (!right) continue;
        fillMark[s]++;
        fillMark[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += fillMark[c];
      const f = run > 0;
      const e = canEmpty[c] === 1;
      if (!f && !e) return false;
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return true;
  }

  function lineClueOf(cells, offset, stride, len) {
    const out = [];
    let run = 0;
    for (let i = 0; i < len; i++) {
      if (cells[offset + i * stride] === FILLED) run++;
      else if (run > 0) {
        out.push(run);
        run = 0;
      }
    }
    if (run > 0) out.push(run);
    return out;
  }

  function sameClue(a, b) {
    if (a.length !== b.length) return false;
    for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
    return true;
  }

  /** Whether a fully decided grid satisfies every clue. */
  function verify(grid) {
    for (let y = 0; y < H; y++) {
      if (!sameClue(lineClueOf(grid, y * W, 1, W), puzzle.rows[y])) return false;
    }
    for (let x = 0; x < W; x++) {
      if (!sameClue(lineClueOf(grid, x, W, H), puzzle.cols[x])) return false;
    }
    return true;
  }

  /**
   * Propagate exact line solving to a fixed point, starting from the dirty
   * lines (all lines when omitted). Mutates grid. Work counts line solves;
   * exceeding budget stops with status 'stuck'.
   */
  function lineSolve(grid, budget, dirtyRows, dirtyCols) {
    const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
    const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
    let work = 0;
    let more = true;
    while (more) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          rowBuf[x] = grid[y * W + x];
          if (rowBuf[x] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++work > budget) return { status: 'stuck', work };
        if (!solveLine(rowBuf, puzzle.rows[y], rowOut)) return { status: 'contradiction', work };
        for (let x = 0; x < W; x++) {
          if (rowOut[x] !== rowBuf[x]) {
            grid[y * W + x] = rowOut[x];
            colDirty[x] = 1;
            more = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          colBuf[y] = grid[y * W + x];
          if (colBuf[y] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++work > budget) return { status: 'stuck', work };
        if (!solveLine(colBuf, puzzle.cols[x], colOut)) return { status: 'contradiction', work };
        for (let y = 0; y < H; y++) {
          if (colOut[y] !== colBuf[y]) {
            grid[y * W + x] = colOut[y];
            rowDirty[y] = 1;
            more = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === UNKNOWN) return { status: 'stuck', work };
    }
    return { status: verify(grid) ? 'solved' : 'contradiction', work };
  }

  /** Line solving with one cell forced, on a copy. */
  function trial(grid, cell, value, budget) {
    const g = grid.slice();
    g[cell] = value;
    const dr = new Uint8Array(H);
    const dc = new Uint8Array(W);
    dr[(cell / W) | 0] = 1;
    dc[cell % W] = 1;
    const r = lineSolve(g, budget, dr, dc);
    return { grid: g, status: r.status, work: r.work };
  }

  /**
   * Probing: line solving, then every unknown cell tried both ways. A value
   * that contradicts is ruled out, cells both trials agree on are adopted,
   * and passes repeat until nothing moves or the budget runs out.
   */
  function probe(grid, budget) {
    let work = 0;
    let r = lineSolve(grid, budget);
    work += r.work;
    if (r.status !== 'stuck' || work > budget) return { status: r.status, work };
    let moved = true;
    while (moved) {
      moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        const a = trial(grid, cell, FILLED, budget - work);
        work += a.work;
        if (a.status === 'solved') {
          grid.set(a.grid);
          return { status: 'solved', work };
        }
        const b = trial(grid, cell, EMPTY, budget - work);
        work += b.work;
        if (work > budget) return { status: 'stuck', work };
        if (b.status === 'solved' && a.status === 'contradiction') {
          grid.set(b.grid);
          return { status: 'solved', work };
        }
        if (a.status === 'contradiction' && b.status === 'contradiction') {
          return { status: 'contradiction', work };
        }
        let changed = false;
        if (a.status === 'contradiction') {
          grid.set(b.grid);
          changed = true;
        } else if (b.status === 'contradiction') {
          grid.set(a.grid);
          changed = true;
        } else {
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
              grid[i] = a.grid[i];
              changed = true;
            }
          }
          if (changed) {
            r = lineSolve(grid, budget - work);
            work += r.work;
            if (r.status !== 'stuck') return { status: r.status, work };
          }
        }
        if (changed) moved = true;
      }
    }
    return { status: 'stuck', work };
  }

  /** Per-cell fraction of valid placements (of this line alone) that fill it. */
  function fillFractions(line, clue) {
    const L = line.length;
    const k = clue.length;
    const W1 = L + 1;
    const W2 = L + 2;
    emptyBefore[0] = 0;
    filledBefore[0] = 0;
    for (let i = 0; i < L; i++) {
      emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
      filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
    const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
    // Same reused-buffer clearing as solveLine: border cells must start at 0.
    fwdC.fill(0, 0, (k + 1) * W1);
    bwdC.fill(0, 0, (k + 1) * W2);
    for (let i = 0; i <= L; i++) fwdC[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let v = line[i - 1] !== FILLED ? fwdC[base + i - 1] : 0;
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          if (j === 1) v += fwdC[s];
          else if (s >= 1 && line[s - 1] !== FILLED) v += fwdC[prev + s - 1];
        }
        fwdC[base + i] = v;
      }
    }
    const total = fwdC[k * W1 + L];
    const frac = new Float64Array(L);
    if (!(total > 0)) return frac;
    const kBase = k * W2;
    for (let i = 0; i <= L; i++) bwdC[kBase + i] = noFilled(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let v = line[i] !== FILLED ? bwdC[base + i + 1] : 0;
        const e = i + len;
        if (e <= L && noEmpty(i, e)) {
          if (j === k - 1) v += bwdC[next + e];
          else if (e < L && line[e] !== FILLED) v += bwdC[next + e + 1];
        }
        bwdC[base + i] = v;
      }
    }
    filledCnt.fill(0, 0, L);
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        if (!noEmpty(s, s + len)) continue;
        const left = j === 0 ? fwdC[s] : s >= 1 && line[s - 1] !== FILLED ? fwdC[j * W1 + s - 1] : 0;
        if (!(left > 0)) continue;
        const e = s + len;
        const right = j === k - 1 ? bwdC[kBase + e] : e < L && line[e] !== FILLED ? bwdC[(j + 1) * W2 + e + 1] : 0;
        if (!(right > 0)) continue;
        const w = left * right;
        for (let t = s; t < e; t++) filledCnt[t] += w;
      }
    }
    for (let t = 0; t < L; t++) {
      frac[t] = line[t] === FILLED ? 1 : line[t] === EMPTY ? 0 : filledCnt[t] / total;
    }
    return frac;
  }

  /** Branch choice: first unknown cell of the line with fewest unknowns, value by placement fraction. */
  function branchChoice(grid) {
    let best = -1;
    let bestCount = Infinity;
    let bestIsRow = true;
    let bestLine = -1;
    let bestPos = -1;
    for (let y = 0; y < H; y++) {
      let n = 0;
      let first = -1;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = x;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = y * W + first;
        bestIsRow = true;
        bestLine = y;
        bestPos = first;
      }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      let first = -1;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first * W + x;
        bestIsRow = false;
        bestLine = x;
        bestPos = first;
      }
    }
    if (best < 0) return null;
    let frac;
    if (bestIsRow) {
      for (let x = 0; x < W; x++) rowBuf[x] = grid[bestLine * W + x];
      frac = fillFractions(rowBuf, puzzle.rows[bestLine])[bestPos];
    } else {
      for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + bestLine];
      frac = fillFractions(colBuf, puzzle.cols[bestLine])[bestPos];
    }
    return { cell: best, first: frac >= 0.5 ? FILLED : EMPTY };
  }

  function countUnknown(grid) {
    let n = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
    return n;
  }

  /**
   * Depth-first search from a propagated grid. Each node line-solves
   * incrementally; nodes with few unknowns left also probe. Returns a solved
   * grid or null, plus work spent.
   */
  function search(startGrid, budget) {
    let work = 0;
    const stack = [{ grid: startGrid.slice(), dr: null, dc: null }];
    while (stack.length > 0) {
      if (work > budget) return { grid: null, work };
      const node = stack.pop();
      const grid = node.grid;
      let r;
      if (countUnknown(grid) <= PROBE_AT_NODE_MAX_UNKNOWNS) {
        r = probe(grid, budget - work);
      } else {
        r = lineSolve(grid, budget - work, node.dr, node.dc);
      }
      work += r.work;
      if (r.status === 'contradiction') continue;
      if (r.status === 'solved') return { grid, work };
      const b = branchChoice(grid);
      work += 1;
      if (!b) continue;
      const second = b.first === FILLED ? EMPTY : FILLED;
      for (const v of [second, b.first]) {
        const g = grid.slice();
        g[b.cell] = v;
        const dr = new Uint8Array(H);
        const dc = new Uint8Array(W);
        dr[(b.cell / W) | 0] = 1;
        dc[b.cell % W] = 1;
        stack.push({ grid: g, dr, dc });
      }
    }
    return { grid: null, work };
  }

  /**
   * Solve the puzzle within `budget` line solves. Always returns a grid:
   * the solution when found, otherwise the most propagated partial grid.
   */
  function solve(budget) {
    const grid = new Int8Array(W * H);
    let r = probe(grid, budget);
    if (r.status === 'solved') return { grid, solved: true, work: r.work };
    if (r.status === 'contradiction') return { grid, solved: false, work: r.work };
    const s = search(grid, budget - r.work);
    if (s.grid) return { grid: s.grid, solved: true, work: r.work + s.work };
    return { grid, solved: false, work: r.work + s.work };
  }

  return { solve, verify };
}

/** solution.txt text for a grid: '#' filled, '.' anything else. */
function gridText(puzzle, grid) {
  const lines = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) {
      row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    }
    lines.push(row);
  }
  return lines.join('\n') + '\n';
}

function pass1CapFor(puzzle) {
  const side = Math.max(puzzle.width, puzzle.height);
  if (side <= 30) return PASS1_SMALL;
  if (side <= 50) return PASS1_MEDIUM;
  return PASS1_LARGE;
}

function writeSolution(id, text) {
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), text);
}

function main() {
  let ids;
  try {
    ids = readdirSync(INPUT_DIR).filter((n) => /^i\d+$/.test(n)).sort();
  } catch {
    ids = [];
  }
  if (ids.length === 0) {
    ids = Array.from({ length: 10 }, (_, i) => 'i' + String(i + 1).padStart(3, '0'));
  }
  const entries = [];
  for (const id of ids) {
    let puzzle = null;
    try {
      puzzle = parsePuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
    } catch {
      puzzle = null;
    }
    entries.push({ id, puzzle, solved: false });
  }
  // Solve smallest first (deterministic: cell count, then id), so the tiers
  // that probing and search reliably finish are never starved by a large
  // puzzle that may not finish at all. Unreadable instances go last.
  entries.sort((a, b) => {
    const ca = a.puzzle ? a.puzzle.width * a.puzzle.height : Infinity;
    const cb = b.puzzle ? b.puzzle.width * b.puzzle.height : Infinity;
    if (ca !== cb) return ca - cb;
    return a.id < b.id ? -1 : a.id > b.id ? 1 : 0;
  });
  let remaining = GLOBAL_WORK;
  // Pass 1: modest budget per instance; write each answer as soon as it exists.
  for (const e of entries) {
    if (e.puzzle === null) {
      // Unreadable instance: still answer in format with a 1x1 empty grid so
      // the run itself never crashes; scoring will treat it as unanswered.
      writeSolution(e.id, '.\n');
      e.solved = true; // nothing more can be done for it
      continue;
    }
    const budget = Math.max(0, Math.min(pass1CapFor(e.puzzle), remaining));
    const res = makeSolver(e.puzzle).solve(budget);
    remaining -= res.work;
    e.solved = res.solved;
    writeSolution(e.id, gridText(e.puzzle, res.grid));
  }
  // Pass 2: leftover work goes to still-unsolved instances, in order. A
  // re-solve with a larger budget retraces the same deterministic search
  // further, so it can only improve on pass 1.
  for (const e of entries) {
    if (e.solved || e.puzzle === null || remaining <= 0) continue;
    const budget = Math.min(PASS2_CAP, remaining);
    const res = makeSolver(e.puzzle).solve(budget);
    remaining -= res.work;
    if (res.solved) {
      e.solved = true;
      writeSolution(e.id, gridText(e.puzzle, res.grid));
    }
  }
}

main();
