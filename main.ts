import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// Nonogram solver v2 (own implementation, written for maximization task).
// Exact line DP with placement counting, dirty-queue propagation,
// min-placement line branching (placement branching when few placements,
// else cell branching by fill fraction), selective line probing near the
// root, deterministic work budgeting (DP cells, never the clock).

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

function parsePuzzle(text) {
  const lines = text.split('\n').map((s) => s.trim()).filter((s) => s.length > 0);
  const head = lines[0].split(/\s+/).map(Number);
  const width = head[0];
  const height = head[1];
  const clue = (s) => (s === '0' ? [] : s.split(/\s+/).map(Number));
  const rows = [];
  const cols = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

const COUNT_CAP = 1e12;

function makeSolver(puzzle) {
  const W = puzzle.width;
  const H = puzzle.height;
  const maxL = Math.max(W, H);
  let maxK = 1;
  for (const c of [...puzzle.rows, ...puzzle.cols]) if (c.length > maxK) maxK = c.length;

  // Scratch buffers.
  const emptyBefore = new Int32Array(maxL + 1);
  const filledBefore = new Int32Array(maxL + 1);
  const fwd = new Float64Array((maxK + 1) * (maxL + 1));
  const bwd = new Float64Array((maxK + 1) * (maxL + 2));
  const canEmpty = new Uint8Array(maxL);
  const fillCnt = new Float64Array(maxL);
  const lineBuf = new Int8Array(maxL);
  const lineOut = new Int8Array(maxL);
  const fwdB = new Uint8Array((maxK + 1) * (maxL + 1));
  const bwdB = new Uint8Array((maxK + 1) * (maxL + 2));
  const fillMark = new Int32Array(maxL + 1);

  // Work accounting in DP cells.
  let work = 0;

  /**
   * Analyze one line: fill `out` with forced cells, return placement count
   * (0 = contradiction). Also fills fillCnt with per-cell filled counts
   * (number of placements filling the cell), for branching heuristics.
   */
  function analyzeLine(line, clue, out) {
    const L = line.length;
    const k = clue.length;
    work += (k + 1) * (L + 1) * 2;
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
    fwd.fill(0, 0, (k + 1) * W1);
    bwd.fill(0, 0, (k + 1) * W2);
    for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let v = line[i - 1] !== FILLED ? fwd[base + i - 1] : 0;
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          if (j === 1) v += fwd[s];
          else if (s >= 1 && line[s - 1] !== FILLED) v += fwd[prev + s - 1];
        }
        fwd[base + i] = v > COUNT_CAP ? COUNT_CAP : v;
      }
    }
    const total = fwd[k * W1 + L];
    if (!(total > 0)) return 0;
    const kBase = k * W2;
    for (let i = 0; i <= L; i++) bwd[kBase + i] = noFilled(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let v = line[i] !== FILLED ? bwd[base + i + 1] : 0;
        const e = i + len;
        if (e <= L && noEmpty(i, e)) {
          if (j === k - 1) v += bwd[next + e];
          else if (e < L && line[e] !== FILLED) v += bwd[next + e + 1];
        }
        bwd[base + i] = v > COUNT_CAP ? COUNT_CAP : v;
      }
    }
    for (let c = 0; c < L; c++) {
      canEmpty[c] = 0;
      if (line[c] === FILLED) continue;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] > 0 && bwd[j * W2 + c + 1] > 0) {
          canEmpty[c] = 1;
          break;
        }
      }
    }
    fillCnt.fill(0, 0, L);
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        if (!noEmpty(s, s + len)) continue;
        const left = j === 0 ? fwd[s] : s >= 1 && line[s - 1] !== FILLED ? fwd[j * W1 + s - 1] : 0;
        if (!(left > 0)) continue;
        const e = s + len;
        const right = j === k - 1 ? bwd[kBase + e] : e < L && line[e] !== FILLED ? bwd[(j + 1) * W2 + e + 1] : 0;
        if (!(right > 0)) continue;
        const wgt = left * right;
        for (let t = s; t < e; t++) fillCnt[t] += wgt;
      }
    }
    for (let c = 0; c < L; c++) {
      const f = fillCnt[c] > 0;
      const e = canEmpty[c] === 1;
      if (!f && !e) return 0;
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return total;
  }

  /**
   * Boolean line analysis: forced cells only, no counting. Returns false on
   * contradiction. Cheaper than analyzeLine; used in propagation/probing.
   */
  function analyzeLineBool(line, clue, out) {
    const L = line.length;
    const k = clue.length;
    work += (k + 1) * (L + 1);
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
    fwdB.fill(0, 0, (k + 1) * W1);
    bwdB.fill(0, 0, (k + 1) * W2);
    for (let i = 0; i <= L; i++) fwdB[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let ok = fwdB[base + i - 1] === 1 && line[i - 1] !== FILLED;
        const s = i - len;
        if (!ok && s >= 0 && noEmpty(s, i)) {
          if (j === 1) ok = fwdB[s] === 1;
          else ok = s >= 1 && line[s - 1] !== FILLED && fwdB[prev + s - 1] === 1;
        }
        fwdB[base + i] = ok ? 1 : 0;
      }
    }
    if (fwdB[k * W1 + L] !== 1) return false;
    const kBase = k * W2;
    for (let i = 0; i <= L; i++) bwdB[kBase + i] = noFilled(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let ok = line[i] !== FILLED && bwdB[base + i + 1] === 1;
        const e = i + len;
        if (!ok && e <= L && noEmpty(i, e)) {
          if (j === k - 1) ok = bwdB[next + e] === 1;
          else ok = e < L && line[e] !== FILLED && bwdB[next + e + 1] === 1;
        }
        bwdB[base + i] = ok ? 1 : 0;
      }
    }
    for (let c = 0; c < L; c++) {
      canEmpty[c] = 0;
      if (line[c] === FILLED) continue;
      for (let j = 0; j <= k; j++) {
        if (fwdB[j * W1 + c] === 1 && bwdB[j * W2 + c + 1] === 1) {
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
        const left = j === 0 ? fwdB[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwdB[j * W1 + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right = j === k - 1 ? bwdB[kBase + e] === 1 : e < L && line[e] !== FILLED && bwdB[(j + 1) * W2 + e + 1] === 1;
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

  /** Enumerate up to `limit` placements of a line as Int8Array(L) each. */
  function enumeratePlacements(line, clue, limit) {
    const L = line.length;
    const k = clue.length;
    const results = [];
    const cur = new Int8Array(L);
    // suffix min length for blocks j..k-1
    const sufMin = new Int32Array(k + 1);
    for (let j = k - 1; j >= 0; j--) sufMin[j] = sufMin[j + 1] + clue[j] + (j < k - 1 ? 1 : 0);
    function rec(j, pos) {
      if (results.length >= limit) return;
      if (j === k) {
        for (let i = pos; i < L; i++) {
          if (line[i] === FILLED) return;
          cur[i] = EMPTY;
        }
        results.push(cur.slice());
        return;
      }
      const len = clue[j];
      const latest = L - sufMin[j];
      for (let s = pos; s <= latest; s++) {
        // cells pos..s-1 empty, block at s..s+len-1
        let ok = true;
        for (let i = pos; i < s; i++) if (line[i] === FILLED) { ok = false; break; }
        if (!ok) break; // further s only worse for this gap? filled at i blocks any later start too
        for (let i = s; i < s + len; i++) if (line[i] === EMPTY) { ok = false; break; }
        if (ok && s + len < L && line[s + len] === FILLED) ok = false;
        if (!ok) continue;
        for (let i = pos; i < s; i++) cur[i] = EMPTY;
        for (let i = s; i < s + len; i++) cur[i] = FILLED;
        const next = s + len < L ? s + len + 1 : s + len;
        if (s + len < L) cur[s + len] = EMPTY;
        rec(j + 1, next);
        if (results.length >= limit) return;
      }
    }
    rec(0, 0);
    return results;
  }

  function lineClueOf(cells, offset, stride, len) {
    const out = [];
    let run = 0;
    for (let i = 0; i < len; i++) {
      if (cells[offset + i * stride] === FILLED) run++;
      else if (run > 0) { out.push(run); run = 0; }
    }
    if (run > 0) out.push(run);
    return out;
  }

  function sameClue(a, b) {
    if (a.length !== b.length) return false;
    for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
    return true;
  }

  function verify(grid) {
    for (let y = 0; y < H; y++) if (!sameClue(lineClueOf(grid, y * W, 1, W), puzzle.rows[y])) return false;
    for (let x = 0; x < W; x++) if (!sameClue(lineClueOf(grid, x, W, H), puzzle.cols[x])) return false;
    return true;
  }

  function countUnknown(grid) {
    let n = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
    return n;
  }

  /**
   * Propagate line solving to fixed point using a dirty-line queue.
   * Mutates grid. Returns 'solved' | 'stuck' | 'contradiction' | 'budget'.
   * dirtyRows/dirtyCols: Uint8Array seeds (null = all).
   */
  function propagate(grid, budgetEnd, dirtyRows, dirtyCols) {
    const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
    const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
    let more = true;
    while (more) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          lineBuf[x] = grid[y * W + x];
          if (lineBuf[x] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (work > budgetEnd) return 'budget';
        if (!analyzeLineBool(lineBuf.subarray(0, W), puzzle.rows[y], lineOut)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (lineOut[x] !== lineBuf[x]) {
            grid[y * W + x] = lineOut[x];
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
          lineBuf[y] = grid[y * W + x];
          if (lineBuf[y] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (work > budgetEnd) return 'budget';
        if (!analyzeLineBool(lineBuf.subarray(0, H), puzzle.cols[x], lineOut)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (lineOut[y] !== lineBuf[y]) {
            grid[y * W + x] = lineOut[y];
            rowDirty[y] = 1;
            more = true;
          }
        }
      }
    }
    return countUnknown(grid) === 0 ? (verify(grid) ? 'solved' : 'contradiction') : 'stuck';
  }

  /**
   * Pick the branching line: fewest placements (>1). Returns
   * {isRow, idx, count, placements|null, cell, firstValue} info.
   * placements enumerated when count <= placementMax.
   */
  function pickBranch(grid, placementMax) {
    let best = null;
    // Rows
    for (let y = 0; y < H; y++) {
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        lineBuf[x] = grid[y * W + x];
        if (lineBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      const cnt = analyzeLine(lineBuf.subarray(0, W), puzzle.rows[y], lineOut);
      if (cnt === 0) return { contradiction: true };
      if (best === null || cnt < best.count) {
        // choose cell with fraction closest to 0.5 among unknowns
        let cellPos = -1;
        let cellFrac = 0;
        let cellDist = Infinity;
        for (let x = 0; x < W; x++) {
          if (lineBuf[x] !== UNKNOWN) continue;
          const frac = fillCnt[x] / cnt;
          const dist = Math.abs(frac - 0.5);
          if (dist < cellDist) { cellDist = dist; cellPos = x; cellFrac = frac; }
        }
        best = { isRow: true, idx: y, count: cnt, cell: y * W + cellPos, frac: cellFrac, line: lineBuf.slice(0, W) };
        if (cnt === 2) break;
      }
    }
    if (best !== null && best.count === 2) return best;
    for (let x = 0; x < W; x++) {
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        lineBuf[y] = grid[y * W + x];
        if (lineBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      const cnt = analyzeLine(lineBuf.subarray(0, H), puzzle.cols[x], lineOut);
      if (cnt === 0) return { contradiction: true };
      if (best === null || cnt < best.count) {
        let cellPos = -1;
        let cellFrac = 0;
        let cellDist = Infinity;
        for (let y = 0; y < H; y++) {
          if (lineBuf[y] !== UNKNOWN) continue;
          const frac = fillCnt[y] / cnt;
          const dist = Math.abs(frac - 0.5);
          if (dist < cellDist) { cellDist = dist; cellPos = y; cellFrac = frac; }
        }
        best = { isRow: false, idx: x, count: cnt, cell: cellPos * W + x, frac: cellFrac, line: lineBuf.slice(0, H) };
        if (cnt === 2) break;
      }
    }
    if (best && best.count <= placementMax) {
      const clue = best.isRow ? puzzle.rows[best.idx] : puzzle.cols[best.idx];
      best.placements = enumeratePlacements(best.line, clue, placementMax);
    }
    return best;
  }

  function applyLine(grid, isRow, idx, placement) {
    if (isRow) {
      for (let x = 0; x < W; x++) grid[idx * W + x] = placement[x];
    } else {
      for (let y = 0; y < H; y++) grid[y * W + idx] = placement[y];
    }
  }

  function dirtyForLine(isRow, idx) {
    const dr = new Uint8Array(H);
    const dc = new Uint8Array(W);
    if (isRow) { dr[idx] = 1; dc.fill(1); } else { dc[idx] = 1; dr.fill(1); }
    return { dr, dc };
  }

  function dirtyForCell(cell) {
    const dr = new Uint8Array(H);
    const dc = new Uint8Array(W);
    dr[(cell / W) | 0] = 1;
    dc[cell % W] = 1;
    return { dr, dc };
  }

  /**
   * Line probing: for the min-placement line, try each placement with
   * propagation; adopt agreements among survivors; if exactly one survives,
   * adopt it. Returns status after probing (mutates grid).
   */
  function lineProbe(grid, budgetEnd, placementMax) {
    const b = pickBranch(grid, placementMax);
    if (!b) return 'stuck';
    if (b.contradiction) return 'contradiction';
    if (!b.placements || b.placements.length === 0) return 'stuck';
    const survivors = [];
    for (const p of b.placements) {
      if (work > budgetEnd) return 'budget';
      const g = grid.slice();
      applyLine(g, b.isRow, b.idx, p);
      const d = dirtyForLine(b.isRow, b.idx);
      const st = propagate(g, budgetEnd, d.dr, d.dc);
      if (st === 'solved') { grid.set(g); return 'solved'; }
      if (st === 'budget') return 'budget';
      if (st !== 'contradiction') survivors.push(g);
    }
    if (survivors.length === 0) return 'contradiction';
    if (survivors.length === 1) {
      grid.set(survivors[0]);
      return countUnknown(grid) === 0 ? 'solved' : 'stuck';
    }
    let changed = false;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const v = survivors[0][i];
      if (v === UNKNOWN) continue;
      let agree = true;
      for (let s = 1; s < survivors.length; s++) {
        if (survivors[s][i] !== v) { agree = false; break; }
      }
      if (agree) { grid[i] = v; changed = true; }
    }
    if (changed) {
      const st = propagate(grid, budgetEnd, null, null);
      return st;
    }
    return 'stuck';
  }

  /**
   * DFS search. Node: propagate; optionally line-probe when shallow or few
   * unknowns; branch on min-placement line (placements or cell).
   * Returns solved grid or null.
   */
  function search(startGrid, budgetEnd, opts) {
    const { placementMax, probeDepth, probeUnknownMax } = opts;
    let nodes = 0;
    const stack = [{ grid: startGrid.slice(), dr: null, dc: null, depth: 0 }];
    while (stack.length > 0) {
      if (work > budgetEnd) return { grid: null, nodes };
      const node = stack.pop();
      nodes++;
      const grid = node.grid;
      let st = propagate(grid, budgetEnd, node.dr, node.dc);
      if (st === 'budget') return { grid: null, nodes };
      if (st === 'contradiction') continue;
      if (st === 'solved') return { grid, nodes };
      // Selective probing: shallow depth or nearly done.
      if (node.depth <= probeDepth || countUnknown(grid) <= probeUnknownMax) {
        st = lineProbe(grid, budgetEnd, placementMax);
        if (st === 'budget') return { grid: null, nodes };
        if (st === 'contradiction') continue;
        if (st === 'solved') return { grid, nodes };
        st = propagate(grid, budgetEnd, null, null);
        if (st === 'budget') return { grid: null, nodes };
        if (st === 'contradiction') continue;
        if (st === 'solved') return { grid, nodes };
      }
      const b = pickBranch(grid, placementMax);
      if (!b) continue;
      if (b.contradiction) continue;
      if (b.placements && b.placements.length > 1) {
        // Push in reverse so first placement is explored first.
        for (let i = b.placements.length - 1; i >= 0; i--) {
          const g = grid.slice();
          applyLine(g, b.isRow, b.idx, b.placements[i]);
          const d = dirtyForLine(b.isRow, b.idx);
          stack.push({ grid: g, dr: d.dr, dc: d.dc, depth: node.depth + 1 });
        }
      } else {
        const first = b.frac >= 0.5 ? FILLED : EMPTY;
        const second = first === FILLED ? EMPTY : FILLED;
        for (const v of [second, first]) {
          const g = grid.slice();
          g[b.cell] = v;
          const d = dirtyForCell(b.cell);
          stack.push({ grid: g, dr: d.dr, dc: d.dc, depth: node.depth + 1 });
        }
      }
    }
    return { grid: null, nodes };
  }

  /** Propagate with one cell forced, on a copy. */
  function trial(grid, cell, value, budgetEnd) {
    const g = grid.slice();
    g[cell] = value;
    const d = dirtyForCell(cell);
    const st = propagate(g, budgetEnd, d.dr, d.dc);
    return { grid: g, status: st };
  }

  /**
   * Full cell probing (v1-style): every unknown cell tried both ways;
   * contradictions ruled out, agreements adopted, passes repeat.
   * Mutates grid. Returns status.
   */
  function probeAll(grid, budgetEnd) {
    let st = propagate(grid, budgetEnd, null, null);
    if (st !== 'stuck') return st;
    let moved = true;
    while (moved) {
      moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        if (work > budgetEnd) return 'budget';
        const a = trial(grid, cell, FILLED, budgetEnd);
        if (a.status === 'solved') { grid.set(a.grid); return 'solved'; }
        if (a.status === 'budget') return 'budget';
        const b = trial(grid, cell, EMPTY, budgetEnd);
        if (b.status === 'budget') return 'budget';
        if (b.status === 'solved' && a.status === 'contradiction') { grid.set(b.grid); return 'solved'; }
        if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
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
            st = propagate(grid, budgetEnd, null, null);
            if (st !== 'stuck') return st;
          }
        }
        if (changed) moved = true;
      }
    }
    return 'stuck';
  }

  /**
   * DFS with probing at nodes with few unknowns (v1-style search, my
   * branch choice: min-placement line, fraction-closest-to-0.5 cell).
   */
  function searchProbe(startGrid, budgetEnd, probeUnknownMax) {
    let nodes = 0;
    const stack = [{ grid: startGrid.slice(), dr: null, dc: null }];
    while (stack.length > 0) {
      if (work > budgetEnd) return { grid: null, nodes };
      const node = stack.pop();
      nodes++;
      const grid = node.grid;
      let st;
      if (countUnknown(grid) <= probeUnknownMax) {
        st = probeAll(grid, budgetEnd);
      } else {
        st = propagate(grid, budgetEnd, node.dr, node.dc);
      }
      if (st === 'budget') return { grid: null, nodes };
      if (st === 'contradiction') continue;
      if (st === 'solved') return { grid, nodes };
      const b = pickBranch(grid, 0);
      if (!b || b.contradiction) continue;
      const first = b.frac >= 0.5 ? FILLED : EMPTY;
      const second = first === FILLED ? EMPTY : FILLED;
      for (const v of [second, first]) {
        const g = grid.slice();
        g[b.cell] = v;
        const d = dirtyForCell(b.cell);
        stack.push({ grid: g, dr: d.dr, dc: d.dc });
      }
    }
    return { grid: null, nodes };
  }

  /**
   * Solve within `budget` DP-cell work units (absolute work counter start
   * at 0 per solver instance). Always returns a grid.
   */
  function solve(budget, opts = {}) {
    work = 0;
    const placementMax = opts.placementMax ?? 24;
    const probeDepth = opts.probeDepth ?? 2;
    const probeUnknownMax = opts.probeUnknownMax ?? 200;
    const grid = new Int8Array(W * H);
    let st = propagate(grid, budget, null, null);
    if (st === 'solved') return { grid, solved: true, work, nodes: 0 };
    if (st === 'contradiction' || st === 'budget') return { grid, solved: false, work, nodes: 0 };
    // Root line probing rounds.
    for (let round = 0; round < (opts.rootProbeRounds ?? 3); round++) {
      const before = countUnknown(grid);
      st = lineProbe(grid, budget, placementMax);
      if (st === 'solved') return { grid, solved: true, work, nodes: 0 };
      if (st === 'contradiction' || st === 'budget') return { grid, solved: false, work, nodes: 0 };
      st = propagate(grid, budget, null, null);
      if (st === 'solved') return { grid, solved: true, work, nodes: 0 };
      if (st !== 'stuck') return { grid, solved: false, work, nodes: 0 };
      if (countUnknown(grid) === before) break;
    }
    const s = search(grid, budget, { placementMax, probeDepth, probeUnknownMax });
    if (s.grid) return { grid: s.grid, solved: true, work, nodes: s.nodes };
    return { grid, solved: false, work, nodes: s.nodes };
  }

  /** v1-strategy solve: full probing at root, then probing DFS. */
  function solve2(budget, opts = {}) {
    work = 0;
    const grid = new Int8Array(W * H);
    const st = probeAll(grid, budget);
    if (st === 'solved') return { grid, solved: true, work, nodes: 0 };
    if (st !== 'stuck') return { grid, solved: false, work, nodes: 0 };
    const s = searchProbe(grid, budget, opts.probeUnknownMax ?? 120);
    if (s.grid) return { grid: s.grid, solved: true, work, nodes: s.nodes };
    return { grid, solved: false, work, nodes: s.nodes };
  }

  /**
   * Projection: for every line compute per-cell fill fractions (counting DP).
   * Returns {rowFrac: Float64Array(H*W), colFrac: Float64Array(H*W)} or null
   * on contradiction.
   */
  function projections(grid) {
    const rowFrac = new Float64Array(W * H);
    const colFrac = new Float64Array(W * H);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) lineBuf[x] = grid[y * W + x];
      const cnt = analyzeLine(lineBuf.subarray(0, W), puzzle.rows[y], lineOut);
      if (cnt === 0) return null;
      for (let x = 0; x < W; x++) {
        rowFrac[y * W + x] = lineBuf[x] === FILLED ? 1 : lineBuf[x] === EMPTY ? 0 : fillCnt[x] / cnt;
      }
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) lineBuf[y] = grid[y * W + x];
      const cnt = analyzeLine(lineBuf.subarray(0, H), puzzle.cols[x], lineOut);
      if (cnt === 0) return null;
      for (let y = 0; y < H; y++) {
        colFrac[y * W + x] = lineBuf[y] === FILLED ? 1 : lineBuf[y] === EMPTY ? 0 : fillCnt[y] / cnt;
      }
    }
    return { rowFrac, colFrac };
  }

  /**
   * Projection-guided DFS: propagate; compute projections; fix the most
   * extreme unknown cell (max |log-odds sum|) to its majority value;
   * backtrack on contradiction. Deterministic.
   */
  function searchProj(startGrid, budgetEnd, probeUnknownMax) {
    let nodes = 0;
    const stack = [{ grid: startGrid.slice(), dr: null, dc: null }];
    while (stack.length > 0) {
      if (work > budgetEnd) return { grid: null, nodes };
      const node = stack.pop();
      nodes++;
      const grid = node.grid;
      let st;
      if (countUnknown(grid) <= probeUnknownMax) {
        st = probeAll(grid, budgetEnd);
        if (st === 'budget') return { grid: null, nodes };
        if (st === 'contradiction') continue;
        if (st === 'solved') return { grid, nodes };
      } else {
        st = propagate(grid, budgetEnd, node.dr, node.dc);
        if (st === 'budget') return { grid: null, nodes };
        if (st === 'contradiction') continue;
        if (st === 'solved') return { grid, nodes };
      }
      const proj = projections(grid);
      if (!proj) continue;
      // Pick unknown cell with max |lo| where lo = logodds(rowFrac)+logodds(colFrac).
      let bestCell = -1;
      let bestAbs = -1;
      let bestVal = FILLED;
      const EPS = 1e-9;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] !== UNKNOWN) continue;
        const fr = Math.min(1 - EPS, Math.max(EPS, proj.rowFrac[i]));
        const fc = Math.min(1 - EPS, Math.max(EPS, proj.colFrac[i]));
        const lo = Math.log(fr / (1 - fr)) + Math.log(fc / (1 - fc));
        const a = Math.abs(lo);
        if (a > bestAbs) {
          bestAbs = a;
          bestCell = i;
          bestVal = lo >= 0 ? FILLED : EMPTY;
        }
      }
      if (bestCell < 0) continue;
      const second = bestVal === FILLED ? EMPTY : FILLED;
      for (const v of [second, bestVal]) {
        const g = grid.slice();
        g[bestCell] = v;
        const d = dirtyForCell(bestCell);
        stack.push({ grid: g, dr: d.dr, dc: d.dc });
      }
    }
    return { grid: null, nodes };
  }

  /** Projection-guided solve: propagate, then projection DFS. */
  function solve3(budget, opts = {}) {
    work = 0;
    const grid = new Int8Array(W * H);
    const st = propagate(grid, budget, null, null);
    if (st === 'solved') return { grid, solved: true, work, nodes: 0 };
    if (st !== 'stuck') return { grid, solved: false, work, nodes: 0 };
    const s = searchProj(grid, budget, opts.probeUnknownMax ?? 150);
    if (s.grid) return { grid: s.grid, solved: true, work, nodes: s.nodes };
    return { grid, solved: false, work, nodes: s.nodes };
  }

  /**
   * Batch projection solve: propagate; repeatedly compute row/col fill
   * fractions, fix every unknown cell whose combined log-odds score exceeds
   * a threshold (schedule descends), propagate after each batch. On
   * contradiction, restart from scratch with a perturbed threshold schedule
   * (deterministic seed from puzzle size + restart index). When unknowns
   * drop low, finish with full probing. Deterministic: no clock, no
   * Math.random (seeded LCG only).
   */
  function solve4(budget, opts = {}) {
    work = 0;
    const probeUnknownMax = opts.probeUnknownMax ?? 300;
    const maxRestarts = opts.maxRestarts ?? 40;
    const EPS = 1e-9;
    // Deterministic seed from puzzle content.
    let seed = (W * 1000003) ^ (H * 9176);
    for (const c of puzzle.rows) for (const v of c) seed = (seed * 31 + v) | 0;
    for (const c of puzzle.cols) for (const v of c) seed = (seed * 31 + v) | 0;
    const lcg = (s) => (Math.imul(s, 1103515245) + 12345) | 0;

    let bestGrid = null;
    let bestUnknowns = Infinity;

    for (let restart = 0; restart < maxRestarts; restart++) {
      if (work > budget) break;
      let rng = (seed ^ Math.imul(restart + 1, 2654435761)) | 0;
      const grid = new Int8Array(W * H);
      let st = propagate(grid, budget, null, null);
      if (st === 'solved') return { grid, solved: true, work, nodes: restart };
      if (st !== 'stuck') return { grid, solved: false, work, nodes: restart };
      // Threshold schedule: start strict, relax. Restart 0 = no noise.
      let threshold = 6.0;
      let failed = false;
      while (true) {
        if (work > budget) { failed = true; break; }
        const unknowns = countUnknown(grid);
        if (unknowns === 0) break;
        if (unknowns <= probeUnknownMax) {
          st = probeAll(grid, budget);
          if (st === 'solved') return { grid, solved: true, work, nodes: restart };
          if (st === 'contradiction') { failed = true; break; }
          if (st === 'budget') { failed = true; break; }
          // probeAll stuck: fall through to projection fixing below.
        }
        const proj = projections(grid);
        if (!proj) { failed = true; break; }
        let fixed = 0;
        let bestCell = -1;
        let bestAbs = -1;
        let bestVal = FILLED;
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] !== UNKNOWN) continue;
          const fr = Math.min(1 - EPS, Math.max(EPS, proj.rowFrac[i]));
          const fc = Math.min(1 - EPS, Math.max(EPS, proj.colFrac[i]));
          let lo = Math.log(fr / (1 - fr)) + Math.log(fc / (1 - fc));
          if (restart > 0) {
            rng = lcg(rng);
            lo += ((rng >>> 8) / 16777216 - 0.5) * 0.6; // ±0.3 deterministic jitter
          }
          const a = Math.abs(lo);
          if (a > bestAbs) { bestAbs = a; bestCell = i; bestVal = lo >= 0 ? FILLED : EMPTY; }
          if (a >= threshold) {
            grid[i] = lo >= 0 ? FILLED : EMPTY;
            fixed++;
          }
        }
        if (fixed === 0) {
          if (bestCell < 0) break;
          grid[bestCell] = bestVal;
          fixed = 1;
        }
        st = propagate(grid, budget, null, null);
        if (st === 'solved') return { grid, solved: true, work, nodes: restart };
        if (st === 'contradiction') { failed = true; break; }
        if (st === 'budget') { failed = true; break; }
        if (threshold > 0.5) threshold *= 0.85;
      }
      const u = countUnknown(grid);
      if (!failed && u === 0 && verify(grid)) return { grid, solved: true, work, nodes: restart };
      if (u < bestUnknowns) {
        bestUnknowns = u;
        bestGrid = grid.slice();
      }
      if (work > budget) break;
    }
    return { grid: bestGrid ?? new Int8Array(W * H), solved: false, work, nodes: maxRestarts };
  }

  // ---- Local search (min-conflicts / simulated annealing) ----
  // Line cost = min Hamming distance from current 0/1 line to a valid
  // placement of its clue. DP with prefix sums, O(k*L).

  const costF = new Float64Array((maxK + 1) * (maxL + 1));
  const onesBefore = new Int32Array(maxL + 1);

  function lineCost(line01, clue) {
    const L = line01.length;
    const k = clue.length;
    work += (k + 1) * (L + 1);
    onesBefore[0] = 0;
    for (let i = 0; i < L; i++) onesBefore[i + 1] = onesBefore[i] + line01[i];
    const ones = (a, b) => onesBefore[b] - onesBefore[a];
    const W1 = L + 1;
    const INF = 1e9;
    costF.fill(INF, 0, (k + 1) * W1);
    for (let i = 0; i <= L; i++) costF[i] = ones(0, i); // 0 blocks: all empty
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        // cell i-1 empty
        let best = costF[base + i - 1] + line01[i - 1];
        const s = i - len;
        if (s >= 0) {
          // block occupies s..i-1: mismatches = zeros inside block
          const blockCost = len - ones(s, i);
          if (j === 1) {
            const v = costF[s] + blockCost;
            if (v < best) best = v;
          } else if (s >= 1) {
            // cell s-1 must be empty separator
            const v = costF[prev + s - 1] + line01[s - 1] + blockCost;
            if (v < best) best = v;
          }
        }
        costF[base + i] = best;
      }
    }
    return costF[k * W1 + L];
  }

  /** Sample one valid placement of a clue (seeded rng), as 0/1 array. */
  function samplePlacement(L, clue, rng) {
    const out = new Uint8Array(L);
    const k = clue.length;
    const sufMin = new Int32Array(k + 1);
    for (let j = k - 1; j >= 0; j--) sufMin[j] = sufMin[j + 1] + clue[j] + (j < k - 1 ? 1 : 0);
    let pos = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      const latest = L - sufMin[j];
      const span = latest - pos;
      rng = (Math.imul(rng, 1103515245) + 12345) | 0;
      const s = pos + ((rng >>> 8) % (span + 1));
      for (let i = s; i < s + len; i++) out[i] = 1;
      pos = s + len + 1;
    }
    return { out, rng };
  }

  /**
   * Simulated-annealing local search. Deterministic: seeded LCG from puzzle
   * content + restart index; budget counted in moves (and DP work).
   * Returns solved grid or best-effort grid.
   */
  function solve5(budget, opts = {}) {
    work = 0;
    const maxMoves = opts.maxMoves ?? 4_000_000;
    const maxRestarts = opts.maxRestarts ?? 8;
    let seed = (W * 1000003) ^ (H * 9176);
    for (const c of puzzle.rows) for (const v of c) seed = (seed * 31 + v) | 0;
    for (const c of puzzle.cols) for (const v of c) seed = (seed * 31 + v) | 0;

    const rowLine = new Uint8Array(W);
    const colLine = new Uint8Array(H);
    let bestGrid = null;
    let bestCost = Infinity;

    for (let restart = 0; restart < maxRestarts; restart++) {
      if (work > budget) break;
      let rng = (seed ^ Math.imul(restart + 1, 2654435761)) | 0;
      const nextRand = () => {
        rng = (Math.imul(rng, 1103515245) + 12345) | 0;
        return (rng >>> 8) / 16777216;
      };
      // Init: every row a valid placement.
      const grid01 = new Uint8Array(W * H);
      for (let y = 0; y < H; y++) {
        const r = samplePlacement(W, puzzle.rows[y], rng);
        rng = r.rng;
        grid01.set(r.out, y * W);
      }
      const rowCost = new Float64Array(H);
      const colCost = new Float64Array(W);
      let total = 0;
      for (let y = 0; y < H; y++) {
        rowCost[y] = 0; // rows valid by construction
      }
      for (let x = 0; x < W; x++) {
        for (let y = 0; y < H; y++) colLine[y] = grid01[y * W + x];
        colCost[x] = lineCost(colLine, puzzle.cols[x]);
        total += colCost[x];
      }
      const T0 = 1.5;
      const T1 = 0.02;
      let solved = total === 0;
      for (let move = 0; move < maxMoves && !solved; move++) {
        if (work > budget) break;
        const T = T0 * Math.pow(T1 / T0, move / maxMoves);
        // Pick a violated line: column with cost>0 (rows may become violated too).
        // Choose randomly among violated lines by rejection sampling.
        let x = -1;
        let y = -1;
        for (let tries = 0; tries < 20; tries++) {
          if (nextRand() < 0.7) {
            const cx = (nextRand() * W) | 0;
            if (colCost[cx] > 0) { x = cx; y = (nextRand() * H) | 0; break; }
          } else {
            const ry = (nextRand() * H) | 0;
            if (rowCost[ry] > 0) { y = ry; x = (nextRand() * W) | 0; break; }
          }
        }
        if (x < 0) { x = (nextRand() * W) | 0; y = (nextRand() * H) | 0; }
        const idx = y * W + x;
        const oldRow = rowCost[y];
        const oldCol = colCost[x];
        grid01[idx] ^= 1;
        for (let xx = 0; xx < W; xx++) rowLine[xx] = grid01[y * W + xx];
        const newRow = lineCost(rowLine, puzzle.rows[y]);
        for (let yy = 0; yy < H; yy++) colLine[yy] = grid01[yy * W + x];
        const newCol = lineCost(colLine, puzzle.cols[x]);
        const delta = newRow + newCol - oldRow - oldCol;
        if (delta <= 0 || nextRand() < Math.exp(-delta / T)) {
          rowCost[y] = newRow;
          colCost[x] = newCol;
          total += delta;
          if (total === 0) solved = true;
        } else {
          grid01[idx] ^= 1; // revert
        }
      }
      // Convert to solver grid format.
      const grid = new Int8Array(W * H);
      for (let i = 0; i < grid01.length; i++) grid[i] = grid01[i] === 1 ? FILLED : EMPTY;
      if (solved && verify(grid)) return { grid, solved: true, work, nodes: restart };
      if (total < bestCost) {
        bestCost = total;
        bestGrid = grid;
      }
    }
    return { grid: bestGrid ?? new Int8Array(W * H), solved: false, work, nodes: maxRestarts, bestCost };
  }

  // ---- Weighted projection (belief-propagation style) ----
  // Per line: weighted placement marginals given soft cell weights w and
  // hard cells (grid). Forward/backward DP with multiplicative weights.

  const wFwd = new Float64Array((maxK + 1) * (maxL + 1));
  const wBwd = new Float64Array((maxK + 1) * (maxL + 2));
  const fillProd = new Float64Array(maxL + 1);
  const emptyProd = new Float64Array(maxL + 1);
  const wFillCnt = new Float64Array(maxL);

  /**
   * Weighted marginals for one line. line: hard cells (UNKNOWN/FILLED/EMPTY),
   * w: soft weights aligned with line. Writes marginals into `marg`.
   * Returns total weight (0 = infeasible).
   */
  function weightedMarginals(line, w, clue, marg) {
    const L = line.length;
    const k = clue.length;
    work += (k + 1) * (L + 1) * 2;
    const fillW = (i) => (line[i] === EMPTY ? 0 : line[i] === FILLED ? 1 : w[i]);
    const emptyW = (i) => (line[i] === FILLED ? 0 : line[i] === EMPTY ? 1 : 1 - w[i]);
    // Range products via log prefix sums + zero counts (plain prefix
    // products break when a hard cell zeroes the running product).
    fillProd[0] = 0; // log prefix
    emptyProd[0] = 0; // log prefix
    const fillZero = new Int32Array(L + 1);
    const emptyZero = new Int32Array(L + 1);
    for (let i = 0; i < L; i++) {
      const fw = fillW(i);
      const ew = emptyW(i);
      fillProd[i + 1] = fillProd[i] + (fw > 0 ? Math.log(fw) : 0);
      emptyProd[i + 1] = emptyProd[i] + (ew > 0 ? Math.log(ew) : 0);
      fillZero[i + 1] = fillZero[i] + (fw === 0 ? 1 : 0);
      emptyZero[i + 1] = emptyZero[i] + (ew === 0 ? 1 : 0);
    }
    const blockW = (a, b) => (fillZero[b] - fillZero[a] > 0 ? 0 : Math.exp(fillProd[b] - fillProd[a]));
    const emptyRange = (a, b) => (emptyZero[b] - emptyZero[a] > 0 ? 0 : Math.exp(emptyProd[b] - emptyProd[a]));
    const W1 = L + 1;
    const W2 = L + 2;
    wFwd.fill(0, 0, (k + 1) * W1);
    wBwd.fill(0, 0, (k + 1) * W2);
    for (let i = 0; i <= L; i++) wFwd[i] = emptyRange(0, i);
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let v = wFwd[base + i - 1] * emptyW(i - 1);
        const s = i - len;
        if (s >= 0) {
          const bw = blockW(s, i);
          if (bw > 0) {
            if (j === 1) v += wFwd[s] * bw;
            else if (s >= 1) v += wFwd[prev + s - 1] * emptyW(s - 1) * bw;
          }
        }
        wFwd[base + i] = v;
      }
    }
    const total = wFwd[k * W1 + L];
    if (!(total > 0)) return 0;
    const kBase = k * W2;
    for (let i = 0; i <= L; i++) wBwd[kBase + i] = emptyRange(i, L);
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let v = emptyW(i) * wBwd[base + i + 1];
        const e = i + len;
        if (e <= L) {
          const bw = blockW(i, e);
          if (bw > 0) {
            if (j === k - 1) v += bw * wBwd[next + e];
            else if (e < L) v += bw * emptyW(e) * wBwd[next + e + 1];
          }
        }
        wBwd[base + i] = v;
      }
    }
    wFillCnt.fill(0, 0, L);
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        const bw = blockW(s, s + len);
        if (!(bw > 0)) continue;
        const left = j === 0 ? wFwd[s] : s >= 1 ? wFwd[j * W1 + s - 1] * emptyW(s - 1) : 0;
        if (!(left > 0)) continue;
        const e = s + len;
        const right = j === k - 1 ? wBwd[kBase + e] : e < L ? emptyW(e) * wBwd[(j + 1) * W2 + e + 1] : 0;
        if (!(right > 0)) continue;
        const wgt = left * bw * right;
        for (let t = s; t < e; t++) wFillCnt[t] += wgt;
      }
    }
    for (let t = 0; t < L; t++) {
      marg[t] = line[t] === FILLED ? 1 : line[t] === EMPTY ? 0 : wFillCnt[t] / total;
    }
    return total;
  }

  /**
   * Belief-propagation style projection solve for large loose puzzles.
   * Soft weights iterate: row marginals + col marginals combined in
   * log-odds, damped. Periodically harden extreme cells + propagate.
   * Deterministic; budget in work units.
   */
  function solve6(budget, opts = {}) {
    work = 0;
    const maxRounds = opts.maxRounds ?? 400;
    const damp = opts.damp ?? 0.5;
    const hardenEvery = opts.hardenEvery ?? 25;
    const grid = new Int8Array(W * H);
    let st = propagate(grid, budget, null, null);
    if (st === 'solved') return { grid, solved: true, work, nodes: 0 };
    if (st !== 'stuck') return { grid, solved: false, work, nodes: 0 };

    const w = new Float64Array(W * H).fill(0.5);
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === FILLED) w[i] = 1;
      else if (grid[i] === EMPTY) w[i] = 0;
    }
    const rowMarg = new Float64Array(W * H);
    const colMarg = new Float64Array(W * H);
    const lineW = new Float64Array(maxL);
    const marg = new Float64Array(maxL);
    const EPS = 1e-6;

    for (let round = 0; round < maxRounds; round++) {
      if (work > budget) break;
      // Row marginals
      let feasible = true;
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          lineBuf[x] = grid[y * W + x];
          lineW[x] = w[y * W + x];
        }
        const tot = weightedMarginals(lineBuf.subarray(0, W), lineW, puzzle.rows[y], marg);
        if (!(tot > 0)) { feasible = false; break; }
        for (let x = 0; x < W; x++) rowMarg[y * W + x] = marg[x];
      }
      if (!feasible) break;
      // Col marginals
      for (let x = 0; x < W; x++) {
        for (let y = 0; y < H; y++) {
          lineBuf[y] = grid[y * W + x];
          lineW[y] = w[y * W + x];
        }
        const tot = weightedMarginals(lineBuf.subarray(0, H), lineW, puzzle.cols[x], marg);
        if (!(tot > 0)) { feasible = false; break; }
        for (let y = 0; y < H; y++) colMarg[y * W + x] = marg[y];
      }
      if (!feasible) break;
      // Combine in log-odds: lo = lo(row) + lo(col) - lo(w) (BP-style).
      let maxDelta = 0;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] !== UNKNOWN) continue;
        const fr = Math.min(1 - EPS, Math.max(EPS, rowMarg[i]));
        const fc = Math.min(1 - EPS, Math.max(EPS, colMarg[i]));
        const fw = Math.min(1 - EPS, Math.max(EPS, w[i]));
        const lo = Math.log(fr / (1 - fr)) + Math.log(fc / (1 - fc)) - Math.log(fw / (1 - fw));
        const nw = 1 / (1 + Math.exp(-lo));
        const updated = damp * w[i] + (1 - damp) * nw;
        const d = Math.abs(updated - w[i]);
        if (d > maxDelta) maxDelta = d;
        w[i] = Math.min(1 - EPS, Math.max(EPS, updated));
      }
      // Harden extreme cells periodically.
      if ((round + 1) % hardenEvery === 0 || maxDelta < 1e-4) {
        let hardened = 0;
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] !== UNKNOWN) continue;
          if (w[i] > 0.999) { grid[i] = FILLED; hardened++; }
          else if (w[i] < 0.001) { grid[i] = EMPTY; hardened++; }
        }
        if (hardened > 0) {
          st = propagate(grid, budget, null, null);
          if (st === 'solved') return { grid, solved: true, work, nodes: round };
          if (st !== 'stuck') break;
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === FILLED) w[i] = 1;
            else if (grid[i] === EMPTY) w[i] = 0;
          }
        }
        if (maxDelta < 1e-4 && hardened === 0) break;
      }
    }
    // Final: threshold + propagate + probe residual.
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === UNKNOWN) grid[i] = w[i] >= 0.5 ? FILLED : EMPTY;
    }
    if (verify(grid)) return { grid, solved: true, work, nodes: maxRounds };
    // Repair: unfix least-confident cells? Simple: return thresholded grid
    // marked unsolved (caller may fall back).
    return { grid, solved: false, work, nodes: maxRounds };
  }

  /** Debug: run BP rounds, return weights + thresholded cost. */
  function debugBP(rounds, damp, mode = 'bp') {
    work = 0;
    const grid = new Int8Array(W * H);
    propagate(grid, 1e15, null, null);
    const w = new Float64Array(W * H).fill(0.5);
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === FILLED) w[i] = 1;
      else if (grid[i] === EMPTY) w[i] = 0;
    }
    const rowMarg = new Float64Array(W * H);
    const colMarg = new Float64Array(W * H);
    const lineW = new Float64Array(maxL);
    const marg = new Float64Array(maxL);
    const EPS = 1e-6;
    for (let round = 0; round < rounds; round++) {
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) { lineBuf[x] = grid[y * W + x]; lineW[x] = w[y * W + x]; }
        weightedMarginals(lineBuf.subarray(0, W), lineW, puzzle.rows[y], marg);
        for (let x = 0; x < W; x++) rowMarg[y * W + x] = marg[x];
      }
      for (let x = 0; x < W; x++) {
        for (let y = 0; y < H; y++) { lineBuf[y] = grid[y * W + x]; lineW[y] = w[y * W + x]; }
        weightedMarginals(lineBuf.subarray(0, H), lineW, puzzle.cols[x], marg);
        for (let y = 0; y < H; y++) colMarg[y * W + x] = marg[y];
      }
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] !== UNKNOWN) continue;
        const fr = Math.min(1 - EPS, Math.max(EPS, rowMarg[i]));
        const fc = Math.min(1 - EPS, Math.max(EPS, colMarg[i]));
        let nw;
        if (mode === 'geo') nw = Math.sqrt(fr * fc);
        else if (mode === 'avg') nw = (fr + fc) / 2;
        else if (mode === 'prod') { const a = fr * fc; const b = (1 - fr) * (1 - fc); nw = a / (a + b); }
        else {
          const fw = Math.min(1 - EPS, Math.max(EPS, w[i]));
          const lo = Math.log(fr / (1 - fr)) + Math.log(fc / (1 - fc)) - Math.log(fw / (1 - fw));
          nw = 1 / (1 + Math.exp(-lo));
        }
        w[i] = Math.min(1 - EPS, Math.max(EPS, damp * w[i] + (1 - damp) * nw));
      }
    }
    // Threshold cost
    const g01 = new Uint8Array(W * H);
    for (let i = 0; i < grid.length; i++) g01[i] = grid[i] === FILLED ? 1 : grid[i] === EMPTY ? 0 : w[i] >= 0.5 ? 1 : 0;
    let cost = 0;
    const rl = new Uint8Array(W);
    const cl = new Uint8Array(H);
    for (let y = 0; y < H; y++) { for (let x = 0; x < W; x++) rl[x] = g01[y * W + x]; cost += lineCost(rl, puzzle.rows[y]); }
    for (let x = 0; x < W; x++) { for (let y = 0; y < H; y++) cl[y] = g01[y * W + x]; cost += lineCost(cl, puzzle.cols[x]); }
    let nearHalf = 0, extreme = 0;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== UNKNOWN) continue;
      if (w[i] > 0.4 && w[i] < 0.6) nearHalf++;
      if (w[i] > 0.99 || w[i] < 0.01) extreme++;
    }
    return { w, grid, cost, nearHalf, extreme, work };
  }

  /** Run BP rounds on grid, return soft weights w. Optional warm start w0. */
  function runBP(grid, rounds, damp, w0, mode = 'bp') {
    const w = w0 ? Float64Array.from(w0) : new Float64Array(W * H).fill(0.5);
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === FILLED) w[i] = 1;
      else if (grid[i] === EMPTY) w[i] = 0;
    }
    const rowMarg = new Float64Array(W * H);
    const colMarg = new Float64Array(W * H);
    const lineW = new Float64Array(maxL);
    const marg = new Float64Array(maxL);
    const EPS = 1e-6;
    for (let round = 0; round < rounds; round++) {
      let feasible = true;
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) { lineBuf[x] = grid[y * W + x]; lineW[x] = w[y * W + x]; }
        const tot = weightedMarginals(lineBuf.subarray(0, W), lineW, puzzle.rows[y], marg);
        if (!(tot > 0)) { feasible = false; break; }
        for (let x = 0; x < W; x++) rowMarg[y * W + x] = marg[x];
      }
      if (!feasible) break;
      for (let x = 0; x < W; x++) {
        for (let y = 0; y < H; y++) { lineBuf[y] = grid[y * W + x]; lineW[y] = w[y * W + x]; }
        const tot = weightedMarginals(lineBuf.subarray(0, H), lineW, puzzle.cols[x], marg);
        if (!(tot > 0)) { feasible = false; break; }
        for (let y = 0; y < H; y++) colMarg[y * W + x] = marg[y];
      }
      if (!feasible) break;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] !== UNKNOWN) continue;
        const fr = Math.min(1 - EPS, Math.max(EPS, rowMarg[i]));
        const fc = Math.min(1 - EPS, Math.max(EPS, colMarg[i]));
        let nw;
        if (mode === 'geo') {
          nw = Math.sqrt(fr * fc);
        } else if (mode === 'avg') {
          nw = (fr + fc) / 2;
        } else if (mode === 'prod') {
          const a = fr * fc;
          const b = (1 - fr) * (1 - fc);
          nw = a / (a + b);
        } else {
          const fw = Math.min(1 - EPS, Math.max(EPS, w[i]));
          const lo = Math.log(fr / (1 - fr)) + Math.log(fc / (1 - fc)) - Math.log(fw / (1 - fw));
          nw = 1 / (1 + Math.exp(-lo));
        }
        w[i] = Math.min(1 - EPS, Math.max(EPS, damp * w[i] + (1 - damp) * nw));
      }
    }
    return w;
  }

  /**
   * BP-guided DFS: branch on least-confident unknown cell (static BP
   * weights), majority value first; probeAll when unknowns are few.
   */
  function searchBP(startGrid, w, budgetEnd, probeUnknownMax, branchOrder = 'least') {
    let nodes = 0;
    const stack = [{ grid: startGrid.slice(), dr: null, dc: null }];
    while (stack.length > 0) {
      if (work > budgetEnd) return { grid: null, nodes };
      const node = stack.pop();
      nodes++;
      const grid = node.grid;
      let st;
      if (countUnknown(grid) <= probeUnknownMax) {
        st = probeAll(grid, budgetEnd);
      } else {
        st = propagate(grid, budgetEnd, node.dr, node.dc);
      }
      if (st === 'budget') return { grid: null, nodes };
      if (st === 'contradiction') continue;
      if (st === 'solved') return { grid, nodes };
      // Branch cell by BP confidence (least or most confident first).
      let bestCell = -1;
      let bestConf = branchOrder === 'most' ? -Infinity : Infinity;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] !== UNKNOWN) continue;
        const conf = Math.abs(w[i] - 0.5);
        if (branchOrder === 'most' ? conf > bestConf : conf < bestConf) { bestConf = conf; bestCell = i; }
      }
      if (bestCell < 0) continue;
      const first = w[bestCell] >= 0.5 ? FILLED : EMPTY;
      const second = first === FILLED ? EMPTY : FILLED;
      for (const v of [second, first]) {
        const g = grid.slice();
        g[bestCell] = v;
        const d = dirtyForCell(bestCell);
        stack.push({ grid: g, dr: d.dr, dc: d.dc });
      }
    }
    return { grid: null, nodes };
  }

  /**
   * Hybrid: propagate → BP → BP-guided DFS (+probing residual).
   * Retries with different BP damping if DFS exhausts budget share.
   */
  function solve7(budget, opts = {}) {
    work = 0;
    const grid0 = new Int8Array(W * H);
    const st = propagate(grid0, budget, null, null);
    if (st === 'solved') return { grid: grid0, solved: true, work, nodes: 0 };
    if (st !== 'stuck') return { grid: grid0, solved: false, work, nodes: 0 };
    const attempts = opts.attempts ?? [
      { rounds: 150, damp: 0.8 },
      { rounds: 150, damp: 0.5 },
      { rounds: 300, damp: 0.8 },
    ];
    let totalNodes = 0;
    for (let a = 0; a < attempts.length; a++) {
      if (work > budget) break;
      const share = budget; // each attempt may use remaining budget
      const w = runBP(grid0, attempts[a].rounds, attempts[a].damp, null, opts.mode ?? 'bp');
      const s = searchBP(grid0, w, share, opts.probeUnknownMax ?? 250, opts.branchOrder ?? 'least');
      totalNodes += s.nodes;
      if (s.grid) return { grid: s.grid, solved: true, work, nodes: totalNodes };
    }
    return { grid: grid0, solved: false, work, nodes: totalNodes };
  }

  /**
   * BP decimation: repeatedly run a few BP rounds (warm-started), fix the
   * K most confident unknown cells, propagate. On contradiction, halve the
   * batch; a single-cell contradiction flips that cell (learned). Finishes
   * with probing DFS on the residual. Deterministic.
   */
  function solve8(budget, opts = {}) {
    work = 0;
    const probeUnknownMax = opts.probeUnknownMax ?? 300;
    const bpRounds = opts.bpRounds ?? 10;
    const damp = opts.damp ?? 0.8;
    let batch = opts.batch ?? 32;
    const grid = new Int8Array(W * H);
    let st = propagate(grid, budget, null, null);
    if (st === 'solved') return { grid, solved: true, work, nodes: 0 };
    if (st !== 'stuck') return { grid, solved: false, work, nodes: 0 };
    let w = runBP(grid, 60, damp, null);
    let nodes = 0;
    while (countUnknown(grid) > probeUnknownMax) {
      if (work > budget) return { grid, solved: false, work, nodes };
      // Rank unknown cells by confidence.
      const cand = [];
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN) cand.push(i);
      }
      cand.sort((a, b) => Math.abs(w[b] - 0.5) - Math.abs(w[a] - 0.5));
      const take = Math.min(batch, cand.length);
      const snapshot = grid.slice();
      for (let t = 0; t < take; t++) {
        const i = cand[t];
        grid[i] = w[i] >= 0.5 ? FILLED : EMPTY;
      }
      st = propagate(grid, budget, null, null);
      nodes++;
      if (opts.debug) console.log(`  dec node=${nodes} take=${take} batch=${batch} status=${st} unknowns=${countUnknown(grid)} work=${work}`);
      if (st === 'solved') return { grid, solved: true, work, nodes };
      if (st === 'budget') return { grid, solved: false, work, nodes };
      if (st === 'contradiction') {
        grid.set(snapshot);
        if (take === 1) {
          // The single most confident cell is wrong: flip it.
          const i = cand[0];
          grid[i] = w[i] >= 0.5 ? EMPTY : FILLED;
          st = propagate(grid, budget, null, null);
          if (st === 'solved') return { grid, solved: true, work, nodes };
          if (st !== 'stuck') return { grid, solved: false, work, nodes };
        } else {
          batch = Math.max(1, (batch / 2) | 0);
          continue;
        }
      }
      // Refresh weights warm-started.
      w = runBP(grid, bpRounds, damp, w);
      if (batch < (opts.batch ?? 32)) batch = Math.min(opts.batch ?? 32, batch * 2);
    }
    // Residual: probing DFS.
    st = probeAll(grid, budget);
    if (st === 'solved') return { grid, solved: true, work, nodes };
    if (st !== 'stuck') return { grid, solved: false, work, nodes };
    const s = searchBP(grid, w, budget, probeUnknownMax);
    if (s.grid) return { grid: s.grid, solved: true, work, nodes: nodes + s.nodes };
    return { grid, solved: false, work, nodes: nodes + s.nodes };
  }

  // ---- Alternating projection (POCS) ----
  // Project each line onto its nearest valid placement (min Hamming, DP
  // with argmin reconstruction). Alternate rows/cols; perturb on cycles.

  const projChoice = new Int8Array((maxK + 1) * (maxL + 1)); // 0=empty-cell, 1=block-end

  /** Nearest valid placement to line01; writes into out01; returns cost. */
  function lineProject(line01, clue, out01, rngState) {
    const L = line01.length;
    const k = clue.length;
    work += (k + 1) * (L + 1);
    onesBefore[0] = 0;
    for (let i = 0; i < L; i++) onesBefore[i + 1] = onesBefore[i] + line01[i];
    const ones = (a, b) => onesBefore[b] - onesBefore[a];
    const W1 = L + 1;
    const INF = 1e9;
    costF.fill(INF, 0, (k + 1) * W1);
    for (let i = 0; i <= L; i++) costF[i] = ones(0, i);
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let best = costF[base + i - 1] + line01[i - 1];
        let choice = 0;
        const s = i - len;
        if (s >= 0) {
          const blockCost = len - ones(s, i);
          let v = INF;
          if (j === 1) v = costF[s] + blockCost;
          else if (s >= 1) v = costF[prev + s - 1] + line01[s - 1] + blockCost;
          if (v < best || (v === best && rngState && ((rngState.v = (Math.imul(rngState.v, 1103515245) + 12345) | 0) >>> 8) % 2 === 0)) {
            best = v;
            choice = 1;
          }
        }
        costF[base + i] = best;
        projChoice[base + i] = choice;
      }
    }
    // Reconstruct.
    out01.fill(0, 0, L);
    let j = k;
    let i = L;
    while (j > 0) {
      if (projChoice[j * W1 + i] === 1) {
        const len = clue[j - 1];
        for (let t = i - len; t < i; t++) out01[t] = 1;
        i = j === 1 ? i - len : i - len - 1;
        j--;
      } else {
        i--;
      }
    }
    return costF[k * W1 + L];
  }

  function gridCost01(grid01) {
    let total = 0;
    const rl = new Uint8Array(W);
    const cl = new Uint8Array(H);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) rl[x] = grid01[y * W + x];
      total += lineCost(rl, puzzle.rows[y]);
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) cl[y] = grid01[y * W + x];
      total += lineCost(cl, puzzle.cols[x]);
    }
    return total;
  }

  /**
   * Alternating-projection solve with seeded perturbation restarts.
   * Deterministic; budget in work units.
   */
  function solve9(budget, opts = {}) {
    work = 0;
    const maxRounds = opts.maxRounds ?? 300;
    const maxRestarts = opts.maxRestarts ?? 30;
    let seed = (W * 1000003) ^ (H * 9176);
    for (const c of puzzle.rows) for (const v of c) seed = (seed * 31 + v) | 0;
    for (const c of puzzle.cols) for (const v of c) seed = (seed * 31 + v) | 0;

    const rowLine = new Uint8Array(W);
    const colLine = new Uint8Array(H);
    const projOut = new Uint8Array(maxL);
    let bestGrid = null;
    let bestCost = Infinity;

    for (let restart = 0; restart < maxRestarts; restart++) {
      if (work > budget) break;
      const rngState = { v: (seed ^ Math.imul(restart + 1, 2654435761)) | 0 };
      const nextRand = () => {
        rngState.v = (Math.imul(rngState.v, 1103515245) + 12345) | 0;
        return (rngState.v >>> 8) / 16777216;
      };
      // Init: rows valid placements (seeded), or BP threshold on restart 0 if provided.
      const grid01 = new Uint8Array(W * H);
      if (restart === 0 && opts.initGrid01) {
        grid01.set(opts.initGrid01);
      } else {
        for (let y = 0; y < H; y++) {
          const r = samplePlacement(W, puzzle.rows[y], rngState.v);
          rngState.v = r.rng;
          grid01.set(r.out, y * W);
        }
      }
      let prevCost = Infinity;
      let stall = 0;
      let solved = false;
      for (let round = 0; round < maxRounds; round++) {
        if (work > budget) break;
        // Row projections.
        for (let y = 0; y < H; y++) {
          for (let x = 0; x < W; x++) rowLine[x] = grid01[y * W + x];
          lineProject(rowLine, puzzle.rows[y], projOut, restart > 0 ? rngState : null);
          for (let x = 0; x < W; x++) grid01[y * W + x] = projOut[x];
        }
        // Col projections.
        for (let x = 0; x < W; x++) {
          for (let y = 0; y < H; y++) colLine[y] = grid01[y * W + x];
          lineProject(colLine, puzzle.cols[x], projOut, restart > 0 ? rngState : null);
          for (let y = 0; y < H; y++) grid01[y * W + x] = projOut[y];
        }
        const cost = gridCost01(grid01);
        if (cost === 0) { solved = true; break; }
        if (cost < bestCost) {
          bestCost = cost;
          bestGrid = grid01.slice();
        }
        if (cost >= prevCost) {
          stall++;
          if (stall >= 3) {
            // Perturb: flip a few cells in violated lines.
            const flips = 2 + ((nextRand() * 6) | 0);
            for (let f = 0; f < flips; f++) {
              const idx = (nextRand() * grid01.length) | 0;
              grid01[idx] ^= 1;
            }
            stall = 0;
            prevCost = Infinity;
            continue;
          }
        } else {
          stall = 0;
        }
        prevCost = cost;
      }
      if (solved) {
        const grid = new Int8Array(W * H);
        for (let i = 0; i < grid01.length; i++) grid[i] = grid01[i] === 1 ? FILLED : EMPTY;
        if (verify(grid)) return { grid, solved: true, work, nodes: restart };
      }
    }
    const grid = new Int8Array(W * H);
    if (bestGrid) for (let i = 0; i < bestGrid.length; i++) grid[i] = bestGrid[i] === 1 ? FILLED : EMPTY;
    return { grid, solved: false, work, nodes: maxRestarts, bestCost };
  }

  // ---- Optimized integer Hamming line cost (for annealing) ----
  const costI = new Int32Array((maxK + 1) * (maxL + 1));
  function lineCostI(line01, clue) {
    const L = line01.length;
    const k = clue.length;
    work += (k + 1) * (L + 1);
    onesBefore[0] = 0;
    for (let i = 0; i < L; i++) onesBefore[i + 1] = onesBefore[i] + line01[i];
    const W1 = L + 1;
    const INF = 1e9;
    for (let i = 0; i <= L; i++) costI[i] = onesBefore[i];
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1;
      const prev = (j - 1) * W1;
      costI[base] = INF;
      for (let i = 1; i <= L; i++) {
        let best = costI[base + i - 1] + line01[i - 1];
        const s = i - len;
        if (s >= 0) {
          const blockCost = len - (onesBefore[i] - onesBefore[s]);
          let v;
          if (j === 1) v = costI[s] + blockCost;
          else if (s >= 1) v = costI[prev + s - 1] + line01[s - 1] + blockCost;
          else v = INF;
          if (v < best) best = v;
        }
        costI[base + i] = best;
      }
    }
    return costI[k * W1 + L];
  }

  /** One POCS run from grid01 (mutated); returns final cost. */
  function pocsRun(grid01, rounds, rngState, budgetEnd) {
    const rowLine = new Uint8Array(W);
    const colLine = new Uint8Array(H);
    const projOut = new Uint8Array(maxL);
    let prevCost = Infinity;
    let stall = 0;
    let cost = Infinity;
    for (let round = 0; round < rounds; round++) {
      if (work > budgetEnd) break;
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) rowLine[x] = grid01[y * W + x];
        lineProject(rowLine, puzzle.rows[y], projOut, rngState);
        for (let x = 0; x < W; x++) grid01[y * W + x] = projOut[x];
      }
      for (let x = 0; x < W; x++) {
        for (let y = 0; y < H; y++) colLine[y] = grid01[y * W + x];
        lineProject(colLine, puzzle.cols[x], projOut, rngState);
        for (let y = 0; y < H; y++) grid01[y * W + x] = projOut[y];
      }
      cost = gridCost01(grid01);
      if (cost === 0) break;
      if (cost >= prevCost) {
        stall++;
        if (stall >= 3 && rngState) {
          const nextRand = () => {
            rngState.v = (Math.imul(rngState.v, 1103515245) + 12345) | 0;
            return (rngState.v >>> 8) / 16777216;
          };
          const flips = 2 + ((nextRand() * 6) | 0);
          for (let f = 0; f < flips; f++) grid01[(nextRand() * grid01.length) | 0] ^= 1;
          stall = 0;
          prevCost = Infinity;
          continue;
        }
      } else stall = 0;
      prevCost = cost;
    }
    return cost;
  }

  /**
   * POCS + focused annealing polish. Deterministic (seeded LCG, work/move
   * budgets). Alternates POCS and annealing phases per restart.
   */
  function solve10(budget, opts = {}) {
    work = 0;
    const maxRestarts = opts.maxRestarts ?? 12;
    const pocsRounds = opts.pocsRounds ?? 120;
    const annealMoves = opts.annealMoves ?? 600_000;
    let seed = (W * 1000003) ^ (H * 9176);
    for (const c of puzzle.rows) for (const v of c) seed = (seed * 31 + v) | 0;
    for (const c of puzzle.cols) for (const v of c) seed = (seed * 31 + v) | 0;

    const rowLine = new Uint8Array(W);
    const colLine = new Uint8Array(H);
    let bestGrid = null;
    let bestCost = Infinity;

    for (let restart = 0; restart < maxRestarts; restart++) {
      if (work > budget) break;
      const rngState = { v: (seed ^ Math.imul(restart + 1, 2654435761)) | 0 };
      const nextRand = () => {
        rngState.v = (Math.imul(rngState.v, 1103515245) + 12345) | 0;
        return (rngState.v >>> 8) / 16777216;
      };
      const grid01 = new Uint8Array(W * H);
      if (restart === 0 && opts.initGrid01) {
        grid01.set(opts.initGrid01);
      } else {
        for (let y = 0; y < H; y++) {
          const r = samplePlacement(W, puzzle.rows[y], rngState.v);
          rngState.v = r.rng;
          grid01.set(r.out, y * W);
        }
      }
      let cost = pocsRun(grid01, pocsRounds, restart > 0 ? rngState : null, budget);
      if (cost === 0) {
        const grid = new Int8Array(W * H);
        for (let i = 0; i < grid01.length; i++) grid[i] = grid01[i] === 1 ? FILLED : EMPTY;
        if (verify(grid)) return { grid, solved: true, work, nodes: restart };
      }
      // Annealing polish with incremental costs.
      const rowCost = new Int32Array(H);
      const colCost = new Int32Array(W);
      let total = 0;
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) rowLine[x] = grid01[y * W + x];
        rowCost[y] = lineCostI(rowLine, puzzle.rows[y]);
        total += rowCost[y];
      }
      for (let x = 0; x < W; x++) {
        for (let y = 0; y < H; y++) colLine[y] = grid01[y * W + x];
        colCost[x] = lineCostI(colLine, puzzle.cols[x]);
        total += colCost[x];
      }
      const T0 = 0.8;
      const T1 = 0.01;
      let solved = total === 0;
      for (let move = 0; move < annealMoves && !solved; move++) {
        if (work > budget) break;
        const T = T0 * Math.pow(T1 / T0, move / annealMoves);
        // Focus: pick a violated line, flip a random cell in it.
        let x = -1;
        let y = -1;
        for (let tries = 0; tries < 24; tries++) {
          if (nextRand() < 0.5) {
            const ry = (nextRand() * H) | 0;
            if (rowCost[ry] > 0) { y = ry; x = (nextRand() * W) | 0; break; }
          } else {
            const cx = (nextRand() * W) | 0;
            if (colCost[cx] > 0) { x = cx; y = (nextRand() * H) | 0; break; }
          }
        }
        if (x < 0) break;
        const idx = y * W + x;
        const oldRow = rowCost[y];
        const oldCol = colCost[x];
        grid01[idx] ^= 1;
        for (let xx = 0; xx < W; xx++) rowLine[xx] = grid01[y * W + xx];
        const newRow = lineCostI(rowLine, puzzle.rows[y]);
        for (let yy = 0; yy < H; yy++) colLine[yy] = grid01[yy * W + x];
        const newCol = lineCostI(colLine, puzzle.cols[x]);
        const delta = newRow + newCol - oldRow - oldCol;
        if (delta <= 0 || nextRand() < Math.exp(-delta / T)) {
          rowCost[y] = newRow;
          colCost[x] = newCol;
          total += delta;
          if (total === 0) solved = true;
        } else {
          grid01[idx] ^= 1;
        }
      }
      if (total < bestCost) {
        bestCost = total;
        bestGrid = grid01.slice();
      }
      if (solved) {
        const grid = new Int8Array(W * H);
        for (let i = 0; i < grid01.length; i++) grid[i] = grid01[i] === 1 ? FILLED : EMPTY;
        if (verify(grid)) return { grid, solved: true, work, nodes: restart };
      }
      // One more POCS polish from annealed state.
      cost = pocsRun(grid01, 60, rngState, budget);
      if (cost === 0) {
        const grid = new Int8Array(W * H);
        for (let i = 0; i < grid01.length; i++) grid[i] = grid01[i] === 1 ? FILLED : EMPTY;
        if (verify(grid)) return { grid, solved: true, work, nodes: restart };
      }
      if (cost < bestCost) {
        bestCost = cost;
        bestGrid = grid01.slice();
      }
    }
    const grid = new Int8Array(W * H);
    if (bestGrid) for (let i = 0; i < bestGrid.length; i++) grid[i] = bestGrid[i] === 1 ? FILLED : EMPTY;
    return { grid, solved: false, work, nodes: maxRestarts, bestCost };
  }

  // ---- WalkSAT-style local search with DP-table flip evaluation ----
  // Per line: forward/backward min-mismatch DP tables. Flip delta for a
  // cell computed in O(k) from tables; tables rebuilt only for the two
  // lines touched by an accepted flip.

  function buildTables(line01, clue) {
    const L = line01.length;
    const k = clue.length;
    work += (k + 1) * (L + 1) * 2;
    const ones = new Int32Array(L + 1);
    for (let i = 0; i < L; i++) ones[i + 1] = ones[i] + line01[i];
    const W1 = L + 1;
    const W2 = L + 2;
    const F = new Int32Array((k + 1) * W1);
    const B = new Int32Array((k + 1) * W2);
    const INF = 1e9;
    for (let i = 0; i <= L; i++) F[i] = ones[i];
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1;
      const prev = (j - 1) * W1;
      F[base] = INF;
      for (let i = 1; i <= L; i++) {
        let best = F[base + i - 1] + line01[i - 1];
        const s = i - len;
        if (s >= 0) {
          const blockCost = len - (ones[i] - ones[s]);
          let v;
          if (j === 1) v = F[s] + blockCost;
          else if (s >= 1) v = F[prev + s - 1] + line01[s - 1] + blockCost;
          else v = INF;
          if (v < best) best = v;
        }
        F[base + i] = best;
      }
    }
    const kBase = k * W2;
    for (let i = 0; i <= L; i++) B[kBase + i] = ones[L] - ones[i];
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * W2;
      const next = (j + 1) * W2;
      B[base + L] = INF;
      for (let i = L - 1; i >= 0; i--) {
        let best = line01[i] + B[base + i + 1];
        const e = i + len;
        if (e <= L) {
          const blockCost = len - (ones[e] - ones[i]);
          let v;
          if (j === k - 1) v = blockCost + B[next + e];
          else if (e < L) v = blockCost + line01[e] + B[next + e + 1];
          else v = INF;
          if (v < best) best = v;
        }
        B[base + i] = best;
      }
    }
    return { F, B, ones, cost: F[k * W1 + L], L, k };
  }

  /** Min Hamming cost of line (original) among placements with cell c = v. */
  function costWithCell(tab, line01, clue, c, v) {
    const { F, B, ones, L, k } = tab;
    const W1 = L + 1;
    const W2 = L + 2;
    const kBase = k * W2;
    let best = 1e9;
    if (v === 0) {
      for (let j = 0; j <= k; j++) {
        const val = F[j * W1 + c] + line01[c] + B[j * W2 + c + 1];
        if (val < best) best = val;
      }
    } else {
      for (let j = 0; j < k; j++) {
        const len = clue[j];
        const sMin = Math.max(0, c - len + 1);
        const sMax = Math.min(c, L - len);
        for (let s = sMin; s <= sMax; s++) {
          const e = s + len;
          const blockCost = len - (ones[e] - ones[s]);
          const left = j === 0 ? F[s] : s >= 1 ? F[j * W1 + s - 1] + line01[s - 1] : 1e9;
          const right = j === k - 1 ? B[kBase + e] : e < L ? line01[e] + B[(j + 1) * W2 + e + 1] : 1e9;
          const val = left + blockCost + right;
          if (val < best) best = val;
        }
      }
    }
    return best;
  }

  /**
   * WalkSAT/GSAT hybrid: steepest-descent flips evaluated via DP tables,
   * random walk steps when stuck, seeded restarts. Deterministic.
   */
  function solve11(budget, opts = {}) {
    work = 0;
    const maxFlips = opts.maxFlips ?? 200_000;
    const maxRestarts = opts.maxRestarts ?? 20;
    const walkProb = opts.walkProb ?? 0.15;
    let seed = (W * 1000003) ^ (H * 9176);
    for (const c of puzzle.rows) for (const v of c) seed = (seed * 31 + v) | 0;
    for (const c of puzzle.cols) for (const v of c) seed = (seed * 31 + v) | 0;

    let bestGrid = null;
    let bestCost = Infinity;

    for (let restart = 0; restart < maxRestarts; restart++) {
      if (work > budget) break;
      const rngState = { v: (seed ^ Math.imul(restart + 1, 2654435761)) | 0 };
      const nextRand = () => {
        rngState.v = (Math.imul(rngState.v, 1103515245) + 12345) | 0;
        return (rngState.v >>> 8) / 16777216;
      };
      const grid01 = new Uint8Array(W * H);
      if (restart === 0 && opts.initGrid01) {
        grid01.set(opts.initGrid01);
      } else {
        for (let y = 0; y < H; y++) {
          const r = samplePlacement(W, puzzle.rows[y], rngState.v);
          rngState.v = r.rng;
          grid01.set(r.out, y * W);
        }
      }
      // Build tables.
      const rowTab = new Array(H);
      const colTab = new Array(W);
      const rowLine = new Uint8Array(W);
      const colLine = new Uint8Array(H);
      let total = 0;
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) rowLine[x] = grid01[y * W + x];
        rowTab[y] = buildTables(rowLine, puzzle.rows[y]);
        total += rowTab[y].cost;
      }
      for (let x = 0; x < W; x++) {
        for (let y = 0; y < H; y++) colLine[y] = grid01[y * W + x];
        colTab[x] = buildTables(colLine, puzzle.cols[x]);
        total += colTab[x].cost;
      }
      let solved = total === 0;
      let sinceImprove = 0;
      let localBest = total;
      for (let flip = 0; flip < maxFlips && !solved; flip++) {
        if (work > budget) break;
        // Gather candidate cells: cells in violated lines.
        // Evaluate flip deltas; pick best (seeded tie-break via reservoir).
        let bestDelta = Infinity;
        let bestCell = -1;
        let tieCount = 0;
        const consider = (idx) => {
          const x = idx % W;
          const y = (idx / W) | 0;
          const cur = grid01[idx];
          for (let xx = 0; xx < W; xx++) rowLine[xx] = grid01[y * W + xx];
          for (let yy = 0; yy < H; yy++) colLine[yy] = grid01[yy * W + x];
          work += (rowTab[y].k + colTab[x].k) * 8;
          const dRow = Math.min(
            costWithCell(rowTab[y], rowLine, puzzle.rows[y], x, 1 - cur) - 1,
            costWithCell(rowTab[y], rowLine, puzzle.rows[y], x, cur) + 1
          ) - rowTab[y].cost;
          const dCol = Math.min(
            costWithCell(colTab[x], colLine, puzzle.cols[x], y, 1 - cur) - 1,
            costWithCell(colTab[x], colLine, puzzle.cols[x], y, cur) + 1
          ) - colTab[x].cost;
          const delta = dRow + dCol;
          if (delta < bestDelta) {
            bestDelta = delta;
            bestCell = idx;
            tieCount = 1;
          } else if (delta === bestDelta) {
            tieCount++;
            if (nextRand() < 1 / tieCount) bestCell = idx;
          }
        };
        // To bound per-flip cost, evaluate all cells of violated lines but
        // cap: if too many, sample lines. (Large puzzles: most lines violated
        // early; evaluating all 4000 cells × O(k) is the steepest descent.)
        const seen = new Uint8Array(W * H);
        for (let y = 0; y < H; y++) {
          if (rowTab[y].cost === 0) continue;
          for (let x = 0; x < W; x++) {
            const idx = y * W + x;
            if (!seen[idx]) { seen[idx] = 1; consider(idx); }
          }
        }
        for (let x = 0; x < W; x++) {
          if (colTab[x].cost === 0) continue;
          for (let y = 0; y < H; y++) {
            const idx = y * W + x;
            if (!seen[idx]) { seen[idx] = 1; consider(idx); }
          }
        }
        if (bestCell < 0) break;
        let cellToFlip = bestCell;
        if (bestDelta > 0 && nextRand() < walkProb) {
          // Random walk: random cell in a random violated line.
          const vy = [];
          for (let y = 0; y < H; y++) if (rowTab[y].cost > 0) vy.push(y);
          const vx = [];
          for (let x = 0; x < W; x++) if (colTab[x].cost > 0) vx.push(x);
          if (vy.length > 0 && (vx.length === 0 || nextRand() < 0.5)) {
            const y = vy[(nextRand() * vy.length) | 0];
            cellToFlip = y * W + ((nextRand() * W) | 0);
          } else if (vx.length > 0) {
            const x = vx[(nextRand() * vx.length) | 0];
            cellToFlip = ((nextRand() * H) | 0) * W + x;
          }
        }
        const fx = cellToFlip % W;
        const fy = (cellToFlip / W) | 0;
        grid01[cellToFlip] ^= 1;
        total -= rowTab[fy].cost + colTab[fx].cost;
        for (let xx = 0; xx < W; xx++) rowLine[xx] = grid01[fy * W + xx];
        rowTab[fy] = buildTables(rowLine, puzzle.rows[fy]);
        for (let yy = 0; yy < H; yy++) colLine[yy] = grid01[yy * W + fx];
        colTab[fx] = buildTables(colLine, puzzle.cols[fx]);
        total += rowTab[fy].cost + colTab[fx].cost;
        if (total === 0) { solved = true; break; }
        if (total < localBest) { localBest = total; sinceImprove = 0; }
        else sinceImprove++;
        if (sinceImprove > 4000) break; // restart
      }
      if (total < bestCost) {
        bestCost = total;
        bestGrid = grid01.slice();
      }
      if (solved) {
        const grid = new Int8Array(W * H);
        for (let i = 0; i < grid01.length; i++) grid[i] = grid01[i] === 1 ? FILLED : EMPTY;
        if (verify(grid)) return { grid, solved: true, work, nodes: restart };
      }
    }
    const grid = new Int8Array(W * H);
    if (bestGrid) for (let i = 0; i < bestGrid.length; i++) grid[i] = bestGrid[i] === 1 ? FILLED : EMPTY;
    return { grid, solved: false, work, nodes: maxRestarts, bestCost };
  }

  /**
   * Focused WalkSAT: init via POCS, then repeatedly pick a violated line
   * and flip its best cell (or random with walkProb). Flip deltas via DP
   * tables. Deterministic; budget in work units.
   */
  function solve12(budget, opts = {}) {
    work = 0;
    const maxFlips = opts.maxFlips ?? 1_000_000;
    const maxRestarts = opts.maxRestarts ?? 20;
    const walkProb = opts.walkProb ?? 0.1;
    const pocsRounds = opts.pocsRounds ?? 80;
    let seed = (W * 1000003) ^ (H * 9176);
    for (const c of puzzle.rows) for (const v of c) seed = (seed * 31 + v) | 0;
    for (const c of puzzle.cols) for (const v of c) seed = (seed * 31 + v) | 0;

    let bestGrid = null;
    let bestCost = Infinity;

    for (let restart = 0; restart < maxRestarts; restart++) {
      if (work > budget) break;
      const rngState = { v: (seed ^ Math.imul(restart + 1, 2654435761)) | 0 };
      const nextRand = () => {
        rngState.v = (Math.imul(rngState.v, 1103515245) + 12345) | 0;
        return (rngState.v >>> 8) / 16777216;
      };
      const grid01 = new Uint8Array(W * H);
      if (restart === 0 && opts.initGrid01) {
        grid01.set(opts.initGrid01);
      } else {
        for (let y = 0; y < H; y++) {
          const r = samplePlacement(W, puzzle.rows[y], rngState.v);
          rngState.v = r.rng;
          grid01.set(r.out, y * W);
        }
      }
      pocsRun(grid01, pocsRounds, restart > 0 ? rngState : null, budget);
      const rowTab = new Array(H);
      const colTab = new Array(W);
      const rowLine = new Uint8Array(W);
      const colLine = new Uint8Array(H);
      let total = 0;
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) rowLine[x] = grid01[y * W + x];
        rowTab[y] = buildTables(rowLine, puzzle.rows[y]);
        total += rowTab[y].cost;
      }
      for (let x = 0; x < W; x++) {
        for (let y = 0; y < H; y++) colLine[y] = grid01[y * W + x];
        colTab[x] = buildTables(colLine, puzzle.cols[x]);
        total += colTab[x].cost;
      }
      let solved = total === 0;
      let localBest = total;
      let sinceImprove = 0;
      const flipDelta = (idx) => {
        const x = idx % W;
        const y = (idx / W) | 0;
        const cur = grid01[idx];
        for (let xx = 0; xx < W; xx++) rowLine[xx] = grid01[y * W + xx];
        for (let yy = 0; yy < H; yy++) colLine[yy] = grid01[yy * W + x];
        work += (rowTab[y].k + colTab[x].k) * 8;
        const dRow = Math.min(
          costWithCell(rowTab[y], rowLine, puzzle.rows[y], x, 1 - cur) - 1,
          costWithCell(rowTab[y], rowLine, puzzle.rows[y], x, cur) + 1
        ) - rowTab[y].cost;
        const dCol = Math.min(
          costWithCell(colTab[x], colLine, puzzle.cols[x], y, 1 - cur) - 1,
          costWithCell(colTab[x], colLine, puzzle.cols[x], y, cur) + 1
        ) - colTab[x].cost;
        return dRow + dCol;
      };
      for (let flip = 0; flip < maxFlips && !solved; flip++) {
        if (work > budget) break;
        // Pick a random violated line.
        let cells = null;
        for (let tries = 0; tries < 30 && !cells; tries++) {
          if (nextRand() < 0.5) {
            const y = (nextRand() * H) | 0;
            if (rowTab[y].cost > 0) {
              cells = [];
              for (let x = 0; x < W; x++) cells.push(y * W + x);
            }
          } else {
            const x = (nextRand() * W) | 0;
            if (colTab[x].cost > 0) {
              cells = [];
              for (let y = 0; y < H; y++) cells.push(y * W + x);
            }
          }
        }
        if (!cells) break;
        let cellToFlip;
        if (nextRand() < walkProb) {
          cellToFlip = cells[(nextRand() * cells.length) | 0];
        } else {
          let bestDelta = Infinity;
          let tieCount = 0;
          cellToFlip = cells[0];
          for (const idx of cells) {
            const d = flipDelta(idx);
            if (d < bestDelta) { bestDelta = d; cellToFlip = idx; tieCount = 1; }
            else if (d === bestDelta) { tieCount++; if (nextRand() < 1 / tieCount) cellToFlip = idx; }
          }
        }
        const fx = cellToFlip % W;
        const fy = (cellToFlip / W) | 0;
        grid01[cellToFlip] ^= 1;
        total -= rowTab[fy].cost + colTab[fx].cost;
        for (let xx = 0; xx < W; xx++) rowLine[xx] = grid01[fy * W + xx];
        rowTab[fy] = buildTables(rowLine, puzzle.rows[fy]);
        for (let yy = 0; yy < H; yy++) colLine[yy] = grid01[yy * W + fx];
        colTab[fx] = buildTables(colLine, puzzle.cols[fx]);
        total += rowTab[fy].cost + colTab[fx].cost;
        if (total === 0) { solved = true; break; }
        if (total < localBest) { localBest = total; sinceImprove = 0; }
        else sinceImprove++;
        if (sinceImprove > 20000) break;
      }
      if (total < bestCost) {
        bestCost = total;
        bestGrid = grid01.slice();
      }
      if (solved) {
        const grid = new Int8Array(W * H);
        for (let i = 0; i < grid01.length; i++) grid[i] = grid01[i] === 1 ? FILLED : EMPTY;
        if (verify(grid)) return { grid, solved: true, work, nodes: restart };
      }
    }
    const grid = new Int8Array(W * H);
    if (bestGrid) for (let i = 0; i < bestGrid.length; i++) grid[i] = bestGrid[i] === 1 ? FILLED : EMPTY;
    return { grid, solved: false, work, nodes: maxRestarts, bestCost };
  }

  // ---- Weighted POCS (alternating argmax projections) ----
  const wCostF = new Float64Array((maxK + 1) * (maxL + 1));
  const wChoice = new Int8Array((maxK + 1) * (maxL + 1));
  const logFillPre = new Float64Array(maxL + 1);
  const logEmptyPre = new Float64Array(maxL + 1);

  /** Max-weight placement for a line given soft weights w; writes 0/1 to out. */
  function lineArgmax(wLine, clue, out) {
    const L = wLine.length;
    const k = clue.length;
    work += (k + 1) * (L + 1);
    const EPS = 1e-9;
    logFillPre[0] = 0;
    logEmptyPre[0] = 0;
    for (let i = 0; i < L; i++) {
      const wi = Math.min(1 - EPS, Math.max(EPS, wLine[i]));
      logFillPre[i + 1] = logFillPre[i] - Math.log(wi);
      logEmptyPre[i + 1] = logEmptyPre[i] - Math.log(1 - wi);
    }
    const W1 = L + 1;
    const INF = 1e18;
    wCostF.fill(INF, 0, (k + 1) * W1);
    for (let i = 0; i <= L; i++) wCostF[i] = logEmptyPre[i];
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let best = wCostF[base + i - 1] + (logEmptyPre[i] - logEmptyPre[i - 1]);
        let choice = 0;
        const s = i - len;
        if (s >= 0) {
          const blockCost = logFillPre[i] - logFillPre[s];
          let v;
          if (j === 1) v = wCostF[s] + blockCost;
          else if (s >= 1) v = wCostF[prev + s - 1] + (logEmptyPre[s] - logEmptyPre[s - 1]) + blockCost;
          else v = INF;
          if (v < best) { best = v; choice = 1; }
        }
        wCostF[base + i] = best;
        wChoice[base + i] = choice;
      }
    }
    out.fill(0, 0, L);
    let j = k;
    let i = L;
    while (j > 0) {
      if (wChoice[j * W1 + i] === 1) {
        const len = clue[j - 1];
        for (let t = i - len; t < i; t++) out[t] = 1;
        i = j === 1 ? i - len : i - len - 1;
        j--;
      } else i--;
    }
    return wCostF[k * W1 + L];
  }

  /**
   * Weighted alternating projections: soft weights w; each pass replaces
   * every line by its max-weight placement (damped into w). Threshold
   * check periodically. Seeded restarts. Deterministic.
   */
  function solve13(budget, opts = {}) {
    work = 0;
    const maxRounds = opts.maxRounds ?? 600;
    const maxRestarts = opts.maxRestarts ?? 20;
    const damp = opts.damp ?? 0.3;
    let seed = (W * 1000003) ^ (H * 9176);
    for (const c of puzzle.rows) for (const v of c) seed = (seed * 31 + v) | 0;
    for (const c of puzzle.cols) for (const v of c) seed = (seed * 31 + v) | 0;

    const wLine = new Float64Array(maxL);
    const out01 = new Uint8Array(maxL);
    let bestGrid = null;
    let bestCost = Infinity;

    for (let restart = 0; restart < maxRestarts; restart++) {
      if (work > budget) break;
      const rngState = { v: (seed ^ Math.imul(restart + 1, 2654435761)) | 0 };
      const nextRand = () => {
        rngState.v = (Math.imul(rngState.v, 1103515245) + 12345) | 0;
        return (rngState.v >>> 8) / 16777216;
      };
      const w = new Float64Array(W * H);
      for (let i = 0; i < w.length; i++) w[i] = restart === 0 ? 0.5 : 0.5 + (nextRand() - 0.5) * 0.4;
      let solved = false;
      for (let round = 0; round < maxRounds; round++) {
        if (work > budget) break;
        for (let y = 0; y < H; y++) {
          for (let x = 0; x < W; x++) wLine[x] = w[y * W + x];
          lineArgmax(wLine.subarray(0, W), puzzle.rows[y], out01);
          for (let x = 0; x < W; x++) w[y * W + x] = damp * w[y * W + x] + (1 - damp) * out01[x];
        }
        for (let x = 0; x < W; x++) {
          for (let y = 0; y < H; y++) wLine[y] = w[y * W + x];
          lineArgmax(wLine.subarray(0, H), puzzle.cols[x], out01);
          for (let y = 0; y < H; y++) w[y * W + x] = damp * w[y * W + x] + (1 - damp) * out01[y];
        }
        if (round % 10 === 9 || round === maxRounds - 1) {
          const grid01 = new Uint8Array(W * H);
          for (let i = 0; i < w.length; i++) grid01[i] = w[i] >= 0.5 ? 1 : 0;
          const cost = gridCost01(grid01);
          if (cost < bestCost) {
            bestCost = cost;
            bestGrid = grid01.slice();
          }
          if (cost === 0) { solved = true; break; }
        }
      }
      if (solved) {
        const grid = new Int8Array(W * H);
        for (let i = 0; i < bestGrid.length; i++) grid[i] = bestGrid[i] === 1 ? FILLED : EMPTY;
        if (verify(grid)) return { grid, solved: true, work, nodes: restart };
      }
    }
    const grid = new Int8Array(W * H);
    if (bestGrid) for (let i = 0; i < bestGrid.length; i++) grid[i] = bestGrid[i] === 1 ? FILLED : EMPTY;
    return { grid, solved: false, work, nodes: maxRestarts, bestCost };
  }

  /**
   * POCS + band repair: get a near-solution via POCS, then re-solve
   * horizontal/vertical bands exactly (cells outside band frozen to POCS
   * values) with probing DFS. Slide bands until solved or budget out.
   */
  function solve14(budget, opts = {}) {
    work = 0;
    const pocsRounds = opts.pocsRounds ?? 200;
    const bandHeights = opts.bandHeights ?? [14, 22, 34];
    const probeUnknownMax = opts.probeUnknownMax ?? 400;
    // POCS phase (reuse solve9 logic inline via pocsRun on random-row init).
    let seed = (W * 1000003) ^ (H * 9176);
    for (const c of puzzle.rows) for (const v of c) seed = (seed * 31 + v) | 0;
    for (const c of puzzle.cols) for (const v of c) seed = (seed * 31 + v) | 0;
    const rngState = { v: seed | 0 };
    const grid01 = new Uint8Array(W * H);
    for (let y = 0; y < H; y++) {
      const r = samplePlacement(W, puzzle.rows[y], rngState.v);
      rngState.v = r.rng;
      grid01.set(r.out, y * W);
    }
    let cost = pocsRun(grid01, pocsRounds, null, budget);
    const toGrid = (g01) => {
      const g = new Int8Array(W * H);
      for (let i = 0; i < g01.length; i++) g[i] = g01[i] === 1 ? FILLED : EMPTY;
      return g;
    };
    if (cost === 0) {
      const g = toGrid(grid01);
      if (verify(g)) return { grid: g, solved: true, work, nodes: 0 };
    }
    let nodes = 0;
    let improved = true;
    let rounds = 0;
    while (improved && work <= budget && rounds < 6) {
      improved = false;
      rounds++;
      for (const bh of bandHeights) {
        // Horizontal bands.
        for (let s = 0; s < H; s += Math.max(1, (bh / 2) | 0)) {
          if (work > budget) break;
          const e = Math.min(H, s + bh);
          const partial = toGrid(grid01);
          for (let y = s; y < e; y++) for (let x = 0; x < W; x++) partial[y * W + x] = UNKNOWN;
          const share = Math.min(budget, work + Math.max(20_000_000, ((budget - work) / 8) | 0));
          const res = searchProbe(partial, share, probeUnknownMax);
          nodes += res.nodes;
          if (res.grid) {
            const g = res.grid;
            if (verify(g)) return { grid: g, solved: true, work, nodes };
          }
          // Even if band not fully solved, searchProbe may have found a
          // solved grid only; otherwise discard (partial unsolved).
        }
        // Vertical bands.
        for (let s = 0; s < W; s += Math.max(1, (bh / 2) | 0)) {
          if (work > budget) break;
          const e = Math.min(W, s + bh);
          const partial = toGrid(grid01);
          for (let y = 0; y < H; y++) for (let x = s; x < e; x++) partial[y * W + x] = UNKNOWN;
          const share = Math.min(budget, work + Math.max(20_000_000, ((budget - work) / 8) | 0));
          const res = searchProbe(partial, share, probeUnknownMax);
          nodes += res.nodes;
          if (res.grid) {
            const g = res.grid;
            if (verify(g)) return { grid: g, solved: true, work, nodes };
          }
        }
      }
    }
    return { grid: toGrid(grid01), solved: false, work, nodes, bestCost: cost };
  }

  /**
   * Enumerate placements of a clue within Hamming distance D of a target
   * 0/1 line, sorted by Hamming ascending, capped at `cap`.
   */
  function placementsNear(target01, clue, D, cap) {
    const L = target01.length;
    const k = clue.length;
    const results = [];
    const cur = new Uint8Array(L);
    const sufMin = new Int32Array(k + 1);
    for (let j = k - 1; j >= 0; j--) sufMin[j] = sufMin[j + 1] + clue[j] + (j < k - 1 ? 1 : 0);
    // suffix ones of target for lower-bound pruning
    const sufOnes = new Int32Array(L + 1);
    for (let i = L - 1; i >= 0; i--) sufOnes[i] = sufOnes[i + 1] + target01[i];
    function rec(j, pos, cost) {
      if (results.length >= cap * 4) return;
      if (j === k) {
        let c = cost;
        for (let i = pos; i < L; i++) { cur[i] = 0; c += target01[i]; }
        if (c <= D) results.push({ p: cur.slice(), d: c });
        return;
      }
      const len = clue[j];
      const latest = L - sufMin[j];
      for (let s = pos; s <= latest; s++) {
        // cost of empties pos..s-1 + block s..s+len-1 + separator
        let c = cost;
        for (let i = pos; i < s; i++) c += target01[i];
        for (let i = s; i < s + len; i++) c += 1 - target01[i];
        if (s + len < L) c += target01[s + len];
        if (c > D) {
          // As s grows, empty-cost grows by target01[s-1] each step; not
          // monotone overall, so cannot break; just skip.
          continue;
        }
        for (let i = pos; i < s; i++) cur[i] = 0;
        for (let i = s; i < s + len; i++) cur[i] = 1;
        if (s + len < L) cur[s + len] = 0;
        rec(j + 1, s + len < L ? s + len + 1 : s + len, c);
        if (results.length >= cap * 4) return;
      }
    }
    rec(0, 0, 0);
    results.sort((a, b) => a.d - b.d);
    return results.slice(0, cap).map((r) => r.p);
  }

  /**
   * Row-DFS with POCS guidance: POCS (row-last) gives rows-valid grid;
   * DFS assigns each row a placement near its POCS row, pruning by column
   * feasibility (partial-column DP). Escalates Hamming bound D on failure.
   */
  function solve15(budget, opts = {}) {
    work = 0;
    const pocsRounds = opts.pocsRounds ?? 200;
    const capPerRow = opts.capPerRow ?? 400;
    const bounds = opts.bounds ?? [4, 6, 8, 12];
    let seed = (W * 1000003) ^ (H * 9176);
    for (const c of puzzle.rows) for (const v of c) seed = (seed * 31 + v) | 0;
    for (const c of puzzle.cols) for (const v of c) seed = (seed * 31 + v) | 0;
    const rngState = { v: seed | 0 };

    // POCS init.
    const grid01 = new Uint8Array(W * H);
    for (let y = 0; y < H; y++) {
      const r = samplePlacement(W, puzzle.rows[y], rngState.v);
      rngState.v = r.rng;
      grid01.set(r.out, y * W);
    }
    pocsRun(grid01, pocsRounds, null, budget);
    // Final row projection so all rows are valid.
    {
      const rowLine = new Uint8Array(W);
      const projOut = new Uint8Array(maxL);
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) rowLine[x] = grid01[y * W + x];
        lineProject(rowLine, puzzle.rows[y], projOut, null);
        for (let x = 0; x < W; x++) grid01[y * W + x] = projOut[x];
      }
    }
    const toGrid = (g01) => {
      const g = new Int8Array(W * H);
      for (let i = 0; i < g01.length; i++) g[i] = g01[i] === 1 ? FILLED : EMPTY;
      return g;
    };
    if (verify(toGrid(grid01))) return { grid: toGrid(grid01), solved: true, work, nodes: 0 };

    // Column feasibility check for partial assignment.
    const colBuf = new Int8Array(H);
    const colOut = new Int8Array(H);
    function colsFeasible(assign, assigned) {
      for (let x = 0; x < W; x++) {
        for (let y = 0; y < H; y++) {
          colBuf[y] = assigned[y] ? (assign[y][x] === 1 ? FILLED : EMPTY) : UNKNOWN;
        }
        if (!analyzeLineBool(colBuf, puzzle.cols[x], colOut)) return false;
      }
      return true;
    }

    let totalNodes = 0;
    for (const D of bounds) {
      if (work > budget) break;
      // Precompute placements per row.
      const rowPlacements = new Array(H);
      const rowLine = new Uint8Array(W);
      let ok = true;
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) rowLine[x] = grid01[y * W + x];
        rowPlacements[y] = placementsNear(rowLine, puzzle.rows[y], D, capPerRow);
        if (rowPlacements[y].length === 0) { ok = false; break; }
      }
      if (!ok) continue;
      // Order rows by fewest placements.
      const order = Array.from({ length: H }, (_, y) => y).sort((a, b) => rowPlacements[a].length - rowPlacements[b].length);
      const assign = new Array(H).fill(null);
      const assigned = new Uint8Array(H);
      // Iterative DFS.
      const stack = [{ oi: 0, pi: 0 }];
      let found = null;
      while (stack.length > 0) {
        if (work > budget) break;
        const frame = stack[stack.length - 1];
        const y = order[frame.oi];
        if (frame.pi >= rowPlacements[y].length) {
          assign[y] = null;
          assigned[y] = 0;
          stack.pop();
          continue;
        }
        assign[y] = rowPlacements[y][frame.pi++];
        assigned[y] = 1;
        totalNodes++;
        if (!colsFeasible(assign, assigned)) {
          assign[y] = null;
          assigned[y] = 0;
          continue;
        }
        if (frame.oi === H - 1) {
          found = assign.slice();
          break;
        }
        stack.push({ oi: frame.oi + 1, pi: 0 });
      }
      if (found) {
        const g01 = new Uint8Array(W * H);
        for (let y = 0; y < H; y++) g01.set(found[y], y * W);
        const g = toGrid(g01);
        if (verify(g)) return { grid: g, solved: true, work, nodes: totalNodes };
      }
    }
    return { grid: toGrid(grid01), solved: false, work, nodes: totalNodes };
  }

  /**
   * LNS: POCS to a local optimum, then large-neighborhood iterations —
   * re-place 1-3 rows (or cols) with sampled valid placements, repair with
   * a few POCS rounds, keep improvements (restart from best on stagnation).
   * Deterministic; budget in work units.
   */
  function solve16(budget, opts = {}) {
    work = 0;
    const pocsRounds = opts.pocsRounds ?? 150;
    const repairRounds = opts.repairRounds ?? 12;
    let seed = (W * 1000003) ^ (H * 9176);
    for (const c of puzzle.rows) for (const v of c) seed = (seed * 31 + v) | 0;
    for (const c of puzzle.cols) for (const v of c) seed = (seed * 31 + v) | 0;
    const rngState = { v: seed | 0 };
    const nextRand = () => {
      rngState.v = (Math.imul(rngState.v, 1103515245) + 12345) | 0;
      return (rngState.v >>> 8) / 16777216;
    };
    const toGrid = (g01) => {
      const g = new Int8Array(W * H);
      for (let i = 0; i < g01.length; i++) g[i] = g01[i] === 1 ? FILLED : EMPTY;
      return g;
    };
    const grid01 = new Uint8Array(W * H);
    for (let y = 0; y < H; y++) {
      const r = samplePlacement(W, puzzle.rows[y], rngState.v);
      rngState.v = r.rng;
      grid01.set(r.out, y * W);
    }
    let bestCost = pocsRun(grid01, pocsRounds, null, budget);
    if (bestCost === 0) {
      const g = toGrid(grid01);
      if (verify(g)) return { grid: g, solved: true, work, nodes: 0 };
    }
    let bestGrid = grid01.slice();
    let iter = 0;
    let sinceImprove = 0;
    while (work <= budget) {
      iter++;
      const cand = bestGrid.slice();
      // Destroy: re-place a few random rows and/or cols.
      const nRows = 1 + ((nextRand() * 3) | 0);
      for (let t = 0; t < nRows; t++) {
        const y = (nextRand() * H) | 0;
        const r = samplePlacement(W, puzzle.rows[y], rngState.v);
        rngState.v = r.rng;
        cand.set(r.out, y * W);
      }
      if (nextRand() < 0.5) {
        const nCols = 1 + ((nextRand() * 3) | 0);
        for (let t = 0; t < nCols; t++) {
          const x = (nextRand() * W) | 0;
          const r = samplePlacement(H, puzzle.cols[x], rngState.v);
          rngState.v = r.rng;
          for (let y = 0; y < H; y++) cand[y * W + x] = r.out[y];
        }
      }
      const cost = pocsRun(cand, repairRounds, rngState, budget);
      if (cost === 0) {
        const g = toGrid(cand);
        if (verify(g)) return { grid: g, solved: true, work, nodes: iter };
      }
      if (cost < bestCost) {
        bestCost = cost;
        bestGrid = cand;
        sinceImprove = 0;
      } else {
        sinceImprove++;
        if (sinceImprove > 60) {
          // Full restart: fresh POCS from new random rows.
          for (let y = 0; y < H; y++) {
            const r = samplePlacement(W, puzzle.rows[y], rngState.v);
            rngState.v = r.rng;
            grid01.set(r.out, y * W);
          }
          const c2 = pocsRun(grid01, pocsRounds, rngState, budget);
          if (c2 === 0) {
            const g = toGrid(grid01);
            if (verify(g)) return { grid: g, solved: true, work, nodes: iter };
          }
          if (c2 < bestCost) { bestCost = c2; bestGrid = grid01.slice(); }
          sinceImprove = 0;
        }
      }
    }
    return { grid: toGrid(bestGrid), solved: false, work, nodes: iter, bestCost };
  }

  /**
   * Proper two-replica BP: row-factor and col-factor messages with cavity
   * priors (no double counting). Belief = normalized product of messages.
   * Periodic hardening + propagation; residual via probing DFS.
   */
  function solve17(budget, opts = {}) {
    work = 0;
    const maxRounds = opts.maxRounds ?? 300;
    const damp = opts.damp ?? 0.5;
    const hardenEvery = opts.hardenEvery ?? 30;
    const grid = new Int8Array(W * H);
    let st = propagate(grid, budget, null, null);
    if (st === 'solved') return { grid, solved: true, work, nodes: 0 };
    if (st !== 'stuck') return { grid, solved: false, work, nodes: 0 };

    const EPS = 1e-9;
    const mR = new Float64Array(W * H).fill(0.5);
    const mC = new Float64Array(W * H).fill(0.5);
    if (opts.seedInit) {
      let sv = opts.seedInit | 0;
      const rnd = () => { sv = (Math.imul(sv, 1103515245) + 12345) | 0; return (sv >>> 8) / 16777216; };
      for (let i = 0; i < mR.length; i++) { mR[i] = 0.3 + 0.4 * rnd(); mC[i] = 0.3 + 0.4 * rnd(); }
    }
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === FILLED) { mR[i] = 1; mC[i] = 1; }
      else if (grid[i] === EMPTY) { mR[i] = 0; mC[i] = 0; }
    }
    const lineW = new Float64Array(maxL);
    const marg = new Float64Array(maxL);
    const belief = new Float64Array(W * H);
    const reinf = new Float64Array(W * H).fill(1);
    const gamma = opts.reinforce ?? 0;
    const odds = (p) => { const q = Math.min(1 - EPS, Math.max(EPS, p)); return q / (1 - q); };
    const fromOdds = (o) => o / (1 + o);

    function updateBelief() {
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === FILLED) belief[i] = 1;
        else if (grid[i] === EMPTY) belief[i] = 0;
        else belief[i] = fromOdds(odds(mR[i]) * odds(mC[i]) * reinf[i]);
      }
      if (gamma > 0) {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] !== UNKNOWN) continue;
          reinf[i] *= Math.pow(odds(belief[i]), gamma);
          if (reinf[i] > 1e12) reinf[i] = 1e12;
          else if (reinf[i] < 1e-12) reinf[i] = 1e-12;
        }
      }
    }

    let bestCostSeen = Infinity;
    let stagnant = 0;
    for (let round = 0; round < maxRounds; round++) {
      if (work > budget) break;
      // Row factor messages (priors = col messages).
      let feasible = true;
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) { lineBuf[x] = grid[y * W + x]; lineW[x] = mC[y * W + x]; }
        const tot = weightedMarginals(lineBuf.subarray(0, W), lineW, puzzle.rows[y], marg);
        if (!(tot > 0)) { feasible = false; break; }
        for (let x = 0; x < W; x++) {
          const i = y * W + x;
          if (grid[i] !== UNKNOWN) continue;
          const newMsg = fromOdds(odds(marg[x]) / odds(mC[i]));
          mR[i] = damp * mR[i] + (1 - damp) * newMsg;
        }
      }
      if (!feasible) break;
      // Col factor messages (priors = row messages).
      for (let x = 0; x < W; x++) {
        for (let y = 0; y < H; y++) { lineBuf[y] = grid[y * W + x]; lineW[y] = mR[y * W + x]; }
        const tot = weightedMarginals(lineBuf.subarray(0, H), lineW, puzzle.cols[x], marg);
        if (!(tot > 0)) { feasible = false; break; }
        for (let y = 0; y < H; y++) {
          const i = y * W + x;
          if (grid[i] !== UNKNOWN) continue;
          const newMsg = fromOdds(odds(marg[y]) / odds(mR[i]));
          mC[i] = damp * mC[i] + (1 - damp) * newMsg;
        }
      }
      if (!feasible) break;
      updateBelief();
      if ((round + 1) % 20 === 0) {
        const g01c = new Uint8Array(W * H);
        for (let i = 0; i < grid.length; i++) g01c[i] = grid[i] === FILLED ? 1 : grid[i] === EMPTY ? 0 : belief[i] >= 0.5 ? 1 : 0;
        const c = gridCost01(g01c);
        if (c === 0) {
          const g = new Int8Array(W * H);
          for (let i = 0; i < g01c.length; i++) g[i] = g01c[i] === 1 ? FILLED : EMPTY;
          if (verify(g)) return { grid: g, solved: true, work, nodes: round };
        }
        if (c < bestCostSeen) { bestCostSeen = c; stagnant = 0; }
        else { stagnant += 20; if (stagnant >= 100) break; }
      }
      if ((round + 1) % hardenEvery === 0) {
        const ht = opts.hardenThreshold ?? 0.999;
        let hardened = 0;
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] !== UNKNOWN) continue;
          if (belief[i] > ht) { grid[i] = FILLED; hardened++; }
          else if (belief[i] < 1 - ht) { grid[i] = EMPTY; hardened++; }
        }
        if (hardened > 0) {
          st = propagate(grid, budget, null, null);
          if (st === 'solved') return { grid, solved: true, work, nodes: round };
          if (st !== 'stuck') break;
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === FILLED) { mR[i] = 1; mC[i] = 1; }
            else if (grid[i] === EMPTY) { mR[i] = 0; mC[i] = 0; }
          }
        }
      }
    }
    updateBelief();
    // Threshold check.
    const g01 = new Uint8Array(W * H);
    for (let i = 0; i < grid.length; i++) g01[i] = grid[i] === FILLED ? 1 : grid[i] === EMPTY ? 0 : belief[i] >= 0.5 ? 1 : 0;
    const thrGrid = new Int8Array(W * H);
    for (let i = 0; i < g01.length; i++) thrGrid[i] = g01[i] === 1 ? FILLED : EMPTY;
    if (verify(thrGrid)) return { grid: thrGrid, solved: true, work, nodes: maxRounds };
    const cost = gridCost01(g01);
    // Residual: probing DFS guided by beliefs (least confident first).
    const s = searchBP(grid, belief, budget, opts.probeUnknownMax ?? 300, opts.branchOrder ?? 'least');
    if (s.grid) return { grid: s.grid, solved: true, work, nodes: maxRounds + s.nodes };
    return { grid: thrGrid, solved: false, work, nodes: maxRounds, bestCost: cost, belief: belief.slice() };
  }

  /**
   * Primary large-puzzle solver: two-replica BP (solve17) with fallbacks —
   * POCS+WalkSAT polish from the BP threshold grid, then a no-hardening BP
   * retry. Budget split: BP gets 70%, polish 20%, retry the rest.
   */
  function solve18(budget, opts = {}) {
    const r1 = solve17(Math.floor(budget * 0.7), opts);
    if (r1.solved) return r1;
    let spent = r1.work;
    let bestCost = r1.bestCost ?? Infinity;
    let bestGrid = r1.grid;
    // Polish from BP threshold grid.
    const g01 = new Uint8Array(W * H);
    for (let i = 0; i < r1.grid.length; i++) g01[i] = r1.grid[i] === FILLED ? 1 : 0;
    const r2 = solve12(Math.floor(budget * 0.2), { initGrid01: g01, pocsRounds: 30, maxRestarts: 4, maxFlips: 300_000 });
    spent += r2.work;
    if (r2.solved) return { grid: r2.grid, solved: true, work: spent, nodes: r1.nodes + r2.nodes };
    if ((r2.bestCost ?? Infinity) < bestCost) { bestCost = r2.bestCost; bestGrid = r2.grid; }
    // Retry BP without hardening, different damping.
    const r3 = solve17(budget - spent, { ...opts, damp: 0.3, hardenEvery: 100000 });
    spent += r3.work;
    if (r3.solved) return { grid: r3.grid, solved: true, work: spent, nodes: r1.nodes + r3.nodes };
    if ((r3.bestCost ?? Infinity) < bestCost) { bestCost = r3.bestCost; bestGrid = r3.grid; }
    return { grid: bestGrid, solved: false, work: spent, nodes: r1.nodes, bestCost };
  }

  /**
   * BP + exact free-line repair: threshold the BP beliefs, free cells in
   * violated lines (escalating to uncertain cells), solve the freed region
   * exactly with probing DFS while the rest stays frozen.
   */
  function solve19(budget, opts = {}) {
    const r1 = solve17(Math.floor(budget * 0.55), opts);
    if (r1.solved) return r1;
    let totalWork = work; // continuous counter after solve17
    const thr = r1.grid;
    const belief = r1.belief;
    // Violated lines of threshold grid.
    const badRow = new Uint8Array(H);
    const badCol = new Uint8Array(W);
    for (let y = 0; y < H; y++) {
      if (!sameClue(lineClueOf(thr, y * W, 1, W), puzzle.rows[y])) badRow[y] = 1;
    }
    for (let x = 0; x < W; x++) {
      if (!sameClue(lineClueOf(thr, x, W, H), puzzle.cols[x])) badCol[x] = 1;
    }
    const modes = [
      (x, y) => badRow[y] || badCol[x],
      (x, y) => badRow[y] || badCol[x] || Math.abs(belief[y * W + x] - 0.5) < 0.25,
      (x, y) => Math.abs(belief[y * W + x] - 0.5) < 0.4,
    ];
    for (const isFree of modes) {
      if (totalWork > budget) break;
      const g2 = new Int8Array(W * H);
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          g2[y * W + x] = isFree(x, y) ? UNKNOWN : thr[y * W + x];
        }
      }
      const s = searchProbe(g2, budget, 500);
      totalWork = work;
      if (s.grid && verify(s.grid)) return { grid: s.grid, solved: true, work: totalWork, nodes: s.nodes };
    }
    // Last resort: polish from threshold grid.
    const g01 = new Uint8Array(W * H);
    for (let i = 0; i < thr.length; i++) g01[i] = thr[i] === FILLED ? 1 : 0;
    const r2 = solve12(budget - totalWork, { initGrid01: g01, pocsRounds: 30, maxRestarts: 4, maxFlips: 300_000 });
    totalWork += r2.work;
    if (r2.solved) return { grid: r2.grid, solved: true, work: totalWork, nodes: r2.nodes };
    return { grid: thr, solved: false, work: totalWork, nodes: r1.nodes, bestCost: Math.min(r1.bestCost ?? Infinity, r2.bestCost ?? Infinity) };
  }

  /**
   * Robust primary solver for medium/large puzzles.
   * Stage 1: two-replica BP, no hardening, decimation-style branching
   * (most-confident first) — solves all practice medium/large puzzles.
   * Stage 2: BP with hardening + least-confident branching (different basin).
   * Stage 3: POCS+WalkSAT polish from the best BP grid.
   */
  function solve20(budget, opts = {}) {
    const r1 = solve17(Math.floor(budget * 0.85), { maxRounds: 300, branchOrder: 'most', hardenEvery: 100000 });
    if (r1.solved) return r1;
    let spent = r1.work;
    let bestCost = r1.bestCost ?? Infinity;
    let bestGrid = r1.grid;
    const r2 = solve17(Math.floor(budget * 0.1), { maxRounds: 300 });
    spent += r2.work;
    if (r2.solved) return { grid: r2.grid, solved: true, work: spent, nodes: r1.nodes + r2.nodes };
    if ((r2.bestCost ?? Infinity) < bestCost) { bestCost = r2.bestCost; bestGrid = r2.grid; }
    const g01 = new Uint8Array(W * H);
    for (let i = 0; i < bestGrid.length; i++) g01[i] = bestGrid[i] === FILLED ? 1 : 0;
    const r3 = solve12(budget - spent, { initGrid01: g01, pocsRounds: 30, maxRestarts: 4, maxFlips: 300_000 });
    spent += r3.work;
    if (r3.solved) return { grid: r3.grid, solved: true, work: spent, nodes: r1.nodes + r3.nodes };
    if ((r3.bestCost ?? Infinity) < bestCost) { bestCost = r3.bestCost; bestGrid = r3.grid; }
    return { grid: bestGrid, solved: false, work: spent, nodes: r1.nodes, bestCost };
  }

  return { solve, solve2, solve3, solve4, solve5, solve6, solve7, solve8, solve9, solve10, solve11, solve12, solve13, solve14, solve15, solve16, solve17, solve18, solve19, solve20, debugBP, verify, _test: { weightedMarginals, analyzeLine, lineCostI, lineProject, buildTables, costWithCell }, probeOnly: (budget) => {
    work = 0;
    const grid = new Int8Array(W * H);
    const st = probeAll(grid, budget);
    return { grid, status: st, work, unknowns: countUnknown(grid) };
  }, propagateOnly: (budget) => {
    work = 0;
    const grid = new Int8Array(W * H);
    const st = propagate(grid, budget, null, null);
    return { grid, status: st, work, unknowns: countUnknown(grid) };
  }, propagateGrid: (grid, budget) => {
    work = 0;
    const st = propagate(grid, budget, null, null);
    return { grid, status: st, work, unknowns: countUnknown(grid) };
  }, searchProbeGrid: (grid, budget, probeUnknownMax) => {
    work = 0;
    const s = searchProbe(grid, budget, probeUnknownMax ?? 500);
    return { grid: s.grid, nodes: s.nodes, work, solved: !!s.grid && verify(s.grid) };
  } };
}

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

// ---- Entry main: read /input/iNNN/puzzle.txt, write /output/iNNN/solution.txt ----
// Deterministic: all budgets count DP-cell work, never the clock.

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Global work budget in DP cells. Calibrated on this VM (taskset -c 0):
// the full practice set uses ~440M units (~13 s CPU); the grader CPU is
// slower (>=1.58x) with a 60 s wall, leaving headroom for a harder final set.
const GLOBAL_WORK = 550_000_000;

function pass1Cap(puzzle) {
  const side = Math.max(puzzle.width, puzzle.height);
  if (side <= 30) return 3_000_000;
  if (side <= 52) return 80_000_000;
  return 260_000_000;
}

function solveInstance(puzzle, budget) {
  const side = Math.max(puzzle.width, puzzle.height);
  const solver = makeSolver(puzzle);
  if (side <= 30) {
    return solver.solve2(budget, { probeUnknownMax: 120 });
  }
  return solver.solve20(budget);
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
  entries.sort((a, b) => {
    const ca = a.puzzle ? a.puzzle.width * a.puzzle.height : Infinity;
    const cb = b.puzzle ? b.puzzle.width * b.puzzle.height : Infinity;
    if (ca !== cb) return ca - cb;
    return a.id < b.id ? -1 : a.id > b.id ? 1 : 0;
  });
  let remaining = GLOBAL_WORK;
  for (const e of entries) {
    if (e.puzzle === null) {
      writeSolution(e.id, '.\n');
      e.solved = true;
      continue;
    }
    const budget = Math.max(0, Math.min(pass1Cap(e.puzzle), remaining));
    const res = solveInstance(e.puzzle, budget);
    remaining -= res.work;
    e.solved = res.solved;
    writeSolution(e.id, gridText(e.puzzle, res.grid));
  }
  for (const e of entries) {
    if (e.solved || e.puzzle === null || remaining <= 0) continue;
    const budget = Math.min(120_000_000, remaining);
    const res = solveInstance(e.puzzle, budget);
    remaining -= res.work;
    if (res.solved) {
      e.solved = true;
      writeSolution(e.id, gridText(e.puzzle, res.grid));
    }
  }
}

main();
