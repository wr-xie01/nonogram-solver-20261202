// Nonogram solver: exact line solving (forward/backward DP) to a fixpoint,
// then deterministic depth-first search branching on whole-line placements
// of the line with the fewest consistent placements. No clock, no randomness:
// work is bounded by a global node budget shared across all instances, so two
// runs produce byte-identical output.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Global work budget (line solves) shared by every instance in the run,
// plus a per-puzzle cap so one hard puzzle cannot eat the whole run.
// Calibrated so the whole set finishes well inside the 60 s wall even on a
// slower machine: work is the only clock the program may use.
const BUDGET = { limit: 500000, perPuzzle: 180000, used: 0, puzzleStart: 0 };
function budgetHit() {
  return BUDGET.used > BUDGET.limit || BUDGET.used - BUDGET.puzzleStart > BUDGET.perPuzzle;
}

// Reusable scratch, sized for the largest lines (70 cells, ~35 blocks).
// solveLine / propagate / probe never re-enter, so sharing is safe.
const SCR = {
  preF: new Int32Array(128),
  preE: new Int32Array(128),
  fwd: new Uint8Array(64 * 128),
  bwd: new Uint8Array(64 * 130),
  canFill: new Uint8Array(128),
  rowBuf: new Int8Array(128),
  rowOut: new Int8Array(128),
  colBuf: new Int8Array(128),
  colOut: new Int8Array(128),
  dr: new Uint8Array(128),
  dc: new Uint8Array(128),
  cntPrev: new Float64Array(128),
  cntCur: new Float64Array(128),
};

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

// Solve one line exactly: write into `out` every cell all consistent
// placements agree on. Returns false on contradiction.
function solveLine(line, clue, out) {
  const L = line.length;
  const k = clue.length;
  const preF = SCR.preF;
  const preE = SCR.preE;
  for (let i = 0; i < L; i++) {
    preF[i + 1] = preF[i] + (line[i] === FILLED ? 1 : 0);
    preE[i + 1] = preE[i] + (line[i] === EMPTY ? 1 : 0);
  }
  const hasFilled = (a, b) => preF[b] - preF[a] > 0;
  const hasEmpty = (a, b) => preE[b] - preE[a] > 0;

  const W1 = L + 1;
  const fwd = SCR.fwd;
  for (let i = 0; i <= L; i++) fwd[i] = hasFilled(0, i) ? 0 : 1;
  for (let j = 1; j <= k; j++) fwd[j * W1] = 0; // no blocks fit in zero cells
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      if (line[i - 1] !== FILLED && fwd[j * W1 + i - 1]) ok = 1;
      if (!ok) {
        const s = i - len;
        if (s >= 0 && !hasEmpty(s, i)) {
          if (j === 1) ok = fwd[s] ? 1 : 0;
          else if (s >= 1 && line[s - 1] !== FILLED) ok = fwd[(j - 1) * W1 + s - 1] ? 1 : 0;
        }
      }
      fwd[j * W1 + i] = ok;
    }
  }
  if (!fwd[k * W1 + L]) return false;

  const W2 = L + 2;
  const bwd = SCR.bwd;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = hasFilled(i, L) ? 0 : 1;
  for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0; // blocks cannot fit in zero cells
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      if (line[i] !== FILLED && bwd[j * W2 + i + 1]) ok = 1;
      if (!ok) {
        const e = i + len;
        if (e <= L && !hasEmpty(i, e)) {
          if (j === k - 1) ok = bwd[k * W2 + e] ? 1 : 0;
          else if (e < L && line[e] !== FILLED) ok = bwd[(j + 1) * W2 + e + 1] ? 1 : 0;
        }
      }
      bwd[j * W2 + i] = ok;
    }
  }

  const canFill = SCR.canFill;
  canFill.fill(0, 0, L); // reset: only cells a valid placement covers are set below
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (hasEmpty(s, s + len)) continue;
      let left;
      if (j === 0) left = fwd[s] ? 1 : 0;
      else left = s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] ? 1 : 0;
      if (!left) continue;
      const e = s + len;
      let right;
      if (j === k - 1) right = bwd[k * W2 + e] ? 1 : 0;
      else right = e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] ? 1 : 0;
      if (!right) continue;
      for (let c = s; c < e; c++) canFill[c] = 1;
    }
  }
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) { out[c] = FILLED; continue; }
    let canEmpty = 0;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] && bwd[j * W2 + c + 1]) { canEmpty = 1; break; }
    }
    const cf = canFill[c] === 1;
    if (!canEmpty && !cf) return false;
    out[c] = cf && canEmpty ? UNKNOWN : cf ? FILLED : EMPTY;
  }
  return true;
}

// Line solving to a fixpoint on `grid` (in place). Returns
// 'solved' | 'stuck' | 'contradiction' | 'budget'.
function propagate(puzzle, grid, dirtyRows, dirtyCols) {
  const W = puzzle.width;
  const H = puzzle.height;
  const rowDirty = dirtyRows || new Uint8Array(H).fill(1);
  const colDirty = dirtyCols || new Uint8Array(W).fill(1);
  const rowBuf = SCR.rowBuf.subarray(0, W);
  const rowOut = SCR.rowOut.subarray(0, W);
  const colBuf = SCR.colBuf.subarray(0, H);
  const colOut = SCR.colOut.subarray(0, H);
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) { rowBuf[x] = grid[y * W + x]; if (rowBuf[x] === UNKNOWN) unknown++; }
      if (unknown === 0) continue;
      if (++BUDGET.used > BUDGET.limit || budgetHit()) return 'budget';
      if (!solveLine(rowBuf, puzzle.rows[y], rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) { grid[y * W + x] = rowOut[x]; colDirty[x] = 1; more = true; }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) { colBuf[y] = grid[y * W + x]; if (colBuf[y] === UNKNOWN) unknown++; }
      if (unknown === 0) continue;
      if (++BUDGET.used > BUDGET.limit || budgetHit()) return 'budget';
      if (!solveLine(colBuf, puzzle.cols[x], colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) { grid[y * W + x] = colOut[y]; rowDirty[y] = 1; more = true; }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verify(puzzle, grid) ? 'solved' : 'contradiction';
}

function lineClueOf(cells) {
  const out = [];
  let run = 0;
  for (const c of cells) {
    if (c === FILLED) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}

function verify(puzzle, grid) {
  const W = puzzle.width;
  const H = puzzle.height;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    if (!same(lineClueOf(grid.subarray(y * W, (y + 1) * W)), puzzle.rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    const col = new Int8Array(H);
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    if (!same(lineClueOf(col), puzzle.cols[x])) return false;
  }
  return true;
}

// Count consistent placements of a line, capped at cap+1.
function countPlacements(line, clue, cap) {
  const L = line.length;
  const k = clue.length;
  const preF = new Int32Array(L + 1);
  const preE = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    preF[i + 1] = preF[i] + (line[i] === FILLED ? 1 : 0);
    preE[i + 1] = preE[i] + (line[i] === EMPTY ? 1 : 0);
  }
  const hasFilled = (a, b) => preF[b] - preF[a] > 0;
  const hasEmpty = (a, b) => preE[b] - preE[a] > 0;
  const add = (a, b) => { const s = a + b; return s > cap ? cap + 1 : s; };
  let prev = SCR.cntPrev;
  let cur = SCR.cntCur;
  for (let i = 0; i <= L; i++) prev[i] = hasFilled(0, i) ? 0 : 1;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    cur = j % 2 === 1 ? SCR.cntCur : SCR.cntPrev;
    cur[0] = 0; // no blocks fit in zero cells
    for (let i = 1; i <= L; i++) {
      let v = 0;
      if (line[i - 1] !== FILLED) v = add(v, cur[i - 1]);
      const s = i - len;
      if (s >= 0 && !hasEmpty(s, i)) {
        if (j === 1) v = add(v, prev[s]);
        else if (s >= 1 && line[s - 1] !== FILLED) v = add(v, prev[s - 1]);
      }
      cur[i] = v;
    }
    const tmp = prev; prev = cur; cur = tmp;
  }
  return prev[L];
}

// Enumerate all placements of a line consistent with its known cells,
// as full line arrays (block cells FILLED, the rest EMPTY), in fixed order.
// Stops after `cap` placements.
function enumPlacements(line, clue, cap) {
  const L = line.length;
  const k = clue.length;
  const out = [];
  const cur = new Int8Array(L).fill(EMPTY);
  const preF = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) preF[i + 1] = preF[i] + (line[i] === FILLED ? 1 : 0);
  const hasFilled = (a, b) => preF[b] - preF[a] > 0;
  const rec = (j, startMin) => {
    if (out.length >= cap) return;
    if (j > 0 && line[startMin - 1] === FILLED) return; // separator cell must stay empty
    if (j === k) {
      if (hasFilled(startMin, L)) return;
      out.push(cur.slice());
      return;
    }
    const len = clue[j];
    for (let s = startMin; s + len <= L; s++) {
      if (hasFilled(startMin, s)) break;
      let blocked = false;
      for (let c = s; c < s + len; c++) if (line[c] === EMPTY) { blocked = true; break; }
      if (blocked) continue;
      for (let c = s; c < s + len; c++) cur[c] = FILLED;
      rec(j + 1, s + len + 1);
      for (let c = s; c < s + len; c++) cur[c] = EMPTY;
      if (out.length >= cap) return;
    }
  };
  rec(0, 0);
  return out;
}

// Pick the unsolved line (row or column) with the fewest consistent
// placements. Returns {isRow, index, count, line}.
function pickBranchLine(puzzle, grid) {
  const W = puzzle.width;
  const H = puzzle.height;
  let best = null;
  const consider = (isRow, index, cells, clue) => {
    let unknown = 0;
    for (let i = 0; i < cells.length; i++) if (cells[i] === UNKNOWN) unknown++;
    if (unknown === 0) return;
    const count = countPlacements(cells, clue, 65);
    if (count <= 1) return; // propagation would have settled it
    if (best === null || count < best.count) best = { isRow, index, count, line: cells.slice() };
  };
  const rowBuf = new Int8Array(W);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) rowBuf[x] = grid[y * W + x];
    consider(true, y, rowBuf, puzzle.rows[y]);
    if (best !== null && best.count === 2) return best;
  }
  const colBuf = new Int8Array(H);
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + x];
    consider(false, x, colBuf, puzzle.cols[x]);
    if (best !== null && best.count === 2) return best;
  }
  return best;
}

// Depth-first search. Returns a solved grid or null (budget / no solution
// found within budget).
function dfs(puzzle, grid) {
  const status = settle(puzzle, grid);
  if (status === 'solved') return grid;
  if (status !== 'stuck') return null;
  const branch = pickBranchLine(puzzle, grid);
  if (branch === null) return null;
  const W = puzzle.width;
  if (branch.count <= 64) {
    const placements = enumPlacements(branch.line, branch.isRow ? puzzle.rows[branch.index] : puzzle.cols[branch.index], 64);
    for (const pl of placements) {
      if (budgetHit()) return null;
      const g = grid.slice();
      if (branch.isRow) {
        for (let x = 0; x < W; x++) g[branch.index * W + x] = pl[x];
      } else {
        for (let y = 0; y < puzzle.height; y++) g[y * W + branch.index] = pl[y];
      }
      const r = dfs(puzzle, g);
      if (r !== null) return r;
    }
    return null;
  }
  // Too many placements: branch on a single cell of that line instead.
  const cells = branch.line;
  let cell = -1;
  for (let i = 0; i < cells.length; i++) if (cells[i] === UNKNOWN) { cell = i; break; }
  if (cell < 0) return null;
  for (const v of [FILLED, EMPTY]) {
    if (budgetHit()) return null;
    const g = grid.slice();
    if (branch.isRow) g[branch.index * W + cell] = v;
    else g[cell * W + branch.index] = v;
    const r = dfs(puzzle, g);
    if (r !== null) return r;
  }
  return null;
}

// Probing: try every unknown cell both ways (deterministic order). A value
// that contradicts is ruled out (the other trial's grid, with all its
// deductions, is kept); cells both trials agree on are kept. Repeats passes
// while a pass moves anything. Returns 'solved' | 'stuck' |
// 'contradiction' | 'budget'. The grid passed in must already be at a
// line-solving fixpoint.
function probe(puzzle, grid) {
  const W = puzzle.width;
  const H = puzzle.height;
  for (let moved = true; moved;) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (budgetHit()) return 'budget';
      const y = Math.floor(cell / W);
      const x = cell % W;
      const a = grid.slice();
      a[cell] = FILLED;
      const drA = SCR.dr;
      const dcA = SCR.dc;
      drA.fill(0, 0, H); dcA.fill(0, 0, W);
      drA[y] = 1; dcA[x] = 1;
      const sa = propagate(puzzle, a, drA, dcA);
      if (sa === 'solved') { grid.set(a); return 'solved'; }
      if (sa === 'budget') return 'budget';
      const b = grid.slice();
      b[cell] = EMPTY;
      const drB = SCR.dr;
      const dcB = SCR.dc;
      drB.fill(0, 0, H); dcB.fill(0, 0, W);
      drB[y] = 1; dcB[x] = 1;
      const sb = propagate(puzzle, b, drB, dcB);
      if (sb === 'solved') { grid.set(b); return 'solved'; }
      if (sb === 'budget') return 'budget';
      if (sa === 'contradiction' && sb === 'contradiction') return 'contradiction';
      if (sa === 'contradiction') {
        grid.set(b);
        moved = true;
        continue;
      }
      if (sb === 'contradiction') {
        grid.set(a);
        moved = true;
        continue;
      }
      let common = false;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN && a[i] !== UNKNOWN && a[i] === b[i]) { grid[i] = a[i]; common = true; }
      }
      if (common) {
        moved = true;
        const st = propagate(puzzle, grid);
        if (st === 'solved') return 'solved';
        if (st !== 'stuck') return st;
      }
    }
  }
  return 'stuck';
}

// Line solving, then probing, to a settled state.
function settle(puzzle, grid) {
  const st = propagate(puzzle, grid);
  if (st !== 'stuck') return st;
  return probe(puzzle, grid);
}

function solvePuzzle(puzzle) {
  BUDGET.puzzleStart = BUDGET.used;
  // Smaller grids are the ones this method can actually finish, so they get
  // the larger cap; the 60-70 tier gets a smaller lottery ticket each.
  BUDGET.perPuzzle = puzzle.width * puzzle.height <= 2500 ? 180000 : 90000;
  const grid = new Int8Array(puzzle.width * puzzle.height);
  // dfs settles (line solving + probing) before it branches.
  const r = dfs(puzzle, grid);
  if (r !== null) return r;
  // Best effort in the correct format: unknowns written as empty.
  return grid;
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const grid = solvePuzzle(puzzle);
  const rows = [];
  for (let y = 0; y < puzzle.height; y++) {
    let s = '';
    for (let x = 0; x < puzzle.width; x++) s += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    rows.push(s);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
}
