// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
// Own work, written for this competition. Single file, Node 22 stdlib only.
//
// Method (re-derived from first principles):
//  - Exact line solver: prefix/suffix DP over block placements, O(n*k) per
//    line, giving the forced cells of a line under its clue and the cells
//    already known. Placement counts use the same DP structure, capped.
//  - Propagation to a fixed point over rows and columns, worklist-driven
//    (only lines touching a changed cell are re-solved).
//  - Depth-first search branching on the line with the fewest consistent
//    placements (enumerated when few), else on the first unknown cell of
//    that line, values ordered by the line DP's true placement marginals,
//    with full seeded propagation after every single guessed cell.
//  - Deterministic throughout: fixed iteration order, work counted in line
//    solves (never the wall clock, never randomness, never the environment).
//    If the counted work budget for an instance runs out, the instance is
//    answered with its propagated partial grid (unknowns written as '.'): a
//    valid answer worth 0 for that instance, which keeps the whole set
//    answered instead of risking the 60 s wall for every instance.
//
// Usage: node main.ts  (reads /input/i001..i010/puzzle.txt, writes
// /output/<id>/solution.txt). MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR
// override the directories, as in the kit starter.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;

// Counted-work budget per instance, in line-solve operations (line solves
// and placement counts each count 1). Calibrated from local measurement:
// medium grids (<= 2500 cells) get the larger budget because probing them
// to completion is what makes them tractable (practice i005 needs ~75k);
// large grids cost more wall per operation and probing barely helps them,
// so they get the smaller budget and fail fast instead of eating the
// shared 60 s wall.
const WORK_BUDGET_SMALL = 150000;
const WORK_BUDGET_LARGE = 90000;
// Only enumerate a line's placements to branch on when there are at most
// this many; above it, branch on the best-split cell of the line instead.
const ENUM_LIMIT = 512;
// Placement-count cap used when choosing the branching line.
const COUNT_CAP = Number.MAX_SAFE_INTEGER;

type Clue = number[];

function parsePuzzle(text: string): { w: number; h: number; rows: Clue[]; cols: Clue[] } {
  const lines = text.trim().split('\n');
  const parts = lines[0]!.trim().split(/\s+/).map(Number);
  const w = parts[0]!;
  const h = parts[1]!;
  const clue = (l: string): Clue => {
    const t = l.trim();
    return t === '0' || t === '' ? [] : t.split(/\s+/).map(Number);
  };
  const rows: Clue[] = [];
  for (let y = 0; y < h; y++) rows.push(clue(lines[1 + y]!));
  const cols: Clue[] = [];
  for (let x = 0; x < w; x++) cols.push(clue(lines[1 + h + x]!));
  return { w, h, rows, cols };
}

function clueOfLine(cells: number[]): Clue {
  const out: number[] = [];
  let run = 0;
  for (const c of cells) {
    if (c === FILLED) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}

function sameClue(a: Clue, b: Clue): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

/**
 * Exact line solver: prefix/suffix DP over block placements.
 * P0[i][j]: first i cells use j blocks, ending between blocks.
 * P1[i][j]: first i cells use j blocks, block j-1 ending exactly at i.
 * S0[i][j]: cells i..n-1 use blocks j..k-1, starting between blocks.
 * S1[i][j]: cells i..n-1 use blocks j..k-1, block j starting exactly at i.
 * Scratch buffers are owned by the caller and reused across calls.
 */
class LineDP {
  nmax: number;
  kmax: number;
  p0: Uint8Array;
  p1: Uint8Array;
  s0: Uint8Array;
  s1: Uint8Array;
  blockOk: Uint8Array;
  c0: Float64Array;
  c1: Float64Array;
  known: Int8Array;
  forced: Int8Array;

  constructor(nmax: number, kmax: number) {
    this.nmax = nmax;
    this.kmax = kmax;
    const cells = (nmax + 1) * (kmax + 1);
    this.p0 = new Uint8Array(cells);
    this.p1 = new Uint8Array(cells);
    this.s0 = new Uint8Array(cells);
    this.s1 = new Uint8Array(cells);
    this.blockOk = new Uint8Array(nmax * kmax);
    this.c0 = new Float64Array(cells);
    this.c1 = new Float64Array(cells);
    this.known = new Int8Array(nmax);
    this.forced = new Int8Array(nmax);
  }

  private idx(i: number, j: number): number {
    return i * (this.kmax + 1) + j;
  }

  // Fill `forced` (length n, values -1/0/1) with the cells forced by `clue`
  // given `known`. Returns false on contradiction.
  solve(known: Int8Array, n: number, clue: Clue): boolean {
    const k = clue.length;
    const K = this.kmax + 1;
    const forced = this.forced;
    if (k === 0) {
      for (let i = 0; i < n; i++) {
        if (known[i] === FILLED) return false;
        forced[i] = EMPTY;
      }
      return true;
    }
    const p0 = this.p0;
    const p1 = this.p1;
    const s0 = this.s0;
    const s1 = this.s1;
    const blockOk = this.blockOk;
    p0.fill(0, 0, (n + 1) * K);
    p1.fill(0, 0, (n + 1) * K);
    s0.fill(0, 0, (n + 1) * K);
    s1.fill(0, 0, (n + 1) * K);
    // blockOk[s][j]: block j fits at [s, s+len) against known cells.
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      for (let s = 0; s + len <= n; s++) {
        let ok = 1;
        for (let t = s; t < s + len; t++) if (known[t] === EMPTY) { ok = 0; break; }
        blockOk[s * k + j] = ok;
      }
    }
    // Prefix DP.
    p0[0] = 1;
    for (let i = 0; i < n; i++) {
      for (let j = 0; j <= k; j++) {
        const base = i * K + j;
        if (p0[base] || p1[base]) {
          // Empty cell i.
          if (known[i] !== FILLED) p0[(i + 1) * K + j] = 1;
        }
        if (p0[base] && j < k) {
          // Block j starting at i.
          const len = clue[j]!;
          if (i + len <= n && blockOk[i * k + j]) p1[(i + len) * K + j + 1] = 1;
        }
      }
    }
    if (!p0[n * K + k] && !p1[n * K + k]) return false;
    // Suffix DP. S1[i][j]: block j starts at i; after it ends at e=i+len
    // the next cell must be empty (a separator) unless the line ends there
    // with the last block.
    s0[n * K + k] = 1;
    const afterBlock = (e: number, j1: number): boolean => {
      if (e === n) return j1 === k;
      return known[e] !== FILLED && s0[(e + 1) * K + j1] === 1;
    };
    for (let i = n - 1; i >= 0; i--) {
      for (let j = k; j >= 0; j--) {
        const base = i * K + j;
        let v = 0;
        if (j < k) {
          const len = clue[j]!;
          if (i + len <= n && blockOk[i * k + j] && afterBlock(i + len, j + 1)) v = 1;
          s1[base] = v;
        }
        if (v) s0[base] = 1;
        else if (known[i] !== FILLED && s0[(i + 1) * K + j]) s0[base] = 1;
      }
    }
    // Forced cells.
    for (let i = 0; i < n; i++) {
      let canFill = false;
      let canEmpty = false;
      if (known[i] !== EMPTY) {
        for (let j = 0; j < k; j++) {
          const len = clue[j]!;
          const sMin = Math.max(0, i - len + 1);
          const sMax = Math.min(i, n - len);
          for (let s = sMin; s <= sMax; s++) {
            if (blockOk[s * k + j] && p0[s * K + j] && afterBlock(s + len, j + 1)) { canFill = true; break; }
          }
          if (canFill) break;
        }
      }
      if (known[i] !== FILLED) {
        for (let j = 0; j <= k; j++) {
          if ((p0[i * K + j] || p1[i * K + j]) && s0[(i + 1) * K + j]) { canEmpty = true; break; }
        }
      }
      if (!canFill && !canEmpty) return false;
      forced[i] = canFill && !canEmpty ? FILLED : (!canFill && canEmpty ? EMPTY : UNKNOWN);
    }
    return true;
  }

  // Count consistent placements of `clue` over `known`, capped at cap+1.
  count(known: Int8Array, n: number, clue: Clue, cap: number): number {
    const k = clue.length;
    if (k === 0) {
      for (let i = 0; i < n; i++) if (known[i] === FILLED) return 0;
      return 1;
    }
    const K = this.kmax + 1;
    const c0 = this.c0;
    const c1 = this.c1;
    c0.fill(0, 0, (n + 1) * K);
    c1.fill(0, 0, (n + 1) * K);
    const add = (arr: Float64Array, i: number, j: number, v: number): void => {
      const nv = arr[i * K + j]! + v;
      arr[i * K + j] = nv > cap ? cap + 1 : nv;
    };
    c0[0] = 1;
    for (let i = 0; i < n; i++) {
      for (let j = 0; j <= k; j++) {
        const base = i * K + j;
        const ways = c0[base]! + c1[base]!;
        if (ways === 0) continue;
        if (known[i] !== FILLED) add(c0, i + 1, j, ways);
        if (j < k && c0[base]) {
          const len = clue[j]!;
          if (i + len <= n) {
            let ok = true;
            for (let t = i; t < i + len; t++) if (known[t] === EMPTY) { ok = false; break; }
            if (ok) add(c1, i + len, j + 1, c0[base]!);
          }
        }
      }
    }
    const total = c0[n * K + k]! + c1[n * K + k]!;
    return total > cap ? cap + 1 : total;
  }
}

// Enumerate every placement of `clue` over `known` (as filled/empty arrays),
// in deterministic order, up to `limit` placements. Caller only calls this
// when count() said there are few.
function enumeratePlacements(known: Int8Array, n: number, clue: Clue, limit: number): Int8Array[] {
  const out: Int8Array[] = [];
  const cur = new Int8Array(n);
  const k = clue.length;
  if (k === 0) {
    for (let i = 0; i < n; i++) if (known[i] === FILLED) return out;
    out.push(new Int8Array(n));
    return out;
  }
  const minLen = new Int32Array(k + 1);
  for (let j = k - 1; j >= 0; j--) minLen[j] = minLen[j + 1]! + clue[j]! + (j + 1 < k ? 1 : 0);
  function rec(j: number, pos: number): void {
    if (out.length >= limit) return;
    if (j === k) {
      for (let i = pos; i < n; i++) if (known[i] === FILLED) return;
      out.push(Int8Array.from(cur));
      return;
    }
    const len = clue[j]!;
    const last = n - minLen[j]!;
    for (let s = pos; s <= last; s++) {
      let ok = true;
      for (let i = pos; i < s; i++) if (known[i] === FILLED) { ok = false; break; }
      if (!ok) break;
      for (let i = s; i < s + len; i++) if (known[i] === EMPTY) { ok = false; break; }
      if (!ok) continue;
      if (s + len < n && known[s + len] === FILLED) continue;
      for (let i = s; i < s + len; i++) cur[i] = FILLED;
      rec(j + 1, s + len + 1);
      for (let i = s; i < s + len; i++) cur[i] = EMPTY;
      if (out.length >= limit) return;
    }
  }
  rec(0, 0);
  return out;
}

class BudgetExhausted extends Error {}

class PuzzleSolver {
  w: number;
  h: number;
  rows: Clue[];
  cols: Clue[];
  dp: LineDP;
  work: number;
  budget: number;
  lineKnown: Int8Array;
  dirtyRow: Uint8Array;
  dirtyCol: Uint8Array;
  rowStack: Int32Array;
  colStack: Int32Array;

  constructor(p: { w: number; h: number; rows: Clue[]; cols: Clue[] }, budget: number) {
    this.w = p.w;
    this.h = p.h;
    this.rows = p.rows;
    this.cols = p.cols;
    this.budget = budget;
    this.work = 0;
    let kmax = 0;
    for (const clue of [...p.rows, ...p.cols]) if (clue.length > kmax) kmax = clue.length;
    this.dp = new LineDP(Math.max(p.w, p.h), kmax);
    this.lineKnown = new Int8Array(Math.max(p.w, p.h));
    this.dirtyRow = new Uint8Array(p.h);
    this.dirtyCol = new Uint8Array(p.w);
    this.rowStack = new Int32Array(p.h);
    this.colStack = new Int32Array(p.w);
  }

  private tick(): void {
    this.work++;
    if (this.work > this.budget) throw new BudgetExhausted();
  }

  private rowKnown(grid: Int8Array, y: number, out: Int8Array): void {
    const off = y * this.w;
    for (let x = 0; x < this.w; x++) out[x] = grid[off + x]!;
  }

  private colKnown(grid: Int8Array, x: number, out: Int8Array): void {
    for (let y = 0; y < this.h; y++) out[y] = grid[y * this.w + x]!;
  }

  // Propagate `grid` to a fixed point. Seed rows/cols (null = all lines).
  // Returns 'solved' | 'stuck' | 'dead'.
  propagate(grid: Int8Array, seedRows: Int32Array | null, seedCols: Int32Array | null): string {
    const { w, h } = this;
    const dp = this.dp;
    const forced = dp.forced;
    this.dirtyRow.fill(0);
    this.dirtyCol.fill(0);
    let rsp = 0;
    let csp = 0;
    if (seedRows === null) {
      for (let y = 0; y < h; y++) { this.dirtyRow[y] = 1; this.rowStack[rsp++] = y; }
    } else {
      for (let i = 0; i < seedRows.length; i++) {
        const y = seedRows[i]!;
        if (!this.dirtyRow[y]) { this.dirtyRow[y] = 1; this.rowStack[rsp++] = y; }
      }
    }
    if (seedCols === null) {
      for (let x = 0; x < w; x++) { this.dirtyCol[x] = 1; this.colStack[csp++] = x; }
    } else {
      for (let i = 0; i < seedCols.length; i++) {
        const x = seedCols[i]!;
        if (!this.dirtyCol[x]) { this.dirtyCol[x] = 1; this.colStack[csp++] = x; }
      }
    }
    let unknown = 0;
    for (let i = 0; i < w * h; i++) if (grid[i] === UNKNOWN) unknown++;
    while (rsp > 0 || csp > 0) {
      while (rsp > 0) {
        const y = this.rowStack[--rsp]!;
        this.dirtyRow[y] = 0;
        this.rowKnown(grid, y, this.lineKnown);
        this.tick();
        if (!dp.solve(this.lineKnown, w, this.rows[y]!)) return 'dead';
        const off = y * w;
        for (let x = 0; x < w; x++) {
          const f = forced[x]!;
          if (f !== UNKNOWN && grid[off + x] === UNKNOWN) {
            grid[off + x] = f;
            unknown--;
            if (!this.dirtyCol[x]) { this.dirtyCol[x] = 1; this.colStack[csp++] = x; }
          }
        }
      }
      while (csp > 0) {
        const x = this.colStack[--csp]!;
        this.dirtyCol[x] = 0;
        this.colKnown(grid, x, this.lineKnown);
        this.tick();
        if (!dp.solve(this.lineKnown, h, this.cols[x]!)) return 'dead';
        for (let y = 0; y < h; y++) {
          const f = forced[y]!;
          if (f !== UNKNOWN && grid[y * w + x] === UNKNOWN) {
            grid[y * w + x] = f;
            unknown--;
            if (!this.dirtyRow[y]) { this.dirtyRow[y] = 1; this.rowStack[rsp++] = y; }
          }
        }
      }
    }
    return unknown === 0 ? 'solved' : 'stuck';
  }

  // Choose the branching line: among unsolved lines, take the few with
  // the fewest unknown cells (a cheap proxy for fewest placements), then
  // exact-count only those and pick the minimum. Counting every line at
  // every node costs more than the search itself.
  chooseLine(grid: Int8Array): { isRow: boolean; index: number; count: number } {
    const dp = this.dp;
    // Collect candidates: (unknowns, isRow, index), keep the best 6.
    const cand: { u: number; isRow: boolean; index: number }[] = [];
    const consider = (u: number, isRow: boolean, index: number): void => {
      cand.push({ u, isRow, index });
      cand.sort((a, b) => a.u - b.u);
      if (cand.length > 6) cand.length = 6;
    };
    for (let y = 0; y < this.h; y++) {
      let u = 0;
      const off = y * this.w;
      for (let x = 0; x < this.w; x++) if (grid[off + x] === UNKNOWN) u++;
      if (u > 0) consider(u, true, y);
    }
    for (let x = 0; x < this.w; x++) {
      let u = 0;
      for (let y = 0; y < this.h; y++) if (grid[y * this.w + x] === UNKNOWN) u++;
      if (u > 0) consider(u, false, x);
    }
    if (cand.length === 0) return { isRow: true, index: 0, count: 1 };
    let bestCount = Number.POSITIVE_INFINITY;
    let bestIsRow = cand[0]!.isRow;
    let bestIndex = cand[0]!.index;
    for (const c of cand) {
      if (c.isRow) this.rowKnown(grid, c.index, this.lineKnown);
      else this.colKnown(grid, c.index, this.lineKnown);
      this.tick();
      const n = c.isRow ? this.w : this.h;
      const clue = c.isRow ? this.rows[c.index]! : this.cols[c.index]!;
      const cnt = dp.count(this.lineKnown, n, clue, COUNT_CAP);
      if (cnt === 0) return { isRow: c.isRow, index: c.index, count: 0 };
      if (cnt < bestCount) { bestCount = cnt; bestIsRow = c.isRow; bestIndex = c.index; if (cnt <= 2) break; }
    }
    return { isRow: bestIsRow, index: bestIndex, count: bestCount };
  }

  // Probing pass: for each unknown cell, try both values with
  // propagation; a contradiction fixes the cell the other way. Stops
  // when a full pass fixes nothing, or when the probe work cap is hit.
  probeLimit: number = 0; // set from the per-instance budget in solve()
  probe(grid: Int8Array): string {
    const { w, h } = this;
    for (;;) {
      if (this.work > this.probeLimit) return 'stuck';
      let progress = false;
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
          if (grid[y * w + x] !== UNKNOWN) continue;
          for (const v of [FILLED, EMPTY]) {
            const trial = Int8Array.from(grid);
            trial[y * w + x] = v;
            const st = this.propagate(trial, new Int32Array([y]), new Int32Array([x]));
            if (st === 'dead') {
              grid[y * w + x] = v === FILLED ? EMPTY : FILLED;
              const st2 = this.propagate(grid, new Int32Array([y]), new Int32Array([x]));
              if (st2 === 'dead') return 'dead';
              if (st2 === 'solved') return 'solved';
              progress = true;
              break;
            }
            if (st === 'solved') {
              grid.set(trial);
              return 'solved';
            }
          }
          if (this.work > this.probeLimit) return 'stuck';
        }
      }
      if (!progress) return 'stuck';
    }
  }

  // Best-split cell of a line: the unknown cell whose filled-placement
  // count is closest to half the line's total placement count (the most
  // informative guess: it prunes both branches about equally).
  bestSplitCell(grid: Int8Array, isRow: boolean, index: number, total: number): { x: number; y: number } {
    const dp = this.dp;
    const n = isRow ? this.w : this.h;
    const clue = isRow ? this.rows[index]! : this.cols[index]!;
    if (isRow) this.rowKnown(grid, index, this.lineKnown);
    else this.colKnown(grid, index, this.lineKnown);
    let bestI = -1;
    let bestDiff = Number.POSITIVE_INFINITY;
    for (let i = 0; i < n; i++) {
      if (this.lineKnown[i] !== UNKNOWN) continue;
      this.lineKnown[i] = FILLED;
      this.tick();
      const cf = dp.count(this.lineKnown, n, clue, COUNT_CAP);
      this.lineKnown[i] = UNKNOWN;
      const diff = Math.abs(cf * 2 - total);
      if (diff < bestDiff) { bestDiff = diff; bestI = i; if (diff === 0) break; }
    }
    if (bestI < 0) bestI = 0;
    return isRow ? { x: bestI, y: index } : { x: index, y: bestI };
  }

  // Main search node: grid was just changed on the seeded lines (null =
  // all lines, at the root). Propagate, then pick the most constrained
  // line and complete it before moving on.
  dfs(grid: Int8Array, seedRows: Int32Array | null, seedCols: Int32Array | null): boolean {
    this.nodes++;
    // Tractable instances solve in a handful of nodes (practice: <= 7);
    // a search past this is a hopeless instance burning the shared wall. Tractable practice instances need <= 7 nodes once probing has run, but harder fresh draws need more; 2000 still bounds hopeless instances, and the work budget binds first.
    if (this.nodes > 2000) throw new BudgetExhausted();
    const status = this.propagate(grid, seedRows, seedCols);
    if (status === 'dead') return false;
    if (status === 'solved') return true;
    const choice = this.chooseLine(grid);
    if (choice.count === 0) return false;
    if (choice.count <= ENUM_LIMIT) {
      let placements: Int8Array[];
      if (choice.isRow) {
        this.rowKnown(grid, choice.index, this.lineKnown);
        placements = enumeratePlacements(this.lineKnown, this.w, this.rows[choice.index]!, ENUM_LIMIT);
      } else {
        this.colKnown(grid, choice.index, this.lineKnown);
        placements = enumeratePlacements(this.lineKnown, this.h, this.cols[choice.index]!, ENUM_LIMIT);
      }
      if (placements.length === 0) return false;
      for (const pl of placements) {
        const next = Int8Array.from(grid);
        const seedCols: number[] = [];
        if (choice.isRow) {
          const off = choice.index * this.w;
          for (let x = 0; x < this.w; x++) {
            if (next[off + x] === UNKNOWN) seedCols.push(x);
            next[off + x] = pl[x]!;
          }
          if (this.dfs(next, new Int32Array([choice.index]), new Int32Array(seedCols))) {
            grid.set(next);
            return true;
          }
        } else {
          for (let y = 0; y < this.h; y++) {
            if (next[y * this.w + choice.index] === UNKNOWN) seedCols.push(y);
            next[y * this.w + choice.index] = pl[y]!;
          }
          if (this.dfs(next, new Int32Array(seedCols), new Int32Array([choice.index]))) {
            grid.set(next);
            return true;
          }
        }
      }
      return false;
    }
    // Wide-open line: complete it cell by cell, in order, trying first
    // the value the larger share of the line's placements uses.
    return this.assignLine(grid, choice.isRow, choice.index, choice.count);
  }

  nodes: number = 0;

  // Complete one line, assigning its unknown cells left to right. At each
  // cell, the value order comes from the line DP's placement counts (the
  // majority value first); a value is only tried when the line still has
  // at least one consistent placement with it. When the line is complete,
  // propagate and continue with the next most constrained line.
  assignLine(grid: Int8Array, isRow: boolean, index: number, total: number): boolean {
    const dp = this.dp;
    const n = isRow ? this.w : this.h;
    const clue = isRow ? this.rows[index]! : this.cols[index]!;
    const getKnown = (g: Int8Array): Int8Array => {
      if (isRow) this.rowKnown(g, index, this.lineKnown);
      else this.colKnown(g, index, this.lineKnown);
      return this.lineKnown;
    };
    const rec = (g: Int8Array): boolean => {
      const known = getKnown(g);
      let cell = -1;
      for (let i = 0; i < n; i++) if (known[i] === UNKNOWN) { cell = i; break; }
      if (cell < 0) {
        if (isRow) {
          const seeds: number[] = [];
          for (let x = 0; x < this.w; x++) seeds.push(x);
          return this.dfs(g, new Int32Array([index]), new Int32Array(seeds));
        }
        const seeds: number[] = [];
        for (let y = 0; y < this.h; y++) seeds.push(y);
        return this.dfs(g, new Int32Array(seeds), new Int32Array([index]));
      }
      known[cell] = FILLED;
      this.tick();
      const cf = dp.count(known, n, clue, COUNT_CAP);
      known[cell] = UNKNOWN;
      const order = cf * 2 >= total ? [FILLED, EMPTY] : [EMPTY, FILLED];
      for (const v of order) {
        if (v === FILLED && cf === 0) continue;
        if (v === EMPTY && total <= COUNT_CAP && cf >= total) continue;
        const next = Int8Array.from(g);
        if (isRow) next[index * this.w + cell] = v;
        else next[cell * this.w + index] = v;
        const nk = getKnown(next);
        this.tick();
        if (dp.count(nk, n, clue, 1) === 0) continue;
        if (rec(next)) {
          g.set(next);
          return true;
        }
      }
      return false;
    };
    return rec(grid);
  }

  solve(): { grid: Int8Array; solved: boolean; work: number } {
    const grid = new Int8Array(this.w * this.h).fill(UNKNOWN);
    this.probeLimit = this.budget;
    try {
      const st0 = this.propagate(grid, null, null);
      if (st0 === 'stuck') this.probe(grid);
      const ok = st0 === 'solved' ? true : this.dfs(grid, null, null);
      return { grid, solved: ok, work: this.work };
    } catch (e) {
      if (e instanceof BudgetExhausted) {
        // Fall back to the grid as it stands: it carries every cell the
        // root propagation and probing fixed (unknowns are written '.').
        return { grid, solved: false, work: this.work };
      }
      throw e;
    }
  }
}

function gridText(p: { w: number; h: number }, grid: Int8Array): string {
  const lines: string[] = [];
  for (let y = 0; y < p.h; y++) {
    let s = '';
    const off = y * p.w;
    for (let x = 0; x < p.w; x++) s += grid[off + x] === FILLED ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

function validate(p: { w: number; h: number; rows: Clue[]; cols: Clue[] }, grid: Int8Array): boolean {
  const row = new Int8Array(p.w);
  const col = new Int8Array(p.h);
  for (let y = 0; y < p.h; y++) {
    for (let x = 0; x < p.w; x++) row[x] = grid[y * p.w + x]!;
    if (!sameClue(clueOfLine(Array.from(row)), p.rows[y]!)) return false;
  }
  for (let x = 0; x < p.w; x++) {
    for (let y = 0; y < p.h; y++) col[y] = grid[y * p.w + x]!;
    if (!sameClue(clueOfLine(Array.from(col)), p.cols[x]!)) return false;
  }
  return true;
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const solver = new PuzzleSolver(puzzle, puzzle.w * puzzle.h <= 2500 ? WORK_BUDGET_SMALL : WORK_BUDGET_LARGE);
  const { grid, solved } = solver.solve();
  void solved;
  void validate;
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
