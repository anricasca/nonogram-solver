// Nonogram solver for make.fun's "Build the best nonogram solver, 2 December 2026".
//
// Method (original implementation):
//   1. Exact line propagation. For each row/column, a prefix/suffix dynamic
//      program over the clue blocks decides, for every cell, whether it can
//      be filled and whether it can be empty in *some* completion of the
//      line. Cells that cannot be empty are forced filled, cells that cannot
//      be filled are forced empty. This is exact: it finds every forced cell
//      a single line implies. Propagation repeats over dirty lines only
//      until a fixed point.
//   2. Belief propagation. Each line is also a factor in a binary Markov
//      random field; a weighted counting dynamic program (forward/backward
//      over the clue blocks, weighted by the incoming messages from the
//      other direction) computes, for every cell, the factor's log-odds
//      message. Row and column messages are iterated a few sweeps, damped,
//      warm-started from the parent search node.
//   3. Agreement decimation + depth-first search. At each search node the
//      most certain cells — those whose row and column messages agree and
//      whose combined log-odds clear a threshold — are fixed in a batch and
//      the grid re-propagated; then the search branches on the single most
//      certain remaining cell, favored value first, the other value on
//      backtrack. The batch is applied only below the root, and the search
//      is complete over the branch cells, so a wrong batch is recovered by
//      backtracking. The search is iterative (explicit stack). Each puzzle
//      is tried in two complementary modes: dynamic belief propagation
//      (messages re-run per node, tracking the partial assignment) first,
//      and static root-only messages as a retry (a different, much cheaper
//      search order) for puzzles the first mode cannot finish.
//   4. Determinism. Fixed iteration order everywhere, no randomness, no
//      clock, no environment-dependent input. All budgets are counted work
//      (nodes, sweeps, decimation steps — never wall time), so two runs on
//      the same set write the same bytes.
//
// Usage: node main.ts — reads /input/<id>/puzzle.txt, writes
// /output/<id>/solution.txt. MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR
// override the directories for local testing.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const EMPTY = 1;
const FILLED = 2;

// Belief propagation settings.
const BP_SWEEPS = 1; // sweeps per search node in dynamic mode (warm-started)
const BP_ROOT_SWEEPS = 25; // sweeps at the root in static mode
const BP_DAMP = 0.5; // message damping: 0.5 old + 0.5 new
const BP_CLAMP = 30; // log-odds messages are clamped to +/- this
// Node budgets for the two search modes (work-counted, deterministic).
const DYNAMIC_NODE_CAP = 500; // dynamic BP first: solves most puzzles fast
const STATIC_NODE_CAP = 1200; // static root BP retry: fast per node
// Agreement decimation settings.
const DECIMATE_MIN_LOGODDS = 12; // fix only cells this certain (and agreeing)
const DECIMATE_BATCH = 8; // at most this many cells fixed per node

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): number[] =>
    l.trim() === '0' ? [] : l.trim().split(' ').map(Number);
  return {
    width: width!,
    height: height!,
    rows: lines.slice(1, 1 + height!).map(clue),
    cols: lines.slice(1 + height!, 1 + height! + width!).map(clue),
  };
}

/**
 * Scratch space reused across line solves of one puzzle, so propagation
 * allocates nothing in its hot loop.
 */
class LineScratch {
  // A[i][j]: first i blocks fit in the first j cells (prefix table).
  // B[i][j]: last i blocks fit in cells [j..n) (suffix table).
  a: Uint8Array;
  b: Uint8Array;
  stride: number;
  // Difference array marking cells some feasible block placement covers.
  diff: Int32Array;
  // Prefix sums of known-empty / known-filled cells along the line.
  emptyPref: Int32Array;
  filledPref: Int32Array;
  // Indices of cells this solve changed, for dirty tracking.
  changed: Int32Array;

  constructor(maxN: number, maxK: number) {
    this.stride = maxN + 1;
    this.a = new Uint8Array((maxK + 1) * (maxN + 1));
    this.b = new Uint8Array((maxK + 1) * (maxN + 1));
    this.diff = new Int32Array(maxN + 1);
    this.emptyPref = new Int32Array(maxN + 1);
    this.filledPref = new Int32Array(maxN + 1);
    this.changed = new Int32Array(maxN);
  }
}

/**
 * Solve one line exactly, writing forced cells into `cells` in place.
 * Returns 0 on success (with the changed cell indices in `changedOut`,
 * count returned), or -1 when the line has no completion (contradiction).
 *
 * The tables: A[i][j] is true when blocks 0..i-1 fit in cells [0..j);
 * B[i][j] is true when blocks k-i..k-1 fit in cells [j..n). A cell can be
 * empty when some split of the blocks fits on either side of it; it can be
 * filled when some block has a feasible start covering it.
 */
function solveLine(
  cells: Int8Array,
  clue: number[],
  s: LineScratch,
): { status: 'ok' | 'contradiction'; changedCount: number } {
  const n = cells.length;
  const k = clue.length;
  const stride = s.stride;
  const A = s.a;
  const B = s.b;

  // Prefix sums of known cells.
  s.emptyPref[0] = 0;
  s.filledPref[0] = 0;
  for (let j = 0; j < n; j++) {
    s.emptyPref[j + 1] = s.emptyPref[j] + (cells[j] === EMPTY ? 1 : 0);
    s.filledPref[j + 1] = s.filledPref[j] + (cells[j] === FILLED ? 1 : 0);
  }
  const blockFits = (start: number, len: number): boolean =>
    s.emptyPref[start + len] - s.emptyPref[start] === 0;

  // Prefix table.
  for (let j = 0; j <= n; j++) A[j] = s.filledPref[j] === 0 ? 1 : 0;
  for (let i = 1; i <= k; i++) {
    const b = clue[i - 1]!;
    A[i * stride] = 0;
    for (let j = 1; j <= n; j++) {
      let ok = 0;
      if (A[i * stride + j - 1] === 1 && cells[j - 1] !== FILLED) {
        ok = 1; // cell j-1 is a gap after the i blocks
      } else if (j >= b) {
        const st = j - b;
        if (
          blockFits(st, b) &&
          (st === 0
            ? i - 1 === 0
            : A[(i - 1) * stride + st - 1] === 1 && cells[st - 1] !== FILLED)
        ) {
          ok = 1; // block i-1 ends exactly at j
        }
      }
      A[i * stride + j] = ok;
    }
  }
  if (A[k * stride + n] === 0) return { status: 'contradiction', changedCount: 0 };

  // Suffix table.
  for (let j = 0; j <= n; j++) B[j] = s.filledPref[n] - s.filledPref[j] === 0 ? 1 : 0;
  for (let i = 1; i <= k; i++) {
    const b = clue[k - i]!;
    B[i * stride + n] = 0;
    for (let j = n - 1; j >= 0; j--) {
      let ok = 0;
      if (B[i * stride + j + 1] === 1 && cells[j] !== FILLED) {
        ok = 1; // cell j is a gap before the last i blocks
      } else if (j + b <= n) {
        const e = j + b;
        if (
          blockFits(j, b) &&
          (e === n
            ? i - 1 === 0
            : B[(i - 1) * stride + e + 1] === 1 && cells[e] !== FILLED)
        ) {
          ok = 1; // block k-i starts exactly at j
        }
      }
      B[i * stride + j] = ok;
    }
  }

  // A cell can be filled when some block has a feasible start covering it.
  s.diff.fill(0, 0, n + 1);
  for (let i = 0; i < k; i++) {
    const b = clue[i]!;
    for (let st = 0; st + b <= n; st++) {
      const prefixOk =
        st === 0 ? i === 0 : A[i * stride + st - 1] === 1 && cells[st - 1] !== FILLED;
      if (!prefixOk) continue;
      const e = st + b;
      const suffixOk =
        e === n
          ? i === k - 1
          : B[(k - 1 - i) * stride + e + 1] === 1 && cells[e] !== FILLED;
      if (!suffixOk) continue;
      if (!blockFits(st, b)) continue;
      s.diff[st]++;
      s.diff[e]--;
    }
  }

  let changedCount = 0;
  let cover = 0;
  for (let j = 0; j < n; j++) {
    cover += s.diff[j];
    const canFill = cover > 0;
    // A cell can be empty when some split of the blocks fits either side.
    let canEmpty = false;
    for (let m = 0; m <= k; m++) {
      if (A[m * stride + j] === 1 && B[(k - m) * stride + j + 1] === 1) {
        canEmpty = true;
        break;
      }
    }
    if (cells[j] === UNKNOWN) {
      if (!canEmpty) {
        cells[j] = FILLED;
        s.changed[changedCount++] = j;
      } else if (!canFill) {
        cells[j] = EMPTY;
        s.changed[changedCount++] = j;
      }
    }
  }
  return { status: 'ok', changedCount };
}

interface PropagateResult {
  status: 'solved' | 'stuck' | 'contradiction';
  unknownCount: number;
}

/**
 * Propagate one grid to a fixed point, solving only dirty lines.
 * `seedRow`/`seedCol` name the cell whose value changed since the grid was
 * last at a fixed point (a DFS child): both its row and its column are
 * dirty, because either line may now force cells or contradict. -1 means
 * "everything is dirty" (the root, or after a batch of fixes). Returns
 * whether the grid is solved, stuck, or contradictory.
 */
function propagate(
  grid: Int8Array,
  p: Puzzle,
  s: LineScratch,
  seedRow = -1,
  seedCol = -1,
): PropagateResult {
  const w = p.width;
  const h = p.height;
  const dirtyRow = new Uint8Array(h);
  const dirtyCol = new Uint8Array(w);
  if (seedRow < 0 && seedCol < 0) {
    dirtyRow.fill(1);
    dirtyCol.fill(1);
  } else {
    if (seedRow >= 0) dirtyRow[seedRow] = 1;
    if (seedCol >= 0) dirtyCol[seedCol] = 1;
  }
  const colCells = new Int8Array(h);
  let unknown = 0;

  for (;;) {
    let anyChange = false;
    for (let y = 0; y < h; y++) {
      if (dirtyRow[y] === 0) continue;
      dirtyRow[y] = 0;
      const row = grid.subarray(y * w, (y + 1) * w);
      const r = solveLine(row, p.rows[y]!, s);
      if (r.status === 'contradiction') return { status: 'contradiction', unknownCount: -1 };
      for (let t = 0; t < r.changedCount; t++) {
        dirtyCol[s.changed[t]!] = 1;
        anyChange = true;
      }
    }
    for (let x = 0; x < w; x++) {
      if (dirtyCol[x] === 0) continue;
      dirtyCol[x] = 0;
      for (let y = 0; y < h; y++) colCells[y] = grid[y * w + x]!;
      const r = solveLine(colCells, p.cols[x]!, s);
      if (r.status === 'contradiction') return { status: 'contradiction', unknownCount: -1 };
      for (let t = 0; t < r.changedCount; t++) {
        const y = s.changed[t]!;
        grid[y * w + x] = colCells[y]!;
        dirtyRow[y] = 1;
        anyChange = true;
      }
    }
    if (!anyChange) break;
  }

  unknown = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknown++;
  return { status: unknown === 0 ? 'solved' : 'stuck', unknownCount: unknown };
}

/**
 * Counting forward/backward tables for one line (float64 weights).
 * A[i][j]: weighted count of placements of the first i blocks in the
 * first j cells; B[i][j]: weighted count of placements of the last i
 * blocks in cells [j..n). Row 0 of each is the no-blocks case.
 */
class CountScratch {
  a: Float64Array;
  b: Float64Array;
  stride: number;
  emptyPref: Int32Array;
  filledPref: Int32Array;

  constructor(maxN: number, maxK: number) {
    this.stride = maxN + 1;
    this.a = new Float64Array((maxK + 1) * (maxN + 1));
    this.b = new Float64Array((maxK + 1) * (maxN + 1));
    this.emptyPref = new Int32Array(maxN + 1);
    this.filledPref = new Int32Array(maxN + 1);
  }
}

function sigmoid(L: number): number {
  if (L > 30) return 1;
  if (L < -30) return 0;
  return 1 / (1 + Math.exp(-L));
}

/**
 * Weighted counting DP: the factor-to-cell log-odds messages for one line.
 * `a[t]` is the incoming P(cell t filled) from the other direction (the
 * cavity); fixed cells override it. The message for a cell excludes that
 * cell's own incoming weight. Returns the per-cell log-odds messages and
 * the total weight (0 when the line is inconsistent with the fixed cells).
 */
function lineFactorMessages(
  cells: Int8Array,
  clue: number[],
  a: Float64Array,
  s: CountScratch,
): { msg: Float64Array; total: number } {
  const n = cells.length;
  const k = clue.length;
  const stride = s.stride;
  const A = s.a;
  const B = s.b;
  const wF = new Float64Array(n);
  const wE = new Float64Array(n);
  for (let t = 0; t < n; t++) {
    if (cells[t] === FILLED) {
      wF[t] = 1;
      wE[t] = 0;
    } else if (cells[t] === EMPTY) {
      wF[t] = 0;
      wE[t] = 1;
    } else {
      wF[t] = a[t]!;
      wE[t] = 1 - a[t]!;
    }
  }
  s.emptyPref[0] = 0;
  s.filledPref[0] = 0;
  for (let j = 0; j < n; j++) {
    s.emptyPref[j + 1] = s.emptyPref[j] + (cells[j] === EMPTY ? 1 : 0);
    s.filledPref[j + 1] = s.filledPref[j] + (cells[j] === FILLED ? 1 : 0);
  }
  const blockFits = (st: number, len: number): boolean =>
    s.emptyPref[st + len] - s.emptyPref[st] === 0;
  const cellEmptyOk = (t: number): boolean => cells[t] !== FILLED;

  // Weighted forward counts. Row 0 is the product of wE.
  {
    let prod = 1;
    for (let j = 0; j <= n; j++) {
      A[j] = s.filledPref[j] === 0 ? prod : 0;
      if (j < n) prod *= wE[j]!;
    }
  }
  for (let i = 1; i <= k; i++) {
    const b = clue[i - 1]!;
    A[i * stride] = 0;
    for (let j = 1; j <= n; j++) {
      let v = A[i * stride + j - 1]! * wE[j - 1]!;
      if (j >= b) {
        const st = j - b;
        if (blockFits(st, b)) {
          let before: number;
          if (st === 0) before = i - 1 === 0 ? 1 : 0;
          else before = cellEmptyOk(st - 1) ? A[(i - 1) * stride + st - 1]! * wE[st - 1]! : 0;
          if (before !== 0) {
            let bw = 1;
            for (let t = st; t < j; t++) bw *= wF[t]!;
            v += before * bw;
          }
        }
      }
      A[i * stride + j] = v;
    }
  }
  const total = A[k * stride + n]!;
  const msg = new Float64Array(n);
  if (total <= 0 || !isFinite(total)) return { msg, total: 0 };

  // Weighted backward counts. Row 0 is the product of wE.
  {
    let prod = 1;
    for (let j = n; j >= 0; j--) {
      B[j] = s.filledPref[n] - s.filledPref[j] === 0 ? prod : 0;
      if (j > 0) prod *= wE[j - 1]!;
    }
  }
  for (let i = 1; i <= k; i++) {
    const b = clue[k - i]!;
    B[i * stride + n] = 0;
    for (let j = n - 1; j >= 0; j--) {
      let v = B[i * stride + j + 1]! * wE[j]!;
      if (j + b <= n) {
        const e = j + b;
        if (blockFits(j, b)) {
          let after: number;
          if (e === n) after = i - 1 === 0 ? 1 : 0;
          else after = cellEmptyOk(e) ? B[(i - 1) * stride + e + 1]! * wE[e]! : 0;
          if (after !== 0) {
            let bw = 1;
            for (let t = j; t < e; t++) bw *= wF[t]!;
            v += after * bw;
          }
        }
      }
      B[i * stride + j] = v;
    }
  }

  // Messages: m1 counts placements with the cell filled (including its own
  // wF, divided out below); m0 counts placements with the cell empty
  // (the split leaves the cell out, so no division).
  const m1 = new Float64Array(n);
  const m0 = new Float64Array(n);
  for (let y = 0; y < n; y++) {
    let s0 = 0;
    for (let m = 0; m <= k; m++) s0 += A[m * stride + y]! * B[(k - m) * stride + y + 1]!;
    m0[y] = s0;
  }
  for (let i = 0; i < k; i++) {
    const b = clue[i]!;
    for (let st = 0; st + b <= n; st++) {
      if (!blockFits(st, b)) continue;
      let before: number;
      if (st === 0) before = i === 0 ? 1 : 0;
      else before = cellEmptyOk(st - 1) ? A[i * stride + st - 1]! * wE[st - 1]! : 0;
      if (before === 0) continue;
      const e = st + b;
      let after: number;
      if (e === n) after = i === k - 1 ? 1 : 0;
      else after = cellEmptyOk(e) ? B[(k - 1 - i) * stride + e + 1]! * wE[e]! : 0;
      if (after === 0) continue;
      let bw = 1;
      for (let t = st; t < e; t++) bw *= wF[t]!;
      const ways = before * bw * after;
      for (let y = st; y < e; y++) m1[y] += ways;
    }
  }
  for (let y = 0; y < n; y++) {
    const f1 = wF[y]! > 0 ? m1[y]! / wF[y]! : 0;
    const f0 = m0[y]!;
    let L: number;
    if (f1 <= 0 && f0 <= 0) L = 0;
    else if (f1 <= 0) L = -BP_CLAMP;
    else if (f0 <= 0) L = BP_CLAMP;
    else L = Math.log(f1 / f0);
    msg[y] = Math.max(-BP_CLAMP, Math.min(BP_CLAMP, L));
  }
  return { msg, total };
}

/**
 * Run belief propagation on the current grid (fixed cells respected),
 * updating `rowMsg`/`colMsg` in place (log-odds per cell, damped,
 * warm-started from their current values).
 */
function runBP(
  grid: Int8Array,
  p: Puzzle,
  sweeps: number,
  rowMsg: Float64Array,
  colMsg: Float64Array,
  cscratch: CountScratch,
): void {
  const w = p.width;
  const h = p.height;
  const a = new Float64Array(Math.max(w, h));
  const colBits = new Int8Array(h);
  for (let sweep = 0; sweep < sweeps; sweep++) {
    // Rows: incoming messages are the columns'.
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) a[x] = sigmoid(colMsg[y * w + x]!);
      const r = lineFactorMessages(grid.subarray(y * w, (y + 1) * w), p.rows[y]!, a, cscratch);
      if (r.total <= 0) continue;
      for (let x = 0; x < w; x++) {
        rowMsg[y * w + x] =
          BP_DAMP * rowMsg[y * w + x]! + (1 - BP_DAMP) * r.msg[x]!;
      }
    }
    // Columns: incoming messages are the rows'.
    for (let x = 0; x < w; x++) {
      for (let y = 0; y < h; y++) {
        colBits[y] = grid[y * w + x]!;
        a[y] = sigmoid(rowMsg[y * w + x]!);
      }
      const r = lineFactorMessages(colBits, p.cols[x]!, a, cscratch);
      if (r.total <= 0) continue;
      for (let y = 0; y < h; y++) {
        colMsg[y * w + x] =
          BP_DAMP * colMsg[y * w + x]! + (1 - BP_DAMP) * r.msg[y]!;
      }
    }
  }
}

/** Check a whole grid against every clue (exact). Used only for logging. */
function gridSatisfies(grid: Int8Array, p: Puzzle): boolean {
  const w = p.width;
  const h = p.height;
  const lineOk = (cells: Int8Array, clue: number[]): boolean => {
    let bi = 0;
    let run = 0;
    for (let t = 0; t < cells.length; t++) {
      if (cells[t] === FILLED) {
        run++;
      } else if (run > 0) {
        if (bi >= clue.length || clue[bi] !== run) return false;
        bi++;
        run = 0;
      }
    }
    if (run > 0) {
      if (bi >= clue.length || clue[bi] !== run) return false;
      bi++;
    }
    return bi === clue.length;
  };
  const col = new Int8Array(h);
  for (let y = 0; y < h; y++) {
    if (!lineOk(grid.subarray(y * w, (y + 1) * w), p.rows[y]!)) return false;
  }
  for (let x = 0; x < w; x++) {
    for (let y = 0; y < h; y++) col[y] = grid[y * w + x]!;
    if (!lineOk(col, p.cols[x]!)) return false;
  }
  return true;
}

interface SolveResult {
  grid: Int8Array;
  solved: boolean;
  nodes: number;
  budgetExhausted: boolean;
}

/**
 * Iterative DFS with exact propagation, belief propagation and agreement
 * decimation at every node. Complete over the branch cells: each node
 * branches on the most certain remaining cell (favored value first).
 * `bpMode` selects how messages are computed: 'dynamic' re-runs belief
 * propagation at every node (warm-started from the parent, so the messages
 * track the current partial assignment), 'static' runs it once at the root
 * and reuses those messages (much cheaper per node). Both modes are
 * deterministic; the caller picks which to try.
 */
function solvePuzzle(
  p: Puzzle,
  maxNodes: number,
  bpMode: 'dynamic' | 'static',
): SolveResult {
  const w = p.width;
  const h = p.height;
  const maxK = Math.max(
    ...p.rows.map((r) => r.length),
    ...p.cols.map((c) => c.length),
  );
  const scratch = new LineScratch(Math.max(w, h), Math.max(maxK, 1));
  const cscratch = new CountScratch(Math.max(w, h), Math.max(maxK, 1));
  interface Frame {
    grid: Int8Array;
    seedRow: number;
    seedCol: number;
    rowMsg: Float64Array;
    colMsg: Float64Array;
    depth: number;
  }
  const stack: Frame[] = [
    {
      grid: new Int8Array(w * h),
      seedRow: -1,
      seedCol: -1,
      rowMsg: new Float64Array(w * h),
      colMsg: new Float64Array(w * h),
      depth: 0,
    },
  ];
  let nodes = 0;
  let fallback: Int8Array | null = null;

  while (stack.length > 0) {
    const frame = stack.pop()!;
    let grid = frame.grid;
    nodes++;
    if (nodes > maxNodes) {
      return {
        grid: fallback ?? grid,
        solved: false,
        nodes,
        budgetExhausted: true,
      };
    }
    const res = propagate(grid, p, scratch, frame.seedRow, frame.seedCol);
    if (res.status === 'contradiction') continue;
    if (res.status === 'solved') {
      return { grid, solved: true, nodes, budgetExhausted: false };
    }
    if (fallback === null) fallback = grid.slice();
    // Belief propagation. Dynamic mode re-runs it at every node so the
    // messages track the current partial assignment; static mode runs it
    // once at the root and reuses those messages (much cheaper per node,
    // and a different search order, so it can crack puzzles dynamic mode
    // cannot).
    if (bpMode === 'dynamic') {
      runBP(grid, p, BP_SWEEPS, frame.rowMsg, frame.colMsg, cscratch);
    } else if (frame.depth === 0) {
      runBP(grid, p, BP_ROOT_SWEEPS, frame.rowMsg, frame.colMsg, cscratch);
    }
    // Agreement decimation (below the root only): fix the most certain
    // agreeing cells, then re-propagate.
    if (frame.depth >= 1) {
      const cands: { cell: number; val: number; abs: number }[] = [];
      for (let i = 0; i < w * h; i++) {
        if (grid[i] !== UNKNOWN) continue;
        const lr = frame.rowMsg[i]!;
        const lc = frame.colMsg[i]!;
        if (Math.sign(lr) !== Math.sign(lc)) continue;
        const L = lr + lc;
        if (Math.abs(L) >= DECIMATE_MIN_LOGODDS) {
          cands.push({ cell: i, val: L > 0 ? FILLED : EMPTY, abs: Math.abs(L) });
        }
      }
      cands.sort((a, b) => b.abs - a.abs);
      let fixed = 0;
      for (const c of cands) {
        if (fixed >= DECIMATE_BATCH) break;
        if (grid[c.cell] !== UNKNOWN) continue;
        grid[c.cell] = c.val;
        fixed++;
      }
      if (fixed > 0) {
        const r2 = propagate(grid, p, scratch, -1, -1);
        if (r2.status === 'contradiction') continue;
        if (r2.status === 'solved') {
          return { grid, solved: true, nodes, budgetExhausted: false };
        }
      }
    }
    // Branch on the most certain remaining cell (agreement preferred).
    let bestCell = -1;
    let bestVal = FILLED;
    let bestScore = -1;
    for (let i = 0; i < w * h; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const lr = frame.rowMsg[i]!;
      const lc = frame.colMsg[i]!;
      const L = lr + lc;
      const agree = Math.sign(lr) === Math.sign(lc);
      const score = agree ? Math.abs(L) : Math.abs(L) * 0.5;
      if (score > bestScore) {
        bestScore = score;
        bestCell = i;
        bestVal = L > 0 ? FILLED : EMPTY;
      }
    }
    if (bestCell < 0) continue;
    const row = Math.floor(bestCell / w);
    const col = bestCell % w;
    const other = grid.slice();
    other[bestCell] = bestVal === FILLED ? EMPTY : FILLED;
    const fav = grid.slice();
    fav[bestCell] = bestVal;
    stack.push({
      grid: other,
      seedRow: row,
      seedCol: col,
      rowMsg: frame.rowMsg.slice(),
      colMsg: frame.colMsg.slice(),
      depth: frame.depth + 1,
    });
    stack.push({
      grid: fav,
      seedRow: row,
      seedCol: col,
      rowMsg: frame.rowMsg,
      colMsg: frame.colMsg,
      depth: frame.depth + 1,
    });
  }
  // Search space exhausted without a solution (should not happen: every
  // puzzle has at least one); answer with the propagated partial grid.
  return {
    grid: fallback ?? new Int8Array(w * h),
    solved: false,
    nodes,
    budgetExhausted: false,
  };
}

/**
 * Solve one puzzle. Try dynamic belief propagation first (best on fresh
 * draws); if it exhausts its node budget, retry with static root-only
 * messages (a different, much cheaper search order that cracks some
 * puzzles dynamic mode cannot). The two modes are complementary, and the
 * retry only runs for puzzles the first mode could not finish.
 */
function solveOne(p: Puzzle): SolveResult {
  const first = solvePuzzle(p, DYNAMIC_NODE_CAP, 'dynamic');
  if (first.solved) return first;
  const second = solvePuzzle(p, STATIC_NODE_CAP, 'static');
  if (second.solved) return second;
  return first.budgetExhausted ? second : first;
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(inputDir).sort();
  for (const id of ids) {
    const puzzle = parsePuzzle(readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8'));
    const result = solveOne(puzzle);
    const verified = result.solved && gridSatisfies(result.grid, puzzle);
    const lines: string[] = [];
    for (let y = 0; y < puzzle.height; y++) {
      let row = '';
      for (let x = 0; x < puzzle.width; x++) {
        row += result.grid[y * puzzle.width + x] === FILLED ? '#' : '.';
      }
      lines.push(row);
    }
    mkdirSync(join(outputDir, id), { recursive: true });
    writeFileSync(join(outputDir, id, 'solution.txt'), lines.join('\n') + '\n');
    console.error(
      `${id}: ${puzzle.width}x${puzzle.height} solved=${result.solved} ` +
        `verified=${verified} nodes=${result.nodes} budgetExhausted=${result.budgetExhausted}`,
    );
  }
}

main();
