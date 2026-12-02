// Nonogram solver — exact line DP + cavity-corrected belief propagation,
// agreement decimation, and marginal-guided DFS.
//
// Method (own implementation, written fresh for this entry):
//  1. Exact line DP counts every placement of a line's blocks, which gives
//     both the cells all placements agree on and the per-cell fill marginal.
//  2. Belief propagation passes log-odds messages between row and column
//     factors. Each factor's outgoing message removes the target cell's own
//     incoming message first (cavity correction); without that subtraction
//     the messages reinforce themselves and diverge. Messages are damped.
//  3. Decimation fixes the most confident cells in batches, re-propagates,
//     and repeats. A batch of agreed cells is concentrated evidence, which
//     is what line propagation needs to unlock a big random grid.
//  4. Whatever decimation leaves stuck is finished by depth-first search
//     branching on the most confident unknown cell, likelier value first.
//  5. Every puzzle is tried with a short deterministic chain of parameter
//     sets; the first success wins. All budgets are counted in line-DP
//     work units, never wall-clock time, so two runs are byte-identical.
//     No randomness, no clock, no environment input besides the two
//     MAKEFUN_* directories. A puzzle that resists every attempt still
//     yields a format-valid partial grid, so one hard puzzle can never
//     sink the whole run.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// One unit per line-DP invocation (exact or weighted). The global budget
// below is the only thing that can cut a search short, and it is a pure
// function of the puzzle, so output is reproducible run to run.
let WORK = 0;
const GLOBAL_WORK_CAP = 1000000;

function logAdd(a: number, b: number): number {
  if (a === -Infinity) return b;
  if (b === -Infinity) return a;
  const d = a - b;
  if (d > 30) return a;
  if (d < -30) return b;
  return (d > 0 ? a : b) + Math.log1p(Math.exp(-Math.abs(d)));
}

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

// Scratch tables reused across every DP call for one puzzle. The tables
// are overwritten on each call, so callers must copy out whatever they
// need (agreed cells, marginals) before the next call.
interface Scratch {
  fwd: Float64Array;
  bwd: Float64Array;
  emptyPref: Int32Array;
  filledPref: Int32Array;
  rowLine: Int8Array;
  rowOut: Int8Array;
  colLine: Int8Array;
  colOut: Int8Array;
  pRow: Float64Array;
  pCol: Float64Array;
  lfw: Float64Array;
  lbw: Float64Array;
  logPref: Float64Array;
}

function makeScratch(maxLen: number, maxBlocks: number): Scratch {
  const cells = (maxBlocks + 1) * (maxLen + 1);
  return {
    fwd: new Float64Array(cells),
    bwd: new Float64Array(cells),
    emptyPref: new Int32Array(maxLen + 1),
    filledPref: new Int32Array(maxLen + 1),
    rowLine: new Int8Array(maxLen),
    rowOut: new Int8Array(maxLen),
    colLine: new Int8Array(maxLen),
    colOut: new Int8Array(maxLen),
    pRow: new Float64Array(maxLen),
    pCol: new Float64Array(maxLen),
    lfw: new Float64Array(cells),
    lbw: new Float64Array(cells),
    logPref: new Float64Array(maxLen + 1),
  };
}

// Fill fwd/bwd placement-count tables for one line and return the total
// number of consistent placements (0 = contradiction). fwd[j][i] counts
// ways to place the first j blocks inside the first i cells; bwd[j][i]
// counts ways to place blocks j..k-1 inside cells [i, L).
function countPlacements(
  s: Scratch,
  line: Int8Array,
  clue: number[],
): number {
  WORK++;
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1;
  const { fwd, bwd, emptyPref, filledPref } = s;
  // Boundary cells the loops below never write (fwd[j][0] and
  // bwd[j][L]) must be zero, not stale values from a previous line.
  // Only the boundaries need resetting: every other cell is written
  // before it is read.
  for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
  for (let j = 0; j < k; j++) bwd[j * W1 + L] = 0;
  for (let i = 0; i < L; i++) {
    emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
    filledPref[i + 1] = filledPref[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean =>
    emptyPref[b] - emptyPref[a] === 0;
  const noFilled = (a: number, b: number): boolean =>
    filledPref[b] - filledPref[a] === 0;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let v = 0;
      if (line[i - 1] !== FILLED) v += fwd[base + i - 1]!;
      const st = i - len;
      if (st >= 0 && noEmpty(st, i)) {
        const left =
          j === 1
            ? fwd[st]!
            : st >= 1 && line[st - 1] !== FILLED
              ? fwd[prev + st - 1]!
              : 0;
        v += left;
      }
      fwd[base + i] = v;
    }
  }
  const total = fwd[k * W1 + L]!;
  if (total === 0) return 0;
  for (let i = 0; i <= L; i++) bwd[k * W1 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    const base = j * W1;
    const next = (j + 1) * W1;
    for (let i = L - 1; i >= 0; i--) {
      let v = 0;
      if (line[i] !== FILLED) v += bwd[base + i + 1]!;
      const e = i + len;
      if (e <= L && noEmpty(i, e)) {
        const right =
          j === k - 1
            ? bwd[k * W1 + e]!
            : e < L && line[e] !== FILLED
              ? bwd[next + e + 1]!
              : 0;
        v += right;
      }
      bwd[base + i] = v;
    }
  }
  return total;
}

// Write the cells every placement agrees on into `out` (same length as
// `line`). Returns false on contradiction, else the number of cells that
// changed from UNKNOWN to a decided value.
function agreeLine(
  s: Scratch,
  line: Int8Array,
  clue: number[],
  out: Int8Array,
): number | false {
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1;
  const total = countPlacements(s, line, clue);
  if (total === 0) return false;
  const { fwd, bwd } = s;
  let changed = 0;
  for (let c = 0; c < L; c++) {
    if (line[c] !== UNKNOWN) {
      out[c] = line[c]!;
      continue;
    }
    let canFill = false;
    let canEmpty = false;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c]! > 0 && bwd[j * W1 + c + 1]! > 0) {
        canEmpty = true;
        break;
      }
    }
    for (let j = 0; j < k && !canFill; j++) {
      const len = clue[j]!;
      for (let st = c - len + 1; st <= c; st++) {
        if (st < 0 || st + len > L) continue;
        if (s.emptyPref[st + len]! - s.emptyPref[st]! > 0) continue;
        const left =
          j === 0
            ? fwd[st]!
            : st >= 1 && line[st - 1] !== FILLED
              ? fwd[j * W1 + st - 1]!
              : 0;
        if (left === 0) continue;
        const e = st + len;
        const right =
          j === k - 1
            ? bwd[k * W1 + e]!
            : e < L && line[e] !== FILLED
              ? bwd[(j + 1) * W1 + e + 1]!
              : 0;
        if (right > 0) {
          canFill = true;
          break;
        }
      }
    }
    out[c] = canFill && canEmpty ? UNKNOWN : canFill ? FILLED : EMPTY;
    if (out[c] !== UNKNOWN) changed++;
  }
  return changed;
}

// Per-cell fill probability under all consistent placements, written
// into `p` (same length as `line`). Returns the placement total, or 0
// on contradiction.
function fillProbs(
  s: Scratch,
  line: Int8Array,
  clue: number[],
  p: Float64Array,
): number {
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1;
  const total = countPlacements(s, line, clue);
  if (total === 0) return 0;
  const { fwd, bwd } = s;
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) {
      p[c] = 1;
      continue;
    }
    if (line[c] === EMPTY) {
      p[c] = 0;
      continue;
    }
    let sum = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      for (let st = c - len + 1; st <= c; st++) {
        if (st < 0 || st + len > L) continue;
        if (s.emptyPref[st + len]! - s.emptyPref[st]! > 0) continue;
        const left =
          j === 0
            ? fwd[st]!
            : st >= 1 && line[st - 1] !== FILLED
              ? fwd[j * W1 + st - 1]!
              : 0;
        if (left === 0) continue;
        const e = st + len;
        const right =
          j === k - 1
            ? bwd[k * W1 + e]!
            : e < L && line[e] !== FILLED
              ? bwd[(j + 1) * W1 + e + 1]!
              : 0;
        if (right > 0) sum += left * right;
      }
    }
    p[c] = sum / total;
  }
  return total;
}

// Run the exact line solver to a fixed point. Returns 'solved' when no
// unknown cell is left, 'stuck' when nothing more moves, 'contradiction'
// when some line has no consistent placement. The grid is updated in
// place; only dirty lines are revisited.
function propagate(
  s: Scratch,
  pz: Puzzle,
  grid: Int8Array,
): 'solved' | 'stuck' | 'contradiction' {
  const W = pz.width;
  const H = pz.height;
  const rowDirty = new Uint8Array(H).fill(1);
  const colDirty = new Uint8Array(W).fill(1);
  for (;;) {
    let moved = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unk = 0;
      for (let x = 0; x < W; x++) {
        s.rowLine[x] = grid[y * W + x]!;
        if (s.rowLine[x] === UNKNOWN) unk++;
      }
      if (unk === 0) continue;
      const changed = agreeLine(s, s.rowLine.subarray(0, W), pz.rows[y]!, s.rowOut);
      if (changed === false) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (s.rowOut[x] !== s.rowLine[x]) {
          grid[y * W + x] = s.rowOut[x]!;
          colDirty[x] = 1;
          moved = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unk = 0;
      for (let y = 0; y < H; y++) {
        s.colLine[y] = grid[y * W + x]!;
        if (s.colLine[y] === UNKNOWN) unk++;
      }
      if (unk === 0) continue;
      const changed = agreeLine(s, s.colLine.subarray(0, H), pz.cols[x]!, s.colOut);
      if (changed === false) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (s.colOut[y] !== s.colLine[y]) {
          grid[y * W + x] = s.colOut[y]!;
          rowDirty[y] = 1;
          moved = true;
        }
      }
    }
    if (!moved) break;
  }
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] === UNKNOWN) return 'stuck';
  }
  return verifyGrid(pz, grid) ? 'solved' : 'contradiction';
}

function lineClueOf(cells: ArrayLike<number>): number[] {
  const out: number[] = [];
  let run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

// Full independent check: does a complete grid satisfy every clue?
function verifyGrid(pz: Puzzle, grid: Int8Array): boolean {
  const W = pz.width;
  const H = pz.height;
  const same = (a: number[], b: number[]): boolean =>
    a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    if (!same(lineClueOf(grid.subarray(y * W, (y + 1) * W)), pz.rows[y]!)) {
      return false;
    }
  }
  const col: number[] = new Array(H);
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x]!;
    if (!same(lineClueOf(col), pz.cols[x]!)) return false;
  }
  return true;
}

// One-shot marginals: per-cell fill probability from the row DP and the
// column DP combined in log-odds, written into `p` (length W*H).
// Returns false when some line is contradictory.
function oneShotMarginals(
  s: Scratch,
  pz: Puzzle,
  grid: Int8Array,
  p: Float64Array,
): boolean {
  const W = pz.width;
  const H = pz.height;
  const logit = (v: number): number => {
    const c = Math.min(0.999999, Math.max(0.000001, v));
    return Math.log(c / (1 - c));
  };
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) s.rowLine[x] = grid[y * W + x]!;
    if (fillProbs(s, s.rowLine.subarray(0, W), pz.rows[y]!, s.pRow) === 0) {
      return false;
    }
    for (let x = 0; x < W; x++) p[y * W + x] = logit(s.pRow[x]!);
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) s.colLine[y] = grid[y * W + x]!;
    if (fillProbs(s, s.colLine.subarray(0, H), pz.cols[x]!, s.pCol) === 0) {
      return false;
    }
    for (let y = 0; y < H; y++) {
      p[y * W + x] = 1 / (1 + Math.exp(-(p[y * W + x]! + logit(s.pCol[y]!))));
    }
  }
  return true;
}

function countUnknown(grid: Int8Array): number {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

// Weighted line DP in log space. Each cell carries incoming log-odds
// (from the other direction's messages plus the prior); a placement's
// weight is the product of exp(log-odds) over its filled cells. Writes
// the per-cell fill probability into `p` and returns the log of the
// total weight, or null when no placement is consistent.
function weightedLineProbs(
  s: Scratch,
  line: Int8Array,
  clue: number[],
  logOdds: Float64Array,
  p: Float64Array,
): number | null {
  WORK++;
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1;
  const { lfw, lbw, emptyPref, filledPref, logPref } = s;
  // Same boundary rule as countPlacements: cells the loops never write
  // (lfw[j][0], lbw[j][L]) must stay -Infinity, not stale log-weights.
  for (let j = 1; j <= k; j++) lfw[j * W1] = -Infinity;
  for (let j = 0; j < k; j++) lbw[j * W1 + L] = -Infinity;
  for (let i = 0; i < L; i++) {
    emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
    filledPref[i + 1] = filledPref[i] + (line[i] === FILLED ? 1 : 0);
    logPref[i + 1] = logPref[i]! + logOdds[i]!;
  }
  logPref[0] = 0;
  const noEmpty = (a: number, b: number): boolean =>
    emptyPref[b]! - emptyPref[a]! === 0;
  const noFilled = (a: number, b: number): boolean =>
    filledPref[b]! - filledPref[a]! === 0;
  for (let i = 0; i <= L; i++) lfw[i] = noFilled(0, i) ? 0 : -Infinity;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let v = -Infinity;
      if (line[i - 1] !== FILLED) v = lfw[base + i - 1]!;
      const st = i - len;
      if (st >= 0 && noEmpty(st, i)) {
        const left =
          j === 1
            ? lfw[st]!
            : st >= 1 && line[st - 1] !== FILLED
              ? lfw[prev + st - 1]!
              : -Infinity;
        if (left > -Infinity) {
          v = logAdd(v, left + (logPref[i]! - logPref[st]!));
        }
      }
      lfw[base + i] = v;
    }
  }
  const logZ = lfw[k * W1 + L]!;
  if (logZ === -Infinity) return null;
  for (let i = 0; i <= L; i++) lbw[k * W1 + i] = noFilled(i, L) ? 0 : -Infinity;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    const base = j * W1;
    const next = (j + 1) * W1;
    for (let i = L - 1; i >= 0; i--) {
      let v = -Infinity;
      if (line[i] !== FILLED) v = lbw[base + i + 1]!;
      const e = i + len;
      if (e <= L && noEmpty(i, e)) {
        const right =
          j === k - 1
            ? lbw[k * W1 + e]!
            : e < L && line[e] !== FILLED
              ? lbw[next + e + 1]!
              : -Infinity;
        if (right > -Infinity) {
          v = logAdd(v, right + (logPref[e]! - logPref[i]!));
        }
      }
      lbw[base + i] = v;
    }
  }
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) {
      p[c] = 1;
      continue;
    }
    if (line[c] === EMPTY) {
      p[c] = 0;
      continue;
    }
    let acc = -Infinity;
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      for (let st = c - len + 1; st <= c; st++) {
        if (st < 0 || st + len > L) continue;
        if (emptyPref[st + len]! - emptyPref[st]! > 0) continue;
        const left =
          j === 0
            ? lfw[st]!
            : st >= 1 && line[st - 1] !== FILLED
              ? lfw[j * W1 + st - 1]!
              : -Infinity;
        if (left === -Infinity) continue;
        const e = st + len;
        const right =
          j === k - 1
            ? lbw[k * W1 + e]!
            : e < L && line[e] !== FILLED
              ? lbw[(j + 1) * W1 + e + 1]!
              : -Infinity;
        if (right === -Infinity) continue;
        acc = logAdd(acc, left + (logPref[e]! - logPref[st]!) + right);
      }
    }
    p[c] = acc === -Infinity ? 0 : Math.exp(acc - logZ);
  }
  return logZ;
}

const clampProb = (v: number): number =>
  Math.min(1 - 1e-9, Math.max(1e-9, v));
const logitOf = (v: number): number => {
  const c = clampProb(v);
  return Math.log(c / (1 - c));
};

// Belief propagation between row and column factors, with cavity
// correction. A row factor weighs its line by the column messages only
// (as log-odds); its outgoing message to a cell is the log-odds that
// the cell is filled given everything else, minus the log-odds the cell
// already received from the column side — otherwise each direction
// keeps confirming its own beliefs and the iteration diverges. The
// prior (clue density) is NOT fed into the factors; it is added once
// when the two messages are combined into a belief. Messages are
// updated in place, rows first, so the column sweep of the same
// iteration already sees the fresh row messages. Decided cells keep
// neutral (zero) messages. Writes the combined belief per cell into
// `beliefs`. Returns false when some line's weighted DP finds no
// consistent placement.
function beliefPropagation(
  s: Scratch,
  pz: Puzzle,
  grid: Int8Array,
  priorLogOdds: number,
  iters: number,
  damp: number,
  beliefs: Float64Array,
): boolean {
  const W = pz.width;
  const H = pz.height;
  const N = W * H;
  const rowMsg = new Float64Array(N);
  const colMsg = new Float64Array(N);
  const inOdds = new Float64Array(Math.max(W, H));
  let maxDelta = Infinity;
  for (let it = 0; it < iters && maxDelta > 0.005; it++) {
    maxDelta = 0;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        s.rowLine[x] = grid[y * W + x]!;
        inOdds[x] = colMsg[y * W + x]!;
      }
      const logZ = weightedLineProbs(
        s,
        s.rowLine.subarray(0, W),
        pz.rows[y]!,
        inOdds,
        s.pRow,
      );
      if (logZ === null) return false;
      for (let x = 0; x < W; x++) {
        const c = y * W + x;
        if (grid[c] !== UNKNOWN) continue;
        const nm = logitOf(s.pRow[x]!) - colMsg[c]!;
        const old = rowMsg[c]!;
        const v = (1 - damp) * old + damp * nm;
        rowMsg[c] = v;
        const d = Math.abs(v - old);
        if (d > maxDelta) maxDelta = d;
      }
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) {
        s.colLine[y] = grid[y * W + x]!;
        inOdds[y] = rowMsg[y * W + x]!;
      }
      const logZ = weightedLineProbs(
        s,
        s.colLine.subarray(0, H),
        pz.cols[x]!,
        inOdds,
        s.pCol,
      );
      if (logZ === null) return false;
      for (let y = 0; y < H; y++) {
        const c = y * W + x;
        if (grid[c] !== UNKNOWN) continue;
        const nm = logitOf(s.pCol[y]!) - rowMsg[c]!;
        const old = colMsg[c]!;
        const v = (1 - damp) * old + damp * nm;
        colMsg[c] = v;
        const d = Math.abs(v - old);
        if (d > maxDelta) maxDelta = d;
      }
    }
  }
  for (let i = 0; i < N; i++) {
    if (grid[i] === FILLED) beliefs[i] = 1;
    else if (grid[i] === EMPTY) beliefs[i] = 0;
    else {
      const lo = Math.max(
        -30,
        Math.min(30, rowMsg[i]! + colMsg[i]! + priorLogOdds),
      );
      beliefs[i] = 1 / (1 + Math.exp(-lo));
    }
  }
  return true;
}

interface AttemptOpts {
  tau: number;
  cap: number;
  bpIters: number;
  damp: number;
}

// One decimation pass: propagate, run BP, fix the most confident
// unknown cells in a batch, repeat. Returns 'solved', 'stuck' (needs
// DFS) or 'contradiction' (this attempt failed).
function decimate(
  s: Scratch,
  pz: Puzzle,
  grid: Int8Array,
  priorLogOdds: number,
  opts: AttemptOpts,
): 'solved' | 'stuck' | 'contradiction' {
  const N = pz.width * pz.height;
  const beliefs = new Float64Array(N);
  for (let round = 0; round < 60; round++) {
    const st = propagate(s, pz, grid);
    if (st !== 'stuck') return st;
    if (!beliefPropagation(s, pz, grid, priorLogOdds, opts.bpIters, opts.damp, beliefs)) {
      return 'stuck';
    }
    const cand: number[] = [];
    for (let i = 0; i < N; i++) {
      if (grid[i] === UNKNOWN && Math.abs(beliefs[i]! - 0.5) >= opts.tau) {
        cand.push(i);
      }
    }
    if (cand.length === 0) return 'stuck';
    cand.sort((a, b) => {
      // Most confident first; lowest index breaks ties.
      const da = Math.abs(beliefs[b]! - 0.5) - Math.abs(beliefs[a]! - 0.5);
      return da !== 0 ? da : a - b;
    });
    const take = Math.min(opts.cap, cand.length);
    for (let t = 0; t < take; t++) {
      const cell = cand[t]!;
      grid[cell] = beliefs[cell]! >= 0.5 ? FILLED : EMPTY;
    }
  }
  const st = propagate(s, pz, grid);
  return st === 'solved' ? 'solved' : st === 'contradiction' ? 'contradiction' : 'stuck';
}

// Depth-first search from a decimated grid, branching on the most
// confident unknown cell. `budget` is in work units from the caller's
// counter snapshot. Returns a solved grid or null.
function dfsFrom(
  s: Scratch,
  pz: Puzzle,
  grid0: Int8Array,
  budget: number,
): Int8Array | null {
  const startWork = WORK;
  const N = pz.width * pz.height;
  const p = new Float64Array(N);
  const rec = (grid: Int8Array): Int8Array | null => {
    if (WORK - startWork > budget) return null;
    const g = grid.slice();
    const st = propagate(s, pz, g);
    if (st === 'contradiction') return null;
    if (st === 'solved') return g;
    if (!oneShotMarginals(s, pz, g, p)) return null;
    let best = -1;
    let bestScore = -1;
    let bestP = 0.5;
    for (let i = 0; i < N; i++) {
      if (g[i] !== UNKNOWN) continue;
      const sc = Math.abs(p[i]! - 0.5);
      if (sc > bestScore) {
        bestScore = sc;
        best = i;
        bestP = p[i]!;
      }
    }
    if (best < 0) return null;
    for (const v of bestP >= 0.5 ? [FILLED, EMPTY] : [EMPTY, FILLED]) {
      const g2 = g.slice();
      g2[best] = v;
      const r = rec(g2);
      if (r) return r;
      if (WORK - startWork > budget) return null;
    }
    return null;
  };
  return rec(grid0);
}

// Solve one puzzle with the attempt chain; the first attempt that
// produces a verified grid wins. Returns the solved grid, or null when
// every attempt failed (caller writes a partial grid instead).
function solvePuzzle(s: Scratch, pz: Puzzle): Int8Array | null {
  let filled = 0;
  for (const r of pz.rows) for (const v of r) filled += v;
  const total = pz.width * pz.height;
  const density = Math.min(0.95, Math.max(0.05, filled / total));
  const priorLogOdds = Math.log(density / (1 - density));
  const attempts: AttemptOpts[] = [
    { tau: 0.45, cap: 400, bpIters: 15, damp: 0.7 },
    { tau: 0.45, cap: 400, bpIters: 20, damp: 0.5 },
    { tau: 0.45, cap: 100, bpIters: 15, damp: 0.7 },
  ];
  for (const opts of attempts) {
    if (WORK > GLOBAL_WORK_CAP) break;
    const grid = new Int8Array(total);
    const d = decimate(s, pz, grid, priorLogOdds, opts);
    if (d === 'solved') return grid;
    if (d === 'contradiction') continue;
    const solved = dfsFrom(s, pz, grid, 25000);
    if (solved) return solved;
  }
  return null;
}

function parsePuzzle(text: string): Puzzle {
  const lines = text
    .split('\n')
    .map((l) => l.trim())
    .filter((l) => l.length > 0);
  const [width, height] = lines[0]!.split(/\s+/).map(Number);
  const parseClue = (l: string): number[] => {
    const t = l.trim();
    if (t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < height!; y++) rows.push(parseClue(lines[1 + y]!));
  for (let x = 0; x < width!; x++) {
    cols.push(parseClue(lines[1 + height! + x]!));
  }
  return { width: width!, height: height!, rows, cols };
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(inputDir).sort();
  for (const id of ids) {
    const pz = parsePuzzle(
      readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8'),
    );
    let maxBlocks = 0;
    for (const r of pz.rows) maxBlocks = Math.max(maxBlocks, r.length);
    for (const c of pz.cols) maxBlocks = Math.max(maxBlocks, c.length);
    const s = makeScratch(Math.max(pz.width, pz.height), maxBlocks);
    const solved = solvePuzzle(s, pz);
    const grid = new Int8Array(pz.width * pz.height);
    if (solved) {
      grid.set(solved);
    } else {
      // Partial grid: keep whatever propagation settled, unknowns empty.
      // Format-valid, zero points for this puzzle, run stays alive.
      const g = new Int8Array(pz.width * pz.height);
      propagate(s, pz, g);
      for (let i = 0; i < g.length; i++) {
        grid[i] = g[i] === FILLED ? FILLED : EMPTY;
      }
    }
    const lines: string[] = [];
    for (let y = 0; y < pz.height; y++) {
      let row = '';
      for (let x = 0; x < pz.width; x++) {
        row += grid[y * pz.width + x] === FILLED ? '#' : '.';
      }
      lines.push(row);
    }
    mkdirSync(join(outputDir, id), { recursive: true });
    writeFileSync(join(outputDir, id, 'solution.txt'), lines.join('\n') + '\n');
  }
}

main();
