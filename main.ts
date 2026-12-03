// Nonogram solver: exact line solving by dynamic programming, propagation to a
// fixpoint, then deterministic depth-first search with placement-count
// branching. Budgeted by work (line solves and search nodes), never by the wall
// clock, so two runs on the same set write identical bytes.
//
// A grid cell is 0 unknown, 1 filled, 2 empty. Puzzle clues are block lengths
// per row (top to bottom) and per column (left to right); an empty line's clue
// is []. Any grid satisfying every clue scores, so the search stops at the
// first fully consistent grid it finds.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Work budgets (counts, not time): they bound the whole run deterministically.
const MAX_LINE_SOLVES_PER_PUZZLE = 1_000_000;
const MAX_PROBE_LINE_SOLVES = 400_000;
const MAX_SEARCH_NODES_PER_PUZZLE = 2000;
// Placement counts are capped here; only their order matters for branching.
const COUNT_CAP = 1_000_000_000;

type Puzzle = { width: number; height: number; rows: number[][]; cols: number[][] };

function readPuzzle(text: string): Puzzle {
  const lines = text.split('\n');
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (s: string | undefined): number[] => {
    const t = (s ?? '').trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

function lineMatches(line: Int8Array, clue: number[]): boolean {
  const runs: number[] = [];
  let run = 0;
  for (let i = 0; i < line.length; i++) {
    if (line[i] === FILLED) run++;
    else if (run > 0) {
      runs.push(run);
      run = 0;
    }
  }
  if (run > 0) runs.push(run);
  if (runs.length !== clue.length) return false;
  for (let i = 0; i < runs.length; i++) if (runs[i] !== clue[i]) return false;
  return true;
}

type Status = 'solved' | 'stuck' | 'contradiction' | 'budget';

class Solver {
  p: Puzzle;
  work = 0; // line solves spent
  nodes = 0; // search nodes spent
  rowBuf: Int8Array;
  rowOut: Int8Array;
  colBuf: Int8Array;
  colOut: Int8Array;
  // Reused DP scratch, sized for the longest line / longest clue list.
  fwd: Uint8Array;
  bwd: Uint8Array;
  emptyBefore: Int32Array;
  filledBefore: Int32Array;
  canEmpty: Uint8Array;
  fillMark: Int32Array;
  // Reused counting-DP scratch for placement counts.
  fwdC: Float64Array;
  bwdC: Float64Array;
  fillCount: Float64Array;
  // Reused weighted-DP scratch for belief propagation.
  fwdW: Float64Array;
  bwdW: Float64Array;
  a0: Float64Array;
  a1: Float64Array;
  pre: Float64Array;
  zc: Int32Array;
  margW: Float64Array;
  maxK: number;
  maxL: number;

  constructor(p: Puzzle) {
    this.p = p;
    this.rowBuf = new Int8Array(p.width);
    this.rowOut = new Int8Array(p.width);
    this.colBuf = new Int8Array(p.height);
    this.colOut = new Int8Array(p.height);
    this.maxL = Math.max(p.width, p.height);
    this.maxK = 0;
    for (const c of [...p.rows, ...p.cols]) if (c.length > this.maxK) this.maxK = c.length;
    const W1 = this.maxL + 1;
    const W2 = this.maxL + 2;
    this.fwd = new Uint8Array((this.maxK + 1) * W1);
    this.bwd = new Uint8Array((this.maxK + 1) * W2);
    this.emptyBefore = new Int32Array(this.maxL + 1);
    this.filledBefore = new Int32Array(this.maxL + 1);
    this.canEmpty = new Uint8Array(this.maxL);
    this.fillMark = new Int32Array(this.maxL + 1);
    this.fwdC = new Float64Array((this.maxK + 1) * W1);
    this.bwdC = new Float64Array((this.maxK + 1) * W2);
    this.fillCount = new Float64Array(this.maxL);
    this.fwdW = new Float64Array((this.maxK + 1) * W1);
    this.bwdW = new Float64Array((this.maxK + 1) * W2);
    this.a0 = new Float64Array(this.maxL);
    this.a1 = new Float64Array(this.maxL);
    this.pre = new Float64Array(this.maxL + 1);
    this.zc = new Int32Array(this.maxL + 1);
    this.margW = new Float64Array(this.maxL);
  }

  // One line solved exactly: `line` against `clue`. Writes every cell all
  // consistent placements agree on into `out` (leaving the rest UNKNOWN) and
  // returns true, or false when no placement fits the known cells at all.
  //
  // fwd[j][i]: blocks 0..j-1 fit inside cells [0, i). bwd[j][i]: blocks j..k-1
  // fit inside cells [i, L). A cell can be empty when some split j has the
  // prefix and suffix both fitting around it; it can be filled when some block
  // covers it with a fitting prefix before and suffix after.
  solveLine(line: Int8Array, clue: number[], out: Int8Array): boolean {
    const L = line.length;
    const k = clue.length;
    const W1 = L + 1;
    const fwd = this.fwd;
    const bwd = this.bwd;
    const emptyBefore = this.emptyBefore;
    const filledBefore = this.filledBefore;
    for (let i = 0; i < L; i++) {
      emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
      filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
    }
    for (let i = 0; i <= L; i++) fwd[i] = filledBefore[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) fwd[j * W1] = 0; // no block fits in zero cells
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
        const s = i - len;
        if (!ok && s >= 0 && emptyBefore[i] - emptyBefore[s] === 0) {
          if (j === 1) ok = fwd[s] === 1;
          else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
        }
        fwd[base + i] = ok ? 1 : 0;
      }
    }
    if (fwd[k * W1 + L] !== 1) return false;

    const W2 = L + 2;
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = filledBefore[L] - filledBefore[i] === 0 ? 1 : 0;
    for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0; // blocks remain, no cells left
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
        const e = i + len;
        if (!ok && e <= L && emptyBefore[e] - emptyBefore[i] === 0) {
          if (j === k - 1) ok = bwd[k * W2 + e] === 1;
          else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
        }
        bwd[base + i] = ok ? 1 : 0;
      }
    }

    for (let c = 0; c < L; c++) this.canEmpty[c] = 0;
    for (let c = 0; c < L; c++) {
      if (line[c] === FILLED) continue;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
          this.canEmpty[c] = 1;
          break;
        }
      }
    }
    for (let c = 0; c <= L; c++) this.fillMark[c] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      const prev = j * W1;
      const next = (j + 1) * W2;
      for (let s = 0; s + len <= L; s++) {
        if (emptyBefore[s + len] - emptyBefore[s] !== 0) continue;
        const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right =
          j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
        if (!right) continue;
        this.fillMark[s]++;
        this.fillMark[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += this.fillMark[c];
      const f = run > 0;
      const e = this.canEmpty[c] === 1;
      if (!f && !e) return false;
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return true;
  }

  // Number of placements of `clue` consistent with `line`, capped at
  // COUNT_CAP, and per-cell counts of placements that fill the cell
  // (into this.fillCount). Returns 0 when no placement fits.
  lineStats(line: Int8Array, clue: number[]): number {
    const L = line.length;
    const k = clue.length;
    const W1 = L + 1;
    const fwd = this.fwdC;
    const bwd = this.bwdC;
    const emptyBefore = this.emptyBefore;
    const filledBefore = this.filledBefore;
    for (let i = 0; i < L; i++) {
      emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
      filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
    }
    const cap = (v: number): number => (v > COUNT_CAP ? COUNT_CAP : v);
    for (let c = 0; c < L; c++) this.fillCount[c] = 0;

    for (let i = 0; i <= L; i++) fwd[i] = filledBefore[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) fwd[j * W1] = 0; // no block fits in zero cells
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let v = line[i - 1] !== FILLED ? fwd[base + i - 1] : 0;
        const s = i - len;
        if (s >= 0 && emptyBefore[i] - emptyBefore[s] === 0) {
          if (j === 1) v += fwd[s];
          else if (s >= 1 && line[s - 1] !== FILLED) v += fwd[prev + s - 1];
        }
        fwd[base + i] = cap(v);
      }
    }
    const total = fwd[k * W1 + L];
    if (total === 0) return 0;

    const W2 = L + 2;
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = filledBefore[L] - filledBefore[i] === 0 ? 1 : 0;
    for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0; // blocks remain, no cells left
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let v = line[i] !== FILLED ? bwd[base + i + 1] : 0;
        const e = i + len;
        if (e <= L && emptyBefore[e] - emptyBefore[i] === 0) {
          if (j === k - 1) v += bwd[k * W2 + e];
          else if (e < L && line[e] !== FILLED) v += bwd[next + e + 1];
        }
        bwd[base + i] = cap(v);
      }
    }
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      const prev = j * W1;
      const next = (j + 1) * W2;
      for (let s = 0; s + len <= L; s++) {
        if (emptyBefore[s + len] - emptyBefore[s] !== 0) continue;
        const left = j === 0 ? fwd[s] : s >= 1 && line[s - 1] !== FILLED ? fwd[prev + s - 1] : 0;
        if (left === 0) continue;
        const e = s + len;
        const right = j === k - 1 ? bwd[k * W2 + e] : e < L && line[e] !== FILLED ? bwd[next + e + 1] : 0;
        if (right === 0) continue;
        const w = cap(left * right);
        for (let c = s; c < e; c++) this.fillCount[c] = cap(this.fillCount[c] + w);
      }
    }
    return total;
  }

  // Weighted line messages: given per-cell external weights w0[i], w1[i]
  // (the other lines' opinion of the cell), the factor-to-variable message
  // for each cell — how strongly this line alone says the cell is filled.
  // Forward-backward with multiplicative weights, then the cavity
  // correction: the DP marginal includes the cell's own weight, so it is
  // divided out (A = m/w1, B = (1-m)/w0, message = A/(A+B)).
  lineMessages(line: Int8Array, clue: number[], w0: Float64Array, w1: Float64Array, out: Float64Array): number {
    const L = line.length;
    const k = clue.length;
    const W1 = L + 1;
    const W2 = L + 2;
    const fwd = this.fwdW;
    const bwd = this.bwdW;
    const a0 = this.a0;
    const a1 = this.a1;
    const pre = this.pre;
    const zc = this.zc;
    for (let i = 0; i < L; i++) {
      a0[i] = line[i] === FILLED ? 0 : w0[i];
      a1[i] = line[i] === EMPTY ? 0 : w1[i];
    }
    pre[0] = 1;
    zc[0] = 0;
    for (let i = 0; i < L; i++) {
      zc[i + 1] = zc[i] + (a1[i] === 0 ? 1 : 0);
      pre[i + 1] = pre[i] * (a1[i] === 0 ? 1 : a1[i]);
    }
    const prod1 = (s: number, e: number): number => (zc[e]! - zc[s]! > 0 ? 0 : pre[e]! / pre[s]!);
    for (let i = 0; i <= L; i++) fwd[i] = i === 0 ? 1 : fwd[i - 1]! * a0[i - 1]!;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let v = a0[i - 1]! * fwd[base + i - 1]!;
        const s = i - len;
        if (s >= 0) {
          const pr = prod1(s, i);
          if (pr > 0) {
            if (j === 1) v += pr * fwd[s]!;
            else if (s >= 1) v += pr * a0[s - 1]! * fwd[prev + s - 1]!;
          }
        }
        fwd[base + i] = v;
      }
    }
    const Z = fwd[k * W1 + L]!;
    if (Z <= 0) return 0;
    for (let i = L; i >= 0; i--) bwd[k * W2 + i] = i === L ? 1 : bwd[k * W2 + i + 1]! * a0[i]!;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let v = a0[i]! * bwd[base + i + 1]!;
        const e = i + len;
        if (e <= L) {
          const pr = prod1(i, e);
          if (pr > 0) {
            if (j === k - 1) v += pr * bwd[k * W2 + e]!;
            else if (e < L) v += pr * a0[e]! * bwd[next + e + 1]!;
          }
        }
        bwd[base + i] = v;
      }
    }
    const marg = this.margW;
    for (let c = 0; c < L; c++) marg[c] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      const prev = j * W1;
      const next = (j + 1) * W2;
      for (let s = 0; s + len <= L; s++) {
        const pr = prod1(s, s + len);
        if (pr === 0) continue;
        const left = j === 0 ? fwd[s]! : s >= 1 ? a0[s - 1]! * fwd[prev + s - 1]! : 0;
        if (left === 0) continue;
        const e = s + len;
        const right = j === k - 1 ? bwd[k * W2 + e]! : e < L ? a0[e]! * bwd[next + e + 1]! : 0;
        if (right === 0) continue;
        const w = left * pr * right;
        for (let c = s; c < e; c++) marg[c] = marg[c]! + w;
      }
    }
    for (let c = 0; c < L; c++) {
      const m = Math.min(1, Math.max(0, marg[c]! / Z));
      const A = a1[c]! > 0 ? m / a1[c]! : m <= 1e-12 ? 0 : Infinity;
      const B = a0[c]! > 0 ? (1 - m) / a0[c]! : 1 - m <= 1e-12 ? 0 : Infinity;
      out[c] = A + B === 0 ? 0.5 : A / (A + B);
      if (!isFinite(out[c]!)) out[c] = A === Infinity ? 1 : 0;
    }
    return Z;
  }

  // Belief propagation over the row/column factor graph, on the current
  // partial grid: each line is a factor (uniform over its placements), each
  // cell a variable with prior = the puzzle's overall filled density.
  // Messages are damped (0.5) and the run is a fixed iteration count with a
  // deterministic convergence stop, so the result is identical every run.
  // Returns per-cell P(filled); known cells read 1 or 0.
  computeBeliefs(grid: Int8Array): Float64Array {
    const { width: W, height: H, rows, cols } = this.p;
    let totalFilled = 0;
    for (const r of rows) for (const b of r) totalFilled += b;
    const d = totalFilled / (W * H);
    const rowMsg = new Float64Array(W * H).fill(d);
    const colMsg = new Float64Array(W * H).fill(d);
    const w0 = new Float64Array(this.maxL);
    const w1 = new Float64Array(this.maxL);
    const marg = new Float64Array(this.maxL);
    const line = new Int8Array(this.maxL);
    for (let it = 0; it < 40; it++) {
      let maxCh = 0;
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          line[x] = grid[y * W + x]!;
          const cm = colMsg[y * W + x]!;
          w1[x] = d * cm;
          w0[x] = (1 - d) * (1 - cm);
        }
        this.lineMessages(line.subarray(0, W), rows[y]!, w0, w1, marg);
        for (let x = 0; x < W; x++) {
          const nv = 0.5 * rowMsg[y * W + x]! + 0.5 * marg[x]!;
          const ch = Math.abs(nv - rowMsg[y * W + x]!);
          if (ch > maxCh) maxCh = ch;
          rowMsg[y * W + x] = nv;
        }
      }
      for (let x = 0; x < W; x++) {
        for (let y = 0; y < H; y++) {
          line[y] = grid[y * W + x]!;
          const rm = rowMsg[y * W + x]!;
          w1[y] = d * rm;
          w0[y] = (1 - d) * (1 - rm);
        }
        this.lineMessages(line.subarray(0, H), cols[x]!, w0, w1, marg);
        for (let y = 0; y < H; y++) {
          const nv = 0.5 * colMsg[y * W + x]! + 0.5 * marg[y]!;
          const ch = Math.abs(nv - colMsg[y * W + x]!);
          if (ch > maxCh) maxCh = ch;
          colMsg[y * W + x] = nv;
        }
      }
      if (maxCh < 1e-6) break;
    }
    const belief = new Float64Array(W * H);
    for (let i = 0; i < W * H; i++) {
      if (grid[i] === FILLED) {
        belief[i] = 1;
        continue;
      }
      if (grid[i] === EMPTY) {
        belief[i] = 0;
        continue;
      }
      const f = d * rowMsg[i]! * colMsg[i]!;
      const e = (1 - d) * (1 - rowMsg[i]!) * (1 - colMsg[i]!);
      belief[i] = f + e === 0 ? 0.5 : f / (f + e);
    }
    return belief;
  }

  // Line solving to a fixpoint on `grid` (changed in place). Only lines
  // flagged dirty are revisited; a line that gains a known cell dirties the
  // lines crossing it. Returns the settle status.
  propagate(grid: Int8Array, dirtyRows: Uint8Array, dirtyCols: Uint8Array): Status {
    const { width: W, height: H, rows, cols } = this.p;
    for (let more = true; more; ) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!dirtyRows[y]) continue;
        dirtyRows[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          this.rowBuf[x] = grid[y * W + x];
          if (this.rowBuf[x] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > MAX_LINE_SOLVES_PER_PUZZLE) return 'budget';
        if (!this.solveLine(this.rowBuf, rows[y]!, this.rowOut)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (this.rowOut[x] !== this.rowBuf[x]) {
            grid[y * W + x] = this.rowOut[x];
            dirtyCols[x] = 1;
            more = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!dirtyCols[x]) continue;
        dirtyCols[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          this.colBuf[y] = grid[y * W + x];
          if (this.colBuf[y] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > MAX_LINE_SOLVES_PER_PUZZLE) return 'budget';
        if (!this.solveLine(this.colBuf, cols[x]!, this.colOut)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (this.colOut[y] !== this.colBuf[y]) {
            grid[y * W + x] = this.colOut[y];
            dirtyRows[y] = 1;
            more = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return this.verify(grid) ? 'solved' : 'contradiction';
  }

  verify(grid: Int8Array): boolean {
    const { width: W, height: H, rows, cols } = this.p;
    for (let y = 0; y < H; y++) {
      if (!lineMatches(grid.subarray(y * W, (y + 1) * W), rows[y]!)) return false;
    }
    for (let x = 0; x < W; x++) {
      const col = new Int8Array(H);
      for (let y = 0; y < H; y++) col[y] = grid[y * W + x]!;
      if (!lineMatches(col, cols[x]!)) return false;
    }
    return true;
  }

  // All placements of `clue` consistent with `line`, as full lines of FILLED /
  // EMPTY cells, or null when there are more than `cap` of them. Depth-first
  // over the blocks: the gap before a block must hold no FILLED cell, the
  // block itself no EMPTY cell, and the separator after a non-last block
  // must not be FILLED.
  enumPlacements(line: Int8Array, clue: number[], cap: number): Int8Array[] | null {
    const L = line.length;
    const k = clue.length;
    const out: Int8Array[] = [];
    const buf = new Int8Array(L);
    const rec = (j: number, pos: number): boolean => {
      if (out.length > cap) return false;
      if (j === k) {
        for (let i = pos; i < L; i++) if (line[i] === FILLED) return true;
        for (let i = pos; i < L; i++) buf[i] = EMPTY;
        out.push(buf.slice());
        return true;
      }
      const len = clue[j]!;
      let minAfter = 0;
      for (let t = j + 1; t < k; t++) minAfter += clue[t]! + 1;
      for (let s = pos; s + len + minAfter <= L; s++) {
        let ok = true;
        for (let i = pos; i < s; i++) {
          if (line[i] === FILLED) {
            ok = false;
            break;
          }
        }
        if (!ok) break; // a FILLED cell stays in the gap for every later start
        for (let i = s; i < s + len; i++) {
          if (line[i] === EMPTY) {
            ok = false;
            break;
          }
        }
        if (!ok) continue;
        for (let i = pos; i < s; i++) buf[i] = EMPTY;
        for (let i = s; i < s + len; i++) buf[i] = FILLED;
        if (j === k - 1) {
          if (!rec(k, s + len)) return false;
        } else {
          if (s + len >= L || line[s + len] === FILLED) continue;
          buf[s + len] = EMPTY;
          if (!rec(j + 1, s + len + 1)) return false;
        }
      }
      return true;
    };
    if (!rec(0, 0)) return null;
    return out;
  }

  // Branch moves for a stuck grid: the line (row or column) with the fewest
  // consistent placements, branched over its placements when there are few
  // enough to enumerate, else over the two values of its most evenly split
  // unknown cell. A move is the cells it sets, as {cells, values}.
  branchMoves(grid: Int8Array): { cells: Int32Array; values: Int8Array }[] {
    const { width: W, height: H, rows, cols } = this.p;
    // The minimum-placement line is almost always among the lines with the
    // fewest unknown cells, so only those get the (costly) placement count.
    // Score lines by unknown count and keep the 8 smallest of each kind.
    const rowCand: number[] = [];
    const colCand: number[] = [];
    {
      const counts: number[] = [];
      for (let y = 0; y < H; y++) {
        let n = 0;
        for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
        counts.push(n);
      }
      const order = [...Array(H).keys()].sort((a, b) => counts[a]! - counts[b]! || a - b);
      for (let i = 0; i < Math.min(8, H); i++) if (counts[order[i]!]! > 0) rowCand.push(order[i]!);
    }
    {
      const counts: number[] = [];
      for (let x = 0; x < W; x++) {
        let n = 0;
        for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
        counts.push(n);
      }
      const order = [...Array(W).keys()].sort((a, b) => counts[a]! - counts[b]! || a - b);
      for (let i = 0; i < Math.min(8, W); i++) if (counts[order[i]!]! > 0) colCand.push(order[i]!);
    }
    let bestIsRow = true;
    let bestIndex = -1;
    let bestTotal = Infinity;
    let bestCell = -1;
    let bestFirst = FILLED;
    let bestWorst = Infinity;
    for (const y of rowCand) {
      for (let x = 0; x < W; x++) this.rowBuf[x] = grid[y * W + x];
      const total = this.lineStats(this.rowBuf, rows[y]!);
      if (total <= 1 || total >= bestTotal) continue;
      bestTotal = total;
      bestIsRow = true;
      bestIndex = y;
      bestWorst = Infinity;
      for (let x = 0; x < W; x++) {
        if (this.rowBuf[x] !== UNKNOWN) continue;
        const f = this.fillCount[x]!;
        const worst = Math.max(f, total - f);
        if (worst < bestWorst) {
          bestWorst = worst;
          bestCell = y * W + x;
          bestFirst = f * 2 >= total ? FILLED : EMPTY;
        }
      }
    }
    for (const x of colCand) {
      for (let y = 0; y < H; y++) this.colBuf[y] = grid[y * W + x];
      const total = this.lineStats(this.colBuf, cols[x]!);
      if (total <= 1 || total >= bestTotal) continue;
      bestTotal = total;
      bestIsRow = false;
      bestIndex = x;
      bestWorst = Infinity;
      for (let y = 0; y < H; y++) {
        if (this.colBuf[y] !== UNKNOWN) continue;
        const f = this.fillCount[y]!;
        const worst = Math.max(f, total - f);
        if (worst < bestWorst) {
          bestWorst = worst;
          bestCell = y * W + x;
          bestFirst = f * 2 >= total ? FILLED : EMPTY;
        }
      }
    }
    if (bestIndex < 0) {
      // No line with more than one placement: fall back to the first unknown.
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN) return [
          { cells: new Int32Array([i]), values: new Int8Array([FILLED]) },
          { cells: new Int32Array([i]), values: new Int8Array([EMPTY]) },
        ];
      }
      return [];
    }
    if (bestTotal <= 256) {
      const line = bestIsRow ? this.rowBuf : this.colBuf;
      // Rebuild the chosen line's buffer (the last lineStats call above may
      // have been for a different line).
      if (bestIsRow) {
        for (let x = 0; x < W; x++) line[x] = grid[bestIndex * W + x];
      } else {
        for (let y = 0; y < H; y++) line[y] = grid[y * W + bestIndex];
      }
      const clue = bestIsRow ? rows[bestIndex]! : cols[bestIndex]!;
      const placements = this.enumPlacements(line, clue, 256);
      if (placements !== null) {
        const moves: { cells: Int32Array; values: Int8Array }[] = [];
        for (const p of placements) {
          const cells: number[] = [];
          const values: number[] = [];
          for (let i = 0; i < p.length; i++) {
            const cell = bestIsRow ? bestIndex * W + i : i * W + bestIndex;
            if (grid[cell] === UNKNOWN) {
              cells.push(cell);
              values.push(p[i]!);
            }
          }
          moves.push({ cells: new Int32Array(cells), values: new Int8Array(values) });
        }
        return moves;
      }
    }
    return [
      { cells: new Int32Array([bestCell]), values: new Int8Array([bestFirst]) },
      { cells: new Int32Array([bestCell]), values: new Int8Array([bestFirst === FILLED ? EMPTY : FILLED]) },
    ];
  }

  // Probing on `grid` (changed in place): line solving, then each unknown
  // cell tried both ways. A value that contradicts is ruled out (the other
  // value's whole trial grid is adopted, propagations included); the cells
  // both trials agree on are set. Repeats until a full pass moves nothing.
  // Returns the settle status; the grid only ever gains exact deductions.
  probe(grid: Int8Array): Status {
    const { width: W, height: H } = this.p;
    const allRows = new Uint8Array(H).fill(1);
    const allCols = new Uint8Array(W).fill(1);
    let r = this.propagate(grid, allRows, allCols);
    if (r !== 'stuck') return r;
    for (let moved = true; moved; ) {
      moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        const y = (cell / W) | 0;
        const x = cell % W;
        const trial = (value: number): { grid: Int8Array; status: Status } => {
          const g = grid.slice();
          g[cell] = value;
          const dr = new Uint8Array(H);
          const dc = new Uint8Array(W);
          dr[y] = 1;
          dc[x] = 1;
          return { grid: g, status: this.propagate(g, dr, dc) };
        };
        const a = trial(FILLED);
        if (a.status === 'solved') {
          grid.set(a.grid);
          return 'solved';
        }
        if (this.budgetOut || this.work > MAX_PROBE_LINE_SOLVES) return 'stuck';
        const b = trial(EMPTY);
        if (b.status === 'solved' && a.status === 'contradiction') {
          grid.set(b.grid);
          return 'solved';
        }
        if (this.budgetOut || this.work > MAX_PROBE_LINE_SOLVES) return 'stuck';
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
            const rr = this.propagate(grid, new Uint8Array(H).fill(1), new Uint8Array(W).fill(1));
            if (rr !== 'stuck') return rr;
          }
        }
        if (changed) moved = true;
        if (this.budgetOut || this.work > MAX_PROBE_LINE_SOLVES) return 'stuck';
      }
    }
    return 'stuck';
  }

  // Branch moves from the root belief-propagation run: the most certain
  // still-unknown cell, likely value first. Returns null when the beliefs
  // have gone flat (certainty under 0.05) and the caller should fall back
  // to placement-count branching.
  bpBranch(grid: Int8Array): { cells: Int32Array; values: Int8Array }[] | null {
    const beliefs = this.beliefs;
    const order = this.bpOrder;
    if (beliefs === null || order === null) return null;
    for (const cell of order) {
      if (grid[cell] !== UNKNOWN) continue;
      const b = beliefs[cell]!;
      if (Math.abs(b - 0.5) < 0.05) return null;
      const first = b > 0.5 ? FILLED : EMPTY;
      return [
        { cells: new Int32Array([cell]), values: new Int8Array([first]) },
        { cells: new Int32Array([cell]), values: new Int8Array([first === FILLED ? EMPTY : FILLED]) },
      ];
    }
    return null;
  }

  beliefs: Float64Array | null = null;
  bpOrder: Int32Array | null = null;

  // Depth-first search (explicit stack, so deep trees cannot overflow the
  // call stack). The root node runs belief propagation once and branches in
  // certainty order; deeper nodes reuse that order, falling back to
  // placement-count branching when the beliefs go flat. A child node only
  // dirties the rows and columns of the cells its move set, so propagation
  // revisits just the lines the guess can move. Returns a solved grid, or
  // null when the budget ran out.
  search(): Int8Array | null {
    const { width: W, height: H } = this.p;
    const start = new Int8Array(W * H);
    // Root probing first: it solves the small puzzles outright and collapses
    // the medium ones to a handful of unknowns before any search.
    const pr = this.probe(start);
    if (pr === 'solved') return start;
    if (pr === 'contradiction') return null;
    type Move = { cells: Int32Array; values: Int8Array };
    type Frame = { grid: Int8Array; moves: Move[] | null; next: number; dr: Uint8Array; dc: Uint8Array };
    // The root grid is already settled by probing; its first propagate is a
    // no-op check (no dirty lines), children dirty their move's lines.
    const stack: Frame[] = [{ grid: start, moves: null, next: 0, dr: new Uint8Array(H), dc: new Uint8Array(W) }];
    while (stack.length > 0) {
      const frame = stack[stack.length - 1]!;
      if (frame.moves === null) {
        if (++this.nodes > MAX_SEARCH_NODES_PER_PUZZLE) return null;
        const status = this.propagate(frame.grid, frame.dr, frame.dc);
        if (status === 'solved') return frame.grid;
        if (status !== 'stuck') {
          stack.pop();
          continue;
        }
        if (this.beliefs === null) {
          this.beliefs = this.computeBeliefs(frame.grid);
          const idx: number[] = [];
          for (let i = 0; i < frame.grid.length; i++) if (frame.grid[i] === UNKNOWN) idx.push(i);
          idx.sort((a, b) => {
            const ca = Math.abs(this.beliefs![a]! - 0.5);
            const cb = Math.abs(this.beliefs![b]! - 0.5);
            return cb - ca || a - b;
          });
          this.bpOrder = new Int32Array(idx);
        }
        frame.moves = this.bpBranch(frame.grid) ?? this.branchMoves(frame.grid);
        frame.next = 0;
        if (frame.moves.length === 0) {
          stack.pop();
          continue;
        }
      }
      if (frame.next < frame.moves.length) {
        const move = frame.moves[frame.next++]!;
        const child = frame.grid.slice();
        const dr = new Uint8Array(H);
        const dc = new Uint8Array(W);
        for (let i = 0; i < move.cells.length; i++) {
          const cell = move.cells[i]!;
          child[cell] = move.values[i]!;
          dr[(cell / W) | 0] = 1;
          dc[cell % W] = 1;
        }
        stack.push({ grid: child, moves: null, next: 0, dr, dc });
      } else {
        stack.pop();
      }
    }
    return null;
  }
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const { width: W, height: H } = p;
  const lines: string[] = [];
  for (let y = 0; y < H; y++) {
    let s = '';
    for (let x = 0; x < W; x++) s += grid[y * W + x] === FILLED ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const puzzle = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const solver = new Solver(puzzle);
  const solved = solver.search();
  if (process.env.MAKEFUN_DEBUG) {
    console.error(id, 'work=' + solver.work, 'nodes=' + solver.nodes, 'solved=' + !!solved);
  }
  const grid = solved ?? new Int8Array(puzzle.width * puzzle.height);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
