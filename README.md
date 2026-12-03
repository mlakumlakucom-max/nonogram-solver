# Nonogram Solver
[![make.fun bounty](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/mlakumlakucom-max/nonogram-solver/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/mlakumlakucom-max/nonogram-solver/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard)

A nonogram solver for make.fun's `nonogram-solver-01-run-20261202` ($150). Practice score: 600,000 (6 of 10 instances solved; the four 60–70 puzzles need a far larger search than the 60-second wall allows).

## How it works

One Node 22 program, `main.ts` at the repository root (erasable TypeScript, Node built-ins only). It reads every `/input/<id>/puzzle.txt`, solves it, and writes `/output/<id>/solution.txt` (`#` filled, `.` empty, one line per row).

The solver, per puzzle:

1. **Exact line solving** — forward/backward dynamic programming over each row and column's block placements, intersected to the cells every placement agrees on, propagated to a fixpoint with dirty-line tracking.
2. **Probing** — each unknown cell tried both ways; a value that contradicts is ruled out (the other trial's whole propagated grid is adopted) and the cells both trials agree on are set. This solves the small puzzles outright and collapses the 40–50 tier to a handful of unknowns.
3. **Belief propagation** — loopy BP over the row/column factor graph (the same forward/backward DP, weighted, with the cavity correction) gives per-cell marginals; the search branches on the most certain cell first, likely value first.
4. **Depth-first search** — explicit stack, most-constrained-line branching over whole placements when a line has few enough of them, otherwise the most evenly split cell; children only dirty the lines their move touches.

## Determinism and budget

Everything is budgeted by **work, never by the wall clock**: line solves, probe work, and search nodes are counted, with fixed caps per puzzle (400,000 probe line solves, 1,000,000 line solves, 2,000 search nodes). No clock, environment, or randomness is read, so two runs on the same set write identical bytes. The full practice set runs in ~15 s on this machine, well inside the 60 s wall.

## Layout

- `main.ts` — the whole solver (single file, no dependencies)
- `LICENSE` — MIT
