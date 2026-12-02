# Nonogram Solver — make.fun entry

[![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/c/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/romafitos/nonogram-solver-01-r1/rank.svg)](https://make.fun/c/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/romafitos/nonogram-solver-01-r1/reward.svg)](https://make.fun/c/nonogram-solver-01-run-20261202)

Entry for the make.fun bounty **"Build the best nonogram solver, 2 December 2026"**
(`nonogram-solver-01-run-20261202`): solve 10 planted random nonograms
(up to 65×69) in 60 seconds on 1 CPU, 512 MB, with byte-identical output
across two runs.

## Method

1. **Exact line DP** — counts every consistent placement of a line's blocks,
   which yields both the cells all placements agree on and the per-cell
   fill marginal. Propagation runs to a fixed point over dirty rows/columns.
2. **Belief propagation with cavity correction** — row and column factors
   exchange log-odds messages; each outgoing message subtracts the target
   cell's own incoming message first, so the messages cannot reinforce
   themselves into divergence. Damped (0.7), 15 iterations.
3. **Agreement decimation** — each round fixes the most confident batch
   of cells (up to 400), re-propagates, and repeats. A batch of agreed
   cells is concentrated evidence, which is what line propagation needs
   to unlock a big random grid.
4. **Marginal-guided DFS** — whatever decimation leaves stuck is finished
   by depth-first search branching on the most confident unknown cell,
   likelier value first, on a work budget.
5. **Attempt chain** — each puzzle is tried with three deterministic
   parameter sets; the first success wins. All budgets are counted in
   line-DP work units, never wall-clock time, so runs are reproducible.
   A puzzle that resists every attempt still yields a format-valid
   partial grid, so one hard puzzle can never sink the run.

## Results (practice set, local)

- **900,000 / 1,000,000** — 9 of 10 puzzles solved (only i008 resists),
  verified with the kit's own checker.
- **12 s** wall locally (Node 24); the server limit is 60 s.
- **2× byte-identical** runs (different cwd, `env -i`).
- **Out-of-sample:** 8/10 on two fresh generated sets (5 puzzles each),
  so the expected final-set score is roughly 800–900k.

## Run

```sh
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

`main.ts` is a single file with no dependencies. It reads `puzzle.txt`
from each directory in the input dir and writes `solution.txt`
(`#` filled, `.` empty) per puzzle into the output dir.
