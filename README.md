# nonogram-solver-01-run-20261202 entry

[![make.fun bounty](/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![rank](/badge/nonogram-solver-01-run-20261202/prosky1/nonogram-solver-01-run-20261202-entry/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![reward](/badge/nonogram-solver-01-run-20261202/prosky1/nonogram-solver-01-run-20261202-entry/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

A deterministic nonogram solver (Node 22, `main.ts`): exact per-line solving
by dynamic programming, propagation to a fixed point, single-cell probing,
and depth-first search with placement-fraction value ordering. All budgets
count line solves, never the clock, so two runs write the same bytes.
