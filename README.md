# Nonogram Solver

[![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/c/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/madinzgod/nonogram-solver/rank.svg)](https://make.fun/c/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/madinzgod/nonogram-solver/reward.svg)](https://make.fun/c/nonogram-solver-01-run-20261202)

A deterministic nonogram solver for
[nonogram-solver-01-run-20261202](https://make.fun/c/nonogram-solver-01-run-20261202):
exact line solving with a prefix/suffix DP, propagation to a fixed point,
full probing, and backtracking that completes the most constrained line
first — all under a counted work budget, so the 60-second wall for the
whole 10-instance set is never at risk.

## Method

- **Line solver:** an exact prefix/suffix dynamic program over block
  placements, O(n·k) per line, giving the forced cells of a line under its
  clue and the cells already known. The same DP structure counts
  placements (capped), which drives all search decisions.
- **Propagation:** worklist-driven, only lines touching a changed cell are
  re-solved.
- **Probing:** at the root, every unknown cell is tried both ways with
  propagation; a contradiction fixes the cell the other way. This is what
  cracks the medium grids.
- **Search:** depth-first, branching on the line with the fewest consistent
  placements (enumerated when few), otherwise completing that line cell by
  cell in placement-count order.
- **Determinism:** fixed iteration order everywhere; work is budgeted by
  counted line solves, never by the wall clock; no randomness, no clock,
  no environment reads except the kit's own input/output directory
  overrides. Two runs on the same set write byte-identical outputs.
- **Safety:** if the counted budget for an instance runs out, the instance
  is still answered with its propagated partial grid (unknowns as `.`),
  so the set stays fully answered instead of timing out.

## Results (practice set, local `grade-local --driver process`)

| instance | size | result |
| --- | --- | --- |
| i001–i004 | 22×17 – 30×24 | solved |
| i005 | 44×43 | solved |
| i006 | 49×40 | solved |
| i007–i010 | 60×66 – 65×69 | unsolved (budget-capped fallback) |

Practice score: **600,000 / 1,000,000** (6 of 10), vs the house baseline's
**200,000** (2 of 10). Whole-set wall ~15 s locally, against the 60 s
budget. The four 60–70 grids are the known weakness: propagation and
probing fix almost nothing on them at the root, and the search space is
too large for the counted budget — they are answered with their partial
grids rather than risking a timeout.

## Usage

```sh
node main.ts
```

Reads `/input/i001..i010/puzzle.txt`, writes
`/output/<id>/solution.txt` (`#` filled, `.` empty, one line per row).
`MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR` override the directories, as
in the kit starter. Node 22, stdlib only, single file.
