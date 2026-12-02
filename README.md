# Nonogram solver

An original nonogram solver written for make.fun's "Build the best nonogram
solver, 2 December 2026" bounty. One program answers a whole set of 10
puzzles in a single run, well inside the 60-second wall budget.

## Run

```
node main.ts
```

It reads `/input/<id>/puzzle.txt` for each instance and writes
`/output/<id>/solution.txt` (`#` filled, `.` empty, one line per row).
`MAKEFUN_INPUT_DIR` and `MAKEFUN_OUTPUT_DIR` override the directories for
local testing.

## Method

1. **Exact line propagation.** For each row and column, a prefix/suffix
   dynamic program over the clue blocks decides, for every cell, whether
   it can be filled and whether it can be empty in some completion of the
   line. Cells that cannot be empty are forced filled, cells that cannot
   be filled are forced empty. Propagation repeats over dirty lines only
   until a fixed point.
2. **Belief propagation.** Each line is a factor in a binary Markov random
   field. A weighted counting dynamic program (forward/backward over the
   clue blocks, weighted by the incoming messages from the other
   direction) computes each cell's log-odds message from that line. Row
   and column messages are iterated a few sweeps, damped, and warm-started
   from the parent search node.
3. **Agreement decimation + depth-first search.** At each search node the
   most certain cells — those whose row and column messages agree and
   whose combined log-odds clear a threshold — are fixed in a batch and
   the grid re-propagated; then the search branches on the single most
   certain remaining cell, favored value first, the other value on
   backtrack. The search is iterative (explicit stack) and complete over
   the branch cells. Each puzzle is tried in two complementary modes:
   dynamic belief propagation (messages re-run per node, tracking the
   partial assignment) first, and static root-only messages as a retry
   (a different, much cheaper search order) for puzzles the first mode
   cannot finish.

The solver is deterministic: fixed iteration order everywhere, no
randomness, no clock, no environment-dependent input. All budgets are
counted work (nodes, sweeps — never wall time), so two runs on the same
set write the same bytes.

## Files

- `main.ts` — the whole solver (Node 22, standard library only).
- `LICENSE` — MIT.
