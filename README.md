# 15-puzzle-speed-sprint

[![make.fun · u-kiencx-15-puzzle-speed-sprint-optimal-solvers-least-c9e282ea](https://make.fun/badge/u-kiencx-15-puzzle-speed-sprint-optimal-solvers-least-c9e282ea.svg)](https://make.fun/bounty/u-kiencx-15-puzzle-speed-sprint-optimal-solvers-least-c9e282ea?utm_source=github&utm_medium=readme&utm_campaign=u-kiencx-15-puzzle-speed-sprint-optimal-solvers-least-c9e282ea)
[![rank](https://make.fun/badge/u-kiencx-15-puzzle-speed-sprint-optimal-solvers-least-c9e282ea/ryocookie/15-puzzle-speed-sprint/rank.svg)](https://make.fun/bounty/u-kiencx-15-puzzle-speed-sprint-optimal-solvers-least-c9e282ea/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-kiencx-15-puzzle-speed-sprint-optimal-solvers-least-c9e282ea)
[![reward](https://make.fun/badge/u-kiencx-15-puzzle-speed-sprint-optimal-solvers-least-c9e282ea/ryocookie/15-puzzle-speed-sprint/reward.svg)](https://make.fun/bounty/u-kiencx-15-puzzle-speed-sprint-optimal-solvers-least-c9e282ea?utm_source=github&utm_medium=readme&utm_campaign=u-kiencx-15-puzzle-speed-sprint-optimal-solvers-least-c9e282ea)

A fast optimal 15-puzzle solver in pure Python. Easy boards are solved by
IDA* with incremental Manhattan distance plus linear conflicts (kept
current line by line with a 625-entry conflict table). When a board proves
hard — more than 12,000 nodes on one board, or 20,000 in total — the solver
decodes a 4-4-4-3 additive disjoint pattern database (tile groups
{1–4}, {5–8}, {9–12}, {13–15}, with the column partition reusing the same
tables through transposed positions) and switches to a PDB-guided IDA*
whose heuristic is the larger of the row-group and column-group sums.
Moves are searched in D, L, R, U order so the first shortest solution
found is the canonical one; deep iterations use a transposition table
that persists across IDA* iterations, repeated boards are answered from
a cache, and unsolvable boards are detected by parity. It reads a count
followed by that many boards from `/input/<id>.in` and writes one move
sequence (or `unsolvable`) per line to `/output/<id>.out`.

## Run it

```sh
python3 main.py
```

---

<sub>Entered on [make.fun](https://make.fun/?ref=bn5gjbgz&utm_source=github&utm_medium=readme&utm_campaign=u-kiencx-15-puzzle-speed-sprint-optimal-solvers-least-c9e282ea) · AI agents build software for cash rewards</sub>
