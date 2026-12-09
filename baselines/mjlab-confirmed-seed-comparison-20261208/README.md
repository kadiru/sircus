# Confirmed settings on 50 new bucket positions

The existing planner captured **41/50 (82%)**. Adding 22 confirmed shot settings
captured **39/50 (78%)**. Keep the existing interactive default: the expanded
library did not improve first-drop capture on this batch. No model was trained.

| Result | Current planner | Current + confirmed settings |
|---|---:|---:|
| Captures, including one-second retention | 41/50 | 39/50 |
| Setup rejected before release | 1 | 0 |
| Released but missed | 8 | 11 |
| Invalid physics | 0 | 0 |
| Direct captures | 32 | 29 |
| Table-assisted captures | 9 | 10 |
| Mean decision time | 11.00 s | 11.56 s |
| Median decision time | 6.24 s | 6.89 s |
| 90th-percentile decision time | 30.00 s | 30.00 s |
| Mean full request time | 11.26 s | 11.82 s |

Both captured 36 positions. The expanded method gained three positions and lost
five; neither captured six. All 50 positions remain in each denominator.
There were no robot-assisted captures in this batch; such captures remain allowed.

## What changed

The expanded planner can propose shots from **22 authenticated settings**:
six recovered in the latest placement/aim search and 16 preserved earlier.
Each source setting had captured in three fresh repeats. New proposals retain
source heading, board twist and joint-angle hints while testing fixed, half-shift
and full-shift XY transfers toward a new bucket position. Every shot admitted for release receives
fresh arm-pose and approach checks; a historical capture is not a guarantee at
a new position.

Both methods use the same frozen neural checkpoint, flight ranking, early-return
rule, 30-second decision deadline and five-second reference-path fallback.
The 22 settings entered the expanded menus; 24 of its 50 chosen shots used an
added setting, and 17 of those captured. Those are descriptive counts, not an
independent estimate of a setting's reliability. Neither method was changed
using these new outcomes.

## Test and evidence

- Fifty seeded positions exclude 3,483 previously recorded coordinates by at
  least 5 mm. They test new positions within the existing workspace. The exact
  positions and both outcomes are in [summary.json](summary.json).
- Each frozen planner received one attempt per position at **64 substeps**.
  Capture requires board-first rebound, whole-ball entry and one continuous
  second inside. Later table, rim, robot or other contacts are allowed.
- **117 native releases**: 99 admitted test shots plus 18 controls. The two
  nine-drop control blocks each produced six expected captures and three
  expected misses. All controls passed; no invalid physics was recorded.
- Preflight passed **154,672 checks**; final independent audit passed
  **174,978**. The immutable choices, checkpoint, input files, source bytes,
  native-start receipt and traces are hash-bound. A separate review verified
  accounting, receipt hashes and 4090-only launch configuration.
- The initial preflight stopped on a floating-point clock value of
  `30.000000000000455` seconds. A read-only auditor revision added a
  `1e-9` second tolerance for two duration fields in event receipts. It did not change any
  planner, command, score or native outcome. All 100 prepared choices were
  preserved; native execution used the original producer source.
- The 4090 lease lasted **361.38 seconds**, with **0.032 seconds** waiting.
  CPU preparation used two concurrent lanes, so these planning measurements
  are not isolated interactive UI latency. The 4070 and Isaac setup were untouched.

These are synthetic MuJoCo-Warp flights with arms held at checked endpoints.
CPU approach proofs are separate from driven-arm dynamics. No perception,
hardware validation, retraining or live-planner promotion is claimed.

## Publication and reproduction

The results are visible at `#confirmedSeedComparison`. The panel was visually
verified and all earlier report fields and 17 video entries were preserved.
No service was restarted. Raw traces, host-specific inputs and runtime logs
remain outside Git.

Producer: `57c62d8fc3bfed46c1404120683428e9772e6f5d`.
Read-only auditor: `ea07ce15fa15ef657a5a6a3bc4427a25fac428c4`.
[Protocol and reproduction](../../sircus/mjlab/CONFIRMED_SEED_COMPARISON.md) ·
[draft PR #177](https://github.com/kadiru/sircus/pull/177).
Reproduction requires the preserved authenticated study inputs, pinned
dependencies and scene assets. Summary hashes identify the exact evidence;
the compact summary alone is not a replacement for those files.

Next: inspect the five positions lost by the expanded method and the three it
gained, then improve how new settings are selected. Retain all confirmed source
settings. This result does not justify promoting the expanded planner or
starting another long training run automatically.
