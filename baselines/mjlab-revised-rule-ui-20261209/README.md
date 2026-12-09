# Revised planner: interactive API acceptance — December 9, 2026

**Both planners captured at the same 9/10 fresh bucket positions (90%).**
All twenty API attempts completed and the **12,952-check independent audit
passed**. The revised method retained the current planner's shot at all ten
positions. This confirms the integrated Plan → preview → Drop flow; it shows
**no additional capture gain** on this small sample.

[All positions and audited timings](summary.json) ·
[Acceptance protocol](../../sircus/mjlab/REVISED_INTERACTIVE_ACCEPTANCE.md) ·
[Operator/startup guide](../../sircus/mjlab/INTERACTIVE_REVISED.md) ·
[Draft PR #182](https://github.com/kadiru/sircus/pull/182)

## Test and results

Ten new placements were frozen before testing: four interior, four perimeter
and two near fixed robot bases, each at least 5 mm from supplied historical
placements. Current (`hybrid`) and revised each independently planned and ran
one drop per position through the actual HTTP API, in alternating order.
The model weights, revised selection rule, 5 mm thresholds and native64 physics
were unchanged; test outcomes did not alter later choices.

| Metric | Current | Revised |
|---|---:|---:|
| Captures / 10 positions | **9 (90%)** | **9 (90%)** |
| Released balls | 10 | 10 |
| Setup declines / invalid physics | 0 / 0 | 0 / 0 |
| Valid released misses | 1 | 1 |
| Mean HTTP planning time | 13.06 s | 15.30 s |
| Median HTTP planning time | 6.61 s | 10.69 s |
| 90th-percentile HTTP planning time | 30.16 s | 30.36 s |
| Mean backend planning time | 12.82 s | 14.98 s |
| Mean drop-request completion time | 41.38 s | 41.39 s |

Each method recorded six direct captures, two table-assisted captures and one
capture with robot contact after the board rebound. These categories record
contact presence; they do not by themselves prove that a particular contact
caused the capture. Success requires a confirmed board-first rebound followed
by one continuous second with the whole ball inside the bucket. Later table,
robot and additional board contacts are allowed.

Both missed at **(1164.801, 134.246) mm**, near the bouncer's fixed base, with
zero retained time. The revised method kept the current candidate because the
alternative did not have positive predicted margin. This acceptance does not
diagnose the detailed flight cause. No correction or further search was run.

## What the timing means

The HTTP measurement covers submission through receipt of the ready preview,
including polling overhead; backend time is reported separately. Each method
was planned independently. Revised planning uses two concurrent CPU searches,
with a 30-second decision budget each, followed by the frozen choice rule.
Current-only planning uses one search. Thus **CPU costs are unequal**, and this
is not the shared-current-lane timing protocol of the previous 50-position
study. Request completion may exceed the decision deadline because of overhead.

Drop-request time includes the isolated simulator process, its GPU lease,
native execution and scoring. It is not the duration of the ball's flight.
The twenty test drops used only the 4090. The 4070 and Isaac setup were untouched.

## Evidence and limits

- **20 new native64 drops**, 18 captures, no setup declines, API failures or
  invalid physics. Every drop matched its previewed joints, shot request and
  recursively authenticated setup/path proofs.
- **12,952 independent checks** passed, including dense-trace identity, native
  timestep/options and a separate board-first score calculation. Duplicate-drop
  and stale-plan requests were rejected.
- **18 controls were inherited from the prior audited comparison; zero new
  controls were run.** They are not part of the twenty-drop count.
- Frozen computational producer: `d869bf36bbcc5d1e3ad61989e29bb0fc1534b3e6`.
  UI-label follow-up: `05873ce0ebe9a4533a6986348cdf680cc8ce27d5`; its CI passed.
  The test-only optional-Torch fix and static UI-label fix did not change the
  frozen computation or recorded simulation results.

The earlier [50-position comparison](../mjlab-revised-rule-comparison-20261208/README.md)
remains **43/50 revised versus 40/50 current**. This smaller API check neither
replaces that score nor establishes a further improvement. It also did not
exercise an expanded-shot release: revised selected the current source ten
times.

This is simulation with privileged geometry and arms held at checked endpoints.
It does not validate driven-arm motion, camera perception, hardware execution or
repeatability over many releases at each position. No training occurred.
**The revised planner is now the simulation UI default**, with Current planner,
Fast and Original available as explicit alternatives. The promoted service uses
separate production evidence and report files; staging acceptance evidence and
the original service source, report and evidence remain preserved. API and visual checks passed, and historical report fields remain intact. One
production Plan-only check displayed both arm poses, explained the retained
current shot and enabled **Run one drop**. No additional native drops were run
for promotion. The previous launch remains available for rollback.
