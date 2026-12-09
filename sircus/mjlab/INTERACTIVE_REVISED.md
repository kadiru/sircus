# Revised planner in the interactive workcell

Drag the bucket to a valid tabletop position, choose **Revised planner**, and
press **Plan shot**. The ready preview shows both arm configurations and states
whether it kept the current checked shot or chose an expanded-library shot.
Press **Run one drop** to simulate that exact preview. A ready setup is not a
capture guarantee. Moving the bucket or changing planner invalidates the old
preview; plan again before dropping.

**Current planner** (`hybrid`) is the explicit fallback. **Fast** and **Original**
remain selectable. All four modes use the same independently checked native64
board-first score: first rebound on the board, then one continuous second with
the whole ball inside the bucket. Later board, table and robot contacts are
allowed. Invalid physics is never a capture. Arms remain at checked endpoints;
this interface does not drive real robots or use camera perception.

## What changed

The revised mode runs two persistent CPU searches concurrently, with a
30-second decision budget each. One is the unchanged current planner; the
other includes the same 22 confirmed settings tested in the December 8
comparison. The frozen `UncertainFlightRanker` chooses between their exact
checked commands. It never modifies a chosen command or learns from a live
drop. Its finite-board forecast, 5 mm thresholds, IK and path checks are
unchanged. A missing/failed expanded search or prediction retains an available,
authenticated current shot. If neither search has a checked shot, no drop is
enabled. Corrupt current proofs cannot become a fallback.

The revised method uses more CPU work than current-only planning and may wait
for the slower search. The UI reports actual total planning time. Reusing
workers saves initialization cost; every request still receives new context and
path proofs, even when the same bucket coordinates are requested twice.

## Startup and provenance

Use the existing `interactive_stalled_server` arguments with the new module:

```bash
CUDA_VISIBLE_DEVICES='' python -m sircus.mjlab.interactive_revised_server \
  [existing verified scene, source, audit, GPU-lock and evidence arguments] \
  --revised-study /path/to/output/revised-rule-comparison-v1 \
  --revised-audit /path/to/output/revised-rule-comparison-v1-audit.json \
  --default-planner revised --port 18781
```

The previous launch's fast/budget arguments remain accepted. The newer,
completed comparison is the explicit source-provenance bridge: its report,
audit, contract and evidence-manifest hashes are pinned; every original
computational file and frozen input must still match. Current libraries,
checkpoint, scene, assets, calibration and home setup must match the verified
classic context and archived current-planner binding. Historical verifier
functions and source checks remain unchanged. No generic source-hash bypass is
provided.

Stage on another loopback port and run the acceptance protocol before replacing
an idle service. Retain the old launch command for rollback. Startup and CPU
planning use `CUDA_VISIBLE_DEVICES=''`; only the isolated one-drop child exposes
the pinned 4090 and takes the existing shared GPU lease. The 4070 and Isaac
workloads are not changed.

For each request the evidence directory contains `plan.json`, `selection.json`,
`request.json`, `preview.json`, the complete selected proof closure under
`native-heading`, and—after release—`measurement.json` plus `result.json`.
The `drop-started` marker prevents a second release. The request hash binds the
preview; native execution hydrates its saved proofs rather than replanning.
Historical row annotations remain, with independent `board_first_score` and
`board_first_scalar_audit_passed` fields added from the same dense trace. The
public result uses the v4 score, never the historical route whitelist.

The previous 50-position comparison measured **40/50 current versus 43/50
revised**, with mean full planning times **11.20 versus 12.64 seconds**. That
result motivates this integration; it is not the result of the separate live
API acceptance test. [Comparison](REVISED_RULE_COMPARISON.md).
