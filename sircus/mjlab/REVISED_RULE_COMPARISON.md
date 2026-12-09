# Frozen revised selector versus the current planner

This study tests whether the revised selection rule improves first-drop captures at **50 fresh bucket positions**. It does not train a model, tune a threshold, or update the interactive planner. The preceding eight-position correction is development evidence; its 7/8 result does not predict this comparison's outcome.

## What stays fixed

Use the same native64 scene, calibrated version-4 scoring, current neural checkpoint, original shot library, 22 confirmed source settings and expanded candidate menu as the audited `confirmed-seed-comparison-v1`. Authenticate the tested rule through `uncertain-flight-v1` and its independent audit. Every pre-existing computational source file recorded by that rule study must remain byte-identical; new comparison modules are additive.

The current candidate lane uses the unchanged `StalledReferencePlanner/warm_early` configuration bound to the live service's archived inputs. Its library cannot enable experimental confirmed, approach or expanded menu flags. The second lane uses that planner with the same opt-in confirmed-setting transfers as the preceding comparison. Both retain the 30-second decision deadline, five-second reference-path fallback, existing early-return threshold and frozen checkpoint. Historical success only supplies candidate settings; each new placement requires fresh endpoint and approach proofs.

## The two methods

For each position, run two persistent CPU planning lanes concurrently: **current** and **expanded**. The current lane's result is shared by both methods in this experiment.

- **Current:** execute the current lane's checked shot, or count a setup decline if no checked shot is returned.
- **Revised:** retain that exact current command while considering the expanded lane's checked shot. When both exist, invoke the unchanged `UncertainFlightRanker`: if both forecasts are supported, the alternative must have positive clearance and exceed the current forecast by more than 5 mm; if the current forecast is unsupported, a supported alternative must exceed 5 mm absolute margin; otherwise keep current.

The missing-choice adapter is separate from the forecast rule: use current if only current has a checked shot, use expanded if only expanded has one, and decline setup if neither has one. It never fabricates a score for an unsupported forecast. Choosing an alternative does not delete the current command or its proof.

Freeze every choice for all 50 positions before the first simulated drop. No evaluation outcome may affect later choices, candidates or weights. Each method receives **at most one drop per position**. Setup declines remain in the denominator of 50; no second attempt follows a miss.

## Fresh placements and evidence

Placement seed **2026120811** and processing seed **2026120812** are fixed before preparation. Re-inventory supplied historical roots and training/validation/source archives. Exclude every inventoried bucket coordinate, including the original 50-position comparison and rule-development positions, by at least **5 mm**. Record file hashes, excluded coordinates and placement geometry. Sample the existing geometry-constrained table domain; do not select positions using outcomes. The novelty claim is relative to this frozen inventory.

Seed the processing order and balance which raw planning lane is submitted first: 25 positions each. Save the actual per-lane receipts and every accepted/late CPU proof. `plans.json` retains the raw current/expanded planner outputs; `selection.json` stores the two original checked commands, frozen rule decision and measured timing; `comparison-plans.json` contains current/revised reporting records. `choices.json` binds one slot per method and position, including declines.

Native commands retain all physical values, solved joint angles and evidence provenance. Only administrative release IDs/method labels change. Each selected request executes in its original `native-current` or `native-expanded` proof namespace. Independently traverse all nested context/connection dependencies, including direct-path fallback resolutions, before native execution. No native replanning, command substitution or hidden simulation probe is allowed. Source adapters share a monotonic cache sequence so traces cannot overwrite each other when both methods use the same source.

## Timing and resource accounting

This is **not an equal-CPU-work comparison**: revised selection consumes two concurrent planning lanes, whereas current uses one. The experiment shares the current lane; it does not run a second independent current planner.

- Current decision/request times are its own measured planner durations.
- Revised full request time is the actual paired start through selection finish: `revised_request_s = pair_wall_s`. It includes selection; do not add selection time again.
- `pair_planning_wall_s` ends when prediction/selection starts. `selection_s` measures that remaining operation.
- Revised decision time is a diagnostic composite: `max(current_decision_s, expanded_decision_s) + selection_s`.
- A separate composite request diagnostic is `max(current_request_s, expanded_request_s) + selection_s`; actual pair time also includes submission staggering and supervisor overhead.
- `lane_request_sum_s` sums the two request wall durations. It is not measured CPU execution time.

Record lane start/finish offsets, selection offsets, actual paired wall time, mean/median/nearest-rank p90 and maximum durations. Persistent-worker initialization, browser/HTTP overhead, native drops and GPU queue waits are outside these planning durations. Current timing is measured while the other CPU lane is also active, not under isolated CPU conditions.

## Native test and independent audit

Use only the RTX 4090 under the existing shared exclusive lease. Leave the 4070 workload and Isaac installation untouched; the Isaac assets remain read-only. Cap native execution at **one leased GPU-hour** and **118 releases**: at most 100 method/position releases plus 18 standard controls. Nine controls run before and nine after: three expected direct captures, three table-assisted captures and three intended misses per block.

The arms remain at checked endpoints throughout each native flight. Capture requires a confirmed first board rebound, whole-ball entry and one continuous second inside. Later board, table, robot or bucket rebounds are permitted. This is simulation with privileged geometry; it does not validate moving-arm dynamics, perception or real hardware.

An external independent preflight receipt must authenticate source/rule provenance, frozen inputs, fresh-position exclusions, both CPU plans, the selection truth table, timing arithmetic, exact commands, full transitive proof closure and native schedule. The final audit verifies every release identity and dense trace, actual held poses, native64 physics, scalar capture scoring, controls, setup-decline accounting and timing summaries. Partial evidence is preserved separately; there is no implicit retry after native execution begins.

## Reproduction and outputs

Use the pinned Ubuntu virtual environment and frozen source checkout:

```bash
CUDA_VISIBLE_DEVICES='' /home/kadir/sircus-mjlab/venv/bin/python \
  -m sircus.mjlab.revised_rule_study --stage freeze \
  --rule-study /home/kadir/sircus-mjlab/output/uncertain-flight-v1 \
  --rule-audit /home/kadir/sircus-mjlab/output/uncertain-flight-v1-audit.json \
  [the unchanged confirmed-seed comparison input arguments]
```

The standard arguments are `--neural-study`, `--neural-audit`, `--current-planner-study`, `--current-planner-audit`, `--placement-study`, `--placement-audit`, `--parent-study`, `--parent-audit`, `--reference`, `--assets`, repeatable `--history-root`, `--output`, `--gpu-lock` and positive `--gpu-wait-s`. Original comparison paths derive from the authenticated rule's `source_parent`; optionally specify both `--source-study` and `--source-audit` explicitly. Preserve the recorded launcher `inputs.json` with all resolved paths.

Run stages **freeze → prepare → preflight → run → finalize → audit**. All stages except `run` require `CUDA_VISIBLE_DEVICES=''`. Preflight/audit receipts must use fresh external paths. Only `run` exposes the verified 4090 UUID and acquires its lease. No stage changes the UI or live default automatically.

Report captures out of 50, setup declines, flight misses, invalid physics, paired gains/losses and both actual/composite timing measures. Preserve prior studies and source recipes. Decide whether to promote only after the completed fresh-position audit; no outcome is assumed by this protocol.
