# Confirmed-shot planner comparison

The completed placement/aim searches produced confirmed shots: each was captured once and then captured in three fresh repeats at 64 substeps. This study tests whether those settings help the existing planner on new bucket locations.

## Frozen comparison

- Current: archived live hybrid planner (StalledReferencePlanner, warm_early).
- Current + confirmed shots: same planner with a bounded menu of transfers from the authenticated confirmed settings. Retain heading, board twist and joint seeds; rerun all arm feasibility/path checks at the new target.
- Same frozen neural checkpoint, flight ranking rule, 30-second decision limit, 5-second reference-path fallback and early-return threshold.
- 50 identical fresh target positions for both methods. Seeded sampling excludes prior stored coordinates by at least 5 mm. This measures interpolation in the existing simulated workspace, not arbitrary physical reachability.
- Exactly one attempt per method per position. Setup rejection counts against the denominator of 50. No retries or tuning based on these test outcomes.
- Native MuJoCo-Warp evaluation at 64 substeps. Shared 4090 lease only; no changes to 4070 or Isaac. GPU phase capped at one hour. Nine matched controls before and after evaluation.
- Success: board first, whole ball inside bucket continuously for one second, valid physics. Later table/robot rebounds remain permitted and route labels are reported separately.
- Capture rate, setup rejections, flight misses, invalid physics, paired gains/losses, planning and complete request latency are published after independent audit.

## Evidence and publication

The source archive/audit, exact confirmed commands and three repeat IDs, source code, checkpoint, source-library bytes, layouts, menus, accepted commands, CPU path/IK receipts, native traces and scores are hash bound. New simulation outcomes cannot alter frozen choices. Independent scalar scoring rechecks native traces. Incomplete or unaudited outcomes are not published as completed results.

The additive UI section is `#confirmedSeedComparison`. Existing sections and videos are preserved. The live planner default is unchanged by this experiment. Raw traces, generated machine-specific inputs, logs, runtime directories and datasets stay outside Git; only reviewed code and compact audited summaries are committed.

## Reproduce

Use the pinned Ubuntu mjlab virtual environment and the authenticated source-study paths. Run `python -m sircus.mjlab.confirmed_seed_study` with the same saved arguments through `freeze`, `prepare`, `preflight`, `run`, `finalize`, `audit`. CPU stages require `CUDA_VISIBLE_DEVICES=''`; the run stage requires the authorized 4090 UUID and the shared lock. Each study output is new and immutable after completion. Do not overwrite partial runs or silently resume native execution. No model fitting occurs in this comparison.

A read-only audit revision may be run from a separate source archive with `--original-source-root` during preflight/final audit only. It verifies every original producer byte and permits differences only in this study driver and its auditor. It cannot change planner/native modules or frozen choices. The receipt records both original and auditor source bindings. This permits fixing audit numeric comparisons without repeating or relabeling observations.
