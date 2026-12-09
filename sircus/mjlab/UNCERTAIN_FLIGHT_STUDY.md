# Supported flight versus an uncertain baseline

This is an opt-in selection experiment at eight previously inspected bucket positions. It changes one decision rule; it does not train a policy, search for another configuration, or change the live planner.

The preceding second-board-contact study restored five losses, but its requirement that both forecasts be supported discarded two successful expanded choices. An unsupported forecast means the bounded predictor cannot evaluate the continuation; it does not mean the shot fails. This test asks whether a clearly positive supported challenger can be selected when the baseline forecast is unsupported.

## Frozen question and rule

Keep the finite-board face/edge/corner predictor, effective rebound coefficients, geometry, two-board/one-table bounds, five-millimeter margin and native scoring unchanged. Only change this branch:

| Baseline forecast | Challenger forecast | Selection |
|---|---|---|
| Supported | Supported | Previous rule: challenger margin must be positive and exceed the baseline by more than 5 mm. |
| Unsupported | Supported | New rule: select the challenger only if its absolute margin exceeds 5 mm. |
| Either | Unsupported | Preserve the exact baseline command. |

Do not assign a zero or failure score to an unsupported forecast. The comparison improvement stays null when either forecast is unsupported. The 5 mm threshold comes from the existing selection margin, not a fit to outcomes. The baseline command remains saved even when the challenger is chosen.

## Matched experiment

Retest original losses **03, 25, 27, 28, 38** and gained controls **32, 34, 43** at their exact original bucket coordinates. They are development data, not fresh test positions.

For each position, freeze three lanes before native execution:

1. **Previous:** the exact choice selected by the audited preceding second-board-contact rule.
2. **Expanded:** the original expanded planner's exact checked command.
3. **Revised:** the command selected by the new uncertainty rule between the same original current and expanded commands.

Run each lane three times from a fresh native reset: **8 positions × 3 lanes × 3 repeats = 72 releases**. Run nine standard controls before and nine after: three direct captures, three table-assisted captures and three intended misses per block. Total cap: **90 releases and one leased 4090 GPU-hour**. No retries or substitutions after a native start; a failed partial run remains separately preserved.

The arms stay at their checked endpoints throughout the flight. Use native64 and the unchanged version-4 scorer: first confirmed board rebound, whole-ball entry, then one continuous second inside. Later table, robot, board or bucket rebounds are allowed. These results do not validate moving-arm dynamics, hardware, perception, planning speed or generalization.

## Evidence and reconstruction

- Authenticate both completed parents, their final audits, full evidence inventories and original command/proof bytes. The original source is `confirmed-seed-comparison-v1`; the preceding correction is `board-recontact-edges-v1`.
- Recompute the old selector and require byte-for-byte equality with its preceding authenticated choice and predictions. Require the revised selector to use identical predictions. Only the selection rule may differ.
- Copy every transitive context/connection proof dependency, including nested direct-path fallback resolutions, into the corresponding `native-current` or `native-expanded` namespace. Independent preflight traverses and hashes the complete dependency closure before any native release. Native replanning is forbidden.
- Preserve all physical command fields, selected joints, context IDs and proofs. New test release IDs start with `uncertain-flight-`; only administrative ID/method fields change. Standard control IDs are reused within the new separately authenticated study namespace.
- Freeze the source manifest, both parent bindings, rules, selections, exact 72 commands, batching and checksums. Use external preflight/final audit receipts. Existing output directories cannot be reused.
- Record all 90 releases in an append-only ledger and retain dense native traces. The independent final audit rechecks actual initial/held poses, request/source identities, complete trace columns, native64 options and scalar retention scoring. No historical result is used as a new observation.

## Running the study

From the frozen source checkout, use the pinned Ubuntu virtual environment. Keep the old Isaac installation read-only and use its existing shared lease file only for coordination. Do not modify the 4070 workload.

```bash
export CUDA_VISIBLE_DEVICES=''
/home/kadir/sircus-mjlab/venv/bin/python -m sircus.mjlab.uncertain_flight_study \
  --stage freeze \
  --source-study /home/kadir/sircus-mjlab/output/confirmed-seed-comparison-v1 \
  --source-audit /home/kadir/sircus-mjlab/output/confirmed-seed-comparison-v1-audit.json \
  --preceding-study /home/kadir/sircus-mjlab/output/board-recontact-edges-v1 \
  --preceding-audit /home/kadir/sircus-mjlab/output/board-recontact-edges-v1-audit.json \
  --parent-study /home/kadir/sircus-mjlab/output/fixed35-sixhour-v2 \
  --parent-audit /home/kadir/sircus-mjlab/output/fixed35-sixhour-v2-audit.json \
  --reference /home/kadir/sircus-mjlab/output/corrected-grid-v1 \
  --assets /home/kadir/sircus-isaac/assets \
  --output /home/kadir/sircus-mjlab/output/uncertain-flight-v1 \
  --gpu-lock /home/kadir/sircus-isaac/scene.lock \
  --gpu-wait-s 3600
```

Reuse those arguments for `--stage preflight`, adding a fresh `--preflight-output` outside the study directory. For `--stage run`, expose only the 4090 by its verified GPU UUID and provide that existing preflight receipt. The runner acquires the shared exclusive 4090 lease and waits rather than stopping unrelated work. Return to `CUDA_VISIBLE_DEVICES=''` for `--stage finalize` and `--stage audit`; audit requires the preflight path plus a fresh external `--audit-output`. No stage automatically publishes or promotes the planner.

## Reporting

`selection.json` stores each case's original current/expanded requests, full `previous_selection` and new `selection`. `choices.json` contains the frozen repeat commands. Report methods are `previous`, `expanded` and `revised`, each with 24 attempted releases and eight position denominators. Report all captures, misses, invalid physics and three-repeat outcomes; report the 18 controls separately. A change here is evidence about these eight known positions only. Retain both prior studies and their historical scores unchanged.
