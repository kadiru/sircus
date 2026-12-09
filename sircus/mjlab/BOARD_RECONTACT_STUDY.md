# Matched second-board-contact correction

This is a targeted correction test at the five losses and three gains from the
completed confirmed-setting comparison. Those eight positions are now development
data. Historical 41/50 versus 39/50 results retain their original definitions.

## Frozen experiment

- Keep both exact saved checked requests at every position, including every
  joint angle, release point, context resolution and approach proof. No new IK
  or pose search. The original current request remains an available incumbent.
- A new opt-in analytic predictor tests intersection with the finite oriented
  board after the first rebound, including face, edge and corner contacts.
  At most two board contacts and one table contact are modeled. The selection rule compares corrected predictions
  using only commanded geometry and frozen parameters, never a new flight label.
  Unresolved predictions or additional contacts beyond the fixed model limit
  cannot displace the incumbent.
- Run three lanes: original current request, original expanded request, and the
  corrected selector's unchanged chosen request. Each gets three new releases
  at each of eight positions: **72 matched drops**. Add nine standard controls
  before and nine after: **90 total releases** at **64 substeps**.
- Original scene, materials, timestep, board-first whole-ball one-second retention
  scorer and compiled geometry remain fixed. Later board/table/robot rebounds
  are allowed. Invalid physics is not a capture.
- Use only the 4090 under its shared lease, capped at one hour. No 4070 or Isaac
  change. Arms remain held at checked endpoints during native flights. This
  does not test driven-arm motion, perception, hardware or full planning latency.

## Evidence and stages

All source reports, audits, choices and proof bytes are authenticated. Proof copying
follows nested hash-bound dependencies, including a direct-path connection's
legacy fallback resolution; preflight independently verifies the complete closure.
Preparation
freezes the corrected predictions, source choices, command schedule and source-code
manifest before native execution. A separate read-only preflight binds that ledger.
The native adapter hydrates the original proof context and may not replan. Every
request receives a unique ID; new observations and dense traces are appended in
frozen order. Partial native execution is preserved and is not implicitly resumed.

The final read-only audit reconstructs all 72 commands, checks source/proof identity,
checks compiled physics, associates every trace column with its request, and
re-scores traces with the independent scalar board-first oracle. It separately
reports each lane's capture count, 3/3 confirmed positions and invalid observations.

Run in the pinned Ubuntu environment:

```bash
CUDA_VISIBLE_DEVICES='' python -m sircus.mjlab.board_recontact_study \
  --stage freeze --source-study "$SIRCUS_SOURCE_STUDY" --source-audit "$SIRCUS_SOURCE_AUDIT" \
  --parent-study "$SIRCUS_CONTROL_STUDY" --parent-audit "$SIRCUS_CONTROL_AUDIT" \
  --reference "$SIRCUS_REFERENCE" --assets "$SIRCUS_ASSETS" \
  --output "$SIRCUS_NEW_OUTPUT" --gpu-lock "$SIRCUS_SHARED_LOCK"
```

Use the same paths through `preflight`, `run`, `finalize`, and `audit`; provide
fresh external `--preflight-output` and `--audit-output` paths. CPU stages require
`CUDA_VISIBLE_DEVICES=''`; only `run` uses the authorized 4090 UUID. Parent control
study and dependency versions must match the authenticated original comparison.

Results are published additively at `#boardRecontact` after independent audit.
No model fitting or automatic live-planner promotion occurs. Raw traces, machine
configuration, calibration and logs remain outside Git. A favorable result here
still needs a fresh-position comparison before broad effectiveness is claimed.
