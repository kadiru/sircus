# Search new configurations at four known bucket positions

The preceding [saved-alternative diagnosis](CHECKED_ALTERNATIVES_STUDY.md)
found no capture among any saved setting at four targets: `(526.7, -245.9)`,
`(989.9, -45.8)`, `(1098.2, -103.1)` and `(1115.8, 31.3)` mm. This experiment
transfers nearby successful settings and tests new geometry there. It is
bounded development search, not a new model or unseen-position score.

## Starting evidence

Authenticate the complete `checked-alternatives-v1` and `postik-ranker-v1`
archives against their independent audits. Use version-4 captures from the
previous comparison as teachers, plus the three settings that captured all
three repeats in the alternative diagnosis. Deduplicate physical commands;
preserve each teacher's original bucket, geometry, joint angles, proof hashes
and native observation identity. A successful teacher at one bucket is only
a starting guess at a different bucket.

Keep all prior successful settings unchanged. Replay the three recently
confirmed settings at their original positions three times each. Replay the
current planner's original failed setting at each of the four targets three
times as a matched development control. Original policy scores remain
**43/50 current versus 44/50 learned**.

## Frozen search

For each target, use eight nearby sources, reserving up to three sources with
three successful repeats. Each source contributes three board-position
transformations: keep its X/Y, move halfway by the source-to-target bucket
shift, or move by the complete shift. The board faces the new bucket subject
to its source heading offset.

Try the unchanged source height, tilt and release gap, then bounded changes:
board height ±40 mm, tilt ±6°, drop gap ±80 mm and heading ±8°, with small
paired height/gap and tilt/gap changes. All proposals remain within the
existing endpoint bounds and at least 150 mm from the bucket in X/Y. Source
joint angles only warm-start IK; changed geometry receives new complete pose,
clearance and approach proofs. No old certificate is reused for a new pose.

The four CPU preparation workers hide CUDA. Each has a 600-second case limit,
up to 88 initial full checks and eight multistart retries, for at most **96
full checks per target**. Preserve source/family diversity when selecting up
to **20 new admitted settings per target**. Forecasts order choices; they
are not capture evidence. Exact previously tested physical settings are
excluded from new-search candidates. The frozen preparation and release
schedule must pass an independent preflight before native simulation.

## Releases, repeats and scoring

- Simulate each selected new setting once at **64 substeps**.
- Every valid version-4 capture receives **three fresh unchanged repeats**.
  The discovery attempt does not count as one of those repeats.
- Include 12 original-miss repeats, nine prior-success preservation drops and
  18 native controls. Maximum: **80 + 240 + 12 + 9 + 18 = 359 releases**.
- Require first rebound on the board, whole-ball entry and one continuous
  second retained in the bucket. Later table, rim, robot and other rebounds
  remain allowed. Invalid physics never counts.
- Save every command, preparation rejection, native trace and score. An
  independent final audit recomputes outcomes from dense traces and checks
  identities, geometry, proofs, controls and repeat eligibility.

The runner uses only the shared exclusive 4090 lease, checks for foreign jobs
and caps native work at one GPU-hour. GPU waiting is recorded separately.
It never stops another workload or changes the 4070 or Isaac setup. Native
arms remain held at their checked endpoints: this validates selection and
ball flight, not execution of arm paths, perception or physical hardware.

## Reproduction and publication

Use the pinned native environment and authenticated controls/assets. Run
`python -m sircus.mjlab.nearby_four_study --help` for explicit paths and stages:
**prepare → freeze → independent preflight → run → independent final audit**.
Use a fresh output directory and audit receipts outside it. A GPU queue wait
may resume only before native execution begins; partial native execution is
never silently repeated. Preserve all prior archives. Source and sanitized
results go to Git; raw data, checkpoints, host paths and runtime configuration
do not.

Publish the audited table and per-setting results to the read-only
`#nearbyFour` panel. Report setup checks, admitted settings, discovery captures
and fresh-repeat counts separately. No retraining, live-planner promotion,
service restart or changes to earlier scores occur in this experiment.
