# Move and aim the board together at the remaining position

The preceding search recovered bucket **(989.886, −45.840) mm** with a board
translation of 80 mm in +Y; its capture passed three fresh repeats. Bucket
**(1098.201, −103.146) mm** remained unresolved. Its closest new shot reached
the bucket rim after a table contact but never entered completely. Turning
that same board setting directly toward the bucket instead caused an earlier
robot contact. This study therefore changes **board placement and aiming
together**, rather than repeating either change alone.

This is a bounded search of one known development position. It does not train
a model, change the interactive planner or update a fresh-position benchmark.

## Starting evidence

Authenticate the complete `remaining-two-v1` archive and its exact audited
`nearby-four-v1`, `checked-alternatives-v1` and `postik-ranker-v1` parents.
Keep their scene, calibration, geometry, original results and command hashes.
The source bank contains **75 distinct physical settings: 67 observed
successes and eight explicitly labeled misses**. Sixteen successful settings
have three-repeat confirmation; the remaining successes have single-capture
evidence. A failed source never becomes a positive training label.

The seven selected seeds are:

- Closest new miss `postik-test-34-remaining-0065-b0`: board height 477.338 mm,
  tilt 22.230°, gap 129.423 mm, heading offset −7.701°.
- Closest new arm-free miss `postik-test-34-remaining-0189-b0`: board height
  537.338 mm, tilt 24.230°, same gap and heading offset.
- Earlier arm-free miss `postik-test-34-transfer-0155-b0`: board height
  477.338 mm, tilt 24.230°, same gap and heading offset.
- Newly confirmed Case32 setting `postik-test-32-remaining-0171-b0` and three
  other nearest successful source settings, ordered by bucket distance and ID.

The requested five shot values are board-center X/Y/height, tilt and release
gap. Heading offset is separate. Release-center height also includes the ball
radius; it is not simply board height plus gap. All heights use the same
tabletop frame. Retain source board twist and use source joints only as IK
initialization, not as evidence that a changed pose is feasible.

## Coupled candidate families

1. **Lateral placement plus aim:** shift board X or Y by ±40/80 mm, or both
   by ±40 mm. For sources at other buckets, also try translating halfway or
   all the way by the source-to-target bucket displacement.
2. **Height plus aim:** move board height by −80, −40, +40 or +80 mm.

Every placement is combined with a heading-offset change of −8, −4, +4 or
+8 degrees, or a correction to zero absolute offset. Exclude unchanged
placement or heading. In each combination, either retain tilt/gap, change
tilt by ±2 degrees, or change gap by ±40 mm. Existing workspace bounds and
minimum board-to-bucket distance still apply.

Each new setup receives fresh endpoint, pose, clearance and complete approach
checks. CPU preparation uses one case worker with GPUs hidden, at most
**240 initial checks plus 16 multistart retries**, within **1,200 seconds**.
The shortlist balances the two families and cycles through all seven sources.
Small measured-miss combinations are reserved before approximate flight
ranking: for each miss, zero heading with ±40 mm X/Y, or height ±40/80 mm;
partial +4° aim corrections follow. This prevents an imperfect flight
forecast from excluding all measurement-directed combinations.

Select up to **64 admitted new settings**, ideally 32 per family. Preserve
source diversity and those measured combinations, prefer distinct geometries,
then admit additional joint branches if slots remain. Exclude previously
tested exact physical commands, including their joint configurations. Freeze
the full schedule and independently audit it before native drops.

## Native drops and preservation

All drops use **64 substeps**. Every valid search capture gets **three fresh
unchanged repeats**, separately from its discovery drop. Repeat the original
current-planner miss three times. Preserve all **16 confirmed successful
settings**, three times each, and run 18 matched controls.

Maximum releases: **64 search + 192 possible confirmations + 3 originals +
48 preservation + 18 controls = 325**. The native phase uses an exclusive
4090 lease capped at one hour; queue waiting is recorded separately. It does
not stop other workloads or change the 4070 or Isaac setup.

Success still requires the first measured rebound on the board, whole-ball
entry and one continuous second inside. Subsequent table, rim, robot or other
contacts are allowed. Invalid physics never counts. Save rejected setups,
misses, captures, command/proof hashes and native trajectories without
overwriting historical evidence. Independently verify all results and
controls before publishing them in the UI.

The arms remain held at checked endpoints during native flight. CPU approach
proofs do not validate driven-arm dynamics, perception or real hardware.
No automatic model retraining, live-planner promotion or service restart is
part of this experiment.

## Reproduction

Run `python -m sircus.mjlab.placement_aim_study --help` in the pinned environment
with the authenticated archives, including `--remaining-study` and
`--remaining-audit`, and a fresh output directory. Stages are preparation →
freeze → independent preflight → native drops → final audit → UI publication.
Commit code and sanitized derived summaries; retain raw traces, calibration,
runtime configuration and host paths outside Git. Do not silently rerun a
partially executed native study.

## Completed result

The study completed December 3, 2026; evidence was reviewed December 8.
**Six of 64 settings captured at (1098.201, −103.146) mm**, each passing
**3/3 fresh repeats**. All were table-assisted. Previous successes remained
**48/48**; all controls passed; **151 native64 releases** completed with no
invalid physics. [Exact settings, audited totals and scope](../../baselines/mjlab-placement-aim-20261203/README.md).
The UI panel is **`#placementAim`**. No model training or planner promotion
was performed.
