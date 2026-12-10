# Remaining moving-arm miss: finite search and fresh confirmation

The target is bucket **(1164.801, 134.246) mm**, the remaining miss among ten
previously inspected positions. The original shot misses both with held endpoints
and with driven motion. In the saved moving-arm trial it rebounds from the board
at 0.197 s, hits the board arm's middle link at 0.532 s, and reverses horizontal
direction before reaching the table. No bucket contact or entry occurs.

## Frozen experiment

1. Authenticate the original ten-position comparison and the completed two-shot
   recovery. Preserve the exact seven original successful settings and the two
   corrected settings that each captured three fresh repeats.
2. At the remaining target, request **18 settings**: tilt increases 0/2/4°,
   drop gap increases 20/40/60 mm, and either original heading offset (+2.917°)
   or bucket-aligned heading (0°). Board center, twist and bucket stay fixed.
   Original board center is (610.242, −126.791, 446.158) mm, tilt 18.857°,
   gap 194.983 mm, and twist 8.162°. Heights use the existing table frame.
3. Retain the original admission mode and authenticated context. Recompute IK
   and check each complete path. Record every request, including any declines;
   admit at most one joint solution per setting. Do not weaken collision checks.
4. Freeze all requests before native execution. Run each admitted setting once,
   with the unchanged original miss and the nine unchanged successful settings.
   Both arms move from home along their checked paths, settle, and release.
   Keep the existing actuator protocol and **64 substeps**.
5. Independently reconstruct motion checks and capture scoring from saved
   joint/body/ball traces. The first qualifying bounce must be on the board;
   the whole ball must remain in the bucket for one continuous second. Later
   table, robot, rim and repeated board contacts are allowed.
6. If a new shot captures, choose one by highest route quality, then smallest
   closest-opening distance, then trial ID. Freeze that choice before running
   **three fresh exact repeats**, **three unchanged-original repeats**, and
   **nine preservation controls**: 15 attempts. A search with no capture has no
   winner; report that result before designing a separately recorded search.
7. Publish separate search and confirmation counts, original and corrected
   replays, and the nine preservation outcomes at `#drivenLastMiss`. Preserve
   the earlier reports and replays. Playback uses measured frames and does not
   run another drop or change the live planner.

This is development at one known target, not retraining or an unseen-position
benchmark. Exact repeats at one timestep do not establish noise robustness.
The ball uses an idealized gripper attachment during approach; grasp and pickup
mechanics, perception and physical hardware are not tested.

## Separately frozen clearance follow-up

The first pass completed with **0/18 new captures**, the original miss **0/1**,
and all nine unchanged successes **9/9**. All 28 attempts released; the independent
audit passed **42,408 checks** with no invalid physics. Every new shot still hit
board-arm link 3. These failures remain in the published evidence.

The follow-up holds tilt at **20.857°** and gap at **254.983 mm**, taken from the
closest first-pass miss. It requests **22 preparation attempts at 12 Cartesian
geometries**:

- At the original board center, rotate the board within its own plane by
  −90/−45/+45/+90° relative to the original twist. Use both original and historical
  teacher bouncer-joint seeds: eight attempts.
- Shift the board and release point ±60 mm perpendicular to the original
  board-to-bucket direction, aim toward the bucket, and vary in-plane twist by
  −45/0/+45°. Try both bouncer seeds: twelve attempts.
- Move board and release point ±40 mm vertically, aiming toward the bucket with
  original twist and original joint seed: two attempts.

All attempts retain the original dropper joint seed. Different seeds can converge
to the same joint solution; these are preparation attempts, not a claim of 22
distinct physical postures. Each admitted setting gets fresh endpoint and complete
path checks. The original miss and nine unchanged successes are included again,
giving at most 32 releases. The original 18 outcomes do not guide winner selection
because none captured. Confirmation uses the same frozen ranking and 15-attempt
protocol. No collision or scoring rule is relaxed.

## Reproduction

Use a separate source checkout with the pinned mjlab environment and existing
authenticated assets/evidence. Generated inputs and observations remain outside
Git. Choose a fresh output directory; the preparer refuses to overwrite evidence.

```sh
SIRCUS_PY=/home/kadir/sircus-mjlab/venv/bin/python
SIRCUS_OUTPUT=/media/kadir/backup/sircus-mjlab/driven-last-miss-reproduction
SIRCUS_GPU4090=GPU-ab1950b0-01dd-0fab-407f-2d17936b27f4
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

CUDA_VISIBLE_DEVICES='' "$SIRCUS_PY" -m sircus.mjlab.driven_last_miss_prepare \
  --parent /home/kadir/sircus-mjlab/output/driven-shot-comparison-v2/contract.json \
  --recovery-search /home/kadir/sircus-mjlab/output/driven-recovery-v1/search \
  --recovery-confirmation /home/kadir/sircus-mjlab/output/driven-recovery-v1/confirmation \
  --evidence-root /home/kadir/sircus-mjlab/output/revised-rule-ui-deployment-v1/evidence \
  --output "$SIRCUS_OUTPUT/search"

CUDA_VISIBLE_DEVICES="$SIRCUS_GPU4090" "$SIRCUS_PY" -m sircus.mjlab.driven_last_miss_study \
  --output "$SIRCUS_OUTPUT/search" --phase run --batch-size 32 --wait-s 300
CUDA_VISIBLE_DEVICES='' "$SIRCUS_PY" -m sircus.mjlab.driven_last_miss_study \
  --output "$SIRCUS_OUTPUT/search" --phase audit
CUDA_VISIBLE_DEVICES='' "$SIRCUS_PY" -m sircus.mjlab.driven_last_miss_study \
  --output "$SIRCUS_OUTPUT/search" --phase freeze-confirmation \
  --confirmation "$SIRCUS_OUTPUT/confirmation"
CUDA_VISIBLE_DEVICES="$SIRCUS_GPU4090" "$SIRCUS_PY" -m sircus.mjlab.driven_last_miss_study \
  --output "$SIRCUS_OUTPUT/confirmation" --phase run --batch-size 32 --wait-s 300
CUDA_VISIBLE_DEVICES='' "$SIRCUS_PY" -m sircus.mjlab.driven_last_miss_study \
  --output "$SIRCUS_OUTPUT/confirmation" --phase audit
CUDA_VISIBLE_DEVICES='' "$SIRCUS_PY" -m sircus.mjlab.driven_last_miss_study \
  --output "$SIRCUS_OUTPUT/search" --phase publish \
  --confirmation "$SIRCUS_OUTPUT/confirmation" \
  --display "$SIRCUS_OUTPUT/display/last-miss.json"
```

For the recorded follow-up, first run the initial preparation, execution and audit
above. Prepare a new directory with the same input arguments plus
`--menu clearance --prior-search "$SIRCUS_OUTPUT/search"`, using
`--output "$SIRCUS_OUTPUT/search-clearance"`. Run and audit that directory; freeze
and run its confirmation only after selecting an audited capture. Publication
then uses `--output "$SIRCUS_OUTPUT/search-clearance"`
`--earlier-search "$SIRCUS_OUTPUT/search"` and the new confirmation directory.
The exporter retains both searches, every original control and all replay hashes.

## Diagnosing the remaining obstruction

The clearance follow-up admitted **11/22 attempts**, but none of the eleven
released balls captured. All hit board-arm link 3; all nine preservation shots
captured again. Its independent audit passed **30,109 checks**. Together the two
native searches contain 29 new drops, two unchanged misses, and 18 successful
preservation drops. The eleven CPU declines remain separate from released misses.

Additional CPU-only diagnostics examine larger board-placement changes and
multiple IK starting configurations. They do not add capture observations.
The eight-placement `geometry` menu records 64 attempts at two tilts (25/32°),
two placement-specific gaps and two starting bouncer configurations. An existing
multi-start mode then searches additional joint solutions without weakening any
endpoint or path checks. Every requested setting, decline, admitted branch and
approximate flight prediction is retained outside Git.

The CPU-only `driven_last_miss_multistart` importer can freeze a bounded selection
of these fully checked branches into a new native pass. It preserves the complete
CPU accounting separately from the selected native attempts, authenticates every
request and path, and includes the same ten unchanged controls. Predictions order
which settings to test; only measured native flights and independent audits can
establish capture. See [multi-pass publication](../sircus/mjlab/DRIVEN_LAST_MISS_PUBLICATION.md)
for retaining every preceding failed search rather than replacing its results.

## Audited third pass: alternative elbow configurations

The third native search, `search-elbow`, completed **22 new drops with zero
captures**, plus the unchanged original **0/1** and preserved successes **9/9**.
All 32 attempts released; none was blocked or classified as invalid physics.
The independent audit passed **46,797 checks**. These results remain alongside
the earlier two failed searches; no candidate was promoted or retrained.

Its CPU preparation contained **27 Cartesian proposals and 96 admitted joint
branches**. A branch is one checked joint configuration and approach path for a
requested board/release pose; several branches can put the elbow in nearly the
same place. The frozen ranking selected 22 branches for native drops. The other
74 branches are CPU preparation evidence, not unsuccessful simulated drops.
The 48-proposal predecessor probe and its proof inventory also remain bound as
the source of the alternative elbow seed. CPU predictions did not count as
captures.

## Separately frozen fourth pass: change aim around the raised elbow

**The fourth pass captured at 6°; three fresh repeats confirmed it.** `search-aim`
completed four new shots at the same Case 10 bucket, plus the unchanged original
and nine preservation controls: **14 releases**. New settings captured **1/4**,
the original remained **0/1**, and preservation remained **9/9**, with no blocked
releases or invalid physics. Its independent audit passed **19,042 checks**.
The capturing flight followed board → table → rim → bucket, without robot or
floor contact, and retained the whole ball for one continuous second.
Its four heading offsets were
**4°, 5°, 5.5° and 6°** from the direction pointing toward the bucket. These are
absolute heading-offset values, not increments added to the original +2.917°.

All four request the same remaining Cartesian parameters:

| Parameter | Frozen value |
|---|---:|
| Board-center X, Y | 610.241900, −126.790623 mm |
| Board-center height | 466.1581646391104 mm |
| Board tilt | 18.85681891664573° |
| Vertical drop gap | 214.98261846991723 mm |
| Board in-plane twist | 8.162138682517309° |

The joint seed is the exact checked request
`multi10-local-hp20-tp0-gp20-b1`, which places the board arm's elbow higher than
the original joint configuration. Each changed heading received fresh IK,
endpoint and complete approach-path checks; the seed itself is not a clearance
guarantee. The conditional ballistic forecast motivated this test because
turning the board's aim can direct the rebound beside the obstructing middle
link. Predicted clearance and rim position are approximate selection evidence,
not measured trajectories or proof of capture.

The four requests are `multi10-aim-p4d0-b0`, `multi10-aim-p5d0-b0`,
`multi10-aim-p5d5-b0` and `multi10-aim-p6d0-b0`. They use the unchanged native64
engine, scoring and controls. The last request was frozen before three fresh
exact repeats: **3/3 captured**, compared with **0/3 unchanged-original captures**
and **9/9 preservation captures**. All 15 attempts released, with no blocked or
invalid-physics outcome; the independent confirmation audit passed **21,599
checks**. Each corrected repeat was table-assisted and retained the whole ball
for one second. These exact repeats at native64 do not establish noise robustness.

All four searches remain separately recorded: **95 native releases and 138,356
audit checks**. Including confirmation gives **110 releases, 49 captures and
159,955 checks**, with eleven additional setup declines. The corrected
first-repeat ten-position snapshot is **10/10 versus 9/10** previous recipes,
sharing nine preservation controls. This is known-position development, not an
independent pair of fresh-position batches or a new model/generalization score.

The complete search and confirmation export is published and browser-verified at
`#drivenLastMiss`: **121 result rows and 110 measured replays**. Original/corrected
replay buttons use the first fresh repeats; corrected playback shows measured
motion phases, native64 and one-second retention. No browser console errors were
observed. All **42 historical report fields and 17 videos** remain. Held execution
and Revised planner stay the defaults; replay publication is not promotion or a
new native run. The caption-only UI source is
`d87cc8513bdf6759da5ff8e8a0bd6387ca5e7195`.

Only native `run` phases acquire the existing exclusive GPU lease and use the
4090. Other phases explicitly hide CUDA. Do not stop another workload to acquire
the lease. The 4070 and Isaac sources, services and configuration remain unchanged.
New full-motion evidence is stored on the backup drive because the system and
data partitions have little free space; existing observations are not deleted.
