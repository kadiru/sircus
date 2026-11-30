# New shot configurations at four known misses

Completed November 30, 2026. **New configurations captured at two of the four
remaining bucket positions. All 12 successful settings also captured on each
of three fresh repeats.** The other two positions still need different shots.

A shot setting specifies the board position, orientation, ball release point
and solved arm joints. The preceding [saved-alternative test](../mjlab-checked-alternatives-20261130/README.md)
found no capturing setting in the existing choices at these four positions.
Here we changed those settings rather than choosing again from the same pool.

## Search and results

We assembled 54 distinct successful source settings from the authenticated
earlier studies. For each target, eight sources supplied starting guesses:
nearby successes plus up to three settings already confirmed by repeats.
We kept the source board X/Y or translated it by half or all of the displacement
from the source bucket to the target bucket, then varied board height by ±40 mm,
tilt by ±6°, drop gap by ±80 mm
and heading by ±8°, including small paired variations. Exact previously
tested commands were excluded. Source joints warm-started IK; each changed
pose received fresh arm-pose, clearance and approach checks.

| Bucket X, Y (mm) | Full arm checks | Admitted setups | New settings dropped | Initial captures | Settings confirmed 3/3 | Fresh repeat captures |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 526.7, -245.9 | 96 | 77 | 20 | 11 | 11 | 33/33 |
| 989.9, -45.8 | 96 | 45 | 20 | 0 | 0 | — |
| 1098.2, -103.1 | 96 | 80 | 20 | 0 | 0 | — |
| 1115.8, 31.3 | 96 | 79 | 20 | 1 | 1 | 3/3 |

**80 new search drops found 12 capturing settings; 36/36 additional repeats
captured.** The initial discovery drop is excluded from the three-repeat
count. No repeat was scheduled for a setting that never captured. These are
fixed-setup repeats, not noise robustness or a new unseen-position score.

All 80 new settings were admitted and released, and every first rebound was
on the board. At both unresolved positions, none of the 20 tested shots fully
entered the bucket: these were flight misses, not failed IK or setup refusals.
The first unresolved position had later robot contact on 20/20 drops; the
second had it on 19/20. Contact presence alone does not identify the cause of
a miss. Three of the 12 successful discovery shots also had later robot
contact and count under the same scoring rule.

The exact 12 successful geometries, source distances, parameter changes and
fresh-repeat counts are in [summary.json](summary.json). `values` are board
center X/Y/height in metres, tilt from horizontal in degrees, and drop gap in
metres; heading offset is separate. Raw solved commands and proof identities
remain in the authenticated runtime archive. The UI's **`#nearbyFour`** panel
shows the result table and an expandable table of successful settings.

## Validation and limits

- **155 native releases** = 80 search + 36 fresh confirmation + 12 unchanged
  original-miss repeats + nine prior-success preservation + 18 controls.
- Original misses remained **0/12**. All three previously successful settings
  remained **3/3**, totaling **9/9 preservation captures**. All **18/18 controls
  passed**. The 80 search drops contained zero invalid-physics results.
- Independent preflight and final audits passed **11,391 / 39,735 checks**.
  They bind the source archives, frozen plan, commands, pose/path proofs and
  observed dense trajectories, and recompute capture and repeat eligibility.
- All drops used **64 substeps** and
  `sircus-board-first-native-capture-v4`: first rebound on the board, whole-ball
  entry, then one continuous second inside. Later table, rim, robot or other
  rebounds remain allowed; invalid physics never qualifies.
- Four CPU preparation workers ran concurrently. Exclusive RTX 4090 native
  execution lease: **726.156 seconds**, with **0.025 seconds** of GPU waiting.
  The 4070 workload and Isaac setup were untouched; the 4090 lease was released.
- Arms remained held at checked endpoints during native flight. CPU approach
  proofs do not establish driven-arm dynamics, perception or hardware success.
- No training, live-planner change or service restart. Historical **43/50
  current vs 44/50 learned** results remain unchanged. These four targets are
  development cases, not a new test set; this bounded search does not prove
  the two unresolved positions impossible.

The live panel was visually verified after guarded publication. Earlier
reports and all 17 embedded videos were preserved. This task adds result
tables, not new movies.

## Reproduction and next work

Frozen computational producer: `6f455c49459b4127475faa4252fc54867069a9d5`.
[Protocol and execution stages](../../sircus/mjlab/NEARBY_FOUR_STUDY.md):
prepare → freeze → independent preflight → native run → independent audit.
Inputs are authenticated `postik-ranker-v1`, `checked-alternatives-v1` and
matched control archives. Full reproduction requires those preserved raw
archives, pinned MuJoCo environment and scene assets; this Git summary alone
cannot replay the simulation. Source-archive and evidence SHA-256 hashes are
in [summary.json](summary.json). Host paths, raw trajectories, runtime configs
and credentials remain outside Git.

Validation passed **61 relevant Python tests**, **533 mjlab JavaScript tests**
and the repository check; the 44 nearby-study Python tests also passed in the
pinned Ubuntu environment. Producer GitHub CI passed.
[Draft PR #174](https://github.com/kadiru/sircus/pull/174) is stacked on #172;
no merge or automatic live promotion.

Next: keep these confirmed settings, inspect the closest table/rim miss at
(1098.2, -103.1) mm and vary its heading, tilt and gap; try different board
placements and joint branches at (989.9, -45.8) mm. Later selection training
can use these known outcomes, but any claim of improvement needs a separate
frozen comparison on fresh bucket positions.
