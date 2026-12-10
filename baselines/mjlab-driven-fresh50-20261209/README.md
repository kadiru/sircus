# Moving arms at 50 new bucket positions — December 9, 2026

**The frozen planner captured on the first drop at 40 of 50 new positions (80%).** Both simulated arms followed their checked paths, settled and released the ball. The ten unchanged known-success controls captured **10/10**. All 60 attempts completed arm motion and released; nine new-position flights missed and one was rejected as invalid physics. The independent audit passed **79,679 checks**.

| Measure | New positions | Known controls |
|---|---:|---:|
| Positions / releases | 50 / 50 | 10 / 10 |
| Captures | **40/50** | **10/10** |
| Valid flight misses | 9 | 0 |
| Invalid physics | 1 | 0 |
| Setup declines / blocked releases | 0 / 0 | 0 / 0 |

The 40 new-position captures comprise **29 direct, 10 table-assisted and one robot-assisted**. Success requires the first rebound on the bouncer board and the whole ball staying inside the bucket for one continuous second; later table, robot, rim and repeated-board contacts remain allowed.

The planner retains its existing library, learned ordering and checked-shot fallback. Three configurations previously confirmed with moving arms at development positions 04, 06 and 10 were added as proposal sources. At a new bucket position, source joints are only starting hints: fresh inverse kinematics, endpoint clearance and complete approach checks are required. **No model was trained in this experiment.**

The test coordinates were frozen before planning: two points in each of 24 rectangles between the established grid points, plus two near the robot bases. The 50 coordinates exclude known positions by at least 5 mm under the frozen metadata inventory. One planner decision and one drop were allowed per position; all selections were sealed before simulation. The ten preservation recipes were copied exactly and are a separate denominator.

Full CPU planning took **15.18 s on average**, **9.97 s median**, **31.23 s p90**, and **31.68 s maximum**. Total planning was 759.23 s. These times include checking and selection, but exclude GPU waiting and simulation. The two native batches took about **21.56 minutes** altogether.

The flagged attempt was **fresh-31**, bucket **(787.091, −53.411) mm**: the unchanged guard reported `through_wall_after_entry`. Later CPU review of the saved trace found an ordinary bounce-out over the rim that the guard incorrectly flagged. Retention was only **0.080859 s**, so it remains a noncapture. The frozen **nine flight misses + one invalid flag** and **40/50 captures** are preserved. Next, correct that guard separately and inspect the other nine misses before changing shot selection or geometry. The measured successful recipes remain preserved.

This is a **single-planner evaluation**, so it does not demonstrate an improvement over another planner. It also does not establish reliability at every table coordinate or under noise. The arms move through native dynamics, but the ball is carried by an idealized attachment; grasp acquisition, perception and hardware are not tested. Only the 4090 runs these drops; the 4070 and Isaac remain outside this experiment's scope.

- [All exact coordinates, outcomes, timing and evidence hashes](summary.json)
- [Frozen protocol and reproduction commands](../../docs/DRIVEN_FRESH50_PROTOCOL.md)
- [UI and recorded-motion guide](../../sircus/mjlab/DRIVEN_FRESH50_UI.md)
- [Draft PR #186](https://github.com/kadiru/sircus/pull/186)

Producer: `c4c4a4c409e7c7621416d00c2ba1882111206be3`. Raw observations, proof archives, host calibration and runtime configurations stay outside Git. This directory contains derived scalar results only.

Results are **live and browser-verified at `#drivenFresh50`**, with 60 result rows and 60 measured replays. A successful shot (**fresh-01**) and missed shot (**fresh-14**) were opened; recorded arm approach and release phases were visible, with no console errors. The **Motion-aware** planner and **Drive checked paths** options are available; **Revised planner and held-execution defaults remain unchanged**. All 43 previous report fields and 17 videos are preserved. Replay verification did not run another drop.
