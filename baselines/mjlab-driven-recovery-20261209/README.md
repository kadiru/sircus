# Moving-arm shot recovery — December 9, 2026

**Both new motion failures recovered and repeated 3/3.** The preceding test
captured 9/10 with arms held at their endpoints and 7/10 after actual simulated
arm motion. The two new misses were at bucket positions **(931.9, −49.9) mm**
(Case 04) and **(1189.0, −183.6) mm** (Case 06). Adjusted shots now capture at
both, while all seven previously successful shots remain unchanged and capture.

At each target, nine settings combine tilt −1/0/+1° with an additional
10/25/40 mm release gap. Bucket position, board center, heading and twist stay
fixed. Every setting receives new IK, endpoint and complete approach-path checks;
both arms then move, settle and release under the unchanged 64-substep physics.

| Bucket position, mm | Search captures | Corrected repeats | Original repeats | Selected capture route |
|---|---:|---:|---:|---|
| 04: (931.9, −49.9) | 3/9 | **3/3** | 0/3 | Later robot contact |
| 06: (1189.0, −183.6) | 7/9 | **3/3** | 0/3 | Table bounce |

| Selected setting | Board height | Tilt | Release gap | Ball-center release height |
|---|---:|---:|---:|---:|
| 04 | 497.609 mm | 23.330° | 212.004 mm | 747.113 mm |
| 06 | 461.121 mm | 24.254° | 146.200 mm | 644.821 mm |

The selected 04 shot adds **1° tilt and 25 mm gap**; its capture includes a later
robot contact. The selected 06 shot adds **1° tilt and 10 mm gap**; it captures
after a table bounce. Both first rebound from the board and remain fully inside
for one continuous second. Fresh repeats reused the exact settings and joint
paths under the same conditions; no noise or timestep variation was tested.

All **27 screening attempts released**, with **17 captures**, no setup declines,
blocked releases or invalid-physics outcomes. The seven preserved successful
settings captured **7/7**. The independent audit passed **58,933 checks**.

Confirmation completed **20 releases and 13 captures**: corrected shots **6/6**,
unchanged parents **0/6**, preserved settings **7/7**, and the earlier position-10
miss **0/1**. All **40,672 confirmation audit checks passed**, with no blocked or
invalid releases. Selection was frozen before these repeats by capture quality,
closest opening distance and trial ID.

Using the first confirmation repeat at each target gives a **9/10 corrected
versus 7/10 unchanged** ten-position snapshot; the seven preserved controls and
position-10 miss are shared. This is not two new independent ten-shot batches.
Across screening and confirmation there were **47 releases, 30 captures and
99,605 audit checks**. These totals include deliberate original misses and
repeated controls; they are not a fresh policy capture rate.

This is targeted development on known positions, **not model training or
unseen-position generalization**. The gripper carries the ball through an
idealized attachment; pickup and grasp mechanics are not evaluated. Actual
motion and finite sampled path checks do not establish physical safety or a
continuous collision-free guarantee. Original recipes, proofs and historical
results are preserved. The revised planner and held-execution defaults remain
unchanged; the corrections are recorded for replay, not promoted into a model.

The live `#drivenRecovery` panel shows the confirmed results and all 47 measured
recordings. Its before/after buttons load fresh repeat 1 for each target. Browser
checks verified both corrected replays, the unchanged Case 04 miss, and the
release timeline control. Playback includes arm approach, settling and flight;
the controls do not launch another simulation drop.

- [Exact derived summary and evidence hashes](summary.json)
- [Protocol and reproduction commands](../../docs/DRIVEN_RECOVERY_PROTOCOL.md)
- [Previous held-versus-driven comparison](../mjlab-driven-motion-20261209/README.md)
- Native producer: `5b726ef0c6e99576e29427f24fe0e0a80a06faf2`.
- UI source: `78f662eb076376ac5648e1797fd2bc0b097bc627`.
- [Draft PR #184](https://github.com/kadiru/sircus/pull/184), stacked on #183.

Only sanitized scalar results are stored here. Raw joint/body/ball trajectories,
runtime configuration and collision assets remain outside Git. The experiment
used the 4090; the 4070 and Isaac setup were left unchanged.
