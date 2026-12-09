# Actual arm motion: same ten shots, fewer captures

The new execution mode moves both simulated arms along the already checked paths, waits for settling, then releases the ball. **It captured 7/10, versus 9/10 with the arms held at the checked final poses.** This adds actual actuator-driven motion; it does not improve capture. No model was trained.

| Result | Held endpoints | Driven paths + settling |
|---|---:|---:|
| Attempts / releases | 10 / 10 | 10 / 10 |
| Captures | 9 | 7 |
| Released misses | 1 | 3 |
| Blocked releases / invalid physics | 0 / 0 | 0 / 0 |
| Capture routes: direct / table / robot | 6 / 2 / 1 | 6 / 1 / 0 |

All twenty drops used **64 substeps** and the same versioned scoring: first rebound on the board, whole-ball entry and one continuous second inside. Later board, table, rim and robot contacts remain allowed. The independent audit passed **16,704 checks**.

## Same settings, measured execution difference

These are the **same ten known positions and exact selected shots** from the earlier interface acceptance, not a new generalization benchmark. Ten new held controls were run; the historical 9/10 result remains separate. Both modes captured at seven positions; driven motion lost two captures and gained none.

| Case | Bucket X, Y (mm) | Held | Driven |
|---|---|---|---|
| 01 | 338.6, -362.8 | Capture | Capture |
| 02 | 986.4, -317.3 | Capture | Capture |
| 03 | 432.3, -63.3 | Capture | Capture |
| 04 | 931.9, -49.9 | Capture | Miss |
| 05 | 122.0, -176.1 | Capture | Capture |
| 06 | 1189.0, -183.6 | Capture | Miss |
| 07 | 556.7, -626.7 | Capture | Capture |
| 08 | 805.1, 207.4 | Capture | Capture |
| 09 | 223.4, -47.4 | Capture | Capture |
| 10 | 1164.8, 134.2 | Miss | Miss |

New losses are **04: (931.9, −49.9) mm** and **06: (1189.0, −183.6) mm**. Both modes still miss at **10: (1164.8, 134.2) mm**. Passing motion/settling checks therefore did not guarantee preservation of the original capture. Read-only review of the paired recordings found accurate release positions (under 0.1 mm error), followed by about **2.48 mm / 1.98 mm board recoil** after impact at cases 04 / 06. Upward velocity at the first recorded state after board contact fell **0.834 → 0.710 m/s** at 04 and **0.667 → 0.574 m/s** at 06. Case 04 contacted board-arm link 3 earlier; case 06 gained a link-3 contact before its table bounce. Link identity comes from CPU geometry reconstruction at measured/interpolated states; contact timing comes from native force traces. Later robot contact is allowed by the scorer; these were failed captures, not route disqualifications. These observations identify a motion/contact difference but do **not** establish the cause without a matched intervention.

## What was actually simulated

The arms begin at the authenticated shared home and move through native position actuators along their checked path segments. Joint targets are not teleported to the endpoint. Before release, measured joint/tool errors and velocity must pass the settling gate, and the recorded approach passes finite sampled nonpenetration checks. The carried ball uses an **idealized attachment to the measured dropper flange**; pickup, gripping and grasp stability are not simulated.

Approach durations ranged **31.84–115.19 simulated seconds** under the frozen 0.30 rad/s commanded joint-speed limit. Cells waited for the slowest path, released at **115.433 s**, and recorded four seconds of flight. The reported wait after planned arrival includes this synchronization. It is not controller settling time alone. Native batch execution took **42.13 s held / 606.64 s driven**; these are ten-cell execution times, not interactive planning latency.

## Viewing and next step

The `#drivenMotionComparison` panel supports each held and full-motion recording. Full motion follows measured joint/link and board samples; simplified viewer meshes are not a separate physics run. Replay defaults to 4× with 1× and 10× available. Individual recordings load and verify their hashes only when selected, keeping the normal status poll small. [Operator guide](../../sircus/mjlab/DRIVEN_MOTION_UI.md).

**Endpoint-held execution remains the default.** Driven motion is available explicitly in the live simulation UI while the paired losses at 04 and 06 are investigated. Successful shots, matched controls and the old 9/10 acceptance are preserved. One trial per mode at ten known positions does not establish repeatability or better generalization. No perception or physical hardware was tested. The 4070 and Isaac were not changed by this experiment.

Live UI verification passed for measured motion, release-time jumps and the explicit execution selector. One separate HTTP Plan → Move → Settle → Drop check at Case 02 captured; its duplicate request was rejected with HTTP 409, and 989 additional CPU audit checks passed. It is excluded from the matched 20-drop comparison. All 17 historical embedded videos remain unchanged. The prior simulation service and launch arguments are preserved for rollback.

[Frozen protocol and reproduction commands](../../sircus/mjlab/DRIVEN_MOTION_STUDY.md) · [Sanitized counts, positions and evidence hashes](summary.json). Full raw motion/contact recordings remain outside Git. The read-only diagnosis is archived alongside the study as `diagnosis.json`; its [CPU-only reproduction script](diagnosis.py) is included here.

```sh
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 PYTHONPATH=<pinned-source> \
  <pinned-python> diagnosis.py --study <driven-shot-comparison-v2>
```

This reconstructs contacts from saved measurements using CPU forward geometry; it does not run new drops. It leaves the completed report and audit unchanged.

## Evidence identities

- Report SHA-256: `5a9e60cc4589d4d8a2c81a98226df93fd2d7311af71e13ac28239ed0bb20d4c6`
- Audit SHA-256: `d6c2c0859bee337c659c8092ffda71dcde24cfaf9bb351ae5ad2869db3898efe`
- Positions SHA-256: `6877ee1730c68f33edd703d9a625ce8396edf28e4fe40de624dd26479ad5a4d7`
- Diagnosis SHA-256: `ba7cf65d9775c87ae03b793baf613dc0841ff36bcfa2aa4d7b13864ca43c8e40`
- Diagnosis script SHA-256: `0a530dd507aa7743b9a0a1fea99cd4c2192557f5612e487da956fd9b6a5221be`
- Source-set SHA-256: `82b0c0454dcfab3897d57b5eb3410515ca473a8e55ff7e9d4a3f721acac5fe6f`
