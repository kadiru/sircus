# Capturing shots at the last development target

Completed December 3, 2026; evidence reviewed December 8.
At bucket **(1098.201, −103.146) mm**, **six of 64 new shot settings captured**.
Each successful setting then captured on **all three fresh unchanged repeats
(18/18)**. All six used **board → table → bucket**, with no robot contact.

A shot setting specifies the board position and orientation, ball release
point, and the solved joint configuration of both arms. This is the last
unresolved target from the preceding [two-position search](../mjlab-remaining-two-20261130/README.md),
not a new position withheld for measuring model accuracy.

## What changed

We varied board placement and its aiming direction together, starting from
previous near misses and nearby captures. Each proposed setting received
fresh arm-pose, clearance and complete approach checks. **256 full checks**
admitted **182 configurations**; **64** were selected before native testing.
The 2,786 proposal records include retries and are not simulated drops.

| Change group | New settings dropped | Initial captures | Settings passing 3/3 fresh repeats |
| --- | ---: | ---: | ---: |
| Horizontal board placement + aim | 32 | 5 | 5 |
| Board height + aim | 32 | 1 | 1 |
| Total | 64 | 6 | 6 |

One successful change moved the board **40 mm in +Y** from the previous
closest rim miss and adjusted heading **+4°**. Its first measured board rebound occurred at
**0.161 s**, whole-ball entry occurred at **0.898 s**, and one-second retention
completed at **1.898 s**. New joint solutions accompanied the changed pose;
this does not isolate the causal effect of heading alone.

## Successful settings

All positions/heights are in the existing tabletop frame. Tilt is measured
from horizontal. Heading offset is relative to aiming toward the bucket.
The release column is the **measured initial ball-center height**, not gripper
height. The model's intended release center includes board height, drop gap
and the **37.5 mm ball radius**; small differences reflect simulation readback.

| Setting suffix | Board center X, Y, Z (mm) | Tilt (°) | Heading offset (°) | Drop gap (mm) | Ball release height (mm) | Fresh captures |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0160-b0 | 572.8, 53.6, 477.3 | 22.23 | -3.70 | 129.4 | 644.3 | 3/3 |
| 0961-b0 | 572.8, 93.6, 477.3 | 22.23 | -3.70 | 129.4 | 644.3 | 3/3 |
| 1433-b0 | 610.4, 97.1, 548.9 | 16.42 | -4.08 | 148.5 | 735.0 | 3/3 |
| 0586-b0 | 572.8, 93.6, 537.3 | 22.23 | -3.70 | 129.4 | 704.3 | 3/3 |
| 1233-b0 | 610.4, 137.1, 548.9 | 16.42 | -4.08 | 148.5 | 735.0 | 3/3 |
| 1583-b0 | 570.4, 137.1, 588.9 | 16.42 | -4.08 | 148.5 | 775.0 | 3/3 |

These rows summarize six distinct settings; they do not imply every setting
between them works. Full precision, board twist, source setting, parameter
changes and trace identities are in [diagnosis.json](diagnosis.json).
[summary.json](summary.json) records the audited UI payload and evidence hashes.
Joint vectors and raw trajectories remain in the authenticated runtime archive.

## Preservation and verification

- **151 native releases** = 64 search + 18 new-setting confirmations +
  48 preservation drops + three original-miss repeats + 18 controls.
- All **16 previous successful settings** captured on each of three preservation
  drops: **48/48**. The unchanged original miss remained **0/3**.
- **18/18 controls passed**: 12 expected captures and six intended noncaptures.
  Control passes must not be read as 18 captures.
- **64 substeps** throughout; no invalid-physics outcomes. Capture requires the
  first measured rebound on the board, whole-ball entry, then **one continuous
  second inside**. Later table, rim or robot rebounds remain allowed.
- Independent preflight/final audits passed **19,896 / 51,862 checks**.
  The completed evidence and publication hashes were checked again on December 8.
- Native execution held the exclusive 4090 lease for **1,019.070 seconds
  (17.0 minutes)**. Waiting for other work was separate.
- The study used the **4090** only after the existing workload finished. The
  **4070 and Isaac setup were untouched**. No additional drops were run during
  the December 8 completion review.

## Scope and handoff

Native simulation held both arms at checked endpoints. CPU approach proofs
are separate and do not validate driven-arm dynamics, perception or hardware.
Three repeats at a fixed setup are local confirmation, not robustness across
new bucket positions or new physics settings.

No model was trained and the live planner was not changed. Historical
**43/50 current versus 44/50 learned** scores retain their original meaning.
The additive **`#placementAim`** panel is published; earlier reports and all
17 video entries are preserved. Publication hashes were independently verified.
On December 8, the offline simulation dashboard and localhost tunnel were
restored using the existing launch configuration. The completed counts,
change-group table and expandable successful-setting details were visually
verified. This restoration did not run new plans or drops.

Computational producer: `f535abadd716a23161075293a964d533a7332d59`.
Publication source: `800c6e9fc80161ff741965f80217e246dddbe25a`.
[Protocol and reproduction](../../sircus/mjlab/PLACEMENT_AIM_STUDY.md) ·
[draft PR #176](https://github.com/kadiru/sircus/pull/176).
Reproduction requires the preserved authenticated source archives, pinned
dependencies and scene assets, not just the rounded table above.

Next: retain these confirmed settings as candidate examples for a separately
validated planner or model update. Any claim of better interactive performance
requires a frozen comparison on fresh bucket positions. This completed task
does not start another training run or promote a planner automatically.
