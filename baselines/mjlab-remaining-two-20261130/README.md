# New shot configurations at the two remaining positions

Completed November 30, 2026. **The search found a capturing setting at one of the two
positions. Its three fresh confirmation drops captured 3/3.**
At the other position, none of the 32 new settings captured.

A shot setting specifies the board position and orientation, the ball's
release point and the solved joints of both arms. These are the two known
misses from the preceding [four-position search](../mjlab-nearby-four-20261130/README.md).
They are development targets, not new positions for measuring policy accuracy.

## What changed and what happened

We started from the closest recorded misses and nearby successful shots.
One search group adjusted heading, tilt and drop gap. The other moved the
board in X/Y or height, with small tilt/gap variations. Each changed setting
received fresh arm-pose, clearance and approach checks before release.

| Bucket X, Y (mm) | New settings dropped | Initial captures | Invalid physics | Fresh confirmation captures |
| --- | ---: | ---: | ---: | ---: |
| 989.9, -45.8 | 32 | 1 | 2 | 3/3 |
| 1098.2, -103.1 | 32 | 0 | 0 | None scheduled |

The capture at **(989.9, -45.8) mm** came from moving the board **80 mm in +Y**
relative to its starting setting. It captured with rim assistance and no table
or robot contact. The trace contains two board-contact episodes; this is not
a claim of one clean bounce. Exact board coordinates, tilt, heading, drop gap and source identity
are in [summary.json](summary.json). The original search drop is separate
from the three fresh unchanged repeats.

Two search runs at this position triggered `through_wall_after_entry` and were
classified as invalid physics. They remain unsuccessful attempts in the
32-drop total; they are not evidence of valid flight misses. The exact final
invalid counts are recorded separately from captures and valid misses.

The successful setting uses board center **(570.441, 137.110, 548.929) mm**,
tilt **16.421°**, drop gap **108.543 mm** and heading offset **−0.078°**.
The recorded initial ball center is **694.972 mm above the table**. The model
sets release-center height to board-center height plus gap plus
the 37.5 mm ball radius; this is not the gripper height.
The corresponding parent miss struck a robot and never entered; moving the board
required new arm joint solutions as well as changing the release location.

At the unresolved position, the closest new valid shot reduced tilt by 2°:
board contact at **0.159 s**, table contact at **0.550 s**, and rim contact at
**0.841 s**, without whole-ball entry. Its robot contact came later, at
**1.186 s**, so it did not cause the initial rim miss. A separate attempt
aiming that placement directly at the bucket instead hit a robot at **0.440 s**.
See [derived diagnosis and trace identities](diagnosis.json).

## Preservation, scoring and validation

- **136 total native releases**: 64 new settings, six unchanged
  original-miss repeats, 45 preservation drops, 18 controls and
  3 fresh confirmation drops.
- All **15 previously confirmed settings** were retained unchanged and each
  received three preservation drops: **45/45 captures**.
  Original missed settings: **0/6**. Controls:
  **18/18 passed**.
- Every release used **64 substeps**. Capture requires the first rebound on
  the board, whole-ball entry, then one continuous second inside. Later table,
  rim and robot rebounds remain allowed. Invalid physics never qualifies.
- Independent preflight/final audits passed **15,658 /
  45,348 checks**. Exclusive RTX 4090 execution lease:
  **995.396 seconds**; GPU wait: **0.028 seconds**.
  The 4070 workload and Isaac setup were untouched.
- Native simulation held both arms at checked endpoints. CPU approach proofs
  do not establish driven-arm dynamics, camera perception or hardware success.
- No model training, live-planner promotion or service restart. Historical
  current **43/50** versus learned **44/50** scores are unchanged. Repeats at a
  fixed development setup do not establish robustness at new bucket positions.

## Evidence and next step

Computational producer: `3ee4542b060b8dc1bfab61a07bbc7791a0a26ae0`. Publication source:
`39cdf2944ea3d8711bd3dd96b40762ba594203ef`. [Protocol](../../sircus/mjlab/REMAINING_TWO_STUDY.md)
and [sanitized results/provenance](summary.json). Full reproduction requires
preserved authenticated input archives, pinned dependencies and scene assets;
raw traces, runtime configuration and host paths remain outside Git.

Results appear in **`#remainingTwo`**, including the two change groups and
exact successful settings. The live panel was visually verified after guarded publication. Earlier reports and all 17
embedded videos remain. [Draft PR #175](https://github.com/kadiru/sircus/pull/175).

Next: preserve the confirmed setting and, at **(1098.2, -103.1) mm**, combine
another board placement with heading adjustments. The current bounded search
has not found a capture there; it has not shown that the position is
impossible. Any later learned-selector improvement needs a frozen comparison
on fresh positions.
