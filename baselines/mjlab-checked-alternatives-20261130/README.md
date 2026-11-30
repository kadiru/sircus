# Six shared misses: replaying every saved checked shot

Completed November 30, 2026. **Two positions contained overlooked successful
shots; four had no success in their saved choices.** We need both better shot
selection and additional configurations beyond this collection.

A shot setting specifies the board pose, release point and solved arm joints.
The preceding [frozen comparison](../mjlab-postik-ranker-20261128/README.md)
missed at these same six bucket positions with both its current planner and
learned ranker. We replayed every distinct checked setting already available
there, including the original selections, without changing any command or
pose/path proof. Each setting received three repeats at **64 substeps**.

## Results

| Parent case ID | Bucket X, Y (mm) | Settings tested | Settings capturing 3/3 | Captures / drops |
| --- | --- | ---: | ---: | ---: |
| 17 | 526.7, -245.9 | 1 | 0 | 0/3 |
| 32 | 989.9, -45.8 | 7 | 0 | 0/21 |
| 34 | 1098.2, -103.1 | 12 | 0 | 0/36 |
| 46 | 1106.6, 186.5 | 3 | 1 | 3/9 |
| 47 | 1068.9, 208.1 | 9 | 2 | 6/27 |
| 49 | 1115.8, 31.3 | 7 | 0 | 0/21 |

All **39 settings × 3 repeats = 117 diagnostic drops** completed. The three
successful settings captured on all three repeats (**9 captures**); the other
36 never captured. There were **zero invalid-physics drops**. The original
selected settings continued to miss, so this is not a repeatability reversal.

The successful saved settings were:

- `postik-test-46-neural-menu-027-b0`: 3/3.
- `postik-test-47-neural-menu-032-b0`: 3/3.
- `postik-test-47-neural-menu-036-b0`: 3/3.

Neither selector chose any of those three in the original comparison. Better
selection could therefore recover those two known targets. At the remaining
four, changing the selection among saved choices cannot recover a capture in
these tests. Search beyond that collection is needed; this does **not** prove
those bucket positions impossible. Case 17 had only one saved setting.
Three successful repeats establish limited repeatability at the fixed setup,
not robustness to perturbations or performance across new positions.

## Validation and boundaries

- **135 total native releases**, including **18/18 passed matched controls**.
- Independent preflight: **1,538 checks**. Final audit: **22,749 checks**,
  including original command/proof matching and score reconstruction from
  dense traces. Audit passed.
- Version `sircus-board-first-native-capture-v4`: first rebound on the board,
  whole-ball entry and one continuous second inside. Later table, rim, robot
  and other rebounds remain allowed. Invalid physics never qualifies.
- Native arms were held at checked endpoints. Existing CPU approach proofs
  are preserved; driven-arm trajectories, perception and hardware were not
  tested.
- Exclusive 4090 execution lease: **282.678 seconds**; wait **0.029 seconds**.
  Compatible requests ran in batches of up to 32 independent worlds. The
  4070 workload and Isaac setup were untouched.
- No retraining or planner promotion. The historical **43/50 current vs
  44/50 learned** comparison remains unchanged. These six are development
  targets, not a fresh unseen-position evaluation.

The live **`#checkedAlternatives`** panel shows this table and all candidate
outcomes; it was visually verified. Prior reports and all 17 videos remain.
Publishing the read-only panel did not restart the service or change its
planner. The MacBook's local SSH tunnel was restored to reach the existing
Ubuntu dashboard.

## Reproduction and evidence

Producer commit: `560f4bb80c60418555fe15cb0e71c717adca6483`.
[Protocol and execution stages](../../sircus/mjlab/CHECKED_ALTERNATIVES_STUDY.md).
[Sanitized outcomes and hashes](summary.json) include every setting's original
identifier, physical-command digest, three outcomes and original selections.
The authenticated parent is `postik-ranker-v1`; this study is
`checked-alternatives-v1`. Raw commands, traces, checkpoints, runtime paths and
configuration remain outside Git. Full reproduction requires those preserved
archives, the pinned environment and assets described in the protocol.

Code validation: **52 targeted Python tests**, **530 JavaScript tests**, and
the repository credential/file check passed. Producer GitHub CI passed.
[Draft PR #172](https://github.com/kadiru/sircus/pull/172) remains stacked on
#171; no merge occurred.

Next: use the three successful alternatives and their failed competitors as
selection-training evidence, and search new settings at the four remaining
targets. Any subsequent model comparison must use fresh positions and keep
previous successful settings intact.
