# Second board bounce and a preserved baseline shot

The corrected selector captured at **6 of these 8 known positions in all three
repeats**: **18/24 drops**, versus **15/24** for the current choices and **9/24**
for the choices made with added settings. It recovered all five earlier losses
but retained only one of the three earlier gains. This is a targeted development
test, not a new overall capture rate or a newly trained model.

## What changed

The forecast now models a ball contacting the finite board again, including
its faces, edges and corners. It models at most **two board contacts and one
table contact**. Robot, bucket/rim and floor rebound dynamics, and retention
inside the bucket, remain outside this forecast.

At each position we retained the two exact previously checked commands: the
current planner's choice and the added-settings choice. The corrected selector
keeps the current command unless both forecasts are supported and the alternative
has a positive predicted clearance score **more than 5 mm better**. Neither
recorded outcomes nor new test drops enter this selection. No new IK, arm-pose
search, model fitting or live-planner change occurred.

## Results at every tested position

Each cell is **captures out of three new unchanged repeats**. The first five
rows were prior losses; the final three were prior gains used as controls.

| Bucket X, Y (mm) | Current choice | Added-settings choice | Corrected choice |
|---|---:|---:|---:|
| 398.5, -598.3 | 3/3 | 0/3 | **3/3** |
| 159.9, -179.9 | 3/3 | 0/3 | **3/3** |
| 412.0, 17.0 | 3/3 | 0/3 | **3/3** |
| 592.2, -61.6 | 3/3 | 0/3 | **3/3** |
| 379.5, 144.5 | 3/3 | 0/3 | **3/3** |
| 959.5, -34.3 | 0/3 | 3/3 | **0/3** |
| 1117.1, -118.7 | 0/3 | 3/3 | **3/3** |
| 753.8, 227.3 | 0/3 | 3/3 | **0/3** |
| **Total** | **15/24** | **9/24** | **18/24** |

The correction kept the current command at seven positions and selected the
added command at **(1117.1, -118.7) mm**. At that position both forecasts were
supported: the alternative's predicted score was **+7.4 mm**, versus **−9.5 mm**
for the current shot. The selected shot captured through a table-assisted route.

Preserving the baseline also has a cost. At **(753.8, 227.3) mm**, the added
command had a supported **+18.1 mm** forecast, but the current command's forecast
was incomplete. Requiring both forecasts to be supported kept the current miss.
At **(959.5, -34.3) mm**, both forecasts stopped at possible bucket contact whose
subsequent rebound they do not model. The fallback again kept the current miss,
although the added command captured in all three repeats. All successful settings
remain saved; this rule selected the wrong one at these two positions.

## Validation and limits

- The final run completed **90 native releases at 64 substeps**: 72 paired test
  repeats plus 18 matched standard controls. All control expectations passed
  (12 expected captures, six expected misses); no invalid physics was recorded.
- The independent final audit passed **17,183 checks**, binding frozen source,
  selections, commands, arm proofs and traces, and independently re-scoring them.
- Only the **4090** ran simulation: **377.14 seconds** under its shared lease.
  The 4070 and Isaac setup were untouched. No service restart was needed.
- An earlier incomplete run stopped after **30 releases** because its copied
  proof archive lacked a nested fallback reference. Its evidence remains saved
  separately and is excluded from the final 90-release comparison. The complete
  run used a new frozen source and output after the proof-copying fix and the
  finite edge/corner prediction update.
- Capture still means board-first rebound, whole-ball entry and one continuous
  second retained. Later board, table, robot and other rebounds are allowed.
  Arms remain held at checked endpoints; driven-arm motion, perception and
  hardware are unvalidated.

The original fresh-position result remains **41/50 current versus 39/50 with
added settings**. These eight positions were selected because their outcomes
changed; the targeted 18/24 result cannot replace that benchmark. Keeping the
baseline and changing the forecast were tested together, so their separate
contributions were not isolated.

Next: address the two conservative-selection failures, particularly a supported
alternative blocked only because the baseline forecast is unknown. Any revised
rule needs a controlled retest and then fresh positions before live promotion.
Keep the current interactive planner meanwhile.

## Evidence and reproduction

Computational source: `232bb2a5e85fbaf749deaabbdd7b88450acd4f4c`.
Publication source: `b340505e97701af0d4b31efec6d65eedf0724d0e`.
[Protocol](../../sircus/mjlab/BOARD_RECONTACT_STUDY.md) and
[compact audited summary](summary.json). The results panel is `#boardRecontact`.
The panel was visually verified; older report fields and all 17 videos remain intact.
Raw traces and host-specific runtime inputs remain outside Git.

The final code passed 59 focused Python checks in the pinned Ubuntu environment
and 16 JavaScript checks. CI test imports now handle optional PyTorch consistently
with adjacent native tests. The publisher accepts binary clock roundoff up to
`1e-12` seconds when displaying an already independently scored one-second capture;
it does not change scoring, commands or the frozen experiment.
[Draft PR #179](https://github.com/kadiru/sircus/pull/179) remains unmerged.

- Final report SHA-256: `32cdda64fe0fd335624298b1f90a7e67240eb4bf98e8fb5f3b0710a95c36ba3f`
- Independent audit SHA-256: `0098336d2b8ecda8600f6cc1847c150b3968112bff0490697e7763f540ced6cc`
- Evidence manifest SHA-256: `92d2a75f987e215e7b21da336e9ab7db9ec3b052bc59c268fa2d74125c23e2da`
- Frozen selection SHA-256: `3fe21af7a6afc7a5bde3233f33695272837961fe3c2b982f7049b795f1055104`
