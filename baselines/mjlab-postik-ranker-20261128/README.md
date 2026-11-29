# Learned ranking of checked shots

**Completed November 28, 2026. Keep the current interactive default.**
The learned ranker added one capture on this batch without losing a current
capture. This small gain is not yet evidence of broadly better reliability.

| 50 new bucket positions, one drop per method | Current planner | Learned ranker |
| --- | ---: | ---: |
| Captures retained for one second | 43/50 (86%) | 44/50 (88%) |
| Setup declines | 0 | 0 |
| Released misses | 7 | 6 |
| Invalid physics | 0 | 0 |

Both methods captured at 43 positions; learned ranking gained one, lost none,
and both missed at six. The gained position was `postik-test-31`, bucket
**(720.166, -180.136) mm**. All 50 paired coordinates/outcomes are in
[summary.json](summary.json). The earlier 47/50 current-planner result used a
different test batch; these counts do not measure a change to that planner.

## What was trained

A supervised neural network predicts capture probability for a proposed shot
**after** arm poses and paths pass the current checks. Its 77 inputs describe
shot geometry, actual solved arm joint setpoints and an analytic pre-release
flight forecast. Observed flight/contact/retention data provide labels only.
The model ranks existing checked candidates; it does not output motor commands,
search new poses, use cameras, or update PPO.

The authenticated native64 dataset retained **26,524 distinct settings** from
**28,607 valid attempts**; 13,415 settings had at least one capture. Training
used 24,965 settings at 1,193 bucket positions. Validation used 1,559 settings
at 292 separate positions. There were 6,287 unreleased/setup-only exclusions
and 265 invalid-only exclusions. Exact-command repeats estimate each setting's
capture fraction; each bucket receives equal total fitting weight.

Architecture: **77 → 64 → 32 → 1**, ReLU hidden layers, Adam, learning rate
0.003, weight decay 0.0001, seed 2026112801. The lowest position-balanced
validation binary cross-entropy selected epoch 500 from 100/250/500. Validation
loss was **0.18346**, versus **0.56522** for a constant training-mean prediction;
Brier error was **0.04842 vs 0.18879**. These prediction metrics are separate
from the native first-drop comparison above.

## Matched evaluation and limits

Both frozen methods chose from the same 203 checked candidates across 50 new
positions. Pools contained 1–21 candidates; 35 positions offered more than
one. Learned ranking changed 10 choices. The other 40 commands were identical
and produced matching outcomes. A single-candidate pool cannot benefit from
reranking. Test coordinates were frozen before evaluation and excluded from
training/validation and inventoried historical positions by at least 5 mm.

Mean shared preparation was **11.074 seconds**. Learned reranking added
**0.078 seconds** on average (combined 11.152 seconds). These are shared
preparation plus incremental overhead, **not independent end-to-end latency
measurements**. The original menu, arm checks and 30-second preparation rule
were retained.

Native MuJoCo evaluation used **64 substeps** and arms held at checked
endpoints. It validates shot selection and ball flight, not driven-arm motion,
perception or real hardware. Version-4 capture requires the first rebound on
the board, whole-ball entry and one continuous second inside; later table,
rim, robot and other rebounds are allowed. Partial exits reset retention.

All **118 native releases** completed: 100 comparison drops plus 18 controls.
Direct/table-assisted positive controls and negative controls passed before
and after evaluation. Independent preflight/final audits passed
**72,984 / 92,468 checks**. The acquired 4090 lease was **378.872 seconds**;
queue wait was **0.028 seconds**, separately recorded. The 4070 workload and
Isaac setup were untouched.

The read-only **`#postikRanker`** interface panel was browser-verified. It
preserves prior reports and all 17 videos. No live planner default changed
and no service was restarted. Six shared misses remain; this study did not
change their settings using test outcomes.

## Reproduction and provenance

Frozen code producer: `d08d2fc501ca9b9dd89ef31342161e047956f3db`.
[Draft PR #171](https://github.com/kadiru/sircus/pull/171) is stacked on PR #170.
Follow [POSTIK_RANKER_STUDY.md](../../sircus/mjlab/POSTIK_RANKER_STUDY.md):
build authenticated data, then run `fit`, `freeze`, `prepare`, `preflight`,
`run`, `finalize`, `audit` with the pinned environment and fresh output paths.
Only native `run` selects the 4090 and acquires the shared lease; CPU stages
hide CUDA. The protocol and CLI document the required source archives.

The summary binds report, evidence, contract, choices, checkpoints and audit
by SHA-256. Exact raw trajectories, model weights, host paths, configurations
and logs remain outside Git in the Ubuntu archives. Reproducing the native
study requires those source artifacts and assets, not this summary alone.
