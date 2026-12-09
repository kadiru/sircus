# Prefer a supported shot when the baseline forecast is incomplete

The revised rule captured **21/24 drops at 7 of these 8 known positions**, compared
with **18/24 at 6/8** for the previous rule. Each position received three fresh
repeats. It recovered **(753.8, 227.3) mm** and preserved all six positions that
the previous rule scored. This is a targeted selection correction, not training
or a new overall success rate.

## One rule changed

At every position the selector receives the same two already checked commands:
the current planner's choice and the choice found with added shot settings.
The preceding finite-board predictor and all physics/scoring remain unchanged.

- **Both forecasts supported:** keep the old rule; the alternative needs a
  positive predicted clearance margin more than **5 mm** above the baseline.
- **Baseline forecast incomplete, alternative supported:** now allow the
  alternative when its own predicted margin exceeds **5 mm**.
- **Alternative forecast incomplete:** retain the exact baseline command.

The 5 mm threshold was reused unchanged, not fitted to these outcomes. An
incomplete forecast is not assigned a zero or failure score. Recorded captures
do not enter selection, and all source commands remain saved.

## Results at every position

Each cell gives **captures out of three fresh repeats**. “Previous” means the
choice made by the preceding second-board-contact rule. “Expanded” means the
original added-settings command. “Revised” uses the new rule between those same
two saved source commands.

| Bucket X, Y (mm) | Previous rule | Expanded command | Revised rule |
|---|---:|---:|---:|
| 398.5, -598.3 | 3/3 | 0/3 | **3/3** |
| 159.9, -179.9 | 3/3 | 0/3 | **3/3** |
| 412.0, 17.0 | 3/3 | 0/3 | **3/3** |
| 592.2, -61.6 | 3/3 | 0/3 | **3/3** |
| 379.5, 144.5 | 3/3 | 0/3 | **3/3** |
| 959.5, -34.3 | 0/3 | 3/3 | **0/3** |
| 1117.1, -118.7 | 3/3 | 3/3 | **3/3** |
| 753.8, 227.3 | 0/3 | 3/3 | **3/3** |
| **Total** | **18/24** | **9/24** | **21/24** |

Only **(753.8, 227.3) mm** changed selection. Its alternative had a supported
**+18.1 mm** predicted margin; the baseline forecast stopped at possible bucket
contact. The alternative captured **3/3**, while the unchanged baseline captured
**0/3**. Selected board center **(537.550, −71.635, 524.582) mm**, tilt
**12.096°**, drop gap **155.046 mm**, recorded initial ball-center height
**717.129 mm**. Exact settings for every lane are in [summary.json](summary.json).

**(959.5, −34.3) mm** remains a selection failure: the expanded command captured
**3/3**, but both forecasts were incomplete, so the revised rule retained the
baseline miss. This position already has a demonstrated shot; choosing it
without relying on its recorded outcome remains unresolved.

## Evidence and limits

All **90 native releases at 64 substeps** completed: 72 comparison drops plus
18 standard controls. Every control matched its expected outcome; there were
**zero invalid-physics results**. Independent preflight/final audits passed
**2,584 / 17,410 checks**, including exact source commands, copied pose/path
proofs, unchanged forecasts and scalar re-scoring of every recorded flight.
Exclusive 4090 time was **408.76 seconds**. The 4070 and Isaac were untouched.

Capture still requires the first confirmed rebound on the board, whole-ball
entry and one continuous second inside. Later board, table, robot and bucket
rebounds remain allowed. Arms were held at checked endpoints: moving-arm
control, perception and hardware were not tested. No retraining, service restart
or live-planner promotion occurred.

These eight positions were selected from earlier changed outcomes. The original
fresh-position comparison remains **41/50 current versus 39/50 expanded**;
**7/8 here does not replace that benchmark**. Next, test the frozen revised rule
on fresh positions before changing the interactive planner. Separately improve
selection where both forecasts are incomplete. Keep the current live default.

## Reproduction and provenance

Frozen computational producer: `f9f5fb830bca5e4567c399693800bb3944124b3a`.
[Protocol](../../sircus/mjlab/UNCERTAIN_FLIGHT_STUDY.md),
[exact settings and sanitized evidence identities](summary.json), and
[draft PR #180](https://github.com/kadiru/sircus/pull/180), stacked on #179.
Results are published at **`#uncertainFlight`** and were visually verified.
All older report fields and **17 videos** remain intact; the running service
and live planner are unchanged. Publication used the same frozen source.
Raw traces, host paths and runtime calibration stay outside Git.

Validation passed **70 focused Python tests**, **11 JavaScript tests**, and
the producer commit's GitHub CI. The publication receipt SHA-256 is
`d6e9e43de9d0b076e5802ff6374a97aa1126ef3a5f47fdd3d472d35e958d2545`.

- Final report SHA-256: `0898bd9c4fdc962122b8a61062f665302f393205ac641fe11955a4f2b735e182`
- Independent audit SHA-256: `0e45fff4da1b7d061b7bdf2a77aded56528b81a3e9952cc6238fca49865eb4a2`
- Evidence manifest SHA-256: `9bef56ae5ed70dd7025f014cc45f77fbdb6ece803ff5dbc007ed342afa3a8d2d`
- Frozen selection SHA-256: `845e2d81d16596351c3c30687d0cc7e6109d444db9459980230c4920c61451af`
