# Why confirmed settings changed eight outcomes

This is a CPU-only examination of the completed confirmed-setting comparison:
current planner 41/50 captures, expanded library 39/50. It selects all eight
positions whose recorded outcomes differed (five losses, three gains), and
inspects both saved native64 flights at each position. It adds no simulation
steps, training, new captures or live planner changes.

The diagnosis authenticates the parent report/audit, choices frozen before
execution, scene/assets, checkpoint, command packets, native trace hashes and
column identities. The independent version-four scorer rechecks each flight.
It reports exact shot settings, candidate rank/completion, forecast values,
measured contact intervals, incoming/outgoing velocities, and rim crossings.
Robot link names are CPU geometric inference, separate from measured contact
categories. A rim crossing after a bucket collision does not identify the
initial cause of a miss.

The expanded menu still contains the old candidates. The full ranked menu and
the prepared/checked prefix are different records; the diagnosis distinguishes
them. Neural candidate checks and additional arm-branch proposals are also
counted separately. A source setting's observed route is preserved even when
its original intended route was different.

Run in the pinned Ubuntu mjlab Python environment, with GPU access disabled:

```bash
CUDA_VISIBLE_DEVICES='' python -m sircus.mjlab.confirmed_seed_diagnosis \
  --study "$SIRCUS_SOURCE_STUDY" --audit "$SIRCUS_SOURCE_AUDIT" \
  --assets "$SIRCUS_SCENE_ASSETS" --output "$SIRCUS_NEW_DIAGNOSIS_JSON"
CUDA_VISIBLE_DEVICES='' python -m sircus.mjlab.confirmed_seed_diagnosis_publish \
  --study "$SIRCUS_SOURCE_STUDY" --audit "$SIRCUS_SOURCE_AUDIT" \
  --assets "$SIRCUS_SCENE_ASSETS" --diagnosis "$SIRCUS_NEW_DIAGNOSIS_JSON" \
  --output "$SIRCUS_NEW_DISPLAY_JSON"
```

The display composer independently recomputes the full diagnosis and rejects
any changed finding, sample or outcome. The UI plots at most 240 exact saved
ball-center states per flight; connecting lines guide the eye and do not
simulate missing motion. All board-contact intervals and the first interval
for each other category enter the compact display. Full events and traces
remain in the immutable local evidence, outside Git.

Publish only the additive `confirmed_seed_diagnosis` report field and
`#confirmedSeedDiagnosis` panel, preserving historical content and video bytes.
UI controls do not plan, release, retrain or promote a planner. Any correction
suggested by the diagnosis needs a separate controlled test before adoption.
