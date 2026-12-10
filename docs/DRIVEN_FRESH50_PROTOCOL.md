# Frozen full-motion evaluation at 50 new bucket positions

This is a planner evaluation, not another training run. The selected planner keeps
its previous checked baseline fallback and adds the three settings that already
passed fresh moving-arm confirmation at development positions 04, 06 and 10.
The learned checkpoints, physics, rewards and previous menus remain unchanged.

## Frozen before planning and simulation

`driven_fresh50_study --phase freeze` authenticates the previous confirmation,
model/input files and source hashes. It writes `study.json`, `positions.json`,
`history.json` and a copy of the existing simulation launch arguments. No flight
or IK outcome is used to choose the test coordinates.

The deterministic seed is **2026120917**. The existing geometry sampler places
two points inside each of the 24 rectangles between the canonical grid points,
then two near the fixed robot bases: 50 positions total. It checks that the
bucket footprint stays on the tabletop, avoids conservative fixed-base bounds,
and is at least 5 mm from known coordinates, the canonical grid, the ten controls
and other new test positions. This tests the established grid extent, not every
possible tabletop point. The 5 mm criterion defines coordinate novelty; it is
not a robustness or perturbation qualification.

Coordinate discovery reads selected JSON metadata and streamed JSONL from all
three archived data roots. It imports previous exclusion closures, including
`excluded_coordinates_m`. Dense trajectory/video/cache directories are excluded;
oversized dense reports are listed as skipped. Oversized contracts/layouts and
exceeded global discovery budgets fail closed. The inventory allows at most
50,000 files, 8 GiB of selected metadata, and 128 MiB per JSON document. Exact
SHA256 duplicates are parsed once while every archived path/hash is retained.
JSONL is read line by line; duplicate JSONL payloads only require a streaming hash. `history.json` lists every read
file/hash and every size-based skip, so freshness is limited to that inventory.

## Exactly one decision and at most one drop at each new position

`--phase prepare` constructs persistent CPU planner workers once, then invokes
the frozen planner once per position. Its existing finite candidate search and
baseline fallback run inside that decision. A checked endpoint and complete
home-to-endpoint approach path are independently authenticated before selection
is sealed. Planning wall time includes the full CPU call and declined attempts,
but excludes GPU waiting and simulation.

Each call gets a start marker before it runs. Only completed receipts can be
resumed. A partial call stops for review; it is never silently retried. All 50
selected shots or explicit setup declines are sealed in `contract.json` before
any native drop runs. No outcomes from the 50 can change another selection.

Ten unchanged successful recipes are copied from the most recent audited
confirmation: cases 01–09 and the first successful fresh replicate of case 10.
They bypass planning and are a separate preservation denominator.

## Native execution and independent verification

`--phase run` uses the existing 4090-only cooperative GPU lease and batches of at
most 32 worlds. It never starts a process on the 4070 or changes Isaac services.
All admitted new shots and ten controls receive actual position-actuator motion
along their checked joint paths, an actual-state settling gate, a measured
geometric path audit, then release and four seconds of flight. The ball is
carried by the existing idealized grasp until release. Arm joints are not
kinematically overwritten during movement. The native contact parameters,
64 substeps, motion timing and release tolerances are unchanged.

Partial native batches also stop for review instead of silently rerunning a
first attempt. Original requests retain their authenticated IDs; separate slot
IDs identify fresh positions and preservation worlds.

`--phase audit` verifies all source/input identities, regenerates the frozen
position sample, re-extracts every new checked path, and independently audits
measured arm motion and native flight. A capture requires the first bounce on
the bouncer board and the whole ball remaining inside the bucket for one second.
Later table, robot, rim or additional board bounces remain allowed.

All 50 positions remain in the first-drop denominator, including setup declines,
blocked releases, flight misses and invalid physics. The ten known controls are
reported separately. Planning statistics cover all 50 CPU decisions; p90 is the
45th sorted observation (nearest rank). There is no post-outcome search or retry,
noise qualification, retraining, perception input or automatic live promotion.

## Reproduction phases

Use the pinned producer checkout, existing assets, authenticated model/history
paths, and the exact frozen files. Run CPU phases with `CUDA_VISIBLE_DEVICES=''`.

```text
python -m sircus.mjlab.driven_fresh50_study --phase freeze --output STUDY \
  --command EXISTING_COMMAND_JSON --recovery-confirmation RECOVERY_CONFIRMATION \
  --last-confirmation LAST_CONFIRMATION --history-root HISTORY_A \
  --history-root HISTORY_B --history-root HISTORY_C
python -m sircus.mjlab.driven_fresh50_study --phase prepare --output STUDY
# CUDA_VISIBLE_DEVICES must equal the RTX 4090 UUID for this phase only.
python -m sircus.mjlab.driven_fresh50_study --phase run --output STUDY --batch-size 32
python -m sircus.mjlab.driven_fresh50_study --phase audit --output STUDY
python -m sircus.mjlab.driven_fresh50_study --phase export --output STUDY --display DISPLAY_JSON
```

Export creates a compact audited display and separately hash-bound lazy replay
files. Each replay shows recorded actuator motion and flight. Raw arrays,
requests, proof closures and runtime configs stay outside Git; sanitized results
and reproduction instructions can be committed after the evaluation.
