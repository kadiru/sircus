# Learn to choose among checked shots

The preceding comparison found a setup at all 50 fresh positions, but the
current planner captured 47 and expanded search with fallback captured 40.
This experiment isolates a new selection model, keeping the original candidate
menu, pre-IK ordering, arm/path checks and 30-second preparation rule unchanged.

## Training

Use the authenticated, deduplicated native64 library and its existing
bucket-disjoint TRAIN/validation assignments. Only valid, released shots train
this model. Invalid physics, unexecuted candidates and setup refusals are not
capture-negative examples. Repeats of one exact command contribute one example
whose target is its observed capture fraction. Each bucket receives equal total
training weight.

The input is the proposed shot geometry, the **actual solved arm joint angles**
used as pre-release setpoints, and a recomputed analytic flight forecast. The
forecast uses the same compiled geometry and coefficients as the current
planner. Observed trajectories, contacts and retention supply labels/evidence
only; they cannot become inference features. A small supervised neural network
predicts capture probability conditional on the already admitted setup.

Fit CPU-only with fixed initialization and Adam. Choose among declared epoch
checkpoints using position-balanced validation loss, then freeze the weights.
The 4090 is reserved for native physics evaluation; there is no PPO update.

The architecture is 77 inputs → 64 → 32 → one capture probability, with ReLU
hidden layers. Adam uses learning rate 0.003 and weight decay 0.0001. Evaluate
epochs 100, 250 and 500 and choose the lowest validation binary cross-entropy
(earlier wins a tie). Initialization seed is 2026112801. A constant prediction
from the position-balanced training capture fraction is the validation baseline.
This learns a ranking of checked proposals; it does not directly predict arm
motor commands or add candidates to a single-shot pool.

## Reproduction stages

Use the repository's pinned mjlab environment and read-only assets. The
`postik_ranker_data` CLI requires the authenticated expanded library and the
preceding audited current-planner study; it computes forecasts with four
low-priority CPU workers and writes a fresh dataset directory. Its manifests
bind original labels, exact settings, held joint commands and historical splits.

Run `postik_ranker_study` stages in order: `fit`, `freeze`, `prepare`,
`preflight`, `run`, `finalize`, `audit`. Every non-native stage has
`CUDA_VISIBLE_DEVICES=''`; only `run` uses the RTX 4090 UUID and shared GPU
lease. Keep the producer checkout immutable after fitting. The CLI's `--help`
lists the explicit source-study/audit, native-reference, library, dataset,
fit-directory, history-root, output and lease inputs. Use fresh output paths;
partial preparation or native execution is never silently overwritten.

`postik_ranker_publish` can add progress to a display report. A final
comparison requires the separate passed audit and unchanged evidence hashes.

## Matched test

Sample 50 fresh bucket positions at least 5 mm from all inventoried historical,
training, validation and prior-test positions. Freeze these before preparation
and before any test outcome exists.

For each target, prepare the current planner once. Retain its original checked
choice and all admitted candidates in its accepted, pre-deadline evidence.
The new model ranks this **same checked pool** without another IK solve or
additional candidate search. A tie retains the original choice. Every chosen
command keeps its exact joint and path proofs; unavailable setups remain
declines for both methods. Record pool size, changes of choice and incremental
ranking time. Many early-return pools may contain only one shot.

Each frozen method receives one native drop per target at 64 substeps, with
arms held at checked endpoints. Shared preparation plus incremental ranking
time is reported explicitly; it is not an independent end-to-end speed test.
Nine matched controls before and nine after the evaluation must pass.
Independent audits verify feature isolation, split separation, command/proof
bindings, the frozen candidate pool, native trajectories and final accounting.

Version-4 success is unchanged: first rebound on the board, then whole-ball
entry and one continuous second inside. Later table, rim, robot and other
rebounds are allowed. Partial exit resets retention; invalid physics fails.

## Boundaries

The experiment is opt-in and does not promote a model to the live interface.
No existing service is restarted. The 4070 workload and Isaac setup stay
untouched. Source is synchronized through a separate task branch; raw evidence,
models, logs and host configuration stay outside Git. Any UI publication is
additive and follows successful independent audit.

Native execution waits for the shared 4090 lease and is capped at one GPU-hour.
The maximum evaluation is 100 attempted test slots plus 18 controls. A partial
native run is preserved and is never silently restarted.
