# Adjust closest misses and move the board at two remaining targets

The preceding nearby-shot search recovered two of four known failures. At
bucket **(989.9, -45.8) mm** and **(1098.2, -103.1) mm**, all 20 new settings
per target reached checked poses and rebounded from the board, but none fully
entered the bucket. This follow-up changes shot configurations at those two
known development targets; it does not retrain or switch the live planner.

## Starting evidence

Authenticate the complete `nearby-four-v1` archive and its exact audited
`checked-alternatives-v1` and `postik-ranker-v1` parents. Preserve the earlier
54 distinct successful source settings, the 12 newly confirmed settings and
all failed outcomes. For each remaining target, select three valid board-first
misses by their observed closest-opening distance, reserving the nearest
arm-free miss when one exists. A miss is explicitly labeled `observed_miss`,
not a successful teacher or training label.

The arm-free closest miss at the second target is included. Its ball bounced
from the table and contacted the bucket without entering. All subsequent
robot/table rebounds are permitted under the same board-first scoring rule;
arm contact is not automatically rejected as a flight outcome.

## Two bounded search families

1. **Adjust the closest misses:** keep board center fixed; try heading changes
   of −12, −8, −4, 0, +4, +8, +12 degrees, explicitly include zero absolute
   heading, tilt changes of −4, −2, 0, +2, +4 degrees, and gap changes of
   −40, 0, +40, +80 mm. Combine those changes within the existing workspace
   bounds. Do not repeat the exact unchanged command as a new setting.
2. **Try different board placements:** use those misses and four nearby
   successful settings. Keep source board X/Y, translate by half/all of the
   source-to-target bucket displacement, offset X/Y by ±80 mm or diagonal
   ±40 mm, or change board height by ±60 mm. Also test small tilt/gap changes
   (−3 degrees/+40 mm or +3 degrees/−40 mm). Preserve source board twist and
   use its joints only to initialize the new IK solve.

Each changed pose needs new endpoint, clearance and approach proofs. CPU
preparation hides both GPUs and runs two case workers. Each target receives
at most 152 initial full checks plus eight multistart retries, within 900
seconds. The initial order balances the two families and cycles through
source settings. Small single-parameter changes are explicitly reserved before
forecast ranking, including zero absolute heading, +40 mm gap and ±2° tilt
around an arm-free miss when admitted. Forecasts do not prove success or
discard every measurement-directed adjustment. Select at most **32 new admitted settings per target**, ideally 16
per family. Reserve source diversity, prefer distinct geometries, and keep
different admitted arm branches when slots remain. Previously tested exact
physical commands are excluded. Freeze and independently audit the full
schedule before native execution.

## Drops, preservation and audit

All native drops use **64 substeps**. Each valid discovery capture receives
**three fresh unchanged repeats**, excluding the discovery attempt from that
count. Repeat the original current-planner miss three times at each target.
Preserve all **15 confirmed settings** (12 from nearby-four and three earlier
alternatives), three times each. Include 18 matched native controls.

Maximum releases: **64 search + 192 confirmation + 6 original + 45 preservation
+ 18 controls = 325**. Actual confirmations depend on measured discoveries.
The native phase uses only the exclusive 4090 lease, checks for foreign jobs,
and is capped at one GPU-hour; queue waiting is recorded separately. It does
not stop other workloads or change the 4070 or Isaac setup.

Capture remains first measured rebound on the board, whole-ball entry and
one continuous second fully inside. Later table, rim, robot or other rebounds
are allowed; invalid physics never qualifies. Save failed and successful
commands, rejection reasons, exact proofs and dense trajectories. An
independent final audit checks identities, outcomes, repeat eligibility and
controls before results can be published.

Native arms stay at checked endpoints. CPU approach proofs do not establish
driven-arm dynamics, perception or physical robot validation. Existing
successful settings, historical benchmark scores and model weights remain
unchanged. These are fixed development positions, not fresh test data.

## Reproduction and publication

Use `python -m sircus.mjlab.remaining_two_study --help` with the authenticated
source/control archives, pinned environment and scene assets. Stages:
prepare → freeze → independent preflight → native run → independent audit.
Use a fresh output directory; never silently repeat a partially executed
native study. Source and sanitized summaries go to Git, while raw traces,
host paths, generated runtime config and credentials stay outside Git.

The read-only results panel will show each position's checked setups, actual
new drops, discovery captures and separate fresh repeats, split by search
family where useful. No live planner promotion, training or service restart
is part of publishing these results.
