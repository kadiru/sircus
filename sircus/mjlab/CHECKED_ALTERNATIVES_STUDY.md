# Do the six shared misses contain an overlooked successful shot?

The frozen comparison in `postik-ranker-v1` captured at 43/50 positions with
current selection and 44/50 with learned selection. Both missed the same six.
This follow-up exhaustively replays their saved, already checked candidates.
It is a development diagnosis, not another unseen-position policy score.

## Fixed experiment

- Authenticate the complete parent study with its passed independent audit.
- Derive the six targets from its shared misses; retain every physically
  distinct candidate in each parent's admitted pool. Counts are 1, 7, 12,
  3, 9 and 7: **39 settings** including the previously selected choices.
- Preserve exact bucket positions, shot geometry, solved joint commands and
  original pose/path proof bytes. No IK, candidate generation, model fitting,
  planner promotion or shot adjustment occurs.
- Freeze all settings and three repeats per setting before running. Execute
  **117 diagnostic releases plus 18 matched controls**, at 64 substeps on the
  4090. Batch compatible requests into up to 32 independent simulation worlds.
- Use the unchanged version-4 scorer: first rebound on the board, whole-ball
  entry and continuous one-second retention. Later table, rim, robot and other
  rebounds remain allowed. Invalid physics never counts as a capture.
- Independently verify every replay against its original command/proofs and
  recompute scores from saved dense traces before publishing final results.

## Interpretation

If an unselected setting captures, selection has an opportunity to improve.
Report observed capture counts and **3/3 settings** separately; a single capture
is not proof of repeatability. If only the formerly selected shot now captures,
report a repeatability discrepancy, not a selection improvement. If no saved
setting captures, new configurations are needed within this tested menu; that
is not evidence the bucket position is physically impossible.

Keep the original 43/50 and 44/50 scores unchanged. These six positions were
selected after inspecting failures and may only become development data.
The current interactive planner and its trained models remain unchanged.

## Reproduction

Use the pinned mjlab environment and frozen source. Run
`python -m sircus.mjlab.checked_alternatives_study --help` for explicit paths.
The parent is the audited `postik-ranker-v1` archive; native controls/reference,
assets and GPU lock use the same authenticated inputs as that comparison.
Run stages **freeze → preflight → run → finalize → audit** with a fresh output
folder and separate fresh audit/preflight files. CPU stages hide CUDA; only
`run` selects the 4090 UUID and acquires its shared exclusive lease. Native
execution is capped at one GPU-hour and partial execution is never silently
restarted. Preserve all previous results and successful settings.

Results are added to the read-only `#checkedAlternatives` UI panel only after
independent audit. No service restarts, 4070 workload changes or Isaac changes.
Native arms remain held at checked endpoints; the CPU path proofs are not a
validation of driven-arm motion. No perception or physical hardware claim.
Raw trajectories, model weights, runtime configuration and host paths stay
outside Git; commit only source, protocol and sanitized final summaries.
