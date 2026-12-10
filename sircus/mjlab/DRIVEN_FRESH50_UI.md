# Fresh-position full-motion results

The additive `#drivenFresh50` panel reports one frozen planner at **50 previously excluded bucket positions**, one planned attempt per position, with **ten unchanged known-success controls** displayed separately. It is not a paired comparison with an earlier planner. All historical panels retain their meanings and results.

## Reading the results

- Capture is reported out of all 50 requested positions. Setup declines, withheld releases, invalid physics and other released misses remain in that denominator.
- Planning time includes all 50 end-to-end CPU planning calls, including declined setups. GPU waiting, arm motion and ball simulation are excluded. Known controls use fixed settings and have no new planning time. The 90th percentile is the 45th sorted observation.
- Every admitted attempt, including misses and blocked releases, has an explicit **Replay full motion** button. It loads and checks the saved response bytes before playback; it never plans or drops a new ball. Setup declines show **No motion recorded**.
- Exact requested geometry and joint values are available beside each recording. Measured phase/release jumps and playback speed come from the existing full-motion viewer.
- Ten known-success controls have their own outcomes and replays. They do not inflate the fresh-position capture rate or affect planning-time averages.

The planner adds three settings confirmed after arm motion to the expanded shot library while retaining the current checked-shot fallback. This is not model retraining. The optional `motion` planner appears only if the backend advertises it; existing `revised`/`held` defaults remain unchanged. Switching planners invalidates the old preview and requires a new explicit plan before dropping.

Capture requires board-first rebound followed by one continuous second of whole-ball retention; later table, robot, rim and board contacts are allowed. Both simulated arms follow checked paths and settle. Carrying the ball before release is idealized, with no simulated grasp, perception or hardware validation.

## Publication and replay contract

Use `report.driven_fresh50` with:

- `version: sircus-driven-fresh50-display-v1`, completed status and passed audit.
- `positions: 50`, `control_positions: 10`, `attempts_per_position: 1`, `physics_substeps: 64`, `planner_id: motion`, `training_performed: false`, `promoted: false`, positive `checks_count`.
- Exactly 60 unique results. Fresh cases are `fresh-01` through `fresh-50`, cohort `fresh`; controls are `01` through `10`, cohort `preservation`. Bucket positions are unique and disjoint across cohorts.
- Each row includes canonical safe `id`, `case`, `cohort`, `bucket_xy_m`, booleans `admitted/released/capture/invalid_physics`, `retention_s`, `outcome`, optional `reason`, and `planning_s` (finite nonnegative for all fresh requests, null for controls).
- Admitted rows include exact `parameters`: board/release centers, board tilt, gap, heading offset, twist, and six joints for each arm. Optional orientation quaternions must be unit quaternions. Declined rows may use `parameters: null`; no guessed pose is required.
- Provenance includes `report_sha256`, `audit_sha256`, `contract_sha256`, `positions_sha256` and `replay_manifest_sha256`. Additional study/source/model/rule hashes are displayed when present.

Each admitted row provides a lazy `/api/driven-fresh50-replays/<id>` URL and exact-byte SHA256. Manifest version is `sircus-driven-fresh50-replay-manifest-v1`; the optional server flag is `--fresh50-replays PATH`. IDs use `^[a-z0-9][a-z0-9-]{0,79}$`. The read-only route checks manifest identity, path containment and file hash. The browser additionally verifies target, outcome, native64 provenance and measured motion before playback. Large recordings never enter the polled report.

## Verification

```sh
node --test sircus/mjlab/tests/test_driven_fresh50_ui.mjs sircus/mjlab/tests/test_driven_motion_ui.mjs sircus/mjlab/tests/test_revised_interactive_ui.mjs
python3 -m unittest sircus.mjlab.tests.test_driven_fresh50_replay sircus.mjlab.tests.test_interactive_driven_server
```

These are synthetic UI/protocol checks. Actual study data, replay bytes, native audits and browser behavior are verified separately before publication. Preserve all previous report fields and the 17 embedded video entries when composing the deployed interface.
