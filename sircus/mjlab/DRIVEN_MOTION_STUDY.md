# Checked-path motion comparison

This tests a missing part of the simulation: can both arms actually move from the shared home configuration to a previously selected shot, settle, and still capture the ball? The earlier tests held the joints at their final values during flight. No model is trained in this experiment.

## Matched inputs and scoring

Use the exact ten revised-planner requests from the December 9 interactive acceptance, including their bucket positions, joint branches, board placement, heading, tilt and release gap. Authenticate the request, recursive IK/path proofs, home, scene and calibration before extraction. Do not plan a different shot or substitute a shorter joint path. Preserve the historical 9/10 result separately.

Run ten new held-endpoint controls and ten driven attempts. All ten positions remain in each denominator, including a blocked release. Both modes use the existing native MuJoCo Warp contact model, 64 physics substeps per 240 Hz control interval, and four seconds of flight. Capture requires a first rebound on the board, whole-ball entry and one continuous second retained. Later board, table, rim or robot contacts remain allowed.

## Motion and release

- Initialize both arms once at the authenticated home. Follow the exact serialized path segments with position actuators; never overwrite arm joint position or velocity during motion or flight.
- Cubic interpolation stays on each checked segment and caps commanded joint speed at **0.30 rad/s**. No modulo-angle shortcut or simultaneous-arm shortcut is introduced.
- The ball follows the measured dropper flange through an explicitly idealized attachment. Pickup, finger closure and grasp stability are not simulated. Release removes this attachment with zero prescribed initial ball velocity.
- Require **0.25 continuous seconds** with joint error ≤0.0035 rad, joint speed ≤0.01 rad/s, both tool position errors ≤2 mm, and both orientation errors ≤0.5°. Allow at most three additional seconds after the longest path finishes. Batched cells wait for the slowest path; that wait is reported separately from the commanded approach duration.
- Native enabled collision pairs are checked every substep before release. A separate CPU check uses recorded joint and carried-ball states, includes nonadjacent same-arm pairs, and blocks penetration or unresolved geometry. It samples at phase boundaries and at most 0.5° cumulative joint variation between checks. This is finite sampled verification, not a continuous collision guarantee. The original desired-path certificate retains its 5 mm margin; the actual-path check requires nonpenetration.
- Refuse release if any check fails. Retain its measured motion and rejection reason; do not call it a flight miss or a capture.

The two modes keep their observed runtime options and compiled collision geometry. Their shared physics/scoring source hashes must match. Save 240 Hz commanded/measured joint and tool traces, plus dense native flight/contact observations. An independent reader reconstructs commands, checks settling and release identities, and recomputes capture with the separate scoring oracle.

## Reproduction

Use the pinned Ubuntu mjlab environment and the 4090 UUID. CPU preparation and auditing require `CUDA_VISIBLE_DEVICES=''`; only the native worker selects the 4090. Both native phases acquire the existing shared GPU lease and never stop another workload. Robot assets are read-only inputs; Isaac and the 4070 are not altered.

```sh
python -m sircus.mjlab.driven_path_protocol \
  --acceptance <prior-interactive-acceptance> \
  --evidence-root <prior-prepared-shot-evidence> \
  --output <new-study>

python -m sircus.mjlab.driven_motion_study --output <new-study> --phase driven
python -m sircus.mjlab.driven_motion_study --output <new-study> --phase held
python -m sircus.mjlab.driven_motion_study --output <new-study> --phase audit
python -m sircus.mjlab.driven_motion_study --output <new-study> --phase display \
  --acceptance <prior-interactive-acceptance> --display <publication>/comparison.json
```

Execution refuses to overwrite a method directory. Keep development smoke tests separate. Publication verifies saved evidence before creating a compact comparison and individually hashed replay files. Merge the new comparison key into the existing display; preserve all historical panels and videos. Start the simulation-only `interactive_driven_server` with the previous audited planner arguments plus `--motion-replays <publication>/motion-replays`. See [UI guide](DRIVEN_MOTION_UI.md).

This is a ten-position integration test using previously inspected positions. It is not a new generalization benchmark, a grasping test, perception validation or physical-robot validation.
