# Measured arm-motion replay

The optional driven mode tests the selected shot after both simulated arms move to it. It is separate from the older endpoint-held mode, which remains a fallback. The ball is carried kinematically before release: this does not test grasping, pickup or physical hardware.

## Operator flow

1. Drag the bucket and press **Plan shot**. Inspect both planned endpoints.
2. If the server advertises it, choose **Drive checked paths, settle, then drop** under **Simulated arm motion**.
3. Press **Run one drop** once. Both simulated arms follow their checked paths. Release requires the motion and settling checks to pass.
4. Replay the measured sequence in the viewer. The phase label identifies approach, settling and flight. Use the **Release ball** jump button to skip the synchronized wait, or jump to other measured phase boundaries, then press Replay. No measurements are cropped. Full-motion playback starts at 4×; choose 1× for detail or 10× to traverse long paths. The timeline and speed control affect playback only, never the simulation timestep or evidence.
5. A **Not released** outcome means the simulator withheld the ball. Inspect the reason and final settling errors. It is not a flight miss or capture.

Choosing **Hold checked endpoints · fallback** runs the older endpoint-held behavior on the same planned shot. A new bucket position still requires a new plan. Selecting a motion mode never starts a drop.

## Recorded comparison

The **Can the same shots work after both arms actually move?** panel at `#drivenMotionComparison` compares the same ten positions and exact selected shot settings in held and driven modes at 64 substeps. Counts are derived from twenty paired result rows. Withheld releases remain failures in the ten-position denominator. The previous 9/10 interactive acceptance remains historical evidence; it is not rewritten as a motion result.

Each **Replay full motion** button fetches only its selected recording, verifies its SHA-256 and result identity, then loads existing measured samples into the viewer without sending a plan or drop request. Large motion frames are excluded from the five-second status poll. Changing the scene or choosing another recording cancels a pending load. The viewer follows the last recorded sample at or before the playback time; it does not generate an arm path from the final pose. Simplified arm meshes represent measured native link positions. Joint/tool errors are shown with explicit units when available. The wait after planned arrival includes any synchronization with slower cells in a batch; it is not a measurement of controller settling time alone.

## API contract

A compatible server advertises `motion_modes: ["held", "driven"]` and `default_motion_mode`. An explicit drop sends `{ "motion_mode": "driven" }` or `held`. Legacy servers receive the original empty drop body. Unknown or unadvertised modes cannot be selected.

A result can include `motion_trace`:

```json
{
  "version": "sircus-driven-motion-trace-v1",
  "released": true,
  "release_time": 3.5,
  "reason": null,
  "frames": [
    {
      "time": 0.0,
      "phase": "approach",
      "q10": [0, 0, 0, 0, 0, 0],
      "q14": [0, 0, 0, 0, 0, 0],
      "link_positions10": [[0, 0, 0], [0, 0, 0.2]],
      "link_positions14": [[1.3, 0, 0], [1.3, 0, 0.2]],
      "board_center_m": [0.6, 0, 0.4],
      "board_quaternion_wxyz": [1, 0, 0, 0],
      "ball": [0.6, 0, 0.7]
    }
  ]
}
```

The example illustrates field names, not valid simulation evidence. A valid trace needs at least two strictly increasing finite samples, consistent vector dimensions and unit board quaternions. A released trace needs `release_time` within the recorded interval. A withheld release uses `released: false`, `release_time: null`, and cannot claim capture. Malformed full-motion data is not replaced with invented motion.

Optional result measurements: `approach_duration_s`, `settling_duration_s`, and `settle_gate` containing `joint_error_rad`, `joint_velocity_rad_s`, `board_position_error_m`, `board_rotation_error_rad`, `dropper_position_error_m`, `dropper_rotation_error_rad`.

The additive report key `driven_motion_comparison` uses version `sircus-driven-motion-comparison-display-v1`. It requires `status: completed`, `audit_status: passed`, `positions: 10`, `physics_substeps: 64`, `training_performed: false`, a positive `checks_count`, and report/audit/positions/source SHA-256 provenance. Its twenty `results` rows each contain `case`, `mode` (`held` or `driven`), `bucket_xy_m`, `shot_sha256`, `capture`, `released`, `retention_s`, `outcome`, and `duration_s`. Optional `reason` and compact motion timing/error fields provide details without loading frames. Production rows use `replay_url: "/api/driven-replays/01-driven"` and `replay_sha256` for the exact JSON file bytes. The local endpoint must return that file without reserializing it. A native inline `replay` result remains supported for compatibility. Only explicit clicks fetch replay files; the loader validates the checksum, exact target, capture outcome, 64 substeps, final status, and measured trace before display. Files larger than 64 MiB or redirects are refused. Pairing requires identical bucket coordinates and shot hashes across modes.

## Validation

Run `node --test sircus/mjlab/tests/test_driven_motion_ui.mjs` for trace, API opt-in, paired-report and replay tests. Run `node --test sircus/mjlab/tests/test_*ui.mjs` to verify historical interface compatibility. These tests validate the viewer contract; native dynamics, release gates, evidence audits and visual browser validation are separate checks.
