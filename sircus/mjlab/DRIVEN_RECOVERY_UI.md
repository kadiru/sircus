# Driven-shot recovery results

The additive `#drivenRecovery` panel explains the search at two previously inspected targets: case 04 and case 06, where the held-endpoint shots captured but actual arm motion did not. It reads audited results; it does not launch trials, train a policy or promote a planner.

## Reading the panel

1. **Two target positions.** Initial unchanged-original results, new-setting search, fresh repeats of corrected settings, and fresh unchanged-original controls have separate columns. Setup declines and withheld releases stay in the requested-attempt denominators.
2. **Each selected setting.** Fresh repeats are grouped by the exact successful search setting. Only three captures from three distinct fresh repeats qualify as a completed three-repeat success. Discovery captures are not counted as repeat evidence. Prominent before/after buttons replay the first fresh original control and first fresh corrected repeat, with observed outcomes beside them. They never substitute a favorable later repeat or start simulation; all other recordings remain in the complete request table.
3. **Seven previous successes.** Preservation checks are displayed separately by stage. Seven initial checks plus seven fresh checks mean fourteen drops at seven positions, not fourteen new targets. An additional unchanged case-10 control is labeled as the known miss, outside the two correction targets.
4. **Every request.** Expand the complete table to see setup declines, withheld releases, invalid physics, misses and captures. Expand a setting to inspect its exact requested board/release geometry, tilt, gap, heading/twist and available joint/quaternion values. JSON fields retain their recorded precision and named units; the compact overview is rounded.
5. **Measured playback.** A replay button loads only that audited recording, verifies its checksum and result identity, then uses the existing full-motion viewer. Phase and release jump buttons skip waiting without deleting evidence. Playback speed changes display timing, not simulation timing. Requested setup values remain distinct from measured motion.

Capture still requires the first rebound on the board and one continuous second of whole-ball retention. Later table, rim, board and robot contacts are permitted. The carried ball is idealized before release; pickup/grasping, perception and hardware are not tested. Historical 9/10 held versus 7/10 driven results are unchanged.

## Display contract

Use the additive `report.driven_recovery` key with:

- `version: sircus-driven-recovery-display-v1`, `status: completed`, `audit_status: passed`.
- `phase: search` or `confirmation`, `physics_substeps: 64`, `training_performed: false`, `promoted: false`, and positive `checks_count`.
- `provenance` hashes for `report_sha256`, `audit_sha256`, `contract_sha256` and `replay_manifest_sha256`. A combined confirmation publication preserves the search rows and adds fresh rows; earlier report sections are not rewritten.
- `results` containing every requested trial, including declined settings. Required row fields: unique `id`, `case`, `kind` (`search`, `original`, `preservation`, `confirmation`), `stage`, `repeat`, `admitted`, `released`, `capture`, `invalid_physics`, `retention_s`, `outcome`, `reason`, `bucket_xy_m` and `parameters`.
- Required requested parameters: `board_center_m`, `release_center_m`, `board_tilt_deg`, `drop_gap_m`, `board_heading_offset_deg`, `board_twist_deg`. Optional admitted-pose details: `q10_rad`, `q14_rad`, `board_quaternion_wxyz`, `dropper_quaternion_wxyz`. They can be absent/null for declined settings.
- A corrected `confirmation` row references its captured search setting via `parent_id`, preserves its exact parameters and uses a distinct repeat index from 1 to 3. Original and preservation settings remain unchanged across stages.

The UI derives counts from rows rather than copying summary claims. It never treats missing repeats as failures or invents captures while the audit is pending. Published non-release rows must explicitly report zero retention and no capture.

## Lazy replay endpoint

Recovery recordings use `/api/driven-recovery-replays/<id>`, with IDs matching `^[a-z0-9][a-z0-9-]{0,79}$`, and `replay_sha256` for exact response bytes. Historical `/api/driven-replays/<id>` remains supported. The backend performs an exact manifest lookup; it must not expose arbitrary file paths.

Replay files must carry `status: completed` or `blocked`, matching bucket coordinates/capture, `provenance.substeps: 64`, and the measured `motion_trace` described in [the motion UI guide](DRIVEN_MOTION_UI.md). The loader rejects unsafe paths, redirects, changed bytes, wrong targets, wrong substeps and malformed motion. Large frames are fetched only on an explicit click and never added to the polled summary. Changing the scene or loading another recording cancels stale playback.

## Tests

```sh
node --test sircus/mjlab/tests/test_driven_recovery_ui.mjs \
  sircus/mjlab/tests/test_driven_motion_ui.mjs \
  sircus/mjlab/tests/test_revised_interactive_ui.mjs
```

These tests cover data accounting, exact repeat/control settings, declined and withheld attempts, separation of preservation/known-miss controls, and replay integrity. Native experiment audits and browser verification remain separate.
