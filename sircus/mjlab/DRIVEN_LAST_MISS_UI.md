# Last unresolved driven-shot position

The additive `#drivenLastMiss` panel reads audited search and repeat evidence for **case 10**, bucket center **(1164.8, 134.2) mm**. It does not train a model, run simulation or change the live planner. Earlier `#drivenRecovery` results retain their original version, meanings and counts.

The panel separates four groups:

- Requested candidate attempts, including setup declines and withheld releases. Different joint seeds can share a Cartesian geometry or converge to the same joint configuration; attempt counts are not counts of distinct settings.
- Fresh three-repeat confirmation of a selected capturing setting, if one exists.
- Unchanged original case-10 controls, shown alongside the correction.
- Nine preservation positions: seven original successful settings and the previously confirmed corrections at cases 04 and 06. Initial and fresh checks are counted separately.

**Replay original miss** and **Replay corrected shot** load the first fresh repeat of each setting through the existing checksum-verified measured-motion viewer. Buttons show observed outcomes and never substitute a later favorable repeat. All other request recordings and exact requested geometry/joints remain available below. Phase/release jumps and playback speed change only presentation of recorded samples.

Capture requires board-first rebound and one continuous second of whole-ball retention. Later table, robot, rim and board contacts are allowed. Arm and ball replay uses measured simulation samples, but carrying the ball before release is idealized; there is no simulated pickup/grasp, perception or hardware validation.

## Publication contract

Use `report.driven_last_miss`, version `sircus-driven-last-miss-display-v1`, `target_cases: ["10"]` and `preservation_cases: ["01","02","03","04","05","06","07","08","09"]`. Other audited fields and row meanings follow [the recovery UI contract](DRIVEN_RECOVERY_UI.md). Original, search and preservation rows appear in stage `search`; any number of audited search passes can be combined with unique pass-prefixed trial IDs. All search attempts and their control drops remain visible, with search-stage counts aggregated. Confirmation publication preserves them and adds stage `confirmation` rows. Without a selected capture, do not invent confirmation rows or claim repeatability.

The renderer shares implementation with the previous panel but uses fixed independent metadata, element attributes and replay namespace. Results are counted from observed rows; strict checks retain exact settings, bucket positions and distinct repeat indices. A successful three-repeat group references its original search row by `parent_id`.

Measured files use `/api/driven-last-miss-replays/<id>`, IDs matching `^[a-z0-9][a-z0-9-]{0,79}$`, and a separate `sircus-driven-last-miss-replay-manifest-v1` manifest. The optional server argument is `--last-miss-replays PATH`. Exact manifest lookup, contained paths and SHA256 verification precede any response. Large replays load only on explicit clicks; the polled summary stays compact.

## Focused checks

```sh
node --test sircus/mjlab/tests/test_driven_last_miss_ui.mjs sircus/mjlab/tests/test_driven_recovery_ui.mjs sircus/mjlab/tests/test_driven_motion_ui.mjs
python3 -m unittest sircus.mjlab.tests.test_driven_last_miss_replay sircus.mjlab.tests.test_interactive_driven_server
```

Production replay validation and browser inspection remain separate from these synthetic UI/protocol tests.
