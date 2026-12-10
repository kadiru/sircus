# Last moving-arm target — December 9, 2026

**The last known target now captures 3/3 fresh repeats.** At bucket **(1164.8, 134.2) mm**, called **Case 10**, a changed board-arm configuration and 6° aiming offset produced an independently audited **board → table → rim → bucket capture**, followed by three exact fresh table-assisted captures. The unchanged original stayed **0/3**, and the nine preservation controls captured **9/9**. The whole ball remained inside for one continuous second. These are corrected recipes at known positions, not a new policy/generalization result.

Both simulated arms moved along their checked paths and settled before release. The other nine positions retain their exact successful settings: seven original shots plus the previously confirmed corrections at Cases 04 and 06. Every search pass repeated those nine controls; all **36/36 captured**. Including final confirmation, preservation is **45/45**, and the unchanged Case 10 shot remains **0/7**.

| Search pass | New drops | New captures | Original | Preserved | Audit checks |
|---|---:|---:|---:|---:|---:|
| Tilt, drop gap and heading | 18 | 0 | 0/1 | 9/9 | 42,408 |
| Board placement, twist and joint seeds | 11 | 0 | 0/1 | 9/9 | 30,109 |
| Alternative elbow configurations | 22 | 0 | 0/1 | 9/9 | 46,797 |
| Heading 4°, 5°, 5.5°, 6° | 4 | 1 | 0/1 | 9/9 | 19,042 |

The four passes contain **95 native releases: 55 new shots and 40 unchanged controls**, with 37 captures in total and **138,356 independent audit checks**. Eleven additional second-pass requests were declined before release. No admitted release was blocked or classified as invalid physics. Previous failures remain in the evidence and the ordered UI export.

CPU preparation is a separate count. The alternative-elbow pass examined 27 requested Cartesian configurations and admitted 96 joint/path branches; 22 branches were selected for native drops. The other 74 were not dropped. Its 48-proposal CPU predecessor is preserved as seed-source evidence. Multiple branches may place the elbow almost identically; these are not 96 distinct successful postures. Approximate flight predictions ranked candidates but never counted as capture observations.

The capturing request is **`multi10-aim-p6d0-b0`**:

| Requested parameter | Value |
|---|---:|
| Board-center X, Y | 610.242, −126.791 mm |
| Board-center height | 466.158 mm |
| Board tilt | 18.857° |
| Vertical drop gap | 214.983 mm |
| Ball release-center height | 718.641 mm |
| Heading offset from bucket-facing direction | 6° |
| Board in-plane twist | 8.162° |

The exact higher-elbow seed, `multi10-local-hp20-tp0-gp20-b1`, supplied the starting joint configuration; the changed aim received fresh IK, endpoint and complete approach-path checks. Height is 20 mm and drop gap 20 mm above the original shot; tilt is unchanged. The other tested headings still missed. This was a targeted combination of pose and aim changes, not an isolated causal test of one joint.

Fresh confirmation completed **three exact winner repeats (3/3), three unchanged-original repeats (0/3), and nine preservation shots (9/9)**. All 15 attempts released; its **21,599 independent checks** passed. The full study contains **110 native releases, 49 captures and 159,955 audit checks**, including controls; eleven additional setup declines give 121 requested trials. No blocked or invalid-physics releases occurred.

The corrected first-repeat snapshot is **10/10 versus 9/10** for the previous recipes, sharing the same nine preservation controls. All ten inspected positions now have demonstrated moving-arm captures. This is not two independent fresh-position batches or evidence that the planner solves arbitrary bucket placements. No model or live planner was promoted.

The unchanged **64-substep** scorer requires board-first rebound and one second of whole-ball retention; later table, robot, rim and repeated board contacts are allowed. The ball is carried through an idealized attachment; grasp acquisition, perception and physical hardware are not tested. Finite measured-path checks do not establish continuous clearance or physical safety. No model was retrained, and original recipes, the Revised planner and held-execution defaults remain unchanged. Only the 4090 executes these drops; the 4070 and Isaac are outside the experiment's scope.

- [Exact settings, per-pass results and evidence identities](summary.json)
- [Protocol and reproduction](../../docs/DRIVEN_LAST_MISS_PROTOCOL.md)
- [Ordered publication and CPU import](../../sircus/mjlab/DRIVEN_LAST_MISS_PUBLICATION.md)
- [Previous two-target recovery](../mjlab-driven-recovery-20261209/README.md)
- [Draft PR #185](https://github.com/kadiru/sircus/pull/185), stacked on #184.

Per-pass computational producers and runtime source-manifest hashes are recorded in the summary. Raw observations, generated configuration, host calibration and collision assets remain outside Git. This directory contains derived scalar results only.

The complete four-search and confirmation history is **live and browser-verified at `#drivenLastMiss`**: 121 result rows and 110 measured replays. **Replay original miss** and **Replay corrected shot** open the first fresh repeats; corrected playback shows measured motion phases, native64 and one-second capture. No browser console errors were observed. All 42 historical report fields and 17 videos remain, with **held execution and Revised planner defaults unchanged**. Caption-only UI source: `d87cc8513bdf6759da5ff8e8a0bd6387ca5e7195`. Publication does not promote a new planner or run another drop.
