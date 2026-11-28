# Checked-shot preservation study

**Decision: keep the current interactive planner.** The fallback recovers
checked setups, but the expanded planner's other choices reduce captures.

| 50 fresh positions, one attempt each | Current | Expanded + fallback |
| --- | ---: | ---: |
| Captures retained for one second | 47/50 (94%) | 40/50 (80%) |
| Setup declines | 0 | 0 |
| Released misses | 3 | 10 |
| Invalid physics | 0 | 0 |
| Mean full request | 13.293 s | 18.196 s |
| Median full request | 6.897 s | 16.758 s |

Both captured 39 positions; expanded + fallback gained one and lost eight.
It used the current checked shot at nine positions, eight of which captured.
Each fallback outcome matched its independently simulated current counterpart.
The combined method uses two concurrent CPU planning lanes; current timings
come from its shared lane. This is not an equal-CPU-cost comparison.

On the separate nine-position development retest, eight positions had checked
setups: six captured 3/3, two missed 3/3. The remaining current-planner call
timed out before producing a complete checked shot, leaving no fallback.
Both methods captured 18/27 requested repeat slots. No-release slots count
as failed attempts. All original recipes and evidence remain intact.

Across both cohorts, all **184 native releases** (148 evaluation +36 controls)
completed. All controls passed. Independent development/fresh audits passed
**47,456 / 189,878 checks**. Total 4090 execution lease was **844.576 seconds**,
with **30.058 seconds** of queue wait. No 4070/Isaac changes or service restarts.

The live **`#preservedShot`** panel shows the diagnosis, repeats, fresh results
and timings. It was browser-verified, with all 17 existing videos preserved.
The UI source is `5602267fc27a8c3e268dfb9d31e7ddb8c518d90a`;
[draft PR #170](https://github.com/kadiru/sircus/pull/170) remains unmerged.

This folder contains sanitized summaries only. Raw simulated trajectories,
prepared arm/path proofs, native command receipts and runtime configurations
remain in the Ubuntu experiment archives and are not committed to Git.

`diagnosis.json` summarizes the nine setup declines in the independently
audited `approach-comparison-v3` experiment. It preserves original case IDs,
bucket coordinates, checked-candidate counts, rejection reasons, and the
rank of the current planner's chosen geometry in the expanded candidate menu.
The parent audit and evidence-manifest hashes identify the source evidence.

The experiment protocol is in
[MJLAB_PRESERVED_SHOT.md](../../docs/MJLAB_PRESERVED_SHOT.md). Development
repeats and fresh first-drop evaluation must be reported separately. No model
is trained by this study, and the live planner is not automatically changed.

## Reproduction

The frozen computational producer is
`c4ddbc1bae31c735ac6b813620db2f8946e4bf0f`. Use
`python -m sircus.mjlab.preserved_shot_study --help` for the complete CLI.
It requires the same audited models, library, calibration/control baseline,
assets and history roots as the preceding approach comparison, plus
`--comparison-study` and `--comparison-audit` pointing to its completed v3
evidence. These host-specific inputs are intentionally not committed.

Run stages `freeze`, `prepare`, `preflight`, `run`, `finalize`, then `audit`
with `--cohort development` and a new output directory. Audit/preflight
receipts must be outside that directory. Use `CUDA_VISIBLE_DEVICES=''` for
CPU stages. Only `run` selects the 4090 UUID and acquires the shared GPU lease;
do not select the 4070 or interrupt another GPU owner.

After the development audit passes, use another new directory and
`--cohort fresh --development-study … --development-audit …`, with the same
frozen source and inputs. Run the same six stages. The fresh freeze records
historical exclusions and cannot run before the development study is audited.
No incomplete native run is silently resumed or overwritten.

The UI publisher independently verifies the two audits and evidence bindings
before composing its report. Publishing the report and static panel does not
replace the live planner or restart its service.
