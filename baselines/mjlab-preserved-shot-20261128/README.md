# Checked-shot preservation study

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
