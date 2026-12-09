# Publishing the complete Case 10 search history

`driven_last_miss_study` exports independently audited moving-arm experiments at
the one known Case 10 position. It does not train or promote a policy. The seven
original successful settings and the proven corrections at 04/06 remain exact
preservation controls in each pass.

Each follow-up contract contains `prior_search`, with the preceding directory
and SHA-256 hashes of its contract, report and audit. Menu names select immutable
preparation rules; old rules remain available to authenticate earlier evidence.
Every pass needs globally unique trial IDs, including its unchanged controls.
Requests and manifests themselves stay unchanged when repeated.

After the current pass is audited, publish it with every earlier search in
**oldest-to-newest order**:

```sh
SIRCUS_PY=/home/kadir/sircus-mjlab/venv/bin/python
SIRCUS_STUDY_ROOT=/media/kadir/backup/sircus-mjlab/driven-last-miss-20261209
CUDA_VISIBLE_DEVICES='' "$SIRCUS_PY" -m sircus.mjlab.driven_last_miss_study \
  --output "$SIRCUS_STUDY_ROOT/search-clearance" --phase publish \
  --earlier-search "$SIRCUS_STUDY_ROOT/search" \
  --display "$SIRCUS_STUDY_ROOT/display/last-miss.json"
```

For any later audited pass, repeat `--earlier-search` for each predecessor. For
example, a third pass adds both `search` and `search-clearance`, in that order;
its `--output` points to the third pass. The runner checks every adjacent binding
and refuses omitted passes, reordered history, changed context or reused IDs.
Adding another menu still requires separate preparation and execution; this
publication option does not launch a search.

If a current-pass candidate captures, `--phase freeze-confirmation` selects the
best audited capture by route quality, opening distance, then trial ID. It freezes
three exact winner repeats, three original-Case-10 repeats and nine preservation
drops. With no winner, it creates only the twelve unchanged controls. Confirmation
is tied to the **latest** search; it cannot silently use a result from an earlier
pass. After confirmation execution and audit, add
`--confirmation /absolute/path/to/confirmation` to the publication command.

Publication retains all requested candidates, including setup declines, all
controls, every native replay and every study's evidence hashes. The output is a
compact `sircus-driven-last-miss-display-v1` report plus
`last-miss-replays/manifest.json` and hash-bound replay files. Existing replay bytes
are never overwritten with different content. Candidate attempts may share a
Cartesian geometry or converge to the same joint solution; their count is not a
count of distinct solutions.

This CPU-only export does not restart a service, execute a drop or alter physics,
scoring, live defaults or historical outcomes. The earlier two-target recovery
publisher retains its original default behavior.

## Importing alternative joint branches without repeating CPU search

`driven_last_miss_multistart` imports an already completed CPU probe. It does not
run inverse kinematics or acquire a GPU. The probe supplies explicit proposals,
admission/decline records, checked requests, full path proofs, manifests, a
prediction report and the actual `probe.py` source. The importer hashes every
file and re-extracts every admitted branch using the unchanged proof verifier.
An optional alternative joint seed is checked against its original request and
proofs; that predecessor probe's entire file inventory is retained too.

CPU proposals, admitted joint branches and selected native drops are separate
counts. A probe can contain 1–256 proposals and at most four admitted branches
per proposal. **At most 22 branches** receive native drops, plus the ten unchanged
controls, fitting one 32-world batch. Ranking prefers nonnegative predicted
robot clearance, then the smallest finite predicted rim XY error from either
route, larger predicted clearance, and request ID. One branch per exact Cartesian
setting is selected first; remaining slots follow the same ranking. Different
joint solutions can have nearly identical elbow positions.

These ballistic predictions ignore intervening collisions and approximate the
rebound. They choose experiments; they do not establish clearance or capture.
CPU-only declines and unselected branches stay in the frozen external evidence,
not in the native-drop denominator. All earlier **native** passes remain visible.

After the CPU probe finishes, import it and execute the unchanged runner:

```sh
CUDA_VISIBLE_DEVICES='' "$SIRCUS_PY" -m sircus.mjlab.driven_last_miss_multistart \
  --probe "$SIRCUS_STUDY_ROOT/diagnostic-elbow-local-v1" \
  --prior-search "$SIRCUS_STUDY_ROOT/search-clearance" \
  --output "$SIRCUS_STUDY_ROOT/search-elbow"
CUDA_VISIBLE_DEVICES=GPU-ab1950b0-01dd-0fab-407f-2d17936b27f4 \
  "$SIRCUS_PY" -m sircus.mjlab.driven_last_miss_study \
  --output "$SIRCUS_STUDY_ROOT/search-elbow" --phase run
CUDA_VISIBLE_DEVICES='' "$SIRCUS_PY" -m sircus.mjlab.driven_last_miss_study \
  --output "$SIRCUS_STUDY_ROOT/search-elbow" --phase audit
```

The exact CPU procedure is the hash-bound `probe.py`, with its input proposals
and any external seed source preserved under `cpu-evidence.json`. Native source,
assets, calibrated scoring and 64 substeps must still match the original study.
Only native execution uses the 4090; import, audit and publication are CPU-only.
Publish `search-elbow` with both earlier-search arguments shown above. Add a
separately frozen and audited confirmation only after a new capture is observed.
No successful original recipe, historical result, 4070 workload or Isaac setup is
changed by these commands.

If an imported native pass has no new capture, a later CPU probe may use that
audited `elbow` pass as `--prior-search`. Its unchanged-control trial IDs include
the new CPU inventory hash prefix, while the first elbow pass keeps its original
IDs. Candidate request IDs remain unchanged and must be distinct across passes.
The complete ordered search chain is still required for publication; confirmation
can select a winner only from the latest search. A pass that already captured is
not accepted as an unresolved predecessor by this importer.
