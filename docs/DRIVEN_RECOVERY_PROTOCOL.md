# Driven-shot recovery protocol

The prior ten-position comparison captured **9/10 with held joints** and **7/10
with actuator-driven motion**. Positions 04 and 06 are the two new misses;
position 10 missed in both modes. This experiment changes the requested shot at
04/06 and preserves the seven successful driven shots.

1. Authenticate the original requests, complete checked paths, scene, assets,
   native physics options, scoring, and independent audit.
2. At each target, hold bucket position, board center, heading and twist fixed.
   Request nine settings: board tilt −1/0/+1° and release gap +10/+25/+40 mm
   relative to that target's original setting.
3. Start IK from the original joint configuration. Every new setting must pass
   the existing endpoint and complete approach-path checks. Preserve rejected
   requests with their failure reasons; do not substitute an unchecked pose.
4. Freeze the resulting manifests before any native drops. Run every admitted
   setting once at 64 substeps, with unchanged actuators, settling, measured-path
   checks and scoring. Also run the unchanged 04/06 settings and the seven
   successful original settings.
5. Independently audit saved joint, body and ball trajectories. A capture still
   requires the first qualifying bounce on the board and one continuous second
   fully inside the bucket. Later table, robot, rim and board contacts are allowed.
6. Select one valid audited capture per target by highest `route_quality`, then
   smallest `closest_opening_distance_m`, then ascending trial ID. Freeze this
   choice before confirmation. If both targets produce captures, confirmation has
   **20 worlds**: each selected
   correction three times (6); unchanged parent 04 and 06 three times each (6);
   seven original successful settings once each (7); original position-10 miss
   once (1). A target with no valid capture has no winner or winner-repeat slots;
   retain its unchanged-parent controls and report the limitation. Show the
   ten-position first-repeat snapshot separately
   from the extra repeatability trials.

This is a finite development search followed by repeatability checks, **not
policy training or unseen-position generalization**. The ball is attached to the
simulated gripper during approach; physical grasp/pickup is not evaluated. Full
motion replay is measured simulation evidence, not a physical guarantee.

For exact reproduction, use producer commit `5b726ef` and the pinned Ubuntu
environment below. The original parent comparison, its authenticated proof
directory and `/home/kadir/sircus-isaac/assets` must be present: these generated
inputs are intentionally outside Git. Their hashes are checked before execution.
Choose a new output root; do not overwrite the active study or historical data.

```sh
cd /home/kadir/sircus-mjlab/studies/driven-recovery-v1
SIRCUS_PY=/home/kadir/sircus-mjlab/venv/bin/python
SIRCUS_GPU4090=GPU-ab1950b0-01dd-0fab-407f-2d17936b27f4
SIRCUS_RECOVERY=/home/kadir/sircus-mjlab/output/driven-recovery-reproduction-v1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

# CPU: derive new checked paths and freeze all screening requests.
CUDA_VISIBLE_DEVICES='' "$SIRCUS_PY" -m sircus.mjlab.driven_recovery_prepare \
  --parent /home/kadir/sircus-mjlab/output/driven-shot-comparison-v2/contract.json \
  --evidence-root /home/kadir/sircus-mjlab/output/revised-rule-ui-deployment-v1/evidence \
  --output "$SIRCUS_RECOVERY/search"

# GPU: run only the frozen screening requests, at 64 substeps.
CUDA_VISIBLE_DEVICES="$SIRCUS_GPU4090" "$SIRCUS_PY" -m sircus.mjlab.driven_recovery_study \
  --output "$SIRCUS_RECOVERY/search" --phase run --batch-size 32 --wait-s 300

# CPU: reconstruct scoring and measured-path checks from the saved traces.
CUDA_VISIBLE_DEVICES='' "$SIRCUS_PY" -m sircus.mjlab.driven_recovery_study \
  --output "$SIRCUS_RECOVERY/search" --phase audit

# CPU: select by the predeclared rule and freeze fresh confirmation requests.
CUDA_VISIBLE_DEVICES='' "$SIRCUS_PY" -m sircus.mjlab.driven_recovery_study \
  --output "$SIRCUS_RECOVERY/search" --phase freeze-confirmation \
  --confirmation "$SIRCUS_RECOVERY/confirmation"

# GPU: execute the frozen repeats and matched controls.
CUDA_VISIBLE_DEVICES="$SIRCUS_GPU4090" "$SIRCUS_PY" -m sircus.mjlab.driven_recovery_study \
  --output "$SIRCUS_RECOVERY/confirmation" --phase run --batch-size 32 --wait-s 300

# CPU: audit the confirmation before publishing any result.
CUDA_VISIBLE_DEVICES='' "$SIRCUS_PY" -m sircus.mjlab.driven_recovery_study \
  --output "$SIRCUS_RECOVERY/confirmation" --phase audit

# CPU: export a compact UI report plus hash-bound full-motion replay files.
CUDA_VISIBLE_DEVICES='' "$SIRCUS_PY" -m sircus.mjlab.driven_recovery_study \
  --output "$SIRCUS_RECOVERY/search" --phase publish \
  --confirmation "$SIRCUS_RECOVERY/confirmation" \
  --display "$SIRCUS_RECOVERY/display/recovery.json"
```

Only the two `--phase run` commands acquire the existing shared GPU lease and
allocate native physics on the specified 4090. They do not stop another process;
the lease wait is bounded. The 4070 and Isaac sources, services and assets remain
unchanged. CPU commands explicitly hide both GPUs.

`proposals.json` freezes the requested menu; `preparation.json` retains admission
outcomes; `contract.json` binds all slots, manifests and identities. Each native
batch saves its motion and flight arrays, runtime identity and completion record.
The audit binds those bytes to `report.json` and `audit.json`. An interrupted
partial batch requires review; rerunning a completed batch does not silently add
another attempt.

The display export produces `display/recovery.json` and
`display/recovery-replays/manifest.json` with lazy replay files. Serving that
export is a separate UI integration step; publication does not restart a server.
The original checked recipes, request IDs, proofs and historical results stay
unchanged. New trial IDs distinguish repeats without altering their underlying
authenticated requests. No recipe-bank replacement or planner promotion occurs.
