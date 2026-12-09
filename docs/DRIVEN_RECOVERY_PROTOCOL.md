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
   choice before confirmation. The confirmation has **20 worlds**: each selected
   correction three times (6); unchanged parent 04 and 06 three times each (6);
   seven original successful settings once each (7); original position-10 miss
   once (1). If a target has no valid capture, report that limitation rather than
   inventing a winner. Show the ten-position first-repeat snapshot separately
   from the extra repeatability trials.

This is a finite development search followed by repeatability checks, **not
policy training or unseen-position generalization**. The ball is attached to the
simulated gripper during approach; physical grasp/pickup is not evaluated. Full
motion replay is measured simulation evidence, not a physical guarantee.

CPU preparation (native execution is a separate command):

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m sircus.mjlab.driven_recovery_prepare \
  --parent /home/kadir/sircus-mjlab/output/driven-shot-comparison-v2/contract.json \
  --evidence-root /home/kadir/sircus-mjlab/output/revised-rule-ui-deployment-v1/evidence \
  --output /home/kadir/sircus-mjlab/output/driven-recovery-v1/search
```

The output must not already exist. `proposals.json` freezes the requested menu;
`preparation.json` retains admission outcomes; `contract.json` binds all final
slots, manifests and identities. Neither this preparation nor the experiment
changes the historical recipe bank or the default interactive planner.
