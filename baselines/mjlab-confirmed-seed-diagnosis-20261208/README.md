# Why adding confirmed settings changed eight outcomes

The earlier comparison remains **41/50 captures with the current planner and
39/50 with the expanded shot library**. This diagnosis examines its five lost
captures and three gains using the saved flights. It adds no drops or training.

## What happened

A confirmed setting is a saved board position, orientation, ball release point
and arm configuration that previously captured. Transferring it to a different
bucket position can change its outcome.

All eight changed outcomes used an added setting. At all five losses, the
expanded planner stopped before checking the candidate chosen successfully by
the current planner. None of these five hit the 30-second deadline. The old
candidates were still in the complete proposal menu, outside the checked prefix.

| Bucket X, Y (mm) | Change | Expanded neural checks | Current choice's rank in expanded menu |
|---|---|---:|---:|
| 398.5, -598.3 | Lost capture | 7 | 10, untested |
| 159.9, -179.9 | Lost capture | 3 | 7, untested |
| 412.0, 17.0 | Lost capture | 4 | 5, untested |
| 592.2, -61.6 | Lost capture | 1 | 9, untested |
| 379.5, 144.5 | Lost capture | 5 | 6, untested |
| 959.5, -34.3 | Gained capture | 16 | 3, checked |
| 1117.1, -118.7 | Gained capture | 3 | 9, untested |
| 753.8, 227.3 | Gained capture | 2 | 14, untested |

The 16 checks at (959.5, -34.3) exclude three additional board-arm branch
proposals; its completed-proposal total is 19. Availability does not prove that
checking a candidate in another order would reproduce the same joint solution.

## A specific prediction error

All five losing flights cleared the arms but never fully entered the bucket.
Each contacted the board twice. The analytic forecast models one board rebound:
it closely matched the initial rebound but omitted the later board contact.

At **(379.5, 144.5) mm**, the added setting raised the board from **275.4 to
444.6 mm**, reduced tilt from **27.31 to 12.10 degrees**, and increased the drop
gap from **89.8 to 155.0 mm**. At the second board contact, horizontal speed
changed from **0.527 to 1.010 m/s**. Before any bucket contact, the ball descended
to rim height **146.7 mm beyond bucket center**; the current planner's shot
passed **6.9 mm short of center** and captured. Multiple settings and joints
changed together, so this does not isolate one causal parameter.

The other two clear overshoots were **182.2 and 201.4 mm** beyond center at
(412.0, 17.0) and (592.2, -61.6). At the remaining losses, (398.5, -598.3) and
(159.9, -179.9), a bucket collision happened before the later rim-height passage.
Their later crossing is not evidence of the initial cause of the miss.

The gains at (959.5, -34.3) and (1117.1, -118.7) avoided robot contacts seen in
the old flights; CPU geometry reconstruction identifies board-arm link 3.
The gain at (753.8, 227.3) replaced a rim miss with a capture.

**Do not reject every second board contact.** The current shot at (412.0, 17.0)
and the added shots at (959.5, -34.3) and (753.8, 227.3) also contacted the board
twice and captured. Later robot/table/rim rebounds remain allowed.

## Evidence, publication and next test

- **5,117 evidence checks passed**, authenticating parent reports, frozen choices,
  commands, traces, checkpoints and scorer outputs. The publisher independently
  recomputed the diagnosis and required an exact match.
- Exact settings, source IDs, selection facts and selected flight measurements
  are in [summary.json](summary.json). Dense traces, raw observations and local
  runtime files remain outside Git. The summary does not replace those inputs.
- The additive **`#confirmedSeedDiagnosis`** UI panel shows all eight pairs,
  top/side plots of recorded ball centers, contact timing and source identities.
  It was visually verified. These are recorded-flight plots, not newly rendered
  videos or additional simulations. All prior report fields and 17 videos remain.
- Python diagnosis/publisher and JavaScript UI tests passed; the computational
  source's GitHub mock/simulation workflow passed. Repository scan passed.
- Source: **`540ae43f22d456c031b82b298fffb2287accf8af`**.
  [Reproduction protocol](../../sircus/mjlab/CONFIRMED_SEED_DIAGNOSIS.md) ·
  [draft PR #178](https://github.com/kadiru/sircus/pull/178), stacked on #177.

Next proposed correction: account for contact with the finite board a second
time, and preserve a checked baseline candidate before accepting a replacement.
Neither correction has been tested here. This diagnosis does not establish a
better capture rate or justify promoting the expanded planner.

This was CPU-only analysis of saved native MuJoCo flights at **64 substeps**.
Arms were held at checked endpoints during those flights. No driven-arm,
perception or hardware validation is claimed. No service restart, live-planner
change, GPU experiment, 4070 or Isaac modification occurred.
