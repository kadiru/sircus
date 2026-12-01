# Two applications, one repository

| App | Purpose | Implementation and dependencies |
| --- | --- | --- |
| `apps/sircus-standalone` | Play real ODD Balls by hand with a sound menu per ball; preview without hardware | Native macOS SwiftUI, CoreMIDI input, AVAudioEngine; bundled sounds. No network or robot code. |
| `apps/sircus-with-robot-arms` | Existing two-arm simulation and physical operator workflows | Compatibility entry point documenting existing `sircus/` modules. Viam and Python dependencies remain specific to that app. |
| `lib/sircus-audio` | Reusable catalog, MIDI decoding, impact routing and native sampler | Apple system frameworks only; shared Swift source compiled directly into the native app. |

These directories are built on a task branch for review into `main`. They are not
separate repository forks. The standalone app is self-contained at distribution
time: a small `.app` in a ZIP, with no checkout or development environment needed.

The first step establishes the app boundary without moving existing robot
modules, breaking their import paths, or deploying their draft audio changes.
`sircus-with-robot-arms` provides a documented entry point and an offline viewer
launcher, **not a new robot desktop binary**. Coordinate its future source
migration with the MacBook integration owner. The launcher accepts only a port
and fixes `--offline --physical-mode disabled`; physical operation continues
through the existing operator workflow.

The 16 original WAVs were copied byte-for-byte from the corrected audio branch
revision listed in `lib/sircus-audio/Resources/PROVENANCE.json`. No old audio branch
history was merged. The existing Ghost Booth service, Logic projects, robot
controller, and audio PRs #1/#4 are separate and unchanged by this task.

## Library boundary

- `Models.swift`: catalog, saved settings, per-source MIDI decoder, per-ball note
  routing, color/number inventory and confirmed tap-identification state. No UI,
  network, capture classification, robot or Viam dependencies.
- `MIDIInputs.swift`: input-only CoreMIDI connections, one decoder per input,
  reconnect notifications and stale callback rejection. Shipping builds reject
  virtual inputs and create no MIDI output, preventing feedback paths.
- `SoundEngine.swift`: 16 bounded voices, velocity and gain, fail-muted startup,
  immediate voice reset on mute, offline rendering for verification.

The native app chooses inputs and mappings. Shared code never decides that a
note proves a board hit, a bucket capture, robot motion or success. Future robot
integration must keep explicit event meanings and nonblocking audio calls.

## Checks

On macOS with Command Line Tools, run `apps/sircus-standalone/test.sh --midi`,
then `apps/sircus-standalone/build.sh`. Existing repository checks remain
`scripts/test.sh` and `python3 scripts/check-repository.py --tracked`.
The package script audits an explicit file allowlist so local profiles,
credentials, robot modules and personal recordings cannot enter the ZIP.
