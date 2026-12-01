# Shared Sircus audio

Reusable Swift source and 16 original sound assets. The standalone app compiles
the source into its executable; no separate library installation or package
download is needed. Dependencies: Foundation, CoreMIDI, AVFoundation, Accelerate
(all macOS system frameworks).

- `Sources/Models.swift`: catalog/settings, MIDI decoder and configurable impact
  router. Keep one decoder per input; route each source to one ball card.
- `Sources/MIDIInputs.swift`: input selection and connection tracking. All
  callbacks delivered on the main queue. Virtual inputs are excluded except in
  an explicitly compiled `TESTING` binary.
- `Sources/LiveMIDI.swift`: session-only per-input channel-message display data.
  Tracks CC values by channel/controller, actual value changes, the last note
  and twelve recent messages. The app publishes snapshots at 10 Hz without
  throttling audio input. No raw IMU access, sensor conversion, assignment or
  motion inference is made from these numbers.
- `Models.swift` also owns the color/number roster, versioned settings migration
  and silent identification session. Ten preset labels match five gray, two
  purple, two green and one pink ball. Input UID ownership is independent of
  Bluetooth display name. A tap only proposes an assignment; confirmation is
  explicit, two-source ambiguity blocks it, and disconnected/expired candidates
  cannot be assigned.
- `Sources/SoundEngine.swift`: preload WAVs, then explicitly enable playback.
  Call on the main thread. `disable()` stops and resets every voice; setting
  master volume to zero also clears voices. No MIDI or robot output.
- `Resources/catalog.json`: stable sound IDs, titles, groups and filenames.
  The legacy MIDI notes/channel are retained as metadata for the separate Logic
  route. They are **not incoming ball mappings** in the standalone app.
- `Resources/PROVENANCE.json`: source revision and SHA-256 for each original WAV.
- `Resources/LICENSE.txt`: original asset permission, unchanged. Generator paths
  in that historical license refer to the source revision, not this new layout.

The engine uses sixteen voices, stealing the oldest scheduled slot when full.
Velocity and ball gain scale each scheduled buffer; master gain has a 0.25 ceiling.
With validated asset peak <=0.21, the conservative worst-case summed sample
peak is <=0.84. No plugin reverb, external effect tail, loop, cloud fetch or DAW
route exists here. All sounds play once. Sound changes affect the next impact.

The standalone app observes all physical inputs, including unassigned ones, so
the user can identify a ball without guessing a menu entry. Only explicitly
assigned inputs can play audio. This option creates no MIDI output and never
changes the physical device name. CoreMIDI IDs need re-identification on another
host or after an ID change.

Settings store only local ball labels/nicknames, input IDs, notes/channels, sound choices
and gains. A duplicate note filter is optional (off, 2/5/10 ms); it affects only
identical note/channel/velocity messages on the same ball. It can suppress a
real rapid repeated hit when enabled, so start with it off. CCs are monitored
but never interpreted as impact, constant-speed motion or capture.

The existing Ghost Booth/Logic bridge on audio PR #1 has not migrated to this
library. A later robot-app adapter may reuse these resources and classes while
retaining its explicit nonblocking event contract. See `docs/APPS.md`.
