# Sircus Standalone 0.3.2 — device-menu onboarding and live data

Updated November 30, 2026. Branch `codex/standalone-mac-app`, draft review
https://github.com/kadiru/sircus/pull/173 . Contains fetched origin/main
`136aa52cedec9d6ae6b48fc899a5d67275e11998`. Existing audio PRs #1/#4 remain
separate; no robot, Viam, Ghost Booth or private Logic changes.

0.3.2 removes the redundant lower “A circus in your hands” connection banner.
The top onboarding panel owns connection setup; the collapsible MIDI/event log
remains for diagnostics. Audio, mapping and saved profiles are unchanged.

## Live MIDI addition

- Visible **Connect & label your balls** panel before the inventory, with a Device
  selector. The first connected input is selected automatically; explicit
  selection stays on that device even if it disconnects.
- Primary onboarding: Device → Color → ID → Assign. Occupied labels are blocked;
  moves are explicit and missing labels can be created. Assignment keeps FX off
  and preserves the target sound and tap mapping. Then choose a sound, enable FX
  and tap the physical ball to test. Tap identification remains an optional
  advanced control; incoming CCs never auto-label a device.
- Shows unassigned inputs with FX off: numeric CC tiles/bars by channel and
  controller, message count, actual CC-value-change count, latest message/hex,
  last note and an expandable twelve-message history. No tap is required.
- Every decoded channel message is ingested. UI snapshots publish at 10 Hz;
  impact routing is unchanged and is not throttled. Repeated values are not
  counted as changes. Disconnect removes stale data; profiles never save it.
- Numbers are unconverted MIDI values, not raw/calibrated IMU measurements.
  No guessed axis/controller mapping or automatic motion/label inference.
  The user can watch one ball move, then assign its color/ID in the same panel.
- This version preserves the user's current cards and sound choices. Explicit
  Complete 10-ball set remains available for removed inventory labels.
- Local tests: **160 shared audio/MIDI + 113 app-model assertions**, including
  source/channel isolation, repeated versus changed values, 1,000-message burst
  accounting, bounded history, no assignment/playback side effects, disconnect
  cleanup, no persistence, direct label assignment/collisions/moves and tap-to-
  sound after onboarding. All 273 passed on arm64 and again in the Intel
  binaries under Rosetta. Full repository checks passed again: 119 Python,
  13 Node and orientation contract.
- Native 0.3 GUI opened with FX off and selected one real ODD input. Initially
  waiting, it then displayed actual channel-1 CC 0–6 values, changing counters
  and note traffic; the user identified that physical ball as Purple 1. This is
  live MIDI/display evidence, not a validation of converted IMU units or sound.
  Existing user sound choices were preserved. Full ten-ball BLE acceptance is
  still outstanding.

## Implemented

- Preset roster: **Gray 1–5, Purple 1–2, Green 1–2, Pink 1**. Ten distinct
  identities with persistent color, number, optional nickname, input, tap mapping,
  sound and gain. Capacity is 16 cards; 16 audio voices remain bounded.
- **Identify by tap** observes all connected physical MIDI sources, including
  unassigned ones, with FX off. Choose a label, tap once, inspect the proposed
  source, and explicitly Assign. The source UID distinguishes identical names.
- A tap never silently steals a mapping. Existing ownership is displayed and
  moving it is explicit. Taps from more than one input mark the session ambiguous;
  Retry is required. Session timeout is 30 seconds. Disconnect, cancel, panic,
  sleep/output changes discard pending identification.
- **Last tap** and the ten-color inventory tiles identify mapped activity even
  with FX off or a card muted. Clicking a tile filters to its sound card. Input
  menus display the saved label alongside the original device name and UID.
  Synthetic Test bounce buttons never establish physical identity.
- Identification accepts positive note 0/1 plus explicitly configured tap notes;
  note-offs and CCs do not identify. Color is operator assigned, not sensed.
  Unassigned devices cannot produce sound. No virtual MIDI input/output route.
- Version-1 profiles migrate without losing prior nicknames, inputs, sounds or
  gains. Exact original bytes are backed up under the app's Application Support
  directory before writing version 2. Missing roster labels are added; reopening
  does not duplicate them. Invalid/future profiles remain untouched.
- Native Universal Mac app and 16 original sounds, direct local sampler, velocity
  scaling, panic/FX-off cutoff and private local preferences remain independent
  of Python, Logic, Viam, network services and robot credentials.
- Version 0.2 ZIP is separately named so the prior 0.1 transfer archive survives.
  A Swift loop was rewritten to avoid the tuple-pattern compiler failure observed
  in the prior macOS-15 GitHub build. See the PR for the hosted rerun result.

## Earlier 0.2 identification verification

- **147 assertions** in shared audio/MIDI checks: original audio tests plus color
  roster uniqueness, silent identification, stale/expired/offline candidates,
  ambiguity, explicit ownership moves, and ten same-named synthetic CoreMIDI
  sources. Each source preserves its distinct ID and velocity before assignment.
- **92 app-model assertions** with offline audio and isolated temporary profiles:
  all ten source assignments, no auto-assignment, no FX during identification,
  silent live highlights, input menu labels, color/number uniqueness, duplicate
  prevention, move/cancel/disconnect/reconnect, persisted settings and exact v1
  backup/migration. Tests do not play through speakers or operate robots.
- All 239 assertions passed on Apple Silicon and again on the Intel binaries
  under Rosetta. Synthetic inputs exercise CoreMIDI; these are not BLE tests.
- Native GUI opened with FX off. Existing two-card profile migrated to all ten
  labels while keeping its sound choices. Visually checked inventory, Purple 2
  card filter, all ten identification-menu entries, Pink 1 (tenth card), no-input
  state, disabled Assign, and cancel. No real physical inputs were visible.
- Apple Silicon and Intel slices compile. Local package audit checks the explicit
  24-file allowlist, original WAV hashes and ad-hoc signature. Build products and
  private profiles remain outside Git.
- Existing repository checks passed: 119 Python tests, 13 Node tests and the
  orientation contract. File/credential scans are run at the publication
  checkpoint. Detailed run evidence is in ignored `.build/` and the review
  description, not a new physical validation claim.

## MacBook installation — November 30, 2026

- Installed the clean 0.3.2 package from source
  `5f98e7f9b4c5a217c9ac73dfa0d16655d961d4dd` into
  `/Applications/Sircus Standalone.app` on the user's Apple Silicon MacBook Pro,
  running macOS 27.2.1. Verified the transferred checksum, extracted signature,
  installed version and embedded source commit.
- Preserved the existing 0.1.0 app and version-1 profile in a separate local
  backup before upgrading. Copied six current color/sound choices from the Mac
  mini, with all device IDs cleared for fresh MacBook assignment. Private
  profiles, backups and transfer staging remain outside Git.
- **221 assertions passed on the actual MacBook**: 108 offline audio/parser
  checks plus 113 app-model checks. No sound was sent to speakers and no virtual
  MIDI sources were created there. The user confirmed the MacBook app opens.
  Built-in Audio MIDI Setup is present; real ball pairing and listening on the
  destination are still pending.

## Remaining acceptance

Connect the actual balls on this Mac mini and identify them one at a time. Check
that tapping each physical color/number highlights the corresponding label, then
choose distinct sounds and enable FX. Test overlapping/rapid real taps, BLE
interruption, output changes and sleep. Ten real simultaneous BLE connections
have not been verified; synthetic capacity is not proof of that hardware result.

MacBook installation and user-confirmed GUI launch are complete; listening and
BLE acceptance remain open.
Re-identify balls on the destination Mac because CoreMIDI IDs are host-local.
Intel hardware and the macOS 13 minimum remain untested; Rosetta is separate.
This development build is ad-hoc signed, not notarized. Keep the PR draft pending
listening, real ODD/BLE and destination acceptance. No robot/Ghost Booth service
restart, Viam change or robot-app source relocation accompanies this work.
