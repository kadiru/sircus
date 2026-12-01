# Sircus Standalone

A native Mac instrument for **playing multiple ODD Balls by hand**. Each ball
gets a sound dropdown, its own input, note mapping and volume. No robot, Viam,
Logic, Internet account, web service, Python or checkout is needed to run the
packaged app. It plays sounds from manual ball impacts; it does not simulate
ball physics or classify catches.

## Run on the MacBook

1. Transfer `Sircus-Standalone-0.3.1-macOS.zip`, unzip, and drag **Sircus
   Standalone.app** to Applications. Requires macOS 13+; Universal Apple Silicon
   and Intel build. The initial development build is ad-hoc signed and not
   notarized. If blocked after opening, use **System Settings → Privacy &
   Security → Open Anyway** for this trusted copy. Do not disable Gatekeeper.
2. Open the app. **FX starts off.** Enable it and click **Test bounce**. Change
   the Sound dropdown on either card; **Rapid ×4** plays four synthetic bounces
   75 ms apart. Tests require no ball and are labeled TEST in the monitor.
3. Click **Connect balls…**. In Audio MIDI Setup, choose **Window → Show MIDI
   Studio**, then **MIDI Studio → Open Bluetooth Configuration**. Wake and connect
   each ODD Ball separately. You do not need to guess which same-named input
   belongs to which physical ball.
4. In **Connect & label your balls**, select a **Device**. Move one ball at a
   time and watch the live values to find it. Choose **Color** and **ID**, then
   **Assign** (for example Purple + 1). No tap is required to assign an input.
   A label owned by a different device is blocked; moving an already labeled
   input is explicit. Missing labels are created up to the 16-card limit.
   Bluetooth names are not changed.
5. Click its saved label, choose a sound, enable FX and **tap the physical ball
   to test the sound**. Velocity controls loudness when the device reports it.
   **Mute all / Escape** stops all voices and tails. Command-E toggles FX;
   keys 1–9 and 0 test the first ten cards when a text field is not focused.

Tap an assigned ball even with FX off: **Last tap** shows its saved color/ID and
the matching inventory tile lights up. Click that tile or **Show [label]** to
filter to its sound card; **Show all** restores the full list. Input menus also
include the saved label. Test buttons never create a physical identity. An
unassigned input is visible but cannot play a sound.

### Find a connected ball by moving it

**Live device data** in the onboarding panel shows incoming MIDI without requiring
a tap, a label or FX. With one connected input it is selected automatically;
with several, choose **Device**. Move or rotate one physical ball at a time
and watch its CC numbers and bars. Each tile shows the actual controller number,
channel and 0–127 value. Changes briefly highlight; repeated packets increase
the message counter but do not count as value changes. MIDI traffic alone is
not proof that a ball is moving, and a quiet device may send nothing.

The latest MIDI message and last note remain visible; **Recent MIDI messages**
expands the last twelve decoded channel messages, including reconstructed hex
bytes. These are MIDI values, not raw IMU samples or calibrated acceleration/gyro
units. No controller is assigned an unverified sensor meaning. Display snapshots
refresh at up to 10 Hz while every decoded message reaches the existing audio
path immediately. Values stay separate by input UID and by channel/controller.
Disconnected input data is cleared; observations are session-only and never
written to profiles or files. The existing event log remains separate.

Once you know which ball is connected, select **Color** and **ID**, then
**Assign** in the same panel. Watching data does not assign a label or change
the card's sound mapping. Assignment turns FX off, preserves the target card's
sound and tap settings, and never guesses a tap channel from CC traffic.
If a saved card
was removed, **Complete 10-ball set** restores missing labels explicitly.

Optional **Identify by tap** remains under a card's **Label & tap settings**.
It proposes a device/note/channel from a tap and requires confirmation. Keep
other balls still; two-source ambiguity blocks assignment until Retry. This is
an alternative to menu assignment. **Learn next tap** calibrates an already
assigned input's note/channel if a physical tap does not trigger its sound.

The initial roster matches the user's ten balls: five gray, two purple, two
green, one pink. Labels are saved independently of optional nicknames, sounds
and input IDs. **Label & tap settings** lets you edit color/number; duplicate
labels are rejected and a color change picks its next available number. Up to
16 cards may be saved. **Complete 10-ball set** adds missing inventory labels
without replacing any existing card or assignment. These are software capacity
and synthetic test results, not a claim that ten BLE radios have been tested.

The app uses macOS's current audio output. Choose speakers or headphones in
System Settings. Its direct route is **ODD Ball → CoreMIDI → per-ball mapping →
native sampler → Mac output**. It creates no MIDI output or virtual feedback
route. Other open MIDI apps may independently hear the raw balls: unassign or
close their instruments yourself before performing if they make duplicate
sounds. This app never changes existing Logic or Ghost Booth sessions.

MIDI disconnect/reconnect, input changes, sleep and audio output changes force
FX off and cancel pending identification; check connections and explicitly
reenable it. Identification times out after 30 seconds and cannot enable FX.
“Connected” means
CoreMIDI reports that endpoint online, not proof of BLE health or a recent
physical tap. A vanished/changed device ID must be identified again. Selecting an
input already assigned to another card is rejected. Per-card mute/zero volume
flushes all active voices, including other cards' tails, but leaves their next
hits enabled. Master zero clears all voices. FX on is never saved.

The manufacturer's MIDI reference lists tap note 1, but a previous session on
this user's Mac observed channel 1 / note 0. The app defaults to that observed
note and makes no firmware assumption: identify each ball. Identification accepts
positive note 0 or 1, plus explicitly configured tap notes. It ignores note-offs,
CCs and the default shake/twist notes. For a device using a different note, set
the card's note under **Label & tap settings** or select its input and use
**Learn next tap**, then identify it. Color comes from the operator's chosen
label, never from an inferred sensor color. CCs are shown in the
monitor but do not trigger sounds. There is no automatic board-hit, capture,
miss or motion inference. This release is free play, not the robot trial state
machine.

For a submission video, film your hand-play setup and the Mac speakers with
your phone. The app does not record video/microphone audio. macOS screen
recording alone does not automatically include the app's internal sound.

## Build and verify from source

With Apple's Command Line Tools and Python 3 for the packaging audit:

```sh
git fetch origin
git switch codex/standalone-mac-app
apps/sircus-standalone/test.sh --midi
apps/sircus-standalone/build.sh
open ".build/sircus-standalone/Sircus Standalone.app"
```

The build compiles both architectures with `swiftc`, combines them with `lipo`,
copies only allowlisted assets, ad-hoc signs the app, verifies its signature and
writes the ZIP plus SHA-256 sidecar under `.build/sircus-standalone/`. A clean
source commit and dirty flag are embedded in `Contents/Resources/BUILD.json`.
Build products stay out of Git. `QUICK_START.txt` is also inside the bundle.
No dependency manager or third-party native frameworks are required.

`test.sh` renders the actual AVAudioEngine graph **offline**, never to speakers.
`--midi` additionally creates temporary virtual test sources and exercises
CoreMIDI delivery, ten same-named inputs, unassigned-input observation, bursts,
disconnect/reconnect and clearing stale parser state. App-model tests cover
confirmation, ambiguous taps, ten independent mappings, moves, FX-off highlighting,
cancellation, settings migration and persistence. Live-data checks exercise
per-source/channel isolation, repeated versus changed CCs, burst accounting,
bounded history, no assignment/audio side effects and clearing disconnected data.
Direct onboarding checks include saved labels, occupied-ID rejection, explicit
moves, missing-card creation, capacity and tapping for sound after assignment.
Shipping builds exclude virtual input sources.
Tests need access to the macOS audio/MIDI services; a restrictive command sandbox
can hide those system components. Use a normal Terminal session in that case.
This is synthetic integration coverage, not ODD/BLE hardware validation.

Local preferences: `~/Library/Application Support/Sircus Standalone/settings.json`.
No environment variables or credentials are needed. Invalid/future settings are
preserved; the app uses defaults for that session and reports that saving is
disabled. Version-1 profiles are backed up verbatim beside the settings file as
`settings-v1-<UUID>.json` before migration to version 2. Existing nicknames, input
IDs, sounds and gains survive; missing roster labels are added. A version-2
profile is not compatible with the old 0.1 app, which refuses it without
overwriting it. Original WAVs, license and provenance are in `lib/sircus-audio`.
When moving to another Mac, identify the physical balls there again: CoreMIDI
input IDs are host-local and are not guaranteed to match across computers.

## Acceptance on the destination Mac

- Open the ZIP copy on the MacBook and confirm FX off; enable and listen to a
  few sounds at a comfortable output level.
- Connect actual balls, identify each color/number and assign contrasting sounds.
  Verify the label highlight with FX off, then alternating/simultaneous impacts
  and rapid genuine bounces with the duplicate filter off. Work up to all ten;
  the full physical BLE set remains unverified.
- Start a long Energy hum, then Mute all; no tail should remain. Quit/reopen:
  sound choices persist, FX stays off.
- Disconnect/reconnect one ball while the other is present. FX must go off;
  select a new endpoint if its ID changes, then reenable. Test sleep/output
  changes too. No physical hardware test has been claimed by automated checks.

The source is intended for review into the same `main` as the robot app; see
[`docs/APPS.md`](../../docs/APPS.md). Existing audio PRs #1/#4 stay separate.

References: [Apple Bluetooth MIDI setup](https://support.apple.com/guide/audio-midi-setup/ams33f013765/mac),
[Apple opening trusted unsigned apps](https://support.apple.com/en-us/102445),
[ODD MIDI overview](https://oddballism.com/pages/midi),
[ODD MIDI reference](https://docs.google.com/document/d/14L2wokwEkl3OIqeRpiXxA0IOLzT7xJSZx7kKNLflzVw/edit).
