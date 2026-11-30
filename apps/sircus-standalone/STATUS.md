# Standalone Mac app — 2026-11-30

Task branch: `codex/standalone-mac-app`, based on origin/main
`136aa52cedec9d6ae6b48fc899a5d67275e11998`. Separate task worktree; no old
audio history merged. Existing audio PRs #1 and #4 remain open drafts.

## Implemented

- Native SwiftUI Mac app; Universal arm64/x86_64 binary targeting macOS 13+.
- Up to eight independently assigned ball inputs; per-ball sound dropdown with
  16 original WAVs, gain, mute, note/channel, learn-next-tap and optional short
  duplicate filter. Direct local playback, no Logic or service dependency.
- Test bounce and four-hit rapid audition; bounded live MIDI/event monitor;
  conservative 16-voice sampler with velocity scaling and immediate voice reset.
- FX starts off and is never persisted. Disconnect/reconnect, input changes,
  sleep and output changes force it off. Profiles are local to this app only.
- Shared source/catalog in `lib/sircus-audio`. Named robot-app entry point and
  offline-only compatibility launcher; existing robot implementation stays in
  its current modules. No deployed services or robot control behavior changed.
- Allowlisted app bundle, provenance hashes, ad-hoc signature, portable ZIP and
  checksum. Mac CI builds/tests the app and offers a 14-day build artifact.

## Verified locally

On this Apple Silicon Mac mini (macOS 27.2, Swift 6.4.2):

- `apps/sircus-standalone/test.sh --midi`: **94 assertions passed**, using the
  actual AVAudioEngine graph in offline mode and two synthetic CoreMIDI sources.
  Covers all 16 auditions, velocity/gain, 16 overlapping voices below clipping,
  muted startup, active voice/tail cutoff, zero volume and no resurrection;
  per-source parser isolation, rapid bursts, CC rejection, configurable duplicate
  suppression, settings persistence/sanitization, source disconnect/reconnect.
- The same 94 assertions passed in an x86_64 test binary under Rosetta. This is
  not a test on an Intel Mac or on the minimum supported macOS version.
- Native GUI opened successfully. Changed one ball's dropdown without changing
  the other; selection persisted across quit/reopen with FX still off. FX enable,
  one audition, four-hit audition, live test log and panic while Energy hum was
  active exercised through the app. App left muted and closed. Sound scheduling
  and rendered samples verified; no human listening-quality claim is made.
- Repository `scripts/test.sh` passed with isolated Python 3.12: 119 Python
  tests reported by unittest, 13 Node tests, plus the orientation contract
  script. These are existing mock/numerical checks; no robot was contacted.
- Offline launcher checked with a stub interpreter: fixed offline/disabled
  arguments and five invalid or hardware-option rejections. No server launched.
- Both binary slices built; dynamic dependencies are Apple system libraries.
  Bundle allowlist, original asset hashes, ad-hoc signature and repeat build
  verified. Credential/file scan and diff review run before publication.

The CLT linker warns that its compatibility-packs archive has no Intel slice;
the linked Intel test executable nevertheless passed all 94 checks under
Rosetta. Earlier failures found during development (SwiftUI State macro name
resolution, gain ramps, stale signature during repeat packaging) were fixed.
An initial repository test run selected Apple's Python 3.9 and stalled; it was
stopped, then the complete suite passed under the documented Python 3.12.

## Remaining acceptance

- Connect real ODD Balls on the MacBook, learn each actual tap and listen to
  independent/overlapping impacts, genuine rapid bounces and mute behavior.
  No physical ODD inputs were available during this task.
- Verify real BLE interruption/reconnection, sleep/output change handling and
  the downloaded ZIP on the destination Mac. Those notifications are implemented
  but have not been validated with real balls or the MacBook hardware.
- Intel hardware and macOS 13 destination testing remain unverified. No
  Developer ID certificate is installed here, so this build is not notarized.
- Keep the PR draft until listening, multi-ball/BLE and destination checks are
  reviewed. Existing robot dashboard/audio integration is a separate task; the
  robot app does not yet import the new native library.

Build/launch commands, MIDI setup, configuration location and transfer steps are
in README.md and QUICK_START.txt. No environment variables or credentials are
needed to run the standalone app.
