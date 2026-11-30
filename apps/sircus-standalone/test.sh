#!/bin/bash
set -euo pipefail
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
DEST="$ROOT/.build/sircus-standalone"
mkdir -p "$DEST"
xcrun swiftc -swift-version 5 -target "$(uname -m)-apple-macosx13.0" -D TESTING -module-cache-path "$DEST/module-cache" \
    "$ROOT"/lib/sircus-audio/Sources/*.swift "$ROOT/apps/sircus-standalone/Tests/AudioTests.swift" \
    -o "$DEST/audio-tests"
"$DEST/audio-tests" "$ROOT/lib/sircus-audio/Resources" "$@"
