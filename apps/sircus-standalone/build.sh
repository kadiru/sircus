#!/bin/bash
set -euo pipefail
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
DEST="$ROOT/.build/sircus-standalone"
APP="$DEST/Sircus Standalone.app"
mkdir -p "$DEST/objects" "$APP/Contents/MacOS" "$APP/Contents/Resources/Sounds"
SDK=$(xcrun --sdk macosx --show-sdk-path)
SOURCES=("$ROOT"/lib/sircus-audio/Sources/*.swift "$ROOT"/apps/sircus-standalone/Sources/*.swift)
for ARCH in arm64 x86_64; do
    xcrun swiftc -swift-version 5 -O -target "$ARCH-apple-macosx13.0" -sdk "$SDK" \
        -module-cache-path "$DEST/module-cache" "${SOURCES[@]}" -o "$DEST/objects/$ARCH"
done
xcrun lipo -create "$DEST/objects/arm64" "$DEST/objects/x86_64" -output "$APP/Contents/MacOS/SircusStandalone"
cp "$ROOT/apps/sircus-standalone/Info.plist" "$APP/Contents/Info.plist"
# Fixed allowlist: never recursively copy a checkout, profile, recording, or runtime directory.
python3 "$ROOT/apps/sircus-standalone/package.py" "$ROOT" "$APP"
codesign --force --sign - "$APP"
codesign --verify --deep --strict "$APP"
python3 "$ROOT/apps/sircus-standalone/package.py" "$ROOT" "$APP" --audit
VERSION=$(/usr/libexec/PlistBuddy -c 'Print CFBundleShortVersionString' "$APP/Contents/Info.plist")
ZIP="$DEST/Sircus-Standalone-$VERSION-macOS.zip"
if [ -e "$ZIP" ]; then rm "$ZIP"; fi
ditto -c -k --keepParent "$APP" "$ZIP"
(cd "$DEST" && shasum -a 256 "$(basename "$ZIP")" > "$(basename "$ZIP").sha256")
printf 'App: %s\nTransfer ZIP: %s\n' "$APP" "$ZIP"
