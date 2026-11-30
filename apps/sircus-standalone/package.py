"""Whitelist and audit the portable bundle. Standard library only; build-time tool."""
import hashlib
import json
import pathlib
import plistlib
import shutil
import subprocess
import sys
import wave

root, app = map(pathlib.Path, sys.argv[1:3])
assets = root / 'lib/sircus-audio/Resources'
rows = json.loads((assets / 'catalog.json').read_text())
files = {r['file'] for r in rows} | {'catalog.json', 'LICENSE.txt', 'PROVENANCE.json'}
assert len(rows) == 16 and len(files) == 19
assert all(pathlib.PurePath(f).name == f for f in files)
provenance = json.loads((assets / 'PROVENANCE.json').read_text())
for row in rows:
    source = assets / row['file']
    assert hashlib.sha256(source.read_bytes()).hexdigest() == provenance['sha256'][row['file']]
    with wave.open(str(source)) as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, 48000)
        assert 0 < wav.getnframes() <= 480000

resource = app / 'Contents/Resources'
if '--audit' not in sys.argv:
    for name in sorted(files):
        shutil.copyfile(assets / name, resource / 'Sounds' / name)
    shutil.copyfile(root / 'apps/sircus-standalone/QUICK_START.txt', resource / 'QUICK_START.txt')
    revision = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
    dirty = bool(subprocess.check_output(['git', '-C', str(root), 'status', '--porcelain'], text=True).strip())
    version = plistlib.loads((app / 'Contents/Info.plist').read_bytes())['CFBundleShortVersionString']
    (resource / 'BUILD.json').write_text(json.dumps({'source_commit': revision, 'working_tree_dirty': dirty, 'version': version, 'architectures': ['arm64', 'x86_64']}, indent=2) + '\n')

expected = {f'Contents/Resources/Sounds/{f}' for f in files} | {
    'Contents/Info.plist', 'Contents/MacOS/SircusStandalone',
    'Contents/Resources/QUICK_START.txt', 'Contents/Resources/BUILD.json',
}
if '--audit' in sys.argv or (app / 'Contents/_CodeSignature/CodeResources').is_file():
    expected.add('Contents/_CodeSignature/CodeResources')
actual = {str(p.relative_to(app)) for p in app.rglob('*') if p.is_file()}
assert not any(p.is_symlink() for p in app.rglob('*')), 'Symlink in bundle'
assert actual == expected, f'Unexpected/missing bundle files: {actual ^ expected}'
for name in files:
    assert (resource / 'Sounds' / name).read_bytes() == (assets / name).read_bytes()
print(f'Bundle allowlist verified: {len(actual)} files; 16 original sounds; no robot/runtime payload.')
