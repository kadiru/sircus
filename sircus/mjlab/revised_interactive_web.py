"""Compose reviewed interactive UI files while retaining existing embedded films.

Pure filesystem reads: the caller verifies source revisions and prior publication
receipts, inspects the returned bytes, then stages/publishes them separately.
"""
from __future__ import annotations

import base64
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

FILES = ('app.js', 'interactive-physics.mjs', 'style.css', 'index.html')
MEDIA_IDS = ('expandedSelectorReplayVideoAssets', 'boardPoseVideoAssets', 'hybridMissVideoAssets')
PANEL_START = '<section id="revisedRuleInteractive"'
PANEL_ANCHOR = '<section id="revisedRuleComparison"'
SELECTION_HTML = '<p id="physicsSelection" class="scope-note" aria-live="polite"></p>'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _read(folder):
    folder = Path(folder)
    for name in FILES:
        require((folder / name).is_file() and not (folder / name).is_symlink(), 'Expected a regular UI file: ' + name)
    return {name: (folder / name).read_bytes() for name in FILES}


def _assets(html):
    matches = {}
    for asset_id in MEDIA_IDS:
        pattern = rf'(<script\b(?=[^>]*\bid="{asset_id}")(?=[^>]*\btype="application/json")[^>]*>)(.*?)(</script>)'
        found = list(re.finditer(pattern, html, re.S))
        require(len(found) == 1, 'Expected one media block: ' + asset_id)
        match = found[0]
        parsed = json.loads(match.group(2))
        require(isinstance(parsed, dict), 'Media block must be a JSON object')
        matches[asset_id] = match
    return matches


def _with_assets(html, asset_source):
    source = _assets(asset_source)
    dest = _assets(html)
    for asset_id, match in sorted(dest.items(), key=lambda pair: pair[1].start(2), reverse=True):
        html = html[:match.start(2)] + source[asset_id].group(2) + html[match.end(2):]
    return html


def _videos(html):
    values = re.findall(r'data:video/mp4;base64,([A-Za-z0-9+/]+=*)', html)
    return Counter(sha(base64.b64decode(value, validate=True)) for value in values)


def compose_web_update(live_web, previous_source_web, new_source_web, *, expected_videos=17):
    """Return ``(files: dict[str, bytes], evidence: dict)`` without writing.

    Live code must still match the supplied prior source exactly. Only the three
    established JSON media blocks may differ. This refuses concurrent changes;
    the caller must also compare these hashes immediately before publication.
    """
    live, previous, new = map(_read, (live_web, previous_source_web, new_source_web))
    for name in FILES:
        if name != 'index.html':
            require(live[name] == previous[name], 'Live code differs from previous source: ' + name)
    require(new['style.css'] == previous['style.css'], 'Unreviewed stylesheet change')
    old_html, previous_html, new_html = (files['index.html'].decode('utf-8') for files in (live, previous, new))
    require(_with_assets(old_html, previous_html) == previous_html,
            'Live HTML differs beyond the three retained media blocks')
    require(new_html.count(PANEL_START) == 1 and new_html.count(PANEL_ANCHOR) == 1 and PANEL_START not in previous_html,
            'Expected one new results section before the previous comparison')
    start, end = new_html.index(PANEL_START), new_html.index(PANEL_ANCHOR)
    require(start < end, 'Acceptance section must precede the previous comparison')
    fragment = new_html[start:end]
    require(fragment.count('<section ') == 1 and fragment.count('</section>') == 1,
            'Acceptance section cannot replace historical sections')
    stripped = new_html[:start] + new_html[end:]
    require(stripped.count(SELECTION_HTML) == 1, 'Expected one new preview-selection message')
    stripped = stripped.replace(SELECTION_HTML, '', 1)
    require(_with_assets(stripped, previous_html) == previous_html,
            'New HTML changes existing content outside the reviewed selection message')
    old_videos = _videos(old_html)
    require(sum(old_videos.values()) == expected_videos, 'Existing embedded film count differs')
    rendered = _with_assets(new_html, old_html)
    require(_videos(rendered) == old_videos, 'Embedded film bytes changed')
    # Historical result rendering functions remain byte-for-byte. Interactive
    # controls before the first study renderer and the additive final panel may change.
    marker = '// Revised rule comparison: audited fresh positions; never a live control.'
    append_marker = '// Revised interactive planner: audited HTTP acceptance; never a live control.'
    prior_module, next_module = previous['interactive-physics.mjs'].decode(), new['interactive-physics.mjs'].decode()
    require(prior_module.count(marker) == next_module.count(marker) == next_module.count(append_marker) == 1,
            'Expected historical and new result renderer markers')
    require(next_module.split(marker, 1)[1].split(append_marker, 1)[0].rstrip() == prior_module.split(marker, 1)[1].rstrip(),
            'Previous comparison renderer was modified')
    files = {**new, 'index.html': rendered.encode('utf-8')}
    evidence = {'version': 'sircus-revised-interactive-web-composition-v1',
                'before': {name: sha(raw) for name, raw in live.items()},
                'previous_source': {name: sha(raw) for name, raw in previous.items()},
                'source': {name: sha(raw) for name, raw in new.items()},
                'after': {name: sha(raw) for name, raw in files.items()},
                'embedded_videos': sum(old_videos.values()),
                'video_sha256_counts': dict(sorted(old_videos.items())),
                'historical_html_unchanged': True}
    return files, evidence
