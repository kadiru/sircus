"""Read audited HTTP acceptance results and construct a public, path-free UI section."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from statistics import median

VERSION = 'sircus-revised-interactive-display-v1'
METHODS = ('hybrid', 'revised')


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(value):
    return sha(json.dumps(value, sort_keys=True, allow_nan=False).encode())


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def latency(values):
    values = sorted(values)
    require(all(finite(v) and v >= 0 for v in values), 'Invalid latency')
    return dict(samples=len(values), mean_s=math.fsum(values)/len(values), median_s=median(values),
                p90_s=values[math.ceil(.9*len(values))-1], max_s=max(values)) if values else dict(samples=0)


def compose(study, audit):
    study, audit = Path(study), Path(audit)
    report_bytes, frozen_bytes, audit_bytes = (study/'report.json').read_bytes(), (study/'positions.json').read_bytes(), audit.read_bytes()
    report, frozen, receipt = map(json.loads, (report_bytes, frozen_bytes, audit_bytes))
    require(report['version'] == frozen['version'] == 'sircus-revised-interactive-acceptance-v1', 'Acceptance version differs')
    require(receipt['version'] == 'sircus-revised-interactive-independent-audit-v1' and receipt['status'] == 'passed', 'Passed independent audit required')
    require(report['status'] == 'completed' and report['audit_status'] == 'passed', 'Completed audited report required')
    require(report['audit_sha256'] == sha(audit_bytes), 'Audit bytes changed')
    require(report['positions_sha256'] == receipt['positions_sha256'] == sha(frozen_bytes), 'Frozen positions changed')
    require(receipt['results_sha256'] == digest(report['results']), 'Audited HTTP results changed')
    require(receipt['source_sha256'] == digest(frozen['source_sha256']), 'Computational source binding changed')
    require(frozen['physics_substeps'] == 64 and frozen['attempts_per_method_per_position'] == 1
            and frozen['maximum_comparison_drops'] == receipt['maximum_comparison_drops'] == 20, 'Frozen native64 one-drop protocol differs')
    require(type(receipt['checks_count']) is int and receipt['checks_count'] > 0, 'Independent native evidence checks required')
    controls = frozen['inherited_controls']
    require(set(controls) == {'controls_pre', 'controls_post'} and all(v['status'] == 'passed' and v['board_first_passed'] is True for v in controls.values()), 'Prior matched controls must have passed')
    positions = frozen['placements']
    require(len(positions) == 10 and len({p['case'] for p in positions}) == 10, 'Ten distinct cases required')
    require(len({tuple(p['bucket_xy_m']) for p in positions}) == 10, 'Ten distinct bucket positions required')
    for p in positions:
        require(len(p['bucket_xy_m']) == 2 and all(map(finite, p['bucket_xy_m'])) and isinstance(p['region'], str), 'Invalid placement')
    rows = report['results']
    require(len(rows) == 20 and len({(r['case'], r['planner']) for r in rows}) == 20, 'Twenty distinct method/position attempts required')
    require({(r['case'], r['planner']) for r in rows} == {(p['case'], m) for p in positions for m in METHODS}, 'Matched method/position inventory differs')
    require(report['progress'] == dict(completed=20, planned=20), 'All twenty attempts must finish')
    native = receipt['native']
    require(len({n['native_release_id'] for n in native}) == len(native) == receipt['actual_comparison_drops'] <= 20, 'Unique native release inventory required')
    require(sum(n['checks_count'] for n in native) == receipt['checks_count'], 'Native audit check counts differ')
    native_by_id = {n['native_release_id']: n for n in native}
    public, used = [], set()
    for row in rows:
        placement = next(p for p in positions if p['case'] == row['case'])
        require(row['bucket_xy_m'] == placement['bucket_xy_m'] and row['region'] == placement['region'], 'Observed target differs from frozen placement')
        require(row['state'] in ('completed', 'no_setup'), 'Failed or incomplete HTTP attempt cannot be presented as completed acceptance')
        preview = row['preview']
        require(preview['bucket_xy_m'] == row['bucket_xy_m'] and preview['planner'] == row['planner'], 'Preview target/planner differs')
        source = preview.get('provenance', {}).get('source_lane')
        result, trace = row.get('result'), None
        if row['state'] == 'completed':
            require(preview['status'] == 'feasible' and source in ('current', 'expanded'), 'Released preview needs a checked source')
            require(row['planner'] != 'hybrid' or source == 'current', 'Current fallback cannot use expanded source')
            require(result['status'] == 'completed' and result['bucket_xy_m'] == row['bucket_xy_m']
                    and result['configuration'] == preview['configuration'], 'Drop differs from preview')
            require(result['scalar_score_audit_passed'] is True and result['scoring_version'] == 'sircus-board-first-native-capture-v4', 'Native v4 score required')
            require(result['provenance']['substeps'] == 64 and type(result['capture']) is bool, 'Invalid native result')
            require(finite(result['retention_s']) and result['retention_s'] >= 0
                    and (not result['capture'] or result['retention_s'] >= 1-1e-12), 'Capture needs one continuous second, allowing only floating-point roundoff')
            release_id = result['provenance']['native_release_id']
            require(release_id in native_by_id and release_id not in used, 'Missing or reused independently audited release')
            trace = native_by_id[release_id]; used.add(release_id)
            require(trace['independently_rescored'] is True and trace['capture'] is result['capture']
                    and trace['invalid_physics'] is (result['outcome'] == 'invalid_physics')
                    and trace['native_cache_sha256'] == result['provenance']['native_cache_sha256'], 'Measured result differs from native audit')
            require(not result['capture'] or not trace['invalid_physics'], 'Invalid physics cannot count as capture')
            outcome = 'capture' if result['capture'] else 'invalid physics' if trace['invalid_physics'] else 'flight miss'
        else:
            require(preview['status'] in ('blocked', 'unresolved') and preview.get('configuration') is None and result is None, 'Setup decline must not release')
            source = None; outcome = 'setup refused'
        selection = preview.get('selection', {})
        if selection.get('source') is not None:
            require(selection['source'] == source, 'Displayed selection source differs from checked source')
        public.append(dict(case=row['case'], region=row['region'], bucket_xy_m=row['bucket_xy_m'], planner=row['planner'],
                           outcome=outcome, source_method=source, reason=selection.get('reason'),
                           capture=outcome == 'capture', route=trace['route'] if trace and trace['capture'] else None,
                           planning_s=row['planning_s'], backend_s=preview['timing']['planning_wall_s'],
                           drop_s=row.get('drop_s'), retention_s=result['retention_s'] if result else None))
    require(used == set(native_by_id), 'Unreported native releases in acceptance audit')
    methods = {}
    for method in METHODS:
        own = [r for r in rows if r['planner'] == method]; completed = [r for r in own if r['state'] == 'completed']
        captures = sum(r['result']['capture'] for r in completed)
        invalid = sum(r['result']['outcome'] == 'invalid_physics' for r in completed)
        methods[method] = dict(positions=10, completed=10, captures=captures, releases=len(completed), capture_rate=captures/10,
            setup_rejections=10-len(completed), invalid_physics=invalid, flight_misses=len(completed)-captures-invalid, failed=0,
            planning=latency([r['planning_s'] for r in own]),
            backend_request=latency([r['preview']['timing']['planning_wall_s'] for r in own]),
            drop=latency([r['drop_s'] for r in completed]))
    paired = dict(both=0, current_only=0, revised_only=0, neither=0)
    for p in positions:
        a, b = (next(r['capture'] for r in public if r['case'] == p['case'] and r['planner'] == m) for m in METHODS)
        paired['both' if a and b else 'current_only' if a else 'revised_only' if b else 'neither'] += 1
    require(methods == report['comparison'] == receipt['comparison'] and paired == report['paired'] == receipt['paired'], 'Published counts or timings differ from independent reconstruction')
    binding = frozen['comparison_binding']
    require(all(isinstance(binding.get(k), str) and len(binding[k]) == 64 for k in ('report_sha256', 'audit_sha256')), 'Prior benchmark binding required')
    return dict(version=VERSION, status='completed', audit_status='passed', positions=10, attempts_per_method_per_position=1,
                physics_substeps=64, methods=methods, results=public, paired=paired, native_releases=len(native),
                controls_inherited=18, controls_new=0, checks_count=receipt['checks_count'],
                training_performed=False, protocol=report['scope'],
                provenance=dict(report_sha256=sha(report_bytes), audit_sha256=sha(audit_bytes), positions_sha256=sha(frozen_bytes),
                    results_sha256=receipt['results_sha256'], source_sha256=receipt['source_sha256'],
                    prior_report_sha256=binding['report_sha256'], prior_audit_sha256=binding['audit_sha256']))
