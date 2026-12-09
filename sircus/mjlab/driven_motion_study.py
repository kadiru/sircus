"""Execute the ten frozen UI shots with held versus actuator-driven arms.

This is a motion-integration comparison, not training or fresh generalization.
Both modes preserve the selected shot, geometry, native64 physics and scorer.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import time

import numpy as np

from .benchmark_verify import contained, digest, read, sha
from .driven_path_protocol import STUDY_VERSION, validate_manifest
from .sweep_worker import atomic

VERSION = 'sircus-driven-motion-comparison-v1'
CORE_SOURCES = ('model.py', 'contact_model.py', 'contact_env.py', 'calibrated_env.py',
    'calibrated_native_log.py', 'corrected_contract.py', 'capture_calibration.py',
    'calibrated_score.py', 'calibrated_score_oracle.py', 'board_first_env.py',
    'board_first_score.py', 'board_first_score_oracle.py', 'table_assisted_score.py',
    'table_assisted_score_oracle.py', 'learning_contract.py', 'learning_ik.py',
    'cell1050_heading_native.py', 'bank_geometry.py', 'admission.py', 'requirements.txt')
SHARED_GEOMETRY_SOURCES = ('sircus/isaac/geometry.py', 'sircus/isaac/rl_contract.py',
                         'sircus/isaac/entry_quality.py', 'sircus/isaac/board_route.py')


def native_identity(measurement, contract):
    """Normalize two metadata storage shapes; never invent runtime option data."""
    if 'native_identity' in measurement:
        return measurement['native_identity']
    protocols = [r['contact_protocol'] for r in measurement['rows']]
    if not protocols or any(p != protocols[0] for p in protocols):
        raise ValueError('Native contact protocol differs within the saved batch')
    # Options/compiled geometry were observed by the running environment. Scene
    # identity comes from the frozen input; both are explicit in the report.
    return dict(effective_options=measurement['effective_options'],
        compiled_geometry=measurement['compiled_geometry'], scene_sha256=digest(contract['scene']),
        board_mode=protocols[0]['board_mode'], gravity_mode=protocols[0]['gravity_mode'])


def common_physics_sources(producers):
    required = ['sircus/mjlab/' + name for name in CORE_SOURCES] + list(SHARED_GEOMETRY_SOURCES)
    current = producers['held']
    for key in required:
        if key not in current or current[key] != producers['driven'].get(key):
            raise ValueError('Held/driven frozen physics or scoring source differs: ' + key)
    return {key: current[key] for key in required}


def audit_assets(contract):
    """Read-only end-audit of pinned URDFs, poses and collision meshes."""
    from .learning_solve import required_asset_paths
    assets = Path(contract['assets']).resolve()
    expected = contract['identity']['asset_sha256']
    required = required_asset_paths(assets)
    if not set(required) <= set(expected):
        raise ValueError('Frozen identity omits required runtime collision assets')
    observed = {}
    for name, checksum in expected.items():
        observed[name] = sha(contained(assets.parent, name))
        if observed[name] != checksum:
            raise ValueError('Pinned runtime asset changed: ' + name)
    return dict(asset_sha256=observed, required_paths=required,
        scope='Read-only asset hashes observed at end audit; runtime compiled geometry/options also recorded by both methods')


def contract_at(output):
    contract = read(output / 'contract.json')
    if digest({k: v for k, v in contract.items() if k != 'fingerprint'}) != contract['fingerprint']:
        raise ValueError('Frozen matched shots changed')
    if (contract['version'] != STUDY_VERSION or contract['methods'] != ['held', 'driven']
            or len(contract['shots']) != 10 or contract['physics_substeps'] != 64
            or len({s['case'] for s in contract['shots']}) != 10
            or contract['maximum_evaluation_releases'] != 20
            or contract['attempts_per_method_per_position'] != 1):
        raise ValueError('Exactly ten matched native64 shots required')
    for shot in contract['shots']:
        validate_manifest(shot['manifest'])
        if (shot['manifest']['request']['bucket_xy_m'] != shot['bucket_xy_m']
                or shot['manifest']['scene_sha256'] != digest(contract['scene'])
                or shot['manifest']['home_sha256'] != contract['home']['sha256']):
            raise ValueError('Frozen shot scene, home or placement changed')
    return contract


def held_batch(contract, directory):
    from .board_first_env import make_environment
    from .cell1050_heading_native import HeadingEndpoints
    from .expanded_actions import WIDE_BOUNDS
    from .learning_contract import constraints
    shots = contract['shots']
    requests = [s['manifest']['request'] for s in shots]
    bucket = np.asarray([r['bucket_xy_m'] for r in requests])
    values = np.asarray([r['values'] for r in requests])
    q10 = np.asarray([r['selected_q10'] for r in requests])
    q14 = np.asarray([r['selected_q14'] for r in requests])
    env = make_environment(contract['scene'], Path(contract['assets']), contract['calibration']['score_config'],
                           n=len(shots), bounds=WIDE_BOUNDS, substeps=64)
    env.ik = HeadingEndpoints(env.scene, bucket, values, q10, q14,
        [r['board_heading_offset_deg'] for r in requests], [r['board_twist_deg'] for r in requests], env.device)
    rows, timing = env.run(bucket, values, constraints(len(shots)), record=True)
    rows = [dict(request, **row) for request, row in zip(requests, rows, strict=True)]
    for row, a, b in zip(rows, q10, q14, strict=True):
        if (row['native_initial_q10'] != a.astype(np.float32).astype(float).tolist()
                or row['native_initial_q14'] != b.astype(np.float32).astype(float).tolist()):
            raise ValueError('Held control changed the selected joint branch')
    archive = directory / 'held-flight.npz'
    np.savez_compressed(archive, **env.last_arrays, record_ids=np.asarray([r['id'] for r in rows]))
    for i, row in enumerate(rows):
        row.update(native_cache_file=archive.name, native_cache_sha256=sha(archive), native_cache_row=i)
    identity = dict(effective_options=env.effective_options, compiled_geometry=env.compiled_geometry,
        scene_sha256=digest(env.scene), board_mode=env.board_mode, gravity_mode=env.gravity_mode)
    atomic(directory / 'held-measurement.json', dict(version=VERSION, rows=rows, timing=timing,
                                                   native_identity=identity))
    return rows, timing


def run_method(output, method, wait_s):
    from .corrected_grid import source_manifest
    from .driven_environment import DrivenEnvironment, PROTOCOL, save_driven_batch
    from .expanded_actions import WIDE_BOUNDS
    from .gpu_slot import gpu_slot
    from .intergrid_system_study import require_storage
    if method not in ('held', 'driven'):
        raise ValueError('Known matched execution mode required')
    contract = contract_at(output)
    directory = output / method
    directory.mkdir(exist_ok=False)
    atomic(directory / 'started.json', dict(version=VERSION, method=method,
        contract_sha256=sha(output / 'contract.json'), motion_protocol=PROTOCOL,
        source_sha256=source_manifest(Path(__file__).resolve().parents[2]),
        request_fingerprints=[s['manifest']['fingerprint'] for s in contract['shots']]))
    require_storage(output)
    def progress(event):
        atomic(directory / 'progress.json', event)
        print(json.dumps(event), flush=True)
    with gpu_slot('/home/kadir/sircus-isaac/scene.lock', timeout_s=wait_s, poll_s=1, notify=progress):
        if method == 'held':
            rows, timing = held_batch(contract, directory)
        else:
            env = DrivenEnvironment(contract['scene'], Path(contract['assets']), contract['calibration']['score_config'],
                                    n=10, bounds=WIDE_BOUNDS, substeps=64)
            rows, timing = env.run([s['manifest'] for s in contract['shots']], record=True, progress=progress)
            save_driven_batch(env, rows, timing, directory)
    progress(dict(status='completed', method=method, attempts=len(rows),
        released=sum(bool(r['native_release']) for r in rows),
        captures=sum(bool(r.get('route_success')) and not r.get('invalid_physics', False) for r in rows), timing=timing))


def audit(output):
    from .driven_motion_audit import audit_motion, audit_flight, summarize_pairs, VERSION as AUDIT_VERSION
    contract = contract_at(output)
    records, checks_count, identities, producers = [], 0, {}, {}
    for method in ('held', 'driven'):
        directory = output / method
        measurement = read(directory / (method + '-measurement.json'))
        started = read(directory / 'started.json')
        if started['contract_sha256'] != sha(output / 'contract.json'):
            raise ValueError('Execution input changed')
        if (started['method'] != method or started['request_fingerprints'] !=
                [s['manifest']['fingerprint'] for s in contract['shots']]):
            raise ValueError('Frozen execution selection/order changed')
        producers[method] = started['source_sha256']
        identity = native_identity(measurement, contract)
        if (identity['scene_sha256'] != digest(contract['scene'])
                or identity['board_mode'] != 'articulated' or identity['gravity_mode'] != 'passive_only'
                or identity['effective_options']['substeps'] != 64):
            raise ValueError('Native physics or scene identity changed')
        identities[method] = identity
        if len(measurement['rows']) != 10:
            raise ValueError('Incomplete matched execution')
        with np.load(directory / (method + '-flight.npz'), allow_pickle=False) as archive:
            arrays = {k: archive[k] for k in archive.files}
        motion = None
        if method == 'driven':
            with np.load(directory / 'driven-motion.npz', allow_pickle=False) as archive:
                motion = {k: archive[k] for k in archive.files}
        for i, (shot, row) in enumerate(zip(contract['shots'], measurement['rows'], strict=True)):
            if (row['id'] != shot['manifest']['request']['id'] or str(arrays['record_ids'][i]) != row['id']
                    or row['native_cache_row'] != i or row['native_cache_file'] != method + '-flight.npz'
                    or sha(contained(directory, row['native_cache_file'])) != row['native_cache_sha256']):
                raise ValueError('Native shot identity or saved evidence changed')
            if method == 'held':
                for role in ('q10', 'q14'):
                    wanted = np.asarray(shot['manifest']['request']['selected_' + role], dtype=np.float32).astype(float).tolist()
                    if row['native_initial_' + role] != wanted:
                        raise ValueError('Held control changed selected joints')
            verified = audit_flight(shot['manifest'], row, arrays, i, contract['scene'], contract['calibration']['score_config'])
            if method == 'driven':
                if (row['motion_cache_file'] != 'driven-motion.npz' or row['motion_cache_row'] != i
                        or str(motion['record_ids'][i]) != row['id']
                        or sha(contained(directory, row['motion_cache_file'])) != row['motion_cache_sha256']):
                    raise ValueError('Saved motion evidence changed')
                verified['motion'] = audit_motion(shot['manifest'], row, motion, i,
                    scene=contract['scene'], assets=Path(contract['assets']))
                checks_count += verified['motion']['checks_count']
            checks_count += verified['checks_count']
            records.append(dict(case=shot['case'], method=method, row=row, audit=verified))
    if identities['held'] != identities['driven']:
        raise ValueError('Held/driven runtime physics options or compiled collision geometry differ')
    common_sources = common_physics_sources(producers)
    assets_verified = audit_assets(contract)
    comparison = summarize_pairs(contract, records)
    report = dict(version=VERSION, status='completed', contract_sha256=sha(output / 'contract.json'),
                  comparison=comparison, records=records, training_performed=False, physics_substeps=64,
                  native_identity=identities['held'], source_sha256_by_method=producers,
                  common_physics_source_sha256=common_sources, asset_verification=assets_verified)
    atomic(output / 'report.json', report)
    files = {str(p.relative_to(output)): sha(p) for method in ('held', 'driven')
             for p in (output / method).iterdir() if p.suffix in ('.json', '.npz')}
    atomic(output / 'audit.json', dict(version=AUDIT_VERSION, status='passed', checks_count=checks_count,
        report_sha256=sha(output / 'report.json'), contract_sha256=sha(output / 'contract.json'),
        evidence=files, comparison=comparison))
    print(json.dumps(dict(comparison=comparison, checks_count=checks_count)), flush=True)


def display(output, acceptance, destination):
    contract = contract_at(output)
    report, audited = read(output / 'report.json'), read(output / 'audit.json')
    if (audited['status'] != 'passed' or audited['report_sha256'] != sha(output / 'report.json')
            or audited['contract_sha256'] != sha(output / 'contract.json')
            or report['contract_sha256'] != sha(output / 'contract.json')):
        raise ValueError('Audited results required before publication')
    for name, checksum in audited['evidence'].items():
        if sha(contained(output, name)) != checksum:
            raise ValueError('Audited native evidence changed before publication: ' + name)
    for name, checksum in contract['acceptance_files'].items():
        if sha(contained(acceptance, name)) != checksum:
            raise ValueError('Historical acceptance changed before publication: ' + name)
    parent = {r['case']: r for r in read(acceptance / 'report.json')['results'] if r['planner'] == 'revised'}
    results, replay_manifest = [], {}
    replay_directory = destination.parent / 'motion-replays'
    replay_directory.mkdir(parents=True, exist_ok=True)
    measurements = {method: read(output / method / (method + '-measurement.json'))
                    for method in {r['method'] for r in report['records']}}
    for item in report['records']:
        row, verified = item['row'], item['audit']
        case, mode = item['case'], item['method']
        preview = copy.deepcopy(parent[case]['preview'])
        measured = measurements[mode]
        with np.load(output / mode / row['native_cache_file'], allow_pickle=False) as archive:
            times = archive['time_s'][::256]
            positions = archive['position_m'][::256, row['native_cache_row']]
        replay = dict(preview, status='completed' if verified['released'] else 'blocked',
            capture=verified['capture'], released=verified['released'],
            outcome=verified['route'] if verified['capture'] else 'invalid_physics' if verified['invalid_physics']
                else 'flight_miss' if verified['released'] else 'release_blocked',
            reason=row.get('release_block_reason'), retention_s=verified.get('max_retention_s', 0.),
            trajectory=[dict(time=float(t), ball=p.tolist()) for t, p in zip(times, positions, strict=True)] if verified['released'] else [],
            motion_trace=row.get('motion_trace'), settle_gate=row.get('settle_gate'),
            approach_duration_s=row.get('approach_duration_s'), settling_duration_s=row.get('settling_duration_s'),
            idealized_grasp=mode == 'driven')
        replay['provenance'] = dict(preview['provenance'], native_cache_sha256=row['native_cache_sha256'],
            native_release_id=row['id'], motion_cache_sha256=row.get('motion_cache_sha256'),
            execution_mode=mode, scoring_version='sircus-board-first-native-capture-v4',
            comparison_report_sha256=sha(output / 'report.json'), comparison_audit_sha256=sha(output / 'audit.json'),
            computational_source_sha256=digest(report['source_sha256_by_method'][mode]),
            scope='Measured actuator motion, idealized carried ball, settle and free flight' if mode == 'driven'
                else 'Fresh matched held-endpoint control drop')
        replay_id = case + '-' + mode
        if case not in {f'{i:02d}' for i in range(1, 11)} or mode not in ('held', 'driven'):
            raise ValueError('Invalid replay publication identity')
        replay_path = replay_directory / (replay_id + '.json')
        raw = (json.dumps(replay, separators=(',', ':'), allow_nan=False) + '\n').encode()
        temporary = replay_path.with_suffix('.json.tmp')
        temporary.write_bytes(raw)
        temporary.replace(replay_path)
        replay_sha = sha(replay_path)
        replay_manifest[replay_id] = dict(file=replay_path.name, sha256=replay_sha)
        results.append(dict(case=case, mode=mode, bucket_xy_m=row['bucket_xy_m'],
            shot_sha256=preview['provenance']['request_sha256'], capture=verified['capture'], released=verified['released'],
            retention_s=replay['retention_s'], outcome=replay['outcome'], reason=replay['reason'],
            duration_s=row['motion_trace']['frames'][-1]['time'] if mode == 'driven' else 4.,
            batch_execution_wall_s=measured['timing']['seconds'], settle_gate=row.get('settle_gate'),
            approach_duration_s=row.get('approach_duration_s'), settling_duration_s=row.get('settling_duration_s'),
            replay_url='/api/driven-replays/' + replay_id, replay_sha256=replay_sha))
    atomic(replay_directory/'manifest.json', dict(version='sircus-driven-replay-manifest-v1', replays=replay_manifest))
    payload = dict(version='sircus-driven-motion-comparison-display-v1', status='completed', audit_status='passed',
        positions=10, physics_substeps=64, training_performed=False, results=results,
        checks_count=audited['checks_count'], historical=report['comparison']['historical'],
        provenance=dict(report_sha256=sha(output / 'report.json'), audit_sha256=sha(output / 'audit.json'),
            positions_sha256=contract['acceptance_files']['positions.json'],
            replay_manifest_sha256=sha(replay_directory/'manifest.json'),
            source_sha256=digest(read(output / 'driven/started.json')['source_sha256'])))
    atomic(destination, payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--phase', choices=('held', 'driven', 'audit', 'display'), required=True)
    parser.add_argument('--wait-s', type=int, default=300)
    parser.add_argument('--acceptance', type=Path)
    parser.add_argument('--display', type=Path)
    args = parser.parse_args()
    if args.phase in ('held', 'driven'):
        run_method(args.output, args.phase, args.wait_s)
    elif args.phase == 'audit':
        audit(args.output)
    else:
        if args.acceptance is None or args.display is None:
            parser.error('display requires --acceptance and --display')
        display(args.output, args.acceptance, args.display)


if __name__ == '__main__':
    main()
