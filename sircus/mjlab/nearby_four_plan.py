"""Audited version-4 teachers for four remaining known bucket positions.

Only empirical native captures qualify as teachers. Source geometry and joint
vectors provide starting guesses; no source endpoint/path proof is reused for
a changed target. Every original observation remains immutable.
"""
from __future__ import annotations

from collections import defaultdict
import copy
import json
import math
from pathlib import Path

from .benchmark_verify import contained, digest, read, sha
from .postik_ranker_plan import physical_request
from . import nearby_transfer_plan as previous

VERSION = 'sircus-nearby-four-study-v1'
CASE_IDS = tuple('postik-test-' + x for x in ('17', '32', '34', '49'))
SCORE_VERSION = 'sircus-board-first-native-capture-v4'
SOURCE_VERSIONS = {'target': 'sircus-checked-alternatives-study-v1',
                   'source': 'sircus-postik-capture-ranker-study-v1'}
SEARCH_RULE = dict(copy.deepcopy(previous.SEARCH_RULE), version='sircus-nearby-four-menu-v1',
    source_seeds_per_case=8, maximum_initial_checks=88, maximum_full_checks=96,
    maximum_total_native_releases=359, cpu_workers=4,
    repeat_rule='Every valid version-4 capture receives three fresh unchanged repeats',
    teacher_scope='Audited version-4 captures; later table, robot and other contacts allowed',
    selection='Eight nearby sources including up to three confirmed sources; unchanged transforms reserved, then source/family diversity',
    scope='Four known development misses; no model training or live promotion')
DELTAS = previous.DELTAS
nearest_sources = previous.nearest_sources
reserved_sources = previous.reserved_sources
bank_summary = previous.bank_summary


def captured(row):
    """Post-board robot/table rebounds are accepted by the version-4 scorer."""
    score = row.get('board_first_score', {})
    return (row.get('native_release') is True and row.get('invalid_physics') is False
            and score.get('scoring_version') == SCORE_VERSION
            and score.get('invalid_physics') is False and score.get('route_success') is True)


def physical_key(request):
    """Exact physical settings, including joint branch; no observation metadata."""
    names = ('bucket_xy_m', 'values', 'board_heading_offset_deg', 'board_twist_deg',
             'selected_q10', 'selected_q14')
    values = {name: request[name] for name in names}
    for name, size in (('bucket_xy_m', 2), ('values', 5), ('selected_q10', 6), ('selected_q14', 6)):
        vector = values[name]
        if (not isinstance(vector, list) or len(vector) != size
                or any(type(x) not in (int, float) or not math.isfinite(x) for x in vector)):
            raise ValueError('Invalid physical command vector: ' + name)
    for name in ('board_heading_offset_deg', 'board_twist_deg'):
        if type(values[name]) not in (int, float) or not math.isfinite(values[name]):
            raise ValueError('Invalid physical orientation')
    return digest(values)


def audited_source(study, audit_path, key):
    from .preserved_shot_study import audited_binding
    study = Path(study)
    authenticated = audited_binding(study, audit_path)
    report, contract = read(study/'report.json'), read(study/'contract.json')
    audit = read(audit_path)
    if (contract.get('version') != SOURCE_VERSIONS[key] or contract.get('physics_substeps') != 64
            or report.get('phase') != 'completed' or type(audit.get('checks_count')) is not int
            or audit['checks_count'] <= 0
            or digest({k:v for k,v in contract.items() if k != 'fingerprint'}) != contract.get('fingerprint')):
        raise ValueError('Expected independently audited native64 source: ' + key)
    files = ('report.json', 'contract.json', 'evidence-manifest.json', 'choices.json',
             'rows.jsonl', 'layouts.json', 'calibration.json', 'training-prior.json', 'setup-home.json')
    if key == 'target': files += ('candidate-pools.json',)
    manifest = read(study/'evidence-manifest.json')
    binding = {name:sha(contained(study,name)) for name in files}
    binding['audit'] = sha(audit_path)
    for name in files:
        if name not in ('report.json', 'evidence-manifest.json') and manifest.get(name) != binding[name]:
            raise ValueError('Source file omitted from audited manifest: ' + name)
    rows = [json.loads(line) for line in (study/'rows.jsonl').read_text().splitlines() if line]
    if len({r['id'] for r in rows}) != len(rows): raise ValueError('Duplicate source release identity')
    return dict(study=study, report=report, contract=contract, binding=binding,
                authenticated=authenticated, rows=rows, manifest=manifest,
                choices=read(study/'choices.json')['slots'])


def authenticate_row(source, request, row, *, packet_cache=None, trace_cache=None):
    """Bind full canonical request, observed arm commands, proofs and trace ID."""
    import numpy as np
    packet_cache = {} if packet_cache is None else packet_cache
    trace_cache = {} if trace_cache is None else trace_cache
    if row.get('native_release') is not True or row.get('action_substituted') is not False:
        raise ValueError('Teacher or original was not released unchanged')
    for name in ('bucket_xy_m', 'values', 'board_heading_offset_deg', 'board_twist_deg'):
        if request[name] != row[name]: raise ValueError('Source action differs: ' + name)
    for arm in (10, 14):
        if request[f'selected_q{arm}'] != row[f'q{arm}']:
            raise ValueError('Source held joints differ')
    score = row.get('board_first_score', {})
    if score.get('scoring_version') != SCORE_VERSION or row.get('board_first_scalar_audit_passed') is not True:
        raise ValueError('Source lacks audited version-4 outcome')
    root = source['study']; manifest = source['manifest']; directory = row['adapter_directory']
    for prefix, observed in (('context_resolution','context_resolution'), ('prepared_connection','connection')):
        relative, checksum = request[prefix+'_file'], request[prefix+'_sha256']
        if (row[observed+'_file'], row[observed+'_sha256']) != (relative, checksum):
            raise ValueError('Source observation proof differs')
        name = str(Path(directory)/relative)
        if manifest.get(name) != checksum or sha(contained(root,name)) != checksum:
            raise ValueError('Source proof changed')
    name = row['request_packet']; path = contained(root,name)
    if manifest.get(name) != row['request_packet_sha256'] or sha(path) != row['request_packet_sha256']:
        raise ValueError('Source command packet changed')
    if name not in packet_cache: packet_cache[name] = read(path)['rows']
    commands = [r for r in packet_cache[name] if r['id'] == row['id']]
    if len(commands) != 1 or physical_request(commands[0]) != physical_request(request):
        raise ValueError('Full canonical source command differs from released packet')
    name = str(Path(directory)/row['native_cache_file']); path = contained(root,name)
    if manifest.get(name) != row['native_cache_sha256'] or sha(path) != row['native_cache_sha256']:
        raise ValueError('Source dense trace changed')
    if name not in trace_cache:
        with np.load(path, allow_pickle=False) as data:
            trace_cache[name] = (data['record_ids'].tolist(), data['position_m'][0].tolist())
    ids, positions = trace_cache[name]; col = row['native_cache_row']
    if type(col) is not int or col < 0 or col >= len(ids) or ids[col] != row['id'] or positions[col] != row['native_initial_ball_center_m']:
        raise ValueError('Source dense trace row identity differs')


def source_entry(key, source, request, rows):
    if not rows or not any(captured(r) for r in rows):
        raise ValueError('A teacher needs observed version-4 capture')
    if len({r['adapter_directory'] for r in rows}) != 1:
        raise ValueError('Source proof namespace changed')
    successes = sum(captured(r) for r in rows)
    confirmed = len(rows) == 3 and successes == 3 and key == 'target'
    return dict(id=key+':'+request['id'], study_key=key, source_study_key=key,
        source_request=copy.deepcopy(request), source_directory=rows[0]['adapter_directory'],
        source_row_ids=[r['id'] for r in rows], source_row_sha256=[digest(r) for r in rows],
        source_proofs={request[k+'_file']:request[k+'_sha256'] for k in ('context_resolution','prepared_connection')},
        repeat_captures=successes, repeat_completed=len(rows),
        strength='confirmed_3_of_3' if confirmed else 'single_capture',
        bucket_xy_m=copy.deepcopy(request['bucket_xy_m']), source_binding=copy.deepcopy(source['binding']),
        observed_routes=[r['board_first_score']['route_class'] for r in rows],
        observed_captures=[captured(r) for r in rows],physical_key=physical_key(request))


def source_inputs(a):
    """Four failed originals; deduplicated nearby successes plus three 3/3 shots."""
    sources={key:audited_source(getattr(a,key+'_study'),getattr(a,key+'_audit'),key) for key in ('target','source')}
    target, parent=sources['target'],sources['source']
    if target['contract'].get('source_parent') != parent['authenticated']:
        raise ValueError('Target diagnosis does not derive from this exact audited comparison')
    for name in ('scene','identity'):
        if target['contract'][name] != parent['contract'][name]: raise ValueError('Source scene identity differs')
    for name in ('calibration.json','training-prior.json','setup-home.json'):
        if target['binding'][name] != parent['binding'][name]: raise ValueError('Source calibrated inputs differ')
    comparison = target['report']['comparison']['positions']
    unresolved = [p['id'] for p in comparison if p['capturing_settings'] == 0]
    if tuple(unresolved) != CASE_IDS: raise ValueError('Expected exactly the four remaining misses')
    target_rows={r['id']:r for r in target['rows']}; pools=read(target['study']/'candidate-pools.json')
    cases=[];bank=[]; packet_cache={};trace_cache={}
    for result in comparison:
        identity=result['id']; pool=pools[identity]
        for index,request in enumerate(pool['candidates']):
            slots=sorted([s for s in target['choices'] if s['context_id']==identity and s['candidate_index']==index],
                         key=lambda s:s['repeat_index'])
            if [s['repeat_index'] for s in slots] != [0,1,2]: raise ValueError('Expected three observed target repeats')
            rows=[target_rows[s['id']] for s in slots]
            for slot,row in zip(slots,rows,strict=True):
                if physical_request(slot['request']) != physical_request(request): raise ValueError('Target canonical command changed')
                authenticate_row(target, request, row, packet_cache=packet_cache,trace_cache=trace_cache)
            actual=sum(captured(r) for r in rows)
            recorded=result['candidates'][index]
            if (recorded['candidate_id'],recorded['captures'],recorded['repeats']) != (request['id'],actual,3):
                raise ValueError('Target summary differs from authenticated observations')
            if identity in unresolved and digest(physical_request(request)) == pool['historical_choices']['current']:
                if actual or any(r['invalid_physics'] for r in rows): raise ValueError('Expected valid original misses')
                cases.append(dict(id=identity,original=copy.deepcopy(request),historical=copy.deepcopy(rows[0]),
                    historical_repeats=copy.deepcopy(rows),previous_requests=copy.deepcopy(pool['candidates']),
                    source_directory=rows[0]['adapter_directory'],source_study_key='target'))
            if actual:
                if actual != 3: raise ValueError('Preserved target teachers must have passed all three repeats')
                bank.append(source_entry('target',target,request,rows))
    if tuple(c['id'] for c in cases) != CASE_IDS or len(bank) != 3:
        raise ValueError('Expected four original misses and three confirmed teachers')
    # All method outcomes for the same command are retained; duplicate choices
    # do not masquerade as independent candidate configurations.
    grouped=defaultdict(list); parent_rows={r['id']:r for r in parent['rows']};packet_cache={};trace_cache={}
    for slot in parent['choices']:
        request=slot['request']
        if request is None:continue
        row=parent_rows[slot['id']]
        authenticate_row(parent,request,row,packet_cache=packet_cache,trace_cache=trace_cache)
        grouped[physical_key(request)].append((request,row))
    for group in sorted(grouped.values(),key=lambda xs:min(r['id'] for r,_ in xs)):
        if not any(captured(row) for _,row in group):continue
        request=sorted(group,key=lambda x:x[0]['id'])[0][0]
        rows=[row for _,row in sorted(group,key=lambda x:x[0]['id'])]
        bank.append(source_entry('source',parent,request,rows))
    # Current comparison and new confirmed teachers cannot silently overlap.
    if len({entry['physical_key'] for entry in bank}) != len(bank):
        raise ValueError('Duplicate physical teacher across source studies')
    bank.sort(key=lambda r:r['id'])
    return cases,bank,target['contract'],{key:source['binding'] for key,source in sources.items()}


def preservation_requests(bank):
    result=[copy.deepcopy(s) for s in bank if s['source_study_key']=='target']
    if len(result)!=3 or any(s['strength']!='confirmed_3_of_3' for s in result):
        raise ValueError('Preserve all three previously confirmed settings')
    return result


def select_source_bank(case,bank):
    return reserved_sources(case,bank)


def proposal_menu(case,bank,low,high):
    return previous.proposal_menu(case,select_source_bank(case,bank),low,high)


def preparation_selection(case,bank,proposals,nominal,wrist):
    selected=previous.preparation_selection(case,select_source_bank(case,bank),proposals,nominal,wrist)
    return selected[:SEARCH_RULE['maximum_initial_checks']]


def candidate_command_key(request):
    """Deduplicate negligible numerical noise without collapsing arm branches."""
    return tuple(round(float(x),10) for x in (*request['bucket_xy_m'],*request['values'],
        request['board_heading_offset_deg'],request['board_twist_deg'],
        *request['selected_q10'],*request['selected_q14']))


def candidate_selection(rows,predictions,limit=20,*,previous_requests=()):
    from .board_pose_recovery_study import diversity_key, score_key
    excluded={candidate_command_key(r) for r in previous_requests}
    available=[r for r in rows if candidate_command_key(r) not in excluded]
    zero=[r for r in available if r['delta_index']==0]
    by_seed={}
    for row in sorted(zero,key=lambda r:score_key(r,predictions[r['id']])):
        by_seed.setdefault(row['source_bank_id'],row)
    nearest=sorted(by_seed.values(),key=lambda r:(r['source_distance_m'],r['source_bank_id']))
    confirmed=[r for r in nearest if r['source_strength']=='confirmed_3_of_3'][:3]
    reserved_ids={r['source_bank_id'] for r in confirmed}
    reserve=(confirmed+[r for r in nearest if r['source_bank_id'] not in reserved_ids])[:8]
    for mode in SEARCH_RULE['transforms']:
        family=[r for r in zero if r['transfer_mode']==mode]
        if family:reserve.append(min(family,key=lambda r:(r['source_strength']!='confirmed_3_of_3',score_key(r,predictions[r['id']]))))
    first=[];rest=[];bins=set();commands=set()
    for row in sorted(available,key=lambda r:score_key(r,predictions[r['id']])):
        command=candidate_command_key(row)
        if command in commands:continue
        commands.add(command)
        key=diversity_key(row)
        if key not in bins:bins.add(key);first.append(row)
        else:rest.append(row)
    selected=[];seen=set()
    for row in reserve+first+rest:
        command=candidate_command_key(row)
        if command not in seen:selected.append(row);seen.add(command)
        if len(selected)>=limit:break
    return selected
