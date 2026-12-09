"""Add independently confirmed development shots to the unchanged planner menu.

Historical commanded joints are IK hints, never proof that a new target works.
The old menu remains an exact prefix; the frozen neural and flight rankers,
finite setup-check budget, path checks and native scoring remain unchanged.
"""
from __future__ import annotations

from collections import defaultdict
import copy
import json
import math
from pathlib import Path
import re

from .benchmark_verify import digest, read, sha
from .expanded_actions import WIDE_BOUNDS
from .expanded_selector_plan import key
from .nearby_four_plan import captured, physical_key, authenticate_row
from .postik_ranker_plan import physical_request

VERSION = 'sircus-confirmed-seed-plan-v1'
BINDING_VERSION = 'sircus-confirmed-seed-source-binding-v1'
SOURCE_VERSION = 'sircus-placement-aim-study-v1'
METHODS = ('current', 'expanded')
SEED_COUNT = 22
TRANSFERS = (0., 1., .5)
NEW_LIMIT = SEED_COUNT * len(TRANSFERS)
MINIMUM_BUCKET_BOARD_DISTANCE_M = .12
MENU_KEYS = ('confirmed_menu_version', 'confirmed_seeds', 'confirmed_source_binding')
SOURCE_FILES = ('report.json', 'contract.json', 'evidence-manifest.json', 'preparation.json',
                'source-bank.json', 'slots.json', 'repeat-slots.json', 'rows.jsonl',
                'calibration.json', 'training-prior.json', 'setup-home.json')
_SHA = re.compile(r'[0-9a-f]{64}\Z')


def description():
    return dict(version=VERSION, source_version=SOURCE_VERSION, confirmed_settings=SEED_COUNT,
        preserved_settings=16, newly_confirmed_settings=6, confirmation_repeats=3,
        transfer_fractions=list(TRANSFERS), maximum_added_candidates=NEW_LIMIT,
        minimum_bucket_board_distance_m=MINIMUM_BUCKET_BOARD_DISTANCE_M,
        bounds=copy.deepcopy(WIDE_BOUNDS), old_menu='Unchanged prefix, including IDs and source metadata',
        ordering='Nearest source positions round-robin; fixed/full/half board XY transfer',
        historical_joints='IK hints only; fresh endpoint and approach proofs required',
        gripper_orientation='Existing bucket-facing behavior recomputes yaw for each target',
        fixed=('board height, tilt, gap, heading offset, board twist and source joint hints'),
        neural_checkpoint_changed=False, ranking_changed=False, planning_budget_changed=False,
        training_performed=False, native_outcomes_used_during_selection=False)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _normalized(request, rows, variant, *, initial=None):
    """Keep literal source values and complete command/evidence provenance."""
    setting = physical_key(request)
    _require(len(rows) == 3 and all(captured(row) for row in rows),
             'Each confirmed source needs three unchanged native captures')
    _require(len({row['adapter_directory'] for row in rows}) == 1,
             'Source proof directories differ')
    for row in rows + ([initial] if initial is not None else []):
        observed = dict(row, selected_q10=row['q10'], selected_q14=row['q14'])
        _require(physical_key(observed) == setting, 'Source geometry or held joints changed')
    _require(request.get('intended_route') in ('direct', 'table'), 'Unknown source route intent')
    if initial is not None:
        _require(captured(initial), 'A newly confirmed setting needs a capturing discovery')
    result = dict(
        id='placement-aim:' + request['id'], values=copy.deepcopy(request['values']),
        bucket_xy_m=copy.deepcopy(request['bucket_xy_m']),
        board_heading_offset_deg=request['board_heading_offset_deg'],
        board_twist_deg=request['board_twist_deg'],
        seed_q10=copy.deepcopy(request['selected_q10']), seed_q14=copy.deepcopy(request['selected_q14']),
        intended_route=request['intended_route'],
        observed_routes=[row['board_first_score']['route_class'] for row in rows],
        source_request_id=request['id'], source_request=copy.deepcopy(request),
        source_directory=rows[0]['adapter_directory'], source_variant=variant,
        source_command_sha256=digest(physical_request(request)), source_setting_key=setting,
        source_repeat_ids=[row['id'] for row in rows],
        source_repeat_sha256=[digest(row) for row in rows],
        source_initial_row_id=initial['id'] if initial is not None else None,
        source_initial_row_sha256=digest(initial) if initial is not None else None,
        source_scope='development', repeat_captures=3, repeat_completed=3)
    return result


def build_confirmed_seeds(study, audit):
    """Authenticate all 16 preserved and six newly confirmed source settings.

This reads only the completed immutable source archive. Discovery and each
fresh repeat must bind its request packet, commanded joints, exact setup/path
proofs and dense trace identity; no summary-only positive labels are accepted.
"""
    from .placement_aim_publish import compose
    from .placement_aim_study import schedule, repeat_schedule

    study, audit = Path(study), Path(audit)
    compose(study, audit)  # Includes passed independent audit and all manifest hashes.
    contract, plan = read(study/'contract.json'), read(study/'preparation.json')
    manifest = read(study/'evidence-manifest.json')
    rows = [json.loads(line) for line in (study/'rows.jsonl').read_text().splitlines() if line.strip()]
    by_id = {row['id']: row for row in rows}
    _require(len(by_id) == len(rows), 'Duplicate native release identity')
    slots, repeats = read(study/'slots.json'), read(study/'repeat-slots.json')
    _require(slots == schedule(plan) and repeats == repeat_schedule(plan, rows),
             'Confirmed source schedule differs from frozen preparation')
    commands = {slot['request']['id']: slot['request'] for slot in slots + repeats}
    _require(len(commands) == len(slots) + len(repeats), 'Duplicate scheduled source command')
    source = dict(study=study, manifest=manifest)
    packets, traces = {}, {}

    def authenticate(found):
        for row in found:
            _require(row['id'] in commands, 'Source release is not scheduled')
            authenticate_row(source, commands[row['id']], row, packet_cache=packets, trace_cache=traces)

    seeds = []
    _require(len(plan['preservation']) == 16, 'Exactly sixteen preserved settings required')
    for case in plan['preservation']:
        found = sorted([row for row in rows if row.get('variant') == 'preserve'
                        and row.get('context_id') == case['id']], key=lambda row: row['repeat'])
        _require([row['repeat'] for row in found] == [0, 1, 2], 'Missing unique preservation repeats')
        _require(all(row.get('candidate_id') == case['original']['id'] for row in found),
                 'Preservation identity differs from source command')
        authenticate(found)
        seeds.append(_normalized(case['original'], found, 'preserve'))
    for case in plan['cases']:
        found = [row for row in rows if row.get('variant') == 'search' and row.get('context_id') == case['id']]
        candidates = {request['id']: request for request in case['candidates']}
        discovery = {row['candidate_id']: row for row in found}
        _require(len(discovery) == len(found) and set(discovery) == set(candidates),
                 'Incomplete or duplicate source search observations')
        for identity, request in candidates.items():
            initial = discovery[identity]
            if not captured(initial):
                continue
            found = sorted([row for row in rows if row.get('variant') == 'repeat'
                            and row.get('candidate_id') == identity and row.get('context_id') == case['id']],
                           key=lambda row: row['repeat'])
            _require([row['repeat'] for row in found] == [1, 2, 3], 'Missing unique fresh confirmation repeats')
            authenticate([initial] + found)
            seeds.append(_normalized(request, found, 'repeat', initial=initial))
    seeds.sort(key=lambda seed: seed['id'])
    _require(len(seeds) == SEED_COUNT, 'Expected all 22 confirmed source settings')
    binding = dict(version=BINDING_VERSION, source_version=SOURCE_VERSION, physics_substeps=64,
        scene_sha256=digest(contract['scene']), scene_identity_sha256=digest(contract['identity']),
        contract_fingerprint=contract['fingerprint'], files={name:sha(study/name) for name in SOURCE_FILES},
        audit_sha256=sha(audit), seeds_sha256=digest(seeds), seed_count=SEED_COUNT,
        preserved_count=16, new_count=6)
    validate_bundle(seeds, binding)
    return seeds, binding


def validate_bundle(seeds, binding):
    """Fail closed on partial, altered or internally inconsistent frozen bundles."""
    _require(isinstance(seeds, list) and len(seeds) == SEED_COUNT, 'Expected 22 confirmed seeds')
    _require(binding.get('version') == BINDING_VERSION and binding.get('source_version') == SOURCE_VERSION
             and binding.get('physics_substeps') == 64 and binding.get('seed_count') == SEED_COUNT
             and binding.get('preserved_count') == 16 and binding.get('new_count') == 6,
             'Unsupported confirmed-source binding')
    _require(binding.get('seeds_sha256') == digest(seeds), 'Confirmed seeds differ from their binding')
    _require(set(binding.get('files', {})) == set(SOURCE_FILES), 'Incomplete confirmed source file binding')
    hashes = [binding.get(name) for name in ('scene_sha256', 'scene_identity_sha256',
              'contract_fingerprint', 'audit_sha256')] + list(binding['files'].values())
    _require(all(isinstance(value, str) and _SHA.fullmatch(value) for value in hashes),
             'Malformed confirmed evidence hash')
    _require([seed['id'] for seed in seeds] == sorted({seed['id'] for seed in seeds}),
             'Confirmed seed IDs must be unique and sorted')
    _require(len({seed['source_setting_key'] for seed in seeds}) == len(seeds),
             'Repeated physical source setting')
    _require(sum(seed['source_variant'] == 'preserve' for seed in seeds) == 16
             and sum(seed['source_variant'] == 'repeat' for seed in seeds) == 6,
             'Confirmed source groups differ')
    for seed in seeds:
        request = seed['source_request']
        _require(seed['id'] == 'placement-aim:' + request['id']
                 and seed['source_request_id'] == request['id']
                 and seed['source_scope'] == 'development'
                 and seed['repeat_captures'] == seed['repeat_completed'] == 3,
                 'Source identity or confirmation count changed')
        _require(seed['source_setting_key'] == physical_key(request)
                 and seed['source_command_sha256'] == digest(physical_request(request)),
                 'Confirmed source command changed')
        for field in ('values', 'bucket_xy_m', 'board_heading_offset_deg', 'board_twist_deg', 'intended_route'):
            _require(seed[field] == request[field], 'Normalized source differs: ' + field)
        for arm in (10, 14):
            _require(seed[f'seed_q{arm}'] == request[f'selected_q{arm}'], 'Historical joint hint changed')
        _require(seed['intended_route'] in ('direct', 'table'), 'Unsupported confirmed source route intent')
        _require(len(seed['source_repeat_ids']) == len(set(seed['source_repeat_ids'])) == 3
                 and len(seed['source_repeat_sha256']) == len(seed['observed_routes']) == 3
                 and all(isinstance(value, str) and _SHA.fullmatch(value) for value in seed['source_repeat_sha256']),
                 'Three distinct source repeat identities and hashes required')
        if seed['source_variant'] == 'repeat':
            _require(isinstance(seed['source_initial_row_id'], str)
                     and isinstance(seed['source_initial_row_sha256'], str)
                     and _SHA.fullmatch(seed['source_initial_row_sha256']), 'Capturing discovery binding required')
        else:
            _require(seed['source_initial_row_id'] is None and seed['source_initial_row_sha256'] is None,
                     'Preservation is not a new discovery')


def configure(libraries, seeds, binding):
    """Make an opt-in copy; baseline libraries and old definitions stay untouched."""
    validate_bundle(seeds, binding)
    present = [name in libraries for name in MENU_KEYS]
    if any(present):
        _require(all(present) and libraries['confirmed_menu_version'] == VERSION
                 and libraries['confirmed_seeds'] == seeds and libraries['confirmed_source_binding'] == binding,
                 'Existing confirmed-menu configuration differs')
        return copy.deepcopy(libraries)
    result = copy.deepcopy(libraries)
    result.update(confirmed_menu_version=VERSION, confirmed_seeds=copy.deepcopy(seeds),
                  confirmed_source_binding=copy.deepcopy(binding))
    return result


def source_order(seeds, target):
    """Nearest position first, then round-robin its settings; include every seed."""
    positions = defaultdict(list)
    for seed in seeds:
        positions[tuple(seed['bucket_xy_m'])].append(seed)
    nearest = sorted(positions, key=lambda xy:(math.dist(xy, target), xy))
    for group in positions.values():
        group.sort(key=lambda seed:seed['id'])
    return [positions[xy][i] for i in range(max(map(len, positions.values())))
            for xy in nearest if i < len(positions[xy])]


def confirmed_menu(layout, libraries, checkpoint):
    """Append fixed, fully translated and half-translated confirmed shot proposals."""
    from .neural_shot_plan import menu
    _require(libraries.get('confirmed_menu_version') == VERSION, 'Unknown confirmed shot-menu version')
    seeds, binding = libraries['confirmed_seeds'], libraries['confirmed_source_binding']
    validate_bundle(seeds, binding)
    baseline = {name:value for name, value in libraries.items() if name not in MENU_KEYS}
    rows = copy.deepcopy(menu(layout, baseline, checkpoint))
    seen = {key(row) for row in rows}
    ids = {row['id'] for row in rows}
    target = layout['bucket_xy_m']
    _require(isinstance(target, list) and len(target) == 2
             and all(type(v) in (int, float) and math.isfinite(v) for v in target),
             'Finite two-coordinate target required')
    phase = 'test' if layout['split'] == 'test' else 'train'
    added = 0
    for fraction in TRANSFERS:
        for source in source_order(seeds, target):
            values = list(source['values'])
            values[:2] = [values[i] + fraction * (target[i] - source['bucket_xy_m'][i]) for i in (0, 1)]
            if any(not lo <= value <= hi for value, lo, hi in
                   zip(values, WIDE_BOUNDS['low'], WIDE_BOUNDS['high'], strict=True)):
                continue
            if math.dist(values[:2], target) <= MINIMUM_BUCKET_BOARD_DISTANCE_M:
                continue
            proposal = dict(id=f"{layout['id']}-confirmed-seed-menu-{added:03d}",
                context_id=layout['id'], dataset_split=layout['split'], bucket_xy_m=list(target), values=values,
                board_heading_offset_deg=source['board_heading_offset_deg'], board_twist_deg=source['board_twist_deg'],
                seed_q10=list(source['seed_q10']), seed_q14=list(source['seed_q14']),
                intended_route=source['intended_route'], phase=phase, role=phase,
                method='confirmed_library', group=f'confirmed_translation_{fraction:g}',
                transfer_fraction=fraction, training_recipe_id=source['id'],
                training_bucket_xy_m=list(source['bucket_xy_m']), training_distance_m=math.dist(target, source['bucket_xy_m']),
                source_observed_route=list(source['observed_routes']), source_setting_key=source['source_setting_key'],
                source_command_sha256=source['source_command_sha256'], source_binding_sha256=digest(binding))
            identity = key(proposal)
            if identity in seen:
                continue
            _require(proposal['id'] not in ids, 'Confirmed proposal ID collides with baseline')
            seen.add(identity); ids.add(proposal['id']); rows.append(proposal); added += 1
    _require(added <= NEW_LIMIT, 'Confirmed menu exceeded finite proposal limit')
    return rows
