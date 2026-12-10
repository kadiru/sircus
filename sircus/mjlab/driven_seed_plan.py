"""Three audited moving-arm corrections, added without replacing old recipes.

At new bucket coordinates these are proposal seeds, never a certified solution.
Only an exactly equal source coordinate may reuse its authenticated joint branch,
and that branch's entire approach is geometrically checked again before preview.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path

from .benchmark_verify import contained, digest, read, sha
from .expanded_actions import WIDE_BOUNDS
from .expanded_selector_plan import key

VERSION = 'sircus-driven-seed-plan-v1'
MENU_KEYS = ('driven_menu_version', 'driven_seeds', 'driven_source_binding')
TRANSFERS = (0., 1., .5)
RULE = dict(version=VERSION, cases=['04', '06', '10'], confirmation_repeats=3,
    transfer_fractions=list(TRANSFERS), priority_candidates=3, maximum_added_candidates=9,
    old_menu='Unchanged prefix; no existing recipe removed',
    check_order='Three nearest-source correction proposals first, then unchanged neural order',
    exact_reuse='Exact numeric bucket equality only; reauthenticate and recheck full sampled path',
    new_targets='Historical joints are hints; fresh IK and complete path proofs required',
    selection='Unchanged revised rule; unchanged current checked lane remains fallback',
    bounds=copy.deepcopy(WIDE_BOUNDS), minimum_bucket_board_distance_m=.15,
    training_performed=False, outcome_adaptation=False)


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _normalize_source(directory, contract, report, case):
    from .driven_path_protocol import extract_checked_path
    entries = [s for s in contract['shots'] if s['case'] == case and s['kind'] == 'confirmation']
    _require(len(entries) == 3 and sorted(s['repeat'] for s in entries) == [1, 2, 3],
             'Each moving-arm source requires three exact fresh repeats')
    records = {r['id']: r for r in report['records']}
    manifest = entries[0]['manifest']
    for slot in entries:
        row = records[slot['id']]
        _require(slot['manifest'] == manifest and row['manifest'] == manifest,
                 'A source repeat changed its commanded path')
        _require(row['audit']['capture'] is True and row['audit']['released'] is True
                 and not row['audit'].get('invalid_physics', False),
                 'Every moving-arm repeat must have an audited valid capture')
    search = Path(contract['confirmation_from']['directory'])
    for name in ('contract', 'report', 'audit'):
        _require(sha(search/(name+'.json')) == contract['confirmation_from'][name+'_sha256'],
                 'Source discovery evidence changed')
    source = next(s for s in read(search/'contract.json')['shots']
                  if s['id'] == entries[0]['source_parent_id'])
    _require(source['manifest'] == manifest, 'Confirmation differs from its discovery')
    request_file, proof_root = contained(search, source['request_file']), contained(search, source['proof_root'])
    actual = extract_checked_path(request_file, proof_root, home=contract['home'],
        scene=contract['scene'], sources=contract['prior']['records'])
    _require(actual == manifest, 'Source proof closure changed')
    request = manifest['request']
    routes = [records[s['id']]['audit']['route'] for s in entries]
    _require(all(records[s['id']]['row']['route_class'] == route for s, route in zip(entries, routes)),
             'Audited source route differs from its measured row')
    return dict(id='driven-confirmed-'+case, case=case,
        bucket_xy_m=copy.deepcopy(request['bucket_xy_m']), values=copy.deepcopy(request['values']),
        board_heading_offset_deg=request['board_heading_offset_deg'], board_twist_deg=request['board_twist_deg'],
        seed_q10=copy.deepcopy(request['selected_q10']), seed_q14=copy.deepcopy(request['selected_q14']),
        intended_route='table' if any('table' in route for route in routes) else 'direct',
        observed_routes=routes, manifest=copy.deepcopy(manifest), request_file=str(request_file),
        proof_root=str(proof_root), repeat_ids=[s['id'] for s in entries],
        repeat_sha256=[digest(records[s['id']]) for s in entries],
        confirmation_directory=str(directory.resolve()))


def build_driven_seeds(recovery_confirmation, last_confirmation):
    from .driven_recovery_study import audited_report as recovery_audit
    from .driven_last_miss_study import audited_report as last_audit
    seeds, sources, context = [], [], None
    for path, reader, cases in ((recovery_confirmation, recovery_audit, ('04', '06')),
                                (last_confirmation, last_audit, ('10',))):
        directory = Path(path)
        contract, report, receipt = reader(directory)
        _require(contract['stage'] == 'confirmation', 'Completed confirmation evidence required')
        current = {name: contract[name] for name in ('scene', 'assets', 'calibration', 'home', 'prior', 'identity')}
        if context is not None:
            _require(current == context, 'Moving-arm sources use different simulation contexts')
        context = current
        sources.append(dict(directory=str(directory.resolve()),
            files={name+'.json': sha(directory/(name+'.json')) for name in ('contract', 'report', 'audit')},
            contract_fingerprint=contract['fingerprint'], checks_count=receipt['checks_count']))
        seeds.extend(_normalize_source(directory, contract, report, case) for case in cases)
    binding = dict(version=VERSION, sources=sources, context=context, rule=copy.deepcopy(RULE),
        seeds_sha256=digest(seeds), known_bucket_positions_m=[s['bucket_xy_m'] for s in seeds])
    validate_bundle(seeds, binding)
    return seeds, binding


def validate_bundle(seeds, binding):
    _require(binding.get('version') == VERSION and binding.get('rule') == RULE,
             'Unknown moving-arm source rule')
    _require(len(seeds) == 3 and [s['case'] for s in seeds] == ['04', '06', '10']
             and digest(seeds) == binding['seeds_sha256'], 'Moving-arm source bundle changed')
    for seed in seeds:
        request = seed['manifest']['request']
        for name in ('values', 'bucket_xy_m', 'board_heading_offset_deg', 'board_twist_deg'):
            _require(seed[name] == request[name], 'Source proposal differs from confirmed command')
        for arm in ('10', '14'):
            _require(seed['seed_q'+arm] == request['selected_q'+arm], 'Source joint hint changed')


def configure(libraries, seeds, binding):
    validate_bundle(seeds, binding)
    _require(not any(k in libraries for k in MENU_KEYS), 'Already configured moving-arm menu')
    return dict(copy.deepcopy(libraries), driven_menu_version=VERSION,
                driven_seeds=copy.deepcopy(seeds), driven_source_binding=copy.deepcopy(binding))


def exact_source(seeds, target):
    """No tolerance: a moved bucket never inherits another world's proof."""
    return next((s for s in seeds if s['bucket_xy_m'] == list(target)), None)


def driven_menu(layout, libraries, checkpoint, base_menu):
    seeds, binding = libraries['driven_seeds'], libraries['driven_source_binding']
    validate_bundle(seeds, binding)
    base = {k: v for k, v in libraries.items() if k not in MENU_KEYS}
    rows = copy.deepcopy(base_menu(layout, base, checkpoint))
    target = layout['bucket_xy_m']
    _require(len(target) == 2 and all(type(v) in (int, float) and math.isfinite(v) for v in target),
             'A finite target is required')
    seen, ids = {key(r) for r in rows}, {r['id'] for r in rows}
    ordered = sorted(seeds, key=lambda s: (math.dist(s['bucket_xy_m'], target), s['id']))
    added = 0
    for source in ordered:
        for fraction in TRANSFERS:
            values = list(source['values'])
            values[:2] = [values[i] + fraction*(target[i]-source['bucket_xy_m'][i]) for i in (0, 1)]
            if (any(not lo <= v <= hi for v, lo, hi in zip(values, WIDE_BOUNDS['low'], WIDE_BOUNDS['high'], strict=True))
                    or math.dist(values[:2], target) <= .15):
                continue
            row = dict(id=f"{layout['id']}-driven-seed-{added:02d}", context_id=layout['id'],
                dataset_split=layout['split'], bucket_xy_m=list(target), values=values,
                board_heading_offset_deg=source['board_heading_offset_deg'], board_twist_deg=source['board_twist_deg'],
                seed_q10=list(source['seed_q10']), seed_q14=list(source['seed_q14']), intended_route=source['intended_route'],
                phase=layout['split'], role=layout['split'], method='driven_confirmed_library',
                group=f'driven_translation_{fraction:g}', transfer_fraction=fraction,
                training_recipe_id=source['id'], training_bucket_xy_m=list(source['bucket_xy_m']),
                training_distance_m=math.dist(target, source['bucket_xy_m']),
                source_observed_route=source['observed_routes'], source_binding_sha256=digest(binding),
                driven_priority=added)
            if key(row) in seen:
                continue
            _require(row['id'] not in ids, 'Moving-arm proposal ID collides with existing menu')
            seen.add(key(row)); ids.add(row['id']); rows.append(row); added += 1
    return rows


def priority_order(checkpoint, proposals, original_order):
    ranked = original_order(checkpoint, proposals)
    priority = sorted((r for r in ranked if 'driven_priority' in r),
                      key=lambda r: r['driven_priority'])[:RULE['priority_candidates']]
    chosen = {r['id'] for r in priority}
    return priority + [r for r in ranked if r['id'] not in chosen]
