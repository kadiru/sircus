"""Bounded new configurations around observed misses and successful neighbours.

The closest misses are development observations, never positive examples.
Only joint seeds transfer; every changed pose needs fresh setup/path proofs.
"""
from __future__ import annotations

from collections import defaultdict
import copy
import json
import math
from pathlib import Path

from .benchmark_verify import contained, digest, read, sha
from . import nearby_four_plan as prior

VERSION = 'sircus-remaining-two-study-v1'
CASE_IDS = ('postik-test-32', 'postik-test-34')
SCORE_VERSION = prior.SCORE_VERSION
FAMILIES = ('near_miss', 'board_placement')
SEARCH_RULE = dict(copy.deepcopy(prior.SEARCH_RULE), version='sircus-remaining-two-menu-v1',
    source_seeds_per_case=7, closest_misses_per_case=3, successful_neighbours_per_case=4,
    maximum_initial_checks=152, maximum_full_checks=160,
    maximum_native_candidates_per_case=32, maximum_total_native_releases=325,
    cpu_workers=2, cpu_case_limit_s=900, preservation_settings=15,
    near_miss_heading_delta_deg=[-12.,-8.,-4.,0.,4.,8.,12.],
    near_miss_tilt_delta_deg=[-4.,-2.,0.,2.,4.],
    near_miss_gap_delta_m=[-.04,0.,.04,.08],
    include_absolute_zero_heading=True,
    measured_adjustments_reserved=True,
    placement_xy_delta_m=[[-.08,0.],[.08,0.],[0.,-.08],[0.,.08],[-.04,-.04],[-.04,.04],[.04,-.04],[.04,.04]],
    placement_height_delta_m=[-.06,.06],
    placement_tilt_gap_pairs=[[0.,0.],[-3.,.04],[3.,-.04]],
    preparation_selection='Equal near-miss/board-placement quotas; source round robin ranked by forecast; up to eight multistart retries',
    selection='Sixteen distinct native settings per family when available; geometric diversity before additional joint branches; unused quota fills from other family',
    miss_selection='Three smallest observed closest-opening distances, reserving the closest arm-free valid board-first miss if available',
    scope='Two known development misses; no model training or live promotion')
captured = prior.captured
physical_key = prior.physical_key
candidate_command_key = prior.candidate_command_key


def closest_misses(rows, limit=3):
    """Select by observed opening distance, allowing later robot/table contacts."""
    eligible=[]
    for row in rows:
        score=row.get('board_first_score',{})
        distance=score.get('closest_opening_distance_m')
        if (row.get('native_release') is True and row.get('invalid_physics') is False
                and score.get('invalid_physics') is False and not captured(row)
                and score.get('scoring_version')==SCORE_VERSION
                and score.get('board_first_confirmed') is True
                and type(distance) in (int,float) and math.isfinite(distance) and distance>=0):
            eligible.append(row)
    ordered=sorted(eligible,key=lambda r:(r['board_first_score']['closest_opening_distance_m'],r['candidate_id']))
    arm_free=[r for r in ordered if r['board_first_score']['robot_contact_steps']==0]
    reserve=arm_free[:1]
    seen={r['candidate_id'] for r in reserve}
    reserve.extend(r for r in ordered if r['candidate_id'] not in seen)
    return sorted(reserve[:limit],key=lambda r:(r['board_first_score']['closest_opening_distance_m'],r['candidate_id']))


def load_nearby(a, parent_bindings, source_contract):
    from .preserved_shot_study import audited_binding
    from .nearby_four_study import schedule, repeat_schedule
    root=Path(a.nearby_study); audit_path=Path(a.nearby_audit)
    authenticated=audited_binding(root,audit_path)
    contract=read(root/'contract.json');report=read(root/'report.json');audit=read(audit_path)
    manifest=read(root/'evidence-manifest.json');plan=read(root/'preparation.json')
    files=('report.json','contract.json','evidence-manifest.json','preparation.json','source-bank.json',
           'slots.json','repeat-slots.json','rows.jsonl','calibration.json','training-prior.json','setup-home.json')
    binding={name:sha(contained(root,name)) for name in files};binding['audit']=sha(audit_path)
    if (contract.get('version')!=prior.VERSION or contract.get('physics_substeps')!=64
            or report.get('phase')!='completed' or audit.get('checks_count',0)<=0
            or contract.get('source_bindings')!=parent_bindings or plan.get('source')!=parent_bindings
            or digest({k:v for k,v in contract.items() if k!='fingerprint'})!=contract.get('fingerprint')):
        raise ValueError('Expected completed nearby-four evidence from the exact parents')
    if any(contract.get(k)!=source_contract.get(k) for k in ('scene','identity')):
        raise ValueError('Nearby search uses a different native scene')
    for name in files:
        if name not in ('report.json','evidence-manifest.json') and manifest.get(name)!=binding[name]:
            raise ValueError('Nearby source missing audited file: '+name)
    for name in ('calibration.json','training-prior.json','setup-home.json'):
        if binding[name]!=parent_bindings['target'][name]:raise ValueError('Nearby calibrated input changed')
    rows=[json.loads(line) for line in (root/'rows.jsonl').read_text().splitlines() if line]
    by_id={r['id']:r for r in rows}
    if len(by_id)!=len(rows):raise ValueError('Duplicate nearby release identity')
    slots=read(root/'slots.json');repeats=read(root/'repeat-slots.json')
    if slots!=schedule(plan) or repeats!=repeat_schedule(plan,rows):
        raise ValueError('Nearby exact release schedule changed')
    source=dict(study=root,report=report,contract=contract,binding=binding,authenticated=authenticated,
                rows=rows,manifest=manifest,plan=plan)
    cache={};traces={}
    for slot in slots+repeats:
        request=slot['request'];row=by_id[request['id']]
        prior.authenticate_row(source,request,row,packet_cache=cache,trace_cache=traces)
    return source


def nearby_entry(source, request, rows, *, miss=False, initial=None):
    if not rows or any(physical_key(request)!=physical_key(dict(r,selected_q10=r['q10'],selected_q14=r['q14'])) for r in rows):
        raise ValueError('Nearby observation differs from source geometry/joints')
    if len({r['adapter_directory'] for r in rows})!=1:raise ValueError('Mixed source proof directories')
    if miss:
        if len(rows)!=1 or closest_misses(rows,1)!=rows:raise ValueError('Expected one valid observed board-first miss')
    elif len(rows)!=3 or not all(captured(r) for r in rows):
        raise ValueError('Expected three fresh confirmed captures')
    result=dict(id=('miss:' if miss else 'nearby:')+request['id'],study_key='nearby',source_study_key='nearby',
        source_request=copy.deepcopy(request),source_directory=rows[0]['adapter_directory'],
        source_row_ids=[r['id'] for r in rows],source_row_sha256=[digest(r) for r in rows],
        source_proofs={request[k+'_file']:request[k+'_sha256'] for k in ('context_resolution','prepared_connection')},
        repeat_captures=sum(captured(r) for r in rows),repeat_completed=len(rows),
        strength='observed_miss' if miss else 'confirmed_3_of_3',bucket_xy_m=copy.deepcopy(request['bucket_xy_m']),
        source_binding=copy.deepcopy(source['binding']),observed_routes=[r['board_first_score']['route_class'] for r in rows],
        observed_captures=[captured(r) for r in rows],physical_key=physical_key(request))
    if miss:
        result['observed_closest_opening_distance_m']=rows[0]['board_first_score']['closest_opening_distance_m']
        result['observed_robot_contact']=rows[0]['board_first_score']['robot_contact_steps']>0
    elif initial is not None:
        if not captured(initial):raise ValueError('Confirmed source needs capturing discovery')
        result['initial_search_row_id']=initial['id']
        result['initial_search_row_sha256']=digest(initial)
    return result


def source_inputs(a):
    originals,bank,contract,bindings=prior.source_inputs(a)
    source=load_nearby(a,bindings,contract)
    if read(source['study']/'source-bank.json')!=bank:raise ValueError('Earlier source bank changed')
    cases=[]; prior_cases={c['id']:c for c in originals}; rows=source['rows']
    for case in source['plan']['cases']:
        search=[r for r in rows if r.get('context_id')==case['id'] and r.get('variant')=='search']
        by_candidate={r['candidate_id']:r for r in search}
        if len(by_candidate)!=len(search) or set(by_candidate)!={c['id'] for c in case['candidates']}:
            raise ValueError('Incomplete or duplicate nearby search results')
        if case['id'] in CASE_IDS:
            if any(captured(r) for r in search):raise ValueError('Expected exactly unresolved target')
            misses=closest_misses(search)
            if len(misses)!=3:raise ValueError('Need three finite observed misses')
            candidate_map={r['id']:r for r in case['candidates']}
            entries=[nearby_entry(source,candidate_map[row['candidate_id']],[row],miss=True) for row in misses]
            bank.extend(entries)
            old=copy.deepcopy(prior_cases[case['id']])
            old['previous_requests']+=copy.deepcopy(case['candidates'])
            old['near_miss_source_ids']=[e['id'] for e in entries]
            old['nearest_miss_observations']=[dict(source_bank_id=e['id'],candidate_id=e['source_request']['id'],
                closest_opening_distance_m=e['observed_closest_opening_distance_m'],robot_contact=e['observed_robot_contact']) for e in entries]
            cases.append(old)
        else:
            for request in case['candidates']:
                initial=by_candidate[request['id']]
                repeats=sorted([r for r in rows if r.get('candidate_id')==request['id'] and r.get('variant')=='repeat'],key=lambda r:r['repeat'])
                if captured(initial):
                    if [r['repeat'] for r in repeats]!=[1,2,3]:raise ValueError('Missing fresh source confirmations')
                    bank.append(nearby_entry(source,request,repeats,initial=initial))
    if tuple(c['id'] for c in cases)!=CASE_IDS:raise ValueError('Expected the two remaining cases')
    if len({e['physical_key'] for e in bank})!=len(bank):raise ValueError('Duplicate physical source command')
    bank.sort(key=lambda r:r['id'])
    preservation_requests(bank)
    return cases,bank,contract,dict(bindings,nearby=source['binding'])


def preservation_requests(bank):
    selected=[copy.deepcopy(s) for s in bank if s['source_study_key']=='target' or
              (s['source_study_key']=='nearby' and s['strength']=='confirmed_3_of_3')]
    if len(selected)!=15 or any(s['strength']!='confirmed_3_of_3' for s in selected):
        raise ValueError('Preserve all fifteen prior confirmed settings')
    return selected


def bank_summary(bank):
    result=prior.bank_summary(bank)
    result['observed_miss_settings']=sum(s['strength']=='observed_miss' for s in bank)
    result['successful_settings']=sum(s['strength']!='observed_miss' for s in bank)
    return result


def select_source_bank(case,bank):
    by_id={s['id']:s for s in bank}
    misses=[by_id[i] for i in case['near_miss_source_ids']]
    successes=[s for s in prior.nearest_sources(case,bank) if s['strength']!='observed_miss'][:4]
    return misses+successes


def proposal_menu(case,bank,low,high):
    target=case['original']['bucket_xy_m'];result=[];seen=set()
    for seed in select_source_bank(case,bank):
        source=seed['source_request'];old=source['values'];shift=[target[i]-source['bucket_xy_m'][i] for i in (0,1)]
        changes=[]
        if seed['strength']=='observed_miss':
            headings=sorted(set(SEARCH_RULE['near_miss_heading_delta_deg']+[-source['board_heading_offset_deg']]))
            for heading in headings:
                for tilt in SEARCH_RULE['near_miss_tilt_delta_deg']:
                    for gap in SEARCH_RULE['near_miss_gap_delta_m']:
                        if heading or tilt or gap:changes.append(('near_miss','aim',0.,0.,0.,tilt,gap,heading))
        offsets=[('retain',0.,0.,0.),('blend',shift[0]/2,shift[1]/2,0.),('translate',shift[0],shift[1],0.)]
        offsets += [('shift',dx,dy,0.) for dx,dy in SEARCH_RULE['placement_xy_delta_m']]
        offsets += [('height',0.,0.,dz) for dz in SEARCH_RULE['placement_height_delta_m']]
        for mode,dx,dy,dz in offsets:
            for tilt,gap in SEARCH_RULE['placement_tilt_gap_pairs']:
                changes.append(('board_placement',mode,dx,dy,dz,tilt,gap,0.))
        for delta_index,(family,mode,dx,dy,height,tilt,gap,heading) in enumerate(changes):
            values=[old[0]+dx,old[1]+dy,old[2]+height,old[3]+tilt,old[4]+gap]
            angle=source['board_heading_offset_deg']+heading
            if any(v<lo or v>hi for v,lo,hi in zip(values,low,high,strict=True)) or abs(angle)>180:continue
            if math.dist(values[:2],target)<=SEARCH_RULE['minimum_bucket_board_distance_m']:continue
            # Preserve different seed joint branches, but remove duplicate geometry from the same seed.
            key=(seed['id'],tuple(round(v,12) for v in values),round(angle,12))
            if key in seen:continue
            seen.add(key)
            result.append(dict(id=f"{case['id']}-remaining-{len(result):04d}",context_id=case['id'],
                values=values,bucket_xy_m=list(target),board_heading_offset_deg=angle,
                board_twist_deg=source.get('board_twist_deg',0.),phase='search',role='diagnostic',method='remaining_two',
                intended_route=source.get('intended_route','direct'),group=family,search_family=family,
                seed_q10=list(source['selected_q10']),seed_q14=list(source['selected_q14']),
                source_request_id=source['id'],source_bank_id=seed['id'],source_strength=seed['strength'],
                source_distance_m=math.dist(target,source['bucket_xy_m']),transfer_mode=mode,
                transfer_fraction={'retain':0.,'blend':.5,'translate':1.}.get(mode,0.),
                parameter_delta=dict(x_m=dx,y_m=dy,height_m=height,tilt_deg=tilt,gap_m=gap,heading_deg=heading),
                delta_index=delta_index,source_observed_closest_opening_m=seed.get('observed_closest_opening_distance_m'),
                source_observed_robot_contact=seed.get('observed_robot_contact')))
    return result


def _round_robin(groups):
    return [group[i] for i in range(max(map(len,groups),default=0)) for group in groups if i<len(group)]


def measured_reserves(rows, *, native=False):
    """Keep measurement-directed single changes even when the forecast dislikes them."""
    groups=defaultdict(list)
    for row in rows:
        if row.get('search_family')=='near_miss':groups[row['source_bank_id']].append(row)
    result=[]
    for identity,group in sorted(groups.items()):
        chosen=[]
        # Zero absolute heading, then extra range and small changes either side.
        goals=(('zero_heading',0.),('gap_m',.04),('tilt_deg',-2.),('tilt_deg',2.),
               ('heading_deg',4.),('heading_deg',-4.),('gap_m',-.04))
        for key,value in goals:
            matches=[]
            for row in group:
                delta=row.get('parameter_delta',{})
                if not delta or any(abs(delta.get(k,0.))>1e-10 for k in ('x_m','y_m','height_m')):continue
                if key=='zero_heading':
                    ok=abs(row['board_heading_offset_deg'])<1e-10 and all(abs(delta.get(k,0.))<1e-10 for k in ('tilt_deg','gap_m'))
                else:
                    ok=abs(delta.get(key,0.)-value)<1e-10 and all(abs(delta.get(k,0.))<1e-10 for k in ('heading_deg','tilt_deg','gap_m') if k!=key)
                if ok:matches.append(row)
            if matches:
                row=matches[0]
                if row['id'] not in {r['id'] for r in chosen}:chosen.append(row)
        cap=(4 if group[0].get('source_observed_robot_contact') is False else 1) if native else len(goals)
        result.extend(chosen[:cap])
    return result


def preparation_selection(case,bank,proposals,nominal,wrist):
    from .board_pose_recovery_study import score_key
    families=[]
    for family in FAMILIES:
        available=[p for p in proposals if p['search_family']==family and wrist[p['id']]['passed']]
        reserve=measured_reserves(available);reserved={r['id'] for r in reserve}
        sources=select_source_bank(case,bank)
        groups=[sorted([p for p in available if p['source_bank_id']==s['id'] and p['id'] not in reserved],key=lambda p:score_key(p,nominal[p['id']])) for s in sources]
        families.append(reserve+_round_robin(groups))
    return _round_robin(families)[:SEARCH_RULE['maximum_initial_checks']]


def candidate_selection(rows,predictions,limit=32,*,previous_requests=()):
    from .board_pose_recovery_study import geometry_key,score_key
    excluded={candidate_command_key(r) for r in previous_requests};families=[]
    for family in FAMILIES:
        available=sorted([r for r in rows if r['search_family']==family and candidate_command_key(r) not in excluded],key=lambda r:score_key(r,predictions[r['id']]))
        seen=set();first=[];rest=[]
        for row in available:
            key=geometry_key(row)
            if key not in seen:seen.add(key);first.append(row)
            else:rest.append(row)
        # Reserve one admitted choice per source before filling by forecast.
        by_source={}
        for row in first:by_source.setdefault(row['source_bank_id'],row)
        reserve=measured_reserves(first,native=True)
        reserved_sources={r['source_bank_id'] for r in reserve}
        reserve += [r for key,r in by_source.items() if key not in reserved_sources]
        reserved={r['id'] for r in reserve}
        families.append(reserve+[r for r in first+rest if r['id'] not in reserved])
    selected=[];seen=set()
    for row in _round_robin(families):
        key=candidate_command_key(row)
        if key not in seen:selected.append(row);seen.add(key)
        if len(selected)>=limit:break
    return selected
