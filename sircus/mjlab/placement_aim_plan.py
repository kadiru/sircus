"""Coupled placement/aim search at the remaining development target.

Saved misses are observations, never positive teachers. Every new proposal
changes both placement and heading and needs fresh IK/approach proofs.
"""
from __future__ import annotations

from collections import defaultdict
import copy
import json
import math
from pathlib import Path

from .benchmark_verify import contained, digest, read, sha
from . import remaining_two_plan as prior

VERSION = 'sircus-placement-aim-study-v1'
CASE_IDS = ('postik-test-34',)
SCORE_VERSION = prior.SCORE_VERSION
FAMILIES = ('lateral_aim', 'height_aim')
SEARCH_RULE = dict({key:copy.deepcopy(prior.SEARCH_RULE[key]) for key in (
    'minimum_bucket_board_distance_m',
    'multistart_starts_per_arm','multistart_iterations','repeats_per_success','repeat_rule','teacher_scope')},
    version='sircus-placement-aim-menu-v1',
    source_seeds_per_case=7, closest_misses_per_case=3, successful_neighbours_per_case=3,
    maximum_initial_checks=240, multistart_retry_limit=16, maximum_full_checks=256,
    maximum_native_candidates_per_case=64, maximum_total_native_releases=325,
    cpu_workers=1, cpu_case_limit_s=1200, preservation_settings=16,
    heading_delta_deg=[-8., -4., 4., 8.], include_absolute_zero_heading=True,
    lateral_xy_delta_m=[[-.08, 0.], [-.04, 0.], [.04, 0.], [.08, 0.],
        [0., -.08], [0., -.04], [0., .04], [0., .08],
        [-.04, -.04], [-.04, .04], [.04, -.04], [.04, .04]],
    lateral_transfer_fractions=[.5, 1.], height_delta_m=[-.08, -.04, .04, .08],
    coupled_tilt_gap_pairs=[[0., 0.], [-2., 0.], [2., 0.], [0., .04], [0., -.04]],
    measured_adjustments_reserved=True,
    preparation_selection='Equal lateral-aim/height-aim quotas; measured coupled reserves before source-balanced forecast ranking; up to sixteen multistart retries',
    selection='Thirty-two distinct native settings per family when available; measured coupled reserves and source diversity before forecast; geometry before extra joint branches; unused quota fills from other family',
    miss_selection='Two closest valid remaining-study misses reserving closest arm-free, plus earlier arm-free transfer-0155',
    scope='One known development miss; combined placement and aiming; no model training or live promotion')
captured = prior.captured
physical_key = prior.physical_key
candidate_command_key = prior.candidate_command_key
bank_summary = prior.bank_summary


def load_remaining(a, parent_bindings, source_contract):
    """Bind the new source to the complete already-audited native experiment."""
    from .preserved_shot_study import audited_binding
    from .remaining_two_study import schedule, repeat_schedule
    root=Path(a.remaining_study); audit_path=Path(a.remaining_audit)
    authenticated=audited_binding(root,audit_path)
    contract=read(root/'contract.json'); report=read(root/'report.json'); audit=read(audit_path)
    manifest=read(root/'evidence-manifest.json'); plan=read(root/'preparation.json')
    files=('report.json','contract.json','evidence-manifest.json','preparation.json','source-bank.json',
           'slots.json','repeat-slots.json','rows.jsonl','calibration.json','training-prior.json','setup-home.json')
    binding={name:sha(contained(root,name)) for name in files}; binding['audit']=sha(audit_path)
    if (contract.get('version')!=prior.VERSION or contract.get('physics_substeps')!=64
            or report.get('phase')!='completed' or audit.get('checks_count',0)<=0
            or contract.get('source_bindings')!=parent_bindings or plan.get('source')!=parent_bindings
            or digest({k:v for k,v in contract.items() if k!='fingerprint'})!=contract.get('fingerprint')):
        raise ValueError('Expected completed remaining-two evidence from the exact parents')
    if any(contract.get(k)!=source_contract.get(k) for k in ('scene','identity')):
        raise ValueError('Remaining search uses a different native scene')
    for name in files:
        if name not in ('report.json','evidence-manifest.json') and manifest.get(name)!=binding[name]:
            raise ValueError('Remaining source missing audited file: '+name)
    for name in ('calibration.json','training-prior.json','setup-home.json'):
        if binding[name]!=parent_bindings['target'][name]:
            raise ValueError('Remaining calibrated input changed')
    rows=[json.loads(line) for line in (root/'rows.jsonl').read_text().splitlines() if line]
    by_id={r['id']:r for r in rows}
    if len(by_id)!=len(rows): raise ValueError('Duplicate remaining release identity')
    slots=read(root/'slots.json'); repeats=read(root/'repeat-slots.json')
    if slots!=schedule(plan) or repeats!=repeat_schedule(plan,rows):
        raise ValueError('Remaining exact release schedule changed')
    source=dict(study=root,report=report,contract=contract,binding=binding,authenticated=authenticated,
                rows=rows,manifest=manifest,plan=plan)
    cache={}; traces={}
    for slot in slots+repeats:
        request=slot['request']; row=by_id[request['id']]
        prior.prior.authenticate_row(source,request,row,packet_cache=cache,trace_cache=traces)
    return source


def remaining_entry(source, request, rows, *, miss=False, initial=None):
    result=prior.nearby_entry(source,request,rows,miss=miss,initial=initial)
    result.update(id=('remaining-miss:' if miss else 'remaining:')+request['id'],
                  study_key='remaining',source_study_key='remaining')
    return result


def source_inputs(a):
    originals,bank,contract,bindings=prior.source_inputs(a)
    source=load_remaining(a,bindings,contract)
    if read(source['study']/'source-bank.json')!=bank:
        raise ValueError('Earlier source bank changed')
    rows=source['rows']; cases=[]; winner_ids=[]
    prior_cases={c['id']:c for c in originals}
    for case in source['plan']['cases']:
        search=[r for r in rows if r.get('context_id')==case['id'] and r.get('variant')=='search']
        by_candidate={r['candidate_id']:r for r in search}
        if len(by_candidate)!=len(search) or set(by_candidate)!={r['id'] for r in case['candidates']}:
            raise ValueError('Incomplete or duplicate remaining search results')
        for request in case['candidates']:
            initial=by_candidate[request['id']]
            if captured(initial):
                repeats=sorted([r for r in rows if r.get('candidate_id')==request['id'] and r.get('variant')=='repeat'],key=lambda r:r['repeat'])
                if [r['repeat'] for r in repeats]!=[1,2,3]:
                    raise ValueError('Missing fresh remaining confirmations')
                entry=remaining_entry(source,request,repeats,initial=initial)
                bank.append(entry); winner_ids.append(entry['id'])
        if case['id'] in CASE_IDS:
            if any(captured(r) for r in search): raise ValueError('Expected unresolved target')
            misses=prior.closest_misses(search,limit=2)
            if len(misses)!=2: raise ValueError('Need closest and arm-free remaining misses')
            requests={r['id']:r for r in case['candidates']}
            entries=[remaining_entry(source,requests[r['candidate_id']],[r],miss=True) for r in misses]
            if {e['source_request']['id'] for e in entries}!={
                    'postik-test-34-remaining-0065-b0','postik-test-34-remaining-0189-b0'}:
                raise ValueError('Observed remaining misses differ from declared development seeds')
            bank.extend(entries)
            old=copy.deepcopy(prior_cases[case['id']])
            old['previous_requests']+=copy.deepcopy(case['candidates'])
            old['near_miss_source_ids']=[e['id'] for e in entries]+['miss:postik-test-34-transfer-0155-b0']
            old['nearest_miss_observations']=[dict(source_bank_id=e['id'],candidate_id=e['source_request']['id'],
                closest_opening_distance_m=e['observed_closest_opening_distance_m'],robot_contact=e['observed_robot_contact']) for e in entries]
            cases.append(old)
    if tuple(c['id'] for c in cases)!=CASE_IDS or winner_ids!=['remaining:postik-test-32-remaining-0171-b0']:
        raise ValueError('Expected sole unresolved target and one newly confirmed source')
    bank.sort(key=lambda r:r['id'])
    if len({e['physical_key'] for e in bank})!=len(bank):
        raise ValueError('Duplicate physical source command')
    for case in cases:
        case['successful_seed_source_ids']=winner_ids.copy()
        case['previous_requests'] += [copy.deepcopy(s['source_request']) for s in bank]
        seeds={s['id']:s for s in bank}
        case['nearest_miss_observations']=[dict(source_bank_id=s['id'],candidate_id=s['source_request']['id'],
            closest_opening_distance_m=s['observed_closest_opening_distance_m'],robot_contact=s['observed_robot_contact'])
            for s in (seeds[identity] for identity in case['near_miss_source_ids'])]
    preservation_requests(bank)
    return cases,bank,contract,dict(bindings,remaining=source['binding'])


def preservation_requests(bank):
    selected=prior.preservation_requests([s for s in bank if s['source_study_key']!='remaining'])
    selected += [copy.deepcopy(s) for s in bank if s['source_study_key']=='remaining' and s['strength']=='confirmed_3_of_3']
    if len(selected)!=16 or any(s['strength']!='confirmed_3_of_3' for s in selected):
        raise ValueError('Preserve all sixteen confirmed settings')
    return selected


def select_source_bank(case,bank):
    by_id={s['id']:s for s in bank}
    selected=[by_id[i] for i in case['near_miss_source_ids']+case['successful_seed_source_ids']]
    if len(selected)!=4 or any(s['strength']!='observed_miss' for s in selected[:3]):
        raise ValueError('Expected three observed misses and the new confirmed source')
    chosen={s['id'] for s in selected}
    selected += [s for s in prior.prior.nearest_sources(case,bank)
                 if s['strength']!='observed_miss' and s['id'] not in chosen][:3]
    if len(selected)!=7: raise ValueError('Need three additional successful neighbours')
    return selected


def proposal_menu(case,bank,low,high):
    target=case['original']['bucket_xy_m']; result=[]; seen=set()
    for seed in select_source_bank(case,bank):
        source=seed['source_request']; old=source['values']
        shift=[target[i]-source['bucket_xy_m'][i] for i in (0,1)]
        offsets=[('lateral_aim','shift',dx,dy,0.,0.) for dx,dy in SEARCH_RULE['lateral_xy_delta_m']]
        offsets += [('lateral_aim','blend' if fraction==.5 else 'translate',shift[0]*fraction,shift[1]*fraction,0.,fraction)
                    for fraction in SEARCH_RULE['lateral_transfer_fractions']]
        offsets += [('height_aim','height',0.,0.,dz,0.) for dz in SEARCH_RULE['height_delta_m']]
        headings=sorted(set(SEARCH_RULE['heading_delta_deg']+[-source['board_heading_offset_deg']]))
        delta_index=0
        for family,mode,dx,dy,dz,fraction in offsets:
            if not any(abs(v)>1e-10 for v in (dx,dy,dz)): continue
            for heading in headings:
                if abs(heading)<=1e-10: continue
                for tilt,gap in SEARCH_RULE['coupled_tilt_gap_pairs']:
                    index=delta_index; delta_index+=1
                    values=[old[0]+dx,old[1]+dy,old[2]+dz,old[3]+tilt,old[4]+gap]
                    angle=source['board_heading_offset_deg']+heading
                    if any(v<lo or v>hi for v,lo,hi in zip(values,low,high,strict=True)) or abs(angle)>180: continue
                    if math.dist(values[:2],target)<=SEARCH_RULE['minimum_bucket_board_distance_m']: continue
                    key=(seed['id'],tuple(round(v,12) for v in values),round(angle,12))
                    if key in seen: continue
                    seen.add(key)
                    result.append(dict(id=f"{case['id']}-placement-aim-{len(result):04d}",context_id=case['id'],
                        values=values,bucket_xy_m=list(target),board_heading_offset_deg=angle,
                        board_twist_deg=source.get('board_twist_deg',0.),phase='search',role='diagnostic',method='placement_aim',
                        intended_route=source.get('intended_route','direct'),group=family,search_family=family,
                        seed_q10=list(source['selected_q10']),seed_q14=list(source['selected_q14']),
                        source_request_id=source['id'],source_bank_id=seed['id'],source_strength=seed['strength'],
                        source_distance_m=math.dist(target,source['bucket_xy_m']),transfer_mode=mode,transfer_fraction=fraction,
                        parameter_delta=dict(x_m=dx,y_m=dy,height_m=dz,tilt_deg=tilt,gap_m=gap,heading_deg=heading),
                        delta_index=index,source_observed_closest_opening_m=seed.get('observed_closest_opening_distance_m'),
                        source_observed_robot_contact=seed.get('observed_robot_contact')))
    return result


_round_robin = prior._round_robin


def measured_reserves(rows, *, native=False):
    """Coupled +/-40mm placement with zero/partial aim survives poor forecasts."""
    groups=defaultdict(list)
    for row in rows:
        if row.get('source_strength')=='observed_miss':
            groups[row['search_family'],row['source_bank_id']].append(row)
    result=[]
    for (family,identity),group in sorted(groups.items()):
        placements=([(0.,-.04,0.),(0.,.04,0.),(.04,0.,0.),(-.04,0.,0.)]
                    if family=='lateral_aim' else [(0.,0.,-.04),(0.,0.,.04),(0.,0.,-.08),(0.,0.,.08)])
        chosen=[]
        for heading_mode in ('zero_absolute','plus_four'):
            for offset in placements:
                matches=[]
                for row in group:
                    delta=row.get('parameter_delta',{})
                    same=all(abs(delta.get(k,0.)-v)<1e-10 for k,v in zip(('x_m','y_m','height_m'),offset))
                    untuned=all(abs(delta.get(k,0.))<1e-10 for k in ('tilt_deg','gap_m'))
                    aimed=(abs(row['board_heading_offset_deg'])<1e-10 if heading_mode=='zero_absolute'
                           else abs(delta.get('heading_deg',0.)-4.)<1e-10)
                    if same and untuned and aimed: matches.append(row)
                if matches and matches[0]['id'] not in {r['id'] for r in chosen}: chosen.append(matches[0])
        result.extend(chosen[:4] if native else chosen)
    return result


def preparation_selection(case,bank,proposals,nominal,wrist):
    from .board_pose_recovery_study import score_key
    families=[]
    for family in FAMILIES:
        available=[p for p in proposals if p['search_family']==family and wrist[p['id']]['passed']]
        reserve=measured_reserves(available); reserved={r['id'] for r in reserve}
        groups=[sorted([p for p in available if p['source_bank_id']==s['id'] and p['id'] not in reserved],
                       key=lambda p:score_key(p,nominal[p['id']])) for s in select_source_bank(case,bank)]
        families.append(reserve+_round_robin(groups))
    return _round_robin(families)[:SEARCH_RULE['maximum_initial_checks']]


def candidate_selection(rows,predictions,limit=64,*,previous_requests=()):
    from .board_pose_recovery_study import geometry_key,score_key
    excluded={candidate_command_key(r) for r in previous_requests}; families=[]
    for family in FAMILIES:
        available=sorted([r for r in rows if r['search_family']==family and candidate_command_key(r) not in excluded],
                         key=lambda r:score_key(r,predictions[r['id']]))
        seen=set(); first=[]; rest=[]
        for row in available:
            key=geometry_key(row)
            if key not in seen: seen.add(key); first.append(row)
            else: rest.append(row)
        by_source={}
        for row in first: by_source.setdefault(row['source_bank_id'],row)
        reserve=measured_reserves(first,native=True)
        reserved_sources={r['source_bank_id'] for r in reserve}
        reserve += [r for key,r in by_source.items() if key not in reserved_sources]
        reserved={r['id'] for r in reserve}
        families.append(reserve+[r for r in first+rest if r['id'] not in reserved])
    selected=[]; seen=set()
    for row in _round_robin(families):
        key=candidate_command_key(row)
        if key not in seen: selected.append(row); seen.add(key)
        if len(selected)>=limit: break
    return selected
