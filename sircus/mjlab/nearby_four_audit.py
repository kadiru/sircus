"""Independent CPU-only audit of four-position nearby-shot search.

Checks source evidence, preparation proofs, exact unchanged repeats and dense
native traces. Later contacts after the first board rebound remain permitted.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import copy
import json
import math
import os
from pathlib import Path

import numpy as np

from .benchmark_verify import Checks, contained, digest, fingerprint, read, sha
from .nearby_transfer_audit import (load_source, check_source_trace, verify_proposals,
    independent_order as _old_order, source_summary)
from .board_pose_recovery_audit import exact_repeat, recompute_screen, verify_admissions
from .sweep_worker import atomic

VERSION='sircus-nearby-four-independent-audit-v1'
PREPARATION_VERSION='sircus-nearby-four-preparation-audit-v1'
STUDY_VERSION='sircus-nearby-four-study-v1'
CASES=tuple('postik-test-'+x for x in ('17','32','34','49'))


def qualified(row):
    score=row.get('board_first_score',{})
    return (row.get('native_release') is True and row.get('invalid_physics') is False and score.get('invalid_physics') is False
            and score.get('scoring_version')=='sircus-board-first-native-capture-v4'
            and score.get('route_success') is True)


def all_slots(plan, *, confirmations=False, eligible=()):
    """Reconstruct exact order/identities separately from the producer."""
    result=[]
    groups=plan['cases'] if confirmations else plan['cases']+plan['preservation']
    for case in groups:
        sources=[]
        if confirmations:
            sources=[(r,'repeat',i) for r in case['candidates'] if r['id'] in eligible for i in (1,2,3)]
        elif case in plan['preservation']:
            sources=[(case['original'],'preserve',i) for i in range(3)]
        else:
            sources=[(case['original'],'original',i) for i in range(3)]
            sources += [(r,'search',0) for r in case['candidates']]
        for source,variant,repeat in sources:
            suffix=case['id'] if variant in ('original','preserve') else source['id']
            request=dict(copy.deepcopy(source),id=f'{suffix}-{variant}-{repeat}',context_id=case['id'],
                candidate_id=source['id'],variant=variant,repeat=repeat,method=variant,
                phase='confirmation' if variant=='repeat' else 'diagnostic',source_request_id=source['id'])
            result.append(dict(case_id=case['id'],variant=variant,repeat=repeat,candidate_id=source['id'],
                directory=case['directory'],request=request))
    return result


def verify_slots(plan, slots, checks, *, confirmations=False, eligible=()):
    expected=all_slots(plan,confirmations=confirmations,eligible=eligible)
    checks.equal(slots,expected,'Every exact command, bookkeeping field and execution order')
    checks.equal(len({s['request']['id'] for s in slots}),len(slots),'Globally unique release identity')
    return expected


def eligible_repeats(plan, rows, checks):
    searches=[r for r in rows if r.get('variant')=='search']
    checks.equal(len({r['candidate_id'] for r in searches}),len(searches),'One initial native drop per candidate')
    expected={r['id'] for c in plan['cases'] for r in c['candidates']}
    checks.equal({r['candidate_id'] for r in searches},expected,'All frozen initial candidates observed')
    eligible={r['candidate_id'] for r in searches if qualified(r)}
    repeats=[r for r in rows if r.get('variant')=='repeat']
    checks.equal({r['candidate_id'] for r in repeats},eligible,'Repeat every and only v4 search capture')
    for identity in eligible:
        checks.equal(sorted(r['repeat'] for r in repeats if r['candidate_id']==identity),[1,2,3],
                     identity+'/three fresh unchanged confirmation releases')
    return eligible


def counts(rows, requested):
    def outcome(row):
        s=row['board_first_score']
        return 'invalid_physics' if s['invalid_physics'] else s['route_class'] if s['route_success'] else 'flight_miss'
    labels=[outcome(r) for r in rows]
    return dict(requested=requested,completed=len(rows),released=sum(r['native_release'] for r in rows),setup_rejected=0,
        captures=sum(qualified(r) for r in rows),invalid_physics=labels.count('invalid_physics'),direct=labels.count('direct'),
        table=sum(bool(r['board_first_score'].get('table_assisted_capture')) for r in rows),
        robot_contacts=sum(r['board_first_score']['robot_contact_steps']>0 for r in rows),outcomes=labels,rows=rows)


def independent_summary(plan, rows):
    result=[]
    for case in plan['cases']:
        found=[r for r in rows if r.get('context_id')==case['id']]
        winners={r['candidate_id'] for r in found if r.get('variant')=='search' and qualified(r)}
        groups={v:counts([r for r in found if r.get('variant')==v],n) for v,n in
            (('original',3),('search',len(case['candidates'])),('repeat',3*len(winners)))}
        repeated=[]
        for candidate in case['candidates']:
            if candidate['id'] in winners:
                repeats=[r for r in found if r.get('variant')=='repeat' and r['candidate_id']==candidate['id']]
                repeated.append(dict(candidate_id=candidate['id'],request=candidate,
                    repeat_captures=sum(qualified(r) for r in repeats),repeat_completed=len(repeats)))
        def key(item):
            score=case['predictions'][item['candidate_id']].get('score_m')
            valid=type(score) in (int,float) and math.isfinite(score)
            return -item['repeat_captures'],(not valid,-score if valid else 0.,item['candidate_id'])
        order=sorted(repeated,key=key)
        best=order[0]['request'] if order else case['candidates'][0] if case['candidates'] else None
        result.append(dict(id=case['id'],bucket_xy_m=case['original']['bucket_xy_m'],results=groups,
            proposed=len(case['proposals']),checked=len(case['records']),admitted=len(case['admitted']),
            selected=len(case['candidates']),nearest_seed_distance_m=case['nearest_seed_distance_m'],
            source_counts=case['source_counts'],repeated_settings=repeated,
            confirmed_settings=[r for r in repeated if r['repeat_captures']==r['repeat_completed']==3],best_candidate=best))
    return result


def physical_key(request):
    return digest({key:request[key] for key in ('bucket_xy_m','values','board_heading_offset_deg','board_twist_deg','selected_q10','selected_q14')})


def canonical(request):
    return {k:v for k,v in request.items() if k not in {'id','method','stratum'}}


def audit_source_row(source,request,row,checks):
    check_source_trace(source,request,row,checks)
    checks.equal((row['native_release'],row['action_substituted'],row['board_first_scalar_audit_passed']),
                 (True,False,True),row['id']+'/native unchanged source with scalar scoring audit')
    checks.equal(row['board_first_score']['scoring_version'],'sircus-board-first-native-capture-v4','Source v4 score')
    packet=read(contained(source['study'],row['request_packet']))
    command=[r for r in packet['rows'] if r['id']==row['id']]
    checks.equal(len(command),1,'Exactly one source command')
    checks.equal(canonical(command[0]),canonical(request),'Full canonical source request preserved')
    with np.load(contained(source['study']/row['adapter_directory'],row['native_cache_file']),allow_pickle=False) as arrays:
        col=row['native_cache_row']
        checks.require(type(col) is int and 0<=col<len(arrays['record_ids']),'Valid source dense trace column')
        checks.equal(str(arrays['record_ids'][col]),row['id'],'Source dense trace record')
        checks.equal(arrays['position_m'][0,col].tolist(),row['native_initial_ball_center_m'],'Source dense initial pose')


def bank_entry(key,source,request,rows):
    successes=sum(qualified(r) for r in rows)
    confirmed=key=='target' and len(rows)==successes==3
    return dict(id=key+':'+request['id'],study_key=key,source_study_key=key,
        source_request=copy.deepcopy(request),source_directory=rows[0]['adapter_directory'],
        source_row_ids=[r['id'] for r in rows],source_row_sha256=[digest(r) for r in rows],
        source_proofs={request[k+'_file']:request[k+'_sha256'] for k in ('context_resolution','prepared_connection')},
        repeat_captures=successes,repeat_completed=len(rows),strength='confirmed_3_of_3' if confirmed else 'single_capture',
        bucket_xy_m=copy.deepcopy(request['bucket_xy_m']),source_binding=copy.deepcopy(source['binding']),
        observed_routes=[r['board_first_score']['route_class'] for r in rows],observed_captures=[qualified(r) for r in rows],
        physical_key=physical_key(request))


def verify_sources(a,plan,bank,spec,checks):
    files=('choices.json','rows.jsonl','layouts.json','calibration.json','training-prior.json','setup-home.json')
    sources={key:load_source(getattr(a,key+'_study'),getattr(a,key+'_audit'),version,
        files+(('candidate-pools.json',) if key=='target' else ()),checks) for key,version in
        (('target','sircus-checked-alternatives-study-v1'),('source','sircus-postik-capture-ranker-study-v1'))}
    for key,s in sources.items():
        checks.equal((s['spec']['scene'],s['spec']['identity']),(spec['scene'],spec['identity']),key+'/unchanged native scene')
        for name,checksum in s['manifest'].items():checks.equal(sha(contained(s['study'],name)),checksum,key+'/complete audited evidence/'+name)
        for name in ('calibration.json','training-prior.json','setup-home.json'):
            checks.equal(s['binding'][name],sha(Path(a.output)/name),key+'/same calibrated input '+name)
    target,parent=sources['target'],sources['source']
    original_binding=dict(study=str(parent['study'].resolve()),audit=str(parent['audit_path'].resolve()),
        report_sha256=parent['binding']['report.json'],audit_sha256=parent['binding']['audit'],
        manifest_sha256=parent['binding']['evidence-manifest.json'],contract_sha256=parent['binding']['contract.json'])
    checks.equal(target['spec']['source_parent'],original_binding,'Diagnosis derives from the exact comparison')
    checks.equal(plan['source'],{k:s['binding'] for k,s in sources.items()},'Complete source bindings')
    comparison=target['report']['comparison']['positions'];pools=read(target['study']/'candidate-pools.json')
    unresolved=[r['id'] for r in comparison if r['capturing_settings']==0]
    checks.equal(unresolved,list(CASES),'Exactly four unresolved observed targets')
    choices=read(target['study']/'choices.json')['slots'];by_row={r['id']:r for r in target['rows']}
    expected_cases=[];expected_bank=[]
    for result in comparison:
        identity=result['id'];pool=pools[identity]
        actual_capturing=0
        for index,request in enumerate(pool['candidates']):
            slots=sorted([s for s in choices if s['context_id']==identity and s['candidate_index']==index],key=lambda s:s['repeat_index'])
            checks.equal([s['repeat_index'] for s in slots],[0,1,2],'Three original observed repeats')
            observed=[by_row[s['id']] for s in slots]
            for slot,row in zip(slots,observed,strict=True):
                checks.equal(canonical(slot['request']),canonical(request),'Unchanged target source command')
                audit_source_row(target,request,row,checks)
            captures=sum(qualified(r) for r in observed);actual_capturing+=captures>0
            recorded=result['candidates'][index]
            checks.equal((recorded['candidate_id'],recorded['captures'],recorded['repeats']),(request['id'],captures,3),'Candidate summary matches native evidence')
            if identity in unresolved and digest(canonical(request))==pool['historical_choices']['current']:
                checks.require(captures==0 and all(not r['invalid_physics'] for r in observed),'Originals are valid noncaptures')
                expected_cases.append(dict(id=identity,original=copy.deepcopy(request),historical=copy.deepcopy(observed[0]),
                    historical_repeats=copy.deepcopy(observed),previous_requests=copy.deepcopy(pool['candidates']),
                    source_directory=observed[0]['adapter_directory'],source_study_key='target'))
            if captures:
                checks.equal(captures,3,'Preserved alternative captured all three source repeats')
                expected_bank.append(bank_entry('target',target,request,observed))
        checks.equal(actual_capturing,result['capturing_settings'],'Reported unresolved status derives from all candidates')
    checks.equal(len(expected_bank),3,'Exactly three confirmed successful alternatives preserved')
    checks.equal([c['id'] for c in expected_cases],list(CASES),'One original per unresolved target')
    for expected,case in zip(expected_cases,plan['cases'],strict=True):
        checks.equal({k:case[k] for k in expected},expected,'Exact original and prior menu provenance')
    parent_rows={r['id']:r for r in parent['rows']};groups=defaultdict(list)
    for slot in read(parent['study']/'choices.json')['slots']:
        request=slot['request']
        if request is None:continue
        row=parent_rows[slot['id']];audit_source_row(parent,request,row,checks)
        groups[physical_key(request)].append((request,row))
    for group in sorted(groups.values(),key=lambda xs:min(r['id'] for r,_ in xs)):
        if not any(qualified(r) for _,r in group):continue
        ordered=sorted(group,key=lambda x:x[0]['id']);request=ordered[0][0];rows=[r for _,r in ordered]
        checks.equal(len({r['adapter_directory'] for r in rows}),1,'Teacher physical repeats share proof directory')
        expected_bank.append(bank_entry('source',parent,request,rows))
    expected_bank.sort(key=lambda s:s['id'])
    checks.equal(len({r['physical_key'] for r in expected_bank}),len(expected_bank),'No duplicated physical teacher')
    checks.equal(bank,expected_bank,'Independent complete successful source bank, including unsuccessful matched repeats')
    preserved=[r for r in expected_bank if r['source_study_key']=='target']
    expected_preserved=[]
    for i,entry in enumerate(preserved):
        identity=f'preserve-{i:02d}'
        expected_preserved.append(dict(id=identity,original=entry['source_request'],directory='native-'+identity,
            source_study_key=entry['source_study_key'],source_directory=entry['source_directory'],source_bank_id=entry['id'],source_entry=entry))
    checks.equal(plan['preservation'],expected_preserved,'Every original successful setting preserved unchanged')
    return sources


def selected_seeds(case,bank):
    ordered=sorted(bank,key=lambda s:(math.dist(case['original']['bucket_xy_m'],s['bucket_xy_m']),s['id']))
    confirmed=[r for r in ordered if r['strength']=='confirmed_3_of_3'][:3]
    ids={r['id'] for r in confirmed}
    return sorted((confirmed+[r for r in ordered if r['id'] not in ids])[:8],
                  key=lambda r:(math.dist(case['original']['bucket_xy_m'],r['bucket_xy_m']),r['id']))


def independent_candidates(rows,predictions,limit=20):
    def rank(row):
        value=predictions[row['id']].get('score_m')
        finite=type(value) in (int,float) and math.isfinite(value)
        return not finite,-value if finite else 0.,row['id']
    def command(row):
        return tuple(round(float(v),10) for v in (*row['bucket_xy_m'],*row['values'],row['board_heading_offset_deg'],row['board_twist_deg'],*row['selected_q10'],*row['selected_q14']))
    zero=[r for r in rows if r['delta_index']==0];by_seed={}
    for row in sorted(zero,key=rank):by_seed.setdefault(row['source_bank_id'],row)
    nearest=sorted(by_seed.values(),key=lambda r:(r['source_distance_m'],r['source_bank_id']))
    confirmed=[r for r in nearest if r['source_strength']=='confirmed_3_of_3'][:3]
    reserved_ids={r['source_bank_id'] for r in confirmed}
    reserve=(confirmed+[r for r in nearest if r['source_bank_id'] not in reserved_ids])[:8]
    for mode in ('retain','blend','translate'):
        family=[r for r in zero if r['transfer_mode']==mode]
        if family:reserve.append(min(family,key=lambda r:(r['source_strength']!='confirmed_3_of_3',rank(r))))
    first,rest,bins,seen=[],[],set(),set()
    for row in sorted(rows,key=rank):
        key=command(row)
        if key in seen:continue
        seen.add(key)
        bucket=tuple(round(v/unit) for v,unit in zip(row['values'],(.05,.05,.04,8.,.08),strict=True))+(round(row['board_heading_offset_deg']/16),round(row['board_twist_deg']/180))
        (rest if bucket in bins else first).append(row);bins.add(bucket)
    selected=[];seen=set()
    for row in reserve+first+rest:
        key=command(row)
        if key not in seen:selected.append(row);seen.add(key)
        if len(selected)>=limit:break
    return selected


def verify_preparation(a, checks):
    from . import replay650_verify as replay
    from .cell1050_rebound_study import parent_inputs
    from .direct_path_first_audit import _proof
    from .fixed35_broad_native import reach_models
    from .intergrid_flight_ranker import FlightRanker
    from .nearby_four_plan import SEARCH_RULE
    from .board_first_score import VERSION as SCORE_VERSION
    study=Path(a.output)
    spec,plan,bank=(read(study/n) for n in ('contract.json','preparation.json','source-bank.json'))
    fingerprint(spec,checks,'Frozen four-target search')
    checks.equal((spec['version'],plan['version'],spec['physics_substeps'],spec['repeats'],spec['controls'],spec['gpu_cap_s']),
                 (STUDY_VERSION,STUDY_VERSION,64,3,18,3600),'Four-target bounded native64 development study')
    checks.equal((spec['label_version'],plan['label_version']),(SCORE_VERSION,SCORE_VERSION),'Explicit unchanged board-first v4 labels')
    checks.equal((plan['repeats'],plan['seed']),(3,2026113001),'Deterministic preparation and repeat rule')
    checks.equal((spec['search_rule'],plan['search_rule']),(SEARCH_RULE,SEARCH_RULE),'Exact preparation rule')
    checks.equal(spec['plan_sha256'],sha(study/'preparation.json'),'Frozen CPU preparation')
    checks.equal(plan['source_bank_sha256'],sha(study/'source-bank.json'),'Frozen nearby successful sources')
    paths={key:str(Path(getattr(a,key)).resolve()) for key in ('target_study','target_audit','source_study','source_audit','parent_study','parent_audit')}
    checks.equal((spec['source_paths'],plan['source_paths']),(paths,paths),'Exact protected source locations')
    root=Path(getattr(a,'source_root',None) or Path(__file__).resolve().parents[2]).resolve()
    required={f'sircus/mjlab/nearby_four_{name}.py' for name in ('plan','study','audit')}
    checks.require(required<=set(spec['source_sha256']),'Producer and independent auditor frozen')
    for name,value in spec['source_sha256'].items():checks.equal(sha(contained(root,name)),value,'Frozen source/'+name)
    for name,value in spec['frozen_files'].items():checks.equal(sha(contained(study,name)),value,'Frozen preparation/'+name)
    checks.require({'source-bank.json','preparation.json','slots.json','training-prior.json','calibration.json','setup-home.json'}<=set(spec['frozen_files']),
                   'All preparation inputs frozen before native')
    native,binding,_=parent_inputs(a.parent_study,a.parent_audit)
    checks.equal((spec['identity'],spec['scene'],spec['parent'],plan['parent'],plan['identity'],plan['scene']),
                 (native['identity'],native['scene'],binding,binding,native['identity'],native['scene']),'Unchanged calibrated native parent')
    sources=verify_sources(a,plan,bank,spec,checks)
    checks.equal(spec['source_bindings'],plan['source'],'Contract binds audited teachers')
    checks.equal(plan['source_bank_summary'],source_summary(bank),'Teacher counts and strength')
    prior,home=read(study/'training-prior.json'),read(study/'setup-home.json')
    calibration=replay.check_calibration(study,spec['identity']['calibration'],checks)
    ranker=FlightRanker(spec['scene'],calibration,a.assets,sources['source']['spec']['flight_ranking']['rule'])
    models=reach_models(str(Path(a.assets).resolve()));resolutions={}
    for case in plan['cases']:
        label=case['id'];directory=study/case['directory']
        checks.equal(case['directory'],'native-'+label[-2:],label+'/isolated proof directory')
        checks.equal(read(study/f'preparation-{label[-2:]}.json'),case,label+'/complete final preparation receipt')
        checks.equal(case['status'],'prepared',label+'/CPU preparation completed')
        resolutions[case['directory']]={}
        _proof(case['original'],dict(id=label,bucket_xy_m=case['original']['bucket_xy_m']),directory,prior,home,resolutions[case['directory']],checks)
        checks.equal(case['original_prediction'],ranker.predict(case['original']),label+'/original flight prediction')
        selected_bank=selected_seeds(case,bank)
        _,retries=verify_proposals(case,selected_bank,checks)
        proposals={p['id']:p for p in case['proposals']}
        checks.equal(set(case['nominal_predictions']),set(proposals),label+'/complete nominal predictions')
        checks.equal(set(case['wrist_reach']),set(proposals),label+'/complete necessary reach screen')
        for proposal in case['proposals']:
            reach,nominal=recompute_screen(ranker,spec['scene'],proposal,models)
            checks.equal((case['wrist_reach'][proposal['id']],case['nominal_predictions'][proposal['id']]),(reach,nominal),proposal['id']+'/geometry-only screen')
        order=_old_order(case,selected_bank)[:88]
        checks.equal(case['preparation_order'],order+[p['id'] for p in retries],label+'/fixed source-balanced preparation order')
        warm=[r for r in case['records'] if 'retry_of' not in proposals[r['proposal_id']]]
        retry_records=[r for r in case['records'] if 'retry_of' in proposals[r['proposal_id']]]
        checks.equal([r['proposal_id'] for r in warm],order[:len(warm)],label+'/unskipped initial preparation prefix')
        rejected={r['proposal_id'] for r in warm if not r['admitted'] and r['reason'] in
            ('finite_ik_unresolved','strict_endpoint_clearance_or_pose_rejected','finite_requested_setup_path_unresolved')}
        retry_sources=[identity for identity in order if identity in rejected][:8]
        checks.equal([p['retry_of'] for p in retries],retry_sources[:len(retries)],label+'/bounded retry ordering')
        checks.equal([r['proposal_id'] for r in retry_records],[p['id'] for p in retries],label+'/complete retry accounting')
        checks.require(len(warm)<=88 and len(retry_records)<=8 and len(case['records'])<=96,label+'/at most 96 full setup checks')
        checks.require(not retries or len(warm)==len(order),label+'/retry only after completed initial checks')
        timeout=[r for r in case['records'] if r['reason']=='case_preparation_time_limit']
        checks.equal(bool(timeout),case['preparation_timed_out'],label+'/explicit timeout accounting')
        checks.require(case['preparation_timed_out'] or len(warm)==len(order),label+'/no unexplained omitted checks')
        verify_admissions(case,directory,prior,home,resolutions[case['directory']],checks)
        predictions={r['id']:ranker.predict(r) for r in case['admitted']}
        checks.equal(case['predictions'],predictions,label+'/actual solved-joint predictions')
        previous={tuple(round(float(v),10) for v in (*r['values'],r.get('board_heading_offset_deg',0.),r.get('board_twist_deg',0.),*r['selected_q10'],*r['selected_q14'])) for r in case['previous_requests']}
        fresh=[r for r in case['admitted'] if tuple(round(float(v),10) for v in (*r['values'],r.get('board_heading_offset_deg',0.),r.get('board_twist_deg',0.),*r['selected_q10'],*r['selected_q14'])) not in previous]
        checks.equal(case['candidates'],independent_candidates(fresh,predictions),label+'/frozen diverse new teacher transfers')
        checks.equal(case['selection_order'],[r['id'] for r in case['candidates']],label+'/exact native candidate order')
        by_source={}
        for r in case['candidates']:by_source[r['source_bank_id']]=by_source.get(r['source_bank_id'],0)+1
        checks.equal(case['source_counts'],by_source,label+'/native settings per source')
        checks.equal(case['nearest_seed_distance_m'],min(math.dist(case['original']['bucket_xy_m'],r['bucket_xy_m']) for r in bank),label+'/nearest known successful position')
    for item in plan['preservation']:
        resolutions[item['directory']]={}
        _proof(item['original'],dict(id=item['original']['context_id'],bucket_xy_m=item['original']['bucket_xy_m']),
               study/item['directory'],prior,home,resolutions[item['directory']],checks)
    count=sum(len(c['candidates']) for c in plan['cases'])
    checks.require(count<=80,'At most twenty new native settings at each of four buckets')
    checks.equal((spec['initial_requests'],spec['maximum_confirmation_requests'],spec['maximum_total_requests']),
                 (21+count,3*count,39+4*count),'Originals, preservation, controls and every possible repeat counted')
    return spec,plan,root,prior,home,resolutions


def preflight(a):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('CPU audit requires hidden GPUs')
    checks=Checks();spec,plan,source,prior,home,resolutions=verify_preparation(a,checks);study=Path(a.output)
    for name in ('native-started.json','rows.jsonl','timing.jsonl','evidence-manifest.json'):
        checks.require(not(study/name).exists(),'No native execution before preflight/'+name)
    checks.require(not any(study.rglob('*.npz')),'No hidden preflight native traces')
    verify_slots(plan,read(study/'slots.json'),checks)
    return dict(version=PREPARATION_VERSION,status='passed',checks_count=checks.count,
        native_execution_performed=False,development_positions=4,
        plan_sha256=sha(study/'preparation.json'),preparation_sha256=sha(study/'preparation.json'),
        source_bank_sha256=sha(study/'source-bank.json'),contract_sha256=sha(study/'contract.json'),
        slots_sha256=sha(study/'slots.json'),verifier_source_sha256=sha(Path(__file__)))


def verify_launch_receipt(study,checks):
    marker=read(study/'native-started.json');path=Path(marker['preflight_audit'])
    checks.equal(sha(path),marker['preflight_audit_sha256'],'Exact independent preflight launched native')
    receipt=read(path)
    checks.equal((receipt['version'],receipt['status'],receipt['native_execution_performed']),
                 (PREPARATION_VERSION,'passed',False),'Independent preflight passed without CUDA')
    checks.require(receipt['checks_count']>0,'Preflight performed checks')
    for field,name in (('contract_sha256','contract.json'),('preparation_sha256','preparation.json'),('slots_sha256','slots.json'),('source_bank_sha256','source-bank.json')):
        checks.equal(receipt[field],sha(study/name),'Preflight binds '+name)
    checks.equal(receipt['verifier_source_sha256'],sha(Path(__file__)),'Unchanged independent auditor')
    checks.equal(marker['slots_sha256'],sha(study/'slots.json'),'Launch binds full initial schedule')


def audit(a):
    from . import replay650_verify as replay
    from . import board_first_score_oracle as revised
    from . import table_assisted_score_oracle as historical
    from .approach_comparison_audit import verify_initial_trace,verify_historical_observation
    from .approach_comparison_study import board_first_controls
    from .cell1050_rebound_study import control_requests
    from .direct_path_first_audit import verify_heading
    from .parallel_capture_grid_audit import observed_rows,verify_release
    from .policy64_verify import audit_native_options
    from .table_assisted_env import _same
    study,checks=Path(a.output),Checks()
    spec,plan,source,prior,home,resolutions=verify_preparation(a,checks)
    report=read(study/'report.json')
    checks.equal((report['version'],report['status'],report['phase'],report['scope'],report['physics_substeps']),
                 (STUDY_VERSION,'completed','completed','development',64),'Completed declared four-position search')
    checks.equal((report['training_performed'],report['live_default_changed']),(False,False),'No training or live promotion')
    checks.require(0<report['gpu_lease_s']<=spec['gpu_cap_s']<=3600,'Bounded acquired4090 time')
    checks.require(type(report['gpu_wait_s']) in (int,float) and math.isfinite(report['gpu_wait_s']) and report['gpu_wait_s']>=0,'Separate finite GPU wait')
    manifest=replay.check_manifest(study,checks)
    checks.equal(report['evidence_manifest_sha256'],sha(study/'evidence-manifest.json'),'Final report binds full evidence')
    for name,value in spec['frozen_files'].items():checks.equal(manifest[name],value,'Preserved pre-native evidence/'+name)
    calibration=replay.check_calibration(study,spec['identity']['calibration'],checks)
    verify_launch_receipt(study,checks)
    slots,repeat_slots=read(study/'slots.json'),read(study/'repeat-slots.json')
    verify_slots(plan,slots,checks)
    ledger=list(observed_rows(study/'rows.jsonl'));timings=list(observed_rows(study/'timing.jsonl'))
    commands={s['request']['id']:s for s in slots+repeat_slots}
    checks.equal(len(commands),len(slots)+len(repeat_slots),'Unique frozen release slots')
    parents=read(a.parent_study/'control-replays.json')
    control_cmds={phase:control_requests(parents,phase) for phase in ('controls_pre','controls_post')}
    expected_order=[r['id'] for r in control_cmds['controls_pre']]+list(commands)+[r['id'] for r in control_cmds['controls_post']]
    checks.equal([r['id'] for r in ledger],expected_order,'Every diagnostic, confirmation and control observed exactly once')
    checks.require(len(ledger)<=spec['maximum_total_requests']<=359,'Bounded total releases')
    observed=[];controls={};seen=set();phases=[];archives=defaultdict(list)
    directories={c['directory'] for c in plan['cases']+plan['preservation']}
    by_row={r['id']:r for r in ledger}
    files=sorted((study/'requests').glob('*.json'))
    checks.equal(len(files),len(timings),'Every native packet has timing receipt')
    packet_order=[]
    for index,path in enumerate(files):
        relative=f'requests/batch-{index:04d}.json'
        checks.equal(path.relative_to(study).as_posix(),relative,'Contiguous packet ledger')
        packet=read(path);phase=packet['phase'];directory=packet['adapter_directory'];requests=packet['rows']
        control=phase in ('controls_pre','controls_post')
        checks.equal(packet['control'],control,'Correct packet role')
        phases.append(('controls_pre','diagnostic','confirmation','controls_post').index(phase))
        checks.require(0<len(requests)<=16,'Bounded native batch')
        checks.equal((timings[index]['packet'],timings[index]['phase']),(relative,phase),'Matching timing identity')
        if control:
            checks.equal(directory,'native-controls','Matched control namespace')
            checks.require(phase not in controls,'One matched block per side')
            checks.equal(requests,control_cmds[phase],'Exact matched control commands')
        else:checks.require(directory in directories,'Known checked execution namespace')
        found=[]
        for request in requests:
            name=request['id'];checks.require(name not in seen,'One release per command');seen.add(name);packet_order.append(name)
            row=by_row[name]
            verify_release(row,request,relative,manifest[relative],phase,checks)
            checks.equal(row['adapter_directory'],directory,name+'/source proof directory')
            checks.equal(row['action_substituted'],False,name+'/no action substitution')
            if not control:
                slot=commands[name]
                checks.equal((slot['request'],slot['directory']),(request,directory),name+'/exact frozen command')
                for field in ('variant','repeat','context_id','candidate_id'):checks.equal(row[field],request[field],name+'/'+field)
                verify_heading(row,request,study/directory,spec['scene'],home,prior,resolutions[directory],checks)
            archives[directory,row['native_cache_file']].append(row);found.append(row)
        if control:controls[phase]=found
        else:observed.extend(found)
    checks.equal(packet_order,[r['id'] for r in ledger],'Packet chronology matches observation ledger')
    checks.equal(phases,sorted(phases),'Controls bracket search then fresh confirmations')
    eligible=eligible_repeats(plan,observed,checks)
    verify_slots(plan,repeat_slots,checks,confirmations=True,eligible=eligible)
    for (directory,name),group in archives.items():
        path=contained(study/directory,name);checksum=sha(path)
        checks.equal(manifest[str(Path(directory)/name)],checksum,'Authenticated native archive')
        with np.load(path,allow_pickle=False) as archive:arrays={key:archive[key] for key in archive.files}
        columns=[]
        for row in group:
            column=row['native_cache_row'];columns.append(column)
            checks.equal((row['native_cache_sha256'],str(arrays['record_ids'][column])),(checksum,row['id']),'Dense trace identity')
            verify_initial_trace(row,arrays,column,checks)
            trace={key:arrays[key][:,column] for key in ('position_m','velocity_m_s','forces_N')}
            for key in ('time_s','dt_s'):
                if key in arrays:trace[key]=arrays[key]
            if 'contact_distance_m' in arrays:trace['contact_distance_m']=arrays['contact_distance_m'][:,column]
            arguments=spec['scene'],row['bucket_xy_m'],row['board_normal'],calibration,trace
            verify_historical_observation(row,historical.score_trace(*arguments),checks)
            score=revised.score_trace(*arguments)
            _same(row['board_first_score'],score,row['id']+'/independent board-first retention score');checks.count+=len(score)
            checks.equal(row['board_first_scalar_audit_passed'],True,'Producer scalar score crosscheck')
        checks.equal(len(set(columns)),len(columns),'Distinct native trace columns')
        checks.equal({str(v) for v in arrays['record_ids'] if str(v)},{r['id'] for r in group},'No unaccounted native worlds')
    for directory in directories|{'native-controls'}:
        audit_native_options(study/directory,spec['scene'],calibration,a.assets,checks)
        checks.equal({name for d,name in archives if d==directory},
                     {p.relative_to(study/directory).as_posix() for p in (study/directory).rglob('*.npz')},'Complete native archive inventory/'+directory)
    checks.equal({p.relative_to(study).as_posix() for p in study.rglob('*.npz')},
                 {str(Path(d)/n) for d,n in archives},'No native archives outside declared namespaces')
    checks.equal(set(controls),{'controls_pre','controls_post'},'Both matched control blocks')
    for phase,rows in controls.items():
        gate=board_first_controls(rows)
        checks.equal(gate['status'],'passed',phase+'/control behavior')
        checks.equal(report['controls'][phase],gate,phase+'/audited gate')
    summary=independent_summary(plan,observed)
    preservation=[r for r in observed if r.get('variant')=='preserve']
    preservation_result=dict(settings=3,requested=9,completed=len(preservation),captures=sum(qualified(r) for r in preservation),
        invalid_physics=sum(r['board_first_score']['invalid_physics'] for r in preservation),rows=preservation)
    checks.equal(report['preservation'],preservation_result,'Exact unchanged successful-setting repeats')
    checks.equal(report['cases'],summary,'Independent case counts and repeatability')
    checks.equal(report['source_bank_summary'],source_summary(read(study/'source-bank.json')),'Published source strength')
    checks.equal(report['progress'],dict(completed=len(observed),planned=len(slots)+len(repeat_slots)),'Complete diagnostic denominator')
    checks.equal((report['native_releases'],report['initial_requests'],report['confirmation_requests']),
                 (len(ledger),len(slots),len(repeat_slots)),'All native release counts')
    return dict(version=VERSION,status='passed',checks_count=checks.count,report_sha256=sha(study/'report.json'),
        plan_sha256=sha(study/'preparation.json'),source_bank_sha256=sha(study/'source-bank.json'),
        contract_sha256=sha(study/'contract.json'),evidence_manifest_sha256=sha(study/'evidence-manifest.json'),
        verifier_source_sha256=sha(Path(__file__)),frozen_source_root=str(source),
        initial_requests=len(slots),confirmation_requests=len(repeat_slots),control_releases=18,
        preservation={k:v for k,v in preservation_result.items() if k!='rows'},
        results=[dict(id=c['id'],bucket_xy_m=c['bucket_xy_m'],proposed=c['proposed'],checked=c['checked'],admitted=c['admitted'],selected=c['selected'],
            results={v:{k:x for k,x in g.items() if k!='rows'} for v,g in c['results'].items()},confirmed_settings=c['confirmed_settings']) for c in summary])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('target-study','target-audit','source-study','source-audit','parent-study','parent-audit','assets','output','audit'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--source-root',type=Path)
    parser.add_argument('--stage',choices=('preflight','final'),default='final');a=parser.parse_args()
    roots=[a.output,a.target_study,a.source_study,a.parent_study]
    receipts=[a.target_audit,a.source_audit,a.parent_audit]
    targets=(a.audit,a.audit.with_suffix(a.audit.suffix+'.tmp'))
    if a.audit.exists() or any(p.resolve()==r.resolve() or p.resolve().is_relative_to(r.resolve()) for p in targets for r in (*roots,*receipts)):
        parser.error('A new receipt outside every immutable source and audit is required')
    try:result=preflight(a) if a.stage=='preflight' else audit(a)
    except Exception as error:result=dict(version=PREPARATION_VERSION if a.stage=='preflight' else VERSION,status='failed',error=f'{type(error).__name__}: {error}')
    atomic(a.audit,result);print(json.dumps(result),flush=True)
    if result['status']!='passed':raise SystemExit(1)


if __name__=='__main__':main()
