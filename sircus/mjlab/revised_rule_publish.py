"""Publish the audited fresh-position revised-rule comparison, without promotion.

A pending snapshot contains progress only, never provisional capture rates.
All existing display panels and media remain unchanged.
"""
from __future__ import annotations
import argparse
import json
import math
import os
from pathlib import Path
from statistics import mean, median

from .benchmark_verify import contained, digest, read, sha
from .expanded_selector_publish import outcome

VERSION = 'sircus-revised-rule-comparison-display-v1'
STUDY_VERSION = 'sircus-revised-rule-comparison-v1'
AUDIT_VERSION = 'sircus-revised-rule-independent-audit-v1'
METHODS = ('current', 'revised')
DISPLAY_METHOD = {'current':'current', 'revised':'revised'}
ROUTES = ('direct', 'table_assisted', 'robot_assisted', 'mixed_assisted', 'other_assisted')
PROTOCOL = ('The frozen revised selection rule is compared with the current live planner at fifty new bucket positions. '
            'The revised method keeps the current planner’s checked shot available and also searches the expanded library. '
            'Both use the same frozen neural checkpoint and native64 scoring, with at most one drop per method and position. '
            'The two CPU searches run concurrently, each with a thirty-second decision budget. The current comparison reuses '
            'that shared current-planner lane. Revised full-request time is the actual paired start-to-selection-finish elapsed time; '
            'composite decision time is the slower lane decision plus selection overhead. Slower-lane request plus selection and the sum of lane request durations are reported separately. '
            'This is not an equal-CPU-cost comparison or two independent timing trials. Timings exclude one-time worker initialization, native drops, browser/HTTP and GPU queue wait. '
            'No fitting or test-drop feedback changes choices. Capture requires board-first rebound and one continuous second '
            'of whole-ball retention; later board, table, rim and robot contacts remain allowed. '
            'Native arms stay at checked endpoints. This does not validate driven-arm motion, perception or real hardware. '
            'The live planner remains unchanged.')
RETENTION_ROUNDOFF_S = 1e-12
TIMING_FIELDS = ('selection_s','current_decision_s','expanded_decision_s','current_request_s',
                 'expanded_request_s','revised_decision_s','revised_request_s','pair_wall_s','pair_planning_wall_s',
                 'revised_composite_request_s','lane_request_sum_s')



def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def percent90(values):
    """Prespecified nearest-rank 90th percentile (45th ordered value of 50)."""
    values=sorted(values)
    return values[max(0,math.ceil(.9*len(values))-1)]


def statistics(values):
    require(values and all(finite(v) and v>=0 for v in values), 'Finite nonnegative planning durations required')
    return dict(mean=mean(values), median=median(values), p90=percent90(values))


def contract_for(study):
    contract=read(study/'contract.json')
    require(contract.get('version')==STUDY_VERSION and contract.get('training_performed') is False,
            'Frozen comparison must declare no model fitting')
    require(contract.get('live_default_changed') is False and contract.get('matched_controls')==18
            and contract.get('max_native_releases')==118, 'No promotion and eighteen controls must be explicit')
    require(contract.get('fingerprint') == digest({k:v for k,v in contract.items() if k!='fingerprint'}), 'Frozen contract changed')
    require((contract.get('methods'),contract.get('test_positions'),contract.get('physics_substeps'),
             contract.get('attempts_per_method_per_position'),contract.get('scoring_version')) ==
            (list(METHODS),50,64,1,'sircus-board-first-native-capture-v4'), 'Expected fifty paired native64 attempts with unchanged scoring')
    require(finite(contract.get('planning_budget_s')) and contract['planning_budget_s']==30, 'The frozen thirty-second planning deadline is required')
    require(contract.get('confirmed_settings_count')==22, 'Twenty-two confirmed settings required')
    require(isinstance(contract.get('confirmed_sources_sha256'),str) and len(contract['confirmed_sources_sha256'])==64, 'Confirmed-source digest required')
    return contract


def compose(study, audit_path):
    study,audit_path=Path(study),Path(audit_path)
    report,audit=read(study/'report.json'),read(audit_path)
    require((report.get('version'),report.get('status'),report.get('phase'),audit.get('version'),audit.get('status')) ==
            (STUDY_VERSION,'completed','completed',AUDIT_VERSION,'passed'), 'Completed study and matching independent audit required')
    require(report.get('native_completed') is True and audit.get('frozen_before_test') is True
            and type(audit.get('checks_count')) is int and audit['checks_count']>0, 'Complete frozen native evidence must be audited')
    bindings={'report_sha256':'report.json','evidence_manifest_sha256':'evidence-manifest.json',
              'contract_sha256':'contract.json','choices_sha256':'choices.json','native_started_sha256':'native-started.json','selection_sha256':'selection.json',
              'raw_plans_sha256':'plans.json','comparison_plans_sha256':'comparison-plans.json'}
    for key,name in bindings.items():
        require(audit.get(key)==sha(study/name), 'Audit no longer binds '+name)
    contract=contract_for(study)
    manifest,choices,started=read(study/'evidence-manifest.json'),read(study/'choices.json'),read(study/'native-started.json')
    for name,expected in manifest.items():
        require(sha(contained(study,name))==expected, 'Changed evidence '+name)
    for name in ('contract.json','layouts.json','plans.json','comparison-plans.json','selection.json','choices.json','rows.jsonl','native-started.json','confirmed-seeds.json','confirmed-source-binding.json'):
        require(manifest.get(name)==sha(study/name),'Unbound comparison evidence '+name)
    for name,expected in contract['frozen_inputs'].items():
        require(sha(contained(study,name))==expected==choices['bindings'].get(name),'Frozen input changed '+name)
    expected=dict(choices['bindings'],**{'choices.json':sha(study/'choices.json')})
    require(started.get('bindings')==expected,'Choices were not bound before native execution')
    for name,expected_hash in expected.items():
        require(sha(contained(study,name))==expected_hash,'Native-start evidence changed '+name)
    seeds=read(study/'confirmed-seeds.json')
    require(isinstance(seeds,list) and len(seeds)==22 and digest(seeds)==contract['confirmed_sources_sha256'], 'Confirmed settings differ from frozen source digest')
    require(all(name in contract['frozen_inputs'] for name in ('confirmed-seeds.json','confirmed-source-binding.json','current-checkpoint.json')), 'Frozen source and model bindings required')
    layouts=read(study/'layouts.json')['layouts'];slots=choices['slots'];plans=read(study/'comparison-plans.json')
    selections=read(study/'selection.json')
    selected={r['id']:r for r in selections}
    require(len(layouts)==50 and len({r['id'] for r in layouts})==50
            and len({tuple(r['bucket_xy_m']) for r in layouts})==50
            and all(len(r['bucket_xy_m'])==2 and all(finite(v) for v in r['bucket_xy_m']) for r in layouts), 'Fifty distinct finite targets required')
    require(len(selections)==len(selected)==50 and set(selected)=={r['id'] for r in layouts},
            'One frozen source selection per fresh position required')
    keyed={(s['context_id'],s['method']):s for s in slots}
    wanted={(r['id'],method) for r in layouts for method in METHODS}
    require(len(slots)==len(keyed)==len({s['id'] for s in slots})==100 and set(keyed)==wanted, 'One slot for every method and target required')
    timed={(p['site']['layout']['id'],p['variant']):p['site'] for p in plans}
    require(len(plans)==len(timed)==100 and set(timed)==wanted,'One measured planning request per target and method required')
    rows=[json.loads(line) for line in (study/'rows.jsonl').read_text().splitlines() if line.strip()]
    native={r['id']:r for r in rows if r['adapter_directory']!='native-controls'}
    require(len({r['id'] for r in rows})==len(rows) and len(rows)-len(native)==18
            and set(native)=={s['id'] for s in slots if s['request'] is not None},'Exactly one native drop per admitted slot plus eighteen controls required')
    for phase in ('controls_pre','controls_post'):
        gate=report.get('controls',{}).get(phase,{})
        require(gate.get('status')=='passed' and gate.get('board_first_passed') is True,'Both matched control gates must pass')
    require(report.get('comparison')==audit.get('comparison'),'Report and independent comparison differ')
    controls=[r for r in rows if r['adapter_directory']=='native-controls']
    require(len(controls)==18 and all(r.get('native_release') is True and r.get('board_first_scalar_audit_passed') is True
            and r.get('board_first_score',{}).get('invalid_physics') is False for r in controls),
            'All eighteen controls need independently scored valid native releases')
    results=[];paired=dict(both=0,current_only=0,revised_only=0,neither=0)
    for layout in layouts:
        choice=selected[layout['id']]
        require(choice.get('bucket_xy_m')==layout['bucket_xy_m'], 'Selection target differs')
        require(choice['originals'].get('current') is None or choice['selection'].get('request') is not None,
                'The revised method must preserve an available checked baseline shot')
        timing=choice.get('timing',{})
        require(all(finite(timing.get(k)) and timing[k]>=0 for k in TIMING_FIELDS), 'All measured selection and lane times required')
        for source in ('current','expanded','revised'):
            require(timing[source+'_request_s']>=timing[source+'_decision_s'], 'Request time cannot precede the decision')
        require(math.isclose(timing['revised_decision_s'],max(timing['current_decision_s'],timing['expanded_decision_s'])+timing['selection_s'],rel_tol=1e-10,abs_tol=1e-10)
                and math.isclose(timing['revised_composite_request_s'],max(timing['current_request_s'],timing['expanded_request_s'])+timing['selection_s'],rel_tol=1e-10,abs_tol=1e-10),
                'Composite timing must include the slower shared lane and selection overhead')
        require(math.isclose(timing['revised_request_s'],timing['pair_wall_s'],rel_tol=1e-10,abs_tol=1e-10)
                and math.isclose(timing['pair_wall_s'],timing['pair_planning_wall_s']+timing['selection_s'],rel_tol=1e-10,abs_tol=1e-8),
                'Revised full request must retain actual paired elapsed time')
        require(math.isclose(timing['lane_request_sum_s'],timing['current_request_s']+timing['expanded_request_s'],rel_tol=1e-10,abs_tol=1e-10),
                'Combined lane request durations differ')
        row=dict(id=layout['id'],bucket_xy_m=layout['bucket_xy_m'],timing={k:timing[k] for k in TIMING_FIELDS})
        for method in METHODS:
            slot=keyed[layout['id'],method];site=timed[layout['id'],method]
            require(site['layout']['id']==layout['id'] and site['layout']['bucket_xy_m']==layout['bucket_xy_m'], 'Planning target changed')
            require(slot['request'] is None or slot['request'].get('bucket_xy_m')==layout['bucket_xy_m'], 'Native target changed')
            decision,request=site['decision_latency_s'],site['request_wall_s']
            require(finite(decision) and finite(request) and 0<=decision<=request,'Invalid measured request/decision time')
            require(math.isclose(decision,timing[method+'_decision_s'],rel_tol=1e-10,abs_tol=1e-10)
                    and math.isclose(request,timing[method+'_request_s'],rel_tol=1e-10,abs_tol=1e-10), 'Reported method timing differs from the frozen selection')
            source='current' if method=='current' else choice['selection'].get('selected')
            if slot['request'] is not None:
                require(source in ('current','expanded') and slot.get('source_method')==source, 'Checked command must retain its proof source')
                original=choice['originals'][source]
                physical=lambda r:{k:v for k,v in r.items() if k not in ('id','method')}
                require(isinstance(original,dict) and physical(slot['request'])==physical(original), 'Selected command changed from checked source')
                if method=='revised':require(choice['selection'].get('request')==original, 'Rule output differs from its exact checked source')
                recorded=native[slot['id']]
                require(recorded.get('result_method')==method and recorded.get('source_method')==source, 'Native outcome belongs to another method/source')
            else:
                require(choice['originals'].get('current') is None if method=='current' else choice['selection'].get('request') is None,
                        'A checked selected shot cannot be relabeled as a setup decline')
                source=None
            result=outcome(slot,native)
            route=native[slot['id']]['board_first_score'].get('route_class') if result=='capture' else None
            require(result!='capture' or route in ROUTES, 'Captured route must be explicitly classified')
            if result=='capture':
                score=native[slot['id']]['board_first_score']
                require(score.get('whole_ball_entry') is True and finite(score.get('max_retention_s'))
                        and score['max_retention_s']>=1.-RETENTION_ROUNDOFF_S, 'Capture needs whole-ball continuous one-second retention')
            row[DISPLAY_METHOD[method]]=dict(outcome=result,route=route,decision_s=decision,request_s=request,source_method=source)
            if method=='revised':
                require(isinstance(choice['selection'].get('reason'),str), 'Selection reason required')
                row['revised']['selection_reason']=choice['selection']['reason']
        old,new=row['current']['outcome']=='capture',row['revised']['outcome']=='capture'
        paired['both' if old and new else 'current_only' if old else 'revised_only' if new else 'neither']+=1
        results.append(row)
    require(report['comparison']['paired']==paired,'Paired gains/losses differ from recorded attempts')
    methods=[]
    for method in METHODS:
        key=DISPLAY_METHOD[method];column=[r[key] for r in results]
        counts={name:sum(r['outcome']==value for r in column) for name,value in
                (('captures','capture'),('setup_rejections','setup refused'),('released_misses','flight miss'),('invalid_physics','invalid physics'))}
        measured=report['comparison']['methods'][method]
        require(measured['positions']==50 and measured['releases']==50-counts['setup_rejections'], 'Release accounting differs')
        for key2,raw in (('captures','captures'),('setup_rejections','setup_rejections'),('released_misses','flight_misses'),('invalid_physics','invalid_physics')):
            require(measured[raw]==counts[key2],'Outcome accounting differs: '+raw)
        decision,request=statistics([r['decision_s'] for r in column]),statistics([r['request_s'] for r in column])
        for group,suffix in ((decision,'planning_s'),(request,'request_s')):
            for label,value in group.items():
                require(finite(measured.get(label+'_'+suffix)) and math.isclose(measured[label+'_'+suffix],value,rel_tol=1e-10,abs_tol=1e-10),'Measured planning statistic differs: '+label+'_'+suffix)
        checkpoint=sha(study/'current-checkpoint.json')
        require(audit.get('checkpoint_sha256',{}).get(method)==checkpoint,'Frozen checkpoint identity changed')
        routes={route:sum(r['route']==route for r in column) for route in ROUTES}
        require(sum(routes.values())==counts['captures'], 'Capture routes must partition captured drops')
        methods.append(dict(id=key,attempts=50,releases=measured['releases'],**counts,routes=routes,decision_s=decision,request_s=request,checkpoint_sha256=checkpoint))
    native_releases=18+sum(m['releases'] for m in methods)
    require(len(rows)==native_releases,'Total release count differs')
    wait,lease=report.get('gpu_wait_s'),report.get('gpu_lease_s')
    require(finite(wait) and wait>=0 and finite(lease) and lease>0,'GPU wait and execution time must be separate recorded durations')
    old,new=(m['captures'] for m in methods)
    timing_cost=dict(shared_current_lane=True,equal_cpu_cost=False,parallel_lanes=2,decision_budget_per_lane_s=30.,
        **{key:statistics([r['timing'][key] for r in results]) for key in ('selection_s','pair_wall_s','revised_composite_request_s','lane_request_sum_s')})
    return dict(version=VERSION,status='completed',phase='completed',audit_status='passed',positions=50,
        physics_substeps=64,attempts_per_position=1,frozen_before_test=True,planning_budget_s=contract['planning_budget_s'],
        confirmed_settings_count=22,confirmed_sources_sha256=contract['confirmed_sources_sha256'],
        methods=methods,results=results,paired=paired,controls_passed=18,native_releases=native_releases,
        training_performed=False,live_default_changed=False,timing_cost=timing_cost,
        gpu_wait_s=wait,gpu_lease_s=lease,checks_count=audit['checks_count'],protocol=PROTOCOL,
        conclusion=(f'Current planner {old}/50; revised rule {new}/50 ({new-old:+d}). '
                    'These are first drops at fifty fresh positions. The neural model and live planner remain unchanged.'),
        provenance=dict(report_sha256=sha(study/'report.json'),audit_sha256=sha(audit_path),
                        contract_sha256=sha(study/'contract.json'),manifest_sha256=sha(study/'evidence-manifest.json'),
                        selection_sha256=sha(study/'selection.json')))



def save(study,audit,output):
    study,audit,output=map(Path,(study,audit,output))
    require(not output.exists() and not output.is_symlink(),'Use a fresh display snapshot')
    contract=read(study/'contract.json');roots=[study.resolve()];receipts={audit.resolve()}
    for key in ('rule_parent','source_comparison'):
        binding=contract.get(key,{})
        if isinstance(binding.get('study'),str):roots.append(Path(binding['study']).resolve())
        if isinstance(binding.get('audit'),str):receipts.add(Path(binding['audit']).resolve())
    require(not any(output.resolve().is_relative_to(root) for root in roots) and output.resolve() not in receipts,
            'Display snapshot cannot overwrite original or parent evidence')
    section=compose(study,audit)
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x') as stream:
        json.dump(section,stream,indent=2,allow_nan=False);stream.write('\n')
    return dict(status=section['status'],positions=50,output_sha256=sha(output))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('study','audit','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':p.error("Set CUDA_VISIBLE_DEVICES='' for CPU-only publication")
    print(json.dumps(save(a.study,a.audit,a.output)))


if __name__=='__main__':main()
