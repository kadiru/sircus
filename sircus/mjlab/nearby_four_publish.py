"""Publish audited nearby-shot search outcomes, without changing the planner."""
from __future__ import annotations
import argparse
import copy
import json
import math
from pathlib import Path
import time

from .approach_comparison_publish import require
from .benchmark_verify import contained, digest, read, sha
from .board_fallback_publish import audited_report
from .nearby_transfer_publish import protect_destination
from .sweep_worker import atomic

VERSION = 'sircus-nearby-four-display-v1'
STUDY_VERSION = 'sircus-nearby-four-study-v1'
AUDIT_VERSION = 'sircus-nearby-four-independent-audit-v1'
CASES = tuple('postik-test-'+s for s in ('17','32','34','49'))


def integer(n): return type(n) is int and n >= 0


def compact_results(raw):
    require([c['id'] for c in raw.get('cases',[])] == list(CASES), 'All four fixed development targets required')
    results=[]
    for case in raw['cases']:
        xy=case['bucket_xy_m']
        require(len(xy)==2 and all(type(n) in (int,float) and math.isfinite(n) for n in xy),'Finite bucket coordinates required')
        groups={}
        for key in ('original','search','repeat'):
            g=case['results'][key]
            require(all(integer(g.get(k)) for k in ('requested','completed','released','captures'))
                    and g['requested']==g['completed']==g['released']
                    and g['captures']<=g['completed'],'Complete accounted releases required')
            groups[key]={k:g[k] for k in ('requested','completed','released','captures')}
        require(groups['original']['completed']==3 and groups['search']['completed']==case['selected']<=20
                and groups['repeat']['completed']==3*groups['search']['captures'],'Three repeats per new capture required')
        settings=[]
        for winner in case['repeated_settings']:
            req=winner['request'];values=req['values']
            require(len(values)==5 and all(type(n) in (int,float) and math.isfinite(n) for n in values),'Five finite shot parameters required')
            require(winner['repeat_completed']==3 and integer(winner['repeat_captures']) and winner['repeat_captures']<=3,'Completed repeat count required')
            settings.append(dict(candidate_id=winner['candidate_id'],values=values,
                board_heading_offset_deg=req.get('board_heading_offset_deg',0.),
                board_twist_deg=req.get('board_twist_deg',0.),
                source_bank_id=req['source_bank_id'],source_distance_m=req['source_distance_m'],
                transfer_mode=req['transfer_mode'],parameter_delta=copy.deepcopy(req['parameter_delta']),
                repeat_completed=3,repeat_captures=winner['repeat_captures']))
        require(len(settings)==groups['search']['captures'] and len({s['candidate_id'] for s in settings})==len(settings)
                and sum(s['repeat_captures'] for s in settings)==groups['repeat']['captures'],'Every new capturing setting repeated exactly once in summary')
        confirmed=sum(s['repeat_captures']==3 for s in settings)
        require(len(case['confirmed_settings'])==confirmed,'Confirmed setting count mismatch')
        require(all(integer(case.get(k)) for k in ('proposed','checked','admitted','selected')),'Preparation counts required')
        results.append(dict(id=case['id'],bucket_xy_m=xy,**{k:case[k] for k in ('proposed','checked','admitted','selected')},
                            results=groups,confirmed_settings=confirmed,settings=settings))
    totals=dict(positions=4,settings_tested=sum(c['selected'] for c in results),
        initial_captures=sum(c['results']['search']['captures'] for c in results),
        confirmed_settings=sum(c['confirmed_settings'] for c in results),
        recovered_positions=sum(c['confirmed_settings']>0 for c in results),
        diagnostic_releases=sum(sum(g['released'] for g in c['results'].values()) for c in results))
    return results,totals


def compose(study,audit_path):
    study,audit_path=Path(study),Path(audit_path)
    raw,provenance=audited_report(study,audit_path)
    audit,spec=read(audit_path),read(study/'contract.json')
    require(raw.get('version')==STUDY_VERSION and raw.get('phase')=='completed' and raw.get('physics_substeps')==64,
            'Completed native64 nearby-four study required')
    require(audit.get('version')==AUDIT_VERSION and integer(audit.get('checks_count')) and audit['checks_count']>0,
            'Independent nearby-four audit required')
    require(spec.get('version')==STUDY_VERSION and spec.get('physics_substeps')==64
            and spec.get('fingerprint')==digest({k:v for k,v in spec.items() if k!='fingerprint'}),'Unchanged native64 contract required')
    for name,key in (('contract.json','contract_sha256'),('preparation.json','plan_sha256'),('source-bank.json','source_bank_sha256')):
        require(audit.get(key)==sha(study/name),'Audit no longer binds '+name)
        provenance[key]=sha(study/name)
    manifest=read(study/'evidence-manifest.json')
    for name,value in manifest.items():require(sha(contained(study,name))==value,'Changed evidence: '+name)
    for name in ('contract.json','preparation.json','source-bank.json','slots.json','repeat-slots.json','rows.jsonl','native-started.json'):
        require(manifest.get(name)==sha(study/name),'Unbound evidence: '+name)
    for phase in ('controls_pre','controls_post'):
        gate=raw.get('controls',{}).get(phase,{})
        require(gate.get('status')=='passed' and gate.get('board_first_passed') is True,'Both version-4 control gates must pass')
    results,totals=compact_results(raw)
    preservation=raw.get('preservation',{})
    require(preservation.get('settings')==3 and preservation.get('completed')==9
            and integer(preservation.get('captures')) and preservation['captures']<=9,'Three successful recipes must have nine preservation drops')
    require(raw.get('native_releases')==totals['diagnostic_releases']+9+18<=359,'All native releases accounted including preservation and controls')
    rows=[json.loads(l) for l in (study/'rows.jsonl').read_text().splitlines() if l.strip()]
    require(len(rows)==raw['native_releases'] and len({r['id'] for r in rows})==len(rows),'Distinct complete native records required')
    provenance['manifest_sha256']=provenance.pop('evidence_manifest_sha256')
    return dict(version=VERSION,status='completed',phase='completed',audit_status='passed',cohort='development',
        physics_substeps=64,repeats_per_capture=3,live_default_changed=False,training_performed=False,
        observed_at_unix=time.time(),results=results,totals=totals,
        preservation={k:preservation[k] for k in ('settings','completed','captures')},controls=dict(passed=18,total=18),
        native_releases=len(rows),checks_count=audit['checks_count'],provenance=provenance,
        progress_text='All scheduled drops and fresh repeats completed; independent audit passed.')


def publish(study,audit,display):
    study,audit,display=map(Path,(study,audit,display))
    protect_destination(study,audit,display,read(study/'contract.json')['source_paths'])
    section=compose(study,audit)
    report=read(display);report['nearby_four']=section;atomic(display,report)
    return section


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('study','audit','display-report'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();s=publish(a.study,a.audit,a.display_report)
    print(json.dumps(dict(status=s['status'],totals=s['totals'])))

if __name__=='__main__':main()
