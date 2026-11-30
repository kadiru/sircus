"""Independent audit of every saved alternative at six known missed targets.

No fitting, inference, replanning, or CUDA execution occurs in this checker.
The checked source pool is reconstructed independently and native traces are
rescored with the scalar board-first retention oracle.
"""
from __future__ import annotations

from collections import defaultdict
import copy
import math
from pathlib import Path
import re

import numpy as np

from .benchmark_verify import Checks, contained, digest, read, sha
from .approach_comparison_audit import inventory, verify_initial_trace, verify_historical_observation
from .preserved_shot_audit import verify_parent_binding

VERSION = "sircus-checked-alternatives-independent-audit-v1"
STUDY_VERSION = "sircus-checked-alternatives-study-v1"
METHODS = ("checked",)
REPEATS = 3


def physical_request(request):
    return {k:v for k,v in request.items() if k not in {"id","method","stratum"}}


def expected_schedule(contract, slots):
    """Rebuild adapter-homogeneous packets from the frozen slot order."""
    from .stalled_reference_plan import request_mode
    if len({s["id"] for s in slots}) != len(slots):
        raise ValueError("Duplicate release identity")
    lanes = {mode:[] for mode in ("reference","direct_first")}
    for slot in slots:
        if (slot["method"],slot["source_method"]) != ("checked","current"):
            raise ValueError("Only saved checked commands from current preparation")
        if slot["request"] is None or slot["request"]["id"] != slot["id"]:
            raise ValueError("All admitted candidates must have exact release identities")
        lanes[request_mode(slot["request"])].append(slot["id"])
    packets = []
    for offset in range(0,max(map(len,lanes.values()),default=0),32):
        for mode,identities in lanes.items():
            ids = identities[offset:offset+32]
            if ids:
                packets.append(dict(method="checked",source_method="current",adapter=mode,request_ids=ids))
    return packets


def verify_native(a, checks, contract, report, choices):
    """Recompute all native outcomes and command associations from dense traces."""
    from . import board_first_score_oracle as revised
    from . import table_assisted_score_oracle as historical
    from .approach_comparison_study import board_first_controls, lines
    from .direct_path_first_audit import verify_heading
    from .cell1050_rebound_study import control_requests
    from .policy64_verify import audit_native_options
    from .table_assisted_env import _same
    study = a.output
    slots = choices["slots"]
    by_slot = {s["id"]:s for s in slots}
    packets = expected_schedule(contract,slots)
    selected = {s["id"]:s["request"] for s in slots if s["request"] is not None}
    planned = {method:[selected[identity] for packet in packets if packet["method"]==method
                       for identity in packet["request_ids"]] for method in METHODS}
    started = read(study/"native-started.json")
    expected_bindings = dict(choices["bindings"],**{"choices.json":sha(study/"choices.json")})
    checks.equal(started["bindings"],expected_bindings,"Native start binds all preflight evidence")
    for name,expected in started["bindings"].items():
        checks.equal(sha(contained(study,name)),expected,"Native-start binding/"+name)
    checks.equal(started["requests_sha256"],digest(planned),"Exact frozen native command ledger")
    checks.equal(started["native_schedule_sha256"],sha(study/"native-schedule.json"),"Native packet schedule frozen")
    rows = lines(study/"rows.jsonl")
    sources = read(a.parent_study/"control-replays.json")
    controls = {phase:control_requests(sources,phase) for phase in ("controls_pre","controls_post")}
    requests = dict(selected)
    requests.update({r["id"]:r for group in controls.values() for r in group})
    expected_order = ([r["id"] for r in controls["controls_pre"]]
        + [identity for packet in packets for identity in packet["request_ids"]]
        + [r["id"] for r in controls["controls_post"]])
    checks.equal([r["id"] for r in rows],expected_order,"Every native repeat/control in frozen packet order")
    checks.equal(len({r["id"] for r in rows}),len(rows),"Unique observed native identities")
    checks.equal(len(rows),len(requests),"All and only expected native drops")
    checks.require(len(rows)<=contract["max_native_releases"],"No extra native search releases")
    checks.equal(contract["max_native_releases"],len(slots)+18,"Evaluation cap includes every slot plus eighteen controls")
    packet_names = {row["request_packet"] for row in rows}
    checks.equal(packet_names,{p.relative_to(study).as_posix() for p in (study/"requests").glob("*.json")},
                 "No undeclared native request packets")
    observed_packets, seen = [],set()
    for row in rows:
        name = row["request_packet"]
        if name in seen:continue
        seen.add(name)
        packet = read(contained(study,name))
        measured = [r for r in rows if r["request_packet"]==name]
        checks.equal(packet["rows"],[requests[r["id"]] for r in measured],"Exact command bytes in packet/"+name)
        checks.require(all(r["request_packet_sha256"]==sha(study/name) and r["adapter_directory"]==packet["adapter_directory"]
                           for r in measured),"Authenticated packet and execution namespace/"+name)
        if row["id"] in by_slot:
            selected_slots = [by_slot[r["id"]] for r in measured]
            method, source = selected_slots[0]["method"], selected_slots[0]["source_method"]
            checks.require(all((s["method"],s["source_method"])==(method,source) for s in selected_slots),
                           "Homogeneous result and proof source lane/"+name)
            checks.equal(packet["adapter_directory"],"native-"+source,"Original proof namespace used/"+name)
            checks.equal((packet["method"],packet["source_method"]),(method,source),"Packet result and source labels/"+name)
            observed_packets.append(dict(method=method,source_method=source,adapter=packet["native_adapter_mode"],
                                         request_ids=[r["id"] for r in measured]))
        else:
            checks.equal((packet["adapter_directory"],packet["native_adapter_mode"]),
                         ("native-controls","matched_control"),"Matched control adapter/"+name)
    checks.equal(observed_packets,packets,"Actual batch boundaries, adapters and proof sources match frozen schedule")
    calibration = read(study/"calibration.json")["score_config"]
    prior, home = read(study/"training-prior.json"),read(study/"setup-home.json")
    groups,resolutions = defaultdict(list),defaultdict(dict)
    for row in rows:
        request = requests[row["id"]]
        for key in ("id","bucket_xy_m","values"):
            checks.equal(row[key],request[key],row["id"]+"/exact requested "+key)
        checks.require(row["native_release"] is True and row["action_substituted"] is False,
                       row["id"]+"/unsubstituted native release")
        if row["id"] in by_slot:
            slot=by_slot[row["id"]]
            checks.equal(row["adapter_directory"],"native-"+slot["source_method"],row["id"]+"/source proof directory")
            checks.equal((row["result_method"],row["source_method"]),(slot["method"],slot["source_method"]),
                         row["id"]+"/native result and source labels")
            directory=study/row["adapter_directory"]
            verify_heading(row,request,directory,contract["scene"],home,prior,resolutions[str(directory)],checks)
        else:
            checks.equal(row["adapter_directory"],"native-controls",row["id"]+"/control namespace")
        groups[row["adapter_directory"],row["native_cache_file"]].append(row)
    for (directory,filename),group in groups.items():
        path=contained(study/directory,filename)
        checksum=sha(path)
        with np.load(path,allow_pickle=False) as archive:
            arrays={name:archive[name] for name in archive.files}
        columns=[]
        for row in group:
            col=row["native_cache_row"]
            columns.append(col)
            checks.equal((checksum,str(arrays["record_ids"][col])),
                         (row["native_cache_sha256"],row["id"]),row["id"]+"/authenticated dense column")
            verify_initial_trace(row,arrays,col,checks)
            trace={key:arrays[key][:,col] for key in ("position_m","velocity_m_s","forces_N")}
            for key in ("time_s","dt_s"):
                if key in arrays:trace[key]=arrays[key]
            if "contact_distance_m" in arrays:trace["contact_distance_m"]=arrays["contact_distance_m"][:,col]
            args=contract["scene"],row["bucket_xy_m"],row["board_normal"],calibration,trace
            verify_historical_observation(row,historical.score_trace(*args),checks)
            new=revised.score_trace(*args)
            _same(row["board_first_score"],new,row["id"]+"/independent board-first retention score")
            checks.count+=len(new)
            checks.equal(row["board_first_scalar_audit_passed"],True,row["id"]+"/producer scalar crosscheck recorded")
        checks.equal(len(set(columns)),len(columns),directory+"/unique trace columns/"+filename)
        # Simulator batches can include inert padding worlds; every named
        # record is associated with one saved observation, not hidden drops.
        named={str(identity) for identity in arrays["record_ids"] if str(identity)}
        checks.equal(named,{r["id"] for r in group},directory+"/all recorded worlds accounted/"+filename)
    observed_dirs={row["adapter_directory"] for row in rows}
    for directory in observed_dirs:
        audit_native_options(study/directory,contract["scene"],calibration,a.assets,checks)
        checks.equal({name for namespace,name in groups if namespace==directory},
                     {p.relative_to(study/directory).as_posix() for p in (study/directory).rglob("*.npz")},
                     directory+"/no uncounted native traces")
    all_npz={p.relative_to(study).as_posix() for p in study.rglob("*.npz")}
    checks.equal(all_npz,{str(Path(directory)/filename) for directory,filename in groups},
                 "No native cache outside authenticated execution namespaces")
    for phase in controls:
        ids={row["id"] for row in controls[phase]}
        gate=board_first_controls([r for r in rows if r["id"] in ids])
        checks.equal(gate["status"],"passed",phase+"/direct, table and miss controls pass")
        checks.equal(report["controls"][phase],gate,phase+"/reported control gate")
    checks.require(type(report["gpu_wait_s"]) in (int,float) and math.isfinite(report["gpu_wait_s"]) and report["gpu_wait_s"]>=0,
                   "GPU waiting separated from planning time")
    checks.require(0<report["gpu_lease_s"]<=contract["gpu_cap_s"]<=3600,"Native GPU lease within one-hour cap")
    return rows



def source_pool(site, checks, *, proof_root=None):
    """Independently retain every unique exact command/proof in admitted order."""
    from .stalled_reference_plan import request_mode
    layout, choice = site["layout"],site["choice"]
    checks.require(site["status"] in {"completed","deadline"},layout["id"]+"/successful parent preparation")
    checks.equal((choice["context_id"],choice["bucket_xy_m"]),(layout["id"],layout["bucket_xy_m"]),"Original chosen target")
    pool, names, physical = [],set(),set()
    for stage in ("neural","branches"):
        for request in site["plan"][stage]["admitted"]:
            name = request["id"]
            checks.require(isinstance(name,str) and bool(name) and name not in names,"Unique saved admitted candidate ID")
            names.add(name)
            checks.equal((request["context_id"],request["bucket_xy_m"],request["native_prepared"]),
                         (layout["id"],layout["bucket_xy_m"],True),name+"/same target and checked native command")
            request_mode(request)
            for prefix in ("context_resolution","prepared_connection"):
                checksum,filename=request[prefix+"_sha256"],request[prefix+"_file"]
                checks.require(isinstance(checksum,str) and re.fullmatch(r"[0-9a-f]{64}",checksum) is not None,"Full proof checksum")
                checks.require(isinstance(filename,str) and bool(filename) and not Path(filename).is_absolute()
                               and not any(part in {".",".."} for part in Path(filename).parts),"Contained source proof")
                if proof_root is not None:
                    checks.equal(sha(contained(proof_root,filename)),checksum,name+"/saved proof bytes")
            key=digest(physical_request(request))
            if key not in physical:
                physical.add(key);pool.append(request)
    checks.require(choice["request"] is not None,"Historical missed position had a released choice")
    matches=[r for r in pool if physical_request(r)==physical_request(choice["request"])]
    checks.equal(len(matches),1,"Original current shot survives complete saved pool")
    first=matches[0]
    return [first]+[r for r in pool if r is not first]


def missed_layouts(parent, checks):
    """Use paired archived outcomes, not a handpicked set of convenient targets."""
    report=read(parent/"report.json")
    positions=report["comparison"]["positions"]
    checks.equal(len({p["id"] for p in positions}),len(positions),"Unique parent paired target outcomes")
    missed={p["id"] for p in positions if p["captures"]=={"current":False,"postik":False}}
    checks.equal(len(missed),6,"All six shared misses from the parent comparison")
    layouts=[l for l in read(parent/"layouts.json")["layouts"] if l["id"] in missed]
    checks.equal({l["id"] for l in layouts},missed,"Every missed target has original coordinates")
    return layouts


def verify_slots(layouts,pools,slots,checks):
    """Every saved candidate gets three fixed repeats with unchanged commands."""
    expected=[]
    for layout in layouts:
        identity=layout['id']
        for index,request in enumerate(pools[identity]['candidates']):
            for repeat in range(REPEATS):
                name=f'{identity}-candidate-{index:02d}-r{repeat}'
                command=dict(copy.deepcopy(request),id=name,method='checked',stratum=layout['stratum'])
                expected.append(dict(id=name,context_id=identity,candidate_id=request['id'],
                    candidate_index=index,method='checked',source_method='current',repeat_index=repeat,request=command))
    checks.equal(slots,expected,'Every candidate/repeat exact command and original proof fields')
    checks.equal(len({s['id'] for s in slots}),len(slots),'Unique repeat identities')


def verify_preparation(a):
    from .corrected_grid import source_manifest
    from .clearance_expansion_study import native_inputs
    checks,study=Checks(),a.output
    contract,report=read(study/'contract.json'),read(study/'report.json')
    checks.equal(contract.get('fingerprint'),digest({k:v for k,v in contract.items() if k!='fingerprint'}),'Contract fingerprint')
    checks.equal(contract['source_sha256'],source_manifest(Path(__file__).resolve().parents[2]),'Frozen computational producer')
    parent,original=verify_parent_binding(contract['source_parent'],checks,'Audited post-IK parent')
    checks.equal((parent,Path(contract['source_parent']['audit'])),(a.source_study.resolve(),a.source_audit.resolve()),'Explicit parent arguments')
    checks.equal(original['version'],'sircus-postik-capture-ranker-study-v1','Original frozen paired comparison')
    checks.equal(read(a.source_audit)['version'],'sircus-postik-capture-ranker-independent-audit-v1','Original independent audit version')
    checks.equal((contract['version'],contract['cohort'],contract['methods'],contract['raw_methods']),
                 (STUDY_VERSION,'development',['checked'],['current']),'Known failures diagnostic, not fresh evaluation')
    checks.equal((contract['training_performed'],contract['live_default_changed'],contract['physics_substeps'],contract['scoring_version']),
                 (False,False,64,'sircus-board-first-native-capture-v4'),'No training/promotion; unchanged native64 v4 score')
    checks.equal((contract['test_positions'],contract['candidate_count'],contract['attempts_per_candidate'],contract['max_native_releases'],contract['matched_controls']),
                 (6,39,3,135,18),'All candidates repeated with eighteen controls')
    checks.equal(contract['native_execution'],dict(version='sircus-checked-alternatives-native-v1',batch_size=32,adapter_order=['reference','direct_first']),'Frozen native batch protocol')
    for key in ('scene','identity','parent','scoring_version','physics_substeps'):
        checks.equal(contract[key],original[key],'Unchanged source native configuration/'+key)
    native_spec,_,_,reference=native_inputs(a)
    checks.equal((native_spec['scene'],native_spec['identity']),(contract['scene'],contract['identity']),'Matched control scene and assets')
    checks.equal(reference['scene'],contract['scene'],'Actual runtime scene')
    layouts=missed_layouts(parent,checks)
    checks.equal(read(study/'layouts.json'),dict(layouts=layouts,cohort='development',historical_test_scores_unchanged=True),'Original target positions and historical-score separation')
    checks.equal(contract['processing_order'],[l['id'] for l in layouts],'Frozen source target order')
    source_plans={p['site']['layout']['id']:p['site'] for p in read(parent/'plans.json')}
    selections={s['context_id']:s for s in read(parent/'selection.json')}
    expected_pools={}
    proofs={}
    for layout in layouts:
        identity=layout['id'];site=source_plans[identity]
        checks.equal(site,read(parent/'preparation/current'/(identity+'.json')),identity+'/source plan exact archived receipt')
        pool=source_pool(site,checks,proof_root=parent/'native-current')
        checks.equal([digest(physical_request(r)) for r in pool],
                     [c['physical_request_sha256'] for c in selections[identity]['candidates']],identity+'/complete originally ranked pool')
        historical={m:digest(physical_request(selections[identity]['choices'][m]['request'])) for m in ('current','postik')}
        expected_pools[identity]=dict(source_plan_sha256=digest(site),candidates=pool,historical_choices=historical)
        for request in pool:
            for prefix in ('context_resolution','prepared_connection'):
                name='native-current/'+request[prefix+'_file']
                checks.equal(sha(contained(study,name)),request[prefix+'_sha256'],request['id']+'/exact copied source proof')
                checks.equal(sha(contained(study,name)),sha(contained(parent,name)),request['id']+'/copy equals immutable source')
                proofs[name]=request[prefix+'_sha256']
    pools=read(study/'candidate-pools.json')
    checks.equal(pools,expected_pools,'Exact complete saved pools and historical selections')
    checks.equal(sum(len(p['candidates']) for p in pools.values()),39,'All thirty-nine saved choices')
    checks.equal(read(study/'admission-proof-bindings.json'),proofs,'Exact selected source proof inventory')
    copied=('training-prior.json','calibration.json','setup-home.json','verification.json')
    for name in copied:checks.equal(sha(study/name),sha(parent/name),'Unchanged frozen native input/'+name)
    expected_frozen=dict(proofs,**{name:sha(study/name) for name in (*copied,'layouts.json','candidate-pools.json','admission-proof-bindings.json')})
    checks.equal(contract['frozen_inputs'],expected_frozen,'No omitted or extra frozen input')
    choices=read(study/'choices.json')
    verify_slots(layouts,pools,choices['slots'],checks)
    checks.equal(read(study/'native-schedule.json'),expected_schedule(contract,choices['slots']),'Every native release in exact homogeneous packet order')
    expected_bindings=dict(expected_frozen,**{name:sha(study/name) for name in ('contract.json','native-schedule.json')})
    checks.equal(choices['bindings'],expected_bindings,'Exact complete pre-native bindings')
    for name,checksum in choices['bindings'].items():checks.equal(sha(contained(study,name)),checksum,'Frozen input unchanged/'+name)
    checks.equal((report['version'],report['training']['performed'],report['live_default_changed'],report['physics_substeps']),
                 (STUDY_VERSION,False,False,64),'Report declares development only, no retraining or promotion')
    return checks,contract,report,inventory(study),layouts,pools,choices


def preflight(a):
    checks,contract,report,manifest,layouts,pools,choices=verify_preparation(a)
    checks.equal((report['status'],report['phase']),('running','prepared'),'Finished immutable preparation')
    for name in ('native-started.json','rows.jsonl','timing.jsonl','evidence-manifest.json'):
        checks.require(not(a.output/name).exists(),'No native release before independent preflight/'+name)
    checks.require(not any(a.output.rglob('*.npz')),'No hidden native traces before preflight')
    bindings=dict(choices['bindings'],**{'choices.json':sha(a.output/'choices.json')})
    return dict(version=VERSION,study_version=STUDY_VERSION,cohort='development',stage='preflight',status='passed',
        checks_count=checks.count,frozen_before_test=True,contract_sha256=sha(a.output/'contract.json'),
        choices_sha256=sha(a.output/'choices.json'),candidate_pools_sha256=sha(a.output/'candidate-pools.json'),
        preparation_manifest_sha256=digest(bindings),positions=len(layouts),candidates=39,native_releases=135)


def require_preflight(a):
    path=a.preflight_output
    if path is None or not path.is_file() or path.resolve().is_relative_to(a.output.resolve()):
        raise ValueError('Separate preflight receipt outside study required')
    receipt,choices=read(path),read(a.output/'choices.json')
    bindings=dict(choices['bindings'],**{'choices.json':sha(a.output/'choices.json')})
    if (receipt.get('version')!=VERSION or receipt.get('stage')!='preflight' or receipt.get('status')!='passed'
        or receipt.get('frozen_before_test') is not True or receipt.get('checks_count',0)<=0
        or receipt.get('contract_sha256')!=sha(a.output/'contract.json')
        or receipt.get('choices_sha256')!=sha(a.output/'choices.json')
        or receipt.get('candidate_pools_sha256')!=sha(a.output/'candidate-pools.json')
        or receipt.get('preparation_manifest_sha256')!=digest(bindings)):
        raise ValueError('Preflight does not bind exact frozen alternatives')
    for name,checksum in bindings.items():
        if sha(contained(a.output,name))!=checksum:raise ValueError('Changed preflight input: '+name)
    return receipt


def independent_summary(layouts,pools,slots,rows):
    """Account all three repeats, including invalid/noncapturing outcomes."""
    native=[r for r in rows if r['adapter_directory']!='native-controls']
    observed={r['id']:r for r in native}
    if len(observed)!=len(native) or set(observed)!={s['id'] for s in slots}:
        raise ValueError('Exactly all frozen release outcomes required')
    results=[]
    for layout in layouts:
        identity=layout['id'];candidates=[]
        for index,request in enumerate(pools[identity]['candidates']):
            own=[s for s in slots if s['context_id']==identity and s['candidate_index']==index]
            if len(own)!=3 or {s['repeat_index'] for s in own}!={0,1,2}:
                raise ValueError('Each candidate requires all three distinct repeats')
            scores=[observed[s['id']]['board_first_score'] for s in sorted(own,key=lambda s:s['repeat_index'])]
            for score in scores:
                if type(score['route_success']) is not bool or type(score['invalid_physics']) is not bool or (score['route_success'] and score['invalid_physics']):
                    raise ValueError('Capture cannot include invalid physics')
            key=digest(physical_request(request))
            candidates.append(dict(candidate_id=request['id'],candidate_index=index,physical_request_sha256=key,repeats=3,
                captures=sum(s['route_success'] for s in scores),invalid_physics=sum(s['invalid_physics'] for s in scores),
                selected_by=[m for m in ('current','postik') if pools[identity]['historical_choices'][m]==key],
                outcomes=[s['route_success'] for s in scores]))
        captured=[c for c in candidates if c['captures']>0]
        other=[c for c in captured if not c['selected_by']]
        diagnosis='selection_opportunity' if other else 'repeatability_issue' if captured else 'new_configurations_needed'
        results.append(dict(id=identity,bucket_xy_m=layout['bucket_xy_m'],candidate_count=len(candidates),capturing_settings=len(captured),
            confirmed_settings=sum(c['captures']==3 for c in candidates),releases=3*len(candidates),captures=sum(c['captures'] for c in candidates),
            invalid_physics=sum(c['invalid_physics'] for c in candidates),diagnosis=diagnosis,candidates=candidates))
    totals={key:sum(r[key] for r in results) for key in ('capturing_settings','confirmed_settings','releases','captures','invalid_physics')}
    totals.update(positions=len(results),candidates=sum(r['candidate_count'] for r in results),
        positions_with_capture=sum(r['capturing_settings']>0 for r in results),
        positions_with_confirmed_capture=sum(r['confirmed_settings']>0 for r in results))
    return dict(positions=results,totals=totals)


def audit(a):
    checks,contract,report,actual,layouts,pools,choices=verify_preparation(a)
    study=a.output
    checks.equal((report['status'],report['phase'],report.get('native_completed')),('completed','completed',True),'Completed native development experiment')
    checks.equal(read(study/'evidence-manifest.json'),actual,'Every saved evidence byte authenticated')
    checks.equal(report['evidence_manifest_sha256'],sha(study/'evidence-manifest.json'),'Report binds complete final inventory')
    require_preflight(a)
    rows=verify_native(a,checks,contract,report,choices)
    checks.equal(read(study/'native-started.json')['preflight_sha256'],sha(a.preflight_output),'Native run followed exact independent preflight')
    comparison=independent_summary(layouts,pools,choices['slots'],rows)
    checks.equal(report['comparison'],comparison,'Independent candidate-repeat accounting and diagnosis')
    checks.equal(report['progress']['completed_releases'],len(choices['slots']),'Release count excludes eighteen controls')
    checks.equal((report['progress']['prepared'],report['progress']['planned_releases']),(6,117),'All six candidate pools completed')
    return dict(version=VERSION,study_version=STUDY_VERSION,cohort='development',stage='audit',status='passed',
        checks_count=checks.count,frozen_before_test=True,report_sha256=sha(study/'report.json'),
        evidence_manifest_sha256=sha(study/'evidence-manifest.json'),contract_sha256=sha(study/'contract.json'),
        choices_sha256=sha(study/'choices.json'),candidate_pools_sha256=sha(study/'candidate-pools.json'),
        preflight_sha256=sha(a.preflight_output),native_started_sha256=sha(study/'native-started.json'),comparison=comparison,
        scope='All original checked candidates and commands preserved; every native64 trace independently rescored. Known-target diagnosis, not new policy accuracy, driven-arm or hardware validation.')
