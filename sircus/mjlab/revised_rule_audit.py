"""Independent audit of the frozen revised rule on fresh bucket placements.

Reconstructs checked producers, immutable selection, complete release accounting
and native64 capture scores. This checker does not plan, train or run a drop.
"""
from __future__ import annotations
from collections import defaultdict
import copy
import math
from pathlib import Path
from statistics import median
import random
import numpy as np

from .benchmark_verify import Checks, contained, digest, read, sha
from .confirmed_seed_audit import (
    inventory, history_coordinates, verify_frozen_models, verify_seed_evidence,
    verify_plans, verify_initial_trace, verify_historical_observation,
)
from .preserved_shot_audit import verify_parent_binding
from .uncertain_flight_audit import verify_selection_rule

VERSION = "sircus-revised-rule-independent-audit-v1"
STUDY_VERSION = "sircus-revised-rule-comparison-v1"
METHODS = ("current", "revised")
RAW_METHODS = ("current", "expanded")


def physical_request(request):
    return {k:v for k,v in request.items() if k not in {"id","method"}}


def expected_schedule(contract, slots):
    """One bounded native release per admitted method/target; declines remain slots."""
    from .stalled_reference_plan import request_mode
    order=contract["processing_order"]
    if len(order)!=50 or len(set(order))!=50:
        raise ValueError("Exactly fifty unique frozen targets required")
    indexed={(s["context_id"],s["method"]):s for s in slots}
    if (len(slots)!=100 or len(indexed)!=100 or len({s["id"] for s in slots})!=100
            or set(indexed)!={(identity,method) for identity in order for method in METHODS}):
        raise ValueError("Exactly one unique slot per method and target required")
    lanes={(method,source,mode):[] for method in METHODS for source in RAW_METHODS
           for mode in ("reference","direct_first")}
    for identity in order:
        for method in METHODS:
            slot=indexed[identity,method];request=slot["request"]
            if request is None:
                if slot["source_method"] is not None:raise ValueError("Decline cannot name an execution source")
                continue
            source=slot["source_method"]
            if source not in RAW_METHODS or request["id"]!=slot["id"]:
                raise ValueError("Admitted command/source identity required")
            if method=="current" and source!="current":raise ValueError("Current lane cannot use an expanded command")
            lanes[method,source,request_mode(request)].append(slot["id"])
    packets=[]
    for offset in range(0,max(map(len,lanes.values())),32):
        for (method,source,adapter),ids in lanes.items():
            subset=ids[offset:offset+32]
            if subset:packets.append(dict(method=method,source_method=source,adapter=adapter,request_ids=subset))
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


def verify_retained_source(previous, current, checks):
    """No old selector, predictor, score or dependency module can silently change."""
    required={"sircus/mjlab/uncertain_flight_plan.py","sircus/mjlab/board_recontact_plan.py",
              "sircus/mjlab/intergrid_flight_ranker.py","sircus/mjlab/board_first_score.py"}
    checks.require(required<=set(previous),"Prior rule binds its forecast and scoring source")
    for name,checksum in previous.items():
        checks.equal(current.get(name),checksum,"Frozen rule/dependency source retained/"+name)


def verify_transitive_proofs(study, selections, bindings, checks):
    """Traverse both candidates' nested saved-path references, including fallbacks."""
    pending=[]
    for case in selections:
        for source in RAW_METHODS:
            request=case["originals"][source]
            if request is None:continue
            for stem in ("context_resolution","prepared_connection"):
                pending.append((source,request[stem+"_file"],request[stem+"_sha256"]))
    found={}
    while pending:
        source,name,checksum=pending.pop()
        checks.require(isinstance(name,str) and name.endswith('.json'),"Contained saved-path JSON required")
        path=contained(study/('native-'+source),name);relative='native-'+source+'/'+name
        if relative in found:
            checks.equal(found[relative],checksum,"Consistent repeated saved-path proof")
            continue
        checks.equal(bindings.get(relative),checksum,"Proof included in frozen preparation/"+relative)
        checks.equal(sha(path),checksum,"Exact saved-path proof bytes/"+relative)
        found[relative]=checksum
        todo=[read(path)]
        while todo:
            node=todo.pop()
            if isinstance(node,list):todo.extend(node)
            elif isinstance(node,dict):
                for key,value in node.items():
                    digest_key='sha256' if key=='file' else key[:-5]+'_sha256' if key.endswith('_file') else None
                    if digest_key is not None and digest_key in node:pending.append((source,value,node[digest_key]))
                    if isinstance(value,(dict,list)):todo.append(value)
    return dict(sorted(found.items()))


def timing_protocol():
    return dict(version="sircus-shared-parallel-lane-timing-v1",raw_lanes=list(RAW_METHODS),
        lane_deadline_s=30.,current="Own current-lane decision and request wall durations",
        revised_decision="max(current_decision_s,expanded_decision_s)+selection_s; composite diagnostic",
        revised_request="Actual paired start to selection finish (pair_wall_s)",
        paired_request_composite="max(current_request_s,expanded_request_s)+selection_s; separate diagnostic",
        resource_accounting="Two concurrent planning lanes; current lane shared by both methods; unequal CPU work",
        lane_request_sum="Sum of two lane request wall durations, not measured CPU execution time",
        excludes="Worker initialization, native drops, browser/HTTP and GPU queue wait")


def verify_timing(timing, current, expanded, checks):
    """Validate actual paired clocks separately from diagnostic latency composites."""
    fields=('selection_s','current_decision_s','expanded_decision_s','current_request_s',
            'expanded_request_s','revised_decision_s','revised_request_s','pair_wall_s',
            'pair_planning_wall_s','revised_composite_request_s','lane_request_sum_s',
            'selection_started_offset_s','selection_finished_offset_s')
    checks.equal(set(timing),set(fields)|{'lane_clock'},"Complete explicit two-producer timing schema")
    for key in fields:
        value=timing[key]
        checks.require(type(value) in (int,float) and math.isfinite(value) and value>=0,"Finite nonnegative time/"+key)
    checks.equal(set(timing['lane_clock']),set(RAW_METHODS),'Both raw lane clocks retained')
    for source,site in (('current',current),('expanded',expanded)):
        checks.equal(timing[source+'_decision_s'],site['decision_latency_s'],"Recorded producer decision/"+source)
        checks.equal(timing[source+'_request_s'],site['request_wall_s'],"Recorded producer request wall/"+source)
        lane=timing['lane_clock'][source]
        checks.equal(set(lane),{'started_offset_s','finished_offset_s','wall_s'},'Complete measured lane clock/'+source)
        for key,value in lane.items():
            checks.require(type(value) in (int,float) and math.isfinite(value) and value>=0,'Finite measured lane clock/'+source+'/'+key)
        checks.numeric(lane['wall_s'],lane['finished_offset_s']-lane['started_offset_s'],'Lane interval/'+source)
        checks.require(site['request_wall_s']<=lane['wall_s']+1e-6,'Raw request fits measured lane interval/'+source)
        checks.require(lane['finished_offset_s']<=timing['selection_started_offset_s']+1e-9,'Selection follows producer completion/'+source)
    checks.numeric(timing['selection_s'],timing['selection_finished_offset_s']-timing['selection_started_offset_s'],'Measured selection duration')
    checks.numeric(timing['pair_planning_wall_s'],timing['selection_started_offset_s'],'Pair planning stops when selection starts')
    checks.numeric(timing['pair_wall_s'],timing['selection_finished_offset_s'],'Actual paired wall includes selection exactly once')
    checks.numeric(timing['revised_request_s'],timing['pair_wall_s'],'Revised request uses actual paired finish')
    checks.numeric(timing['revised_decision_s'],max(timing['current_decision_s'],timing['expanded_decision_s'])+timing['selection_s'],'Composite decision diagnostic')
    checks.numeric(timing['revised_composite_request_s'],max(timing['current_request_s'],timing['expanded_request_s'])+timing['selection_s'],'Composite request diagnostic is separate')
    checks.numeric(timing['lane_request_sum_s'],timing['current_request_s']+timing['expanded_request_s'],'Sum of lane request walls is not measured CPU time')
    checks.require(timing['pair_planning_wall_s']+1e-6>=max(timing['current_request_s'],timing['expanded_request_s']),'Pair planning cannot finish before slowest producer')


def independent_timing_summary(selections):
    from statistics import mean
    keys=('selection_s','pair_wall_s','pair_planning_wall_s','revised_composite_request_s','lane_request_sum_s')
    if len(selections)!=50 or len({c['id'] for c in selections})!=50:raise ValueError('Fifty distinct timing receipts required')
    measurements={}
    for key in keys:
        values=[c['timing'][key] for c in selections]
        if any(type(v) not in (int,float) or not math.isfinite(v) or v<0 for v in values):raise ValueError('Finite timing measurements required')
        measurements[key]=dict(mean=mean(values),median=median(values),p90=sorted(values)[44])
    return dict(protocol=timing_protocol(),measurements=measurements)


def verify_available_selection(originals, selection, ranker, checks):
    """Recompute geometry-only predictions; independently check availability and truth table."""
    checks.equal(set(originals),set(RAW_METHODS),'Every source lane represented')
    available=[m for m in RAW_METHODS if originals[m] is not None]
    if len(available)==2:
        expected=copy.deepcopy(ranker.select(originals['current'],originals['expanded']))
        expected['availability_mode']='both_checked'
        checks.equal(selection,expected,'Frozen selector recomputed without native labels')
        verify_selection_rule(selection,originals,checks)
    else:
        source=available[0] if available else None
        mode='only_'+source+'_checked' if source is not None else 'neither_checked'
        expected=dict(version='sircus-checked-source-availability-v1',selected=source,
            request=copy.deepcopy(originals[source]) if source is not None else None,
            reason=mode,availability_mode=mode,predictions={},
            scope='Setup availability fallback; no replacement forecast comparison')
        checks.equal(selection,expected,'Availability-only fallback has no invented forecast')
    source=selection['selected']
    checks.equal(selection['request'],originals[source] if source else None,'Selected checked command unmodified')


def independent_slots(layouts,selections):
    cases={c['id']:c for c in selections}
    if len(cases)!=len(selections) or set(cases)!={l['id'] for l in layouts}:raise ValueError('Exactly one decision per layout required')
    result=[]
    for layout in layouts:
        case=cases[layout['id']]
        for method in METHODS:
            source=('current' if case['originals']['current'] is not None else None) if method=='current' else case['selection']['selected']
            command=case['originals'][source] if source is not None else None
            if method=='revised' and command!=case['selection']['request']:raise ValueError('Selected command differs from checked source')
            identity=layout['id']+'-'+method
            result.append(dict(id=identity,context_id=layout['id'],method=method,source_method=source,
                source_request_sha256=digest(command) if command is not None else None,
                request=dict(copy.deepcopy(command),id=identity,method=method) if command is not None else None))
    return result


def verify_decisions(study,layouts,raw_plans,contract,assets,checks):
    from .uncertain_flight_plan import UncertainFlightRanker
    ranker=UncertainFlightRanker(contract['scene'],read(study/'calibration.json')['score_config'],assets,contract['flight_ranking']['rule'])
    raw={(p['site']['layout']['id'],p['variant']):p['site'] for p in raw_plans}
    selections=read(study/'selection.json')
    checks.equal([c['id'] for c in selections],[l['id'] for l in layouts],'Complete ordered selection receipts')
    checks.equal(set(raw),{(l['id'],m) for l in layouts for m in RAW_METHODS},'Both raw producer choices per target')
    comparison=[]
    for layout,case in zip(layouts,selections,strict=True):
        identity=layout['id'];sites={m:raw[identity,m] for m in RAW_METHODS}
        checks.equal(set(case),{'id','bucket_xy_m','originals','selection','timing'},'Decision input schema has no native results/'+identity)
        checks.equal(case['bucket_xy_m'],layout['bucket_xy_m'],'Target coordinates/'+identity)
        originals={m:sites[m]['choice']['request'] for m in RAW_METHODS}
        checks.equal(case['originals'],originals,'Exact raw checked source commands/'+identity)
        checks.equal(read(study/'selection-receipts'/(identity+'.json')),case,'Per-target receipt retained/'+identity)
        verify_available_selection(originals,case['selection'],ranker,checks)
        verify_timing(case['timing'],sites['current'],sites['expanded'],checks)
        source=case['selection']['selected']
        revised=copy.deepcopy(sites[source if source else 'current'])
        revised.update(method='revised_rule',decision_latency_s=case['timing']['revised_decision_s'],
            request_wall_s=case['timing']['revised_request_s'],selection_source=source,
            selection_reason=case['selection']['reason'],timing_scope=timing_protocol())
        checks.equal(revised['choice']['request'],case['selection']['request'],'Comparison choice remains original checked request/'+identity)
        comparison.extend([dict(variant='current',site=copy.deepcopy(sites['current'])),dict(variant='revised',site=revised)])
    checks.equal(read(study/'comparison-plans.json'),comparison,'Exact source plans and honest timing presentation')
    return selections,comparison,independent_slots(layouts,selections)


def independent_summary(layouts, slots, rows, plans):
    """Keep setup declines and invalid physics in the fifty-position denominator."""
    positions={l['id'] for l in layouts}
    if len(layouts)!=50 or len(positions)!=50:raise ValueError('Exactly fifty distinct layouts required')
    indexed={(s['context_id'],s['method']):s for s in slots}
    if (len(indexed)!=100 or len(slots)!=100 or len({s['id'] for s in slots})!=100
            or set(indexed)!={(identity,method) for identity in positions for method in METHODS}):
        raise ValueError('Every method needs one unique slot per target')
    sites={(p['site']['layout']['id'],p['variant']):p['site'] for p in plans}
    if len(sites)!=len(plans) or set(sites)!=set(indexed):raise ValueError('Every comparison lane needs one planning receipt')
    observations=[r for r in rows if r['adapter_directory']!='native-controls']
    by_id={r['id']:r for r in observations}
    expected={s['id'] for s in slots if s['request'] is not None}
    if len(by_id)!=len(observations) or set(by_id)!=expected:raise ValueError('Exactly one observed release per admitted slot required')
    for row in observations:
        score=row['board_first_score']
        if (row.get('board_first_scalar_audit_passed') is not True
                or type(score.get('route_success')) is not bool or type(score.get('invalid_physics')) is not bool
                or score['route_success'] and score['invalid_physics']):
            raise ValueError('Valid independently scored outcome required')
    def stats(values):
        if any(type(v) not in (int,float) or not math.isfinite(v) or v<0 for v in values):raise ValueError('Finite nonnegative planning costs required')
        ordered=sorted(values)
        return sum(values)/len(values),median(values),max(values),ordered[math.ceil(.9*len(values))-1]
    methods={};captures={}
    for method in METHODS:
        selected=[indexed[l['id'],method] for l in layouts]
        native=[by_id[s['id']] for s in selected if s['request'] is not None]
        hits=sum(r['board_first_score']['route_success'] for r in native)
        invalid=sum(r['board_first_score']['invalid_physics'] for r in native)
        times=stats([sites[l['id'],method]['decision_latency_s'] for l in layouts])
        requests=stats([sites[l['id'],method]['request_wall_s'] for l in layouts])
        methods[method]=dict(positions=50,captures=hits,releases=len(native),setup_rejections=50-len(native),
            invalid_physics=invalid,flight_misses=len(native)-hits-invalid,capture_rate=hits/50,
            **dict(zip(('mean_planning_s','median_planning_s','max_planning_s','p90_planning_s'),times)),
            **dict(zip(('mean_request_s','median_request_s','max_request_s','p90_request_s'),requests)))
        for slot in selected:captures[slot['context_id'],method]=bool(slot['request'] is not None and by_id[slot['id']]['board_first_score']['route_success'])
    paired=dict(both=0,current_only=0,revised_only=0,neither=0);per_position=[]
    for layout in layouts:
        a,b=(captures[layout['id'],m] for m in METHODS)
        paired['both' if a and b else 'current_only' if a else 'revised_only' if b else 'neither']+=1
        per_position.append(dict(id=layout['id'],bucket_xy_m=layout['bucket_xy_m'],captures={m:captures[layout['id'],m] for m in METHODS}))
    return dict(methods=methods,paired=paired,positions=per_position)

def verify_preparation(a):
    from . import revised_rule_study as producer
    from .confirmed_seed_study import source_inputs, current_planner_binding, COPIED
    from .confirmed_seed_plan import description as menu_description
    from .uncertain_flight_plan import description as rule_description
    from .corrected_grid import source_manifest
    from .intergrid_proposer_plan import sample_splits
    from .intergrid_library_plan import libraries
    from .table_training_contract import _coordinates
    from .board_first_score import VERSION as score_version
    producer.cpu_only()
    checks,study=Checks(),a.output
    contract,report=read(study/'contract.json'),read(study/'report.json')
    checks.equal(contract.get('fingerprint'),digest({k:v for k,v in contract.items() if k!='fingerprint'}),'Exact frozen contract')
    checks.require(getattr(a,'original_source_root',None) is None,'No computational source override')
    actual_source=source_manifest(Path(__file__).resolve().parents[2])
    checks.equal(contract['source_sha256'],actual_source,'Frozen computational source unchanged')
    spec,parent,reference,neural_contract,neural_binding=source_inputs(a)
    checks.equal(contract['parent'],parent,'Matched native parent binding')
    checks.equal(contract['neural_parent'],neural_binding,'Unchanged source model audit')
    checks.equal((contract['scene'],contract['identity']),(spec['scene'],spec['identity']),'Matched scene and asset identity')
    checks.equal(contract['flight_ranking'],neural_contract['flight_ranking'],'Current native ranking configuration')
    checks.equal(contract['current_planner_binding'],current_planner_binding(a),'Exact current live planner inputs')
    checks.equal((contract['version'],contract['methods'],contract['raw_methods']),
        (STUDY_VERSION,list(METHODS),list(RAW_METHODS)),'Two compared methods and two raw candidate producers')
    checks.equal((contract['training_performed'],contract['live_default_changed'],contract['physics_substeps'],contract['scoring_version']),
        (False,False,64,score_version),'No training/promotion or scoring/substep change')
    checks.equal((contract['seed'],contract['processing_seed'],contract['test_positions'],contract['attempts_per_method_per_position'],
        contract['planning_budget_s'],contract['workers'],contract['max_native_releases'],contract['matched_controls'],
        contract['reference_path_s'],contract['early_score_m']),
        (2026120811,2026120812,50,1,30.,2,118,18,5.,.005),'Frozen experiment budgets and one-shot denominator')
    checks.equal(contract['revised_rule'],rule_description(),'Unchanged opt-in uncertainty rule')
    checks.equal(contract['timing_protocol'],timing_protocol(),'Actual elapsed time and unequal preparation work disclosed')
    checks.equal(contract['selection_protocol'],dict(version='sircus-revised-rule-fresh-selection-v1',
        paired_checked='Unchanged UncertainFlightRanker rule and frozen 5 mm thresholds',
        only_current_checked='Keep current unchanged',
        only_expanded_checked='Use expanded unchanged; setup availability fallback, not a forecast rule change',
        neither_checked='Setup decline, included in the 50-position denominator',
        preserves_current_command=True,native_probes_during_selection=False),'Frozen outcome-blind availability protocol')
    rule_root,rule_contract=verify_parent_binding(contract['rule_parent'],checks,'Audited frozen selection rule')
    checks.equal((rule_root,Path(contract['rule_parent']['audit'])),(a.rule_study.resolve(),a.rule_audit.resolve()),'Explicit rule parent paths')
    rule_receipt=read(a.rule_audit)
    checks.equal((rule_contract['version'],rule_receipt['version'],rule_receipt.get('stage')),
        ('sircus-uncertain-flight-study-v1','sircus-uncertain-flight-independent-audit-v1','audit'),'Completed independent rule audit')
    checks.equal(rule_contract['correction_rule'],rule_description(),'Rule definition unchanged from completed development test')
    verify_retained_source(rule_contract['source_sha256'],actual_source,checks)
    source,source_contract=verify_parent_binding(contract['source_comparison'],checks,'Original confirmed-seed comparison')
    checks.equal((source,Path(contract['source_comparison']['audit'])),(a.source_study.resolve(),a.source_audit.resolve()),'Explicit source comparison paths')
    checks.equal((source_contract['version'],read(a.source_audit)['version']),
        ('sircus-confirmed-seed-comparison-v1','sircus-confirmed-seed-independent-audit-v1'),'Original source comparison version')
    checks.equal(rule_contract['source_parent'],contract['source_comparison'],'Rule developed from the same source comparison')
    for key in ('scene','identity','parent','physics_substeps','scoring_version','flight_ranking'):
        checks.equal(contract[key],rule_contract[key],'Unchanged rule native configuration/'+key)
        checks.equal(contract[key],source_contract[key],'Unchanged original native configuration/'+key)
    checks.equal(contract['confirmed_planner'],menu_description(),'Same checked expanded candidate producer')
    seeds,binding=read(study/'confirmed-seeds.json'),read(study/'confirmed-source-binding.json')
    checks.equal(contract['confirmed_source_binding'],binding,'Confirmed-source authentication')
    checks.equal((contract['confirmed_sources_sha256'],contract['confirmed_settings_count']),(digest(seeds),22),'Same22 confirmed settings')
    seed_source=verify_seed_evidence(a.placement_study,a.placement_audit,seeds,binding,checks)
    checks.equal((seed_source['spec']['identity'],seed_source['spec']['scene']),(contract['identity'],contract['scene']),'Seeds and native test use same scene')
    for name in ('calibration.json','training-prior.json','setup-home.json'):
        checks.equal(sha(study/name),sha(a.placement_study/name),'Same confirmed-source calibration/setup/'+name)
    for name in COPIED:checks.equal(sha(study/name),sha(a.current_planner_study/name),'Exact current source input/'+name)
    verify_frozen_models(study,a.neural_study,checks)
    raw_library=read(study/'shot-library-rows.json');current_library=libraries(raw_library['original'],raw_library['additions'])
    checks.equal(set(current_library),{'original','expanded'},'Current library has no opt-in candidate-menu tags')
    archive=read(study/'layouts.json');layouts,provenance=archive['layouts'],archive['provenance']
    excluded=set(map(tuple,provenance['excluded_coordinates_m']))
    sampled=sample_splits(provenance['excluded_coordinates_m'],provenance['geometry'],read(a.parent_study/'grid.json'),seed=2026120811,include_train=False)['test']
    rebuilt=[dict(row,id=f'revised-rule-test-{i:02d}',context_id=f'revised-rule-test-{i:02d}',split='test') for i,row in enumerate(sampled)]
    checks.equal(layouts,rebuilt,'Fresh positions independently reconstructed without outcomes')
    checks.equal((len(layouts),provenance['layouts_sha256'],provenance['minimum_separation_m']),(50,digest(layouts),.005),'Fifty frozen disjoint layouts')
    checks.equal(provenance['confirmed_source_binding_sha256'],digest(binding),'Freshness includes confirmed-source coordinates')
    order=[l['id'] for l in layouts];rng=random.Random(2026120812);rng.shuffle(order)
    first=[RAW_METHODS[i%2] for i in range(50)];rng.shuffle(first)
    method_order={identity:[method,next(m for m in RAW_METHODS if m!=method)] for identity,method in zip(order,first,strict=True)}
    checks.equal((contract['processing_order'],contract['method_order']),(order,method_order),'Seeded target order and25first submissions per raw lane')
    explicit=set();_coordinates(seeds,explicit);_coordinates(raw_library,explicit)
    for role in read(a.neural_study/'layouts.json').values():_coordinates(role['layouts'],explicit)
    for filename in ('training-dataset.jsonl','validation-dataset.jsonl','collection-plans.json'):
        explicit.update(history_coordinates(a.neural_study/filename))
    explicit_files={}
    for parent_root in (a.source_study,a.rule_study):
        for name in ('layouts.json','choices.json','selection.json'):
            path=parent_root/name
            if path.is_file():
                explicit_files[str(path.resolve())]=sha(path);explicit.update(history_coordinates(path))
    checks.equal(provenance['explicit_source_files'],explicit_files,'All prior comparison/rule coordinate evidence bound')
    checks.require(explicit<=excluded,'All training,library,seed,source-test and rule-development targets excluded')
    checks.equal(set(provenance['history_files']),{str(Path(p).resolve()) for p in a.history_root},'Every declared historical archive inventoried')
    checks.require(bool(provenance['history_files']),'Nonempty historical coordinate inventory')
    for root,files in provenance['history_files'].items():
        for name,checksum in files.items():
            path=Path(__file__).resolve().parents[2]/name if name.startswith('baselines/') else Path(root)/name.removeprefix('output/')
            checks.equal(sha(path),checksum,'Historical coordinate source/'+name)
            checks.require(history_coordinates(path)<=excluded,'Every inventoried historical coordinate excluded/'+name)
    for i,layout in enumerate(layouts):
        checks.require(all(math.dist(layout['bucket_xy_m'],xy)>=.005 for xy in excluded),layout['id']+'/history-disjoint')
        checks.require(all(math.dist(layout['bucket_xy_m'],other['bucket_xy_m'])>=.005 for other in layouts[:i]),layout['id']+'/test-disjoint')
    for name,checksum in contract['frozen_inputs'].items():checks.equal(sha(contained(study,name)),checksum,'Frozen source input/'+name)
    started=read(study/'preparation-started.json')
    checks.equal((started['contract_sha256'],started['layouts_sha256'],started['frozen_inputs']),
        (sha(study/'contract.json'),sha(study/'layouts.json'),contract['frozen_inputs']),'CPU preparation starts after frozen targets/models')
    manifest=inventory(study)
    raw_spec=dict(contract,methods=list(RAW_METHODS))
    raw_plans=verify_plans(study,layouts,raw_spec,a.assets,read(study/'training-prior.json'),read(study/'setup-home.json'),manifest,checks,variants=RAW_METHODS)
    selections,plans,slots=verify_decisions(study,layouts,raw_plans,contract,a.assets,checks)
    choices=read(study/'choices.json')
    checks.equal(choices['slots'],slots,'One exact pre-native choice per method and position')
    proof_inventory=verify_transitive_proofs(study,selections,choices['bindings'],checks)
    checks.equal(read(study/'admission-proof-bindings.json'),proof_inventory,'All transitive raw-candidate proofs frozen')
    packets=expected_schedule(contract,slots)
    checks.equal(read(study/'native-schedule.json'),packets,'Outcome-blind complete source-lane release schedule')
    native=contract['native_execution']
    checks.equal((native['version'],native['batch_size'],native['method_order'],native['source_order'],native['adapter_order']),
        ('sircus-revised-rule-native-source-lanes-v1',32,list(METHODS),list(RAW_METHODS),['reference','direct_first']),'Frozen native batching and proof-source lanes')
    required=set(contract['frozen_inputs'])|{'contract.json','plans.json','comparison-plans.json','selection.json','preparation-started.json','admission-proof-bindings.json','native-schedule.json'}
    checks.require(required<=set(choices['bindings']),'Complete model,producer,selection and proof freeze')
    for name,checksum in choices['bindings'].items():checks.equal(sha(contained(study,name)),checksum,'Frozen preparation/'+name)
    checks.equal({name:value for name,value in manifest.items() if name in choices['bindings']},choices['bindings'],'Exact choice-bound preparation inventory')
    checks.equal((report['version'],report['training']['performed']),(STUDY_VERSION,False),'Correct comparison report without fitting')
    return checks,contract,report,manifest,layouts,raw_plans,selections,plans,choices


def preflight(a):
    checks,contract,report,manifest,layouts,raw,selections,plans,choices=verify_preparation(a)
    checks.equal((report['status'],report['phase']),('running','prepared'),'Complete preparation before native releases')
    for name in ('native-started.json','rows.jsonl','timing.jsonl','evidence-manifest.json'):
        checks.require(not(a.output/name).exists(),'No prior native evidence/'+name)
    checks.require(not list(a.output.rglob('*.npz')),'No hidden native preflight drops')
    checks.equal(set(manifest)-{'choices.json'},set(choices['bindings']),'Every pre-native artifact frozen')
    return dict(version=VERSION,study_version=STUDY_VERSION,stage='preflight',status='passed',checks_count=checks.count,
        frozen_before_test=True,contract_sha256=sha(a.output/'contract.json'),choices_sha256=sha(a.output/'choices.json'),
        selection_sha256=sha(a.output/'selection.json'),raw_plans_sha256=sha(a.output/'plans.json'),
        comparison_plans_sha256=sha(a.output/'comparison-plans.json'),preparation_manifest_sha256=digest(manifest),
        planned_releases=sum(s['request'] is not None for s in choices['slots']),
        checkpoint_sha256={m:sha(a.output/'current-checkpoint.json') for m in METHODS})


def require_preflight(a):
    path=a.preflight_output;study=a.output
    if path is None or not path.is_file() or path.resolve().is_relative_to(study.resolve()):
        raise ValueError('Separate independent preflight receipt required')
    receipt=read(path);choices=read(study/'choices.json')
    expected=dict(choices['bindings'],**{'choices.json':sha(study/'choices.json')})
    if (receipt.get('version')!=VERSION or receipt.get('stage')!='preflight' or receipt.get('status')!='passed'
            or receipt.get('frozen_before_test') is not True or receipt.get('checks_count',0)<=0
            or receipt.get('preparation_manifest_sha256')!=digest(expected)
            or receipt.get('checkpoint_sha256')!={m:sha(study/'current-checkpoint.json') for m in METHODS}):
        raise ValueError('Passed preflight must bind all frozen decisions and checkpoints')
    for key,name in (('contract_sha256','contract.json'),('choices_sha256','choices.json'),('selection_sha256','selection.json'),
                     ('raw_plans_sha256','plans.json'),('comparison_plans_sha256','comparison-plans.json')):
        if receipt.get(key)!=sha(study/name):raise ValueError('Preflight decision binding changed: '+name)
    for name,checksum in expected.items():
        if sha(contained(study,name))!=checksum:raise ValueError('Preflight input changed: '+name)
    return receipt


def audit(a):
    checks,contract,report,actual,layouts,raw,selections,plans,choices=verify_preparation(a)
    study=a.output
    checks.equal((report['status'],report['phase'],report.get('native_completed')),('completed','completed',True),'Completed native experiment')
    checks.equal(read(study/'evidence-manifest.json'),actual,'All final evidence bytes authenticated')
    checks.equal(report['evidence_manifest_sha256'],sha(study/'evidence-manifest.json'),'Report binds evidence inventory')
    require_preflight(a)
    rows=verify_native(a,checks,contract,report,choices)
    checks.equal(read(study/'native-started.json')['preflight_sha256'],sha(a.preflight_output),'Native release followed frozen independent preflight')
    comparison=independent_summary(layouts,choices['slots'],rows,plans)
    checks.equal(report['comparison'],comparison,'Independent complete comparison and timing accounting')
    checks.equal(report['timing_cost'],independent_timing_summary(selections),'Unequal two-producer cost disclosed')
    released=sum(s['request'] is not None for s in choices['slots'])
    checks.equal(report['progress'],dict(prepared=100,planned_releases=released,completed_releases=released),'One native release per admitted slot; controls separate')
    return dict(version=VERSION,study_version=STUDY_VERSION,stage='audit',status='passed',checks_count=checks.count,
        frozen_before_test=True,report_sha256=sha(study/'report.json'),evidence_manifest_sha256=sha(study/'evidence-manifest.json'),
        contract_sha256=sha(study/'contract.json'),choices_sha256=sha(study/'choices.json'),selection_sha256=sha(study/'selection.json'),
        raw_plans_sha256=sha(study/'plans.json'),comparison_plans_sha256=sha(study/'comparison-plans.json'),
        preflight_sha256=sha(a.preflight_output),native_started_sha256=sha(study/'native-started.json'),
        checkpoint_sha256={m:sha(study/'current-checkpoint.json') for m in METHODS},comparison=comparison,
        timing_cost=independent_timing_summary(selections),
        scope='Frozen rule and models, disjoint50-target test, exact checked sources and deadlines, all native64 traces independently rescored; unequal CPU preparation cost, not driven-arm/perception/hardware validation')
