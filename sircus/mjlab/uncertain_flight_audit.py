"""Read-only evidence audit for the matched uncertainty-rule correction.

Parent choices and proof bytes are authenticated, corrected choices recomputed
without flight outcomes, and new native traces independently rescored. No CUDA,
new native step, tuning or changes to original study evidence occur here.
"""
from __future__ import annotations
from collections import defaultdict
import copy
import math
from pathlib import Path
import numpy as np

from .benchmark_verify import Checks, contained, digest, read, sha
from .approach_comparison_audit import inventory, verify_initial_trace, verify_historical_observation
from .preserved_shot_audit import verify_parent_binding

VERSION="sircus-uncertain-flight-independent-audit-v1"
STUDY_VERSION="sircus-uncertain-flight-study-v1"
METHODS=("previous","expanded","revised")
RAW_METHODS=("current","expanded")


def physical_request(request):
    return {k:v for k,v in request.items() if k not in {"id","method"}}


def expected_schedule(contract,slots):
    from .stalled_reference_plan import request_mode
    if len(slots)!=72 or len({s["id"] for s in slots})!=72:
        raise ValueError("Exactly 72 distinct release slots required")
    lanes={(method,source,mode):[] for method in METHODS for source in RAW_METHODS for mode in ("reference","direct_first")}
    for s in slots:
        if s["method"] not in METHODS or s["source_method"] not in RAW_METHODS or s["request"]["id"]!=s["id"]:
            raise ValueError("Incorrect source/result lane or release identity")
        lanes[s["method"],s["source_method"],request_mode(s["request"])].append(s["id"])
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


def verify_selection_rule(selection, originals, checks):
    """Independent truth table; never assign an invented score to an unknown baseline."""
    predictions=selection["predictions"]
    scores={}
    for method in RAW_METHODS:
        row=predictions[method];value=row.get("score_m")
        scores[method]=(float(value) if row.get("supported") is True and type(value) in (float,int) and math.isfinite(value) else None)
    both=all(v is not None for v in scores.values())
    unknown_branch=scores["current"] is None and scores["expanded"] is not None
    improvement=scores["expanded"]-scores["current"] if both else None
    replace=(scores["expanded"]>0 and improvement>.005) if both else (unknown_branch and scores["expanded"]>.005)
    expected="expanded" if replace else "current"
    reason=("supported_challenger_margin_exceeds_threshold_with_unknown_baseline" if unknown_branch and replace
        else "positive_corrected_margin_exceeds_checked_baseline" if replace
        else "preserved_baseline_unknown_prediction" if not both
        else "preserved_baseline_nonpositive_challenger" if scores["expanded"]<=0
        else "preserved_baseline_tie_or_insufficient_improvement")
    checks.equal(selection["selected"],expected,"Independent unknown-baseline selection truth table")
    checks.equal(selection["reason"],reason,"Reason matches independent rule branch")
    checks.equal(selection["minimum_improvement_m"],.005,"Unchanged five-millimeter improvement margin")
    checks.equal(selection["unknown_baseline_minimum_margin_m"],.005,"Absolute supported-challenger margin")
    checks.equal(selection["decision_branch"],"unknown_baseline_supported_challenger" if unknown_branch else "unchanged_previous_rule","Only one rule branch changed")
    checks.equal(selection["baseline_forecast_supported"],scores["current"] is not None,"Baseline forecast support disclosed")
    checks.equal(selection["challenger_forecast_supported"],scores["expanded"] is not None,"Challenger forecast support disclosed")
    checks.numeric(selection["improvement_m"],improvement,"No synthetic numeric score for unknown forecast")
    checks.equal(selection["baseline_preserved"],True,"Checked baseline command remains retained")
    checks.equal(selection["request"],originals[expected],"Chosen source command remains exact")


def verify_proof_closure(parent,study,selections,checks):
    """Independently traverse and verify every nested dependency before release."""
    manifest=read(parent/"evidence-manifest.json")
    queue=[]
    for case in selections:
        for method,request in case["originals"].items():
            checks.require(method in RAW_METHODS,"Known transitive proof namespace")
            for stem in ("context_resolution","prepared_connection"):
                queue.append(("native-"+method,request[stem+"_file"],request[stem+"_sha256"]))
    inventory={}
    while queue:
        namespace,name,checksum=queue.pop(0)
        checks.require(isinstance(name,str) and name.endswith(".json"),"Contained proof JSON reference")
        original=contained(parent/namespace,name);copied=contained(study/namespace,name)
        full=namespace+"/"+name
        if full in inventory:
            checks.equal(inventory[full],checksum,"Consistent duplicate proof dependency/"+full)
            continue
        checks.equal(manifest.get(full),checksum,"Dependency bound by original audit/"+full)
        checks.equal(sha(original),checksum,"Original dependency bytes/"+full)
        checks.require(copied.is_file(),"Copied nested proof exists before native execution/"+full)
        checks.equal(sha(copied),checksum,"Copied nested proof bytes/"+full)
        inventory[full]=checksum
        # Traverse arbitrary depth; recognize both object {file,sha256} and
        # sibling <role>_file/<role>_sha256 references without following labels.
        nodes=[read(original)]
        while nodes:
            node=nodes.pop()
            if isinstance(node,list):nodes.extend(node)
            elif isinstance(node,dict):
                for key,value in node.items():
                    digest_key=("sha256" if key=="file" else key[:-5]+"_sha256" if key.endswith("_file") else None)
                    if digest_key is not None and digest_key in node:queue.append((namespace,value,node[digest_key]))
                    if isinstance(value,(dict,list)):nodes.append(value)
    return dict(sorted(inventory.items()))


def verify_preparation(a):
    from .corrected_grid import source_manifest
    from .clearance_expansion_study import native_inputs
    from .board_recontact_plan import BoardRecontactRanker, description as previous_description
    from .uncertain_flight_plan import UncertainFlightRanker, description
    from .board_recontact_audit import verify_selection_rule as verify_previous_rule
    from .confirmed_seed_study import cpu_only
    cpu_only()
    checks,study=Checks(),a.output
    contract,report=read(study/"contract.json"),read(study/"report.json")
    checks.equal(contract.get("fingerprint"),digest({k:v for k,v in contract.items() if k!="fingerprint"}),"Contract fingerprint")
    checks.equal(contract["source_sha256"],source_manifest(Path(__file__).resolve().parents[2]),"Frozen computational source")
    parent,original=verify_parent_binding(contract["source_parent"],checks,"Authenticated confirmed-setting comparison")
    checks.equal((parent,Path(contract["source_parent"]["audit"])),(a.source_study.resolve(),a.source_audit.resolve()),"Explicit source paths")
    checks.equal(original["version"],"sircus-confirmed-seed-comparison-v1","Expected source comparison version")
    checks.equal(read(a.source_audit)["version"],"sircus-confirmed-seed-independent-audit-v1","Expected independent source audit")
    checks.equal((contract["version"],contract["cohort"],contract["methods"],contract["raw_methods"]),
        (STUDY_VERSION,"development",list(METHODS),list(RAW_METHODS)),"Known-position paired correction, not fresh evaluation")
    checks.equal((contract["training_performed"],contract["live_default_changed"],contract["physics_substeps"],contract["scoring_version"]),
        (False,False,64,"sircus-board-first-native-capture-v4"),"Unchanged native64 board-first scoring")
    checks.equal((contract["test_positions"],contract["attempts_per_method_per_position"],contract["max_native_releases"],contract["matched_controls"]),
        (8,3,90,18),"Complete eight-position three-lane three-repeat study plus controls")
    checks.equal(contract["proof_closure_version"],"sircus-transitive-checked-proof-closure-v1","Complete transitive dependency contract")
    checks.equal(contract["correction_rule"],description(),"Explicit frozen prediction and incumbent-preservation rule")
    checks.equal(contract["previous_correction_rule"],previous_description(),"Frozen previous rule")
    preceding,preceding_contract=verify_parent_binding(contract["preceding_parent"],checks,"Authenticated preceding correction")
    checks.equal((preceding,Path(contract["preceding_parent"]["audit"])),(a.preceding_study.resolve(),a.preceding_audit.resolve()),"Explicit preceding paths")
    checks.equal(preceding_contract["version"],"sircus-board-recontact-study-v1","Expected preceding study")
    preceding_receipt=read(a.preceding_audit)
    checks.equal((preceding_receipt["version"],preceding_receipt["stage"]),("sircus-board-recontact-independent-audit-v1","audit"),"Expected final preceding audit")
    checks.equal(preceding_contract["source_parent"],contract["source_parent"],"Preceding uses identical original commands")
    checks.equal(preceding_contract["correction_rule"],previous_description(),"Preceding frozen correction rule")
    checks.equal(contract["native_execution"],dict(version="sircus-uncertain-flight-native-v1",batch_size=32,adapter_order=["reference","direct_first"]),"Frozen batching protocol")
    for key in ("scene","identity","parent","scoring_version","physics_substeps","flight_ranking"):
        checks.equal(contract[key],original[key],"Original native configuration retained/"+key)
        checks.equal(contract[key],preceding_contract[key],"Preceding native configuration retained/"+key)
    spec,parent_binding,_,reference=native_inputs(a)
    checks.equal((spec["scene"],spec["identity"],parent_binding),(contract["scene"],contract["identity"],contract["parent"]),"Matched control scene, assets, versions and parent")
    checks.equal(reference["scene"],contract["scene"],"Runtime scene")
    outcomes=read(parent/"report.json")["comparison"]["positions"]
    losses={r["id"] for r in outcomes if r["captures"]=={"current":True,"expanded":False}}
    gains={r["id"] for r in outcomes if r["captures"]=={"current":False,"expanded":True}}
    checks.equal(losses,{"confirmed-seed-test-"+i for i in ("03","25","27","28","38")},"All five source losses")
    checks.equal(gains,{"confirmed-seed-test-"+i for i in ("32","34","43")},"All three source gains as successful controls")
    layouts=[dict(copy.deepcopy(l),diagnostic_role="loss" if l["id"] in losses else "gained_control")
             for l in read(parent/"layouts.json")["layouts"] if l["id"] in losses|gains]
    checks.equal(read(study/"layouts.json"),dict(layouts=layouts,cohort="development",historical_test_scores_unchanged=True),"Exact original coordinates and separated historical score")
    checks.equal(contract["processing_order"],[l["id"] for l in layouts],"Frozen target order")
    old_slots=read(parent/"choices.json")["slots"]
    old={(s["context_id"],s["method"]):s for s in old_slots}
    checks.equal(len(old),len(old_slots),"Unique authenticated parent choices")
    preceding_cases=read(preceding/"selection.json")
    preceding_by_id={case["id"]:case for case in preceding_cases}
    checks.equal(len(preceding_by_id),len(preceding_cases),"Unique preceding cases")
    checks.equal(set(preceding_by_id),{l["id"] for l in layouts},"Exactly eight preceding cases")
    ranker=UncertainFlightRanker(reference["scene"],read(study/"calibration.json")["score_config"],a.assets,contract["flight_ranking"]["rule"])
    previous_ranker=BoardRecontactRanker(reference["scene"],read(study/"calibration.json")["score_config"],a.assets,contract["flight_ranking"]["rule"])
    expected_selections=[];proofs={}
    for layout in layouts:
        choices={m:copy.deepcopy(old[layout["id"],m]["request"]) for m in RAW_METHODS}
        for method,request in choices.items():
            checks.require(request is not None and request.get("native_prepared") is True,"Checked source admission retained")
            checks.equal(request["bucket_xy_m"],layout["bucket_xy_m"],"Same original target")
            for prefix in ("context_resolution","prepared_connection"):
                name="native-"+method+"/"+request[prefix+"_file"]
                checks.equal(sha(contained(study,name)),request[prefix+"_sha256"],"Exact copied proof/"+name)
                checks.equal(sha(contained(parent,name)),sha(contained(study,name)),"Proof matches parent/"+name)
                proofs[name]=request[prefix+"_sha256"]
        # Only the two preserved request objects enter the selector. Source
        # outcomes identify the development cohort but never rank its choices.
        previous=previous_ranker.select(choices["current"],choices["expanded"])
        verify_previous_rule(previous,choices,checks)
        historical=preceding_by_id[layout["id"]]
        checks.equal((historical["bucket_xy_m"],historical["role"]),(layout["bucket_xy_m"],layout["diagnostic_role"]),"Preceding target unchanged")
        checks.equal(historical["originals"],choices,"Preceding exact original source commands")
        checks.equal(historical["selection"],previous,"Preceding selector and forecast independently reproduced")
        selected=ranker.select(choices["current"],choices["expanded"])
        checks.equal(selected["predictions"],previous["predictions"],"Identical forecasts; only selection rule changes")
        verify_selection_rule(selected,choices,checks)
        checks.require(selected["selected"] in RAW_METHODS,"Selection chooses preserved source")
        checks.equal(selected["request"],choices[selected["selected"]],"No source-command mutation by correction")
        expected_selections.append(dict(id=layout["id"],bucket_xy_m=layout["bucket_xy_m"],role=layout["diagnostic_role"],originals=choices,previous_selection=previous,selection=selected))
    selections=read(study/"selection.json")
    checks.equal(selections,expected_selections,"Outcome-blind deterministic prediction/selection reproduction")
    proofs=verify_proof_closure(parent,study,selections,checks)
    checks.equal(read(study/"admission-proof-bindings.json"),proofs,"Complete copied proof inventory")
    copied=("training-prior.json","calibration.json","setup-home.json","verification.json")
    for name in copied:checks.equal(sha(study/name),sha(parent/name),"Original native input/"+name)
    frozen=dict(proofs,**{name:sha(study/name) for name in (*copied,"layouts.json","selection.json","admission-proof-bindings.json")})
    checks.equal(contract["frozen_inputs"],frozen,"Exact complete frozen input set")
    choices=read(study/"choices.json")
    slots=[]
    for case in selections:
        for method in METHODS:
            source=(case["previous_selection"]["selected"] if method=="previous"
                    else case["selection"]["selected"] if method=="revised" else "expanded")
            request=case["originals"][source]
            for repeat in range(3):
                name=f"uncertain-flight-{case['id']}-{method}-r{repeat:02d}"
                slots.append(dict(id=name,context_id=case["id"],method=method,source_method=source,
                    repeat_index=repeat,role=case["role"],source_request_sha256=digest(request),
                    request=dict(copy.deepcopy(request),id=name,method=method)))
    checks.equal(choices["slots"],slots,"Every exact command/proof copied; only administrative id/method changed")
    checks.equal(read(study/"native-schedule.json"),expected_schedule(contract,slots),"Complete homogeneous native packet sequence")
    bindings=dict(frozen,**{name:sha(study/name) for name in ("contract.json","native-schedule.json")})
    checks.equal(choices["bindings"],bindings,"Complete pre-native evidence binding")
    for name,checksum in bindings.items():checks.equal(sha(contained(study,name)),checksum,"Frozen bytes/"+name)
    checks.equal((report["version"],report["training"]["performed"],report["live_default_changed"],report["physics_substeps"]),
        (STUDY_VERSION,False,False,64),"Report experiment limits")
    return checks,contract,report,inventory(study),layouts,selections,choices


def preflight(a):
    checks,contract,report,manifest,layouts,selections,choices=verify_preparation(a)
    checks.equal((report["status"],report["phase"]),("running","prepared"),"Complete preparation before release")
    for name in ("native-started.json","rows.jsonl","timing.jsonl","evidence-manifest.json"):
        checks.require(not(a.output/name).exists(),"No prior native output/"+name)
    checks.require(not any(a.output.rglob("*.npz")),"No prior native traces")
    bindings=dict(choices["bindings"],**{"choices.json":sha(a.output/"choices.json")})
    return dict(version=VERSION,study_version=STUDY_VERSION,cohort="development",stage="preflight",status="passed",
        checks_count=checks.count,frozen_before_test=True,contract_sha256=sha(a.output/"contract.json"),
        choices_sha256=sha(a.output/"choices.json"),selection_sha256=sha(a.output/"selection.json"),
        preparation_manifest_sha256=digest(bindings),positions=8,native_releases=90)


def require_preflight(a):
    path=a.preflight_output
    if path is None or not path.is_file() or path.resolve().is_relative_to(a.output.resolve()):
        raise ValueError("Separate preflight receipt outside immutable evidence required")
    receipt,choices=read(path),read(a.output/"choices.json")
    bindings=dict(choices["bindings"],**{"choices.json":sha(a.output/"choices.json")})
    if (receipt.get("version")!=VERSION or receipt.get("stage")!="preflight" or receipt.get("status")!="passed"
        or receipt.get("frozen_before_test") is not True or receipt.get("checks_count",0)<=0
        or receipt.get("contract_sha256")!=sha(a.output/"contract.json")
        or receipt.get("choices_sha256")!=sha(a.output/"choices.json")
        or receipt.get("selection_sha256")!=sha(a.output/"selection.json")
        or receipt.get("preparation_manifest_sha256")!=digest(bindings)):
        raise ValueError("Preflight does not bind frozen correction choices")
    for name,checksum in bindings.items():
        if sha(contained(a.output,name))!=checksum:raise ValueError("Changed preflight input: "+name)
    return receipt


def independent_summary(layouts,slots,rows):
    native=[r for r in rows if r["adapter_directory"]!="native-controls"]
    observed={r["id"]:r for r in native}
    if len(observed)!=len(native) or set(observed)!={s["id"] for s in slots}:raise ValueError("Complete distinct native repeats required")
    positions=[]
    for layout in layouts:
        by_method={}
        for method in METHODS:
            own=sorted((s for s in slots if (s["context_id"],s["method"])==(layout["id"],method)),key=lambda s:s["repeat_index"])
            if len(own)!=3 or [s["repeat_index"] for s in own]!=[0,1,2]:raise ValueError("Every lane needs all three repeats")
            scores=[observed[s["id"]]["board_first_score"] for s in own]
            for result in scores:
                if type(result["route_success"]) is not bool or type(result["invalid_physics"]) is not bool or (result["route_success"] and result["invalid_physics"]):
                    raise ValueError("Valid capture flags required")
            count=sum(s["route_success"] for s in scores)
            by_method[method]=dict(repeats=3,captures=count,confirmed=count==3,invalid_physics=sum(s["invalid_physics"] for s in scores),
                outcomes=[s["route_success"] for s in scores],routes=[s["route_class"] for s in scores],release_ids=[s["id"] for s in own])
        positions.append(dict(id=layout["id"],bucket_xy_m=layout["bucket_xy_m"],role=layout["diagnostic_role"],methods=by_method))
    totals={}
    for method in METHODS:
        found=[p["methods"][method] for p in positions]
        captured=sum(s["captures"] for s in found);invalid=sum(s["invalid_physics"] for s in found)
        totals[method]=dict(positions=8,releases=24,captures=captured,confirmed_positions=sum(s["confirmed"] for s in found),
            invalid_physics=invalid,flight_misses=24-captured-invalid,capture_rate=captured/24)
    return dict(methods=totals,positions=positions)


def audit(a):
    checks,contract,report,actual,layouts,selections,choices=verify_preparation(a)
    study=a.output
    checks.equal((report["status"],report["phase"],report.get("native_completed")),("completed","completed",True),"Completed native correction experiment")
    checks.equal(read(study/"evidence-manifest.json"),actual,"Every saved evidence byte authenticated")
    checks.equal(report["evidence_manifest_sha256"],sha(study/"evidence-manifest.json"),"Report binds final inventory")
    require_preflight(a)
    rows=verify_native(a,checks,contract,report,choices)
    checks.equal(read(study/"native-started.json")["preflight_sha256"],sha(a.preflight_output),"Release followed independent preflight")
    comparison=independent_summary(layouts,choices["slots"],rows)
    checks.equal(report["comparison"],comparison,"Independent complete repeat accounting")
    checks.equal(report["progress"],dict(prepared=8,planned_releases=72,completed_releases=72),"Progress excludes eighteen separate controls")
    return dict(version=VERSION,study_version=STUDY_VERSION,cohort="development",stage="audit",status="passed",
        checks_count=checks.count,frozen_before_test=True,report_sha256=sha(study/"report.json"),
        evidence_manifest_sha256=sha(study/"evidence-manifest.json"),contract_sha256=sha(study/"contract.json"),
        choices_sha256=sha(study/"choices.json"),selection_sha256=sha(study/"selection.json"),
        preflight_sha256=sha(a.preflight_output),native_started_sha256=sha(study/"native-started.json"),comparison=comparison,
        scope="All preserved commands and proofs retained. Every native64 trace independently rescored. Known-position correction, not fresh generalization, driven-arm motion or hardware validation.")
