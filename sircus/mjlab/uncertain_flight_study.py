"""Matched native64 retest of one uncertainty-selection rule change.

The eight known changed positions are development data. Every command is a
previously checked current/expanded choice. Only ranking changes; no IK, search,
training, fresh-position inference benchmark or live promotion occurs here.
"""
from __future__ import annotations
import argparse
import copy
import json
from pathlib import Path
import shutil
import time

from . import confirmed_seed_study as shared
from .benchmark_verify import contained, digest, read, sha
from .clearance_expansion_study import native_inputs
from .sweep_worker import atomic

VERSION = "sircus-uncertain-flight-study-v1"
METHODS = ("previous", "expanded", "revised")
RAW_METHODS = ("current", "expanded")
NATIVE_ADAPTERS = ("reference", "direct_first")
NATIVE_BATCH_SIZE = 32
REPEATS = 3
GPU_CAP_S = 3600
LOSSES = ("03", "25", "27", "28", "38")
GAINS = ("32", "34", "43")
COPIED = ("training-prior.json", "calibration.json", "setup-home.json", "verification.json")
lines, publish, cpu_only = shared.lines, shared.publish, shared.cpu_only


def changed_layouts(source):
    report = read(source/"report.json")
    rows = report["comparison"]["positions"]
    lost = {r["id"] for r in rows if r["captures"] == {"current":True,"expanded":False}}
    gained = {r["id"] for r in rows if r["captures"] == {"current":False,"expanded":True}}
    if lost != {"confirmed-seed-test-"+i for i in LOSSES} or gained != {"confirmed-seed-test-"+i for i in GAINS}:
        raise ValueError("Expected all five losses and three gains from the authenticated parent")
    return [dict(copy.deepcopy(l), diagnostic_role="loss" if l["id"] in lost else "gained_control")
            for l in read(source/"layouts.json")["layouts"] if l["id"] in lost|gained]


def physical_request(request):
    return {k:v for k,v in request.items() if k not in {"id","method"}}


def slots_for_selections(layouts, selections):
    by_id = {s["id"]:s for s in selections}
    slots=[]
    for layout in layouts:
        case=by_id[layout["id"]]
        selected=case["selection"]["selected"]
        previous=case["previous_selection"]
        if previous["selected"] not in RAW_METHODS or previous["request"] != case["originals"][previous["selected"]]:
            raise ValueError("Previous selector must preserve its authenticated source command")
        if selected not in RAW_METHODS:
            raise ValueError("Correction must choose an unchanged checked source")
        if case["selection"]["request"] != case["originals"][selected]:
            raise ValueError("Selection altered the preserved source command")
        for method in METHODS:
            source=(case["previous_selection"]["selected"] if method=="previous"
                    else selected if method=="revised" else "expanded")
            request=case["originals"][source]
            for repeat in range(REPEATS):
                identity=f"uncertain-flight-{layout['id']}-{method}-r{repeat:02d}"
                slots.append(dict(id=identity,context_id=layout["id"],method=method,
                    source_method=source,repeat_index=repeat,role=layout["diagnostic_role"],
                    source_request_sha256=digest(request),
                    request=dict(copy.deepcopy(request),id=identity,method=method)))
    return slots


def native_schedule(contract, slots):
    from .stalled_reference_plan import request_mode
    if len(slots)!=72 or len({s["id"] for s in slots})!=72:
        raise ValueError("Exactly 72 distinct matched repeat slots required")
    lanes={(m,s,a):[] for m in METHODS for s in RAW_METHODS for a in NATIVE_ADAPTERS}
    for slot in slots:
        req=slot["request"]
        if slot["method"] not in METHODS or slot["source_method"] not in RAW_METHODS or req["id"]!=slot["id"]:
            raise ValueError("Invalid method/source/release identity")
        lanes[slot["method"],slot["source_method"],request_mode(req)].append(slot["id"])
    packets=[]
    for offset in range(0,max(map(len,lanes.values())),NATIVE_BATCH_SIZE):
        for (method,source,adapter),ids in lanes.items():
            if ids[offset:offset+NATIVE_BATCH_SIZE]:
                packets.append(dict(method=method,source_method=source,adapter=adapter,
                    request_ids=ids[offset:offset+NATIVE_BATCH_SIZE]))
    return packets


def planned_requests(contract, slots):
    by_id={s["id"]:s["request"] for s in slots}
    packets=native_schedule(contract,slots)
    return {m:[by_id[i] for p in packets if p["method"]==m for i in p["request_ids"]] for m in METHODS}


def proof_references(value):
    """Find hash-bound file references inside nested context/connection records."""
    if isinstance(value,dict):
        for key,item in value.items():
            checksum_key="sha256" if key=="file" else key[:-5]+"_sha256" if key.endswith("_file") else None
            if checksum_key is not None and checksum_key in value:
                yield item,value[checksum_key]
            yield from proof_references(item)
    elif isinstance(value,list):
        for item in value:yield from proof_references(item)


def source_proof_closure(source,selections):
    """Authenticate all transitively referenced proof JSON, including fallbacks.

    Direct contexts can use a connection whose fallback_resolution points back
    to a legacy resolution file. Copying only the two request-level files is
    insufficient even when their hashes and embedded records are valid.
    """
    source=Path(source);manifest=read(source/"evidence-manifest.json")
    pending=[]
    for case in selections:
        for method,request in case["originals"].items():
            if method not in RAW_METHODS:raise ValueError("Unknown proof source namespace")
            for prefix in ("context_resolution","prepared_connection"):
                pending.append(("native-"+method,request[prefix+"_file"],request[prefix+"_sha256"]))
    found={}
    while pending:
        namespace,relative,checksum=pending.pop()
        if not isinstance(relative,str) or not relative.endswith(".json"):
            raise ValueError("A proof dependency must name a contained JSON file")
        path=contained(source/namespace,relative)
        name=namespace+"/"+relative
        if name in found:
            if found[name]!=checksum:raise ValueError("Conflicting proof dependency checksum")
            continue
        if manifest.get(name)!=checksum or sha(path)!=checksum:
            raise ValueError("Unbound or changed transitive proof dependency: "+name)
        found[name]=checksum
        pending.extend((namespace,child,expected) for child,expected in proof_references(read(path)))
    return dict(sorted(found.items()))


def preceding_selections(a, source_binding, layouts):
    """Authenticate the completed predecessor without importing its outcomes into selection."""
    from .preserved_shot_study import audited_binding
    from .board_recontact_plan import description
    binding=audited_binding(a.preceding_study,a.preceding_audit)
    contract=read(a.preceding_study/"contract.json")
    receipt=read(a.preceding_audit)
    if (contract["version"]!="sircus-board-recontact-study-v1"
            or receipt["version"]!="sircus-board-recontact-independent-audit-v1"
            or receipt.get("stage")!="audit"
            or contract["source_parent"]!=source_binding
            or contract["correction_rule"]!=description()):
        raise ValueError("Expected audited finite-board predecessor with the same original source")
    cases=read(a.preceding_study/"selection.json")
    by_id={c["id"]:c for c in cases}
    if len(by_id)!=len(cases) or set(by_id)!={l["id"] for l in layouts}:
        raise ValueError("Preceding study must cover exactly the eight frozen positions")
    for layout in layouts:
        case=by_id[layout["id"]]
        if case["bucket_xy_m"]!=layout["bucket_xy_m"] or case["role"]!=layout["diagnostic_role"]:
            raise ValueError("Preceding target coordinates or roles changed")
    original_contract=read(a.source_study/"contract.json")
    for key in ("scene","identity","parent","physics_substeps","scoring_version","flight_ranking"):
        if contract[key]!=original_contract[key]:raise ValueError("Preceding native configuration changed: "+key)
    return binding,by_id


def freeze(a):
    from .preserved_shot_study import audited_binding
    from .corrected_grid import source_manifest
    from .board_recontact_plan import BoardRecontactRanker, description as previous_description
    from .uncertain_flight_plan import UncertainFlightRanker, description
    cpu_only()
    if a.output.exists():
        raise ValueError("Preserve existing evidence; use a fresh output")
    source_binding=audited_binding(a.source_study,a.source_audit)
    source_contract=read(a.source_study/"contract.json")
    if source_contract["version"]!="sircus-confirmed-seed-comparison-v1":
        raise ValueError("Expected confirmed-seed comparison source")
    spec,parent,_,reference=native_inputs(a)
    if any(source_contract[k]!=spec[k] for k in ("scene","identity")):
        raise ValueError("Source and controls use different native scenes")
    if source_contract["parent"]!=parent:
        raise ValueError("Control-parent binding differs from original comparison")
    layouts=changed_layouts(a.source_study)
    preceding_binding,preceding_cases=preceding_selections(a,source_binding,layouts)
    source_slots=read(a.source_study/"choices.json")["slots"]
    original={(s["context_id"],s["method"]):s for s in source_slots}
    if len(original)!=len(source_slots):raise ValueError("Duplicate parent choice")
    ranker=UncertainFlightRanker(reference["scene"],read(a.source_study/"calibration.json")["score_config"],a.assets,source_contract["flight_ranking"]["rule"])
    previous_ranker=BoardRecontactRanker(reference["scene"],read(a.source_study/"calibration.json")["score_config"],a.assets,source_contract["flight_ranking"]["rule"])
    selections=[]
    for layout in layouts:
        choices={m:copy.deepcopy(original[layout["id"],m]["request"]) for m in RAW_METHODS}
        if any(r is None or r.get("native_prepared") is not True for r in choices.values()):
            raise ValueError("Every diagnostic source must retain a checked released request")
        previous=previous_ranker.select(choices["current"],choices["expanded"])
        historical=preceding_cases[layout["id"]]
        if historical["originals"]!=choices or historical["selection"]!=previous:
            raise ValueError("Preceding checked choice or frozen forecast changed")
        selection=ranker.select(choices["current"],choices["expanded"])
        if selection["predictions"]!=previous["predictions"]:
            raise ValueError("Only uncertainty selection may change; forecasts must remain identical")
        selections.append(dict(id=layout["id"],bucket_xy_m=layout["bucket_xy_m"],role=layout["diagnostic_role"],
            originals=choices,previous_selection=previous,selection=selection))
    slots=slots_for_selections(layouts,selections)
    a.output.mkdir(parents=True,exist_ok=False)
    for name in COPIED:shutil.copyfile(a.source_study/name,a.output/name)
    atomic(a.output/"layouts.json",dict(layouts=layouts,cohort="development",historical_test_scores_unchanged=True))
    atomic(a.output/"selection.json",selections)
    proofs=source_proof_closure(a.source_study,selections)
    for name,checksum in proofs.items():
        src=contained(a.source_study,name);dst=contained(a.output,name)
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(src,dst)
        if sha(dst)!=checksum:raise ValueError("Copied transitive proof differs from source")
    atomic(a.output/"admission-proof-bindings.json",proofs)
    contract=dict(version=VERSION,cohort="development",methods=list(METHODS),raw_methods=list(RAW_METHODS),
        source_parent=source_binding,preceding_parent=preceding_binding,parent=parent,scene=spec["scene"],identity=spec["identity"],
        proof_closure_version="sircus-transitive-checked-proof-closure-v1",
        flight_ranking=copy.deepcopy(source_contract["flight_ranking"]),correction_rule=description(),
        previous_correction_rule=previous_description(),
        training_performed=False,live_default_changed=False,physics_substeps=64,
        scoring_version="sircus-board-first-native-capture-v4",test_positions=8,
        attempts_per_method_per_position=REPEATS,matched_controls=18,max_native_releases=90,
        processing_order=[l["id"] for l in layouts],gpu_cap_s=GPU_CAP_S,
        native_execution=dict(version="sircus-uncertain-flight-native-v1",batch_size=32,adapter_order=list(NATIVE_ADAPTERS)),
        source_sha256=source_manifest(Path(__file__).resolve().parents[2]),
        scope="Unchanged forecasts; one uncertainty-selection rule change compared with the previous selector and original expanded choice at eight known positions; matched endpoint-held native64 repeats, not replanning latency or fresh generalization.")
    contract["frozen_inputs"]={p.relative_to(a.output).as_posix():sha(p) for p in a.output.rglob("*") if p.is_file()}
    contract["fingerprint"]=digest(contract)
    atomic(a.output/"contract.json",contract)
    atomic(a.output/"native-schedule.json",native_schedule(contract,slots))
    bindings={p.relative_to(a.output).as_posix():sha(p) for p in a.output.rglob("*") if p.is_file()}
    atomic(a.output/"choices.json",dict(slots=slots,bindings=bindings))
    publish(a,dict(version=VERSION,status="running",phase="prepared",audit_status="pending",physics_substeps=64,
        controls={},training=dict(performed=False),live_default_changed=False,
        progress=dict(prepared=8,planned_releases=72,completed_releases=0),gpu_lease_s=0.,gpu_wait_s=0.))


def frozen(a):
    from .preserved_shot_study import audited_binding
    from .corrected_grid import source_manifest
    contract=read(a.output/"contract.json")
    if contract.get("version")!=VERSION or contract.get("fingerprint")!=digest({k:v for k,v in contract.items() if k!="fingerprint"}):
        raise ValueError("Invalid or changed correction contract")
    if contract["source_parent"]!=audited_binding(a.source_study,a.source_audit):
        raise ValueError("Authenticated source parent changed")
    if contract["preceding_parent"]!=audited_binding(a.preceding_study,a.preceding_audit):
        raise ValueError("Authenticated preceding correction study changed")
    if contract["source_sha256"]!=source_manifest(Path(__file__).resolve().parents[2]):
        raise ValueError("Frozen computational source changed")
    for name,checksum in contract["frozen_inputs"].items():
        if sha(contained(a.output,name))!=checksum:raise ValueError("Frozen input changed: "+name)
    return contract


def require_preflight(a):
    from .uncertain_flight_audit import require_preflight as verify
    return verify(a)


def summarize(layouts, slots, rows):
    observations=[r for r in rows if r["adapter_directory"]!="native-controls"]
    by_id={r["id"]:r for r in observations}
    if len(by_id)!=len(observations) or set(by_id)!={s["id"] for s in slots}:
        raise ValueError("Exactly one recorded outcome for every scheduled repeat required")
    positions=[]
    for layout in layouts:
        methods={}
        for method in METHODS:
            own=sorted([s for s in slots if s["context_id"]==layout["id"] and s["method"]==method],key=lambda s:s["repeat_index"])
            if len(own)!=3 or [s["repeat_index"] for s in own]!=[0,1,2]:raise ValueError("Three matched repeats required")
            scores=[by_id[s["id"]]["board_first_score"] for s in own]
            if any(type(r["route_success"]) is not bool or type(r["invalid_physics"]) is not bool or (r["route_success"] and r["invalid_physics"]) for r in scores):
                raise ValueError("Invalid native capture flags")
            captures=sum(r["route_success"] for r in scores)
            methods[method]=dict(repeats=3,captures=captures,confirmed=captures==3,
                invalid_physics=sum(r["invalid_physics"] for r in scores),outcomes=[r["route_success"] for r in scores],
                routes=[r["route_class"] for r in scores],release_ids=[s["id"] for s in own])
        positions.append(dict(id=layout["id"],bucket_xy_m=layout["bucket_xy_m"],role=layout["diagnostic_role"],methods=methods))
    methods={}
    for method in METHODS:
        own=[p["methods"][method] for p in positions]
        captures=sum(r["captures"] for r in own);invalid=sum(r["invalid_physics"] for r in own)
        methods[method]=dict(positions=8,releases=24,captures=captures,confirmed_positions=sum(r["confirmed"] for r in own),
            invalid_physics=invalid,flight_misses=24-captures-invalid,capture_rate=captures/24)
    return dict(methods=methods,positions=positions)


def finalize(a):
    frozen(a)
    report=read(a.output/"report.json")
    if report.get("native_completed") is not True:raise ValueError("Complete native drops and controls first")
    report["comparison"]=summarize(read(a.output/"layouts.json")["layouts"],read(a.output/"choices.json")["slots"],lines(a.output/"rows.jsonl"))
    atomic(a.output/"evidence-manifest.json",{p.relative_to(a.output).as_posix():sha(p) for p in sorted(a.output.rglob("*"))
        if p.is_file() and p.name not in {"report.json","evidence-manifest.json"}})
    report.update(status="completed",phase="completed",audit_status="pending",evidence_manifest_sha256=sha(a.output/"evidence-manifest.json"))
    publish(a,report)

def run_native(a):
    from .cell1050_heading_native import HeadingEngine
    from .direct_path_first import DirectPathEngine,hydrate_direct_resolution
    from .cell1050_rebound_study import control_requests,annotate
    from .intergrid_route_labels import annotate_routes
    from .coverage_training_study import append
    from .gpu_slot import gpu_slot,foreign_processes
    from .intergrid_system_study import gpu_deadline,require_storage
    from .parallel_capture_grid_study import control_mirror,NATIVE_BATCH
    from .parallel_capture_grid_workers import load_resolution
    from .table_correction_native import MatchedEngine
    contract=frozen(a)
    require_preflight(a)
    _,_,_,reference=native_inputs(a)
    report=read(a.output/"report.json")
    if report["phase"] not in {"prepared","waiting_for_4090"}:
        raise ValueError("Native starts only after complete frozen preparation")
    choices=read(a.output/"choices.json")
    bindings=dict(choices["bindings"],**{"choices.json":sha(a.output/"choices.json")})
    packets=native_schedule(contract,choices["slots"])
    if NATIVE_BATCH != NATIVE_BATCH_SIZE or packets!=read(a.output/"native-schedule.json"):
        raise ValueError("Frozen native batching changed")
    planned=planned_requests(contract,choices["slots"])
    started=dict(bindings=bindings,requests_sha256=digest(planned),native_schedule_sha256=sha(a.output/"native-schedule.json"),
                 preflight_sha256=sha(a.preflight_output))
    if (a.output/"native-started.json").exists():
        raise ValueError("No implicit retry of partial native execution")
    kwargs=dict(prior=read(a.output/"training-prior.json"),calibration=read(a.output/"calibration.json"),home=read(a.output/"setup-home.json"))
    options=read(a.parent_study/"native-yaw/effective-options.json")
    geometry=read(a.parent_study/"native-yaw/native-compiled-geometry.json")
    packet_number=0

    def execute(engine,batch,phase,directory,control=False,packet=None):
        nonlocal packet_number
        if foreign_processes():raise RuntimeError("Foreign workload appeared on leased4090")
        require_storage(a.output)
        if any(sha(a.output/name)!=value for name,value in bindings.items()):
            raise ValueError("Frozen evidence changed during native execution")
        if not control:
            for xy in {tuple(row["bucket_xy_m"]) for row in batch}:
                anchor=hydrate_direct_resolution(engine,list(xy)) if isinstance(engine,DirectPathEngine) else load_resolution(engine,list(xy))
                if anchor is None or {r["context_resolution_sha256"] for r in batch if tuple(r["bucket_xy_m"])==xy}!={anchor["sha256"]}:
                    raise ValueError("Exact selected-source resolution unavailable; replanning forbidden")
        name=f"requests/batch-{packet_number:05d}.json"
        packet_number+=1
        payload=dict(rows=batch,phase=phase,control=control,adapter_directory=directory,
            native_adapter_mode="matched_control" if control else packet["adapter"])
        if packet is not None:payload.update(method=packet["method"],source_method=packet["source_method"])
        atomic(a.output/name,payload)
        measured,timing=engine.evaluate(batch,phase)
        if [r["id"] for r in measured]!=[r["id"] for r in batch] or any(r["native_release"] is not True for r in measured):
            raise ValueError("Frozen admitted command did not release exactly once")
        adapter=engine.engine.adapter if control else engine.adapter
        if adapter.env.effective_options!=options or adapter.env.compiled_geometry!=geometry:
            raise ValueError("Native physics differs from matched controls")
        if not control:
            annotate(measured,a.output/directory)
            annotate_routes(measured,a.output/directory)
        shared.attach_native_scores(reference["scene"],kwargs["calibration"]["score_config"],measured,adapter.env.last_arrays)
        for row in measured:
            row.update(request_packet=name,request_packet_sha256=sha(a.output/name),adapter_directory=directory)
            if packet is not None:row.update(result_method=packet["method"],source_method=packet["source_method"])
        append(a.output/"rows.jsonl",measured)
        append(a.output/"timing.jsonl",[dict(packet=name,phase=phase,timing=timing)])
        return measured

    prior_wait=float(report.get("gpu_wait_s",0.))
    def waiting(value):
        report.pop("queue_expired",None);report.pop("error",None)
        report.update(phase="waiting_for_4090",gpu_wait=dict(status=value["status"],wait_s=value["wait_s"]),gpu_wait_s=prior_wait+value["wait_s"])
        publish(a,report)
    wait_start=time.monotonic()
    with gpu_slot(a.gpu_lock,timeout_s=a.gpu_wait_s,poll_s=30,notify=waiting):
        report["gpu_wait_s"]=prior_wait+time.monotonic()-wait_start
        if foreign_processes():raise RuntimeError("4090 has foreign work despite lease")
        frozen(a)
        if any(sha(a.output/name)!=value for name,value in bindings.items()):raise ValueError("Frozen inputs changed while queued")
        with (a.output/"native-started.json").open("x") as stream:json.dump(started,stream)
        begin=time.monotonic()
        with gpu_deadline(GPU_CAP_S):
            engines={source:dict(reference=HeadingEngine(reference,a.assets,a.output/("native-"+source),**kwargs),
                direct_first=DirectPathEngine(reference,a.assets,a.output/("native-"+source),**kwargs)) for source in RAW_METHODS}
            sources=read(a.parent_study/"control-replays.json")
            mirror=control_mirror(a.parent_study,a.output,sources,False)
            controls=MatchedEngine(reference,a.assets,a.output/"native-controls",parent=mirror,sources=sources,
                prior=read(a.parent_study/"old-prior.json"),calibration=kwargs["calibration"],home=kwargs["home"])
            adapters=[e.adapter for pair in engines.values() for e in pair.values()]+[controls.engine.adapter]
            factory,allocated=adapters[0].environment_factory,[]
            def shared_environment():
                if not allocated:allocated.append(factory())
                return allocated[0]
            for adapter in adapters:adapter.environment_factory=shared_environment
            lookup={r["id"]:r for group in planned.values() for r in group}
            for phase in ("controls_pre","test","controls_post"):
                if phase!="test":
                    gate=shared.board_first_controls(execute(controls,control_requests(sources,phase),phase,"native-controls",True))
                    report["controls"][phase]=gate
                    if gate["status"]!="passed":raise RuntimeError("Matched controls failed: "+phase)
                else:
                    for packet in packets:
                        engine=shared.native_engine(engines[packet["source_method"]],packet["adapter"])
                        batch=[lookup[i] for i in packet["request_ids"]]
                        execute(engine,batch,"test_"+packet["method"],"native-"+packet["source_method"],packet=packet)
                        report["progress"]["completed_releases"]+=len(batch)
                        report.update(phase="test_"+packet["method"],gpu_lease_s=time.monotonic()-begin)
                        publish(a,report)
                report["phase"]=phase;publish(a,report)
        report["gpu_lease_s"]=time.monotonic()-begin
    report.update(native_completed=True,phase="native_completed")
    report.pop("gpu_wait",None)
    publish(a,report)



def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("source-study","source-audit","preceding-study","preceding-audit","parent-study","parent-audit","reference","assets","output","gpu-lock"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--stage",choices=("freeze","preflight","run","finalize","audit"),required=True)
    parser.add_argument("--gpu-wait-s",type=int,default=3600)
    parser.add_argument("--preflight-output",type=Path)
    parser.add_argument("--audit-output",type=Path)
    a=parser.parse_args()
    if a.gpu_wait_s <= 0:
        parser.error("Positive GPU wait limit required")
    if a.stage != "run":
        cpu_only()
    if a.stage in {"run","audit"} and (a.preflight_output is None or not a.preflight_output.is_file()
            or a.preflight_output.resolve().is_relative_to(a.output.resolve())):
        parser.error("Existing separate preflight receipt required")
    if a.stage in {"preflight","audit"}:
        from .uncertain_flight_audit import preflight,audit
        target=a.preflight_output if a.stage=="preflight" else a.audit_output
        if target is None or target.exists() or target.resolve().is_relative_to(a.output.resolve()):
            parser.error("Fresh audit receipt outside study required")
        result=(preflight if a.stage=="preflight" else audit)(a)
        atomic(target,result)
        print(json.dumps({k:v for k,v in result.items() if k!="comparison"}),flush=True)
        return
    existed=a.output.exists()
    try:dict(freeze=freeze,run=run_native,finalize=finalize)[a.stage](a)
    except Exception as exc:
        path=a.output/"report.json"
        if path.exists() and not(a.stage=="freeze" and existed):
            report=read(path)
            if report.get("version") != VERSION or report.get("status") in {"completed","failed"}:
                raise
            report.update(status="failed",phase=a.stage+"_failed",error=type(exc).__name__+": "+str(exc))
            if a.stage=="run" and isinstance(exc,TimeoutError) and not(a.output/"native-started.json").exists():
                report.update(status="running",phase="waiting_for_4090",queue_expired=True)
            publish(a,report)
        raise


if __name__=="__main__":main()
