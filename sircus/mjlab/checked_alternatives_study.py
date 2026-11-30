"""Replay every saved checked shot at six shared misses, three times each.

No new candidate generation, IK, model fitting or live planner changes.
Known failed test positions become development data for this diagnosis.
"""
from __future__ import annotations
import argparse
import copy
import json
from pathlib import Path
import shutil
import time

from . import approach_comparison_study as shared
from .benchmark_verify import contained, digest, read, sha
from .sweep_worker import atomic
from .postik_ranker_plan import checked_candidates, physical_request
from .postik_ranker_study import source_inputs

VERSION = "sircus-checked-alternatives-study-v1"
METHODS = ("checked",)
RAW_METHODS = ("current",)
NATIVE_ADAPTERS = ("reference", "direct_first")
NATIVE_BATCH_SIZE = 32
REPEATS = 3
GPU_CAP_S = 3600
lines, publish, cpu_only = shared.lines, shared.publish, shared.cpu_only


def failed_layouts(report, layouts):
    """Only authenticated shared misses; no coordinates are invented."""
    ids = {row["id"] for row in report["comparison"]["positions"]
           if row["captures"] == {"current": False, "postik": False}}
    result = [copy.deepcopy(l) for l in layouts if l["id"] in ids]
    if len(result) != 6 or len(ids) != 6:
        raise ValueError("Expected exactly six shared misses")
    return result


def slots_for_pools(layouts, pools):
    slots=[]
    for layout in layouts:
        identity=layout["id"]
        for index,request in enumerate(pools[identity]["candidates"]):
            for repeat in range(REPEATS):
                name=f"{identity}-candidate-{index:02d}-r{repeat}"
                command=dict(copy.deepcopy(request),id=name,method="checked",stratum=layout["stratum"])
                slots.append(dict(id=name,context_id=identity,candidate_id=request["id"],
                    candidate_index=index,method="checked",source_method="current",repeat_index=repeat,
                    request=command))
    return slots


def native_schedule(contract,slots):
    from .stalled_reference_plan import request_mode
    if len({s["id"] for s in slots}) != len(slots):
        raise ValueError("Duplicate release identity")
    lanes={mode:[] for mode in NATIVE_ADAPTERS}
    for slot in slots:
        request=slot["request"]
        if (slot["method"],slot["source_method"],request["id"],request["method"]) != ("checked","current",slot["id"],"checked"):
            raise ValueError("Frozen result/source identity mismatch")
        lanes[request_mode(request)].append(slot["id"])
    packets=[]
    for offset in range(0,max(map(len,lanes.values()),default=0),NATIVE_BATCH_SIZE):
        for mode,ids in lanes.items():
            subset=ids[offset:offset+NATIVE_BATCH_SIZE]
            if subset:packets.append(dict(method="checked",source_method="current",adapter=mode,request_ids=subset))
    return packets


def planned_requests(contract,slots):
    lookup={s["id"]:s["request"] for s in slots}
    return {"checked":[lookup[i] for packet in native_schedule(contract,slots) for i in packet["request_ids"]]}


def freeze(a):
    from .preserved_shot_study import audited_binding
    from .corrected_grid import source_manifest
    cpu_only()
    parent=audited_binding(a.source_study,a.source_audit)
    spec,_,reference,original,_=source_inputs(a)
    source_report=read(a.source_study/"report.json")
    if source_report.get("version") != "sircus-postik-capture-ranker-study-v1":
        raise ValueError("Expected completed post-IK comparison")
    layouts=failed_layouts(source_report,read(a.source_study/"layouts.json")["layouts"])
    plans={row["site"]["layout"]["id"]:row["site"] for row in read(a.source_study/"plans.json")}
    selections={row["context_id"]:row for row in read(a.source_study/"selection.json")}
    pools={}
    for layout in layouts:
        identity=layout["id"]
        pool=checked_candidates(plans[identity],proof_root=a.source_study/"native-current")
        recorded=selections[identity]["candidates"]
        if [digest(physical_request(r)) for r in pool] != [r["physical_request_sha256"] for r in recorded]:
            raise ValueError("Saved admitted pool differs from audited comparison")
        pools[identity]=dict(source_plan_sha256=digest(plans[identity]),candidates=pool,
            historical_choices={m:digest(physical_request(selections[identity]["choices"][m]["request"])) for m in ("current","postik")})
    count=sum(len(p["candidates"]) for p in pools.values())
    if count != 39:raise ValueError("Expected unchanged 39-candidate source pool")
    a.output.mkdir(parents=True,exist_ok=False)
    for name in ("training-prior.json","calibration.json","setup-home.json","verification.json"):
        shutil.copyfile(a.source_study/name,a.output/name)
    atomic(a.output/"layouts.json",dict(layouts=layouts,cohort="development",historical_test_scores_unchanged=True))
    atomic(a.output/"candidate-pools.json",pools)
    proofs={}
    for pool in pools.values():
        for request in pool["candidates"]:
            for prefix in ("context_resolution","prepared_connection"):
                name="native-current/"+request[prefix+"_file"]
                source=contained(a.source_study,name)
                if sha(source)!=request[prefix+"_sha256"]:raise ValueError("Source proof mismatch")
                destination=a.output/name
                destination.parent.mkdir(parents=True,exist_ok=True)
                if destination.exists() and sha(destination)!=sha(source):raise ValueError("Conflicting proof bytes")
                shutil.copyfile(source,destination)
                proofs[name]=sha(destination)
    atomic(a.output/"admission-proof-bindings.json",proofs)
    contract=copy.deepcopy(original)
    contract.pop("fingerprint",None)
    contract.update(version=VERSION,cohort="development",methods=list(METHODS),raw_methods=list(RAW_METHODS),
        source_parent=parent,training_performed=False,live_default_changed=False,
        source_sha256=source_manifest(Path(__file__).resolve().parents[2]),
        processing_order=[l["id"] for l in layouts],test_positions=6,candidate_count=count,
        attempts_per_candidate=REPEATS,max_native_releases=count*REPEATS+18,gpu_cap_s=GPU_CAP_S,
        native_execution=dict(version="sircus-checked-alternatives-native-v1",batch_size=32,adapter_order=list(NATIVE_ADAPTERS)),
        scope="Complete saved-pool diagnostic at known failed positions; no new configurations or learning. Held arm endpoints at native64; no live promotion.")
    for key in ("training_directory","data_directory","training_manifest_sha256","attempts_per_method_per_position","timing_scope","method_order"):
        contract.pop(key,None)
    contract["frozen_inputs"]={p.relative_to(a.output).as_posix():sha(p) for p in a.output.rglob("*") if p.is_file()}
    contract["fingerprint"]=digest(contract)
    atomic(a.output/"contract.json",contract)
    slots=slots_for_pools(layouts,pools)
    atomic(a.output/"native-schedule.json",native_schedule(contract,slots))
    bindings={p.relative_to(a.output).as_posix():sha(p) for p in a.output.rglob("*") if p.is_file()}
    atomic(a.output/"choices.json",dict(slots=slots,bindings=bindings))
    publish(a,dict(version=VERSION,status="running",phase="prepared",audit_status="pending",physics_substeps=64,
        controls={},training=dict(performed=False),live_default_changed=False,
        progress=dict(prepared=6,planned_releases=len(slots),completed_releases=0),gpu_lease_s=0.,gpu_wait_s=0.))


def frozen(a):
    from .preserved_shot_study import audited_binding
    contract=shared.frozen(a)
    if contract.get("version")!=VERSION or contract["source_parent"]!=audited_binding(a.source_study,a.source_audit):
        raise ValueError("Wrong or changed parent study")
    return contract


def require_preflight(a):
    from .checked_alternatives_audit import require_preflight as verify
    return verify(a)


def summarize(layouts,pools,slots,rows):
    observed={r["id"]:r for r in rows}
    if len(observed)!=len(rows):raise ValueError("Duplicate native observations")
    results=[]
    for layout in layouts:
        identity=layout["id"]
        candidates=[]
        for index,request in enumerate(pools[identity]["candidates"]):
            own=[s for s in slots if s["context_id"]==identity and s["candidate_index"]==index]
            if len(own)!=REPEATS or {s["repeat_index"] for s in own}!=set(range(REPEATS)):
                raise ValueError("Missing or duplicated candidate repeats")
            measured=[observed[s["id"]] for s in sorted(own,key=lambda x:x["repeat_index"])]
            scores=[r["board_first_score"] for r in measured]
            physical=digest(physical_request(request))
            selected=[m for m,hash_ in pools[identity]["historical_choices"].items() if hash_==physical]
            candidates.append(dict(candidate_id=request["id"],candidate_index=index,physical_request_sha256=physical,
                repeats=REPEATS,captures=sum(s["route_success"] for s in scores),
                invalid_physics=sum(s["invalid_physics"] for s in scores),selected_by=selected,
                outcomes=[s["route_success"] for s in scores]))
        capturing=sum(c["captures"]>0 for c in candidates)
        unselected=sum(c["captures"]>0 and not c["selected_by"] for c in candidates)
        diagnosis="selection_opportunity" if unselected else "repeatability_issue" if capturing else "new_configurations_needed"
        results.append(dict(id=identity,bucket_xy_m=layout["bucket_xy_m"],candidate_count=len(candidates),
            capturing_settings=capturing,confirmed_settings=sum(c["captures"]==REPEATS for c in candidates),
            releases=sum(c["repeats"] for c in candidates),captures=sum(c["captures"] for c in candidates),
            invalid_physics=sum(c["invalid_physics"] for c in candidates),diagnosis=diagnosis,candidates=candidates))
    totals={k:sum(r[k] for r in results) for k in ("capturing_settings","confirmed_settings","releases","captures","invalid_physics")}
    totals.update(positions=len(results),candidates=sum(r["candidate_count"] for r in results),
        positions_with_capture=sum(r["capturing_settings"]>0 for r in results),
        positions_with_confirmed_capture=sum(r["confirmed_settings"]>0 for r in results))
    return dict(positions=results,totals=totals)


def finalize(a):
    frozen(a)
    report=read(a.output/"report.json")
    if report.get("native_completed") is not True:raise ValueError("Complete native drops and controls first")
    report["comparison"]=summarize(read(a.output/"layouts.json")["layouts"],read(a.output/"candidate-pools.json"),
        read(a.output/"choices.json")["slots"],lines(a.output/"rows.jsonl"))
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
    _,_,reference,_,_=source_inputs(a)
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
    for name in ("source-study","source-audit","parent-study","parent-audit","reference","assets","output","gpu-lock"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--stage",choices=("freeze","preflight","run","finalize","audit"),required=True)
    parser.add_argument("--gpu-wait-s",type=int,default=3600)
    parser.add_argument("--preflight-output",type=Path)
    parser.add_argument("--audit-output",type=Path)
    a=parser.parse_args()
    if a.stage in {"preflight","audit"}:
        from .checked_alternatives_audit import preflight,audit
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
            report=read(path);report.update(status="failed",phase=a.stage+"_failed",error=type(exc).__name__+": "+str(exc))
            if a.stage=="run" and isinstance(exc,TimeoutError) and not(a.output/"native-started.json").exists():
                report.update(status="running",phase="waiting_for_4090",queue_expired=True)
            publish(a,report)
        raise


if __name__=="__main__":main()
