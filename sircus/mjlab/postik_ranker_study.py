"""Train a checked-pose capture ranker and compare one drop on 50 new targets.

The current planner prepares one immutable pool. The learned variant only
reranks that pool; shared CPU preparation is reported, never called two
independent timing measurements. Native execution retains source proof paths.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import random
import shutil
import time

from . import approach_comparison_study as shared
from .benchmark_verify import contained, digest, read, sha
from .sweep_worker import atomic

VERSION = "sircus-postik-capture-ranker-study-v1"
SEED = 2026112819
PROCESSING_SEED = 2026112820
METHODS = ("current", "postik")
RAW_METHODS = ("current",)
PLANNING_S = 30.
NATIVE_BATCH_SIZE = 32
NATIVE_ADAPTERS = ("reference", "direct_first")
NATIVE_SCHEDULE_VERSION = "sircus-postik-same-pool-native-v1"
GPU_CAP_S = 3600
lines, publish, cpu_only = shared.lines, shared.publish, shared.cpu_only


def source_inputs(a):
    from .clearance_expansion_study import native_inputs
    spec, parent, _, reference = native_inputs(a)
    original = read(a.source_study / "contract.json")
    if spec["scene"] != original["scene"] or spec["identity"] != original["identity"]:
        raise ValueError("Same verified scene and native controls required")
    return spec, parent, reference, original, None


def fit(a):
    from .postik_ranker_model import fit as train
    from .postik_ranker_data import verify_dataset
    from .corrected_grid import source_manifest
    cpu_only()
    verified = verify_dataset(a.data)
    if a.fit_directory.exists():
        raise ValueError("Use a fresh model output; previous fit remains immutable")
    a.fit_directory.mkdir(parents=True, exist_ok=False)
    train_rows = lines(a.data / "train.jsonl")
    validation = lines(a.data / "val.jsonl")
    result = train(train_rows, validation)
    atomic(a.fit_directory / "checkpoint.json", result["checkpoint"])
    atomic(a.fit_directory / "fit.json", result)
    source = source_manifest(Path(__file__).resolve().parents[2])
    binding = dict(version=VERSION, dataset=str(a.data.resolve()), dataset_verification=verified,
        dataset_files={p.name:sha(p) for p in a.data.iterdir() if p.is_file()},
        source_sha256=source, checkpoint_sha256=sha(a.fit_directory/"checkpoint.json"),
        fit_sha256=sha(a.fit_directory/"fit.json"), training_positions_disjoint_from_validation=True)
    atomic(a.fit_directory / "training-manifest.json", binding)
    print(json.dumps(dict(status="trained", checkpoint_sha256=binding["checkpoint_sha256"],
        training_rows=len(train_rows), validation_rows=len(validation))), flush=True)


def verify_fit(a):
    from .corrected_grid import source_manifest
    manifest = read(a.fit_directory/"training-manifest.json")
    if manifest["version"] != VERSION or manifest["dataset"] != str(a.data.resolve()):
        raise ValueError("Training bundle belongs to a different contract")
    for name, checksum in manifest["dataset_files"].items():
        if sha(contained(a.data,name)) != checksum:
            raise ValueError("Training data changed: " + name)
    for name,key in (("checkpoint.json","checkpoint_sha256"),("fit.json","fit_sha256")):
        if sha(a.fit_directory/name) != manifest[key]:
            raise ValueError("Trained checkpoint changed")
    if manifest["source_sha256"] != source_manifest(Path(__file__).resolve().parents[2]):
        raise ValueError("Computational source changed after fitting")
    return manifest


def fresh_layouts(a, reference):
    from .intergrid_proposer_plan import make_splits, sample_splits
    grid = read(a.parent_study/"grid.json")
    previous = read(a.source_study/"layouts.json")["layouts"]
    exclusions, inventory, geometry = set(), {}, None
    for root in a.history_root:
        _, provenance = make_splits(root,grid,scene=reference["scene"],assets=a.assets,
            previous_layouts=previous,seed=SEED,include_train=False)
        exclusions.update(map(tuple,provenance["excluded_coordinates_m"]))
        inventory[str(root.resolve())] = provenance["historical_files_sha256"]
        if geometry is not None and geometry != provenance["geometry"]:
            raise ValueError("History roots disagree on placement geometry")
        geometry = provenance["geometry"]
    if geometry is None:
        raise ValueError("Historical roots are required")
    exclusions.update(tuple(xy) for xy in read(a.library/"all-positions.json"))
    for role in ("train","val"):
        exclusions.update(tuple(r["request"]["bucket_xy_m"]) for r in lines(a.data/(role+".jsonl")))
    exclusions.update(tuple(l["bucket_xy_m"]) for l in previous)
    sampled = sample_splits(sorted(exclusions),geometry,grid,seed=SEED,include_train=False)["test"]
    layouts = [dict(row,id=f"postik-test-{i:02d}",context_id=f"postik-test-{i:02d}",split="test")
        for i,row in enumerate(sampled)]
    if len(layouts) != 50:
        raise ValueError("Exactly 50 fresh target positions required")
    return dict(layouts=layouts,provenance=dict(kind="fresh_disjoint_positions",seed=SEED,
        excluded_coordinates_m=sorted(exclusions),geometry=geometry,history_files=inventory,
        previous_layouts_sha256=sha(a.source_study/"layouts.json"),minimum_separation_m=.005,
        layouts_sha256=digest(layouts)))


def freeze(a):
    from .preserved_shot_study import audited_binding
    from .corrected_grid import source_manifest
    cpu_only()
    training = verify_fit(a)
    source = audited_binding(a.source_study,a.source_audit)
    _,_,reference,original,_ = source_inputs(a)
    if a.output.exists():
        raise ValueError("Fresh study output required")
    archive = fresh_layouts(a,reference)
    a.output.mkdir(parents=True,exist_ok=False)
    for name,checksum in original["frozen_inputs"].items():
        if name == "layouts.json":continue
        if sha(a.source_study/name) != checksum:
            raise ValueError("Audited parent input changed")
        shutil.copyfile(a.source_study/name,a.output/name)
    shutil.copyfile(a.fit_directory/"checkpoint.json",a.output/"postik-checkpoint.json")
    shutil.copyfile(a.fit_directory/"fit.json",a.output/"postik-fit.json")
    atomic(a.output/"postik-training-manifest.json",training)
    atomic(a.output/"layouts.json",archive)
    order = [row["id"] for row in archive["layouts"]]
    random.Random(PROCESSING_SEED).shuffle(order)
    contract = copy.deepcopy(original)
    contract.pop("fingerprint",None)
    contract.update(version=VERSION,cohort="fresh",methods=list(METHODS),raw_methods=list(RAW_METHODS),
        source_parent=source,training_performed=True,training_directory=str(a.fit_directory.resolve()),
        data_directory=str(a.data.resolve()),training_manifest_sha256=sha(a.fit_directory/"training-manifest.json"),
        source_sha256=source_manifest(Path(__file__).resolve().parents[2]),
        seed=SEED,processing_seed=PROCESSING_SEED,processing_order=order,
        method_order={identity:["current"] for identity in order},workers=1,
        test_positions=50,attempts_per_method_per_position=1,max_native_releases=118,gpu_cap_s=GPU_CAP_S,
        native_execution=dict(version=NATIVE_SCHEDULE_VERSION,batch_size=32,method_order=list(METHODS),
            source_order=list(RAW_METHODS),adapter_order=list(NATIVE_ADAPTERS)),
        timing_scope="One shared current preparation; postik adds measured rerank overhead. Not independent timing runs.",
        frozen_inputs={p.name:sha(p) for p in a.output.iterdir() if p.is_file()},
        scope="Frozen supervised post-IK capture ranking of the same current checked pool; native64 held endpoints, no live promotion")
    contract["fingerprint"] = digest(contract)
    atomic(a.output/"contract.json",contract)
    publish(a,dict(version=VERSION,status="running",phase="models_frozen",audit_status="pending",
        controls={},progress=dict(prepared=0,completed_releases=0,planned_releases=None),
        gpu_lease_s=0.,gpu_wait_s=0.,training=dict(performed=True,
            dataset=read(a.data/"summary.json"),validation=read(a.fit_directory/"fit.json")["validation"],
            checkpoint_sha256=sha(a.output/"postik-checkpoint.json")),live_default_changed=False))


def frozen(a):
    contract = shared.frozen(a)
    if contract["version"] != VERSION or contract["methods"] != list(METHODS):
        raise ValueError("Wrong frozen post-IK study")
    verify_fit(a)
    return contract


def prepare(a):
    from .stalled_reference_plan import StalledReferencePlanner
    from .intergrid_library_plan import libraries
    from .intergrid_flight_ranker import FlightRanker
    from .postik_ranker_plan import rerank_current, slots_for_selection
    cpu_only()
    contract = frozen(a)
    _,_,reference,_,_ = source_inputs(a)
    shared.start_preparation(a.output,contract)
    raw = read(a.output/"shot-library-rows.json")
    lib = libraries(raw["original"],raw["additions"])
    models,history = (read(a.output/name) for name in ("route-models.json","route-history.json"))
    kwargs = dict(prior=read(a.output/"training-prior.json"),calibration=read(a.output/"calibration.json"),
        home=read(a.output/"setup-home.json"))
    config = dict(scene=reference["scene"],calibration=kwargs["calibration"]["score_config"],assets=str(a.assets),rule=contract["flight_ranking"]["rule"])
    ranker = FlightRanker(reference["scene"],config["calibration"],a.assets,config["rule"])
    checkpoint = read(a.output/"postik-checkpoint.json")
    layouts = read(a.output/"layouts.json")["layouts"]
    by_id = {l["id"]:l for l in layouts}
    results,selections = {},{}
    report = read(a.output/"report.json")
    with StalledReferencePlanner("warm_early",lib,models,history,config,read(a.output/"current-checkpoint.json"),
            reference=reference,assets=a.assets,directory=a.output/"native-current",engine_kwargs=kwargs,budget_s=PLANNING_S) as planner:
        for identity in contract["processing_order"]:
            site = planner.plan(by_id[identity])
            if site["status"] not in {"completed","deadline"}:
                raise RuntimeError("Current planner worker failed")
            result = rerank_current(site,checkpoint,ranker,proof_root=a.output/"native-current")
            results[identity],selections[identity] = site,result
            atomic(a.output/"preparation/current"/(identity+".json"),site)
            atomic(a.output/"selection"/(identity+".json"),result)
            report["progress"]["prepared"] = len(results)
            report["phase"] = "preparing"
            publish(a,report)
    plans = [dict(variant="current",site=results[l["id"]]) for l in layouts]
    selected = [selections[l["id"]] for l in layouts]
    slots = [s for l in layouts for s in slots_for_selection(results[l["id"]],selections[l["id"]])]
    atomic(a.output/"plans.json",plans)
    atomic(a.output/"selection.json",selected)
    proofs = {}
    for slot in slots:
        if slot["request"] is None:continue
        for prefix in ("context_resolution","prepared_connection"):
            relative = "native-current/"+slot["request"][prefix+"_file"]
            expected = slot["request"][prefix+"_sha256"]
            if sha(contained(a.output,relative)) != expected:
                raise ValueError("Selected command proof changed")
            proofs[relative] = expected
    atomic(a.output/"admission-proof-bindings.json",proofs)
    atomic(a.output/"native-schedule.json",native_schedule(contract,slots))
    bindings = {p.relative_to(a.output).as_posix():sha(p) for p in a.output.rglob("*")
        if p.is_file() and p.name not in {"report.json","choices.json"}}
    atomic(a.output/"choices.json",dict(slots=slots,bindings=bindings))
    report["phase"] = "prepared"
    report["progress"]["planned_releases"] = sum(s["request"] is not None for s in slots)
    publish(a,report)


def require_preflight(a):
    from .postik_ranker_audit import require_preflight as verified
    return verified(a)


def summarize(layouts,slots,rows,plans,selections):
    from statistics import mean,median
    measured = [r for r in rows if r["adapter_directory"] != "native-controls"]
    observed = {r["id"]:r for r in measured}
    if len(observed) != len(measured) or set(observed) != {s["id"] for s in slots if s["request"] is not None}:
        raise ValueError("Exactly the frozen native releases must be accounted")
    expected = {(l["id"],m) for l in layouts for m in METHODS}
    if len(slots) != len(expected) or {(s["context_id"],s["method"]) for s in slots} != expected:
        raise ValueError("One attempt slot per method per target required")
    if len(selections) != len(layouts) or {s["context_id"] for s in selections} != {l["id"] for l in layouts}:
        raise ValueError("One shared preparation receipt per target required")
    methods,positions,paired = {},[],dict(both=0,current_only=0,postik_only=0,neither=0)
    for method in METHODS:
        own = [s for s in slots if s["method"] == method]
        native = [observed[s["id"]] for s in own if s["request"] is not None]
        captures = sum(r["board_first_score"]["route_success"] for r in native)
        invalid = sum(r["board_first_score"]["invalid_physics"] for r in native)
        times = [s["timing"]["shared_current_request_s" if method == "current" else "postik_shared_request_s"] for s in selections]
        methods[method] = dict(positions=len(layouts),captures=captures,releases=len(native),
            setup_rejections=len(own)-len(native),flight_misses=len(native)-captures-invalid,invalid_physics=invalid,
            capture_rate=captures/len(own),mean_request_s=mean(times),median_request_s=median(times),
            p90_request_s=shared.percentile90(times),max_request_s=max(times))
    for layout in layouts:
        captures = {m:False for m in METHODS}
        for slot in slots:
            if slot["context_id"] == layout["id"] and slot["request"] is not None:
                captures[slot["method"]] = observed[slot["id"]]["board_first_score"]["route_success"]
        left,right = (captures[m] for m in METHODS)
        paired["both" if left and right else "current_only" if left else "postik_only" if right else "neither"] += 1
        positions.append(dict(id=layout["id"],bucket_xy_m=layout["bucket_xy_m"],captures=captures))
    return dict(methods=methods,positions=positions,paired=paired,
        timing_scope="Shared current preparation plus incremental reranking; not independent end-to-end measurements",
        mean_rerank_s=mean(s["timing"]["rerank_s"] for s in selections),
        changed_choices=sum(s["selected_source_candidate_id"] != s["current_source_candidate_id"] for s in selections),
        admitted_pool_sizes=[len(s["candidates"]) for s in selections])


def finalize(a):
    frozen(a)
    report = read(a.output/"report.json")
    if report.get("native_completed") is not True:
        raise ValueError("Finish all native releases and controls")
    report["comparison"] = summarize(read(a.output/"layouts.json")["layouts"],read(a.output/"choices.json")["slots"],
        lines(a.output/"rows.jsonl"),read(a.output/"plans.json"),read(a.output/"selection.json"))
    atomic(a.output/"evidence-manifest.json",{p.relative_to(a.output).as_posix():sha(p) for p in sorted(a.output.rglob("*"))
        if p.is_file() and p.name not in {"report.json","evidence-manifest.json"}})
    report.update(status="completed",phase="completed",audit_status="pending",evidence_manifest_sha256=sha(a.output/"evidence-manifest.json"))
    publish(a,report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source-study","source-audit","parent-study","parent-audit","reference","assets","library","data","fit-directory","output","gpu-lock"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--history-root",type=Path,action="append",required=True)
    parser.add_argument("--stage",choices=("fit","freeze","prepare","preflight","run","finalize","audit"),required=True)
    parser.add_argument("--gpu-wait-s",type=int,default=3600)
    parser.add_argument("--preflight-output",type=Path)
    parser.add_argument("--audit-output",type=Path)
    a = parser.parse_args()
    if a.stage in {"preflight","audit"}:
        from .postik_ranker_audit import preflight,audit
        target = a.preflight_output if a.stage == "preflight" else a.audit_output
        if target is None or target.exists() or target.resolve().is_relative_to(a.output.resolve()):
            parser.error("Fresh audit receipt outside study evidence required")
        result = (preflight if a.stage == "preflight" else audit)(a)
        atomic(target,result)
        print(json.dumps({k:v for k,v in result.items() if k != "comparison"}),flush=True)
        return
    existed = a.output.exists()
    try:
        dict(fit=fit,freeze=freeze,prepare=prepare,run=run_native,finalize=finalize)[a.stage](a)
    except Exception as exc:
        path = a.output/"report.json"
        if path.exists() and not(a.stage == "freeze" and existed):
            report = read(path)
            report.update(status="failed",phase=a.stage+"_failed",error=type(exc).__name__+": "+str(exc))
            if a.stage == "run" and isinstance(exc,TimeoutError) and not(a.output/"native-started.json").exists():
                report.update(status="running",phase="waiting_for_4090",queue_expired=True)
            publish(a,report)
        raise



def native_schedule(contract,slots):
    from .stalled_reference_plan import request_mode
    repeats = contract["attempts_per_method_per_position"]
    lookup = {(s["context_id"],s["method"],s["repeat_index"]):s for s in slots}
    expected = {(i,m,r) for i in contract["processing_order"] for m in METHODS for r in range(repeats)}
    if len(lookup) != len(slots) or set(lookup) != expected or len({s["id"] for s in slots}) != len(slots):
        raise ValueError("One unique frozen slot per method, position and repeat required")
    lanes = {(m,s,a):[] for m in METHODS for s in RAW_METHODS for a in NATIVE_ADAPTERS}
    for identity in contract["processing_order"]:
        for method in METHODS:
            for repeat in range(repeats):
                slot = lookup[identity,method,repeat]
                request = slot["request"]
                if request is None:continue
                if request["id"] != slot["id"] or request["method"] != method:
                    raise ValueError("Frozen slot and release identity differ")
                lanes[method,slot["source_method"],request_mode(request)].append(slot["id"])
    packets=[]
    for offset in range(0,max(map(len,lanes.values()),default=0),NATIVE_BATCH_SIZE):
        for (method,source,adapter),identities in lanes.items():
            ids=identities[offset:offset+NATIVE_BATCH_SIZE]
            if ids:packets.append(dict(method=method,source_method=source,adapter=adapter,request_ids=ids))
    return packets


def planned_requests(contract,slots):
    lookup={s["id"]:s["request"] for s in slots if s["request"] is not None}
    packets=native_schedule(contract,slots)
    return {method:[lookup[i] for p in packets if p["method"]==method for i in p["request_ids"]] for method in METHODS}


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


if __name__ == "__main__":
    main()
