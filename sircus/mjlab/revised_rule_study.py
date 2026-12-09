"""Frozen revised flight-selection rule versus the current live planner.

No fitting, rollout adaptation, or runtime promotion occurs in this comparison.
Each lane gets one drop at each of 50 fresh placements under native64/v4 scoring.
"""
from __future__ import annotations

import argparse
import copy
import math
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import random
import shutil
import time

from .benchmark_verify import contained, digest, read, sha
from .sweep_worker import atomic

VERSION = "sircus-revised-rule-comparison-v1"
METHODS = ("current", "revised")
RAW_METHODS = ("current", "expanded")
POSITIONS = 50
SEED = 2026120811
PROCESSING_SEED = 2026120812
PLANNING_S = 30.
GPU_CAP_S = 3600
WORKERS = 2
NATIVE_BATCH_SIZE = 32
NATIVE_ADAPTERS = ("reference", "direct_first")
NATIVE_SCHEDULE_VERSION = "sircus-revised-rule-native-source-lanes-v1"
AUDITOR_ONLY_MODULES = (
    "sircus/mjlab/revised_rule_audit.py",
    "sircus/mjlab/revised_rule_study.py",
)
COPIED = ("shot-library-rows.json", "route-models.json", "route-history.json",
          "training-prior.json", "calibration.json", "verification.json")


def lines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def publish(a, report):
    report["updated_at_unix"] = time.time()
    atomic(a.output / "report.json", report)
    print(json.dumps({k: report[k] for k in ("status", "phase", "progress", "error", "gpu_wait") if k in report}), flush=True)


def cpu_only():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Freeze/preparation requires CUDA_VISIBLE_DEVICES='' explicitly")


def current_planner_binding(a):
    """Bind the exact archived inputs used by the running hybrid service."""
    study, audit_path = a.current_planner_study, a.current_planner_audit
    report, audit = read(study/"report.json"), read(audit_path)
    manifest = read(study/"evidence-manifest.json")
    if (report.get("status") != "completed" or audit.get("status") != "passed"
            or audit.get("report_sha256") != sha(study/"report.json")
            or audit.get("evidence_manifest_sha256") != sha(study/"evidence-manifest.json")
            or report.get("evidence_manifest_sha256") != sha(study/"evidence-manifest.json")):
        raise ValueError("Current planner needs its unchanged passed input-study audit")
    archived = read(study/"contract.json")
    neural = read(a.neural_study/"contract.json")
    if (manifest.get("contract.json") != sha(study/"contract.json")
            or archived.get("fingerprint") != digest({k:v for k,v in archived.items() if k != "fingerprint"})):
        raise ValueError("Current planner contract is not bound to its audited manifest")
    for key in ("scene", "identity", "flight_ranking"):
        if archived.get(key) != neural.get(key) or key not in neural:
            raise ValueError("Current planner and neural baseline configuration differ: "+key)
    from .stalled_reference_plan import REFERENCE_PATH_BUDGET_S
    from .fast_planning_plan import EARLY_SCORE_M
    if (archived.get("planning_budget_s"), archived.get("reference_path_s"), archived.get("early_score_m"),
            archived.get("physics_substeps")) != (PLANNING_S, REFERENCE_PATH_BUDGET_S, EARLY_SCORE_M, 64):
        raise ValueError("Current planner deadline, reference fallback, early threshold or native substeps differ")
    inputs = {}
    for name in (*COPIED, "neural-checkpoint.json"):
        checksum = sha(study/name)
        if manifest.get(name) != checksum or sha(a.neural_study/name) != checksum:
            raise ValueError("Current planner input differs from selected baseline: "+name)
        inputs[name] = checksum
    return dict(study=str(study.resolve()), audit=str(audit_path.resolve()),
        report_sha256=sha(study/"report.json"), audit_sha256=sha(audit_path),
        manifest_sha256=sha(study/"evidence-manifest.json"), inputs=inputs,
        planner="StalledReferencePlanner/warm_early", decision_budget_s=PLANNING_S,
        reference_path_budget_s=REFERENCE_PATH_BUDGET_S, early_score_m=EARLY_SCORE_M,
        contract_sha256=sha(study/"contract.json"),
        configuration={key:archived[key] for key in ("scene", "identity", "flight_ranking", "physics_substeps")})


def source_inputs(a):
    from .planning_budget_study import audited_neural
    from .clearance_expansion_study import native_inputs

    neural_binding = audited_neural(a)
    current_planner_binding(a)
    spec, parent_binding, source, reference = native_inputs(a)
    neural_contract = read(a.neural_study / "contract.json")
    if spec["identity"] != neural_contract["identity"] or spec["scene"] != neural_contract["scene"]:
        raise ValueError("Historical neural and control scene identities or geometry differ")
    manifest = read(a.neural_study / "evidence-manifest.json")
    for name in ("training-dataset.jsonl", "validation-dataset.jsonl", "collection-plans.json", *COPIED):
        if sha(a.neural_study / name) != manifest[name]:
            raise ValueError("Historical dataset changed: " + name)
    return spec, parent_binding, reference, neural_contract, neural_binding


def rule_description():
    from .uncertain_flight_plan import description
    return description()


def selection_description():
    return dict(version="sircus-revised-rule-fresh-selection-v1",
        paired_checked="Unchanged UncertainFlightRanker rule and frozen 5 mm thresholds",
        only_current_checked="Keep current unchanged",
        only_expanded_checked="Use expanded unchanged; setup availability fallback, not a forecast rule change",
        neither_checked="Setup decline, included in the 50-position denominator",
        preserves_current_command=True,native_probes_during_selection=False)


def timing_description():
    return dict(version="sircus-shared-parallel-lane-timing-v1",raw_lanes=list(RAW_METHODS),
        lane_deadline_s=PLANNING_S,current="Own current-lane decision and request wall durations",
        revised_decision="max(current_decision_s,expanded_decision_s)+selection_s; composite diagnostic",
        revised_request="Actual paired start to selection finish (pair_wall_s)",
        paired_request_composite="max(current_request_s,expanded_request_s)+selection_s; separate diagnostic",
        resource_accounting="Two concurrent planning lanes; current lane shared by both methods; unequal CPU work",
        lane_request_sum="Sum of two lane request wall durations, not measured CPU execution time",
        excludes="Worker initialization, native drops, browser/HTTP and GPU queue wait")


def resolve_source_args(a):
    source,receipt=getattr(a,"source_study",None),getattr(a,"source_audit",None)
    if (source is None)!=(receipt is None):raise ValueError("Provide both source-study and source-audit, or neither")
    if source is None:
        binding=read(a.rule_study/"contract.json")["source_parent"]
        a.source_study,a.source_audit=Path(binding["study"]),Path(binding["audit"])


def rule_inputs(a):
    """Freeze the tested selector and its original comparison without using outcomes."""
    from .preserved_shot_study import audited_binding
    resolve_source_args(a)
    rule=audited_binding(a.rule_study,a.rule_audit)
    comparison=audited_binding(a.source_study,a.source_audit)
    contract=read(a.rule_study/"contract.json")
    if (contract["version"]!="sircus-uncertain-flight-study-v1"
            or read(a.rule_audit)["version"]!="sircus-uncertain-flight-independent-audit-v1"
            or read(a.source_study/"contract.json")["version"]!="sircus-confirmed-seed-comparison-v1"
            or read(a.source_audit)["version"]!="sircus-confirmed-seed-independent-audit-v1"
            or contract["source_parent"]!=comparison or contract["correction_rule"]!=rule_description()):
        raise ValueError("Expected the audited unchanged revised rule and its original comparison")
    # Additive new study modules are allowed; every pre-existing frozen module
    # must be identical, including the predictor, native adapters and scoring.
    source=Path(__file__).resolve().parents[2]
    for name,checksum in contract["source_sha256"].items():
        if sha(contained(source,name))!=checksum:raise ValueError("Previously frozen computational module changed: "+name)
    preceding=read(a.source_study/"contract.json")
    for key in ("scene","identity","flight_ranking","parent","physics_substeps","scoring_version"):
        if contract[key]!=preceding[key]:raise ValueError("Rule and source configurations differ: "+key)
    if preceding["current_planner_binding"]!=current_planner_binding(a):
        raise ValueError("Current live input binding differs from the prior comparison")
    return rule,comparison,contract


def select_available(originals, ranker):
    """Availability is explicit; only the both-checked case invokes the frozen rule."""
    from .postik_ranker_plan import _request_proofs
    if set(originals)!=set(RAW_METHODS):raise ValueError("Both source lanes must be accounted")
    for request in originals.values():
        if request is not None:
            layout=dict(id=request["context_id"],bucket_xy_m=request["bucket_xy_m"],stratum=request.get("stratum"))
            _request_proofs(request,layout,None)
    available=[m for m in RAW_METHODS if originals[m] is not None]
    if len(available)==2:
        result=copy.deepcopy(ranker.select(originals["current"],originals["expanded"]))
        if result["selected"] not in RAW_METHODS or result["request"]!=originals[result["selected"]]:
            raise ValueError("Frozen selection changed a checked command")
        result["availability_mode"]="both_checked"
        return result
    source=available[0] if available else None
    mode="only_"+source+"_checked" if source is not None else "neither_checked"
    return dict(version="sircus-checked-source-availability-v1",selected=source,
        request=copy.deepcopy(originals[source]) if source is not None else None,
        reason=mode,availability_mode=mode,predictions={},
        scope="Setup availability fallback; no replacement forecast comparison")


def position_timing(raw, lane_clock, selection_started, selection_finished):
    selection_s=selection_finished-selection_started
    values=[selection_started,selection_finished,selection_s]
    for m in RAW_METHODS:
        values.extend(raw[m][key] for key in ("decision_latency_s","request_wall_s"))
        values.extend(lane_clock[m].values())
    if any(type(v) not in (int,float) or not math.isfinite(v) or v<0 for v in values):
        raise ValueError("Finite nonnegative timing measurements required")
    for m in RAW_METHODS:
        lane=lane_clock[m]
        if not math.isclose(lane["wall_s"],lane["finished_offset_s"]-lane["started_offset_s"],abs_tol=1e-9):
            raise ValueError("Lane wall duration differs from measured offsets")
        if lane["finished_offset_s"]>selection_started+1e-9 or raw[m]["request_wall_s"]>lane["wall_s"]+1e-6:
            raise ValueError("Selection began before both actual lane requests completed")
    return dict(selection_s=selection_s,lane_clock=copy.deepcopy(lane_clock),
        selection_started_offset_s=selection_started,selection_finished_offset_s=selection_finished,
        current_decision_s=raw["current"]["decision_latency_s"],expanded_decision_s=raw["expanded"]["decision_latency_s"],
        current_request_s=raw["current"]["request_wall_s"],expanded_request_s=raw["expanded"]["request_wall_s"],
        revised_decision_s=max(raw[m]["decision_latency_s"] for m in RAW_METHODS)+selection_s,
        revised_request_s=selection_finished,pair_wall_s=selection_finished,pair_planning_wall_s=selection_started,
        revised_composite_request_s=max(raw[m]["request_wall_s"] for m in RAW_METHODS)+selection_s,
        lane_request_sum_s=sum(raw[m]["request_wall_s"] for m in RAW_METHODS))


def compose_position(layout, raw, case):
    source=case["selection"]["selected"]
    revised=copy.deepcopy(raw[source if source is not None else "current"])
    revised.update(method="revised_rule",decision_latency_s=case["timing"]["revised_decision_s"],
        request_wall_s=case["timing"]["revised_request_s"],selection_source=source,
        selection_reason=case["selection"]["reason"],timing_scope=timing_description())
    if revised["choice"]["request"]!=case["selection"]["request"]:
        raise ValueError("Comparison choice differs from selected checked command")
    return [dict(variant="current",site=copy.deepcopy(raw["current"])),dict(variant="revised",site=revised)]


def slots_for_selections(layouts, selections):
    cases={c["id"]:c for c in selections}
    if len(cases)!=len(selections) or set(cases)!={l["id"] for l in layouts}:raise ValueError("Complete unique position selections required")
    slots=[]
    for layout in layouts:
        case=cases[layout["id"]]
        for method in METHODS:
            source=("current" if case["originals"]["current"] is not None else None) if method=="current" else case["selection"]["selected"]
            request=case["originals"][source] if source is not None else None
            if method=="revised" and case["selection"]["request"]!=request:raise ValueError("Selected source command mutated")
            identity=layout["id"]+"-"+method
            slots.append(dict(id=identity,context_id=layout["id"],method=method,source_method=source,
                source_request_sha256=digest(request) if request is not None else None,
                request=dict(copy.deepcopy(request),id=identity,method=method) if request is not None else None))
    return slots


def prepared_proof_closure(study,selections):
    """Retain both checked source proofs, including every nested fallback file."""
    from .board_recontact_study import proof_references
    pending=[]
    for case in selections:
        for source,request in case["originals"].items():
            if request is None:continue
            for stem in ("context_resolution","prepared_connection"):
                pending.append(("native-"+source,request[stem+"_file"],request[stem+"_sha256"]))
    found={}
    while pending:
        namespace,name,checksum=pending.pop()
        if not isinstance(name,str) or not name.endswith(".json"):raise ValueError("Contained JSON proof required")
        path=contained(study/namespace,name);key=namespace+"/"+name
        if key in found:
            if found[key]!=checksum:raise ValueError("Conflicting transitive proof hash")
            continue
        if sha(path)!=checksum:raise ValueError("Missing or changed prepared proof: "+key)
        found[key]=checksum
        pending.extend((namespace,child,expected) for child,expected in proof_references(read(path)))
    return dict(sorted(found.items()))


def summarize_timing(selections):
    from statistics import mean,median
    keys=("selection_s","pair_wall_s","pair_planning_wall_s","revised_composite_request_s","lane_request_sum_s")
    return dict(protocol=timing_description(),measurements={key:dict(mean=mean(c["timing"][key] for c in selections),
        median=median(c["timing"][key] for c in selections),p90=percentile90([c["timing"][key] for c in selections])) for key in keys})


def fresh_layouts(a, reference, neural_contract):
    from .intergrid_proposer_plan import make_splits, sample_splits

    original_layouts = read(a.neural_study / "layouts.json")
    previous = [row for split in original_layouts.values() for row in split["layouts"]]
    grid = read(a.parent_study / "grid.json")
    exclusions, inventory, geometry = set(), {}, None
    for root in a.history_root:
        _, provenance = make_splits(root, grid, scene=reference["scene"], assets=a.assets,
                                    previous_layouts=previous, seed=SEED, include_train=False)
        exclusions.update(map(tuple, provenance["excluded_coordinates_m"]))
        inventory[str(root.resolve())] = provenance["historical_files_sha256"]
        if geometry is not None and geometry != provenance["geometry"]:
            raise ValueError("Historical inventory changed placement geometry")
        geometry = provenance["geometry"]
    # Explicitly exclude every source bucket, even when a source archive is outside
    # the supplied historical roots. No evaluation outcomes enter these exclusions.
    from .confirmed_seed_plan import build_confirmed_seeds
    seeds, source_binding = build_confirmed_seeds(a.placement_study, a.placement_audit)
    from .table_training_contract import _coordinates
    source_coordinates = set()
    _coordinates(seeds, source_coordinates)
    exclusions.update(source_coordinates)
    _coordinates(read(a.neural_study/"shot-library-rows.json"), source_coordinates)
    for filename in ("training-dataset.jsonl", "validation-dataset.jsonl"):
        for row in lines(a.neural_study/filename):
            _coordinates(row, source_coordinates)
    _coordinates(read(a.neural_study/"collection-plans.json"), source_coordinates)
    exclusions.update(source_coordinates)
    explicit_files={}
    for study in (a.source_study,a.rule_study):
        for name in ("layouts.json","choices.json","selection.json"):
            path=study/name
            if path.is_file():
                _coordinates(read(path),source_coordinates)
                explicit_files[str(path.resolve())]=sha(path)
    exclusions.update(source_coordinates)
    sampled = sample_splits(sorted(exclusions), geometry, grid, seed=SEED, include_train=False)["test"]
    layouts = [dict(row, id=f"revised-rule-test-{i:02d}", context_id=f"revised-rule-test-{i:02d}", split="test")
               for i, row in enumerate(sampled)]
    if len(layouts) != POSITIONS:
        raise ValueError("Expected exactly 50 fresh positions")
    return dict(layouts=layouts, provenance=dict(excluded_coordinates_m=sorted(exclusions),
                geometry=geometry, history_files=inventory, explicit_source_files=explicit_files,
                confirmed_source_binding_sha256=digest(source_binding),
                layouts_sha256=digest(layouts), minimum_separation_m=.005))


def schedule(layouts):
    """Seeded placement order and exactly 25 first turns for each method."""
    order = [row["id"] for row in layouts]
    rng = random.Random(PROCESSING_SEED)
    rng.shuffle(order)
    first = [RAW_METHODS[i % 2] for i in range(len(order))]
    rng.shuffle(first)
    return order, {identity: [method, next(m for m in RAW_METHODS if m != method)]
                   for identity, method in zip(order, first, strict=True)}


def freeze(a):
    from .board_first_score import VERSION as score_version
    from .corrected_grid import source_manifest
    from .confirmed_seed_plan import build_confirmed_seeds, description
    from .intergrid_system_study import require_storage
    cpu_only()
    rule_binding,comparison_binding,rule_contract=rule_inputs(a)
    spec, parent, reference, source_contract, binding = source_inputs(a)
    for key in ("scene","identity","flight_ranking"):
        if source_contract[key]!=rule_contract[key]:raise ValueError("Rule provenance uses another native configuration: "+key)
    seeds, confirmed_binding = build_confirmed_seeds(a.placement_study, a.placement_audit)
    if not seeds:
        raise ValueError("No confirmed settings")
    original_comparison=read(a.source_study/"contract.json")
    if original_comparison["confirmed_source_binding"]!=confirmed_binding or original_comparison["confirmed_sources_sha256"]!=digest(seeds):
        raise ValueError("Expanded candidate library differs from the preceding comparison")
    if (confirmed_binding["scene_sha256"] != digest(spec["scene"])
            or confirmed_binding["scene_identity_sha256"] != digest(spec["identity"])):
        raise ValueError("Confirmed shot source uses a different scene or native identity")
    if a.output.exists():
        raise ValueError("Preserve the existing study; use a fresh output")
    require_storage(a.output.parent)
    layout_archive = fresh_layouts(a, reference, source_contract)
    a.output.mkdir(parents=True, exist_ok=False)
    report = dict(version=VERSION, status="running", phase="freezing", audit_status="pending", controls={},
        progress=dict(prepared=0, completed_releases=0, planned_releases=None),
        gpu_lease_s=0., gpu_wait_s=0., training=dict(performed=False,
        explanation="No fitting. Revised selection shares the current lane and additionally computes the expanded lane; CPU budgets are unequal."))
    publish(a, report)
    for name in COPIED:
        shutil.copyfile(a.current_planner_study/name, a.output/name)
    shutil.copyfile(a.current_planner_study/"neural-checkpoint.json", a.output/"current-checkpoint.json")
    shutil.copyfile(a.parent_study/"setup-home.json", a.output/"setup-home.json")
    atomic(a.output/"confirmed-seeds.json", seeds)
    atomic(a.output/"confirmed-source-binding.json", confirmed_binding)
    atomic(a.output/"layouts.json", layout_archive)
    source = Path(__file__).resolve().parents[2]
    frozen_inputs = {p.name:sha(p) for p in a.output.iterdir() if p.is_file() and p.name != "report.json"}
    order, method_order = schedule(layout_archive["layouts"])
    contract = dict(version=VERSION, methods=list(METHODS), raw_methods=list(RAW_METHODS), parent=parent, neural_parent=binding,
        rule_parent=rule_binding,source_comparison=comparison_binding,revised_rule=rule_description(),
        selection_protocol=selection_description(),timing_protocol=timing_description(),
        training_performed=False, live_default_changed=False,
        identity=spec["identity"], scene=spec["scene"], flight_ranking=source_contract["flight_ranking"],
        current_planner_binding=current_planner_binding(a), confirmed_planner=description(),
        confirmed_source_binding=confirmed_binding, confirmed_sources_sha256=digest(seeds),
        confirmed_settings_count=len(seeds),
        scoring_version=score_version, frozen_inputs=frozen_inputs, source_sha256=source_manifest(source),
        test_positions=POSITIONS, attempts_per_method_per_position=1, physics_substeps=64,
        planning_budget_s=PLANNING_S, reference_path_s=5., early_score_m=.005,
        gpu_cap_s=GPU_CAP_S, workers=WORKERS, seed=SEED,
        processing_seed=PROCESSING_SEED, processing_order=order, method_order=method_order,
        native_execution=dict(version=NATIVE_SCHEDULE_VERSION, batch_size=NATIVE_BATCH_SIZE,
            method_order=list(METHODS), source_order=list(RAW_METHODS), adapter_order=list(NATIVE_ADAPTERS),
            ordering="Round-robin method/source/adapter packets; preserve frozen position order within each lane",
            scope="Independent reset worlds; batching changes execution order only, never frozen decisions or physics"),
        max_native_releases=118, matched_controls=18,
        scope="Current live planner versus an unchanged revised selection rule using current plus expanded CPU lanes; unequal CPU work, privileged geometry, held endpoints, one selected shot per fresh placement; no training or live promotion")
    contract["fingerprint"] = digest(contract)
    atomic(a.output/"contract.json", contract)
    report.update(phase="models_frozen")
    publish(a, report)


def verify_source_bindings(contract, source, original_source=None, stage=None):
    """No computational source override is permitted in this frozen comparison."""
    if original_source is not None:raise ValueError("Frozen source cannot be overridden")
    from .corrected_grid import source_manifest
    actual=source_manifest(Path(source))
    if actual!=contract["source_sha256"]:raise ValueError("Frozen computational source changed")
    return dict(source_manifest_sha256=digest(actual),permitted_changes=[])


def frozen(a):
    contract = read(a.output / "contract.json")
    if contract.get("version")!=VERSION:raise ValueError("Different study version")
    if contract.get("fingerprint") != digest({k: v for k, v in contract.items() if k != "fingerprint"}):
        raise ValueError("Study contract fingerprint changed")
    for name, expected in contract["frozen_inputs"].items():
        if sha(a.output / name) != expected:
            raise ValueError("Frozen input changed: " + name)
    source = Path(__file__).resolve().parents[2]
    verify_source_bindings(contract, source, getattr(a,"original_source_root",None), getattr(a,"stage",None))
    rule_binding,comparison_binding,_=rule_inputs(a)
    if (contract["rule_parent"],contract["source_comparison"])!=(rule_binding,comparison_binding):
        raise ValueError("Frozen rule provenance changed")
    return contract


def planner_inputs(a):
    from .intergrid_library_plan import libraries
    from .confirmed_seed_plan import configure
    contract = frozen(a)
    _, _, reference, _, _ = source_inputs(a)
    raw = read(a.output/"shot-library-rows.json")
    current = libraries(raw["original"], raw["additions"])
    if any(k in current for k in ("confirmed_menu_version","approach_menu_version","expanded_menu_version")):
        raise ValueError("Current library must not enable experimental candidate menus")
    libs = dict(current=current, expanded=configure(current,
        read(a.output/"confirmed-seeds.json"),read(a.output/"confirmed-source-binding.json")))
    model, history = (read(a.output/name) for name in ("route-models.json", "route-history.json"))
    checkpoints = {m:read(a.output/"current-checkpoint.json") for m in RAW_METHODS}
    kwargs = dict(prior=read(a.output/"training-prior.json"), calibration=read(a.output/"calibration.json"), home=read(a.output/"setup-home.json"))
    common = dict(scene=reference["scene"], calibration=kwargs["calibration"]["score_config"], assets=str(a.assets), rule=contract["flight_ranking"]["rule"])
    configs = {m:dict(common) for m in RAW_METHODS}
    return reference, libs, model, history, checkpoints, kwargs, configs


def start_preparation(output, contract):
    """An incomplete preparation is preserved, never silently overwritten."""
    output = Path(output)
    partial = [output/name for name in ("preparation-started.json", "choices.json", "plans.json", "preparation", "native-started.json")]
    partial.extend(output.glob("native-*"))
    if any(path.exists() for path in partial):
        raise ValueError("Prior or partial preparation exists; preserve it and use a fresh study output")
    receipt = dict(contract_sha256=sha(output/"contract.json"),
                   layouts_sha256=sha(output/"layouts.json"),
                   frozen_inputs=contract["frozen_inputs"], timestamp_unix=time.time())
    with (output/"preparation-started.json").open("x") as stream:
        json.dump(receipt,stream,sort_keys=True)
    return receipt


def prepare(a):
    from contextlib import ExitStack
    from .stalled_reference_plan import StalledReferencePlanner
    from .uncertain_flight_plan import UncertainFlightRanker
    cpu_only()
    contract=frozen(a)
    reference,libs,model,history,checkpoints,kwargs,configs=planner_inputs(a)
    start_preparation(a.output,contract)
    layouts=read(a.output/"layouts.json")["layouts"]
    by_id={l["id"]:l for l in layouts}
    results,selections={},{}
    report=read(a.output/"report.json")
    ranker=UncertainFlightRanker(reference["scene"],kwargs["calibration"]["score_config"],a.assets,contract["flight_ranking"]["rule"])
    with ExitStack() as stack:
        planners={m:stack.enter_context(StalledReferencePlanner("warm_early",libs[m],model,history,configs[m],checkpoints[m],
            reference=reference,assets=a.assets,directory=a.output/("native-"+m),engine_kwargs=kwargs,budget_s=PLANNING_S)) for m in RAW_METHODS}
        pool=stack.enter_context(ThreadPoolExecutor(max_workers=WORKERS))
        for identity in contract["processing_order"]:
            began=time.perf_counter()
            def run_lane(method):
                started=time.perf_counter()
                site=planners[method].plan(by_id[identity])
                finished=time.perf_counter()
                return site,dict(started_offset_s=started-began,finished_offset_s=finished-began,wall_s=finished-started)
            jobs={pool.submit(run_lane,m):m for m in contract["method_order"][identity]}
            lane_clock={}
            for future in as_completed(jobs):
                method=jobs[future];site,lane_clock[method]=future.result()
                if site["status"] not in {"completed","deadline"}:raise RuntimeError("Planner worker failed: "+str(site))
                results[identity,method]=site
                atomic(a.output/"preparation"/method/(identity+".json"),site)
                report["progress"]["prepared"]=len(results)
                report["phase"]="preparing";publish(a,report)
            raw={m:results[identity,m] for m in RAW_METHODS}
            originals={m:copy.deepcopy(raw[m]["choice"]["request"]) for m in RAW_METHODS}
            selected_at=time.perf_counter()
            selected=select_available(originals,ranker)
            finished=time.perf_counter()
            timing=position_timing(raw,lane_clock,selected_at-began,finished-began)
            case=dict(id=identity,bucket_xy_m=by_id[identity]["bucket_xy_m"],originals=originals,selection=selected,timing=timing)
            selections[identity]=case
            atomic(a.output/"selection-receipts"/(identity+".json"),case)
    plans=[dict(variant=m,site=results[l["id"],m]) for l in layouts for m in RAW_METHODS]
    selected=[selections[l["id"]] for l in layouts]
    comparison=[wrapper for l in layouts for wrapper in compose_position(l,{m:results[l["id"],m] for m in RAW_METHODS},selections[l["id"]])]
    atomic(a.output/"plans.json",plans)
    atomic(a.output/"selection.json",selected)
    atomic(a.output/"comparison-plans.json",comparison)
    slots=slots_for_selections(layouts,selected)
    proofs=prepared_proof_closure(a.output,selected)
    atomic(a.output/"admission-proof-bindings.json",proofs)
    atomic(a.output/"native-schedule.json",native_schedule(contract,slots))
    bindings={p.relative_to(a.output).as_posix():sha(p) for p in a.output.rglob("*") if p.is_file() and p.name not in {"report.json","choices.json"}}
    atomic(a.output/"choices.json",dict(slots=slots,bindings=bindings))
    report["phase"]="prepared"
    report["progress"]["planned_releases"]=sum(s["request"] is not None for s in slots)
    publish(a,report)


def attach_native_scores(scene, calibration, measured, arrays):
    import numpy as np
    from . import board_first_score, board_first_score_oracle
    from .table_assisted_env import _same

    for row in measured:
        col = row["native_cache_row"]
        if "record_ids" in arrays and str(arrays["record_ids"][col]) != row["id"]:
            raise ValueError("Native score column and record ID differ")
        trace = {key: value[:, col] if getattr(value, "ndim", 0) >= 2 and key != "time_s" else value
                 for key, value in arrays.items()}
        if not np.array_equal(trace["position_m"][0], row["native_initial_ball_center_m"]):
            raise ValueError("Native score column and release identity differ")
        args = (scene, row["bucket_xy_m"], row["board_normal"], calibration, trace)
        revised = board_first_score.score_trace(*args)
        _same(revised, board_first_score_oracle.score_trace(*args))
        for key in ("success", "board_bounce", "whole_ball_entry", "max_retention_s", "physics_steps", "invalid_physics"):
            _same(row[key], revised[key], "unchanged_kernel/" + key)
        row["board_first_score"] = revised
        row["board_first_scalar_audit_passed"] = True


def board_first_controls(rows):
    from .table_training_study import control_gate
    gate = control_gate(rows)
    expected = {"direct_control": True, "table_control": True, "negative_control": False}
    new_ok = all(row.get("board_first_scalar_audit_passed") is True
                 and not row["board_first_score"]["invalid_physics"]
                 and row["board_first_score"]["route_success"] is expected.get(row.get("role")) for row in rows)
    gate["board_first_captures"] = sum(row["board_first_score"]["route_success"] for row in rows)
    gate["board_first_passed"] = new_ok
    if not new_ok:
        gate["status"] = "failed"
    return gate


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
    from .revised_rule_audit import require_preflight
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
        attach_native_scores(reference["scene"],kwargs["calibration"]["score_config"],measured,adapter.env.last_arrays)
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
                    gate=board_first_controls(execute(controls,control_requests(sources,phase),phase,"native-controls",True))
                    report["controls"][phase]=gate
                    if gate["status"]!="passed":raise RuntimeError("Matched controls failed: "+phase)
                else:
                    for packet in packets:
                        engine=native_engine(engines[packet["source_method"]],packet["adapter"])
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


def native_engine(pair, mode):
    """One cache sequence for the two adapters sharing a method namespace."""
    engine = pair[mode]
    engine.adapter.packet = max(e.adapter.packet for e in pair.values())
    return engine


def native_schedule(contract, slots):
    from .stalled_reference_plan import request_mode
    wanted=dict(version=NATIVE_SCHEDULE_VERSION,batch_size=32,method_order=list(METHODS),source_order=list(RAW_METHODS),adapter_order=list(NATIVE_ADAPTERS))
    if any(contract["native_execution"].get(k)!=v for k,v in wanted.items()):raise ValueError("Unknown frozen native protocol")
    lookup={(s["context_id"],s["method"]):s for s in slots}
    expected={(identity,m) for identity in contract["processing_order"] for m in METHODS}
    if len(lookup)!=len(slots) or len({s["id"] for s in slots})!=len(slots) or set(lookup)!=expected:
        raise ValueError("Exactly one slot per position and method required")
    lanes={(m,source,mode):[] for m in METHODS for source in RAW_METHODS for mode in NATIVE_ADAPTERS}
    for identity in contract["processing_order"]:
        for method in METHODS:
            slot=lookup[identity,method];request=slot["request"]
            if request is None:
                if slot["source_method"] is not None:raise ValueError("Declined slot cannot have a source")
                continue
            if slot["source_method"] not in RAW_METHODS or request["id"]!=slot["id"]:
                raise ValueError("Invalid command source or identity")
            lanes[method,slot["source_method"],request_mode(request)].append(slot["id"])
    packets=[]
    for offset in range(0,max(map(len,lanes.values()),default=0),32):
        for (method,source,mode),ids in lanes.items():
            chunk=ids[offset:offset+32]
            if chunk:packets.append(dict(method=method,source_method=source,adapter=mode,request_ids=chunk))
    return packets


def planned_requests(contract, slots):
    requests = {s["id"]:s["request"] for s in slots if s["request"] is not None}
    packets = native_schedule(contract,slots)
    return {method:[requests[identity] for packet in packets if packet["method"]==method
                    for identity in packet["request_ids"]] for method in METHODS}


def percentile90(values):
    """Nearest-rank p90; declared rather than interpolated after seeing timings."""
    import math
    return sorted(values)[max(0, math.ceil(.9*len(values))-1)]


def summarize(layouts, slots, rows, plans):
    from statistics import median
    observed = [row for row in rows if row["adapter_directory"] != "native-controls"]
    lookup = {row["id"]: row for row in observed}
    expected = {slot["id"] for slot in slots if slot["request"] is not None}
    if len(lookup) != len(observed) or len(lookup) != len(expected) or set(lookup) != expected:
        raise ValueError("Exactly one observed drop per admitted slot required")
    methods, per_position = {}, []
    success = {}
    for method in METHODS:
        selected = [slot for slot in slots if slot["method"] == method]
        if len(selected) != len(layouts) or {s["context_id"] for s in selected} != {l["id"] for l in layouts}:
            raise ValueError("Every method needs every frozen position")
        native = [lookup[s["id"]] for s in selected if s["request"] is not None]
        for row in native:
            if row.get("board_first_scalar_audit_passed") is not True:
                raise ValueError("Native score must pass its independent oracle")
        for row in native:
            score=row["board_first_score"]
            if type(score["route_success"]) is not bool or type(score["invalid_physics"]) is not bool or (score["route_success"] and score["invalid_physics"]):
                raise ValueError("Invalid capture flags")
        hits = sum(row["board_first_score"]["route_success"] for row in native)
        invalid = sum(row["board_first_score"]["invalid_physics"] for row in native)
        times = [plan["site"]["decision_latency_s"] for plan in plans if plan["variant"] == method]
        requests = [plan["site"]["request_wall_s"] for plan in plans if plan["variant"] == method]
        if len(times)!=len(layouts) or len(requests)!=len(layouts) or any(type(v) not in (int,float) or not math.isfinite(v) or v<0 for v in times+requests):
            raise ValueError("One finite timing per position and method required")
        methods[method] = dict(positions=len(layouts), captures=hits, releases=len(native),
              setup_rejections=len(layouts)-len(native), invalid_physics=invalid,
              flight_misses=len(native)-hits-invalid, capture_rate=hits/len(layouts),
              mean_planning_s=sum(times)/len(times), median_planning_s=median(times), max_planning_s=max(times), p90_planning_s=percentile90(times), mean_request_s=sum(requests)/len(requests), median_request_s=median(requests), max_request_s=max(requests), p90_request_s=percentile90(requests))
        for slot in selected:
            success[slot["context_id"], method] = bool(slot["request"] is not None and lookup[slot["id"]]["board_first_score"]["route_success"])
    paired = dict(both=0, current_only=0, revised_only=0, neither=0)
    for layout in layouts:
        first, second = [success[layout["id"], method] for method in METHODS]
        paired["both" if first and second else "current_only" if first else "revised_only" if second else "neither"] += 1
        per_position.append(dict(id=layout["id"], bucket_xy_m=layout["bucket_xy_m"], captures={method: success[layout["id"], method] for method in METHODS}))
    return dict(methods=methods, paired=paired, positions=per_position)


def finalize(a):
    frozen(a)
    report = read(a.output / "report.json")
    if report.get("native_completed") is not True:
        raise ValueError("Native evaluation and controls must finish")
    report["comparison"] = summarize(read(a.output / "layouts.json")["layouts"], read(a.output / "choices.json")["slots"],
                                      lines(a.output / "rows.jsonl"), read(a.output / "comparison-plans.json"))
    report["timing_cost"]=summarize_timing(read(a.output/"selection.json"))
    atomic(a.output / "evidence-manifest.json", {str(p.relative_to(a.output)): sha(p) for p in sorted(a.output.rglob("*"))
           if p.is_file() and p.name not in {"report.json", "evidence-manifest.json"}})
    report.update(status="completed", phase="completed", audit_status="pending",
                  evidence_manifest_sha256=sha(a.output / "evidence-manifest.json"),
                  next="Independent read-only audit before publishing or promoting any selector.")
    publish(a, report)


def record_failure(a, stage, existed, exc):
    """A queue expiration may be explicitly retried; a partial native run may not."""
    report_path = a.output/"report.json"
    if not report_path.exists() or (stage == "freeze" and existed):
        return
    report = read(report_path)
    if report.get("version") != VERSION or report.get("status") in {"completed", "failed"}:
        return
    if stage == "run" and isinstance(exc, TimeoutError) and not (a.output/"native-started.json").exists():
        report.update(status="running", phase="waiting_for_4090", queue_expired=True,
                      error="Queue wait expired without starting native simulation. Explicit run retry is permitted.")
        report.setdefault("queue_expirations", []).append(dict(timestamp_unix=time.time(), cumulative_wait_s=report.get("gpu_wait_s",0.)))
    else:
        report.update(status="failed", phase=stage+"_failed", error=type(exc).__name__+": "+str(exc))
    publish(a, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("neural-study", "neural-audit", "current-planner-study", "current-planner-audit", "placement-study", "placement-audit", "parent-study", "parent-audit",
                 "reference", "assets", "output", "gpu-lock", "rule-study", "rule-audit"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--source-study",type=Path)
    parser.add_argument("--source-audit",type=Path)
    parser.add_argument("--history-root", action="append", type=Path, required=True)
    parser.add_argument("--gpu-wait-s", type=int, default=43200)
    parser.add_argument("--stage", choices=("freeze", "prepare", "preflight", "run", "finalize", "audit"), required=True)
    parser.add_argument("--audit-output", type=Path)
    parser.add_argument("--preflight-output", type=Path)
    parser.add_argument("--original-source-root", type=Path)
    args = parser.parse_args()
    resolve_source_args(args)
    if args.stage!="run":cpu_only()
    if args.gpu_wait_s <= 0:
        parser.error("Positive GPU wait limit required")
    if args.original_source_root is not None and args.stage not in {"preflight", "audit"}:
        parser.error("--original-source-root is a read-only audit override")
    if args.stage in {"audit", "preflight"}:
        from .revised_rule_audit import audit, preflight
        if args.stage == "preflight":
            args.audit_output = args.preflight_output
        if args.audit_output is None or args.audit_output.exists() or args.audit_output.resolve().is_relative_to(args.output.resolve()):
            parser.error("Use a fresh audit output outside immutable evidence")
        result = (preflight if args.stage == "preflight" else audit)(args)
        atomic(args.audit_output, result)
        print(json.dumps({k:v for k,v in result.items() if k != "comparison"}), flush=True)
    else:
        existed = args.output.exists()
        try:
            dict(freeze=freeze, prepare=prepare, run=run_native, finalize=finalize)[args.stage](args)
        except Exception as exc:
            record_failure(args, args.stage, existed, exc)
            raise


if __name__ == "__main__":
    main()
