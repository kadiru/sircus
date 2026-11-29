"""Independent evidence audit for ranking the unchanged checked candidate pool.

This checks frozen training provenance and inference, not an independent replay
of model fitting. Native results are recomputed from every dense trace with the
board-first, one-continuous-second scorer. No hidden replan or native outcome
may enter post-IK selection.
"""
from __future__ import annotations

from collections import defaultdict
import copy
import math
from pathlib import Path
import random
import re
from statistics import mean, median

import numpy as np

from .benchmark_verify import Checks, contained, digest, read, sha
from .approach_comparison_audit import (
    history_coordinates, inventory, verify_initial_trace,
    verify_historical_observation, verify_plans,
)
from .preserved_shot_audit import verify_parent_binding

VERSION = "sircus-postik-capture-ranker-independent-audit-v1"
STUDY_VERSION = "sircus-postik-capture-ranker-study-v1"
SELECTION_VERSION = "sircus-postik-checked-pool-rerank-v1"
FORECAST_VERSION = "sircus-intergrid-ballistic-rank-v1"
METHODS = ("current", "postik")
RAW_METHODS = ("current",)
SEED = 2026112819
PROCESSING_SEED = 2026112820
NATIVE_SCHEDULE_VERSION = "sircus-postik-same-pool-native-v1"
TIMING_SCOPE = "One current-planner setup pass shared by both methods. Post-IK time is the shared full request plus measured forecast/inference/proof-binding overhead; this is not independent planner timing or an equal-total-budget claim."


def expected_schedule(contract, slots):
    """Reconstruct homogeneous native batches without consulting observations."""
    from .stalled_reference_plan import request_mode
    modes = ("reference","direct_first")
    repeats = contract["attempts_per_method_per_position"]
    by_key = {(s["context_id"],s["method"],s["repeat_index"]):s for s in slots}
    if len(by_key) != len(slots):
        raise ValueError("Duplicate release slot")
    expected = {(identity,method,repeat) for identity in contract["processing_order"]
                for method in METHODS for repeat in range(repeats)}
    if set(by_key) != expected:
        raise ValueError("Missing or extra release slot")
    lanes = {(method,source,mode):[] for method in METHODS for source in RAW_METHODS for mode in modes}
    for identity in contract["processing_order"]:
        for method in METHODS:
            for repeat in range(repeats):
                slot = by_key[identity,method,repeat]
                if slot["request"] is not None:
                    lanes[method,slot["source_method"],request_mode(slot["request"])].append(slot["id"])
    result = []
    for offset in range(0,max(map(len,lanes.values()),default=0),32):
        for method in METHODS:
            for source in RAW_METHODS:
                for mode in modes:
                    ids = lanes[method,source,mode][offset:offset+32]
                    if ids:
                        result.append(dict(method=method,source_method=source,adapter=mode,request_ids=ids))
    return result


def verify_admission_proofs(study,slots,checks):
    """Keep original source namespaces even when a protected release is current."""
    proofs = {}
    for slot in slots:
        request = slot["request"]
        if request is None:
            continue
        for prefix in ("context_resolution","prepared_connection"):
            relative = "native-" + slot["source_method"] + "/" + request[prefix+"_file"]
            checks.equal(sha(contained(study,relative)),request[prefix+"_sha256"],slot["id"]+"/source proof "+prefix)
            proofs[relative] = request[prefix+"_sha256"]
    checks.equal(read(study/"admission-proof-bindings.json"),proofs,"Exact complete selected proof inventory")
    return proofs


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


def physical_request(request):
    """Every physical/proof field survives, regardless of incidental names."""
    return {k:v for k,v in request.items() if k not in {"id","method","stratum"}}


def verify_selection(selection, current, checkpoint, ranker, checks, *, proof_root=None):
    """Rebuild the admitted pool and inference without calling the selector."""
    from .stalled_reference_plan import request_mode
    from .postik_ranker_model import feature, predict
    identity = current["layout"]["id"]
    layout, original = current["layout"], current["choice"]
    checks.require(current["status"] in {"completed","deadline"},identity+"/completed preparation, not worker error")
    checks.equal((original["context_id"],original["bucket_xy_m"]),
                 (identity,layout["bucket_xy_m"]),identity+"/current target")
    pool,ids,seen = [],set(),set()
    for stage in ("neural","branches"):
        for request in current["plan"][stage]["admitted"]:
            name = request["id"]
            checks.require(isinstance(name,str) and bool(name) and name not in ids,identity+"/unique admitted identity")
            ids.add(name)
            checks.equal((request["context_id"],request["bucket_xy_m"],request["native_prepared"]),
                         (identity,layout["bucket_xy_m"],True),identity+"/same target and native admission")
            checks.equal(request.get("stratum",layout["stratum"]),layout["stratum"],identity+"/same stratum")
            request_mode(request)
            for prefix in ("context_resolution","prepared_connection"):
                checksum,filename = request[prefix+"_sha256"],request[prefix+"_file"]
                checks.require(isinstance(checksum,str) and re.fullmatch(r"[0-9a-f]{64}",checksum) is not None,
                               identity+"/full proof checksum")
                checks.require(isinstance(filename,str) and bool(filename) and not Path(filename).is_absolute()
                    and not any(p in {".",".."} for p in Path(filename).parts),identity+"/contained proof path")
                if proof_root is not None:
                    checks.equal(sha(contained(proof_root,filename)),checksum,identity+"/all candidate proof bytes")
            key = digest(physical_request(request))
            if key not in seen:
                seen.add(key);pool.append(request)
    if original["request"] is None:
        checks.equal(pool,[],identity+"/decline only with no checked shot")
    else:
        matches = [r for r in pool if physical_request(r)==physical_request(original["request"])]
        checks.equal(len(matches),1,identity+"/current command preserved in candidate pool")
        first = matches[0]
        pool = [first]+[r for r in pool if r is not first]
    predictions = []
    for request in pool:
        forecast = ranker.predict(request)
        checks.require(isinstance(forecast,dict) and all(k in forecast for k in (
            "board_launch_m","board_velocity_m_s","table_contact_m","direct","table","predicted_route","score_m")),
            request["id"]+"/complete raw current forecast")
        probability = predict(checkpoint,request,forecast)["capture_probability"]
        checks.require(type(probability) in (float,int) and math.isfinite(probability) and 0<=probability<=1,
                       request["id"]+"/finite frozen capture probability")
        predictions.append(dict(id=request["id"],request_sha256=digest(request),
            physical_request_sha256=digest(physical_request(request)),adapter=request_mode(request),
            prediction=forecast,prediction_sha256=digest(forecast),
            feature_sha256=digest(feature(request,forecast)),capture_probability=probability))
    winner = max(range(len(predictions)),key=lambda i:predictions[i]["capture_probability"]) if predictions else None
    selected = pool[winner] if winner is not None else None
    choices = {}
    for method in METHODS:
        choice = copy.deepcopy(original)
        name = identity+"-"+method
        choice.update(id=name,method=method)
        if choice["request"] is not None:choice["request"].update(id=name,method=method)
        if method=="postik" and selected is not None:
            prediction = predictions[winner]["prediction"]
            score = prediction["score_m"]
            choice.update(request=dict(copy.deepcopy(selected),id=name,method=method,stratum=layout["stratum"]),
                intended_route=selected["intended_route"],prediction=copy.deepcopy(prediction),
                candidate_pool="current_checked_postik_reranked",
                predicted_flight_risk=type(score) not in (float,int) or not math.isfinite(score) or score<=0.)
        choices[method] = choice
    timing = selection["timing"]
    baseline,elapsed = current["request_wall_s"],timing["rerank_s"]
    checks.require(all(type(v) in (int,float) and math.isfinite(v) and v>=0 for v in (baseline,elapsed)),
                   identity+"/finite nonnegative measured shared time")
    expected = dict(version=SELECTION_VERSION,context_id=identity,source_result_sha256=digest(current),
        source_choice_sha256=digest(original),checkpoint_sha256=digest(checkpoint),layout_sha256=digest(layout),
        forecast_version=FORECAST_VERSION,candidate_count=len(pool),candidates=predictions,choices=choices,
        current_source_candidate_id=pool[0]["id"] if pool else None,
        selected_source_candidate_id=selected["id"] if selected else None,
        changed_choice=winner not in (None,0),preserved_current=winner in (None,0),
        selection_uses_native_outcomes=False,setup_shared=True,extra_setup_checks=0,
        timing=dict(shared_current_request_s=baseline,rerank_s=elapsed,
                    postik_shared_request_s=baseline+elapsed,scope=TIMING_SCOPE))
    checks.equal(selection,expected,identity+"/same pool, pre-release features, frozen inference and exact choices")
    return choices


def verify_slots(slots, plans, selections, layouts, repeats, checkpoint, ranker, checks, *, proof_root=None):
    checks.equal([(p["variant"],p["site"]["layout"]) for p in plans],
                 [("current",layout) for layout in layouts],"One shared current preparation per target")
    checks.equal([s["context_id"] for s in selections],[l["id"] for l in layouts],"Ordered complete selection receipts")
    expected = []
    for wrapper,selection in zip(plans,selections,strict=True):
        current = wrapper["site"]
        choices = verify_selection(selection,current,checkpoint,ranker,checks,proof_root=proof_root)
        for method in METHODS:
            choice = choices[method]
            for repeat in range(repeats):
                slot = copy.deepcopy(choice)
                name = f"{current['layout']['id']}-{method}-r{repeat:02d}"
                slot.update(id=name,source_method="current",repeat_index=repeat,
                    source_choice_sha256=digest(choice),source_request_sha256=digest(choice["request"]),
                    selection_version=SELECTION_VERSION,selection_sha256=digest(selection))
                if slot["request"] is not None:slot["request"]["id"]=name
                expected.append(slot)
    checks.equal(slots,expected,"Every release preserves exact prepared joints, paths and source proof bindings")
    checks.equal(len({s["id"] for s in slots}),len(slots),"Unique frozen slot IDs")


def verify_training(a, contract, checks):
    """Verify provenance and chosen checkpoint, without claiming fitting replay."""
    from .postik_ranker_data import verify_dataset
    from .postik_ranker_model import _validate_checkpoint
    from .neural_shot_model import _digest
    from .approach_comparison_study import lines
    from .corrected_grid import source_manifest
    verified = verify_dataset(a.data)
    training = read(a.output/"postik-training-manifest.json")
    checks.equal(training,read(a.fit_directory/"training-manifest.json"),"Frozen complete training provenance")
    checks.equal((contract["training_directory"],contract["data_directory"],training["dataset"],training["version"]),
        (str(a.fit_directory.resolve()),str(a.data.resolve()),str(a.data.resolve()),STUDY_VERSION),"Exact training paths/version")
    checks.equal(contract["training_manifest_sha256"],sha(a.fit_directory/"training-manifest.json"),"Training manifest bound before testing")
    checks.equal(training["dataset_verification"],verified,"Independent dataset label, clean-field and split verification")
    files = {p.name:sha(p) for p in a.data.iterdir() if p.is_file()}
    checks.equal(training["dataset_files"],files,"Complete unchanged training dataset inventory")
    checks.equal(training["source_sha256"],source_manifest(Path(__file__).resolve().parents[2]),"Fitting computational source frozen")
    checks.equal(training["source_sha256"],contract["source_sha256"],"Fitting and test computational source identical")
    for file,key,frozen in (("checkpoint.json","checkpoint_sha256","postik-checkpoint.json"),
                            ("fit.json","fit_sha256","postik-fit.json")):
        checks.equal((sha(a.fit_directory/file),sha(a.output/frozen)),(training[key],)*2,"Identical trained/frozen "+file)
    checkpoint,fit = read(a.output/"postik-checkpoint.json"),read(a.output/"postik-fit.json")
    _validate_checkpoint(checkpoint)
    checks.equal(fit["checkpoint"],checkpoint,"Fit report contains exact selected checkpoint")
    train,val = lines(a.data/"train.jsonl"),lines(a.data/"val.jsonl")
    checks.equal((checkpoint["training_sha256"],checkpoint["validation_sha256"]),(_digest(train),_digest(val)),"Model bound to exact train/validation rows")
    checks.equal((checkpoint["training_rows"],checkpoint["validation_rows"]),(len(train),len(val)),"Actual training row counts")
    positions = [{tuple(r["request"]["bucket_xy_m"]) for r in rows} for rows in (train,val)]
    checks.require(bool(train) and bool(val) and not positions[0]&positions[1],"Nonempty disjoint train and validation buckets")
    checks.equal((checkpoint["training_positions"],checkpoint["validation_positions"]),tuple(map(len,positions)),"Actual training target counts")
    checks.equal(training["training_positions_disjoint_from_validation"],True,"Split provenance explicit")
    history = fit["validation"]["history"]
    checks.equal([r["epoch"] for r in history],checkpoint["checkpoint_epochs"],"All prescribed fitted epochs reported")
    checks.require(bool(history) and all(type(r[k]) in (float,int) and math.isfinite(r[k]) and r[k]>=0
        for r in history for k in ("train_loss","train_brier","loss","brier")),"Finite fitted train/validation metrics")
    best = min(history,key=lambda r:r["loss"])
    checks.equal((checkpoint["epoch"],fit["validation"]["selected_epoch"],fit["validation"]["selected"]),
                 (best["epoch"],best["epoch"],best),"Only validation loss selects frozen epoch; earlier wins ties")
    identity = read(a.data/"manifest.json")["prediction_identity"]
    checks.equal((identity["version"],identity["forecast_implementation"]),
                 (FORECAST_VERSION,"intergrid_flight_ranker.FlightRanker.predict"),"Training uses current raw pre-release forecaster")
    checks.equal(identity["contract_sha256"],sha(a.source_study/"contract.json"),"Training forecasts use audited source scene/rule")
    return checkpoint


def verify_layouts(a,contract,archive,checks):
    from .intergrid_proposer_plan import sample_splits
    from .approach_comparison_study import lines
    layouts,provenance = archive["layouts"],archive["provenance"]
    checks.equal((contract["cohort"],provenance["kind"],provenance["seed"],provenance["minimum_separation_m"]),
                 ("fresh","fresh_disjoint_positions",SEED,.005),"Fresh5mm-separated evaluation protocol")
    prior = read(a.source_study/"layouts.json")
    checks.equal(provenance["geometry"],prior["provenance"]["geometry"],"Audited placement geometry unchanged")
    checks.equal(provenance["previous_layouts_sha256"],sha(a.source_study/"layouts.json"),"Previous tested targets bound")
    exclusions = set(map(tuple,provenance["excluded_coordinates_m"]))
    explicit = {tuple(l["bucket_xy_m"]) for l in prior["layouts"]}
    for path in (a.library/"all-positions.json",a.data/"all-positions.json",a.output/"all-positions.json"):
        explicit.update(map(tuple,read(path)))
    for split in ("train","val"):
        explicit.update(tuple(r["request"]["bucket_xy_m"]) for r in lines(a.data/(split+".jsonl")))
    checks.require(explicit<=exclusions,"All data, library and previous test targets excluded")
    checks.equal(set(provenance["history_files"]),{str(p.resolve()) for p in a.history_root},"Every requested historical root bound")
    checks.require(bool(provenance["history_files"]),"Nonempty history inventory")
    for root,bindings in provenance["history_files"].items():
        for name,checksum in bindings.items():
            path = (Path(__file__).resolve().parents[2]/name if name.startswith("baselines/")
                    else Path(root)/name.removeprefix("output/"))
            checks.equal(sha(path),checksum,"Historical input unchanged/"+name)
            checks.require(history_coordinates(path)<=exclusions,"Historical coordinates excluded/"+name)
    sampled = sample_splits(provenance["excluded_coordinates_m"],provenance["geometry"],read(a.parent_study/"grid.json"),seed=SEED,include_train=False)["test"]
    expected = [dict(l,id=f"postik-test-{i:02d}",context_id=f"postik-test-{i:02d}",split="test") for i,l in enumerate(sampled)]
    checks.equal(layouts,expected,"Fresh50 deterministic coordinates chosen before outcomes")
    checks.equal(len(layouts),50,"Exactly fifty unseen evaluation positions")
    checks.equal(provenance["layouts_sha256"],digest(layouts),"Exact layout content fingerprint")
    for i,layout in enumerate(layouts):
        checks.require(all(math.dist(layout["bucket_xy_m"],xy)>=.005 for xy in exclusions),layout["id"]+"/history disjoint")
        checks.require(all(math.dist(layout["bucket_xy_m"],other["bucket_xy_m"])>=.005 for other in layouts[:i]),layout["id"]+"/test disjoint")
    order = [l["id"] for l in layouts];random.Random(PROCESSING_SEED).shuffle(order)
    checks.equal((contract["processing_order"],contract["method_order"]),(order,{i:["current"] for i in order}),"One frozen current preparation order")
    return layouts


def verify_preparation(a):
    from .postik_ranker_study import frozen
    from .board_first_score import VERSION as SCORE_VERSION
    from .intergrid_flight_ranker import FlightRanker
    checks,study = Checks(),a.output
    contract = frozen(a)
    checks.equal(contract["version"],STUDY_VERSION,"Post-IK study contract")
    parent,original = verify_parent_binding(contract["source_parent"],checks,"Audited current source")
    checks.equal((parent,Path(contract["source_parent"]["audit"])),(a.source_study.resolve(),a.source_audit.resolve()),"Explicit source arguments")
    checks.equal((contract["methods"],contract["raw_methods"]),(list(METHODS),list(RAW_METHODS)),"Result methods share current proof source")
    checks.equal((contract["seed"],contract["processing_seed"],contract["planning_budget_s"],contract["workers"],contract["physics_substeps"],
        contract["training_performed"],contract["scoring_version"],contract["matched_controls"]),
        (SEED,PROCESSING_SEED,30.,1,64,True,SCORE_VERSION,18),"Frozen CPU budget, native64 and board-first v4 scoring")
    checks.equal(SCORE_VERSION,"sircus-board-first-native-capture-v4","All later-contact routes remain permitted")
    checks.equal((contract["test_positions"],contract["attempts_per_method_per_position"],contract["max_native_releases"]),(50,1,118),"Paired one-drop test with eighteen controls")
    checks.equal(contract["native_execution"],dict(version=NATIVE_SCHEDULE_VERSION,batch_size=32,method_order=list(METHODS),
        source_order=list(RAW_METHODS),adapter_order=["reference","direct_first"]),"Exact native execution contract")
    for key in ("identity","scene","flight_ranking","current_planner_binding","approach_planner_version","approach_planner",
        "parent","neural_parent","expanded_parent","library_path","library_summary_sha256","library_manifest_sha256",
        "reference_path_s","early_score_m","gpu_cap_s"):
        checks.equal(contract[key],original[key],"Unchanged current source configuration/"+key)
    for name,checksum in original["frozen_inputs"].items():
        if name!="layouts.json":checks.equal(sha(study/name),checksum,"Exact inherited frozen input/"+name)
    checks.equal(set(contract["frozen_inputs"]),set(original["frozen_inputs"])|{
        "postik-checkpoint.json","postik-fit.json","postik-training-manifest.json"},"Only declared model artifacts added to copied inputs")
    checkpoint = verify_training(a,contract,checks)
    layouts = verify_layouts(a,contract,read(study/"layouts.json"),checks)
    manifest = inventory(study)
    started = read(study/"preparation-started.json")
    checks.equal(started["contract_sha256"],sha(study/"contract.json"),"Preparation starts after full contract freeze")
    checks.equal(started["layouts_sha256"],sha(study/"layouts.json"),"Preparation binds exact test positions")
    checks.equal(started["frozen_inputs"],contract["frozen_inputs"],"Preparation binds data and model artifacts")
    plans = verify_plans(study,layouts,dict(contract,methods=["current"]),a.assets,
        read(study/"training-prior.json"),read(study/"setup-home.json"),manifest,checks,variants=("current",))
    selections = read(study/"selection.json")
    checks.equal({p.stem for p in (study/"selection").glob("*.json")},{l["id"] for l in layouts},"Exact selection receipt inventory")
    for row in selections:checks.equal(row,read(study/"selection"/(row["context_id"]+".json")),row["context_id"]+"/complete receipt")
    ranker = FlightRanker(contract["scene"],read(study/"calibration.json")["score_config"],a.assets,contract["flight_ranking"]["rule"])
    choices = read(study/"choices.json")
    verify_slots(choices["slots"],plans,selections,layouts,1,checkpoint,ranker,checks,proof_root=study/"native-current")
    verify_admission_proofs(study,choices["slots"],checks)
    checks.equal(read(study/"native-schedule.json"),expected_schedule(contract,choices["slots"]),"Exact independent native schedule")
    required = set(contract["frozen_inputs"])|{"contract.json","plans.json","selection.json","preparation-started.json","admission-proof-bindings.json","native-schedule.json"}
    checks.require(required<=set(choices["bindings"]),"Model/data/commands/proofs frozen before any evaluation")
    for name,checksum in choices["bindings"].items():checks.equal(sha(contained(study,name)),checksum,"Frozen preparation bytes/"+name)
    report = read(study/"report.json")
    checks.equal((report["training"]["performed"],report["live_default_changed"]),(True,False),"Training reported without live planner promotion")
    return checks,contract,report,manifest,layouts,plans,choices,selections


def preflight(a):
    checks,contract,report,manifest,layouts,plans,choices,selections = verify_preparation(a)
    checks.equal((report["status"],report["phase"]),("running","prepared"),"Complete CPU preparation")
    for name in ("native-started.json","rows.jsonl","timing.jsonl","evidence-manifest.json"):
        checks.require(not(a.output/name).exists(),"No evaluation before audit/"+name)
    checks.require(not list(a.output.rglob("*.npz")),"No uncounted preflight native drops")
    checks.equal(set(manifest)-{"choices.json"},set(choices["bindings"]),"Every preparation file frozen")
    return dict(version=VERSION,study_version=STUDY_VERSION,cohort="fresh",stage="preflight",status="passed",
        checks_count=checks.count,contract_sha256=sha(a.output/"contract.json"),choices_sha256=sha(a.output/"choices.json"),
        preparation_manifest_sha256=digest(manifest),frozen_before_test=True,
        planned_releases=sum(s["request"] is not None for s in choices["slots"]),
        checkpoint_sha256={m:sha(a.output/(m+"-checkpoint.json")) for m in METHODS},
        training_verification="Frozen provenance, dataset labels/splits and checkpoint bindings checked; fitting not independently rerun")


def require_preflight(a):
    path = a.preflight_output
    if path is None or not path.is_file() or path.resolve().is_relative_to(a.output.resolve()):
        raise ValueError("Require separate preflight receipt outside immutable study")
    receipt,choices = read(path),read(a.output/"choices.json")
    bindings = dict(choices["bindings"],**{"choices.json":sha(a.output/"choices.json")})
    if (receipt.get("version")!=VERSION or receipt.get("stage")!="preflight" or receipt.get("status")!="passed"
        or receipt.get("frozen_before_test") is not True or receipt.get("checks_count",0)<=0
        or receipt.get("contract_sha256")!=sha(a.output/"contract.json")
        or receipt.get("choices_sha256")!=sha(a.output/"choices.json")
        or receipt.get("preparation_manifest_sha256")!=digest(bindings)
        or receipt.get("checkpoint_sha256")!={m:sha(a.output/(m+"-checkpoint.json")) for m in METHODS}):
        raise ValueError("Preflight does not bind this exact frozen preparation")
    for name,checksum in bindings.items():
        if sha(contained(a.output,name))!=checksum:raise ValueError("Preflight evidence changed: "+name)
    return receipt


def independent_summary(layouts,slots,rows,plans,selections):
    observed = {r["id"]:r for r in rows if r["adapter_directory"]!="native-controls"}
    selected = {s["id"] for s in slots if s["request"] is not None}
    if len(observed)!=sum(r["adapter_directory"]!="native-controls" for r in rows) or set(observed)!=selected:
        raise ValueError("Independent accounting requires exactly frozen releases")
    if len(slots)!=2*len(layouts) or {(s["context_id"],s["method"]) for s in slots}!={(l["id"],m) for l in layouts for m in METHODS}:
        raise ValueError("Exactly one counted attempt per method per position")
    if len(selections)!=len(layouts) or {s["context_id"] for s in selections}!={l["id"] for l in layouts}:
        raise ValueError("Exactly one shared timing receipt per target")
    methods,positions,paired = {},[],dict(both=0,current_only=0,postik_only=0,neither=0)
    for method in METHODS:
        own = [s for s in slots if s["method"]==method]
        native = [observed[s["id"]] for s in own if s["request"] is not None]
        captures = sum(r["board_first_score"]["route_success"] for r in native)
        invalid = sum(r["board_first_score"]["invalid_physics"] for r in native)
        times = [s["timing"]["shared_current_request_s" if method=="current" else "postik_shared_request_s"] for s in selections]
        methods[method] = dict(positions=len(layouts),captures=captures,releases=len(native),setup_rejections=len(own)-len(native),
            flight_misses=len(native)-captures-invalid,invalid_physics=invalid,capture_rate=captures/len(own),
            mean_request_s=mean(times),median_request_s=median(times),p90_request_s=sorted(times)[math.ceil(.9*len(times))-1],max_request_s=max(times))
    for layout in layouts:
        captures = {m:False for m in METHODS}
        for slot in slots:
            if slot["context_id"]==layout["id"] and slot["request"] is not None:
                captures[slot["method"]]=observed[slot["id"]]["board_first_score"]["route_success"]
        left,right=(captures[m] for m in METHODS)
        paired["both" if left and right else "current_only" if left else "postik_only" if right else "neither"]+=1
        positions.append(dict(id=layout["id"],bucket_xy_m=layout["bucket_xy_m"],captures=captures))
    return dict(methods=methods,positions=positions,paired=paired,
        timing_scope="Shared current preparation plus incremental reranking; not independent end-to-end measurements",
        mean_rerank_s=mean(s["timing"]["rerank_s"] for s in selections),
        changed_choices=sum(s["selected_source_candidate_id"]!=s["current_source_candidate_id"] for s in selections),
        admitted_pool_sizes=[len(s["candidates"]) for s in selections])


def audit(a):
    checks,contract,report,actual,layouts,plans,choices,selections = verify_preparation(a)
    study = a.output
    checks.equal((report["status"],report["phase"]),("completed","completed"),"Completed native experiment")
    checks.equal(read(study/"evidence-manifest.json"),actual,"Every saved evidence byte authenticated")
    checks.equal(report["evidence_manifest_sha256"],sha(study/"evidence-manifest.json"),"Report binds final inventory")
    require_preflight(a)
    rows = verify_native(a,checks,contract,report,choices)
    checks.equal(read(study/"native-started.json")["preflight_sha256"],sha(a.preflight_output),"Native run followed exact preflight")
    comparison = independent_summary(layouts,choices["slots"],rows,plans,selections)
    checks.equal(report["comparison"],comparison,"Independent full first-drop accounting, including declined setups")
    checks.equal(report["progress"]["completed_releases"],sum(s["request"] is not None for s in choices["slots"]),"Reported native drops exclude controls")
    return dict(version=VERSION,study_version=STUDY_VERSION,cohort="fresh",stage="audit",status="passed",
        checks_count=checks.count,frozen_before_test=True,report_sha256=sha(study/"report.json"),
        evidence_manifest_sha256=sha(study/"evidence-manifest.json"),contract_sha256=sha(study/"contract.json"),
        choices_sha256=sha(study/"choices.json"),selection_sha256=sha(study/"selection.json"),
        checkpoint_sha256={m:sha(study/(m+"-checkpoint.json")) for m in METHODS},
        preflight_sha256=sha(a.preflight_output),native_started_sha256=sha(study/"native-started.json"),comparison=comparison,
        scope="Independent candidate/proof reconstruction, pre-release forecast and frozen-model inference, fresh-target isolation and every native64 trace rescored; fitting and simulation not rerun")
