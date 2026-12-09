"""Read-only independent audit of confirmed seeds, frozen choices and native captures."""
from __future__ import annotations

from collections import defaultdict
import copy
import math
import random
from pathlib import Path

import numpy as np

from .benchmark_verify import Checks, contained, digest, read, sha

VERSION = "sircus-confirmed-seed-independent-audit-v1"


def verify_initial_trace(row, arrays, column, checks):
    checks.equal(arrays["position_m"][0,column].tolist(),row["native_initial_ball_center_m"],
                 row["id"]+"/exact observed time-zero ball association")
    checks.numeric(arrays["position_m"][0,column],row["release_ball_center_m"],
                   row["id"]+"/time-zero ball matches commanded release",tolerance=1e-6)
    # The frozen drop behavior releases from rest. No initial velocity is
    # supplied by these requests; audit the recorded vector rather than assume.
    checks.equal(arrays["velocity_m_s"][0,column].tolist(),[0.,0.,0.],
                 row["id"]+"/recorded release from rest")


def independent_menu(layout, base_library, source_checkpoint, seeds, binding):
    """Rebuild the added transfer menu without calling its producer implementation."""
    from .neural_shot_plan import menu
    from .expanded_actions import WIDE_BOUNDS
    baseline = copy.deepcopy(menu(layout, base_library, source_checkpoint))
    def identity(row):
        return digest(dict(values=row["values"], heading=row["board_heading_offset_deg"] % 360,
            twist=row["board_twist_deg"] % 360, q10=row.get("seed_q10"), q14=row.get("seed_q14")))
    seen = {identity(row) for row in baseline}
    target, groups = layout["bucket_xy_m"], defaultdict(list)
    for seed in seeds:
        groups[tuple(seed["bucket_xy_m"])].append(seed)
    positions = sorted(groups, key=lambda xy:(math.dist(xy,target),xy))
    for group in groups.values():
        group.sort(key=lambda r:r["id"])
    ordered = [groups[xy][i] for i in range(max(map(len,groups.values())))
               for xy in positions if i < len(groups[xy])]
    result, added = list(baseline), 0
    phase = "test" if layout["split"] == "test" else "train"
    for fraction in (0.,1.,.5):
        for seed in ordered:
            values = list(seed["values"])
            for i in (0,1):
                values[i] += fraction*(target[i]-seed["bucket_xy_m"][i])
            if (any(not lo <= v <= hi for v,lo,hi in zip(values,WIDE_BOUNDS["low"],WIDE_BOUNDS["high"],strict=True))
                    or math.dist(values[:2],target) <= .12):
                continue
            proposal = dict(id=f"{layout['id']}-confirmed-seed-menu-{added:03d}",context_id=layout["id"],
                dataset_split=layout["split"], bucket_xy_m=list(target), values=values,
                board_heading_offset_deg=seed["board_heading_offset_deg"],board_twist_deg=seed["board_twist_deg"],
                seed_q10=list(seed["seed_q10"]),seed_q14=list(seed["seed_q14"]),
                intended_route=seed["intended_route"],phase=phase,role=phase,method="confirmed_library",
                group=f"confirmed_translation_{fraction:g}",transfer_fraction=fraction,training_recipe_id=seed["id"],
                training_bucket_xy_m=list(seed["bucket_xy_m"]),training_distance_m=math.dist(target,seed["bucket_xy_m"]),
                source_observed_route=list(seed["observed_routes"]),source_setting_key=seed["source_setting_key"],
                source_command_sha256=seed["source_command_sha256"],source_binding_sha256=digest(binding))
            token = identity(proposal)
            if token not in seen:
                result.append(proposal); seen.add(token); added += 1
    return result


class _SwitchClockChecks:
    """Allow timestamp-subtraction roundoff only for the declared event budgets.

    Saved receipts and their hashes remain exact. The 1 ns numeric tolerance is
    limited to this one two-duration tuple; the outcome-use flag stays boolean
    False. It does not extend the actual deadline or any planner allowance.
    """
    _LABEL = "/one original decision clock and outcome-blind trigger"

    def __init__(self, checks):
        self._checks = checks

    def __getattr__(self, name):
        return getattr(self._checks, name)

    def equal(self, actual, expected, label):
        if not label.endswith(self._LABEL):
            return self._checks.equal(actual, expected, label)
        checks = self._checks
        checks.require(type(actual) is tuple and type(expected) is tuple
                       and len(actual) == len(expected) == 3, label+"/exact event-budget schema")
        checks.require(all(type(value) in (int, float) for value in actual[:2]+expected[:2]),
                       label+"/numeric duration fields")
        checks.numeric(actual[:2], expected[:2], label+"/duration roundoff only", tolerance=1e-9)
        checks.require(type(actual[2]) is bool and actual[2] is False and expected[2] is False,
                       label+"/exact outcome-blind boolean")


def verify_plans(study, layouts, spec, assets, prior, home, manifest, checks, *, artifact_root=None, variants=("current", "expanded")):
    """Rebuild finite menus, checked prefixes, full proof bindings and choices."""
    from .clearance_expansion_plan import _empty, branch_proposals, needs_expansion
    from .intergrid_candidate_replay_plan import command_key
    from .intergrid_flight_ranker import FlightRanker
    from .direct_path_first_audit import audit_preparation, audit_branches, verify_workers
    from .fast_planning_audit import verify_deadline, verify_early_rule
    from .stalled_reference_audit import verify_switch
    from .intergrid_library_plan import libraries
    from .neural_shot_model import order
    from .neural_shot_plan import CHECK_BATCH, CHECK_LIMIT, _choice, menu

    artifact_root = study if artifact_root is None else artifact_root
    wrappers = read(artifact_root / "plans.json")
    expected = [(layout, method) for layout in layouts for method in variants]
    checks.equal([(item["site"]["layout"], item["variant"]) for item in wrappers], expected,
                 "Exact ordered preparation for every placement and both variants")
    checks.require(all(set(item) == {"variant", "site"} for item in wrappers), "Exact outer wrapper schema")
    checks.require(all(item["site"]["method"] == "warm_early" for item in wrappers),
                   "Original warm_early inner identity retained without rewriting receipts")
    raw = read(study / "shot-library-rows.json")
    libs = libraries(raw["original"], raw["additions"])
    source_checkpoint = read(study/"route-models.json")
    checkpoints = {m:read(study/"current-checkpoint.json") for m in variants}
    seeds = read(study/"confirmed-seeds.json")
    seed_binding = read(study/"confirmed-source-binding.json")
    rankers = {m:FlightRanker(spec["scene"],read(study/"calibration.json")["score_config"],
                            assets,spec["flight_ranking"]["rule"]) for m in variants}
    for ranker in rankers.values():
        implementation, predictions = ranker.predict, {}
        def independent_prediction(request, implementation=implementation, predictions=predictions):
            key = command_key(request)
            if key not in predictions:predictions[key] = implementation(request)
            return predictions[key]
        ranker.predict = independent_prediction
    for method in variants:
        checks.equal({path.stem for path in (artifact_root / "preparation" / method).glob("*.json")},
                     {layout["id"] for layout in layouts}, method + "/exact preparation file inventory")
    for wrapper in wrappers:
        site = wrapper["site"]
        layout, method, plan = site["layout"], wrapper["variant"], site["plan"]
        identity = layout["id"] + "/" + method
        directory = artifact_root / ("native-" + method)
        checks.equal(site, read(artifact_root / "preparation" / method / (layout["id"] + ".json")),
                     identity + "/assembled plan retains exact per-job receipt")
        prefix = artifact_root.relative_to(study).as_posix()
        own_manifest = manifest if prefix == "." else {
            name[len(prefix) + 1:]: value for name, value in manifest.items() if name.startswith(prefix + "/")}
        snapshots = verify_deadline(site, directory, own_manifest, checks, spec["planning_budget_s"])
        ranker = rankers[method]
        proposals = (menu(layout, libs, source_checkpoint) if method == "current" else
                     independent_menu(layout, libs, source_checkpoint, seeds, seed_binding))
        ordered = order(checkpoints[method], proposals)
        verify_switch(site=site, snapshots=snapshots, directory=directory, manifest=own_manifest,
                      checks=_SwitchClockChecks(checks), spec=spec, variant="hybrid", expected_menu=proposals, expected_order=ordered)
        checks.equal(set(plan), {"base", "fallback", "neural", "branches"}, identity + "/exact preparation stages")
        if not snapshots:
            verify_early_rule(site, snapshots, checks, spec["early_score_m"])
            continue
        resolutions = {}
        for stage in ("base", "fallback", "neural"):
            audit_preparation(plan[stage], layout, "test", directory, prior, home, resolutions, checks)
        # Check each accepted publication, not a command chosen after observing
        # a simulated outcome. Full endpoint proofs need only be checked once.
        for snapshot in snapshots:
            p, generated = snapshot["plan"], snapshot["generated"]
            for stage in p:
                # Every earlier publication is an immutable prefix of the final
                # accepted complete evidence; late candidate files do not enter it.
                for key in ("proposals", "admitted", "records"):
                    checks.equal(plan[stage][key][:len(p[stage][key])], p[stage][key],
                                 identity + "/immutable complete stage prefix " + stage + "/" + key)
            completed = [row["id"] for stage in ("base", "fallback", "neural", "branches")
                         for row in p[stage]["proposals"]]
            checks.equal(snapshot["completed_proposal_ids"], completed, identity + "/only complete candidates count")
            checks.require(set(generated) <= {"menu", "neural", "branches"}, identity + "/learned menu stages only")
            checks.equal(generated["menu"], proposals, identity + "/frozen pre-IK proposal menu")
            checks.equal(snapshot["ranked_proposal_ids"], [row["id"] for row in ordered],
                         identity + "/frozen checkpoint orders proposals before IK")
            checked = p["neural"]["proposals"]
            checks.require(len(checked) <= min(CHECK_LIMIT, len(ordered)), identity + "/bounded learned prefix")
            checks.equal(checked, ordered[:len(checked)], identity + "/no skipped candidate or hidden full-menu search")
            generated_neural = generated.get("neural", [])
            checks.equal(generated_neural, ordered[:len(generated_neural)], identity + "/generated checked prefix")
            checks.require(len(checked) <= len(generated_neural) <= min(CHECK_LIMIT, len(ordered))
                           and len(generated_neural) - len(checked) < CHECK_BATCH,
                           identity + "/only current bounded candidate batch may be incomplete")
            checks.require(not any(p[stage][key] for stage in ("base", "fallback") for key in p[stage]),
                           identity + "/learned planner does not borrow baseline admissions")
            for stop in range(CHECK_BATCH, len(checked), CHECK_BATCH):
                ids = {row["id"] for row in checked[:stop]}
                prefix = [row for row in p["neural"]["admitted"] if row["proposal_id"] in ids]
                checks.require(needs_expansion(_choice(layout, prefix, ranker, stop, snapshot["ranked_proposal_ids"])),
                               identity + "/more checks only after nonpositive predicted clearance")
            if "branches" in generated:
                checks.equal(len(checked), min(CHECK_LIMIT, len(ordered)),
                             identity + "/joint alternatives follow exhausted neural budget")
                initial = _choice(layout, p["neural"]["admitted"], ranker, len(checked), snapshot["ranked_proposal_ids"])
                checks.require(needs_expansion(initial) and bool(p["neural"]["admitted"]),
                               identity + "/alternative joints require an admitted poor-clearance shot")
                branch_plan = dict(base=p["neural"], fallback=_empty(), expansion=_empty(), branches=_empty())
                branches = branch_proposals(layout, branch_plan, ranker)
                checks.equal(generated["branches"], branches, identity + "/frozen alternative-arm menu")
                checks.equal(p["branches"]["proposals"], branches[:len(p["branches"]["proposals"])],
                             identity + "/only prefix of alternative-arm checks")
            else:
                checks.require(not any(p["branches"].values()), identity + "/no undeclared alternative arm checks")
            admitted = list({command_key(row): row for stage in ("neural", "branches")
                             for row in p[stage]["admitted"]}.values())
            choice = _choice(layout, admitted, ranker, len(checked), snapshot["ranked_proposal_ids"])
            choice = copy.deepcopy(choice)
            identifier = layout["id"] + "-" + site["method"]
            choice.update(id=identifier, method=site["method"])
            if choice["request"] is not None:
                choice["request"].update(id=identifier, method=site["method"])
            choice["predicted_flight_risk"] = needs_expansion(choice)
            checks.equal(snapshot["choice"], choice, identity + "/pre-deadline command independently reconstructed")
            if snapshot["active_stage"] == "finished":
                limit = min(CHECK_LIMIT, len(ordered))
                checks.require(len(checked) == limit or (len(checked) > 0 and len(checked) % CHECK_BATCH == 0),
                               identity + "/normal stop follows completed batch")
                initial = _choice(layout, p["neural"]["admitted"], ranker, len(checked), snapshot["ranked_proposal_ids"])
                checks.require(len(checked) == limit or not needs_expansion(initial),
                               identity + "/normal stop needs positive clearance or exhausted candidates")
                if needs_expansion(initial) and p["neural"]["admitted"]:
                    checks.require("branches" in generated, identity + "/required alternative joints considered")
                    checks.equal(p["branches"]["proposals"], generated["branches"],
                                 identity + "/normal completion finishes joint alternatives")
        verify_early_rule(site, snapshots, checks, spec["early_score_m"])
        audit_branches(plan["branches"], layout, {row["id"]: row for row in plan["neural"]["admitted"]},
                           directory, prior, home, resolutions, checks)
    worker_spec = spec
    if artifact_root != study:
        order = [layout["id"] for layout in layouts]
        random.Random(spec["processing_seed"]).shuffle(order)
        worker_spec = dict(spec, processing_order=order)
    verify_workers(wrappers, layouts, worker_spec, checks, variants=variants)
    return wrappers


def inventory(study):
    return {str(p.relative_to(study)):sha(p) for p in sorted(study.rglob("*"))
            if p.is_file() and p.name not in {"report.json", "evidence-manifest.json"}}


def history_coordinates(path):
    """Re-read every inventoried coordinate source, including packet-only requests."""
    from .table_training_contract import _coordinates
    import json
    points = set()
    with path.open() as stream:
        payloads = (json.loads(line) for line in stream if line.strip()) if path.suffix == ".jsonl" else [json.load(stream)]
        for payload in payloads:
            _coordinates(payload, points, coordinate_list="exclusion" in path.name)
            if isinstance(payload, dict):
                for splits in (payload, payload.get("splits"), payload.get("future_splits")):
                    if isinstance(splits, dict):
                        for role in ("train", "validation", "test"):
                            _coordinates(splits.get(role), points, coordinate_list=True)
    return points


def qualified(row):
    """Observed version-4 capture; route labels or prediction scores are not evidence."""
    score = row.get("board_first_score", {})
    return (row.get("native_release") is True and row.get("invalid_physics") is False
            and score.get("invalid_physics") is False and score.get("route_success") is True
            and score.get("scoring_version") == "sircus-board-first-native-capture-v4")


def seed_groups(plan, rows, checks):
    """Derive the 16 preserved and six newly confirmed settings from raw records."""
    checks.equal(len({r["id"] for r in rows}), len(rows), "Unique historical observations")
    searches = [r for r in rows if r.get("variant") == "search"]
    candidates = {r["id"]:r for case in plan["cases"] for r in case["candidates"]}
    checks.equal(len({r["candidate_id"] for r in searches}), len(searches),
                 "One historical discovery drop per setting")
    checks.equal({r["candidate_id"] for r in searches}, set(candidates),
                 "All historical search settings represented")
    groups = []
    for case in plan["preservation"]:
        request = case["original"]
        repeats = sorted((r for r in rows if r.get("context_id") == case["id"]
                          and r.get("variant") == "preserve"), key=lambda r:r["repeat"])
        checks.equal([r["repeat"] for r in repeats], [0, 1, 2],
                     request["id"]+"/three unchanged preservation releases")
        checks.require(all(r.get("candidate_id") == request["id"] for r in repeats),
                       request["id"]+"/exact preservation candidate identity")
        checks.require(all(qualified(r) for r in repeats), request["id"]+"/all preservation captures")
        groups.append((request, "preserve", repeats, None))
    winners = {r["candidate_id"] for r in searches if qualified(r)}
    repeats = [r for r in rows if r.get("variant") == "repeat"]
    checks.equal({r["candidate_id"] for r in repeats}, winners,
                 "Exactly the discovery captures were confirmed")
    for initial in searches:
        identity = initial["candidate_id"]
        if identity not in winners:
            continue
        group = sorted((r for r in repeats if r["candidate_id"] == identity), key=lambda r:r["repeat"])
        checks.equal([r["repeat"] for r in group], [1, 2, 3], identity+"/three fresh confirmations")
        if all(qualified(r) for r in group):
            groups.append((candidates[identity], "repeat", group, initial))
    checks.equal((sum(g[1] == "preserve" for g in groups), sum(g[1] == "repeat" for g in groups)),
                 (16, 6), "Exactly 16 preserved and six newly confirmed shot settings")
    checks.equal(len({g[0]["id"] for g in groups}), 22, "Distinct source command identities")
    return sorted(groups, key=lambda g:g[0]["id"])


def verify_frozen_models(study, neural_study, checks):
    """Library expansion must not quietly refit or replace either learned model."""
    from .neural_shot_model import _validate_checkpoint, _digest
    source = neural_study/"neural-checkpoint.json"
    path = study/"current-checkpoint.json"
    checks.equal(sha(path), sha(source), "Both lanes share byte-identical current selector weights")
    checkpoint = read(path)
    _validate_checkpoint(checkpoint)
    checks.equal(checkpoint["fingerprint"],
                 _digest({k:v for k,v in checkpoint.items() if k != "fingerprint"}),
                 "Valid unchanged weight fingerprint")
    checks.require(not (study/"expanded-checkpoint.json").exists(), "No second per-method checkpoint")
    for name in ("shot-library-rows.json", "route-models.json", "route-history.json"):
        checks.equal(sha(study/name), sha(neural_study/name), "Unchanged baseline data/model/"+name)
    for name in ("fit.json", "train-dataset.jsonl", "validation-dataset.jsonl"):
        checks.require(not (study/name).exists(), "No new fitting artifact/"+name)


def verify_seed_metadata(seed, request, variant, repeats, initial, checks):
    """Prove normalization preserved the full source command and each observed repeat."""
    label = seed["id"]
    key = digest({k:request[k] for k in ("bucket_xy_m", "values", "board_heading_offset_deg",
                                       "board_twist_deg", "selected_q10", "selected_q14")})
    checks.equal((seed["source_scope"], seed["repeat_captures"], seed["repeat_completed"]),
                 ("development", 3, 3), label+"/development-only confirmed evidence")
    checks.equal(seed["source_request"], request, label+"/full immutable source command")
    checks.equal(seed["source_request_id"], request["id"], label+"/source command identity")
    checks.equal(seed["source_command_sha256"],
                 digest({k:v for k,v in request.items() if k not in {"id", "method", "stratum"}}),
                 label+"/command fingerprint excluding only choice wrapper metadata")
    checks.equal(seed["source_setting_key"], key, label+"/physical setting fingerprint")
    checks.equal(seed["source_variant"], variant, label+"/preserved versus new provenance")
    checks.equal(seed["source_repeat_ids"], [r["id"] for r in repeats], label+"/three repeat identities")
    checks.equal(seed["source_repeat_sha256"], [digest(r) for r in repeats], label+"/three complete observation fingerprints")
    checks.equal(seed["source_directory"], repeats[0]["adapter_directory"], label+"/exact native proof namespace")
    checks.require(all(r["adapter_directory"] == seed["source_directory"] for r in repeats),
                   label+"/repeats share frozen proof namespace")
    for k in ("bucket_xy_m", "values", "board_heading_offset_deg", "board_twist_deg"):
        checks.equal(seed[k], request[k], label+"/exact reusable "+k)
    for k in ("q10", "q14"):
        checks.equal(seed["seed_"+k], request["selected_"+k], label+"/exact reusable joint hint")
    checks.equal(seed["intended_route"], request.get("intended_route", "direct"), label+"/unmodified intended route")
    checks.equal(seed["observed_routes"], [r["board_first_score"]["route_class"] for r in repeats],
                 label+"/observed routes remain separate from intent")
    if initial is not None:
        checks.equal(seed["source_initial_row_id"], initial["id"], label+"/discovery identity")
        checks.equal(seed["source_initial_row_sha256"], digest(initial), label+"/full discovery fingerprint")
    else:
        checks.require(seed["source_initial_row_id"] is None and seed["source_initial_row_sha256"] is None,
                       label+"/preserved settings do not invent discovery records")


def verify_seed_evidence(study, audit_path, seeds, binding, checks):
    """Reconstruct provenance independently and rescore every contributing native trace."""
    from .nearby_transfer_audit import load_source, check_source_trace
    from .placement_aim_audit import all_slots
    from .board_pose_recovery_audit import exact_repeat
    from .direct_path_first_audit import verify_heading
    from . import board_first_score_oracle as revised
    from . import table_assisted_score_oracle as historical
    from .table_assisted_env import _same
    files = ("preparation.json", "source-bank.json", "slots.json", "repeat-slots.json", "rows.jsonl",
             "calibration.json", "training-prior.json", "setup-home.json")
    source = load_source(study, audit_path, "sircus-placement-aim-study-v1", files, checks)
    checks.equal(source["receipt"]["version"], "sircus-placement-aim-independent-audit-v1",
                 "Correct independent source auditor")
    checks.equal(source["receipt"]["contract_sha256"], sha(study/"contract.json"), "Source audit binds contract")
    checks.equal(source["receipt"]["plan_sha256"], sha(study/"preparation.json"), "Source audit binds exact preparation")
    for name, checksum in source["manifest"].items():
        checks.equal(sha(contained(study, name)), checksum, "Complete unchanged source evidence/"+name)
    plan = read(study/"preparation.json")
    groups = seed_groups(plan, source["rows"], checks)
    winners = {r["candidate_id"] for r in source["rows"] if r.get("variant") == "search" and qualified(r)}
    checks.equal(read(study/"slots.json"), all_slots(plan), "Source exact original native schedule")
    checks.equal(read(study/"repeat-slots.json"), all_slots(plan, confirmations=True, eligible=winners),
                 "Source exact confirmation schedule")
    checks.equal([s["id"] for s in seeds], ["placement-aim:"+g[0]["id"] for g in groups],
                 "Every and only confirmed setting, in deterministic source order")
    arrays_by_file, resolutions, physical_keys = {}, defaultdict(dict), set()
    calibration = read(study/"calibration.json")["score_config"]
    prior, home = read(study/"training-prior.json"), read(study/"setup-home.json")
    for seed, (request, variant, repeats, initial) in zip(seeds, groups, strict=True):
        label = seed["id"]
        key = digest({k:request[k] for k in ("bucket_xy_m", "values", "board_heading_offset_deg",
                                           "board_twist_deg", "selected_q10", "selected_q14")})
        checks.require(key not in physical_keys, label+"/physically distinct source setting")
        physical_keys.add(key)
        verify_seed_metadata(seed, request, variant, repeats, initial, checks)
        for row in ([initial] if initial is not None else []) + repeats:
            check_source_trace(source, request, row, checks)
            packet = read(contained(study, row["request_packet"]))
            command = [r for r in packet["rows"] if r["id"] == row["id"]]
            checks.equal(len(command), 1, row["id"]+"/one exact source release command")
            exact_repeat(request, command[0], checks, row["id"])
            checks.equal((row["native_release"], row["action_substituted"], row["board_first_scalar_audit_passed"]),
                         (True, False, True), row["id"]+"/actual unchanged audited native release")
            directory = study/row["adapter_directory"]
            verify_heading(row, request, directory, source["spec"]["scene"], home, prior,
                           resolutions[str(directory)], checks)
            path = contained(directory, row["native_cache_file"])
            if path not in arrays_by_file:
                with np.load(path, allow_pickle=False) as archive:
                    arrays_by_file[path] = {k:archive[k] for k in archive.files}
            arrays = arrays_by_file[path]
            column = row["native_cache_row"]
            checks.require(type(column) is int and 0 <= column < len(arrays["record_ids"]), row["id"]+"/valid trace column")
            checks.equal(str(arrays["record_ids"][column]), row["id"], row["id"]+"/exact recorded trajectory identity")
            verify_initial_trace(row, arrays, column, checks)
            trace = {k:arrays[k][:,column] for k in ("position_m", "velocity_m_s", "forces_N")}
            for k in ("time_s", "dt_s"):
                if k in arrays:trace[k] = arrays[k]
            if "contact_distance_m" in arrays:trace["contact_distance_m"] = arrays["contact_distance_m"][:,column]
            args = source["spec"]["scene"], row["bucket_xy_m"], row["board_normal"], calibration, trace
            verify_historical_observation(row, historical.score_trace(*args), checks)
            measured = revised.score_trace(*args)
            _same(row["board_first_score"], measured, row["id"]+"/independent historical native-v4 rescore")
            checks.count += len(measured)
            checks.require(measured["route_success"] is True and measured["invalid_physics"] is False,
                           row["id"]+"/native trajectory actually meets capture definition")
    names = ("report.json", "contract.json", "evidence-manifest.json", "preparation.json",
             "source-bank.json", "slots.json", "repeat-slots.json", "rows.jsonl",
             "calibration.json", "training-prior.json", "setup-home.json")
    expected_binding = dict(version="sircus-confirmed-seed-source-binding-v1",
        source_version="sircus-placement-aim-study-v1", physics_substeps=64,
        scene_sha256=digest(source["spec"]["scene"]), scene_identity_sha256=digest(source["spec"]["identity"]),
        contract_fingerprint=source["spec"]["fingerprint"], files={name:sha(study/name) for name in names},
        audit_sha256=sha(audit_path),seeds_sha256=digest(seeds),seed_count=22,preserved_count=16,new_count=6)
    checks.equal(binding, expected_binding, "Exact independently reconstructed confirmed-source binding")
    return source


def verify_preparation(a):
    from .confirmed_seed_study import (METHODS, POSITIONS, VERSION as STUDY_VERSION,
        frozen, lines, source_inputs, current_planner_binding, COPIED,
        SEED, PROCESSING_SEED, schedule, native_schedule, NATIVE_BATCH_SIZE, NATIVE_ADAPTERS, NATIVE_SCHEDULE_VERSION)
    from .intergrid_proposer_plan import sample_splits
    from .board_first_score import VERSION as score_version
    from .confirmed_seed_plan import description
    from .table_training_contract import _coordinates
    checks, study = Checks(), a.output
    contract = frozen(a)
    source_inputs(a)
    checks.equal(contract["training_performed"], False, "No fitting in this study")
    checks.equal(contract["live_default_changed"], False, "No silent promotion to the live planner")
    checks.equal(contract["confirmed_planner"], description(), "Exact bounded confirmed-seed transfer protocol")
    seeds, source_binding = read(study/"confirmed-seeds.json"), read(study/"confirmed-source-binding.json")
    checks.equal(contract["confirmed_source_binding"], source_binding, "Frozen confirmed-source authentication")
    checks.equal((contract["confirmed_sources_sha256"],contract["confirmed_settings_count"]),
                 (digest(seeds),22), "Exactly 22 immutable confirmed seed settings")
    source = verify_seed_evidence(a.placement_study, a.placement_audit, seeds, source_binding, checks)
    checks.equal((source["spec"]["identity"],source["spec"]["scene"]),
                 (contract["identity"],contract["scene"]), "Confirmed sources and comparison share exact native scene")
    for name in ("calibration.json", "training-prior.json", "setup-home.json"):
        checks.equal(sha(study/name), sha(a.placement_study/name), "Same source calibration and setup/"+name)
    native = contract["native_execution"]
    checks.equal((native["version"],native["batch_size"],native["method_order"],native["adapter_order"]),
                 (NATIVE_SCHEDULE_VERSION,NATIVE_BATCH_SIZE,list(METHODS),list(NATIVE_ADAPTERS)), "Explicit independent-world native batching")
    checks.equal(contract["scoring_version"], score_version, "Unchanged native version 4 scoring")
    checks.equal((contract["seed"], contract["processing_seed"], contract["planning_budget_s"],
                  contract["workers"], contract["max_native_releases"], contract["matched_controls"],
                  contract["reference_path_s"], contract["early_score_m"]),
                 (SEED, PROCESSING_SEED, 30., 2, 118, 18, 5., .005), "Exact matched frozen experimental limits")
    checks.equal(contract["current_planner_binding"],current_planner_binding(a),"Exact current live planner input binding")
    report = read(study / "report.json")
    manifest = inventory(study)
    checks.equal(contract["version"], STUDY_VERSION, "Comparison version")
    checks.equal((contract["physics_substeps"], contract["attempts_per_method_per_position"], contract["methods"], contract["test_positions"]),
                 (64, 1, list(METHODS), POSITIONS), "Fixed test protocol")
    for name in COPIED:
        checks.equal(sha(study/name), sha(a.current_planner_study/name), "Exact current planner input/"+name)
    verify_frozen_models(study, a.neural_study, checks)
    archive = read(study / "layouts.json")
    layouts, provenance = archive["layouts"], archive["provenance"]
    sampled = sample_splits(provenance["excluded_coordinates_m"], provenance["geometry"], read(a.parent_study/"grid.json"),
                            seed=contract["seed"], include_train=False)["test"]
    reconstructed = [dict(row, id=f"confirmed-seed-test-{i:02d}", context_id=f"confirmed-seed-test-{i:02d}", split="test") for i,row in enumerate(sampled)]
    checks.equal(layouts, reconstructed, "Fresh positions fixed independently of outcomes")
    checks.equal(len(layouts), 50, "Exactly fifty unseen bucket positions")
    checks.equal(provenance["layouts_sha256"], digest(layouts), "Fresh position array fingerprint")
    checks.equal(provenance["minimum_separation_m"], .005, "Fixed five-millimetre minimum separation")
    checks.equal(provenance["confirmed_source_binding_sha256"], digest(source_binding), "Freshness inventory binds all confirmed sources")
    checks.equal((contract["processing_order"], contract["method_order"]), schedule(layouts), "Balanced randomized frozen order")
    explicit = set()
    _coordinates(seeds, explicit)
    _coordinates(read(study/"shot-library-rows.json"), explicit)
    neural_layouts = read(a.neural_study/"layouts.json")
    for role in neural_layouts.values():
        _coordinates(role["layouts"], explicit)
    for filename in ("training-dataset.jsonl", "validation-dataset.jsonl", "collection-plans.json"):
        explicit.update(history_coordinates(a.neural_study/filename))
    checks.require(explicit <= set(map(tuple,provenance["excluded_coordinates_m"])),
                   "Every historical training, library, seed and original test coordinate excluded")
    checks.equal(set(provenance["history_files"]), {str(Path(p).resolve()) for p in a.history_root},
                 "Every declared historical archive inventoried")
    checks.require(bool(provenance["history_files"]), "Historical archive inventory is not empty")
    for i, layout in enumerate(layouts):
        checks.require(all(math.dist(layout["bucket_xy_m"], xy) >= .005 for xy in provenance["excluded_coordinates_m"]), layout["id"]+"/history disjoint")
        checks.require(all(math.dist(layout["bucket_xy_m"], other["bucket_xy_m"]) >= .005 for other in layouts[:i]), layout["id"]+"/test disjoint")
    for root, bindings in provenance["history_files"].items():
        for name, expected in bindings.items():
            path = (Path(__file__).resolve().parents[2]/name if name.startswith("baselines/")
                    else Path(root)/name.removeprefix("output/"))
            checks.equal(sha(path), expected, "Historical coordinates/"+name)
            checks.require(history_coordinates(path) <= set(map(tuple, provenance["excluded_coordinates_m"])),
                           "All inventoried bucket coordinates excluded/"+name)
    preparation_started = read(study/"preparation-started.json")
    checks.equal(preparation_started["contract_sha256"],sha(study/"contract.json"),"Preparation started after frozen contract")
    checks.equal(preparation_started["layouts_sha256"],sha(study/"layouts.json"),"Preparation binds frozen positions")
    checks.equal(preparation_started["frozen_inputs"],contract["frozen_inputs"],"Preparation binds exact models/library")
    plans = verify_plans(study, layouts, contract, a.assets, read(study/"training-prior.json"), read(study/"setup-home.json"), manifest, checks)
    choices = read(study/"choices.json")
    from .planning_budget_plan import _wrap_choice
    checks.equal(choices["slots"], [_wrap_choice(plan["site"]["choice"], plan["variant"]) for plan in plans],
                 "Frozen choices exactly wrap pre-deadline selected commands")
    packets = read(study/"native-schedule.json")
    checks.equal(packets, native_schedule(contract,choices["slots"]),
                 "Native packets frozen from commands before release, without outcomes")
    from .stalled_reference_plan import request_mode
    selected = {s["id"]:s for s in choices["slots"] if s["request"] is not None}
    released_ids = [identity for packet in packets for identity in packet["request_ids"]]
    checks.equal((len(released_ids),set(released_ids)),(len(selected),set(selected)),
                 "Exactly one scheduled native release for every admitted slot")
    indexed = {(s["context_id"],s["method"]):s for s in choices["slots"]}
    for packet in packets:
        checks.require(0 < len(packet["request_ids"]) <= NATIVE_BATCH_SIZE,
                       "Bounded nonempty native packet")
        checks.require(all(selected[identity]["method"] == packet["method"]
                           and request_mode(selected[identity]["request"]) == packet["adapter"]
                           for identity in packet["request_ids"]), "Every packet uses one exact method and adapter")
    for method in METHODS:
        for mode in NATIVE_ADAPTERS:
            expected = []
            for identity in contract["processing_order"]:
                slot = indexed[identity,method]
                if slot["request"] is not None and request_mode(slot["request"]) == mode:
                    expected.append(slot["id"])
            actual = [identity for packet in packets if (packet["method"],packet["adapter"]) == (method,mode)
                      for identity in packet["request_ids"]]
            checks.equal(actual,expected, "Frozen position order retained within native lane/"+method+"/"+mode)
    required = set(contract["frozen_inputs"]) | {"contract.json", "plans.json", "preparation-started.json", "admission-proof-bindings.json", "native-schedule.json"}
    checks.require(required <= set(choices["bindings"]), "All models, data, inputs and decisions frozen")
    for name, checksum in choices["bindings"].items():
        checks.equal(sha(contained(study,name)), checksum, "Frozen preparation input/"+name)
    checks.equal({name:value for name,value in manifest.items() if name != "choices.json" and name in choices["bindings"]},
                 choices["bindings"], "Choice receipt binds exact preparation evidence")
    for plan in plans:
        method = plan["variant"]
        checks.require(plan["site"]["status"] in {"completed", "deadline"}, "No planner process error used as a decline")
    return checks, contract, report, manifest, layouts, plans, choices


def preflight(a):
    from .confirmed_seed_study import VERSION as STUDY_VERSION, verify_source_bindings
    checks, contract, report, manifest, layouts, plans, choices = verify_preparation(a)
    checks.equal((report["status"],report["phase"]), ("running","prepared"), "CPU preparation complete")
    for name in ("native-started.json", "rows.jsonl", "timing.jsonl", "evidence-manifest.json"):
        checks.require(not (a.output/name).exists(), "No native observation before freeze/"+name)
    checks.require(not list(a.output.rglob("*.npz")), "No uncounted preflight drops")
    checks.equal(set(manifest)-{"choices.json"}, set(choices["bindings"]), "Every preparation artifact frozen before native")
    revision = verify_source_bindings(contract, Path(__file__).resolve().parents[2],
                                     getattr(a,"original_source_root",None), getattr(a,"stage",None))
    return dict(version=VERSION, study_version=STUDY_VERSION, stage="preflight", status="passed", checks_count=checks.count,
        audit_revision=revision,
        contract_sha256=sha(a.output/"contract.json"), choices_sha256=sha(a.output/"choices.json"),
        preparation_manifest_sha256=digest(manifest), frozen_before_test=True,
        planned_releases=sum(slot["request"] is not None for slot in choices["slots"]),
        checkpoint_sha256={m:sha(a.output/"current-checkpoint.json") for m in contract["methods"]})


def require_preflight(a):
    path = a.preflight_output
    if path is None or not path.is_file() or path.resolve().is_relative_to(a.output.resolve()):
        raise ValueError("Require an independent preflight receipt outside immutable study evidence")
    receipt = read(path)
    contract = read(a.output/"contract.json")
    choices = read(a.output/"choices.json")
    expected = dict(choices["bindings"], **{"choices.json":sha(a.output/"choices.json")})
    if (receipt.get("version") != VERSION or receipt.get("status") != "passed" or receipt.get("stage") != "preflight"
            or receipt.get("contract_sha256") != sha(a.output/"contract.json")
            or receipt.get("choices_sha256") != sha(a.output/"choices.json")
            or receipt.get("preparation_manifest_sha256") != digest(expected)
            or receipt.get("checkpoint_sha256") != {m:sha(a.output/"current-checkpoint.json") for m in contract["methods"]}):
        raise ValueError("Passed preflight does not match frozen commands and checkpoints")
    for name, expected_sha in expected.items():
        if sha(contained(a.output,name)) != expected_sha:
            raise ValueError("Preflight evidence changed: "+name)
    return receipt


def verify_historical_observation(row, oracle, checks):
    """Apply only the established adapter's public invalid-reason label.

    The calibrated adapter normalizes this single label after native scoring.
    Detailed physics reasons and all failure/capture fields must still match
    the independent oracle. No invalid outcome is converted into a capture.
    """
    from .table_assisted_env import _same
    expected = dict(oracle)
    if oracle.get("invalid_physics") is True:
        if oracle.get("invalid") != "uncalibrated_contact_dynamics":
            raise ValueError("Unknown historical numerical-domain invalid reason")
        for name in ("route_success", "success", "complete_success", "single_bounce_success"):
            if oracle.get(name) is not False:
                raise ValueError("Invalid historical physics must not be a capture: "+name)
        if oracle.get("route_quality") != 0:
            raise ValueError("Invalid historical physics must have zero route quality")
        expected["invalid"] = "native_physics_outside_calibrated_domain"
    for key, value in expected.items():
        _same(row[key], value, row["id"]+"/historical/"+key)
        checks.count += 1


def audit(a):
    from . import board_first_score_oracle as revised
    from . import table_assisted_score_oracle as historical
    from .confirmed_seed_study import METHODS, board_first_controls, lines, summarize, planned_requests, native_schedule, verify_source_bindings
    from .direct_path_first_audit import verify_heading
    from .cell1050_rebound_study import control_requests
    from .policy64_verify import audit_native_options
    from .table_assisted_env import _same
    checks, contract, report, actual, layouts, plans, choices = verify_preparation(a)
    study = a.output
    checks.equal((report["status"], report["phase"]), ("completed", "completed"), "Completed comparison")
    manifest = read(study/"evidence-manifest.json")
    checks.equal(report["evidence_manifest_sha256"],sha(study/"evidence-manifest.json"),"Manifest binding")
    checks.equal(manifest, actual, "Complete authenticated evidence inventory")
    choices, started = read(study/"choices.json"), read(study/"native-started.json")
    slots = choices["slots"]
    from .planning_budget_plan import _wrap_choice
    checks.equal(slots, [_wrap_choice(plan["site"]["choice"],plan["variant"]) for plan in plans], "Frozen choice exactly matches prepared command")
    checks.equal([(s["context_id"],s["method"]) for s in slots], [(l["id"],m) for l in layouts for m in METHODS], "One slot per policy and position")
    for name, expected in started["bindings"].items():
        checks.equal(manifest[name], expected, "Inputs frozen before TEST/"+name)
    required = {"current-checkpoint.json", "confirmed-seeds.json", "confirmed-source-binding.json", "choices.json", "plans.json", "preparation-started.json"}
    checks.require(required <= started["bindings"].keys(), "Weights, labels and choices frozen before test")
    planned = planned_requests(contract, slots)
    packets = native_schedule(contract,slots)
    expected_test_order = [identity for packet in packets for identity in packet["request_ids"]]
    checks.equal(started["native_schedule_sha256"], sha(study/"native-schedule.json"), "Native start binds batched schedule")
    checks.equal(started["requests_sha256"], digest(planned), "One-drop command ledger frozen")
    rows = lines(study/"rows.jsonl")
    checks.equal([r["id"] for r in rows if r["adapter_directory"] != "native-controls"],
                 expected_test_order, "Exact frozen batched native order")
    checks.require(len(rows) <= 118, "At most 100 evaluation drops and 18 controls")
    calibration = read(study/"calibration.json")["score_config"]
    prior, home = read(study/"training-prior.json"), read(study/"setup-home.json")
    requests = {r["id"]:r for group in planned.values() for r in group}
    sources = read(a.parent_study/"control-replays.json")
    controls = {phase:control_requests(sources,phase) for phase in ("controls_pre","controls_post")}
    requests.update({r["id"]:r for group in controls.values() for r in group})
    checks.equal(len(rows), len(requests), "All and only expected native drops")
    checks.equal(len({r["id"] for r in rows}), len(rows), "Unique native observation IDs")
    checks.equal([r["id"] for r in rows[:9]], [r["id"] for r in controls["controls_pre"]], "Controls precede test drops")
    checks.equal([r["id"] for r in rows[-9:]], [r["id"] for r in controls["controls_post"]], "Controls follow test drops")
    for method in METHODS:
        checks.equal([r["id"] for r in rows if r["adapter_directory"]=="native-"+method],
                     [r["id"] for r in planned[method]], method+"/exact frozen release order")
    groups, resolutions = defaultdict(list), defaultdict(dict)
    packet_names = {row["request_packet"] for row in rows}
    observed_packets = []
    seen_packets = set()
    for row in rows:
        name = row["request_packet"]
        if name in seen_packets:
            continue
        seen_packets.add(name)
        if row["adapter_directory"] != "native-controls":
            actual = read(study/name)
            observed_packets.append(dict(method=row["adapter_directory"].removeprefix("native-"),
                adapter=actual["native_adapter_mode"],request_ids=[r["id"] for r in actual["rows"]]))
    checks.equal(observed_packets, packets, "Actual native packet boundaries and adapter modes match frozen schedule")
    checks.equal(packet_names, {p.relative_to(study).as_posix() for p in (study/"requests").glob("*.json")},
                 "No undeclared request packets")
    for name in packet_names:
        path = contained(study, name)
        packet = read(path)
        measured = [row for row in rows if row["request_packet"] == name]
        checks.equal([requests[row["id"]] for row in measured], packet["rows"], "Packet exact frozen commands/"+name)
        checks.require(all(row["request_packet_sha256"] == sha(path) and row["adapter_directory"] == packet["adapter_directory"]
                           for row in measured), "Packet bytes and execution lane/"+name)
    for row in rows:
        request = requests[row["id"]]
        for key in ("id", "bucket_xy_m", "values"):
            checks.equal(row[key], request[key], row["id"]+"/exact requested "+key)
        checks.require(row["native_release"] is True and row["action_substituted"] is False, row["id"]+"/exact native release")
        directory = study/row["adapter_directory"]
        if row["adapter_directory"] != "native-controls":
            verify_heading(row, request, directory, contract["scene"], home, prior, resolutions[str(directory)], checks)
        groups[(row["adapter_directory"],row["native_cache_file"])].append(row)
    for (directory, filename), group in groups.items():
        path = contained(study/directory, filename)
        checksum = sha(path)
        with np.load(path, allow_pickle=False) as archive:
            arrays = {name:archive[name] for name in archive.files}
        for row in group:
            col = row["native_cache_row"]
            checks.equal((checksum, str(arrays["record_ids"][col])), (row["native_cache_sha256"], row["id"]), row["id"]+"/authenticated dense column")
            verify_initial_trace(row,arrays,col,checks)
            trace = {k:arrays[k][:,col] for k in ("position_m","velocity_m_s","forces_N")}
            for key in ("time_s","dt_s"):
                if key in arrays:trace[key]=arrays[key]
            if "contact_distance_m" in arrays:trace["contact_distance_m"]=arrays["contact_distance_m"][:,col]
            args = contract["scene"], row["bucket_xy_m"], row["board_normal"], calibration, trace
            old, new = historical.score_trace(*args), revised.score_trace(*args)
            verify_historical_observation(row, old, checks)
            _same(row["board_first_score"], new, row["id"]+"/new independent score")
            checks.count += len(new)
    for directory in {r["adapter_directory"] for r in rows}:
        audit_native_options(study/directory, contract["scene"], calibration, a.assets, checks)
        checks.equal({name for namespace,name in groups if namespace==directory},
                     {p.relative_to(study/directory).as_posix() for p in (study/directory).rglob("*.npz")}, directory+"/no uncounted native drops")
    for phase in controls:
        measured = [r for r in rows if r["id"] in {x["id"] for x in controls[phase]}]
        gate = board_first_controls(measured)
        checks.equal(gate["status"], "passed", phase+"/both scoring control gates")
        checks.equal(report["controls"][phase], gate, phase+"/reported control counts")
    require_preflight(a)
    checks.equal(started["preflight_sha256"], sha(a.preflight_output), "Native started only after this passed preflight")
    checks.require(type(report["gpu_wait_s"]) in (int,float) and math.isfinite(report["gpu_wait_s"]) and report["gpu_wait_s"] >= 0,
                   "GPU wait reported separately from decision and native times")
    comparison = summarize(layouts,slots,rows,plans)
    checks.equal(report["comparison"], comparison, "Independent comparison accounting")
    checks.require(0 < report["gpu_lease_s"] <= contract["gpu_cap_s"] <=3600, "At most one GPU hour")
    revision = verify_source_bindings(contract, Path(__file__).resolve().parents[2],
                                     getattr(a,"original_source_root",None), getattr(a,"stage",None))
    return dict(version=VERSION,status="passed",checks_count=checks.count,frozen_before_test=True,
                audit_revision=revision,
                report_sha256=sha(study/"report.json"),evidence_manifest_sha256=sha(study/"evidence-manifest.json"),
                contract_sha256=sha(study/"contract.json"),choices_sha256=sha(study/"choices.json"),
                checkpoint_sha256={m:sha(study/"current-checkpoint.json") for m in METHODS},
                preflight_sha256=sha(a.preflight_output),
                native_started_sha256=sha(study/"native-started.json"),comparison=comparison,
                scope="Saved command/proof and deadline receipts, split isolation, immutable weights, full native contact/retention rescoring; no simulator rerun")
