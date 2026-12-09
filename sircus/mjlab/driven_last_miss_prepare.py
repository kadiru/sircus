"""Prepare a finite case-10 search and preserve the nine audited moving shots.

CPU only. Native execution, scoring and publication are separate stages.
"""
from __future__ import annotations

import argparse
import copy
import itertools
import json
import math
import os
from pathlib import Path

from .benchmark_verify import contained, digest, read, sha
from .driven_path_protocol import extract_checked_path, validate_manifest
from .driven_recovery_prepare import VERSION, control_slot, parameters, parent_inputs, verify_sources
from .sweep_worker import atomic

CASE = "10"
PRESERVED = tuple(f"{i:02d}" for i in range(1, 10))
RULE = dict(
    tilt_delta_deg=[0., 2., 4.], drop_gap_delta_m=[.020, .040, .060],
    heading_modes=["original", "bucket_facing"], settings_per_case=18,
    one_joint_solution_per_setting=True,
    joint_seed="Exact original case-10 joints; existing deterministic IK solver",
    minimum_checked_clearance_m=.005, checked_joint_sample_step_deg=.5,
    changed="Board tilt, vertical drop gap and heading from the explicit finite menu; new IK and complete paths",
    unchanged="Bucket, board center, twist, native physics, controls, scorer and admission gates",
    selection="Every admitted proposal receives one driven drop; no flight prediction selection",
    confirmation="Freeze best audited capture, then three exact fresh repeats, three original controls and nine preserved shots",
)
CLEARANCE_RULE = dict(RULE, settings_per_case=22,
    menu_name="clearance", cartesian_geometries=12,
    tilt_delta_deg=[2.], drop_gap_delta_m=[.060],
    twist_deltas_deg=[-90., -45., 45., 90.],
    perpendicular_board_shift_m=[-.060, .060], shifted_twist_deltas_deg=[-45., 0., 45.],
    board_height_delta_m=[-.040, .040],
    seed_families=["original", "teacher"],
    joint_seed="Original dropper joints; original or historical teacher bouncer joints; height-only entries use original seed",
    changed="Board in-plane twist, sideways placement or height with explicit IK seeds; closest first-pass tilt/gap held fixed",
    unchanged="Bucket, native physics, controls, scorer and admission gates; original nine successes unchanged",
    note="22 preparation attempts at 12 Cartesian geometries; independently prepared seeds may converge to identical joint solutions")
GEOMETRY_RULE = dict({k: v for k, v in RULE.items() if k not in ("tilt_delta_deg", "drop_gap_delta_m")},
    menu_name="geometry", settings_per_case=64, heading_modes=["bucket_facing"],
    placements=8, tilt_deg=[25., 32.], heading_deg=0.,
    seed_families=["original", "teacher"],
    joint_seed="Original dropper joints; original or historical teacher bouncer joints",
    changed="Eight lower/closer/sideways board placements, two reachable drop gaps each, two tilts and two bouncer seeds",
    unchanged="Bucket, original board twist, native physics, controls, scorer and admission gates",
    note="64 CPU preparation attempts; every admitted setting receives a driven drop, predictions are not outcomes")


def rule_for(menu_name="initial"):
    if menu_name == "initial":
        return copy.deepcopy(RULE)
    if menu_name == "clearance":
        return copy.deepcopy(CLEARANCE_RULE)
    if menu_name == "geometry":
        return copy.deepcopy(GEOMETRY_RULE)
    raise ValueError("Unknown frozen search menu")


def proposal_menu(manifest):
    validate_manifest(manifest)
    source = manifest["request"]
    proposals = []
    for heading, tilt, gap in itertools.product(RULE["heading_modes"], RULE["tilt_delta_deg"], RULE["drop_gap_delta_m"]):
        values = list(source["values"])
        values[3] += tilt
        values[4] += gap
        proposals.append(dict(
            id=f"last10-{heading.replace('_', '-')}-tilt-{int(tilt)}-gap-{round(gap*1000)}",
            values=values, bucket_xy_m=copy.deepcopy(source["bucket_xy_m"]),
            board_heading_offset_deg=source["board_heading_offset_deg"] if heading == "original" else 0.,
            board_twist_deg=source["board_twist_deg"],
            seed_q10=copy.deepcopy(source["selected_q10"]), seed_q14=copy.deepcopy(source["selected_q14"]),
            source_parent_id=source["id"], heading_mode=heading,
            tilt_delta_deg=tilt, drop_gap_delta_m=gap))
    return proposals


def menu_for(manifest, menu_name="initial"):
    if menu_name == "initial":
        return proposal_menu(manifest)
    if menu_name == "geometry":
        return geometry_menu(manifest)
    rule_for(menu_name)
    validate_manifest(manifest)
    source = manifest["request"]
    teacher_q = source["effective_source_hint"]["q14"]
    if len(teacher_q) != 6 or not all(math.isfinite(v) for v in teacher_q):
        raise ValueError("A finite six-joint historical bouncer seed is required")
    dx = source["bucket_xy_m"][0] - source["values"][0]
    dy = source["bucket_xy_m"][1] - source["values"][1]
    distance = math.hypot(dx, dy)
    if distance <= 0:
        raise ValueError("Board and bucket must have distinct horizontal positions")
    perpendicular = [-dy / distance, dx / distance]
    geometries = []
    for twist in CLEARANCE_RULE["twist_deltas_deg"]:
        geometries.append((f"twist-{'m' if twist < 0 else 'p'}{int(abs(twist))}", [0., 0., 0.], twist,
            source["board_heading_offset_deg"], ("original", "teacher")))
    for shift, twist in itertools.product(CLEARANCE_RULE["perpendicular_board_shift_m"], CLEARANCE_RULE["shifted_twist_deltas_deg"]):
        tag = f"side-{'m' if shift < 0 else 'p'}60-twist-{'m' if twist < 0 else 'p'}{int(abs(twist))}"
        geometries.append((tag, [shift * perpendicular[0], shift * perpendicular[1], 0.], twist, 0., ("original", "teacher")))
    for height in CLEARANCE_RULE["board_height_delta_m"]:
        geometries.append((f"height-{'m' if height < 0 else 'p'}40", [0., 0., height], 0., 0., ("original",)))
    proposals = []
    for tag, displacement, twist, heading, seeds in geometries:
        for seed in seeds:
            values = [a + b for a, b in zip(source["values"][:3], displacement)] + [source["values"][3] + 2., source["values"][4] + .060]
            proposals.append(dict(id=f"last10-clearance-{tag}-{seed}", values=values,
                bucket_xy_m=copy.deepcopy(source["bucket_xy_m"]), board_heading_offset_deg=heading,
                board_twist_deg=source["board_twist_deg"] + twist,
                seed_q10=copy.deepcopy(source["selected_q10"]),
                seed_q14=copy.deepcopy(source["selected_q14"] if seed == "original" else teacher_q),
                source_parent_id=source["id"], seed_family=seed, geometry_id=tag,
                board_shift_m=displacement, twist_delta_deg=twist,
                tilt_delta_deg=2., drop_gap_delta_m=.060))
    return proposals


def geometry_menu(manifest):
    """Frozen larger changes, with no native outcome used to select candidates."""
    validate_manifest(manifest)
    source = manifest["request"]
    x, y = source["values"][:2]
    dx, dy = [b - a for a, b in zip((x, y), source["bucket_xy_m"])]
    distance = math.hypot(dx, dy)
    if distance <= 0:
        raise ValueError("Board and bucket must have distinct horizontal positions")
    ux, uy = dx / distance, dy / distance
    teacher = source["effective_source_hint"]["q14"]
    if len(teacher) != 6 or not all(math.isfinite(v) for v in teacher):
        raise ValueError("A finite six-joint historical bouncer seed is required")
    placements = [
        ("toward60-h260", [x + .06*ux, y + .06*uy], .26, [.30, .35]),
        ("toward60-h340", [x + .06*ux, y + .06*uy], .34, [.22, .30]),
        ("toward100-h260", [x + .10*ux, y + .10*uy], .26, [.25, .30]),
        ("toward100-h300", [x + .10*ux, y + .10*uy], .30, [.22, .30]),
        ("side-m120-h300", [x + .12*uy, y - .12*ux], .30, [.22, .30]),
        ("side-m120-h340", [x + .12*uy, y - .12*ux], .34, [.20, .25]),
        ("upper640-h360", [.64, .06], .36, [.22, .30]),
        ("upper660-h300", [.66, .16], .30, [.22, .30]),
    ]
    proposals = []
    for tag, xy, height, gaps in placements:
        for gap, tilt, family in itertools.product(gaps, (25., 32.), ("original", "teacher")):
            proposals.append(dict(id=f"probe10-{tag}-g{round(gap*1000)}-t{round(tilt)}-{family}",
                values=[*xy, height, tilt, gap], bucket_xy_m=copy.deepcopy(source["bucket_xy_m"]),
                board_heading_offset_deg=0., board_twist_deg=source["board_twist_deg"],
                seed_q10=copy.deepcopy(source["selected_q10"]),
                seed_q14=copy.deepcopy(source["selected_q14"] if family == "original" else teacher),
                source_parent_id=source["id"], seed_family=family, geometry_id=tag))
    return proposals


def assert_exact_proposal(proposal, request):
    for field in ("values", "bucket_xy_m", "board_heading_offset_deg", "board_twist_deg"):
        if request[field] != proposal[field]:
            raise ValueError("Preparation changed frozen proposal field: " + field)
    if request.get("command_values", request["values"]) != request["values"]:
        raise ValueError("Preparation substituted requested action")


def recovery_binding(directory):
    directory = Path(directory).resolve()
    return dict(directory=str(directory), **{name.replace(".json", "_sha256"): sha(directory / name)
        for name in ("contract.json", "report.json", "audit.json")})


def make_engine(parent, original, source_proofs, proof_root):
    """Retain the selected request's admission mode and authenticated context."""
    from .cell1050_heading_native import HeadingEngine
    from .direct_path_first import DirectPathEngine, hydrate_direct_resolution
    from .interactive_stalled_planner import copy_prepared_proofs
    from .stalled_reference_plan import request_mode
    kwargs = dict(prior=parent["prior"], calibration=parent["calibration"], home=parent["home"])
    ref, assets = dict(scene=parent["scene"]), Path(parent["assets"])
    if request_mode(original) == "direct_first":
        copy_prepared_proofs(source_proofs, proof_root, original)
        engine = DirectPathEngine(ref, assets, proof_root, **kwargs)
        anchor = hydrate_direct_resolution(engine, original["bucket_xy_m"])
        if anchor is None or anchor["sha256"] != original["context_resolution_sha256"]:
            raise ValueError("Original direct-path context is unavailable or changed")
        return engine
    return HeadingEngine(ref, assets, proof_root, **kwargs,
        anchor_source=original, anchor_directory=source_proofs)


def prepare(parent_path, recovery_search, recovery_confirmation, evidence_root, output, *, menu_name="initial", prior_search=None):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("CPU preparation requires CUDA_VISIBLE_DEVICES='' explicitly")
    import torch
    torch.set_num_threads(1)
    from .cell1050_heading_native import heading_targets
    from .corrected_grid import source_manifest
    from .driven_motion_study import audit_assets
    from .driven_last_miss_study import preserved_sources

    output, evidence_root = Path(output).resolve(), Path(evidence_root).resolve()
    if output.exists():
        raise ValueError("Refusing to overwrite last-miss evidence")
    parent, bindings = parent_inputs(parent_path)
    rule = rule_for(menu_name)
    prior_binding = None
    if menu_name != "initial":
        from .driven_last_miss_study import audited_report
        if prior_search is None:
            raise ValueError("Follow-up preparation requires the audited preceding search")
        previous, report, _ = audited_report(prior_search)
        expected_previous = {"clearance": "initial", "geometry": "clearance"}[menu_name]
        if (previous.get("menu_name", "initial") != expected_previous or previous["stage"] != "search"
                or previous["parent_bindings"] != bindings
                or any(r["kind"] == "search" and r["audit"]["capture"] for r in report["records"])):
            raise ValueError("Follow-up requires the unchanged preceding search with no captures")
        prior_binding = recovery_binding(prior_search)
    elif prior_search is not None:
        raise ValueError("Initial search cannot carry a follow-up binding")
    recovery_bindings = dict(search=recovery_binding(recovery_search), confirmation=recovery_binding(recovery_confirmation))
    preserved = preserved_sources(parent, bindings, recovery_bindings)
    sources = source_manifest(Path(__file__).resolve().parents[2])
    verify_sources(bindings, sources)
    asset_verification = audit_assets(parent)
    shot = next(s for s in parent["shots"] if s["case"] == CASE)
    request_path = contained(evidence_root, shot["source_request_file"])
    source_proofs = request_path.parent / "native-heading"
    checked = extract_checked_path(request_path, source_proofs, home=parent["home"],
        scene=parent["scene"], sources=parent["prior"]["records"])
    if checked != shot["manifest"]:
        raise ValueError("Original case-10 request or proof changed")
    original = checked["request"]
    menu = menu_for(checked, menu_name)
    output.mkdir(parents=True, exist_ok=False)
    atomic(output / "proposals.json", dict(version=VERSION, rule=rule, cases={CASE: menu}))
    proof_root = output / "proofs" / CASE
    engine = make_engine(parent, original, source_proofs, proof_root)
    requests, logs = engine.prepare(menu, one_per_setting=True)
    by_proposal = {r["proposal_id"]: r for r in requests}
    if len(by_proposal) != len(requests):
        raise ValueError("Only one admitted branch per setting is allowed")
    log_by_id = {r["proposal_id"]: r for r in logs}
    if set(log_by_id) != {p["id"] for p in menu}:
        raise ValueError("Preparation omitted a requested setting")
    slots = []
    for proposal in menu:
        request, log = by_proposal.get(proposal["id"]), log_by_id[proposal["id"]]
        manifest = request_file = None
        if request is not None:
            assert_exact_proposal(proposal, request)
            if log["admitted_request_ids"] != [request["id"]]:
                raise ValueError("Admission identity differs from the frozen proposal")
            path = output / "requests" / (request["id"] + ".json")
            atomic(path, request)
            manifest = extract_checked_path(path, proof_root, home=parent["home"], scene=parent["scene"], sources=parent["prior"]["records"])
            request_file = str(path.relative_to(output))
        elif log["admitted"] != 0 or not log["reason"]:
            raise ValueError("Rejected proposal lacks a reason")
        targets = heading_targets(parent["scene"], proposal["bucket_xy_m"], proposal["values"],
            proposal["board_heading_offset_deg"], proposal["board_twist_deg"])
        setting = parameters(request or proposal, original, targets["release_center_m"])
        setting["heading_delta_deg"] = proposal["board_heading_offset_deg"] - original["board_heading_offset_deg"]
        slots.append(dict(id=request["id"] if request else proposal["id"], case=CASE, kind="candidate",
            repeat=0, admitted=manifest is not None, manifest=manifest, reason=log["reason"],
            bucket_xy_m=copy.deepcopy(proposal["bucket_xy_m"]), parameters=setting,
            source_parent_id=original["id"], proposal_id=proposal["id"], proposal_sha256=digest(proposal),
            request_file=request_file, proof_root=str(proof_root.relative_to(output))))
    atomic(output / "preparation.json", dict(version=VERSION, cases=[dict(case=CASE, records=logs, admitted_requests=len(requests))]))
    if engine.adapter.env is not None or torch.cuda.is_initialized():
        raise RuntimeError("CPU preparation unexpectedly initialized native physics or CUDA")
    slots.append(control_slot(shot, "parent-control"))
    preserved_shots = [dict(case=case, manifest=copy.deepcopy(preserved[case])) for case in PRESERVED]
    slots.extend(control_slot(s, "preserved-control") for s in preserved_shots)
    if menu_name != "initial":
        for slot in slots:
            if slot["kind"] != "candidate":
                slot["id"] = menu_name + "-" + slot["id"]
    contract = {key: copy.deepcopy(parent[key]) for key in ("scene", "assets", "calibration", "identity", "home", "prior")}
    contract.update(version=VERSION, study="driven-last-miss", stage="search", phase="search", physics_substeps=64,
        scoring_version=parent["scoring_version"], required_retention_s=1., later_table_robot_rim_board_contacts_allowed=True,
        selection="Finite " + menu_name + " search around the remaining inspected moving-arm miss",
        scope="Known position development; no model training or generalization claim",
        rule=rule, menu_name=menu_name, cases=[CASE], preservation_cases=list(PRESERVED), parent_bindings=bindings,
        recovery_bindings=recovery_bindings, shots=slots, motion_protocol=copy.deepcopy(bindings["motion_protocol"]),
        preserved_successes=preserved_shots, source_sha256=sources, asset_hashes=asset_verification["asset_sha256"],
        proposal_sha256=sha(output / "proposals.json"), preparation_sha256=sha(output / "preparation.json"),
        maximum_native_releases=sum(s["admitted"] for s in slots), training_performed=False)
    if prior_binding is not None:
        contract["prior_search"] = prior_binding
    contract["fingerprint"] = digest(contract)
    atomic(output / "contract.json", contract)
    return contract


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "recovery-search", "recovery-confirmation", "evidence-root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--menu", choices=("initial", "clearance", "geometry"), default="initial")
    parser.add_argument("--prior-search", type=Path)
    args = parser.parse_args()
    contract = prepare(args.parent, args.recovery_search, args.recovery_confirmation, args.evidence_root, args.output,
        menu_name=args.menu, prior_search=args.prior_search)
    print(json.dumps(dict(status="prepared", fingerprint=contract["fingerprint"],
        candidates=sum(s["kind"] == "candidate" for s in contract["shots"]),
        admitted=sum(s["kind"] == "candidate" and s["admitted"] for s in contract["shots"]),
        controls=10, maximum_native_releases=contract["maximum_native_releases"])))


if __name__ == "__main__":
    main()
