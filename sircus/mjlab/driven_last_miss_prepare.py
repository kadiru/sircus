"""Prepare a finite case-10 search and preserve the nine audited moving shots.

CPU only. Native execution, scoring and publication are separate stages.
"""
from __future__ import annotations

import argparse
import copy
import itertools
import json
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


def prepare(parent_path, recovery_search, recovery_confirmation, evidence_root, output):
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
    menu = proposal_menu(checked)
    output.mkdir(parents=True, exist_ok=False)
    atomic(output / "proposals.json", dict(version=VERSION, rule=RULE, cases={CASE: menu}))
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
    contract = {key: copy.deepcopy(parent[key]) for key in ("scene", "assets", "calibration", "identity", "home", "prior")}
    contract.update(version=VERSION, study="driven-last-miss", stage="search", phase="search", physics_substeps=64,
        scoring_version=parent["scoring_version"], required_retention_s=1., later_table_robot_rim_board_contacts_allowed=True,
        selection="Finite tilt/gap/heading search around the remaining inspected moving-arm miss",
        scope="Known position development; no model training or generalization claim",
        rule=RULE, cases=[CASE], preservation_cases=list(PRESERVED), parent_bindings=bindings,
        recovery_bindings=recovery_bindings, shots=slots, motion_protocol=copy.deepcopy(bindings["motion_protocol"]),
        preserved_successes=preserved_shots, source_sha256=sources, asset_hashes=asset_verification["asset_sha256"],
        proposal_sha256=sha(output / "proposals.json"), preparation_sha256=sha(output / "preparation.json"),
        maximum_native_releases=sum(s["admitted"] for s in slots), training_performed=False)
    contract["fingerprint"] = digest(contract)
    atomic(output / "contract.json", contract)
    return contract


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "recovery-search", "recovery-confirmation", "evidence-root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    contract = prepare(args.parent, args.recovery_search, args.recovery_confirmation, args.evidence_root, args.output)
    print(json.dumps(dict(status="prepared", fingerprint=contract["fingerprint"],
        candidates=sum(s["kind"] == "candidate" for s in contract["shots"]),
        admitted=sum(s["kind"] == "candidate" and s["admitted"] for s in contract["shots"]),
        controls=10, maximum_native_releases=contract["maximum_native_releases"])))


if __name__ == "__main__":
    main()
