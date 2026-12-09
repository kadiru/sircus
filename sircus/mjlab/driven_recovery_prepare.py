"""CPU-only, authenticated tilt/gap proposals around two driven-motion misses.

This is a bounded development experiment, not training or a fresh-position test.
The seven earlier driven captures remain immutable controls. Native execution is
separate: this module never constructs a physics environment or acquires a GPU.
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
from .sweep_worker import atomic

VERSION = "sircus-driven-recovery-contract-v1"
CASES = ("04", "06")
PRESERVED = ("01", "02", "03", "05", "07", "08", "09")
RULE = dict(tilt_delta_deg=[-1., 0., 1.], drop_gap_delta_m=[.010, .025, .040],
    settings_per_case=9, one_joint_solution_per_setting=True,
    joint_seed="Exact selected parent joints; existing deterministic IK solver",
    minimum_checked_clearance_m=.005, checked_joint_sample_step_deg=.5,
    changed="Board tilt and vertical release gap only; recompute IK and certify the complete path",
    unchanged="Bucket, board center, heading, twist, physics, controls, scorer and admission gates",
    selection="Every admitted proposal receives one driven drop; no flight prediction selection",
    confirmation="Freeze best audited capture per case, then three fresh driven repeats and three matched parent controls")


def proposal_menu(case, manifest):
    """Nine distinct requested settings; never mutate the selected parent."""
    validate_manifest(manifest)
    source = manifest["request"]
    proposals = []
    for tilt, gap in itertools.product(RULE["tilt_delta_deg"], RULE["drop_gap_delta_m"]):
        values = list(source["values"])
        values[3] += tilt
        values[4] += gap
        tilt_tag = "m1" if tilt < 0 else "p1" if tilt > 0 else "0"
        proposals.append(dict(id=f"recovery-{case}-tilt-{tilt_tag}-gap-{round(gap*1000):02d}",
            values=values, bucket_xy_m=copy.deepcopy(source["bucket_xy_m"]),
            board_heading_offset_deg=source["board_heading_offset_deg"],
            board_twist_deg=source["board_twist_deg"], seed_q10=copy.deepcopy(source["selected_q10"]),
            seed_q14=copy.deepcopy(source["selected_q14"]), source_parent_id=source["id"],
            tilt_delta_deg=tilt, drop_gap_delta_m=gap))
    return proposals


def parameters(request, parent, release_center):
    values = request["values"]
    return dict(bucket_xy_m=request["bucket_xy_m"], board_center_m=values[:3],
        release_center_m=list(release_center), board_tilt_deg=values[3], drop_gap_m=values[4],
        tilt_delta_deg=values[3]-parent["values"][3],
        drop_gap_delta_m=values[4]-parent["values"][4],
        board_heading_offset_deg=request["board_heading_offset_deg"],
        board_twist_deg=request["board_twist_deg"])


def assert_requested_change(parent, request):
    """Fail if preparation substitutes any Cartesian field outside the menu."""
    for field in ("bucket_xy_m", "board_heading_offset_deg", "board_twist_deg"):
        if request[field] != parent[field]:
            raise ValueError("Preparation changed fixed parent field: " + field)
    if request["values"][:3] != parent["values"][:3]:
        raise ValueError("Preparation changed the fixed board center")
    if not any(abs(request["values"][3]-parent["values"][3]-x) < 1e-12
               for x in RULE["tilt_delta_deg"]):
        raise ValueError("Tilt is outside the frozen menu")
    if not any(abs(request["values"][4]-parent["values"][4]-x) < 1e-12
               for x in RULE["drop_gap_delta_m"]):
        raise ValueError("Drop gap is outside the frozen menu")
    if request.get("command_values", request["values"]) != request["values"]:
        raise ValueError("Preparation substituted the requested action")


def parent_inputs(path):
    from .driven_motion_study import contract_at
    path = Path(path).resolve()
    if path.name != "contract.json":
        raise ValueError("Parent must be the frozen contract.json")
    contract = contract_at(path.parent)
    report, audit = (read(path.parent / name) for name in ("report.json", "audit.json"))
    if (report.get("status") != "completed" or audit.get("status") != "passed"
            or audit.get("report_sha256") != sha(path.parent / "report.json")
            or audit.get("contract_sha256") != sha(path)
            or report.get("contract_sha256") != sha(path)):
        raise ValueError("Completed independently audited parent comparison required")
    records = {(r["case"], r["method"]): r for r in report["records"]}
    if len(records) != 20:
        raise ValueError("Parent must retain all twenty paired attempts")
    for case in CASES + PRESERVED:
        entry = records[case, "driven"]
        row, checked = entry["row"], entry["audit"]
        if (checked.get("passed") is not True or row.get("native_release") is not True
                or checked.get("invalid_physics") is not False
                or checked.get("capture") is not (case in PRESERVED)):
            raise ValueError("Parent driven outcomes no longer match the intended recovery cases")
    bindings = dict(directory=str(path.parent), contract_sha256=sha(path),
        fingerprint=contract["fingerprint"], report_sha256=sha(path.parent / "report.json"),
        audit_sha256=sha(path.parent / "audit.json"), native_identity=report["native_identity"],
        common_physics_source_sha256=report["common_physics_source_sha256"],
        source_sha256_by_method=report["source_sha256_by_method"],
        historical_comparison=report["comparison"])
    started = read(path.parent / "driven" / "started.json")
    if started.get("contract_sha256") != sha(path):
        raise ValueError("Parent motion protocol is not bound to the frozen comparison")
    bindings.update(motion_protocol=started["motion_protocol"],
        driven_started_sha256=sha(path.parent / "driven" / "started.json"))
    return contract, bindings


def control_slot(shot, kind):
    manifest = copy.deepcopy(shot["manifest"])
    validate_manifest(manifest)
    case = shot["case"]
    return dict(id=("parent-" if kind == "parent-control" else "preserve-")+case+"-r0",
        case=case, kind=kind, repeat=0, admitted=True, reason=None, manifest=manifest,
        bucket_xy_m=copy.deepcopy(manifest["request"]["bucket_xy_m"]),
        source_parent_id=manifest["request"]["id"],
        parameters=parameters(manifest["request"], manifest["request"], manifest["targets"]["release_center_m"]))


def verify_sources(parent_bindings, observed):
    for name, expected in parent_bindings["common_physics_source_sha256"].items():
        if observed.get(name) != expected:
            raise ValueError("Recovery changed pinned parent physics or scoring source: " + name)


def prepare(parent_path, evidence_root, output):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("CPU preparation requires CUDA_VISIBLE_DEVICES='' explicitly")
    import torch
    torch.set_num_threads(1)
    from .cell1050_heading_native import HeadingEngine, heading_targets
    from .corrected_grid import source_manifest
    from .driven_motion_study import audit_assets
    parent, bindings = parent_inputs(parent_path)
    evidence_root, output = Path(evidence_root).resolve(), Path(output).resolve()
    if output.exists():
        raise ValueError("Refusing to overwrite recovery evidence")
    sources = source_manifest(Path(__file__).resolve().parents[2])
    verify_sources(bindings, sources)
    asset_verification = audit_assets(parent)
    shots_by_case = {s["case"]: s for s in parent["shots"]}
    # Authenticate the original request and all transitive path proofs before
    # creating a directory or deriving any new candidate.
    origins = {}
    for case in CASES:
        shot = shots_by_case[case]
        request_path = contained(evidence_root, shot["source_request_file"])
        proof_root = request_path.parent / "native-heading"
        checked = extract_checked_path(request_path, proof_root, home=parent["home"],
            scene=parent["scene"], sources=parent["prior"]["records"])
        if checked != shot["manifest"]:
            raise ValueError("Original request/proof changed after parent comparison")
        origins[case] = (request_path, proof_root)
    output.mkdir(parents=True, exist_ok=False)
    menus = {case: proposal_menu(case, shots_by_case[case]["manifest"]) for case in CASES}
    atomic(output / "proposals.json", dict(version=VERSION, rule=RULE, cases=menus))
    slots, preparations = [], []
    for case in CASES:
        original = shots_by_case[case]["manifest"]["request"]
        proof_root = output / "proofs" / case
        engine = HeadingEngine(dict(scene=parent["scene"]), Path(parent["assets"]), proof_root,
            prior=parent["prior"], calibration=parent["calibration"], home=parent["home"],
            anchor_source=original, anchor_directory=origins[case][1])
        requests, logs = engine.prepare(menus[case], one_per_setting=True)
        by_proposal = {r["proposal_id"]: r for r in requests}
        if len(by_proposal) != len(requests):
            raise ValueError("Only one checked joint branch per proposed setting is allowed")
        log_by_id = {r["proposal_id"]: r for r in logs}
        if set(log_by_id) != {p["id"] for p in menus[case]}:
            raise ValueError("Preparation omitted a requested setting")
        for proposal in menus[case]:
            request = by_proposal.get(proposal["id"])
            log = log_by_id[proposal["id"]]
            manifest, request_file = None, None
            if request is not None:
                assert_requested_change(original, request)
                if request["values"] != proposal["values"] or log["admitted_request_ids"] != [request["id"]]:
                    raise ValueError("Admission changed the exact proposed setting")
                request_path = output / "requests" / (request["id"] + ".json")
                atomic(request_path, request)
                manifest = extract_checked_path(request_path, proof_root, home=parent["home"],
                    scene=parent["scene"], sources=parent["prior"]["records"])
                request_file = str(request_path.relative_to(output))
            elif log["admitted"] != 0 or not log["reason"]:
                raise ValueError("Rejected setting lacks an explicit admission failure")
            slots.append(dict(id=request["id"] if request else proposal["id"], case=case,
                kind="candidate", repeat=0, admitted=manifest is not None, manifest=manifest,
                bucket_xy_m=copy.deepcopy(proposal["bucket_xy_m"]),
                parameters=parameters(request or proposal, original,
                    heading_targets(parent["scene"], proposal["bucket_xy_m"], proposal["values"],
                        proposal["board_heading_offset_deg"], proposal["board_twist_deg"])["release_center_m"]),
                reason=log["reason"],
                source_parent_id=original["id"], proposal_id=proposal["id"],
                proposal_sha256=digest(proposal), request_file=request_file,
                proof_root=str(proof_root.relative_to(output))))
        preparations.append(dict(case=case, records=logs, admitted_requests=len(requests)))
        atomic(output / "preparation.json", dict(version=VERSION, cases=preparations))
        if engine.adapter.env is not None or torch.cuda.is_initialized():
            raise RuntimeError("CPU preparation unexpectedly initialized native physics or CUDA")
    slots.extend(control_slot(shots_by_case[c], "parent-control") for c in CASES)
    slots.extend(control_slot(shots_by_case[c], "preserved-control") for c in PRESERVED)
    contract = {key: copy.deepcopy(parent[key]) for key in
                ("scene", "assets", "calibration", "identity", "home", "prior")}
    contract.update(version=VERSION, stage="search", phase="search", physics_substeps=64,
        scoring_version=parent["scoring_version"], required_retention_s=1.,
        later_table_robot_rim_board_contacts_allowed=True,
        selection="Finite tilt/gap sweep around two inspected motion misses; not model training",
        scope="Development search at two known positions; no generalization claim",
        rule=RULE, cases=list(CASES), parent_bindings=bindings, shots=slots,
        motion_protocol=copy.deepcopy(bindings["motion_protocol"]),
        preserved_successes=[copy.deepcopy(shots_by_case[c]) for c in PRESERVED],
        source_sha256=sources, asset_hashes=asset_verification["asset_sha256"],
        proposal_sha256=sha(output / "proposals.json"), preparation_sha256=sha(output / "preparation.json"),
        maximum_native_releases=sum(s["admitted"] for s in slots), training_performed=False)
    contract["fingerprint"] = digest(contract)
    atomic(output / "contract.json", contract)
    return contract


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--evidence-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    contract = prepare(args.parent, args.evidence_root, args.output)
    print(json.dumps(dict(version=VERSION, status="prepared", fingerprint=contract["fingerprint"],
        candidates=sum(s["kind"] == "candidate" for s in contract["shots"]),
        admitted=sum(s["kind"] == "candidate" and s["admitted"] for s in contract["shots"]),
        controls=9, maximum_native_releases=contract["maximum_native_releases"])))


if __name__ == "__main__":
    main()
