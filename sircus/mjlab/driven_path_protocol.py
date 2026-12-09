"""Authenticate and freeze the exact ten revised UI shots for driven replay.

CPU only. This module never plans a new path, launches physics, or substitutes a
joint branch. The selected connection certificate already contains its complete
home/reference/endpoint concatenation; execution must use those exact radians.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import re

import numpy as np

from .benchmark_verify import contained, digest, read, sha

VERSION = "sircus-driven-checked-path-v1"
STUDY_VERSION = "sircus-driven-matched-ten-v1"
METHODS = ("held", "driven")
SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _reference_pairs(value):
    if isinstance(value, dict):
        for key, item in value.items():
            checksum = "sha256" if key == "file" else key[:-5] + "_sha256" if key.endswith("_file") else None
            if checksum is not None and checksum in value:
                yield item, value[checksum]
            yield from _reference_pairs(item)
    elif isinstance(value, list):
        for item in value:
            yield from _reference_pairs(item)


def authenticated_closure(proof_root, request):
    """Read all transitive proof JSON by exact digest, including reference paths."""
    pending = [(request[key + "_file"], request[key + "_sha256"])
               for key in ("context_resolution", "prepared_connection")]
    records, hashes = {}, {}
    while pending:
        name, checksum = pending.pop()
        _require(isinstance(name, str) and name.endswith(".json")
                 and not Path(name).is_absolute() and ".." not in Path(name).parts,
                 "A contained relative JSON proof path is required")
        _require(isinstance(checksum, str) and SHA256.fullmatch(checksum), "Malformed proof hash")
        if name in hashes:
            _require(hashes[name] == checksum, "Conflicting transitive proof identities")
            continue
        path = contained(proof_root, name)
        _require(sha(path) == checksum, "Checked proof bytes changed: " + name)
        record = read(path)
        _require(isinstance(record, dict), "Proof JSON must contain an object")
        records[name], hashes[name] = record, checksum
        pending.extend(_reference_pairs(record))
    return records, dict(sorted(hashes.items()))


def _bound_record(name, hashes, records):
    return dict(records[name], file=name, sha256=hashes[name])


def extract_checked_path(request_path, proof_root, *, home, scene, sources, bounds=None):
    """Return immutable native replay inputs after original semantic verification."""
    from . import calibrated_admission as legacy
    from . import direct_path_first as direct
    from .cell1050_heading_native import HEADING_VERSION, heading_targets

    request_path, proof_root = Path(request_path), Path(proof_root)
    request = read(request_path)
    _require(request.get("native_prepared") is True, "An already checked native request is required")
    legacy.validate_home(home, scene)
    records, hashes = authenticated_closure(proof_root, request)
    anchor = _bound_record(request["context_resolution_file"], hashes, records)
    connection = _bound_record(request["prepared_connection_file"], hashes, records)
    sources = [legacy.source_geometry(source) for source in sources]
    direct.verify_resolution(anchor, sources, home, bounds)
    fallback = connection.get("fallback_resolution")
    if fallback is not None:
        # Embedded fallbacks must exactly match their separately hash-bound JSON.
        name = fallback["file"]
        _require(name in records and hashes[name] == fallback["sha256"], "Fallback dependency missing")
        payload = {k: v for k, v in fallback.items() if k not in ("file", "sha256", "cache_hit")}
        _require(payload == records[name], "Embedded fallback differs from authenticated file")
        legacy.verify_resolution(fallback, sources, home)
    direct.verify_connection(connection, anchor, home, request["values"])
    _require(connection.get("heading_rule_version") == HEADING_VERSION, "Unknown board heading rule")
    _require(request["bucket_xy_m"] == anchor["bucket_xy_m"], "Bucket changed after planning")
    _require(request["context_home_sha256"] == home["sha256"], "Canonical home changed")
    for key in ("heading_key", "board_heading_offset_deg", "board_twist_deg"):
        _require(request[key] == connection[key], "Request/proof binding changed: " + key)
    for role in ("q10", "q14"):
        _require(request["selected_" + role] == connection[role], "Selected joint branch changed: " + role)
    _require(request.get("command_values", request["values"]) == request["values"], "Shot action substituted")
    expected_targets = heading_targets(scene, request["bucket_xy_m"], request["values"],
        request["board_heading_offset_deg"], request["board_twist_deg"])
    _require(set(connection["targets"]) == set(expected_targets), "Target transform keys changed")
    for key, value in expected_targets.items():
        actual = np.asarray(connection["targets"][key], dtype=float)
        _require(actual.shape == np.shape(value) and np.isfinite(actual).all()
                 and np.allclose(actual, value, atol=1e-12, rtol=0), "Target transform changed: " + key)
    proof = connection["proof"]
    path = np.asarray(proof["waypoints"], dtype=float)
    start = np.r_[home["q10"], home["q14"]]
    end = np.r_[connection["q10"], connection["q14"]]
    legacy.verify_path(proof, start, end)
    arms = []
    for first, second in zip(path, path[1:]):
        changed = np.abs(second - first) > 1e-12
        arms.append(10 if changed[:6].any() else 14 if changed[6:].any() else 0)
    manifest = dict(version=VERSION, request=copy.deepcopy(request), request_sha256=sha(request_path),
        waypoints_rad=path.tolist(), home_q_rad=start.tolist(), endpoint_q_rad=end.tolist(),
        moving_arm_by_edge=arms, targets=copy.deepcopy(connection["targets"]),
        proof_sha256=digest(proof), proof_closure=hashes, proof_closure_sha256=digest(hashes),
        home_sha256=home["sha256"], scene_sha256=digest(scene), path_scope=proof["scope"],
        min_clearance_m=proof["minimum_clearance_m"],
        checked_joint_sample_step_rad=legacy.SAMPLE_STEP_RAD,
        path_route=proof.get("connection_route", {}).get("kind", "checked_direct_home"),
        joint_order=["Arm10/joint" + str(i) for i in range(1, 7)]
                    + ["Arm14/joint" + str(i) for i in range(1, 7)],
        interpolation="Exact serialized checked segments; no angle wrapping or new waypoint shortcut",
        grasp_scope="Ball initially attached to the dropper; pickup/grasp learning is not validated")
    manifest["fingerprint"] = digest(manifest)
    return manifest


def validate_manifest(manifest):
    """Cheap execution-boundary identity check; extraction does semantic audit."""
    payload = dict(manifest)
    fingerprint = payload.pop("fingerprint", None)
    _require(payload.get("version") == VERSION and digest(payload) == fingerprint,
             "Driven path manifest changed after authentication")
    path = np.asarray(payload["waypoints_rad"], dtype=float)
    _require(path.ndim == 2 and path.shape[1] == 12 and len(path) >= 2
             and np.isfinite(path).all(), "Finite 12-joint radian path required")
    _require(path[0].tolist() == payload["home_q_rad"] and path[-1].tolist() == payload["endpoint_q_rad"],
             "Execution path endpoints changed")
    _require(payload["proof_closure_sha256"] == digest(payload["proof_closure"]), "Proof closure changed")
    _require(payload["endpoint_q_rad"] == payload["request"]["selected_q10"] + payload["request"]["selected_q14"],
             "Execution branch differs from exact selected shot")
    return True


def freeze_study(acceptance, evidence_root, output):
    """Freeze paired reruns of ten exact revised requests; no new bucket sample."""
    acceptance, evidence_root, output = map(Path, (acceptance, evidence_root, output))
    frozen, report, audit = (read(acceptance / n) for n in ("positions.json", "report.json", "audit.json"))
    _require(frozen["version"] == "sircus-revised-interactive-acceptance-v1"
             and report["status"] == "completed" and report["audit_status"] == "passed",
             "Completed audited historical UI acceptance required")
    _require(report["audit_sha256"] == sha(acceptance / "audit.json") and audit["status"] == "passed",
             "Historical independent receipt changed")
    _require(audit["results_sha256"] == digest(report["results"]), "Historical audited results changed")
    _require(report["positions_sha256"] == sha(acceptance / "positions.json"), "Frozen historical inputs changed")
    placements = frozen["placements"]
    _require(len(placements) == 10 and frozen["physics_substeps"] == 64, "Ten native64 placements required")
    revised = [r for r in report["results"] if r["planner"] == "revised"]
    _require(len(revised) == 10, "Exactly ten revised source shots required")
    by_case = {r["case"]: r for r in revised}
    _require(len(by_case) == 10, "Duplicate historical cases")
    shots = []
    for placement in placements:
        row = by_case[placement["case"]]
        _require(row["state"] == "completed" and row["bucket_xy_m"] == placement["bucket_xy_m"],
                 "Historical target/release mismatch")
        inventory = row["prepared_evidence"]
        _require(digest(inventory) == row["prepared_evidence_sha256"], "Preparation snapshot changed")
        for name, checksum in inventory.items():
            _require(sha(contained(evidence_root, name)) == checksum, "Historical prepared bytes changed: " + name)
        names = [n for n in inventory if n.endswith("/request.json")]
        _require(len(names) == 1, "Ambiguous historical request")
        request_path = contained(evidence_root, names[0])
        manifest = extract_checked_path(request_path, request_path.parent / "native-heading",
            home=frozen["home"], scene=frozen["scene"], sources=frozen["prior"]["records"])
        _require(manifest["request"]["bucket_xy_m"] == placement["bucket_xy_m"], "Request target changed")
        _require(manifest["request_sha256"] == row["preview"]["provenance"]["request_sha256"],
                 "Selected request differs from the displayed historical preview")
        shots.append(dict(placement, manifest=manifest, source_request_file=names[0],
            historical_capture=row["result"]["capture"], historical_plan_id=row["plan_id"],
            historical_prepared_evidence_sha256=row["prepared_evidence_sha256"]))
    contract = dict(version=STUDY_VERSION, methods=list(METHODS), physics_substeps=64,
        attempts_per_method_per_position=1, maximum_evaluation_releases=20,
        selection="Exact revised request at each prior UI position; no planning, optimization or training",
        controls="Ten fresh held-endpoint drops matched to driven motion; preserve historical outcomes separately",
        scoring_version="sircus-board-first-native-capture-v4", required_retention_s=1.,
        later_table_robot_rim_board_contacts_allowed=True,
        interpretation="Motion integration development comparison at ten previously inspected positions, not fresh generalization",
        scene=frozen["scene"], home=frozen["home"], prior=frozen["prior"], calibration=frozen["calibration"],
        identity=frozen["identity"], assets=frozen["assets"],
        acceptance_files={n: sha(acceptance/n) for n in ("positions.json", "report.json", "audit.json")},
        historical_capture_count=sum(s["historical_capture"] for s in shots), shots=shots)
    contract["fingerprint"] = digest(contract)
    _require(not output.exists(), "Refusing to overwrite a frozen driven study")
    output.mkdir(parents=True)
    (output / "contract.json").write_text(json.dumps(contract, indent=2, allow_nan=False) + "\n")
    return contract


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acceptance", type=Path, required=True)
    parser.add_argument("--evidence-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    frozen = freeze_study(args.acceptance, args.evidence_root, args.output)
    print(json.dumps(dict(version=frozen["version"], shots=len(frozen["shots"]),
                         historical_captures=frozen["historical_capture_count"], fingerprint=frozen["fingerprint"])))


if __name__ == "__main__":
    main()
