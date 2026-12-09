"""Freeze CPU multistart evidence into a bounded case10 driven-drop menu.

No IK, physics environment, GPU, or flight simulation is started here. All CPU
attempts and admitted branches remain hash-bound, including unselected branches.
Approximate ballistic predictions only order which checked branches to simulate.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import shutil

from .benchmark_verify import contained, digest, read, sha
from .driven_path_protocol import extract_checked_path
from .driven_recovery_prepare import parameters
from .sweep_worker import atomic

VERSION = "sircus-last10-multistart-import-v1"
PROBE_VERSION = "sircus-last10-cpu-geometry-probe-v1"
RULE = dict(menu_name="elbow", minimum_cpu_proposals=1, maximum_cpu_proposals=256,
    maximum_branches_per_proposal=4,
    maximum_selected_branches=22, minimum_checked_clearance_m=.005,
    ranking=["nonnegative predicted robot clearance first", "smallest finite predicted rim XY error across either route",
             "descending predicted robot clearance", "lexicographic request ID"],
    diversity="One branch per exact values/heading/twist setting first, then remaining ranked branches",
    predictions="Approximate collision-unaware ballistic ranking only; neither capture labels nor guaranteed clearance",
    unchanged="Exact bucket, physics, scoring, admission gates, nine successful controls and original case10 control",
    confirmation="Best audited new capture: three exact fresh repeats, three original repeats, nine preserved controls")
REQUIRED_FILES = ("proposals.json", "preparation.json", "report.json", "probe.py",
                  "endpoint-decisions.json", "path-decisions.json", "ik-pools.json")


def inventory(directory):
    """Freeze every CPU file, rejecting symlinks rather than following escapes."""
    root = Path(directory).resolve()
    found = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("CPU evidence must not contain symlinks")
        if path.is_file():
            found[str(path.relative_to(root))] = sha(path)
    if not all(name in found for name in REQUIRED_FILES):
        raise ValueError("The CPU probe has not produced all required evidence")
    return found


def geometry_key(row):
    return digest({key: row[key] for key in ("values", "board_heading_offset_deg", "board_twist_deg")})


def finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def rank(row):
    clearance = row.get("predicted_robot_min_m")
    clearance = float(clearance) if finite_number(clearance) else -math.inf
    errors = [c.get("xy_error_m") for c in row.get("predicted_crossings", [])]
    error = min((float(x) for x in errors if finite_number(x) and x >= 0), default=math.inf)
    return (clearance < 0, error, -clearance, row["id"])


def select_branches(results, proposals, requests, limit=22):
    if type(limit) is not int or not 1 <= limit <= RULE["maximum_selected_branches"]:
        raise ValueError("A positive branch budget of at most22 is required")
    ordered = sorted(results, key=rank)
    chosen, deferred, geometries = [], [], set()
    for row in ordered:
        key = geometry_key(proposals[requests[row["id"]]["proposal_id"]])
        if key not in geometries:
            geometries.add(key)
            chosen.append(row)
        else:
            deferred.append(row)
    return [row["id"] for row in (chosen + deferred)[:limit]]


def _unique(rows, field, label):
    by_id = {row[field]: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("Duplicate CPU " + label)
    return by_id


def authenticate_seed(binding, proposal, context, cache):
    """Bind an optional alternative joint seed to its original checked request."""
    key = digest(binding)
    if key not in cache:
        root = Path(binding["directory"]).resolve()
        request_path = contained(root, binding["request_file"])
        manifest_path = contained(root, binding["manifest_file"])
        if (sha(request_path) != binding["request_sha256"]
                or sha(manifest_path) != binding["manifest_sha256"]):
            raise ValueError("Alternative joint-seed source bytes changed")
        manifest = read(manifest_path)
        checked = extract_checked_path(request_path, contained(root, binding["proof_root"]),
            home=context["home"], scene=context["scene"], sources=context["prior"]["records"])
        if checked != manifest:
            raise ValueError("Alternative joint-seed proof closure changed")
        # Preserve the predecessor CPU investigation, including its declines and
        # unselected branches, as additional evidence rather than native trials.
        files = inventory(root)
        cache[key] = dict(binding=copy.deepcopy(binding), manifest=manifest,
            files_sha256=files, inventory_sha256=digest(files))
    source = cache[key]["manifest"]["request"]
    if source["bucket_xy_m"] != proposal["bucket_xy_m"]:
        raise ValueError("Alternative seed belongs to another bucket")
    roles = [role for role in ("q10", "q14") if binding.get(role+"_from_source") is True]
    if not roles or any(type(binding.get(role+"_from_source")) is not bool for role in ("q10", "q14")):
        raise ValueError("Alternative seed must explicitly identify source joint roles")
    if any(proposal["seed_"+role] != source["selected_"+role] for role in roles):
        raise ValueError("Alternative joint seed differs from its authenticated request")


def load_probe(directory, context, *, expected_files=None):
    """Authenticate every branch and the complete CPU accounting, without IK."""
    root = Path(directory).resolve()
    files = inventory(root)
    if expected_files is not None and files != expected_files:
        raise ValueError("CPU evidence inventory changed after freezing")
    menu, preparation, report = (read(root / name) for name in ("proposals.json", "preparation.json", "report.json"))
    proposals = _unique(menu["proposals"], "id", "proposal")
    attempts = _unique(preparation["attempts"], "proposal_id", "attempt")
    results = _unique(report["results"], "id", "branch result")
    original = next(row["manifest"]["request"] for row in context["shots"]
                    if row["case"] == "10" and row["kind"] in ("parent-control", "original"))
    if (not RULE["minimum_cpu_proposals"] <= len(proposals) <= RULE["maximum_cpu_proposals"]
            or set(attempts) != set(proposals)
            or report["version"] != PROBE_VERSION or report["attempts"] != len(proposals)
            or report["native_drops"] != 0 or report["admitted"] != len(results)
            or report["source_parent_contract_sha256"] != context["parent_bindings"]["contract_sha256"]
            or report["probe_script_sha256"] != files["probe.py"]):
        raise ValueError("CPU probe accounting, source parent or script changed")
    requests, manifests, logged_ids, seeds = {}, {}, [], {}
    for identifier, proposal in proposals.items():
        if (not identifier.startswith("multi10-") or proposal["bucket_xy_m"] != original["bucket_xy_m"]
                or proposal["source_parent_id"] != original["id"]):
            raise ValueError("CPU proposal changed the fixed target or source parent")
        for key in ("seed_q10", "seed_q14"):
            if len(proposal[key]) != 6 or not all(finite_number(x) for x in proposal[key]):
                raise ValueError("Finite six-joint CPU seeds required")
        if "seed_source" in proposal:
            authenticate_seed(proposal["seed_source"], proposal, context, seeds)
        if (len(proposal["values"]) != 5 or not all(finite_number(x) for x in proposal["values"])
                or not all(finite_number(proposal[k]) for k in ("board_heading_offset_deg", "board_twist_deg"))):
            raise ValueError("Finite Cartesian shot values required")
        attempt = attempts[identifier]
        ids = attempt["admitted_request_ids"]
        if (attempt["proposal_sha256"] != digest(proposal) or type(attempt["admitted"]) is not int
                or attempt["admitted"] != len(ids) or not 0 <= len(ids) <= 4
                or len(set(ids)) != len(ids) or (not ids and not attempt["reason"])):
            raise ValueError("CPU attempt lost its original admission or decline record")
        for request_id in ids:
            if request_id not in {identifier + "-b" + str(i) for i in range(4)} or request_id not in results:
                raise ValueError("CPU branch identity does not match its proposal")
            row = results[request_id]
            request_file, manifest_file = "requests/" + request_id + ".json", "manifests/" + request_id + ".json"
            if row["request_file"] != request_file or row["manifest_file"] != manifest_file:
                raise ValueError("CPU branch file association changed")
            request_path = contained(root, request_file)
            request, manifest = read(request_path), read(contained(root, manifest_file))
            if request["id"] != request_id or request["proposal_id"] != identifier:
                raise ValueError("CPU request identity changed")
            if any(request.get(key) != value for key, value in proposal.items() if key != "id"):
                raise ValueError("CPU request substituted a proposal or seed field")
            for key in ("values", "bucket_xy_m", "board_heading_offset_deg", "board_twist_deg"):
                if request[key] != proposal[key]:
                    raise ValueError("CPU request substituted the proposed setting")
            if (row["values"] != request["values"] or row["heading_deg"] != request["board_heading_offset_deg"]
                    or row["twist_deg"] != request["board_twist_deg"] or row["seed_family"] != proposal["seed_family"]):
                raise ValueError("Prediction row belongs to a different Cartesian setting")
            checked = extract_checked_path(request_path, root / "proofs", home=context["home"],
                scene=context["scene"], sources=context["prior"]["records"])
            if checked != manifest or row["path_min_clearance_m"] != manifest["min_clearance_m"]:
                raise ValueError("CPU checked manifest or clearance changed")
            requests[request_id], manifests[request_id] = request, manifest
            logged_ids.append(request_id)
    if len(set(logged_ids)) != len(logged_ids) or set(logged_ids) != set(results):
        raise ValueError("An admitted CPU branch was omitted or invented")
    for folder in ("requests", "manifests"):
        expected = {folder + "/" + identifier + ".json" for identifier in results}
        if {name for name in files if name.startswith(folder + "/")} != expected:
            raise ValueError("Unaccounted CPU branch files")
    counts = dict(cpu_proposals=len(proposals), cpu_admitted_proposals=sum(bool(a["admitted"]) for a in attempts.values()),
        cpu_declined_proposals=sum(not a["admitted"] for a in attempts.values()), cpu_admitted_branches=len(results),
        cpu_native_drops=0)
    return dict(files=files, proposals=proposals, preparation=preparation, report=report, seed_evidence=seeds,
                requests=requests, manifests=manifests, counts=counts)


def _copy_bound(source, target, checksum):
    if sha(source) != checksum:
        raise ValueError("Evidence changed while copying")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if sha(target) != checksum:
            raise ValueError("Conflicting proof files")
    else:
        shutil.copyfile(source, target)
    if sha(target) != checksum:
        raise ValueError("Copied evidence bytes changed")


def _selection(data):
    selected = select_branches(list(data["report"]["results"]), data["proposals"], data["requests"])
    return dict(version=VERSION, rule=RULE, selected_request_ids=selected,
        **data["counts"], selected_native_candidates=len(selected), unchanged_native_controls=10,
        unselected_admitted_branches=len(data["requests"])-len(selected))


def _candidate(identifier, data, original):
    request, manifest = data["requests"][identifier], data["manifests"][identifier]
    proposal = data["proposals"][request["proposal_id"]]
    return dict(id=identifier, case="10", kind="candidate", repeat=0, admitted=True, reason=None,
        manifest=copy.deepcopy(manifest), bucket_xy_m=copy.deepcopy(request["bucket_xy_m"]),
        parameters=parameters(request, original, manifest["targets"]["release_center_m"]),
        source_parent_id=original["id"], proposal_id=proposal["id"], proposal_sha256=digest(proposal),
        request_file="requests/"+identifier+".json", proof_root="proofs")


def control_prefix(previous_menu, files):
    if previous_menu == "clearance":
        return "elbow"  # Preserve the already-frozen first imported pass.
    if previous_menu == "elbow":
        return "elbow-" + digest(files)[:12]
    raise ValueError("Import requires an unresolved clearance or elbow pass")


def freeze(probe, prior_search, output):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("CPU import requires CUDA_VISIBLE_DEVICES='' explicitly")
    from . import driven_last_miss_study as study
    from .corrected_grid import source_manifest
    from .driven_motion_study import audit_assets
    from .driven_last_miss_prepare import recovery_binding
    from .driven_recovery_study import verify_sources, slots

    probe, prior_search, output = map(lambda p: Path(p).resolve(), (probe, prior_search, output))
    if output.exists():
        raise ValueError("Refusing to overwrite native-pass evidence")
    previous, report, _ = study.audited_report(prior_search)
    if (previous.get("menu_name") not in ("clearance", "elbow") or previous["stage"] != "search"
            or any(r["kind"] == "search" and r["audit"]["capture"] for r in report["records"])):
        raise ValueError("Import requires an audited unresolved clearance or elbow pass")
    sources = source_manifest(Path(__file__).resolve().parents[2])
    verify_sources(previous, sources)
    asset_verification = audit_assets(previous)
    data = load_probe(probe, previous)
    prefix = control_prefix(previous["menu_name"], data["files"])
    selection = _selection(data)
    if not selection["selected_request_ids"]:
        raise ValueError("No authenticated branches to simulate")
    original = next(s["manifest"]["request"] for s in slots(previous) if s["kind"] == "original")
    output.mkdir(parents=True, exist_ok=False)
    for name in ("proposals.json", "preparation.json"):
        _copy_bound(probe / name, output / name, data["files"][name])
    selected = []
    for identifier in selection["selected_request_ids"]:
        row = _candidate(identifier, data, original)
        _copy_bound(probe / row["request_file"], output / row["request_file"], row["manifest"]["request_sha256"])
        for name, checksum in row["manifest"]["proof_closure"].items():
            _copy_bound(contained(probe / "proofs", name), contained(output / "proofs", name), checksum)
        selected.append(row)
    controls = []
    for source in slots(previous):
        if source["kind"] in ("original", "preservation"):
            row = copy.deepcopy(source)
            row["id"] = prefix + "-" + row["kind"] + "-" + row["case"]
            controls.append(row)
    binding = dict(version=VERSION, directory=str(probe), files_sha256=data["files"], seed_evidence=data["seed_evidence"],
        inventory_sha256=digest(data["files"]), **data["counts"])
    atomic(output / "cpu-evidence.json", binding)
    atomic(output / "selection.json", selection)
    contract = {k: copy.deepcopy(v) for k, v in previous.items() if k != "fingerprint"}
    contract.update(menu_name="elbow", rule=copy.deepcopy(RULE), shots=selected+controls,
        selection="Prediction-ranked multistart branches; native results still unknown",
        prior_search=recovery_binding(prior_search), source_sha256=sources,
        asset_hashes=asset_verification["asset_sha256"], cpu_evidence_sha256=sha(output / "cpu-evidence.json"),
        selection_sha256=sha(output / "selection.json"), cpu_probe_counts=selection,
        proposal_sha256=sha(output / "proposals.json"), preparation_sha256=sha(output / "preparation.json"),
        maximum_native_releases=len(selected)+len(controls))
    contract["fingerprint"] = digest(contract)
    verify_preparation(output, contract)
    # Catch an unfinished/modified CPU probe before publishing the frozen contract.
    if inventory(probe) != data["files"]:
        raise ValueError("CPU probe changed during import")
    atomic(output / "contract.json", contract)
    return contract


def verify_preparation(output, contract):
    output = Path(output)
    if contract.get("menu_name") != "elbow" or contract["rule"] != RULE or "prior_search" not in contract:
        raise ValueError("Frozen multistart rule or prior-pass binding changed")
    for key, name in (("proposal_sha256", "proposals.json"), ("preparation_sha256", "preparation.json"),
                      ("cpu_evidence_sha256", "cpu-evidence.json"), ("selection_sha256", "selection.json")):
        if contract[key] != sha(output / name):
            raise ValueError("Frozen multistart artifact changed: " + name)
    binding = read(output / "cpu-evidence.json")
    if binding["version"] != VERSION or binding["inventory_sha256"] != digest(binding["files_sha256"]):
        raise ValueError("CPU evidence inventory binding changed")
    data = load_probe(binding["directory"], contract, expected_files=binding["files_sha256"])
    if binding["seed_evidence"] != data["seed_evidence"]:
        raise ValueError("Predecessor CPU evidence or alternative seed changed")
    for key, value in data["counts"].items():
        if binding.get(key) != value:
            raise ValueError("CPU counts differ from their source evidence")
    for name in ("proposals.json", "preparation.json"):
        if sha(output / name) != data["files"][name]:
            raise ValueError("Imported CPU evidence differs from original bytes")
    selection = _selection(data)
    if read(output / "selection.json") != selection or contract["cpu_probe_counts"] != selection:
        raise ValueError("Frozen ranking, diversity or CPU/native counts changed")
    from .driven_recovery_study import slots
    prior_path = Path(contract["prior_search"]["directory"]) / "contract.json"
    if sha(prior_path) != contract["prior_search"]["contract_sha256"]:
        raise ValueError("Preceding search contract changed")
    previous_menu = read(prior_path).get("menu_name")
    prefix = control_prefix(previous_menu, data["files"])
    controls = [s for s in slots(contract) if s["kind"] in ("original", "preservation")]
    if any(s["id"] != prefix+"-"+s["kind"]+"-"+s["case"] for s in controls):
        raise ValueError("Control trial IDs differ from their frozen probe inventory")
    candidates = [s for s in slots(contract) if s["kind"] == "search"]
    if [s["id"] for s in candidates] != selection["selected_request_ids"]:
        raise ValueError("Native menu differs from deterministic branch selection")
    original = next(s["manifest"]["request"] for s in slots(contract) if s["kind"] == "original")
    for candidate in candidates:
        expected = _candidate(candidate["id"], data, original)
        expected.update(kind="search", parent_id=expected["source_parent_id"])
        if candidate != expected:
            raise ValueError("Selected native branch or parameters changed")
        manifest = extract_checked_path(contained(output, candidate["request_file"]),
            contained(output, candidate["proof_root"]), home=contract["home"], scene=contract["scene"],
            sources=contract["prior"]["records"])
        if manifest != candidate["manifest"]:
            raise ValueError("Selected copied request/proof closure changed")
    if contract["maximum_native_releases"] != len(candidates)+10:
        raise ValueError("Native count must exclude unselected CPU branches")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("probe", "prior-search", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    result = freeze(args.probe, args.prior_search, args.output)
    print(json.dumps(dict(status="prepared", fingerprint=result["fingerprint"],
        counts=result["cpu_probe_counts"], maximum_native_releases=result["maximum_native_releases"])))


if __name__ == "__main__":
    main()
