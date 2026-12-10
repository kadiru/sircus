"""Frozen, single-attempt full-motion evaluation at 50 unseen placements.

Only the three previously confirmed motion corrections augment the fixed planner.
Planning is completed and sealed before any rollout; rejected setups remain in
its 50-position denominator. Ten unchanged known successes are separate controls.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time

import numpy as np

from .benchmark_verify import contained, digest, read, sha
from .driven_path_protocol import validate_manifest, extract_checked_path
from .driven_recovery_study import chunks, parameters, verify_sources, parent_identity
from .sweep_worker import atomic

VERSION = "sircus-driven-fresh50-study-v1"
CONTRACT_VERSION = "sircus-driven-fresh50-contract-v1"
DISPLAY_VERSION = "sircus-driven-fresh50-display-v1"
SEED = 2026120917
ID_PATTERN = re.compile(r"[a-z0-9][a-z0-9-]{0,79}\Z")
POSITION_COUNT, CONTROL_COUNT = 50, 10
RULE = dict(planner_id="motion", attempts_per_position=1, physics_substeps=64,
    fresh_positions=50, preservation_controls=10, training_performed=False, promoted=False,
    selection="One frozen planner decision per placement; existing checked baseline remains fallback",
    no_outcome_retries=True, minimum_coordinate_separation_m=.005,
    sampling="Two samples per 24 inter-grid rectangles plus two near fixed bases",
    timing="End-to-end CPU planning wall time, including declines, excluding GPU wait and simulation",
    scoring="First bounce on board; later table, robot and rim contacts allowed; whole ball retained one second")
COORDINATE_KEYS = frozenset(("bucket_xy_m", "bucket_xy", "coordinates", "exclusions", "excluded",
    "excluded_coordinates", "excluded_coordinates_m", "declared_previous_coordinates_m",
    "historical_coordinates", "train_layouts", "validation_layouts", "test_layouts",
    "train", "validation", "test", "usable_grid"))
HISTORY_NAMES = frozenset(("contract.json", "study.json", "splits.json", "layouts.json", "grid.json",
    "exclusions.json", "collection-plan.json", "collection-plans.json", "positions.json", "preview.json", "plan.json", "test-plan.json", "choices.json",
    "shot-library-rows.json", "confirmed-seeds.json", "driven-seeds.json", "summary.json",
    "report.json", "results.json", "request.json", "requests.json", "records.jsonl", "rows.jsonl", "shots.jsonl", "requests.jsonl"))
SKIP_DIRS = frozenset((".git", "venv", ".venv", "__pycache__", "node_modules", "assets", "videos",
    "video", "frames", "motion-replays", "recovery-replays", "last-miss-replays", "fresh50-replays", "batches"))


def coordinates(value, result, coordinate_list=False):
    """Read explicit bucket/split coordinates, never inferred board or ball XY."""
    if coordinate_list and isinstance(value, (list, tuple)) and len(value) == 2:
        if all(type(x) in (int, float) and math.isfinite(x) for x in value):
            result.add(tuple(map(float, value)))
            return
    if isinstance(value, dict):
        for key, item in value.items():
            if key in ("frames", "motion_trace", "trajectory", "position_m"):
                continue
            coordinates(item, result, key in COORDINATE_KEYS or (coordinate_list and key not in ("version", "scope")))
    elif isinstance(value, list):
        for item in value:
            coordinates(item, result, coordinate_list)


def history_inventory(roots, *, exclude=(), max_files=50000, max_bytes=8*1024**3,
                      max_json_bytes=128*1024**2):
    """Bound discovery to coordinate-bearing JSON metadata and streamed JSONL.

    Oversized dense reports are inventoried as skipped; oversized contracts or
    layouts fail closed. Prior exclusion closures are imported recursively.
    """
    points, files, skipped = set(), {}, []
    total, visited = 0, set()
    parsed, duplicate_files = {}, {}
    exclusions = [Path(path).resolve() for path in exclude]
    for raw_root in roots:
        root = Path(raw_root).resolve()
        if not root.is_dir():
            raise ValueError("Historical coordinate root missing: " + str(root))
        for directory, names, filenames in os.walk(root, followlinks=False):
            here = Path(directory)
            names[:] = sorted(name for name in names if name not in SKIP_DIRS
                              and not any((here/name).resolve().is_relative_to(ex) for ex in exclusions))
            for name in sorted(filenames):
                path = here/name
                is_request = here.name in ("requests", "preparations", "proposals") and path.suffix == ".json"
                if not (name in HISTORY_NAMES or name.endswith("layouts.json") or is_request):
                    continue
                resolved = path.resolve()
                if resolved in visited or any(resolved.is_relative_to(ex) for ex in exclusions):
                    continue
                visited.add(resolved)
                size = path.stat().st_size
                if path.suffix == ".json" and size > max_json_bytes:
                    if name not in ("report.json", "results.json", "summary.json"):
                        raise ValueError("Coordinate metadata exceeds explicit size budget: " + str(path))
                    skipped.append(dict(path=str(resolved), bytes=size, reason="Oversized dense report not parsed; freshness relies on remaining inventoried metadata and exclusion closures"))
                    continue
                total += size
                if len(files)+1 > max_files or total > max_bytes:
                    raise ValueError("Historical metadata inventory exceeded its frozen resource budget")
                bare_coordinates = "exclusion" in name or "layout" in name
                if path.suffix == ".jsonl":
                    checksum = sha(path)  # Stream hash first; repeated archives need no second parse.
                    cache_key = (checksum, bare_coordinates)
                    if cache_key not in parsed:
                        h = hashlib.sha256()
                        with path.open("rb") as stream:
                            for line in stream:
                                h.update(line)
                                if line.strip():
                                    coordinates(json.loads(line), points, coordinate_list=bare_coordinates)
                        if h.hexdigest() != checksum:
                            raise ValueError("Historical JSONL changed while reading: " + str(path))
                else:
                    raw = path.read_bytes()
                    checksum = hashlib.sha256(raw).hexdigest()
                    cache_key = (checksum, bare_coordinates)
                    if cache_key not in parsed:
                        coordinates(json.loads(raw), points, coordinate_list=bare_coordinates)
                if cache_key in parsed:
                    duplicate_files[str(resolved)] = parsed[cache_key]
                else:
                    parsed[cache_key] = str(resolved)
                files[str(resolved)] = checksum
    if not points:
        raise ValueError("Historical coordinate inventory is empty")
    excluded = [list(xy) for xy in sorted(points)]
    return dict(files_sha256=files, skipped=skipped, metadata_bytes=total,
        duplicate_files=duplicate_files, unique_payloads_parsed=len(parsed),
        excluded_coordinates_m=excluded, excluded_coordinates_sha256=digest(excluded),
        limits=dict(max_files=max_files, max_bytes=max_bytes, max_json_bytes=max_json_bytes),
        scope="Freshness against the inventoried coordinate metadata and its archived exclusion closures, not all possible past placements")


def positions_from_inventory(inventory, geometry, controls, *, seed=SEED):
    from .intergrid_proposer_plan import sample_splits, _grid_points
    canonical, _ = _grid_points(None)
    exclusions = sorted(set(map(tuple, inventory["excluded_coordinates_m"])) |
                        {tuple(row["bucket_xy_m"]) for row in controls} | set(canonical.values()))
    sampled = sample_splits(exclusions, geometry, seed=seed, include_train=False)["test"]
    positions = [dict(row, id=f"fresh-{i:02d}", case=f"fresh-{i:02d}", cohort="fresh")
                 for i, row in enumerate(sampled, 1)]
    if len(positions) != POSITION_COUNT:
        raise ValueError("The predeclared sampler must provide 50 positions")
    return positions, [list(xy) for xy in exclusions]


def checked_controls(parent, report):
    """Use the first confirmed Case10 replicate plus nine unchanged captures."""
    candidates = [record for record in report["records"] if record["kind"] == "preservation"
                  or (record["case"] == "10" and record["kind"] == "confirmation" and record["repeat"] == 1)]
    if len(candidates) != 10 or {r["case"] for r in candidates} != {f"{i:02d}" for i in range(1, 11)}:
        raise ValueError("Expected all ten independently demonstrated control positions")
    result = []
    for record in sorted(candidates, key=lambda r: r["case"]):
        if (not record["admitted"] or not record["audit"]["released"] or not record["audit"]["capture"]
                or record["audit"].get("invalid_physics")):
            raise ValueError("Every preservation control must have an audited capture")
        manifest = copy.deepcopy(record["manifest"])
        validate_manifest(manifest)
        result.append(dict(id="preserve-"+record["case"], case=record["case"], cohort="preservation",
            admitted=True, manifest=manifest, reason=None, planning_s=None,
            bucket_xy_m=record["bucket_xy_m"], source_parent_id=record["id"],
            parameters=parameters(record)))
    return result


def immutable_json(path, value):
    path = Path(path)
    if path.exists():
        raise ValueError("Refusing to overwrite frozen evidence: " + str(path))
    atomic(path, value)


def signed(value):
    value = copy.deepcopy(value)
    value.pop("fingerprint", None)
    value["fingerprint"] = digest(value)
    return value


def verify_fingerprint(value):
    if value.get("fingerprint") != digest({k:v for k,v in value.items() if k != "fingerprint"}):
        raise ValueError("Frozen evidence fingerprint changed")


def sources_now():
    from .corrected_grid import source_manifest
    return source_manifest(Path(__file__).resolve().parents[2])


def verify_all_sources(study):
    if sources_now() != study["source_sha256"]:
        raise ValueError("Computational source changed after the placements and planner were frozen")


def study_at(output, *, verify_files=True):
    output = Path(output)
    study = read(output/"study.json")
    verify_fingerprint(study)
    if study.get("version") != VERSION or study["rule"] != RULE:
        raise ValueError("Unknown study version or changed single-attempt rule")
    positions = read(output/"positions.json")
    if sha(output/"positions.json") != study["positions_sha256"] or positions != study["positions"]:
        raise ValueError("Frozen positions changed")
    if verify_files:
        for path, checksum in study["planner_files_sha256"].items():
            if sha(Path(path)) != checksum:
                raise ValueError("Frozen planner input changed: " + path)
        for key, filename in (("contract_sha256", "contract.json"), ("report_sha256", "report.json"), ("audit_sha256", "audit.json")):
            if sha(Path(study["controls_binding"]["directory"])/filename) != study["controls_binding"][key]:
                raise ValueError("Audited control ancestor changed")
    return study


def validate_slots(contract):
    entries = contract["shots"]
    if len(entries) != POSITION_COUNT+CONTROL_COUNT:
        raise ValueError("All 50 attempts and ten controls must remain in the denominator")
    seen, buckets = set(), {"fresh":set(), "preservation":set()}
    for slot in entries:
        identifier = slot["id"]
        if not isinstance(identifier, str) or not ID_PATTERN.fullmatch(identifier) or identifier in seen:
            raise ValueError("Unique safe trial IDs required")
        seen.add(identifier)
        cohort = slot["cohort"]
        if cohort not in buckets or type(slot["admitted"]) is not bool:
            raise ValueError("Known cohort and explicit admission flag required")
        xy = slot["bucket_xy_m"]
        if not isinstance(xy,list) or len(xy)!=2 or any(type(x) not in (int,float) or not math.isfinite(x) for x in xy):
            raise ValueError("Finite frozen bucket XY required")
        if tuple(xy) in buckets[cohort]:
            raise ValueError("Duplicate position within a cohort")
        buckets[cohort].add(tuple(xy))
        planning = slot["planning_s"]
        if cohort == "fresh":
            if type(planning) not in (int,float) or not math.isfinite(planning) or planning < 0:
                raise ValueError("Every fresh attempt needs measured CPU planning time")
        elif planning is not None or not slot["admitted"]:
            raise ValueError("Known controls bypass planning and retain their checked shot")
        manifest = slot.get("manifest")
        if slot["admitted"] != (manifest is not None):
            raise ValueError("Admission must agree with authenticated path presence")
        if manifest:
            validate_manifest(manifest)
            if manifest["scene_sha256"] != digest(contract["scene"]) or manifest["request"]["bucket_xy_m"] != xy:
                raise ValueError("Prepared path scene or bucket differs from the frozen trial")
        elif not slot.get("reason"):
            raise ValueError("A declined attempt must retain its explicit reason")
    for cohort, expected in (("fresh", {f"fresh-{i:02d}" for i in range(1,51)}),
                             ("preservation", {f"{i:02d}" for i in range(1,11)})):
        if {r["case"] for r in entries if r["cohort"]==cohort} != expected:
            raise ValueError("Frozen case set is incomplete")
    if buckets["fresh"] & buckets["preservation"]:
        raise ValueError("Fresh positions overlap known controls")
    return entries


def slots(contract):
    return contract["shots"]


def contract_at(output):
    output = Path(output)
    study = study_at(output)
    contract = read(output/"contract.json")
    verify_fingerprint(contract)
    if (contract.get("version") != CONTRACT_VERSION or contract["physics_substeps"] != 64
            or contract["study_sha256"] != sha(output/"study.json") or contract["stage"] != "evaluation"):
        raise ValueError("Prepared contract must descend from the frozen fresh-position study")
    for key in ("scene","assets","calibration","identity","home","prior","parent_bindings","motion_protocol","source_sha256"):
        if contract[key] != study[key]:
            raise ValueError("Preparation changed frozen context: " + key)
    entries = validate_slots(contract)
    declared = {row["case"]:row for row in study["positions"]}
    for slot in entries:
        if slot["cohort"] == "fresh":
            if slot["bucket_xy_m"] != declared[slot["case"]]["bucket_xy_m"]:
                raise ValueError("Planner changed a frozen test placement")
            directory=output/"preparation"/slot["id"]
            receipt=read(directory/"completed.json")
            if receipt["study_sha256"] != sha(output/"study.json") or receipt["slot"] != slot:
                raise ValueError("Prepared trial does not match its single planning receipt")
            if sha(directory/"result.json") != receipt["result_sha256"]:
                raise ValueError("Planning evidence changed")
        else:
            expected=next(row for row in study["controls"] if row["case"] == slot["case"])
            if slot != expected:
                raise ValueError("Preparation changed a successful preservation control")
    for path, checksum in contract["preparation_files_sha256"].items():
        if sha(contained(output,path)) != checksum:
            raise ValueError("Prepared request or proof changed: " + path)
    return contract


def summarize(records):
    def group(rows):
        planning=[r["planning_s"] for r in rows if r["planning_s"] is not None]
        return dict(positions=len(rows), admitted=sum(r["admitted"] for r in rows),
            released=sum(r["audit"]["released"] for r in rows), captures=sum(r["audit"]["capture"] for r in rows),
            capture_rate=sum(r["audit"]["capture"] for r in rows)/len(rows) if rows else 0.,
            setup_declined=sum(not r["admitted"] for r in rows),
            release_blocked=sum(r["admitted"] and not r["audit"]["released"] for r in rows),
            flight_misses=sum(r["audit"]["released"] and not r["audit"]["capture"] and not r["audit"].get("invalid_physics",False) for r in rows),
            invalid_physics=sum(r["audit"].get("invalid_physics",False) for r in rows),
            planning_s=dict(mean=float(np.mean(planning)),median=float(np.median(planning)),p90=sorted(planning)[math.ceil(.9*len(planning))-1],
                maximum=max(planning),total=sum(planning)) if planning else None)
    return {cohort:group([row for row in records if row["cohort"]==cohort]) for cohort in ("fresh","preservation")}

def run(output, wait_s=300, batch_size=32):
    from .corrected_grid import source_manifest
    from .driven_environment import DrivenEnvironment, PROTOCOL, save_driven_batch
    from .driven_motion_study import audit_assets, native_identity
    from .expanded_actions import WIDE_BOUNDS
    from .gpu_slot import gpu_slot
    from .intergrid_system_study import require_storage

    output = Path(output)
    contract = contract_at(output)
    verify_all_sources(study_at(output))
    source = source_manifest(Path(__file__).resolve().parents[2])
    if contract["motion_protocol"] != PROTOCOL:
        raise ValueError("Frozen motion protocol differs from the unchanged executor")
    verify_sources(contract, source)
    audit_assets(contract)
    verify_placement_freeze(output, study_at(output))
    verify_selected_paths(output, contract)
    prepared = [slot for slot in slots(contract) if slot["admitted"]]
    groups = chunks(prepared, batch_size)
    root = output / "batches"
    root.mkdir(exist_ok=True)

    def progress(event):
        atomic(output / "progress.json", event)
        print(json.dumps(event, allow_nan=False), flush=True)

    require_storage(output)
    # Resume only completed batches. An interrupted partial rollout is never
    # silently rerun and presented as a first attempt.
    pending = []
    for index, group in enumerate(groups):
        directory = root / f"{index:03d}"
        if directory.exists():
            started = read(directory / "started.json")
            if (started["contract_sha256"] != sha(output / "contract.json")
                    or started["trial_ids"] != [slot["id"] for slot in group]
                    or not (directory / "completed.json").is_file()):
                raise ValueError("Partial or mismatched batch requires review: " + str(directory))
            completed = read(directory / "completed.json")
            if completed["measurement_sha256"] != sha(directory / "driven-measurement.json"):
                raise ValueError("Completed measurement changed")
        else:
            pending.append((index, group, directory))
    if pending:
        with gpu_slot("/home/kadir/sircus-isaac/scene.lock", timeout_s=wait_s, poll_s=1, notify=progress):
            for index, group, directory in pending:
                directory.mkdir(exist_ok=False)
                atomic(directory / "started.json", dict(version=VERSION, contract_sha256=sha(output / "contract.json"),
                    source_sha256=source, motion_protocol=PROTOCOL, trial_ids=[slot["id"] for slot in group],
                    request_fingerprints=[slot["manifest"]["fingerprint"] for slot in group]))
                env = DrivenEnvironment(contract["scene"], Path(contract["assets"]),
                    contract["calibration"]["score_config"], n=len(group), bounds=WIDE_BOUNDS, substeps=64)
                observed = dict(effective_options=env.effective_options, compiled_geometry=env.compiled_geometry,
                                scene_sha256=digest(env.scene), board_mode=env.board_mode, gravity_mode=env.gravity_mode)
                if observed != parent_identity(contract):
                    raise ValueError("Native options or compiled geometry differ from the parent experiment")
                rows, timing = env.run([slot["manifest"] for slot in group], record=True,
                    progress=lambda event: progress(dict(event, batch=index, batch_count=len(groups))))
                trial_ids = np.asarray([slot["id"] for slot in group])
                env.last_arrays["trial_ids"] = trial_ids
                env.last_motion_arrays["trial_ids"] = trial_ids
                for slot, row in zip(group, rows, strict=True):
                    row["execution_trial_id"] = slot["id"]
                save_driven_batch(env, rows, timing, directory)
                if native_identity(read(directory / "driven-measurement.json"), contract) != observed:
                    raise ValueError("Recorded native identity differs from actual environment")
                atomic(directory / "completed.json", dict(version=VERSION,
                    measurement_sha256=sha(directory / "driven-measurement.json"), trial_ids=trial_ids.tolist(),
                    released=sum(bool(row["native_release"]) for row in rows),
                    captures=sum(bool(row.get("route_success")) and not row.get("invalid_physics", False) for row in rows)))
                del env
    progress(dict(status="completed", stage=contract["stage"], requests=len(slots(contract)),
                  admitted=len(prepared), setup_declined=len(slots(contract))-len(prepared), batches=len(groups)))



def audit(output):
    from .driven_motion_audit import audit_motion, audit_flight
    from .driven_motion_study import audit_assets, native_identity
    from .driven_environment import PROTOCOL
    output = Path(output)
    contract = contract_at(output)
    verify_all_sources(study_at(output))
    verify_placement_freeze(output, study_at(output))
    verify_selected_paths(output, contract)
    ordered = {slot["id"]: slot for slot in slots(contract)}
    records = {}
    evidence = {}
    checks_count = 0
    for directory in sorted((output / "batches").glob("[0-9][0-9][0-9]")):
        started = read(directory / "started.json")
        completed = read(directory / "completed.json")
        measurement = read(directory / "driven-measurement.json")
        if (started["contract_sha256"] != sha(output / "contract.json")
                or completed["measurement_sha256"] != sha(directory / "driven-measurement.json")):
            raise ValueError("Execution or measurement identity changed")
        if started["motion_protocol"] != contract["motion_protocol"] or started["motion_protocol"] != PROTOCOL:
            raise ValueError("Actuator motion or settle protocol changed")
        verify_sources(contract, started["source_sha256"])
        if started["source_sha256"] != contract["source_sha256"]:
            raise ValueError("Execution used a different frozen computational producer")
        if native_identity(measurement, contract) != parent_identity(contract):
            raise ValueError("Recovery runtime physics differs from the parent")
        group = [ordered[identifier] for identifier in started["trial_ids"]]
        if (started["request_fingerprints"] != [slot["manifest"]["fingerprint"] for slot in group]
                or completed["trial_ids"] != started["trial_ids"] or len(measurement["rows"]) != len(group)):
            raise ValueError("Batch trial selection/order changed")
        with np.load(directory / "driven-flight.npz", allow_pickle=False) as archive:
            flight = {key: archive[key] for key in archive.files}
        with np.load(directory / "driven-motion.npz", allow_pickle=False) as archive:
            motion = {key: archive[key] for key in archive.files}
        for index, (slot, row) in enumerate(zip(group, measurement["rows"], strict=True)):
            identifier = slot["id"]
            if identifier in records or not slot["admitted"]:
                raise ValueError("Duplicate execution or execution of a declined trial")
            if (row["id"] != slot["manifest"]["request"]["id"] or row["execution_trial_id"] != identifier
                    or str(flight["trial_ids"][index]) != identifier or str(motion["trial_ids"][index]) != identifier
                    or str(flight["record_ids"][index]) != row["id"] or str(motion["record_ids"][index]) != row["id"]):
                raise ValueError("Measured world is not bound to its authenticated trial")
            for prefix, filename in (("native", "driven-flight.npz"), ("motion", "driven-motion.npz")):
                if (row[prefix+"_cache_file"] != filename or row[prefix+"_cache_row"] != index
                        or row[prefix+"_cache_sha256"] != sha(directory / filename)):
                    raise ValueError("Measured archive changed")
            verified = audit_flight(slot["manifest"], row, flight, index, contract["scene"], contract["calibration"]["score_config"])
            verified["motion"] = audit_motion(slot["manifest"], row, motion, index,
                                               scene=contract["scene"], assets=Path(contract["assets"]))
            checks_count += verified["checks_count"] + verified["motion"]["checks_count"]
            records[identifier] = dict(slot, row=row, audit=verified, batch=str(directory.relative_to(output)), world_index=index)
        for path in directory.iterdir():
            if path.suffix in (".json", ".npz"):
                evidence[str(path.relative_to(output))] = sha(path)
    for slot in slots(contract):
        if not slot["admitted"]:
            records[slot["id"]] = dict(slot, row=None, audit=dict(passed=True, checks_count=1, released=False,
                capture=False, route="setup_declined", invalid_physics=False), batch=None, world_index=None)
            checks_count += 1
        elif slot["id"] not in records:
            raise ValueError("Incomplete native trial: " + slot["id"])
    ordered_records = [records[identifier] for identifier in ordered]
    report = dict(version=VERSION, status="completed", stage=contract["stage"], contract_sha256=sha(output / "contract.json"),
                  records=ordered_records, summary=summarize(ordered_records), physics_substeps=64,
                  training_performed=False, promoted=False, asset_verification=audit_assets(contract))
    atomic(output / "report.json", report)
    atomic(output / "audit.json", dict(version=VERSION, status="passed", checks_count=checks_count,
        contract_sha256=sha(output / "contract.json"), report_sha256=sha(output / "report.json"), evidence=evidence,
        summary=report["summary"]))
    return report


def audited_report(output):
    output = Path(output)
    contract = contract_at(output)
    report, receipt = read(output / "report.json"), read(output / "audit.json")
    if (receipt["status"] != "passed" or receipt["report_sha256"] != sha(output / "report.json")
            or receipt["contract_sha256"] != sha(output / "contract.json") or report["contract_sha256"] != sha(output / "contract.json")):
        raise ValueError("Completed immutable independent audit required")
    for name, checksum in receipt["evidence"].items():
        if sha(contained(output, name)) != checksum:
            raise ValueError("Audited execution evidence changed: " + name)
    return contract, report, receipt




def cpu_only():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Freeze, prepare and audit require CUDA_VISIBLE_DEVICES='' (CPU only)")


def planner_from_command(command, evidence_dir, recovery_confirmation, last_confirmation):
    from .interactive_driven_server import parser
    from .interactive_motion_planner import build_motion_planner
    argv = read(command)
    if not isinstance(argv,list) or "-m" not in argv:
        raise ValueError("Saved explicit simulation argv required")
    module_index=argv.index("-m")
    if argv[module_index+1] != "sircus.mjlab.interactive_driven_server":
        raise ValueError("Expected the existing measured-motion simulation launch")
    args=parser().parse_args(argv[module_index+2:])
    args.evidence_dir=Path(evidence_dir)
    return build_motion_planner(args,Path(evidence_dir),Path(recovery_confirmation),Path(last_confirmation))


def freeze(output, command, recovery_confirmation, last_confirmation, history_roots):
    from .driven_last_miss_study import audited_report as last_report
    from .driven_motion_study import audit_assets
    from .intergrid_layouts import _placement_geometry
    cpu_only()
    output,command=Path(output),Path(command)
    if output.exists():
        raise ValueError("Freeze requires a new study directory")
    parent,report,receipt=last_report(last_confirmation)
    controls=checked_controls(parent,report)
    audit_assets(parent)
    output.mkdir(parents=True,exist_ok=False)
    immutable_json(output/"command.json",read(command))
    planner,binding=planner_from_command(output/"command.json",output/"freeze-planner",
                                        recovery_confirmation,last_confirmation)
    try:
        files=copy.deepcopy(binding["files_sha256"])
        if not files:
            raise ValueError("Planner must expose its frozen model and input files")
        for path,checksum in files.items():
            if not Path(path).is_absolute() or sha(Path(path)) != checksum:
                raise ValueError("Planner file binding must match an absolute unchanged source")
        inventory=history_inventory(history_roots,exclude=[output])
        geometry=_placement_geometry(parent["scene"],Path(parent["assets"]))
        positions,excluded=positions_from_inventory(inventory,geometry,controls)
        immutable_json(output/"history.json",inventory)
        immutable_json(output/"positions.json",positions)
        frozen={key:copy.deepcopy(parent[key]) for key in
                ("scene","assets","calibration","identity","home","prior","parent_bindings","motion_protocol")}
        frozen.update(version=VERSION,rule=RULE,source_sha256=sources_now(),seed=SEED,
            planner_binding=binding,planner_files_sha256=files,planner_id="motion",
            command_sha256=sha(output/"command.json"),history_sha256=sha(output/"history.json"),
            history_roots=[str(Path(p).resolve()) for p in history_roots],
            recovery_confirmation=str(Path(recovery_confirmation).resolve()),last_confirmation=str(Path(last_confirmation).resolve()),
            controls_binding=dict(directory=str(Path(last_confirmation).resolve()),contract_sha256=sha(Path(last_confirmation)/"contract.json"),
                report_sha256=sha(Path(last_confirmation)/"report.json"),audit_sha256=sha(Path(last_confirmation)/"audit.json"),
                checks_count=receipt["checks_count"]),controls=controls,positions=positions,
            positions_sha256=sha(output/"positions.json"),geometry=geometry,excluded_coordinates_m=excluded,
            excluded_coordinates_sha256=digest(excluded),
            scope="One selected shot on 50 placements at least 5 mm from inventoried prior coordinates, plus ten exact known controls; not exhaustive table coverage")
        frozen=signed(frozen)
        immutable_json(output/"study.json",frozen)
        return frozen
    finally:
        planner.close()


def verify_placement_freeze(output,study):
    output=Path(output)
    if sha(output/"history.json") != study["history_sha256"] or sha(output/"command.json") != study["command_sha256"]:
        raise ValueError("Frozen history or launch arguments changed")
    observed,excluded=positions_from_inventory(read(output/"history.json"),study["geometry"],study["controls"],seed=study["seed"])
    if observed != study["positions"] or excluded != study["excluded_coordinates_m"] or digest(excluded)!=study["excluded_coordinates_sha256"]:
        raise ValueError("Positions are not the predeclared outcome-independent stratified sample")
    return True


def prepare(output):
    from .interactive_motion_planner import prepare_motion_shot
    cpu_only()
    output=Path(output)
    study=study_at(output)
    verify_all_sources(study)
    verify_placement_freeze(output,study)
    if (output/"contract.json").exists():
        return contract_at(output)
    planner,binding=planner_from_command(output/"command.json",output/"planning-evidence",
        study["recovery_confirmation"],study["last_confirmation"])
    entries=[]
    try:
        if binding != study["planner_binding"]:
            raise ValueError("Planner, model, correction bank or rule changed after freezing")
        for position in study["positions"]:
            identifier=position["id"]
            directory=output/"preparation"/identifier
            if directory.exists():
                if not (directory/"completed.json").is_file():
                    raise ValueError("Interrupted planning call requires review; no silent retry: "+identifier)
                receipt=read(directory/"completed.json")
                if receipt["study_sha256"]!=sha(output/"study.json") or receipt["result_sha256"]!=sha(directory/"result.json"):
                    raise ValueError("Completed planning receipt changed")
                entries.append(receipt["slot"])
                continue
            directory.mkdir(parents=True,exist_ok=False)
            immutable_json(directory/"started.json",dict(study_sha256=sha(output/"study.json"),position=position,
                planner_binding_sha256=digest(binding),attempt=1))
            started=time.monotonic()
            # Exceptions leave a started marker and stop the study. They are
            # not converted into a new planning attempt or hidden retry.
            result=prepare_motion_shot(planner,position["bucket_xy_m"],
                progress=lambda event: print(json.dumps(dict(case=identifier,planning=event),allow_nan=False),flush=True))
            planning_s=time.monotonic()-started
            manifest=result.get("manifest")
            if manifest is not None:
                request=Path(result["request_file"]).resolve(); proof=Path(result["proof_root"]).resolve()
                if not request.is_relative_to(output.resolve()) or not proof.is_relative_to(output.resolve()):
                    raise ValueError("Selected request and proof must remain inside immutable study evidence")
                checked=extract_checked_path(request,proof,home=study["home"],scene=study["scene"],sources=study["prior"]["records"])
                if checked != manifest:
                    raise ValueError("Planner selected manifest differs from independently authenticated path")
            slot=dict(id=identifier,case=identifier,cohort="fresh",bucket_xy_m=position["bucket_xy_m"],
                admitted=manifest is not None,manifest=manifest,planning_s=planning_s,
                reason=None if manifest else result.get("reason") or result.get("preview",{}).get("reason") or result["status"],
                source_parent_id=None,parameters=parameters(dict(manifest=manifest)) if manifest else None,
                request_file=str(request.relative_to(output.resolve())) if manifest else None,
                proof_root=str(proof.relative_to(output.resolve())) if manifest else None)
            immutable_json(directory/"result.json",result)
            immutable_json(directory/"completed.json",dict(study_sha256=sha(output/"study.json"),
                result_sha256=sha(directory/"result.json"),slot=slot))
            entries.append(slot)
            print(json.dumps(dict(stage="preparing",completed=len(entries),positions=50,admitted=sum(r["admitted"] for r in entries),
                case=identifier,planning_s=planning_s),allow_nan=False),flush=True)
        entries.extend(copy.deepcopy(study["controls"]))
        evidence={str(path.relative_to(output)):sha(path) for branch in ("preparation","planning-evidence")
                  for path in sorted((output/branch).rglob("*.json")) if path.is_file()}
        contract={key:copy.deepcopy(study[key]) for key in
            ("scene","assets","calibration","identity","home","prior","parent_bindings","motion_protocol","source_sha256")}
        contract.update(version=CONTRACT_VERSION,stage="evaluation",physics_substeps=64,rule=RULE,
            study_sha256=sha(output/"study.json"),planner_binding_sha256=digest(binding),shots=entries,
            preparation_files_sha256=evidence,maximum_native_releases=sum(r["admitted"] for r in entries))
        contract=signed(contract);validate_slots(contract)
        immutable_json(output/"contract.json",contract)
        return contract
    finally:
        planner.close()


def verify_selected_paths(output,contract):
    output=Path(output)
    for slot in slots(contract):
        if slot["cohort"]=="fresh" and slot["admitted"]:
            observed=extract_checked_path(contained(output,slot["request_file"]),output/slot["proof_root"],
                home=contract["home"],scene=contract["scene"],sources=contract["prior"]["records"])
            if observed!=slot["manifest"]:
                raise ValueError("Prepared full approach path changed: "+slot["id"])
    return True


def publish(output,destination):
    output,destination=Path(output),Path(destination)
    contract,report,receipt=audited_report(output)
    study=study_at(output)
    replay_dir=destination.parent/"fresh50-replays"
    replay_dir.mkdir(parents=True,exist_ok=True)
    replays,results={},[]
    for record in report["records"]:
        identifier=record["id"];row=record["row"];verified=record["audit"]
        setting=parameters(record) if record["admitted"] else None
        result=dict(id=identifier,case=record["case"],cohort=record["cohort"],bucket_xy_m=record["bucket_xy_m"],
            admitted=record["admitted"],released=verified["released"],capture=verified["capture"],
            invalid_physics=verified.get("invalid_physics",False),retention_s=verified.get("max_retention_s",0.),
            outcome=verified["route"] if verified["capture"] else "invalid_physics" if verified.get("invalid_physics")
                else "flight_miss" if verified["released"] else "release_blocked" if record["admitted"] else "setup_declined",
            reason=row.get("release_block_reason") if row else record.get("reason"),planning_s=record["planning_s"],
            parameters=setting,replay_url=None,replay_sha256=None)
        if row:
            with np.load(contained(output/record["batch"],row["native_cache_file"]),allow_pickle=False) as archive:
                times=archive["time_s"][::256];positions=archive["position_m"][::256,record["world_index"]]
            targets=record["manifest"]["targets"];movie=row["motion_trace"]
            decision=movie["release_time"] if movie["released"] else row["approach_duration_s"]+row["settling_duration_s"]
            endpoint=next(frame for frame in reversed(movie["frames"]) if frame["time"]<=decision+1e-9)
            replay=dict(status="completed" if verified["released"] else "blocked",bucket_xy_m=record["bucket_xy_m"],
                configuration=dict(board_center_m=setting["board_center_m"],
                    board_normal=np.asarray(targets["board_world"])[:3,2].tolist(),
                    board_quaternion_wxyz=setting["board_quaternion_wxyz"],release_center_m=setting["release_center_m"],
                    q10=setting["q10_rad"],q14=setting["q14_rad"],tilt_deg=setting["board_tilt_deg"],gap_m=setting["drop_gap_m"],
                    link_positions10=endpoint["link_positions10"],link_positions14=endpoint["link_positions14"]),
                **{key:result[key] for key in ("capture","released","outcome","reason","retention_s")},
                trajectory=[dict(time=float(t),ball=p.tolist()) for t,p in zip(times,positions,strict=True)] if verified["released"] else [],
                motion_trace=movie,idealized_grasp=True,settle_gate=row["settle_gate"],
                approach_duration_s=row["approach_duration_s"],settling_duration_s=row["settling_duration_s"],
                provenance=dict(trial_id=identifier,native_cache_sha256=row["native_cache_sha256"],
                    motion_cache_sha256=row["motion_cache_sha256"],report_sha256=sha(output/"report.json"),
                    audit_sha256=sha(output/"audit.json"),request_sha256=record["manifest"]["request_sha256"],substeps=64,
                    scope="Measured actuator motion with idealized carried ball; one frozen decision, no outcome retry"))
            path=replay_dir/(identifier+".json")
            raw=(json.dumps(replay,separators=(",",":"),allow_nan=False)+"\n").encode()
            if path.exists() and path.read_bytes()!=raw:
                raise ValueError("Refusing to replace a different measured replay")
            if not path.exists():path.write_bytes(raw)
            replays[identifier]=dict(file=path.name,sha256=sha(path))
            result.update(replay_url="/api/driven-fresh50-replays/"+identifier,replay_sha256=sha(path),
                settle_gate=row["settle_gate"],approach_duration_s=row["approach_duration_s"],
                settling_duration_s=row["settling_duration_s"],duration_s=movie["frames"][-1]["time"])
        results.append(result)
    atomic(replay_dir/"manifest.json",dict(version="sircus-driven-fresh50-replay-manifest-v1",replays=replays))
    payload=dict(version=DISPLAY_VERSION,status="completed",audit_status="passed",positions=50,control_positions=10,
        attempts_per_position=1,physics_substeps=64,planner_id="motion",training_performed=False,promoted=False,
        results=results,summary=report["summary"],checks_count=receipt["checks_count"],
        provenance=dict(study_sha256=sha(output/"study.json"),contract_sha256=sha(output/"contract.json"),
            positions_sha256=study["positions_sha256"],report_sha256=sha(output/"report.json"),audit_sha256=sha(output/"audit.json"),
            replay_manifest_sha256=sha(replay_dir/"manifest.json"),planner_binding_sha256=digest(study["planner_binding"]),
            source_sha256=digest(study["source_sha256"]),rule_sha256=digest(RULE)),
        interpretation="Single frozen motion-aware planner evaluated once at each of 50 previously unsampled placements; ten known controls reported separately. No retraining, noise qualification or automatic live promotion.")
    atomic(destination,payload)
    return payload


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase",required=True,choices=("freeze","prepare","run","audit","export"))
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--command",type=Path)
    p.add_argument("--recovery-confirmation",type=Path)
    p.add_argument("--last-confirmation",type=Path)
    p.add_argument("--history-root",type=Path,action="append",default=[])
    p.add_argument("--display",type=Path)
    p.add_argument("--batch-size",type=int,default=32)
    p.add_argument("--wait-s",type=int,default=300)
    a=p.parse_args()
    if a.phase=="freeze":
        if not all((a.command,a.recovery_confirmation,a.last_confirmation,a.history_root)):
            p.error("freeze needs command, both confirmations and history roots")
        result=freeze(a.output,a.command,a.recovery_confirmation,a.last_confirmation,a.history_root)
        print(json.dumps(dict(stage="frozen",positions=len(result["positions"]),controls=len(result["controls"]),fingerprint=result["fingerprint"])))
    elif a.phase=="prepare":
        result=prepare(a.output);print(json.dumps(dict(stage="prepared",admitted=result["maximum_native_releases"],requests=len(result["shots"]))))
    elif a.phase=="run":run(a.output,a.wait_s,a.batch_size)
    elif a.phase=="audit":
        cpu_only();print(json.dumps(audit(a.output)["summary"]))
    else:
        if a.display is None:p.error("export needs --display")
        print(json.dumps(publish(a.output,a.display)["summary"]))


if __name__=="__main__":main()
