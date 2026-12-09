"""Run, independently audit and publish finite actuator-driven shot recovery.

Only authenticated prepared paths are executed. This does not train a policy,
change the native protocol, or promote a new interactive planner.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import re

import numpy as np

from .benchmark_verify import contained, digest, read, sha
from .driven_path_protocol import validate_manifest
from .sweep_worker import atomic

VERSION = "sircus-driven-recovery-study-v1"
DISPLAY_VERSION = "sircus-driven-recovery-display-v1"
ID_PATTERN = re.compile(r"[a-z0-9][a-z0-9-]{0,79}\Z")
KINDS = {"search", "original", "preservation", "confirmation"}
KIND_NAMES = {"candidate": "search", "parent-control": "original", "preserved-control": "preservation"}
CONFIRMATION_RULE = dict(
    eligible="Audited admitted search shots with board-first capture and no invalid physics",
    ranking=["highest route_quality", "smallest closest_opening_distance_m", "lexicographic trial ID"],
    winners_per_case=1, fresh_repeats_per_winner=3, unchanged_target_repeats=3,
    unchanged_success_controls=7, unchanged_known_miss_controls=1,
    scope="Exact deterministic repeats; unselected discovery captures remain screening-only",
)


def slots(contract):
    return [dict(slot, kind=KIND_NAMES.get(slot["kind"], slot["kind"]),
                 parent_id=slot.get("parent_id", slot.get("source_parent_id"))) for slot in contract["shots"]]


def parent_identity(contract):
    return contract["parent_bindings"]["native_identity"]


def validate_slots(contract):
    entries = slots(contract)
    if not isinstance(entries, list) or not entries or len(entries) > 512:
        raise ValueError("A nonempty bounded frozen trial list is required")
    seen = set()
    for slot in entries:
        identifier = slot["id"]
        if not isinstance(identifier, str) or not ID_PATTERN.fullmatch(identifier) or identifier in seen:
            raise ValueError("Unique safe trial IDs required")
        seen.add(identifier)
        if slot["kind"] not in KINDS or slot["case"] not in {f"{i:02d}" for i in range(1, 11)}:
            raise ValueError("Unknown trial kind or parent case")
        if type(slot["repeat"]) is not int or slot["repeat"] < 0:
            raise ValueError("Explicit nonnegative repeat index required")
        manifest = slot.get("manifest")
        if bool(slot["admitted"]) != (manifest is not None):
            raise ValueError("Admission must agree with presence of an authenticated path")
        if manifest is not None:
            validate_manifest(manifest)
            if manifest["scene_sha256"] != digest(contract["scene"]):
                raise ValueError("Prepared path scene differs from the study")
            if manifest["request"]["bucket_xy_m"] != slot["bucket_xy_m"]:
                raise ValueError("Prepared path target differs from frozen trial")
    return entries


def contract_at(output):
    contract = read(Path(output) / "contract.json")
    if digest({key: value for key, value in contract.items() if key != "fingerprint"}) != contract["fingerprint"]:
        raise ValueError("Recovery contract changed after freezing")
    if (contract.get("version") != "sircus-driven-recovery-contract-v1"
            or contract["physics_substeps"] != 64 or contract["stage"] not in ("search", "confirmation")):
        raise ValueError("Explicit search/confirmation at native64 required")
    validate_slots(contract)
    return contract


def chunks(items, count=32):
    if type(count) is not int or not 1 <= count <= 32:
        raise ValueError("Native batch size must be1..32")
    return [items[i:i+count] for i in range(0, len(items), count)]


def verify_sources(contract, observed):
    """The preparation freezes unchanged physics sources from the parent run."""
    expected = contract["parent_bindings"]["common_physics_source_sha256"]
    if not expected:
        raise ValueError("Frozen parent physics source identity required")
    for name, checksum in expected.items():
        if observed.get(name) != checksum:
            raise ValueError("Parent physics or scoring source changed: " + name)


def run(output, wait_s=300, batch_size=32):
    from .corrected_grid import source_manifest
    from .driven_environment import DrivenEnvironment, PROTOCOL, save_driven_batch
    from .driven_motion_study import audit_assets, native_identity
    from .expanded_actions import WIDE_BOUNDS
    from .gpu_slot import gpu_slot
    from .intergrid_system_study import require_storage

    output = Path(output)
    contract = contract_at(output)
    source = source_manifest(Path(__file__).resolve().parents[2])
    if contract["motion_protocol"] != PROTOCOL:
        raise ValueError("Frozen motion protocol differs from the unchanged executor")
    verify_sources(contract, source)
    audit_assets(contract)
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


def summarize(records, *, cases=("04", "06")):
    def group(rows):
        return dict(requests=len(rows), admitted=sum(row["admitted"] for row in rows),
                    released=sum(row["audit"]["released"] for row in rows),
                    captures=sum(row["audit"]["capture"] for row in rows),
                    invalid_physics=sum(row["audit"].get("invalid_physics", False) for row in rows),
                    setup_declined=sum(not row["admitted"] for row in rows),
                    release_blocked=sum(row["admitted"] and not row["audit"]["released"] for row in rows))
    confirmed = {}
    for row in records:
        if row["kind"] == "confirmation":
            confirmed.setdefault((row["case"], row["parent_id"]), []).append(row)
    groups = [dict(case=case, parent_id=parent, **group(rows),
                   three_of_three=len(rows) == 3 and all(row["audit"]["capture"] for row in rows))
              for (case, parent), rows in sorted(confirmed.items())]
    return dict(overall=group(records), confirmation_groups=groups,
                by_kind={kind: group([row for row in records if row["kind"] == kind]) for kind in sorted(KINDS)},
                by_case=[dict(case=case, **group([row for row in records if row["case"] == case and row["kind"] != "preservation"]))
                         for case in cases])


def audit(output, *, cases=("04", "06"), version=VERSION):
    from .driven_motion_audit import audit_motion, audit_flight
    from .driven_motion_study import audit_assets, native_identity
    from .driven_environment import PROTOCOL
    output = Path(output)
    contract = contract_at(output)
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
    report = dict(version=version, status="completed", stage=contract["stage"], contract_sha256=sha(output / "contract.json"),
                  records=ordered_records, summary=summarize(ordered_records, cases=cases), physics_substeps=64,
                  training_performed=False, promoted=False, asset_verification=audit_assets(contract))
    atomic(output / "report.json", report)
    atomic(output / "audit.json", dict(version=version, status="passed", checks_count=checks_count,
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


def select_winners(records, *, cases=("04", "06")):
    """Predeclared deterministic ranking of screening captures, never test data."""
    winners = {}
    for case in cases:
        eligible = [record for record in records if record["case"] == case and record["kind"] == "search"
                    and record["admitted"] and record["audit"]["capture"]
                    and record["audit"]["released"] and not record["audit"].get("invalid_physics", False)]
        for record in eligible:
            if (not math.isfinite(record["row"]["closest_opening_distance_m"])
                    or record["row"]["route_quality"] not in (1, 2)):
                raise ValueError("Captured screening shot lacks valid ranking evidence")
        if eligible:
            winners[case] = min(eligible, key=lambda record: (-record["row"]["route_quality"],
                record["row"]["closest_opening_distance_m"], record["id"]))
    return winners


def freeze_confirmation(search, destination):
    """Freeze fresh repeats only after screening audit, preserving every parent."""
    from .corrected_grid import source_manifest
    from .driven_recovery_prepare import control_slot
    search, destination = Path(search), Path(destination)
    contract, report, _ = audited_report(search)
    if contract["stage"] != "search" or destination.exists():
        raise ValueError("A new confirmation directory and an audited search are required")
    parent_dir = Path(contract["parent_bindings"]["directory"])
    if sha(parent_dir / "contract.json") != contract["parent_bindings"]["contract_sha256"]:
        raise ValueError("Original ten-position parent contract changed")
    parent = read(parent_dir / "contract.json")
    winners = select_winners(report["records"])
    selected = []
    for case in ("04", "06"):
        if case in winners:
            winner = winners[case]
            for repeat in range(1, 4):
                selected.append(dict(id=f"confirm-{case}-r{repeat}", case=case, kind="confirmation", repeat=repeat,
                    admitted=True, reason=None, manifest=copy.deepcopy(winner["manifest"]),
                    bucket_xy_m=copy.deepcopy(winner["bucket_xy_m"]), parameters=parameters(winner),
                    source_parent_id=winner["id"], parent_id=winner["id"]))
        original = next(slot for slot in slots(contract) if slot["case"] == case and slot["kind"] == "original")
        for repeat in range(1, 4):
            selected.append(dict(copy.deepcopy(original), id=f"confirm-parent-{case}-r{repeat}", repeat=repeat))
    for original in slots(contract):
        if original["kind"] == "preservation":
            selected.append(dict(copy.deepcopy(original), id=f"confirm-preserve-{original['case']}-r0", repeat=0))
    known_miss = next(shot for shot in parent["shots"] if shot["case"] == "10")
    known = control_slot(known_miss, "parent-control")
    known.update(id="confirm-known-10-r0", kind="original")
    selected.append(known)
    frozen = copy.deepcopy(contract)
    frozen.pop("fingerprint", None)
    frozen.update(stage="confirmation", phase="confirmation", shots=selected,
        maximum_native_releases=len(selected), confirmation_rule=CONFIRMATION_RULE,
        confirmation_from=dict(directory=str(search.resolve()), contract_sha256=sha(search / "contract.json"),
            report_sha256=sha(search / "report.json"), audit_sha256=sha(search / "audit.json")),
        selected_winners={case: record["id"] for case, record in winners.items()},
        source_sha256=source_manifest(Path(__file__).resolve().parents[2]),
        selection="Fresh exact-setting repeats of deterministically selected screening captures and unchanged controls")
    frozen["fingerprint"] = digest(frozen)
    validate_slots(frozen)
    destination.mkdir(parents=True, exist_ok=False)
    atomic(destination / "contract.json", frozen)
    return frozen


def verify_confirmation_association(search, search_contract, search_report, confirmation):
    """Bind a published repeat study to this exact audited screening result."""
    search = Path(search)
    if search_contract["stage"] != "search" or confirmation["stage"] != "confirmation":
        raise ValueError("Publication requires search followed by confirmation")
    bound = confirmation["confirmation_from"]
    for key, name in (("contract_sha256", "contract.json"), ("report_sha256", "report.json"), ("audit_sha256", "audit.json")):
        if bound.get(key) != sha(search / name):
            raise ValueError("Confirmation belongs to a different audited search: " + key)
    for key in ("scene", "physics_substeps", "motion_protocol", "parent_bindings"):
        if confirmation[key] != search_contract[key]:
            raise ValueError("Confirmation changed the screening context: " + key)
    if confirmation["confirmation_rule"] != CONFIRMATION_RULE:
        raise ValueError("Confirmation selection or repeat rule changed")
    winners = select_winners(search_report["records"])
    if confirmation["selected_winners"] != {case: record["id"] for case, record in winners.items()}:
        raise ValueError("Confirmation did not use the frozen screening winner rule")
    repeats = [slot for slot in slots(confirmation) if slot["kind"] == "confirmation"]
    if len(repeats) != 3*len(winners):
        raise ValueError("Every selected recipe requires exactly three fresh repeats")
    for case, winner in winners.items():
        group = [slot for slot in repeats if slot["case"] == case]
        if sorted(slot["repeat"] for slot in group) != [1, 2, 3]:
            raise ValueError("Missing or duplicate confirmation repeat index")
        for slot in group:
            if (slot["parent_id"] != winner["id"] or slot["manifest"] != winner["manifest"]
                    or slot["bucket_xy_m"] != winner["bucket_xy_m"]
                    or parameters(slot) != parameters(winner)):
                raise ValueError("Confirmation changed the exact selected screening recipe")
    # Repeat controls must also retain their original checked commands. Case10
    # is the additional known miss and comes from the hash-bound ten-shot parent.
    parent_path = Path(search_contract["parent_bindings"]["directory"]) / "contract.json"
    if sha(parent_path) != search_contract["parent_bindings"]["contract_sha256"]:
        raise ValueError("Original parent changed before publication")
    known_miss = next(shot for shot in read(parent_path)["shots"] if shot["case"] == "10")
    control_sources = {(slot["case"], slot["kind"]): slot["manifest"] for slot in slots(search_contract)
                       if slot["kind"] in ("original", "preservation")}
    control_sources["10", "original"] = known_miss["manifest"]
    controls = [slot for slot in slots(confirmation) if slot["kind"] != "confirmation"]
    if len(controls) != 14:
        raise ValueError("Confirmation requires six target controls, seven preserved shots and one known miss")
    for key, source in control_sources.items():
        group = [slot for slot in controls if (slot["case"], slot["kind"]) == key]
        expected = [1, 2, 3] if key[0] in ("04", "06") else [0]
        if sorted(slot["repeat"] for slot in group) != expected or any(slot["manifest"] != source for slot in group):
            raise ValueError("Confirmation changed an unchanged control")
    return True


def parameters(slot):
    result = copy.deepcopy(slot.get("parameters", {}))
    manifest = slot.get("manifest")
    if manifest is None:
        return result
    from scipy.spatial.transform import Rotation
    request, targets = manifest["request"], manifest["targets"]
    result.update(board_center_m=request["values"][:3], board_tilt_deg=request["values"][3], drop_gap_m=request["values"][4],
                  release_center_m=targets["release_center_m"], board_heading_offset_deg=request["board_heading_offset_deg"],
                  board_twist_deg=request["board_twist_deg"], q10_rad=request["selected_q10"], q14_rad=request["selected_q14"])
    for label, key in (("board", "board_world"), ("dropper", "dropper_flange_world")):
        rotation = Rotation.from_matrix(np.asarray(targets[key])[:3, :3])
        result[label+"_quaternion_wxyz"] = np.roll(rotation.as_quat(), 1).tolist()
    return result


def publish(output, destination, confirmation=None, *, cases=("04", "06"),
            display_version=DISPLAY_VERSION, replay_subdir="recovery-replays",
            replay_endpoint="/api/driven-recovery-replays/",
            replay_manifest_version="sircus-driven-recovery-replay-manifest-v1",
            association_verifier=None, metadata=None, earlier_searches=(),
            earlier_association_verifier=None, earlier_chain=False):
    output, destination = Path(output), Path(destination)
    earlier_searches = tuple(Path(path) for path in earlier_searches)
    sources = list(earlier_searches) + [output] + ([Path(confirmation)] if confirmation is not None else [])
    if len({path.resolve() for path in sources}) != len(sources):
        raise ValueError("Published study directories must be distinct")
    if earlier_searches and earlier_association_verifier is None:
        raise ValueError("Earlier search publication needs an explicit provenance verifier")
    replay_dir = destination.parent / replay_subdir
    replay_dir.mkdir(parents=True, exist_ok=True)
    replay_manifest, results, combined, provenance, total_checks = {}, [], [], [], 0
    search_contract = search_report = None
    previous = []
    for directory in sources:
        contract, report, receipt = audited_report(directory)
        if directory in earlier_searches:
            if contract["stage"] != "search":
                raise ValueError("Earlier records must come from an audited search")
            previous.append((directory, contract, report))
        elif directory == output:
            if contract["stage"] != "search":
                raise ValueError("The primary publication must be a search study")
            search_contract, search_report = contract, report
            for index, prior in enumerate(previous):
                successor = previous[index+1][1] if earlier_chain and index+1 < len(previous) else contract
                earlier_association_verifier(*prior, successor)
        else:
            (association_verifier or verify_confirmation_association)(output, search_contract, search_report, contract)
        total_checks += receipt["checks_count"]
        provenance.append(dict(stage=contract["stage"], contract_sha256=sha(directory / "contract.json"),
                               report_sha256=sha(directory / "report.json"), audit_sha256=sha(directory / "audit.json")))
        for record in report["records"]:
            identifier = record["id"]
            if identifier in {row["id"] for row in results}:
                raise ValueError("Search and confirmation trial IDs must be distinct")
            row, verified = record["row"], record["audit"]
            setting = parameters(record)
            result = dict(id=identifier, case=record["case"], kind=record["kind"], stage=contract["stage"],
                repeat=record["repeat"], admitted=record["admitted"], released=verified["released"], capture=verified["capture"],
                invalid_physics=verified.get("invalid_physics", False), bucket_xy_m=record["bucket_xy_m"], parameters=setting,
                parent_id=record.get("parent_id"), retention_s=verified.get("max_retention_s", 0.),
                outcome=verified["route"] if verified["capture"] else "invalid_physics" if verified.get("invalid_physics")
                    else "flight_miss" if verified["released"] else "release_blocked" if record["admitted"] else "setup_declined",
                reason=(row.get("release_block_reason") if row else record.get("reason")), replay_url=None, replay_sha256=None)
            if row:
                with np.load(contained(directory / record["batch"], row["native_cache_file"]), allow_pickle=False) as archive:
                    times = archive["time_s"][::256]
                    positions = archive["position_m"][::256, record["world_index"]]
                targets = record["manifest"]["targets"]
                movie = row["motion_trace"]
                decision = movie["release_time"] if movie["released"] else row["approach_duration_s"]+row["settling_duration_s"]
                endpoint_frame = next(frame for frame in reversed(movie["frames"]) if frame["time"] <= decision+1e-9)
                preview = dict(status="completed" if verified["released"] else "blocked", bucket_xy_m=record["bucket_xy_m"], configuration=dict(
                    board_center_m=setting["board_center_m"], board_normal=np.asarray(targets["board_world"])[:3, 2].tolist(),
                    board_quaternion_wxyz=setting["board_quaternion_wxyz"], release_center_m=setting["release_center_m"],
                    q10=setting["q10_rad"], q14=setting["q14_rad"], tilt_deg=setting["board_tilt_deg"], gap_m=setting["drop_gap_m"],
                    link_positions10=endpoint_frame["link_positions10"], link_positions14=endpoint_frame["link_positions14"]))
                replay = dict(preview, **{key: result[key] for key in ("capture", "released", "outcome", "reason", "retention_s")},
                    trajectory=[dict(time=float(t), ball=p.tolist()) for t, p in zip(times, positions, strict=True)] if verified["released"] else [],
                    motion_trace=row["motion_trace"], idealized_grasp=True, settle_gate=row["settle_gate"],
                    approach_duration_s=row["approach_duration_s"], settling_duration_s=row["settling_duration_s"],
                    provenance=dict(trial_id=identifier, native_cache_sha256=row["native_cache_sha256"],
                        motion_cache_sha256=row["motion_cache_sha256"], report_sha256=sha(directory / "report.json"),
                        audit_sha256=sha(directory / "audit.json"), request_sha256=record["manifest"]["request_sha256"],
                        substeps=64, scope="Measured actuator motion with idealized carried ball; no policy promotion"))
                path = replay_dir / (identifier + ".json")
                raw = (json.dumps(replay, separators=(",", ":"), allow_nan=False) + "\n").encode()
                if path.exists():
                    if path.read_bytes() != raw:
                        raise ValueError("Refusing to replace a different measured replay: " + identifier)
                else:
                    path.write_bytes(raw)
                replay_manifest[identifier] = dict(file=path.name, sha256=sha(path))
                result.update(replay_url=replay_endpoint+identifier, replay_sha256=sha(path),
                    settle_gate=row["settle_gate"], approach_duration_s=row["approach_duration_s"],
                    settling_duration_s=row["settling_duration_s"], duration_s=row["motion_trace"]["frames"][-1]["time"])
            results.append(result)
            combined.append(record)
    atomic(replay_dir / "manifest.json", dict(version=replay_manifest_version, replays=replay_manifest))
    payload = dict(version=display_version, status="completed", audit_status="passed", phase="confirmation" if confirmation else "search",
        physics_substeps=64, training_performed=False, promoted=False, results=results, summary=summarize(combined, cases=cases),
        checks_count=total_checks, provenance=dict(studies=provenance, **provenance[-1],
            replay_manifest_sha256=sha(replay_dir / "manifest.json")),
        interpretation="Targeted search and exact-setting repeats at previously inspected positions; not new policy training or unseen-position generalization")
    if metadata:
        if set(metadata) & set(payload):
            raise ValueError("Publication metadata cannot replace audited fields")
        payload.update(metadata)
    atomic(destination, payload)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", choices=("run", "audit", "publish", "freeze-confirmation"), required=True)
    parser.add_argument("--wait-s", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--display", type=Path)
    parser.add_argument("--confirmation", type=Path)
    args = parser.parse_args()
    if args.phase == "run":
        run(args.output, args.wait_s, args.batch_size)
    elif args.phase == "audit":
        report = audit(args.output)
        print(json.dumps(report["summary"], allow_nan=False))
    elif args.phase == "freeze-confirmation":
        if args.confirmation is None:
            parser.error("--confirmation new-directory is required")
        frozen = freeze_confirmation(args.output, args.confirmation)
        print(json.dumps(dict(shots=len(frozen["shots"]), selected_winners=frozen["selected_winners"],
                              fingerprint=frozen["fingerprint"])))
    else:
        if args.display is None:
            parser.error("--display is required for publication")
        publish(args.output, args.display, args.confirmation)


if __name__ == "__main__":
    main()
