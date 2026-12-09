"""Explain confirmed-library gains/losses from immutable native trajectories.

No simulation step, new policy prediction for execution, training or GPU access.
A plotted replay samples recorded positions; straight drawing segments are not
additional dynamics observations. Contact categories are measured; robot-link
identity is inferred separately from static collision geometry.
"""
from __future__ import annotations
import argparse
import json
import math
import os
from pathlib import Path

import numpy as np

from .benchmark_verify import Checks, contained, digest, fingerprint, read, sha
from .expanded_selector_diagnosis import (
    METHODS, SCORE_FIELDS, measured_flight, reconstructed_contacts,
    selection_details, setting_delta,
)
from .hybrid_miss_diagnosis import episodes

VERSION = "sircus-confirmed-seed-saved-diagnosis-v1"


def verify_parent(study, audit_path, checks):
    report, audit = read(study/"report.json"), read(audit_path)
    checks.equal((report["version"],report["status"],audit["version"],audit["status"]),
        ("sircus-confirmed-seed-comparison-v1","completed","sircus-confirmed-seed-independent-audit-v1","passed"),
        "Completed audited confirmed-setting comparison")
    checks.equal(audit["report_sha256"],sha(study/"report.json"),"Audited report binding")
    checks.equal(report["comparison"],audit["comparison"],"Audited comparison")
    manifest_hash=sha(study/"evidence-manifest.json")
    checks.equal(audit["evidence_manifest_sha256"],manifest_hash,"Audited manifest binding")
    checks.equal(report["evidence_manifest_sha256"],manifest_hash,"Report manifest binding")
    manifest,verified=read(study/"evidence-manifest.json"),{}
    def bound(name):
        path=contained(study,name)
        if name not in verified:
            checks.equal(sha(path),manifest[name],"Bound artifact "+name)
            verified[name]=manifest[name]
        return path
    for name,key in (("contract.json","contract_sha256"),("choices.json","choices_sha256"),("native-started.json","native_started_sha256")):
        checks.equal(sha(bound(name)),audit[key],"Audited "+name)
    checkpoint=sha(bound("current-checkpoint.json"))
    checks.equal(audit["checkpoint_sha256"],dict(current=checkpoint,expanded=checkpoint),"Same frozen checkpoint")
    started=read(bound("native-started.json"))
    for name,value in started["bindings"].items():
        checks.equal(sha(bound(name)),value,"Frozen before native execution "+name)
    return report,audit,bound,verified


def discordant_ids(report):
    """Select every changed outcome from the audit, never a hand-picked subset."""
    comparison=report["comparison"]
    positions=comparison["positions"]
    if len(positions)!=50 or len({p["id"] for p in positions})!=50:
        raise ValueError("Fifty unique paired targets required")
    result=[];counts=dict(both=0,current_only=0,expanded_only=0,neither=0)
    for p in positions:
        old,new=p["captures"]["current"],p["captures"]["expanded"]
        if type(old) is not bool or type(new) is not bool:
            raise ValueError("Boolean recorded outcomes required")
        counts["both" if old and new else "current_only" if old else "expanded_only" if new else "neither"]+=1
        if old != new:result.append(p["id"])
    if counts!=comparison["paired"]:
        raise ValueError("Paired accounting changed")
    return result


def sampled_replay(t,p,events,score,limit=240):
    """At most `limit` exact native states, preserving the first contact interval per category."""
    t,p=np.asarray(t),np.asarray(p)
    if limit<2 or t.ndim!=1 or len(t)<2 or p.shape!=(len(t),3) or not np.isfinite(t).all() or not np.isfinite(p).all() or np.any(np.diff(t)<=0):
        raise ValueError("Aligned finite native samples and positive time required")
    required={0,len(t)-1}
    seen=set()
    for event in events:
        channel=event.get("channel", "unknown")
        if channel in seen:continue
        seen.add(channel)
        required.update((max(0,min(len(t)-1,int(event["start_tick"]))),max(0,min(len(t)-1,int(event["end_tick"])))))
    for key in ("first_board_rebound_s","whole_ball_entry_time_s","capture_time_s"):
        when=score.get(key)
        if when is not None:required.add(min(len(t)-1,int(np.searchsorted(t,when))))
    if len(required)>limit:raise ValueError("Contact boundaries exceed sampled replay capacity")
    optional=[int(i) for i in np.linspace(0,len(t)-1,min(limit,len(t)),dtype=int) if int(i) not in required]
    ticks=sorted(required|set(optional[:limit-len(required)]))
    return dict(native_ticks=ticks,time_s=t[ticks].tolist(),position_m=p[ticks].tolist(),
        sampled_native_states=True,interpolation=False,ball_spin_recorded=False,physics_steps_added=0,
        event_sampling="First contact interval boundary per category plus entry/retention/rebound ticks; full contact intervals remain in measured_events",
        scope="Exact recorded ball-center samples over the complete scored interval; line segments only guide the eye. Arms held at recorded joints.")


def source_selection(site,slot,request,checkpoint,checks):
    selected=selection_details(site,slot,request,checkpoint,checks)
    selected.update(added_setting=request.get("training_recipe_id","").startswith("placement-aim:"),
        transfer_fraction=request.get("transfer_fraction"),source_observed_route=request.get("source_observed_route"))
    return selected


def selection_comparison(current,expanded,methods):
    """Describe candidate availability and stopping, not a causal counterfactual."""
    proposal=methods["current"]["selection"]["proposal_id"]
    ranked=expanded["ranked_proposal_ids"]
    completed=expanded["completed_proposal_ids"]
    menu=expanded.get("generated",{}).get("menu",[])
    prepared=[p for stage in expanded["plan"].values() for p in stage["proposals"]]
    present=proposal in ranked or any(p["id"]==proposal for p in menu)
    prepared_present=any(p["id"]==proposal for p in prepared)
    count=expanded.get("choice",{}).get("checked_proposals",len(completed))
    checked=proposal in completed
    rank=ranked.index(proposal)+1 if proposal in ranked else None
    facts=[]
    if present and rank is not None and not checked:
        facts.append(f"The current planner's chosen candidate was still available in the expanded menu at rank {rank}, but the expanded planner stopped after checking {count} candidates ({expanded['return_reason']}) without checking that candidate.")
    elif checked:
        facts.append("The current planner's chosen candidate was checked by the expanded planner but was not its final selection; fresh IK branches can also differ.")
    elif not present:
        facts.append("The current planner's chosen candidate was not present in the expanded plan's saved proposal stages.")
    else:
        facts.append("The current planner's chosen candidate was present but not in the expanded neural-ranked prefix; branch/fallback handling is separate.")
    return dict(current_proposal_id=proposal,present_in_expanded_menu=present,
        rank_in_expanded=rank,checked_by_expanded=checked,expanded_completed_candidates=count,expanded_completed_proposal_ids_count=len(completed),
        present_in_expanded_prepared_stage=prepared_present,
        expanded_return_reason=expanded["return_reason"],facts=facts,
        scope="Saved availability/order/completion only; this does not prove another checking order would produce the same joint solution or outcome.")

def observed_findings(methods):
    facts,hypotheses=[],[]
    for method,shot in methods.items():
        label="Current planner" if method=="current" else "Planner with added settings"
        outcome,flight=shot["outcome"],shot["flight_measurements"]
        board=[e for e in shot["measured_events"] if e["channel"]=="board"]
        flight["board_contact_intervals"]=[dict(start_s=e["start_s"],end_s=e["end_s"],
            velocity_before_m_s=e["velocity_before_m_s"],velocity_after_m_s=e["velocity_after_m_s"],
            horizontal_speed_before_m_s=float(np.linalg.norm(e["velocity_before_m_s"][:2])),
            horizontal_speed_after_m_s=float(np.linalg.norm(e["velocity_after_m_s"][:2]))) for e in board]
        nonboard=next((e for e in shot["measured_events"] if e["channel"]!="board"),None)
        flight["first_descending_center_rim_before_nonboard_contact"]=next((c for c in flight["descending_center_rim_crossings"]
            if nonboard is None or c["time_s"]<nonboard["start_s"]),None)
        facts.append(label+(f": captured by {outcome['route_class'].replace('_',' ')} route at {outcome['capture_time_s']:.3f} s." if outcome["capture"] else
            ": no whole-ball entry." if not outcome["whole_ball_entry"] else f": entered but retained for only {outcome['max_retention_s']:.3f} s."))
        if len(board)>1:
            second=board[1]
            before=float(np.linalg.norm(second["velocity_before_m_s"][:2]));after=float(np.linalg.norm(second["velocity_after_m_s"][:2]))
            facts.append(f"{label}: second board contact at {second['start_s']:.3f} s changed horizontal speed from {before:.3f} to {after:.3f} m/s. The saved analytic forecast models one board rebound.")
        robot=flight["first_robot_contact"]
        if robot:facts.append(f"{label}: robot contact recorded at {robot['start_s']:.3f} s; link identity is reconstructed separately.")
        contact=flight["first_bucket_contact"]
        crossing=next((c for c in flight["descending_center_rim_crossings"] if contact is None or c["time_s"]<contact["start_s"]),None)
        if crossing:
            facts.append(f"{label}: before any bucket contact, the first descending rim-height passage was {abs(crossing['along_error_m'])*1000:.1f} mm {'beyond' if crossing['along_error_m']>=0 else 'short of'} bucket center, with signed sideways error {crossing['lateral_error_m']*1000:.1f} mm.")
        if contact:
            g=flight["first_bucket_contact_geometry"]
            facts.append(f"{label}: first bucket contact at {contact['start_s']:.3f} s, {'near' if g['near_side'] else 'far'} side; ball-center radial offset {g['radial_center_distance_m']*1000:.1f} mm and height {g['ball_center_above_rim_m']*1000:+.1f} mm relative to rim. This does not identify a particular bucket collider.")
        prediction=shot['selection']['prediction']
        rebound=flight['measured_rebound_state']
        flight['first_rebound_prediction_error_m_s']=(np.asarray(rebound['velocity_m_s'])-np.asarray(prediction['board_velocity_m_s'])).tolist() if rebound else None
        flight['board_velocity_comparison']=dict(predicted_first=prediction['board_velocity_m_s'],
            measured_first=board[0]['velocity_after_m_s'] if board else None,
            measured_after_second=board[1]['velocity_after_m_s'] if len(board)>1 else None,
            scope="Measured velocities come from original contact interval ends; prediction was frozen before release and models one board rebound.")
        if prediction['predicted_route']!=outcome['route_class'] and outcome['capture']:
            facts.append(f"{label}: forecast route was {prediction['predicted_route']}; observed capture route was {outcome['route_class'].replace('_',' ')}.")
    hypotheses.append("A second board contact can change the path after the initial forecast. Test a forecast that accounts for recontact or a separately checked fallback; do not reject all second-board paths because some captured.")
    hypotheses.append("Multiple geometry and joint settings changed together. These historical pairs show where selection and predictions differed; they do not isolate a causal parameter or prove a correction.")
    return facts,hypotheses


def diagnose(study, audit_path, assets):
    from . import board_first_score_oracle as oracle
    from .arm_clearance_selector import ArmClearanceGate
    from .consistent_flight_selector import geometry
    from .expanded_selector_audit import verify_initial_trace
    from .saved_shot_video import verify_assets
    from .table_assisted_env import _same

    study, audit_path, assets = map(Path, (study, audit_path, assets))
    checks = Checks()
    report, audit, bound, verified = verify_parent(study, audit_path, checks)
    contract = read(bound("contract.json"))
    fingerprint(contract, checks, "Parent contract")
    checks.equal(contract["physics_substeps"], 64, "Native64 source")
    checks.equal(digest(contract["scene"]), contract["identity"]["scene_sha256"], "Frozen scene")
    verify_assets(assets, contract["identity"]["asset_sha256"])
    root = Path(__file__).resolve().parents[2]
    for name in ("model.py", "calibrated_score.py", "calibrated_score_oracle.py", "board_first_score_oracle.py",
                 "neural_shot_model.py", "arm_clearance_selector.py", "consistent_flight_selector.py",
                 "hybrid_miss_diagnosis.py", "link_clearance_diagnosis.py", "benchmark_verify.py",
                 "expanded_selector_audit.py", "table_assisted_env.py", "saved_shot_video.py", "expanded_selector_diagnosis.py"):
        name = "sircus/mjlab/" + name
        checks.equal(sha(root/name), contract["source_sha256"][name], "Frozen source " + name)
    checks.equal(sha(root/"sircus/isaac/geometry.py"), contract["source_sha256"]["sircus/isaac/geometry.py"], "Frozen arm geometry")
    calibration = read(bound("calibration.json"))["score_config"]
    geom = geometry(contract["scene"], calibration)
    rows_list = [json.loads(line) for line in bound("rows.jsonl").read_text().splitlines()]
    rows = {row["id"]: row for row in rows_list}
    checks.equal(len(rows), len(rows_list), "Unique source rows")
    slots = {slot["id"]: slot for slot in read(bound("choices.json"))["slots"]}
    plans = {(w["site"]["layout"]["id"], w["variant"]): w["site"] for w in read(bound("plans.json"))}
    checkpoint = read(bound("current-checkpoint.json"))
    checkpoints = {method: checkpoint for method in METHODS}
    gate = ArmClearanceGate(contract["scene"], assets)
    cases = []
    for case_id in discordant_ids(report):
        methods = {}
        for method in METHODS:
            identifier = case_id + "-" + method
            row, slot, site = rows[identifier], slots[identifier], plans[(case_id, method)]
            request = slot["request"]
            checks.equal(request["phase"], "test", "Frozen test request")
            expected = dict(request, phase="test_" + method)
            checks.equal({key: row[key] for key in expected}, expected, "Executed frozen command " + identifier)
            checks.equal((row["native_release"], row["invalid_physics"], row["contact_protocol"]["substeps"]),
                         (True, False, 64), "Valid native64 " + identifier)
            packet = bound(row["request_packet"])
            checks.equal(sha(packet), row["request_packet_sha256"], "Bound request packet")
            packet_data = read(packet)
            checks.equal([r for r in packet_data["rows"] if r["id"] == identifier], [request], "Packet contains exact frozen request")
            checks.equal((packet_data["phase"], packet_data["adapter_directory"], packet_data["control"]),
                         (row["phase"], row["adapter_directory"], False), "Packet metadata matches native row")
            relative = row["adapter_directory"] + "/" + row["native_cache_file"]
            path = bound(relative)
            checks.equal(sha(path), row["native_cache_sha256"], "Bound native arrays")
            with np.load(path, allow_pickle=False) as archive:
                column = row["native_cache_row"]
                checks.equal(str(archive["record_ids"][column]), identifier, "Exact native column")
                verify_initial_trace(row, archive, column, checks)
                arrays = {name: archive[name][:, column] for name in ("position_m", "velocity_m_s", "forces_N", "contact_distance_m")}
                arrays.update({name: archive[name] for name in ("time_s", "dt_s") if name in archive})
            score = oracle.score_trace(contract["scene"], row["bucket_xy_m"], row["board_normal"], calibration, arrays)
            _same(row["board_first_score"], score, "Independent v4 rescoring " + identifier)
            checks.count += len(score)
            n = score["physics_steps"]
            checks.equal(n, row["physics_steps"], "Same scoring terminal")
            t = arrays["time_s"][:n+1]
            p, v, f = arrays["position_m"][:n+1], arrays["velocity_m_s"][:n+1], arrays["forces_N"][:n]
            events = episodes(t, p, v, f)
            checks.equal(sum(e["end_tick"]-e["start_tick"] for e in events if e["channel"] == "robot"),
                         score["robot_contact_steps"], "Measured robot interval count")
            values = row["values"]
            settings = dict(command_board_center_m=values[:3], board_center_m=row["board_center_m"],
                board_height_m=values[2], tilt_deg=values[3], drop_gap_m=values[4],
                heading_offset_deg=row["board_heading_offset_deg"], twist_deg=row["board_twist_deg"],
                release_ball_center_m=row["release_ball_center_m"],
                q10_rad=row["native_initial_q10"], q14_rad=row["native_initial_q14"],
                board_normal=row["board_normal"], board_quaternion_wxyz=row["board_quaternion_wxyz"],
                board_bucket_distance_m=math.dist(values[:2], row["bucket_xy_m"]))
            methods[method] = dict(id=identifier, settings=settings,
                selection=source_selection(site, slot, request, checkpoints[method], checks),
                outcome=dict(capture=score["route_success"], **{key: score[key] for key in SCORE_FIELDS}),
                measured_events=events, flight_measurements=measured_flight(t, p, v, f, row, score, geom, events),
                reconstructed_robot_contacts=reconstructed_contacts(gate, row, t, p, f, events, checks),
                replay=sampled_replay(t, p, events, score),
                trace=dict(relative_file=relative, sha256=row["native_cache_sha256"], column=column,
                           terminal_tick=n, duration_s=float(t[-1]), time_step_s=float(t[1]-t[0])))
        checks.require(methods["current"]["outcome"]["capture"] != methods["expanded"]["outcome"]["capture"], "Discordant pair")
        facts, hypotheses = observed_findings(methods)
        analysis = selection_comparison(plans[(case_id,"current")], plans[(case_id,"expanded")], methods)
        facts.extend(analysis["facts"])
        cases.append(dict(id=case_id, bucket_xy_m=rows[case_id+"-current"]["bucket_xy_m"],
            change="expanded_gained" if methods["expanded"]["outcome"]["capture"] else "expanded_lost",
            methods=methods, selection_comparison=analysis, expanded_minus_current=setting_delta(methods["current"]["settings"], methods["expanded"]["settings"]),
            findings=facts, hypotheses=hypotheses))
    return dict(version=VERSION, status="completed", cpu_only=True, physics_substeps=64,
        checks_count=checks.count, cases=cases, geometry=geom,
        parent_comparison=report["comparison"],
        source=dict(study=str(study), report_sha256=sha(study/"report.json"), audit_sha256=sha(audit_path),
            manifest_sha256=sha(study/"evidence-manifest.json"), choices_sha256=sha(study/"choices.json"),
            contract_sha256=sha(study/"contract.json")), verified_artifacts=verified,
        model_sha256=gate.model_sha256, diagnostic_source_sha256=sha(__file__), mujoco_version=gate.mj.__version__,
        scope="Sixteen selected historical native64 flights at all eight discordant targets, not new trials or a generalization score. Force channels measure contact categories; link identity is inferred at held endpoints. Later robot/table contacts are permitted by v4 scoring. No stepping, GPU allocation, training, source overwrite or automatic planner change.")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "audit", "assets", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        parser.error("Set CUDA_VISIBLE_DEVICES='' for this CPU-only saved-evidence diagnosis")
    if args.output.exists() or args.output.resolve().is_relative_to(args.study.resolve()):
        parser.error("Use a new output file outside historical evidence")
    result = diagnose(args.study, args.audit, args.assets)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(dict(status=result["status"], cases=len(result["cases"]), checks_count=result["checks_count"])))


if __name__ == "__main__":
    main()
