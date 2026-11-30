"""Add audited saved-alternative results to the display without changing planning.

This publisher validates immutable audit/evidence bindings and accounting. It
never runs a drop, fits a model, changes defaults or restarts a service.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import re
import time

from .approach_comparison_publish import require
from .benchmark_verify import contained, digest, read, sha
from .sweep_worker import atomic

VERSION = "sircus-checked-alternatives-display-v1"
STUDY_VERSION = "sircus-checked-alternatives-study-v1"
AUDIT_VERSION = "sircus-checked-alternatives-independent-audit-v1"


def integer(value):
    return type(value) is int and value >= 0


def comparison_for(report):
    """Recount every saved setting and repeat, avoiding rate-only summaries."""
    comparison = report.get("comparison", {})
    results = comparison.get("positions", [])
    require(len(results) == 6, "Exactly six known missed positions required")
    ids, points = set(), set()
    totals = dict(positions=6,candidates=0,capturing_settings=0,confirmed_settings=0,
        releases=0,captures=0,invalid_physics=0,positions_with_capture=0,positions_with_confirmed_capture=0)
    for row in results:
        identity, xy = row.get("id"), row.get("bucket_xy_m")
        require(isinstance(identity,str) and identity and identity not in ids,
                "Distinct named positions required")
        require(isinstance(xy,list) and len(xy)==2 and all(type(x) in (int,float) and math.isfinite(x) for x in xy)
                and tuple(xy) not in points, "Distinct finite bucket coordinates required")
        ids.add(identity);points.add(tuple(xy))
        candidates = row.get("candidates", [])
        require(integer(row.get("candidate_count")) and row["candidate_count"]==len(candidates)>0,
                "All saved candidates must be accounted")
        captures, invalid, any_capture, confirmed, unselected_capture = 0,0,0,0,0
        names, physical, indexes = set(), set(), set()
        prior_choices = {method:0 for method in ("current","postik")}
        for candidate in candidates:
            name, key, index = (candidate.get(k) for k in ("candidate_id","physical_request_sha256","candidate_index"))
            require(isinstance(name,str) and name and name not in names and isinstance(key,str)
                    and re.fullmatch(r"[0-9a-f]{64}",key) is not None and key not in physical
                    and integer(index) and index not in indexes, "Distinct saved physical commands required")
            names.add(name);physical.add(key);indexes.add(index)
            count, bad, outcomes, selected = (candidate.get(k) for k in ("captures","invalid_physics","outcomes","selected_by"))
            require(candidate.get("repeats")==3 and integer(count) and integer(bad) and count+bad<=3
                    and isinstance(outcomes,list) and len(outcomes)==3 and all(type(x) is bool for x in outcomes)
                    and sum(outcomes)==count, "Exactly three accounted outcomes per setting required")
            require(isinstance(selected,list) and all(m in prior_choices for m in selected)
                    and len(set(selected))==len(selected), "Known original planner choices required")
            for method in selected:prior_choices[method]+=1
            captures+=count;invalid+=bad;any_capture+=count>0;confirmed+=count==3
            unselected_capture+=bool(count and not selected)
        require(indexes==set(range(len(candidates))) and all(n==1 for n in prior_choices.values()),
                "Complete candidate order and both original choices required")
        diagnosis = "selection_opportunity" if unselected_capture else "repeatability_issue" if any_capture else "new_configurations_needed"
        expected = dict(captures=captures,invalid_physics=invalid,capturing_settings=any_capture,
                        confirmed_settings=confirmed,releases=3*len(candidates),diagnosis=diagnosis)
        require(all(row.get(k)==v for k,v in expected.items()), "Per-position result accounting differs")
        totals["candidates"]+=len(candidates)
        for key in ("capturing_settings","confirmed_settings","releases","captures","invalid_physics"):
            totals[key]+=expected[key]
        totals["positions_with_capture"]+=any_capture>0
        totals["positions_with_confirmed_capture"]+=confirmed>0
    require(totals["candidates"]==39 and totals["releases"]==117 and comparison.get("totals")==totals,
            "All 39 saved settings and 117 evaluation releases required")
    return copy.deepcopy(results),totals


def pending(study):
    report=read(Path(study)/"report.json")
    require(report.get("version")==STUDY_VERSION,"Wrong saved-alternatives study")
    count=report.get("progress",{}).get("completed_releases",0)
    require(integer(count) and count<=117,"Valid native progress required")
    return dict(version=VERSION,status="failed" if report.get("status")=="failed" else "running",
        phase=report.get("phase","pending"),audit_status="pending",observed_at_unix=time.time(),
        progress_text=f"{count}/117 evaluation releases completed; 18 controls are tracked separately. Results await all repeats and independent audit.")


def compose(study,audit_path):
    study,audit_path=Path(study),Path(audit_path)
    report,audit,contract=(read(p) for p in (study/"report.json",audit_path,study/"contract.json"))
    require(report.get("version")==STUDY_VERSION and report.get("status")=="completed"
            and report.get("native_completed") is True,"Completed native study required")
    require(audit.get("version")==AUDIT_VERSION and audit.get("status")=="passed"
            and audit.get("frozen_before_test") is True and audit.get("cohort")=="development"
            and integer(audit.get("checks_count")) and audit["checks_count"]>0,"Independent development audit required")
    for key,name in (("report_sha256","report.json"),("evidence_manifest_sha256","evidence-manifest.json"),
                     ("contract_sha256","contract.json"),("choices_sha256","choices.json"),
                     ("candidate_pools_sha256","candidate-pools.json"),("native_started_sha256","native-started.json")):
        require(audit.get(key)==sha(study/name),"Audit no longer binds "+name)
    require(contract.get("fingerprint")==digest({k:v for k,v in contract.items() if k!="fingerprint"}),
            "Frozen contract changed")
    require(contract.get("version")==STUDY_VERSION and contract.get("cohort")=="development"
            and contract.get("physics_substeps")==64 and contract.get("attempts_per_candidate")==3
            and contract.get("test_positions")==6 and contract.get("max_native_releases")==135
            and contract.get("training_performed") is False
            and contract.get("scoring_version")=="sircus-board-first-native-capture-v4","Wrong saved-candidate protocol")
    manifest=read(study/"evidence-manifest.json")
    for name,checksum in manifest.items():
        require(sha(contained(study,name))==checksum,"Changed evidence: "+name)
    for name in ("contract.json","layouts.json","candidate-pools.json","choices.json","rows.jsonl","native-started.json"):
        require(manifest.get(name)==sha(study/name),"Unbound evidence: "+name)
    choices,started=read(study/"choices.json"),read(study/"native-started.json")
    require(started.get("bindings")==dict(choices["bindings"],**{"choices.json":sha(study/"choices.json")}),
            "Commands were not frozen before native drops")
    for name,checksum in started["bindings"].items():
        require(sha(contained(study,name))==checksum,"Changed native-start input: "+name)
    for phase in ("controls_pre","controls_post"):
        gate=report.get("controls",{}).get(phase,{})
        require(gate.get("status")=="passed" and gate.get("board_first_passed") is True,"Both control blocks must pass")
    require(report.get("comparison")==audit.get("comparison"),"Independent summary differs")
    results,totals=comparison_for(report)
    rows=[json.loads(line) for line in (study/"rows.jsonl").read_text().splitlines() if line.strip()]
    require(len(rows)==135 and len({r["id"] for r in rows})==135,"All 135 native releases required")
    slots=choices["slots"]
    require(len(slots)==117 and len({s["id"] for s in slots})==117
            and {s["id"] for s in slots}=={r["id"] for r in rows if r["adapter_directory"]!="native-controls"},
            "Frozen evaluation slots and observed releases differ")
    return dict(version=VERSION,status="completed",phase="completed",audit_status="passed",cohort="development",
        observed_at_unix=time.time(),physics_substeps=64,repeats_per_candidate=3,frozen_before_test=True,
        live_default_changed=False,controls=dict(passed=18,total=18),checks_count=audit["checks_count"],
        native_releases=135,results=results,totals=totals,
        provenance=dict(report_sha256=sha(study/"report.json"),audit_sha256=sha(audit_path),
                        contract_sha256=sha(study/"contract.json"),manifest_sha256=sha(study/"evidence-manifest.json")),
        progress_text="Every saved candidate replayed three times; independent audit passed. Historical policy scores and live defaults remain unchanged.")


def publish(study,audit,display):
    study,display=Path(study),Path(display)
    require(not display.resolve().is_relative_to(study.resolve()) and (not audit or display.resolve()!=Path(audit).resolve()),
            "Display must stay separate from immutable evidence")
    section=compose(study,audit) if audit else pending(study)
    report=read(display)
    report["checked_alternatives"]=section
    atomic(display,report)
    return section


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study",type=Path,required=True)
    parser.add_argument("--audit",type=Path)
    parser.add_argument("--display-report",type=Path,required=True)
    args=parser.parse_args()
    section=publish(args.study,args.audit,args.display_report)
    print(json.dumps(dict(status=section["status"],audit_status=section["audit_status"])))


if __name__=="__main__":main()
