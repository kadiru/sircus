"""Publish a checked-pose ranking comparison only after independent audit.

No planning, drops, GPU use, service changes or automatic planner promotion.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time

from .approach_comparison_publish import require, statistics
from .benchmark_verify import contained, digest, read, sha
from .expanded_selector_publish import outcome
from .sweep_worker import atomic

VERSION = "sircus-postik-capture-ranker-display-v1"
STUDY_VERSION = "sircus-postik-capture-ranker-study-v1"
AUDIT_VERSION = "sircus-postik-capture-ranker-independent-audit-v1"
METHODS = ("current", "postik")


def pending(study):
    """Expose progress only: a finished native run is not an audited result."""
    report = read(Path(study)/"report.json")
    require(report.get("version") == STUDY_VERSION, "Wrong study version")
    progress = report.get("progress", {})
    return dict(version=VERSION, status="failed" if report.get("status")=="failed" else "running",
        phase=report.get("phase", "pending"), audit_status="pending", observed_at_unix=time.time(),
        progress_text=(f"{progress.get('prepared',0)}/50 positions prepared; "
                       f"{progress.get('completed_releases',0)} native releases completed. "
                       "Final comparison awaits all drops, controls and independent audit."))


def compose(study, audit_path):
    study, audit_path = Path(study), Path(audit_path)
    report, audit, contract = (read(p) for p in (study/"report.json",audit_path,study/"contract.json"))
    require(report.get("version")==STUDY_VERSION and report.get("status")=="completed"
            and report.get("native_completed") is True, "Completed native study required")
    require(audit.get("version")==AUDIT_VERSION and audit.get("status")=="passed"
            and audit.get("frozen_before_test") is True
            and type(audit.get("checks_count")) is int and audit["checks_count"]>0,
            "Independent frozen-study audit required")
    for key,name in (("report_sha256","report.json"),("evidence_manifest_sha256","evidence-manifest.json"),
                     ("contract_sha256","contract.json"),("choices_sha256","choices.json"),
                     ("native_started_sha256","native-started.json")):
        require(audit.get(key)==sha(study/name), "Audit no longer binds "+name)
    require(contract.get("fingerprint")==digest({k:v for k,v in contract.items() if k!="fingerprint"}),
            "Frozen contract changed")
    require(contract.get("methods")==list(METHODS) and contract.get("test_positions")==50
            and contract.get("physics_substeps")==64 and contract.get("attempts_per_method_per_position")==1
            and contract.get("training_performed") is True
            and contract.get("scoring_version")=="sircus-board-first-native-capture-v4", "Wrong comparison protocol")
    manifest = read(study/"evidence-manifest.json")
    for name,checksum in manifest.items():
        require(sha(contained(study,name))==checksum, "Changed evidence: "+name)
    for name in ("contract.json","layouts.json","plans.json","selection.json","choices.json","rows.jsonl",
                 "native-started.json","postik-checkpoint.json","postik-fit.json","postik-training-manifest.json"):
        require(manifest.get(name)==sha(study/name), "Unbound evidence: "+name)
    choices = read(study/"choices.json")
    started = read(study/"native-started.json")
    require(started.get("bindings")==dict(choices["bindings"],**{"choices.json":sha(study/"choices.json")}),
            "Choices were not frozen before native drops")
    for name,checksum in started["bindings"].items():
        require(sha(contained(study,name))==checksum, "Changed native-start input: "+name)
    for phase in ("controls_pre","controls_post"):
        gate=report.get("controls",{}).get(phase,{})
        require(gate.get("status")=="passed" and gate.get("board_first_passed") is True,
                "Both control blocks must pass")
    require(report.get("comparison")==audit.get("comparison"), "Independent summary differs")
    layouts=read(study/"layouts.json")["layouts"]
    selections=read(study/"selection.json")
    slots=choices["slots"]
    rows=[json.loads(line) for line in (study/"rows.jsonl").read_text().splitlines() if line.strip()]
    native={r["id"]:r for r in rows if r["adapter_directory"]!="native-controls"}
    require(len(layouts)==50 and len({l["id"] for l in layouts})==50
            and len({tuple(l["bucket_xy_m"]) for l in layouts})==50,"Exactly 50 distinct positions required")
    require(len(slots)==100 and len({s["id"] for s in slots})==100
            and {(s["context_id"],s["method"]) for s in slots}=={(l["id"],m) for l in layouts for m in METHODS},
            "Exactly one paired attempt per position required")
    require(set(native)=={s["id"] for s in slots if s["request"] is not None}
            and len(rows)==len(native)+18,"Native releases and 18 controls must be fully accounted")
    require(len(selections)==50 and {s["context_id"] for s in selections}=={l["id"] for l in layouts},
            "One selection receipt per position required")
    by_selection={s["context_id"]:s for s in selections}
    by_slot={(s["context_id"],s["method"]):s for s in slots}
    results=[]
    for layout in layouts:
        selected=by_selection[layout["id"]]
        require(selected.get("setup_shared") is True and selected.get("extra_setup_checks")==0
                and selected.get("selection_uses_native_outcomes") is False,
                "Must rerank the same checked pool without extra setup or native outcomes")
        count=len(selected["candidates"])
        require(selected["candidate_count"]==count, "Candidate count differs")
        timing=selected["timing"]
        current_s,overhead=timing["shared_current_request_s"],timing["rerank_s"]
        require(current_s>=0 and overhead>=0 and abs(timing["postik_shared_request_s"]-current_s-overhead)<1e-8,
                "Shared request plus incremental overhead required")
        row=dict(id=layout["id"],bucket_xy_m=layout["bucket_xy_m"],candidate_count=count,
            changed_choice=selected["selected_source_candidate_id"]!=selected["current_source_candidate_id"],
            shared_request_s=current_s,rerank_s=overhead)
        for method in METHODS:
            row[method]=dict(outcome=outcome(by_slot[layout["id"],method],native))
        require((row["current"]["outcome"]=="setup refused")== (count==0)
                and (row["postik"]["outcome"]=="setup refused")== (count==0),"Shared pool setup differs")
        require(not row["changed_choice"] or count>1,"Cannot change a single-candidate choice")
        results.append(row)
    methods=[]
    for method in METHODS:
        labels=[r[method]["outcome"] for r in results]
        result=dict(id=method,attempts=50,captures=labels.count("capture"),
            releases=50-labels.count("setup refused"),setup_rejections=labels.count("setup refused"),
            released_misses=labels.count("flight miss"),invalid_physics=labels.count("invalid physics"))
        reported=report["comparison"]["methods"][method]
        for out_key,in_key in (("captures","captures"),("releases","releases"),("setup_rejections","setup_rejections"),
                               ("released_misses","flight_misses"),("invalid_physics","invalid_physics")):
            require(result[out_key]==reported[in_key],"Recomputed count differs: "+method+" "+in_key)
        methods.append(result)
    return dict(version=VERSION,status="completed",phase="completed",audit_status="passed",
        observed_at_unix=time.time(),positions=50,attempts_per_position=1,physics_substeps=64,
        frozen_before_test=True,same_candidate_pool=True,extra_setup_checks=0,
        controls=dict(passed=18,total=18),checks_count=audit["checks_count"],methods=methods,results=results,
        timing=dict(shared_current_request_s=statistics([r["shared_request_s"] for r in results]),
                    rerank_s=statistics([r["rerank_s"] for r in results])),
        training=read(study/"postik-training-manifest.json").get("dataset_verification",{}),
        provenance=dict(report_sha256=sha(study/"report.json"),audit_sha256=sha(audit_path),
                        contract_sha256=sha(study/"contract.json"),manifest_sha256=sha(study/"evidence-manifest.json")),
        progress_text="50 fresh positions completed and independently audited. Neither method is automatically promoted.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--audit",type=Path)
    p.add_argument("--display-report",type=Path,required=True)
    a=p.parse_args()
    section=compose(a.study,a.audit) if a.audit else pending(a.study)
    report=read(a.display_report)
    report["postik_ranker"]=section
    atomic(a.display_report,report)
    print(json.dumps(dict(status=section["status"],audit_status=section["audit_status"])))


if __name__=="__main__":
    main()
