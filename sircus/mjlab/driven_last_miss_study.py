"""Case-10-only moving-arm recovery, preserving nine authenticated successes.

The native runner, full-motion audit and lazy replay exporter are shared with the
earlier recovery experiment. Only experiment scope and confirmation selection are
new; old study defaults and artifacts are unchanged.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from .benchmark_verify import contained, digest, read, sha
from . import driven_recovery_study as shared
from .driven_recovery_prepare import parent_inputs
from .driven_path_protocol import extract_checked_path
from .sweep_worker import atomic

VERSION = "sircus-driven-last-miss-study-v1"
DISPLAY_VERSION = "sircus-driven-last-miss-display-v1"
CASES = ("10",)
PRESERVED = tuple(f"{index:02d}" for index in range(1, 10))
ORIGINAL_PRESERVED = ("01", "02", "03", "05", "07", "08", "09")
CONFIRMATION_RULE = dict(shared.CONFIRMATION_RULE,
    unchanged_success_controls=9, unchanged_known_miss_controls=0,
    target_cases=list(CASES), scope="Three exact fresh repeats of one selected case10 capture; nine prior successful settings remain unchanged")


def _bound_recovery(binding):
    directory = Path(binding["directory"])
    for key, name in (("contract_sha256", "contract.json"), ("report_sha256", "report.json"),
                      ("audit_sha256", "audit.json")):
        if binding[key] != sha(directory / name):
            raise ValueError("Prior recovery artifact changed: " + name)
    return shared.audited_report(directory)


def authenticate_recovery(parent, bindings, recovery_bindings):
    """Return nine exact successful manifests, after authenticating both studies."""
    search, report, _ = _bound_recovery(recovery_bindings["search"])
    confirmation, confirmed, _ = _bound_recovery(recovery_bindings["confirmation"])
    shared.verify_confirmation_association(Path(recovery_bindings["search"]["directory"]),
        search, report, confirmation)
    for key in ("contract_sha256", "report_sha256", "audit_sha256", "native_identity",
                "common_physics_source_sha256"):
        if search["parent_bindings"][key] != bindings[key]:
            raise ValueError("Prior correction belongs to a different paired parent: " + key)
    for key in ("scene", "assets", "calibration", "identity", "home", "prior"):
        if search[key] != parent[key] or confirmation[key] != parent[key]:
            raise ValueError("Prior correction changed the parent scene or model: " + key)
    if search["motion_protocol"] != bindings["motion_protocol"]:
        raise ValueError("Prior correction changed the motion protocol")
    originals = {shot["case"]: shot["manifest"] for shot in parent["shots"]}
    preserved = {case: copy.deepcopy(originals[case]) for case in ORIGINAL_PRESERVED}
    for case in ORIGINAL_PRESERVED:
        controls = [r for r in confirmed["records"] if r["case"] == case and r["kind"] == "preservation"]
        if (len(controls) != 1 or controls[0]["manifest"] != originals[case]
                or not controls[0]["audit"]["capture"] or controls[0]["audit"].get("invalid_physics", False)):
            raise ValueError("An original successful control was changed or did not capture")
    for case in ("04", "06"):
        rows = [r for r in confirmed["records"] if r["case"] == case and r["kind"] == "confirmation"]
        if (sorted(r["repeat"] for r in rows) != [1, 2, 3]
                or any(not r["audit"]["capture"] or not r["audit"]["released"]
                       or r["audit"].get("invalid_physics", False) for r in rows)
                or any(r["manifest"] != rows[0]["manifest"] for r in rows)):
            raise ValueError("Prior corrected recipe lacks three exact audited captures: " + case)
        preserved[case] = copy.deepcopy(rows[0]["manifest"])
    return dict(sorted(preserved.items()))


def preserved_sources(parent, bindings, recovery_bindings):
    """Preparation-facing alias: exact case → authenticated manifest mapping."""
    return authenticate_recovery(parent, bindings, recovery_bindings)


def _same_slot_recipe(slot, source):
    return (slot["manifest"] == source["manifest"]
        and slot["bucket_xy_m"] == source["bucket_xy_m"]
        and shared.parameters(slot) == shared.parameters(source))


def validate_scope(contract, parent, preserved):
    """Require only case10 search plus the exact original and nine successes."""
    if contract.get("cases") != list(CASES):
        raise ValueError("Only case10 is a search target")
    if contract.get("preservation_cases", list(PRESERVED)) != list(PRESERVED):
        raise ValueError("Exactly nine preservation positions required")
    for key in ("scene", "assets", "calibration", "identity", "home", "prior"):
        if contract[key] != parent[key]:
            raise ValueError("Last-miss experiment changed parent field: " + key)
    if contract["motion_protocol"] != contract["parent_bindings"]["motion_protocol"]:
        raise ValueError("Last-miss experiment changed the motion protocol")
    original = next(s["manifest"] for s in parent["shots"] if s["case"] == "10")
    entries = shared.validate_slots(contract)
    for slot in entries:
        if slot["kind"] in ("search", "confirmation"):
            if slot["case"] != "10" or slot["bucket_xy_m"] != original["request"]["bucket_xy_m"]:
                raise ValueError("Only the original case10 bucket may receive new settings")
        elif slot["kind"] == "original":
            if slot["case"] != "10" or slot["manifest"] != original:
                raise ValueError("Original case10 control changed")
        elif slot["kind"] == "preservation":
            if slot["case"] not in preserved or slot["manifest"] != preserved[slot["case"]]:
                raise ValueError("Previously successful checked recipe changed")
    for case in PRESERVED:
        group = [r for r in entries if r["kind"] == "preservation" and r["case"] == case]
        if len(group) != 1 or group[0]["repeat"] != 0:
            raise ValueError("Each preserved recipe requires exactly one unchanged control")
    controls = [r for r in entries if r["kind"] == "original"]
    expected = [0] if contract["stage"] == "search" else [1, 2, 3]
    if sorted(r["repeat"] for r in controls) != expected:
        raise ValueError("Missing or duplicated original-case10 controls")
    if contract["stage"] == "search" and (any(r["kind"] == "confirmation" for r in entries)
            or not any(r["kind"] == "search" for r in entries)
            or any(r["repeat"] != 0 for r in entries)):
        raise ValueError("Search requires candidate first attempts and unchanged controls")
    if contract["stage"] == "confirmation" and any(r["kind"] == "search" for r in entries):
        raise ValueError("Fresh confirmation cannot include new search requests")
    return entries


def verify_preparation(output, contract):
    """Bind every candidate and decline to its frozen menu and original proof."""
    if contract.get("menu_name") == "elbow":
        from .driven_last_miss_multistart import verify_preparation as verify_multistart
        return verify_multistart(output, contract)
    output = Path(output)
    for key, name in (("proposal_sha256", "proposals.json"), ("preparation_sha256", "preparation.json")):
        if contract[key] != sha(output / name):
            raise ValueError("Frozen preparation artifact changed: " + name)
    menu = read(output / "proposals.json")
    if set(menu["cases"]) != {"10"} or menu["rule"] != contract["rule"]:
        raise ValueError("Frozen case10 proposal scope changed")
    from .driven_last_miss_prepare import menu_for, rule_for
    original = next(row for row in shared.slots(contract) if row["kind"] == "original")
    menu_name = contract.get("menu_name", "initial")
    if menu_name != "initial" and "prior_search" not in contract:
        raise ValueError("A follow-up menu requires its audited prior-search binding")
    if menu["rule"] != rule_for(menu_name) or menu["cases"]["10"] != menu_for(original["manifest"], menu_name):
        raise ValueError("Search differs from the predeclared case10 menu: " + menu_name)
    proposals = {row["id"]: row for row in menu["cases"]["10"]}
    if len(proposals) != len(menu["cases"]["10"]):
        raise ValueError("Duplicate case10 proposal")
    preparations = read(output / "preparation.json")["cases"]
    if len(preparations) != 1 or preparations[0]["case"] != "10":
        raise ValueError("One case10 preparation record required")
    records = {row["proposal_id"]: row for row in preparations[0]["records"]}
    candidates = [row for row in shared.slots(contract) if row["kind"] == "search"]
    if (len(candidates) != len(proposals) or set(records) != set(proposals)
            or {row["proposal_id"] for row in candidates} != set(proposals)):
        raise ValueError("Each frozen proposal needs exactly one candidate outcome")
    for candidate in candidates:
        proposal = proposals[candidate["proposal_id"]]
        record = records[candidate["proposal_id"]]
        if candidate["proposal_sha256"] != digest(proposal) or record["proposal_sha256"] != digest(proposal):
            raise ValueError("Proposal changed after admission")
        if candidate["admitted"]:
            manifest = candidate["manifest"]
            request_path = contained(output, candidate["request_file"])
            if sha(request_path) != manifest["request_sha256"] or read(request_path) != manifest["request"]:
                raise ValueError("Candidate request changed after preparation")
            for key in ("values", "bucket_xy_m", "board_heading_offset_deg", "board_twist_deg"):
                if manifest["request"][key] != proposal[key]:
                    raise ValueError("Candidate changed the exact menu setting")
            if record["admitted"] != 1 or record["admitted_request_ids"] != [manifest["request"]["id"]]:
                raise ValueError("Candidate does not match its admission record")
            checked = extract_checked_path(request_path, contained(output, candidate["proof_root"]),
                home=contract["home"], scene=contract["scene"], sources=contract["prior"]["records"])
            if checked != manifest:
                raise ValueError("Candidate proof closure changed")
        elif record["admitted"] != 0 or candidate["reason"] != record["reason"] or not candidate["reason"]:
            raise ValueError("Declined proposal lacks its original failure evidence")
    return True


def contract_at(output):
    contract = shared.contract_at(Path(output))
    parent, actual_binding = parent_inputs(Path(contract["parent_bindings"]["directory"]) / "contract.json")
    if contract["parent_bindings"] != actual_binding:
        raise ValueError("Original paired comparison binding changed")
    preserved = authenticate_recovery(parent, actual_binding, contract["recovery_bindings"])
    validate_scope(contract, parent, preserved)
    declared = {row["case"]: row["manifest"] for row in contract["preserved_successes"]}
    if declared != preserved or len(contract["preserved_successes"]) != 9:
        raise ValueError("Declared preservation bank differs from the nine proven recipes")
    if contract["stage"] == "search":
        verify_preparation(output, contract)
        if "prior_search" in contract:
            earlier = Path(contract["prior_search"]["directory"])
            if earlier.resolve() == Path(output).resolve():
                raise ValueError("A follow-up search cannot refer to itself")
            prior, prior_report, _ = shared.audited_report(earlier)
            verify_earlier_association(earlier, prior, prior_report, contract)
    else:
        search = Path(contract["confirmation_from"]["directory"])
        if search.resolve() == Path(output).resolve():
            raise ValueError("Confirmation cannot refer to itself")
        source, report, _ = shared.audited_report(search)
        if source["stage"] != "search" or report["version"] != VERSION:
            raise ValueError("Confirmation must descend directly from a search")
        verify_preparation(search, source)
        verify_confirmation_association(search, source, report, contract)
    return contract


def run(output, wait_s=300, batch_size=32):
    contract_at(output)
    return shared.run(Path(output), wait_s, batch_size)


def audit(output):
    contract_at(output)
    return shared.audit(Path(output), cases=CASES, version=VERSION)


def audited_report(output):
    contract = contract_at(output)
    observed, report, receipt = shared.audited_report(output)
    if observed != contract or report["version"] != VERSION or receipt["version"] != VERSION:
        raise ValueError("A last-miss audit with the exact experiment scope is required")
    return contract, report, receipt


def select_winners(records):
    return shared.select_winners(records, cases=CASES)


def freeze_confirmation(search, destination):
    from .corrected_grid import source_manifest
    search, destination = Path(search), Path(destination)
    contract, report, _ = audited_report(search)
    if contract["stage"] != "search" or destination.exists():
        raise ValueError("A new confirmation directory and audited case10 search are required")
    winners = select_winners(report["records"])
    selected = []
    if "10" in winners:
        winner = winners["10"]
        for repeat in (1, 2, 3):
            selected.append(dict(id=f"last-confirm-10-r{repeat}", case="10", kind="confirmation", repeat=repeat,
                admitted=True, reason=None, manifest=copy.deepcopy(winner["manifest"]),
                bucket_xy_m=copy.deepcopy(winner["bucket_xy_m"]), parameters=shared.parameters(winner),
                source_parent_id=winner["id"], parent_id=winner["id"]))
    for original in shared.slots(contract):
        if original["kind"] == "original":
            for repeat in (1, 2, 3):
                selected.append(dict(copy.deepcopy(original), id=f"last-confirm-parent-10-r{repeat}", repeat=repeat))
        elif original["kind"] == "preservation":
            selected.append(dict(copy.deepcopy(original), id=f"last-confirm-preserve-{original['case']}-r0", repeat=0))
    frozen = copy.deepcopy(contract)
    frozen.pop("fingerprint", None)
    frozen.update(stage="confirmation", phase="confirmation", shots=selected,
        maximum_native_releases=len(selected), confirmation_rule=CONFIRMATION_RULE,
        confirmation_from=dict(directory=str(search.resolve()), contract_sha256=sha(search / "contract.json"),
            report_sha256=sha(search / "report.json"), audit_sha256=sha(search / "audit.json")),
        selected_winners={case: record["id"] for case, record in winners.items()},
        source_sha256=source_manifest(Path(__file__).resolve().parents[2]),
        selection="Three fresh exact repeats of a selected case10 capture plus unchanged original and nine successful controls")
    frozen["fingerprint"] = digest(frozen)
    shared.validate_slots(frozen)
    verify_confirmation_association(search, contract, report, frozen)
    destination.mkdir(parents=True, exist_ok=False)
    atomic(destination / "contract.json", frozen)
    return frozen


def verify_confirmation_association(search, search_contract, search_report, confirmation):
    if search_contract["stage"] != "search" or confirmation["stage"] != "confirmation":
        raise ValueError("Publication requires case10 search followed by fresh confirmation")
    for key, name in (("contract_sha256", "contract.json"), ("report_sha256", "report.json"), ("audit_sha256", "audit.json")):
        if confirmation["confirmation_from"].get(key) != sha(Path(search) / name):
            raise ValueError("Confirmation belongs to a different audited case10 search")
    for key in ("scene", "assets", "home", "prior", "calibration", "identity", "physics_substeps", "motion_protocol",
                "parent_bindings", "recovery_bindings", "preserved_successes", "cases"):
        if confirmation[key] != search_contract[key]:
            raise ValueError("Confirmation changed frozen experiment context: " + key)
    for key in ("menu_name", "prior_search", "cpu_evidence_sha256", "selection_sha256", "cpu_probe_counts"):
        if confirmation.get(key) != search_contract.get(key):
            raise ValueError("Confirmation changed search-pass provenance: " + key)
    if confirmation["confirmation_rule"] != CONFIRMATION_RULE:
        raise ValueError("Case10 confirmation winner/repeat rule changed")
    winners = select_winners(search_report["records"])
    if confirmation["selected_winners"] != {case: row["id"] for case, row in winners.items()}:
        raise ValueError("Confirmation changed the predeclared winner rule")
    entries = shared.slots(confirmation)
    repeats = [r for r in entries if r["kind"] == "confirmation"]
    if len(repeats) != 3*len(winners):
        raise ValueError("Each winner requires exactly three fresh repeats")
    for case, winner in winners.items():
        group = [r for r in repeats if r["case"] == case]
        if sorted(r["repeat"] for r in group) != [1, 2, 3] or any(
                r["parent_id"] != winner["id"] or not _same_slot_recipe(r, winner) for r in group):
            raise ValueError("Confirmation changed the exact winning request or repeat index")
    controls = [r for r in entries if r["kind"] != "confirmation"]
    if len(controls) != 12:
        raise ValueError("Case10 confirmation requires three original and nine preserved controls")
    for source in shared.slots(search_contract):
        if source["kind"] not in ("original", "preservation"):
            continue
        group = [r for r in controls if (r["case"], r["kind"]) == (source["case"], source["kind"])]
        expected = [1, 2, 3] if source["kind"] == "original" else [0]
        if sorted(r["repeat"] for r in group) != expected or any(not _same_slot_recipe(r, source) for r in group):
            raise ValueError("Confirmation changed an exact original or preserved control")
    return True


def verify_earlier_association(earlier, prior, report, current):
    """Keep the inspected first search bound to its explicit follow-up pass."""
    if prior["stage"] != "search" or current["stage"] != "search" or report["version"] != VERSION:
        raise ValueError("Two audited case10 searches are required")
    binding = current.get("prior_search")
    if not binding or Path(binding["directory"]).resolve() != Path(earlier).resolve():
        raise ValueError("Follow-up does not identify this earlier search")
    for key, name in (("contract_sha256", "contract.json"), ("report_sha256", "report.json"), ("audit_sha256", "audit.json")):
        if binding.get(key) != sha(Path(earlier) / name):
            raise ValueError("Earlier search artifact changed: " + name)
    for key in ("scene", "assets", "home", "prior", "calibration", "identity", "physics_substeps", "motion_protocol",
                "parent_bindings", "recovery_bindings", "preserved_successes", "cases"):
        if prior[key] != current[key]:
            raise ValueError("Follow-up changed shared experiment context: " + key)
    old = {r["id"] for r in shared.slots(prior)}
    if old & {r["id"] for r in shared.slots(current)}:
        raise ValueError("Search passes must use distinct trial IDs, including controls")
    return True


def earlier_search_paths(value):
    """Preserve the single-Path Python API and accept ordered repeated CLI flags."""
    if value is None:
        return []
    if isinstance(value, (str, Path)):
        return [Path(value)]
    return [Path(path) for path in value]


def verify_search_chain(studies, confirmation=None):
    """Authenticate oldest→newest adjacency and reject missing or reused trials.

    `studies` holds (directory, contract, report) for every search to display.
    The final search is the only source of a confirmation winner.
    """
    if not studies:
        raise ValueError("At least one audited search is required")
    if len({Path(item[0]).resolve() for item in studies}) != len(studies):
        raise ValueError("Ordered search directories must be distinct")
    if "prior_search" in studies[0][1]:
        raise ValueError("Supply every bound earlier search, oldest first")
    ids = set()
    for index, (directory, contract, report) in enumerate(studies):
        if contract["stage"] != "search":
            raise ValueError("Only searches belong in the ordered history")
        if index:
            verify_earlier_association(*studies[index-1], contract)
        trial_ids = [row["id"] for row in shared.slots(contract)]
        if len(set(trial_ids)) != len(trial_ids) or ids & set(trial_ids):
            raise ValueError("All published passes require globally distinct trial IDs")
        ids.update(trial_ids)
    if confirmation is not None:
        _, repeated, _ = confirmation
        latest, contract, report = studies[-1]
        verify_confirmation_association(latest, contract, report, repeated)
        trial_ids = [row["id"] for row in shared.slots(repeated)]
        if len(set(trial_ids)) != len(trial_ids) or ids & set(trial_ids):
            raise ValueError("Confirmation IDs must be distinct from all search passes")
    return True


def publish(output, destination, confirmation=None, earlier_search=None):
    contract, report, _ = audited_report(output)
    earlier = earlier_search_paths(earlier_search)
    if (not earlier) != ("prior_search" not in contract):
        raise ValueError("Supply the bound earlier search when publishing a follow-up")
    studies = []
    for directory in earlier:
        prior, prior_report, _ = audited_report(directory)
        studies.append((directory, prior, prior_report))
    studies.append((Path(output), contract, report))
    repeated = None
    if confirmation is not None:
        frozen, confirmation_report, _ = audited_report(confirmation)
        repeated = (Path(confirmation), frozen, confirmation_report)
    verify_search_chain(studies, repeated)
    return shared.publish(output, destination, confirmation, cases=CASES,
        display_version=DISPLAY_VERSION, replay_subdir="last-miss-replays",
        replay_endpoint="/api/driven-last-miss-replays/",
        replay_manifest_version="sircus-driven-last-miss-replay-manifest-v1",
        association_verifier=verify_confirmation_association,
        earlier_searches=earlier,
        earlier_association_verifier=verify_earlier_association,
        earlier_chain=True,
        metadata=dict(target_cases=list(CASES), preservation_cases=list(PRESERVED)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", choices=("run", "audit", "freeze-confirmation", "publish"), required=True)
    parser.add_argument("--wait-s", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--confirmation", type=Path)
    parser.add_argument("--earlier-search", type=Path, action="append",
        help="Repeat in oldest-to-newest order; include every hash-bound earlier search")
    parser.add_argument("--display", type=Path)
    args = parser.parse_args()
    if args.phase == "run":
        run(args.output, args.wait_s, args.batch_size)
    elif args.phase == "audit":
        print(json.dumps(audit(args.output)["summary"], allow_nan=False))
    elif args.phase == "freeze-confirmation":
        if args.confirmation is None:
            parser.error("--confirmation new-directory is required")
        result = freeze_confirmation(args.output, args.confirmation)
        print(json.dumps(dict(shots=len(result["shots"]), selected_winners=result["selected_winners"])))
    else:
        if args.display is None:
            parser.error("--display is required")
        publish(args.output, args.display, args.confirmation, args.earlier_search)


if __name__ == "__main__":
    main()
