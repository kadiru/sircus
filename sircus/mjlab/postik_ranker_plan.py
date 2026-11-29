"""Outcome-blind reranking of the current planner's already checked shots.

The existing planner still owns its menu, pre-IK ordering, check budget,
early return and exact arm/path admission. This module changes only the final
choice within its completed snapshot. It never runs IK, extends a deadline,
executes a native drop, or infers that an obstructed future rebound is forbidden.

Both compared methods share the same CPU preparation. Report the baseline's
request time and the added prediction time, not independent end-to-end runs.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path
import re
from time import perf_counter

from .benchmark_verify import contained, digest, sha
from .intergrid_flight_ranker import RULE_VERSION as FORECAST_VERSION
from .planning_budget_plan import _wrap_choice
from .stalled_reference_plan import request_mode

VERSION = "sircus-postik-checked-pool-rerank-v1"
METHODS = ("current", "postik")
STAGES = ("neural", "branches")
_ADMIN_KEYS = frozenset(("id", "method", "stratum"))
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def physical_request(request):
    """Keep all fields except the three administrative choice-wrapper fields."""
    return {key: value for key, value in request.items() if key not in _ADMIN_KEYS}


def _finite(value, name, *, nonnegative=False):
    if (type(value) not in (float, int) or not math.isfinite(value)
            or (nonnegative and value < 0)):
        raise ValueError(f"Finite {'nonnegative ' if nonnegative else ''}{name} required")
    return float(value)


def _request_proofs(request, layout, proof_root):
    if (not isinstance(request, dict) or request.get("native_prepared") is not True
            or request.get("bucket_xy_m") != layout["bucket_xy_m"]
            or request.get("context_id") != layout["id"]):
        raise ValueError("Candidate is not an admitted request for this target")
    if request.get("stratum", layout["stratum"]) != layout["stratum"]:
        raise ValueError("Candidate stratum differs from target")
    adapter = request_mode(request)
    for key in ("context_resolution", "prepared_connection"):
        expected = request.get(key + "_sha256")
        relative = request.get(key + "_file")
        if not isinstance(expected, str) or not _SHA256.fullmatch(expected):
            raise ValueError("Candidate requires immutable pose/path proof hashes")
        if (not isinstance(relative, str) or not relative or Path(relative).is_absolute()
                or any(part in (".", "..") for part in Path(relative).parts)):
            raise ValueError("Candidate proof path must be relative and contained")
        if proof_root is not None and sha(contained(Path(proof_root), relative)) != expected:
            raise ValueError("Candidate proof bytes changed after setup")
    return adapter


def checked_candidates(current, *, proof_root=None):
    """Extract the exact published pool; keep the current choice first for ties.

    ``current`` must be the verified return from StalledReferencePlanner. When
    proof_root is absent this checks proof bindings only; the enclosing runner
    remains responsible for checking the referenced bytes before native replay.
    """
    if current.get("status") not in {"completed", "deadline"}:
        raise ValueError("Worker errors cannot become a fallback or setup decline")
    layout, choice = current["layout"], current["choice"]
    if (choice.get("context_id") != layout["id"]
            or choice.get("bucket_xy_m") != layout["bucket_xy_m"]):
        raise ValueError("Current choice does not belong to target layout")
    selected = choice["request"]
    pool, identifiers, physical = [], set(), set()
    for stage in STAGES:
        for request in current["plan"][stage]["admitted"]:
            name = request.get("id")
            if not isinstance(name, str) or not name or name in identifiers:
                raise ValueError("Checked candidate IDs must be nonempty and unique")
            identifiers.add(name)
            _request_proofs(request, layout, proof_root)
            identity = digest(physical_request(request))
            if identity not in physical:
                physical.add(identity)
                pool.append(request)
    if selected is None:
        if pool:
            raise ValueError("An admitted candidate pool cannot accompany a declined choice")
        return []
    _request_proofs(selected, layout, proof_root)
    identity = digest(physical_request(selected))
    matching = [request for request in pool if digest(physical_request(request)) == identity]
    if len(matching) != 1:
        raise ValueError("Current checked shot is absent from its complete admitted pool")
    first = matching[0]
    return [first] + [request for request in pool if request is not first]


def _postik_choice(current, request, prediction):
    result = _wrap_choice(current["choice"], "postik")
    if request is None:
        return result
    result.update(request=dict(copy.deepcopy(request), id=result["id"], method="postik",
                               stratum=current["layout"]["stratum"]),
                  intended_route=request["intended_route"], prediction=copy.deepcopy(prediction),
                  candidate_pool="current_checked_postik_reranked")
    # Same diagnostic as clearance_expansion_plan.needs_expansion, without
    # importing its training/runtime module chain into pure JSON inference.
    # This field is not a new rejection rule.
    score = (prediction or {}).get("score_m")
    result["predicted_flight_risk"] = (type(score) not in (float, int)
        or not math.isfinite(score) or score <= 0.)
    return result


def rerank_current(current, checkpoint, ranker, *, clock=perf_counter, proof_root=None):
    """Predict capture for the same checked pool, preserving exact shot proofs.

    The frozen model's largest probability wins. Equal probabilities keep the
    current shot, then original admitted order. Model/forecast/proof failures
    raise instead of being silently represented as successful fallback behavior.
    A one-candidate pool necessarily preserves the current physical command.
    """
    from .postik_ranker_model import feature, predict
    started = _finite(clock(), "reranking start")
    baseline_wall = _finite(current["request_wall_s"], "current request wall", nonnegative=True)
    pool = checked_candidates(current, proof_root=proof_root)
    rows = []
    for request in pool:
        prediction = ranker.predict(request)
        if not isinstance(prediction, dict) or not all(key in prediction for key in (
                "board_launch_m", "board_velocity_m_s", "table_contact_m",
                "direct", "table", "predicted_route", "score_m")):
            raise ValueError("Post-IK ranking requires a complete current flight forecast")
        probability = _finite(predict(checkpoint, request, prediction)["capture_probability"],
                              "capture probability")
        if not 0 <= probability <= 1:
            raise ValueError("Capture probability must be between zero and one")
        rows.append(dict(id=request["id"], request_sha256=digest(request),
                         physical_request_sha256=digest(physical_request(request)),
                         adapter=request_mode(request), prediction=copy.deepcopy(prediction),
                         prediction_sha256=digest(prediction),
                         feature_sha256=digest(feature(request, prediction)),
                         capture_probability=probability))
    winner = max(range(len(rows)), key=lambda i: rows[i]["capture_probability"]) if rows else None
    selected = None if winner is None else pool[winner]
    predicted = None if winner is None else rows[winner]["prediction"]
    choices = dict(current=_wrap_choice(current["choice"], "current"),
                   postik=_postik_choice(current, selected, predicted))
    ended = _finite(clock(), "reranking end")
    if ended < started:
        raise ValueError("Reranking clock moved backward")
    elapsed = ended - started
    return dict(version=VERSION, context_id=current["layout"]["id"],
        source_result_sha256=digest(current), source_choice_sha256=digest(current["choice"]),
        checkpoint_sha256=digest(checkpoint), layout_sha256=digest(current["layout"]),
        forecast_version=FORECAST_VERSION,
        candidate_count=len(rows), candidates=rows, choices=choices,
        current_source_candidate_id=pool[0]["id"] if pool else None,
        selected_source_candidate_id=selected["id"] if selected else None,
        changed_choice=winner not in (None, 0),
        preserved_current=winner in (None, 0),
        selection_uses_native_outcomes=False,
        setup_shared=True, extra_setup_checks=0,
        timing=dict(shared_current_request_s=baseline_wall, rerank_s=elapsed,
            postik_shared_request_s=baseline_wall+elapsed,
            scope="One current-planner setup pass shared by both methods. Post-IK time is the shared full request plus measured forecast/inference/proof-binding overhead; this is not independent planner timing or an equal-total-budget claim."))


def slots_for_selection(current, selection, repeats=1):
    """Create paired independent releases without changing a physical command."""
    if type(repeats) is not int or repeats < 1:
        raise ValueError("Positive integral repetition count required")
    if (selection.get("version") != VERSION
            or selection.get("source_result_sha256") != digest(current)
            or selection.get("layout_sha256") != digest(current["layout"])
            or selection.get("source_choice_sha256") != digest(current["choice"])):
        raise ValueError("Source setup changed after post-IK selection")
    pool = checked_candidates(current)
    expected_ids = [r["id"] for r in pool]
    rows = selection["candidates"]
    if selection["candidate_count"] != len(pool) or [r["id"] for r in rows] != expected_ids:
        raise ValueError("Reranking candidate pool changed")
    for request, row in zip(pool, rows, strict=True):
        if (row["request_sha256"] != digest(request)
                or row["physical_request_sha256"] != digest(physical_request(request))
                or row["prediction_sha256"] != digest(row["prediction"])
                or not 0 <= _finite(row["capture_probability"], "capture probability") <= 1):
            raise ValueError("Reranking receipt no longer binds its checked request")
    index = max(range(len(rows)), key=lambda i: rows[i]["capture_probability"]) if rows else None
    selected = None if index is None else pool[index]
    if (selection["current_source_candidate_id"] != (pool[0]["id"] if pool else None)
            or selection["selected_source_candidate_id"] != (selected["id"] if selected else None)
            or selection["changed_choice"] != (index not in (None, 0))
            or selection["preserved_current"] != (index in (None, 0))):
        raise ValueError("Selected shot differs from frozen probability rule")
    expected_choices = dict(current=_wrap_choice(current["choice"], "current"),
        postik=_postik_choice(current, selected, None if index is None else rows[index]["prediction"]))
    if selection["choices"] != expected_choices:
        raise ValueError("Selected physical command or metadata changed")
    slots = []
    for method in METHODS:
        choice = selection["choices"][method]
        for repeat in range(repeats):
            slot = copy.deepcopy(choice)
            name = f"{current['layout']['id']}-{method}-r{repeat:02d}"
            slot.update(id=name, source_method="current", repeat_index=repeat,
                source_choice_sha256=digest(choice),
                source_request_sha256=digest(choice["request"]),
                selection_version=VERSION, selection_sha256=digest(selection))
            if slot["request"] is not None:
                slot["request"]["id"] = name
            slots.append(slot)
    return slots


def description():
    return dict(version=VERSION, methods=list(METHODS),
        rule="Rank the unchanged current planner's completed admitted pool by frozen post-IK capture probability; stable ties preserve its checked choice.",
        menu_changed=False, pre_ik_order_changed=False, additional_ik_checks=0,
        arm_path_gates_changed=False, native_outcomes_used=False,
        predicted_robot_contacts_forbidden=False, native_scoring_changed=False,
        feature_forecast_version=FORECAST_VERSION,
        timing="Shared current preparation plus separately measured reranking overhead; independent native drops.",
        limitations="Early-return pools can contain only one shot; no model can change that choice without a separate search-policy experiment.")
