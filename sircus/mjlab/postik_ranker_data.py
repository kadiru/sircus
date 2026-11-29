"""Derive pre-release, post-IK capture examples from the audited shot library.

Native metadata q10/q14 are the held control setpoints, written from ``q`` in
calibrated_env before integrating a ball flight. They are not the measured
``native_initial_q*`` or time-varying trajectory fields. Only those setpoints
and original requested geometry feed the recomputed analytic forecast.

The inherited library supplies version-4 labels and exact-setting deduplication.
Invalid native repeats are masked, never converted to capture-negative labels.
All historical positions remain excluded from the next fresh-position test.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import copy
import json
import multiprocessing
import os
from pathlib import Path
import time

from . import board_first_score
from .expanded_shot_library import (
    NOMINAL_CALIBRATION, NOMINAL_SCENE, PROTOCOL, SourceReader, command_key,
    digest, file_sha, lines, position, read, require, vector, verify_library,
)

VERSION = "sircus-postik-capture-data-v1"
FORECAST_VERSION = "sircus-intergrid-ballistic-rank-v1"
ARTIFACTS = {"train.jsonl", "val.jsonl", "all-positions.json", "summary.json"}
_PREDICTOR = None


def checked_request(row, reader):
    """Recover a clean pre-release request, binding joints to archived metadata."""
    evidence = row["feature_source"]
    native = reader.source_row(evidence["source"])
    require(native.get("native_release") is True, "Feature source was not released")
    require(native.get("contact_protocol") == PROTOCOL, "Feature source is not nominal native64")
    require(native.get("id") == evidence["id"], "Canonical native identity differs")
    require(native.get("native_cache_sha256") == evidence["native_sha256"]
            and native.get("native_cache_row") == evidence["native_row"],
            "Canonical native trace binding differs")
    original = row["request"]
    for name in ("bucket_xy_m", "values"):
        require(native[name] == original[name], "Canonical requested geometry differs: " + name)
    identity = dict(scene_sha256=NOMINAL_SCENE, calibration_fingerprint=NOMINAL_CALIBRATION)
    require(command_key(original, native, identity) == row["dedup_key"],
            "Actual arm command no longer matches deduplicated setting")
    request = {name: copy.deepcopy(original[name]) for name in (
        "values", "bucket_xy_m", "board_heading_offset_deg", "board_twist_deg", "intended_route")}
    request.update(id="postik-shot-" + row["dedup_key"],
                   selected_q10=vector(native["q10"], 6),
                   selected_q14=vector(native["q14"], 6))
    return request


def prepare_rows(library, *, root=Path("/"), verify_inputs=True,
                 max_settings_per_position=None):
    """Return clean rows, accounting and source bindings without forecasting.

    Optional capping is outcome-independent: the first exact-setting hashes at
    each bucket are retained. The default includes every valid native setting.
    Both cases retain the full historical exclusion inventory.
    """
    library = Path(library)
    base = verify_library(library, verify_inputs=verify_inputs)
    require(base["scoring_version"] == board_first_score.VERSION,
            "Post-IK training requires board-first version 4 labels")
    if max_settings_per_position is not None:
        require(type(max_settings_per_position) is int and max_settings_per_position > 0,
                "Per-position cap must be a positive integer")
    reader = SourceReader(root)
    rows, excluded, bucket_counts = [], Counter(), Counter()
    for split, filename in (("train", "train-dataset.jsonl"), ("validation", "validation-dataset.jsonl")):
        for row in sorted(lines(library / filename), key=lambda r: r["dedup_key"]):
            if row["valid_native_count"] <= 0:
                excluded["invalid_only_setting" if row.get("invalid_native_count") else "no_valid_release"] += 1
                continue
            valid = [e for e in row["evidence"] if not e["invalid"]]
            captured = sum(e["capture"] for e in valid)
            require(len(valid) == row["valid_native_count"] and
                    row["capture_probability"] == captured / len(valid),
                    "Fractional label disagrees with valid repeats")
            bucket = position(row["request"]["bucket_xy_m"])
            if max_settings_per_position is not None and bucket_counts[bucket] >= max_settings_per_position:
                excluded["deterministic_position_cap"] += 1
                continue
            request = checked_request(row, reader)
            bucket_counts[bucket] += 1
            rows.append(dict(split=split, dedup_key=row["dedup_key"], request=request,
                capture_probability=row["capture_probability"], valid_native_count=row["valid_native_count"],
                invalid_native_count=row["invalid_native_count"], capture_count=captured,
                repeats_count=row["repeats_count"], evidence=copy.deepcopy(row["evidence"]),
                feature_source=copy.deepcopy(row["feature_source"]),
                request_sha256=digest(request),
                labels_source="Existing audited version-4 library; valid-repeat capture fraction"))
    inputs = dict(reader.inputs)
    for name in ("library-manifest.json", "library-summary.json", "train-dataset.jsonl",
                 "validation-dataset.jsonl", "all-positions.json"):
        path = library / name
        inputs[str(path.resolve())] = file_sha(path)
    summary = dict(version=VERSION, scoring_version=board_first_score.VERSION,
        source_library_version=base["version"], source_library=str(library.resolve()),
        source_root=str(Path(root).resolve()),
        source_library_manifest_sha256=file_sha(library / "library-manifest.json"),
        retained_settings=len(rows), valid_native_attempts=sum(r["valid_native_count"] for r in rows),
        invalid_repeats_masked=sum(r["invalid_native_count"] for r in rows),
        settings_with_capture=sum(r["capture_count"] > 0 for r in rows), exclusions=dict(excluded),
        max_settings_per_position=max_settings_per_position,
        splits={split:dict(rows=sum(r["split"] == split for r in rows),
            positions=len({position(r["request"]["bucket_xy_m"]) for r in rows if r["split"] == split}))
            for split in ("train", "validation")},
        scope="Existing exact-setting identities and bucket splits preserved; all historical TEST is now development; no fresh test outcomes are included",
        feature_scope="Original requested geometry and held joint setpoints only; deterministic pre-release FlightRanker forecast; no measured flight/contact/outcome inputs",
        target_scope="One fractional capture target per distinct setting; invalid repeats excluded; bucket-balanced weighting belongs to model fitting")
    return rows, summary, inputs


def build(library, output, *, predictor=None, predict_many=None, prediction_identity,
          root=Path("/"), verify_inputs=True, max_settings_per_position=None,
          input_bindings=None, progress=None):
    """Freeze a derived dataset; ``predict_many`` enables isolated CPU workers.

    Exactly one predictor interface is accepted. Forecasts are computed from
    clean requests, never copied from historical measured fields.
    """
    from .postik_ranker_model import feature
    output = Path(output)
    require(not output.exists(), "Post-IK dataset output must be new")
    require((predictor is None) != (predict_many is None), "Supply exactly one prediction interface")
    require(prediction_identity.get("version") == FORECAST_VERSION,
            "Dataset must use the current FlightRanker forecast contract")
    rows, summary, inputs = prepare_rows(library, root=root, verify_inputs=verify_inputs,
                                        max_settings_per_position=max_settings_per_position)
    for path, checksum in (input_bindings or {}).items():
        require(file_sha(path) == checksum, "Forecast input changed: " + str(path))
        inputs[str(Path(path).resolve())] = checksum
    requests = [copy.deepcopy(row["request"]) for row in rows]
    predictions = predict_many(requests) if predict_many is not None else map(predictor, requests)
    count = 0
    for row, prediction in zip(rows, predictions, strict=True):
        # Features validate every used scalar and prevent accidental schema drift.
        feature(row["request"], prediction)
        digest(prediction)  # The entire frozen forecast must be finite JSON.
        row["prediction"] = copy.deepcopy(prediction)
        row["prediction_sha256"] = digest(prediction)
        count += 1
        if progress is not None:
            progress(count, len(rows))
    require(all(summary["splits"][split]["rows"] for split in ("train", "validation")),
            "Post-IK training needs both bucket-disjoint splits")
    output.mkdir(parents=True)
    for split, filename in (("train", "train.jsonl"), ("validation", "val.jsonl")):
        with (output / filename).open("w") as stream:
            for row in rows:
                if row["split"] == split:
                    stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    (output / "all-positions.json").write_text((Path(library) / "all-positions.json").read_text())
    summary.update(status="built", prediction_identity=copy.deepcopy(prediction_identity))
    (output / "summary.json").write_text(json.dumps(summary, sort_keys=True, indent=2, allow_nan=False) + "\n")
    manifest = dict(version=VERSION, inputs=inputs, prediction_identity=prediction_identity,
                    artifacts={name: file_sha(output / name) for name in sorted(ARTIFACTS)})
    (output / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False) + "\n")
    return summary


def verify_dataset(path, *, verify_inputs=True):
    """Recheck frozen bytes, labels, clean fields and inherited split identity."""
    from .postik_ranker_model import feature
    path = Path(path)
    manifest = read(path / "manifest.json")
    require(manifest.get("version") == VERSION and set(manifest["artifacts"]) == ARTIFACTS,
            "Unexpected post-IK dataset manifest")
    for name, checksum in manifest["artifacts"].items():
        require(file_sha(path / name) == checksum, "Post-IK artifact changed: " + name)
    if verify_inputs:
        for filename, checksum in manifest["inputs"].items():
            require(file_sha(filename) == checksum, "Post-IK source changed: " + filename)
    summary = read(path / "summary.json")
    require(summary["prediction_identity"] == manifest["prediction_identity"], "Forecast identity changed")
    require(manifest["prediction_identity"].get("version") == FORECAST_VERSION,
            "Unsupported analytic forecast identity")
    # Hashes protect frozen bytes; independently rebuilding the non-forecast
    # rows also proves that labels, splits, selected joints, and exclusions came
    # from those bytes. No simulation or measured future feature is introduced.
    # The original library's large native archives need not be rehashed here:
    # its own frozen artifacts and each canonical metadata source are checked.
    canonical, inherited, inherited_inputs = prepare_rows(
        summary["source_library"], root=Path(summary["source_root"]), verify_inputs=False,
        max_settings_per_position=summary["max_settings_per_position"])
    require(all(summary.get(name) == value for name, value in inherited.items()),
            "Derived accounting or source split identity differs")
    require(all(manifest["inputs"].get(name) == checksum for name, checksum in inherited_inputs.items()),
            "Canonical library/source binding differs")
    require(file_sha(path / "all-positions.json") ==
            file_sha(Path(summary["source_library"]) / "all-positions.json"),
            "Historical exclusion inventory differs from source library")
    expected_rows = {row["dedup_key"]: row for row in canonical}
    expected_fields = {"id", "values", "bucket_xy_m", "board_heading_offset_deg", "board_twist_deg",
                       "intended_route", "selected_q10", "selected_q14"}
    positions, keys, all_rows = defaultdict(set), set(), []
    for split, filename in (("train", "train.jsonl"), ("validation", "val.jsonl")):
        rows = lines(path / filename)
        for row in rows:
            require(row["split"] == split and row["dedup_key"] not in keys, "Duplicate setting or wrong split")
            require({k:v for k,v in row.items() if k not in {"prediction", "prediction_sha256"}} ==
                    expected_rows.get(row["dedup_key"]),
                    "Derived row differs from canonical source labels, split or command")
            keys.add(row["dedup_key"])
            positions[split].add(position(row["request"]["bucket_xy_m"]))
            require(set(row["request"]) == expected_fields, "Non-pre-release field in clean request")
            require(digest(row["request"]) == row["request_sha256"] and
                    digest(row["prediction"]) == row["prediction_sha256"], "Feature binding changed")
            feature(row["request"], row["prediction"])
            valid = [e for e in row["evidence"] if not e["invalid"]]
            require(len(valid) == row["valid_native_count"] > 0, "Valid native count differs")
            require(row["capture_count"] == sum(e["capture"] for e in valid) and
                    row["capture_probability"] == row["capture_count"] / len(valid), "Capture label changed")
            require(row["invalid_native_count"] == len(row["evidence"]) - len(valid), "Invalid mask differs")
            all_rows.append(row)
        require(summary["splits"][split] == dict(rows=len(rows), positions=len(positions[split])),
                "Split accounting differs")
    require(not positions["train"] & positions["validation"], "Bucket train/validation leakage")
    inventory = {position(p) for p in read(path / "all-positions.json")}
    require(positions["train"] | positions["validation"] <= inventory, "Historical exclusions missing")
    require(summary["retained_settings"] == len(all_rows), "Retained settings count differs")
    require(keys == set(expected_rows), "Canonical source settings were omitted or added")
    return summary


def forecast_config(source_study, assets):
    """Load the historical current-planner rule; do not change contact scoring."""
    from .benchmark_verify import digest as contract_digest
    source_study, assets = Path(source_study), Path(assets)
    contract = read(source_study / "contract.json")
    require(contract.get("fingerprint") == contract_digest({k:v for k,v in contract.items() if k != "fingerprint"}),
            "Forecast source contract changed")
    rule = contract["flight_ranking"]["rule"]
    require(rule["version"] == FORECAST_VERSION and contract["identity"]["scene_sha256"] == NOMINAL_SCENE,
            "Forecast scene/rule is incompatible")
    calibration_path = source_study / "calibration.json"
    require(file_sha(calibration_path) == contract["frozen_inputs"]["calibration.json"],
            "Forecast calibration differs from frozen study")
    bindings = {str(p.resolve()):file_sha(p) for p in (source_study / "contract.json", calibration_path)}
    # Explicit fingerprints bind the same already installed collision assets.
    for relative, checksum in contract["identity"]["asset_sha256"].items():
        path = assets.parent / relative
        require(path.is_file() and file_sha(path) == checksum, "Forecast asset differs: " + str(path))
        bindings[str(path.resolve())] = checksum
    calibration_document = read(calibration_path)
    # The archived document wraps the scoring calibration and evidence. The
    # current planner passes only score_config to FlightRanker.
    config = dict(scene=contract["scene"], calibration=calibration_document["score_config"],
                  assets=str(assets), rule=rule)
    identity = dict(version=FORECAST_VERSION, scene_sha256=NOMINAL_SCENE,
        native_calibration_fingerprint=NOMINAL_CALIBRATION,
        calibration_document_fingerprint=calibration_document["fingerprint"], rule_sha256=digest(rule),
        contract_sha256=bindings[str((source_study / "contract.json").resolve())],
        forecast_implementation="intergrid_flight_ranker.FlightRanker.predict")
    return config, identity, bindings


def _worker_init(config):
    global _PREDICTOR
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Post-IK feature preparation requires CUDA_VISIBLE_DEVICES=''")
    if hasattr(os, "nice"):
        os.nice(10)
    from .intergrid_flight_ranker import FlightRanker
    _PREDICTOR = FlightRanker(config["scene"], config["calibration"], Path(config["assets"]), config["rule"])


def _worker_predict(request):
    return _PREDICTOR.predict(request)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--source-study", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-settings-per-position", type=int)
    args = parser.parse_args()
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "Feature preparation must hide CUDA")
    require(1 <= args.workers <= 8, "Use one to eight isolated CPU workers")
    config, identity, bindings = forecast_config(args.source_study, args.assets)
    started = time.monotonic()
    def progress(done, total):
        if done % 100 == 0 or done == total:
            print(json.dumps(dict(completed=done, total=total, elapsed_s=time.monotonic()-started)), flush=True)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=_worker_init, initargs=(config,)) as pool:
        result = build(args.library, args.output,
            predict_many=lambda requests:pool.map(_worker_predict, requests, chunksize=8),
            prediction_identity=identity, input_bindings=bindings, progress=progress,
            max_settings_per_position=args.max_settings_per_position)
    print(json.dumps(result, sort_keys=True, indent=2), flush=True)


if __name__ == "__main__":
    main()
