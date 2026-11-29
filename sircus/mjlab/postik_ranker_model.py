"""Capture ranking after exact arm setup checks, using pre-release information.

Unlike the historical pre-IK selector, this model receives the actual checked
joint pair and the deterministic analytic flight forecast for that pair. It
does not use measured contacts, trajectories, retention, or test outcomes as
features. Those observations provide training targets only. Missing forecast
quantities have explicit masks; negative arm clearance is a feature, not a
veto, because later robot/table contacts are permitted by scoring version 4.

Fitting is position-balanced supervised learning on CPU. Frozen plain JSON
inference needs neither torch nor a simulator and never changes an arm proof.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import math

from . import neural_shot_model as base


VERSION = "sircus-post-ik-capture-ranker-v1"
FEATURE_VERSION = "sircus-checked-joints-analytic-flight-v1"
LABEL_VERSION = "sircus-board-first-native-capture-v4"
ARCHITECTURE = (64, 32, 1)
DEFAULT_EPOCHS = (100, 250, 500)
HEADS = ("capture_given_checked_setup",)

# The first 18 fields in the historical encoder contain only proposed geometry.
# Source hints are deliberately replaced by the actual solved joint setpoints.
GEOMETRY_NAMES = base.FEATURE_NAMES[:18]
JOINT_NAMES = tuple(f"{function}_selected_arm{arm}_joint{joint}"
                    for arm in (10, 14) for joint in range(1, 7)
                    for function in ("sin", "cos"))
VECTOR_NAMES = tuple(name for prefix in ("board_launch", "board_velocity", "table_contact")
                     for name in (f"{prefix}_missing", f"{prefix}_x",
                                  f"{prefix}_y", f"{prefix}_z"))
ROUTE_NAMES = tuple(name for route in ("direct", "table") for name in (
    f"{route}_missing", f"{route}_rim_xy_missing", f"{route}_rim_minus_bucket_x",
    f"{route}_rim_minus_bucket_y", f"{route}_rim_clearance_missing",
    f"{route}_rim_clearance", f"{route}_arm_clearance_missing", f"{route}_arm_clearance"))
FEATURE_NAMES = (*GEOMETRY_NAMES, *JOINT_NAMES, *VECTOR_NAMES, *ROUTE_NAMES,
                 "score_missing", "score", "table_edge_margin_missing", "table_edge_margin",
                 "predicted_route_unknown", "predicted_route_direct", "predicted_route_table")


def _probability(value):
    value = base._number(value)
    if not 0. <= value <= 1.:
        raise ValueError("A finite probability in [0, 1] is required")
    return value


def _optional_scalar(value, scale):
    return [1., 0.] if value is None else [0., base._number(value) / scale]


def _optional_vector(value, length, *, offset, scales):
    if value is None:
        return [1., *([0.] * length)]
    vector = base._vector(value, length)
    return [0., *((number - origin) / scale for number, origin, scale in
                  zip(vector, offset, scales, strict=True))]


def feature(request, prediction):
    """Encode an admitted command and its *analytic* pre-release prediction.

    Only named fields below are read. The caller authenticates/recomputes the
    forecast from the same frozen geometry and joint pair; a dictionary cannot
    itself prove its provenance. Extra fields, including observed outcomes and
    contact histories, never enter the vector. No source seed substitutes for
    missing solved joints.
    """
    if not isinstance(request, dict) or not isinstance(prediction, dict):
        raise ValueError("A checked request and analytic prediction are required")
    encoded = base.feature(dict(request, seed_q10=None, seed_q14=None))[:18]
    bucket = base._vector(request["bucket_xy_m"], 2)
    geometry = base._vector(request["values"], 5)
    for arm in (10, 14):
        if f"selected_q{arm}" not in request:
            raise ValueError("Post-IK features require both actual selected joint vectors")
        for angle in base._vector(request[f"selected_q{arm}"], 6):
            encoded.extend((math.sin(angle), math.cos(angle)))

    encoded.extend(_optional_vector(prediction.get("board_launch_m"), 3,
                    offset=geometry[:3], scales=(.2, .2, .2)))
    encoded.extend(_optional_vector(prediction.get("board_velocity_m_s"), 3,
                    offset=(0., 0., 0.), scales=(3., 3., 3.)))
    encoded.extend(_optional_vector(prediction.get("table_contact_m"), 3,
                    offset=(*bucket, 0.), scales=(.6, .6, .5)))
    for route in ("direct", "table"):
        forecast = prediction.get(route)
        if forecast is not None and not isinstance(forecast, dict):
            raise ValueError("A route forecast must be a mapping or None")
        encoded.append(float(forecast is None))
        forecast = forecast or {}
        encoded.extend(_optional_vector(forecast.get("rim_xy_m"), 2,
                        offset=bucket, scales=(.2, .2)))
        encoded.extend(_optional_scalar(forecast.get("rim_clearance_m"), .1))
        encoded.extend(_optional_scalar(forecast.get("arm_clearance_m"), .1))
    encoded.extend(_optional_scalar(prediction.get("score_m"), .1))
    encoded.extend(_optional_scalar(prediction.get("table_edge_margin_m"), .3))
    route = prediction.get("predicted_route")
    if route not in (None, "direct", "table"):
        raise ValueError("Analytic predicted route must be direct, table or None")
    encoded.extend(float(route == option) for option in (None, "direct", "table"))
    if len(encoded) != len(FEATURE_NAMES) or not all(map(math.isfinite, encoded)):
        raise ValueError("Invalid checked-pose feature encoding")
    return encoded


def encoded(rows, split):
    """Validate deduplicated, valid released settings in one declared split."""
    if split not in ("train", "validation") or not rows:
        raise ValueError("A nonempty declared train/validation split is required")
    result, keys, identifiers = [], set(), set()
    for row in rows:
        if row.get("split") != split:
            raise ValueError("Only the declared train/validation split is allowed")
        key = row.get("dedup_key")
        request = row["request"]
        identity = request.get("id")
        if (not isinstance(key, str) or not key or key in keys
                or not isinstance(identity, str) or not identity or identity in identifiers):
            raise ValueError("Settings and request IDs must be nonempty and deduplicated")
        keys.add(key)
        identifiers.add(identity)
        valid = row.get("valid_native_count")
        if type(valid) is not int or valid <= 0:
            raise ValueError("Only settings with valid released capture labels may train the ranker")
        if row.get("setup_ok") is False or row.get("setup_probability", 1.) != 1.:
            raise ValueError("Post-IK capture targets require admitted setups")
        result.append(dict(id=identity, dedup_key=key, position=base._position(request),
                           feature=feature(request, row["prediction"]),
                           target=_probability(row.get("capture_probability"))))
    return result


def weights(data):
    """One equal weight per bucket, shared equally across its distinct settings."""
    counts = Counter(row["position"] for row in data)
    return [1. / (len(counts) * counts[row["position"]]) for row in data]


def constant_baseline(training, validation):
    """Validation benchmark that predicts only TRAIN's balanced capture mean."""
    observed = math.fsum(w * row["target"] for w, row in zip(weights(training), training, strict=True))
    predicted = min(1. - 1e-6, max(1e-6, observed))
    val_weights = weights(validation)
    loss = math.fsum(w * (-row["target"] * math.log(predicted)
                         - (1. - row["target"]) * math.log1p(-predicted))
                    for w, row in zip(val_weights, validation, strict=True))
    brier = math.fsum(w * (predicted - row["target"]) ** 2
                     for w, row in zip(val_weights, validation, strict=True))
    return dict(training_balanced_capture_fraction=observed,
                predicted_capture_probability=predicted, loss=loss, brier=brier,
                probability_clipping_epsilon=1e-6)


def _validate_checkpoint(checkpoint):
    if (checkpoint.get("version") != VERSION or checkpoint.get("feature_version") != FEATURE_VERSION
            or checkpoint.get("feature_names") != list(FEATURE_NAMES)
            or checkpoint.get("label_version") != LABEL_VERSION
            or checkpoint.get("heads") != list(HEADS)
            or checkpoint.get("activation") != "relu"
            or checkpoint.get("architecture") != [len(FEATURE_NAMES), *ARCHITECTURE]):
        raise ValueError("Unsupported post-IK ranker checkpoint")
    layers = checkpoint.get("layers")
    if not isinstance(layers, list) or len(layers) != len(ARCHITECTURE):
        raise ValueError("Checkpoint requires three dense layers")
    inputs = len(FEATURE_NAMES)
    for layer, outputs in zip(layers, ARCHITECTURE, strict=True):
        if (not isinstance(layer, dict) or not isinstance(layer.get("weight"), list)
                or len(layer["weight"]) != outputs):
            raise ValueError("Incorrect checkpoint weight shape")
        for row in layer["weight"]:
            base._vector(row, inputs)
        base._vector(layer.get("bias"), outputs)
        inputs = outputs
    if "fingerprint" in checkpoint:
        expected = base._digest({k: v for k, v in checkpoint.items() if k != "fingerprint"})
        if checkpoint["fingerprint"] != expected:
            raise ValueError("Post-IK checkpoint fingerprint changed")


def _logit(checkpoint, values):
    for index, layer in enumerate(checkpoint["layers"]):
        values = [bias + math.fsum(weight * value for weight, value in zip(row, values, strict=True))
                  for row, bias in zip(layer["weight"], layer["bias"], strict=True)]
        if index < len(ARCHITECTURE) - 1:
            values = [max(0., value) for value in values]
    return values[0]


def predict(checkpoint, request, prediction):
    """Predict capture probability; never authorize a pose or claim certainty."""
    _validate_checkpoint(checkpoint)
    return dict(capture_probability=base._sigmoid(_logit(checkpoint, feature(request, prediction))))


def order(checkpoint, pairs):
    """Rank (checked_request, analytic_prediction) pairs, preserving stable ties."""
    _validate_checkpoint(checkpoint)
    scored, seen = [], set()
    for index, pair in enumerate(pairs):
        request, prediction = pair
        identity = request.get("id")
        if not isinstance(identity, str) or not identity or identity in seen:
            raise ValueError("Ranked checked requests need distinct nonempty IDs")
        seen.add(identity)
        probability = base._sigmoid(_logit(checkpoint, feature(request, prediction)))
        scored.append((-probability, index, pair))
    return [pair for _, _, pair in sorted(scored, key=lambda row: row[:2])]


def metrics(checkpoint, data):
    """Position-balanced offline metrics, not fresh-position capture accuracy."""
    _validate_checkpoint(checkpoint)
    logits = [_logit(checkpoint, row["feature"]) for row in data]
    probability = list(map(base._sigmoid, logits))
    weight = weights(data)
    bce = math.fsum(w * (max(z, 0.) - z * row["target"] + math.log1p(math.exp(-abs(z))))
                    for row, z, w in zip(data, logits, weight, strict=True))
    brier = math.fsum(w * (p - row["target"]) ** 2
                      for row, p, w in zip(data, probability, weight, strict=True))
    grouped = defaultdict(list)
    for index, (row, p) in enumerate(zip(data, probability, strict=True)):
        grouped[row["position"]].append((-p, index, row["target"]))
    top = [min(rows, key=lambda row: row[:2])[2] for rows in grouped.values()]
    return dict(loss=bce, brier=brier, positions=len(grouped), rows=len(data),
                mean_predicted_capture=math.fsum(w * p for w, p in zip(weight, probability, strict=True)),
                mean_observed_capture=math.fsum(w * row["target"] for w, row in zip(weight, data, strict=True)),
                mean_top_recorded_capture_fraction=math.fsum(top) / len(top))


def fit(training_rows, validation_rows, *, seed=2026112801, epochs=DEFAULT_EPOCHS):
    """Fit on TRAIN only, selecting a frozen epoch by position-balanced val BCE.

    Rows contain a clean checked request, recomputed prediction, split, dedup
    key, positive valid_native_count and fractional capture_probability target.
    Repeated attempts affect the target fraction, not the setting's weight.
    Outcome provenance/scorer audits are the dataset producer's responsibility.
    """
    training = encoded(training_rows, "train")
    validation = encoded(validation_rows, "validation")
    position_sets = [{row["position"] for row in data} for data in (training, validation)]
    if position_sets[0] & position_sets[1]:
        raise ValueError("TRAIN and validation bucket positions must be disjoint")
    if {r["dedup_key"] for r in training} & {r["dedup_key"] for r in validation}:
        raise ValueError("A setting cannot cross training/validation splits")
    if (not epochs or list(epochs) != sorted(set(epochs))
            or any(type(v) is not int or not 0 < v <= 5000 for v in epochs)):
        raise ValueError("Expected increasing positive epoch checkpoints <=5000")
    if type(seed) is not int or not 0 <= seed < 2 ** 63:
        raise ValueError("Seed must be a nonnegative signed-64-bit integer")
    import torch
    from torch import nn

    metadata = dict(version=VERSION, feature_version=FEATURE_VERSION,
        feature_names=list(FEATURE_NAMES), label_version=LABEL_VERSION, heads=list(HEADS),
        architecture=[len(FEATURE_NAMES), *ARCHITECTURE], activation="relu", seed=seed,
        device="cpu", learning_rate=base.LEARNING_RATE, weight_decay=base.WEIGHT_DECAY,
        checkpoint_epochs=list(epochs), training_sha256=base._digest(training_rows),
        validation_sha256=base._digest(validation_rows), training_rows=len(training),
        validation_rows=len(validation), training_positions=len(position_sets[0]),
        validation_positions=len(position_sets[1]),
        weighting="Equal weight per bucket, equal weight per distinct setting; repeats only estimate the target fraction",
        selection="Lowest position-balanced validation BCE; earlier epoch on ties",
        input_scope="Checked commanded joints and geometry plus analytic pre-release forecasts; no measured future contacts, flight, retention or test outcomes")
    threads, history, best = torch.get_num_threads(), [], None
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = nn.Sequential(nn.Linear(len(FEATURE_NAMES), 64, device="cpu"), nn.ReLU(),
                                nn.Linear(64, 32, device="cpu"), nn.ReLU(),
                                nn.Linear(32, 1, device="cpu"))
            optimizer = torch.optim.Adam(net.parameters(), lr=base.LEARNING_RATE,
                                         weight_decay=base.WEIGHT_DECAY)
            def tensors(data):
                return (torch.tensor([r["feature"] for r in data], dtype=torch.float32, device="cpu"),
                        torch.tensor([r["target"] for r in data], dtype=torch.float32, device="cpu"),
                        torch.tensor(weights(data), dtype=torch.float32, device="cpu"))
            x, y, w = tensors(training)
            vx, vy, vw = tensors(validation)
            def evaluate(tx, ty, tw):
                z = net(tx).squeeze(-1)
                return ((nn.functional.binary_cross_entropy_with_logits(z, ty, reduction="none") * tw).sum(),
                        ((torch.sigmoid(z) - ty) ** 2 * tw).sum())
            for epoch in range(1, epochs[-1] + 1):
                optimizer.zero_grad(set_to_none=True)
                loss, _ = evaluate(x, y, w)
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite training loss")
                loss.backward()
                optimizer.step()
                if epoch not in epochs:
                    continue
                with torch.no_grad():
                    train_loss, train_brier = evaluate(x, y, w)
                    val_loss, val_brier = evaluate(vx, vy, vw)
                values = [float(v) for v in (train_loss, train_brier, val_loss, val_brier)]
                if not all(map(math.isfinite, values)):
                    raise ValueError("Nonfinite validation metric")
                metric = dict(epoch=epoch, train_loss=values[0], train_brier=values[1],
                              loss=values[2], brier=values[3])
                history.append(metric)
                if best is None or metric["loss"] < best[0]:
                    layers = [dict(weight=l.weight.detach().tolist(), bias=l.bias.detach().tolist())
                              for l in net if isinstance(l, nn.Linear)]
                    best = (metric["loss"], dict(metadata, epoch=epoch, layers=layers))
    finally:
        torch.set_num_threads(threads)
    checkpoint = best[1]
    checkpoint["fingerprint"] = base._digest(checkpoint)
    _validate_checkpoint(checkpoint)
    return dict(checkpoint=checkpoint, validation=dict(
        selected_epoch=checkpoint["epoch"], selected=next(r for r in history if r["epoch"] == checkpoint["epoch"]),
        constant_training_mean_baseline=constant_baseline(training, validation), history=history))
