"""Checked-pose information, outcome isolation, balanced targets and frozen fit."""
from copy import deepcopy
import importlib.util
import json
import math
import unittest

from sircus.mjlab import postik_ranker_model as model


def request(identity="shot", xy=(.65, -.4), angle=.1):
    return dict(id=identity, bucket_xy_m=list(xy), values=[.4, -.3, .38, 28., .4],
                intended_route="direct", board_heading_offset_deg=0., board_twist_deg=90.,
                selected_q10=[angle] * 6, selected_q14=[-.2] * 6)


def prediction():
    return dict(board_launch_m=[.4, -.3, .42], board_velocity_m_s=[1., -.3, .5],
                table_contact_m=[.6, -.35, .05], predicted_route="direct", score_m=.02,
                table_edge_margin_m=.2,
                direct=dict(rim_xy_m=[.65, -.39], rim_clearance_m=.03, arm_clearance_m=-.01),
                table=dict(rim_xy_m=[.7, -.4], rim_clearance_m=-.03, arm_clearance_m=.02))


def record(identity, xy=(.65, -.4), *, split="train", target=.5, angle=.1):
    return dict(dedup_key=identity, split=split, request=request(identity, xy, angle),
                prediction=prediction(), capture_probability=target, valid_native_count=2)


def checkpoint():
    layers, width = [], len(model.FEATURE_NAMES)
    for size in model.ARCHITECTURE:
        layers.append(dict(weight=[[0.] * width for _ in range(size)], bias=[0.] * size))
        width = size
    return dict(version=model.VERSION, feature_version=model.FEATURE_VERSION,
                label_version=model.LABEL_VERSION, feature_names=list(model.FEATURE_NAMES),
                architecture=[len(model.FEATURE_NAMES), *model.ARCHITECTURE],
                heads=list(model.HEADS), activation="relu", layers=layers)


class PostIKRankerModelTests(unittest.TestCase):
    def test_checked_joints_change_features_but_source_hints_and_outcomes_do_not(self):
        clean, forecast = request(), prediction()
        before = model.feature(clean, forecast)
        changed = deepcopy(clean)
        changed["selected_q14"][2] += .7
        self.assertNotEqual(before, model.feature(changed, forecast))
        dirty = dict(clean, seed_q10=[999.] * 6, seed_q14=[999.] * 6,
                     route_success=True, id="test-position-secret", native_initial_q10=[999.] * 6,
                     observations=[{"capture": True}], contact_history=["robot", "bucket"],
                     native_initial_ball_center_m=[8., 8., 8.])
        dirty_prediction = dict(forecast, route_success=True, recorded_flight=[123.],
                                observation={"retained_s": 1.5})
        dirty_prediction["direct"] = dict(forecast["direct"], measured_contacts=["bucket"], actual_capture=True)
        self.assertEqual(before, model.feature(dirty, dirty_prediction))
        self.assertEqual(len(before), len(model.FEATURE_NAMES))
        self.assertTrue(all(map(math.isfinite, before)))

    def test_periodic_joint_encoding_and_forecast_missing_masks(self):
        original = request()
        wrapped = deepcopy(original)
        wrapped["selected_q10"] = [angle + 2 * math.pi for angle in original["selected_q10"]]
        for a, b in zip(model.feature(original, prediction()), model.feature(wrapped, prediction()), strict=True):
            self.assertAlmostEqual(a, b)
        missing = model.feature(original, {})
        zero = model.feature(original, dict(board_launch_m=[0., 0., 0.]))
        self.assertNotEqual(missing, zero)
        self.assertEqual(missing[model.FEATURE_NAMES.index("direct_missing")], 1.)
        self.assertEqual(missing[model.FEATURE_NAMES.index("predicted_route_unknown")], 1.)

    def test_negative_robot_clearance_is_information_not_a_rejection(self):
        values = model.feature(request(), prediction())
        self.assertLess(values[model.FEATURE_NAMES.index("direct_arm_clearance")], 0.)
        self.assertEqual(model.predict(checkpoint(), request(), prediction()), {"capture_probability": .5})

    def test_missing_or_invalid_checked_joints_and_forecasts_fail_closed(self):
        for changes in (dict(selected_q10=None), dict(selected_q14=[0.] * 5),
                        dict(selected_q10=[True] * 6), dict(values=[0., 0., .3, float("nan"), .3])):
            with self.assertRaises(ValueError):
                model.feature(dict(request(), **changes), prediction())
        absent = request()
        del absent["selected_q10"]
        absent["seed_q10"] = [0.] * 6
        with self.assertRaisesRegex(ValueError, "actual selected"):
            model.feature(absent, prediction())
        for changes in (dict(board_velocity_m_s=[0., 0., float("inf")]), dict(direct=[]),
                        dict(predicted_route="observed_robot_capture"), dict(score_m=True),
                        dict(table={"rim_xy_m": [0.]})):
            with self.assertRaises(ValueError):
                model.feature(request(), dict(prediction(), **changes))

    def test_repeats_only_affect_target_not_positional_weight(self):
        rows = [record("a", target=.75), record("b", target=0.), record("c", xy=(.7, -.5), target=1.)]
        encoded = model.encoded(rows, "train")
        self.assertEqual(model.weights(encoded), [.25, .25, .5])
        self.assertEqual(encoded[0]["target"], .75)
        changed = deepcopy(rows)
        changed[0]["valid_native_count"] = 200
        self.assertEqual(encoded, model.encoded(changed, "train"))

    def test_unknown_or_invalid_targets_and_duplicate_settings_rejected(self):
        base = record("a")
        for changes in (dict(valid_native_count=0), dict(valid_native_count=True),
                        dict(capture_probability=None), dict(capture_probability=1.1),
                        dict(capture_probability=True), dict(setup_ok=False),
                        dict(setup_probability=0.), dict(split="test")):
            with self.assertRaises(ValueError):
                model.encoded([dict(base, **changes)], "train")
        with self.assertRaisesRegex(ValueError, "deduplicated"):
            model.encoded([base, deepcopy(base)], "train")

    def test_portable_json_inference_stable_ties_and_weight_integrity(self):
        frozen = json.loads(json.dumps(checkpoint(), allow_nan=False))
        first, second = (request("first"), prediction()), (request("second", (.8, -.5)), prediction())
        self.assertEqual(model.order(frozen, [first, second]), [first, second])
        with self.assertRaises(ValueError):
            model.order(frozen, [first, first])
        frozen["fingerprint"] = model.base._digest(frozen)
        model.predict(frozen, *first)
        frozen["layers"][-1]["bias"][0] = 1.
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            model.predict(frozen, *first)

    def test_split_and_epoch_validation_before_torch_import(self):
        train = [record("train")]
        val = [record("val", split="validation")]
        with self.assertRaisesRegex(ValueError, "disjoint"):
            model.fit(train, val)
        val[0]["request"]["bucket_xy_m"] = [.9, -.5]
        for epochs in ((), (0,), (100, 20), (10, 10), (True,)):
            with self.assertRaises(ValueError):
                model.fit(train, val, epochs=epochs)
        val[0]["dedup_key"] = "train"
        with self.assertRaisesRegex(ValueError, "cannot cross"):
            model.fit(train, val)

    def test_offline_metrics_are_position_balanced(self):
        rows = [record("a", target=1.), record("b", target=0.), record("c", (.9, -.5), target=1.)]
        metrics = model.metrics(checkpoint(), model.encoded(rows, "train"))
        self.assertAlmostEqual(metrics["loss"], math.log(2))
        self.assertEqual(metrics["mean_observed_capture"], .75)
        self.assertEqual(metrics["mean_top_recorded_capture_fraction"], 1.)
        self.assertEqual(metrics["positions"], 2)

    def test_constant_baseline_uses_only_training_mean(self):
        train = model.encoded([record("a", target=1.), record("b", target=0.),
                               record("c", (.9, -.5), target=1.)], "train")
        val = model.encoded([record("v", (1., -.5), split="validation", target=0.)], "validation")
        baseline = model.constant_baseline(train, val)
        self.assertEqual(baseline["predicted_capture_probability"], .75)
        self.assertAlmostEqual(baseline["loss"], -math.log(.25))
        val[0]["target"] = 1.
        self.assertEqual(model.constant_baseline(train, val)["predicted_capture_probability"], .75)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "CPU fit requires pinned Ubuntu torch")
    def test_training_uses_checked_joints_and_roundtrips_deterministically(self):
        training, validation = [], []
        for split, data, start in (("train", training, .55), ("validation", validation, .75)):
            for site in range(5):
                for index, angle in enumerate((-.9, -.6, .6, .9)):
                    data.append(record(f"{split}-{site}-{index}", (start + site * .01, -.4),
                                       split=split, target=float(angle > 0), angle=angle))
        fitted = model.fit(training, validation, seed=17, epochs=(50, 100))
        second = model.fit(training, validation, seed=17, epochs=(50, 100))
        frozen = json.loads(json.dumps(fitted["checkpoint"], allow_nan=False))
        self.assertEqual(frozen, second["checkpoint"])
        positive = model.predict(frozen, request(angle=.8), prediction())["capture_probability"]
        negative = model.predict(frozen, request(angle=-.8), prediction())["capture_probability"]
        self.assertGreater(positive, negative + .5)
        self.assertEqual(frozen["training_positions"], 5)
        self.assertEqual(frozen["device"], "cpu")
        before = deepcopy(frozen)
        model.predict(frozen, request(), prediction())
        self.assertEqual(before, frozen)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "CPU fit requires pinned Ubuntu torch")
    def test_validation_labels_never_change_gradients_at_a_fixed_epoch(self):
        train = [record("train-good", target=1., angle=.8), record("train-bad", target=0., angle=-.8)]
        val = [record("val-good", (.8, -.5), split="validation", target=1., angle=.8),
               record("val-bad", (.8, -.5), split="validation", target=0., angle=-.8)]
        changed = deepcopy(val)
        for row in changed:
            row["capture_probability"] = 1 - row["capture_probability"]
        first = model.fit(train, val, seed=4, epochs=(10,))
        second = model.fit(train, changed, seed=4, epochs=(10,))
        self.assertEqual(first["checkpoint"]["layers"], second["checkpoint"]["layers"])
        self.assertNotEqual(first["checkpoint"]["validation_sha256"], second["checkpoint"]["validation_sha256"])


if __name__ == "__main__":
    unittest.main()
