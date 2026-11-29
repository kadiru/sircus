from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from sircus.mjlab import postik_ranker_data as data
from sircus.mjlab.expanded_shot_library import VERSION as LIBRARY_VERSION


def prediction(request):
    return dict(board_launch_m=[request["values"][0], request["values"][1], .35],
        board_velocity_m_s=[1., .1, .8], table_contact_m=None,
        direct=dict(rim_xy_m=[.7, -.3], rim_clearance_m=.02, arm_clearance_m=-.01),
        table=None, predicted_route="direct", score_m=-.01)


class DatasetFixture:
    def __init__(self, root, *, repeats=(True, False, None)):
        self.root = root
        self.library = root / "library"
        self.library.mkdir()
        self.raw = root / "shots.jsonl"
        self.rows = []
        raws = []
        for i, (split, xy) in enumerate((("train", [.7, -.3]), ("validation", [.8, -.2]))):
            request = dict(id=f"source-{i}", values=[.5, -.2, .3, 28., .35], bucket_xy_m=xy,
                board_heading_offset_deg=0., board_twist_deg=0., intended_route="direct")
            native = dict(id=f"native-{i}", bucket_xy_m=xy, values=request["values"], native_release=True,
                contact_protocol=data.PROTOCOL, q10=[.1, 1., 2., 3., 4., 5.], q14=[.2, 1., 2., 3., 4., 5.],
                release_ball_center_m=[.5, -.2, .6875], native_cache_sha256=f"trace-{i}", native_cache_row=i,
                # Deliberately conflicting measured/future values must never become inputs.
                native_initial_q10=[99.] * 6, native_initial_q14=[98.] * 6,
                trajectory_m=[[99., 99., 99.]], board_normal=[9., 9., 9.],
                contact_peaks_N={"robot":999.}, route_success=True)
            raws.append(native)
            key = data.command_key(request, native, dict(scene_sha256=data.NOMINAL_SCENE,
                                                        calibration_fingerprint=data.NOMINAL_CALIBRATION))
            evidence = [dict(id=f"native-{i}", native_sha256=f"trace-{i}", native_row=i,
                capture=outcome is True, invalid=outcome is None,
                route="robot_assisted" if outcome is True else "not_captured", historical_phase="test")
                for outcome in repeats]
            valid = [e for e in evidence if not e["invalid"]]
            self.rows.append(dict(split=split, request=request, dedup_key=key,
                feature_source=evidence[0], evidence=evidence, repeats_count=len(repeats),
                valid_native_count=len(valid), invalid_native_count=len(repeats)-len(valid),
                capture_count=sum(e["capture"] for e in valid),
                capture_probability=sum(e["capture"] for e in valid)/len(valid) if valid else None))
        self.raw.write_text("".join(json.dumps(row)+"\n" for row in raws))
        for i, row in enumerate(self.rows):
            for e in row["evidence"]:
                e["source"] = dict(file="shots.jsonl", line=i+1, metadata_sha256=data.file_sha(self.raw))
        self.summary = dict(version=LIBRARY_VERSION, scoring_version=data.board_first_score.VERSION)
        self.write()

    def write(self):
        for split, name in (("train", "train-dataset.jsonl"), ("validation", "validation-dataset.jsonl")):
            (self.library/name).write_text("".join(json.dumps(row)+"\n" for row in self.rows if row["split"]==split))
        (self.library/"all-positions.json").write_text(json.dumps([r["request"]["bucket_xy_m"] for r in self.rows]))
        (self.library/"library-summary.json").write_text(json.dumps(self.summary))
        (self.library/"library-manifest.json").write_text("{}")


class PostIkDataTests(unittest.TestCase):
    def build_fixture(self, fixture, output):
        with patch.object(data, "verify_library", return_value=fixture.summary):
            return data.build(fixture.library, output, root=fixture.root, predictor=prediction,
                prediction_identity=dict(version=data.FORECAST_VERSION))

    def verify_fixture(self, fixture, output):
        with patch.object(data, "verify_library", return_value=fixture.summary):
            return data.verify_dataset(output)

    def reseal_fixture(self, output):
        manifest = data.read(output / "manifest.json")
        manifest["artifacts"] = {name:data.file_sha(output / name) for name in data.ARTIFACTS}
        (output / "manifest.json").write_text(json.dumps(manifest))

    def test_setpoints_not_measured_joint_state_or_future_observations(self):
        with tempfile.TemporaryDirectory() as directory:
            f = DatasetFixture(Path(directory))
            reader = data.SourceReader(f.root)
            request = data.checked_request(f.rows[0], reader)
            self.assertEqual(request["selected_q10"], [.1, 1., 2., 3., 4., 5.])
            self.assertEqual(request["selected_q14"], [.2, 1., 2., 3., 4., 5.])
            self.assertNotIn("native_initial_q10", request)
            self.assertNotIn("trajectory_m", request)
            self.assertNotIn("route_success", request)
            self.assertNotIn("contact_peaks_N", request)
            self.assertNotIn("board_normal", request)

    def test_changed_joint_command_is_not_same_setting(self):
        with tempfile.TemporaryDirectory() as directory:
            f = DatasetFixture(Path(directory))
            rows = data.lines(f.raw)
            rows[0]["q14"][0] += .5
            f.raw.write_text("".join(json.dumps(row)+"\n" for row in rows))
            f.rows[0]["feature_source"]["source"]["metadata_sha256"] = data.file_sha(f.raw)
            with self.assertRaisesRegex(ValueError, "deduplicated setting"):
                data.checked_request(f.rows[0], data.SourceReader(f.root))

    def test_repeats_have_fractional_target_and_invalid_mask(self):
        with tempfile.TemporaryDirectory() as directory:
            f = DatasetFixture(Path(directory))
            output = f.root / "out"
            summary = self.build_fixture(f, output)
            row = data.lines(output / "train.jsonl")[0]
            self.assertEqual(row["capture_probability"], .5)
            self.assertEqual(row["valid_native_count"], 2)
            self.assertEqual(row["invalid_native_count"], 1)
            self.assertEqual(summary["invalid_repeats_masked"], 2)
            self.assertEqual(row["prediction"]["direct"]["arm_clearance_m"], -.01)
            self.assertEqual(self.verify_fixture(f, output), summary)

    def test_robot_assisted_capture_is_positive(self):
        with tempfile.TemporaryDirectory() as directory:
            f = DatasetFixture(Path(directory), repeats=(True,))
            self.build_fixture(f, f.root / "out")
            row = data.lines(f.root / "out/train.jsonl")[0]
            self.assertEqual(row["capture_probability"], 1.)
            self.assertEqual(row["request"]["intended_route"], "direct")
            self.assertEqual(row["evidence"][0]["route"], "robot_assisted")

    def test_invalid_only_setting_is_excluded_not_negative(self):
        with tempfile.TemporaryDirectory() as directory:
            f = DatasetFixture(Path(directory), repeats=(None,))
            with patch.object(data, "verify_library", return_value=f.summary):
                rows, summary, _ = data.prepare_rows(f.library, root=f.root)
            self.assertEqual(rows, [])
            self.assertEqual(summary["exclusions"]["invalid_only_setting"], 2)

    def test_inherited_bucket_splits_and_exclusions_are_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            f = DatasetFixture(Path(directory))
            extra = [.99, .99]
            inv = data.read(f.library / "all-positions.json") + [extra]
            (f.library / "all-positions.json").write_text(json.dumps(inv))
            self.build_fixture(f, f.root / "out")
            self.assertEqual(data.read(f.root / "out/all-positions.json"), inv)
            self.assertEqual(data.lines(f.root / "out/train.jsonl")[0]["split"], "train")
            self.assertEqual(data.lines(f.root / "out/val.jsonl")[0]["split"], "validation")

    def test_prediction_cardinality_and_nonfinite_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            f = DatasetFixture(Path(directory))
            with patch.object(data, "verify_library", return_value=f.summary):
                with self.assertRaises(ValueError):
                    data.build(f.library, f.root / "short", root=f.root, predict_many=lambda _:[],
                               prediction_identity=dict(version=data.FORECAST_VERSION))
                with self.assertRaises(ValueError):
                    data.build(f.library, f.root / "nan", root=f.root,
                        predictor=lambda r:dict(prediction(r), score_m=float("nan")),
                        prediction_identity=dict(version=data.FORECAST_VERSION))

    def test_forecast_uses_score_config_inside_archived_calibration(self):
        from sircus.mjlab.benchmark_verify import digest as contract_digest
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            calibration = dict(fingerprint="document-fingerprint", score_config={"version":"score-config"})
            (root / "calibration.json").write_text(json.dumps(calibration))
            contract = dict(flight_ranking={"rule":{"version":data.FORECAST_VERSION}},
                identity={"scene_sha256":data.NOMINAL_SCENE,"asset_sha256":{}},
                scene={"version":"scene"}, frozen_inputs={"calibration.json":data.file_sha(root / "calibration.json")})
            contract["fingerprint"] = contract_digest(contract)
            (root / "contract.json").write_text(json.dumps(contract))
            config, identity, bindings = data.forecast_config(root, root / "assets")
            self.assertEqual(config["calibration"], calibration["score_config"])
            self.assertEqual(identity["calibration_document_fingerprint"], "document-fingerprint")
            self.assertIn(str((root / "calibration.json").resolve()), bindings)

    def test_artifact_and_source_tampering_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            f = DatasetFixture(Path(directory))
            out=f.root / "out"
            self.build_fixture(f, out)
            f.raw.write_text("{}\n")
            with self.assertRaisesRegex(ValueError,"source changed"):
                data.verify_dataset(out)
            (out / "train.jsonl").write_text("{}\n")
            with self.assertRaisesRegex(ValueError,"artifact changed"):
                data.verify_dataset(out, verify_inputs=False)

    def test_rehashed_label_split_and_joint_changes_do_not_replace_source_truth(self):
        for alteration in ("label", "split", "joint"):
            with self.subTest(alteration=alteration), tempfile.TemporaryDirectory() as directory:
                f = DatasetFixture(Path(directory))
                out = f.root / "out"
                self.build_fixture(f, out)
                train, val = data.lines(out / "train.jsonl"), data.lines(out / "val.jsonl")
                row = train[0]
                if alteration == "label":
                    # Internally consistent new evidence must still be rejected
                    # when the immutable source evidence says something else.
                    for evidence in row["evidence"]:
                        if not evidence["invalid"]:
                            evidence["capture"] = True
                    row.update(capture_probability=1., capture_count=2)
                elif alteration == "split":
                    train, val = val, train
                    train[0]["split"], val[0]["split"] = "train", "validation"
                else:
                    row["request"]["selected_q10"][0] += .2
                    row["request_sha256"] = data.digest(row["request"])
                for rows, name in ((train, "train.jsonl"), (val, "val.jsonl")):
                    (out / name).write_text("".join(json.dumps(r)+"\n" for r in rows))
                self.reseal_fixture(out)
                with self.assertRaisesRegex(ValueError, "canonical source"):
                    self.verify_fixture(f, out)

    def test_rehashed_exclusions_cannot_omit_historical_nontraining_positions(self):
        with tempfile.TemporaryDirectory() as directory:
            f = DatasetFixture(Path(directory))
            original = data.read(f.library / "all-positions.json")
            (f.library / "all-positions.json").write_text(json.dumps(original + [[.99, .99]]))
            out = f.root / "out"
            self.build_fixture(f, out)
            (out / "all-positions.json").write_text(json.dumps(original))
            self.reseal_fixture(out)
            with self.assertRaisesRegex(ValueError, "exclusion inventory differs"):
                self.verify_fixture(f, out)


if __name__ == "__main__":
    unittest.main()
