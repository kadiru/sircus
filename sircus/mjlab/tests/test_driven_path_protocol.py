"""CPU-only identities and path controls for the driven-motion comparison."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from sircus.mjlab import driven_path_protocol as protocol
from sircus.mjlab.benchmark_verify import digest, sha


def save(root, name, value):
    path = Path(root) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")
    return sha(path)


def simple_manifest():
    points = [[0.] * 12, [0.] * 6 + [1.] * 6, [2.] * 6 + [1.] * 6]
    row = dict(version=protocol.VERSION, waypoints_rad=points,
        home_q_rad=points[0], endpoint_q_rad=points[-1], proof_closure={},
        proof_closure_sha256=digest({}), request=dict(selected_q10=points[-1][:6],
                                                     selected_q14=points[-1][6:]))
    row["fingerprint"] = digest(row)
    return row


class ProofClosureTests(unittest.TestCase):
    def test_nested_reference_is_authenticated_and_deduplicated(self):
        with tempfile.TemporaryDirectory() as directory:
            nested = save(directory, "refs/old.json", {"sampled_path": "saved"})
            context = save(directory, "context.json", {"file": "refs/old.json", "sha256": nested})
            connection = save(directory, "connection.json", {
                "fallback": {"resolution_file": "refs/old.json", "resolution_sha256": nested},
                "context_file": "context.json", "context_sha256": context})
            request = dict(context_resolution_file="context.json", context_resolution_sha256=context,
                           prepared_connection_file="connection.json", prepared_connection_sha256=connection)
            records, hashes = protocol.authenticated_closure(directory, request)
            self.assertEqual(set(records), {"refs/old.json", "context.json", "connection.json"})
            self.assertEqual(hashes["refs/old.json"], nested)
            save(directory, "refs/old.json", {"sampled_path": "changed"})
            with self.assertRaisesRegex(ValueError, "bytes changed"):
                protocol.authenticated_closure(directory, request)

    def test_conflicting_nested_digest_cannot_hide_behind_deduplication(self):
        with tempfile.TemporaryDirectory() as directory:
            context = save(directory, "context.json", {})
            connection = save(directory, "connection.json", {
                "context_file": "context.json", "context_sha256": "f" * 64})
            request = dict(context_resolution_file="context.json", context_resolution_sha256=context,
                           prepared_connection_file="connection.json", prepared_connection_sha256=connection)
            with self.assertRaises(ValueError):
                protocol.authenticated_closure(directory, request)

    def test_absolute_parent_and_missing_digest_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            for name, checksum in (("../proof.json", "a" * 64), ("/tmp/proof.json", "a" * 64),
                                   ("proof.json", "bad")):
                request = dict(context_resolution_file=name, context_resolution_sha256=checksum,
                               prepared_connection_file=name, prepared_connection_sha256=checksum)
                with self.subTest(name=name, checksum=checksum), self.assertRaises(ValueError):
                    protocol.authenticated_closure(directory, request)

    def test_symlink_escape_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryDirectory() as outside:
            checksum = save(outside, "proof.json", {})
            (Path(directory) / "proof.json").symlink_to(Path(outside) / "proof.json")
            request = dict(context_resolution_file="proof.json", context_resolution_sha256=checksum,
                           prepared_connection_file="proof.json", prepared_connection_sha256=checksum)
            with self.assertRaises(ValueError):
                protocol.authenticated_closure(directory, request)


class ExecutionManifestTests(unittest.TestCase):
    def test_identity_and_exact_joint_endpoints(self):
        row = simple_manifest()
        self.assertTrue(protocol.validate_manifest(row))
        for key in ("waypoints_rad", "endpoint_q_rad", "proof_closure_sha256"):
            altered = copy.deepcopy(row)
            if key == "waypoints_rad": altered[key][1][0] = .01
            elif key == "endpoint_q_rad": altered[key][0] = .01
            else: altered[key] = "0" * 64
            with self.subTest(key=key), self.assertRaises(ValueError):
                protocol.validate_manifest(altered)

    def test_resigned_mismatch_still_cannot_change_selected_branch(self):
        row = simple_manifest()
        row["request"]["selected_q14"][0] = 3.
        row["fingerprint"] = digest({k: v for k, v in row.items() if k != "fingerprint"})
        with self.assertRaisesRegex(ValueError, "selected shot"):
            protocol.validate_manifest(row)

    def test_joint_values_are_not_wrapped(self):
        row = simple_manifest()
        row["waypoints_rad"][-1][-1] = 7.
        row["endpoint_q_rad"][-1] = 7.
        row["request"]["selected_q14"][-1] = 7.
        row["fingerprint"] = digest({k: v for k, v in row.items() if k != "fingerprint"})
        self.assertTrue(protocol.validate_manifest(row))
        self.assertEqual(row["endpoint_q_rad"][-1], 7.)


try:
    from sircus.mjlab import direct_path_first as direct
    from sircus.mjlab import calibrated_admission as legacy
    from sircus.mjlab.tests.test_direct_path_first import fixture, save_candidate
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    direct = None


@unittest.skipIf(direct is None, "Full proof semantic control uses pinned Torch CPU environment")
class ExtractionTests(unittest.TestCase):
    def test_extracts_exact_serialized_path_and_rejects_changed_request(self):
        with tempfile.TemporaryDirectory() as directory:
            resolver = fixture(directory)
            resolver.base.home = legacy._signed(dict(version=legacy.HOME_VERSION, passed=True,
                scene_sha256=digest({}), q10=[0.] * 6, q14=[0.] * 6))
            anchor = resolver.resolve([.8, -.4])
            target = np.r_[np.full(6, .1), np.full(6, .2)]
            connection = save_candidate(resolver, anchor, target)
            request = dict(native_prepared=True, bucket_xy_m=anchor["bucket_xy_m"],
                context_home_sha256=resolver.home["sha256"], values=connection["values"],
                context_resolution_file=anchor["file"], context_resolution_sha256=anchor["sha256"],
                prepared_connection_file=connection["file"], prepared_connection_sha256=connection["sha256"],
                **{key: connection[key] for key in ("heading_key", "board_heading_offset_deg", "board_twist_deg")},
                selected_q10=connection["q10"], selected_q14=connection["q14"])
            save(directory, "request.json", request)
            with patch("sircus.mjlab.cell1050_heading_native.heading_targets", return_value={"board_world": np.eye(4)}):
                manifest = protocol.extract_checked_path(Path(directory) / "request.json", directory,
                    home=resolver.home, scene={}, sources=resolver.sources, bounds=resolver.bounds)
                self.assertEqual(manifest["waypoints_rad"], connection["proof"]["waypoints"])
                self.assertEqual(manifest["moving_arm_by_edge"], [14, 10])
                self.assertTrue(protocol.validate_manifest(manifest))
                request["selected_q10"][0] += .01
                save(directory, "request.json", request)
                with self.assertRaisesRegex(ValueError, "joint branch"):
                    protocol.extract_checked_path(Path(directory) / "request.json", directory,
                        home=resolver.home, scene={}, sources=resolver.sources, bounds=resolver.bounds)


if __name__ == "__main__":
    unittest.main()
