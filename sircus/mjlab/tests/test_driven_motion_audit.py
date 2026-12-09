"""Synthetic trajectory controls for the independent motion auditor."""
import copy
import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from sircus.mjlab.benchmark_verify import digest
from sircus.mjlab import driven_motion_audit as audit
from sircus.mjlab.driven_path_protocol import VERSION


def movie(row, arrays):
    phase_names = ('home', 'approach', 'settle', 'release_blocked', 'flight')
    decision = row['actual_path_gate']['pre_release_frame']
    frames = []
    for step in sorted({*range(0, len(arrays['time_s']), 4), decision, len(arrays['time_s'])-1}):
        pos = arrays['body_position_m'][step, 0]
        quat = arrays['body_quaternion_wxyz'][step, 0]
        q = arrays['actual_q_rad'][step, 0]
        frames.append(dict(time=step/240, phase=phase_names[arrays['phase'][step, 0]],
            q10=q[:6].tolist(), q14=q[6:].tolist(), board_center_m=pos[1].tolist(),
            board_quaternion_wxyz=quat[1].tolist(), ball=arrays['ball_position_m'][step, 0].tolist(),
            link_positions10=[[0., 0., 0.], *pos[2:8].tolist()],
            link_positions14=[[0., 0., 0.], *pos[8:14].tolist()]))
    row['motion_trace'] = dict(version='sircus-driven-motion-trace-v1', measured=True,
        released=row['native_release'], release_block_reason=row.get('release_block_reason'),
        release_time=decision/240 if row['native_release'] else None, frames=frames)


def fixture():
    points = np.zeros((3, 12))
    points[1:, 6:] = .02
    points[2, :6] = .02
    target = np.eye(4)
    request = dict(bucket_xy_m=[.8, -.4], values=[.5, -.2, .3, 28., .25],
        board_heading_offset_deg=0., board_twist_deg=0., selected_q10=points[-1, :6].tolist(),
        selected_q14=points[-1, 6:].tolist())
    manifest = dict(version=VERSION, request=request, waypoints_rad=points.tolist(),
        home_q_rad=points[0].tolist(), endpoint_q_rad=points[-1].tolist(), proof_closure={},
        proof_closure_sha256=digest({}), targets=dict(board_world=target.tolist(),
            dropper_flange_world=target.tolist(), release_center_m=[0., 0., 0.]))
    manifest["fingerprint"] = digest(manifest)
    times = np.arange(200)/240
    commands, _ = audit._expected_commands(points, times)
    phases = np.ones(200, dtype=np.int8)
    phases[0] = 0
    phases[120:180] = 2
    phases[180:] = 4
    quaternion = np.zeros((200, 1, 14, 4))
    quaternion[:, :, :, 0] = 1.
    arrays = dict(time_s=times, command_q_rad=commands[:, None], actual_q_rad=commands[:, None].copy(),
        actual_qvel_rad_s=np.zeros((200, 1, 12)), body_position_m=np.zeros((200, 1, 14, 3)),
        body_quaternion_wxyz=quaternion, ball_position_m=np.zeros((200, 1, 3)), phase=phases[:, None],
        minimum_approach_contact_distance_m=np.full((200, 1), np.inf), released=np.asarray([True]),
        release_frame=np.asarray([179]))
    row = dict(request, motion_protocol=copy.deepcopy(audit.EXPECTED_PROTOCOL),
        motion_proof_closure_sha256=digest({}), action_substituted=False, native_release=True,
        idealized_grasp=True, settle_consecutive_frames=60,
        settle_gate=dict(joint_error_rad=0., joint_velocity_rad_s=0., board_position_error_m=0.,
                         dropper_position_error_m=0., board_rotation_error_rad=0., dropper_rotation_error_rad=0.),
        native_initial_q10=points[-1, :6].tolist(), native_initial_q14=points[-1, 6:].tolist(),
        board_center_m=[0., 0., 0.], board_normal=[0., 0., 1.], board_quaternion_wxyz=[1., 0., 0., 0.])
    samples = audit._actual_samples(commands[:180], phases[:180])
    row['actual_path_gate'] = dict(version='sircus-driven-measured-path-nonpenetration-v1',
        protocol=dict(recorded_hz=240, maximum_joint_variation_between_checks_rad=math.pi/360,
                      required_measured_clearance_m=0., witness_consistency_tolerance_m=1e-5),
        passed=True, reason=None, pre_release_frame=179, recorded_frames=180,
        samples_checked=len(samples), total_samples=len(samples), selected_frame_indices=samples,
        selected_frames_sha256=digest(samples), validation_model_sha256='a'*64,
        joint_trace_sha256=digest(commands[:180].tolist()),
        ball_trace_sha256=digest(arrays['ball_position_m'][:180, 0].tolist()),
        phase_trace_sha256=digest(phases[:180].tolist()))
    movie(row, arrays)
    return manifest, row, arrays


class MotionEvidenceTests(unittest.TestCase):
    def test_valid_synthetic_trace(self):
        manifest, row, arrays = fixture()
        result = audit.audit_motion(manifest, row, arrays, 0)
        self.assertTrue(result["passed"])
        self.assertTrue(result["released"])
        self.assertGreater(result["checks_count"], 60)
        self.assertIn("nonadjacent same-arm", result["collision_scope"])
        self.assertTrue(result['displayed_motion']['verified'])
        self.assertFalse(result['actual_path_gate']['geometry_rechecked'])

    def test_wrong_command_home_settle_and_carry_are_rejected(self):
        for mutation in ("shortcut", "home", "velocity", "tool", "carry", "penetration", "early_release", "protocol"):
            manifest, row, arrays = fixture()
            if mutation == "shortcut": arrays["command_q_rad"][30, 0, 0] += .01
            elif mutation == "home": arrays["actual_q_rad"][0, 0, 0] += .01
            elif mutation == "velocity": arrays["actual_qvel_rad_s"][150, 0, 0] = .02
            elif mutation == "tool": arrays["body_position_m"][160, 0, 1, 0] += .003
            elif mutation == "carry": arrays["ball_position_m"][40, 0, 0] = .002
            elif mutation == "penetration": arrays["minimum_approach_contact_distance_m"][40, 0] = -.001
            elif mutation == "early_release": arrays["release_frame"][0] = 150
            else: row["motion_protocol"]["maximum_tool_position_error_m"] = .01
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                audit.audit_motion(manifest, row, arrays, 0)

    def test_wrong_quaternion_orientation_rejected(self):
        manifest, row, arrays = fixture()
        arrays["body_quaternion_wxyz"][170, 0, 1] = [np.cos(.05), np.sin(.05), 0., 0.]
        with self.assertRaisesRegex(ValueError, "board rotation"):
            audit.audit_motion(manifest, row, arrays, 0)

    def test_wrong_actual_path_boundaries_and_sample_indices_rejected(self):
        for key in ('pre_release_frame', 'selected_frame_indices', 'joint_trace_sha256'):
            manifest, row, arrays = fixture()
            if key == 'pre_release_frame': row['actual_path_gate'][key] -= 1
            elif key == 'selected_frame_indices': row['actual_path_gate'][key] = [0, 179]
            else: row['actual_path_gate'][key] = 'b'*64
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.audit_motion(manifest, row, arrays, 0)

    def test_cpu_geometry_rejection_prevents_release_but_preserves_motion(self):
        manifest, row, arrays = fixture()
        arrays['released'][0] = False
        arrays['release_frame'][0] = -1
        arrays['phase'][180:, 0] = 3
        row.update(native_release=False, release_block_reason='actual_path_collision', complete_success=False)
        gate = row['actual_path_gate']
        gate.update(passed=False, reason='actual_path_collision', samples_checked=1,
                    failed_frame=0, failed_time_s=0., distance_m=-.001)
        movie(row, arrays)
        result = audit.audit_motion(manifest, row, arrays, 0)
        self.assertTrue(result['passed'])
        self.assertFalse(result['released'])

    def test_displayed_frames_and_scoring_normal_must_match_recorded_motion(self):
        for change in ('normal', 'frame_ball', 'frame_joints', 'frame_count', 'frame_time'):
            manifest, row, arrays = fixture()
            if change == 'normal': row['board_normal'] = [1., 0., 0.]
            elif change == 'frame_ball': row['motion_trace']['frames'][3]['ball'][0] = .01
            elif change == 'frame_joints': row['motion_trace']['frames'][3]['q10'][0] = .01
            elif change == 'frame_count': row['motion_trace']['frames'].pop()
            else: row['motion_trace']['frames'][3]['time'] += .01
            with self.subTest(change=change), self.assertRaises(ValueError):
                audit.audit_motion(manifest, row, arrays, 0)

    def test_optional_cpu_geometry_rerun_rebuilds_matching_model_and_checks_samples(self):
        manifest, row, arrays = fixture()
        calls = []
        def check(q, ball):
            calls.append((q.copy(), ball.copy()))
            return dict(passed=True)
        rebuilt = SimpleNamespace(gate=SimpleNamespace(validation_model_sha256='a'*64), check=check)
        with patch('sircus.mjlab.driven_actual_path.ActualPathGate', return_value=rebuilt):
            result = audit.audit_motion(manifest, row, arrays, 0,
                scene={'arms': {'base_spacing_m': 0.}}, assets='/synthetic/unused')
        self.assertTrue(result['actual_path_gate']['geometry_rechecked'])
        self.assertEqual(len(calls), row['actual_path_gate']['samples_checked'])
        rebuilt.gate.validation_model_sha256 = 'b'*64
        with patch('sircus.mjlab.driven_actual_path.ActualPathGate', return_value=rebuilt), self.assertRaisesRegex(ValueError, 'model matches'):
            audit.audit_motion(manifest, row, arrays, 0,
                scene={'arms': {'base_spacing_m': 0.}}, assets='/synthetic/unused')

    def test_blocked_world_cannot_claim_release(self):
        manifest, row, arrays = fixture()
        arrays["released"][0] = False
        arrays["release_frame"][0] = -1
        with self.assertRaisesRegex(ValueError, "release outcome"):
            audit.audit_motion(manifest, row, arrays, 0)


class MatchedSummaryTests(unittest.TestCase):
    def records(self):
        contract = dict(shots=[dict(case=str(i)) for i in range(10)], historical_capture_count=9)
        records = [dict(case=str(i), method=method,
            audit=dict(passed=True, released=i < 9 or method == "held", capture=i < 8,
                       invalid_physics=False)) for i in range(10) for method in ("held", "driven")]
        return contract, records

    def test_blocked_world_stays_in_denominator_and_history_stays_separate(self):
        contract, records = self.records()
        result = audit.summarize_pairs(contract, records)
        self.assertEqual(result["driven"], dict(attempts=10, captures=8, released=9, blocked=1, invalid_physics=0))
        self.assertEqual(result["held"]["captures"], 8)
        self.assertEqual(result["historical"]["captures"], 9)

    def test_incomplete_or_duplicate_comparison_rejected(self):
        contract, records = self.records()
        for rows in (records[:-1], records + records[:1]):
            with self.assertRaises(ValueError):
                audit.summarize_pairs(contract, rows)


if __name__ == "__main__":
    unittest.main()
