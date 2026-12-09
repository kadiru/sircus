"""CPU tests for motion timing and release gates; no simulator allocation."""
import copy
import unittest

import numpy as np

from sircus.mjlab.driven_environment import PROTOCOL, checked_schedule, command_at, settle_passes
from sircus.mjlab.driven_actual_path import sample_indices


def manifest():
    home=np.zeros(12)
    middle=home.copy();middle[6]=1.
    end=middle.copy();end[0]=-.5
    return dict(version="sircus-driven-checked-path-v1",waypoints_rad=[home.tolist(),middle.tolist(),end.tolist()],
                home_q_rad=home.tolist(),endpoint_q_rad=end.tolist(),moving_arm_by_edge=[14,10])


class DrivenContractTests(unittest.TestCase):
    def test_exact_home_endpoint_and_serial_order(self):
        schedule=checked_schedule(manifest())
        np.testing.assert_array_equal(command_at(schedule,0),schedule["path"][0])
        np.testing.assert_array_equal(command_at(schedule,1e6),schedule["path"][-1])
        midpoint=command_at(schedule,schedule["edge_end_s"][0]/2)
        np.testing.assert_array_equal(midpoint[:6],np.zeros(6))
        self.assertAlmostEqual(midpoint[6],.5)
        np.testing.assert_array_equal(command_at(schedule,schedule["edge_end_s"][0]),schedule["path"][1])

    def test_interpolation_stays_on_checked_edge_and_speed_bounded(self):
        schedule=checked_schedule(manifest())
        t=np.arange(0,schedule["duration_s"],1/240)
        q=np.array([command_at(schedule,v) for v in t])
        self.assertLessEqual(np.max(abs(np.diff(q,axis=0)))*240,PROTOCOL["maximum_joint_speed_rad_s"]+1e-6)
        self.assertTrue(np.all(q[:,6]>=0) and np.all(q[:,6]<=1))
        self.assertTrue(np.all(q[:,0]>=-.5) and np.all(q[:,0]<=0))

    def test_no_modulo_joint_shortcut(self):
        m=manifest();m["waypoints_rad"][-1][0]=2*np.pi+.1;m["endpoint_q_rad"][0]=2*np.pi+.1
        schedule=checked_schedule(m)
        self.assertGreater(schedule["duration_s"],30)
        self.assertEqual(command_at(schedule,1e6)[0],2*np.pi+.1)

    def test_mutated_end_or_simultaneous_edge_rejected(self):
        m=manifest();m["endpoint_q_rad"][0]=3
        with self.assertRaises(ValueError):checked_schedule(m)
        m=manifest();m["waypoints_rad"][1][0]=.1
        with self.assertRaises(ValueError):checked_schedule(m)

    def test_settle_needs_every_measured_gate(self):
        good=dict(joint_error_rad=.001,joint_velocity_rad_s=.001,board_position_error_m=.0001,
                  dropper_position_error_m=.0001,board_rotation_error_rad=.001,dropper_rotation_error_rad=.001)
        self.assertTrue(settle_passes(good))
        for key in good:
            bad=copy.deepcopy(good);bad[key]=float("nan")
            self.assertFalse(settle_passes(bad))
            bad[key]=1.
            self.assertFalse(settle_passes(bad))

    def test_measured_path_sampling_covers_motion_and_phase_boundaries(self):
        q=np.zeros((120,12));q[:,0]=np.arange(120)*.001
        phases=np.r_[np.ones(75),np.full(45,2)]
        indices=sample_indices(q,phases)
        self.assertEqual(indices[0],0);self.assertEqual(indices[-1],119)
        self.assertIn(74,indices);self.assertIn(75,indices)
        for a,b in zip(indices[:-1],indices[1:]):
            variation=np.max(abs(np.diff(q[a:b+1],axis=0)),axis=1).sum()
            self.assertLessEqual(variation,np.deg2rad(.5)+1e-12)

    def test_measured_sampling_rejects_an_unobserved_jump(self):
        q=np.zeros((2,12));q[1,0]=.1
        with self.assertRaises(ValueError):sample_indices(q,[1,1])


if __name__ == "__main__":unittest.main()
