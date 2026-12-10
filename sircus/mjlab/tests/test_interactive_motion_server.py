"""The additive UI option preserves old defaults and refuses mismatched geometry."""
from types import SimpleNamespace
import importlib.util
import unittest

from sircus.mjlab.interactive_motion_server import MotionPhysicsState, parser


def fake(**provenance):
    return SimpleNamespace(planning_bucket_bounds=[[.1, -.6], [1.2, .6]],
        provenance=provenance, drop_driven=lambda *args: None, close=lambda: None)


class MotionServerTests(unittest.TestCase):
    def state(self, **kw):
        return MotionPhysicsState(fake(), revised_planner=fake(verified_revised_comparison=True),
                                  hybrid_planner=fake(verified_stalled_comparison=True), **kw)

    def test_additive_choice_keeps_revised_and_held_defaults(self):
        state = self.state(motion_planner=fake(added_motion_sources=3))
        caps = state.capabilities()
        self.assertEqual(caps['default_planner'], 'revised')
        self.assertEqual(caps['default_motion_mode'], 'held')
        self.assertEqual({p['id'] for p in caps['planners']}, {'motion', 'revised', 'hybrid', 'classic'})

    def test_motion_default_requires_explicit_choice(self):
        state = self.state(motion_planner=fake(added_motion_sources=3), default_planner='motion')
        self.assertEqual(state.capabilities()['default_planner'], 'motion')

    def test_geometry_or_unverified_sources_rejected(self):
        with self.assertRaises(ValueError):
            self.state(motion_planner=fake(added_motion_sources=0))
        changed = fake(added_motion_sources=3)
        changed.planning_bucket_bounds[0][0] = .2
        with self.assertRaises(ValueError):
            self.state(motion_planner=changed)

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'Historical parser imports require CPU Torch')
    def test_parser_defaults_unchanged_and_replay_option_exists(self):
        arguments = {action.dest: action for action in parser()._actions}
        self.assertEqual(arguments['default_planner'].default, 'revised')
        self.assertEqual(arguments['default_motion_mode'].default, 'held')
        self.assertIn('motion', arguments['default_planner'].choices)
        self.assertIn('fresh50_replays', arguments)


if __name__ == '__main__':
    unittest.main()
