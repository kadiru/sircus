"""Protocol tests for real-motion execution selection, without CUDA."""
import threading
import time
import unittest
import hashlib
import json
from pathlib import Path
import tempfile

from sircus.mjlab.interface import RequestError
from sircus.mjlab.interactive_driven_server import DrivenPhysicsState, recorded_replay, recovery_recorded_replay


class FakePlanner:
    planning_bucket_bounds = [[.1, -.65], [1.24, .25]]
    provenance = {'verified_revised_comparison': True}

    def __init__(self):
        self.calls = []
        self.released = True
        self.wait = None

    def plan(self, xy, progress):
        preview = dict(bucket_xy_m=xy, status='feasible', configuration={'test': xy}, timing={})
        return preview, preview

    def result(self, preview, mode):
        self.calls.append(mode)
        if self.wait:
            self.wait.wait(2)
        return dict(preview, capture=self.released, released=self.released, provenance={'substeps': 64},
                    reason=None if self.released else 'settle_timeout',
                    motion_trace=dict(released=self.released, frames=[{'time': 0}]))

    def drop(self, preview, progress):
        return self.result(preview, 'held')

    def drop_driven(self, preview, progress):
        return self.result(preview, 'driven')

    def close(self):
        pass


class DrivenStateTests(unittest.TestCase):
    def setup(self, default='held'):
        planner = FakePlanner()
        state = DrivenPhysicsState(planner, hybrid_planner=planner, revised_planner=planner,
                                   default_motion_mode=default)
        self.addCleanup(state.close)
        return state, planner

    def ready(self, state):
        job = state.submit_plan(dict(bucket_xy_m=[.6, -.4]))['id']
        self.wait(state, job, 'ready')
        return job

    def wait(self, state, job, wanted):
        end = time.monotonic() + 2
        while time.monotonic() < end:
            snapshot = state.snapshot(job)
            if snapshot['state'] == wanted:
                return snapshot
            time.sleep(.005)
        self.fail(str(state.snapshot(job)))

    def test_default_and_explicit_mode_are_single_use_across_both_modes(self):
        state, planner = self.setup()
        self.assertEqual(state.capabilities()['motion_modes'], ['held', 'driven'])
        for payload, expected in (({}, 'held'), ({'motion_mode': 'driven'}, 'driven')):
            job = self.ready(state)
            state.submit_drop(job, payload)
            self.assertEqual(self.wait(state, job, 'completed')['result']['motion_mode'], expected)
            with self.assertRaises(RequestError):
                state.submit_drop(job, {'motion_mode': 'held' if expected == 'driven' else 'driven'})
        self.assertEqual(planner.calls, ['held', 'driven'])

    def test_unsettled_attempt_returns_measured_motion_without_claiming_drop_or_capture(self):
        state, planner = self.setup('driven')
        planner.released = False
        job = self.ready(state)
        state.submit_drop(job, {})
        completed = self.wait(state, job, 'completed')
        self.assertFalse(completed['result']['capture'])
        self.assertFalse(completed['result']['released'])
        self.assertIn('Release withheld', completed['message'])

    def test_mode_validation_and_stale_plan_never_consume_current_shot(self):
        state, planner = self.setup()
        old = self.ready(state)
        job = self.ready(state)
        for payload in ({'motion_mode': 'teleport'}, {'motion_mode': []}, {'anything': True}, []):
            with self.assertRaises(RequestError):
                state.submit_drop(job, payload)
        with self.assertRaises(RequestError):
            state.submit_drop(old, {'motion_mode': 'driven'})
        self.assertEqual(state.snapshot(job)['state'], 'ready')
        self.assertEqual(planner.calls, [])

    def test_cannot_replan_during_motion(self):
        state, planner = self.setup()
        planner.wait = threading.Event()
        self.addCleanup(planner.wait.set)
        job = self.ready(state)
        state.submit_drop(job, {'motion_mode': 'driven'})
        with self.assertRaises(RequestError):
            self.ready(state)
        with self.assertRaises(RequestError):
            state.submit_drop(job, {'motion_mode': 'held'})
        planner.wait.set()
        self.wait(state, job, 'completed')

    def test_saved_replay_is_exact_bound_bytes_and_never_an_arbitrary_path(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            raw = b'{"test":true}\n'
            (root / '01-driven.json').write_bytes(raw)
            manifest = dict(version='sircus-driven-replay-manifest-v1', replays={
                '01-driven': dict(file='01-driven.json', sha256=hashlib.sha256(raw).hexdigest())})
            (root / 'manifest.json').write_text(json.dumps(manifest))
            self.assertEqual(recorded_replay(root, '01-driven'), raw)
            for invalid in ('../01-driven', '01-driven.json', '11-driven', '01-held', '01-driven/else'):
                with self.assertRaises(RequestError):
                    recorded_replay(root, invalid)
            (root / '01-driven.json').write_bytes(b'changed')
            with self.assertRaises(RequestError):
                recorded_replay(root, '01-driven')

    def test_recovery_replay_requires_separate_manifest_and_exact_bound_file(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            identifier = 'confirmation-04-01-r3'
            raw = b'{"measured":true}\n'
            (root / (identifier + '.json')).write_bytes(raw)
            manifest = dict(version='sircus-driven-recovery-replay-manifest-v1', replays={
                identifier: dict(file=identifier + '.json', sha256=hashlib.sha256(raw).hexdigest())})
            (root / 'manifest.json').write_text(json.dumps(manifest))
            self.assertEqual(recovery_recorded_replay(root, identifier), raw)
            for invalid in ('../' + identifier, identifier + '.json', 'x' * 81, '01-driven'):
                with self.assertRaises(RequestError):
                    recovery_recorded_replay(root, invalid)
            with self.assertRaises(RequestError):
                recorded_replay(root, identifier)
            manifest['replays'][identifier]['file'] = '../elsewhere.json'
            (root / 'manifest.json').write_text(json.dumps(manifest))
            with self.assertRaises(RequestError):
                recovery_recorded_replay(root, identifier)


if __name__ == '__main__':
    unittest.main()
