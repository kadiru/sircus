"""Mock-only worker isolation, exact lookup fallback and preview ownership."""
import copy
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from sircus.mjlab import interactive_motion_planner as live
from sircus.mjlab.interactive_physics import _PreparedShot
from sircus.mjlab.benchmark_verify import sha
from sircus.mjlab.tests.test_driven_seed_plan import bundle


class MotionPlannerTests(unittest.TestCase):
    def test_menu_adapter_cannot_run_in_server_thread(self):
        with self.assertRaisesRegex(RuntimeError, 'owned CPU worker'):
            live.isolated_motion_plan({}, 'warm_early', Path('/tmp'))

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'Worker imports require CPU Torch')
    def test_worker_adapter_is_private_and_restores_both_functions(self):
        from sircus.mjlab import neural_shot_plan, neural_shot_model
        menu, order = neural_shot_plan.menu, neural_shot_model.order
        with self.assertRaisesRegex(RuntimeError, 'owned CPU worker'):
            live.isolated_motion_plan({}, 'warm_early', Path('/tmp'))
        with patch('multiprocessing.current_process', return_value=SimpleNamespace(name='OwnedWorker')):
            with patch('sircus.mjlab.interactive_stalled_planner._isolated_plan', side_effect=ValueError('worker failed')):
                with self.assertRaisesRegex(ValueError, 'worker failed'):
                    live.isolated_motion_plan({}, 'warm_early', Path('/tmp'))
        self.assertIs(neural_shot_plan.menu, menu)
        self.assertIs(neural_shot_model.order, order)

    def fake_planner(self):
        planner = object.__new__(live.MotionPhysicsPlanner)
        planner._driven_seeds = bundle()[0]
        planner.provenance = dict(planner='motion', added_motion_sources=3)
        planner._placement_block = lambda xy: None
        planner._native = {}
        planner._engine = SimpleNamespace(adapter=SimpleNamespace(resolver=SimpleNamespace(planner=SimpleNamespace(gate=object()))))
        return planner

    def test_changed_coordinate_never_uses_exact_source(self):
        planner = self.fake_planner()
        target = list(planner._driven_seeds[2]['bucket_xy_m']); target[0] += 1e-12
        with patch.object(live.RevisedPhysicsPlanner, '_plan', return_value=({'provenance': {}}, None)) as original:
            with patch.object(live, 'recheck_exact_source') as known:
                preview, prepared = planner._plan(target, None)
                known.assert_not_called()
                original.assert_called_once_with(target, None)
                self.assertEqual(preview['planner'], 'motion')
                self.assertIsNone(prepared)

    def test_failed_exact_recheck_retains_current_planner_fallback(self):
        planner = self.fake_planner()
        target = planner._driven_seeds[2]['bucket_xy_m']
        with patch.object(live, 'recheck_exact_source', return_value={'passed': False}):
            with patch.object(live.RevisedPhysicsPlanner, '_plan', return_value=({'provenance': {}}, None)) as original:
                preview, _ = planner._plan(target, None)
                original.assert_called_once()
                self.assertFalse(preview['known_source_recheck']['passed'])

    def test_fresh_plan_keeps_prepared_directory_and_request_identity(self):
        planner = self.fake_planner()
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            prepared = _PreparedShot(directory, 'unchanged-request', {})
            with patch.object(live.RevisedPhysicsPlanner, '_plan', return_value=({'provenance': {}}, prepared)):
                preview, actual = planner._plan([1.05, .2], None)
            self.assertEqual(actual.directory, prepared.directory)
            self.assertEqual(actual.request_sha256, prepared.request_sha256)
            self.assertEqual(actual.preview, preview)
            self.assertTrue((directory/'preview.json').is_file())

    def test_stable_binding_ignores_mutable_gpu_lock_and_runtime_outputs(self):
        seeds, binding = bundle()
        binding['sources'] = []
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ('gpu-lock', 'report', 'rule'):
                (root/name).write_text(name)
            args = SimpleNamespace(gpu_lock=root/'gpu-lock', study_report=root/'report', rule=root/'rule', evidence_dir=root/'a')
            first = live.source_binding(args, (None, None, {}), seeds, binding)
            (root/'gpu-lock').write_text('changed')
            (root/'report').write_text('changed')
            args.evidence_dir = root/'b'
            self.assertEqual(first, live.source_binding(args, (None, None, {}), seeds, binding))
            self.assertIn(str((root/'rule').resolve()), first['files_sha256'])

    def test_prepare_reextracts_exact_manifest_and_rejects_changed_request(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            request = directory/'request.json'; request.write_text('{}')
            preview = dict(status='feasible', timing=dict(planning_wall_s=1.))
            prepared = _PreparedShot(directory, sha(request), preview)
            native = dict(home={}, ref=dict(scene={}), prior=dict(records=[]))
            planner = SimpleNamespace(plan=lambda xy, progress: (preview, prepared), motion_binding={}, _native=native)
            manifest = dict(request=dict(bucket_xy_m=[1., .2]))
            with patch('sircus.mjlab.driven_path_protocol.extract_checked_path', return_value=manifest) as extractor:
                result = live.prepare_motion_shot(planner, [1., .2])
                self.assertEqual(result['manifest'], manifest)
                self.assertEqual(Path(result['request_file']), request.resolve())
                self.assertEqual(extractor.call_args.args, (request, directory/'native-heading'))
                request.write_text('{"changed":true}')
                with self.assertRaisesRegex(ValueError, 'changed before freezing'):
                    live.prepare_motion_shot(planner, [1., .2])


if __name__ == '__main__':
    unittest.main()
