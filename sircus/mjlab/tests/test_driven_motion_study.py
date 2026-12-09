"""CPU-only publication/provenance controls; no native environment launched."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from sircus.mjlab import driven_motion_study as study
from sircus.mjlab.benchmark_verify import digest, read, sha


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + '\n')


class RuntimeIdentityTests(unittest.TestCase):
    def test_both_actual_runtime_metadata_shapes_normalize_equally(self):
        contract = dict(scene={'synthetic': True})
        identity = dict(effective_options={'substeps': 64}, compiled_geometry={'geometry_sha256': 'a'*64},
            scene_sha256=digest(contract['scene']), board_mode='articulated', gravity_mode='passive_only')
        older_shape = dict(effective_options=identity['effective_options'],
            compiled_geometry=identity['compiled_geometry'],
            rows=[dict(contact_protocol=dict(substeps=64, board_mode='articulated', gravity_mode='passive_only'))])
        self.assertEqual(study.native_identity(older_shape, contract), identity)
        self.assertEqual(study.native_identity(dict(native_identity=identity), contract), identity)
        del older_shape['effective_options']
        with self.assertRaises(KeyError):
            study.native_identity(older_shape, contract)

    def test_core_physics_must_match_even_if_ui_or_auditor_changes(self):
        core = {'sircus/mjlab/' + name: 'a'*64 for name in study.CORE_SOURCES}
        core.update({name: 'a'*64 for name in study.SHARED_GEOMETRY_SOURCES})
        producers = dict(held=dict(core, **{'sircus/mjlab/driven_motion_audit.py': 'b'*64}),
                         driven=dict(core, **{'sircus/mjlab/driven_motion_audit.py': 'c'*64}))
        self.assertEqual(study.common_physics_sources(producers), core)
        producers['driven']['sircus/mjlab/model.py'] = 'd'*64
        with self.assertRaisesRegex(ValueError, 'model.py'):
            study.common_physics_sources(producers)

    def test_shared_isaac_helpers_must_match_without_touching_that_setup(self):
        core = {'sircus/mjlab/' + name: 'a'*64 for name in study.CORE_SOURCES}
        core.update({name: 'a'*64 for name in study.SHARED_GEOMETRY_SOURCES})
        other = dict(core)
        other['sircus/isaac/geometry.py'] = 'b'*64
        with self.assertRaisesRegex(ValueError, 'isaac/geometry.py'):
            study.common_physics_sources(dict(held=core, driven=other))

    def test_asset_audit_reads_pinned_bytes_and_rejects_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            assets = Path(directory)/'assets'
            write(assets/'poses.json', {'synthetic': True})
            contract = dict(assets=str(assets), identity=dict(asset_sha256={'assets/poses.json': sha(assets/'poses.json')}))
            with patch('sircus.mjlab.learning_solve.required_asset_paths', return_value=['assets/poses.json']):
                verified = study.audit_assets(contract)
                self.assertEqual(verified['asset_sha256'], contract['identity']['asset_sha256'])
                write(assets/'poses.json', {'synthetic': 'changed'})
                with self.assertRaisesRegex(ValueError, 'asset changed'):
                    study.audit_assets(contract)


def display_fixture(root, *, mode='held', released=True):
    output, acceptance = root/'study', root/'acceptance'
    directory = output/mode
    directory.mkdir(parents=True)
    write(output/'contract.json', {'synthetic_fixture': True})
    write(output/'driven/started.json', dict(source_sha256={'synthetic': 'a'*64}))
    path = directory/(mode + '-flight.npz')
    np.savez(path, time_s=np.arange(512)/15360, position_m=np.zeros((512, 1, 3)))
    write(directory/(mode + '-measurement.json'), dict(timing=dict(seconds=2.)))
    preview = dict(status='feasible', provenance=dict(request_sha256='r'*64,
        native_cache_sha256='old trace', native_release_id='old release', scope='old held scope'))
    write(acceptance/'report.json', dict(results=[dict(case='01', planner='revised', preview=preview)]))
    contract = dict(acceptance_files={'report.json': sha(acceptance/'report.json'),
                                    'positions.json': 'p'*64})
    # The fixture supplies the mocked immutable inputs; a real contract hashes
    # all three original acceptance files before reaching display conversion.
    contract['acceptance_files'].pop('positions.json')
    write(acceptance/'positions.json', {})
    contract['acceptance_files']['positions.json'] = sha(acceptance/'positions.json')
    row = dict(id='new release', native_cache_file=path.name, native_cache_sha256=sha(path),
        native_cache_row=0, bucket_xy_m=[.4, -.2], motion_trace=dict(frames=[dict(time=20.)]))
    if mode == 'driven':
        row['motion_cache_sha256'] = 'new motion'
    verified = dict(passed=True, capture=released, released=released, route='direct',
                    max_retention_s=1., invalid_physics=False)
    record = dict(case='01', method=mode, row=row, audit=verified)
    write(output/'report.json', dict(contract_sha256=sha(output/'contract.json'), records=[record],
        comparison=dict(historical=dict(captures=9, attempts=10)),
        source_sha256_by_method={mode: {'synthetic': 'a'*64}}))
    evidence = {str(path.relative_to(output)): sha(path)}
    write(output/'audit.json', dict(status='passed', report_sha256=sha(output/'report.json'),
        contract_sha256=sha(output/'contract.json'), evidence=evidence, checks_count=100))
    return output, acceptance, contract


class PublicationTests(unittest.TestCase):
    def test_fresh_held_replay_is_completed_and_references_new_native_trace(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output, acceptance, contract = display_fixture(root)
            with patch.object(study, 'contract_at', return_value=contract):
                study.display(output, acceptance, root/'display.json')
            result = read(root/'display.json')['results'][0]
            self.assertNotIn('replay', result)
            self.assertEqual(result['replay_url'], '/api/driven-replays/01-held')
            replay_file = root/'motion-replays/01-held.json'
            self.assertEqual(result['replay_sha256'], sha(replay_file))
            manifest = read(root/'motion-replays/manifest.json')
            self.assertEqual(manifest['replays']['01-held'], dict(file='01-held.json', sha256=sha(replay_file)))
            replay = read(replay_file)
            self.assertEqual(replay['status'], 'completed')
            self.assertTrue(replay['trajectory'])
            self.assertEqual(replay['provenance']['native_cache_sha256'], sha(output/'held/held-flight.npz'))
            self.assertEqual(replay['provenance']['native_release_id'], 'new release')
            self.assertEqual(replay['provenance']['request_sha256'], 'r'*64)
            self.assertEqual(replay['provenance']['execution_mode'], 'held')

    def test_blocked_driven_replay_retains_measured_motion_without_free_flight(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output, acceptance, contract = display_fixture(root, mode='driven', released=False)
            with patch.object(study, 'contract_at', return_value=contract):
                study.display(output, acceptance, root/'display.json')
            result = read(root/'display.json')['results'][0]
            self.assertEqual(result['replay_url'], '/api/driven-replays/01-driven')
            replay = read(root/'motion-replays/01-driven.json')
            self.assertEqual(replay['status'], 'blocked')
            self.assertEqual(replay['outcome'], 'release_blocked')
            self.assertEqual(replay['trajectory'], [])
            self.assertTrue(replay['motion_trace']['frames'])
            self.assertEqual(replay['provenance']['motion_cache_sha256'], 'new motion')

    def test_changed_audited_trace_blocks_publication(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output, acceptance, contract = display_fixture(root)
            (output/'held/held-flight.npz').write_bytes(b'changed')
            with patch.object(study, 'contract_at', return_value=contract), self.assertRaisesRegex(ValueError, 'evidence changed'):
                study.display(output, acceptance, root/'display.json')


if __name__ == '__main__':
    unittest.main()
