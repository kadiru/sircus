"""Opt-in CPU planner using three confirmed moving-arm corrections.

The original current lane, all old menus, physics and score remain intact.
The only menu/order adapters live inside the privately owned expanded worker.
"""
from __future__ import annotations

import copy
from pathlib import Path
import time
from uuid import uuid4

from .benchmark_verify import digest, sha
from .driven_seed_plan import (VERSION as SEED_VERSION, RULE, build_driven_seeds, configure,
                               driven_menu, exact_source, priority_order, validate_bundle)
from .interactive_physics import PhysicsPlanner, _PreparedShot, _configuration, _status
from .interactive_revised_planner import (RevisedPhysicsPlanner, copy_proof_closure,
                                         verified_revised_inputs)
from .sweep_worker import atomic

VERSION = 'sircus-interactive-motion-planner-v1'


def isolated_motion_plan(layout, method, directory, *args, **kwargs):
    """Executed only by our private persistent CPU child, never the server thread."""
    import multiprocessing
    if multiprocessing.current_process().name == 'MainProcess':
        raise RuntimeError('Motion menu adapters must run in an owned CPU worker')
    from . import neural_shot_plan, neural_shot_model
    from .interactive_stalled_planner import _isolated_plan
    original_menu, original_order = neural_shot_plan.menu, neural_shot_model.order
    def menu(layout, libraries, checkpoint):
        if libraries.get('driven_menu_version') == SEED_VERSION:
            return driven_menu(layout, libraries, checkpoint, original_menu)
        return original_menu(layout, libraries, checkpoint)
    neural_shot_plan.menu = menu
    neural_shot_model.order = lambda checkpoint, rows: priority_order(checkpoint, rows, original_order)
    try:
        return _isolated_plan(layout, method, directory, *args, **kwargs)
    finally:
        neural_shot_plan.menu, neural_shot_model.order = original_menu, original_order


def source_binding(args, verified, seeds, binding):
    """Stable across planner sessions; no job IDs or writable evidence directories."""
    files = {}
    for name, value in vars(args).items():
        if isinstance(value, Path) and value.is_file() and name not in ('study_report', 'scene_json', 'gpu_lock'):
            files[str(value.resolve())] = sha(value)
    for name in ('driven_seed_plan.py', 'interactive_motion_planner.py'):
        path = Path(__file__).with_name(name)
        files[str(path.resolve())] = sha(path)
    for source in binding['sources']:
        files.update({str(Path(source['directory'])/name): checksum for name, checksum in source['files'].items()})
    return dict(version=VERSION, verified_planner_binding=copy.deepcopy(verified[2]),
        driven_sources=copy.deepcopy(binding), driven_seeds_sha256=digest(seeds),
        menu_rule=copy.deepcopy(RULE), files_sha256=dict(sorted(files.items())),
        scope='Three development corrections added; fresh positions have no observed outcome during planning')


def recheck_exact_source(seed, native, gate):
    """Retest the entire literal path and full endpoint pose; never wrap joints."""
    import numpy as np
    from .admission import board_flange_world, native_pose_error
    from .driven_path_protocol import extract_checked_path
    from .transit_audit import audit_segment
    manifest = extract_checked_path(seed['request_file'], seed['proof_root'], home=native['home'],
        scene=native['ref']['scene'], sources=native['prior']['records'])
    if manifest != seed['manifest']:
        raise ValueError('Confirmed moving-arm path changed')
    if gate.clearance < .005:
        raise ValueError('Known shot recheck requires the unchanged 5 mm planning clearance')
    gate.bucket_xy = np.asarray(seed['bucket_xy_m'])
    points = np.asarray(manifest['waypoints_rad'])
    endpoint = points[-1]
    targets = {k: np.asarray(v) for k, v in manifest['targets'].items()}
    poses = dict(dropper=native_pose_error(gate, 10, endpoint, targets['dropper_flange_world']),
        board=native_pose_error(gate, 14, endpoint, board_flange_world(native['ref']['scene'], targets['board_world'])))
    pose_ok = all(v['position_m'] <= 1e-4 and v['rotation_rad'] <= 4e-4 for v in poses.values())
    edges = [audit_segment(gate, a, b, max_step_rad=manifest['checked_joint_sample_step_rad'])
             for path in (points, points[::-1]) for a, b in zip(path, path[1:])]
    return dict(version='sircus-exact-driven-source-recheck-v1', passed=pose_ok and all(e['passed'] for e in edges),
        endpoint=poses, edges=edges, request_sha256=manifest['request_sha256'],
        manifest_fingerprint=manifest['fingerprint'], validation_model_sha256=gate.validation_model_sha256,
        clearance_m=gate.clearance, scope='Finite sampled intended path, including carried ball; execution needs its own measured audit')


class MotionPhysicsPlanner(RevisedPhysicsPlanner):
    def __init__(self, args, evidence_dir, *, classic, verified, seeds, binding):
        validate_bundle(seeds, binding)
        native = classic._native
        context = binding['context']
        if any(context[k] != native[k] for k in ('home', 'prior', 'calibration')) or context['scene'] != native['ref']['scene']:
            raise ValueError('Moving-arm sources and live planner geometry/context differ')
        augmented = (verified[0], (configure(verified[1][0], seeds, binding), *verified[1][1:]), verified[2])
        super().__init__(args, evidence_dir, classic=classic, mode='revised', verified=augmented)
        self._lanes['expanded'].worker.function = isolated_motion_plan
        self._driven_seeds = copy.deepcopy(seeds)
        self.motion_binding = source_binding(args, verified, seeds, binding)
        self.provenance.update(version=VERSION, planner='motion',
            driven_source_binding_sha256=digest(binding), added_motion_sources=3,
            motion_planner_binding_sha256=digest(self.motion_binding))

    def _plan(self, bucket_xy_m, progress):
        # Validate with the same finite-value/type rule before exact lookup.
        import math
        if (not isinstance(bucket_xy_m, (list, tuple)) or len(bucket_xy_m) != 2
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in bucket_xy_m)):
            raise ValueError('Place the bucket at two finite coordinates in metres')
        seed = exact_source(self._driven_seeds, bucket_xy_m)
        known_check = None
        if seed is not None and self._placement_block(list(bucket_xy_m)) is None:
            began = time.perf_counter()
            _status(progress, 'checking_confirmed_motion', message='Rechecking the complete path for this exact confirmed position')
            gate = self._engine.adapter.resolver.planner.gate
            known_check = recheck_exact_source(seed, self._native, gate)
            if known_check['passed']:
                return self._known_preview(seed, known_check, began)
        preview, prepared = super()._plan(bucket_xy_m, progress)
        preview['planner'] = 'motion'
        preview['provenance'].update(self.provenance)
        if known_check is not None:
            preview['known_source_recheck'] = known_check
        if prepared is not None:
            atomic(prepared.directory/'preview.json', preview)
            prepared = _PreparedShot(prepared.directory, prepared.request_sha256, copy.deepcopy(preview))
        return preview, prepared

    def _known_preview(self, seed, check, started):
        request = seed['manifest']['request']
        directory = self._directory/('interactive-known-'+uuid4().hex)
        directory.mkdir(parents=True, exist_ok=False)
        proofs = copy_proof_closure(Path(seed['proof_root']), directory/'native-heading', request)
        (directory/'request.json').write_bytes(Path(seed['request_file']).read_bytes())
        if sha(directory/'request.json') != seed['manifest']['request_sha256']:
            raise ValueError('Known request mirror differs')
        atomic(directory/'known-source-recheck.json', check)
        selection = dict(source='confirmed_motion_exact', reason='exact_confirmed_position_rechecked',
            fallback_used=False, forecast_supported=None)
        atomic(directory/'selection.json', dict(selection=selection, source_id=seed['id'],
            source_manifest_fingerprint=seed['manifest']['fingerprint'], source_binding=self.motion_binding))
        preview = dict(bucket_xy_m=list(seed['bucket_xy_m']), status='feasible', planner='motion',
            candidate_pool='exact_confirmed_motion', route_intent=seed['intended_route'],
            configuration=_configuration(self._engine, request), prediction=None, candidate_counts={}, reason=None,
            selection=selection, provenance=dict(self.provenance, source_lane='confirmed_motion_exact',
                request_sha256=sha(directory/'request.json'), selected_proofs_sha256=digest(proofs),
                selection_sha256=sha(directory/'selection.json'), recheck_sha256=sha(directory/'known-source-recheck.json')),
            timing=dict(planning_wall_s=time.perf_counter()-started, exact_known_position=True),
            known_source_recheck=check)
        atomic(directory/'preview.json', preview)
        return preview, _PreparedShot(directory, sha(directory/'request.json'), copy.deepcopy(preview))


def build_motion_planner(args, evidence_dir, recovery_confirmation, last_confirmation):
    context = PhysicsPlanner(args, Path(evidence_dir)/'context')
    verified = verified_revised_inputs(args, context)
    seeds, binding = build_driven_seeds(recovery_confirmation, last_confirmation)
    planner = MotionPhysicsPlanner(args, Path(evidence_dir)/'motion', classic=context,
                                  verified=verified, seeds=seeds, binding=binding)
    return planner, copy.deepcopy(planner.motion_binding)


def prepare_motion_shot(planner, bucket_xy_m, progress=None):
    from .driven_path_protocol import extract_checked_path
    preview, prepared = planner.plan(bucket_xy_m, progress)
    result = dict(status=preview['status'], preview=preview, manifest=None, request_file=None,
                  proof_root=None, timing=preview['timing'], source_binding=copy.deepcopy(planner.motion_binding))
    if prepared is not None:
        path, proofs = prepared.directory/'request.json', prepared.directory/'native-heading'
        if sha(path) != prepared.request_sha256:
            raise ValueError('CPU preview request changed before freezing')
        manifest = extract_checked_path(path, proofs, home=planner._native['home'],
            scene=planner._native['ref']['scene'], sources=planner._native['prior']['records'])
        if manifest['request']['bucket_xy_m'] != list(bucket_xy_m):
            raise ValueError('Prepared shot belongs to another placement')
        atomic(prepared.directory/'driven-path.json', manifest)
        result.update(manifest=manifest, request_file=str(path.resolve()), proof_root=str(proofs.resolve()))
    return result
