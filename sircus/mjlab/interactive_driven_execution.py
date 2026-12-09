"""Isolated, single-use native execution of the exact checked UI path."""
from __future__ import annotations

import multiprocessing
import os
from pathlib import Path
import time

from .benchmark_verify import read, sha
from .interactive_physics import _PreparedShot, _status
from .sweep_worker import atomic


def _driven_worker(native, expected, directory, request_sha256, gpu_lock, gpu_wait_s, channel):
    from .gpu_slot import GPU_UUID, gpu_slot
    os.environ['CUDA_VISIBLE_DEVICES'] = GPU_UUID
    with channel:
        try:
            from .driven_path_protocol import extract_checked_path
            from .driven_environment import run_driven
            if sha(directory / 'request.json') != request_sha256:
                raise ValueError('The previewed request changed before motion')
            manifest = extract_checked_path(directory / 'request.json', directory / 'native-heading',
                home=native['home'], scene=native['ref']['scene'], sources=native['prior']['records'])
            atomic(directory / 'driven-path.json', manifest)
            notify = lambda event: channel.send(('progress', event))
            with gpu_slot(gpu_lock, timeout_s=gpu_wait_s, poll_s=1, notify=notify):
                result = run_driven(native, expected, directory, manifest, notify=notify)
            # Publish only after the independent reader checks the saved motion
            # and rescoring evidence, as in the matched ten-position study.
            import numpy as np
            from .driven_motion_audit import audit_motion, audit_flight
            row = read(directory / 'measurement.json')['row']
            if (sha(directory / row['native_cache_file']) != row['native_cache_sha256']
                    or sha(directory / row['motion_cache_file']) != row['motion_cache_sha256']):
                raise ValueError('Saved execution evidence changed before audit')
            with np.load(directory / row['motion_cache_file'], allow_pickle=False) as archive:
                motion = {key: archive[key] for key in archive.files}
            with np.load(directory / row['native_cache_file'], allow_pickle=False) as archive:
                flight = {key: archive[key] for key in archive.files}
            audit = dict(motion=audit_motion(manifest, row, motion, 0,
                    scene=native['ref']['scene'], assets=Path(native['assets'])),
                flight=audit_flight(manifest, row, flight, 0, native['ref']['scene'],
                    native['calibration'].get('score_config', native['calibration'])))
            atomic(directory / 'execution-audit.json', audit)
            result['execution_audit_sha256'] = sha(directory / 'execution-audit.json')
            result['released'] = result['native_release']
        except TimeoutError as exc:
            channel.send(('busy', str(exc)))
        except Exception as exc:
            channel.send(('error', f'{type(exc).__name__}: {exc}'))
        else:
            channel.send(('result', result))


class DrivenPlanner:
    """Delegate unchanged planning/held execution; add explicit measured motion."""
    def __init__(self, planner):
        self._planner = planner

    def __getattr__(self, key):
        return getattr(self._planner, key)

    def drop_driven(self, internal_plan, progress=None):
        if (not isinstance(internal_plan, _PreparedShot)
                or internal_plan.directory.parent != self._directory):
            raise ValueError('A prepared plan from this planner is required')
        directory = internal_plan.directory
        with (directory / 'drop-started').open('x') as marker:
            marker.write(internal_plan.request_sha256 + '\n')
        _status(progress, 'starting_native_motion', message='Starting the isolated arm-motion simulation')
        context = multiprocessing.get_context('spawn')
        incoming, outgoing = context.Pipe(duplex=False)
        proc = context.Process(target=_driven_worker, args=(self._native, self._expected, directory,
            internal_plan.request_sha256, self._gpu_lock, self._gpu_wait_s, outgoing))
        with incoming, outgoing:
            proc.start()
            outgoing.close()
            try:
                measured = self._wait_for_motion(proc, incoming, progress)
            finally:
                proc.join(timeout=2)
                if proc.is_alive():
                    proc.terminate()
                    proc.join(timeout=5)
                if proc.is_alive():
                    proc.kill()
                    proc.join()
                proc.close()
        provenance = dict(internal_plan.preview['provenance'],
            scope='Actuator-driven checked paths, measured settling and native64 release; idealized ball carry',
            native_cache_sha256=measured.pop('native_cache_sha256'),
            native_release_id=measured.pop('native_release_id'),
            driven_path_sha256=sha(directory / 'driven-path.json'))
        result = dict(internal_plan.preview, **measured, provenance=provenance)
        atomic(directory / 'result.json', result)
        return result

    def _wait_for_motion(self, proc, incoming, progress):
        # Long certified paths can take over100 simulated seconds. The bound
        # applies only to our owned child; other GPU jobs are never interrupted.
        deadline = time.monotonic() + 30 * 60 + self._gpu_wait_s
        while time.monotonic() < deadline:
            if incoming.poll(.5):
                try:
                    tag, value = incoming.recv()
                except EOFError:
                    break
                if tag == 'progress':
                    if progress is not None:
                        progress(value)
                elif tag == 'result':
                    return value
                elif tag == 'busy':
                    raise TimeoutError(value)
                else:
                    raise RuntimeError(value)
            elif not proc.is_alive():
                break
        raise RuntimeError('The isolated motion simulation did not record a result within its time limit')
