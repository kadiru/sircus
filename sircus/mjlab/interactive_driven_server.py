"""Opt-in actuator-driven execution of authenticated arm paths in mjlab.

Planning, the previous endpoint-held executor, and historical source guards
remain unchanged. A selected shot is still single-use across execution modes.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import signal
import threading
from http.server import ThreadingHTTPServer
from urllib.parse import urlsplit

from .interface import RequestError
from .interactive_physics_server import PhysicsInterface, physics_handler
from .interactive_revised_server import RevisedPhysicsState, parser as revised_parser


def recorded_replay(directory, identifier):
    """Serve only a manifest-bound completed replay; never run a simulation."""
    return _recorded_replay(directory, identifier, r'(0[1-9]|10)-(held|driven)',
                            'sircus-driven-replay-manifest-v1')


def recovery_recorded_replay(directory, identifier):
    """Recovery records have their own immutable manifest and URL namespace."""
    return _recorded_replay(directory, identifier, r'[a-z0-9][a-z0-9-]{0,79}',
                            'sircus-driven-recovery-replay-manifest-v1')


def last_miss_recorded_replay(directory, identifier):
    """Last-target records remain separate from prior recovery evidence."""
    return _recorded_replay(directory, identifier, r'[a-z0-9][a-z0-9-]{0,79}',
                            'sircus-driven-last-miss-replay-manifest-v1')


def fresh50_recorded_replay(directory, identifier):
    """Fresh-position records use a separate authenticated, read-only namespace."""
    return _recorded_replay(directory, identifier, r'[a-z0-9][a-z0-9-]{0,79}',
                            'sircus-driven-fresh50-replay-manifest-v1')


def _recorded_replay(directory, identifier, pattern, version):
    import hashlib
    if directory is None or not re.fullmatch(pattern, identifier):
        raise RequestError('Recorded motion is unavailable', 404)
    root = Path(directory).resolve()
    try:
        manifest = json.loads((root / 'manifest.json').read_text())
        if manifest.get('version') != version:
            raise ValueError('Unsupported replay manifest')
        binding = manifest['replays'][identifier]
        if binding['file'] != identifier + '.json':
            raise ValueError('Unexpected replay filename')
        path = (root / binding['file']).resolve()
        if path.parent != root:
            raise ValueError('Replay escaped its evidence directory')
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != binding['sha256']:
            raise ValueError('Saved replay changed')
        return raw
    except (OSError, KeyError, ValueError, TypeError) as exc:
        raise RequestError('Recorded motion failed its evidence check', 404) from exc


def driven_handler(interface, physics, replay_directory, recovery_directory=None, last_miss_directory=None, fresh50_directory=None):
    class Handler(physics_handler(interface, physics)):
        def do_GET(self):
            path = urlsplit(self.path).path
            for prefix, reader, directory in (
                    ('/api/driven-replays/', recorded_replay, replay_directory),
                    ('/api/driven-recovery-replays/', recovery_recorded_replay, recovery_directory),
                    ('/api/driven-last-miss-replays/', last_miss_recorded_replay, last_miss_directory),
                    ('/api/driven-fresh50-replays/', fresh50_recorded_replay, fresh50_directory)):
                if not path.startswith(prefix):
                    continue
                try:
                    raw = reader(directory, path.removeprefix(prefix))
                except RequestError as exc:
                    return self._json(exc.status, {'error': str(exc)})
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(raw)))
                self.send_header('X-Content-Type-Options', 'nosniff')
                self.end_headers()
                return self.wfile.write(raw)
            return super().do_GET()
    return Handler


class DrivenPhysicsState(RevisedPhysicsState):
    def __init__(self, *args, default_motion_mode='held', **kwargs):
        super().__init__(*args, **kwargs)
        if default_motion_mode not in ('held', 'driven'):
            raise ValueError('Unknown motion mode')
        if not all(callable(getattr(p, 'drop_driven', None)) for p in self.planners.values()):
            raise ValueError('Every offered planner must support checked-path execution')
        self.default_motion_mode = default_motion_mode

    def capabilities(self):
        return dict(super().capabilities(), motion_modes=['held', 'driven'],
                    default_motion_mode=self.default_motion_mode)

    def submit_drop(self, job_id, payload):
        if not isinstance(payload, dict) or set(payload) - {'motion_mode'}:
            raise RequestError('Expected an optional motion_mode: held or driven')
        execution = payload.get('motion_mode', self.default_motion_mode)
        if execution not in ('held', 'driven'):
            raise RequestError('Choose held or driven execution')
        with self.lock:
            job = self._current(job_id)
            if self.closed:
                raise RequestError('The planner service is closing', 503)
            if job['state'] != 'ready' or self.prepared is None:
                raise RequestError('This plan is unavailable or its drop has already been requested', 409)
            prepared, self.prepared = self.prepared, None
            job.update(state='running', motion_mode=execution, progress={},
                       message='Moving simulated arms along checked paths' if execution == 'driven'
                       else 'Starting one endpoint-held simulated drop')
            submitted = job.copy()
            self.active_thread = threading.Thread(target=self._execute,
                args=(prepared, job['preview'], job['planner'], execution), daemon=True)
            self.active_thread.start()
            return submitted

    def _execute(self, prepared, preview, planner, execution):
        try:
            method = self.planners[planner].drop_driven if execution == 'driven' else self.planners[planner].drop
            result = method(prepared, self._progress)
            if (result['bucket_xy_m'] != preview['bucket_xy_m']
                    or result['configuration'] != preview['configuration']
                    or result['provenance']['substeps'] != 64):
                raise ValueError('Native result differs from the selected shot')
            if execution == 'driven':
                trace = result.get('motion_trace')
                if (not isinstance(trace, dict) or type(trace.get('released')) is not bool
                        or not trace.get('frames') or result.get('released') != trace['released']):
                    raise ValueError('Driven execution requires measured motion and an explicit release outcome')
                if not trace['released'] and result.get('capture') is not False:
                    raise ValueError('A blocked release cannot be a capture')
            json.dumps(result, allow_nan=False)
            result = dict(result, planner=planner, motion_mode=execution, timing=preview['timing'])
            released = result.get('released', True)
            message = 'Drop complete' if released else 'Release withheld: ' + str(result.get('reason', 'Arms did not settle'))
            with self.lock:
                self.job.update(state='completed', result=result, message=message)
        except TimeoutError:
            self._fail('The 4090 did not become available. Plan a new shot to try again.')
        except Exception:
            self._fail('The simulation could not finish this attempt. Plan a new shot to try again.')


def parser():
    p = revised_parser()
    p.description = __doc__
    p.add_argument('--default-motion-mode', choices=('held', 'driven'), default='held')
    p.add_argument('--motion-replays', type=Path)
    p.add_argument('--recovery-replays', type=Path)
    p.add_argument('--last-miss-replays', type=Path)
    p.add_argument('--fresh50-replays', type=Path)
    return p


def main():
    from .interactive_physics import PhysicsPlanner
    from .interactive_revised_planner import BoardFirstClassicPlanner, RevisedPhysicsPlanner, verified_revised_inputs
    from .interactive_driven_execution import DrivenPlanner
    args = parser().parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError("Interactive CPU planning requires CUDA_VISIBLE_DEVICES=''")
    context = PhysicsPlanner(args, args.evidence_dir)
    verified = verified_revised_inputs(args, context)
    classic = DrivenPlanner(BoardFirstClassicPlanner(context, verified[2]))
    created = []
    try:
        planners = {}
        for mode in ('hybrid', 'fast', 'revised'):
            original = RevisedPhysicsPlanner(args, args.evidence_dir / mode, classic=context, mode=mode, verified=verified)
            planners[mode] = DrivenPlanner(original)
            created.append(original)
        physics = DrivenPhysicsState(classic, hybrid_planner=planners['hybrid'], fast_planner=planners['fast'],
            revised_planner=planners['revised'], default_planner=args.default_planner,
            default_motion_mode=args.default_motion_mode)
        interface = PhysicsInterface(physics, args.study_report, args.scene_json, args.solver)
        def shutdown_signal(signum, frame):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, shutdown_signal)
        with ThreadingHTTPServer(('127.0.0.1', args.port), driven_handler(
                interface, physics, args.motion_replays, args.recovery_replays, args.last_miss_replays, args.fresh50_replays)) as server:
            print(f'Sircus mjlab measured arm motion: http://127.0.0.1:{server.server_port}/', flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                physics.close()
    finally:
        for planner in created:
            if not planner._closed:
                planner.close()


if __name__ == '__main__':
    main()
