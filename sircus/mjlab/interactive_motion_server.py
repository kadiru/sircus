"""Add an explicit confirmed-moving-arm planner to the existing simulation UI."""
from __future__ import annotations

import os
from pathlib import Path
import signal
from http.server import ThreadingHTTPServer

from .interactive_driven_server import DrivenPhysicsState, driven_handler, parser as driven_parser
from .interactive_physics_server import PhysicsInterface


class MotionPhysicsState(DrivenPhysicsState):
    def __init__(self, *args, motion_planner, default_planner='revised', **kwargs):
        super().__init__(*args, default_planner='revised' if default_planner == 'motion' else default_planner, **kwargs)
        if (motion_planner.planning_bucket_bounds != self.planner.planning_bucket_bounds
                or not callable(getattr(motion_planner, 'drop_driven', None))
                or motion_planner.provenance.get('added_motion_sources') != 3):
            raise ValueError('Confirmed-motion planner must use matching bounds and authenticated sources')
        self.planners['motion'] = motion_planner
        if default_planner == 'motion':
            self.default_planner = 'motion'

    def capabilities(self):
        caps = super().capabilities()
        caps['planners'].insert(0, dict(id='motion', label='Motion-aware · confirmed moving-arm shots'))
        return caps


def parser():
    p = driven_parser()
    p.description = __doc__
    p.add_argument('--driven-recovery-confirmation', type=Path, required=True)
    p.add_argument('--driven-last-confirmation', type=Path, required=True)
    next(a for a in p._actions if a.dest == 'default_planner').choices = ('motion', 'revised', 'hybrid', 'fast', 'classic')
    return p


def main():
    from .interactive_physics import PhysicsPlanner
    from .interactive_driven_execution import DrivenPlanner
    from .interactive_revised_planner import BoardFirstClassicPlanner, RevisedPhysicsPlanner, verified_revised_inputs
    from .interactive_motion_planner import MotionPhysicsPlanner
    from .driven_seed_plan import build_driven_seeds
    args = parser().parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError("Interactive CPU planning requires CUDA_VISIBLE_DEVICES=''")
    context = PhysicsPlanner(args, args.evidence_dir)
    verified = verified_revised_inputs(args, context)
    seeds, binding = build_driven_seeds(args.driven_recovery_confirmation, args.driven_last_confirmation)
    classic = DrivenPlanner(BoardFirstClassicPlanner(context, verified[2]))
    created = []
    try:
        planners = {}
        for mode in ('hybrid', 'fast', 'revised', 'motion'):
            if mode == 'motion':
                original = MotionPhysicsPlanner(args, args.evidence_dir/mode, classic=context,
                    verified=verified, seeds=seeds, binding=binding)
            else:
                original = RevisedPhysicsPlanner(args, args.evidence_dir/mode, classic=context, mode=mode, verified=verified)
            planners[mode] = DrivenPlanner(original)
            created.append(original)
        physics = MotionPhysicsState(classic, hybrid_planner=planners['hybrid'], fast_planner=planners['fast'],
            revised_planner=planners['revised'], motion_planner=planners['motion'], default_planner=args.default_planner,
            default_motion_mode=args.default_motion_mode)
        interface = PhysicsInterface(physics, args.study_report, args.scene_json, args.solver)
        def stop(signum, frame):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, stop)
        with ThreadingHTTPServer(('127.0.0.1', args.port), driven_handler(interface, physics,
                args.motion_replays, args.recovery_replays, args.last_miss_replays, args.fresh50_replays)) as server:
            print(f'Sircus confirmed-motion planner: http://127.0.0.1:{server.server_port}/', flush=True)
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
