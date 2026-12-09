"""Serve the audited revised selector and explicit existing-planner alternatives."""
from __future__ import annotations

import argparse
import os
from http.server import ThreadingHTTPServer
from pathlib import Path
import signal

from .interactive_physics_server import PhysicsInterface,physics_handler
from .interactive_stalled_server import StalledPhysicsState


class RevisedPhysicsState(StalledPhysicsState):
    def __init__(self,planner,*,fast_planner=None,hybrid_planner=None,revised_planner=None,default_planner='revised'):
        if default_planner=='revised' and revised_planner is None:
            raise ValueError('Verified revised default is unavailable')
        super().__init__(planner,fast_planner=fast_planner,hybrid_planner=hybrid_planner,
            default_planner='hybrid' if default_planner=='revised' else default_planner)
        if revised_planner is not None:
            if (revised_planner.planning_bucket_bounds!=planner.planning_bucket_bounds
                    or revised_planner.provenance.get('verified_revised_comparison') is not True):
                raise ValueError('Revised planner requires matching bounds and its audited comparison')
            self.planners['revised']=revised_planner
        if default_planner=='revised':self.default_planner='revised'

    def capabilities(self):
        caps=super().capabilities()
        if 'revised' in self.planners:
            caps['planners'].insert(0,dict(id='revised',label='Revised checked planner'))
        return caps


def parser():
    from .intergrid_flight_ranking_study import EXTRA_SOURCES
    from .intergrid_route_selector_study import SOURCE_NAMES
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('parent-study','parent-audit','reference','assets','gpu-lock','history-root','rule',
                 'system-study','system-audit','evidence-dir'):
        p.add_argument('--'+name,type=Path,required=True)
    for name in (*SOURCE_NAMES,*EXTRA_SOURCES,'prior-comparison'):
        for kind in ('study','audit'):p.add_argument(f'--{name}-{kind}',type=Path,required=True)
    for name in ('neural','stalled','revised'):
        for kind in ('study','audit'):p.add_argument(f'--{name}-{kind}',type=Path,required=True)
    # Preserve the previous launch command's arguments. Fast current inputs are
    # now authenticated by the newer complete comparison rather than by a
    # blanket exception to the historical helper's source checks.
    for name in ('fast','budget'):
        for kind in ('study','audit'):p.add_argument(f'--{name}-{kind}',type=Path)
    p.add_argument('--study-report',type=Path)
    p.add_argument('--scene-json',type=Path)
    p.add_argument('--solver')
    p.add_argument('--gpu-wait-s',type=int,default=15)
    p.add_argument('--port',type=int,default=18781)
    p.add_argument('--default-planner',choices=('revised','hybrid','fast','classic'),default='revised')
    return p


def main():
    from .interactive_physics import PhysicsPlanner
    from .interactive_revised_planner import (BoardFirstClassicPlanner,RevisedPhysicsPlanner,verified_revised_inputs)
    args=parser().parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError("Interactive CPU planning requires CUDA_VISIBLE_DEVICES=''")
    classic_context=PhysicsPlanner(args,args.evidence_dir)
    verified=verified_revised_inputs(args,classic_context)
    classic=BoardFirstClassicPlanner(classic_context,verified[2])
    created=[]
    try:
        planners={}
        for mode in ('hybrid','fast','revised'):
            planners[mode]=RevisedPhysicsPlanner(args,args.evidence_dir/mode,classic=classic_context,
                                                mode=mode,verified=verified)
            created.append(planners[mode])
        physics=RevisedPhysicsState(classic,hybrid_planner=planners['hybrid'],fast_planner=planners['fast'],
            revised_planner=planners['revised'],default_planner=args.default_planner)
        interface=PhysicsInterface(physics,args.study_report,args.scene_json,args.solver)
        def shutdown_signal(signum,frame):raise KeyboardInterrupt
        signal.signal(signal.SIGTERM,shutdown_signal)
        with ThreadingHTTPServer(('127.0.0.1',args.port),physics_handler(interface,physics)) as server:
            print(f'Sircus mjlab revised planner: http://127.0.0.1:{server.server_port}/',flush=True)
            try:server.serve_forever()
            except KeyboardInterrupt:pass
            finally:physics.close()
    finally:
        for planner in created:
            if not planner._closed:planner.close()


if __name__=='__main__':main()
