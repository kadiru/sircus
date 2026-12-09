"""Interactive routing and stale-preview tests; no simulator or GPU use."""
import time
import unittest
from sircus.mjlab.interactive_revised_server import RevisedPhysicsState
from sircus.mjlab.interface import RequestError


class FakePlanner:
    planning_bucket_bounds=[[.1,-.65],[1.24,.25]]
    provenance={'verified_revised_comparison':True}
    def __init__(self):self.releases=[];self.closed=False
    def plan(self,xy,progress):
        preview=dict(bucket_xy_m=xy,status='feasible',configuration={'test':xy})
        return preview,preview
    def drop(self,preview,progress):
        self.releases.append(preview['bucket_xy_m']);return dict(preview,capture=True,provenance={'substeps':64})
    def close(self):self.closed=True


class RevisedServerTests(unittest.TestCase):
    def wait(self,state,job,phase):
        until=time.monotonic()+2
        while time.monotonic()<until:
            snap=state.snapshot(job)
            if snap['state']==phase:return snap
            time.sleep(.005)
        self.fail(str(state.snapshot(job)))

    def fixture(self):
        planners={name:FakePlanner() for name in ('classic','fast','hybrid','revised')}
        state=RevisedPhysicsState(planners['classic'],fast_planner=planners['fast'],
            hybrid_planner=planners['hybrid'],revised_planner=planners['revised'])
        return state,planners

    def test_audited_default_and_explicit_alternatives_each_drop_only_once(self):
        state,planners=self.fixture()
        self.assertEqual(state.capabilities()['default_planner'],'revised')
        self.assertEqual([x['id'] for x in state.capabilities()['planners']],['revised','hybrid','fast','classic'])
        try:
            for mode in planners:
                payload=dict(bucket_xy_m=[.6,-.4],planner=mode)
                if mode=='revised':payload.pop('planner')
                job=state.submit_plan(payload)['id'];self.wait(state,job,'ready')
                state.submit_drop(job,{})
                self.assertEqual(self.wait(state,job,'completed')['result']['planner'],mode)
                with self.assertRaises(RequestError):state.submit_drop(job,{})
            self.assertEqual([len(x.releases) for x in planners.values()],[1,1,1,1])
        finally:state.close()
        self.assertTrue(all(x.closed for x in planners.values()))

    def test_replanning_another_placement_or_mode_invalidates_old_preview(self):
        state,planners=self.fixture()
        try:
            previous=state.submit_plan(dict(bucket_xy_m=[.6,-.4],planner='revised'))['id']
            self.wait(state,previous,'ready')
            current=state.submit_plan(dict(bucket_xy_m=[.65,-.4],planner='hybrid'))['id']
            self.wait(state,current,'ready')
            with self.assertRaises(RequestError):state.submit_drop(previous,{})
            state.submit_drop(current,{});self.wait(state,current,'completed')
            self.assertEqual(planners['revised'].releases,[])
            self.assertEqual(planners['hybrid'].releases,[[.65,-.4]])
        finally:state.close()

    def test_missing_evidence_or_bounds_mismatch_cannot_enable_revised_default(self):
        bad=FakePlanner();bad.provenance={}
        with self.assertRaises(ValueError):RevisedPhysicsState(FakePlanner(),hybrid_planner=FakePlanner(),revised_planner=bad)
        bad=FakePlanner();bad.planning_bucket_bounds=[[0,0],[1,1]]
        with self.assertRaises(ValueError):RevisedPhysicsState(FakePlanner(),hybrid_planner=FakePlanner(),revised_planner=bad)
        with self.assertRaises(ValueError):RevisedPhysicsState(FakePlanner(),hybrid_planner=FakePlanner())
        state=RevisedPhysicsState(FakePlanner(),hybrid_planner=FakePlanner(),default_planner='hybrid')
        try:
            with self.assertRaises(RequestError):state.submit_plan(dict(bucket_xy_m=[.6,-.4],planner='revised'))
        finally:state.close()


if __name__=='__main__':unittest.main()
