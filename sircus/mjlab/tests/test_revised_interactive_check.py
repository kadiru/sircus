"""Actual HTTP contract, fixed attempts, exact preview and crash-safe single release."""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from sircus.mjlab import revised_interactive_check as subject
from sircus.mjlab.tests.test_interactive_fast_check import preview as old_preview


def frozen():
    return dict(geometry={'scene_sha256':'1'*64},comparison_binding={'report_sha256':'2'*64,'audit_sha256':'3'*64},source_sha256={})


def preview(xy,method):
    result=old_preview(xy,'classic');result['planner']=method
    result['provenance']=dict(subject.expected_provenance(frozen()),request_sha256='4'*64,source_lane='current')
    return result

class Client:
    def __init__(self, *, fail_drop=False, no_setup=False):
        self.plan_count = self.drop_count = self.rejected_count = 0
        self.job = None
        self.fail_drop = fail_drop
        self.no_setup = no_setup

    def request(self, path="", *, body=None, expected=200):
        if path == "/plan":
            self.plan_count += 1
            xy, method = body["bucket_xy_m"], body["planner"]
            self.job = dict(id=f"job-{self.plan_count}", state="no_setup" if self.no_setup else "ready",
                            bucket_xy_m=xy, planner=method)
            if not self.no_setup:
                self.job["preview"] = preview(xy, method)
            else:
                self.job["preview"] = dict(preview(xy, method), status="unresolved", configuration=None,
                                           candidate_pool=None, route_intent=None)
            return copy.deepcopy(self.job)
        if path.endswith("/drop"):
            if path.split("/")[1] != self.job["id"]:
                assert expected == 404
                self.rejected_count += 1
                return {}
            if self.job["state"] == "completed":
                assert expected == 409
                self.rejected_count += 1
                return None
            assert self.job["state"] == "ready" and expected == 202
            self.drop_count += 1
            p = self.job["preview"]
            result = dict(p, status="completed", outcome="direct", capture=True, retention_s=1.,
                          trajectory=[dict(time=0., ball=p["configuration"]["release_center_m"]),
                                      dict(time=1., ball=[.6, -.2, .1])],
                          scalar_score_audit_passed=True, scoring_version="sircus-board-first-native-capture-v4",
                          provenance=dict(p["provenance"], native_cache_sha256="5" * 64,
                                          native_release_id="native-" + self.job["id"]))
            self.job.update(state="completed", result=result)
            if self.fail_drop:
                self.fail_drop = False
                raise ConnectionError("Response lost after accepted release")
            return copy.deepcopy(self.job)
        assert path == "/" + self.job["id"]
        return copy.deepcopy(self.job)


class RevisedInteractiveTests(unittest.TestCase):
    def row(self,method='revised'):
        return dict(case='01',planner=method,bucket_xy_m=[.7,-.3],region='interior',state='pending')

    def test_actual_flow_requires_exact_preview_and_rejects_duplicate_and_stale(self):
        row,client=self.row(),Client()
        subject.check_row(client,row,frozen(),lambda:None,interval=.001,stale_id='prior-job')
        self.assertEqual(row['state'],'completed');self.assertTrue(row['duplicate_rejected']);self.assertTrue(row['stale_rejected'])
        self.assertEqual((client.plan_count,client.drop_count,client.rejected_count),(1,1,2))
        subject.check_row(client,row,frozen(),lambda:None)
        self.assertEqual(client.drop_count,1)

    def test_lost_response_resumes_only_saved_token_without_second_drop(self):
        row,client,saved=self.row(),Client(fail_drop=True),[]
        persist=lambda:saved.append(copy.deepcopy(row))
        with self.assertRaises(ConnectionError):subject.check_row(client,row,frozen(),persist)
        self.assertEqual(saved[-1]['state'],'drop_intent')
        subject.check_row(client,saved[-1],frozen(),lambda:None)
        self.assertEqual((client.plan_count,client.drop_count),(1,1))
        self.assertEqual(saved[-1]['state'],'completed')

    def test_crash_before_drop_does_not_resubmit_durable_intent(self):
        row,client=self.row(),Client()
        def persist():
            if row['state']=='drop_intent':raise RuntimeError('Simulated interruption')
        with self.assertRaises(RuntimeError):subject.check_row(client,row,frozen(),persist)
        subject.check_row(client,row,frozen(),lambda:None)
        self.assertEqual((row['state'],client.drop_count),('unreleased_uncertain',0))

    def test_unknown_plan_submission_not_repeated(self):
        row,client=self.row(),Client();row['state']='plan_intent'
        with self.assertRaisesRegex(RuntimeError,'unknown'):subject.check_row(client,row,frozen(),lambda:None)
        self.assertEqual(client.plan_count,0)

    def test_changed_source_or_current_source_lane_blocks_release(self):
        row,client=self.row(),Client();bad=frozen();bad['source_sha256']={'changed':'file'}
        with self.assertRaisesRegex(ValueError,'frozen backend'):subject.check_row(client,row,bad,lambda:None)
        self.assertEqual(client.drop_count,0)
        p=preview([.7,-.3],'hybrid');p['provenance']['source_lane']='expanded'
        with self.assertRaisesRegex(ValueError,'fallback'):subject.verify_preview(p,p['bucket_xy_m'],'hybrid',frozen())

    def test_decline_stays_in_denominator_without_native_release(self):
        row,client=self.row(),Client(no_setup=True)
        subject.check_row(client,row,frozen(),lambda:None)
        methods,_=subject.summarize([row])
        self.assertEqual((methods['revised']['positions'],methods['revised']['setup_rejections'],client.drop_count),(10,1,0))

    def test_acceptance_counts_board_first_robot_assistance_as_capture(self):
        rows=subject.ordered_rows([dict(case=str(i),bucket_xy_m=[i/10,0.]) for i in range(10)])
        for r in rows:r['state']='no_setup'
        rows[0].update(state='completed',result=dict(capture=False,outcome='flight_miss'))
        rows[1].update(state='completed',result=dict(capture=True,outcome='robot_assisted'))
        counts,paired=subject.summarize(rows)
        self.assertEqual(counts['revised']['captures'],1)
        self.assertEqual(counts['revised']['capture_rate'],.1)
        self.assertEqual(paired,dict(both=0,current_only=0,revised_only=1,neither=9))
        for method in subject.METHODS:self.assertEqual(counts[method]['releases']+counts[method]['setup_rejections'],10)

    def test_one_second_roundoff_only_and_exact_arm_preview(self):
        row,client=self.row(),Client();subject.check_row(client,row,frozen(),lambda:None)
        r=copy.deepcopy(row['result']);r['retention_s']=.9999999999999999
        subject.verify_result(r,row['preview'],row['bucket_xy_m'])
        r['retention_s']=1-1e-6
        with self.assertRaisesRegex(ValueError,'one-second'):subject.verify_result(r,row['preview'],row['bucket_xy_m'])
        r=copy.deepcopy(row['result']);r['configuration']['q10'][0]=.2
        with self.assertRaisesRegex(ValueError,'exact preview'):subject.verify_result(r,row['preview'],row['bucket_xy_m'])

    def test_prepared_evidence_is_hashed_before_drop_and_outcomes_are_forbidden(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);directory=root/'revised'/'interactive-one';directory.mkdir(parents=True)
            for name in ('plan.json','selection.json','request.json','preview.json'):(directory/name).write_text('{}')
            row=self.row();row['preview']=preview(row['bucket_xy_m'],'revised')
            row['preview']['provenance']['request_sha256']=subject.sha(directory/'request.json')
            subject.freeze_prepared(row,root)
            self.assertEqual(row['prepared_evidence_sha256'],subject.digest(row['prepared_evidence']))
            self.assertEqual(len(row['prepared_evidence']),4)
            (directory/'measurement.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'before native'):subject.freeze_prepared(row,root)

    def test_fixed_balanced_order_and_report_does_not_touch_dashboard(self):
        placements=[dict(case=str(i),bucket_xy_m=[i/10,0.]) for i in range(10)]
        rows=subject.ordered_rows(placements)
        self.assertEqual([r['planner'] for r in rows[:4]],['hybrid','revised','revised','hybrid'])
        self.assertEqual(len({(r['case'],r['planner']) for r in rows}),20)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);dashboard=root/'dashboard.json';dashboard.write_text('{"old":true}')
            report=dict(results=rows,status='initialized')
            subject.publish(SimpleNamespace(output=root),report)
            self.assertEqual(dashboard.read_text(),'{"old":true}')
            self.assertEqual(subject.read(root/'report.json')['progress']['planned'],20)


if __name__=='__main__':unittest.main()
