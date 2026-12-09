"""Mock provenance, fallback and single-use bridge tests; no native/GPU work."""
from concurrent.futures import ThreadPoolExecutor
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from sircus.mjlab import interactive_revised_planner as live
from sircus.mjlab.benchmark_verify import digest,sha
from sircus.mjlab.interactive_physics import _PreparedShot
try:
    # Some proof helpers import Torch lazily, even though this study module
    # itself is importable without it. Detect the actual optional dependency.
    import torch
    from sircus.mjlab import revised_rule_study as study
except ModuleNotFoundError as error:
    if error.name!='torch':raise
    HAVE_STUDY_RUNTIME=False
else:HAVE_STUDY_RUNTIME=True


class FakeRanker:
    def __init__(self,source='expanded',error=False):self.source=source;self.error=error
    def select(self,current,expanded):
        if self.error:raise RuntimeError('prediction failed')
        originals=dict(current=current,expanded=expanded)
        return dict(selected=self.source,request=copy.deepcopy(originals[self.source]),reason='frozen-test-rule',
                    predictions={name:{'supported':True} for name in originals})


@unittest.skipUnless(HAVE_STUDY_RUNTIME,'Study bridge imports require CPU Torch')
class RevisedInputsTests(unittest.TestCase):
    def fixture(self,root):
        archive=root/'archive';source=root/'source';archive.mkdir();source.mkdir()
        (source/'native.py').write_text('native source unchanged\n')
        report=dict(status='completed',native_completed=True,comparison={'current':40,'revised':43})
        contract=dict(version='sircus-revised-rule-comparison-v1',methods=['current','revised'],
            physics_substeps=64,planning_budget_s=30.,scoring_version='sircus-board-first-native-capture-v4',
            revised_rule=study.rule_description(),selection_protocol=study.selection_description(),
            source_sha256={'native.py':sha(source/'native.py')},frozen_inputs={})
        contract['fingerprint']=digest(contract)
        (archive/'contract.json').write_text(json.dumps(contract))
        manifest={'contract.json':sha(archive/'contract.json')}
        (archive/'evidence-manifest.json').write_text(json.dumps(manifest))
        report['evidence_manifest_sha256']=sha(archive/'evidence-manifest.json')
        (archive/'report.json').write_text(json.dumps(report))
        audit=dict(status='passed',stage='audit',version='sircus-revised-rule-independent-audit-v1',
            comparison=report['comparison'],report_sha256=sha(archive/'report.json'),
            contract_sha256=sha(archive/'contract.json'),evidence_manifest_sha256=sha(archive/'evidence-manifest.json'))
        audit_path=root/'audit.json';audit_path.write_text(json.dumps(audit))
        pins={n:sha(audit_path if n=='audit' else archive/n) for n in live.PUBLISHED}
        return archive,audit_path,source,pins

    def test_published_evidence_and_every_frozen_module_must_match(self):
        with TemporaryDirectory() as tmp:
            archive,audit,source,pins=self.fixture(Path(tmp))
            with patch.object(live,'PUBLISHED',pins),patch('sircus.mjlab.corrected_grid.source_manifest',return_value={'new.py':'hash'}):
                contract,binding=live.verify_comparison(archive,audit,source)
                self.assertTrue(binding['verified_revised_comparison'])
                self.assertEqual(binding['computational_source_sha256'],digest({'new.py':'hash'}))
                (source/'native.py').write_text('changed')
                with self.assertRaisesRegex(ValueError,'computational source changed'):
                    live.verify_comparison(archive,audit,source)
                (archive/'report.json').write_text('{}')
                with self.assertRaisesRegex(ValueError,'Published revised comparison changed'):
                    live.verify_comparison(archive,audit,source)

    def test_nested_proof_copy_detects_missing_corrupt_and_conflicting_dependencies(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'source';source.mkdir()
            (source/'leaf.json').write_text('{}')
            (source/'context.json').write_text('{}')
            (source/'connection.json').write_text(json.dumps({'nested':{'fallback':{'file':'leaf.json','sha256':sha(source/'leaf.json')}}}))
            request={stem+'_file':name for stem,name in [('context_resolution','context.json'),('prepared_connection','connection.json')]}
            request.update({stem+'_sha256':sha(source/request[stem+'_file']) for stem in ('context_resolution','prepared_connection')})
            proof=live.copy_proof_closure(source,root/'target',request)
            self.assertEqual(set(proof),{'leaf.json','context.json','connection.json'})
            self.assertEqual((root/'target/leaf.json').read_bytes(),(source/'leaf.json').read_bytes())
            (source/'leaf.json').write_text('{"changed":true}')
            with self.assertRaisesRegex(ValueError,'Prepared proof changed'):
                live.copy_proof_closure(source,root/'corrupt',request)
            (source/'leaf.json').unlink()
            with self.assertRaises(FileNotFoundError):live.copy_proof_closure(source,root/'missing',request)
            request['prepared_connection_file']='../escape.json'
            with self.assertRaises(ValueError):live.copy_proof_closure(source,root/'escape',request)

    def test_frozen_selection_and_exception_fallback_never_mutate_current(self):
        current={'id':'a','context_id':'position','bucket_xy_m':[.5,-.3]}
        expanded={**current,'id':'b'};originals=dict(current=current,expanded=expanded)
        original_copy=copy.deepcopy(originals)
        with patch('sircus.mjlab.postik_ranker_plan._request_proofs'):
            result=live.select_with_fallback(originals,FakeRanker())
            self.assertEqual(result['request'],expanded)
            result=live.select_with_fallback(originals,FakeRanker(error=True))
            self.assertEqual(result['request'],current)
            self.assertEqual(result['reason'],'selection_error_current_fallback')
            result=live.select_with_fallback(dict(current=current,expanded=None),FakeRanker(),{'expanded':{'type':'RuntimeError'}})
            self.assertEqual(result['reason'],'expanded_error_current_fallback')
            self.assertEqual(original_copy,originals)
        with patch('sircus.mjlab.postik_ranker_plan._request_proofs',side_effect=ValueError('corrupt current')):
            with self.assertRaisesRegex(ValueError,'corrupt current'):
                live.select_with_fallback(originals,FakeRanker(error=True))

    def test_no_checked_commands_does_not_create_a_drop(self):
        result=live.select_with_fallback(dict(current=None,expanded=None),FakeRanker())
        self.assertIsNone(result['request']);self.assertIsNone(result['selected'])


class FakeLane:
    def __init__(self,name,error=False):
        self.name=name;self.error=error;self.calls=[];self.closed=False
        self.worker=SimpleNamespace(close=lambda:None)
    def plan(self,layout):
        self.calls.append(layout)
        if self.error:raise RuntimeError('lane failed')
        request=dict(id=layout['id']+'-'+self.name,context_id=layout['id'],bucket_xy_m=layout['bucket_xy_m'],values=[.4,-.2,.3,30,.2])
        return dict(status='completed',choice=dict(request=request,candidate_pool='base',intended_route='direct',prediction={'score_m':.01}),
                    plan={'base':dict(proposals=[request],admitted=[request])},worker_reused=len(self.calls)>1)
    def close(self):self.closed=True


@unittest.skipUnless(HAVE_STUDY_RUNTIME,'Study bridge imports require CPU Torch')
class RevisedRequestTests(unittest.TestCase):
    def fixture(self,root,mode='revised',expanded_error=False):
        planner=live.RevisedPhysicsPlanner.__new__(live.RevisedPhysicsPlanner)
        planner.mode=mode;planner._directory=root;planner.provenance={'scoring_version':'v4'}
        planner._closed=False;planner._plan_lock=threading.Lock();planner._placement_block=lambda xy:None
        planner._engine=None;planner._lanes={'current':FakeLane('current')}
        if mode=='revised':planner._lanes['expanded']=FakeLane('expanded',expanded_error)
        planner._lane_dirs={name:root/('lane-'+name) for name in planner._lanes}
        planner._pool=ThreadPoolExecutor(max_workers=len(planner._lanes));planner._revised_ranker=FakeRanker()
        return planner

    def plan(self,planner):
        with patch('sircus.mjlab.postik_ranker_plan._request_proofs'),patch.object(live,'copy_proof_closure',return_value={'proof.json':'hash'}),patch.object(live,'_configuration',return_value={'shown':'exact'}):
            return planner.plan([.6,-.4])

    def test_parallel_selection_and_native_request_are_exact_and_fresh_at_same_xy(self):
        with TemporaryDirectory() as tmp:
            planner=self.fixture(Path(tmp))
            try:
                preview,prepared=self.plan(planner)
                selection=json.loads((prepared.directory/'selection.json').read_text())
                request=json.loads((prepared.directory/'request.json').read_text())
                self.assertEqual(request,selection['originals']['expanded'])
                self.assertEqual(prepared.request_sha256,sha(prepared.directory/'request.json'))
                self.assertEqual(preview['selection']['source'],'expanded')
                self.assertEqual(preview['timing']['parallel_lanes'],2)
                self.assertFalse(preview['timing']['shared_current_lane'])
                _,again=self.plan(planner)
                self.assertNotEqual(again.directory,prepared.directory)
                self.assertEqual(len(planner._lanes['current'].calls),2)
            finally:planner.close()
            self.assertTrue(all(lane.closed for lane in planner._lanes.values()))

    def test_expanded_exception_keeps_current_and_hybrid_does_not_search_expanded(self):
        with TemporaryDirectory() as tmp:
            for mode,error in [('revised',True),('hybrid',False)]:
                planner=self.fixture(Path(tmp)/mode,mode,error)
                try:
                    preview,prepared=self.plan(planner)
                    self.assertEqual(preview['selection']['source'],'current')
                    self.assertEqual(preview['timing']['parallel_lanes'],2 if mode=='revised' else 1)
                    receipt=json.loads((prepared.directory/'selection.json').read_text())
                    self.assertEqual(json.loads((prepared.directory/'request.json').read_text()),receipt['originals']['current'])
                    if error:self.assertEqual(preview['selection']['reason'],'expanded_error_current_fallback')
                finally:planner.close()

    def test_invalid_coordinates_and_closed_planner_never_start_lanes(self):
        with TemporaryDirectory() as tmp:
            planner=self.fixture(Path(tmp))
            try:
                for value in ([float('nan'),0],[True,0],[1],None):
                    with self.assertRaises(ValueError):planner.plan(value)
                self.assertFalse(planner._lanes['current'].calls)
            finally:planner.close()
            with self.assertRaisesRegex(RuntimeError,'closed'):planner.plan([.6,-.4])


class DropTests(unittest.TestCase):
    def test_prepared_drop_is_single_use_even_if_worker_start_fails(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);directory=root/'request';directory.mkdir()
            planner=live.BoardFirstDrop();planner._directory=root
            prepared=_PreparedShot(directory,'request-hash',{})
            with patch.object(live.multiprocessing,'get_context',side_effect=RuntimeError('start failed')):
                with self.assertRaisesRegex(RuntimeError,'start failed'):planner.drop(prepared)
                with self.assertRaises(FileExistsError):planner.drop(prepared)
            self.assertEqual((directory/'drop-started').read_text(),'request-hash\n')
            with self.assertRaises(ValueError):planner.drop(_PreparedShot(root.parent/'foreign','hash',{}))

    @unittest.skipUnless(HAVE_STUDY_RUNTIME,'Study bridge imports require CPU Torch')
    def test_v4_result_accepts_later_robot_contact_without_old_route_whitelist(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);native=root/'native-heading';native.mkdir()
            np.savez(native/'trace.npz',record_ids=np.array(['one']))
            row=dict(id='one',native_cache_file='trace.npz',native_cache_sha256=sha(native/'trace.npz'))
            (root/'measurement.json').write_text(json.dumps(dict(row=row,request_sha256='request',timing={})))
            old_result=dict(capture=False,outcome='arm_assisted_capture',retention_s=1.,scoring_version='old',
                scalar_score_audit_passed=True,native_cache_sha256=row['native_cache_sha256'],native_release_id='one')
            def score(scene,calibration,rows,arrays):
                rows[0].update(board_first_scalar_audit_passed=True,board_first_score=dict(route_success=True,
                    invalid_physics=False,route_class='robot_assisted',max_retention_s=1.,scoring_version='sircus-board-first-native-capture-v4'))
            with patch.object(live,'_hybrid_native_drop',return_value=old_result),patch.object(study,'attach_native_scores',side_effect=score):
                result=live._v4_native_drop({'ref':{'scene':{}},'calibration':{'score_config':{}}},{},root,'request',None,1,lambda e:None)
            self.assertTrue(result['capture']);self.assertEqual(result['outcome'],'robot_assisted')
            saved=json.loads((root/'measurement.json').read_text())
            self.assertTrue(saved['row']['board_first_scalar_audit_passed'])
            self.assertEqual(saved['row']['board_first_score']['scoring_version'],result['scoring_version'])


if __name__=='__main__':unittest.main()
