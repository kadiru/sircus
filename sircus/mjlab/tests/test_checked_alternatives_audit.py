"""Archived alternatives cannot omit, mutate or invent checked commands."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

from sircus.mjlab import checked_alternatives_audit as audit
from sircus.mjlab.benchmark_verify import Checks, EvidenceError, digest, sha
from sircus.mjlab.sweep_worker import atomic
from sircus.mjlab.tests.test_postik_ranker_plan import fixture


class CheckedAlternativesAuditTests(unittest.TestCase):
    def test_pool_keeps_unselected_and_full_physical_fields(self):
        site=fixture(count=3,current_index=1)
        result=audit.source_pool(site,Checks())
        self.assertEqual([r['id'] for r in result],['p0-c1','p0-c0','p0-c2'])
        self.assertEqual(len(result),3)
        changed=deepcopy(result[0]);changed['arm_gripper_angle']=9.
        self.assertNotEqual(audit.physical_request(changed),audit.physical_request(result[0]))

    def test_exact_command_dedup_preserves_distinct_joint_or_proof_configuration(self):
        site=fixture()
        same=dict(deepcopy(site['plan']['neural']['admitted'][0]),id='p0-duplicate')
        site['plan']['branches']['admitted'].append(same)
        self.assertEqual(len(audit.source_pool(site,Checks())),2)
        same['selected_q14'][0]+=.1
        self.assertEqual(len(audit.source_pool(site,Checks())),3)

    def test_wrong_target_duplicate_id_or_unknown_proof_rejected(self):
        for mutate in (
            lambda s:s['plan']['neural']['admitted'][1].update(bucket_xy_m=[.8,.2]),
            lambda s:s['plan']['neural']['admitted'][1].update(id='p0-c0'),
            lambda s:s['plan']['neural']['admitted'][1].update(prepared_connection_sha256='bad'),
            lambda s:s['choice']['request'].update(arm_gripper_angle=9.),
            lambda s:s.update(status='error'),
        ):
            site=fixture();mutate(site)
            with self.assertRaises(EvidenceError):audit.source_pool(site,Checks())

    def test_all_unselected_proof_bytes_checked(self):
        site=fixture()
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            for request in site['plan']['neural']['admitted']:
                for prefix in ('context_resolution','prepared_connection'):
                    p=root/request[prefix+'_file'];atomic(p,dict(candidate=request['id']))
                    request[prefix+'_sha256']=sha(p)
            site['choice']['request']=dict(deepcopy(site['plan']['neural']['admitted'][0]),id='selected')
            audit.source_pool(site,Checks(),proof_root=root)
            atomic(root/site['plan']['neural']['admitted'][1]['prepared_connection_file'],dict(tampered=True))
            with self.assertRaises(EvidenceError):audit.source_pool(site,Checks(),proof_root=root)

    def test_targets_come_from_all_six_parent_shared_misses(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            layouts=[dict(id=f'p{i}',bucket_xy_m=[.1*i,-.2]) for i in range(8)]
            atomic(root/'layouts.json',dict(layouts=layouts))
            positions=[dict(id=l['id'],captures=dict(current=i>=6,postik=i>=6)) for i,l in enumerate(layouts)]
            atomic(root/'report.json',dict(comparison=dict(positions=positions)))
            self.assertEqual(audit.missed_layouts(root,Checks()),layouts[:6])
            positions[0]['captures']['current']=True
            atomic(root/'report.json',dict(comparison=dict(positions=positions)))
            with self.assertRaises(EvidenceError):audit.missed_layouts(root,Checks())

    def test_schedule_groups_adapters_without_dropping_repeats(self):
        sites=[fixture(count=1),fixture(count=1,mode='direct_first')]
        slots=[]
        for index,site in enumerate(sites):
            for repeat in range(3):
                identity=f'p{index}-c00-r{repeat}'
                request=dict(deepcopy(site['choice']['request']),id=identity,method='checked')
                slots.append(dict(id=identity,request=request,method='checked',source_method='current'))
        schedule=audit.expected_schedule({},slots)
        self.assertEqual([p['adapter'] for p in schedule],['reference','direct_first'])
        self.assertEqual(sum(len(p['request_ids']) for p in schedule),6)
        with self.assertRaises(ValueError):audit.expected_schedule({},slots+slots[:1])

    def alternatives(self):
        from sircus.mjlab.checked_alternatives_study import slots_for_pools
        site=fixture()
        requests=audit.source_pool(site,Checks())
        pools={'p0':dict(candidates=requests,historical_choices={m:digest(audit.physical_request(requests[0])) for m in ('current','postik')})}
        layouts=[site['layout']]
        return layouts,pools,slots_for_pools(layouts,pools)

    def test_every_command_and_repeat_must_survive(self):
        layouts,pools,slots=self.alternatives()
        audit.verify_slots(layouts,pools,slots,Checks())
        for mutate in (
            lambda s:s.pop(),
            lambda s:s.append(deepcopy(s[0])),
            lambda s:s[4]['request']['selected_q10'].__setitem__(0,9.),
            lambda s:s[4]['request'].update(prepared_connection_sha256='0'*64),
            lambda s:s[4].update(candidate_index=0),
        ):
            altered=deepcopy(slots);mutate(altered)
            with self.assertRaises(EvidenceError):audit.verify_slots(layouts,pools,altered,Checks())

    def test_independent_summary_distinguishes_selection_from_no_working_option(self):
        from sircus.mjlab.checked_alternatives_study import summarize
        layouts,pools,slots=self.alternatives()
        rows=[dict(id=s['id'],adapter_directory='native-current',board_first_score=dict(route_success=s['candidate_index']==1,invalid_physics=False)) for s in slots]
        result=audit.independent_summary(layouts,pools,slots,rows)
        self.assertEqual(result,summarize(layouts,pools,slots,rows))
        self.assertEqual(result['positions'][0]['diagnosis'],'selection_opportunity')
        self.assertEqual(result['positions'][0]['confirmed_settings'],1)
        for row in rows:row['board_first_score']['route_success']=False
        self.assertEqual(audit.independent_summary(layouts,pools,slots,rows)['positions'][0]['diagnosis'],'new_configurations_needed')
        rows[0]['board_first_score']['route_success']=True
        result=audit.independent_summary(layouts,pools,slots,rows)
        self.assertEqual(result['positions'][0]['diagnosis'],'repeatability_issue')
        self.assertEqual(result['positions'][0]['confirmed_settings'],0)
        rows[0]['board_first_score']['invalid_physics']=True
        with self.assertRaises(ValueError):audit.independent_summary(layouts,pools,slots,rows)
        with self.assertRaises(ValueError):audit.independent_summary(layouts,pools,slots,rows[1:])

    def test_preflight_receipt_binds_candidate_and_proof_bytes(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);study=root/'study';study.mkdir()
            for name in ('contract.json','candidate-pools.json','proof.json'):
                atomic(study/name,dict(name=name))
            bindings={p.name:sha(p) for p in study.iterdir()}
            atomic(study/'choices.json',dict(bindings=bindings,slots=[]))
            receipt=dict(version=audit.VERSION,stage='preflight',status='passed',frozen_before_test=True,checks_count=1,
                contract_sha256=sha(study/'contract.json'),choices_sha256=sha(study/'choices.json'),candidate_pools_sha256=sha(study/'candidate-pools.json'),
                preparation_manifest_sha256=digest(dict(bindings,**{'choices.json':sha(study/'choices.json')})))
            path=root/'preflight.json';atomic(path,receipt)
            args=SimpleNamespace(output=study,preflight_output=path)
            audit.require_preflight(args)
            atomic(study/'proof.json',dict(changed=True))
            with self.assertRaises(ValueError):audit.require_preflight(args)


if __name__=='__main__':unittest.main()
