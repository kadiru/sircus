"""Confirmed native sources add proposals without changing the frozen planner."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from sircus.mjlab import confirmed_seed_plan as plan
from sircus.mjlab.benchmark_verify import digest


def source_request(index):
    return dict(id=f'source-{index:02d}', values=[.50+index*.001, -.2, .38, 28., .3868],
        bucket_xy_m=[.8+index*.0005, -.2], board_heading_offset_deg=8., board_twist_deg=135.,
        intended_route='direct', selected_q10=[.1+index*.001]*6, selected_q14=[.2]*6,
        context_resolution_file='contexts/source.json', context_resolution_sha256='a'*64,
        prepared_connection_file='connections/source.json', prepared_connection_sha256='b'*64,
        native_prepared=True)


def observation(request, index, variant='preserve', case='source'):
    return dict(id=f"{request['id']}-{variant}-{index}", repeat=index, variant=variant,
        candidate_id=request['id'], context_id=case, values=deepcopy(request['values']),
        bucket_xy_m=deepcopy(request['bucket_xy_m']), board_heading_offset_deg=request['board_heading_offset_deg'],
        board_twist_deg=request['board_twist_deg'], q10=deepcopy(request['selected_q10']), q14=deepcopy(request['selected_q14']),
        adapter_directory='native-'+case, native_release=True, action_substituted=False, invalid_physics=False,
        board_first_score=dict(scoring_version='sircus-board-first-native-capture-v4', invalid_physics=False,
                               route_success=True, route_class='table'))


def bundle():
    seeds=[]
    for i in range(22):
        request=source_request(i)
        variant='preserve' if i<16 else 'repeat'
        rows=[observation(request, n, variant) for n in (range(3) if i<16 else range(1,4))]
        initial=None if i<16 else observation(request,0,'search')
        seeds.append(plan._normalized(request,rows,variant,initial=initial))
    binding=dict(version=plan.BINDING_VERSION,source_version=plan.SOURCE_VERSION,physics_substeps=64,
        scene_sha256='1'*64,scene_identity_sha256='2'*64,contract_fingerprint='3'*64,audit_sha256='4'*64,
        files={name:'5'*64 for name in plan.SOURCE_FILES},seeds_sha256=digest(seeds),seed_count=22,
        preserved_count=16,new_count=6)
    return seeds,binding


class BundleTests(unittest.TestCase):
    def test_normalization_preserves_literal_command_and_observed_route_separately(self):
        seeds,_=bundle();seed=seeds[0];request=source_request(0)
        self.assertEqual(seed['source_request'],request)
        self.assertEqual(seed['intended_route'],'direct')
        self.assertEqual(seed['observed_routes'],['table']*3)
        self.assertEqual(seed['seed_q10'],request['selected_q10'])
        self.assertEqual(seed['board_heading_offset_deg'],8.)
        self.assertEqual(seed['board_twist_deg'],135.)
        self.assertEqual(seed['source_scope'],'development')
        self.assertIsNone(seed['source_initial_row_id'])
        self.assertEqual(seeds[-1]['source_initial_row_id'],'source-21-search-0')

    def test_source_labels_do_not_replace_observed_capture_or_joint_equality(self):
        request=source_request(0);rows=[observation(request,i) for i in range(3)]
        for field,value in (('q10',[2.]*6),('values',[.55,-.2,.38,28.,.3868]),('invalid_physics',True)):
            broken=deepcopy(rows);broken[1][field]=value
            with self.assertRaises(ValueError):plan._normalized(request,broken,'preserve')
        broken=deepcopy(rows);broken[0]['board_first_score']['route_success']=False
        with self.assertRaises(ValueError):plan._normalized(request,broken,'preserve')
        with self.assertRaises(ValueError):plan._normalized(request,rows[:2],'preserve')

    def test_configuration_is_independent_idempotent_and_hash_bound(self):
        seeds,binding=bundle();baseline={'original':{'direct':[{'id':'old'}]},'expanded':{'table':[]}}
        before=deepcopy((baseline,seeds,binding))
        result=plan.configure(baseline,seeds,binding)
        self.assertEqual(result,plan.configure(result,seeds,binding))
        self.assertEqual(before,(baseline,seeds,binding))
        result['original']['direct'][0]['id']='new'
        self.assertEqual(baseline['original']['direct'][0]['id'],'old')
        result['confirmed_seeds'][0]['seed_q10'][0]=9.
        self.assertNotEqual(seeds[0]['seed_q10'][0],9.)
        with self.assertRaises(ValueError):plan.configure(result,seeds,binding)
        for key in plan.MENU_KEYS:
            with self.assertRaises(ValueError):plan.configure({key:'partial'},seeds,binding)

    def test_bundle_rejects_changed_geometry_even_if_list_hash_is_recomputed(self):
        seeds,binding=bundle()
        seeds[0]['seed_q14'][0]=9.;binding['seeds_sha256']=digest(seeds)
        with self.assertRaisesRegex(ValueError,'joint hint'):plan.validate_bundle(seeds,binding)
        seeds,binding=bundle();seeds[0]['source_request']['selected_q10'][0]=9.
        binding['seeds_sha256']=digest(seeds)
        with self.assertRaisesRegex(ValueError,'command changed'):plan.validate_bundle(seeds,binding)

    def test_bundle_rejects_missing_source_duplicate_ids_or_wrong_native_version(self):
        seeds,binding=bundle()
        with self.assertRaises(ValueError):plan.validate_bundle(seeds[:-1],binding)
        for field,value in (('physics_substeps',128),('new_count',5),('audit_sha256','bad')):
            with self.assertRaises(ValueError):plan.validate_bundle(seeds,dict(binding,**{field:value}))
        seeds[1]=deepcopy(seeds[0]);binding['seeds_sha256']=digest(seeds)
        with self.assertRaises(ValueError):plan.validate_bundle(seeds,binding)

    def test_source_order_round_robins_positions_and_keeps_every_setting(self):
        seeds,_=bundle()
        seeds[0]['bucket_xy_m']=seeds[1]['bucket_xy_m']=[.8,-.2]
        order=plan.source_order(seeds,[.8,-.2])
        self.assertEqual(order[0]['id'],seeds[0]['id'])
        self.assertEqual(order[-1]['id'],seeds[1]['id'])
        self.assertEqual({s['id'] for s in order},{s['id'] for s in seeds})


@unittest.skipUnless(importlib.util.find_spec('torch'),'Frozen planner dependencies need torch')
class ArchiveTests(unittest.TestCase):
    def fixture(self,root):
        from sircus.mjlab.placement_aim_study import schedule,repeat_schedule
        prepared=dict(cases=[dict(id='target',original=source_request(30),directory='native-target',
                                 candidates=[source_request(i) for i in range(16,22)])],
            preservation=[dict(id=f'preserve-{i:02d}',original=source_request(i),directory=f'native-preserve-{i:02d}')
                          for i in range(16)])
        slots=schedule(prepared)
        def observed(slot):
            result=observation(slot['request'],slot['repeat'],slot['variant'],slot['case_id'])
            result.update(id=slot['request']['id'],candidate_id=slot['candidate_id'],adapter_directory=slot['directory'])
            if slot['variant']=='original':result['board_first_score']['route_success']=False
            return result
        rows=[observed(slot) for slot in slots]
        repeats=repeat_schedule(prepared,rows);rows += [observed(slot) for slot in repeats]
        files={name:{} for name in plan.SOURCE_FILES}
        files.update({'preparation.json':prepared,'slots.json':slots,'repeat-slots.json':repeats,
            'contract.json':dict(scene={'id':'scene'},identity={'id':'identity'},fingerprint='f'*64)})
        for name,value in files.items():
            (root/name).write_text(json.dumps(value))
        (root/'rows.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
        audit=root/'audit.json';audit.write_text('{}')
        return prepared,rows,audit

    def test_builder_authenticates_discoveries_and_every_repeat_before_returning_22(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);_,_,audit=self.fixture(root)
            with patch('sircus.mjlab.placement_aim_publish.compose') as audited, \
                 patch.object(plan,'authenticate_row') as auth:
                seeds,binding=plan.build_confirmed_seeds(root,audit)
            audited.assert_called_once_with(root,audit)
            self.assertEqual(auth.call_count,72) # 16x3 preservation +6 discovery +6x3 repeats.
            self.assertEqual(len(seeds),22)
            self.assertEqual(binding['seeds_sha256'],digest(seeds))
            self.assertEqual(binding['scene_sha256'],digest({'id':'scene'}))
            self.assertEqual(sum(s['source_variant']=='preserve' for s in seeds),16)
            self.assertEqual(sum(s['source_variant']=='repeat' for s in seeds),6)

    def test_builder_rejects_missing_repeat_and_forged_held_joint(self):
        for mutate in ('missing','joints'):
            with self.subTest(mutate=mutate),tempfile.TemporaryDirectory() as folder:
                root=Path(folder);_,rows,audit=self.fixture(root)
                if mutate=='missing':rows.pop()
                else:rows[-1]['q14'][0]+=1.
                (root/'rows.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
                with patch('sircus.mjlab.placement_aim_publish.compose'),patch.object(plan,'authenticate_row'):
                    with self.assertRaises(ValueError):plan.build_confirmed_seeds(root,audit)

    def test_builder_does_not_bypass_independent_audit_or_native_packet_authentication(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);_,_,audit=self.fixture(root)
            with patch('sircus.mjlab.placement_aim_publish.compose',side_effect=ValueError('changed manifest')):
                with self.assertRaisesRegex(ValueError,'manifest'):plan.build_confirmed_seeds(root,audit)
            with patch('sircus.mjlab.placement_aim_publish.compose'), \
                 patch.object(plan,'authenticate_row',side_effect=ValueError('changed packet')):
                with self.assertRaisesRegex(ValueError,'packet'):plan.build_confirmed_seeds(root,audit)


@unittest.skipUnless(importlib.util.find_spec('torch'),'Frozen planner dependencies need torch')
class MenuTests(unittest.TestCase):
    def setUp(self):
        from sircus.mjlab import neural_shot_plan
        self.neural=neural_shot_plan
        self.seeds,self.binding=bundle()
        self.libs=plan.configure({'original':{},'expanded':{}},self.seeds,self.binding)
        self.layout=dict(id='fresh',split='test',bucket_xy_m=[.85,-.2])
        self.original=dict(id='old-choice',values=[.35,-.3,.4,30.,.3],bucket_xy_m=[.85,-.2],
            board_heading_offset_deg=0.,board_twist_deg=0.,seed_q10=[0.]*6,seed_q14=[0.]*6,intended_route='direct')

    def menu(self,originals=None):
        with patch.object(self.neural,'menu',return_value=[self.original] if originals is None else originals) as base:
            result=plan.confirmed_menu(self.layout,self.libs,{'id':'unchanged-checkpoint'})
        self.assertEqual(base.call_args.args[2],{'id':'unchanged-checkpoint'})
        self.assertFalse(any(name in base.call_args.args[1] for name in plan.MENU_KEYS))
        return result

    def test_baseline_exact_prefix_and_all_three_transfers_preserve_angles_and_hints(self):
        original=deepcopy((self.libs,self.original))
        rows=self.menu()
        self.assertEqual(rows[0],self.original)
        self.assertEqual(len(rows),67)
        self.assertEqual(rows,self.menu())
        self.assertEqual(original,(self.libs,self.original))
        self.assertEqual(len({plan.key(row) for row in rows}),len(rows))
        for row in rows[1:]:
            source=next(s for s in self.seeds if s['id']==row['training_recipe_id'])
            self.assertEqual(row['values'][2:],source['values'][2:])
            for field in ('board_heading_offset_deg','board_twist_deg','seed_q10','seed_q14','intended_route'):
                self.assertEqual(row[field],source[field])
            self.assertEqual(row['values'][:2],[source['values'][i]+row['transfer_fraction']*(self.layout['bucket_xy_m'][i]-source['bucket_xy_m'][i]) for i in (0,1)])
            for forbidden in ('selected_q10','selected_q14','source_request','context_resolution_file','prepared_connection_file','native_prepared'):
                self.assertNotIn(forbidden,row)
        self.assertEqual({row['transfer_fraction'] for row in rows[1:]},{0.,.5,1.})

    def test_overlap_with_baseline_is_not_duplicated_and_no_bounds_clipping(self):
        candidate=self.menu([])[0]
        candidate['id']='baseline-copy'
        rows=self.menu([candidate])
        self.assertEqual(sum(plan.key(row)==plan.key(candidate) for row in rows),1)
        # Full translations now request board X=1.10..1.1105 m, beyond
        # the 1.04 m bound; fixed and half-translated versions remain valid.
        self.layout['bucket_xy_m']=[1.4,-.2]
        rows=self.menu([])
        self.assertEqual(len(rows),44)
        self.assertEqual({row['transfer_fraction'] for row in rows},{0.,.5})
        for row in rows:
            self.assertTrue(all(lo<=v<=hi for v,lo,hi in zip(row['values'],plan.WIDE_BOUNDS['low'],plan.WIDE_BOUNDS['high'])))

    def test_new_proposals_keep_validation_split_and_do_not_read_query_results(self):
        self.layout['split']='validation';before=self.menu()
        self.layout.update(native_capture=False,selected_q10=[9.]*6,query_observations=[{'reward':-100}])
        after=self.menu()
        self.assertEqual(before,after)
        self.assertEqual({r['dataset_split'] for r in after[1:]},{'validation'})

    def test_explicit_version_dispatch_preserves_baseline_dispatch(self):
        with patch.object(plan,'confirmed_menu',return_value=['sentinel']) as confirmed:
            self.assertEqual(self.neural.menu(self.layout,self.libs,{}),['sentinel'])
            confirmed.assert_called_once()
        with self.assertRaises(ValueError):self.neural.menu(self.layout,{'confirmed_menu_version':'bad'}, {})
        with patch.object(self.neural,'base_proposals',return_value=[self.original]), \
             patch.object(self.neural,'collection_geometry',return_value=[]):
            baseline={'original':{'direct':[]},'expanded':{'table':[]}}
            rows=self.neural.menu(self.layout,baseline,{})
        self.assertTrue(rows[0]['id'].startswith('fresh-neural-menu-'))
        self.assertFalse(any('confirmed' in row['id'] for row in rows))


if __name__=='__main__':unittest.main()
