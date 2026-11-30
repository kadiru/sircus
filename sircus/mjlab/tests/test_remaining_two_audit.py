"""Adversarial checks for observed near misses and fresh capture confirmations."""
import copy
import unittest

from sircus.mjlab.benchmark_verify import Checks
from sircus.mjlab.remaining_two_audit import (qualified, all_slots, verify_slots,
    eligible_repeats, closest_misses, independent_summary, selected_seeds, verify_proposals,
    independent_order, independent_candidates)


def request(identity='candidate'):
    return dict(id=identity,context_id='postik-test-32',values=[.5,.0,.3,25.,.4],bucket_xy_m=[.99,-.046],
        board_heading_offset_deg=0.,board_twist_deg=0.,selected_q10=[0.]*6,selected_q14=[0.]*6,
        prepared_connection_file='proof.json',prepared_connection_sha256='abc',
        context_resolution_file='context.json',context_resolution_sha256='def')


def plan():
    case=dict(id='postik-test-32',directory='native-32',original=request('old'),candidates=[request()],
        proposals=[request()],records=[{}],admitted=[request()],nearest_seed_distance_m=.01,
        source_counts={'seed':1},predictions={'candidate':{'score_m':.1}})
    preserved=[dict(id=f'preserve-{i:02d}',directory=f'native-preserve-{i:02d}',original=request(f'keep-{i}')) for i in range(15)]
    return dict(cases=[case],preservation=preserved)


def row(identity='candidate-search-0',variant='search',repeat=0,success=True,distance=.1,robot=1):
    return dict(id=identity,candidate_id='candidate',context_id='postik-test-32',variant=variant,repeat=repeat,
        native_release=True,invalid_physics=False,
        board_first_score=dict(scoring_version='sircus-board-first-native-capture-v4',invalid_physics=False,
            route_success=success,board_first_confirmed=True,route_class='robot_assisted' if success else 'not_captured',
            robot_contact_steps=robot,table_assisted_capture=False,closest_opening_distance_m=distance))


def source_fixture():
    bank=[]
    for i in range(7):
        req=request(f'source-{i}');req['bucket_xy_m']=[.99+i*.01,-.046]
        req['board_heading_offset_deg']=-7.701
        bank.append(dict(id=f'seed-{i}',source_request=req,bucket_xy_m=req['bucket_xy_m'],
            strength='observed_miss' if i<3 else 'confirmed_3_of_3',
            observed_closest_opening_distance_m=.11 if i<3 else None,
            observed_robot_contact=i!=0 if i<3 else None))
    c=plan()['cases'][0];c['near_miss_source_ids']=['seed-0','seed-1','seed-2']
    c['bounds']={'low':[.2,-.6,.12,8.,.05],'high':[1.04,.35,.60,60.,.65]}
    return c,bank


class RemainingAuditTests(unittest.TestCase):
    def test_nearest_misses_reserve_valid_arm_free_case(self):
        near=row('near',success=False,distance=.08,robot=2)
        middle=row('middle',success=False,distance=.09,robot=2)
        clear=row('clear',success=False,distance=.2,robot=0)
        self.assertEqual([r['id'] for r in closest_misses([middle,near,clear],2)],['near','clear'])
        for change in ('invalid','not_board','captured','missing_metric','not_released'):
            altered=copy.deepcopy(clear)
            if change=='invalid':altered['board_first_score']['invalid_physics']=True
            elif change=='not_board':altered['board_first_score']['board_first_confirmed']=False
            elif change=='captured':altered['board_first_score']['route_success']=True
            elif change=='missing_metric':altered['board_first_score']['closest_opening_distance_m']=None
            else:altered['native_release']=False
            self.assertEqual(closest_misses([altered]),[])

    def test_metric_nan_cannot_be_a_near_miss(self):
        for metric in (float('nan'),float('inf'),True,'0.01',None):
            self.assertEqual(closest_misses([row(success=False,distance=metric)]),[])

    def test_new_schedule_preserves_all_fifteen_successes_three_times(self):
        p=plan();slots=all_slots(p)
        self.assertEqual(len(slots),3+1+45)
        verify_slots(p,slots,Checks())
        self.assertEqual(sum(s['variant']=='preserve' for s in slots),45)
        for bad in (slots[:-1],slots+[slots[0]],list(reversed(slots))):
            with self.assertRaises(ValueError):verify_slots(p,bad,Checks())
        bad=copy.deepcopy(slots);bad[-1]['request']['selected_q14'][2]+=.01
        with self.assertRaises(ValueError):verify_slots(p,bad,Checks())

    def test_robot_assisted_capture_still_gets_three_fresh_repeats(self):
        p=plan();search=row();repeats=[row(f'r{i}',variant='repeat',repeat=i) for i in (1,2,3)]
        self.assertTrue(qualified(search))
        self.assertEqual(eligible_repeats(p,[search]+repeats,Checks()),{'candidate'})
        for bad in ([search]+repeats[:2],[search]+repeats+[repeats[0]],[row(success=False)]+repeats):
            with self.assertRaises(ValueError):eligible_repeats(p,bad,Checks())

    def test_search_drop_not_one_of_fresh_confirmations(self):
        p=plan();slots=all_slots(p,confirmations=True,eligible={'candidate'})
        bad=copy.deepcopy(slots);bad[0]['request']['repeat']=0
        with self.assertRaises(ValueError):verify_slots(p,bad,Checks(),confirmations=True,eligible={'candidate'})

    def test_failed_confirmation_is_not_a_confirmed_recipe(self):
        p=plan();rows=[row('original-'+str(i),variant='original',repeat=i,success=False) for i in range(3)]
        rows+=[row()]+[row(f'repeat-{i}',variant='repeat',repeat=i,success=i!=2) for i in (1,2,3)]
        result=independent_summary(p,rows)[0]
        self.assertEqual(result['results']['search']['captures'],1)
        self.assertEqual(result['repeated_settings'][0]['repeat_captures'],2)
        self.assertEqual(result['confirmed_settings'],[])

    def test_proposal_audit_catches_changed_geometry_seed_and_provenance(self):
        from sircus.mjlab.remaining_two_plan import proposal_menu
        case,bank=source_fixture()
        case['proposals']=proposal_menu(case,bank,case['bounds']['low'],case['bounds']['high'])
        verify_proposals(case,selected_seeds(case,bank),Checks())
        for field in ('values','seed_q14','source_bank_id','source_observed_robot_contact'):
            bad=copy.deepcopy(case)
            if field in ('values','seed_q14'):bad['proposals'][0][field][0]+=.01
            elif field=='source_bank_id':bad['proposals'][0][field]='unobserved'
            else:bad['proposals'][0][field]=not bad['proposals'][0][field]
            with self.assertRaises(ValueError):verify_proposals(bad,selected_seeds(case,bank),Checks())
        bad=copy.deepcopy(case);bad['proposals']=bad['proposals'][:-1]
        with self.assertRaises(ValueError):verify_proposals(bad,selected_seeds(case,bank),Checks())

    def test_independent_preparation_order_matches_frozen_balanced_rule(self):
        from sircus.mjlab.remaining_two_plan import proposal_menu,preparation_selection
        case,bank=source_fixture()
        case['proposals']=proposal_menu(case,bank,case['bounds']['low'],case['bounds']['high'])
        case['nominal_predictions']={r['id']:{'score_m':.1-(i%17)*.01} for i,r in enumerate(case['proposals'])}
        case['wrist_reach']={r['id']:{'passed':i%11!=0} for i,r in enumerate(case['proposals'])}
        expected=preparation_selection(case,bank,case['proposals'],case['nominal_predictions'],case['wrist_reach'])
        actual=independent_order(case,selected_seeds(case,bank))
        self.assertEqual(actual,[r['id'] for r in expected])
        self.assertEqual(len(actual),152)
        self.assertEqual(sum(r['search_family']=='near_miss' for r in expected),76)
        # Explicit measured corrections survive even with a poor forecast.
        first=[r for r in expected[:42] if r['search_family']=='near_miss']
        self.assertTrue(any(abs(r['board_heading_offset_deg'])<1e-10 for r in first))

    def test_balanced_selection_keeps_both_families_and_joint_branches(self):
        from sircus.mjlab.remaining_two_plan import candidate_selection
        rows=[]
        for family in ('near_miss','board_placement'):
            for i in range(5):
                r=request(f'{family}-{i}');r.update(search_family=family,source_bank_id=f's{i%3}')
                r['selected_q14'][0]=i*.1;r['values'][0]+=0.01*(i//2)+(0.1 if family=='board_placement' else 0.)
                rows.append(r)
        predictions={r['id']:{'score_m':.1-i*.01} for i,r in enumerate(rows)}
        actual=independent_candidates(rows,predictions,8)
        self.assertEqual(actual,candidate_selection(rows,predictions,8))
        self.assertEqual(sum(r['search_family']=='near_miss' for r in actual),4)
        self.assertGreaterEqual(len({tuple(r['selected_q14']) for r in actual}),4)



if __name__=='__main__':unittest.main()
