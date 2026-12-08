"""Coupled exploration, measured reserves, exact-command exclusion and preservation."""
import copy
import unittest

from sircus.mjlab.placement_aim_plan import (CASE_IDS,FAMILIES,SEARCH_RULE,
    remaining_entry,preservation_requests,proposal_menu,preparation_selection,
    candidate_selection,select_source_bank,measured_reserves)
from sircus.mjlab.tests.test_nearby_four_plan import request,row


def sources():
    bank=[]
    for i in range(10):
        command=request('seed-'+str(i)); command['bucket_xy_m']=[1.+i*.01,.02]
        command['values'][1]+=.003*i; command['board_heading_offset_deg']=-7.7 if i<3 else 0.
        bank.append(dict(id='seed-'+str(i),source_request=command,bucket_xy_m=command['bucket_xy_m'],
            strength='observed_miss' if i<3 else 'confirmed_3_of_3',
            observed_closest_opening_distance_m=.10+i*.01 if i<3 else None,observed_robot_contact=i==0))
    case=dict(id=CASE_IDS[0],original=request('original'),near_miss_source_ids=['seed-0','seed-1','seed-2'],
              successful_seed_source_ids=['seed-3'])
    case['original']['bucket_xy_m']=[1.1,-.1]
    return case,bank


def menu_for(case,bank):
    return proposal_menu(case,bank,[.2,-.6,.1,1.,.01],[1.,.4,.8,65.,.8])


class PlacementAimPlanTests(unittest.TestCase):
    def test_sources_keep_observed_misses_and_force_new_confirmed_winner(self):
        case,bank=sources(); before=copy.deepcopy((case,bank))
        selected=select_source_bank(case,bank)
        self.assertEqual(len(selected),7)
        self.assertEqual([s['id'] for s in selected[:4]],['seed-0','seed-1','seed-2','seed-3'])
        self.assertTrue(all(s['strength']=='confirmed_3_of_3' for s in selected[3:]))
        self.assertEqual((case,bank),before)
        case['near_miss_source_ids'][0]='seed-4'
        with self.assertRaisesRegex(ValueError,'three observed misses'):select_source_bank(case,bank)

    def test_miss_entry_is_not_positive_and_retains_trace_binding(self):
        observed=row('new-miss',False); observed['candidate_id']='new-miss'
        observed['board_first_score'].update(board_first_confirmed=True,
            closest_opening_distance_m=.1,robot_contact_steps=2)
        result=remaining_entry({'binding':{'audit':'a'*64}},request('new-miss'),[observed],miss=True)
        self.assertEqual(result['id'],'remaining-miss:new-miss')
        self.assertEqual(result['source_study_key'],'remaining')
        self.assertEqual(result['strength'],'observed_miss')
        self.assertEqual((result['repeat_captures'],result['repeat_completed']),(0,1))
        self.assertEqual(result['source_binding'],{'audit':'a'*64})
        observed['board_first_score']['route_success']=True
        with self.assertRaisesRegex(ValueError,'observed'):remaining_entry({'binding':{}},request('new-miss'),[observed],miss=True)

    def test_all_sixteen_confirmed_settings_are_preserved_as_unchanged_copies(self):
        bank=[dict(id=str(i),source_study_key='nearby',strength='confirmed_3_of_3',source_request=request(str(i))) for i in range(12)]
        bank += [dict(id='old-'+str(i),source_study_key='target',strength='confirmed_3_of_3') for i in range(3)]
        bank += [dict(id='winner',source_study_key='remaining',strength='confirmed_3_of_3',source_request=request('winner'))]
        bank += [dict(id='miss',source_study_key='remaining',strength='observed_miss')]
        selected=preservation_requests(bank)
        self.assertEqual(len(selected),16); self.assertEqual(selected[-1]['id'],'winner')
        self.assertNotIn('miss',{s['id'] for s in selected})
        selected[-1]['source_request']['values'][0]=99
        self.assertNotEqual(bank[-2]['source_request']['values'][0],99)
        with self.assertRaisesRegex(ValueError,'sixteen'):preservation_requests(bank[:-2])

    def test_every_proposal_couples_placement_and_heading(self):
        case,bank=sources(); before=copy.deepcopy((case,bank)); menu=menu_for(case,bank)
        self.assertEqual({p['search_family'] for p in menu},set(FAMILIES))
        by_id={s['id']:s for s in bank}
        for p in menu:
            delta=p['parameter_delta']; seed=by_id[p['source_bank_id']]['source_request']
            self.assertNotEqual(delta['heading_deg'],0.)
            if p['search_family']=='lateral_aim':
                self.assertTrue(delta['x_m'] or delta['y_m']); self.assertEqual(delta['height_m'],0.)
            else:
                self.assertNotEqual(delta['height_m'],0.); self.assertEqual((delta['x_m'],delta['y_m']),(0.,0.))
            self.assertNotEqual(p['board_heading_offset_deg'],seed['board_heading_offset_deg'])
            for field in ('selected_q10','prepared_connection_file','context_resolution_file'):
                self.assertNotIn(field,p)
        self.assertTrue(any(p['board_heading_offset_deg']==0 for p in menu))
        self.assertTrue(any(p['parameter_delta']['height_m']==-.08 for p in menu))
        self.assertTrue(any(p['parameter_delta']['y_m']==.08 for p in menu))
        self.assertEqual((case,bank),before)

    def test_bounds_and_duplicate_transforms_do_not_leak(self):
        case,bank=sources(); low=[.49,-.6,.3,10.,.1]; high=[.6,.4,.5,35.,.4]
        menu=proposal_menu(case,bank,low,high)
        keys=set()
        for p in menu:
            self.assertTrue(all(lo<=v<=hi for lo,v,hi in zip(low,p['values'],high)))
            key=(p['source_bank_id'],tuple(p['values']),p['board_heading_offset_deg'])
            self.assertNotIn(key,keys); keys.add(key)
        self.assertTrue(menu)

    def test_preparation_is_bounded_balanced_and_source_diverse(self):
        case,bank=sources(); menu=menu_for(case,bank)
        predictions={p['id']:{'score_m':.1} for p in menu}; wrist={p['id']:{'passed':True} for p in menu}
        selected=preparation_selection(case,bank,menu,predictions,wrist)
        self.assertEqual(len(selected),240)
        self.assertEqual(sum(p['search_family']=='lateral_aim' for p in selected),120)
        self.assertEqual(SEARCH_RULE['maximum_full_checks'],240+SEARCH_RULE['multistart_retry_limit'])
        self.assertEqual({p['source_bank_id'] for p in selected},{p['source_bank_id'] for p in menu})
        for p in selected:wrist[p['id']]['passed']=False
        second=preparation_selection(case,bank,menu,predictions,wrist)
        self.assertFalse({p['id'] for p in selected}&{p['id'] for p in second})

    def test_measurement_directed_coupled_reserves_survive_bad_forecasts(self):
        case,bank=sources(); menu=menu_for(case,bank)
        reserved=measured_reserves(menu,native=True)
        self.assertEqual(len(reserved),24)
        self.assertTrue(all(p['board_heading_offset_deg']==0 for p in reserved))
        predictions={p['id']:{'score_m':-1000. if p in reserved else 100.} for p in menu}
        wrist={p['id']:{'passed':True} for p in menu}
        checked=preparation_selection(case,bank,menu,predictions,wrist)
        self.assertTrue({r['id'] for r in reserved}<={r['id'] for r in checked})
        for p in menu:p.update(selected_q10=[.1]*6,selected_q14=[.2]*6)
        selected=candidate_selection(menu,predictions)
        self.assertEqual(len(selected),64)
        self.assertTrue({r['id'] for r in reserved}<={r['id'] for r in selected})

    def test_native_quota_excludes_old_exact_commands_but_keeps_new_joint_branch(self):
        rows=[]
        for family in FAMILIES:
            for i in range(40):
                r=request(family+str(i)); r['values'][0]+=.001*i
                if family=='height_aim':r['values'][2]+=.1
                r.update(search_family=family,source_bank_id='source-'+str(i%3)); rows.append(r)
        predictions={r['id']:{'score_m':float(i)} for i,r in enumerate(rows)}
        selected=candidate_selection(rows,predictions)
        self.assertEqual(len(selected),64)
        self.assertEqual(sum(r['search_family']=='lateral_aim' for r in selected),32)
        other=copy.deepcopy(rows[0]); other['id']='other-branch'; other['selected_q14'][0]+=.5
        predictions[other['id']]={'score_m':.1}
        result=candidate_selection([rows[0],other],predictions,previous_requests=[rows[0]])
        self.assertEqual([r['id'] for r in result],['other-branch'])

    def test_native_unused_family_quota_can_fill_from_other(self):
        rows=[]
        for i in range(80):
            r=request(str(i)); r['values'][0]+=.002*i
            r.update(search_family='height_aim',source_bank_id='one'); rows.append(r)
        predictions={r['id']:{'score_m':.1} for r in rows}
        self.assertEqual(len(candidate_selection(rows,predictions)),64)


if __name__=='__main__':unittest.main()
