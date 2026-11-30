"""Bounded observed-miss adjustment, family quotas and source preservation."""
import copy
import unittest

from sircus.mjlab.remaining_two_plan import (CASE_IDS,FAMILIES,SEARCH_RULE,SCORE_VERSION,
    closest_misses,nearby_entry,preservation_requests,proposal_menu,preparation_selection,
    candidate_selection,select_source_bank,measured_reserves)
from sircus.mjlab.tests.test_nearby_four_plan import request,row


def miss(identity,distance,robot=0):
    value=row(identity,False);value['candidate_id']=identity
    value['board_first_score'].update(board_first_confirmed=True,
        closest_opening_distance_m=distance,robot_contact_steps=robot)
    return value


def sources():
    bank=[]
    for i in range(10):
        command=request('seed-'+str(i));command['bucket_xy_m']=[1.+i*.01,.02]
        command['values'][1]+=.003*i;command['board_heading_offset_deg']=-7.7 if i==0 else 0.
        bank.append(dict(id='seed-'+str(i),source_request=command,bucket_xy_m=command['bucket_xy_m'],
            strength='observed_miss' if i<3 else 'confirmed_3_of_3',
            observed_closest_opening_distance_m=.11 if i<3 else None,observed_robot_contact=i!=0))
    case=dict(id=CASE_IDS[1],original=request('original'),near_miss_source_ids=['seed-0','seed-1','seed-2'])
    case['original']['bucket_xy_m']=[1.1,-.1]
    return case,bank


class RemainingTwoPlanTests(unittest.TestCase):
    def test_closest_valid_misses_reserve_arm_free_and_keep_robot_contacts(self):
        records=[miss('one',.02,2),miss('two',.03,2),miss('three',.04,2),miss('clear',.12)]
        self.assertEqual([r['id'] for r in closest_misses(records)],['one','two','clear'])
        records.append(miss('nan',float('nan')))
        records.append(miss('not-board',.001));records[-1]['board_first_score']['board_first_confirmed']=False
        self.assertEqual([r['id'] for r in closest_misses(records)],['one','two','clear'])
        records[0]['invalid_physics']=True
        self.assertEqual([r['id'] for r in closest_misses(records)],['two','three','clear'])

    def test_capture_cannot_be_used_as_miss(self):
        value=miss('capture',.01);value['board_first_score']['route_success']=True
        self.assertEqual(closest_misses([value]),[])
        with self.assertRaisesRegex(ValueError,'observed'):
            nearby_entry({'binding':{}},request('capture'),[value],miss=True)

    def test_miss_entry_never_claims_success(self):
        observed=miss('first',.11,4)
        source={'binding':{'report.json':'a'*64,'audit':'b'*64}}
        entry=nearby_entry(source,request('first'),[observed],miss=True)
        self.assertEqual((entry['strength'],entry['repeat_captures']),('observed_miss',0))
        self.assertTrue(entry['observed_robot_contact'])
        self.assertEqual(entry['observed_closest_opening_distance_m'],.11)
        observed['q14'][0]+=.1
        with self.assertRaisesRegex(ValueError,'geometry/joints'):
            nearby_entry(source,request('first'),[observed],miss=True)

    def test_all_fifteen_successes_preserved_no_miss_promoted(self):
        bank=[dict(source_study_key='nearby',strength='confirmed_3_of_3',source_request=request(str(i))) for i in range(12)]
        bank += [dict(source_study_key='target',strength='confirmed_3_of_3') for _ in range(3)]
        bank += [dict(source_study_key='nearby',strength='observed_miss')]
        selected=preservation_requests(bank)
        self.assertEqual(len(selected),15)
        selected[0]['source_request']['values'][0]=99
        self.assertNotEqual(bank[0]['source_request']['values'][0],99)
        with self.assertRaisesRegex(ValueError,'fifteen'):preservation_requests(bank[:12])

    def test_proposals_include_both_families_and_absolute_zero_heading(self):
        case,bank=sources();before=copy.deepcopy((case,bank))
        seeds=select_source_bank(case,bank)
        self.assertEqual(len(seeds),7)
        self.assertEqual(sum(s['strength']=='observed_miss' for s in seeds),3)
        menu=proposal_menu(case,bank,[.2,-.6,.1,1.,.01],[1.,.4,.8,65.,.8])
        self.assertEqual({p['search_family'] for p in menu},set(FAMILIES))
        aim=[p for p in menu if p['source_bank_id']=='seed-0' and p['search_family']=='near_miss']
        self.assertTrue(any(p['board_heading_offset_deg']==0 for p in aim))
        self.assertTrue(any(p['parameter_delta']['gap_m']==.08 for p in aim))
        placement=[p for p in menu if p['search_family']=='board_placement']
        self.assertTrue(any(p['parameter_delta']['x_m']==.08 for p in placement))
        self.assertTrue(any(p['parameter_delta']['height_m']==-.06 for p in placement))
        for p in menu:
            self.assertNotIn('selected_q10',p)
            self.assertNotIn('context_resolution_file',p)
            self.assertNotIn('prepared_connection_file',p)
        self.assertEqual((case,bank),before)

    def test_full_checks_balance_families_and_all_sources(self):
        case,bank=sources()
        menu=proposal_menu(case,bank,[.2,-.6,.1,1.,.01],[1.,.4,.8,65.,.8])
        scores={p['id']:{'score_m':.1} for p in menu}
        wrist={p['id']:{'passed':True} for p in menu}
        selected=preparation_selection(case,bank,menu,scores,wrist)
        self.assertEqual(len(selected),152)
        self.assertEqual(sum(p['search_family']=='near_miss' for p in selected),76)
        self.assertEqual(SEARCH_RULE['maximum_full_checks'],152+SEARCH_RULE['multistart_retry_limit'])
        self.assertEqual({p['source_bank_id'] for p in selected},{p['source_bank_id'] for p in menu})
        for p in selected:wrist[p['id']]['passed']=False
        second=preparation_selection(case,bank,menu,scores,wrist)
        self.assertFalse({p['id'] for p in selected}&{p['id'] for p in second})

    def test_measured_single_changes_survive_bad_forecast(self):
        case,bank=sources()
        menu=proposal_menu(case,bank,[.2,-.6,.1,1.,.01],[1.,.4,.8,65.,.8])
        reserved=measured_reserves(menu,native=True)
        clear=[r for r in reserved if r['source_bank_id']=='seed-0']
        self.assertEqual(len(clear),4)
        self.assertEqual(clear[0]['board_heading_offset_deg'],0.)
        self.assertEqual(clear[1]['parameter_delta']['gap_m'],.04)
        scores={p['id']:{'score_m':-1000. if p in reserved else 100.} for p in menu}
        wrist={p['id']:{'passed':True} for p in menu}
        checked=preparation_selection(case,bank,menu,scores,wrist)
        self.assertTrue({r['id'] for r in clear}<={r['id'] for r in checked})
        for p in menu:p.update(selected_q10=[.1]*6,selected_q14=[.2]*6)
        selected=candidate_selection(menu,scores)
        self.assertTrue({r['id'] for r in clear}<={r['id'] for r in selected})

    def test_native_selection_balances_excludes_old_and_keeps_joint_branches(self):
        rows=[]
        for family in FAMILIES:
            for i in range(24):
                r=request(family+str(i));r['values'][0]+=.001*i
                if family=='board_placement':r['values'][1]+=.1
                r.update(search_family=family,source_bank_id='source-'+str(i%3))
                rows.append(r)
        scores={r['id']:{'score_m':float(i)} for i,r in enumerate(rows)}
        selected=candidate_selection(rows,scores)
        self.assertEqual(len(selected),32)
        self.assertEqual(sum(r['search_family']=='near_miss' for r in selected),16)
        self.assertEqual({r['source_bank_id'] for r in selected},{'source-0','source-1','source-2'})
        other=copy.deepcopy(rows[0]);other['id']='other-branch';other['selected_q14'][0]+=.5
        scores[other['id']]={'score_m':.1}
        result=candidate_selection([rows[0],other],scores,previous_requests=[rows[0]])
        self.assertEqual([r['id'] for r in result],['other-branch'])

    def test_native_unused_family_quota_can_fill_from_other(self):
        rows=[]
        for i in range(40):
            r=request(str(i));r['values'][0]+=.002*i
            r.update(search_family='board_placement',source_bank_id='one')
            rows.append(r)
        scores={r['id']:{'score_m':.1} for r in rows}
        self.assertEqual(len(candidate_selection(rows,scores)),32)


if __name__=='__main__':unittest.main()
