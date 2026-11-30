"""Adversarial independent source, selection and confirmation accounting."""
import copy
import unittest

from sircus.mjlab.benchmark_verify import Checks
from sircus.mjlab.nearby_four_audit import (qualified,all_slots,verify_slots,eligible_repeats,
    independent_candidates,selected_seeds,independent_summary)
from sircus.mjlab.nearby_four_plan import candidate_selection,select_source_bank
from sircus.mjlab.nearby_four_study import schedule,repeat_schedule,summarize


def request(identity='candidate',joint=0.):
    return dict(id=identity,context_id='postik-test-17',values=[.5,.0,.3,25.,.4],bucket_xy_m=[.7,.1],
        board_heading_offset_deg=0.,board_twist_deg=0.,selected_q10=[0.]*6,selected_q14=[joint]*6,
        prepared_connection_file='proof.json',prepared_connection_sha256='abc',
        context_resolution_file='context.json',context_resolution_sha256='def',
        delta_index=0,source_bank_id='seed',source_strength='single_capture',source_distance_m=.01,
        transfer_mode='retain')


def plan():
    case=dict(id='postik-test-17',directory='native-17',original=request('old'),candidates=[request()],
        proposals=[request()],records=[{}],admitted=[request()],nearest_seed_distance_m=.01,
        source_counts={'seed':1},predictions={'candidate':{'score_m':.1}})
    keep=dict(id='preserve-00',directory='native-preserve-00',original=request('keep'))
    return dict(cases=[case],preservation=[keep])


def row(identity='candidate-search-0',*,variant='search',repeat=0,success=True,route='robot_assisted',**kwargs):
    result=dict(id=identity,candidate_id='candidate',context_id='postik-test-17',variant=variant,repeat=repeat,
        native_release=True,invalid_physics=False,route_success=False,shot_route=None,
        board_first_score=dict(scoring_version='sircus-board-first-native-capture-v4',invalid_physics=False,
            route_success=success,route_class=route if success else 'not_captured',robot_contact_steps=2,
            table_assisted_capture=route in ('table_assisted','mixed_assisted')))
    result.update(kwargs);return result


class AuditTests(unittest.TestCase):
    def test_v4_robot_and_table_capture_not_legacy_rejected(self):
        for route in ('direct','table_assisted','robot_assisted','mixed_assisted','other_assisted'):
            self.assertTrue(qualified(row(route=route)))
        self.assertFalse(qualified(row(success=False)))
        for key in ('native_release','invalid_physics'):
            self.assertFalse(qualified(row(**{key:key=='invalid_physics'})))
        wrong=row();wrong['board_first_score']['scoring_version']='historical'
        self.assertFalse(qualified(wrong))
        wrong=row();wrong['board_first_score']['invalid_physics']=True
        self.assertFalse(qualified(wrong))

    def test_full_original_search_preservation_schedule_independent(self):
        p=plan();expected=all_slots(p)
        self.assertEqual(schedule(p),expected)
        self.assertEqual(len(expected),7)
        verify_slots(p,expected,Checks())
        for bad in (expected[:-1],expected+[expected[0]],list(reversed(expected))):
            with self.assertRaises(ValueError):verify_slots(p,bad,Checks())
        bad=copy.deepcopy(expected);bad[-1]['request']['values'][4]+=.02
        with self.assertRaises(ValueError):verify_slots(p,bad,Checks())

    def test_every_robot_assisted_capture_requires_three_fresh_repeats(self):
        p=plan();search=row();confirm=[row(f'repeat-{i}',variant='repeat',repeat=i) for i in (1,2,3)]
        eligible=eligible_repeats(p,[search]+confirm,Checks())
        self.assertEqual(eligible,{'candidate'})
        self.assertEqual(repeat_schedule(p,[search]),all_slots(p,confirmations=True,eligible=eligible))
        for bad in ([search]+confirm[:2],[search]+confirm+[confirm[0]], [row(success=False)]+confirm):
            with self.assertRaises(ValueError):eligible_repeats(p,bad,Checks())

    def test_search_observation_cannot_be_substituted_for_confirmation(self):
        p=plan();slots=all_slots(p,confirmations=True,eligible={'candidate'})
        bad=copy.deepcopy(slots);bad[0]['request']['variant']='search';bad[0]['request']['repeat']=0
        with self.assertRaises(ValueError):verify_slots(p,bad,Checks(),confirmations=True,eligible={'candidate'})

    def test_distinct_elbow_branches_survive_candidate_deduplication(self):
        a,b=request('a',0.),request('b',.2)
        predictions={r['id']:{'score_m':.1} for r in (a,b)}
        selected=independent_candidates([a,b],predictions)
        self.assertEqual(selected,candidate_selection([a,b],predictions))
        self.assertEqual(len(selected),2)
        duplicate=dict(a,id='duplicate');predictions['duplicate']={'score_m':.09}
        self.assertEqual(len(independent_candidates([a,b,duplicate],predictions)),2)

    def test_nearby_reservation_keeps_confirmed_teachers_and_caps_eight(self):
        p=plan()['cases'][0]
        bank=[dict(id=f's{i}',bucket_xy_m=[.7+i*.01,.1],strength='confirmed_3_of_3' if i>=9 else 'single_capture') for i in range(12)]
        own=selected_seeds(p,bank)
        self.assertEqual(own,select_source_bank(p,bank))
        self.assertEqual(len(own),8)
        self.assertEqual(sum(r['strength']=='confirmed_3_of_3' for r in own),3)

    def test_case_summary_includes_robot_capture_and_failed_repeat(self):
        p=plan();rows=[row('original-'+str(i),variant='original',repeat=i,success=False) for i in range(3)]
        rows+=[row()]+[row('repeat-'+str(i),variant='repeat',repeat=i,success=i!=2) for i in (1,2,3)]
        result=independent_summary(p,rows)
        self.assertEqual(result,summarize(p,rows))
        self.assertEqual(result[0]['results']['search']['captures'],1)
        self.assertEqual(result[0]['repeated_settings'][0]['repeat_captures'],2)
        self.assertEqual(result[0]['confirmed_settings'],[])


if __name__=='__main__':unittest.main()
