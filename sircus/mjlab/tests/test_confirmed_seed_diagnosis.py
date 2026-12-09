"""Saved-diagnosis checks; no simulator, network or GPU required."""
import unittest

import numpy as np

from sircus.mjlab.confirmed_seed_diagnosis import discordant_ids, sampled_replay, selection_comparison


class ConfirmedSeedDiagnosisTests(unittest.TestCase):
    def comparison(self):
        rows=[]
        for i in range(50):
            rows.append(dict(id=f"case-{i:02d}", captures=dict(current=i<41,expanded=i<36 or i>=47)))
        return dict(comparison=dict(positions=rows,paired=dict(both=36,current_only=5,expanded_only=3,neither=6)))

    def test_all_discordant_positions_selected_not_handpicked(self):
        self.assertEqual(discordant_ids(self.comparison()),
                         [f"case-{i:02d}" for i in (36,37,38,39,40,47,48,49)])

    def test_duplicate_target_and_changed_pair_count_rejected(self):
        d=self.comparison();d['comparison']['positions'][1]['id']='case-00'
        with self.assertRaises(ValueError):discordant_ids(d)
        d=self.comparison();d['comparison']['paired']['current_only']=4
        with self.assertRaises(ValueError):discordant_ids(d)

    def test_truthy_nonboolean_outcome_rejected(self):
        d=self.comparison();d['comparison']['positions'][0]['captures']['current']=1
        with self.assertRaises(ValueError):discordant_ids(d)

    def test_replay_preserves_exact_samples_and_required_ticks(self):
        t=np.arange(2000)*.001;p=np.column_stack((t,t*t,t*3))
        r=sampled_replay(t,p,[dict(start_tick=777,end_tick=789)],dict(whole_ball_entry_time_s=.899,capture_time_s=1.899))
        ticks=r['native_ticks']
        self.assertLessEqual(len(ticks),240)
        for i in (0,777,789,899,1899,1999):self.assertIn(i,ticks)
        np.testing.assert_array_equal(np.asarray(r['position_m']),p[ticks])
        np.testing.assert_array_equal(np.asarray(r['time_s']),t[ticks])
        self.assertFalse(r['interpolation']);self.assertEqual(r['physics_steps_added'],0)

    def test_bad_native_clock_and_overflow_rejected(self):
        t=np.arange(5)*.1;p=np.zeros((5,3))
        with self.assertRaises(ValueError):sampled_replay(t[::-1],p,[],{})
        with self.assertRaises(ValueError):sampled_replay(t,p,[dict(start_tick=1,end_tick=2)],{},limit=2)
        p[0,0]=np.nan
        with self.assertRaises(ValueError):sampled_replay(t,p,[],{})

    def test_baseline_candidate_available_but_not_checked(self):
        expanded=dict(ranked_proposal_ids=['new','old'],completed_proposal_ids=['new'],
                      plan=dict(neural=dict(proposals=[dict(id='new')])),return_reason='early_good_shot')
        methods=dict(current=dict(selection=dict(proposal_id='old')))
        d=selection_comparison({},expanded,methods)
        self.assertTrue(d['present_in_expanded_menu']);self.assertFalse(d['checked_by_expanded'])
        self.assertFalse(d['present_in_expanded_prepared_stage'])
        self.assertEqual(d['rank_in_expanded'],2)
        self.assertIn('without checking that candidate',d['facts'][0])
        self.assertIn('does not prove',d['scope'])

    def test_checked_is_not_claimed_to_be_the_same_ik_solution(self):
        expanded=dict(ranked_proposal_ids=['old'],completed_proposal_ids=['old'],
                      plan=dict(neural=dict(proposals=[dict(id='old')])),return_reason='completed')
        d=selection_comparison({},expanded,dict(current=dict(selection=dict(proposal_id='old'))))
        self.assertTrue(d['checked_by_expanded']);self.assertIn('IK branches can also differ',d['facts'][0])


if __name__=='__main__':unittest.main()
