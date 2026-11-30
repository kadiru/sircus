import copy
import unittest
from sircus.mjlab.remaining_two_publish import compact_results, CASES


def sample():
    cases=[]; prepared=[]
    for i,name in enumerate(CASES):
        captures=int(i==0)
        request=dict(id='shot-1',values=[.4,-.2,.3,30.,.4],source_bank_id='teacher-1',source_distance_m=.1,
                     search_family='near_miss',transfer_mode='retain',board_heading_offset_deg=2.,
                     parameter_delta=dict(height_m=0.,tilt_deg=0.,gap_m=0.,heading_deg=2.))
        candidates=[request,dict(request,id='shot-2',search_family='board_placement')]
        def group(n,c):return dict(requested=n,completed=n,released=n,captures=c,invalid_physics=0)
        search=group(2,captures)
        search['rows']=[dict(candidate_id=c['id'],native_release=True,invalid_physics=False,
            board_first_score=dict(scoring_version='sircus-board-first-native-capture-v4',invalid_physics=False,
                                   route_success=bool(captures and j==0))) for j,c in enumerate(candidates)]
        winners=[dict(candidate_id='shot-1',request=request,repeat_captures=3,repeat_completed=3)] if captures else []
        cases.append(dict(id=name,bucket_xy_m=[.99+i*.1,-.05],proposed=100,checked=40,admitted=8,selected=2,
            results=dict(original=group(3,0),search=search,repeat=group(3*captures,3*captures)),
            repeated_settings=winners,confirmed_settings=winners))
        prepared.append(dict(id=name,candidates=candidates))
    return dict(cases=cases),dict(cases=prepared)


class PublishTest(unittest.TestCase):
    def test_counts_discovery_fresh_repeats_and_search_families_separately(self):
        results,totals=compact_results(*sample())
        self.assertEqual(totals,dict(positions=2,settings_tested=4,initial_captures=1,search_invalid_physics=0,confirmed_settings=1,
                                    recovered_positions=1,diagnostic_releases=13))
        self.assertEqual(results[0]['search_families']['near_miss'],dict(settings_tested=1,initial_captures=1,confirmed_settings=1))
        self.assertEqual(results[0]['search_families']['board_placement']['initial_captures'],0)
        self.assertEqual(results[0]['settings'][0]['repeat_captures'],3)
        self.assertNotIn('request',results[0]['settings'][0])

    def test_partial_or_inconsistent_confirmation_cannot_publish(self):
        for mutate in (
            lambda d:d['cases'][0]['results']['repeat'].update(completed=2),
            lambda d:d['cases'][0].update(repeated_settings=[]),
            lambda d:d['cases'][0]['repeated_settings'][0].update(repeat_captures=2),
            lambda d:d['cases'][0].update(confirmed_settings=[]),
            lambda d:d['cases'][0].update(id='another-target'),
            lambda d:d['cases'][0].update(checked=161),
            lambda d:d['cases'][0]['results']['search'].update(invalid_physics=1),
            lambda d:d['cases'][0]['results']['repeat'].update(invalid_physics=1),
            lambda d:d['cases'][0]['repeated_settings'][0]['request'].update(board_heading_offset_deg=float('nan')),
            lambda d:d['cases'][0]['repeated_settings'][0]['request'].update(source_distance_m=-1),
            lambda d:d['cases'][0]['results']['search']['rows'][0].update(candidate_id='shot-2'),
            lambda d:d['cases'][0]['results']['search']['rows'][0]['board_first_score'].update(route_success=False),
        ):
            d,p=sample();mutate(d)
            with self.assertRaises((ValueError,RuntimeError)):compact_results(d,p)

    def test_changed_or_unknown_family_cannot_publish(self):
        d,p=sample();p['cases'][0]['candidates']=copy.deepcopy(p['cases'][0]['candidates'])
        p['cases'][0]['candidates'][0]['search_family']='board_placement'
        with self.assertRaises((ValueError,RuntimeError)):compact_results(d,p)
        d,p=sample();p['cases'][0]['candidates'][0]['search_family']='another-family'
        with self.assertRaises((ValueError,RuntimeError)):compact_results(d,p)

    def test_invalid_simulation_stays_in_drop_denominator_without_becoming_capture(self):
        d,p=sample();case=d['cases'][1]
        case['results']['search']['invalid_physics']=1
        case['results']['search']['rows'][0]['board_first_score']['invalid_physics']=True
        result,totals=compact_results(d,p)
        self.assertEqual(result[1]['results']['search']['released'],2)
        self.assertEqual(result[1]['results']['search']['captures'],0)
        self.assertEqual(totals['settings_tested'],4)
        self.assertEqual(totals['search_invalid_physics'],1)
        self.assertEqual(totals['initial_captures'],1)

    def test_failed_confirmation_is_not_a_recovered_position(self):
        d,p=sample();c=d['cases'][0];c['results']['repeat']['captures']=0
        c['repeated_settings'][0]['repeat_captures']=0;c['confirmed_settings']=[]
        _,totals=compact_results(d,p)
        self.assertEqual(totals['initial_captures'],1)
        self.assertEqual(totals['recovered_positions'],0)

if __name__=='__main__':unittest.main()
