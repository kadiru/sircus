import copy
import unittest
from sircus.mjlab.nearby_four_publish import compact_results, CASES


def sample():
    cases=[]
    for i,name in enumerate(CASES):
        captures=int(i==0)
        def group(n,c):return dict(requested=n,completed=n,released=n,captures=c)
        request=dict(values=[.4,-.2,.3,30.,.4],source_bank_id='teacher-1',source_distance_m=.1,
                     transfer_mode='translate',parameter_delta=dict(height_m=0.,tilt_deg=0.,gap_m=0.,heading_deg=0.))
        winners=[dict(candidate_id='shot-1',request=request,repeat_captures=3,repeat_completed=3)] if captures else []
        cases.append(dict(id=name,bucket_xy_m=[.5+i*.1,-.2],proposed=45,checked=20,admitted=8,selected=5,
            results=dict(original=group(3,0),search=group(5,captures),repeat=group(3*captures,3*captures)),
            repeated_settings=winners,confirmed_settings=winners))
    return dict(cases=cases)


class PublishTest(unittest.TestCase):
    def test_counts_initial_capture_separately_from_three_additional_repeats(self):
        results,totals=compact_results(sample())
        self.assertEqual(totals,dict(positions=4,settings_tested=20,initial_captures=1,confirmed_settings=1,
                                    recovered_positions=1,diagnostic_releases=35))
        self.assertEqual(results[0]['settings'][0]['repeat_captures'],3)
        self.assertNotIn('request',results[0]['settings'][0])

    def test_partial_or_duplicate_confirmation_cannot_publish(self):
        for mutate in (
            lambda d:d['cases'][0]['results']['repeat'].update(completed=2),
            lambda d:d['cases'][0].update(repeated_settings=[]),
            lambda d:d['cases'][0]['repeated_settings'][0].update(repeat_captures=2),
            lambda d:d['cases'][0].update(confirmed_settings=[]),
            lambda d:d['cases'][0].update(id='another-target'),
        ):
            d=sample();mutate(d)
            with self.assertRaises((ValueError,RuntimeError)):compact_results(d)

    def test_no_capture_is_not_a_confirmed_setting(self):
        d=sample();c=d['cases'][0];c['results']['repeat']['captures']=0
        c['repeated_settings'][0]['repeat_captures']=0;c['confirmed_settings']=[]
        _,totals=compact_results(d)
        self.assertEqual(totals['initial_captures'],1)
        self.assertEqual(totals['recovered_positions'],0)

if __name__=='__main__':unittest.main()
