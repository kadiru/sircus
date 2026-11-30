"""New-settings accounting, unchanged controls and version-4 repeat eligibility."""
import copy
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from sircus.mjlab.benchmark_verify import sha
from sircus.mjlab.sweep_worker import atomic
from sircus.mjlab.remaining_two_plan import CASE_IDS, SCORE_VERSION
from sircus.mjlab.remaining_two_study import (
    make_slot, physical_setting, preservation_summary, repeat_schedule,
    schedule, summarize, verify_preflight,
)


def request(identity):
    return dict(id=identity,context_id=identity,bucket_xy_m=[1.,.1],values=[.6,0.,.35,28.,.3],
        board_heading_offset_deg=0.,board_twist_deg=180.,selected_q10=[.1]*6,selected_q14=[.2]*6,
        prepared_connection_file='proof.json',prepared_connection_sha256='a'*64,
        intended_route='direct')


def plan(count=32):
    cases=[]
    for identity in CASE_IDS:
        candidates=[request(identity+'-new-'+str(i)) for i in range(count)]
        cases.append(dict(id=identity,original=request(identity+'-original'),directory='native-'+identity[-2:],
            candidates=candidates,proposals=candidates,records=[],admitted=candidates,
            predictions={r['id']:{'score_m':.1} for r in candidates}))
    preservation=[dict(id='preserve-'+str(i),original=request('winner-'+str(i)),directory='native-preserve-'+str(i)) for i in range(15)]
    return dict(cases=cases,preservation=preservation)


def observed(slot, *, capture=False, invalid=False, route='direct'):
    r=slot['request']
    return dict(id=r['id'],candidate_id=r['candidate_id'],context_id=r['context_id'],variant=r['variant'],repeat=r['repeat'],
        native_release=True,invalid_physics=invalid,route_success=False,shot_route='rejected',
        board_first_score=dict(scoring_version=SCORE_VERSION,invalid_physics=invalid,route_success=capture,
            route_class=route if capture else 'not_captured',robot_contact_steps=2 if route in ('robot_assisted','mixed_assisted') else 0,
            table_assisted_capture=capture and route in ('table_assisted','mixed_assisted')))


class RemainingTwoStudyTests(unittest.TestCase):
    def test_fixed_budget_and_all_preservation_slots_are_immutable(self):
        p=plan();before=copy.deepcopy(p);slots=schedule(p)
        self.assertEqual(len(slots),115)  # 64 search + 6 original + 45 preservation.
        self.assertEqual(sum(s['variant']=='preserve' for s in slots),45)
        rows=[observed(s,capture=True) for s in slots if s['variant']=='search']
        repeats=repeat_schedule(p,rows)
        self.assertEqual(len(repeats),192)
        self.assertEqual(len(slots)+len(repeats)+18,325)
        self.assertEqual(len({s['request']['id'] for s in slots+repeats}),307)
        self.assertEqual(p,before)
        sources={c['id']:c['original'] for c in p['cases']+p['preservation']}
        for s in slots:
            if s['variant'] not in ('preserve','original'):continue
            for key in ('values','selected_q10','selected_q14','prepared_connection_sha256'):
                self.assertEqual(s['request'][key],sources[s['case_id']][key])

    def test_all_version4_routes_receive_three_fresh_repeats(self):
        p=plan(3);slots=schedule(p)
        search=[s for s in slots if s['variant']=='search']
        rows=[observed(search[i],capture=True,route=route) for i,route in enumerate(('direct','table_assisted','robot_assisted','mixed_assisted'))]
        # Prior legacy result rejects all these in fixture; v4 alone decides.
        repeats=repeat_schedule(p,rows)
        self.assertEqual(len(repeats),12)
        for r in rows:
            selected=[s for s in repeats if s['candidate_id']==r['candidate_id']]
            self.assertEqual([s['repeat'] for s in selected],[1,2,3])
            source=next(s['request'] for s in search if s['candidate_id']==r['candidate_id'])
            self.assertTrue(all(physical_setting(s['request'])==physical_setting(source) for s in selected))

    def test_invalid_missing_score_and_original_capture_do_not_trigger_search_confirmation(self):
        p=plan(1);slots=schedule(p);search=next(s for s in slots if s['variant']=='search')
        invalid=observed(search,capture=True,invalid=True)
        missing=observed(search,capture=True);missing.pop('board_first_score')
        original=observed(next(s for s in slots if s['variant']=='original'),capture=True)
        self.assertEqual(repeat_schedule(p,[invalid,missing,original]),[])

    def test_summary_separates_discovery_from_three_fresh_confirmations(self):
        p=plan(1);slots=schedule(p);search=next(s for s in slots if s['variant']=='search')
        initial=observed(search,capture=True,route='mixed_assisted')
        repeats=repeat_schedule(p,[initial])
        rows=[initial]+[observed(s,capture=True,route='mixed_assisted') for s in repeats[:2]]
        result=summarize(p,rows)[0]
        self.assertEqual(result['results']['search']['captures'],1)
        self.assertEqual(result['results']['search']['table'],1)
        self.assertEqual(result['results']['search']['robot_contacts'],1)
        self.assertEqual(result['results']['repeat']['captures'],2)
        self.assertEqual(result['confirmed_settings'],[])
        rows.append(observed(repeats[2],capture=True,route='mixed_assisted'))
        self.assertEqual(len(summarize(p,rows)[0]['confirmed_settings']),1)

    def test_preservation_has_separate_denominator_and_does_not_retrain(self):
        p=plan(1);slots=schedule(p)
        rows=[observed(s,capture=True) for s in slots if s['variant']=='preserve']
        summary=preservation_summary(p,rows)
        self.assertEqual({k:summary[k] for k in ('settings','requested','completed','captures','invalid_physics')},
                         dict(settings=15,requested=45,completed=45,captures=45,invalid_physics=0))
        self.assertEqual(sum(c['results']['search']['captures'] for c in summarize(p,rows)),0)

    def test_old_setting_exclusion_ignores_names_and_proofs_but_keeps_joint_branches(self):
        old=request('old');new=copy.deepcopy(old)
        new.update(id='new',prepared_connection_file='copied.json',prepared_connection_sha256='b'*64)
        self.assertEqual(physical_setting(old),physical_setting(new))
        new['selected_q14'][0]+=.1
        self.assertNotEqual(physical_setting(old),physical_setting(new))

    def test_preflight_fails_when_frozen_slots_change(self):
        with TemporaryDirectory() as temp:
            root=Path(temp)
            for name in ('contract.json','preparation.json','slots.json'):atomic(root/name,{'name':name})
            receipt=dict(status='passed',version='sircus-remaining-two-preparation-audit-v1',native_execution_performed=False,
                checks_count=3,contract_sha256=sha(root/'contract.json'),preparation_sha256=sha(root/'preparation.json'),slots_sha256=sha(root/'slots.json'))
            atomic(root/'audit.json',receipt)
            a=Namespace(output=root,preflight_audit=root/'audit.json')
            self.assertEqual(verify_preflight(a),receipt)
            atomic(root/'slots.json',{'changed':True})
            with self.assertRaisesRegex(ValueError,'preflight'):verify_preflight(a)


if __name__=='__main__':unittest.main()
