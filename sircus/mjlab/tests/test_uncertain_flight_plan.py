"""One outcome-blind selection correction; no forecast or native simulator change."""
from __future__ import annotations

import copy
import itertools
import json
import unittest
from unittest.mock import patch

from sircus.mjlab.benchmark_verify import digest
from sircus.mjlab.board_recontact_plan import (
    BoardRecontactRanker, MINIMUM_IMPROVEMENT_M,
    select_predictions as previous_select_predictions,
)
from sircus.mjlab.postik_ranker_plan import physical_request
from sircus.mjlab.uncertain_flight_plan import (
    UncertainFlightRanker, description, select_predictions,
)


def request(name):
    return dict(id=name,context_id='one-target',bucket_xy_m=[.6,0.],stratum='test',
        values=[0.,0.,.4,20.,.2],selected_q10=[0.]*6,selected_q14=[0.]*6,
        native_prepared=True,context_resolution_file='resolutions/a.json',
        context_resolution_sha256='a'*64,prepared_connection_file='connections/b.json',
        prepared_connection_sha256='b'*64)


def predictions(a=None, b=.02, supported=(False, True)):
    return dict(current=dict(score_m=a,supported=supported[0],uncertainty=[]),
                expanded=dict(score_m=b,supported=supported[1],uncertainty=[]))


class UncertainFlightTests(unittest.TestCase):
    def setUp(self):
        self.baseline=request('incumbent')
        self.challenger=request('challenger')
        self.challenger['values'][4]=.3
        self.challenger['selected_q14'][0]=.2

    def choose(self, forecast):
        return select_predictions(self.baseline,self.challenger,forecast)

    def test_supported_challenger_can_replace_unknown_baseline(self):
        out=self.choose(predictions())
        self.assertEqual(out['selected'],'expanded')
        self.assertIsNone(out['improvement_m'])
        self.assertFalse(out['baseline_forecast_supported'])
        self.assertTrue(out['challenger_forecast_supported'])
        self.assertEqual(out['decision_branch'],'unknown_baseline_supported_challenger')
        self.assertEqual(out['reason'],'supported_challenger_margin_exceeds_threshold_with_unknown_baseline')

    def test_unknown_baseline_threshold_is_absolute_strict_and_reused(self):
        for score in (-.02,0.,.004999,.005):
            with self.subTest(score=score):
                self.assertEqual(self.choose(predictions(b=score))['selected'],'current')
        self.assertEqual(self.choose(predictions(b=.005001))['selected'],'expanded')
        contract=description()
        self.assertEqual(contract['unknown_baseline_minimum_margin_m'],MINIMUM_IMPROVEMENT_M)
        self.assertEqual(contract['minimum_improvement_m'],.005)
        self.assertFalse(contract['forecast_changed'])
        self.assertFalse(contract['native_scoring_changed'])
        self.assertFalse(contract['prediction_uses_observed_outcomes'])
        self.assertIn('not fitted',contract['threshold_source'])

    def test_unsupported_challenger_and_both_unknown_keep_baseline(self):
        for support in ((True,False),(False,False)):
            out=self.choose(predictions(.01,10.,support))
            self.assertEqual(out['selected'],'current')
            self.assertEqual(out['request'],self.baseline)
            self.assertEqual(out['decision_branch'],'unchanged_previous_rule')

    def test_nonfinite_and_invalid_challenger_never_selected(self):
        for bad in (None,float('nan'),float('inf'),-float('inf'),'0.1',True,[]):
            with self.subTest(score=bad):
                out=self.choose(predictions(b=bad))
                self.assertEqual(out['selected'],'current')
                self.assertFalse(out['challenger_forecast_supported'])
                json.dumps(out,allow_nan=False)

    def test_missing_or_invalid_baseline_margin_remains_unknown_not_zero(self):
        for bad in (None,float('nan'),float('inf'),'0.1',True):
            out=self.choose(predictions(a=bad,supported=(True,True)))
            self.assertEqual(out['selected'],'expanded')
            self.assertFalse(out['baseline_forecast_supported'])
            self.assertIsNone(out['improvement_m'])
            json.dumps(out,allow_nan=False)
        for unreliable in (-100.,100.):
            out=self.choose(predictions(a=unreliable))
            self.assertEqual(out['selected'],'expanded')
            self.assertIsNone(out['improvement_m'])

    def test_supported_ties_and_weak_or_nonpositive_improvement_keep_baseline(self):
        for a,b in ((.02,.02),(.0,.005),(.01,.0149),(-.03,-.01)):
            self.assertEqual(self.choose(predictions(a,b,(True,True)))['selected'],'current')
        self.assertEqual(self.choose(predictions(.01,.02,(True,True)))['selected'],'expanded')

    def test_previous_rule_exactly_preserved_outside_new_branch(self):
        scores=(-.1,0.,.004,.005,.006,.02,None,float('nan'))
        decision_keys=('selected','request','reason','predictions','improvement_m',
            'minimum_improvement_m','baseline_command_sha256','expanded_command_sha256',
            'selected_command_sha256','baseline_preserved','scope')
        checked=0
        for a,b,support in itertools.product(scores,scores,((True,True),(True,False),(False,True),(False,False))):
            p=predictions(a,b,support)
            old=previous_select_predictions(self.baseline,self.challenger,p)
            new=self.choose(p)
            if new['decision_branch']=='unknown_baseline_supported_challenger':
                continue
            with self.subTest(a=a,b=b,supported=support):
                self.assertEqual({k:new[k] for k in decision_keys},{k:old[k] for k in decision_keys})
            checked+=1
        self.assertGreater(checked,190)

    def test_exact_checked_command_and_hashes_survive_without_mutation(self):
        p=predictions();before=copy.deepcopy((self.baseline,self.challenger,p))
        out=self.choose(p)
        self.assertEqual((self.baseline,self.challenger,p),before)
        self.assertEqual(out['request'],self.challenger)
        for key,value in (('baseline',self.baseline),('expanded',self.challenger),('selected',self.challenger)):
            self.assertEqual(out[key+'_command_sha256'],digest(physical_request(value)))
        out['request']['selected_q14'][0]=999
        self.assertEqual(self.challenger['selected_q14'][0],.2)
        out['predictions']['expanded']['score_m']=999
        self.assertEqual(p['expanded']['score_m'],.02)

    def test_checked_proofs_and_same_target_still_required(self):
        for key,value in (('bucket_xy_m',[.7,0]),('context_id','other'),
                          ('native_prepared',False),('context_resolution_sha256','bad'),
                          ('prepared_connection_file','../escape.json')):
            bad=dict(self.challenger,**{key:value})
            with self.subTest(key=key),self.assertRaises(ValueError):
                select_predictions(self.baseline,bad,predictions())

    def test_ids_and_historical_outcomes_cannot_change_decision(self):
        reference=self.choose(predictions())
        for side,label in itertools.product(('current','expanded'),(True,False)):
            a,b=copy.deepcopy(self.baseline),copy.deepcopy(self.challenger)
            a['id']='different-incumbent';b['id']='different-challenger'
            (a if side=='current' else b).update(capture=label,success=label,reward=1000 if label else -1000)
            p=predictions();p[side].update(captured=label,route_success=label)
            out=select_predictions(a,b,p)
            self.assertEqual(out['selected'],reference['selected'])
            self.assertEqual(out['reason'],reference['reason'])

    def test_predictor_is_inherited_and_select_calls_it_once_per_command(self):
        self.assertIs(UncertainFlightRanker.predict,BoardRecontactRanker.predict)
        ranker=object.__new__(UncertainFlightRanker)
        p=predictions()
        with patch.object(BoardRecontactRanker,'predict',side_effect=[p['current'],p['expanded']]) as predict:
            out=ranker.select(self.baseline,self.challenger)
        self.assertEqual(predict.call_count,2)
        self.assertEqual([call.args[0] for call in predict.call_args_list],[self.baseline,self.challenger])
        self.assertEqual(out,self.choose(p))


if __name__=='__main__':unittest.main()
