"""Outcome-blind finite-board forecast controls; no native engine or GPU."""
from __future__ import annotations

import copy
import json
import math
import unittest
from unittest.mock import patch

import numpy as np

from sircus.mjlab.board_recontact_plan import (
    next_board_contact, predict_geometry, select_predictions, description,
)


def board(tilt=0., center=(0.,0.,.4)):
    t = math.radians(tilt)
    out = np.eye(4)
    out[:3,:3] = [[math.cos(t),0,math.sin(t)],[0,1,0],[-math.sin(t),0,math.cos(t)]]
    out[:3,3] = center
    return out


def geom():
    return dict(ball_radius_m=.0375,gravity_m_s2=[0.,0.,-9.81],rim_m=.183,floor_m=.008,
        inward_rim_halfplanes=[[1.,0,.1],[-1.,0,.1],[0,1.,.1],[0,-1.,.1]])


def predict(*, tilt=0., size=(.3,.3,.005), release=(0.,0.,.7), bucket=(1.,0), coefficients=(.5,1.,.5,.8)):
    return predict_geometry(board(tilt),size,release,bucket,geom(),coefficients,
                            [0.,0.,-.025],[2.,2.,.025],.104)


def request(name):
    return dict(id=name,context_id='same-bucket',bucket_xy_m=[.6,0.],stratum='test',
        values=[0.,0.,.4,20.,.2],selected_q10=[0.]*6,selected_q14=[0.]*6,
        native_prepared=True,context_resolution_file='resolutions/a.json',
        context_resolution_sha256='a'*64,prepared_connection_file='connections/b.json',
        prepared_connection_sha256='b'*64)


class RecontactGeometryTests(unittest.TestCase):
    def test_flat_board_second_contact_time_and_finite_face(self):
        hit = next_board_contact([0,0,.44],[.2,0,1.],[0,0,-9.81],board(),[.3,.3,.005],.0375)
        self.assertEqual(hit['kind'],'face')
        self.assertAlmostEqual(hit['time_s'],2/9.81)
        self.assertAlmostEqual(hit['center_m'][0],.4/9.81)
        self.assertAlmostEqual(hit['contact_point_m'][2],.4025)
        self.assertGreater(hit['edge_margin_m'],0.)

    def test_board_is_finite_not_an_infinite_plane(self):
        hit = next_board_contact([0,0,.44],[2.,0,1.],[0,0,-9.81],board(),[.1,.1,.005],.0375)
        self.assertIsNone(hit)

    def test_near_edge_is_uncertain_instead_of_fabricated_normal(self):
        hit = next_board_contact([0,0,.44],[.3,0,1.],[0,0,-9.81],board(),[.1,.1,.005],.0375)
        self.assertEqual(hit['kind'],'uncertain_edge')
        self.assertLess(hit['edge_margin_m'],0.)

    def test_rotating_entire_scene_rotates_same_contact(self):
        p=np.array([0.,0.,.44]);v=np.array([.2,.1,1.]);g=np.array([0.,0.,-9.81])
        first=next_board_contact(p,v,g,board(),[.3,.3,.005],.0375)
        yaw=np.array([[0.,-1,0],[1.,0,0],[0,0,1.]])
        b=board();b[:3,:3]=yaw@b[:3,:3];b[:3,3]=yaw@b[:3,3]
        second=next_board_contact(yaw@p,yaw@v,yaw@g,b,[.3,.3,.005],.0375)
        self.assertAlmostEqual(first['time_s'],second['time_s'])
        np.testing.assert_allclose(second['center_m'],yaw@first['center_m'],atol=1e-12)

    def test_second_contact_changes_velocity_and_third_is_unknown(self):
        out=predict(size=(2.,2.,.005),bucket=(1.5,0))
        self.assertEqual(out['modeled_board_contacts'],2)
        self.assertEqual(out['uncertainty'],['third_board_contact_unmodeled'])
        self.assertFalse(out['supported'])
        second=out['board_contacts'][1]
        self.assertLess(second['incoming_velocity_m_s'][2],0)
        self.assertGreater(second['outgoing_velocity_m_s'][2],0)
        self.assertAlmostEqual(second['outgoing_velocity_m_s'][2],-.5*second['incoming_velocity_m_s'][2])
        self.assertLess(out['board_contacts'][0]['time_from_release_s'],second['time_from_release_s'])
        json.dumps(out,allow_nan=False)

    def test_earlier_table_contact_truncates_board_return(self):
        # Board normal points down toward +X; a narrow board is left after the
        # first contact. The table rebound is modeled instead of infinite-board contact.
        out=predict(tilt=40.,size=(.12,.12,.005),bucket=(1.5,0))
        self.assertEqual(out['modeled_board_contacts'],1)
        self.assertTrue(out['table_contacts'])
        self.assertEqual(out['segments'][0]['next_event'],'table')
        json.dumps(out,allow_nan=False)

    def test_supported_clear_rim_before_future_recontact_stops_forecast(self):
        # Deliberately supplied analytic aperture time precedes a real later
        # finite-board return. Verify chronological handling independently of
        # the separate aperture geometry implementation.
        rim=dict(rim_band_start_s=.01,rim_band_end_s=.03,
                 conservative_rim_band_clearance_m=.02,
                 first_descending_center_rim={'xy_m':[.6,0.]})
        with patch('sircus.mjlab.board_recontact_plan.member_flight',return_value=rim):
            out=predict(size=(2.,2.,.005),bucket=(1.5,0))
        self.assertEqual(out['modeled_board_contacts'],1)
        self.assertTrue(out['supported'])
        self.assertEqual(out['score_m'],.02)
        self.assertTrue(out['segments'][0]['rim_precedes_next_contact'])

    def test_rim_forecast_after_second_board_is_not_used_for_first_segment(self):
        # A would-be aperture after board recontact cannot be scored using the
        # pre-contact velocity. Real ballistic second/third board times remain.
        rim=dict(rim_band_start_s=.6,rim_band_end_s=.7,
                 conservative_rim_band_clearance_m=.05,
                 first_descending_center_rim={'xy_m':[.6,0.]})
        with patch('sircus.mjlab.board_recontact_plan.member_flight',return_value=rim):
            out=predict(size=(2.,2.,.005),bucket=(1.5,0))
        self.assertFalse(out['supported'])
        self.assertIsNone(out['score_m'])
        self.assertEqual(out['modeled_board_contacts'],2)

    def test_no_supported_first_board_contact_is_explicit(self):
        out=predict(release=(0.,0.,.41))
        self.assertEqual(out['uncertainty'],['no_supported_first_top_face_contact'])
        self.assertEqual(out['modeled_board_contacts'],0)
        self.assertIsNone(out['score_m'])

    def test_malformed_transform_is_not_treated_as_uncertain_but_valid(self):
        b=board();b[0,0]=2
        with self.assertRaises(ValueError):
            next_board_contact([0,0,.44],[.2,0,1.],[0,0,-9.81],b,[.3,.3,.005],.0375)


class BaselineSelectionTests(unittest.TestCase):
    def choose(self,a,b,*,supported=(True,True)):
        baseline,expanded=request('current'),request('expanded')
        expanded['values'][4]=.3
        before=copy.deepcopy([baseline,expanded])
        out=select_predictions(baseline,expanded,dict(
            current=dict(score_m=a,supported=supported[0]),
            expanded=dict(score_m=b,supported=supported[1])))
        self.assertEqual([baseline,expanded],before)
        self.assertEqual(out['request'],expanded if out['selected']=='expanded' else baseline)
        return out

    def test_replacement_requires_positive_margin_and_more_than_fixed_improvement(self):
        self.assertEqual(self.choose(.01,.02)['selected'],'expanded')
        self.assertEqual(self.choose(.01,.0149)['selected'],'current')
        self.assertEqual(self.choose(.01,.01)['selected'],'current')
        self.assertEqual(self.choose(-.03,-.01)['selected'],'current')
        self.assertEqual(description()['minimum_improvement_m'],.005)

    def test_uncertain_baseline_or_challenger_never_displaces_checked_baseline(self):
        for support in ((False,True),(True,False),(False,False)):
            out=self.choose(-.1,.1,supported=support)
            self.assertEqual(out['selected'],'current')
            self.assertEqual(out['reason'],'preserved_baseline_unknown_prediction')
        for bad in (None,float('nan'),float('inf')):
            out=self.choose(.01,bad)
            self.assertEqual(out['selected'],'current')
            json.dumps(out,allow_nan=False)

    def test_matching_native_prepared_proofs_and_target_are_required(self):
        a,b=request('current'),request('expanded')
        p=dict(current=dict(score_m=.01,supported=True),expanded=dict(score_m=.1,supported=True))
        for key,value in (('bucket_xy_m',[.7,0]),('native_prepared',False),('context_resolution_sha256','broken')):
            bad=dict(b,**{key:value})
            with self.assertRaises(ValueError):select_predictions(a,bad,p)

    def test_observed_labels_are_not_selection_inputs(self):
        a,b=request('current'),request('expanded')
        p=dict(current=dict(score_m=.01,supported=True),expanded=dict(score_m=.02,supported=True))
        # Extraneous historic outcome fields cannot reverse the forecast choice.
        a['success']=True;b['success']=False
        out=select_predictions(a,b,p)
        a['success']=False;b['success']=True
        other=select_predictions(a,b,p)
        self.assertEqual(out['selected'],other['selected'])
        self.assertEqual(out['reason'],other['reason'])


if __name__=='__main__':unittest.main()
