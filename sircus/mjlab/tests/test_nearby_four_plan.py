"""Version-4 teachers, exact command identity and bounded transfer menus."""
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from sircus.mjlab.benchmark_verify import digest, sha
from sircus.mjlab.nearby_four_plan import (
    CASE_IDS, SEARCH_RULE, SCORE_VERSION, authenticate_row, captured,
    physical_key, preservation_requests, proposal_menu, preparation_selection, candidate_selection,
    select_source_bank, source_entry,
)
from sircus.mjlab.sweep_worker import atomic


def request(identity='old'):
    return dict(id=identity, values=[.6,-.04,.4,28.,.25],bucket_xy_m=[1.,.025],
        board_heading_offset_deg=0.,board_twist_deg=180.,selected_q10=[.1]*6,
        selected_q14=[.2]*6,intended_route='direct',context_id='context',
        prepared_connection_file='connection.json',prepared_connection_sha256='a'*64,
        context_resolution_file='resolution.json',context_resolution_sha256='b'*64,
        native_prepared=True,phase='test',role='test')


def row(identity='old',hit=True):
    r=request(identity)
    r.update(native_release=True,invalid_physics=False,action_substituted=False,
        q10=r['selected_q10'],q14=r['selected_q14'],adapter_directory='native-current',
        board_first_score=dict(scoring_version=SCORE_VERSION,invalid_physics=False,
            route_success=hit,route_class='robot_assisted_capture' if hit else 'not_captured'),
        board_first_scalar_audit_passed=True,shot_route='arm',route_success=False,
        connection_file=r['prepared_connection_file'],connection_sha256=r['prepared_connection_sha256'])
    return r


def bank():
    output=[]
    for i in range(12):
        r=request('seed-'+str(i));r['bucket_xy_m'][0]+=.01*i;r['values'][1]+=.003*i
        output.append(dict(id='source:'+str(i),source_request=r,bucket_xy_m=r['bucket_xy_m'],
            strength='confirmed_3_of_3' if i>=8 else 'single_capture'))
    return output


def evidence(root):
    directory=root/'native-current';directory.mkdir()
    r=request();obs=row()
    for key,filename in (('context_resolution','resolution.json'),('prepared_connection','connection.json')):
        atomic(directory/filename,{'kind':key})
        r[key+'_sha256']=sha(directory/filename);obs[key+'_sha256']=r[key+'_sha256']
    obs['connection_sha256']=r['prepared_connection_sha256']
    obs['native_initial_ball_center_m']=[.6,-.04,.6875]
    obs['native_cache_file']='trace.npz';obs['native_cache_row']=0
    np.savez(directory/'trace.npz',record_ids=np.array(['old']),position_m=np.array([[[.6,-.04,.6875]]]))
    obs['native_cache_sha256']=sha(directory/'trace.npz')
    atomic(root/'packet.json',{'rows':[copy.deepcopy(r)]})
    obs['request_packet']='packet.json';obs['request_packet_sha256']=sha(root/'packet.json')
    manifest={p.relative_to(root).as_posix():sha(p) for p in root.rglob('*') if p.is_file()}
    source=dict(study=root,manifest=manifest,binding={})
    return source,r,obs


class NearbyFourPlanTests(unittest.TestCase):
    def test_accepts_version_four_robot_capture_despite_legacy_route_rejection(self):
        r=row()
        self.assertTrue(captured(r))
        for change in ({'native_release':False},{'invalid_physics':True}):
            self.assertFalse(captured(dict(r,**change)))
        for change in ({'route_success':False},{'invalid_physics':True},{'scoring_version':'old'}):
            self.assertFalse(captured(dict(r,board_first_score=dict(r['board_first_score'],**change))))

    def test_physical_identity_ignores_admin_but_keeps_different_arm_branches(self):
        r=request();copy_=dict(r,id='other',phase='confirmation',prepared_connection_file='different-proof.json')
        self.assertEqual(physical_key(r),physical_key(copy_))
        for field in ('values','bucket_xy_m','selected_q10','selected_q14'):
            changed=copy.deepcopy(r);changed[field][0]+=.001
            self.assertNotEqual(physical_key(r),physical_key(changed))
        with self.assertRaisesRegex(ValueError,'vector'):
            physical_key(dict(r,selected_q10=[float('nan')]*6))

    def test_only_eight_seeds_and_eighty_eight_initial_checks(self):
        case={'id':CASE_IDS[0],'original':request()};case['original']['bucket_xy_m']=[1.03,-.02]
        seeds=bank();prior=copy.deepcopy((case,seeds))
        selected=select_source_bank(case,seeds)
        self.assertEqual(len(selected),8)
        self.assertEqual(sum(s['strength']=='confirmed_3_of_3' for s in selected),3)
        proposals=proposal_menu(case,seeds,[.3,-.4,.2,10.,.08],[1.1,.4,.6,50.,.55])
        self.assertEqual({p['source_bank_id'] for p in proposals},{s['id'] for s in selected})
        self.assertEqual(len(proposals),8*3*15)
        nominal={p['id']:{'score_m':-.1} for p in proposals}
        wrist={p['id']:{'passed':True} for p in proposals}
        prepared=preparation_selection(case,seeds,proposals,nominal,wrist)
        self.assertEqual(len(prepared),88)
        self.assertEqual(SEARCH_RULE['maximum_full_checks'],len(prepared)+SEARCH_RULE['multistart_retry_limit'])
        self.assertEqual((case,seeds),prior)
        for p in proposals:
            self.assertNotIn('selected_q10',p)
            self.assertNotIn('prepared_connection_file',p)

    def test_preservation_exact_three_confirmed_sources(self):
        entries=[dict(source_study_key='target',strength='confirmed_3_of_3',source_request=request(str(i))) for i in range(3)]
        entries.append(dict(source_study_key='source',strength='single_capture'))
        kept=preservation_requests(entries)
        self.assertEqual(len(kept),3);kept[0]['source_request']['values'][0]=99
        self.assertEqual(entries[0]['source_request']['values'][0],.6)
        with self.assertRaisesRegex(ValueError,'three'):
            preservation_requests(entries[:-2])

    def test_source_entry_retains_failed_repeat_and_does_not_claim_three_confirmations(self):
        source={'binding':{'report.json':'a'*64,'audit':'b'*64}}
        rows=[row('a'),row('b',False)]
        entry=source_entry('source',source,request(),rows)
        self.assertEqual((entry['repeat_captures'],entry['repeat_completed']),(1,2))
        self.assertEqual(entry['observed_captures'],[True,False])
        self.assertEqual(entry['strength'],'single_capture')
        entry=source_entry('target',source,request(),[row(str(i)) for i in range(3)])
        self.assertEqual(entry['strength'],'confirmed_3_of_3')

    def test_full_command_proofs_and_dense_trace_identity_are_authenticated(self):
        with TemporaryDirectory() as temporary:
            source,r,observed=evidence(Path(temporary))
            authenticate_row(source,r,observed)
            for field,change in (('q10',[.2]*6),('native_cache_row',1),('native_initial_ball_center_m',[0.,0.,0.]),
                                 ('action_substituted',True)):
                with self.assertRaises(ValueError):
                    authenticate_row(source,r,dict(observed,**{field:change}))
            changed=dict(r,intended_route='table')
            with self.assertRaisesRegex(ValueError,'Full canonical'):
                authenticate_row(source,changed,observed)
            (source['study']/'native-current/connection.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'proof changed'):
                authenticate_row(source,r,observed)

    def test_trace_bytes_must_match_manifest(self):
        with TemporaryDirectory() as temporary:
            source,r,observed=evidence(Path(temporary))
            (source['study']/'native-current/trace.npz').write_bytes(b'tampered')
            with self.assertRaisesRegex(ValueError,'dense trace changed'):
                authenticate_row(source,r,observed)

    def test_candidate_selection_keeps_other_joints_and_excludes_old_exact_commands(self):
        first=dict(request('first'),delta_index=1,source_bank_id='teacher',
            source_strength='single_capture',source_distance_m=.1,transfer_mode='retain')
        second=copy.deepcopy(first);second['id']='other-arm';second['selected_q14'][0]+=.5
        duplicate=copy.deepcopy(first);duplicate['id']='same-physical'
        scores={r['id']:{'score_m':.1} for r in (first,second,duplicate)}
        selected=candidate_selection([first,second,duplicate],scores)
        self.assertEqual({r['id'] for r in selected},{'first','other-arm'})
        selected=candidate_selection([first,second,duplicate],scores,previous_requests=[first])
        self.assertEqual([r['id'] for r in selected],['other-arm'])

    def test_total_budget_includes_all_success_repeats_originals_preservation_controls(self):
        maximum=4*20+4*20*3+4*3+3*3+18
        self.assertEqual(maximum,359)
        self.assertEqual(SEARCH_RULE['maximum_total_native_releases'],maximum)


if __name__=='__main__':unittest.main()
