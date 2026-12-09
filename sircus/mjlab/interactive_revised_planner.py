"""Audited revised selection for interactive, single-use native64 drops.

The December 8 comparison authenticates the current computation and its opt-in
expanded menu. Legacy source guards remain unchanged; this explicit bridge
accepts only the published comparison's exact computational files and inputs.
"""
from __future__ import annotations

import copy
from concurrent.futures import ThreadPoolExecutor, as_completed
import math
import multiprocessing
import os
from pathlib import Path
import threading
import time
from types import SimpleNamespace
from uuid import uuid4

from .benchmark_verify import contained, digest, read, sha
from .interactive_physics import PhysicsPlanner, _PreparedShot, _configuration, _status
from .interactive_stalled_planner import LiveStalledPlanner, _hybrid_native_drop
from .sweep_worker import atomic

VERSION = 'sircus-interactive-revised-planner-v1'
PUBLISHED = {
    'report.json': '0295cbfa34a04574371061a743ee512d7347164f9e3a8d6ccf6fb69d7a829d8c',
    'audit': '3a3963a0d39549c000aa4e233dd113d957d4af5d0669b3cd465179a2856b622c',
    'contract.json': '9b81f19f7b1305bedb7059814dacf1e5bb66fae67eb7f872b82f8eb0f808eff0',
    'evidence-manifest.json': 'd008e897249a93a77ca65c385816de7edc831e46a1b7722140eb6510b370cc94',
}
BUDGET_S = 30.


def verify_comparison(study, audit_path, source):
    """Authenticate the exact published result, all evidence and retained code."""
    from .corrected_grid import source_manifest
    from .revised_rule_study import rule_description, selection_description
    study, audit_path, source = map(Path, (study, audit_path, source))
    for name, checksum in PUBLISHED.items():
        if sha(audit_path if name == 'audit' else study/name) != checksum:
            raise ValueError('Published revised comparison changed: '+name)
    report, contract, manifest, audit = (read(study/'report.json'), read(study/'contract.json'),
                                        read(study/'evidence-manifest.json'), read(audit_path))
    if (report.get('status') != 'completed' or report.get('native_completed') is not True
            or audit.get('status') != 'passed' or audit.get('stage') != 'audit'
            or audit.get('version') != 'sircus-revised-rule-independent-audit-v1'
            or contract.get('version') != 'sircus-revised-rule-comparison-v1'
            or audit.get('comparison') != report.get('comparison')
            or audit.get('report_sha256') != sha(study/'report.json')
            or audit.get('contract_sha256') != sha(study/'contract.json')
            or audit.get('evidence_manifest_sha256') != sha(study/'evidence-manifest.json')
            or report.get('evidence_manifest_sha256') != sha(study/'evidence-manifest.json')
            or contract.get('fingerprint') != digest({k:v for k,v in contract.items() if k!='fingerprint'})
            or contract.get('methods') != ['current','revised']
            or contract.get('physics_substeps') != 64 or contract.get('planning_budget_s') != BUDGET_S
            or contract.get('scoring_version') != 'sircus-board-first-native-capture-v4'
            or contract.get('revised_rule') != rule_description()
            or contract.get('selection_protocol') != selection_description()):
        raise ValueError('Revised comparison audit, native setup or frozen rule differs')
    for name, checksum in manifest.items():
        if sha(contained(study,name)) != checksum:
            raise ValueError('Audited comparison evidence changed: '+name)
    for name, checksum in contract['frozen_inputs'].items():
        if manifest.get(name) != checksum or sha(contained(study,name)) != checksum:
            raise ValueError('Frozen comparison input changed: '+name)
    for name, checksum in contract['source_sha256'].items():
        if sha(contained(source,name)) != checksum:
            raise ValueError('Audited revised computational source changed: '+name)
    return contract, dict(
        revised_comparison_report_sha256=sha(study/'report.json'),
        revised_comparison_audit_sha256=sha(audit_path),
        revised_comparison_contract_sha256=sha(study/'contract.json'),
        revised_comparison_manifest_sha256=sha(study/'evidence-manifest.json'),
        computational_source_sha256=digest(source_manifest(source)),
        frozen_rule_sha256=digest(contract['revised_rule']),
        verified_revised_comparison=True,
    )


def verified_revised_inputs(args, classic):
    """Reuse the verified classic native context, with an explicit newer binding.

    The old verified_stalled_inputs helper deliberately rejects newer opt-in
    modules. We do not patch it or skip its hashes: the complete newer audited
    source manifest and unchanged current input binding replace that obsolete
    source identity, while native assets/options remain checked independently.
    """
    from .confirmed_seed_plan import configure, description as menu_description, validate_bundle
    from .intergrid_library_plan import libraries
    from .revised_rule_study import current_planner_binding
    source = Path(__file__).resolve().parents[2]
    contract,binding = verify_comparison(args.revised_study,args.revised_audit,source)
    current_args=SimpleNamespace(current_planner_study=args.stalled_study,
        current_planner_audit=args.stalled_audit,neural_study=args.neural_study)
    if current_planner_binding(current_args) != contract['current_planner_binding']:
        raise ValueError('Current planner inputs differ from the audited comparison')
    archive=Path(args.revised_study)
    raw=read(archive/'shot-library-rows.json')
    current=libraries(raw['original'],raw['additions'])
    if any(k in current for k in ('confirmed_menu_version','approach_menu_version','expanded_menu_version')):
        raise ValueError('Current library unexpectedly enables experimental menus')
    model,history,checkpoint=(read(archive/name) for name in
        ('route-models.json','route-history.json','current-checkpoint.json'))
    native=classic._native
    if (contract['scene'] != native['ref']['scene']
            or contract['identity']['scene_sha256'] != classic.provenance['scene_sha256']
            or contract['identity']['asset_sha256'] != native['ref']['asset_hashes']
            or contract['flight_ranking']['rule_sha256'] != classic.provenance['flight_rule_sha256']
            or current != classic._libraries or model != classic._checkpoint or history != classic._history
            or read(archive/'training-prior.json') != native['prior']
            or read(archive/'calibration.json') != native['calibration']
            or read(archive/'setup-home.json') != native['home']):
        raise ValueError('Interactive native geometry or current inputs differ from the comparison')
    seeds,seed_binding=read(archive/'confirmed-seeds.json'),read(archive/'confirmed-source-binding.json')
    validate_bundle(seeds,seed_binding)
    if (contract['confirmed_planner'] != menu_description()
            or contract['confirmed_source_binding'] != seed_binding
            or contract['confirmed_sources_sha256'] != digest(seeds)
            or len(seeds) != contract['confirmed_settings_count']):
        raise ValueError('Confirmed expanded settings differ from the comparison')
    config=dict(scene=native['ref']['scene'],calibration=native['calibration']['score_config'],
                assets=str(args.assets),rule=contract['flight_ranking']['rule'])
    common=(current,model,history,config,checkpoint)
    expanded=(configure(current,seeds,seed_binding),model,history,config,checkpoint)
    binding.update(scoring_version='sircus-board-first-native-capture-v4',required_retention_s=1.,
        source_bridge='Exact complete December 8 comparison source and current-input binding',
        neural_checkpoint_sha256=sha(archive/'current-checkpoint.json'),
        planning_budget_s=BUDGET_S,early_margin_m=.005)
    return common,expanded,binding


def copy_proof_closure(source,destination,request):
    """Copy every hash-bound dependency, including nested fallback resolutions."""
    from .board_recontact_study import proof_references
    from .table_correction_native import copy_bound
    pending=[(request[k+'_file'],request[k+'_sha256']) for k in ('context_resolution','prepared_connection')]
    found={}
    while pending:
        name,checksum=pending.pop()
        if not isinstance(name,str) or not name.endswith('.json'):
            raise ValueError('Contained JSON proof dependency required')
        if name in found:
            if found[name]!=checksum:raise ValueError('Conflicting proof dependency hash')
            continue
        path=contained(source,name)
        if sha(path)!=checksum:raise ValueError('Prepared proof changed: '+name)
        copy_bound(source,destination,name,checksum)
        found[name]=checksum
        pending.extend(proof_references(read(path)))
    return dict(sorted(found.items()))


def select_with_fallback(originals,ranker,errors=None):
    """Runtime errors may retain an authenticated current command, never invent one."""
    from .revised_rule_study import select_available
    errors=errors or {}
    try:
        selected=select_available(originals,ranker)
    except Exception as exc:
        if originals.get('current') is None:raise
        # Run the same proof validation on the fallback itself; corruption is
        # never hidden by a predictor exception.
        selected=select_available(dict(current=originals['current'],expanded=None),ranker)
        selected.update(reason='selection_error_current_fallback',selection_error=type(exc).__name__)
    if selected['selected']=='current' and 'expanded' in errors:
        selected['reason']='expanded_error_current_fallback'
    if selected['request'] != originals.get(selected['selected']):
        raise ValueError('Selection modified the checked command')
    return selected


def _v4_native_drop(native,expected,directory,request_sha256,gpu_lock,gpu_wait_s,notify):
    """Reuse native exact-once release, then independently score the same trace."""
    import numpy as np
    from .revised_rule_study import attach_native_scores
    measured=_hybrid_native_drop(native,expected,directory,request_sha256,gpu_lock,gpu_wait_s,notify)
    record=read(directory/'measurement.json');row=record['row']
    trace=contained(directory/'native-heading',row['native_cache_file'])
    if sha(trace)!=row['native_cache_sha256']:raise ValueError('Recorded flight changed before v4 scoring')
    with np.load(trace,allow_pickle=False) as archive:
        arrays={key:archive[key] for key in archive.files}
    attach_native_scores(native['ref']['scene'],native['calibration']['score_config'],[row],arrays)
    score=row['board_first_score']
    atomic(directory/'measurement.json',record)
    capture=score['route_success'] is True and not score['invalid_physics']
    return dict(measured,capture=capture,
        outcome=score['route_class'] if capture else 'invalid_physics' if score['invalid_physics'] else 'flight_miss',
        retention_s=score['max_retention_s'],scoring_version=score['scoring_version'],
        scalar_score_audit_passed=row['board_first_scalar_audit_passed'])


def _v4_drop_worker(native,expected,directory,request_sha256,gpu_lock,gpu_wait_s,channel):
    from .gpu_slot import GPU_UUID
    os.environ['CUDA_VISIBLE_DEVICES']=GPU_UUID
    with channel:
        try:
            result=_v4_native_drop(native,expected,directory,request_sha256,gpu_lock,gpu_wait_s,
                                   lambda event:channel.send(('progress',event)))
        except TimeoutError as exc:channel.send(('busy',str(exc)))
        except Exception as exc:channel.send(('error',f'{type(exc).__name__}: {exc}'))
        else:channel.send(('result',result))


class BoardFirstDrop:
    """Identical single-use native execution for every interactive planner mode."""
    def drop(self,internal_plan,progress=None):
        if (not isinstance(internal_plan,_PreparedShot)
                or internal_plan.directory.parent!=self._directory):
            raise ValueError('A prepared plan from this planner is required')
        directory=internal_plan.directory
        with (directory/'drop-started').open('x') as marker:
            marker.write(internal_plan.request_sha256+'\n')
        _status(progress,'starting_native',message='Starting the isolated simulator')
        context=multiprocessing.get_context('spawn');incoming,outgoing=context.Pipe(duplex=False)
        proc=context.Process(target=_v4_drop_worker,args=(self._native,self._expected,directory,
            internal_plan.request_sha256,self._gpu_lock,self._gpu_wait_s,outgoing))
        with incoming,outgoing:
            proc.start();outgoing.close()
            try:measured=self._wait_for_release(proc,incoming,progress)
            finally:
                proc.join(timeout=2)
                if proc.is_alive():proc.terminate();proc.join(timeout=5)
                if proc.is_alive():proc.kill();proc.join()
                proc.close()
        provenance=dict(internal_plan.preview['provenance'],
            native_cache_sha256=measured.pop('native_cache_sha256'),
            native_release_id=measured.pop('native_release_id'))
        result=dict(internal_plan.preview,**measured,provenance=provenance)
        atomic(directory/'result.json',result)
        return result


class BoardFirstClassicPlanner(BoardFirstDrop,PhysicsPlanner):
    def __init__(self,classic,binding):
        self.__dict__.update(classic.__dict__)
        self.provenance=dict(classic.provenance,**binding)


class RevisedPhysicsPlanner(BoardFirstDrop,PhysicsPlanner):
    """Two persistent checked lanes, or the unchanged current/fast fallback lane."""
    def __init__(self,args,evidence_dir,*,classic,mode='revised',verified=None):
        from .interactive_fast_planner import LiveReusablePlanner
        from .uncertain_flight_plan import UncertainFlightRanker
        if mode not in ('revised','hybrid','fast'):raise ValueError('Unknown interactive planner mode')
        common,expanded,binding=verified if verified is not None else verified_revised_inputs(args,classic)
        self.__dict__.update(classic.__dict__)
        self.mode=mode;self._directory=Path(evidence_dir).resolve()
        self.provenance=dict(classic.provenance,**binding,version=VERSION,planner=mode)
        self._plan_lock=threading.Lock();self._closed=False
        self._lanes={};self._lane_dirs={};native=self._native
        for name,inputs in (('current',common),('expanded',expanded)):
            if name=='expanded' and mode!='revised':continue
            lane=self._directory/('cpu-'+name+'-'+uuid4().hex);self._lane_dirs[name]=lane
            cls=LiveReusablePlanner if mode=='fast' else LiveStalledPlanner
            extra={} if mode=='fast' else dict(reference_path_budget_s=5.)
            self._lanes[name]=cls('warm_early',*inputs,reference=native['ref'],assets=native['assets'],
                directory=lane,engine_kwargs={k:native[k] for k in ('prior','calibration','home')},
                budget_s=BUDGET_S,**extra)
        self._pool=ThreadPoolExecutor(max_workers=len(self._lanes))
        self._revised_ranker=UncertainFlightRanker(native['ref']['scene'],native['calibration']['score_config'],
            args.assets,common[3]['rule'])

    def plan(self,bucket_xy_m,progress=None):
        if not self._plan_lock.acquire(blocking=False):raise RuntimeError('Only one live planning request is allowed')
        try:
            if self._closed:raise RuntimeError('Planner has closed')
            return self._plan(bucket_xy_m,progress)
        except BaseException:
            for lane in self._lanes.values():lane.worker.close()
            raise
        finally:self._plan_lock.release()

    def _plan(self,bucket_xy_m,progress):
        from .postik_ranker_plan import _request_proofs
        started=time.perf_counter()
        if (not isinstance(bucket_xy_m,(list,tuple)) or len(bucket_xy_m)!=2
                or any(type(v) not in (int,float) or not math.isfinite(v) for v in bucket_xy_m)):
            raise ValueError('Place the bucket at two finite coordinates in metres')
        xy=list(map(float,bucket_xy_m))
        preview=dict(bucket_xy_m=xy,status='blocked',planner=self.mode,candidate_pool=None,
            route_intent=None,configuration=None,prediction=None,candidate_counts={},
            provenance=dict(self.provenance),reason=self._placement_block(xy))
        if preview['reason'] is not None:
            preview['timing']=dict(planning_wall_s=time.perf_counter()-started)
            return preview,None
        identity='interactive-'+uuid4().hex
        layout=dict(id=identity,context_id=identity,bucket_xy_m=xy,split='test',stratum='interactive')
        directory=self._directory/identity;directory.mkdir(parents=True,exist_ok=False)
        _status(progress,'checking_revised' if self.mode=='revised' else 'checking_'+self.mode,
            message='Checking current and expanded shots in parallel (30 seconds per search)' if self.mode=='revised'
                    else 'Checking shots with the current planner (30-second decision limit)')
        sites={};errors={};clock={};proofs={};originals={'current':None,'expanded':None}
        def run_lane(name):
            began=time.perf_counter();site=self._lanes[name].plan(layout)
            return site,time.perf_counter()-began
        futures={self._pool.submit(run_lane,name):name for name in self._lanes}
        for future in as_completed(futures):
            name=futures[future]
            try:
                site,elapsed=future.result();sites[name]=site;clock[name]=elapsed
                if site['status'] not in ('completed','deadline'):
                    raise ValueError('Planning worker did not complete cleanly')
                request=site['choice']['request']
                if request is not None:
                    if request['bucket_xy_m']!=xy or request['context_id']!=identity:
                        raise ValueError('Planner returned another placement or request identity')
                    _request_proofs(request,layout,None)
                    proofs[name]=copy_proof_closure(self._lane_dirs[name]/'requests'/identity,
                        directory/'proofs'/name,request)
                    originals[name]=copy.deepcopy(request)
            except Exception as exc:
                errors[name]=dict(type=type(exc).__name__,message=str(exc))
                self._lanes[name].worker.close()
        selected_at=time.perf_counter()
        selected=select_with_fallback(originals,self._revised_ranker,errors)
        selection_s=time.perf_counter()-selected_at
        source=selected['selected'];request=selected['request']
        atomic(directory/'plan.json',sites)
        atomic(directory/'selection.json',dict(id=identity,bucket_xy_m=xy,originals=originals,
            selection=selected,errors=errors,proofs=proofs))
        support=selected.get('predictions',{}).get(source,{}).get('supported')
        preview['selection']=dict(source=source,reason=selected['reason'],
            fallback_used=self.mode=='revised' and source=='current',forecast_supported=support)
        preview['provenance']['source_lane']=source
        preview['timing']=dict(planning_wall_s=time.perf_counter()-started,selection_s=selection_s,
            current_request_s=clock.get('current'),expanded_request_s=clock.get('expanded'),
            parallel_lanes=len(self._lanes),budget_per_lane_s=BUDGET_S,
            shared_current_lane=False,worker_reused={k:s.get('worker_reused') for k,s in sites.items()})
        preview['reason']=None if request is not None else 'No completely checked shot was ready within the planning limit.'
        preview['status']='feasible' if request is not None else 'unresolved'
        if request is None:
            atomic(directory/'preview.json',preview);return preview,None
        choice=sites[source]['choice']
        preview.update(candidate_pool=choice['candidate_pool'],route_intent=choice['intended_route'],
            prediction=choice['prediction'],candidate_counts={
                name:dict(proposed=len(stage['proposals']),admitted=len(stage['admitted']))
                for name,stage in sites[source]['plan'].items()})
        mirrored=copy_proof_closure(directory/'proofs'/source,directory/'native-heading',request)
        if mirrored!=proofs[source]:raise ValueError('Selected proof mirror differs')
        preview['configuration']=_configuration(self._engine,request)
        atomic(directory/'request.json',request);request_sha256=sha(directory/'request.json')
        preview['provenance'].update(request_sha256=request_sha256,
            selected_proofs_sha256=digest(mirrored),selection_sha256=sha(directory/'selection.json'))
        preview['timing']['planning_wall_s']=time.perf_counter()-started
        atomic(directory/'preview.json',preview)
        return preview,_PreparedShot(directory,request_sha256,copy.deepcopy(preview))

    def close(self):
        with self._plan_lock:
            self._closed=True
            self._pool.shutdown(wait=True,cancel_futures=True)
            for lane in self._lanes.values():lane.close()
