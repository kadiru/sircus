"""Frozen ten-placement acceptance of the actual revised/current loopback API.

Only ``run`` sends plan/drop requests. Coordinates, source bytes, order and model
are frozen before the first drop. Each exact preview is saved before its one
release; prior outcomes never enter the next request. Native scoring is v4/64.
"""
from __future__ import annotations
import argparse
from collections import Counter
import copy
import fcntl
import json
import math
from pathlib import Path
import time
from urllib.parse import quote

from .benchmark_verify import Checks, contained, digest, read, sha
from .interactive_fast_check import save, coordinates, latency, poll
from .interactive_physics_check import Client, _bounds, _finite, _require, sample_positions

VERSION='sircus-revised-interactive-acceptance-v1'
AUDIT_VERSION='sircus-revised-interactive-independent-audit-v1'
METHODS=('hybrid','revised')
SEED=2026120911
COUNT=10
FINAL={'completed','no_setup','failed','expired','unreleased_uncertain'}
SCOPE=('Actual HTTP API integration acceptance: ten geometry-stratified fresh placements, one attempt per planner/placement; '
       'native64 board-first/v4 capture scoring, unchanged weights and rule, held endpoints. Sequential independently planned requests, '
       'not shared-current paired CPU lanes. Historical matched controls are inherited, not rerun. No training or hardware validation.')


def ordered_rows(placements):
    return [dict(p,planner=m,state='pending') for i,p in enumerate(placements) for m in (METHODS if i%2==0 else METHODS[::-1])]


def comparison_binding(args):
    from .preserved_shot_study import audited_binding
    binding=audited_binding(args.comparison_study,args.comparison_audit)
    contract=read(args.comparison_study/'contract.json');receipt=read(args.comparison_audit)
    _require(contract['version']=='sircus-revised-rule-comparison-v1' and contract['physics_substeps']==64
        and receipt['version']=='sircus-revised-rule-independent-audit-v1' and receipt['stage']=='audit',
        'Expected completed independent revised-rule native64 comparison')
    _require(receipt['comparison']==read(args.comparison_study/'report.json')['comparison'],'Comparison receipt changed')
    manifest=read(args.comparison_study/'evidence-manifest.json')
    for name in ('contract.json','layouts.json','calibration.json','current-checkpoint.json','training-prior.json','setup-home.json'):
        _require(sha(args.comparison_study/name)==manifest[name],'Audited input changed: '+name)
    return binding,contract


def source_manifest():
    from .corrected_grid import source_manifest as inventory
    return inventory(Path(__file__).resolve().parents[2])


def expected_provenance(frozen):
    return dict(scene_sha256=frozen['geometry']['scene_sha256'],simulation_only=True,substeps=64,required_retention_s=1.,
        scoring_version='sircus-board-first-native-capture-v4',
        revised_comparison_report_sha256=frozen['comparison_binding']['report_sha256'],
        revised_comparison_audit_sha256=frozen['comparison_binding']['audit_sha256'],
        computational_source_sha256=digest(frozen['source_sha256']))


def freeze(args):
    from .intergrid_proposer_plan import _grid_points
    binding,contract=comparison_binding(args)
    archived=read(args.comparison_study/'layouts.json');geometry=archived['provenance']['geometry']
    known=coordinates(archived);history={}
    for root in dict.fromkeys([*args.history_evidence,args.evidence_root]):
        _require(root.is_dir(),'Historical evidence root must exist: '+str(root))
        for pattern in ('**/request.json','**/preview.json','**/plan.json','**/positions.json'):
            for path in sorted(root.glob(pattern)):
                known.update(coordinates(read(path)));history[str(path.resolve())]=sha(path)
    caps=Client(args.base_url).request()
    _require(set(METHODS)<={row['id'] for row in caps.get('planners',[])},'Current fallback and revised planner must both be available')
    bounds=_bounds(caps);_,grid=_grid_points(None);grid={k:list(v) for k,v in grid.items()}
    placements=sample_positions(geometry,grid,sorted(known),bounds,SEED)
    _require(len(placements)==COUNT,'Exactly ten fresh placements required')
    args.output.mkdir(parents=True,exist_ok=False)
    frozen=dict(version=VERSION,seed=SEED,placements=placements,positions_sha256=digest(placements),
        minimum_separation_m=.005,excluded_coordinates_m=sorted(known),excluded_coordinates_sha256=digest(sorted(known)),
        history_files=history,comparison_binding=binding,source_sha256=source_manifest(),
        geometry=geometry,grid=grid,bounds=bounds,scene=contract['scene'],identity=contract['identity'],
        calibration=read(args.comparison_study/'calibration.json'),prior=read(args.comparison_study/'training-prior.json'),
        home=read(args.comparison_study/'setup-home.json'),revised_rule=contract['revised_rule'],
        current_checkpoint_sha256=sha(args.comparison_study/'current-checkpoint.json'),
        inherited_controls=read(args.comparison_study/'report.json')['controls'],
        base_url=args.base_url,evidence_root=str(args.evidence_root.resolve()),assets=str(args.assets.resolve()),
        existing_native_files=native_inventory(args.evidence_root),
        physics_substeps=64,attempts_per_method_per_position=1,maximum_comparison_drops=20,
        timing_protocol='Separate sequential HTTP plan requests; revised computes two concurrent CPU lanes; unequal CPU cost.',scope=SCOPE)
    save(args.output/'positions.json',frozen)
    report=dict(version=VERSION,status='initialized',audit_status='pending',scope=SCOPE,
        positions_sha256=sha(args.output/'positions.json'),results=ordered_rows(placements),guards=dict(duplicate=False,stale=False))
    publish(args,report)


def load_frozen(args):
    report=read(args.output/'report.json');frozen=read(args.output/'positions.json')
    _require(report['positions_sha256']==sha(args.output/'positions.json'),'Frozen configuration changed')
    _require(frozen['version']==VERSION and frozen['seed']==SEED and frozen['base_url']==args.base_url
        and frozen['evidence_root']==str(args.evidence_root.resolve()) and frozen['assets']==str(args.assets.resolve()),'Acceptance target changed')
    _require(frozen['source_sha256']==source_manifest(),'Frozen computational source changed')
    binding,contract=comparison_binding(args)
    _require(binding==frozen['comparison_binding'] and contract['revised_rule']==frozen['revised_rule'],'Audited rule changed')
    _require(digest(frozen['placements'])==frozen['positions_sha256'] and digest(frozen['excluded_coordinates_m'])==frozen['excluded_coordinates_sha256'],'Coordinate evidence changed')
    _require(sample_positions(frozen['geometry'],frozen['grid'],frozen['excluded_coordinates_m'],frozen['bounds'],SEED)==frozen['placements'],'Fresh placements cannot be reproduced')
    for path,checksum in frozen['history_files'].items():_require(sha(Path(path))==checksum,'Historical coordinate evidence changed')
    expected=ordered_rows(frozen['placements'])
    _require(len(report['results'])==20 and all(all(row[k]==original[k] for k in ('case','region','bucket_xy_m','planner'))
        for row,original in zip(report['results'],expected,strict=True)),'Attempt order or target changed')
    return frozen,report


def verify_preview(preview,xy,planner,frozen):
    from .interactive_physics_check import verify_preview as poses
    poses(dict(preview,candidate_pool='base'),xy)
    _require(preview['planner']==planner and all(preview['provenance'].get(k)==v for k,v in expected_provenance(frozen).items()),'Preview differs from frozen backend source/model/scoring')
    source=preview['provenance']['source_lane']
    _require(source in ('current','expanded') and (planner!='hybrid' or source=='current'),'Current fallback must preserve current checked command')
    _require(_finite(preview['timing']['planning_wall_s']) and preview['timing']['planning_wall_s']>=0,'Invalid backend request wall time')


def verify_decline(preview,xy,planner,frozen):
    _require(preview['bucket_xy_m']==xy and preview['planner']==planner and preview['status'] in ('blocked','unresolved')
        and preview.get('configuration') is None,'Decline must retain target/method and expose no command')
    _require(all(preview['provenance'].get(k)==v for k,v in expected_provenance(frozen).items()),'Decline provenance changed')


def verify_result(result,preview,xy):
    _require((result['status'],result['bucket_xy_m'],result['configuration'])==('completed',xy,preview['configuration']),'Drop must use exact preview')
    _require(type(result['capture']) is bool and _finite(result['retention_s']) and result['retention_s']>=0,'Valid measured capture/retention required')
    _require(not result['capture'] or result['retention_s']>=1-1e-12,'Capture requires continuous one-second retention')
    _require(all(result['provenance'].get(k)==v for k,v in preview['provenance'].items()),'Drop lost frozen provenance')
    _require(result['scalar_score_audit_passed'] is True and result['scoring_version']=='sircus-board-first-native-capture-v4','Independent native v4 scoring required')
    timeline=result['trajectory'];_require(len(timeline)>=2,'Measured trajectory required')
    _require(timeline[0]['time']==0 and math.dist(timeline[0]['ball'],preview['configuration']['release_center_m'])<=3e-6,'Release center differs from preview')
    previous=-1
    for p in timeline:
        _require(_finite(p['time']) and previous<p['time']<=4+1e-9 and len(p['ball'])==3 and all(map(_finite,p['ball'])),'Invalid measured timeline')
        previous=p['time']


def summarize(rows):
    methods={}
    for method in METHODS:
        own=[r for r in rows if r['planner']==method];completed=[r for r in own if r['state']=='completed']
        captures=sum(r['result']['capture'] for r in completed)
        invalid=sum(r['result']['outcome']=='invalid_physics' for r in completed)
        methods[method]=dict(positions=10,completed=sum(r['state'] in FINAL for r in own),captures=captures,
            releases=len(completed),capture_rate=captures/10,setup_rejections=sum(r['state']=='no_setup' for r in own),
            invalid_physics=invalid,flight_misses=len(completed)-captures-invalid,
            failed=sum(r['state'] in FINAL-{'completed','no_setup'} for r in own),
            planning=latency([r['planning_s'] for r in own if 'planning_s' in r]),
            backend_request=latency([r['preview']['timing']['planning_wall_s'] for r in own if 'preview' in r]),
            drop=latency([r['drop_s'] for r in own if 'drop_s' in r]))
    paired=dict(both=0,current_only=0,revised_only=0,neither=0)
    for case in {r['case'] for r in rows}:
        pair={r['planner']:r for r in rows if r['case']==case}
        if set(pair)!=set(METHODS) or any(r['state'] not in FINAL for r in pair.values()):continue
        a,b=(pair[m].get('result',{}).get('capture') is True for m in METHODS)
        paired['both' if a and b else 'current_only' if a else 'revised_only' if b else 'neither']+=1
    return methods,paired


def publish(args,report):
    report['updated_at_unix']=time.time()
    report['progress']=dict(completed=sum(r['state'] in FINAL for r in report['results']),planned=20)
    report['comparison'],report['paired']=summarize(report['results'])
    save(args.output/'report.json',report)

def check_row(client, row, frozen, persist, *, timeout_s=900, interval=.5, stale_id=None, before_drop=None):
    """At most one POST /drop, even if interrupted immediately before/after it."""
    if row["state"] in FINAL:
        return
    if row["state"] == "plan_intent":
        raise RuntimeError("Plan submission outcome is unknown; do not automatically create another job")
    if row["state"] == "pending":
        row.update(state="plan_intent", plan_started_unix=time.time())
        persist()
        created = client.request("/plan", body={"bucket_xy_m": row["bucket_xy_m"], "planner": row["planner"]}, expected=202)
        _require(isinstance(created.get("id"), str) and created["id"], "Missing new job ID")
        row.update(state="planning", plan_id=created["id"])
        persist()
    if row["state"] == "planning":
        status = poll(client, row, {"queued", "planning"}, {"ready", "no_setup", "failed", "expired"}, timeout_s, interval)
        row.update(state=status["state"], planning_s=time.time() - row["plan_started_unix"],
                   message=status.get("message"))
        if "preview" in status:
            row["preview"] = status["preview"]
        if row["state"] != "ready":
            if row["state"] == "no_setup":
                verify_decline(row["preview"], row["bucket_xy_m"], row["planner"], frozen)
            persist()
            return
        verify_preview(row["preview"], row["bucket_xy_m"], row["planner"], frozen)
        persist()
    identity = quote(row["plan_id"], safe="")
    if row["state"] == "ready":
        verify_preview(row["preview"], row["bucket_xy_m"], row["planner"], frozen)
        if before_drop is not None:
            before_drop(row, persist)
        if stale_id is not None:
            client.request("/" + quote(stale_id, safe="") + "/drop", body={}, expected=404)
            after = client.request("/" + identity)
            _require(after["state"] == "ready" and after["preview"] == row["preview"], "Stale drop changed current preview")
            row["stale_rejected"] = True
        row.update(state="drop_intent", drop_sent=True, drop_started_unix=time.time())
        persist()
        client.request("/" + identity + "/drop", body={}, expected=202)
        row["state"] = "releasing"
        persist()
    terminal = poll(client, row, {"queued", "running"}, {"completed", "failed", "expired", "ready"}, timeout_s, interval)
    if terminal["state"] == "ready":
        # Intent was durable, but server has no accepted drop. Never retry it.
        row.update(state="unreleased_uncertain", message="Interrupted drop intent was not accepted; no automatic retry.")
        persist()
        return
    row.update(state=terminal["state"], drop_s=time.time() - row["drop_started_unix"], message=terminal.get("message"))
    if row["state"] == "completed":
        result = terminal["result"]
        verify_result(result, row["preview"], row["bucket_xy_m"])
        row.update(result=result, outcome=result["outcome"])
        client.request("/" + identity + "/drop", body={}, expected=409)
        after = client.request("/" + identity)
        _require(after["state"] == "completed" and after["result"] == result, "Duplicate drop changed measured result")
        row["duplicate_rejected"] = True
    persist()


def prepared_directory(row,root):
    expected=row['preview']['provenance']['request_sha256']
    matches=[p for p in root.glob('**/request.json') if sha(p)==expected]
    _require(len(matches)==1,'Preview must bind exactly one saved request')
    directory=matches[0].parent
    _require(directory.parent.name==row['planner'],'Request is outside selected planner namespace')
    return directory


def native_inventory(root):
    return {p.relative_to(root).as_posix():sha(p) for p in sorted(root.rglob('*'))
        if p.is_file() and (p.name in ('measurement.json','drop-started') or p.suffix=='.npz')}


def freeze_prepared(row,root):
    directory=prepared_directory(row,root)
    inventory={p.relative_to(root).as_posix():sha(p) for p in sorted(directory.rglob('*')) if p.is_file()}
    _require(not any(Path(p).name in ('measurement.json','result.json','drop-started') or p.endswith('.npz') for p in inventory),
        'Preview must be frozen before native release, not after observing its outcome')
    required={'plan.json','selection.json','request.json','preview.json'}
    _require(required<={Path(p).name for p in inventory},'Complete decision/proof evidence required before release')
    row['prepared_evidence']=inventory
    row['prepared_evidence_sha256']=digest(inventory)
    row['prepared_frozen_unix']=time.time()


def decision_directory(row,root):
    if row['state']!='no_setup':return prepared_directory(row,root)
    matches=[p.parent for p in (root/row['planner']).glob('interactive-*/preview.json')
        if read(p).get('bucket_xy_m')==row['bucket_xy_m'] and read(p).get('status')==row['preview']['status']]
    _require(len(matches)==1,'Decline must bind exactly one saved planning decision')
    return matches[0]


def audit_decision(row,root,frozen,assets,checks):
    """Reconstruct the live selected source from raw checked commands, without outcomes."""
    from .uncertain_flight_plan import UncertainFlightRanker
    from .revised_rule_audit import verify_available_selection
    from .board_recontact_study import proof_references
    directory=decision_directory(row,root);plans=read(directory/'plan.json');case=read(directory/'selection.json')
    checks.equal(case['errors'],{},'Acceptance must not hide lane/selection exceptions')
    checks.equal(set(plans),{'current'} if row['planner']=='hybrid' else {'current','expanded'},'Exact independently planned lane set')
    checks.equal(case['bucket_xy_m'],row['bucket_xy_m'],'Saved selection target')
    originals={m:plans[m]['choice']['request'] if m in plans else None for m in ('current','expanded')}
    checks.equal(case['originals'],originals,'Both original checked commands preserved')
    for name,site in plans.items():
        checks.equal(site['layout']['bucket_xy_m'],row['bucket_xy_m'],'Raw planner bucket/'+name)
        checks.require(site['status'] in ('completed','deadline'),'Raw planner completed or returned checked prefix/'+name)
        checks.equal(site['method'],'warm_early','Audited raw planner method/'+name)
    ranker=UncertainFlightRanker(frozen['scene'],frozen['calibration']['score_config'],assets,
        read(Path(frozen['comparison_binding']['study'])/'contract.json')['flight_ranking']['rule'])
    verify_available_selection(originals,case['selection'],ranker,checks)
    selected=case['selection']['selected'];preview=row['preview']
    checks.equal(preview['provenance']['source_lane'],selected,'Preview names actual selected source')
    checks.equal(preview['selection']['source'],selected,'Displayed source selection')
    checks.equal(preview['selection']['reason'],case['selection']['reason'],'Displayed source reason')
    for name,request in originals.items():
        if request is None:continue
        queue=[(request[k+'_file'],request[k+'_sha256']) for k in ('context_resolution','prepared_connection')]
        found={}
        while queue:
            file,checksum=queue.pop()
            if file in found:
                checks.equal(found[file],checksum,'Consistent repeated proof');continue
            path=contained(directory/'proofs'/name,file)
            checks.equal(sha(path),checksum,'Selected/original source proof bytes/'+name+'/'+file)
            found[file]=checksum;queue.extend(proof_references(read(path)))
        checks.equal(case['proofs'][name],dict(sorted(found.items())),'Complete transitive source proof closure/'+name)
        if name==selected:
            for file,checksum in found.items():checks.equal(sha(contained(directory/'native-heading',file)),checksum,'Native executes identical checked proof/'+file)
            checks.equal(preview['provenance']['selected_proofs_sha256'],digest(found),'Preview binds selected proof set')
    if selected is None:
        checks.require(not (directory/'request.json').exists() and row['state']=='no_setup','Decline has no executable command')
    else:
        checks.equal(read(directory/'request.json'),originals[selected],'Native request is selected source unchanged')
        checks.equal(preview['provenance']['selection_sha256'],sha(directory/'selection.json'),'Preview binds exact decision')
    return directory


def audit_native(row,root,frozen,assets):
    """Check exact preview/proofs and independently rescore the recorded native trajectory."""
    import numpy as np
    from .board_first_score_oracle import score_trace
    from .table_assisted_score_oracle import score_trace as old_score
    from .table_assisted_env import _same
    from .direct_path_first_audit import verify_heading
    from .confirmed_seed_audit import verify_initial_trace,verify_historical_observation
    from .interactive_physics import _trace
    from .policy64_verify import audit_native_options
    checks=Checks();directory=audit_decision(row,root,frozen,assets,checks)
    inventory=row['prepared_evidence']
    checks.equal(row['prepared_evidence_sha256'],digest(inventory),'Pre-drop preparation snapshot')
    checks.require(row['prepared_frozen_unix']<=row['drop_started_unix'],'Decisions were saved before POST/drop')
    for name,checksum in inventory.items():checks.equal(sha(contained(root,name)),checksum,'Unchanged pre-drop evidence/'+name)
    request=read(directory/'request.json');preview=row['preview'];result=row['result']
    measurement=read(directory/'measurement.json');native=measurement['row'];native_dir=directory/'native-heading'
    checks.equal(measurement['request_sha256'],preview['provenance']['request_sha256'],'Measurement binds preview command')
    checks.equal((request['bucket_xy_m'],native['bucket_xy_m']),(row['bucket_xy_m'],)*2,'Exact bucket placement')
    checks.equal((native['id'],result['provenance']['native_release_id']),(request['id'],)*2,'Exact native release identity')
    checks.equal(native['values'],request['values'],'Unchanged shot values')
    checks.equal((native['native_release'],native['action_substituted'],native['contact_protocol']['substeps']),(True,False,64),'One unchanged native64 release')
    checks.equal((request['selected_q10'],request['selected_q14']),(preview['configuration']['q10'],preview['configuration']['q14']),'Exact previewed joints')
    verify_heading(native,request,native_dir,frozen['scene'],frozen['home'],frozen['prior'],{},checks)
    path=contained(native_dir,native['native_cache_file'])
    checks.equal((sha(path),sha(path)),(native['native_cache_sha256'],result['provenance']['native_cache_sha256']),'Authenticated dense trajectory')
    with np.load(path,allow_pickle=False) as data:arrays={k:data[k] for k in data.files}
    col=native['native_cache_row']
    checks.equal(str(arrays['record_ids'][col]),native['id'],'Unique observed world')
    checks.equal([str(v) for v in arrays['record_ids'] if str(v)],[native['id']],'No hidden releases in native batch')
    checks.require(np.allclose(np.diff(arrays['time_s']),1/(240*64),atol=1e-12,rtol=0),'Actual native64 clock')
    verify_initial_trace(native,arrays,col,checks)
    trace={k:arrays[k][:,col] for k in ('position_m','velocity_m_s','forces_N')}
    for k in ('time_s','dt_s'):
        if k in arrays:trace[k]=arrays[k]
    if 'contact_distance_m' in arrays:trace['contact_distance_m']=arrays['contact_distance_m'][:,col]
    args=frozen['scene'],native['bucket_xy_m'],native['board_normal'],frozen['calibration']['score_config'],trace
    verify_historical_observation(native,old_score(*args),checks)
    score=score_trace(*args);_same(native['board_first_score'],score,'independent v4 native score');checks.count+=len(score)
    checks.equal(native['board_first_scalar_audit_passed'],True,'Producer independent score crosscheck')
    checks.equal(result['outcome'],score['route_class'] if score['route_success'] and not score['invalid_physics'] else 'invalid_physics' if score['invalid_physics'] else 'flight_miss','Displayed route/outcome derives from native v4')
    checks.equal({p.resolve() for p in directory.rglob('*.npz')},{path.resolve()},'Exactly one native trace per single-use request')
    checks.equal((directory/'drop-started').read_text().strip(),preview['provenance']['request_sha256'],'Single-use drop marker binds same request')
    checks.equal(result['capture'],score['route_success'],'Displayed capture uses board-first/v4, including later robot contacts')
    checks.numeric(result['retention_s'],score['max_retention_s'],'Displayed measured retention')
    checks.equal(result['scoring_version'],score['scoring_version'],'Displayed scoring version')
    checks.equal(result['trajectory'],_trace(native_dir,native),'Displayed movie samples come from recorded native positions')
    # The recorded HTTP result may override only outer request-wall timing.
    persisted=read(directory/'result.json')
    for key in ('bucket_xy_m','configuration','capture','outcome','retention_s','trajectory','provenance'):
        checks.equal(result[key],persisted[key],'HTTP/local measured result/'+key)
    audit_native_options(native_dir,frozen['scene'],frozen['calibration']['score_config'],assets,checks)
    return dict(directory=directory.relative_to(root).as_posix(),request_sha256=sha(directory/'request.json'),
        native_release_id=native['id'],native_cache_sha256=sha(path),measurement_sha256=sha(directory/'measurement.json'),
        checks_count=checks.count,independently_rescored=True,capture=score['route_success'],invalid_physics=score['invalid_physics'],
        route=score['route_class'],prepared_evidence_sha256=row['prepared_evidence_sha256'])


def audit(args):
    frozen,report=load_frozen(args)
    _require(all(r['state'] in {'completed','no_setup'} for r in report['results']),'Every attempt must complete or decline without hidden HTTP failures')
    ids=set();traces=[];root=args.evidence_root
    for row in report['results']:
        _require(row['plan_id'] not in ids,'Plan IDs cannot be reused');ids.add(row['plan_id'])
        if row['state']=='completed':
            verify_preview(row['preview'],row['bucket_xy_m'],row['planner'],frozen)
            verify_result(row['result'],row['preview'],row['bucket_xy_m'])
            traces.append(audit_native(row,root,frozen,args.assets))
        else:
            verify_decline(row['preview'],row['bucket_xy_m'],row['planner'],frozen)
            audit_decision(row,root,frozen,args.assets,Checks())
    _require(len({t['native_release_id'] for t in traces})==len(traces),'No native release reused')
    expected=set()
    for trace in traces:
        directory=contained(root,trace['directory'])
        expected.update(p.relative_to(root).as_posix() for p in directory.rglob('*') if p.is_file() and (p.name in ('measurement.json','drop-started') or p.suffix=='.npz'))
    actual=native_inventory(root);before=frozen['existing_native_files']
    _require(all(actual.get(k)==v for k,v in before.items()),'Preexisting native evidence changed')
    _require(set(actual)-set(before)==expected,'No unreported drop markers, measurements or native traces')
    _require(len(traces)<=20,'Twenty-drop cap exceeded')
    _require(any(r.get('duplicate_rejected') for r in report['results']) and any(r.get('stale_rejected') for r in report['results']),
        'Observed duplicate and stale token rejection required')
    comparison,paired=summarize(report['results'])
    receipt=dict(version=AUDIT_VERSION,status='passed',positions_sha256=report['positions_sha256'],results_sha256=digest(report['results']),
        source_sha256=digest(frozen['source_sha256']),checks_count=sum(t['checks_count'] for t in traces),
        native=traces,comparison=comparison,paired=paired,existing_controls='Inherited eighteen passed controls from audited prior50comparison; not rerun',
        maximum_comparison_drops=20,actual_comparison_drops=len(traces),scope=SCOPE)
    save(args.output/'audit.json',receipt)
    report.update(status='completed',audit_status='passed',audit_sha256=sha(args.output/'audit.json'),
        next='Review first-drop capture and actual HTTP latency; ten placements do not establish full-table reliability.')
    publish(args,report)
    return report


def run(args):
    frozen,report=load_frozen(args)
    if report['status']=='completed':return audit(args)
    if 'error' in report:
        report.setdefault('interruptions',[]).append(dict(error=report.pop('error'),observed_at_unix=report.get('updated_at_unix')))
    report.update(status='running',audit_status='pending')
    client=Client(args.base_url)
    def persist():
        report['guards']=dict(duplicate=any(r.get('duplicate_rejected') for r in report['results']),stale=any(r.get('stale_rejected') for r in report['results']))
        publish(args,report)
    def before_drop(row,persist):
        _require(source_manifest()==frozen['source_sha256'],'Code changed before release')
        if 'prepared_evidence' not in row:freeze_prepared(row,args.evidence_root)
        persist()
    try:
        for i,row in enumerate(report['results']):
            previous=next((r['plan_id'] for r in reversed(report['results'][:i]) if 'plan_id' in r),None)
            check_row(client,row,frozen,persist,timeout_s=args.timeout_s,interval=args.poll_s,stale_id=previous,before_drop=before_drop)
            print(json.dumps({k:row[k] for k in ('case','planner','state','outcome') if k in row}),flush=True)
        return audit(args)
    except Exception as exc:
        report.update(status='failed',audit_status='pending',error=f'{type(exc).__name__}: {exc}',
            next='Resume only the saved job; never repeat an uncertain drop.')
        persist();raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('freeze','run','audit'))
    for name in ('comparison-study','comparison-audit','evidence-root','assets','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--history-evidence',type=Path,action='append',default=[])
    parser.add_argument('--base-url',default='http://127.0.0.1:18783')
    parser.add_argument('--timeout-s',type=float,default=900.)
    parser.add_argument('--poll-s',type=float,default=.5)
    args=parser.parse_args()
    if not all(_finite(v) and v>0 for v in (args.timeout_s,args.poll_s)):parser.error('Finite positive polling limits required')
    if args.command=='freeze':freeze(args)
    else:
        with (args.output/'.runner.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            result=run(args) if args.command=='run' else audit(args)
            print(json.dumps(result['comparison']),flush=True)


if __name__=='__main__':main()
