import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {webcrypto,createHash} from 'node:crypto';
import {drivenFresh50Ready,renderDrivenFresh50,drivenReplayPointer,loadDrivenReplay,InteractivePhysics,physicsPlanners,physicsPlannerHelp,physicsPreviewExplanation} from '../web/interactive-physics.mjs';
const hash='a'.repeat(64),parameters=()=>({board_center_m:[.6,0,.4],release_center_m:[.6,0,.8],board_tilt_deg:25,drop_gap_m:.36,board_heading_offset_deg:0,board_twist_deg:0,q10_rad:[0,0,0,0,0,0],q14_rad:[0,0,0,0,0,0]});
function data(){
 const results=Array.from({length:60},(_,i)=>{
  const fresh=i<50,caseId=fresh?`fresh-${String(i+1).padStart(2,'0')}`:String(i-49).padStart(2,'0'),id=fresh?caseId:`preserve-${caseId}`,admitted=i!==0,released=i>1,capture=i>3;
  return {id,case:caseId,cohort:fresh?'fresh':'preservation',bucket_xy_m:[.1+i*.01,-.3],admitted,released,capture,invalid_physics:i===2,retention_s:capture?1:0,outcome:i===0?'setup_declined':i===1?'release_blocked':i===2?'invalid_physics':capture?'table_assisted':'flight_miss',reason:i===1?'settle_timeout':null,planning_s:fresh?i+1:null,parameters:admitted?parameters():null,replay_url:admitted?`/api/driven-fresh50-replays/${id}`:null,replay_sha256:admitted?hash:null};
 });
 return {version:'sircus-driven-fresh50-display-v1',status:'completed',audit_status:'passed',positions:50,control_positions:10,attempts_per_position:1,physics_substeps:64,planner_id:'motion',training_performed:false,promoted:false,checks_count:400,results,provenance:Object.fromEntries(['report_sha256','audit_sha256','contract_sha256','positions_sha256','replay_manifest_sha256'].map(k=>[k,hash]))};
}
class Element{constructor(tag,doc){this.tagName=tag;this.ownerDocument=doc;this.children=[];this.textContent='';}append(...n){this.children.push(...n);}replaceChildren(...n){this.children=n;}querySelector(s){return this.slots[s.match(/="([^"]+)"/)[1]];}}
const walk=n=>[n,...n.children.flatMap(walk)];
function panel(){const doc={createElement:t=>new Element(t,doc)},root=new Element('section',doc);root.slots=Object.fromEntries(['counts','timing','positions','controls','status','summary','controls-summary','timing-note','scope','proof'].map(k=>[k,new Element('div',doc)]));return root;}
test('fresh50 requires exactly50 unique fresh positions and10 separate controls under audited native64',()=>{
 assert.equal(drivenFresh50Ready(data()),true);
 for(const change of [d=>d.audit_status='pending',d=>d.physics_substeps=128,d=>d.attempts_per_position=2,d=>d.planner_id='revised',d=>d.promoted=true,d=>d.training_performed=true,d=>d.results.pop(),d=>d.results[0].case='fresh-51',d=>d.results[1].case=d.results[0].case,d=>d.results[50].bucket_xy_m=d.results[0].bucket_xy_m,d=>d.results[0].planning_s=null,d=>d.results[50].planning_s=0,d=>d.results[4].parameters=null,d=>d.results[4].replay_url='/api/driven-last-miss-replays/fresh-05']){
  const d=data();change(d);assert.equal(drivenFresh50Ready(d),false);
 }
});
test('false captures, missing replay evidence and inconsistent blocked states fail closed',()=>{
 for(const change of [d=>d.results[0].capture=true,d=>d.results[1].released=true,d=>d.results[2].capture=true,d=>d.results[4].retention_s=.9,d=>d.results[4].replay_sha256='bad',d=>d.results[1].retention_s=.5]){
  const d=data();change(d);if(change.toString().includes('released=true'))d.results[1].admitted=false;assert.equal(drivenFresh50Ready(d),false);
 }
});
test('capture rate includes declines, blocks and invalid simulations while controls stay out of50',()=>{
 const d=data(),root=panel();d.summary={captures:999};renderDrivenFresh50(root,d,()=>{});
 assert.match(root.slots.summary.textContent,/46\/50 first attempts \(92%\).*1 setup declines, 1 withheld releases, 1 invalid simulations and 1 other released misses/);
 assert.match(root.slots['controls-summary'].textContent,/10\/10 known successful settings.*excluded from the fresh-position capture rate/);
 assert.equal(walk(root.slots.positions).find(n=>n.tagName==='tbody').children.length,50);assert.equal(walk(root.slots.controls).find(n=>n.tagName==='tbody').children.length,10);
 assert.match(root.slots.scope.textContent,/not a matched comparison.*Earlier results are unchanged.*idealized/);
});
test('timing derives from all50 planning calls including declined requests and excludes fixed controls',()=>{
 const root=panel();renderDrivenFresh50(root,data());
 const rows=walk(root.slots.timing).find(n=>n.tagName==='tbody').children.map(n=>n.children.map(c=>c.textContent));
 assert.deepEqual(rows,[['Mean','25.50'],['Median','25.50'],['90th percentile','45.00'],['Maximum','50.00']]);
 assert.match(root.slots['timing-note'].textContent,/including declined.*excludes GPU queue wait.*no new planning time/);
});
test('all measured misses and blocked attempts replay explicitly with exact settings and no auto-fetch',()=>{
 const d=data(),root=panel(),loaded=[];renderDrivenFresh50(root,d,r=>loaded.push(r));assert.equal(loaded.length,0);
 const buttons=walk(root.slots.positions).filter(n=>n.tagName==='button');assert.equal(buttons.length,49);buttons[0].onclick();buttons[2].onclick();assert.equal(loaded[0].case,'fresh-02');assert.equal(loaded[0].released,false);assert.equal(loaded[1].case,'fresh-04');assert.equal(loaded[1].capture,false);assert.ok(loaded.every(r=>r.mode==='driven'));
 assert.equal(walk(root.slots.controls).filter(n=>n.tagName==='button').length,10);
 const exact=walk(root.slots.positions).find(n=>n.tagName==='pre');assert.deepEqual(JSON.parse(exact.textContent),{bucket_xy_m:d.results[1].bucket_xy_m,...d.results[1].parameters});
 const saved=root.slots.positions.children[0];renderDrivenFresh50(root,structuredClone(d),()=>{});assert.equal(root.slots.positions.children[0],saved);
 renderDrivenFresh50(root,{...d,audit_status:'pending'});assert.equal(root.slots.positions.children.length,0);assert.equal(root.slots.summary.textContent,'');
});
test('fresh50 replay namespace uses exact-byte checksum and measured release state validation',async()=>{
 for(const id of ['../file','%2e%2e','UPPER','-bad','a'.repeat(81)])assert.equal(drivenReplayPointer({replay_url:`/api/driven-fresh50-replays/${id}`,replay_sha256:hash}),false);
 const row=data().results[1],frame=t=>({time:t,phase:t?'blocked':'approach',q10:[0,0],q14:[0,0],link_positions10:[[0,0,0],[.6,0,.8]],link_positions14:[[1.3,0,0],[.6,0,.4]],board_center_m:[.6,0,.4],board_quaternion_wxyz:[1,0,0,0],ball:[.6,0,.8]});
 const value={status:'blocked',bucket_xy_m:row.bucket_xy_m,capture:false,provenance:{substeps:64},motion_trace:{version:'sircus-driven-motion-trace-v1',frames:[frame(0),frame(1)],released:false,release_time:null}};
 const bytes=new TextEncoder().encode(JSON.stringify(value));row.replay_sha256=createHash('sha256').update(bytes).digest('hex');
 assert.deepEqual(await loadDrivenReplay({...row,mode:'driven'},{subtle:webcrypto.subtle,fetcher:async()=>new Response(bytes)}),value);
 row.replay_sha256=hash;await assert.rejects(loadDrivenReplay({...row,mode:'driven'},{subtle:webcrypto.subtle,fetcher:async()=>new Response(bytes)}),/checksum/);
});
test('motion choice is advertised-only and never changes revised/held defaults or starts a request',async()=>{
 const caps={enabled:true,default_planner:'revised',planners:[{id:'motion'},{id:'revised'},{id:'hybrid'},{id:'classic'}],motion_modes:['held','driven'],default_motion_mode:'held'};
 assert.equal(physicsPlanners(caps).defaultPlanner,'revised');assert.match(physicsPlanners(caps).choices[0].label,/Motion-aware/);assert.ok(!physicsPlanners({planners:[{id:'revised'}],default_planner:'revised'}).choices.some(r=>r.id==='motion'));
 assert.match(physicsPlannerHelp('motion'),/three settings.*fallback.*not new model training/);
 const calls=[],reply=value=>({ok:true,json:async()=>value});let handler=()=>reply(caps);
 const client=new InteractivePhysics({fetcher:async(url,options)=>{calls.push({url,options});return handler(url,options);},schedule:()=>0,cancel:()=>{}});
 await client.initialize();assert.equal(client.planner,'revised');assert.equal(client.motionMode,'held');const before=calls.length;assert.equal(client.selectPlanner('motion'),true);assert.equal(calls.length,before);
 const xy=[.6,-.3],preview={planner:'motion',status:'feasible',bucket_xy_m:xy,configuration:{board_center_m:[.6,0,.4],board_quaternion_wxyz:[1,0,0,0],release_center_m:[.6,0,.7],q10:[0,1],q14:[1,0],link_positions10:[[0,0,0],[.6,0,.7]],link_positions14:[[1.3,0,0],[.6,0,.4]]}};
 handler=url=>reply(url.endsWith('/plan')?{id:'motion-job',planner:'motion'}:{id:'motion-job',planner:'motion',state:'ready',bucket_xy_m:xy,preview});
 await client.plan(xy);await new Promise(resolve=>setImmediate(resolve));assert.equal(client.canDrop,true);
 assert.equal(client.selectPlanner('revised'),true);assert.equal(client.canDrop,false);assert.equal(await client.drop(),false);assert.ok(!calls.some(c=>c.url.endsWith('/drop')));
 assert.match(physicsPreviewExplanation({state:'ready',planner:'motion',preview}),/Motion-aware planner.*not report/);
 preview.selection={source:'current',reason:'preserved_baseline_unknown_prediction'};assert.match(physicsPreviewExplanation({state:'ready',planner:'motion',preview}),/Current checked shot retained.*not a confirmed capture/);
});
test('exact confirmed motion preview distinguishes prior evidence from a new result',()=>{
 const snapshot={state:'ready',planner:'motion',preview:{selection:{source:'confirmed_motion_exact',reason:'exact_confirmed_position_rechecked'}}};
 assert.match(physicsPreviewExplanation(snapshot),/exact bucket position.*previously confirmed.*complete approach path.*final arm poses.*not a new drop result or evidence for other bucket positions/);
 snapshot.planner='revised';assert.doesNotMatch(physicsPreviewExplanation(snapshot),/previously confirmed/);
 snapshot.planner='motion';snapshot.preview.selection.reason='unknown';assert.doesNotMatch(physicsPreviewExplanation(snapshot),/previously confirmed/);
});
test('panel wiring is additive and replay callback never submits a plan or drop',()=>{
 const app=readFileSync(new URL('../web/app.js',import.meta.url),'utf8'),html=readFileSync(new URL('../web/index.html',import.meta.url),'utf8');
 assert.ok(html.indexOf('id="drivenFresh50"')<html.indexOf('id="drivenLastMiss"'));assert.equal((app.match(/renderDrivenFresh50\(\$\('drivenFresh50'\)/g)||[]).length,2);
 const fn=app.slice(app.indexOf('function replayDrivenFresh50('),app.indexOf('function replayDrivenLastMiss('));assert.match(fn,/drivenFresh50ReplayStatus/);assert.match(fn,/replayDrivenComparison/);assert.doesNotMatch(fn,/\.plan\(|\.drop\(|fetch\(/);
});
