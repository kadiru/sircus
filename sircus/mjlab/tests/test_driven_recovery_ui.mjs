import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {webcrypto,createHash} from 'node:crypto';
import {drivenRecoveryReady,renderDrivenRecovery,drivenReplayPointer,loadDrivenReplay} from '../web/interactive-physics.mjs';
const hash='a'.repeat(64),positions={'04':[.9319,-.04985],'06':[1.18897,-.18357]};
const parameters=()=>({board_center_m:[.6,-.05,.4],release_center_m:[.6,-.05,.7],board_tilt_deg:30,drop_gap_m:.26,board_heading_offset_deg:0,board_twist_deg:0,q10_rad:[0,0,0,0,0,0],q14_rad:[1,0,0,0,0,0],board_quaternion_wxyz:[1,0,0,0],dropper_quaternion_wxyz:[1,0,0,0]});
function row(id,caseId,kind,{stage='search',capture=false,admitted=true,released=admitted,repeat=null,parent_id=null}={}){
 return {id,case:caseId,kind,stage,capture,admitted,released,repeat,parent_id,invalid_physics:false,retention_s:capture?1:0,outcome:!admitted?'setup_declined':!released?'release_blocked':capture?'direct':'flight_miss',reason:null,bucket_xy_m:positions[caseId]||[Number(caseId)/100,-.3],parameters:parameters(),replay_url:admitted?`/api/driven-recovery-replays/${id}`:null,replay_sha256:admitted?hash:null};
}
function data(){
 const results=[];
 for(const c of ['04','06']){
  results.push(row(`original-${c}`,c,'original'));
  results.push(row(`search-${c}-01`,c,'search',{capture:true}));
  results.push(row(`search-${c}-02`,c,'search',{admitted:false}));
  results.push(row(`search-${c}-03`,c,'search',{released:false}));
  for(let repeat=1;repeat<=3;repeat++){
   results.push(row(`control-${c}-${repeat}`,c,'original',{stage:'confirmation',repeat}));
   results.push(row(`repeat-${c}-${repeat}`,c,'confirmation',{stage:'confirmation',repeat,parent_id:`search-${c}-01`,capture:c==='04'||repeat===1}));
  }
 }
 for(const c of ['01','02','03','05','07','08','09'])results.push(row(`preserve-${c}`,c,'preservation',{capture:true}));
 return {version:'sircus-driven-recovery-display-v1',status:'completed',audit_status:'passed',phase:'confirmation',physics_substeps:64,training_performed:false,promoted:false,checks_count:200,results,provenance:Object.fromEntries(['report_sha256','audit_sha256','contract_sha256','replay_manifest_sha256'].map(k=>[k,hash]))};
}
class Element{constructor(tag,doc){this.tagName=tag;this.ownerDocument=doc;this.children=[];this.textContent='';}append(...n){this.children.push(...n);}replaceChildren(...n){this.children=n;}querySelector(s){return this.slots[s.match(/="([^"]+)"/)[1]];}}
const walk=n=>[n,...n.children.flatMap(walk)];
function panel(){const doc={createElement:t=>new Element(t,doc)},root=new Element('section',doc);root.slots=Object.fromEntries(['targets','repeats','controls','attempts','status','summary','controls-summary','known-miss','scope','proof'].map(k=>[k,new Element('div',doc)]));return root;}
test('report requires audited native64 outcomes and honest request denominators',()=>{
 assert.equal(drivenRecoveryReady(data()),true);
 for(const edit of [x=>x.audit_status='pending',x=>x.physics_substeps=128,x=>x.training_performed=true,x=>x.promoted=true,x=>x.checks_count=0,x=>x.results[1].retention_s=.5,x=>x.results[2].released=true,x=>x.results[3].capture=true,x=>x.results[1].invalid_physics=true,x=>x.results[1].id=x.results[0].id,x=>x.results[1].parameters.board_tilt_deg=NaN]){
  const d=data();edit(d);assert.equal(drivenRecoveryReady(d),false);
 }
});
test('fresh repeats belong to the exact successful search setting and target',()=>{
 for(const edit of [r=>r.parent_id='unknown',r=>r.parent_id='search-04-02',r=>r.parameters.board_tilt_deg+=.01,r=>r.parameters.q14_rad[0]+=.01,r=>r.bucket_xy_m[0]+=.001]){
  const d=data(),r=d.results.find(r=>r.kind==='confirmation');r.bucket_xy_m=r.bucket_xy_m.slice();edit(r);assert.equal(drivenRecoveryReady(d),false);
 }
});
test('summary separates search captures, complete fresh repeats, original controls and seven preserved positions',()=>{
 const root=panel(),d=data();renderDrivenRecovery(root,d,()=>{});
 assert.match(root.slots.summary.textContent,/6 new settings.*2 captured.*2 were declined.*2 were not released.*1 setting passed.*1\/2/);
 assert.match(root.slots['controls-summary'].textContent,/7\/7 positions tested, 7 \/ 7 captures.*do not count toward recovery/);
 assert.match(root.slots.scope.textContent,/Historical 9\/10 held versus 7\/10 driven results are unchanged/);
 const headings=walk(root.slots.targets).filter(n=>n.tagName==='th').map(n=>n.textContent);assert.ok(headings.includes('Original · fresh controls'));
 const rows=walk(root.slots.attempts);assert.ok(rows.some(n=>n.textContent==='Setup declined'));assert.ok(rows.some(n=>n.textContent==='Release withheld'));
 assert.equal(rows.filter(n=>n.tagName==='tbody')[0].children.length,d.results.length);
});
test('search-only publication does not claim a corrected repeatable solution',()=>{
 const d=data();d.phase='search';d.results=d.results.filter(r=>r.stage==='search');assert.equal(drivenRecoveryReady(d),true);
 const root=panel();renderDrivenRecovery(root,d,()=>{});assert.match(root.slots.status.textContent,/fresh confirmation pending/);assert.match(root.slots.summary.textContent,/0 settings passed.*0\/2/);
 assert.match(walk(root.slots.repeats).map(n=>n.textContent).join(' '),/No fresh repeats.*not repeatability evidence/);
});
test('every exact requested setting is inspectable and replay occurs only after explicit click',()=>{
 const root=panel(),d=data(),loaded=[];renderDrivenRecovery(root,d,r=>loaded.push(r));assert.equal(loaded.length,0);
 const buttons=walk(root.slots.attempts).filter(n=>n.tagName==='button');assert.equal(buttons.length,d.results.filter(r=>r.admitted).length);buttons[0].onclick();assert.equal(loaded[0].id,d.results[0].id);assert.equal(loaded[0].mode,'driven');
 const exact=walk(root.slots.attempts).find(n=>n.tagName==='pre');assert.deepEqual(JSON.parse(exact.textContent),{bucket_xy_m:d.results[0].bucket_xy_m,...d.results[0].parameters});
 const first=root.slots.attempts.children[0];renderDrivenRecovery(root,structuredClone(d),()=>{});assert.equal(root.slots.attempts.children[0],first);
 renderDrivenRecovery(root,{...d,audit_status:'pending'});assert.equal(root.slots.attempts.children.length,0);
});
test('new lazy route is precisely bounded and preserves the historical route',()=>{
 assert.equal(drivenReplayPointer({replay_url:'/api/driven-recovery-replays/search-04-01',replay_sha256:hash}),true);
 assert.equal(drivenReplayPointer({replay_url:'/api/driven-replays/01-driven',replay_sha256:hash}),true);
 for(const id of ['-leading','UPPER','has_underscore','../file','%2e%2e','two/parts','query?x=1','a'.repeat(81)])assert.equal(drivenReplayPointer({replay_url:`/api/driven-recovery-replays/${id}`,replay_sha256:hash}),false);
 for(const prefix of ['/api/driven-recovery/','https://example.com/api/driven-recovery-replays/'])assert.equal(drivenReplayPointer({replay_url:`${prefix}search-04-01`,replay_sha256:hash}),false);
});
test('new recovery recording uses the existing checksum and measured-motion identity validation',async()=>{
 const r=row('search-04-01','04','search',{capture:true}),frame=t=>({time:t,phase:t?'flight':'settle',q10:[0,0,0,0,0,0],q14:[0,0,0,0,0,0],link_positions10:[[0,0,0],[.6,0,.7]],link_positions14:[[1.3,0,0],[.6,0,.4]],board_center_m:[.6,0,.4],board_quaternion_wxyz:[1,0,0,0],ball:[.6,0,.7]});
 const replay={status:'completed',capture:true,bucket_xy_m:r.bucket_xy_m,provenance:{substeps:64},motion_trace:{version:'sircus-driven-motion-trace-v1',frames:[frame(0),frame(1)],released:true,release_time:.5}};
 const bytes=new TextEncoder().encode(JSON.stringify(replay));r.replay_sha256=createHash('sha256').update(bytes).digest('hex');r.mode='driven';const calls=[];
 const result=await loadDrivenReplay(r,{subtle:webcrypto.subtle,fetcher:async(url,options)=>{calls.push({url,options});return {ok:true,headers:{get:()=>String(bytes.length)},arrayBuffer:async()=>bytes.buffer};}});
 assert.deepEqual(result,replay);assert.equal(calls.length,1);assert.equal(calls[0].url,r.replay_url);assert.equal(calls[0].options.method,'GET');
});
test('additive panel reuses measured replay, phase jumps and read-only requests without changing old controls',()=>{
 const app=readFileSync(new URL('../web/app.js',import.meta.url),'utf8'),html=readFileSync(new URL('../web/index.html',import.meta.url),'utf8');
 assert.ok(html.indexOf('id="drivenRecovery"')<html.indexOf('id="drivenMotionComparison"'));
 assert.equal((app.match(/renderDrivenRecovery\(\$\('drivenRecovery'\)/g)||[]).length,2);
 const handler=app.slice(app.indexOf('function replayDrivenRecovery('),app.indexOf('async function replayDrivenComparison('));assert.match(handler,/replayDrivenComparison/);assert.doesNotMatch(handler,/\.plan\(|\.drop\(|fetch\(/);
 assert.match(app,/measuredMotionMarkers\(result\)/);assert.match(html,/id="drivenRecoveryReplayStatus"/);
});

test('fresh repeats cannot inflate counts by reusing a repeat index or changing an original control',()=>{
 const duplicate=data(),repeat=duplicate.results.filter(r=>r.kind==='confirmation'&&r.case==='04');repeat[1].repeat=repeat[0].repeat;assert.equal(drivenRecoveryReady(duplicate),false);
 const changed=data(),control=changed.results.find(r=>r.kind==='original'&&r.stage==='confirmation');control.parameters.board_tilt_deg++;assert.equal(drivenRecoveryReady(changed),false);
});
test('seven fresh preservation controls and the additional known miss stay outside target recovery',()=>{
 const d=data();for(const c of ['01','02','03','05','07','08','09'])d.results.push(row(`fresh-preserve-${c}`,c,'preservation',{stage:'confirmation',capture:true,repeat:1}));
 d.results.push(row('fresh-known-miss-10','10','original',{stage:'confirmation',repeat:1}));assert.equal(drivenRecoveryReady(d),true);
 const root=panel();renderDrivenRecovery(root,d,()=>{});assert.match(root.slots['controls-summary'].textContent,/7\/7 positions tested, 14 \/ 14 captures.*Initial checks: 7 \/ 7; fresh checks: 7 \/ 7/);
 assert.match(root.slots['known-miss'].textContent,/case 10.*0 \/ 1 captures.*outside the two correction targets/);assert.match(root.slots.summary.textContent,/1\/2 target positions/);
});


test('prominent before/after replays use first fresh repeats, never search or favorable later outcomes',()=>{
 const d=data(),root=panel(),loaded=[];d.results.reverse();renderDrivenRecovery(root,d,r=>loaded.push(r));
 assert.deepEqual(loaded,[]);
 const buttons=walk(root.slots.repeats).filter(n=>n.tagName==='button');
 assert.equal(buttons.length,4);
 for(const button of buttons)button.onclick();
 assert.deepEqual(loaded.map(r=>r.id),['control-06-1','repeat-06-1','control-04-1','repeat-04-1']);
 assert.ok(loaded.every(r=>r.stage==='confirmation'&&r.mode==='driven'));
 assert.equal(buttons.filter(b=>b.textContent==='Replay original miss').length,2);
 assert.equal(buttons.filter(b=>b.textContent==='Replay corrected shot').length,2);
});
test('before/after labels disclose a capturing control and withheld corrected release without inventing a miss',()=>{
 const d=data(),root=panel(),loaded=[];
 const original=d.results.find(r=>r.id==='control-04-1');original.capture=true;original.retention_s=1;original.outcome='direct';
 const corrected=d.results.find(r=>r.id==='repeat-04-1');corrected.released=false;corrected.capture=false;corrected.retention_s=0;corrected.outcome='release_blocked';
 renderDrivenRecovery(root,d,r=>loaded.push(r));
 const buttons=walk(root.slots.repeats).filter(n=>n.tagName==='button');
 assert.equal(buttons[0].textContent,'Replay original control');buttons[1].onclick();assert.equal(loaded[0].id,'repeat-04-1');
 assert.match(walk(root.slots.repeats).map(n=>n.textContent).join(' '),/Fresh repeat 1 · Release withheld/);
});
test('unavailable first-fresh replay does not substitute another repeat or search recording',()=>{
 const d=data(),root=panel();d.results.find(r=>r.id==='control-04-1').replay_url=null;
 renderDrivenRecovery(root,d,()=>{});
 const nodes=walk(root.slots.repeats);assert.equal(nodes.filter(n=>n.tagName==='button').length,3);
 assert.ok(nodes.some(n=>n.textContent==='Recording unavailable'));
});
