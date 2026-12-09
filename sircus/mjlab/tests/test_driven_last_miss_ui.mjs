import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {webcrypto,createHash} from 'node:crypto';
import {drivenLastMissReady,renderDrivenLastMiss,drivenRecoveryReady,drivenReplayPointer,loadDrivenReplay} from '../web/interactive-physics.mjs';
const hash='a'.repeat(64),controls=['01','02','03','04','05','06','07','08','09'];
function row(id,caseId,kind,{stage='search',capture=false,admitted=true,released=admitted,repeat=0,parent_id=null}={}){
 return {id,case:caseId,kind,stage,capture,admitted,released,repeat,parent_id,invalid_physics:false,retention_s:capture?1:0,outcome:!admitted?'setup_declined':!released?'release_blocked':capture?'table_assisted':'flight_miss',reason:null,
 bucket_xy_m:caseId==='10'?[1.1648,.1342]:[Number(caseId)/100,-.3],parameters:{board_center_m:[.6,-.05,.4],release_center_m:[.6,-.05,.7],board_tilt_deg:30,drop_gap_m:.26,board_heading_offset_deg:0,board_twist_deg:0,q10_rad:[0,0,0,0,0,0],q14_rad:[1,0,0,0,0,0]},
 replay_url:admitted?`/api/driven-last-miss-replays/${id}`:null,replay_sha256:admitted?hash:null};
}
function data(){
 const results=[row('original-10','10','original'),row('search-10-a','10','search',{capture:true}),row('search-10-b','10','search',{admitted:false}),row('search-10-c','10','search',{released:false})];
 for(const c of controls)results.push(row(`preserve-${c}`,c,'preservation',{capture:true}));
 for(let repeat=1;repeat<=3;repeat++){
  results.push(row(`control-10-r${repeat}`,'10','original',{stage:'confirmation',repeat}));
  results.push(row(`confirm-10-r${repeat}`,'10','confirmation',{stage:'confirmation',capture:true,repeat,parent_id:'search-10-a'}));
 }
 for(const c of controls)results.push(row(`fresh-preserve-${c}`,c,'preservation',{stage:'confirmation',capture:true}));
 return {version:'sircus-driven-last-miss-display-v1',status:'completed',audit_status:'passed',phase:'confirmation',physics_substeps:64,training_performed:false,promoted:false,checks_count:200,target_cases:['10'],preservation_cases:controls.slice(),results,
 provenance:Object.fromEntries(['report_sha256','audit_sha256','contract_sha256','replay_manifest_sha256'].map(k=>[k,hash]))};
}
class Element{constructor(tag,doc){this.tagName=tag;this.ownerDocument=doc;this.children=[];this.textContent='';}append(...n){this.children.push(...n);}replaceChildren(...n){this.children=n;}querySelector(s){return this.slots[s.match(/="([^"]+)"/)[1]];}}
const walk=n=>[n,...n.children.flatMap(walk)];
function panel(){const doc={createElement:t=>new Element(t,doc)},root=new Element('section',doc);root.slots=Object.fromEntries(['targets','repeats','controls','attempts','status','summary','controls-summary','known-miss','scope','proof'].map(k=>[k,new Element('div',doc)]));return root;}
test('last target requires its own immutable study identity, native64 audit and explicit nine controls',()=>{
 assert.equal(drivenLastMissReady(data()),true);assert.equal(drivenRecoveryReady(data()),false);
 for(const change of [x=>x.target_cases=['04'],x=>x.preservation_cases.pop(),x=>x.audit_status='pending',x=>x.physics_substeps=128,x=>x.promoted=true,x=>x.results[1].case='04',x=>x.results[4].case='10',x=>x.results[1].replay_url='/api/driven-recovery-replays/search-10-a']){
  const d=data();change(d);assert.equal(drivenLastMissReady(d),false);
 }
});
test('one-target counts keep search, fresh repeats and all nine preservation checks separate',()=>{
 const d=data(),root=panel();renderDrivenLastMiss(root,d,()=>{});
 assert.match(root.slots.summary.textContent,/3 candidate attempts.*last unresolved position.*1 captured.*1 were declined.*1 were not released.*1 setting passed.*1\/1 target positions/);
 assert.match(root.slots['controls-summary'].textContent,/nine.*9\/9 positions tested, 18 \/ 18 captures.*Initial checks: 9 \/ 9; fresh checks: 9 \/ 9.*recovery of case 10/);
 assert.equal(root.slots['known-miss'].textContent,'');assert.match(root.slots.scope.textContent,/seven original settings.*corrections at cases 04 and 06/);
 assert.match(root.slots.scope.textContent,/idealized, not a simulated grasp/);
 assert.equal(walk(root.slots.attempts).find(n=>n.tagName==='tbody').children.length,d.results.length);
});
test('no selected winner invents neither corrected repeats nor a capture',()=>{
 const d=data();d.results=d.results.filter(r=>r.kind!=='confirmation');const winner=d.results.find(r=>r.kind==='search'&&r.capture);winner.capture=false;winner.retention_s=0;winner.outcome='flight_miss';
 assert.equal(drivenLastMissReady(d),true);const root=panel();renderDrivenLastMiss(root,d,()=>{});
 assert.match(root.slots.summary.textContent,/0 settings passed.*0\/1/);assert.match(walk(root.slots.repeats).map(n=>n.textContent).join(' '),/No fresh repeats/);
});
test('fresh confirmations keep exact selected settings and do not inflate repeat or control identities',()=>{
 for(const change of [x=>x.results.find(r=>r.kind==='confirmation').parameters.q14_rad[0]+=.01,x=>x.results.find(r=>r.id==='confirm-10-r2').repeat=1,x=>x.results.find(r=>r.id==='fresh-preserve-04').parameters.board_tilt_deg+=1]){
  const d=data();change(d);assert.equal(drivenLastMissReady(d),false);
 }
});
test('before/after buttons use only first fresh original and corrected measured recordings',()=>{
 const d=data(),root=panel(),loaded=[];d.results.reverse();renderDrivenLastMiss(root,d,r=>loaded.push(r));assert.equal(loaded.length,0);
 const buttons=walk(root.slots.repeats).filter(n=>n.tagName==='button');assert.deepEqual(buttons.map(n=>n.textContent),['Replay original miss','Replay corrected shot']);
 buttons.forEach(b=>b.onclick());assert.deepEqual(loaded.map(r=>r.id),['control-10-r1','confirm-10-r1']);assert.ok(loaded.every(r=>r.mode==='driven'));
});
test('new route stays bounded and shared loader verifies checksum, target, outcome and measured trace',async()=>{
 for(const id of ['../outside','-leading','UPPER','a'.repeat(81)])assert.equal(drivenReplayPointer({replay_url:`/api/driven-last-miss-replays/${id}`,replay_sha256:hash}),false);
 const r=row('confirm-10-r1','10','confirmation',{capture:true,stage:'confirmation',repeat:1,parent_id:'search-10-a'});r.mode='driven';
 const frame=t=>({time:t,phase:t?'flight':'settle',q10:[0,0,0,0,0,0],q14:[0,0,0,0,0,0],link_positions10:[[0,0,0],[.6,0,.7]],link_positions14:[[1.3,0,0],[.6,0,.4]],board_center_m:[.6,0,.4],board_quaternion_wxyz:[1,0,0,0],ball:[.6,0,.7]});
 const replay={status:'completed',capture:true,bucket_xy_m:r.bucket_xy_m,provenance:{substeps:64},motion_trace:{version:'sircus-driven-motion-trace-v1',frames:[frame(0),frame(1)],released:true,release_time:.5}};
 const bytes=new TextEncoder().encode(JSON.stringify(replay));r.replay_sha256=createHash('sha256').update(bytes).digest('hex');
 const value=await loadDrivenReplay(r,{subtle:webcrypto.subtle,fetcher:async()=>new Response(bytes)});assert.deepEqual(value,replay);
 r.replay_sha256=hash;await assert.rejects(loadDrivenReplay(r,{subtle:webcrypto.subtle,fetcher:async()=>new Response(bytes)}),/checksum/);
});
test('last-miss wiring is additive with separate status and no plan/drop behavior',()=>{
 const app=readFileSync(new URL('../web/app.js',import.meta.url),'utf8'),html=readFileSync(new URL('../web/index.html',import.meta.url),'utf8');
 assert.ok(html.indexOf('id="drivenLastMiss"')<html.indexOf('id="drivenRecovery"'));assert.equal((app.match(/renderDrivenLastMiss\(\$\('drivenLastMiss'\)/g)||[]).length,2);
 const fn=app.slice(app.indexOf('function replayDrivenLastMiss('),app.indexOf('function replayDrivenRecovery('));assert.match(fn,/drivenLastMissReplayStatus/);assert.match(fn,/replayDrivenComparison/);assert.doesNotMatch(fn,/\.plan\(|\.drop\(|fetch\(/);
});


test('three search passes preserve every attempt and control without implying unique geometries',()=>{
 const d=data(),initial=d.results.filter(r=>r.stage==='search');
 for(const pass of ['clearance','followup'])for(const source of initial){
  const item=structuredClone(source);item.id=`${pass}-${source.id}`;
  if(item.replay_url)item.replay_url=`/api/driven-last-miss-replays/${item.id}`;
  d.results.push(item);
 }
 for(const item of d.results.filter(r=>r.kind==='confirmation'))item.parent_id='followup-search-10-a';
 assert.equal(drivenLastMissReady(d),true);
 const root=panel(),loaded=[];renderDrivenLastMiss(root,d,r=>loaded.push(r));
 assert.match(root.slots.summary.textContent,/9 candidate attempts.*3 captured.*1 setting passed.*1\/1/);
 assert.doesNotMatch(root.slots.summary.textContent,/9 new settings|distinct/);
 assert.match(root.slots['controls-summary'].textContent,/Initial checks: 27 \/ 27; fresh checks: 9 \/ 9/);
 assert.equal(walk(root.slots.attempts).find(n=>n.tagName==='tbody').children.length,d.results.length);
 assert.ok(walk(root.slots.targets).some(n=>n.textContent==='Candidates: captures / requested'));
 const buttons=walk(root.slots.repeats).filter(n=>n.tagName==='button');buttons.forEach(b=>b.onclick());
 assert.deepEqual(loaded.map(r=>r.id),['control-10-r1','confirm-10-r1']);
 const duplicate=structuredClone(d);duplicate.results.push(structuredClone(d.results[0]));assert.equal(drivenLastMissReady(duplicate),false);
});
