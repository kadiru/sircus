import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {confirmedSeedDiagnosisReady,renderConfirmedSeedDiagnosis} from '../web/interactive-physics.mjs';
const hash='a'.repeat(64),numbers=['03','25','27','28','32','34','38','43'],losses=new Set(['03','25','27','28','38']);
function example(){return {version:'sircus-confirmed-seed-diagnosis-display-v1',status:'completed',audit_status:'passed',physics_substeps:64,native_steps_added:0,
 parent_summary:{positions:50,current_captures:41,expanded_captures:39},provenance:{report_sha256:hash,audit_sha256:hash,diagnosis_sha256:hash},geometry:{rim_m:.175},selection_summary:'The new planner chose an added setting at all eight positions.',
 cases:numbers.map((n,i)=>{const id='confirmed-seed-test-'+n,lost=losses.has(n);return {id,bucket_xy_m:[.9+i*.01,-.1],change:lost?'expanded_lost':'expanded_gained',findings:['Observed contact at 0.5 seconds.'],hypotheses:['Try a separate controlled test.'],methods:Object.fromEntries(['current','expanded'].map(method=>{const capture=method==='current'?lost:!lost;return [method,{id:id+'-'+method,
 settings:{board_center_m:[.5,0,.4],command_board_center_m:[.5,0,.4],release_ball_center_m:[.5,0,.8],board_height_m:.4,tilt_deg:28,drop_gap_m:.36,heading_offset_deg:4,twist_deg:0,q10_rad:[0,0,0,0,0,0],q14_rad:[0,0,0,0,0,0]},
 outcome:{capture,route_class:capture?'direct':null,invalid_physics:false,whole_ball_entry:capture,max_retention_s:capture?1.1:0,capture_time_s:capture?1.4:null,whole_ball_entry_time_s:capture?.4:null},selection:{source_id:'source-01',source_bucket_xy_m:[.8,0],source_distance_m:.15,return_reason:'early_checked',prediction:{predicted_route:'direct'},probabilities:{capture_probability:.9}},measured_events:[{channel:'board',start_s:.2},{channel:'bucket',start_s:.4}],
 trace:{sha256:hash,column:i,duration_s:1.5},replay:{sampled_native_states:true,physics_steps_added:0,ball_spin_recorded:false,time_s:[0,.2,.4,1.5],position_m:[[.5,0,.8],[.5,0,.4],[.8,-.1,.2],[.9,-.1,.1]]}}];}))};})};}
class Node {constructor(tag,doc){this.tagName=tag;this.ownerDocument=doc;this.children=[];this.textContent='';this.attrs={};}append(...n){this.children.push(...n);}replaceChildren(...n){this.children=n;}setAttribute(k,v){this.attrs[k]=v;}querySelector(s){return this.slots[s.match(/="([^"]+)"/)[1]];}}
function root(){const doc={createElement:t=>new Node(t,doc),createElementNS:(_,t)=>new Node(t,doc)},r=new Node('section',doc);r.slots=Object.fromEntries(['status','summary','selection-summary','table','cases','proof'].map(k=>[k,new Node('div',doc)]));return r;}
function walk(n){return [n,...n.children.flatMap(walk)];}
test('requires exact paired audited source and preserved 41/39 parent counts',()=>{
 assert.equal(confirmedSeedDiagnosisReady(example()),true);
 for(const mutation of [x=>x.native_steps_added=1,x=>x.audit_status='pending',x=>x.physics_substeps=128,x=>x.parent_summary.current_captures=42,x=>x.cases.reverse(),x=>x.cases[0].change='expanded_gained',x=>x.cases[0].methods.expanded.outcome.capture=true,x=>x.cases[0].methods.current.outcome.invalid_physics=true,x=>x.cases[0].methods.current.outcome.max_retention_s=.9,x=>x.provenance.diagnosis_sha256='bad']){const x=example();mutation(x);assert.equal(confirmedSeedDiagnosisReady(x),false);}
});
test('rejects invented or malformed trajectories before drawing',()=>{
 for(const mutation of [r=>r.sampled_native_states=false,r=>r.physics_steps_added=1,r=>r.ball_spin_recorded=true,r=>r.time_s[1]=0,r=>r.time_s[0]=.1,r=>r.time_s[3]=1.4,r=>r.position_m.pop(),r=>r.position_m[0][2]=Infinity]){const x=example();mutation(x.cases[0].methods.current.replay);assert.equal(confirmedSeedDiagnosisReady(x),false);}
});
test('renders eight explicit comparisons and sixteen read-only path plots with evidence limits',()=>{
 const r=root();renderConfirmedSeedDiagnosis(r,example());const nodes=walk(r.slots.cases);
 assert.match(r.slots.summary.textContent,/41\/50.*39\/50/);assert.match(r.slots['selection-summary'].textContent,/all eight/);
 assert.equal(r.slots.cases.children.length,8);assert.equal(nodes.filter(n=>n.tagName==='svg').length,16);assert.equal(nodes.filter(n=>n.tagName==='polyline').length,32);
 assert.equal(nodes.filter(n=>['button','input','select','video'].includes(n.tagName)).length,0);
 assert.ok(nodes.some(n=>n.textContent==='Board heading offset from bucket direction (°)'));
 assert.ok(nodes.some(n=>n.textContent.includes('Multiple values may change together')));
 assert.ok(nodes.some(n=>n.textContent.includes('These projections omit arm geometry')));
 assert.ok(nodes.some(n=>n.textContent==='Possible next test — not yet verified'));
 assert.ok(nodes.some(n=>n.textContent==='First robot contact (s)'));
 assert.match(r.slots.proof.textContent,/zero physics steps/);
 const original=r.slots.cases.children[0];renderConfirmedSeedDiagnosis(r,structuredClone(example()));assert.equal(r.slots.cases.children[0],original);
});
test('uses literal text for untrusted diagnosis, and clears final claims if evidence becomes invalid',()=>{
 const r=root(),x=example();x.cases[0].findings=['<script>alert(1)</script>'];x.selection_summary='<img src=x onerror=alert(1)>';renderConfirmedSeedDiagnosis(r,x);
 assert.equal(r.slots['selection-summary'].textContent,x.selection_summary);assert.ok(walk(r.slots.cases).some(n=>n.textContent===x.cases[0].findings[0]));assert.equal(walk(r.slots.cases).filter(n=>n.tagName==='script').length,0);
 renderConfirmedSeedDiagnosis(r,{...x,audit_status:'pending'});assert.equal(r.slots.table.children.length,0);assert.equal(r.slots.cases.children.length,0);assert.equal(r.slots['selection-summary'].textContent,'');
});
test('panel is additive, read-only and connected at initial load and report refresh',()=>{
 const html=readFileSync(new URL('../web/index.html',import.meta.url),'utf8'),app=readFileSync(new URL('../web/app.js',import.meta.url),'utf8'),source=readFileSync(new URL('../web/interactive-physics.mjs',import.meta.url),'utf8');
 for(const id of ['confirmedSeedDiagnosis','confirmedSeedComparison','placementAim','expandedSelectorReplayVideoAssets','boardPoseVideoAssets'])assert.equal((html.match(new RegExp(`id="${id}"`,'g'))||[]).length,1);
 const panel=html.split('<section id="confirmedSeedDiagnosis"')[1].split('</section>')[0];assert.doesNotMatch(panel,/<button|<input|<select/);assert.match(panel,/robot contact alone is not a failed shot/);
 assert.equal((app.match(/renderConfirmedSeedDiagnosis\(\$\('confirmedSeedDiagnosis'\), report\?\.confirmed_seed_diagnosis\)/g)||[]).length,2);
 assert.match(app,/renderConfirmedSeedDiagnosis = module.renderConfirmedSeedDiagnosis/);
 const own=source.split('// Confirmed settings diagnosis:')[1];assert.doesNotMatch(own,/fetch\(|innerHTML|\.drop\(|\.plan\(|requestAnimationFrame/);
});
