import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {uncertainFlightReady,renderUncertainFlight} from '../web/interactive-physics.mjs';
const hash='a'.repeat(64),other='b'.repeat(64),numbers=['03','25','27','28','32','34','38','43'],losses=new Set(['03','25','27','28','38']);
function sample(){
 const data={version:'sircus-uncertain-flight-display-v1',status:'completed',audit_status:'passed',physics_substeps:64,positions:8,repeats_per_choice:3,native_releases:90,controls_passed:18,training_performed:false,live_default_changed:false,frozen_before_test:true,checks_count:800,
 preceding_summary:{positions:8,releases:24,captures:18,confirmed_positions:6},parent_summary:{positions:50,current_captures:41,expanded_captures:39},provenance:Object.fromEntries(['report_sha256','audit_sha256','contract_sha256','manifest_sha256','selection_sha256'].map(k=>[k,hash]))};
 data.cases=numbers.map((n,i)=>{const loss=losses.has(n),prior=n==='34'?'expanded':'current',chosen=['34','43'].includes(n)?'expanded':'current',id='confirmed-seed-test-'+n;
 const settings={board_center_m:[.5,.1,.3],release_ball_center_m:[.5,.1,.6],tilt_deg:28,drop_gap_m:.26,heading_offset_deg:0,twist_deg:0};
 const methods=Object.fromEntries(['previous','expanded','revised'].map(m=>{const source={previous:prior,expanded:'expanded',revised:chosen}[m],ok=source==='current'?loss:!loss;return [m,{source_method:source,attempts:3,captures:ok?3:0,invalid_physics:0,command_sha256:source==='current'?hash:other,settings:structuredClone(settings),outcomes:[ok,ok,ok],routes:[0,1,2].map(()=>ok?'direct':null),release_ids:[0,1,2].map(r=>id+'-'+m+'-'+r)}];}));
 const predictions=Object.fromEntries(['current','expanded'].map(m=>[m,{old_score_m:.01,new_score_m:m==='expanded'?.02:.01,modeled_board_contacts:m==='current'?1:2,supported:n!=='32'&&(n!=='43'||m==='expanded'),uncertainty:['32','43'].includes(n)&&m==='current'?['possible_bucket_contact_before_continued_forecast']:[],route:'direct'}]));
 return {id,bucket_xy_m:[.2+i*.1,-.4],role:loss?'loss':'gained_control',methods,source_commands:{current:hash,expanded:other},previous_selection:{chosen_source:prior,reason:'preserved_baseline_unknown_prediction'},selection:{chosen_source:chosen,reason:n==='43'?'supported_challenger_margin_exceeds_threshold_with_unknown_baseline':'preserved_baseline_tie_or_insufficient_improvement',predictions}};});
 return data;
}
class Node{constructor(tag,doc){this.tagName=tag;this.ownerDocument=doc;this.children=[];this.textContent='';}append(...n){this.children.push(...n);}replaceChildren(...n){this.children=n;}querySelector(s){return this.slots[s.match(/="([^"]+)"/)[1]];}}
function root(){const doc={createElement:t=>new Node(t,doc)},r=new Node('section',doc);r.slots=Object.fromEntries(['status','summary','selection-summary','counts','positions','cases','controls','scope','proof'].map(k=>[k,new Node('div',doc)]));return r;}
const walk=n=>[n,...n.children.flatMap(walk)];
test('requires independently audited native64 counts and both unchanged historical comparisons',()=>{
 assert.equal(uncertainFlightReady(sample()),true);
 for(const mutate of [x=>x.audit_status='pending',x=>x.physics_substeps=128,x=>x.controls_passed=17,x=>x.native_releases=89,x=>x.frozen_before_test=false,x=>x.training_performed=true,x=>x.live_default_changed=true,x=>x.parent_summary.current_captures=42,x=>x.preceding_summary.captures=21,x=>x.checks_count=0,x=>x.provenance.selection_sha256='bad',x=>x.cases[0].role='gained_control',x=>x.cases[0].methods.previous.captures=2,x=>x.cases[0].methods.expanded.routes[0]='direct']){const x=sample();mutate(x);assert.equal(uncertainFlightReady(x),false);}
});
test('each lane preserves its exact current or expanded source and distinct repeat identities',()=>{
 for(const mutate of [x=>x.cases[0].methods.revised.command_sha256=other,x=>x.cases[0].methods.revised.settings.drop_gap_m=.7,x=>x.cases[0].methods.revised.release_ids[1]=x.cases[0].methods.revised.release_ids[0],x=>x.cases[0].selection.predictions.expanded.new_score_m=Infinity,x=>x.cases[0].methods.previous.invalid_physics=1,x=>x.cases[0].selection.chosen_source='invented',x=>x.cases[0].previous_selection.chosen_source='expanded',x=>x.cases[0].methods.expanded.source_method='current',x=>x.cases[0].source_commands.current=other]){const x=sample();mutate(x);assert.equal(uncertainFlightReady(x),false);}
});
test('reports two targets, six preservation positions, and exact old/new source choices',()=>{
 const r=root();renderUncertainFlight(r,sample());const nodes=walk(r.slots.cases),text=nodes.map(n=>n.textContent).join(' ');
 assert.equal(r.hidden,false);assert.match(r.slots.summary.textContent,/18 \/ 24.*21 \/ 24.*3 \/ 6.*18 \/ 18/);
 assert.match(r.slots['selection-summary'].textContent,/1 \/ 8.*kept it at 7.*exceeds 5 mm/);assert.match(r.slots.scope.textContent,/18\/24.*6\/8.*41\/50.*39\/50/);
 assert.match(r.slots.controls.textContent,/90 new native releases.*72 targeted.*18 matched/);
 assert.equal(r.slots.cases.children.length,8);assert.match(text,/Previous rule:/);assert.match(text,/Revised rule:/);assert.match(text,/not capture probabilities/);
 assert.match(text,/current-planner forecast is unresolved; it is not treated as a failed shot/);
 assert.equal(nodes.filter(n=>['button','input','select','video','iframe'].includes(n.tagName)).length,0);
 const original=r.slots.cases.children[0];renderUncertainFlight(r,structuredClone(sample()));assert.equal(r.slots.cases.children[0],original);
});
test('pending or invalid evidence clears results and raw unknown codes never enter user text',()=>{
 const r=root(),x=sample();x.cases[0].selection.reason='<script>unsafe()</script>';x.cases[0].selection.predictions.current.uncertainty=['third_board_contact_unmodeled','second_table_contact_unmodeled','__proto__'];renderUncertainFlight(r,x);
 const nodes=walk(r.slots.cases),text=nodes.map(n=>n.textContent).join(' ');assert.match(text,/A further explanation is not available/);assert.match(text,/third board contact.*stops after two/);assert.match(text,/second table contact.*stops after one/);assert.match(text,/Part of the flight could not be resolved/);assert.doesNotMatch(text,/<script>|__proto__|third_board_contact_unmodeled|supported_challenger_margin_exceeds_threshold/);
 renderUncertainFlight(r,{...x,audit_status:'pending'});assert.equal(r.slots.cases.children.length,0);assert.equal(r.slots.counts.children.length,0);assert.equal(r.slots['selection-summary'].textContent,'');assert.match(r.slots.status.textContent,/await independent verification/);
});
test('new panel is additive before the prior panel and read-only at load and refresh',()=>{
 const html=readFileSync(new URL('../web/index.html',import.meta.url),'utf8'),app=readFileSync(new URL('../web/app.js',import.meta.url),'utf8'),source=readFileSync(new URL('../web/interactive-physics.mjs',import.meta.url),'utf8');
 for(const id of ['uncertainFlight','boardRecontact','confirmedSeedDiagnosis','expandedSelectorReplayVideoAssets','boardPoseVideoAssets'])assert.equal((html.match(new RegExp(`id="${id}"`,'g'))||[]).length,1);
 assert.ok(html.indexOf('id="uncertainFlight"')<html.indexOf('id="boardRecontact"'));
 const panel=html.split('<section id="uncertainFlight"')[1].split('</section>')[0];assert.doesNotMatch(panel,/<button|<input|<select/);assert.match(panel,/later board, table, rim and robot rebounds remain allowed/);
 assert.equal((app.match(/renderUncertainFlight\(\$\('uncertainFlight'\), report\?\.uncertain_flight\)/g)||[]).length,2);assert.match(app,/renderUncertainFlight = module.renderUncertainFlight/);
 const own=source.split('// Uncertain flight selection:')[1];assert.doesNotMatch(own,/fetch\(|innerHTML|\.drop\(|\.plan\(|requestAnimationFrame/);
});
