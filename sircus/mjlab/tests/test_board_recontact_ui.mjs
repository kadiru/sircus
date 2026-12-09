import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {boardRecontactReady,renderBoardRecontact} from '../web/interactive-physics.mjs';
const hash='a'.repeat(64),other='b'.repeat(64),numbers=['03','25','27','28','32','34','38','43'],losses=new Set(['03','25','27','28','38']);
function sample(){
 const data={version:'sircus-board-recontact-display-v1',status:'completed',audit_status:'passed',physics_substeps:64,positions:8,repeats_per_choice:3,native_releases:90,controls_passed:18,training_performed:false,live_default_changed:false,frozen_before_test:true,checks_count:800,
 parent_summary:{positions:50,current_captures:41,expanded_captures:39},provenance:Object.fromEntries(['report_sha256','audit_sha256','contract_sha256','manifest_sha256','selection_sha256'].map(k=>[k,hash]))};
 data.cases=numbers.map((n,i)=>{const loss=losses.has(n),chosen=loss?'current':'expanded',id='confirmed-seed-test-'+n;
 const settings={board_center_m:[.5,.1,.3],release_ball_center_m:[.5,.1,.6],tilt_deg:28,drop_gap_m:.26,heading_offset_deg:0,twist_deg:0};
 const methods=Object.fromEntries(['current','expanded','corrected'].map(m=>{const source=m==='corrected'?chosen:m,ok=source==='current'?loss:!loss;return [m,{attempts:3,captures:ok?3:0,invalid_physics:0,command_sha256:source==='current'?hash:other,settings:structuredClone(settings),outcomes:[ok,ok,ok],routes:[0,1,2].map(()=>ok?'direct':null),release_ids:[0,1,2].map(r=>id+'-'+m+'-'+r)}];}));
 return {id,bucket_xy_m:[.2+i*.1,-.4],role:loss?'loss':'gained_control',methods,selection:{chosen_source:chosen,reason:chosen==='current'?'preserved_baseline_tie_or_insufficient_improvement':'positive_corrected_margin_exceeds_checked_baseline',predictions:Object.fromEntries(['current','expanded'].map(m=>[m,{old_score_m:.01,new_score_m:m===chosen?.02:-.1,modeled_board_contacts:m==='current'?1:2,supported:true,uncertainty:[],route:'direct'}]))}};});
 return data;
}
class Node{constructor(tag,doc){this.tagName=tag;this.ownerDocument=doc;this.children=[];this.textContent='';}append(...n){this.children.push(...n);}replaceChildren(...n){this.children=n;}querySelector(s){return this.slots[s.match(/="([^"]+)"/)[1]];}}
function root(){const doc={createElement:t=>new Node(t,doc)},r=new Node('section',doc);r.slots=Object.fromEntries(['status','summary','selection-summary','counts','positions','cases','controls','scope','proof'].map(k=>[k,new Node('div',doc)]));return r;}
const walk=n=>[n,...n.children.flatMap(walk)];
test('requires audited frozen native64 repeat counts and unchanged parent benchmark',()=>{
 assert.equal(boardRecontactReady(sample()),true);
 for(const mutate of [x=>x.audit_status='pending',x=>x.physics_substeps=128,x=>x.controls_passed=17,x=>x.native_releases=89,x=>x.frozen_before_test=false,x=>x.training_performed=true,x=>x.live_default_changed=true,x=>x.parent_summary.current_captures=42,x=>x.checks_count=0,x=>x.provenance.selection_sha256='bad',x=>x.cases[0].role='gained_control',x=>x.cases[0].methods.current.captures=2,x=>x.cases[0].methods.expanded.routes[0]='direct']){const x=sample();mutate(x);assert.equal(boardRecontactReady(x),false);}
});
test('corrected lane must preserve the exact selected command and identifiable repeats',()=>{
 for(const mutate of [x=>x.cases[0].methods.corrected.command_sha256=other,x=>x.cases[0].methods.corrected.settings.drop_gap_m=.7,x=>x.cases[0].methods.corrected.release_ids[1]=x.cases[0].methods.corrected.release_ids[0],x=>x.cases[0].selection.predictions.expanded.new_score_m=Infinity,x=>x.cases[0].methods.current.invalid_physics=1,x=>x.cases[0].selection.chosen_source='invented']){const x=sample();mutate(x);assert.equal(boardRecontactReady(x),false);}
});
test('renders only targeted result counts and distinguishes predictions from outcomes',()=>{
 const r=root();renderBoardRecontact(r,sample());const nodes=walk(r.slots.cases);
 assert.equal(r.hidden,false);assert.match(r.slots.summary.textContent,/15 \/ 15.*5 \/ 5.*9 \/ 9/);
 assert.match(r.slots['selection-summary'].textContent,/5 positions.*3/);assert.match(r.slots.scope.textContent,/41\/50.*39\/50/);
 assert.match(r.slots.controls.textContent,/90 new native releases.*72 targeted.*18 matched/);
 assert.equal(r.slots.cases.children.length,8);assert.ok(nodes.some(n=>n.textContent==='Modeled board contacts'));
 assert.ok(nodes.some(n=>n.textContent.includes('not capture probabilities')));assert.ok(nodes.some(n=>n.textContent==='Capture by repeat'));
 assert.equal(nodes.filter(n=>['button','input','select','video','iframe'].includes(n.tagName)).length,0);
 const original=r.slots.cases.children[0];renderBoardRecontact(r,structuredClone(sample()));assert.equal(r.slots.cases.children[0],original);
});
test('clears published values when evidence becomes pending and handles unknown reasons safely',()=>{
 const r=root(),x=sample();x.cases[0].selection.reason='<script>unsafe()</script>';renderBoardRecontact(r,x);
 assert.ok(walk(r.slots.cases).some(n=>n.textContent==='The saved selection kept the current checked shot. A further explanation is not available.'));assert.equal(walk(r.slots.cases).filter(n=>n.tagName==='script').length,0);assert.ok(!walk(r.slots.cases).some(n=>n.textContent===x.cases[0].selection.reason));
 renderBoardRecontact(r,{...x,audit_status:'pending'});assert.equal(r.slots.cases.children.length,0);assert.equal(r.slots.counts.children.length,0);assert.equal(r.slots['selection-summary'].textContent,'');assert.match(r.slots.status.textContent,/await independent verification/);
});
test('panel is additive and read-only on load and report refresh',()=>{
 const html=readFileSync(new URL('../web/index.html',import.meta.url),'utf8'),app=readFileSync(new URL('../web/app.js',import.meta.url),'utf8'),source=readFileSync(new URL('../web/interactive-physics.mjs',import.meta.url),'utf8');
 for(const id of ['boardRecontact','confirmedSeedDiagnosis','confirmedSeedComparison','placementAim','expandedSelectorReplayVideoAssets','boardPoseVideoAssets'])assert.equal((html.match(new RegExp(`id="${id}"`,'g'))||[]).length,1);
 assert.ok(html.indexOf('id="boardRecontact"')<html.indexOf('id="confirmedSeedDiagnosis"'));
 const panel=html.split('<section id="boardRecontact"')[1].split('</section>')[0];assert.doesNotMatch(panel,/<button|<input|<select/);assert.match(panel,/Further board, table, rim and robot rebounds remain allowed/);
 assert.equal((app.match(/renderBoardRecontact\(\$\('boardRecontact'\), report\?\.board_recontact\)/g)||[]).length,2);assert.match(app,/renderBoardRecontact = module.renderBoardRecontact/);
 const own=source.split('// Board recontact correction:')[1];assert.doesNotMatch(own,/fetch\(|innerHTML|\.drop\(|\.plan\(|requestAnimationFrame/);
});

test('explains selection and forecast limitations without exposing internal codes',()=>{
 const x=sample(),codes=['positive_corrected_margin_exceeds_checked_baseline','preserved_baseline_unknown_prediction','preserved_baseline_nonpositive_challenger','preserved_baseline_tie_or_insufficient_improvement'];
 x.cases.slice(0,4).forEach((c,i)=>c.selection.reason=codes[i]);
 const uncertainty=['no_supported_first_top_face_contact','no_supported_rim_or_contact_within_horizon','possible_bucket_contact_before_continued_forecast','board_edge_contact_unmodeled','table_edge_contact_unmodeled','third_board_contact_unmodeled','second_table_contact_unmodeled','nonfinite_or_invalid_score','unknown_new_code','__proto__'];
 x.cases[0].selection.predictions.expanded.uncertainty=uncertainty;
 const r=root();renderBoardRecontact(r,x);const text=walk(r.slots.cases).map(n=>n.textContent).join(' ');
 for(const code of [...codes,...uncertainty])assert.ok(!text.includes(code));
 assert.match(text,/more than 5 mm better/);assert.match(text,/at least one forecast was incomplete/);assert.match(text,/zero or negative/);
 assert.match(text,/third board contact.*stops after two/);assert.match(text,/second table contact.*stops after one/);assert.match(text,/forecast time window/);assert.match(text,/resulting rebound is unknown/);assert.match(text,/Part of the flight could not be resolved/);
 assert.doesNotMatch(text,/table_assisted|robot_assisted|mixed_assisted/);
});
