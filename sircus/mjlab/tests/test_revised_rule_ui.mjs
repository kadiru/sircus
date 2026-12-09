import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {revisedRuleComparisonReady,renderRevisedRuleComparison} from '../web/interactive-physics.mjs';
const hash='a'.repeat(64),constant=v=>({mean:v,median:v,p90:v});
function example(){
 const methods=['current','revised'].map(id=>({id,checkpoint_sha256:hash,attempts:50,releases:48,setup_rejections:2,captures:40,released_misses:7,invalid_physics:1,decision_s:constant(id==='current'?10:12.05),request_s:constant(id==='current'?11:14.05),routes:{direct:8,table_assisted:8,robot_assisted:8,mixed_assisted:8,other_assisted:8}}));
 const results=Array.from({length:50},(_,i)=>({id:`p${i}`,bucket_xy_m:[i/100,0],timing:{selection_s:.05,current_decision_s:10,expanded_decision_s:12,current_request_s:11,expanded_request_s:13,revised_decision_s:12.05,revised_request_s:14.05,pair_wall_s:14.05,pair_planning_wall_s:14,revised_composite_request_s:13.05,lane_request_sum_s:24},...Object.fromEntries(['current','revised'].map(id=>[id,{outcome:i<40?'capture':i<47?'flight miss':i===47?'invalid physics':'setup refused',decision_s:id==='current'?10:12.05,request_s:id==='current'?11:14.05,source_method:i>=48?null:id==='current'?'current':i%2?'expanded':'current',...(id==='revised'?{selection_reason:'supported_challenger_margin_exceeds_threshold_with_unknown_baseline'}:{}),route:i<40?['direct','table_assisted','robot_assisted','mixed_assisted','other_assisted'][i%5]:null}]))}));
 return {version:'sircus-revised-rule-comparison-display-v1',status:'completed',audit_status:'passed',positions:50,physics_substeps:64,frozen_before_test:true,attempts_per_position:1,planning_budget_s:30,checks_count:100,confirmed_settings_count:22,confirmed_sources_sha256:hash,
  training_performed:false,live_default_changed:false,timing_cost:{shared_current_lane:true,equal_cpu_cost:false,parallel_lanes:2,decision_budget_per_lane_s:30,selection_s:constant(.05),pair_wall_s:constant(14.05),revised_composite_request_s:constant(13.05),lane_request_sum_s:constant(24)},
  provenance:{selection_sha256:hash,report_sha256:hash,audit_sha256:hash,contract_sha256:hash,manifest_sha256:hash},methods,results,paired:{both:40,current_only:0,revised_only:0,neither:10},native_releases:114,gpu_wait_s:300,gpu_lease_s:600,controls_passed:18,conclusion:'Keep live planner unchanged.',protocol:'Whole-method comparison, no retraining.'};
}
test('completed results require fifty matched frozen native64 attempts and consistent counts/times',()=>{
 assert.equal(revisedRuleComparisonReady(example()),true);
 for(const change of [{status:'running'},{audit_status:'pending'},{positions:49},{physics_substeps:128},{frozen_before_test:false},{attempts_per_position:2},{checks_count:0},{native_releases:100},{gpu_lease_s:0},{controls_passed:17},{planning_budget_s:31}])assert.equal(revisedRuleComparisonReady({...example(),...change}),false);
 for(const change of [x=>x.results[0].revised.outcome='flight miss',x=>x.results[1].bucket_xy_m=x.results[0].bucket_xy_m,x=>x.methods[0].decision_s.mean=9,x=>x.methods[1].request_s.p90=10,x=>x.paired.both=39,x=>x.methods[0].checkpoint_sha256='',x=>x.results[0].current.request_s=9,x=>x.methods[1].checkpoint_sha256='b'.repeat(64),x=>x.methods[0].routes.direct++,x=>x.results[0].revised.route='invented',x=>x.confirmed_settings_count=21]){const x=example();change(x);assert.equal(revisedRuleComparisonReady(x),false);}
});
class Node {constructor(tag,doc){this.tagName=tag;this.ownerDocument=doc;this.children=[];this.textContent='';}append(...n){this.children.push(...n);}replaceChildren(...n){this.children=n;}querySelector(s){return this.slots[s.match(/="([^"]+)"/)[1]];}}
function root(){const d={createElement:t=>new Node(t,d)},r=new Node('section',d);r.slots=Object.fromEntries(['status','progress','library','outcomes','routes','paired','times','costs','timing-note','gpu','conclusion','positions','protocol','proof'].map(k=>[k,new Node('div',d)]));return r;}
function walk(n){return [n,...n.children.flatMap(walk)];}
test('display keeps decision/request/GPU times separate, safely renders text and preserves details during polls',()=>{
 const r=root(),x=example();x.conclusion='<script>untrusted</script>';renderRevisedRuleComparison(r,x);
 assert.match(r.slots.status.textContent,/50-position comparison complete/);assert.match(r.slots.gpu.textContent,/queue wait: 5.0 min.*lease: 10.0 min/);
 assert.match(r.slots.paired.textContent,/Both captured 40.*gained 0, lost 0/);assert.match(r.slots['timing-note'].textContent,/two searches concurrently, each with a 30-second.*actual elapsed time.*not an equal-CPU-cost/);
 assert.equal(r.slots.conclusion.textContent,'<script>untrusted</script>');assert.equal(walk(r.slots.times).filter(n=>n.tagName==='button').length,0);
 assert.ok(walk(r.slots.times).some(n=>n.textContent==='90th percentile full request'));
 assert.equal(walk(r.slots.positions).filter(n=>n.tagName==='details').length,50);
 assert.match(r.slots.library.textContent,/neural model is unchanged/);
 const first=r.slots.outcomes.children[0];renderRevisedRuleComparison(r,structuredClone(x));assert.equal(r.slots.outcomes.children[0],first);
 renderRevisedRuleComparison(r,{...x,audit_status:'pending'});assert.equal(r.slots.outcomes.children.length,0);assert.equal(r.slots.paired.textContent,'');
});
test('queued view is explicitly a timestamped snapshot and displays no capture rates',()=>{
 const r=root();renderRevisedRuleComparison(r,{version:'sircus-revised-rule-comparison-display-v1',status:'pending',phase:'waiting_for_4090',gpu_wait_s:65,observed_at_unix:1795795200,progress_text:'Prepared 100/100 planning requests.'});
 assert.match(r.slots.status.textContent,/Last reported/);assert.match(r.slots.proof.textContent,/not a live process check/);
 assert.match(r.slots.gpu.textContent,/1.1 min/);assert.equal(r.slots.outcomes.children.length,0);assert.equal(r.slots.times.children.length,0);
});
test('expired queue does not imply an active GPU waiter',()=>{
 const r=root();renderRevisedRuleComparison(r,{version:'sircus-revised-rule-comparison-display-v1',status:'pending',phase:'waiting_for_4090',queue_expired:true,gpu_wait_s:65,observed_at_unix:1795795200});
 assert.match(r.slots.status.textContent,/expired before simulation started/);assert.equal(r.slots.outcomes.children.length,0);
});
test('additive read-only panel is refreshed twice and leaves existing media scripts intact',()=>{
 const html=readFileSync(new URL('../web/index.html',import.meta.url),'utf8'),app=readFileSync(new URL('../web/app.js',import.meta.url),'utf8');
 for(const id of ['revisedRuleComparison','uncertainFlight','boardRecontact','approachComparison','placementAim','bucketApproachStudy','expandedSelectorReplayVideoAssets','boardPoseVideoAssets'])assert.equal((html.match(new RegExp(`id="${id}"`,'g'))||[]).length,1);
 assert.ok(html.indexOf('id="revisedRuleComparison"')<html.indexOf('id="uncertainFlight"'));
 const panel=html.split('<section id="revisedRuleComparison"')[1].split('</section>')[0];assert.doesNotMatch(panel,/<button|<input|<select/);assert.match(panel,/Later board, table, rim and robot rebounds remain allowed/);
 assert.equal((app.match(/renderRevisedRuleComparison\(\$\('revisedRuleComparison'\), report\?\.revised_rule_comparison\)/g)||[]).length,2);
 const source=readFileSync(new URL('../web/interactive-physics.mjs',import.meta.url),'utf8').split('// Revised rule comparison: audited fresh positions; never a live control.')[1];assert.doesNotMatch(source,/fetch\(|innerHTML|\.drop\(|\.plan\(/);
});

test('actual elapsed time, composite timing and summed lane durations stay distinct',()=>{
 const valid=example();assert.equal(revisedRuleComparisonReady(valid),true);
 for(const change of [x=>x.timing_cost.shared_current_lane=false,x=>x.timing_cost.equal_cpu_cost=true,x=>x.timing_cost.parallel_lanes=1,x=>x.training_performed=true,x=>x.live_default_changed=true,x=>x.results[0].timing.lane_request_sum_s=11,x=>x.results[0].timing.revised_composite_request_s=14.05,x=>x.results[0].timing.pair_planning_wall_s=13,x=>x.results[0].current.source_method='expanded',x=>x.results[49].revised.source_method='current',x=>x.timing_cost.pair_wall_s.mean=13.05]){const x=example();change(x);assert.equal(revisedRuleComparisonReady(x),false);}
 const r=root();renderRevisedRuleComparison(r,valid);assert.ok(walk(r.slots.costs).some(n=>n.textContent==='Slower search request + selection (composite)'));
 const all=walk(r.slots.positions).map(n=>n.textContent).join(' ');assert.match(all,/current-planner shot/);assert.match(all,/expanded-library shot/);assert.match(all,/more than 5 mm/);assert.doesNotMatch(all,/supported_challenger_margin_exceeds_threshold/);
});
