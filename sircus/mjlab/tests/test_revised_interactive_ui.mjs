import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {InteractivePhysics,physicsPlanners,physicsPlannerHelp,physicsPreviewExplanation} from '../web/interactive-physics.mjs';
const xy=[.61,-.33],caps={enabled:true,planners:[{id:'revised'},{id:'hybrid'},{id:'fast'},{id:'classic'}],default_planner:'revised'};
const response=(value,status=200)=>({ok:status<400,json:async()=>value});
const flush=()=>new Promise(resolve=>setImmediate(resolve));
function preview(planner='revised') {return {status:'feasible',planner,bucket_xy_m:xy,configuration:{board_center_m:[.6,0,.4],board_quaternion_wxyz:[1,0,0,0],release_center_m:[.6,0,.7],q10:[0,1],q14:[1,0],link_positions10:[[0,0,0],[.6,0,.7]],link_positions14:[[1.3,0,0],[.6,0,.4]]},selection:{source:'current',reason:'preserved_baseline_unknown_prediction',fallback_used:true,forecast_supported:false}};}
function harness(){const calls=[],timers=[];let handler=()=>response(caps);const client=new InteractivePhysics({fetcher:async(url,options)=>{calls.push({url,options});return handler(url,options);},schedule:fn=>{timers.push(fn);return fn;},cancel:fn=>{const i=timers.indexOf(fn);if(i>=0)timers.splice(i,1);}});return {client,calls,timers,set handler(value){handler=value;}};}
function ready(h,planner='revised',target=xy){h.handler=url=>response(url.endsWith('/plan')?{id:'job',planner}:{id:'job',planner,state:'ready',bucket_xy_m:target,preview:{...preview(planner),bucket_xy_m:target}});}
test('revised becomes default only when advertised and current remains a named manual fallback',()=>{
 assert.equal(physicsPlanners(caps).defaultPlanner,'revised');
 assert.match(physicsPlanners(caps).choices.find(x=>x.id==='hybrid').label,/Current planner.*manual fallback/);
 assert.equal(physicsPlanners({enabled:true,default_planner:'revised'}).defaultPlanner,'classic');
 assert.equal(physicsPlanners({planners:[{id:'hybrid'},{id:'classic'}],default_planner:'hybrid'}).defaultPlanner,'hybrid');
 assert.match(physicsPlannerHelp('revised'),/Current planner · manual fallback.*Plan shot/);
 assert.match(physicsPlannerHelp('hybrid'),/current checked planner alone.*Run one drop/);
});
test('manual fallback clears revised ready pose and requires a fresh explicit Plan before any Drop',async()=>{
 const h=harness();await h.client.initialize();ready(h);await h.client.plan(xy);await flush();assert.equal(h.client.canDrop,true);
 assert.equal(JSON.parse(h.calls.find(c=>c.options.method==='POST').options.body).planner,'revised');
 const before=h.calls.length;assert.equal(h.client.selectPlanner('hybrid'),true);assert.equal(h.client.canDrop,false);assert.equal(h.client.snapshot.preview,undefined);assert.equal(h.calls.length,before);
 assert.equal(await h.client.drop(),false);ready(h,'hybrid');await h.client.plan(xy);await flush();assert.equal(h.client.canDrop,true);
 assert.equal(JSON.parse(h.calls.filter(c=>c.options.method==='POST').at(-1).options.body).planner,'hybrid');
 assert.equal(h.calls.some(c=>c.url.endsWith('/drop')),false);
});
test('moving bucket removes old pose and rejects delayed revised response; next target is sent exactly',async()=>{
 const h=harness();await h.client.initialize();let finish;h.handler=()=>new Promise(resolve=>{finish=resolve;});
 const plan=h.client.plan(xy);h.client.invalidate('Bucket moved');const moved=[.610123,-.330456];
 finish(response({id:'stale',planner:'revised'}));await plan;assert.equal(h.client.canDrop,false);assert.equal(h.client.snapshot.state,'stale');
 ready(h,'revised',moved);await h.client.plan(moved);await flush();assert.equal(h.client.canDrop,true);
 assert.deepEqual(JSON.parse(h.calls.filter(c=>c.options.method==='POST').at(-1).options.body).bucket_xy_m,moved);
 h.client.invalidate('Bucket moved again');assert.equal(await h.client.drop(),false);assert.equal(h.calls.some(c=>c.url.endsWith('/drop')),false);
});
test('one-drop action remains explicit, busy locks mode, and stale or wrong planner cannot reactivate drop',async()=>{
 const h=harness();await h.client.initialize();ready(h);await h.client.plan(xy);await flush();let finish;h.handler=()=>new Promise(resolve=>{finish=resolve;});
 const drop=h.client.drop();assert.equal(h.client.selectPlanner('hybrid'),false);assert.equal(await h.client.drop(),false);
 assert.equal(h.calls.filter(c=>c.url.endsWith('/drop')).length,1);
 h.client.invalidate('Scene replaced');finish(response({id:'job',planner:'revised'}));await drop;assert.equal(h.client.canDrop,false);
 h.handler=url=>response(url.endsWith('/plan')?{id:'job',planner:'revised'}:{id:'job',planner:'hybrid',bucket_xy_m:xy,state:'ready',preview:preview('hybrid')});
 await h.client.plan(xy);await flush();assert.equal(h.client.snapshot.state,'failed');assert.equal(h.client.canDrop,false);
});
test('preview explanation names current versus alternative and never turns uncertainty into a proven miss',()=>{
 const current=physicsPreviewExplanation({state:'ready',planner:'revised',preview:preview()});assert.match(current,/Current checked shot retained.*unresolved.*not a confirmed capture/);assert.doesNotMatch(current,/preserved_baseline|failed flight/);
 const other=preview();other.selection={source:'expanded',reason:'supported_challenger_margin_exceeds_threshold_with_unknown_baseline'};
 assert.match(physicsPreviewExplanation({state:'ready',planner:'revised',preview:other}),/Expanded-library checked shot.*more than 5 mm/);
 other.selection.reason='<script>alert(1)</script>';assert.doesNotMatch(physicsPreviewExplanation({state:'ready',planner:'revised',preview:other}),/<script>/);
 assert.equal(physicsPreviewExplanation({state:'stale',preview:other}),'');
 assert.match(physicsPreviewExplanation({state:'completed',planner:'revised',result:preview()}),/Current checked shot retained/);
});
test('live wiring keeps scene invalidation and uses text only for selection information',()=>{
 const app=readFileSync(new URL('../web/app.js',import.meta.url),'utf8'),html=readFileSync(new URL('../web/index.html',import.meta.url),'utf8');
 assert.match(app,/physicsPlannerHelp = module.physicsPlannerHelp; physicsPreviewExplanation = module.physicsPreviewExplanation/);
 assert.match(app,/\$\('physicsSelection'\).textContent = physicsPreviewExplanation\(snapshot\)/);
 assert.match(app,/clearResult\('Bucket moved — ready for a new solve'\)/);assert.match(app,/clearResult\('Planner changed — plan again', true\)/);
 assert.equal((html.match(/id="physicsSelection"/g)||[]).length,1);
 assert.ok(html.indexOf('id="physicsPlanner"')<html.indexOf('id="solve"'));assert.ok(html.indexOf('id="solve"')<html.indexOf('id="physicsDrop"'));
});

function acceptance(){
 const h='a'.repeat(64),timing=v=>({samples:10,mean_s:v,median_s:v,p90_s:v,max_s:v});
 const results=Array.from({length:10},(_,i)=>['hybrid','revised'].map(planner=>({case:String(i+1),region:'near',bucket_xy_m:[i/100,-.3],planner,outcome:i<8?'capture':'flight miss',capture:i<8,source_method:planner==='hybrid'?'current':'expanded',reason:null,route:i<8?'direct':null,planning_s:2,backend_s:1,drop_s:3,retention_s:i<8?1:0}))).flat();
 const methods=Object.fromEntries(['hybrid','revised'].map(m=>[m,{positions:10,completed:10,captures:8,capture_rate:.8,releases:10,setup_rejections:0,invalid_physics:0,flight_misses:2,failed:0,planning:timing(2),backend_request:timing(1),drop:timing(3)}]));
 return {version:'sircus-revised-interactive-display-v1',status:'completed',audit_status:'passed',positions:10,attempts_per_method_per_position:1,physics_substeps:64,training_performed:false,controls_inherited:18,controls_new:0,checks_count:200,native_releases:20,methods,results,paired:{both:8,current_only:0,revised_only:0,neither:2},provenance:Object.fromEntries(['report_sha256','audit_sha256','positions_sha256','results_sha256','source_sha256','prior_report_sha256','prior_audit_sha256'].map(k=>[k,h]))};
}
class Element {constructor(tag,doc){this.tagName=tag;this.ownerDocument=doc;this.children=[];this.textContent='';}append(...n){this.children.push(...n);}replaceChildren(...n){this.children=n;}querySelector(s){return this.slots[s.match(/="([^"]+)"/)[1]];}}
function panel(){const doc={createElement:t=>new Element(t,doc)},root=new Element('section',doc);root.slots=Object.fromEntries(['status','summary','counts','timing','positions','paired','scope','proof'].map(k=>[k,new Element('div',doc)]));return root;}
function walk(node){return [node,...node.children.flatMap(walk)];}
const {revisedRuleInteractiveReady,renderRevisedRuleInteractive}=await import('../web/interactive-physics.mjs');
test('acceptance requires ten matched native64 one-drop positions, audit and truthful count/timing denominators',()=>{
 assert.equal(revisedRuleInteractiveReady(acceptance()),true);
 for(const edit of [x=>x.audit_status='pending',x=>x.physics_substeps=128,x=>x.controls_new=18,x=>x.native_releases=19,x=>x.results[0].capture=false,x=>x.results[0].bucket_xy_m=[1,1],x=>x.methods.revised.planning.mean_s=1,x=>x.results[0].retention_s=1-1e-6,x=>x.methods.revised.captures=9,x=>x.results[0].source_method='expanded',x=>x.results[0].outcome='setup refused',x=>x.paired.both=9]){const x=acceptance();edit(x);assert.equal(revisedRuleInteractiveReady(x),false);}
 const precise=acceptance();precise.results[0].retention_s=1-2e-16;assert.equal(revisedRuleInteractiveReady(precise),true);
});
test('acceptance display distinguishes inherited controls, actual HTTP wait, and previous 50-position benchmark',()=>{
 const r=panel(),data=acceptance();renderRevisedRuleInteractive(r,data);
 assert.match(r.slots.summary.textContent,/8\/10 first drops.*8\/10/);
 assert.match(r.slots.scope.textContent,/18 matched controls belong.*not rerun.*two CPU searches.*50-position results.*unchanged/);
 assert.match(r.slots.paired.textContent,/not proof of capture everywhere/);
 assert.ok(walk(r.slots.timing).some(n=>n.textContent==='Mean HTTP wait for plan'));
 assert.ok(walk(r.slots.timing).some(n=>n.textContent==='Mean wait for simulated drop'));
 assert.equal(walk(r).some(n=>n.tagName==='button'),false);
 const old=r.slots.counts.children[0];renderRevisedRuleInteractive(r,structuredClone(data));assert.equal(old,r.slots.counts.children[0]);
 renderRevisedRuleInteractive(r,{...data,audit_status:'pending'});assert.equal(r.slots.counts.children.length,0);assert.equal(r.slots.paired.textContent,'');
});
test('new acceptance is additive and refreshed without rewriting prior panels or performing controls',()=>{
 const app=readFileSync(new URL('../web/app.js',import.meta.url),'utf8'),html=readFileSync(new URL('../web/index.html',import.meta.url),'utf8'),source=readFileSync(new URL('../web/interactive-physics.mjs',import.meta.url),'utf8');
 assert.ok(html.indexOf('id="revisedRuleInteractive"')<html.indexOf('id="revisedRuleComparison"'));
 assert.equal((app.match(/renderRevisedRuleInteractive\(\$\('revisedRuleInteractive'\), report\?\.revised_rule_interactive\)/g)||[]).length,2);
 assert.doesNotMatch(source.split('// Revised interactive planner: audited HTTP acceptance; never a live control.')[1],/fetch\(|innerHTML|\.drop\(|\.plan\(/);
});

test('measured route labels support native v4 contacts and historical aliases without losing planner identity',async()=>{
 const {runInNewContext}=await import('node:vm');
 const app=readFileSync(new URL('../web/app.js',import.meta.url),'utf8');
 const source=app.slice(app.indexOf('function interactiveOutcomeLabel('),app.indexOf('function applyResult('));
 const context={};runInNewContext(source,context);
 const routes={direct:'Direct capture',table_assisted:'Table-assisted capture',robot_assisted:'Robot-assisted capture',mixed_assisted:'Capture after multiple contact types',other_assisted:'Capture after another contact',table:'Table-assisted capture',arm_assisted_capture:'Robot-assisted capture',flight_miss:'Miss',invalid_physics:'Invalid physics'};
 for(const [route,label] of Object.entries(routes))assert.equal(context.interactiveOutcomeLabel(route),label);
 for(const unknown of [null,undefined,'new_unrecognized_route','constructor','__proto__'])assert.equal(context.interactiveOutcomeLabel(unknown),'Outcome unknown');
 assert.equal(context.interactivePlannerLabel('revised'),'Revised planner');assert.equal(context.interactivePlannerLabel('hybrid'),'Current planner · manual fallback');
 assert.equal(context.interactivePlannerLabel('classic'),'Original planner');assert.equal(context.interactivePlannerLabel('fast'),'Faster planner');
 assert.equal(context.interactivePlannerLabel('constructor'),'Physics planner');
 assert.match(app,/const outcome = interactiveOutcomeLabel\(result.outcome\)/);assert.match(app,/const plannerLabel = interactivePlannerLabel\(result.planner\)/);
 const doc=readFileSync(new URL('../INTERACTIVE_REVISED.md',import.meta.url),'utf8');assert.match(doc,/\*\*Run one drop\*\*/);assert.doesNotMatch(doc,/\*\*Drop once\*\*/);
});
