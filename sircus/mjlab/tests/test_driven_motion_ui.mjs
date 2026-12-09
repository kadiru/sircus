import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {InteractivePhysics,drivenReplayPointer,drivenReplayMatches,loadDrivenReplay,motionMeasurementRows,measuredMotionTrace,measuredMotionFrame,measuredMotionMarkers,drivenMotionComparisonReady,renderDrivenMotionComparison} from '../web/interactive-physics.mjs';
const xy=[.61,-.33],hash='a'.repeat(64),response=v=>({ok:true,json:async()=>v});
const frame=(time,phase='approach')=>({time,phase,q10:[0,time],q14:[1,time],link_positions10:[[0,0,0],[.6,0,.7]],link_positions14:[[1.3,0,0],[.6,0,.4]],board_center_m:[.6,0,.4],board_quaternion_wxyz:[1,0,0,0],ball:[.6,0,.7-time*.01]});
const motion=(released=true)=>({version:'sircus-driven-motion-trace-v1',frames:[frame(0),frame(1,'settle'),frame(2,released?'flight':'settle')],released,release_time:released?1:null,reason:released?null:'Joint speed did not settle'});
const preview=()=>({status:'feasible',bucket_xy_m:xy,configuration:{board_center_m:[.6,0,.4],board_quaternion_wxyz:[1,0,0,0],release_center_m:[.6,0,.7],q10:[0,1],q14:[1,0],link_positions10:[[0,0,0],[.6,0,.7]],link_positions14:[[1.3,0,0],[.6,0,.4]]}});
const native=(released=true)=>({...preview(),status:'completed',capture:released,retention_s:released?1:0,provenance:{substeps:64},motion_trace:motion(released),trajectory:[{time:0,ball:[.6,0,.7]},{time:1,ball:[.6,-.3,.1]}]});
test('full motion validates actual complete samples, increasing time and release boundary',()=>{
 const r=native();assert.equal(measuredMotionTrace(r),r.motion_trace);
 for(const change of [r=>r.motion_trace.frames[1].time=0,r=>r.motion_trace.frames[1].q10=[],r=>r.motion_trace.frames[1].q14.push(1),r=>r.motion_trace.frames[1].board_quaternion_wxyz=[0,0,0,0],r=>r.motion_trace.frames[1].link_positions10[1][0]=NaN,r=>r.motion_trace.frames[1].phase='',r=>r.motion_trace.release_time=3,r=>r.motion_trace.frames=[]]){
  const changed=structuredClone(r);change(changed);assert.equal(measuredMotionTrace(changed),null);
 }
 assert.equal(measuredMotionTrace({trajectory:r.trajectory}),null);
});
test('blocked release can replay the recorded arm motion but cannot claim capture or a release time',()=>{
 const r=native(false);assert.equal(measuredMotionTrace(r),r.motion_trace);
 assert.equal(measuredMotionTrace({...r,capture:true}),null);
 r.motion_trace.release_time=1;assert.equal(measuredMotionTrace(r),null);
});
test('replay chooses a measured sample rather than inventing interpolation of joint or link poses',()=>{
 const trace=motion();assert.equal(measuredMotionFrame(trace,.99),trace.frames[0]);assert.equal(measuredMotionFrame(trace,1),trace.frames[1]);assert.equal(measuredMotionFrame(trace,99),trace.frames[2]);assert.equal(measuredMotionFrame(trace,NaN),null);
});
function harness(capabilities={enabled:true,motion_modes:['held','driven'],default_motion_mode:'held'}){
 const calls=[];let handler=()=>response(capabilities);const client=new InteractivePhysics({fetcher:async(url,options)=>{calls.push({url,options});return handler(url,options);},schedule:()=>0,cancel:()=>{}});
 return {client,calls,set handler(fn){handler=fn;}};
}
function setReady(h){h.client.publish({state:'ready',id:'one',bucket_xy_m:xy,preview:preview()});}
test('motion choice is explicitly advertised; changing it cannot start a plan or drop',async()=>{
 const h=harness();await h.client.initialize();assert.equal(h.client.motionMode,'held');setReady(h);
 const count=h.calls.length;assert.equal(h.client.selectMotionMode('driven'),true);assert.equal(h.calls.length,count);assert.equal(h.client.canDrop,true);
 h.handler=()=>response({id:'one',state:'running',bucket_xy_m:xy,motion_mode:'driven'});await h.client.drop();
 const drop=h.calls.find(c=>c.url.endsWith('/drop'));assert.deepEqual(JSON.parse(drop.options.body),{motion_mode:'driven'});assert.equal(h.client.selectMotionMode('held'),false);assert.equal(await h.client.drop(),false);
 const legacy=harness({enabled:true});await legacy.client.initialize();assert.equal(legacy.client.selectMotionMode('driven'),false);assert.equal(legacy.client.motionMode,'held');
});
test('unsupported default motion cannot accidentally opt a legacy server into movement',async()=>{
 const h=harness({enabled:true,default_motion_mode:'driven'});await h.client.initialize();assert.equal(h.client.motionMode,'held');
});
function display(){
 return {version:'sircus-driven-motion-comparison-display-v1',status:'completed',audit_status:'passed',positions:10,physics_substeps:64,training_performed:false,checks_count:100,provenance:Object.fromEntries(['report_sha256','audit_sha256','positions_sha256','source_sha256'].map(k=>[k,hash])),results:Array.from({length:10},(_,i)=>['held','driven'].map(mode=>{
  const released=mode==='held'||i<8,r=native(released);r.bucket_xy_m=[i/100,-.3];if(mode==='held')delete r.motion_trace;
  return {case:`case${i}`,mode,bucket_xy_m:r.bucket_xy_m,shot_sha256:hash,capture:released,released,retention_s:released?1:0,outcome:released?'direct':'unsettled',duration_s:mode==='held'?3:8,reason:released?null:'Joint speed did not settle',replay:r};
 })).flat()};
}
class Element{constructor(tag,doc){this.tagName=tag;this.ownerDocument=doc;this.children=[];this.textContent='';}append(...n){this.children.push(...n);}replaceChildren(...n){this.children=n;}querySelector(s){return this.slots[s.match(/="([^"]+)"/)[1]];}}
const walk=n=>[n,...n.children.flatMap(walk)];
function panel(){const doc={createElement:t=>new Element(t,doc)},root=new Element('section',doc);root.slots=Object.fromEntries(['counts','positions','status','summary','scope','proof'].map(k=>[k,new Element('div',doc)]));return root;}
test('comparison requires the same ten targets, same shot settings, two modes, 64 substeps and audit',()=>{
 assert.equal(drivenMotionComparisonReady(display()),true);
 for(const change of [x=>x.audit_status='pending',x=>x.physics_substeps=128,x=>x.results.pop(),x=>x.results[1].shot_sha256='b'.repeat(64),x=>x.results[1].bucket_xy_m=[.9,.3],x=>x.results[1].mode='held',x=>x.results[1].retention_s=.99,x=>x.training_performed=true,x=>x.results[19].capture=true]){const x=display();change(x);assert.equal(drivenMotionComparisonReady(x),false);}
});
test('comparison keeps refused releases in denominator and replay only loads evidence on explicit click',()=>{
 const root=panel(),data=display(),clicked=[];renderDrivenMotionComparison(root,data,row=>clicked.push(row));
 assert.match(root.slots.summary.textContent,/10\/10.*8\/10.*refused release counts/);assert.match(root.slots.scope.textContent,/9\/10.*historical.*kinematically carried.*not a tested grasp/);
 const buttons=walk(root.slots.positions).filter(n=>n.tagName==='button');assert.equal(buttons.length,20);assert.equal(clicked.length,0);buttons[1].onclick();assert.equal(clicked[0],data.results[1]);
 assert.ok(walk(root.slots.positions).some(n=>n.textContent==='Replay full motion'));assert.ok(walk(root.slots.positions).some(n=>n.textContent==='Not released'));
 const first=root.slots.positions.children[0];renderDrivenMotionComparison(root,structuredClone(data),()=>{});assert.equal(root.slots.positions.children[0],first);
 renderDrivenMotionComparison(root,{...data,audit_status:'pending'});assert.equal(root.slots.positions.children.length,0);
});
test('mismatched or broken motion recordings cannot supply replay buttons',()=>{
 const root=panel(),data=display();data.results[1].replay.motion_trace.frames[1].q10=[];data.results[3].replay.bucket_xy_m=[0,0];
 renderDrivenMotionComparison(root,data,()=>{});assert.equal(walk(root.slots.positions).filter(n=>n.tagName==='button').length,18);
});
test('viewer wiring uses measured arm samples, clears stale motion, and preserves old panels',()=>{
 const app=readFileSync(new URL('../web/app.js',import.meta.url),'utf8'),html=readFileSync(new URL('../web/index.html',import.meta.url),'utf8');
 assert.match(app,/currentMotion = measuredMotionTrace\?\.\(result\)/);assert.match(app,/measuredMotionFrame\(currentMotion,playTime\)/);assert.match(app,/drawArms\(frame\);lastMotionFrame=frame/);
 assert.match(app,/currentMotion = null; lastMotionFrame = null/);assert.equal((app.match(/renderDrivenMotionComparison\(\$\('drivenMotionComparison'\)/g)||[]).length,2);
 assert.ok(html.indexOf('id="drivenMotionComparison"')<html.indexOf('id="revisedRuleInteractive"'));assert.equal((html.match(/id="motionPhase"/g)||[]).length,1);
 assert.match(html,/Replay loads measured samples.*does not run another drop/);
});

test('settling measurements have explicit display units and unavailable numbers are never shown as zero',()=>{
 const rows=motionMeasurementRows({approach_duration_s:2.3,settling_duration_s:.5,settle_gate:{board_position_error_m:.0015,dropper_position_error_m:NaN,joint_velocity_rad_s:Math.PI/180}});
 assert.deepEqual(rows,[['Approach duration','2.30 s'],['Wait after planned arrival (includes batch synchronization)','0.50 s'],['Largest joint speed','1.00 °/s'],['Board position error','1.50 mm']]);
 assert.deepEqual(motionMeasurementRows({}),[]);
});

test('accelerated replay is offered only for measured full motion and cannot change simulation controls',()=>{
 const app=readFileSync(new URL('../web/app.js',import.meta.url),'utf8'),html=readFileSync(new URL('../web/index.html',import.meta.url),'utf8');
 for(const speed of ['4','10'])assert.ok(html.includes(`value="${speed}" data-motion-speed hidden disabled`));
 assert.match(app,/option.hidden=!currentMotion;option.disabled=!currentMotion/);assert.match(app,/if\(currentMotion\)\$\('speed'\).value='4'/);
 assert.match(html,/Playback speed; does not change simulation speed/);
});

const {webcrypto,createHash}=await import('node:crypto');
function replayFile(value=native()){
 const bytes=new TextEncoder().encode(JSON.stringify(value)),row={case:'01',mode:'driven',bucket_xy_m:xy,capture:value.capture,released:value.motion_trace.released,replay_url:'/api/driven-replays/01-driven',replay_sha256:createHash('sha256').update(bytes).digest('hex')};
 return {row,bytes,value,response:{ok:true,headers:{get:()=>String(bytes.byteLength)},arrayBuffer:async()=>bytes.buffer}};
}
test('lazy replay supports only fixed local paths and hashes; report rendering performs no fetch',()=>{
 const {row}=replayFile();assert.equal(drivenReplayPointer(row),true);
 for(const replay_url of ['https://remote.example/01-driven','/api/driven-replays/../secrets','/api/driven-replays/01-driven?run=1','/api/driven-replays/%2e%2e','/api/driven-replays/01/driven'])assert.equal(drivenReplayPointer({...row,replay_url}),false);
 assert.equal(drivenReplayPointer({...row,replay_sha256:'bad'}),false);
 const data=display();for(const item of data.results){delete item.replay;item.replay_url=`/api/driven-replays/${item.case}-${item.mode}`;item.replay_sha256=hash;}
 const root=panel(),clicked=[];renderDrivenMotionComparison(root,data,r=>clicked.push(r));assert.equal(clicked.length,0);
 const buttons=walk(root.slots.positions).filter(n=>n.tagName==='button');assert.equal(buttons.length,20);buttons[0].onclick();assert.equal(clicked[0],data.results[0]);
});
test('one explicit lazy load fetches immutable bytes, verifies SHA256, and preserves all measured samples',async()=>{
 const file=replayFile(),calls=[];
 const loaded=await loadDrivenReplay(file.row,{subtle:webcrypto.subtle,fetcher:async(url,options)=>{calls.push({url,options});return file.response;}});
 assert.deepEqual(loaded,file.value);assert.equal(calls.length,1);assert.equal(calls[0].url,file.row.replay_url);assert.equal(calls[0].options.method,'GET');assert.equal(calls[0].options.redirect,'error');
 assert.equal(drivenReplayMatches(file.row,loaded),true);
});
test('lazy replay refuses changed bytes, another target, wrong substeps, malformed motion or status',async()=>{
 const file=replayFile();
 await assert.rejects(loadDrivenReplay({...file.row,replay_sha256:hash},{subtle:webcrypto.subtle,fetcher:async()=>file.response}),/checksum/);
 for(const change of [v=>v.bucket_xy_m=[1,1],v=>v.capture=false,v=>v.provenance.substeps=128,v=>v.motion_trace.frames[1].time=0,v=>v.status='running']){
  const changed=structuredClone(file.value);change(changed);const other=replayFile(changed);
  await assert.rejects(loadDrivenReplay({...file.row,replay_sha256:other.row.replay_sha256},{subtle:webcrypto.subtle,fetcher:async()=>other.response}),/does not match/);
 }
 let calls=0;await assert.rejects(loadDrivenReplay({...file.row,replay_url:'https://remote.example/'},{subtle:webcrypto.subtle,fetcher:async()=>{calls++;}}),/No valid local/);assert.equal(calls,0);
 await assert.rejects(loadDrivenReplay(file.row,{subtle:webcrypto.subtle,fetcher:async()=>({...file.response,headers:{get:()=>String(65*1024*1024)}})}),/too large/);
});
test('inline compatibility never fetches; blocked lazy recording remains a non-release',async()=>{
 const file=replayFile(native(false));file.value.status='blocked';const blocked=replayFile(file.value);
 assert.equal((await loadDrivenReplay(blocked.row,{subtle:webcrypto.subtle,fetcher:async()=>blocked.response})).motion_trace.released,false);
 let fetched=false;await loadDrivenReplay({...blocked.row,replay:blocked.value},{fetcher:async()=>{fetched=true;}});assert.equal(fetched,false);
});
test('changing the scene while a replay loads prevents stale scene replacement',async()=>{
 const {runInNewContext}=await import('node:vm'),app=readFileSync(new URL('../web/app.js',import.meta.url),'utf8');
 const source=app.slice(app.indexOf('async function replayDrivenComparison('),app.indexOf('function replaySavedPhysics('));
 let resolve;const played=[],nodes={};const ctx={pending:false,physics:{busy:false},loadDrivenReplay:()=>new Promise(done=>{resolve=done;}),drivenReplayEpoch:0,drivenReplayAbort:null,AbortController,
  $:id=>nodes[id]||(nodes[id]={textContent:'',scrollIntoView:()=>{}}),replaySavedPhysics:row=>played.push(row)};
 ctx.clearResult=()=>{ctx.drivenReplayEpoch++;ctx.drivenReplayAbort?.abort();ctx.drivenReplayAbort=null;};runInNewContext(source,ctx);
 const loading=ctx.replayDrivenComparison(replayFile().row);ctx.clearResult();resolve(native());await loading;assert.equal(played.length,0);
 const next=ctx.replayDrivenComparison(replayFile().row);resolve(native());await next;assert.equal(played.length,1);assert.match(nodes.drivenReplayStatus.textContent,/Verified/);
});

test('phase jumps use measured transitions and the recorded release timestamp, never inferred contact events',()=>{
 const value=native();value.motion_trace.release_time=1.5;
 assert.deepEqual(measuredMotionMarkers(value),[{time:0,label:'Arm approach'},{time:1,label:'Wait / settling'},{time:1.5,label:'Release ball'},{time:2,label:'Ball flight'}]);
 const blocked=native(false);assert.equal(measuredMotionMarkers(blocked).some(m=>m.label==='Release ball'),false);
 blocked.motion_trace.frames[2].phase='release_blocked';assert.equal(measuredMotionMarkers(blocked).at(-1).label,'Release withheld');
 blocked.motion_trace.frames[1].time=0;assert.deepEqual(measuredMotionMarkers(blocked),[]);
});
