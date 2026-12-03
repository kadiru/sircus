import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {PLACEMENT_AIM_VERSION,placementAimReady,renderPlacementAim} from '../web/interactive-physics.mjs';
function sample(){
  const h='a'.repeat(64),group=(n,c)=>({requested:n,completed:n,released:n,captures:c,invalid_physics:0});
  return {version:PLACEMENT_AIM_VERSION,status:'completed',audit_status:'passed',cohort:'development',physics_substeps:64,repeats_per_capture:3,live_default_changed:false,training_performed:false,checks_count:10,controls:{passed:18,total:18},preservation:{settings:16,completed:48,captures:48},provenance:{report_sha256:h,audit_sha256:h,contract_sha256:h,manifest_sha256:h},results:[{id:'postik-test-34',bucket_xy_m:[1.098201,-.103146],proposed:100,checked:40,admitted:8,selected:2,confirmed_settings:1,results:{original:group(3,0),search:group(2,1),repeat:group(3,3)},search_families:{lateral_aim:{settings_tested:1,initial_captures:1,confirmed_settings:1},height_aim:{settings_tested:1,initial_captures:0,confirmed_settings:0}},settings:[{candidate_id:'shot-1',source_bank_id:'source-1',values:[.4,-.2,.3,30,.4],source_distance_m:.1,search_family:'lateral_aim',board_heading_offset_deg:2,board_twist_deg:0,repeat_completed:3,repeat_captures:3}]}],totals:{positions:1,settings_tested:2,initial_captures:1,search_invalid_physics:0,confirmed_settings:1,recovered_positions:1,diagnostic_releases:8},native_releases:74};
}
class Node{constructor(doc,tag='div'){this.ownerDocument=doc;this.tagName=tag;this.children=[];this.textContent='';}append(...ns){this.children.push(...ns);}replaceChildren(...ns){this.children=ns;}querySelector(s){return this.slots[s.match(/="([^"]+)"/)[1]];}}
function root(){const d={createElement:tag=>new Node(d,tag)},r=new Node(d);r.slots=Object.fromEntries(['positions','families','settings','status','summary','proof'].map(k=>[k,new Node(d)]));return r;}
function words(node){return [node.textContent,...node.children.map(words)].join(' ');}
function descendants(node,tag){return [...(node.tagName===tag?[node]:[]),...node.children.flatMap(n=>descendants(n,tag))];}
test('final display requires complete repeats, controls, preservation and independent audit',()=>{
  assert.equal(placementAimReady(sample()),true);
  for(const mutate of [x=>x.audit_status='pending',x=>x.results[0].results.repeat.invalid_physics=1,x=>x.results[0].results.search.invalid_physics=1,x=>x.physics_substeps=128,x=>x.live_default_changed=true,x=>x.training_performed=true,x=>x.preservation.completed=47,x=>x.preservation.settings=15,x=>x.controls.passed=17,x=>x.results[0].results.repeat.completed=2,x=>x.results[0].settings[0].repeat_captures=2,x=>x.totals.recovered_positions=2,x=>x.native_releases=73,x=>x.results[0].checked=257,x=>x.results[0].search_families.lateral_aim.initial_captures=0,x=>x.results[0].settings[0].search_family='unknown',x=>x.results[0].settings[0].board_heading_offset_deg=NaN,x=>x.results[0].settings[0].board_twist_deg=NaN]){const x=sample();mutate(x);assert.equal(placementAimReady(x),false);}
});
test('explains discovery and repeats without claiming a new policy score',()=>{
  const r=root();renderPlacementAim(r,sample());
  assert.match(r.slots.summary.textContent,/1098.2, -103.1.*2 new settings.*1 captured initially.*1 captured all three/);
  assert.match(r.slots.summary.textContent,/not a new policy score/);
  assert.match(words(r.slots.positions),/16 settings · 48\/48/);
  assert.match(words(r.slots.families),/Move sideways \+ aim.*Change height \+ aim/);
  assert.match(words(r.slots.settings),/Heading offset/);
  renderPlacementAim(r,{...sample(),audit_status:'pending'});
  for(const k of ['positions','families','settings'])assert.equal(r.slots[k].children.length,0);
  assert.equal(r.slots.summary.textContent,'');
});
test('narrow-screen tables use two-column metrics and setting details instead of a wide recipe row',()=>{
  const r=root();renderPlacementAim(r,sample());
  for(const slot of ['positions','settings']){
    const tables=descendants(r.slots[slot],'table');assert.ok(tables.length>0);
    for(const table of tables)for(const row of descendants(table,'tr'))assert.equal(row.children.length,2);
  }
  assert.equal(descendants(r.slots.settings,'details').length,1);
  assert.equal(descendants(r.slots.families,'thead')[0].children[0].children.length,4);
});
test('zero captures has a bounded-search explanation and later evidence replaces it cleanly',()=>{
  const x=sample();x.results[0].results.search.captures=0;x.results[0].results.repeat={requested:0,completed:0,released:0,captures:0,invalid_physics:0};x.results[0].settings=[];x.results[0].confirmed_settings=0;x.results[0].search_families.lateral_aim.initial_captures=0;x.results[0].search_families.lateral_aim.confirmed_settings=0;Object.assign(x.totals,{initial_captures:0,confirmed_settings:0,recovered_positions:0,diagnostic_releases:5});x.native_releases=71;
  assert.equal(placementAimReady(x),true);const r=root();renderPlacementAim(r,x);
  assert.match(r.slots.settings.textContent,/does not prove the position impossible/);
  renderPlacementAim(r,sample());assert.doesNotMatch(words(r.slots.settings),/impossible/);
});
test('additive read-only panel retains earlier reports without execution controls',()=>{
  const html=readFileSync(new URL('../web/index.html',import.meta.url),'utf8'),app=readFileSync(new URL('../web/app.js',import.meta.url),'utf8');
  for(const id of ['placementAim','remainingTwo','nearbyFour','checkedAlternatives','postikRanker'])assert.equal((html.match(new RegExp(`id="${id}"`,'g'))||[]).length,1);
  const panel=html.split('<section id="placementAim"')[1].split('</section>')[0];
  assert.doesNotMatch(panel,/<button|<input|<select/);assert.match(panel,/later table, rim and robot rebounds are allowed/);
  assert.equal((app.match(/renderPlacementAim\(\$\('placementAim'\), report\?\.placement_aim\)/g)||[]).length,2);
});
test('invalid simulations stay separate from valid misses without reducing attempts',()=>{
  const x=sample();x.results[0].results.search.invalid_physics=1;x.totals.search_invalid_physics=1;
  assert.equal(placementAimReady(x),true);const r=root();renderPlacementAim(r,x);
  assert.match(r.slots.summary.textContent,/2 new settings/);assert.match(r.slots.summary.textContent,/Search invalid-physics drops: 1/);assert.match(r.slots.summary.textContent,/do not establish a valid flight miss/);assert.match(words(r.slots.positions),/Valid search misses 0/);
});
