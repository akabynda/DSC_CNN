"use strict";
const vm=require("node:vm"),fs=require("node:fs"),assert=require("node:assert/strict");
const path=require("node:path"),base=path.resolve(__dirname,"..");
const html=fs.readFileSync(path.join(base,"index.html"),"utf8");
const raw=fs.readFileSync(path.join(base,"data","validation.js"),"utf8").trim();
const snapshot=/^globalThis\.POINTNET_GZIP="([A-Za-z0-9+/=]+)";$/.exec(raw);
assert(snapshot,"Expected packed validation file");
const json=require("node:zlib").gunzipSync(Buffer.from(snapshot[1],"base64")).toString("utf8");
const data=JSON.parse(json);
assert.equal(data.validation,"e4615b451f79f13f97952650fd4e0ce690ab4969f618581bb18f9330dd343082");
assert.doesNotMatch(json,/[\\/<>@\u0400-\u04ff]/);
assert.doesNotMatch(json,/"(?:sources|generation|next_stage_authorized|selected_rows|basis|weights|config|probe|status)":/);
for(const report of [data.stage3,data.stage4,data.scale]){
 assert.equal(report.split,"validation");
 assert.equal(report.images,1000);
 assert.equal(report.fingerprint,data.validation);
 assert.equal(report.seed,0);
}
assert.doesNotMatch(html,/reference figures|file:\/|[\u0400-\u04ff]/i);
assert.doesNotMatch(html,/<iframe|(?:src|href)="(?:https?:|file:|\/)/i);
for(const file of ["app.js","style.css","load.js"]){
 const text=fs.readFileSync(path.join(base,"assets",file),"utf8");
 assert.doesNotMatch(text,/\bfetch\(|\bXMLHttpRequest\b|\u0000|[\u0400-\u04ff]/);
}
assert.equal(data.truth.length,1000);
assert.equal(new Set(data.truth.map(t=>t.seed)).size,1000);
assert.deepEqual(fs.readdirSync(path.join(base,"figures")).sort(),data.truth.map(t=>t.seed+".webp").sort());
assert.deepEqual(fs.readdirSync(path.join(base,"data")),["validation.js"]);
assert.deepEqual(fs.readdirSync(path.join(base,"assets")).sort(),["app.js","load.js","style.css"]);
const nodes={},buttons=[],listeners={},location={hash:""};
function element(tag){
 const x={dataset:{},style:{},checked:tag.includes(" checked"),hidden:tag.includes(" hidden"),
 value:tag.match(/ value="([^"]+)"/)?.[1]??"",textContent:"",innerHTML:"",
 classList:{toggle(){}},getAttribute(k){return this[k]},setAttribute(k,v){this[k]=v},scrollIntoView(){}};
 for(const m of tag.matchAll(/data-(\w+)="([^"]+)"/g))x.dataset[m[1]]=m[2];
 return x
}
for(const match of html.matchAll(/<[^<>]+ id="([^"]+)"[^<>]*>/g)){
 assert(!nodes[match[1]],match[1]);nodes[match[1]]=element(match[0]);
}
for(const match of html.matchAll(/<(button|a) [^<>]*data-\w+="[^"]+"[^<>]*>/g))buttons.push(element(match[0]));
const node=k=>{assert(nodes[k],"Missing "+k);return nodes[k]};
const context={POINTNET:data,location,document:{getElementById:node,
 querySelectorAll(s){const k=s.match(/data-(\w+)/)[1];return buttons.filter(x=>x.dataset[k]!==undefined)}},
 history:{replaceState(a,b,x){location.hash=x}},
 window:{scrollTo(){},addEventListener(k,f){listeners[k]=f}},console};
vm.createContext(context);
const js=code=>vm.runInContext(code,context);
js(fs.readFileSync(path.join(base,"assets","app.js"),"utf8"));
const state=js("state");
function valid(){
 for(const id of ["methodA","methodB","sampleText","samplePoints","studyList","scaling","scaleDetail","scaleGraphs","reuse","reuseDetails","boundaries","corrections","common","tieTable","adjustTable","matrix","stats","context","technical","events","svgA","svgB","marks","options","qGraph","tGraph","cutTable","tolTable","explain","figChange"]){
  const n=node(id);assert(!/NaN|undefined|Infinity/.test(n.innerHTML+" "+n.textContent),id)
 }
 for(const side of ["A","B"]){
  const marks=node("svg"+side).innerHTML;
  assert(!/stroke="[0-9.]+"/.test(marks),"Prediction stroke must be a color");
  assert(!/ r="-/.test(marks),"Negative marker radius");
 }
 assert.equal(node("imageA").src,node("imageB").src);
 assert.equal(node("imageA").style.transform,node("imageB").style.transform)
}
const extraCount=data.scale.table.length-1,count=30+extraCount;
assert.equal(js("ids.length"),count);assert.equal(Object.keys(data.models).length,52+extraCount);
assert.equal(state.section,"study");
assert.deepEqual(Array.from(js("methodGroups.flatMap(([,keys])=>keys)")).sort(),Array.from(js("ids")).sort());
for(const id of js("ids"))assert(js('description("'+id+'")').length>24);
for (const mode of ["fixed","aligned"]) {
 state.mode=mode;
 for(const id of ["confidence4","confidence8","shape4","shape8"]) {
  const verdict=js('verdict("'+id+'")');
  if(mode==="aligned")assert.equal(verdict,"Diagnostic");
  else {
   assert.equal(data.filterComparisons.fixed[id].qualifies,false);
   assert.match(verdict,/Fail at 0\.45/);
  }
 }
}
state.mode="selected";
const readme=fs.readFileSync(path.join(base,"README.md"),"utf8");
const number=n=>n.toLocaleString("en-US");
for(const key of js("ids.slice(0,30)")){
 const m=js('get("'+key+'")'),s=m.scores,d=m.diagnostics;
 const row=[js('labels["'+key+'"]'),m.threshold.toFixed(2),s.f1.toFixed(5),number(d.extra),
  number(s.boundary_correct),d.same_both+d.adjacent_both,d.link_f1.toFixed(4)].join(" | ");
 assert(readme.includes("| "+row+" |"),"Stale method summary for "+key)
}
assert.equal(state.a,"hybrid");
assert.equal(state.b,data.scale.through);
assert.equal(data.scale.through,data.scale.table.at(-1).method);
assert.equal(data.scale.effects.length,extraCount*(extraCount+1)/2);
for(const [i,row] of data.scale.table.entries()){
 const m=data.models[row.method];
 const summary=[number(row.unique),row.f1.toFixed(5),number(row.matched),number(row.extra),
  number(row.full)+" ("+(row.rate*100).toFixed(2)+"%)",row.both,(row.training_seconds/3600).toFixed(2)].join(" | ");
 assert(readme.includes("| "+summary+" |"),"Stale scaling summary for "+row.method);
 assert.equal(row.unique,40000*2**i);
 assert.equal(row.passes,2);
 assert.equal(row.presentations,2*row.unique);
 assert.equal(row.attempts,6672*2**i);
 assert.equal(row.f1,m.scores.f1);
 assert.equal(row.full,m.scores.boundary_correct);
 assert.equal(row.singles,m.scores.single_boundary_correct);
 assert.equal(row.single_total,605);
 assert.equal(row.eligible,16606);
 assert.equal(row.extra,m.diagnostics.extra);
 assert.equal(row.both,m.diagnostics.same_both+m.diagnostics.adjacent_both);
 assert.equal(row.link_f1,m.diagnostics.link_f1);
 assert.equal(row.training_seconds,Number(m.models.reduce((s,v)=>s+v.seconds,0).toFixed(2)));
 for(const fit of m.models){
  assert.equal(row[fit.mode+"_updates"],fit.updates);
  assert.equal(row[fit.mode+"_selected_at"],fit.epoch*row.presentations/8);
  assert.equal(fit.updates+fit.skipped,row.attempts);
 }
 assert.equal(row.threshold,.40);
 assert(node("scaling").innerHTML.includes(row.f1.toFixed(5)));
 assert(node("scaleGraphs").innerHTML.includes(row.f1.toFixed(4)));
 assert(node("scaleGraphs").innerHTML.includes((row.rate*100).toFixed(2)+"%"));
}
// The plot must fill the available width with measured sizes only.
let endpoints;
for(const n of [2,3,4]){
 const rows=Array.from({length:n},(_,i)=>({unique:40000*2**i,f1:.5+i/10}));
 const svg=js('sizePlot('+JSON.stringify(rows)+',"f1","Center F1",v=>fmt(v))');
 const ticks=Array.from(svg.matchAll(/>([\d,]+)<\/text>/g),m=>m[1]);
 assert.deepEqual(ticks,rows.map(r=>number(r.unique)));
 const xs=Array.from(svg.matchAll(/<circle [^>]*cx="([\d.]+)"/g),m=>Number(m[1]));
 assert.equal(xs.length,n);
 endpoints??=[xs[0],xs.at(-1)];
 assert.deepEqual([xs[0],xs.at(-1)],endpoints);
 assert(xs.every((x,i)=>i===0||x>xs[i-1]));
}
for(let i=0;i<js("scaleChoices.length");i++){
 node("scalePresets").onclick({target:{closest:()=>({dataset:{compare:i}})}});
 assert.equal(state.a,js("scaleChoices["+i+"][0]"));
 assert.equal(state.b,js("scaleChoices["+i+"][1]"));
 valid();
}
assert.equal(data.stage4.ranking.length,3);
assert.equal(js('models[xKey("repeat","fixed")]===models.refined_max'),true);
for(const [i,key] of data.stage4.ranking.entries()){
 const m=data.models[key],row=data.stage4.table.find(a=>a.method===key);
 assert.equal(m.threshold,.40);
 assert.equal(row.unique*row.passes,80000);
 assert.equal(row.matched,m.scores.matched);
 assert.equal(row.full,m.scores.boundary_correct);
 assert.equal(row.f1,m.scores.f1);
 assert(node("reuse").innerHTML.includes(row.f1.toFixed(5)));
 if(i>0){
  const prev=data.models[data.stage4.ranking[i-1]].scores;
  assert(prev.f1>m.scores.f1||(prev.f1===m.scores.f1&&prev.boundary_correct>=m.scores.boundary_correct))
 }
}
{
 const saved=location.hash;
 for(const i of [1,2]){
  location.hash="#repeat/hybrid/510000477/selected/e"+i+"/40/8/0/figure/all/1100";
  listeners.hashchange();valid();
  assert.equal(state.i,360);
  for(const side of ["A","B"]){
   const marks=node("svg"+side).innerHTML.match(new RegExp('data-event="'+i+'"',"g"))||[];
   assert.equal(marks.length,6,"Show the reference and predicted center and both pairs on figure 361")
  }
 }
 location.hash=saved;listeners.hashchange()
}
assert.equal(data.stage3.ranking.length,4);
for(const [j,key] of data.stage3.ranking.entries()){
 const m=data.models[key];
 assert.equal(m.threshold,.40);
 if(j>0){
  const prev=data.models[data.stage3.ranking[j-1]].scores;
  assert(prev.boundary_correct>m.scores.boundary_correct||(prev.boundary_correct===m.scores.boundary_correct&&prev.f1>=m.scores.f1))
 }
}
for(const name of ["mean","max"]){
 const a=data.models["before_"+name],b=data.models["refined_"+name];
 assert.deepEqual(a.cutoffs,b.cutoffs);assert.equal(a.threshold,.40);
 for(const [i,x] of a.frames.entries()){
  const y=b.frames[i];for(const k of ["rows","score","ids","xy","groups"])assert.deepEqual(x[k],y[k])
 }
}
assert(node("boundaries").innerHTML.includes("6,021"));
assert.equal(data.models.chosen8.threshold,.40);
assert.equal(data.models.chosen8.ties.changed,1);
assert.equal(data.models.chosen8.frames[973].rows.includes(109),true);
assert.equal(data.models.chosen8.frames[973].rows.includes(108),false);
assert.equal(data.models.confidence8.frames[973].rows.includes(108),true);
assert.equal(data.models.chosen8.scores.matched,10314);
assert.equal(data.models.chosen8.scores.boundary_correct,6021);
assert.equal(data.truth.length,1000);
assert.equal(js("ids.length*2"),node("matrix").innerHTML.split("data-method=").length-1);
for(const [k,m] of Object.entries(data.models)){
 assert.equal(m.frames.length,1000);
 let tp=0,fp=0,pairs=0,near=0,both=0,distinct=0;
 for(const [i,t] of data.truth.entries()){
  const v=m.frames[i],present=new Set(v.ids.filter(j=>j>=0));
  assert.equal(present.size,v.matched);
  assert.equal(v.extra,v.ids.filter(j=>j===-1).length);
  tp+=v.matched;fp+=v.extra;pairs+=v.pairs;near+=v.near.filter(Boolean).length;
  for(const [i,j] of t.close){
   if(present.has(i)&&present.has(j)){
    both++;const a=v.ids.indexOf(i),b=v.ids.indexOf(j);
    distinct+=!v.kind[a]&&!v.kind[b]&&v.groups[a]!==v.groups[b]?1:0;
   }
  }
 }
 const common=js("commonLinks(models['"+k+"'],models['"+k+"'])");
 assert.equal(common.shared,tp);assert.equal(common.close,both);
 assert.equal(common.tally[0].f1,m.diagnostics.link_f1);assert.equal(common.tally[0].split,distinct);
 assert.equal(tp,m.scores.matched);assert.equal(fp,m.diagnostics.extra);assert.equal(pairs,m.scores.boundary_correct);
 assert.equal(near,m.diagnostics.extra_near_match);assert.equal(both,m.diagnostics.same_both+m.diagnostics.adjacent_both);
 assert.equal(distinct,m.group_check.distinct_peak_groups);
 assert.equal(2*tp/(m.scores.present+tp+fp),m.scores.f1);
 assert.equal(m.cutoffs.length,19);assert.equal(m.curve.rows.length,33);
}
console.log("Totals, cutoffs, tolerance curves and grouping checked for all "+Object.keys(data.models).length+" stored configurations");
js(`for(const mode of modes)for(const k of ids)for(const l of ids){
 if(k===l)continue;
 state.mode=mode;state.a=k;state.b=l;
 const a=get(k),b=get(l),diff=gains(a,b);
 if(diff.hits[0]-diff.hits[1]!==b.scores.matched-a.scores.matched||diff.pairs[0]-diff.pairs[1]!==b.scores.boundary_correct-a.scores.boundary_correct)throw Error(k+" "+l);
 if((stage3.includes(k)||stage4.includes(k)||larger.includes(k))&&a.threshold!==.40)throw Error(k);
 if(mode==="selected"&&!stage3.includes(k)&&!stage4.includes(k)&&!larger.includes(k)&&winner(k)!==a.threshold)throw Error(k);
}`);
console.log("All "+(count*(count-1)*3).toLocaleString("en-US")+" directional comparisons match the raw center and pair counts");
for(const b of buttons.filter(b=>b.dataset.preset)){
 b.onclick();valid();assert.notEqual(state.a,state.b);
}
node("tieExample").onclick();
js("state.a='confidence4';state.b='link4';state.i=83;state.zoom='p0';state.subset='all';state.mode='selected';refresh()");
for(const side of ["A","B"]){
 const svg=node("svg"+side).innerHTML;
 assert(svg.includes('stroke="#007354"'),"Missing match styling");
 assert(svg.includes('r="3.3"'),"Match must use constant radius");
}
node("tieExample").onclick();valid();assert.equal(state.i,973);assert(node("explain").textContent.includes("Exactly equal"));
node("groupingExample").onclick();valid();assert.equal(state.i,83);assert.equal(state.zoom,"p0");
assert(node("captionA").textContent.includes("same group"));
assert(node("captionB").textContent.includes("different groups"));
assert.equal(js("subset.length"),17);
node("reset").onclick();
const fullView=location.hash;
delete node("reset").dataset.cleared;
listeners.hashchange();
assert.equal(state.zoom,"full","A shared full view should keep the selected zoom");
assert.equal(location.hash,fullView);
for(let z=0;z<3;z++){
 node("examples").onclick({target:{closest:()=>({dataset:{example:z}})}});
 assert.equal(state.i,[8,613,250][z]);assert.equal(node("example").hidden,false);
 assert(node("reason").textContent.includes("different"));
 const hash=location.hash;listeners.hashchange();assert.equal(hash,location.hash);valid();
 node("applyRules").onclick();assert.equal(state.section,"figure");valid()
}
function checkSweep(id,graph,rows,label){
 for(let j=0;j<rows[0].length;j++){
  node(id).value=j;node(id).oninput();valid();
  assert.equal(node(id)["aria-valuetext"],label(rows[0][j]));
  const svg=node(graph).innerHTML;
  for(const [i,side] of ["A","B"].entries()){
   assert(svg.includes(">"+side+" "+rows[i][j].f1.toFixed(4)+"</text>"));
  }
 }
}
for(const mode of ["selected","fixed","aligned"]){
 node("mode").value=mode;node("mode").onchange();
 const pair=js("[get(state.a),get(state.b)]");
 checkSweep("q","qGraph",pair.map(m=>m.cutoffs),r=>r.cutoff.toFixed(2));
 checkSweep("tol","tGraph",pair.map(m=>m.curve.rows),r=>"±"+r.px.toFixed(2)+" px");
 for(const s of html.split('id="subset"')[1].split("</select>")[0].matchAll(/value="([^"]+)"/g)){
  node("subset").value=s[1];node("subset").onchange();valid()
 }
 for(const [type,span] of [["scores",1],["thresholds",19],["tolerances",33]]){
  const [header,...lines]=js("downloadTable('"+type+"')").split("\r\n");
  const cols=header.split(",");
  assert.equal(lines.length,count*span);
  for(const [i,line] of lines.entries()){
   const key=js("ids["+Math.floor(i/span)+"]"),config=js("xKey('"+key+"',state.mode)");
   const m=data.models[config],s=m.scores,d=m.diagnostics;
   const source=type==="thresholds"?m.cutoffs[i%span]:type==="tolerances"?m.curve.rows[i%span]:{
    center_f1:2*s.matched/(s.present+s.matched+d.extra),matched:s.matched,visible:s.present,extra:d.extra,
    near:d.extra_near_match,full_correct:s.boundary_correct,full_eligible:s.boundaries,
    single_correct:s.single_boundary_correct,single_eligible:s.single_boundaries,
    close_both:d.same_both+d.adjacent_both,close_distinct:m.group_check.distinct_peak_groups,link_f1:d.link_f1
   };
   const expected={method:key,configuration:config,display_cutoff:m.threshold,...source};
   assert.deepEqual(cols,Object.keys(expected));
   assert.deepEqual(line.split(","),cols.map(k=>String(expected[k]??"")));
  }
 }
}
node("subset").value="all";node("subset").onchange();
node("number").value=1;node("number").onchange();
for(const [i,t] of data.truth.entries()){
 const rel="figures/"+t.seed+".webp";
 assert.equal(node("imageA").src,rel);assert(fs.existsSync(path.join(base,rel)));
 valid();
 for(let [prefix,arr] of [["p",t.close],["t",t.branches]]){
  for(const [j,pair] of arr.entries()){
   node("zoom").value=prefix+j;node("zoom").onchange();
   for(const id of pair.slice(0,2))for(const side of ["A","B"])assert(node("svg"+side).innerHTML.includes('data-event="'+id+'"'));
   valid()
  }
 }
 node("next").onclick()
}
for(const k of ["ends","groups","hidden","overlay"]){node(k).checked=!node(k).checked;node(k).onchange();valid()}
node("swap").onclick();valid();node("different").onclick();valid();
for(const [i,group,subset] of [[1,2,"different"],[8,0,"all"]]){
 js("Object.assign(state,{a:'confidence4',b:'shape4',mode:'aligned',i:"+i+",rad:4,q:40,g:0,subset:'all',zoom:'full'});refresh()");
 node("subset").value="different";node("subset").onchange();
 node("mode").value="fixed";node("mode").onchange();
 assert.equal(state.i,i,"Switching cutoffs in Compare must keep the current figure");
 assert.equal(state.subset,subset);
 assert.equal(state.g,group,"Open the first group with a disagreement at the new cutoff");
}
// A disagreement subset must open a differing group and keep the figure when the cutoff changes.
js("Object.assign(state,{a:'hybrid',b:db.scale.through,mode:'selected',i:8,rad:4,q:40,g:0,subset:'all',zoom:'full'});refresh()");
node("subset").value="different";node("subset").onchange();
assert.equal(state.i,8);assert.notEqual(js("groupList()[state.g][1]"),js("groupList()[state.g][2]"));
js("go('rules')");
node("groupQ").value="45";node("groupQ").onchange();
assert.equal(state.i,8);assert.equal(node("example").hidden,true);
js("Object.assign(state,{i:487,rad:8,q:40,g:0,subset:'all',zoom:'full'});refresh()");
node("overlay").checked=false;node("hidden").checked=false;
node("applyRules").onclick();
assert(node("hidden").checked&&node("overlay").checked);
assert.equal(node("svgA").style.visibility,"visible");
assert.notEqual(node("svgA").innerHTML,node("svgB").innerHTML);
assert.match(node("svgA").innerHTML,/data-event="\d+" pointer-events="visible"/);
assert.doesNotMatch(js("signed(-0.00000506,4)"),/^−0\.0+$/);
for(const e of data.scale.effects){
 for(const [a,b] of [[e.baseline,e.trial],[e.trial,e.baseline]]){
  state.a=a;state.b=b;js("stats()");
  const m=e.common,fmt=n=>n.toLocaleString("en-US");
  assert(node("context").innerHTML.includes(fmt(m.correct[a])+" → "+fmt(m.correct[b])+" of "+fmt(m.total)));
 }
}
js("go('study')");valid();
assert.equal(js("stages.length"),5);
for(let i=0;i<5;i++){
 node("studyList").onclick({target:{closest:()=>({dataset:{question:i}})}});
 assert.equal(state.section,"overview");
 assert.equal(state.a,js("stages["+i+"][2]"));
 assert.equal(state.b,js("stages["+i+"][3]"));
 valid()
}
node("sampleA").onclick();
assert.match(node("sampleText").innerHTML,/18\.94 px/);
node("sampleB").onclick();
assert.match(node("sampleText").innerHTML,/1\.99 px/);
node("inspect").onclick();valid();
assert.match(js('eventValue({ids:[0],kind:[0],score:[.6],groups:[0],points:[[[0,0,4.004,0,17]]]},0)[1]'),/&gt;4\.00 px ×/);
assert.match(js('eventValue({ids:[0],kind:[0],score:[.6],groups:[0],points:[[[0,0,4,0,16]]]},0)[1]'),/^4\.00 px ✓/);
assert.equal(state.i,312);assert.equal(state.zoom,"e2");assert.equal(state.section,"figure");
for(const k of ["study","overview","figure","rules","curves"]){
 js("go('"+k+"')");
 assert.equal(state.section,k);
 for(const l of ["study","overview","figure","rules","curves"])assert.equal(node(l).hidden,l!==k);
 const current=location.hash;listeners.hashchange();assert.equal(location.hash,current);valid()
}
node("subset").value="different";node("subset").onchange();
assert.equal(node("subsetNote").hidden,false);
assert.match(node("subsetNote").textContent,/combined detector.*px.*cutoff/i);
node("subset").value="all";node("subset").onchange();
assert.equal(node("subsetNote").hidden,true);
console.log("Verified the study guide, all figures, overlays, navigation and CSV exports");

// Run the actual offline loader, including the browser stream decompression path.
async function checkLoader(){
 const code=fs.readFileSync(path.join(base,"assets","load.js"),"utf8");
 assert.match(html,/<script defer src="data\/validation.js"><\/script>\s*<script defer src="assets\/load.js"><\/script>/);
 const status={},ready={hidden:true};
 let loaded;
 const env={atob,Blob,Response,DecompressionStream,document:{
  getElementById:k=>k==="loading"?status:ready,createElement:()=>({}),
  head:{appendChild:script=>{loaded=script.src}}
 }};
 await vm.runInNewContext(code,env);
 assert.match(status.textContent,/data is missing/);
 env.POINTNET_GZIP=snapshot[1];
 await vm.runInNewContext(code,env);
 assert.equal(loaded,"assets/app.js");
 assert.equal(env.POINTNET.validation,data.validation);
 assert.equal(env.POINTNET.truth.length,1000);
 assert.equal(env.POINTNET.scale.through,data.scale.through);
 console.log("Verified offline loader and all CSV values");
}
checkLoader().catch(err=>{console.error(err);process.exitCode=1});
