"use strict";
const $=id=>document.getElementById(id);
if(!globalThis.POINTNET){$("loading").textContent="Validation data is unavailable. Check data/validation.js.";throw Error("Missing local records")}
const db=globalThis.POINTNET,{truth,models}=db;
const labels={reference:"Original PointNet",background:"Full background penalty",slots:"Three responses per cell",shared:"One CNN, two maps",separate:"Two independent CNNs",links:"Learned curve links",combined:"Two CNNs + full background",confidence4:"Highest score · 4 px",shape4:"Peak extreme / Tg median · 4 px",confidence8:"Highest score · 8 px",shape8:"Peak extreme / Tg median · 8 px",
 grouping:"Learned links · no filter",link4:"Learned links + highest score · 4 px",link8:"Learned links + highest score · 8 px",
 rawscore:"Original scores · no filter",rescore:"Adjusted scores",raw4:"Original + highest score · 4 px",scored4:"Adjusted + highest score · 4 px",raw8:"Original + highest score · 8 px",scored8:"Adjusted + highest score · 8 px",chosen8:"Confidence · 8 px · shape on ties",
 direct_mean:"Direct + Mean",direct_max:"Direct + Max",refined_mean:"Refined + Mean",refined_max:"Refined + Max",
 before_mean:"Before refinement · Mean",before_max:"Before refinement · Max",
 repeat:"10,000 × 8 · Repeated",hybrid:"40,000 × 2 · Hybrid",fresh:"80,000 × 1 · Single pass"};
for(const r of db.scale.table.slice(1))labels[r.method]=r.unique.toLocaleString("en-US")+" × 2 · Scaling";
const ids=Object.keys(labels),methods=ids.slice(0,6),filtered=ids.slice(7,11),learned=ids.slice(11,20),adjusted=ids.slice(14,20),modes=["selected","fixed","aligned"];
const stage3=ids.slice(21,27),stage4=ids.slice(27,30),larger=ids.slice(30),displayIds=[...larger,...stage4,...stage3,"chosen8",...ids.slice(0,20)];
const reuseKey=k=>k==="refined_max"?"repeat":k;
const topReuse=db.stage4.ranking.find(k=>k!=="refined_max");
const topAlternative=db.stage3.ranking.find(k=>k!=="chosen8");
const stageKey=k=>k==="chosen8"?"direct_mean":k;
const fmt=(n,d=4)=>Number.isFinite(n)?n.toFixed(d):"—", pct=n=>Number.isFinite(n)?fmt(n*100,2)+"%":"—";
const integer=n=>n.toLocaleString("en-US"),signed=(v,d=0)=>{
 if(v===0)return "0";
 const mag=Math.abs(v),shown=d?fmt(mag,d):integer(mag);
 return (v>0?"+":"−")+(d&&Number(shown)===0?mag.toPrecision(2):shown)
};
const tr=(a,tag="")=>"<tr "+tag+">"+a.map(v=>"<td>"+v+"</td>").join("")+"</tr>";
const table=(heads,rows)=>"<table><thead><tr>"+heads.map(v=>"<th>"+v+"</th>").join("")+"</tr></thead><tbody>"+rows.join("")+"</tbody></table>";
const option=(v,label)=>'<option value="'+v+'">'+label+'</option>';
const xKey=(k,mode)=>k==="repeat"?"refined_max":k==="direct_mean"?"chosen8":k==="chosen8"?(mode==="fixed"?"chosen8_45":"chosen8"):learned.includes(k)?k+({fixed:"_45",aligned:"_40",selected:""})[mode]:k==="combined"&&mode==="aligned"?"combined40":filtered.includes(k)&&mode==="fixed"?k+"_45":k;
const get=k=>models[xKey(k,state.mode)],name=k=>labels[k]+" · "+fmt(get(k).threshold,2);
const img=i=>"figures/"+truth[i].seed+".webp";
const shapes=["Downward peak","Upward peak","Tg"],letters=["A","B"];
const state={a:"hybrid",b:db.scale.through,mode:"selected",i:8,subset:"all",zoom:"full",rad:8,q:40,g:1,section:"study"};
let subset=[];
const groupKey=()=>state.q===40?"combined40":"combined",groupList=(i=state.i)=>db.groups[groupKey()][i][state.rad];
const pick=(side,k)=>{if(!ids.includes(k))return;const other=side==="a"?"b":"a";if(state[other]===k)state[other]=state[side];state[side]=k;updateComparison()};
const winner=(key)=>{const a=get(key);return a.cutoffs.reduce((best,row)=>row.f1>best.f1?row:best).cutoff};
function verdict(k){
 if(larger.includes(k))return "Two passes";
 if(stage4.includes(k)){
 const r=db.stage4.table.find(v=>reuseKey(v.method)===k);
 return '<b class="'+(r.rank===1?"pass":"")+'">Rank '+r.rank+'</b>'
 }
 if(stage3.includes(k)){
 const r=db.stage3.table.find(v=>stageKey(v.method)===k);
 return r.rank===null?"Diagnostic":'<b class="'+(r.rank===1?"pass":"")+'">Rank '+r.rank+'</b>'
 }
 if(k==="chosen8")return state.mode==="fixed"?"Diagnostic":'<b class="pass">Selected</b>';
 if(k==="reference"||k==="rawscore")return "Control";
 if(learned.includes(k)){
 if(state.mode!=="selected")return "Diagnostic";
 const c=db.learned[k],check=k==="grouping"?c.vs_combined.higher_link_f1:k==="rescore"?c.same_weights.qualifies:k.startsWith("scored")?c.same_selection.qualifies:c.vs_parent.qualifies;
 const ref=k==="rescore"?"rawscore":k.startsWith("scored")?"raw"+k.slice(-1):c.parent==="all"?"combined":c.parent;
 return '<span class="'+(check?"pass":"fail")+'" title="Compared with '+labels[ref]+'">'+(check?"Pass":"Fail")+"</span>"
 }
 if(k==="combined"){
 if(state.mode==="aligned")return "Diagnostic";
 const d=db.combinedComparisons,ok=["background","separate"].filter(n=>d[n].qualifies).length;
 return '<span title="Compared separately with full background and independent specialists">'+ok+" / 2 parents</span>";
 }
 if(filtered.includes(k)&&state.mode==="aligned")return "Diagnostic";
 const pass=(filtered.includes(k)?db.filterComparisons[state.mode][k]:get(k).decision).qualifies;
 const qualifier=filtered.includes(k)&&state.mode==="fixed"?" at 0.45":"";
 return '<span class="'+(pass?"pass":"fail")+'">'+(pass?"Pass":"Fail")+qualifier+'</span>';
}
function gains(a,b){
 const totals={hits:[0,0],pairs:[0,0],close:[0,0]};
 function sets(v,t){
 const hits=new Set(v.ids.filter(i=>i>=0));
 const pairs=new Set(Object.entries(v.points).filter(([j,p])=>p.length===2&&p.every(q=>q[4]<=16)).map(([j])=>v.ids[j]));
 const close=new Set(t.close.flatMap(([i,j],z)=>hits.has(i)&&hits.has(j)?[z]:[]));
 return {hits,pairs,close}
 }
 truth.forEach((t,i)=>{
 const x=sets(a.frames[i],t),y=sets(b.frames[i],t);
 for(const k of Object.keys(totals)){
 for(const j of y[k])if(!x[k].has(j))totals[k][0]++;
 for(const j of x[k])if(!y[k].has(j))totals[k][1]++;
 }
 });
 return totals
}
function commonLinks(a,b){
 const tally=[{tp:0,fp:0,fn:0,split:0},{tp:0,fp:0,fn:0,split:0}];
 let shared=0,close=0;
 truth.forEach((t,i)=>{
 const frames=[a.frames[i],b.frames[i]];
 const maps=frames.map(v=>new Map(v.ids.flatMap((id,k)=>id<0?[]:[[id,k]])));
 const ids=[...maps[0].keys()].filter(id=>maps[1].has(id));
 shared+=ids.length;
 const closePairs=t.close.filter(([u,v])=>maps.every(m=>m.has(u)&&m.has(v)));
 close+=closePairs.length;
 for(let h=0;h<2;h++){
 const row=tally[h],frame=frames[h],m=maps[h];
 for(const p of closePairs)if(splitPair(frame,p))row.split++;
 for(let j=0;j<ids.length;j++){
 const u=ids[j],gu=frame.groups[m.get(u)];
 for(let k=j+1;k<ids.length;k++){
 const v=ids[k],same=t.curves[u]===t.curves[v],linked=gu===frame.groups[m.get(v)];
 if(linked)row[same?"tp":"fp"]++;else if(same)row.fn++;
 }
 }
 }
 });
 for(const x of tally){const den=2*x.tp+x.fp+x.fn;x.f1=den?2*x.tp/den:null}
 return {shared,close,tally}
}
function description(key){
 if(methods.includes(key))return get(key).note;
 if(key==="combined")return "Two independent networks detect peaks and glass transitions. Every eligible background cell receives the full penalty. All responses above the cutoff are kept.";
 if(filtered.includes(key)||key==="chosen8"){
 const rule=key.startsWith("shape")?"Keep the peak extreme or the glass transition nearest the median X.":"Keep the highest score."+(key==="chosen8"?" Shape breaks exact ties.":"");
 return "Group responses of the same predicted curve and type within "+key.slice(-1)+" px per axis. "+rule
 }
 if(learned.includes(key)){
 const links=key==="grouping"||key.startsWith("link");
 const head=links?"A learned classifier links responses by curve.":key.startsWith("raw")?
 "Use the original scores from the duplicate scoring experiment.":"Multiply each network score by a learned retention factor.";
 return head+(/[48]$/.test(key)?" Keep the highest score in each group within "+key.slice(-1)+" px per axis.":" Keep all responses that meet the cutoff.")
 }
 if(stage3.includes(key)){
 const response=key.startsWith("before")?"Read the preliminary boundaries of a refinement model.":key.startsWith("direct")?
 "Predict both boundaries directly.":"Adjust each preliminary boundary using a local feature window.";
 return response+(key.endsWith("mean")?" Training averages four scaled coordinate losses.":" Training penalizes the largest pixel error.")
 }
 const row=[...db.stage4.table,...db.scale.table].find(r=>reuseKey(r.method)===key);
 return "Refined + Max with "+integer(row.unique)+" distinct training plots and "+row.passes+(row.passes===1?" pass":" passes")+
 " per network. The confidence filter uses an 8 px group and a 0.40 cutoff."
}
function stats(){
 const a=get(state.a),b=get(state.b),x=a.scores,y=b.scores;
 const tile=(title,u,v,show,d=0,sign=1,unit="")=>{
 const delta=(v-u)*(unit?100:1);
 return '<div class="stat"><small>'+title+'</small><div><span class="before">'+show(u)+' →</span><strong>'+show(v)+'</strong></div><span class="delta '+(delta*sign>0?"good":delta*sign<0?"bad":"")+'">'+signed(delta,d)+unit+'</span></div>'
 };
 $("stats").innerHTML=tile("Center F1",x.f1,y.f1,fmt,4)+tile("Full pairs",x.boundary_pass,y.boundary_pass,pct,2,1," pp")+
 tile("Extras",a.diagnostics.extra,b.diagnostics.extra,integer,0,-1)+tile("Both peaks / 140",a.diagnostics.same_both+a.diagnostics.adjacent_both,b.diagnostics.same_both+b.diagnostics.adjacent_both,integer)+tile("Link F1",a.diagnostics.link_f1,b.diagnostics.link_f1,fmt,4);
 $("methodA").textContent=description(state.a);
 $("methodB").textContent=description(state.b);
 const joint=commonLinks(a,b);
 $("common").innerHTML=table(["Method","Centers in both","Right links","False links","Missed links","Link F1","Separated close pairs"],joint.tally.map((row,j)=>tr([letters[j]+" · "+labels[j?state.b:state.a],integer(joint.shared),integer(row.tp),integer(row.fp),integer(row.fn),fmt(row.f1),row.split+" / "+joint.close])));
 const diff=gains(a,b);
 const msg=(label,z)=>'<span>'+label+' <b>+'+integer(z[0])+' / −'+integer(z[1])+'</b></span>';
 $("context").innerHTML='<b>B vs. A · gained / lost</b>'+msg("Centers",diff.hits)+msg("Full pairs",diff.pairs)+msg("Close pairs",diff.close)+
 '<span>'+(a.threshold===b.threshold?"Same cutoff "+fmt(a.threshold,2):"Cutoff changes from "+fmt(a.threshold,2)+" to "+fmt(b.threshold,2)+".")+'</span>';
 const shared=db.scale.effects.find(e=>e.baseline===state.a&&e.trial===state.b||e.baseline===state.b&&e.trial===state.a)?.common;
 if(shared)$("context").innerHTML+='<span>Correct full pairs where both methods found the center (A → B): <b>'+
 integer(shared.correct[state.a])+' → '+integer(shared.correct[state.b])+' of '+integer(shared.total)+'</b></span>';
}
function boundaryResults(){
 const z=db.stage3,shared=z.common;
 const detail=z.ranking.map(key=>{
 const k=stageKey(key),r=z.table.find(v=>v.method===key);
 return tr([r.rank,labels[k],integer(r.full),pct(r.rate),pct(r.given_center),integer(shared.correct[key]),integer(r.peaks),integer(r.tg),r.singles,fmt(r.f1),fmt(r.pair_auc)],
 'class="'+(state.a===k?"chosenA":state.b===k?"chosenB":"")+'"')
 });
 $("boundaries").innerHTML=table(["Rank","Model","Full pairs","Rate","Given center","Shared / "+integer(shared.total),"Peaks","Tg","Singles","Center F1","Pair AUC"],detail);
 $("corrections").textContent="Same centers, before and after the local shift. "+z.effects.filter(v=>v.baseline.startsWith("before_")).map(v=>(v.trial==="refined_mean"?"Mean":"Max")+" corrected "+integer(v.pairs_gained)+" pairs and lost "+integer(v.pairs_lost)+".").join(" ");
}
function reuseResults(){
 const z=db.stage4;
 const rows=z.ranking.map(key=>{
 const k=reuseKey(key),r=z.table.find(v=>v.method===key);
 return tr([r.rank,labels[k],fmt(r.f1,5),pct(r.precision),pct(r.recall),integer(r.matched),integer(r.extra),
            integer(r.full),pct(r.rate),pct(r.given_center),r.singles,r.both,fmt(r.link_f1)],
          'class="'+(state.a===k?"chosenA":state.b===k?"chosenB":"")+'"')
 });
 $("reuse").innerHTML=table(["Rank","Training set × passes","Center F1","Precision","Recall","Found","Extras","Pairs","Pair rate","Given center","Singles","Close","Link F1"],rows);
 $("reuseDetails").innerHTML=table(["Training set × passes","Peak checkpoint","Tg checkpoint","Peak updates","Tg updates","Fit minutes","F1 AUC","Pair AUC"],
 z.table.map(r=>tr([labels[reuseKey(r.method)],integer(r.peak_selected_at),integer(r.tg_selected_at),integer(r.peak_updates),integer(r.tg_updates),fmt(r.training_seconds/60,1),fmt(r.center_auc),fmt(r.pair_auc)])));
}
function plotGrid(ticks,y,format){
 return ticks.map(v=>'<path class="gridLine" d="M50 '+y(v)+'H475"/>'+
 '<text x="40" y="'+(y(v)+5)+'" text-anchor="end">'+format(v)+'</text>').join("")
}
function sizePlot(rows,key,title,format){
 const values=rows.map(r=>r[key]);
 const low=Math.max(0,Math.floor((Math.min(...values)-.03)*10)/10);
 const high=Math.min(1,Math.ceil((Math.max(...values)+.03)*10)/10);
 const x=i=>98+332*i/Math.max(1,rows.length-1),y=v=>164-126*(v-low)/(high-low);
 const grid=plotGrid([low,(low+high)/2,high],y,v=>format(v,true));
 const path=values.map((v,i)=>(i?"L":"M")+x(i)+" "+y(v)).join(" ");
 const dots=rows.map((r,i)=>{
 const cx=x(i),cy=y(values[i]),side=r.method===state.a?"A":r.method===state.b?"B":"";
 return '<g text-anchor="middle"><text x="'+cx+'" y="190">'+integer(r.unique)+'</text>'+
 '<circle class="point" cx="'+cx+'" cy="'+cy+'" r="5"/>'+
 '<text class="value" x="'+cx+'" y="'+(cy-13)+'">'+(side?side+" · ":"")+format(values[i])+'</text></g>'
 }).join("");
 return '<div><h3>'+title+'</h3><svg viewBox="0 0 500 202" role="img" aria-label="'+title+' by number of unique training plots, doubling at each step">'+
 grid+'<path class="trend" d="'+path+'"/>'+dots+'</svg></div>'
}
function scaleResults(){
 const z=db.scale,rows=z.table,tag=k=>'class="'+(state.a===k?"chosenA":state.b===k?"chosenB":"")+'"';
 $("scaleStatus").textContent=rows.length+" of 4 sizes evaluated · One training seed · Validation only";
 $("scaling").innerHTML=table(["Images × passes","Center F1","Precision","Recall","Found","Extras","Pairs","Pair rate","Given center","Singles","Close","Link F1","Fit hours"],
 rows.map(r=>tr([r.title,fmt(r.f1,5),pct(r.precision),pct(r.recall),integer(r.matched),integer(r.extra),integer(r.full),pct(r.rate),pct(r.given_center),r.singles,r.both,fmt(r.link_f1),fmt(r.training_seconds/3600,2)],tag(r.method))));
 $("scaleGraphs").innerHTML=sizePlot(rows,"f1","Center F1",(v,tick)=>fmt(v,tick?2:4))+
 sizePlot(rows,"rate","Correct full pairs",(v,tick)=>tick?fmt(v*100,0)+"%":pct(v));
 $("scaleDetail").innerHTML=table(["Images × passes","Peak checkpoint","Tg checkpoint","Peak updates","Tg updates","Centers + / −","Pairs + / −","F1 AUC","Pair AUC"],
 rows.map((r,i)=>{
 const d=i&&z.effects.find(v=>v.baseline===rows[i-1].method&&v.trial===r.method);
 return tr([r.title,integer(r.peak_selected_at),integer(r.tg_selected_at),integer(r.peak_updates),integer(r.tg_updates),
 d?integer(d.centers_gained)+" / "+integer(d.centers_lost):"—",d?integer(d.pairs_gained)+" / "+integer(d.pairs_lost):"—",fmt(r.center_auc),fmt(r.pair_auc)],tag(r.method))
 }));
}
function matrix(){
 scaleResults();
 reuseResults();
 boundaryResults();
 const bands={n80:"Stage 4b · Scaling with Refined + Max at 0.40",repeat:"Stage 4a · Data reuse with Refined + Max at 0.40",direct_mean:"Stage 3 · Boundary methods at 0.40",before_mean:"Stage 3 · Same weights before local correction",chosen8:"Stage 2 · Selected confidence rule",reference:"Stage 1 · Original detector and individual changes",combined:"Stage 2 · Combined detector",confidence4:"Stage 2 · Filters on the combined detector",grouping:"Stage 2 · Learned curve links on two CNNs",rawscore:"Stage 2 · Learned duplicate scoring on two CNNs",raw4:"Stage 2 · Score adjustment and within-curve selection on the same weights"};
 $("matrix").innerHTML=displayIds.map(k=>{
 const m=get(k),s=m.scores,d=m.diagnostics;
 const buttons=letters.map(z=>{let side=z.toLowerCase(),on=state[side]===k;return '<button data-side="'+side+'" data-method="'+k+'" aria-label="Set '+z+' to '+labels[k]+'" aria-pressed="'+on+'" class="'+(on?side:"")+'">'+z+"</button>"}).join("");
 return (bands[k]?'<tr class="divider"><th colspan="10">'+bands[k]+"</th></tr>":"")+tr([buttons,labels[k],fmt(m.threshold,2),fmt(s.f1),pct(s.boundary_pass),integer(d.extra),d.same_both+d.adjacent_both,m.group_check.distinct_peak_groups,fmt(d.link_f1),verdict(k)],'class="'+(state.a===k?"chosenA":state.b===k?"chosenB":"")+'"')
 }).join("");
 $("technical").innerHTML=table(["Method","Found","Peaks","Tg","Precision","Recall","Pairs","Given center","Singles","Near extras","Link TP / FP / FN","Parameters","Fit min"],ids.map(k=>{
 const m=get(k),s=m.scores,d=m.diagnostics;
 return tr([labels[k],s.matched,s.peak_C_measured,s.tg_measured,pct(s.precision),pct(s.recall),s.boundary_correct,pct(d.full_given_center),s.single_boundary_correct,d.extra_near_match,[d.link_tp,d.link_fp,d.link_fn].join(" / "),integer(m.models.reduce((a,x)=>a+x.parameters,0)),(k==="chosen8"||k==="direct_mean"||k.startsWith("before_")||filtered.includes(k)||learned.includes(k)&&!["grouping","rawscore"].includes(k))?"Reused":fmt(m.models.reduce((a,x)=>a+x.seconds,0)/60,1)])
 }));
 $("tieTable").innerHTML=table(["Method","Cutoff","Groups","Exact ties","Still tied","Changed choices","Δ centers","Δ extras","Δ pairs","Best cutoff with ties"],Object.entries(db.ties).map(([k,t])=>{
 const m=get(k),row=t.rows.find(r=>r.cutoff===m.threshold);
 return tr([labels[k],fmt(m.threshold,2),integer(row.groups),row.tied,row.ambiguous,row.changed,signed(row.matched-m.scores.matched),signed(row.extra-m.diagnostics.extra),signed(row.delta_full),fmt(t.selected,2)])
 }));
 $("notes").innerHTML='<div>'+methods.map(k=>'<strong>'+labels[k]+'</strong><p>'+get(k).note+'</p>').join("")+'</div><div><strong>Combination and controls</strong><p>Each specialist was trained with full weight for eligible background cells. One common cutoff is applied to both maps. The independent specialists cannot infer links between peaks and Tg. Their fit time is summed.</p><strong>Learned curve links</strong><p>A symmetric classifier compares the features and coordinates of response pairs. Confidence selection operates only on the same predicted curve, event shape and spatial group. The raw and filtered outputs share weights.</p><strong>Learned duplicate scoring</strong><p>Each original score is multiplied by a learned retention factor. The model uses image features, center positions, scores, nearby counts, rank and the strongest neighbor within 8 px per axis. The adjusted score can keep multiple nearby responses. All score adjustment comparisons use the same two networks. No filter uses boundaries.</p><p>Pooled F1 must increase without losing full pairs. Compared with full background alone, the combination '+(db.combinedComparisons.background.qualifies?"passes":"fails")+'. Compared with independent CNNs alone, it '+(db.combinedComparisons.separate.qualifies?"passes":"fails")+'. The boundary experiments use the 8 px confidence rule with shape as the exact tie breaker. The data reuse and scaling experiments use Refined + Max.</p><p>Each eligible full pair requires a detected center and two endpoints within tolerance under the same assignment. The denominator includes missed centers. A near extra is an unmatched response within ±4 px of a matched reference. Hidden regions and visible single endpoints follow the stored evaluation masks.</p></div>';
}
const asBoth=(v,p)=>v.ids.includes(p[0])&&v.ids.includes(p[1]);
function splitPair(v,p){
 const i=v.ids.indexOf(p[0]),j=v.ids.indexOf(p[1]);
 return i>=0&&j>=0&&!v.kind[i]&&!v.kind[j]&&v.groups[i]!==v.groups[j]
}
function firstGroup(){
 return state.subset==="different"?Math.max(0,groupList().findIndex(([,c,h])=>c!==h)):0
}
function allowed(i){
 const t=truth[i],a=get(state.a).frames[i],b=get(state.b).frames[i];
 switch(state.subset){
 case "close":return t.close.length>0;
 case "newSplit":return t.close.some(p=>asBoth(a,p)&&!splitPair(a,p)&&splitPair(b,p));
 case "split":return t.close.some(p=>splitPair(b,p));
 case "same":return t.close.some(p=>p[2]===0);
 case "branches":return t.branches.length>0;
 case "closePlus":return t.close.some(p=>asBoth(b,p)&&!asBoth(a,p));
 case "closeMinus":return t.close.some(p=>asBoth(a,p)&&!asBoth(b,p));
 case "fewer":return a.extra>b.extra&&a.ids.every(j=>j<0||b.ids.includes(j));
 case "gain":return b.matched>a.matched;
 case "loss":return b.matched<a.matched;
 case "pairPlus":return b.pairs>a.pairs;
 case "pairMinus":return b.pairs<a.pairs;
 case "different":return groupList(i).some(([ids,c,h])=>c!==h);
 case "empty":return !t.xy.length;
 default:return true
 }
}
function box(points,scale){
 const x=points.reduce((s,p)=>s+p[0],0)/points.length,y=points.reduce((s,p)=>s+p[1],0)/points.length;
 return {x:Math.min(640-640/scale,Math.max(0,x-320/scale)),y:Math.min(384-384/scale,Math.max(0,y-192/scale)),scale}
}
function moveImage(node,z){
 node.src=img(state.i);node.style.transform="translate("+(-z.x*z.scale/6.4)+"%,"+(-z.y*z.scale/3.84)+"%) scale("+z.scale+")";
}
function eventBox(t,i){
 const points=[t.xy[i],...t.ends[i]];
 for(const k of [state.a,state.b]){
 const v=get(k).frames[state.i],j=v.ids.indexOf(i);
 if(j>=0)points.push(v.xy[j],...(v.points[j]||[]))
 }
 const xs=points.map(p=>p[0]),ys=points.map(p=>p[1]);
 const lo=[Math.min(...xs),Math.min(...ys)],hi=[Math.max(...xs),Math.max(...ys)];
 const scale=Math.max(1,Math.min(6,640/(hi[0]-lo[0]+24),384/(hi[1]-lo[1]+24)));
 return box([lo,hi],scale)
}
function zoomOptions(t){
 const list={full:{x:0,y:0,scale:1,events:[]}};let html=option("full","Whole image");
 for(const [which,arr] of [["p",t.close],["t",t.branches]]){
 arr.forEach(([a,b],i)=>{
 const k=which+i;list[k]={...box([t.xy[a],t.xy[b]],8),events:[a,b]};
 html+=option(k,(which==="p"?"Close peaks ":"Nearby Tg ")+(a+1)+" & "+(b+1))
 })
 }
 t.xy.forEach((p,i)=>{
 const k="e"+i,fit=state.zoom===k&&$("ends").checked;
 list[k]={...(fit?eventBox(t,i):box([p],6)),events:[i]};
 html+=option(k,"Event "+(i+1)+" · "+(t.kind[i]?"Tg":"Peak"))
 });
 if(!Object.hasOwn(list,state.zoom))state.zoom="full";
 $("zoom").innerHTML=html;$("zoom").value=state.zoom;
 return list[state.zoom]
}
function picture(side,k,z){
 const t=truth[state.i],v=get(k).frames[state.i],project=p=>[(p[0]-z.x)*z.scale,(p[1]-z.y)*z.scale];
 let shapes="",leader="",labels="";
 const labelBoxes=[],centers=v.xy.map(project);
 function curveLabel(p,id){
 const [x,y]=project(p);
 if(x<0||x>640||y<0||y>384)return;
 const candidates=[[8,-10],[-34,-10],[8,11],[-34,11],[8,-28],[-34,-28],[8,29],[-34,29]];
 const boxes=candidates.map(([dx,dy])=>[Math.max(3,Math.min(609,x+dx)),Math.max(14,Math.min(380,y+dy))]);
 const clear=([a,b])=>!labelBoxes.some(([c,d])=>Math.abs(a-c)<30&&Math.abs(b-d)<15);
 const free=([a,b])=>!centers.some(([u,v])=>u>=a-6&&u<=a+30&&v>=b-16&&v<=b+6);
 const [a,b]=boxes.find(pt=>clear(pt)&&free(pt))||boxes.find(clear)||boxes[0];
 labelBoxes.push([a,b]);
 const endX=a>x?a-2:a+22;
 leader+='<path d="M'+x+' '+y+' L'+endX+' '+(b-4)+'" stroke="var(--muted)" stroke-width="0.9" pointer-events="none"/>';
 labels+='<text x="'+a+'" y="'+b+'" font-size="12" font-weight="600" stroke="white" fill="var(--ink)" stroke-width="3" paint-order="stroke" pointer-events="none">G'+(id+1)+'</text>';
 }
 function mark(p,type,color,r,id=-1){
 const [x,y]=project(p);
 if(x< -10||x>650||y< -10||y>394)return;
 const path=type==="circle"?'<circle r="'+r+'"/>':type==="rect"?'<rect x="'+(-r)+'" y="'+(-r)+'" width="'+(r*2)+'" height="'+(r*2)+'"/>':type==="miss"?'<path d="M0 -'+r+'L'+r+' 0 0 '+r+' -'+r+' 0Z"/>':'<path d="M-'+r+' 0H'+r+' M0 -'+r+'V'+r+'" transform="rotate('+(type==="extra"?45:0)+')"/>';
 shapes+='<g transform="translate('+x+' '+y+')" '+(id>=0?'data-event="'+id+'" pointer-events="visible"':'pointer-events="none"')+' fill="none" stroke-linecap="round"><g stroke="white" stroke-width="3.1">'+path+'</g><g stroke="'+color+'" stroke-width="1.7">'+path+'</g></g>'
 }
 const line=(p,q,color)=>{const [a,b]=project(p),[x,y]=project(q);shapes+='<path pointer-events="none" d="M'+a+" "+b+'L'+x+' '+y+'" stroke="'+color+'" opacity=".65" stroke-dasharray="3 2"/>'};
 const only=state.zoom.startsWith("e")?z.events[0]:-1;
 if($("hidden").checked)t.hidden.forEach(p=>mark(p,"plus","var(--muted)",5));
 t.xy.forEach((p,i)=>{
 if(only>=0&&i!==only)return;
 if($("ends").checked)for(const e of t.ends[i])mark(e,"rect","var(--a)",2.5,i);
 mark(p,v.ids.includes(i)?"rect":"miss",v.ids.includes(i)?"var(--a)":"var(--rose)",5,i)
 });
 v.xy.forEach((p,j)=>{
 const i=v.ids[j],color=i===-2?"var(--muted)":i<0?"var(--rose)":"#007354";
 if((only>=0&&only!==i)||(i===-2&&!$("hidden").checked))return;
 if($("ends").checked)for(const e of v.points[j]||[]){line(p,e,color);mark(e,e[4]<=16?"circle":"miss",e[4]<=16?color:"var(--rose)",2.2,i)}
 mark(p,i===-2?"plus":i<0?"extra":"circle",color,i<0?4.7:3.3,i);
 if($("groups").checked&&v.groups[j]>=0)curveLabel(p,v.groups[j]);
 });
 moveImage($("image"+side),z);$("svg"+side).innerHTML=leader+shapes+labels;$("svg"+side).style.visibility=$("overlay").checked?"visible":"hidden";
 $("title"+side).textContent=name(k);
 const distinguish=z.events.length===2&&asBoth(v,z.events)?(v.groups[v.ids.indexOf(z.events[0])]===v.groups[v.ids.indexOf(z.events[1])]?"same group · ":"different groups · "):"";
 const counts=[t.xy.length?v.matched+" / "+t.xy.length+" centers":"No visible centers",
 v.extra+(v.extra===1?" extra":" extras")];
 if(v.full)counts.push(v.pairs+" / "+v.full+" full pairs");
 if(v.single_total)counts.push(v.singles+" / "+v.single_total+" single boundaries");
 const detail=z.events.length===2?z.events.filter(i=>v.ids.includes(i)).length+" of 2 close centers · "+distinguish:"";
 $("caption"+side).textContent=detail+"Whole figure · "+counts.join(" · ")
}
function eventValue(v,i){
 const j=v.ids.indexOf(i);if(j<0)return ['<span class="fail">Miss</span>',"—"];
 const points=v.points[j]||[],err=points.map(p=>Math.max(p[2],p[3]));
 const kind=v.shape?["Peak ↓","Peak ↑","Tg"][v.shape[j]]:(v.kind[j]?"Tg":"Peak");
 const pass=points.every(p=>p[4]<=16);
 const shown=fmt(Math.max(...err),2);
 // A saved failure can round down to the inclusive four-pixel limit.
 const value=!pass&&shown==="4.00"?"&gt;4.00":shown;
 return [kind+" · "+fmt(v.score[j],3)+" · G"+(v.groups[j]+1),points.length?value+" px "+(pass?"✓":"×"):"—"]
}
function scoreChanges(){
 const choices=[state.a,state.b].filter(k=>adjusted.includes(k));
 $("scoreChanges").hidden=!choices.length;
 if(!choices.length)return;
 const items=choices.map(k=>get(k).frames[state.i]);
 const rows=new Map();
 items.forEach((v,i)=>v.rows.forEach((row,j)=>{
 const val=rows.get(row)||{p:v.xy[j],a:v.unadjusted[j],b:v.adjusted[j],kind:shapes[v.shape[j]],keep:choices.map(()=>"—")};
 val.keep[i]=v.ids[j]>=0?"Hit · "+(1+v.ids[j]):v.ids[j]===-1?"Extra":"Ignored";rows.set(row,val)
 }));
 $("scoreHint").textContent="Responses kept by at least one of the selected scoring variants. A dash means that the response did not survive that method’s cutoff or within-curve selection. Coordinates are in image pixels.";
 $("adjustTable").innerHTML=table(["Type","X","Y","Before","Multiplier","After",...choices.map(k=>labels[k])],[...rows.values()].map(v=>tr([v.kind,...v.p.map(z=>fmt(z,2)),fmt(v.a,5),fmt(v.b/v.a,5),fmt(v.b,5),...v.keep])))
}
function draw(){
 const t=truth[state.i],a=get(state.a).frames[state.i],b=get(state.b).frames[state.i];
 $("number").value=state.i+1;$("subset").value=state.subset;
 $("count").textContent=subset.length?(subset.indexOf(state.i)+1)+" of "+subset.length+" in selection":"0 of 1,000";
 $("subsetNote").hidden=state.subset!=="different";
 $("subsetNote").textContent="This subset uses the combined detector at "+state.rad+" px and cutoff "+fmt(state.q/100,2)+". Open Filters to see why score and shape choose different responses. A and B below still show the selected models.";
 $("seed").textContent="Seed "+t.seed;$("empty").hidden=!!subset.length;$("figurebody").hidden=!subset.length;
 for(const k of ["prev","next","zoom","reset"])$(k).disabled=!subset.length;
 if(subset.length){
 if(state.zoom==="full"&&["newSplit","split"].includes(state.subset)&&!$("reset").dataset.cleared){const n=t.close.findIndex(p=>splitPair(b,p)&&(state.subset==="split"||asBoth(a,p)&&!splitPair(a,p)));if(n>=0)state.zoom="p"+n}
 scoreChanges();
 const z=zoomOptions(t);picture("A",state.a,z);picture("B",state.b,z);
 $("figChange").textContent="B minus A on the whole figure · Centers "+signed(b.matched-a.matched)+" · Extras "+signed(b.extra-a.extra)+" · Full pairs "+signed(b.pairs-a.pairs)+". Curve IDs are local to each method.";
 $("events").innerHTML=t.xy.map((p,i)=>tr([(i+1)+" · "+(t.kind[i]?"Tg":"Peak"),t.curves[i]+1,p.map(n=>fmt(n,2)).join(", "),t.ends[i].length,...eventValue(a,i),...eventValue(b,i)],'data-event="'+i+'"'+(z.events.includes(i)?' class="focus"':""))).join("");
 }
 drawGroups();saveLink()
}

function drawGroups(){
 const gs=groupList(),v=models[groupKey()].frames[state.i],list=$("group");
 $("radius").value=state.rad;$("groupQ").value=state.q;
 list.disabled=!gs.length;$("example").hidden=!gs.length;
 $("groupNote").textContent="Figure "+(state.i+1)+" · "+(gs.length
 ?gs.length+(gs.length===1?" group":" groups")+" of two or more responses from the combined detector."
 :"No responses compete at this distance and cutoff. Select an example above or use Next disagreement to see a choice.");
 if(!gs.length){list.innerHTML=option(0,"No groups in this figure");return}
 if(!gs[state.g])state.g=0;
 list.innerHTML=gs.map((entry,j)=>option(j,"Group "+(j+1)+" · "+shapes[v.shape[entry[1]]]+(entry[1]===entry[2]?" · same":" · different"))).join("");list.value=state.g;
 const [idx,c,h,tie]=gs[state.g],kind=v.shape[c],z=box(idx.map(j=>v.xy[j]),18);
 moveImage($("crop"),z);
 const label=j=>"#"+(idx.indexOf(j)+1);
 let marks="";
 const proj=p=>[(p[0]-z.x)*z.scale,(p[1]-z.y)*z.scale];
 truth[state.i].xy.forEach(p=>{const [x,y]=proj(p);marks+='<rect x="'+(x-8)+'" y="'+(y-8)+'" width="16" height="16" fill="none" stroke="var(--rose)" stroke-width="2.5" stroke-dasharray="4 2"/>'});
 idx.forEach((j,n)=>{
 const [x,y]=proj(v.xy[j]),tx=n%2?507:132,ty=44+(n+.5)*(296/idx.length);
 const tone=j===c?"var(--a)":j===h?"var(--b)":"var(--muted)";
 marks+='<path d="M'+x+" "+y+"L"+(tx+(n%2?-60:60))+" "+ty+'" stroke="'+tone+'" stroke-width="1.5"/>'+
 '<circle cx="'+x+'" cy="'+y+'" r="5" stroke="white" stroke-width="2" fill="'+tone+'"/>'+
 '<text class="callout" x="'+tx+'" y="'+(ty+6)+'" text-anchor="middle" fill="'+tone+'">'+label(j)+" · "+fmt(v.score[j],3)+'</text>';
 });
 $("marks").innerHTML=marks;
 $("reason").textContent=shapes[kind]+" · "+(c===h?"Both rules keep "+label(c):"The rules keep different points");
 $("origin").textContent="Image pixels from the top left. Larger Y means lower on the screen. Dashed squares show references for inspection only.";
 $("options").innerHTML=idx.map(j=>tr([label(j),fmt(v.score[j],7),...v.xy[j].map(k=>fmt(k,2)),j===c?'<b style="color:var(--a)">Keep</b>':"—",j===h?'<b style="color:var(--b)">Keep</b>':"—",j===tie?"Keep":"—"])).join("");
 const xs=idx.map(j=>v.xy[j][0]).sort((a,b)=>a-b),mid=(xs[Math.floor(xs.length/2)]+xs[Math.floor((xs.length-1)/2)])/2;
 const reason=kind===2?"the response closest to median X = "+fmt(mid,2):kind===0?"the lowest response":"the highest response";
 const top=idx.filter(j=>v.score[j]===v.score[c]);
 $("explain").textContent=top.length>1?"Exactly equal top scores ("+fmt(v.score[c],9)+") for "+top.map(label).join(" and ")+". Reading order keeps "+label(c)+". Using shape only to break ties keeps "+label(tie)+".":"The highest score belongs to "+label(c)+" ("+fmt(v.score[c],7)+"). The shape rule picks "+label(h)+", "+reason+". The tie rule keeps "+label(c)+".";
 if(kind===2&&idx.length===2)$("explain").textContent+=" With two Tg candidates both are equally far from the median."
}
function example(i,g){
 Object.assign(state,{a:"confidence4",b:"shape4",mode:"aligned",i,g,rad:4,q:40,subset:"all",zoom:"full"});
 refresh();go("rules")
}
function nextDifferent(){
 for(let n=0;n<truth.length+1;n++){
 const i=(state.i+n)%truth.length;
 const g=groupList(i).findIndex(([rows,c,h],j)=>c!==h&&(n!==0||j>state.g));
 if(g!==-1){state.i=i;state.g=g;state.subset="all";state.zoom="full";refresh();return}
 }
}
function graph(target,values,xs,pos,title){
 const x=j=>50+425*j/(xs.length-1),y=v=>192-148*v;
 const ticks=xs.map((v,j)=>j%(xs.length===19?3:4)===0?
 '<text x="'+x(j)+'" y="218" text-anchor="middle">'+v+'</text>':"").join("");
 const [a,b]=values.map(series=>series[pos]);
 const cursor=x(pos);
 const line=(series,side)=>'<polyline class="trend '+side+'" points="'+
 series.map((v,j)=>x(j)+","+y(v)).join(" ")+'"/>';
 // Keep both traces and both markers visible when the scores coincide.
 $(target).innerHTML='<text x="0" y="18">Center F1</text>'+
 '<text class="value seriesA" x="350" y="18" text-anchor="end">A '+fmt(a)+'</text>'+
 '<text class="value seriesB" x="475" y="18" text-anchor="end">B '+fmt(b)+'</text>'+
 plotGrid([0,.25,.5,.75,1],y,v=>fmt(v,2))+ticks+
 '<path class="cursor" d="M'+cursor+' 38V192"/>'+
 line(values[1],"seriesB")+line(values[0],"seriesA")+
 '<rect class="markerA" x="'+(cursor-7)+'" y="'+(y(a)-7)+'" width="14" height="14"/>'+
 '<circle class="point" cx="'+cursor+'" cy="'+y(b)+'" r="4.5"/>';
 $(target).setAttribute("aria-label","Center F1 at "+title+". A "+fmt(a)+", B "+fmt(b))
}
function charts(){
 const keys=[state.a,state.b],m=keys.map(get),q=+$("q").value,p=+$("tol").value;
 const cutoff=fmt(m[0].cutoffs[q].cutoff,2),tolerance="±"+fmt(m[0].curve.rows[p].px,2)+" px";
 $("qVal").textContent=cutoff;$("tVal").textContent=tolerance;
 $("q").setAttribute("aria-valuetext",cutoff);$("tol").setAttribute("aria-valuetext",tolerance);
 graph("qGraph",m.map(z=>z.cutoffs.map(row=>row.f1)),m[0].cutoffs.map(row=>fmt(row.cutoff,2)),q,"cutoff "+cutoff);
 graph("tGraph",m.map(z=>z.curve.rows.map(row=>row.f1)),m[0].curve.rows.map(row=>row.px),p,"tolerance "+tolerance);
 $("cutTable").innerHTML=table(["Method","Best cutoff","F1 here","Precision","Recall","Found","Missed","Extras","Near extras","Both peaks"],m.map((v,i)=>{
 const r=v.cutoffs[q];return tr([letters[i]+" · "+labels[keys[i]],fmt(winner(keys[i]),2),fmt(r.f1),pct(r.precision),pct(r.recall),r.matched,r.missed,r.extra,r.near,r.both+" / "+r.close_total])
 }));
 $("tolTable").innerHTML=table(["Method","F1","Full pairs","Single ends","F1 AUC","Pair AUC","Single AUC"],m.map((v,i)=>{
 const r=v.curve.rows[p];return tr([letters[i]+" · "+name(keys[i]),fmt(r.f1),pct(r.pair_pass),pct(r.single_pass),fmt(v.curve.auc),fmt(v.curve.pair_auc),fmt(v.curve.single_auc)])
 }))
}
const flags=["overlay","ends","groups","hidden"];
// A worked example using saved positions from two boundary experiments.
const sampleIndex=truth.findIndex(t=>t.seed===510000404),sampleEvent=2;
function workedExample(key){
 const t=truth[sampleIndex],v=models[xKey(key,"selected")].frames[sampleIndex];
 const j=v.ids.indexOf(sampleEvent),p=v.points[j];
 const center=t.xy[sampleEvent],actual=v.xy[j],ends=t.ends[sampleEvent];
 const refs=[...ends,center],answers=[...p,actual];
 const worst=Math.max(...p.map(v=>Math.max(v[2],v[3])));
 const within=p.every(e=>e[4]<=16);
 const callout=(x,y,tx,ty,text)=>{
 const direction=tx<x?1:-1;
 return '<path d="M'+x+" "+y+" L"+(tx+direction*9)+" "+(ty-4)+'" stroke="var(--muted)" stroke-width="1"/>'+
 '<text x="'+tx+'" y="'+ty+'" text-anchor="'+(direction===1?"end":"start")+'" class="callout">'+text+'</text>'
 };
 const offset=([x,y])=>[x-165,y-29];
 const sorted=[0,1].sort((a,b)=>refs[a][0]-refs[b][0]);
 const lines=callout(...offset(refs[sorted[0]]),146,84,"Boundary")+
 callout(...offset(refs[sorted[1]]),352,84,"Boundary")+
 callout(...offset(center),165,196,"Peak center");
 const marks=refs.map((r,i)=>{
 const [x,y]=offset(r),[u,w]=offset(answers[i]),pass=i===2||answers[i][4]<=16;
 const answer=pass?'<circle cx="'+u+'" cy="'+w+'" r="3.5" fill="var(--b)" stroke="#fff" stroke-width="1.2"/>':
 '<path transform="translate('+u+' '+w+')" d="M0 -5L5 0 0 5 -5 0Z" fill="var(--rose)" stroke="white" stroke-width="1.2"/>';
 return '<rect x="'+(x-5)+'" y="'+(y-5)+'" width="10" height="10" fill="white" stroke="var(--a)" stroke-width="2"/>'+
 answer
 }).join("");
 $("samplePoints").innerHTML=lines+marks;
 $("sampleText").innerHTML='<span><b>Center found</b> · <b class="'+(within?"pass":"fail")+'">Pair '+(within?"correct":"missed")+'</b></span><span>Largest boundary error <b>'+fmt(worst,2)+' px</b></span>';
 $("sampleMethod").textContent=key==="direct_mean"
 ? "Direct predicts both boundaries in one step. Mean averages the loss over the four coordinates."
 : "Refined adjusts each boundary using nearby image features. Max penalizes the largest coordinate error.";
 $("sampleA").setAttribute("aria-pressed",String(key==="direct_mean"));
 $("sampleB").setAttribute("aria-pressed",String(key==="refined_max"));
}
const stages=[
 ["How well do separate networks detect centers?","Original PointNet vs. separate networks for peaks and glass transitions (Tg).","reference","separate","selected","Center F1"],
 ["Which nearby responses should stay?","Two networks with a full background penalty. Compare all responses with the highest score per group at 8 px.","combined","chosen8","aligned","Center F1"],
 ["Can we locate both boundaries more accurately?","Direct prediction with mean loss vs. local refinement with maximum error loss.","direct_mean","refined_max","selected","Full pairs"],
 ["How often should training plots repeat?","10,000 plots × 8 passes vs. 40,000 × 2. Each network processes 80,000 images including repeats.","repeat","hybrid","selected","Center F1"],
 ["Does a larger training set help?","40,000 vs. "+integer(db.scale.table.at(-1).unique)+" plots. Two passes in each run, with more training steps on the larger set.","hybrid",db.scale.through,"selected","Center F1"]
];
function showStudy(){
 $("studyList").innerHTML=stages.map(([q,description,a,b,mode,metric],i)=>{
 const score=k=>{const s=models[xKey(k,mode)].scores;return metric==="Full pairs"?pct(s.boundary_pass):fmt(s.f1)};
 return '<button class="studyRow" data-question="'+i+'"><span class="stepIndex">0'+(i+1)+'</span><span class="question"><strong>'+q+'</strong><span>'+description+'</span></span><span class="outcome"><small>'+metric+'</small>'+score(a)+' → <b>'+score(b)+'</b></span><span class="openRow" aria-hidden="true">→</span></button>'
 }).join("");
 workedExample("direct_mean")
}
$("studyList").onclick=e=>{
 const b=e.target.closest("[data-question]");if(!b)return;
 const [,,a,k,mode]=stages[+b.dataset.question];
 Object.assign(state,{a,b:k,mode,subset:"all",zoom:"full"});
 updateComparison();go("overview")
};
$("sampleA").onclick=()=>workedExample("direct_mean");
$("sampleB").onclick=()=>workedExample("refined_max");
$("explore").onclick=()=>go("overview");
$("viewBoth").onclick=()=>go("figure");
$("inspect").onclick=()=>{
 Object.assign(state,{a:"direct_mean",b:"refined_max",i:sampleIndex,mode:"selected",subset:"all",zoom:"e"+sampleEvent});
 $("overlay").checked=true;$("ends").checked=true;$("groups").checked=false;$("hidden").checked=false;
 refresh();go("figure")
};

function saveLink(){
 const hash="#"+[state.a,state.b,truth[state.i].seed,state.mode,state.zoom,state.q,state.rad,state.g,state.section,state.subset,flags.map(k=>+$(k).checked).join("")].join("/");
 if(location.hash!==hash)history.replaceState(null,"",hash)
}
function go(section,scroll=true){
 const screens=["study","overview","figure","rules","curves"];
 if(!screens.includes(section))section="study";
 for(const k of screens)$(k).hidden=k!==section;
 state.section=section;
 for(const button of document.querySelectorAll("button[data-nav]")){
 const active=button.dataset.nav===section;
 button.classList.toggle("active",active);
 button.setAttribute("aria-current",active?"page":"false")
 }
 if(scroll)window.scrollTo(0,0);
 saveLink()
}
function restore(){
 const [a,b,seed,mode,zoom,q,rad,g,section,subset0,bits]=location.hash.slice(1).split("/");
 if(ids.includes(a)&&ids.includes(b)&&a!==b){state.a=a;state.b=b}
 const idx=truth.findIndex(t=>t.seed===+seed);if(idx>=0)state.i=idx;
 state.subset=subset0&&/^[a-zA-Z]+$/.test(subset0)?subset0:"all";state.mode=modes.includes(mode)?mode:"selected";state.zoom=zoom||"full";
 if(zoom==="full")$("reset").dataset.cleared="1";else delete $("reset").dataset.cleared;
 if(bits&&/^[01]{4}$/.test(bits))flags.forEach((k,i)=>$(k).checked=bits[i]==="1");
 state.rad=+rad===4?4:8;state.q=+q===45?45:40;state.g=Number.isInteger(+g)&&+g>=0?+g:1;
 refresh();go(section||"study",!!section);
}
function refresh(){
 $("sideA").value=state.a;$("sideB").value=state.b;$("mode").value=state.mode;
 const pair="A · "+name(state.a)+"     /     B · "+name(state.b);
 $("pairNames").textContent=pair;
 $("curveNames").innerHTML=[state.a,state.b].map((k,i)=>'<span class="series'+letters[i]+'"><b>'+letters[i]+'</b> '+labels[k]+' · saved cutoff '+fmt(get(k).threshold,2)+'</span>').join("");
 stats();matrix();charts();refilter()
}
function refilter(){
 subset=truth.map((t,i)=>i).filter(allowed);
 if(subset.length&&!subset.includes(state.i)){state.i=subset[0];state.zoom="full";state.g=firstGroup()}
 draw()
}
function setGroupSettings(rad,q){
 if(state.rad===rad&&state.q===q)return;
 state.rad=rad;state.q=q;
 // Keep the inspected figure even if the new settings remove its last disagreement.
 if(state.subset==="different"&&!allowed(state.i))state.subset="all";
 state.g=firstGroup()
}
function updateComparison(){
 const k=[state.b,state.a].find(k=>filtered.includes(k)||k==="chosen8");
 if(k)setGroupSettings(+k.slice(-1),state.mode==="fixed"?45:40);
 refresh()
}
function step(n){
 if(!subset.length)return;
 delete $("reset").dataset.cleared;
 state.i=subset[(subset.indexOf(state.i)+n+subset.length)%subset.length];
 state.zoom="full";state.g=firstGroup();draw()
}
$("groupingExample").onclick=()=>{
 Object.assign(state,{a:"reference",b:"links",i:83,zoom:"p0",subset:"newSplit",mode:"selected",g:0});
 $("groups").checked=true;$("overlay").checked=true;refresh();go("figure")
};
$("tieExample").onclick=()=>{Object.assign(state,{a:"confidence4",b:"shape4",mode:"aligned",i:973,zoom:"e7",subset:"all",rad:4,q:40,g:4});refresh();go("rules")};
const scaleChoices=db.scale.table.slice(1).map((r,i)=>[db.scale.table[i].method,r.method,db.scale.table[i].title+" vs. "+r.title]);
if(larger.length>1)scaleChoices.push(["hybrid",db.scale.through,"40k × 2 vs. "+db.scale.table.at(-1).title]);
scaleChoices.push(["fresh","n80","80k · One vs. two passes"]);
$("scalePresets").innerHTML=scaleChoices.map((v,i)=>'<button data-compare="'+i+'">'+v[2]+'</button>').join("");
$("scalePresets").onclick=e=>{
 const b=e.target.closest("[data-compare]");if(!b)return;
 [state.a,state.b]=scaleChoices[+b.dataset.compare];state.mode="selected";updateComparison()
};
const presets={topReuse:["repeat",topReuse,"selected"],hybrid:["repeat","hybrid","selected"],fresh:["repeat","fresh","selected"],hybridFresh:["hybrid","fresh","selected"],baseline:["direct_mean",topAlternative,"selected"],directLoss:["direct_mean","direct_max","selected"],meanRefine:["direct_mean","refined_mean","selected"],maxRefine:["direct_max","refined_max","selected"],refinedLoss:["refined_mean","refined_max","selected"],sameMean:["before_mean","refined_mean","selected"],sameMax:["before_max","refined_max","selected"],selection:["combined","chosen8","aligned"],links4:["confidence4","link4","selected"],links8:["confidence8","link8","selected"],rescore:["rawscore","rescore","selected"],stack:["raw8","scored8","selected"],combinedLearned:["link8","rescore","selected"],parents:["separate","combined","selected"],failed:["reference","slots","selected"],effect:["combined","shape4","aligned"],choice:["confidence4","shape4","aligned"],width:["shape4","shape8","aligned"]};
const methodGroups=[
 ["1 · Detector design",methods],
 ["2 · Combined detector and filters",["combined",...filtered,"chosen8"]],
 ["2 · Learned filters",learned],
 ["3 · Boundary localization",stage3],
 ["4a · Training image reuse",stage4],
 ["4b · Scaling",larger]
];
for(const side of letters){
 $("side"+side).innerHTML=methodGroups.map(([title,keys])=>
 '<optgroup label="'+title+'">'+keys.map(k=>option(k,labels[k])).join("")+'</optgroup>').join("");
 $("side"+side).onchange=e=>pick(side.toLowerCase(),e.target.value);
 $("svg"+side).onclick=focusEvent
}
function focusEvent(e){
 const row=e.target.closest("[data-event]");if(!row)return;
 const key="e"+row.dataset.event;state.zoom=state.zoom===key?"full":key;draw()
}
$("events").onclick=focusEvent;
$("matrix").onclick=e=>{const b=e.target.closest("button");if(b)pick(b.dataset.side,b.dataset.method)};
$("swap").onclick=()=>{[state.a,state.b]=[state.b,state.a];updateComparison()};
$("mode").onchange=()=>{state.mode=$("mode").value;updateComparison()};
for(const b of document.querySelectorAll("[data-preset]"))b.onclick=()=>{
 [state.a,state.b,state.mode]=presets[b.dataset.preset];updateComparison()
};
for(const b of document.querySelectorAll("[data-nav]"))b.onclick=()=>{
 if(b.dataset.nav==="rules"&&state.section==="study"&&!groupList().length)nextDifferent();
 go(b.dataset.nav)
};
$("prev").onclick=()=>step(-1);$("next").onclick=()=>step(1);
$("subset").onchange=()=>{delete $("reset").dataset.cleared;state.subset=$("subset").value;state.zoom="full";state.g=firstGroup();refilter()};
$("number").onchange=()=>{state.i=Math.max(0,Math.min(truth.length-1,Math.floor(+$("number").value||1)-1));state.subset="all";state.zoom="full";state.g=0;refilter()};
$("zoom").onchange=()=>{$("reset").dataset.cleared="1";state.zoom=$("zoom").value;draw()};
$("reset").onclick=()=>{$("reset").dataset.cleared="1";state.zoom="full";$("overlay").checked=true;draw()};
for(const k of ["overlay","ends","groups","hidden"])$(k).onchange=draw;
$("findA").onclick=()=>go("overview");
$("copy").onclick=async()=>{
 state.section="figure";saveLink();
 try{await navigator.clipboard.writeText(location.hash);$("copy").textContent="ID copied · append to index.html";setTimeout(()=>$("copy").textContent="Copy view ID",2600)}
 catch{window.prompt("Copy this view ID and append it to index.html",location.hash)}
};
$("examples").innerHTML=["Peak ↓","Peak ↑","Tg"].map((kind,i)=>'<button data-example="'+i+'">'+kind+' example</button>').join("");
$("examples").onclick=e=>{const z=e.target.closest("[data-example]");if(z)example(...[[8,1],[613,1],[250,2]][+z.dataset.example])};
$("group").onchange=()=>{state.g=+$("group").value;drawGroups();saveLink()};
for(const k of ["radius","groupQ"])$(k).onchange=()=>{
 setGroupSettings(+$("radius").value,+$("groupQ").value);refilter()
};
$("different").onclick=nextDifferent;
$("applyRules").onclick=()=>{
 state.a="confidence"+state.rad;state.b="shape"+state.rad;state.mode=state.q===40?"aligned":"fixed";
 state.subset="all";state.zoom="full";$("overlay").checked=true;
 const group=groupList()[state.g];
 if(group){
 const source=models[groupKey()].frames[state.i];
 const ignored=[state.a,state.b].some((k,j)=>{
 const frame=get(k).frames[state.i],row=source.rows[group[j+1]];
 return frame.ids[frame.rows.indexOf(row)]===-2
 });
 if(ignored)$("hidden").checked=true;
 }
 refresh();go("figure")
};
$("q").oninput=$("tol").oninput=charts;
window.addEventListener("hashchange",restore);
window.addEventListener("keydown",e=>{
 if(state.section!=="figure"||["INPUT","SELECT","TEXTAREA"].includes(e.target.tagName))return;
 if(e.key==="ArrowLeft")step(-1);if(e.key==="ArrowRight")step(1)
});
showStudy();$("ready").hidden=false;$("loading").hidden=true;restore();

function downloadTable(type){
 const rows=[];
 for(const k of ids){
 const model=get(k),s=model.scores,d=model.diagnostics;
 const data=type==="thresholds"?model.cutoffs:type==="tolerances"?model.curve.rows:[
 {center_f1:s.f1,matched:s.matched,visible:s.present,extra:d.extra,near:d.extra_near_match,
   full_correct:s.boundary_correct,full_eligible:s.boundaries,single_correct:s.single_boundary_correct,
   single_eligible:s.single_boundaries,close_both:d.same_both+d.adjacent_both,
   close_distinct:model.group_check.distinct_peak_groups,link_f1:d.link_f1}];
 for(const row of data)rows.push({method:k,configuration:xKey(k,state.mode),display_cutoff:model.threshold,...row})
 }
 const cols=Object.keys(rows[0]);
 return [cols.join(","),...rows.map(v=>cols.map(k=>v[k]??"").join(","))].join("\r\n")
}
for(const a of document.querySelectorAll("a[data-download]"))a.onclick=()=>{
 const type=a.dataset.download,url=URL.createObjectURL(new Blob([downloadTable(type)],{type:"text/csv;charset=utf-8"}));
 a.href=url;a.download="pointnet-"+state.mode+"-"+type+".csv";setTimeout(()=>URL.revokeObjectURL(url),2000)
};
