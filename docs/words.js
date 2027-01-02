"use strict";
const $=id=>document.getElementById(id),Q=window.WATER_STUDY,root=window.LIVE||"";
const query=new URLSearchParams(location.search);
let group=Q.panels["new-"]&&(query.get("case")?.startsWith("new-")||query.get("set")==="new")?"new-":"";
let ids=Q.panels[group].keys,modes=Q.panels[group].arms;
const elem=(tag,text)=>{const n=document.createElement(tag);if(text!=null)n.textContent=text;return n};
const set=(id,value)=>$(id).textContent=value;
let zh=query.get("lang")!=="en";
const t=(a,b)=>zh?a:b,lang=()=>t("zh","en"),pct=n=>(n*100).toFixed(1)+"%";
const dark="#092c35",colours=["#52ffc5","#ffad51"],wet=["#00bfe6","#7c88ff","#fb8add"];
const names=()=>({river:t("河流","river"),lake:t("湖面","lake"),pool:t("水池","pool")});
const titles=()=>({generic:t("合并水体","Any water"),typed:t("分类型","Type map"),focused:t("加训相机","Tuned camera"),connected:t("连通分析","Components"),neighbourhood:t("周边线索","Local context"),ensemble:t("多模型复核","Ensemble")});
const actions=()=>({pass:t("通过","Passed"),wrong_cell:t("位置不符","Wrong place"),false_turn:t("误转","False turn"),unconfirmed:t("漏检","Missed"),motion:t("动作未达标","Turn incomplete"),physical:t("约束未通过","Limit violation"),stop:t("未停稳","Stop failed")});
const layers=()=>({ortho:t("原始航片","Ortho"),survey:t("州级地籍","Canton"),grade:t("判分依据","Scoring layer")});
const sides=["asked","foil"],cache={},pics={};
const prefers=matchMedia("(prefers-reduced-motion:reduce)").matches;
let id=null,tile=null,pair=null,flights=null,clock=0,span=0,go=false,serial=0,last=0,visible=true;
let mode=modes.includes(query.get("method"))?query.get("method"):modes.at(-1);
let side=query.get("side")==="foil"?"foil":"asked",layer=Object.keys(layers()).includes(query.get("layer"))?query.get("layer"):"grade";
let far=false,off=null;
function controls(el,options,current,fn){
 el.replaceChildren(...options.map(([key,text])=>{
   const b=elem("button",text);b.type="button";b.setAttribute("aria-pressed",key===current?"true":"false");b.onclick=()=>fn(key);return b
 }))
}
function inject(path){
 return new Promise((resolve,reject)=>{
  const tag=elem("script");tag.onload=()=>{tag.remove();resolve()};tag.onerror=()=>reject(Error("Missing chart "+path));
  tag.src=path;document.body.append(tag)
 })
}
window.cueItem=(k,data)=>{pics[k]=data};
async function inflate(encoded,Type=Uint8Array){
 const bytes=Uint8Array.from(atob(encoded),c=>c.charCodeAt(0));
 const raw=new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
 return new Type(await new Response(raw).arrayBuffer())
}
function loadMap(key){
 if(cache[key])return cache[key];
 const load=async()=>{
  const meta=Q.byTile[key];
  if(!window.WORDS[key])await inject("words/"+key+".js?v="+meta.sha256.slice(0,10));
  const raw=window.WORDS[key];
  if(!raw||raw.key!==key)throw Error("Tile mismatch");
  if(!raw.ortho&&meta.storage==="cues"&&!pics[key])await inject("cues/"+key+".js");
  const image=new Image();
  image.src=raw.ortho||pics[key]||("atlas/"+key+"/ortho.avif");
  const [grid]=await Promise.all([inflate(raw.grid),image.decode()]);
  if(grid.length!==160000||image.naturalWidth<700)throw Error("Map size");
  return {...raw,image,grid}
 };
 cache[key]=load();return cache[key]
}
async function decode(r){
 const d=await inflate(r.path,Int16Array);
 for(let n=4;n<d.length;n++)d[n]+=d[n-4];
 if(d.length%4!==0||Math.abs((d.length/4-1)*.1-r.end)>.001)throw Error("Flight duration");
 if(r.cue&&r.proof.length!==3)throw Error("Missing votes");
 return {...r,trace:d}
}
async function update(k,arm,autoplay=true){
 const i=++serial;
 const requested=k.startsWith("new-")?"new-":"";
 const panel=Q.panels[requested];
 if(!panel.arms.includes(arm))arm=panel.arms.at(-1);
 play(false);document.documentElement.dataset.ready="false";
 set("load",t("正在读取两趟记录…","Opening both flight logs…"));
 try{
  const data=await loadMap(Q.keys[k].tile);
  if(i!==serial)return;
  const info=data.cases[k],scores=info.flights[arm];
  const a=await Promise.all(sides.map(s=>decode(scores[s])));
  if(i!==serial)return;
  group=requested;ids=panel.keys;modes=panel.arms;
  id=k;mode=arm;tile=data;pair=info;
  flights={asked:a[0],foil:a[1]};
  span=Math.max(...a.map(x=>x.end));
  const take=a.find(x=>x.legs.length);
  clock=Math.min(span,take?take.legs[0][0]+12:Math.round(span*.8));
  $("clock").max=String(span);off=null;
  copy();draw();set("load","");play(!prefers&&autoplay);
  delete document.documentElement.dataset.error;document.documentElement.dataset.ready="true";
  for(const key of Object.keys(cache))if(key!==tile.key)delete cache[key]
 }catch(e){
  if(i!==serial)return;
  document.documentElement.dataset.error="load";set("load",t("读取失败。请检查文件。","Check the replay files.")+" "+e.message);console.error(e)
 }
}
function menu(){
 const panelTitles={"":t("首轮 · 72 组","First · 72 pairs"),"new-":t("新起点 · 72 组","Repeat · 72 pairs")};
 controls($("panels"),Object.keys(Q.panels).map(k=>[k,panelTitles[k]]),group,g=>{
  if(g!==group)update(g+id.replace(/^new-/,""),mode)
 });
 const sep=Q.separation.toFixed(1);
 set("source",group?t("参数提前固定，沿用相同街区。与首轮起点最少相距 "+sep+" m。","Frozen settings. Same geography, at least "+sep+" m from any first launch."):t("先分析错误，再逐版修改。后两版另换起点复测。","These launches informed model changes. The final two methods were retested from new poses."));
 const lost=ids.filter(key=>Q.keys[key].results[mode].some(v=>v!=="pass"));
 set("miss",lost.length?t("查看失败组 · "+lost.length,"Review misses · "+lost.length):t("全组通过","All pairs passed"));
 $("miss").disabled=!lost.length;
 $("miss").onclick=()=>{if(lost.length)update(lost.find(k=>ids.indexOf(k)>ids.indexOf(id))||lost[0],mode)};
 const list=ids.map(k=>{
  const r=Q.keys[k],title=k.replace(/^new-/,"")+"   ·   "+names()[r.kind]+" → "+names()[r.foil]+(r.results[mode].every(z=>z==="pass")?"":"  ×");
  const b=elem("option",title);b.value=k;return b
 });
 $("pair").replaceChildren(...list);$("pair").value=id;
 controls($("methods"),modes.map(m=>[m,titles()[m]]),mode,m=>update(id,m));
 controls($("layers"),Object.entries(layers()),layer,l=>{layer=l;off=null;menu();draw()});
 const labels=layer==="ortho"?[[t("原指令","First cue"),colours[0]],[t("只换名词","Second cue"),colours[1]]]:Object.values(names()).map((s,i)=>[s,wet[i]]);
 const lastKey=layer==="ortho"?t("标记为触发格","Ring marks trigger"):layer==="grade"?t("飞后判分","After flight"):t("地图输入","Map input");
 $("key").replaceChildren(...labels.map(([name,color])=>{const s=elem("span",name),i=elem("i");i.style.background=color;s.prepend(i);return s}),elem("span",lastKey));
 set("zoom",far?t("放大航线","Fit tracks"):t("全街区","Full tile"))
}
function header(){
 document.documentElement.lang=t("zh-CN","en");
 set("heading",t("只改一个词，飞机还会转吗？","Change one word. Does it still turn?"));
 document.title=$("heading").textContent+" · BEV Flight";
 set("intro",t("同一个起点、航向和随机种子，第二趟只替换水体名称。第一趟要确认位置并完成转弯，第二趟应搜索后停住。两趟都正确才算一组通过。","The second flight changes one noun. Pose, speed and random seed stay fixed. To pass the pair, the aircraft must confirm the right place, finish the turns and withhold them when the requested feature is absent."));
 set("size",t(Object.keys(Q.keys).length+" 组  /  "+Q.total+" 趟仿真",Object.keys(Q.keys).length+" pairs  /  "+Q.total+" simulations"));
 set("article",t("文章","Article"));set("audit",t("地标核对","Landmarks"));set("logs",t("试验记录","Reports"));set("lang",t("EN","中文"));
 $("home").href=$("article").href=root+t("index.html","en.html");
 $("audit").href=root+"cues.html?lang="+lang()+"&case=north-road-08";
 $("logs").href="https://github.com/JuliusJu572/bev-flight/tree/v0.2.0/reports/hydro";
 $("replay").href=root+"changes.html?case=roof&lang="+lang();
 set("replay",t("再看一次建筑触发的转弯 ↗","Replay a building-triggered turn ↗"));
 set("credit",t("苏黎世仿真 · 影像与判分参考 ©swisstopo · 地籍 GIS-ZH, Kanton Zürich · 不可用于实飞","Zürich simulation · Imagery and scoring reference ©swisstopo · Survey GIS-ZH, Kanton Zürich · No real flight use"));
 for(const [k,label] of [["prev",t("上一组","Previous pair")],["next",t("下一组","Next pair")],["clock",t("仿真时间","Simulation time")],["close",t("关闭","Close")],["pair",t("选择指令组","Choose a request pair")],["view",t("两次飞行的航迹和触发格","Flight paths and trigger cells")]])$(k).setAttribute("aria-label",label);
 set("end",t("看结尾","End"))
}
function promptText(k){
 const p=pair.prompts[k],noun=names()[p.kind],s=p[lang()],start=s.indexOf(noun);
 const b=elem("strong");if(start<0){b.textContent=s;return b}
 b.append(s.slice(0,start),elem("mark",noun),s.slice(start+noun.length));return b
}
function status(k,r){
 const z=r.legs.length?r.legs[0][0].toFixed(1)+" s"+t(" 触发"," trigger"):t("未触发","No trigger");
 const end=r.status==="search_exhausted"?t("搜索后停稳","Stopped after search"):r.status==="arrived"?t("完成航段","Finished legs"):r.status;
 return z+"  ·  "+end+"  ·  "+r.distance.toFixed(0)+" m"
}
function info(){
 const qa=flights.asked,qb=flights.foil,ok=qa.passed&&qb.passed;
 set("place",id.toUpperCase()+"   /   "+pair.speed+" m/s   /   "+(pair.perturb?t("扰动","Perturbed"):t("干净","Clean")));
 $("verdict").dataset.pass=String(ok);set("verdict",ok?t("成对通过","Pair passed"):t("成对未通过","Pair failed"));
 $("cards").replaceChildren(...sides.map((k,j)=>{
  const r=flights[k],b=elem("button"),line=elem("div"),tag=elem("span",j?t("换词后","Changed noun"):t("原指令","Original cue")),score=elem("b",actions()[r.outcome]);
  b.className="prompt";b.setAttribute("aria-pressed",side===k?"true":"false");b.title=pair.prompts[k].raw;
  line.className="row";tag.prepend(elem("i"));score.dataset.pass=String(r.passed);line.append(tag,score);
  b.append(line,promptText(k),elem("small",status(k,r)));
  b.onclick=()=>{side=k;info();draw()};return b
 }));
 const r=flights[side],original=side==="asked";
 set("frames",original?t("第一趟的相机记录","First flight evidence"):t("第二趟的相机记录","Second flight evidence"));
 set("frameCount",t("重规划 "+r.replans+" 次",r.replans+" replans"));
 if(r.proof.length){
  $("proof").replaceChildren(...r.proof.map((f,i)=>{
   const btn=elem("button");
   btn.append(photo(f),elem("span",f.t.toFixed(1)+" s · "+pct(f.p)));btn.onclick=()=>show(i);
   return btn
  }));
  set("tip",t("点开画面查看白圈所示的确认格。百分数是多帧融合后的水体分数，物体的具体类型来自另一条地图线索。","Open each image to locate the confirmation cell. Percentages are fused water scores. They do not measure confidence in a subtype."))
 }else{
  $("proof").replaceChildren(elem("p",t("没有形成有效的三次确认。记录器只在转弯触发时保留照片，因此这里没有可展示的确认帧。","No three-view confirmation was accepted. The recorder saves images only at a trigger, so this flight has no confirmation frames.")));
  set("tip",t("可点选另一条指令查看它的证据。回放时间轴同时控制两趟飞行。","Select the other command to inspect its evidence. Both paths use the same clock."))
 }
 const gap=r.gap==null?"":t("确认格到对应类别最近边界的距离为 ","Distance from the confirmed centre to the nearest matching footprint is ")+r.gap.toFixed(1)+t(" m。"," m. ");
 const explain=({
  pass:original?t("位置误差在 10 m 以内，后续各段方向和距离也通过了检查。","The proposal fell within 10 m and each commanded leg met the direction and distance checks."):t("参考窗口内没有这种水体。飞机走完搜索段，未执行指令中的转弯。","The requested type was absent from the reference window. The aircraft completed its search without executing a turn."),
  wrong_cell:t("转弯动作可以正确，但这次确认的位置与参考标注不符。","The turn may be correct in isolation. The confirmation cell did not match the requested landmark."),
  false_turn:t("搜索范围内没有对应的参考标注。这次转弯属于误触发。","No matching type was labelled in the search window. This was a false turn."),
  unconfirmed:t("参考范围内有相应的标注，但机载观测和地图提示没有共同确认它。","The reference contains a target. The camera and chart never confirmed it together."),
  motion:t("已确认目标，之后的飞行没有完成全部指定动作。","There was a confirmation, but the remaining legs failed their motion checks.")
 })[r.outcome]||actions()[r.outcome];
 const head=r.cue?t("格心 ","Cell ")+r.cue.xy.map(v=>v.toFixed(1)).join(", ")+" m  ·  "+t("地图分数 ","map ")+pct(r.cue.chart):t("搜索长度 ","Search length ")+pair.scan+" m  ·  "+r.end.toFixed(1)+" s";
 const audit=Q.audit[group+mode+"/"+id.replace(/^new-/,"")+"/"+side];
 const panel=$("diagnosis");
 panel.replaceChildren(elem("b",head),document.createTextNode(gap+explain));
 if(audit){
   const q=audit.three,near=audit.chosen,why=audit.diagnostic;
   const note=near?(near.nearest_type!=="none"?t("最近的参考水体为"+names()[near.nearest_type]+"，距确认格 "+near.nearest_m.toFixed(1)+" m。","The closest reference is a "+names()[near.nearest_type]+", "+near.nearest_m.toFixed(1)+" m from the confirmed cell."):""):why==="prior"?t("目标附近有 "+q.in_frame+" 格满足三次视角条件。加入地图类型和邻域支持后，无一格保留三票。",q.in_frame+" cells near the target had three qualifying views. None kept three votes after map and neighbourhood checks."):t("目标附近有 "+q.prior+" 格同时满足地图与三视角条件。加入机载水体分数后，同一格最多取得 "+audit.max_votes.water+" 票。",q.prior+" cells near the target passed the map and three-view checks. The live water requirement left at most "+audit.max_votes.water+" votes on one cell.");
   if(note)panel.append(elem("small",note))
 }
}
function photo(f){
 const box=elem("div"),img=elem("img"),i=elem("i");box.className="shot";img.src=tile.images[f.id];
 img.alt=t("确认帧，时间 ","Confirmation at ")+f.t.toFixed(1)+" s";
 i.style.left=f.xy[0]/5.12+"%";i.style.top=f.xy[1]/3.36+"%";box.append(img,i);return box
}
function show(i){
 play(false);const list=flights[side].proof,f=list[i];clock=f.t;draw();$("still").replaceChildren(photo(f));
 set("caption",f.t.toFixed(1)+" s   ·   "+t("水体分数 ","Water score ")+pct(f.p)+"   ·   "+t("原始图像像素 ","Source pixel ")+f.xy.map(v=>v.toFixed(1)).join(", ")+"   ·   "+t("云台角 ","Gimbal ")+f.pan.toFixed(1)+"°");
 controls($("shots"),list.map((p,j)=>[j,t("第 "+(j+1)+" 帧","View "+(j+1))]),i,show);
 if(!$("detail").open)$("detail").showModal()
}
function table(){
 set("question",t("换词后仍做对的有多少组？","How many pairs passed both tests?"));
 set("unit",(group?t("新起点","Repeat"):t("首轮","First"))+t(" · 三个类别各 24 组"," · 24 pairs per class"));
 const table=elem("table"),head=elem("thead"),row=elem("tr"),body=elem("tbody");
 for(const s of t(["方法","河流","湖面","水池","成对通过","原指令","换词停稳","接触"],["Method","River","Lake","Pool","Both","Cue","Withheld","Contacts"]))row.append(elem("th",s));
 head.append(row);
 for(const arm of modes){
  const data=Q.panels[group].summary[arm],r=data.overall,line=elem("tr");if(arm===mode)line.className="selected";
  const cell=elem("td"),btn=elem("button",titles()[arm]);btn.onclick=()=>{update(id,arm);$("stage").scrollIntoView({block:"center"})};cell.append(btn);line.append(cell);
  for(const v of [...Object.values(names()).map((_,j)=>data.by_scene[Object.keys(names())[j]].both+"/24"),r.both+"/"+r.n,(r.asked.pass||0)+"/"+r.n,(r.foil.pass||0)+"/"+r.n,data.contacts])line.append(elem("td",v));
  body.append(line)
 }
 table.append(head,body);$("table").replaceChildren(table);
 set("note",t("每组按原指令所指类别归列。72 个起点分布在 "+Q.panels[group].tiles+" 个街区。两次飞行共享速度、扰动和转弯要求，第二次换成搜索范围内没有标注的类别。参考地图也可能漏标。","Columns group pairs by the original noun. The 72 launches span "+Q.panels[group].tiles+" tiles. Each pair shares speed, perturbation and turn instructions. The substituted class has no label in the search window. Map annotations can also miss features."));
 const notes=[
  [t("指令与先验","Prompts and priors"),t("限定句式解析器提取名称和相对转弯。第一种方法把三个词都当成水体。第二种读取州测绘图里的流水、静水或人工水池。加训版改用补充过小水体视角的相机模型。","A restricted grammar extracts a cue and relative turns. The first method collapses all three words into water. The next uses a named survey channel. The tuned camera saw additional views of small water features.")],
  [t("三次确认","Three observations"),t("同一格须在 5 秒内由不同位置确认三次，相邻计票位置至少相隔 3 m。地图只能引导观察，不能单独触发转弯。分数受多帧历史影响，三票并不独立。","Three votes must land on the same cell in five seconds, with at least 3 m of motion between counted views. A map cannot trigger a turn alone. The votes share history.")],
  [t("结果怎样解释","Interpretation"),t("连通分析考虑整片水面，周边线索用岸线和道路过滤误报。多模型复核只在寻找水池时启用，每个视角仍只投一票。水池包括可能干涸的蓄水设施。这里只测试受限句式。","Components capture shape. Shore and road context help reject false proposals. Only pools use multiple camera models, with one vote per pose. A pool may be a dry basin. The grammar is limited.")]
 ];
 $("limits").replaceChildren(...notes.map(([h,s])=>{const el=elem("article");el.append(elem("h3",h),elem("p",s));return el}))
}
function copy(){header();menu();info();table();play(go)}
function at(r,time){
 const d=r.trace,i=4*Math.min(d.length/4-1,Math.round(10*time));
 return [d[i]/10,1000-d[i+1]/10,-d[i+3]/1000,i]
}
function bounds(){
 if(far)return [0,0,1000];
 let left=1000,top=1000,right=0,bottom=0;
 function add(x,y){left=Math.min(left,x);top=Math.min(top,y);right=Math.max(right,x);bottom=Math.max(bottom,y)}
 for(const s of sides){
  const r=flights[s],d=r.trace;for(let i=0;i<d.length;i+=4)add(d[i]/10,1000-d[i+1]/10);
  if(r.cue)add(r.cue.xy[0],1000-r.cue.xy[1])
 }
 const size=Math.min(1000,Math.max(345,(right-left)*1.35,(bottom-top)*1.35));
 const clamp=n=>Math.min(Math.max(0,n),1000-size);
 return [clamp((left+right-size)/2),clamp((top+bottom-size)/2),size]
}
function baseMap(){
 const [u,v,w]=bounds(),s=1000/w;
 const patch=elem("canvas");patch.width=patch.height=1088;
 const ctx=patch.getContext("2d"),a=tile.image.naturalWidth/1000;
 ctx.drawImage(tile.image,u*a,v*a,w*a,w*a,0,0,1088,1088);
 ctx.fillStyle="#05233354";ctx.fillRect(0,0,1088,1088);
 ctx.setTransform(1.088*s,0,0,1.088*s,-1.088*s*u,-1.088*s*v);
 if(layer!=="ortho"){
  const map=tile.grid;
  for(let p=0;p<map.length;p+=4){
   const n=p/4,x=5*(n%200),y=995-Math.floor(n/200)*5;
   if(x<u-5||y<v-5||x>u+w||y>v+w)continue;
   let k=map[p]-1;
   if(layer==="survey"){
    const ma=Math.max(map[p+1],map[p+2],map[p+3]);if(!ma)continue;
    k=map[p+1]===ma?0:(map[p+2]===ma?1:2);
    ctx.globalAlpha=.18+.55*ma/100
   }else ctx.globalAlpha=.66;
   if(k<0)continue;
   ctx.fillStyle=wet[k]||"#bfcadb";ctx.fillRect(x,y,5,5)
  }
  ctx.globalAlpha=1
 }
 const [x,y]=at(flights.asked,0),angle=-pair.heading*Math.PI/180;
 ctx.strokeStyle="#ffffffe8";ctx.lineWidth=2/s;ctx.setLineDash([5/s,6/s]);
 ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(x+Math.cos(angle)*pair.scan,y+Math.sin(angle)*pair.scan);ctx.stroke();
 set("tile",tile.key+"  /  "+t("起点 ","start ")+pair.start[2]+" m");
 $("scale").style.width=(10000/w)+"%";
 return {u,v,w,s,patch}
}
function path(ctx,r,color,dash,scale){
 const d=r.trace,p=at(r,clock);
 ctx.beginPath();ctx.moveTo(d[0]/10,1000-d[1]/10);
 for(let i=4;i<=p[3];i+=4)ctx.lineTo(d[i]/10,1000-d[i+1]/10);
 if(!dash){
  ctx.lineWidth=12/scale;ctx.strokeStyle="#041c29de";ctx.stroke()
 }
 ctx.lineWidth=(dash?5:7)/scale;ctx.strokeStyle=color;
 if(dash)ctx.setLineDash([14/scale,11/scale]);ctx.stroke();ctx.setLineDash([]);
 return p
}
function arrow(ctx,p,color,stop,k){
 ctx.save();ctx.translate(p[0],p[1]);ctx.rotate(p[2]);ctx.scale(k,k);
 ctx.beginPath();ctx.arc(0,0,17,0,Math.PI*2);ctx.fillStyle=dark;ctx.fill();ctx.strokeStyle=color;ctx.lineWidth=3;ctx.stroke();
 ctx.fillStyle=color;ctx.beginPath();if(stop)ctx.rect(-6,-6,12,12);else{ctx.moveTo(13,0);ctx.lineTo(-8,-9);ctx.lineTo(-4,0);ctx.lineTo(-8,9);ctx.closePath()}
 ctx.fill();ctx.restore()
}
function ring(ctx,r,color,scale,chosen){
 if(!r.cue||clock<r.legs[0][0])return;
 const [x,y]=r.cue.xy,p=at(r,r.legs[0][0]);
 ctx.lineWidth=2.4/scale;ctx.strokeStyle=color;ctx.setLineDash([7/scale,6/scale]);
 ctx.beginPath();ctx.moveTo(p[0],p[1]);ctx.lineTo(x,1000-y);ctx.stroke();ctx.setLineDash([]);
 ctx.beginPath();ctx.arc(x,1000-y,(chosen?17:13)/scale,0,Math.PI*2);ctx.lineWidth=9/scale;ctx.strokeStyle=dark;ctx.stroke();
 ctx.lineWidth=4.5/scale;ctx.strokeStyle=color;ctx.stroke();ctx.fillStyle="white";ctx.beginPath();ctx.arc(x,1000-y,3.5/scale,0,Math.PI*2);ctx.fill()
}
function draw(){
 if(!pair)return;
 if(!off)off=baseMap();
 const ctx=$("view").getContext("2d"),{u,v,s,patch}=off;
 ctx.setTransform(1,0,0,1,0,0);ctx.drawImage(patch,0,0,1000,1000);
 ctx.setTransform(s,0,0,s,-s*u,-s*v);ctx.lineJoin="round";ctx.lineCap="round";
 const positions=sides.map((k,i)=>path(ctx,flights[k],colours[i],i,s));
 const first=at(flights.asked,0);ctx.fillStyle=dark;ctx.strokeStyle="#fff";ctx.lineWidth=3/s;
 ctx.beginPath();ctx.arc(first[0],first[1],10/s,0,Math.PI*2);ctx.fill();ctx.stroke();
 for(const k of (side==="asked"?["foil","asked"]:sides)){
  const i=sides.indexOf(k),r=flights[k];ring(ctx,r,colours[i],s,k===side);
  arrow(ctx,positions[i],colours[i],clock>=r.end,(k===side?1.18:.92)/s)
 }
 $("clock").value=clock;set("time",clock.toFixed(1)+" s")
}
function play(on){
 go=Boolean(on)&&!!pair;last=0;$("play").setAttribute("aria-pressed",go?"true":"false");
 set("play",go?t("暂停","Pause"):clock>=span?t("重播","Replay"):t("播放","Play"))
}
function seek(n){clock=Math.min(span,Math.max(0,n));play(false);draw()}
function tick(time){
 if(go&&!document.hidden&&visible&&last&&pair){
  clock+=Math.min(100,time-last)*.002;
  if(clock>=span){clock=span;play(false)}
  draw()
 }
 last=time;requestAnimationFrame(tick)
}
$("pair").onchange=e=>update(e.target.value,mode);
for(const [b,n] of [["prev",-1],["next",1]])$(b).onclick=()=>update(ids[(ids.indexOf(id)+n+ids.length)%ids.length],mode);
$("play").onclick=()=>{if(clock>=span)clock=0;play(!go);draw()};
$("clock").oninput=e=>seek(+e.target.value);
$("end").onclick=()=>seek(span);
$("zoom").onclick=()=>{far=!far;off=null;menu();draw()};
$("lang").onclick=()=>{zh=!zh;if(pair){off=null;copy();draw()}};
window.addEventListener("keydown",e=>{
 if(e.target!==document.body||!pair||$("detail").open)return;
 if(e.key===" "){e.preventDefault();$("play").click()}
 if(e.key==="ArrowRight")seek(clock+1);if(e.key==="ArrowLeft")seek(clock-1)
});
if("IntersectionObserver" in window)new IntersectionObserver(r=>visible=r.at(-1).isIntersecting).observe($("stage"));
header();
const first=group+(query.get("case")||"river-03").replace(/^new-/,"");
update(ids.includes(first)?first:group+"river-03",mode);
requestAnimationFrame(tick);
