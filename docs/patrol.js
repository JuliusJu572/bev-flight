"use strict";
const $=id=>document.getElementById(id), manifest=window.EXPEDITION, query=new URLSearchParams(location.search);
const base=window.LIVE||"", keys=Object.keys(manifest.tiles), ids=Object.keys(manifest.cases);
const ink="#102d38", mint="#62f5c8", orange="#ffb861", blank="#213641";
const colours=["#acb5ab","#eb966a","#4d9668","#449be7","#edd099","#bcb0fa"];
const normal="relief", reduced=matchMedia("(prefers-reduced-motion:reduce)").matches;
let zh=query.get("lang")!=="en", selectKey="", generation=0, tile=null, original=null,rolling=null,plan=null;
let phase="collect",run=manifest.editions.includes(query.get("survey"))?query.get("survey"):manifest.editions.includes("guard-20")?"guard-20":"original";
let model=["rgb","relief","transfer"].includes(query.get("model"))?query.get("model"):normal;
let layer="photo",point=[84,104],pinned=false,task="",scope="district",surveys={},plans={};
let clock=0,span=1,go=false,stamp=0,visible=true,cut=-1,ground=null,heat=null;
const t=(cn,en)=>zh?cn:en, lang=()=>t("zh","en"), set=(id,text)=>$(id).textContent=text;
const percent=v=>(v*100).toFixed(1)+"%", num=x=>Number(x).toLocaleString(t("zh-CN","en-US"));
const next=(a,key,by)=>a[(a.indexOf(key)+a.length+by)%a.length];
const cellNames=()=>t(["其他","建筑","树木","水体","道路","运动场"],["Other","Building","Tree","Water","Road","Field"]);
const scopes=()=>({train:t("训练与校准","Fit / calibration"),district:t("街区","District"),expansion:t("扩展","Extension")});
const arms=()=>({cells:t("逐格代价","Cell costs"),local:t("本地连线","Local guide"),rgb:t("巡测 RGB","Patrol RGB"),relief:t("RGB + 测距","RGB + range"),transfer:t("迁移模型","Transfer"),aerial:t("外部航片","Public ortho")});
function design(key){
 const name=key==="original"?t("固定终点","Fixed goal"):key==="rolling"?t("前移观察点","Moving aim"):t("保持续飞","Checked stops");
 const n=key.startsWith("guard-")?key.slice(6):"20";
 return name+"  ·  "+n+" m/s"
}
function node(tag,text){
 const el=document.createElement(tag);if(text!==undefined)el.textContent=text;return el
}
function options(id,list,selected){
 $(id).replaceChildren(...list.map(([key,text])=>{const el=node("option",text);el.value=key;return el}));$(id).value=selected
}
function choices(id,items,current,fn){
 $(id).replaceChildren(...items.map(([name,text])=>{
  const b=node("button",text);b.type="button";b.setAttribute("aria-pressed",String(current===name));b.onclick=()=>fn(name);return b
 }))
}
function paintKey(items){
 $("legend").replaceChildren(...items.map(([label,col])=>{const s=node("span",label),i=node("i");i.style.background=col;s.prepend(i);return s}))
}
async function unpack(data,Type=Uint8Array){
 const bytes=Uint8Array.from(atob(data),c=>c.charCodeAt(0));
 const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
 return new Type(await new Response(stream).arrayBuffer())
}
function script(key){
 if(Object.hasOwn(window.PATROLS,key))return Promise.resolve();
 return new Promise((resolve,reject)=>{
   const tag=node("script");tag.src="patrol/"+key+".js?v="+manifest.tiles[key].h;
   tag.onload=()=>{tag.remove();resolve()};tag.onerror=()=>reject(new Error(t("无法读取巡测记录","Could not load patrol")));
   document.body.append(tag)
 })
}
function start(img){return new Promise((resolve,reject)=>{
 const picture=new Image();picture.onload=()=>resolve(picture);picture.onerror=reject;picture.src=img
})}
async function frames(d){
 const [image,cells,path,speedTrace,permits,arrays]=await Promise.all([
    start(d.photo),unpack(d.lane),unpack(d.track,Int16Array),unpack(d.speedTrace,Uint16Array),
    d.permits?unpack(d.permits,Uint16Array):null,
    Promise.all(Object.entries(d.forecasts||{}).map(async([k,v])=>[k,await unpack(v)]))]);
 if(speedTrace.length!==Math.round(10*d.duration)||permits&&permits.length!==6*d.counts.checks)throw Error("Control timeline mismatch");
 const stops=new Map();
 if(permits)for(let i=0;i<permits.length;i+=6)stops.set(permits[i],{
    x:permits[i+1]/10,y:1000-permits[i+2]/10,duration:permits[i+3]/10,lead:permits[i+4]/10,end:!!permits[i+5]});
 if(cells.length!==4*40000||path.length%4||Math.abs(path.at(-4)*.1-d.duration)>.01)throw Error("Incomplete patrol");
 const cumulative=new Uint32Array(d.cameras.length+1);
 for(let p=0;p<40000;p++)if(cells[p])cumulative[cells[p]]++;
 for(let i=1;i<cumulative.length;i++)cumulative[i]+=cumulative[i-1];
 if(cumulative.at(-1)!==d.cells)throw Error("Visibility and log disagree");
 return {...d,observed:d.cells,image,cells,path,cumulative,speedTrace,stops,forecast:Object.fromEntries(arrays)}
}
async function loadFlight(key,id,kind,auto=true){
 if(!Object.hasOwn(manifest.tiles,key))key=keys[0];
 const serial=++generation;
 play(false);set("busy",t("读取飞行记录…","Loading flight…"));document.documentElement.dataset.ready="false";
 try{
  await script(key);if(serial!==generation)return;
  const doc=window.PATROLS[key];
  const sets=Object.fromEntries(await Promise.all(manifest.editions.map(async k=>[k,await frames(doc.surveys[k])])));
  if(serial!==generation)return;
  const selected=Object.hasOwn(doc.cases,id)?id:Object.keys(doc.cases)[0]||"";
  const command=doc.cases[selected];
  const variants={};
  if(command)await Promise.all(manifest.editions.map(async key=>{
    const runs={...command.baseline,...command.bySurvey[key]};
    const paths=Object.fromEntries(await Promise.all(Object.entries(runs).map(async([m,r])=>[m,await unpack(r.path,Int16Array)])));
    variants[key]={...command,runs,paths,forecast:sets[key].forecast}
  }));
  if(serial!==generation)return;
  surveys=sets;plans=variants;original=sets.original;rolling=sets.rolling;
  selectKey=key;tile=doc;task=selected;plan=plans[run]||null;
  point=[88,82];pinned=false;set("busy","");
  if(doc.panel!=="train")scope=doc.panel;
  setMode(kind==="mission"&&plan?"mission":kind==="grid"?"grid":"collect",true);
  if(auto&&!reduced&&phase!=="grid")play(true);
  delete document.documentElement.dataset.error;document.documentElement.dataset.ready="true";
  if(!window.LIVE)for(const k of Object.keys(window.PATROLS))if(k!==key)delete window.PATROLS[k]
 }catch(e){
  if(serial!==generation)return;
  document.documentElement.dataset.error="load";set("busy",t("载入失败，请检查文件。","Loading failed. Check the files.")+" "+String(e));console.error(e)
 }
}
function source(){return surveys[run]}
function activate(name){
 if(!surveys[name])return;
 const relative=span?clock/span:0,examine=phase==="mission";
 run=name;plan=plans[run]||null;
 const at=clock;
 sync(false);
 if(phase==="collect")clock=relative*span;
 if(examine)clock=Math.min(span,at);
 draw()
}
function setMode(mode,reset=true){
 phase=mode;
 if(phase==="mission")layer="prob";
 else if(phase==="grid")layer="height";
 else layer="photo";
 sync(reset)
}
function sync(reset=true){
 span=phase==="mission"?Math.max(plan.runs.local.elapsed,plan.runs[model].elapsed):source().duration;
 clock=phase==="grid"?span:reset?Math.round(span*(phase==="mission"?.47:.56)*10)/10:Math.min(span,clock);
 if(phase==="grid")play(false);
 $("progress").max=span;cut=-1;copy();draw();
}
function pageHeading(){
 document.documentElement.lang=t("zh-CN","en");set("heading",t("先飞一趟，画自己的地图","Mapping a city by flying it"));
 document.title=$("heading").textContent+" · BEV Flight";
 set("intro",t("让飞机在苏黎世街区自主巡测。下视相机负责颜色，测距负责把像素放回世界坐标。看看哪里漏拍了，换一条航线再检查它能不能帮上忙。","Follow an autonomous survey in Zürich. A downward camera supplies colour and range returns place pixels in the world. Find a missed strip, then see how a second flight uses the map."));
 set("count",t(keys.length+" 个街区  /  每块 1 km²",keys.length+" tiles  /  1 km² each"));
 set("story",t("文章","Article"));set("more",t("训练样本","Training data"));set("catalogue",t("任务日志","Flight logs"));set("lang",t("EN","中文"));
 $("home").href=$("story").href=base+t("index.html","en.html");$("more").href=base+"sorties.html?lang="+lang();$("catalogue").href=base+"districts.html?lang="+lang();
 $("tile").setAttribute("aria-label",t("街区","Tile"));$("case").setAttribute("aria-label",t("任务","Task"));
 $("next").setAttribute("aria-label",t("下一个街区","Next tile"));$("previous").setAttribute("aria-label",t("上一个街区","Previous tile"));
 $("rate").setAttribute("aria-label",t("播放倍率","Speed"));$("progress").setAttribute("aria-label",t("仿真时间","Simulation time"));
 $("view").setAttribute("aria-label",t("下视相机拼图与真实模拟飞行路径","Nadir mosaic with recorded simulation tracks"));
 set("grid",t("5 m 格","5 m grid"));
 set("how",t("这张地图是怎样来的","Where the map comes from"));
 const explain=[
  [t("01　先定扫描路线","01　Plan a survey"),t("每块街区采用相同的六条扫描线，在折角停稳。固定局部高度 180 m，比较 8、12、20 m/s 三档目标速度。与上次拍摄位置相隔至少 36 m，才保存下一张。","Six lines per tile, with a stop at each corner. The 8, 12 and 20 m/s trials use the same 180 m local altitude. A new picture needs at least 36 m from the last capture position.")],
  [t("02　只拼接测到的格子","02　Use measured cells"),t("由稳定云台拍摄 896 × 896 下视图。按本帧量到的顶高，将每格 10 × 10 个点投回照片。越接近正下方，权重越高。灰色空白没有用航片补齐。","A stabilised 896 × 896 image receives 10 × 10 projected samples per cell at the measured surface height. Near-vertical rays carry more weight. Gaps remain blank in the map.")],
  [t("03　只传递类别概率","03　Pass probabilities"),t("第二趟的规划器每格只收到六个概率字节，影响走哪条路。没拍到的格子各类等概率。安全检查仍依靠本趟传感器，巡测顶高不能用来放行。","A later flight receives six bytes of soft class scores per cell. Missing cells have uniform scores. New observations still govern collision checks. The survey height cannot clear a path.")]
 ];
 $("steps").replaceChildren(...explain.map(([h,s])=>{const x=node("article");x.append(node("h3",h),node("p",s));return x}));
 set("credit",t("苏黎世仿真 · 影像与地形 ©swisstopo · 不可用于实飞","Zürich simulation · imagery and terrain ©swisstopo · No real flight use"));
}
function table(){
 const group=manifest.summary[run]?.[scope];
 $("outcome").hidden=!group;if(!group)return;
 set("result",t("换 24 条路线试飞","24 next flights")+" · "+design(run));
 choices("set",["district","expansion"].map(k=>[k,scopes()[k]]),scope,k=>{scope=k;table()});
 const tab=node("table"),headers=node("thead"),body=node("tbody"),head=node("tr");
 const labels=t(["输入","地图 mIoU","沿路","沿河","完成","重规划","接触"],["Input","Map mIoU","Road","River","Passed","Replans","Contacts"]);
 labels.forEach(s=>head.append(node("th",s)));headers.append(head);
 for(const [arm,row] of Object.entries(group.flight)){
  const tr=node("tr");if(arm===model)tr.className="best";
  [arms()[arm],group.miou[arm]!=null?percent(group.miou[arm]):"—",row.road+"/12",row.water+"/12",row.passed+"/24",row.total_replans,row.contact].forEach((v,i)=>tr.append(node(i?"td":"th",v)));body.append(tr)
 }
 tab.append(headers,body);$("scores").replaceChildren(tab);
 const d=group.coverage;
 set("denom",t("用相同的 24 组起点、终点和扰动逐项比对。计分要求到达并至少 80% 航程在参考地物 20 m 以内。地图精度只计共同拍到的格子。巡测共 "+d.tiles+" 趟，飞行 "+(d.distance_m/1000).toFixed(1)+" km、"+(d.seconds/60).toFixed(1)+" 分钟，覆盖 "+percent(d.coverage)+"。外部航片一行使用另一份已有的影像先验。","The same 24 launches include matched endpoints and perturbations. Passing requires arrival and at least 80% of travel within 20 m of the reference. Map mIoU uses the same observed cells. The "+d.tiles+" surveys added "+(d.distance_m/1000).toFixed(1)+" km and "+(d.seconds/60).toFixed(1)+" minutes, covering "+percent(d.coverage)+". The public ortho row uses a separate existing image prior."))
}
function copy(){
 if(!tile)return;
 pageHeading();
 const flight=phase==="mission",view=phase==="grid",d=source();
 options("edition",manifest.editions.map(k=>[k,design(k)]),run);
 $("edition").setAttribute("aria-label",t("巡测方式与设定速度","Survey and target speed"));
 options("tile",keys.map(k=>[k,k+"  ·  "+scopes()[manifest.tiles[k].scope]]),selectKey);
 const stages=[["collect",t("01 巡测","01 Survey")],["grid",t("02 地图","02 Map")]];
 if(ids.length)stages.push(["mission",t("03 试飞","03 Flight")]);
 choices("modes",stages,phase,k=>{
   if(k==="mission"&&!plan){const [zone,name]=manifest.cases[ids[0]];loadFlight(zone,name,k);return}
   setMode(k);play(k!=="grid"&&!reduced)
 });
 const modelOptions=["rgb","relief","transfer"].map(k=>[k,arms()[k]]);
 choices("model",flight||view&&layer==="prediction"?modelOptions:[],model,k=>{model=k;cut=-1;sync(false)});

 let layers=[["photo",t("拼图","Mosaic")],["height",t("测量顶高","Surface")],["times",t("重叠","Overlap")]];
 if(plan)layers.push(["prediction",t("语义","Classes")]);
 if(flight)layers=[["prob",t("概率","Scores")],["photo",t("拼图","Mosaic")]];
 choices("style",phase==="collect"?[]:layers,layer,k=>{layer=k;cut=-1;copy();draw()});
 $("case").hidden=!flight;
 if(flight)options("case",ids.map(k=>{const [id,name]=manifest.cases[k];return [k,scopes()[manifest.tiles[id].scope]+"  ·  "+name+"  ·  "+id]}),tile.panel+"-"+task);
 set("chapter",scopes()[tile.panel]+"  /  "+selectKey+"   ·   "+t("仿真","SIM"));
 set("title",flight?(plan.kind==="road"?t("沿着道路飞","Follow the road"):t("沿着河流飞","Follow the river")):view?t("每一格都可以检查","Inspect a single cell"):t("从照片到 5 米网格","From photos to a 5 m grid"));
 const labels=flight?[t("巡测后贴合","With patrol"),t("只用机载","Local"),t("目标速度","Target")]:view?[t("已拍到","Covered"),t("多次拍到","Repeated"),t("留空","Unknown")]:[t("覆盖率","Coverage"),t("下视照片","Images"),t("航程","Trip")];
 $("stats").replaceChildren(...labels.map((s,i)=>{const item=node("span",s),b=node("b");b.id="stat"+i;item.prepend(b);return item}));
 const info=$("body");info.replaceChildren();
 if(flight){
   const list=node("ul");
   for(const arm of ["local",model]){
     const r=plan.runs[arm],item=node("li"),who=node("span",arms()[arm]),brief=node("b",percent(r.share)+" · "+r.replans+t(" 次"," replans"));
     who.style.color=arm==="local"?orange:mint;item.append(who,brief);list.append(item)
   }
   info.append(list);
   paintKey([[t("只用当前观测","Local guide"),orange],[t("加入巡测先验","Patrol prior"),mint],[t("高概率","High score"),"#6b9aff"]]);
 }else if(view){
   info.textContent=layer==="height"?t("颜色从低处的蓝绿过渡到高处的金色。高度相对本街区的参考面，按 0.25 m 取整显示。","Colour moves from teal to gold as the measured surface rises. Heights use a local datum, rounded to 0.25 m for display."):layer==="times"?t("多张照片落在同一格。颜色越亮，重复拍摄越多。相邻帧有相关性，不能直接当作独立标签。","Brighter cells were photographed more often. Adjacent frames are correlated and cannot count as independent labels."):layer==="prediction"?t("显示概率最大的类别。试飞只对相关类别的概率计价，深色缺测格保持各类均匀概率。","Colour shows the most likely class. Flight uses the relevant probability. Dark cells have equal scores across classes."):t("相片拼接后按 0.5 m 采样。页面缩小显示原图，测距按 5 m 格保存。","The mosaic uses 0.5 m samples. This page shows a reduced preview. Range returns use 5 m cells.");
   paintKey(layer==="prediction"?cellNames().map((s,i)=>[s,colours[i]]):layer==="photo"?[[t("缺测","Missing"),blank]]:[[t("低","Low"),"#147c88"],[t("高","High"),"#f5c575"],[t("缺测","Missing"),blank]])
 }else{
   const checks=d.counts;
   const method=checks?t("每秒检查续飞段和停车轨迹。"+checks.checks+" 次放行，"+d.fallbacks.length+" 次交由 A* 处理。虚线终点是停止续飞时的预计悬停点。","Renew the checked motion and its stop every second. "+checks.checks+" permits, "+d.fallbacks.length+" handoffs to A*. The dashed tail marks a possible stop. "):run==="rolling"?t("向前 275 m 设观察点，接近至 100 m 时前移，全程移动 "+d.renewals+" 次。","A 275 m aim advances inside 100 m. The aim moved "+d.renewals+" times. "):t("按固定拐点扫描。A* 有时会回到已看清的上一条航线。","The goal stays at the next corner. A* can detour to a previous strip it already knows. ");
   info.textContent=method+t("全程 "+d.duration.toFixed(1)+" 秒，轨迹更新 "+d.replans+" 次，含拐点切换。",d.duration.toFixed(1)+" s and "+d.replans+" trajectory changes, including corners.");
   const legend=[[t("已飞轨迹","Track"),mint],[t("拍摄位置","Capture"),orange],[t("必经点","Stops"),"#c4d1d4"],[t("尚未观测","Unseen"),blank]];
   for(const j of tile.blocked||[]){
     const pt=tile.stops[j];
     legend.push([t("高度冲突","Blocked"),"#ff846e"]);
     const note=node("div",t("未通过 "+j+" 号点。飞后核对发现，地面 "+pt.ground+" m，含障碍物的格子顶高 "+pt.upper+" m，均高于指定的 "+pt.z+" m。","Stop "+j+" was unreachable. Post-flight check found ground at "+pt.ground+" m and a cell bound of "+pt.upper+" m, both above the commanded "+pt.z+" m."));
     note.className="warning";info.append(note);
   }
   paintKey(legend);
 }
 set("guide",t("点选地图中的方格，检查机载测量。再点一次解锁。","Pick a map cell to inspect its measurements. Select it again to unlock."));
 set("method",flight?t("两趟试飞按仿真时间对齐，先结束的一架会停在终点。贴合率按整趟航程计算。背景为此前独立巡测收集的图像。","Two flights share the simulation clock. An earlier finisher holds its final position. Coverage uses each complete flight. The background came from the independent patrol."):view?t("地图展示完成巡测后能提取的信号，所有空洞原样保留。自主飞行不能消除仿真与实拍的差异。","This view shows signals available after the survey, including every gap. Autonomous acquisition cannot eliminate the simulation-to-reality gap."):t("按本格首次被相机和测距共同覆盖的时刻揭示最终拼图。颜色和格子详情使用最终汇总值。下方航程为整趟里程，深色空白没有外部照片补绘。","Cells appear at their first joint range and image observation. Colours and cell details use the final aggregate. Distance is the full trip. No external imagery fills the gaps."));
 $("bar").hidden=view;
 $("telemetry").hidden=phase!=="collect";$("nextRisk").hidden=!d.fallbacks?.length;
 set("nextRisk",t("跳到下一次接管","Next handoff"));
 set("finish",t("看结尾","End"));table();compare();play(go)
}
function compare(){
 const all=Object.entries(manifest.comparison);
 $("compare").hidden=!all.length;if(!all.length)return;
 set("compareTitle",t("同一批 26 个街区，怎样飞得更稳？","How steady was the survey across 26 tiles?"));
 set("seeHandoff",t("查看第 373 秒的接管","Watch a handoff at 373 s"));
 const table=node("table"),head=node("thead"),r=node("tr"),body=node("tbody");
 for(const s of t(["巡测方式","完成","覆盖","更新","放行","接管","匀速","舒适代价","共区 mIoU","后续完成"],["Survey","Done","Seen","Changes","Permits","Handoffs","Steady","Comfort","Common mIoU","Next flights"]))r.append(node("th",s));
 head.append(r);
 for(const [k,d] of all){
   const tr=node("tr"),label=node("th"),b=node("button",design(k));
   if(k===run)tr.className="best";
   b.onclick=()=>{activate(k);$("edition").scrollIntoView({block:"center"})};label.append(b);tr.append(label);
   for(const v of [d.passed+"/"+d.tiles,percent(d.coverage),num(d.replan_total),d.issued?num(d.issued):"—",d.issued?d.handovers:"—",percent(d.speed.interior.within_one),d.mean_comfort.toFixed(3),percent(d.common),d.success+"/48"])tr.append(node("td",v));
   body.append(tr)
 }
 table.append(head,body);$("common").replaceChildren(table);
 const n=num(all[0][1].commonN);
 set("compareNote",t("匀速统计距所有指定拐点和起终点 120 m 以外、水平速度在目标 ±1 m/s 内的时间占比。更新包括 10 个必停拐点。放行指每秒重新验证路径和可用停车段，接管指从该策略退回 A*。舒适代价越小越好。后两列固定 RGB 和测距模型，在共同看过的 "+n+" 格及同一批 48 条后续任务上比较。","Steady is the share of time within 1 m/s of the target, more than 120 m from any required stop or endpoint. Changes include ten required corners. Permits recheck a motion and stop each second. Handoffs return control to A*. Lower comfort costs are better. The final columns compare one RGB + range model on the same "+n+" cells and 48 subsequent tasks."))
}
let lastSignal=null;
function speedStrip(d,brake){
 const strip=$("velocity"),w=Math.ceil(strip.clientWidth),h=strip.clientHeight;
 if(!w||!h)return;
 const px=Math.min(2,devicePixelRatio||1);
 const line=strip.getContext("2d"),tr=d.speedTrace,n=tr.length,index=Math.min(n-1,Math.max(0,Math.floor(clock*10)));
 const X=i=>6+(w-12)*i/n,Y=v=>h-10-v*(h-22)/21;
 const at=X(index),where=Y(tr[index]/100);
 if(!lastSignal||lastSignal.key!==d||lastSignal.w!==w||lastSignal.h!==h||lastSignal.px!==px){
   const bg=node("canvas");strip.width=bg.width=w*px;strip.height=bg.height=h*px;
   const u=bg.getContext("2d");u.setTransform(px,0,0,px,0,0);
   u.strokeStyle="#efeff32c";u.lineWidth=1;
   for(const level of [0,10,20]){u.beginPath();u.moveTo(6,Y(level));u.lineTo(X(n),Y(level));u.stroke()}
   u.strokeStyle=orange;u.lineWidth=1.25;u.setLineDash([4,5]);u.beginPath();u.moveTo(6,Y(d.speed));u.lineTo(X(n),Y(d.speed));u.stroke();
   u.setLineDash([]);u.beginPath();u.moveTo(X(0),Y(0));
   for(let j=0;j<n;j++)u.lineTo(X(j),Y(tr[j]/100));
   u.lineTo(X(n),Y(0));u.fillStyle="#5cf1ca18";u.fill();u.strokeStyle=mint;u.lineWidth=1.65;u.stroke();
   for(const [s] of d.fallbacks||[]){
     u.fillStyle="#ffb1b3";u.fillRect(X(s*10)-1,3,2,h-6)
   }
   lastSignal={key:d,w,h,px,bg};
 }
 line.setTransform(1,0,0,1,0,0);line.clearRect(0,0,strip.width,strip.height);line.drawImage(lastSignal.bg,0,0);
 line.setTransform(px,0,0,px,0,0);line.fillStyle="#ffffffbb";line.fillRect(at-.8,2,1.6,h-4);
 line.fillStyle="#fff";line.beginPath();line.arc(at,where,4,0,2*Math.PI);line.fill();
 const current=(tr[index]/100).toFixed(1)+" / "+d.speed+" m/s";
 const pieces=brake?Math.max(0,Math.ceil(brake.duration*10)-Math.round((clock%1)*10))*.1:null;
 const desc=brake?(brake.end?t("到达停车点","Terminal stop"):t("预备刹车","Checked stop"))+" · "+pieces.toFixed(1)+" s":d.counts?t("A* 接管","A* active"):t("偏航反向 ","Yaw reversals ")+d.reversals;
 set("signal",t("水平速度　","Ground speed  ")+current);
 set("tick",desc+"   /   "+t("舒适代价 ","Comfort ")+d.comfort.toFixed(3));
 strip.setAttribute("aria-label",t("按时间查看水平速度 ","Horizontal speed over time ")+current)
}
function play(value){
 go=value&&phase!=="grid";stamp=0;
 set("play",go?t("暂停","Pause"):clock>=span?t("重播","Replay"):t("播放","Play"));
 $("play").setAttribute("aria-pressed",String(go))
}
function seek(n){play(false);clock=Math.max(0,Math.min(n,span));draw();play(false)}
function sample(a,time){
 const s=time*10;let lo=0,hi=(a.length>>2)-1;
 while(lo+1<hi){const i=(lo+hi)>>1;if(a[i*4]<=s)lo=i;else hi=i}
 const i=4*lo,j=4*hi,w=Math.max(0,Math.min(1,(s-a[i])/(a[j]-a[i]||1)));
 const delta=(a[j+3]-a[i+3])*.001;
 return [(a[i+1]+w*(a[j+1]-a[i+1]))/10,1000-(a[i+2]+w*(a[j+2]-a[i+2]))/10,
          -a[i+3]*.001-w*Math.atan2(Math.sin(delta),Math.cos(delta)),i]
}
function probability(pos){
 const x=plan.forecast[model],total=252+(x[pos]>>3);
 return {name:cellNames()[x[pos]&7],river:x[pos+40000]/total,road:x[pos+80000]/total}
}
function coverage(count){
 if(cut===count&&ground)return;
 const d=source(),data=d.cells;
 cut=count;
 if(!ground){ground=node("canvas");ground.width=ground.height=800;heat=node("canvas");heat.width=heat.height=200}
 const ctx=ground.getContext("2d"),overlay=heat.getContext("2d");
 ctx.drawImage(d.image,0,0,800,800);
 const im=overlay.createImageData(200,200);
 for(let j=0;j<200;j++)for(let i=0;i<200;i++){
   const z=j*200+i,k=((199-j)*200+i)*4,first=data[z];
   let r=31,g=56,b=66,a=0;
   if(!first||first>count){a=255;r=26;g=48;b=58}
   else if(layer==="prediction"){
     const name=plan.forecast[model][z]&7,colour=parseInt(colours[name].slice(1),16);
     r=colour>>16;g=(colour>>8)&255;b=colour&255;a=215
   }else if(layer==="prob"){
     const val=probability(z)[plan.kind];
     r=58;g=136;b=255;a=Math.min(212,Math.round(248*Math.pow(val,1.3)))
   }else if(layer==="height"||layer==="times"){
     const f=layer==="height"?Math.min(1,(data[80000+z]+256*data[120000+z])/200):Math.min(1,data[40000+z]/7);
     r=Math.round(16+229*f);g=Math.round(102+94*f);b=Math.round(129-20*f);a=195
   }
   im.data[k]=r;im.data[k+1]=g;im.data[k+2]=b;im.data[k+3]=a
 }
 overlay.putImageData(im,0,0);ctx.imageSmoothingEnabled=false;ctx.drawImage(heat,0,0,800,800);
 ctx.fillStyle="#38566055";
 for(let i=0;i<800;i+=80){ctx.fillRect(i,0,1,800);ctx.fillRect(0,i,800,1)}
}
function path(ctx,arr,time,col){
 const at=sample(arr,time),[x,y,yaw,i]=at;
 ctx.setLineDash([]);ctx.lineJoin="round";ctx.lineCap="round";
 ctx.beginPath();ctx.moveTo(arr[1]*.1,1000-arr[2]*.1);
 for(let k=4;k<=i;k+=4)ctx.lineTo(arr[k+1]*.1,1000-arr[k+2]*.1);
 ctx.lineTo(x,y);ctx.strokeStyle="#061d28db";ctx.lineWidth=8;ctx.stroke();ctx.lineWidth=4;ctx.strokeStyle=col;ctx.stroke();
 return [x,y,yaw]
}
function pilot(ctx,pose,col,stop){
 const [x,y,angle]=pose;
 ctx.save();ctx.translate(x,y);ctx.rotate(angle);
 ctx.lineWidth=3;ctx.strokeStyle=col;ctx.fillStyle="#0b2433";
 ctx.beginPath();ctx.arc(0,0,18,0,Math.PI*2);ctx.fill();ctx.stroke();
 ctx.fillStyle=col;ctx.beginPath();
 if(stop)ctx.rect(-6,-6,12,12);else{ctx.moveTo(14,0);ctx.lineTo(-9,-9);ctx.lineTo(-5,0);ctx.lineTo(-9,9);ctx.closePath()}
 ctx.fill();ctx.restore()
}
function inspectCell(d,n){
 const [x,y]=point,k=x+y*200,s=d.cells[k],cx=5*x+2.5,cy=5*y+2.5;
 const patch=$("patch"),ctx=patch.getContext("2d"),z=184;
 ctx.fillStyle=ink;ctx.fillRect(0,0,z,z);
 ctx.drawImage(ground,x*4-26,(199-y)*4-26,56,56,0,0,z,z);
 ctx.strokeStyle="#112329";ctx.lineWidth=5;ctx.strokeRect(85,85,14,14);
 ctx.strokeStyle="#fff";ctx.lineWidth=2;ctx.strokeRect(85,85,14,14);
 set("cell",(pinned?"● ":"")+"x "+cx.toFixed(1)+"   y "+cy.toFixed(1)+" m");
 if(!s||s>n){set("measure",s?t("还未观测到这个格子","Not yet observed"):t("未拍到，后续不赋予任何类别优势","No observation. No class receives an advantage."));return}
 const zval=d.origin+.25*(d.cells[80000+k]+d.cells[120000+k]*256);
 const texts=[t("顶高 ","Surface ")+zval.toFixed(2)+" m · "+d.cells[40000+k]+t(" 帧"," views")];
 if(plan&&(layer==="prediction"||phase==="mission")){
  const scores=probability(k);
  texts.push(scores.name+" · "+t("水 ","water ")+percent(scores.river)+" · "+t("路 ","road ")+percent(scores.road))
 }else texts.push(t("首次拍到 ","First seen at ")+d.cameras[s-1].toFixed(1)+" s");
 $("measure").replaceChildren(...texts.map(text=>node("div",text)))
}
function draw(){
 if(!tile||!source())return;
 const canvas=$("view"),ctx=canvas.getContext("2d"),d=source(),flight=phase==="mission";
 const size=Math.max(1,Math.round(canvas.clientWidth*Math.min(2.25,window.devicePixelRatio||1)));
 if(canvas.width!==size){canvas.width=canvas.height=size}
 let count=d.cameras.length;if(phase==="collect")while(count>0&&d.cameras[count-1]>clock)count--;
 coverage(count);
 ctx.setTransform(size/1000,0,0,size/1000,0,0);ctx.drawImage(ground,0,0,1000,1000);
 const active=flight?plan.runs[model]:null;
 if(flight){
   const u=plan.runs.local;
   const A=path(ctx,plan.paths.local,Math.min(clock,u.elapsed),orange);
   const B=path(ctx,plan.paths[model],Math.min(clock,active.elapsed),mint);
   ctx.save();ctx.translate(plan.goal[0],1000-plan.goal[1]);ctx.strokeStyle="white";ctx.lineWidth=4;
   ctx.beginPath();ctx.arc(0,0,13,0,Math.PI*2);ctx.stroke();ctx.restore();
   pilot(ctx,A,orange,clock>=u.elapsed);pilot(ctx,B,mint,clock>=active.elapsed);
   set("stamp",t("沿","Along ")+(plan.kind==="road"?t("路","road"):t("河","river"))+" · "+task);
   set("stat0",percent(active.share));set("stat1",percent(u.share));set("stat2",plan.speed+" m/s")
 }else if(phase==="collect"){
   if(tile.stops){
     ctx.save();ctx.setLineDash([8,9]);ctx.lineWidth=1.5;ctx.strokeStyle="#def0f185";ctx.beginPath();
     for(const s of tile.stops)ctx.lineTo(s.x,1000-s.y);
     ctx.stroke();ctx.restore();
   }
   const pose=path(ctx,d.path,clock,mint);
   ctx.fillStyle=orange;ctx.strokeStyle="#0b2a32";ctx.lineWidth=1;
   for(let i=0;i<count;i++){
     const [x,y]=sample(d.path,d.cameras[i]);ctx.beginPath();ctx.arc(x,y,3.7,0,Math.PI*2);ctx.fill();ctx.stroke()
   }
   for(const s of tile.stops||[]){
     const x=s.x,y=1000-s.y;
     ctx.save();ctx.translate(x,y);
     ctx.beginPath();ctx.arc(0,0,s.blocked?20:8,0,Math.PI*2);ctx.fillStyle=ink;ctx.fill();
     ctx.lineWidth=s.blocked?5:2.5;ctx.strokeStyle=s.blocked?"#ff846e":"#c4d1d4";ctx.stroke();
     if(s.blocked){ctx.font="bold 21px system-ui";ctx.fillStyle="white";ctx.textAlign="center";ctx.fillText(s.index,0,7)}
     ctx.restore()
   }
   const brake=d.stops.get(Math.floor(clock));
   if(brake&&Math.hypot(brake.x-pose[0],brake.y-pose[1])>8){
     ctx.save();ctx.strokeStyle="#ffcee4";ctx.lineWidth=3.8;ctx.setLineDash([7,6]);
     ctx.beginPath();ctx.moveTo(pose[0],pose[1]);ctx.lineTo(brake.x,brake.y);ctx.stroke();
     ctx.setLineDash([]);ctx.lineWidth=3;ctx.beginPath();ctx.arc(brake.x,brake.y,8,0,2*Math.PI);
     ctx.stroke();ctx.restore()
   }
   pilot(ctx,pose,mint,clock>=span);speedStrip(d,brake);
   set("stamp",num(d.cumulative[count])+" / 40,000");
   set("stat0",percent(d.cumulative[count]/4e4));set("stat1",count+" / "+d.cameras.length);set("stat2",d.km.toFixed(2)+" km")
 }else{
   set("stamp",selectKey);set("stat0",percent(d.observed/40000));set("stat1",percent(d.more/40000));set("stat2",num(4e4-d.observed))
 }
 const [i,j]=point;
 ctx.strokeStyle="#0b2433";ctx.lineWidth=5;ctx.strokeRect(i*5-6,(199-j)*5-6,17,17);ctx.strokeStyle="white";ctx.lineWidth=2.3;ctx.strokeRect(i*5-6,(199-j)*5-6,17,17);
 inspectCell(d,count);
 set("time",clock.toFixed(1)+" / "+span.toFixed(1)+" s");$("progress").value=clock
}
function mouse(e,stick){
 if(!tile||(!stick&&pinned))return;
 const b=$("view").getBoundingClientRect(),clamp=x=>Math.max(0,Math.min(199,Math.floor(x*200)));
 const xy=[clamp((e.clientX-b.left)/b.width),199-clamp((e.clientY-b.top)/b.height)];
 if(stick)pinned=!pinned||point[0]!==xy[0]||point[1]!==xy[1];
 point=xy;draw()
}
function tick(at){
 if(go&&stamp&&visible&&!document.hidden&&tile){
   clock+=Math.min(.10,(at-stamp)/1000)*parseFloat($("rate").value);
   if(clock>=span){clock=span;play(false)}
   draw()
 }
 stamp=at;requestAnimationFrame(tick)
}
$("play").onclick=()=>{if(clock>=span)clock=0;play(!go);draw()};
$("progress").oninput=e=>seek(+e.target.value);
$("finish").onclick=()=>seek(span);
$("edition").onchange=e=>activate(e.target.value);
$("velocity").onclick=e=>{
 const box=$("velocity").getBoundingClientRect();
 seek(Math.round(10*span*(e.clientX-box.left-6)/(box.width-12))/10)
};
$("nextRisk").onclick=()=>{
 const times=source().fallbacks.map(f=>f[0]);
 seek(times.find(t=>t>clock+0.01)??times[0])
};
$("seeHandoff").onclick=async()=>{
 run="guard-20";
 await loadFlight("2681-1248","","collect",false);
 seek(373);$("board").scrollIntoView({block:"start"})
};
$("tile").onchange=e=>loadFlight(e.target.value,"",phase);
$("case").onchange=e=>loadFlight(...manifest.cases[e.target.value],"mission");
$("lang").onclick=()=>{zh=!zh;copy();draw()};
for(const [btn,n] of [["previous",-1],["next",1]])$(btn).onclick=()=>{
 if(phase==="mission"){
  loadFlight(...manifest.cases[next(ids,tile.panel+"-"+task,n)],"mission");
 }else loadFlight(next(keys,selectKey,n),"",phase)
};
$("view").onpointermove=e=>{if(e.pointerType==="mouse")mouse(e,false)};
$("view").onclick=e=>mouse(e,true);
window.addEventListener("resize",draw);
window.addEventListener("keydown",e=>{
 if(e.target!==document.body||phase==="grid"||!tile)return;
 if(e.key===" "){e.preventDefault();$("play").click()}
 if(e.key==="ArrowRight")seek(clock+2);
 if(e.key==="ArrowLeft")seek(clock-2)
});
if("IntersectionObserver"in window)new IntersectionObserver(r=>{visible=r.at(-1).isIntersecting}).observe($("board"));
const given=manifest.cases[query.get("task")],target=Object.hasOwn(manifest.tiles,query.get("tile"))?query.get("tile"):keys.includes("2679-1248")?"2679-1248":keys[0];
pageHeading();loadFlight(given?.[0]||target,given?.[1],given?"mission":query.get("mode"),!query.has("paused")).then(()=>{
 if(query.has("at"))seek(+query.get("at")||0)
});requestAnimationFrame(tick)

