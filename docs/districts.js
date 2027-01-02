"use strict";
const D=window.DISTRICTS, all=Object.entries(D.items), $=s=>document.getElementById(s);
const params=new URLSearchParams(location.search), rate=$("rate"), slider=$("slider");
const stages=["d","c","t","f","n","s","w"].filter(s=>all.some(([,r])=>r.prefix===s));
const exists=k=>Object.hasOwn(D.items,k);
let cn=params.get("lang")!=="en", trial=[params.get("trial"),"t-water-04","c-road-06","d-across_blocked-03",all[0][0]].find(exists);
let tab=D.items[trial].prefix,filter="*",pace="*",verdict="*";
let playing=!matchMedia("(prefers-reduced-motion: reduce)").matches&&!params.has("paused"),last=0;
let time=0,current=-1, pictures=[], selectedBox=[], sorted=[], csvURL=null;
const tr=(zh,en)=>cn?zh:en,label=p=>p[cn?1:0], active=()=>D.items[trial], lang=()=>cn?"zh":"en";
const fmt=(x,d=1)=>x==null?"–":Number(x).toFixed(d),pc=x=>fmt(100*x)+"%";
const n=(tag,text)=>{const x=document.createElement(tag);if(text!=null)x.textContent=text;return x};
function set(id,text){$(id).textContent=text}
function click(text,fn,isOn){const b=n("button",text);b.type="button";b.onclick=fn;if(isOn!=null)b.setAttribute("aria-pressed",isOn);return b}
function opts(id,choices,defaultValue){const s=$(id);s.replaceChildren(...choices.map(([v,k])=>new Option(k,v)));s.value=defaultValue}
function title(id,s){$(id).title=s;$(id).setAttribute("aria-label",s)}
const count=a=>a.filter(([,r])=>r.passed).length+"/"+a.length;
const verdictText=r=>r.passed?(r.group==="absent"?tr("正确拒绝","Correct rejection"):tr("通过","Pass")):tr("未通过","Failed");
const family=k=>label(D.names[k]);
const caption=p=>({d:tr("跨区与走廊","Routes"),c:tr("地标指令","Cues"),t:tr("新街区复测","Transfer"),f:tr("首轮验证","First test"),n:tr("新区 1","Outer 1"),s:tr("新区 2","Outer 2"),w:tr("新区 3","Outer 3")})[p];
function badge(v,k){const a=n("div");a.append(n("b",v),n("span",k));return a}
function rangeButtons(){
 $("series").replaceChildren(...stages.map(s=>click(caption(s)+" · "+all.filter(([,r])=>r.prefix===s).length,()=>{
   tab=s; filter="*";pace=verdict="*"; menus(); select(all.find(([,r])=>r.prefix===tab)[0])
 },s===tab)));
}
function menus(){
 opts("pace",[["*",tr("全部速度","All speeds")],...[8,12,20].map(x=>[String(x),x+" m/s"])],pace);
 opts("result",[["*",tr("全部结果","All outcomes")],["1",tr("通过","Passed")],["0",tr("未通过","Failed")]],verdict);
}
function translate(){
 document.documentElement.lang=tr("zh-CN","en");
 const heading=tr("苏黎世飞行日志","Zürich flight log");
 document.title=heading+" · BEV Flight";set("heading",heading);
 set("boxes",tr("检测框","Boxes"));$("boxes").href="landmarks.html?lang="+lang();
 set("intro",tr("挑一趟飞行，查看飞机在每个时刻选择的路线。点击事件时间可直接跳到换线处，打开三维回放可以核对前视、下视与当时的预测地图。",
   "Pick a flight to see the plan that was active at each moment. Jump to any switch, then open the 3D replay to inspect both cameras and the map available at the time."));
 $("sum").replaceChildren(badge(all.length,tr("次仿真","simulations")),badge(new Set(all.flatMap(([,r])=>r.tiles.map(t=>t[0]))).size,tr("个地图切片","survey tiles")),badge(fmt(all.reduce((v,[,r])=>v+r.distance,0)/1000,1),tr("累计公里","km flown")));
 set("lang",tr("EN","中文"));set("story",tr("文章","Article"));set("library",tr("航线库","Routes"));set("speeds",tr("速度对比","Speed lab"));set("geo",tr("探索苏黎世三维模型 ↗","Explore the 3D city ↗"));
 $("home").href=$("story").href=tr("index.html","en.html");
 for(const [id,path] of [["library","routes"],["speeds","speeds"],["geo","city"]])$(id).href=path+".html?lang="+lang();
 title("pre",tr("上一趟","Previous flight"));title("next",tr("下一趟","Next flight"));
 title("choice",tr("选择飞行记录","Choose a flight"));title("map",tr("正射影像、已飞轨迹与当时的计划","Orthophoto, executed path and current plan"));
 title("rate",tr("播放速度","Playback rate"));title("pace",tr("目标速度筛选","Target speed filter"));title("result",tr("结果筛选","Outcome filter"));
 set("eventTitle",tr("选择一次规划","Jump to a plan"));
 set("open3d",tr("从这里看三维回放 ↗","Open 3D at this time ↗"));
 set("note",tr("底图为复盘叠加的正射影像。黄线仅画出本次规划的可执行段，端点可能还没到目的地。预览按 2 Hz 采样，额外保留每次切换和末点。回放保留 10 Hz 控制记录与每次地图更新。",
    "The orthophoto is a display layer. The yellow line ends at the current plan’s executable horizon. This preview samples at 2 Hz plus switches and the final point. The 3D replay keeps 10 Hz controls and every map update."));
 set("tableTitle",tr("逐次核对","Individual trials"));set("download",tr("下载当前筛选 · CSV ↓","Download selection · CSV ↓"));
 menus();
}
function names(){
 const r=active();
 const chosen=tab==="d"?(r.group==="road"?"road":"water"):(r.group==="building"?"roof":"junction");
 $("paired").href="changes.html?case="+chosen+"&lang="+lang();
 set("paired",tr("看两次飞行的差异 ↗","Compare two flights ↗"));
 const pack=all.filter(([,row])=>row.prefix===tab);
 const positives=pack.filter(([,row])=>row.group!=="absent"),rejects=pack.filter(([,row])=>row.group==="absent");
 const stats=tr("正例 "+count(positives),"Positive "+count(positives))+(rejects.length?" · "+tr("应停 "+count(rejects),"Stop "+count(rejects)):"");
 let about=tab==="d"?tr("十类任务采用固定起终点，沿路和沿河两类会使用航拍概率先验。","Ten families have fixed endpoints. Road and river routes also use an aerial RGB prior."):
   tab==="f"?tr("这里保留冻结后的原始飞行，包含楼顶漏检和道路误触发。调整后的复飞收录在对照页。","The initial frozen run includes a missed roof and a premature road trigger. Revised runs are on the comparison page."):
   ["n","s","w"].includes(tab)?tr("新区域的三批任务共享八个街区，起点各不相同。使用提高道路确认门槛和扩展屋顶视野后的规则。","Three batches use the same eight outer tiles with distinct launches. The revised rules widen the roof search and raise the road confirmation threshold."):
   tr("这组飞行参与过规则调整。没有指定终点，只给搜索预算和相对转向指令。","This panel helped develop the policy. Each request contains a search budget and turns, with no goal point.");
 set("policy",stats+" · "+about);
 rangeButtons();sorted=all.filter(([,r])=>r.prefix===tab);
 opts("choice",sorted.map(([k,r])=>[k,family(r.group)+" · "+r.case.slice(-2)+" / "+r.speed+" m/s"]),trial);
}
function menusChanged(){
 const list=all.filter(([,r])=>r.prefix===tab);
 const groups=[...new Set(list.map(([,r])=>r.group))];
 const choose=g=>{filter=g; menusChanged()};
 $("families").replaceChildren(...["*",...groups].map(g=>{
    const rows=list.filter(([,r])=>g==="*"||r.group===g);
    const b=click(g==="*"?tr("全组","All"):family(g),()=>choose(g),g===filter);
    b.append(n("b",count(rows)));return b
 }));
 const show=list.filter(([,r])=>(filter==="*"||r.group===filter)&&(pace==="*"||r.speed===+pace)&&(verdict==="*"||Number(r.passed)===+verdict));
 const header=n("tr");
 for(const k of [tr("记录","Trial"),tr("类型","Type"),tr("切片","Tile"),tr("速度","Target"),tr("图像","Input"),tr("航程","Length"),tr("耗时","Time"),
   tr("观察 / 重规划","Scans / replans"),tab==="d"?tr("贴合率","In corridor"):tr("地标偏差","Cue error"),tr("结果","Result"),"3D"])header.append(n("th",k));
 $("headers").replaceChildren(header);$("rows").replaceChildren();
 const csv=[["series","case","tile","task","speed_mps","perturbed","distance_m","time_s","observations","replans","share_20m","cue_error_m","yaw_deg","jerk_mps3","safe","outcome","passed","status","start_xyz_m","end_xyz_m"]];
 for(const [k,r] of show){
   const line=n("tr");if(k===trial)line.className="focus";
   const td=n("td"),jump=click(r.case,()=>{select(k);$("series").scrollIntoView({block:"start",behavior:"instant"})});
   td.append(jump);line.append(td);
   const entry=[family(r.group),r.tile,r.speed+" m/s",r.perturb?tr("扰动","Noise"):tr("原图","Clean"),fmt(r.distance,0)+" m",fmt(r.time)+" s",
     r.observations+" / "+r.plans,tab==="d"?(r.share==null?"–":pc(r.share)):(r.reference==null?"–":fmt(r.reference)+" m")];
   for(const v of entry)line.append(n("td",v));
   const result=n("td",verdictText(r));result.className=r.passed?"pass":"fail";line.append(result);
   const a=n("a",tr("回放 ↗","Replay ↗"));a.href=link(k,0);const cell=n("td");cell.append(a);line.append(cell);$("rows").append(line);
   csv.push([tab,r.case,r.tile,r.group,r.speed,+r.perturb,r.distance,r.time,r.observations,r.plans,r.share??"",r.reference??"",r.yaw,r.jerk,+r.safe,r.group==="absent"?"negative":"positive",+r.passed,r.status,r.start.join(" "),r.end.join(" ")])
 }
 set("count",tr("当前筛选","Selection")+" · "+show.length+tr(" 条 · 通过 "," rows · passed ")+count(show));
 set("reference",tab==="d"?tr("道路与河流任务按里程计，至少 80% 的航程应在参考范围 20 米内。到达终点但中途抄近路会记为未通过。跨区任务用四张相邻的三维切片，地表高度按统一基准换算。",
    "Road and water routes require at least 80% of flown distance within 20 m of the reference corridor. A shortcut can fail despite arrival. Cross-district routes use four adjacent 3D tiles with a common elevation datum."):
    tr("五类正向指令与目标缺席对照分别记分。正向要求地标偏差不超过 10 米，全部转向均通过沿程、方向和持续时间检查，最后到点停稳。对照要求搜完后停下且不触发转向。",
     "Five positive cue families are scored separately from absence controls. Allow 10 m of cue error. Check displacement, direction and alignment time on every turn, then require a stable stop. Controls must finish the survey and stop without a turn."));
 if(csvURL)URL.revokeObjectURL(csvURL);
 csvURL=URL.createObjectURL(new Blob([csv.map(row=>row.join(",")).join("\r\n")+"\r\n"],{type:"text/csv;charset=utf-8"}));
 $("download").href=csvURL;$("download").download="zurich-"+tab+"-"+filter.replace("*","all")+".csv"
}
function link(k,t){return "demos/district.html?trial="+encodeURIComponent(k)+"&lang="+lang()+"&view=seen&at="+t.toFixed(1)+"&paused"}
function reason(v){return cn?({initial:"起飞",frontier:"延伸可飞段",blocked:"前段阻断",deviation:"偏离航迹","new risk":"前方风险","after braking":"制动后续飞",checkpoint:"下一巡检点","turn left":"左转","turn right":"右转","goal visible":"目标可见","new cells":"地图更新","new shortcut":"新捷径",brake:"制动",stop:"停稳"})[v]||v:v}

function explain(r){
 if(r.prefix!=="d"){
   const detector=r.mode.includes("require")?tr("需检测框确认","Box required"):
     r.mode.includes("assist")?tr("检测框辅助","Box assisted"):
     r.mode.includes("corroborated")||r.mode.includes("chart")&&["water","road"].includes(r.order.cue)?tr("航拍概率辅助","Aerial prior"):tr("机载多帧确认","Onboard fusion");
   return tr("无终点坐标 · 沿初始航向最多搜索 "+r.limit+" 米。"+detector+"，同一地块需三个位置重复观测。",
     "No goal coordinates. Search up to "+r.limit+" m on the initial heading. "+detector+" with three observations of the same cell.")+
    (r.scan_speed<r.speed-.01?tr(" 等待触发时按 "+fmt(r.scan_speed,2)+" m/s 留出转弯空间。"," Scan target "+fmt(r.scan_speed,2)+" m/s to leave room for a turn."):"")
 }
 const z=r.z[0]+"–"+r.z[1]+" m";
 const context=({
   low:tr("锁定起飞高度。沿起终点直线有 "+r.obstacles+" 格高障碍，必须从侧面通过。",
     "Hold launch height. Route around "+r.obstacles+" high cells on the direct line."),
   canopy:tr("限制升降，在树冠和楼体间选路。树木概率越高，贴近时的代价越高。",
     "Stay level among trees and buildings. Nearby trees carry a probability-weighted cost."),
   roofs:tr("楼顶上方全高禁飞。起终点直连穿过 "+r.fences+" 格禁区。",
     "No roof overflight at any altitude. The direct line crosses "+r.fences+" restricted cells."),
   double:tr("两处高空也不能穿越的禁区挡在前方。可用高度 "+z+"。",
     "Two full-height exclusion zones block the route. Allowed altitude "+z+"."),
   relief:tr("从 "+fmt(r.start[2],0)+" 米到 "+fmt(r.goal?.[2],0)+" 米，比较斜向爬降、绕行和垂直运动的代价。",
     "Fly from "+fmt(r.start[2],0)+" m to "+fmt(r.goal?.[2],0)+" m. Compare climbing turns, detours and vertical motion."),
   checkpoints:tr("按数字顺序访问 "+r.via.length+" 个检查点，再飞往终点。每次换目标要衔接前一段轨迹。",
     "Visit "+r.via.length+" numbered stops in sequence, then fly to the goal. Each retarget must join the previous trajectory."),
   across:tr("四个街区共用同一坐标系。直线距离 "+fmt(r.direct,0)+" 米，目标速度 "+r.speed+" m/s。",
     "Four districts in one coordinate frame. Direct distance "+fmt(r.direct,0)+" m, target "+r.speed+" m/s."),
   across_blocked:tr("长航段叠加全高禁飞区。直飞将穿过 "+r.fences+" 格禁区。",
     "A cross-district route with full-height restrictions. The direct line crosses "+r.fences+" restricted cells.")
 })[r.group];
 if(r.share!=null){
    const src=r.forecast==="aerial RGB"?tr("航拍 RGB 概率图给出走向，机载观测负责避障。","Aerial RGB probabilities suggest a route. Onboard observations check obstacles."):tr("根据机载观测预估走向。","Onboard observations suggest a route.");
    return src+tr("直飞贴合率 "+pc(r.direct_share)+"，实飞仿真 "+pc(r.share)+"。"," Direct line "+pc(r.direct_share)+" in band, simulation "+pc(r.share)+".")
 }
 return context||""
}
function readout(r){
 set("title",label(r.title));set("status",verdictText(r));$("status").classList.toggle("bad",!r.passed);
 set("code",r.case+"  ·  "+r.speed+" m/s  ·  "+(r.perturb?tr("扰动","Noise"):tr("原图","Clean")));
 set("explanation",explain(r));showProof(r);
 const stamp=r.prefix!=="d"?[tr("地标偏差","Cue error"),r.reference==null?"–":fmt(r.reference),"m"]:r.share!=null?[tr("走廊贴合率","In corridor"),pc(r.share),""]:[tr("终点误差","Goal error"),fmt(r.offset,2),"m"];
 const facts=[[tr("航程","Distance"),fmt(r.distance,0),"m"],[tr("耗时","Duration"),fmt(r.time),"s"],stamp,
  [tr("观测 / 重规划","Scans / replans"),r.observations+" / "+r.plans,""],[tr("累计偏航","Yaw travel"),fmt(r.yaw,0),"°"],[tr("峰值加加速度","Peak jerk"),fmt(r.jerk,2),"m/s³"]];
 $("facts").replaceChildren(...facts.map(([k,v,u])=>{const a=n("div"),b=n("dd",v);b.append(n("small",u?" "+u:""));a.append(n("dt",k),b);return a}));
 set("tile",r.tile+(r.tiles.length>1?" · 4 km²":" · 1 km²"));
 const key=[[tr("已飞","Flown"),""],[tr("当前计划","Current plan"),"plan"]];
 if(r.guide?.length)key.push([tr("走廊参考","Guide"),"guide"]);
 if(r.cue)key.push([tr("确认地标","Cue"),"pin"]);
 $("keys").replaceChildren(...key.map(([v,k])=>{const s=n("span"),i=n("i");i.className=k;s.append(i,v);return s}));
 $("events").replaceChildren(...r.revisions.map(e=>{
    const b=click(fmt(e[0]/10)+" s",()=>seek(e[0]/10),false);
    b.title=reason(e[1])+" · "+e[3]+tr(" 个展开节点"," expanded states");return b
 }));
 current=-1;
}
function showProof(r){
 $("proof").hidden=!r.proof?.length;$("confirm").replaceChildren();
 if(!r.proof?.length)return;
 const [x,y]=r.cue.point;
 set("proofHead",tr("三个视点，同一个 5 米格","Three viewpoints, one 5 m cell")+" · "+fmt(x)+", "+fmt(y)+" m");
 set("proofNote",tr("点击任一帧跳到观测时刻。菱形标出当时测得的柱顶投影。分数来自机载观测，未计入航拍先验。若柱顶在斜视画面外，格子的证据来自其他机载视角。","Select a frame to jump to that observation. The diamond marks the projected measured top. Scores exclude the aerial prior. Cells outside this oblique image receive evidence from the other onboard views."));
 for(const [i,q] of r.proof.entries()){
   const item=click("",()=>seek(q.time),false),screen=n("span"),photo=n("img"),moment=n("i",fmt(q.time)+" s");
   photo.src=q.asset;photo.alt=tr("机载斜视第 ","Oblique frame ")+(i+1);screen.className="shot";screen.append(photo,moment);
   if(q.pixel){const mark=n("b");mark.style.left=q.pixel[0]*100/512+"%";mark.style.top=q.pixel[1]*100/336+"%";screen.append(mark)}
   const hint=n("span",tr("顶高 ","Top ")+fmt(q.height)+" m · "+(q.pixel?tr("镜头偏转 ","Camera yaw ")+fmt(q.angle,0)+"°":tr("画面外","Out of frame")));
   hint.className="caption";
   item.append(screen,n("strong",tr("机载得分 ","Onboard score ")+pc(q.prob)),hint);$("confirm").append(item)
 }
}
function autoPan(list,el){
  if(!el)return;
  const l=list.getBoundingClientRect(),q=el.getBoundingClientRect();
  if(q.left<l.left||q.right>l.right)list.scrollLeft+=q.left+q.width/2-l.left-l.width/2
}
function localTime(a,t){let j=0;while(j+1<a.length&&a[j+1][0]<=t)j++;return j}
function position(r){
 const a=r.steps,t=time*10;
 const j=localTime(a,t),u=a[j],v=a[j+1]||u,f=(t-u[0])/Math.max(1,v[0]-u[0]);
 const delta=(v[4]-u[4])*.001;
 return [u[1]+f*(v[1]-u[1]),u[2]+f*(v[2]-u[2]),(u[3]+f*(v[3]-u[3]))/10,u[4]*.001+f*Math.atan2(Math.sin(delta),Math.cos(delta)),(u[5]+f*(v[5]-u[5]))/10,j]
}
function progressNote(r,i){
 if(r.prefix==="d"){
   const e=r.revisions[i],part=r.via?.length?r.revisions.slice(0,i+1).filter(k=>k[1]==="checkpoint").length:null;
   const start=part!=null?tr("已通过 "+part+"/"+r.via.length+" 个检查点。", "Visited "+part+" of "+r.via.length+" stops. "):"";
   return start+tr("这一段搜索展开 "+(e?.[3]||0)+" 个状态。全程保留旧轨迹再拼接 "+r.joins+" 次，进入 5 米软风险带共 "+fmt(r.band_s)+" 秒。",
       (e?.[3]||0)+" states expanded for this plan. "+r.joins+" joins retained a prefix across the flight. Time in the 5 m soft band was "+fmt(r.band_s)+" s.")
 }
 const legs=r.legs.filter(l=>l.time<=time+.0001);
 if(!legs.length){
    if(time>=r.time-.001&&r.status==="search_exhausted")return tr("扫描结束，未确认地标。飞机减速悬停，未执行条件转向。","Survey complete. The aircraft stopped without a confirmed cue or a turn.");
    const h=r.hits.filter(h=>h[0]<=time*10).at(-1);
    return tr("沿当前航向搜索。同一格的有效观测 "+(h?.[1]||0)+" / 3，等待确认。","Scanning ahead. Valid observations of the same cell "+(h?.[1]||0)+" / 3. Waiting for a lock.")
 }
 const cue=r.cue,leg=legs.at(-1);
 const turn=leg.turn==="left"?tr("左转","left"):tr("右转","right");
 const seen=tr("第 "+fmt(legs[0].time)+" 秒确认，融合得分 "+pc(cue.score)+"。","Locked at "+fmt(legs[0].time)+" s with score "+pc(cue.score)+". ");
 if(time>=r.time-.001)return seen+tr("各段实测沿程 "+legs.map(l=>fmt(l.along_m,0)).join("、")+" 米，最大方向误差 "+fmt(Math.max(...legs.map(l=>l.error_deg)))+"°。",
     "Measured progress "+legs.map(l=>fmt(l.along_m,0)).join(", ")+" m. Largest heading error "+fmt(Math.max(...legs.map(l=>l.error_deg)))+"°.");
 return seen+tr("正在执行第 "+legs.length+" 段，"+turn+"后前进 "+leg.metres+" 米。","Leg "+legs.length+" of "+r.order.legs.length+", "+turn+" then "+leg.metres+" m.")
}
function select(k,at=0){
 if(!exists(k))return;
 trial=k;const r=active();tab=r.prefix;time=Math.min(r.time,Math.max(0,at));slider.max=r.time;
 names();readout(r);menusChanged();
 const points=r.steps.map(v=>[v[1],v[2]]);
 for(const e of r.revisions)points.push(...e[2]);
 points.push(...(r.guide||[]));
 for(const p of [r.goal,r.cue?.point,...(r.via||[])])if(p)points.push([p[0]*10,p[1]*10]);
 const x=points.map(p=>p[0]),y=points.map(p=>p[1]);
 selectedBox=[Math.min(...x),Math.min(...y),Math.max(...x),Math.max(...y)];
 pictures=r.tiles.map(([id,dx,dy])=>{
   const pic=new Image();
   pic.onload=()=>{if(trial===k)draw()};
   pic.src="atlas/"+id+"/ortho.avif";return [pic,dx,dy]
 });
 redrawURL();draw()
}
function redrawURL(){
 const url=new URL(location.href);url.searchParams.set("trial",trial);url.searchParams.set("lang",lang());
 url.searchParams.delete("at");history.replaceState(null,"",url)
}
function board(r,event,at){
 const canvas=$("map"),w=canvas.clientWidth,h=canvas.clientHeight;
 const dpi=Math.min(devicePixelRatio||1,2);
 if(canvas.width!==Math.round(w*dpi)||canvas.height!==Math.round(h*dpi)){
   canvas.width=Math.round(w*dpi);canvas.height=Math.round(h*dpi)
 }
 const c=canvas.getContext("2d");c.setTransform(dpi,0,0,dpi,0,0);
 c.fillStyle="#193540";c.fillRect(0,0,w,h);
 const [a,b,d,e]=selectedBox;
 const s=Math.max(.002,Math.min((w-78)/Math.max(1750,d-a),(h-141)/Math.max(1750,e-b)));
 const x=v=>w/2+(v-(a+d)/2)*s,y=v=>(h-7)/2-(v-(b+e)/2)*s;
 for(const [img,dx,dy] of pictures)if(img.complete&&img.naturalWidth)c.drawImage(img,x(dx*1e4),y((1+dy)*1e4),1e4*s+.1,1e4*s+.1);
 c.fillStyle="#00182752";c.fillRect(0,0,w,h);
 c.lineCap=c.lineJoin="round";c.textAlign="center";c.textBaseline="middle";c.font="bold 12px system-ui";
 if(r.prefix==="d")for(const [west,south,east,north] of r.boxes){
   c.lineWidth=1.5;c.strokeStyle="#ff907d";c.fillStyle="#e3413369";
   c.beginPath();c.rect(x(10*west),y(10*north),10*s*(east-west),10*s*(north-south));c.fill();c.stroke()
 }
 const line=(points,color,m,dash=[])=>{
   if(!points?.length)return;
   c.beginPath();points.forEach(p=>c.lineTo(x(p[0]),y(p[1])));c.setLineDash(dash);
   c.strokeStyle="#061a28ad";c.lineWidth=m+2;c.stroke();
   c.strokeStyle=color;c.lineWidth=m;c.stroke();c.setLineDash([])
 };
 const bubble=(p,txt,color="#fff")=>{
    c.beginPath();c.arc(x(p[0]),y(p[1]),10,0,Math.PI*2);c.fillStyle=color;c.fill();c.strokeStyle="#0c303e";c.lineWidth=1.3;c.stroke();
    c.fillStyle="#0a2834";c.fillText(txt,x(p[0]),y(p[1])+.6)
 };
 if(r.guide?.length)line(r.guide,"#d5baff",2.7,[1,5]);
 if(event?.[2]?.length&&time<r.time)line(event[2],"#ffce78",2.6,[7,5]);
 line(r.steps.slice(0,at[5]+1).map(v=>v.slice(1,3)).concat([at]),"#5dffc4",3.2);
 for(const v of r.revisions){
    if(v[0]>time*10||!v[0])continue;
    const p=r.steps[localTime(r.steps,v[0])];
    c.beginPath();c.arc(x(p[1]),y(p[2]),3.7,0,Math.PI*2);c.fillStyle="#113240";c.fill();c.strokeStyle="#a6ffe0";c.lineWidth=1.5;c.stroke()
 }
 if(r.cue&&r.legs[0].time<=time){
   const p=r.cue.point;
   c.save();c.translate(x(p[0]*10),y(p[1]*10));c.strokeStyle="#ff9e92";c.lineWidth=2;
   c.beginPath();c.arc(0,0,8,0,Math.PI*2);c.moveTo(-12,0);c.lineTo(12,0);c.moveTo(0,-12);c.lineTo(0,12);c.stroke();c.restore()
 }
 bubble(r.steps[0].slice(1),tr("起","S"));
 if(r.goal)bubble([10*r.goal[0],10*r.goal[1]],tr("终","G"),"#ffdc98");
 if(r.via)r.via.forEach((p,i)=>bubble([p[0]*10,p[1]*10],i+1,"#d0c2ff"));
 if(r.legs)for(const [i,v] of r.legs.entries())if(v.time<=time)bubble([10*v.goal[0],10*v.goal[1]],i+1,"#ffdd99");
 c.save();c.translate(x(at[0]),y(at[1]));c.rotate(-at[3]);c.shadowBlur=5;c.shadowColor="#001620";
 c.beginPath();c.moveTo(14,0);c.lineTo(-10,-9);c.lineTo(-6,0);c.lineTo(-10,9);c.closePath();c.fillStyle="white";c.strokeStyle="#082936";c.lineWidth=2.2;c.fill();c.stroke();c.restore()
}
function draw(){
 if(active().proof)for(const [i,q] of active().proof.entries())$("confirm").children[i]?.setAttribute("aria-pressed",String(Math.abs(q.time-time)<.49));
 const r=active(),j=localTime(r.revisions,time*10),ev=r.revisions[j],pos=position(r);
 board(r,ev,pos);
 slider.value=time;set("time",fmt(time)+" / "+fmt(r.time)+" s");
 set("trackInfo",fmt(pos[4])+" m/s · z "+fmt(pos[2],0)+" m");
 set("follow",progressNote(r,j));
 if(j!==current){
   current=j;set("tag",ev?reason(ev[1]):tr("未起飞","Grounded"));
   const a=[...$("events").children];for(const [i,el] of a.entries())el.setAttribute("aria-pressed",i===j);
   autoPan($("events"),a[j])
 }
 $("open3d").href=link(trial,time);
 set("play",playing?tr("暂停","Pause"):time>=r.time?tr("重播","Replay"):tr("播放","Play"))
}
function seek(t){playing=false;time=Math.min(active().time,Math.max(0,t));draw()}
function frame(t){
 if(playing&&last){
   time=Math.min(active().time,time+Math.min(.18,(t-last)/1000)*(+rate.value));
   if(time>=active().time)playing=false;
   draw()
 }
 last=t;requestAnimationFrame(frame)
}
function skip(delta){let j=sorted.findIndex(([k])=>k===trial);select(sorted[(j+delta+sorted.length)%sorted.length][0])}
$("play").onclick=()=>{if(!playing&&time>=active().time)time=0;playing=!playing;draw()};
$("lang").onclick=()=>{cn=!cn;translate();names();readout(active());menusChanged();redrawURL();draw()};
$("choice").onchange=e=>select(e.target.value);
$("pace").onchange=e=>{pace=e.target.value;menusChanged()};
$("result").onchange=e=>{verdict=e.target.value;menusChanged()};
$("pre").onclick=()=>skip(-1);$("next").onclick=()=>skip(1);
slider.oninput=()=>seek(+slider.value);
window.addEventListener("resize",draw);
document.addEventListener("visibilitychange",()=>{last=0});
translate();select(trial,Number(params.get("at"))||0);
document.documentElement.dataset.ready="true";requestAnimationFrame(frame);

