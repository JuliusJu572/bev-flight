"use strict";
const scenes=window.CHANGES,$=id=>document.getElementById(id);
const Q=new URLSearchParams(location.search),accent=["#ffc27d","#6df1c7"];
const origin=window.LIVE||"";
let current=Object.hasOwn(scenes,Q.get("case"))?Q.get("case"):"water",zh=Q.get("lang")!=="en";
let radius=2,layer=null;
let focus=-1,clock=0,maxTime=1,running=false,last=0,active=true,background=null;
const tr=(cn,en)=>zh?cn:en,now=()=>scenes[current],title=g=>g.title[zh?1:0];
const set=(id,v)=>$(id).textContent=v;
const val=(x,n=1)=>x==null?"—":Number(x).toFixed(n),pc=x=>val(x*100)+"%";
const lang=()=>zh?"zh":"en";
const num=(x,n=0)=>Number(x).toLocaleString(zh?"zh-CN":"en",{maximumFractionDigits:n});
const motion=matchMedia("(prefers-reduced-motion: reduce)");
function node(tag,s){
 const el=document.createElement(tag);if(s!==undefined)el.textContent=s;return el
}
function btn(text,fn,on){
 const el=node("button",text);el.type="button";el.onclick=fn;
 if(on!==undefined)el.setAttribute("aria-pressed",String(on));return el
}
function keyName(r){
 return {cells:tr("逐格代价","Cell costs"),connected:tr("连通走廊","Linked path"),baseline:tr("首次","Original"),checked:tr("调整后","Revised"),onboard:tr("仅机载","Onboard"),aided:tr("航拍辅助","Assisted"),oldend:tr("原进场","Original"),newend:tr("近侧进场","Near side")}[r.id]
}
function describe(g){
 const [a,b]=g.planes;
 return ({
  junction:[
   tr("飞机在第 5 秒认错了路。两次转向都执行了，触发格却离参考道路 "+val(a.error)+" m。提高道路的航拍确认门槛后，到第 13 秒才转弯，偏差缩到 "+val(b.error)+" m。",
   "At 5 s, the aircraft turned at a false road. It executed both legs, but the cue was "+val(a.error)+" m from the reference road. Stronger overhead support moved the trigger to 13 s, within "+val(b.error)+" m."),
   tr("同一条指令，两处触发点","One request, two trigger locations"),
   tr("指令要求看到道路后右转飞行 160 m，再左转 130 m。这次复测把道路的航拍概率门槛从 0.40 提至 0.65。每次仍要从至少三个不同位置观测到同一格。菱形标出机载斜视图里的柱顶投影。选「首次」可以查看误触发时的三帧。","The request was to turn right at a road for 160 m, then left for 130 m. The repeat raised the aerial road threshold from 0.40 to 0.65. The same cell still needs observations from three distinct positions. Diamonds mark the measured top in the oblique camera. Select Original to inspect the false confirmation."),
   [5,13,32]],
  roof:[
   tr("原策略飞完 205 m 搜索段仍未确认建筑，减速停下。扩大核对范围后，第 9、10、11 秒在同一格取得了连续证据，然后右转并左转。","The first run stopped after a 205 m scan without confirmation. A wider cross-check found the same roof at 9, 10 and 11 s, then triggered the right and left turns."),
   tr("远处的屋顶如何通过核对","How a distant roof qualified"),
   tr("补充规则检查前方 16–175 m 内的候选格。机载斜视画面必须覆盖该格，同时要求有效测距、邻域支持和航拍概率。第 11 秒，原 BEV 概率仅为 "+pc(b.cue?.base)+"，融合斜视图后为 "+pc(b.cue?.observed)+"，航拍先验为 "+pc(b.cue?.chart)+"。分值是模型估计。","The secondary test covers 16–175 m ahead. It requires an oblique view, a current range, local support and aerial confidence. At 11 s, the BEV score was "+pc(b.cue?.base)+". It rose to "+pc(b.cue?.observed)+" with the oblique camera. The separate aerial estimate was "+pc(b.cue?.chart)+". These scores are model estimates."),
   [9,11,25]],
  water:[
   tr("两次都飞到终点。只看机载局部地图时，飞机切过了河弯。加入航拍 RGB 先验后更贴近河道，飞行时间也增加了 "+val(b.time-a.time)+" 秒。","Both flights arrived. The onboard-only route cut across a bend. An aerial RGB prior kept more of the flight near the water, adding "+val(b.time-a.time)+" seconds."),
   tr("沿河要付出多少绕行代价？","The price of following the bend"),
   tr("先验只影响路径代价，不提供可飞高度。沿河任务要求至少 80% 航程在参考水体周围 20 m 内。航拍辅助让贴合率从 "+pc(a.share)+" 提到 "+pc(b.share)+"。同时航程增加了 "+val(b.distance-a.distance)+" m，累计偏航也变大了。图上的紫色虚线是软引导线。","The prior changes path costs only. It cannot certify a safe altitude. At least 80% of distance must stay within 20 m of reference water. Coverage rose from "+pc(a.share)+" to "+pc(b.share)+", at a cost of "+val(b.distance-a.distance)+" extra metres and more yaw travel. The violet dotted line is a soft guide."),
   [12,34,51]],
  road:[
   tr("眼前的路可能拐走。把可见道路和整片街区的航拍概率连起来，飞机能更早选择支路。这一例里，两次都到达，只有一条满足沿路要求。","A street can turn out of sight. Connecting visible streets with an aerial probability map lets the pilot choose a branch earlier. Both flights arrived, but only one met the road requirement."),
   tr("到达与沿路分别计分","Arrival and road coverage are separate"),
   tr("沿路要求至少 80% 的航程处于参考道路 20 m 范围内。绿色轨迹的贴合率为 "+pc(b.share)+"，橙色为 "+pc(a.share)+"。更服从走廊也会增加弯道和路程。航拍图过时或支路变化时，先验可能误导选路。","At least 80% of travel must be within 20 m of reference streets. The green path reached "+pc(b.share)+" and the orange path "+pc(a.share)+". Adherence adds turns and distance. An out-of-date aerial prior can mislead the planner if a branch has changed."),
   [15,35,65]],
  glare:[
   tr("强光下，两次飞行都到达终点。只按局部格子计价时，靠近水体的航程只有 "+pc(a.share)+"。先把概率较高的相邻格连成一条软引导线后，贴合率达到 "+pc(b.share)+"。","Both runs reached the goal in glare. Pricing cells individually kept "+pc(a.share)+" of travel near water. Linking nearby observations into a soft guide raised this to "+pc(b.share)+"."),
   tr("同一组权重，河弯怎么选？","One network, two ways around the bend"),
   tr("两次都用同一套 Portable FP8 校准权重和 9 m/s 水平限速。飞行时只用机载观测，不读取航片。连通走廊让重规划从 "+a.replans+" 次减少到 "+b.replans+" 次，飞行多花 "+val(b.time-a.time)+" 秒。累计偏航更小，但峰值偏航角速度更高。这是复测一个已知的失败样本。","Both runs used the same Portable FP8-fit weights, a 9 m/s limit and onboard observations alone. Linking the corridor cut replans from "+a.replans+" to "+b.replans+" and added "+val(b.time-a.time)+" seconds. Total yaw fell, although the peak yaw rate rose. This is a repeat of a known failure."),
   [15,42,63]],
  approach:[
   tr("同样规划 "+a.replans+" 次，累计偏航从 "+val(a.yaw,0)+"° 降到 "+val(b.yaw,0)+"°。飞机更早看清终点附近的地物，避免了一次绕行和折返。","With "+a.replans+" plans in each run, cumulative yaw fell from "+val(a.yaw,0)+"° to "+val(b.yaw,0)+"°. An earlier view of the surface near the goal avoided a detour and reversal."),
   tr("怎样接近还没看清的终点","Approaching a partly observed goal"),
   tr("看到目标上方的自由空间时，目标高度本身仍可能被遮挡。新版在已经朝向终点的情况下，允许从近侧先观察，再决定最后一段。任何时刻检测到新的碰撞风险，仍会立即重查。仿真时长缩短 "+val(a.time-b.time)+" 秒。高度固定，全程都要绕开实体。","Seeing clear sky above the goal does not reveal the surface at goal height. When already approaching, the revised pilot can first obtain a near-side view before committing to the final leg. New collision risks still trigger an immediate check. The flight took "+val(a.time-b.time)+" fewer seconds at the same fixed altitude."),
   [39,51,62]]
 })[g.id]
}
function copy(){
 const g=now(),[a,b]=g.planes,[reading,finding,detail,stamps]=describe(g);
 document.documentElement.lang=zh?"zh-CN":"en";
 set("lang",tr("EN","中文"));set("story",tr("文章","Article"));set("logs",tr("飞行日志","Flights"));set("speed",tr("速度对比","Speed lab"));
 $("home").href=$("story").href=origin+(zh?"index.html":"en.html");$("logs").href=origin+"districts.html?lang="+lang();$("speed").href=origin+"speeds.html?lang="+lang();
 set("series","ZÜRICH   /   PAIRED FLIGHTS");set("lead",tr("一次改动，两次飞行","One change, two flights"));
 set("intro",tr("同一地点、起飞状态和任务。两次仿真各自感知和规划，按实际秒数对齐。较早结束的一侧会停在最后位置。","Same location, launch and task. Each run senses and plans independently. The clock is shared and the earlier finisher stays at its final position."));
 $("switch").replaceChildren(...Object.values(scenes).map((r,i)=>{
  const button=btn(title(r),()=>select(r.id),r===g);button.prepend(node("b","0"+(i+1)));return button
 }));
 set("title",title(g));document.title=title(g)+" · BEV Flight";
 set("tile",g.tile+" · "+num(a.speed)+" m/s");
 set("meta",g.case+"  /  "+(g.kind==="approach"?"LARGE":g.kind==="connected"?"PORTABLE FP8-FIT":"LITE")+"  ·  "+tr("仿真","SIM"));
 set("reading",reading);set("finding",finding);set("detail",detail);
 set("note",tr("实线为已飞航迹，虚线为当时的计划。航片只用于展示。页面按 5 Hz 展示位置，完整三维回放保留 10 Hz 控制记录。"+(g.kind==="survey"?"这两个案例用于排查与复测，不计为新的独立测试。":g.kind==="corridor"?"本组沿用第一轮进场策略，单独比较是否启用航拍引导。":""),
 "Solid lines show travel so far. Dashes show the active plan. The background photograph is for display. Position previews use 5 Hz, with 10 Hz controls in the full player. "+(g.kind==="survey"?"These are diagnostic reruns of known failures.":g.kind==="corridor"?"These paired runs both use the first terminal policy, isolating the aerial prior.":"")));
 set("open3d",tr("切到三维回放 ↗","Open 3D replay ↗"));
 $("progress").setAttribute("aria-label",tr("仿真时间","Simulation time"));$("rate").setAttribute("aria-label",tr("播放速度","Playback rate"));
 $("view").setAttribute("aria-label",title(g));$("switch").setAttribute("aria-label",tr("选择任务","Select flight"));
 $("jumps").replaceChildren(...stamps.map(s=>btn("↗ "+s+" s",()=>seek(s))));
 const primary=g.kind==="survey"?[tr("地标误差","Cue error"),r=>r.error==null?tr("未确认","No lock"):val(r.error)+" m"]:(g.kind==="corridor"||g.kind==="connected")?[tr("贴合率","In corridor"),r=>pc(r.share)]:[tr("反向次数","Reversals"),r=>r.changes];
 const table=[
  [tr("设置","Setting"),keyName,"heading"],
  [tr("结果","Outcome"),r=>r.passed?tr("通过","Pass"):tr("未通过","Fail"),"status"],
  primary,[tr("时长","Duration"),r=>val(r.time)+" s"],[tr("航程","Distance"),r=>val(r.distance,0)+" m"],
  [tr("观测 / 规划","Scans / plans"),r=>r.observations+" / "+r.replans],
  [tr("累计偏航","Yaw travel"),r=>val(r.yaw,0)+"°"],
  [tr("舒适代价","Comfort cost"),r=>val(r.comfort,3)]];
 $("runs").replaceChildren(...table.flatMap(([name,fn,cs])=>[node("span",name),...[a,b].map((r,i)=>{
   const s=node("span",fn(r));if(cs){s.className=cs;s.style.color=cs==="status"?(r.passed?accent[1]:accent[0]):accent[i]}return s
 })]));
 $("access").replaceChildren(...g.planes.map((r,i)=>{const link=node("a",keyName(r)+" · 3D ↗");link.href=url(r,0);return link}));
 if(g.audit) $("note").append(tr(" 蓝色格子由飞行结束后的参考标注计算。可以切换范围查看贴合率。表格始终按 20 m 计分，至少 80% 航程在范围内才达标。"," Blue cells come from reference labels after landing. Changing the radius recalculates coverage below the map. The scorecard always requires 80% of travel within 20 m."));
 filters();setBand();play(running)
}
function url(r,t){
 return now().link+"?variant="+r.id+"&lang="+lang()+"&at="+val(Math.min(r.time,t))+"&paused&view=seen"
}
function filters(){
 const g=now(),rs=g.planes;
 $("filters").replaceChildren(...[tr("叠加","Both"),...rs.map(keyName)].map((label,i)=>btn(label,()=>{focus=i-1;filters();draw()},focus===i-1)));
 const legend=rs.map((r,i)=>{
  const el=node("span",keyName(r)),mark=node("i");mark.style.background=accent[i];el.prepend(mark);return el
 });
 legend.push(node("span",tr("↑ 北","↑ North")));$("key").replaceChildren(...legend);
 const q=rs[focus===0?0:1],container=$("frames");
 container.replaceChildren(...q.proof.map((row,i)=>{
  const button=btn("",()=>seek(row.time)),panel=node("span"),image=node("img");
  image.src=row.photo;image.alt=tr("斜视确认画面","Oblique confirmation view")+" "+(i+1);panel.className="shot";
  panel.append(image,node("i",row.time+" s"));
  if(row.position){
    const mark=node("b");mark.style.left=(row.position[0]/512*100)+"%";mark.style.top=(row.position[1]/336*100)+"%";panel.append(mark)
  }
  button.append(panel,node("span",keyName(q)+" · "+tr("机载 ","Onboard ")+pc(row.value)));return button
 }));
 container.hidden=!q.proof.length
}
function setBand(){
 const g=now(),u=g.audit;
 $("ruler").hidden=!u;layer=null;
 if(!u)return;
 set("zoneTitle",u.kind==="water"?tr("评分参考 · 水体","Scoring layer · Water"):tr("评分参考 · 道路","Scoring layer · Roads"));
 $("zones").replaceChildren(...u.thresholds.map((m,i)=>btn(m+" m",()=>{radius=i;$("zoneToggle").checked=true;setBand();draw()},i===radius)));
 $("bandstats").replaceChildren(...g.planes.map((r,i)=>{
    const el=node("span",keyName(r));el.style.color=accent[i];el.append(node("b",pc(r.shares[radius])));return el
 }));
 if(!$("zoneToggle").checked)return;
 const v=atob(u.zones),q=u.grid;
 layer=node("canvas");layer.width=q.width;layer.height=q.height;
 const ctx=layer.getContext("2d"),im=ctx.createImageData(q.width,q.height);
 if(v.length!==im.width*im.height)throw Error("bad reference dimensions");
 for(let i=0;i<v.length;i++){
    const z=v.charCodeAt(i);if(z>radius)continue;
    im.data.set(z===0?[70,180,255,107]:[139,210,255,54],4*i)
 }
 ctx.putImageData(im,0,0)
}
$("zoneToggle").onchange=()=>{setBand();draw()};
function pose(steps,t){
 let lo=0,hi=steps.length-1;
 while(lo<hi-1){const k=(lo+hi)>>1;if(steps[k][0]>t)hi=k;else lo=k}
 const a=steps[lo],b=steps[hi],w=Math.min(1,Math.max(0,(t-a[0])/Math.max(1,b[0]-a[0])));
 const delta=(b[4]-a[4])/1000,angle=a[4]/1000+w*Math.atan2(Math.sin(delta),Math.cos(delta));
 return [a[1]+(b[1]-a[1])*w,a[2]+(b[2]-a[2])*w,angle,lo]
}
function draw(){
 const g=now(),c=$("view"),W=c.clientWidth,H=c.clientHeight;
 if(!W||!H)return;
 const ctx=c.getContext("2d"),res=Math.min(2,window.devicePixelRatio||1);
 if(c.width!==Math.round(W*res)||c.height!==Math.round(H*res)){c.width=Math.round(W*res);c.height=Math.round(H*res)}
 ctx.setTransform(res,0,0,res,0,0);ctx.fillStyle="#102532";ctx.fillRect(0,0,W,H);
 const coords=g.planes.flatMap(r=>r.steps.map(p=>[p[1],p[2]]).concat(r.cue?[[10*r.cue.point[0],10*r.cue.point[1]]]:[]));
 const x=coords.map(v=>v[0]),y=coords.map(v=>v[1]);
 const left=Math.min(...x),right=Math.max(...x),bottom=Math.min(...y),top=Math.max(...y);
 const padTop=W<390?86:63,padBottom=64;
 const fit=Math.min((W-65)/(right-left+300),(H-padTop-padBottom)/(top-bottom+270));
 const scale=Math.max(fit,Math.min(Math.max(W,H)/10000,(W-40)/(right-left+50),(H-66)/(top-bottom+50)));
 // Keep the launch and goal inside the view, then use any remaining
 // margin to avoid showing a void along the edge of a survey tile.
 const bx=Math.min(W-22-scale*right,Math.max(22-scale*left,Math.min(0,Math.max(W-10000*scale,W/2-scale*(left+right)*.5))));
 const by=Math.min(H-43+scale*bottom,Math.max(39+scale*top,Math.max(H,Math.min(10000*scale,(H+padTop-padBottom)*.5+scale*(bottom+top)*.5))));
 const X=z=>bx+scale*z,Y=z=>by-scale*z;
 if(background?.complete&&background.naturalWidth){
  ctx.drawImage(background,X(0),Y(10000),10000*scale,10000*scale);
  ctx.fillStyle="#08233363";ctx.fillRect(0,0,W,H)
 }
 if(layer){
   const g0=g.audit.grid,step=10*g0.cell;
   ctx.save();ctx.imageSmoothingEnabled=false;
   ctx.drawImage(layer,X(10*g0.x0-step/2),Y(10*g0.y0+step*(g0.height-.5)),step*g0.width*scale,step*g0.height*scale);
   ctx.restore()
 }
 function line(arr,col,w,dash=[]){
   if(!arr.length)return;ctx.strokeStyle=col;ctx.lineWidth=w;ctx.lineJoin="round";ctx.lineCap="round";ctx.setLineDash(dash);
   ctx.beginPath();arr.forEach(([u,v],i)=>{if(i===0)ctx.moveTo(X(u),Y(v));else ctx.lineTo(X(u),Y(v))});ctx.stroke();ctx.setLineDash([])
 }
 const t=clock*10;
 if(focus!==0)line(g.planes[1].guide,"#e1c7fe",2.3,[2,6]);
 const aircraft=[];
 const launch=g.planes[0].steps[0],end=g.planes[0].steps.at(-1);
 function waypoint(p,label){
  ctx.save();ctx.translate(X(p[1]),Y(p[2]));ctx.shadowColor="#042337d9";ctx.shadowBlur=7;
  ctx.beginPath();ctx.arc(0,0,8.5,0,2*Math.PI);ctx.fillStyle="#f8ffff";ctx.fill();ctx.fillStyle="#102d38";ctx.textAlign="center";ctx.textBaseline="middle";ctx.font="bold 11px system-ui";ctx.fillText(label,0,.8);ctx.restore()
 }
 g.planes.forEach((r,i)=>{
  if(focus>=0&&focus!==i)return;
  const [x,y,yaw,id]=pose(r.steps,t),time=Math.min(t,10*r.time),empty=time>=10*r.time;
  if(!empty){
   let e=r.events[0];for(const plan of r.events)if(plan[0]<=time)e=plan;
   if(e)line(e[2],accent[i]+"d9",2,[7,5])
  }
  const path=r.steps.slice(0,id+1).map(a=>a.slice(1,3)).concat([[x,y]]);
  line(path,"#072432c5",6.2);line(path,accent[i],3.3);
  for(const at of r.legs){
   if(at>clock)continue;const u=pose(r.steps,at*10);
   ctx.beginPath();ctx.arc(X(u[0]),Y(u[1]),5,0,2*Math.PI);ctx.fillStyle="#08212e";ctx.fill();ctx.lineWidth=2.2;ctx.strokeStyle=accent[i];ctx.stroke()
  }
  if(r.cue&&clock>=r.legs[0]){
   const p=r.cue.point;ctx.save();ctx.translate(X(p[0]*10),Y(p[1]*10));ctx.rotate(Math.PI/4);
   ctx.lineWidth=3;ctx.fillStyle="#092637d9";ctx.fillRect(-5,-5,10,10);ctx.strokeStyle=accent[i];ctx.strokeRect(-5,-5,10,10);ctx.restore()
  }
  aircraft.push([x,y,yaw,empty,i])
 });
 waypoint(launch,tr("起","S"));
 if(g.kind!=="survey")waypoint(end,tr("终","G"));
 for(const [x,y,yaw,empty,i] of aircraft){
  ctx.save();ctx.translate(X(x),Y(y));ctx.rotate(-yaw);
  ctx.shadowColor="#052131";ctx.shadowBlur=7;
  ctx.beginPath();ctx.arc(0,0,empty?8:13,0,Math.PI*2);ctx.fillStyle="#052233d9";ctx.fill();ctx.strokeStyle=accent[i];ctx.lineWidth=1.8;ctx.stroke();
  ctx.fillStyle=accent[i];ctx.shadowBlur=0;
  if(empty){ctx.fillRect(-3,-3,6,6)}
  else{ctx.beginPath();ctx.moveTo(10,0);ctx.lineTo(-6,-7);ctx.lineTo(-3,0);ctx.lineTo(-6,7);ctx.closePath();ctx.fill()}
  ctx.restore()
 }
 const scaleMetres=scale*1000>W*.25?50:100,length=scaleMetres*10*scale;
 if(W>420){
  ctx.save();ctx.translate(W-length-20,H-22);ctx.fillStyle="#ffffff";ctx.shadowColor="#012030";ctx.shadowBlur=4;ctx.fillRect(0,0,length,2);ctx.font="500 12px ui-monospace,monospace";ctx.textAlign="center";ctx.fillText(scaleMetres+" m",length*.5,-6);ctx.restore()
 }
 $("progress").value=clock;set("time",val(clock)+" / "+val(maxTime)+" s");$("open3d").href=url(g.planes[focus===0?0:1],clock)
}
function seek(t){play(false);clock=Math.min(maxTime,Math.max(0,t));draw()}
function play(v){
 running=v;set("play",running?tr("暂停","Pause"):tr("播放","Play"));$("play").setAttribute("aria-pressed",String(running))
}
function select(k){
 current=k;focus=-1;radius=2;
 const g=now();background=new Image();background.onload=draw;
 background.src=g.aerial||"atlas/"+g.tile+"/ortho.avif";
 maxTime=Math.max(...g.planes.map(r=>r.time));$("progress").max=maxTime;
 clock=Math.round(maxTime*.47*10)/10;
 play(!motion.matches);copy();draw()
}
function frame(t){
 if(running&&!document.hidden&&!active){
   const bounds=$("bench").getBoundingClientRect();
   active=bounds.bottom>0&&bounds.top<innerHeight
 }
 if(running&&!document.hidden&&active&&last>0){
   clock+=Math.min((t-last)/1000,.12)*parseFloat($("rate").value);
   if(clock>=maxTime){clock=maxTime;play(false)}draw()
 }
 last=t;requestAnimationFrame(frame)
}
$("play").onclick=()=>{if(clock>=maxTime)clock=0;play(!running);draw()};
$("progress").oninput=e=>seek(+e.target.value);
$("lang").onclick=()=>{zh=!zh;copy();draw()};
window.addEventListener("resize",draw);
window.addEventListener("keydown",e=>{
 if(e.target!==document.body)return;
 if(e.key===" "){e.preventDefault();$("play").click()}
 if(e.key==="ArrowLeft")seek(clock-1);
 if(e.key==="ArrowRight")seek(clock+1)
});
if("IntersectionObserver" in window)new IntersectionObserver(r=>{active=r[r.length-1].isIntersecting}).observe($("bench"));
select(current);if(Q.has("at"))seek(Number(Q.get("at"))||0);requestAnimationFrame(frame);
