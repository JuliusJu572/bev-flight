"use strict";
const C=window.BOX_INDEX, trials=Object.keys(C), loaded=window.BOX_SURVEYS={}, $=id=>document.getElementById(id);
const params=new URLSearchParams(location.search);
let zh=params.get("lang")!=="en", trial=[params.get("trial"),"tree-06",trials[0]].find(k=>Object.hasOwn(C,k));
let flight=null, images=[], ground,clock=0,stamp=0,playing=false,chosen=null,current=-1, scale;
const tr=(cn,en)=>zh?cn:en, row=()=>C[trial], pick=r=>r.title[zh?1:0];
const lang=()=>tr("zh","en"), txt=(id,v)=>$(id).textContent=v;
const fmt=(v,n=1)=>v==null?"—":Number(v).toFixed(n);
const label=(id,text)=>{$(id).setAttribute("aria-label",text);$(id).title=text};
function el(tag,text){const x=document.createElement(tag);if(text!=null)x.textContent=text;return x}
function btn(label,fn){const b=el("button",label);b.type="button";b.onclick=fn;return b}
function status(r){return r.passed?tr("通过","Passed"):r.recognized?tr("未通过","Failed"):tr("未确认","No confirmation")}
function setLang(){
 document.documentElement.lang=tr("zh-CN","en");txt("lang",tr("EN","中文"));
 const title=tr("从检测框到航迹","From a detection to a turn");
 txt("title",title);document.title=title+" · BEV Flight";
 txt("intro",tr("机上只收到搜索方向、距离上限和转向指令。把相机画面里的检测框与机载地图对齐，同一格要经三个不同位置确认，才允许触发转向。",
 "The aircraft starts with a heading, a scan budget and a relative instruction. A box has to line up with the onboard map. The same cell must pass visual checks from three positions before a turn."));
 txt("total",trials.filter(k=>C[k].passed).length+" / "+trials.length);
 txt("label",tr("严格要求检测框的指令通过","orders passed with a box required"));
 txt("story",tr("文章","Article"));txt("log",tr("飞行日志","Flight log"));txt("words",tr("词汇测试","Word tests"));
 $("home").href=$("story").href=tr("index.html","en.html");
 $("log").href=$("back").href="districts.html?lang="+lang();$("words").href="targets.html?lang="+lang();
 txt("back",tr("查看另一组地标与走廊任务 ↗","Browse other routes and landmarks ↗"));
 label("prev",tr("上一趟","Previous flight"));label("next",tr("下一趟","Next flight"));label("pick",tr("飞行编号","Flight ID"));
 label("slider",tr("飞行时间","Flight time"));label("rate",tr("播放速度","Playback speed"));
 label("rgb",tr("斜视画面与真实检测框，点击任一投影点查看网格","Oblique camera with recorded detections. Select a dot to inspect a cell."));
 label("ground",tr("飞行航迹及检测点在地面的投影","Flown route and reprojected detections"));
 txt("cam",tr("机载斜视","OBLIQUE RGB"));txt("map",tr("航迹 · 正北朝上","TRACK · NORTH UP"));
 txt("key0",tr("原始框","Raw box"));txt("key1",tr("投影命中","Box intersection"));txt("key2",tr("选中格","Selected cell"));
 txt("verification",tr("哪一格支持了判断","Which cell had support?"));txt("mission",tr("指令执行记录","Flight outcome"));
 txt("inventory",tr("逐趟核对","Check every survey"));
 txt("method",tr("同一帧的整图和四个重叠裁片共用一次投票。检测框按覆盖面积降权，重叠框取最大值。严格模式要求投票窗口内至少一次检测框命中同一格。地图只用作复盘底图。表中的定位误差在飞完以后，用公开地图中的同类轮廓计算。",
 "Full frames and four overlapping crops share a single vote per timestamp. Larger boxes receive less weight. Overlaps take the maximum. Strict mode requires a box on the same cell at least once during the vote window. The orthophoto is for review. After the flight, localization is scored against the nearest matching footprint in the public labels."));
 $("thead").replaceChildren(...(zh?["飞行编号","巡航","相机帧","确认时刻","误差","实飞距离","结果"]:["Flight","Target","Frames","Trigger","Error","Flown","Outcome"]).map(t=>el("th",t)));
 $("tbody").replaceChildren(...trials.map(k=>{
   const r=C[k],line=el("tr");line.dataset.trial=k;const entry=el("td");
   entry.append(btn(k,()=>{openTrial(k);$("pick").scrollIntoView({block:"center"})}));line.append(entry);
   for(const value of [r.speed+" m/s",r.n,r.trigger==null?"—":fmt(r.trigger)+" s",r.gap==null?"—":fmt(r.gap)+" m",fmt(r.distance,0)+" m",status(r)])line.append(el("td",value));
   line.lastChild.className=r.passed?"good":"miss";return line;
 }));
}
function heading(){
 const r=row();$("pick").value=trial;txt("order",pick(r));txt("verdict",status(r)+" · "+r.speed+" m/s");$("verdict").dataset.pass=String(r.passed);
 txt("region",r.tile+"  ·  ©swisstopo");txt("parsing",r.words.join(" / "));
 for(const t of $("tbody").children)t.classList.toggle("active",t.dataset.trial===trial);
 const u=new URL(location.href);u.searchParams.set("trial",trial);u.searchParams.set("lang",lang());
 u.searchParams.delete("at");history.replaceState(null,"",u);
 if(!flight)return;
 const actions=flight.legs.map(q=>(q.turn==="right"?tr("右转","Right"):tr("左转","Left"))+" "+fmt(q.along_m,0)+" m").join(zh?"，":" · ");
 txt("result",(r.trigger==null?tr("在搜索距离内没有确认目标，飞机停车。","Scan exhausted without confirmation. The aircraft stopped."):
   tr("第 "+fmt(r.trigger)+" 秒首次触发，实际前向位移为"+actions+"。","Triggered at "+fmt(r.trigger)+" s. Measured progress along each new axis was "+actions+". "))+
   tr("全程 "+fmt(r.distance,0)+" 米，重规划 "+r.replans+" 次。","Travelled "+fmt(r.distance,0)+" m with "+r.replans+" replans. ")+
   (r.gap==null?"":tr("触发格距最近同类轮廓 "+fmt(r.gap)+" 米。","The cue cell was "+fmt(r.gap)+" m from the nearest same-class footprint.")));
 const skips=[btn(tr("起飞","Launch"),()=>seek(0))];
 if(r.best!=null)skips.push(btn(tr("框证据","Box evidence"),()=>seek(flight.views[r.best].time)));
 for(const [i,x] of flight.legs.entries())skips.push(btn((x.turn==="right"?"↱ ":"↰ ")+fmt(x.time)+" s",()=>seek(x.time)));
 skips.push(btn(tr("末帧","End"),()=>seek(r.time)));$("events").replaceChildren(...skips);
}
function fail(){txt("loading",tr("无法读取该趟记录。请检查数据包是否完整。","Could not read this survey. Check the data files."))}
function openTrial(k,first=false){
 trial=k;playing=false;flight=null;images=[];chosen=null;current=-1;heading();
 txt("loading",tr("读取画面…","Loading frames…"));
 const activate=()=>{
  if(k!==trial)return;
  flight=loaded[k];const r=row();ground=new Image();ground.onload=draw;ground.onerror=fail;
  ground.src="atlas/"+r.tile+"/ortho.avif";
  images=flight.views.map(f=>{const img=new Image();img.onload=draw;img.onerror=fail;img.src="data:image/jpeg;base64,"+f.photo;return img});
  const points=[...flight.path.map(a=>a.slice(1,3)),...flight.views.flatMap(f=>f.cells.map(c=>c.slice(0,2)))];
  const axis=i=>{const t=points.map(q=>q[i]);return [Math.min(...t),Math.max(...t)]};
  const [l,b]=axis(0),[s,n]=axis(1);scale=[(l+b)/2,(s+n)/2,Math.min(1.7,438/Math.max(b-l,1),269/Math.max(n-s,1))];
  $("slider").max=r.time;clock=first&&params.has("at")?Math.max(0,Math.min(r.time,Number(params.get("at"))||0)):flight.views[r.best??0].time;
  txt("loading","");heading();play(false);draw();
 };
 if(loaded[k])activate();
 else{const script=el("script");script.src="boxes/"+k+".js";script.onload=()=>{script.remove();activate()};script.onerror=fail;document.head.append(script)}
}
function play(value){playing=value;stamp=0;txt("play",value?tr("暂停","Pause"):tr("播放","Play"))}
function seek(t){play(false);clock=t;chosen=null;current=-1;draw()}
function canvas(id){
 const c=$(id).getContext("2d");c.setTransform(2,0,0,2,0,0);
 c.fillStyle="#173849";c.fillRect(0,0,512,336);c.lineCap="round";c.lineJoin="round";return c
}
function pin(c,x,y,color="#52ffc3"){
 c.save();c.translate(x,y);c.rotate(Math.PI/4);c.strokeStyle="#031d29";c.lineWidth=5;c.strokeRect(-5,-5,10,10);
 c.strokeStyle=color;c.lineWidth=2.5;c.strokeRect(-5,-5,10,10);c.restore()
}
function draw(){
 if(!flight)return;
 const views=flight.views,r=row();
 let idx=views.findIndex(f=>f.time>clock+1e-5);idx=idx<0?views.length-1:Math.max(0,idx-1);
 const f=views[idx],photo=images[idx];
 const frameEnded=clock>=f.time+1&&idx===views.length-1;
 if(idx!==current){
   current=idx;chosen=null;
   if(flight.cue&&r.best===idx)chosen=f.cells.find(a=>a[0]===flight.cue.point[0]&&a[1]===flight.cue.point[1]);
   if(!chosen&&f.candidate)chosen=f.cells.find(a=>a[0]===f.candidate.point[0]&&a[1]===f.candidate.point[1]);
   if(!chosen&&f.cells.length)chosen=f.cells.reduce((a,b)=>a[5]>b[5]?a:b);
 }
 const photoLayer=canvas("rgb");
 if(photo?.naturalWidth)photoLayer.drawImage(photo,0,0,512,336);
 const c=canvas("ground"),[cx,cy,z]=scale,X=x=>256+(x-cx)*z,Y=y=>168-(y-cy)*z;
 if(ground?.naturalWidth)c.drawImage(ground,X(0),Y(1000),z*1000,z*1000);
 c.fillStyle="#041d2f48";c.fillRect(0,0,512,336);
 for(const [q,x,y,a,b] of f.boxes){
   photoLayer.lineWidth=1.55;photoLayer.strokeStyle="#ffcb77";photoLayer.strokeRect(x,y,a-x,b-y);
   const ty=Math.max(13,y),tx=Math.min(x,465);
   photoLayer.fillStyle="#062736df";photoLayer.fillRect(tx,ty-13,43,14);
   photoLayer.fillStyle="#ffdc9f";photoLayer.font="600 11px monospace";photoLayer.fillText(fmt(q,3),tx+4,ty-2);
 }
 for(const a of f.cells){
   const [x,y,,u,v]=a;
   for(const [context,px,py] of [[photoLayer,u,v],[c,X(x),Y(y)]]){
     context.beginPath();context.arc(px,py,1.7,0,2*Math.PI);context.fillStyle="#b6e3ffde";context.fill();
     context.lineWidth=.5;context.strokeStyle="#003955";context.stroke()
   }
 }
 const seq=flight.path;let hi=seq.findIndex(a=>a[0]>clock);if(hi<0)hi=seq.length-1;hi=Math.max(1,hi);
 const last=seq[hi-1],next=seq[hi],ratio=(clock-last[0])/(next[0]-last[0]),linear=i=>last[i]+(next[i]-last[i])*ratio;
 const px=X(linear(1)),py=Y(linear(2)),yaw=last[4]+ratio*Math.atan2(Math.sin(next[4]-last[4]),Math.cos(next[4]-last[4]));
 c.beginPath();c.moveTo(X(seq[0][1]),Y(seq[0][2]));
 for(const p of seq.slice(1,hi))c.lineTo(X(p[1]),Y(p[2]));c.lineTo(px,py);
 c.strokeStyle="#061e2dd4";c.lineWidth=6;c.stroke();c.strokeStyle="#60fac7";c.lineWidth=3;c.stroke();
 for(const [j,leg] of flight.legs.entries())if(leg.time<=clock){
   const a=X(leg.origin[0]),b=Y(leg.origin[1]);c.beginPath();c.arc(a,b,10,0,Math.PI*2);c.fillStyle="#ffdb94";c.fill();
   c.fillStyle="#123039";c.font="bold 12px monospace";c.fillText(leg.turn==="right"?"R":"L",a-4,b+4);
 }
 if(chosen){pin(photoLayer,chosen[3],chosen[4]);pin(c,X(chosen[0]),Y(chosen[1]))}
 if(flight.cue&&clock>=r.trigger)pin(c,X(flight.cue.point[0]),Y(flight.cue.point[1]),"#fff4ac");
 c.save();c.translate(px,py);c.rotate(-yaw);c.beginPath();c.moveTo(12,0);c.lineTo(-8,-8);c.lineTo(-4,0);c.lineTo(-8,8);c.closePath();
 c.strokeStyle="#062533";c.lineWidth=4;c.stroke();c.fillStyle="#fff";c.fill();c.restore();
 c.fillStyle="#081f30e5";c.fillRect(12,302,Math.max(58,50*z+18),25);c.fillStyle="#f3faff";c.font="11px monospace";c.fillText("50 m",21,316);c.fillRect(21,320,z*50,1.8);
 $("slider").value=clock;txt("time",fmt(clock)+" / "+fmt(r.time)+" s");
 txt("moment",(frameEnded?tr("末次观测","HELD FRAME"):tr("观测","FRAME"))+" "+fmt(f.time)+" s · "+f.boxes.length+tr(" 框"," boxes"));
 txt("vote",f.voted?tr("当帧最多有效票","Best support in frame")+" "+f.hits+"/3":tr("未移动满 3 m，此帧不计票","Less than 3 m since last vote · skipped"));document.querySelectorAll("#lights i").forEach((e,i)=>e.classList.toggle("lit",i<f.hits));
 const selected=chosen&&flight.cue&&chosen[0]===flight.cue.point[0]&&chosen[1]===flight.cue.point[1]&&r.best===idx;
 txt("detail",selected?tr("这次投影为最终触发格提供了窗口内最强的框证据。","This view supplied the strongest weighted box for the eventual trigger cell."):chosen?
 tr("查看当前投影。点击画面中的蓝点，可对照它在地图中的位置。","Inspect a blue dot to locate its measured column on the map."):
 tr("当前没有有效的框与网格交点。","No qualifying box intersection in this view."));
 const fields=chosen?[[tr("局部坐标 X","Local X"),fmt(chosen[0])+" m"],[tr("局部坐标 Y","Local Y"),fmt(chosen[1])+" m"],[tr("顶高","Top Z"),fmt(chosen[2])+" m"],[tr("框权重","Box weight"),fmt(chosen[5],3)],[tr("融合得分","Fused score"),fmt(chosen[6],3)],[tr("此格票数","Cell votes"),chosen[7]+" / 3"]]:[];
 const code=idx+"|"+String(chosen)+"|"+lang();
 if($("numbers").dataset.code!==code){$("numbers").dataset.code=code;$("numbers").replaceChildren(...fields.map(([k,v])=>{const a=el("div");a.append(el("dt",k),el("dd",v));return a}))}
 txt("reads",tr("切片原点为西南角。框权重为检测分数乘以未覆盖画面比例的平方，不能单独确认地标。","Coordinates start at the southwest tile corner. Box weight is the score times the square of the uncovered image fraction. It cannot trigger a turn on its own."));
}
$("rgb").onclick=e=>{
 if(!flight)return;
 const rect=$("rgb").getBoundingClientRect(),x=512*(e.clientX-rect.left)/rect.width,y=336*(e.clientY-rect.top)/rect.height;
 let best=17;for(const a of flight.views[current].cells){const d=Math.hypot(x-a[3],y-a[4]);if(d<best){best=d;chosen=a}}
 play(false);draw()
};
$("lang").onclick=()=>{zh=!zh;setLang();heading();play(playing);draw()};
$("slider").oninput=()=>seek(Number($("slider").value));
$("play").onclick=()=>{if(!flight)return;if(clock>=row().time)clock=0;play(!playing)};
$("pick").replaceChildren(...trials.map(k=>new Option(k,k)));$("pick").onchange=()=>openTrial($("pick").value);
for(const [id,d] of [["prev",-1],["next",1]])$(id).onclick=()=>openTrial(trials[(trials.indexOf(trial)+trials.length+d)%trials.length]);
function tick(t){
 if(playing&&flight){
  if(stamp)clock=Math.min(row().time,clock+Math.min(.1,(t-stamp)*.001)*parseFloat($("rate").value));
  stamp=t;if(clock>=row().time)play(false);draw();
 }
 requestAnimationFrame(tick)
}
setLang();openTrial(trial,true);requestAnimationFrame(tick);
