"use strict";
(() => {
const $=id=>document.getElementById(id);
const set=(id,value)=>$(id).textContent=value;
const doc=window.missions, params=new URLSearchParams(location.search);
const liveSite=location.protocol==="file:"||window.archive?"https://juliusju572.github.io/bev-flight/":"../";
const panels=Object.keys(doc.panels);
const choose=(list,id,defaultId)=>list.includes(id)?id:defaultId;
let zh=params.get("lang")!=="en";
const t=(cn,en)=>zh?cn:en;
const digits=(v,n=1)=>v==null||!isFinite(v)?"—":Number(v).toFixed(n);
const pct=(x,n=1)=>x==null?"—":digits(100*x,n)+"%";
const pad=n=>String(n).padStart(2,"0");
const allKeys=()=>Object.keys(items);
const families=()=>[...new Set(Object.values(items).map(q=>q.group))];
const names=()=>({
  low:t("定高穿街","Level flight"),canopy:t("林间定高","Canopy"),
  double:t("绕开双禁区","Two fences"),roofs:t("禁止飞越楼顶","No roof overflight"),
  relief:t("起伏地形","Terrain"),checkpoints:t("顺序巡检","Ordered stops"),
  road:t("沿道路","Road"),river:t("沿河","River"),
  across:t("跨街区","Cross-district"),across_blocked:t("跨区绕禁区","Cross + fences"),
  road_box:t("沿路绕禁区","Road + fence"),river_box:t("沿河绕禁区","River + fence"),
  low_gate:t("定高绕禁区","Level + fence"),terraces:t("巡检与禁区","Patrol + fence"),
  ridge_gate:t("山脊与禁区","Ridge + fences")
});
const labels=()=>({
  reference:split==="review"?t("航向代价","Heading cost"):t("局部规划","Local only"),
  survey:split==="review"?t("巡测高程","Survey relief"):t("巡测引导","Survey guide"),
  passage:t("长曲线短放行","Short releases"),brake:t("起步停车保护","Start guard"),
  detour:t("定高绕行","Level detour"),elastic:t("约束平滑","Bend smoothing"),
  sightline:t("按视距调速","Sight distance"),link:t("走廊复核","Corridor check"),
  connected:t("绕行距离","Path distance"),arrival:t("悬停余量","Hover reserve")
});
function explain(s){
 const desc={
 reference: split==="review"?t("沿路和沿河使用先前巡测的语义概率。这个早期对照会尝试所有起点。","Road and river costs use an earlier patrol. This historical arm attempts every launch."):t("只看机载局部观测，使用相同的起飞检查。","Use onboard observations and the same preflight check."),
 survey:split==="review"?t("加入前一趟巡测的表面高程并检查起点可行性。","Use surface heights from an earlier patrol and screen the initial state."):t("独立片区的预定主实验。巡测引导规划，用在线观测复核。","Registered primary in the new area. Use survey guidance with onboard checks."),
 passage:t("在长参考曲线上每秒复查短航段和备选停车。复查通过即可沿用。","Recheck the next short segment and a stop each second. Keep the curve if both pass."),
 brake:t("第一段无法放行时检查是否有可执行的停车方案。","Test a braking trajectory if the first release fails."),
 detour:t("初次规划没有合适的定高曲线时查找可绕行的路径。","Try a level route around obstructions if the first proposal fails."),
 elastic:t("约束相邻控制点偏移，降低弯曲代价，再验证曲线与停车段。","Reduce bending within bounded knot offsets. Check the resulting curve and stop again."),
 sightline:t("高速档看不清前方时，可在已有曲线上减速，并复查停车。","Slow on the same path under short visibility at high speed. Recheck braking."),
 link:t("走廊证据偏弱才重算，比较总偏离代价和新增路程。","Compare a second route only with weak corridor evidence. Check the extra length and total deficit."),
 connected:t("定高绕行时，以到终点的可达路径长度给局部候选排序。","On a level detour, rank local proposals by connected distance to the goal."),
 arrival:t("悬停点恰好在高度边界时，向可飞区内留出最多 10 厘米跟踪余量，再检查整条曲线。到点判据不变。","For a hover at a height limit, leave up to 10 cm for tracking and recheck the entire curve. Keep the original arrival test.")
 };
 return desc[s];
}
const reasons=()=>({pass:t("通过","Pass"),declined:t("起飞前拒绝","Declined"),contact:t("发生接触","Contact"),exclusion:t("触及禁区","Fence breach"),airspeed:t("超速","Speed limit"),discontinuous:t("接续异常","Seam jump"),unsafe:t("约束未通过","Limits"),corridor:t("走廊不足","Off corridor"),condition:t("未完成要求","Condition"),timeout:t("超时","Timed out"),"continuous-outside":t("连续轨迹未通过","Continuous miss"),"continuous-uncertain":t("连续轨迹存疑","Uncertain"),blocked:t("被阻挡","Blocked"),stopped:t("停车","Stopped"),no_path:t("未找到路径","No path")});
const col=["#ffbb63","#65e7d2"];
let split=choose(panels,params.get("panel"),panels[0]),items=doc.panels[split];
let stages=doc.stages[split];
let key=choose(allKeys(),params.get("case"),items["road-24"]?"road-24":allKeys()[0]);
let a=choose(stages,params.get("a"),stages.includes("passage")?"passage":stages[0]);
let b=choose(stages,params.get("b"),stages.at(-1));
let layer=choose(["rgb","prob","truth"],params.get("layer"),"rgb");
let scope="all",metric=4,color="delta",fit=true,job=0,frame=0,when=0,playing=false;
let current=null,backdrop=null,curve=null;
const store=new Map();
const item=()=>items[key];
const run=(q,m)=>q.runs[q.origins[m]]||null;
const result=r=>r?r.outcome:"declined";
const desc=r=>reasons()[result(r)]||result(r);
const passed=r=>result(r)==="pass";
const units=()=>[t("东向","Easting")+" · m",t("北向","Northing")+" · m",t("高度","Altitude")+" · m",t("偏航","Yaw")+" · °",t("水平速度","Ground speed")+" · m/s",t("升降速度","Vertical speed")+" · m/s",t("加速度","Acceleration")+" · m/s²",t("加加速度","Jerk")+" · m/s³",t("前向速度","Forward speed")+" · m/s",t("横向速度","Lateral speed")+" · m/s",t("前向加速度","Forward accel.")+" · m/s²",t("横向加速度","Lateral accel.")+" · m/s²",t("垂直加速度","Vertical accel.")+" · m/s²",t("前向加加速度","Forward jerk")+" · m/s³",t("横向加加速度","Lateral jerk")+" · m/s³",t("垂直加加速度","Vertical jerk")+" · m/s³",t("瞬时舒适度代价","Comfort cost")];
function option(id,list,v){
 const select=$(id);
 select.replaceChildren(...list.map(([k,label])=>new Option(label,k)));
 select.value=String(v);
}
function seg(id,list,val,fn){
 const parent=$(id);
 parent.replaceChildren();
 for(const [code,title] of list){
  const b=document.createElement("button");b.type="button";b.textContent=title;
  b.setAttribute("aria-pressed",String(code===val));b.onclick=()=>fn(code);parent.append(b);
 }
}
function values(keys,dict){return keys.map(k=>[k,dict[k]])}
function setCase(){
 const g=item().group;
 option("family",values(families(),names()),g);
 option("case",allKeys().filter(k=>items[k].group===g).map(k=>[k,"№ "+k.slice(-2)]),key);
 option("left",values(stages,labels()),a);option("right",values(stages,labels()),b);
 option("scope",[["all",t("全部任务","All families")],...values(families(),names()),...[8,12,20].map(k=>["v"+k,k+" m/s"]),["perturbed",t("有扰动","Perturbed")]],scope);
}
function layers(){
 seg("layers",[["rgb",t("巡测","Survey")],["prob",t("先验","Prior")],["truth",t("事后核对","Audit")]],layer,k=>{layer=k;backdrop=null;layers();render();sync()});
 set("focus",fit?t("全图","Full tile"):t("跟航线","Fit route"));
 $("focus").setAttribute("aria-pressed",String(!fit));
 const wet=item().group.startsWith("river");
 set("legend",[
  layer==="rgb"?t("背景为先前巡测拼图。","Earlier survey mosaic."):
  layer==="prob"?t((split==="review"?"Relief":"Context")+" 先验，蓝色越亮，"+(wet?"水面":"道路")+"概率越高。并非所有策略都使用它。",(split==="review"?"Relief":"Context")+" prior. Blue increases with "+(wet?"water":"road")+" probability. Only some policies use it."):
  item().follow?t("蓝色为事后核对的"+(wet?"水面。":"道路。"),"Blue shows the "+(wet?"water":"road")+" reference for scoring."):t("暖灰为屋顶，绿色为树冠，均在飞行后核对。","Warm grey shows roofs and green shows trees in the audit."),
  t("红色为禁区，圆点为起点，方框为终点。","Red marks exclusions. Circle for start, square for goal.")
 ].join(" "));
}
function text(){
 document.documentElement.lang=zh?"zh-CN":"en";
 document.title=t("苏黎世航线对照","Zürich mission ledger")+" · BEV Flight";
 set("lang",zh?"English":"中文");
 $("home").href=liveSite+(zh?"":"en.html");
 $("paper").href=$("home").href;
 set("titleBar",t("航线实验室","Route lab"));set("paper",t("返回博客 ↗","Read the article ↗"));
 set("tag","Zürich · 2.5D BEV  /  10 Hz");
 set("title",t("同一起点，逐次对照","Same launch, different decisions"));
 set("lead",(split==="review"?t("复测区可以回看十种策略的迭代。","The review set traces the progression of ten policies."):t("新片区只比较局部规划与巡测引导，两者都有完整的任务记录。","The new districts compare local planning and survey guidance on the complete set of requests."))+" "+t("虚线是后续仿真轨迹，时间轴上的短线是实际改线时刻。","Dashed lines show the rest of each simulated flight. Ticks above the trace mark replans."));
 seg("regions",panels.map(k=>[k,(k==="review"?t("复测区","Review"):t("新片区","Transfer"))+"  ·  "+Object.keys(doc.panels[k]).length]),split,k=>{
  if(split===k)return;
  split=k;items=doc.panels[k];stages=doc.stages[k];
  a=stages.includes("passage")?"passage":stages[0];b=stages.at(-1);
  scope="all";key=choose(allKeys(),key,allKeys()[0]);text();openCase(0)
 });
 $("sandbox").hidden=!doc.preview;
 set("sandbox",t("开发预览，仅显示已核对的部分策略。","Development preview with a subset of verified policies."));
 set("caseLabel",t("任务","Task"));set("jump",t("全部航线 ↓","All routes ↓"));
 set("request",t("任务 JSON","Task JSON"));set("csv",t("轨迹 CSV","Tracks CSV"));set("link",t("复制链接","Copy link"));
 set("3d",t("三维案例 ↗","3D case ↗"));
 set("moreTitle",t("查看机体约束、规划记录和拼接误差","Motion limits, revisions and seam errors"));
 set("matrixTitle",t("每次飞行都算数","Every request counts"));
 set("download",t("结果 CSV","Scores CSV"));
 set("effTitle",t("同一批飞行，发生了哪些变化","What changed on matched routes"));
 set("all",t("各阶段的成绩与决策规则","Scores and decision rules at each stage"));
 for(const [id,cn,en] of [["family","任务类型","Family"],["case","组内编号","Case"],["back","上一条","Previous"],["next","下一条","Next"],["left","策略 A","Policy A"],["right","策略 B","Policy B"],["colorBy","结果着色","Cell color"],["metric","曲线","Signal"],["scope","统计范围","Comparison group"],["scrub","仿真时刻","Simulated time"],["rate","回放倍速","Replay speed"],["map","轨迹图","Paths"],["graph","飞行状态图","Telemetry chart"]])$(id).setAttribute("aria-label",t(cn,en));
 option("metric",[4,5,2,3,6,7,8,9,10,11,12,13,14,15,16].map(i=>[i,units()[i]]),metric);
 option("colorBy",[["delta",t("对比 A 与 B","Compare A and B")],["a",t("仅看 A","A outcomes")],["b",t("仅看 B","B outcomes")],["turn",t("B 的改线次数","B replans")]],color);
 setCase();layers();syncPlay();
 $("credit").innerHTML=t("苏黎世静态三维仿真，底图和影像 ©swisstopo。","Static 3D simulation in Zürich. Maps and imagery ©swisstopo. ")+
 t("使用完整日志计分。图中位置取到 0.1 m，速度取到 0.01 m/s。高度相对于街区局部基准。","Scoring uses the full logs. Plots round position to 0.1 m and speed to 0.01 m/s. Elevation uses the local tile datum.")+
 ' <a href="https://github.com/JuliusJu572/bev-flight/tree/v0.2.0/reports/missions">'+t("汇总与原始记录索引 ↗","Results and provenance ↗")+'</a>';
}
function query(){
 return new URLSearchParams({lang:zh?"zh":"en",panel:split,case:key,a,b,layer,at:digits(frame/10,1)})
}
function sync(){
 if(location.protocol!=="file:")history.replaceState({}, "", "?"+query()+location.hash);
}
async function read(id){
 if(window.archive)return window.archive[id];
 if(store.has(id))return store.get(id);
 const p=fetch(id+".json").then(r=>{if(!r.ok)throw Error(r.status+" · "+id);return r.json()});
 store.set(id,p);
 if(store.size>13)store.delete(store.keys().next().value);
 try{return await p}catch(e){store.delete(id);throw e}
}
async function zip(s){
 const bytes=Uint8Array.from(atob(s),c=>c.charCodeAt(0));
 const body=new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
 return await new Response(body).arrayBuffer()
}
async function tile([k,x,y]){
 const raw=await read(k);
 const image=new Image();image.src=raw.rgb;
 const [buf]=await Promise.all([zip(raw.cells),image.decode()]);
 if(buf.byteLength!==120000)throw Error("tile "+k);
 return {x,y,image,cells:new Uint8Array(buf)}
}
async function flight(row,data){
 if(!row)return null;
 const f=data[row.path],bytes=new Int16Array(await zip(f.deltas));
 if(bytes.length!==doc.scale.length*f.n)throw Error("flight "+row.file);
 const channels=doc.scale.map((scale,c)=>{
  const q=new Float64Array(f.n);let total=0;
  for(let i=0;i<f.n;i++){total+=bytes[c*f.n+i];q[i]=total/scale}
  return q
 });
 return {channels,n:f.n,events:f.events,row}
}
async function openCase(seconds=0){
 const token=++job;stop();current=backdrop=curve=null;
 const q=item(),runs=[run(q,a),run(q,b)];
 setCase();layers();details(q,runs);matrix();effects();
 $("progress").hidden=false;set("progress",t("正在载入原始航迹…","Opening telemetry…"));
 $("scrub").disabled=$("play").disabled=$("csv").disabled=true;
 try{
  const [block,tiles]=await Promise.all([read(split+"-"+q.group),Promise.all(q.parts.map(tile))]);
  if(token!==job)return;
  const tracks=await Promise.all(runs.map(r=>flight(r,block[key])));
  if(token!==job)return;
  const end=Math.max(...tracks.map(f=>f?f.n-1:0));
  current={q,tracks,tiles,end,runs};
  $("progress").hidden=true;
  $("scrub").max=Math.max(1,end);
  $("scrub").disabled=$("play").disabled=$("csv").disabled=!end;
  jumps();
  seek(Math.round((Number(seconds)||0)*10));sync();
 }catch(e){
  if(token===job){set("progress",t("无法读取航迹，需用新版浏览器打开单文件版或通过 HTTP 加载。","Open the single file edition in a recent browser, or serve this directory over HTTP. ")+String(e));console.error(e)}
 }
}
function canvas(node,w,h){
 const px=Math.min(2,devicePixelRatio||1);
 const gw=Math.round(w*px),gh=Math.round(h*px);
 if(node.width!==gw||node.height!==gh){node.width=gw;node.height=gh}
 const c=node.getContext("2d");c.setTransform(px,0,0,px,0,0);c.lineJoin=c.lineCap="round";
 return c
}
function geometry(){
 const {q,tracks}=current,raw=q.task;
 const w=$("map").clientWidth,h=$("map").clientHeight;
 const extent=q.parts.length===1?1000:2000;
 let left=extent,bottom=extent,right=0,top=0;
 function grow(x,y){left=Math.min(left,x);right=Math.max(right,x);top=Math.max(top,y);bottom=Math.min(bottom,y)}
 for(const p of [raw.start,raw.goal,...raw.via])grow(...p);
 for(const [l,b,r,t] of raw.no_fly_boxes){grow(l,b);grow(r,t)}
 for(const f of tracks)if(f){
  for(let j=0;j<f.n;j++)grow(f.channels[0][j],f.channels[1][j])
 }
 const k=fit?Math.min((w-63)/Math.max(210,right-left),(h-129)/Math.max(195,top-bottom)):Math.min(w-35,h-83)/extent;
 const ctr=(x0,x1,half)=>!fit||2*half>extent?extent/2:Math.max(half,Math.min(extent-half,(x0+x1)*.5));
 const u=ctr(left,right,(w-63)/2/k),v=ctr(bottom,top,(h-129)/2/k);
 return {w,h,k,X:x=>w*.5+(x-u)*k,Y:y=>h*.5+14+(v-y)*k}
}
function ground(){
 const {q,tiles}=current,raw=q.task;
 const g=geometry(),{w,h,k,X,Y}=g;
 const img=document.createElement("canvas"),pen=canvas(img,w,h);
 pen.fillStyle="#112126";pen.fillRect(0,0,w,h);
 for(const tile of tiles){
  const x=X(1000*tile.x),y=Y(1000*(tile.y+1)),size=k*1000;
  pen.drawImage(tile.image,x,y,size+.15,size+.15);
  pen.fillStyle="rgba(7,19,24,.41)";pen.fillRect(x,y,size+.15,size+.15);
  if(layer!=="rgb"||raw.forbid_roofs){
   const patch=document.createElement("canvas");patch.width=patch.height=200;
   const ctx=patch.getContext("2d"),data=ctx.createImageData(200,200);
   for(let i=0;i<40000;i++){
    const f=tile.cells[i],o=4*((199-Math.floor(i/200))*200+i%200);
    let c=null;
    if(layer==="prob"&&!(f&8)){
     const p=tile.cells[i+(q.group.startsWith("river")?40000:80000)]/(252+((f>>4)&7));
     c=[20,170,255,p*242]
    }
    if(layer==="truth"){
     if(q.follow){if(f&(q.group.startsWith("river")?1:2))c=[70,179,255,169]}
     else if(f&4)c=[255,232,201,145];else if(f&128)c=[90,203,109,150]
    }
    if(raw.forbid_roofs&&(f&4))c=[255,87,75,166];
    if(c)data.data.set(c,o)
   }
   ctx.putImageData(data,0,0);pen.imageSmoothingEnabled=false;pen.drawImage(patch,x,y,size,size);pen.imageSmoothingEnabled=true
  }
 }
 for(const [l,lo,r,hi] of raw.no_fly_boxes){
  const x=X(l),y=Y(hi),dx=(r-l)*k,dy=(hi-lo)*k;
  pen.save();pen.beginPath();pen.rect(x,y,dx,dy);pen.fillStyle="#e03d382e";pen.fill();pen.lineWidth=2;pen.strokeStyle="#ff8a7a";pen.stroke();pen.clip();
  pen.strokeStyle="#ff928b97";pen.lineWidth=1;
  for(let j=-dy;j<dx;j+=9){pen.beginPath();pen.moveTo(x+j,y+dy);pen.lineTo(x+j+dy,y);pen.stroke()}
  pen.restore()
 }
 const points=[raw.start,...raw.via,raw.goal];
 pen.save();pen.lineWidth=1.5;pen.strokeStyle="#ffffffe0";
 for(let i=0;i<points.length;i++){
  const [x,y]=points[i];pen.beginPath();
  if(i===points.length-1)pen.rect(X(x)-9,Y(y)-9,18,18);
  else pen.arc(X(x),Y(y),i?9:8,0,Math.PI*2);
  pen.fillStyle="#102025";pen.fill();pen.stroke();
  if(i&&i<points.length-1){
   pen.font="bold 12px system-ui";pen.textAlign="center";pen.fillStyle="white";pen.fillText(String(i),X(x),Y(y)+4)
  }
 }
 pen.restore();
 pen.save();pen.translate(w-29,h-70);pen.fillStyle="#f5fbfb";pen.beginPath();pen.moveTo(0,-11);pen.lineTo(6,7);pen.lineTo(0,4);pen.lineTo(-6,7);pen.closePath();pen.fill();pen.textAlign="center";pen.font="600 12px system-ui";pen.fillText("N",0,-15);pen.restore();
 const metres=[500,250,200,100,50,25,10].find(q=>q*k<110)||5;
 $("scale").style.width=(metres*k)+"px";set("scale",metres+" m");
 return {img,...g}
}
function paintMap(){
 if(!backdrop)backdrop=ground();
 const {img,w,h,X,Y}=backdrop;
 const c=canvas($("map"),w,h);c.drawImage(img,0,0,w,h);
 const {tracks}=current;
 function line(f,i,begin,end,beyond){
  const [x,y]=f.channels;
  c.save();c.beginPath();
  for(let j=begin;j<=end;j++){if(j===begin)c.moveTo(X(x[j]),Y(y[j]));else c.lineTo(X(x[j]),Y(y[j]))}
  if(beyond)c.setLineDash(i?[5,5]:[6,6]);
  c.lineWidth=i?5.5:8;c.strokeStyle="#081e2377";c.stroke();
  c.lineWidth=i?2.7:5.7;c.strokeStyle=col[i];c.globalAlpha=beyond?.72:1;c.stroke();c.restore()
 }
 tracks.forEach((f,i)=>{if(f&&frame<f.n-1)line(f,i,frame,f.n-1,true)});
 tracks.forEach((f,i)=>{if(f)line(f,i,0,Math.min(frame,f.n-1),false)});
 tracks.forEach((f,i)=>{
  if(!f)return;
  const index=Math.min(frame,f.n-1);
  const [px,py,,yaw]=f.channels;
  for(const [j] of f.events.slice(1)){
   if(j>index)break;
   c.fillStyle=col[i];c.strokeStyle="#102126";c.lineWidth=1.5;
   c.beginPath();c.arc(X(px[j]),Y(py[j]),i?3:4.4,0,Math.PI*2);c.fill();c.stroke()
  }
  const x=X(px[index]),y=Y(py[index]),r=i?10:13;
  c.save();c.translate(x,y);c.rotate(-yaw[index]);c.beginPath();c.moveTo(r+4,0);c.lineTo(-r,r*.73);c.lineTo(-r*.6,0);c.lineTo(-r,-r*.73);c.closePath();c.strokeStyle="#102126";c.lineWidth=2;c.stroke();c.fillStyle=col[i];c.fill();c.restore();
  const cy=y+(i?-24:24);
  c.fillStyle=col[i];c.beginPath();c.arc(x,cy,9,0,2*Math.PI);c.fill();c.fillStyle="#0f2222";c.textAlign="center";c.font="700 12px system-ui";c.fillText(i?"B":"A",x,cy+4)
 })
}
function trace(f){
 const v=f.channels[metric];
 if(metric!==3)return v;
 const y=new Float64Array(v.length);y[0]=v[0]*180/Math.PI;
 for(let j=1;j<v.length;j++){let delta=v[j]-v[j-1];y[j]=y[j-1]+Math.atan2(Math.sin(delta),Math.cos(delta))*180/Math.PI}
 return y
}
function axes(){
 const {tracks,end,q}=current;
 const w=$("graph").clientWidth,h=$("graph").clientHeight;
 const pic=document.createElement("canvas"),c=canvas(pic,w,h);
 const series=tracks.map(f=>f?trace(f):null);
 let low=[2,3,5].includes(metric)?Infinity:0,high=-Infinity;
 for(const seq of series)if(seq){for(const v of seq){low=Math.min(low,v);high=Math.max(high,v)}}
 if(metric===4)high=Math.max(high,q.task.cruise_mps);
 if(!end){low=0;high=1}else if(high-low<1){low-=.5;high+=.5}
 const P=17,Q=h-20;
 const X=n=>43+Math.max(1,w-50)*n/(end||1),Y=v=>Q-(Q-P)*(v-low)/(high-low);
 c.textAlign="right";c.font="11px ui-monospace,monospace";
 for(let j=0;j<=2;j++){
  const v=low+(high-low)*j/2;
  c.fillStyle="#9daeb6";c.fillText(digits(v,high-low>20?0:1),37,Y(v)+4);
  c.strokeStyle="#384648";c.lineWidth=1;c.beginPath();c.moveTo(X(0),Y(v));c.lineTo(X(end),Y(v));c.stroke()
 }
 if(metric===4){
  c.setLineDash([4,4]);c.strokeStyle="#c1d0d5b8";c.beginPath();c.moveTo(X(0),Y(q.task.cruise_mps));c.lineTo(X(end),Y(q.task.cruise_mps));c.stroke();c.setLineDash([])
 }
 for(let i=0;i<4;i++){
  const j=Math.round(end*i/3);
  c.textAlign=i===3?"right":i?"center":"left";c.fillText(digits(j/10,0)+"s",X(j),h-3)
 }
 tracks.forEach((f,i)=>{
  if(!f)return;
  for(const [j] of f.events.slice(1)){
   c.fillStyle=col[i];c.fillRect(X(j)-.7,i?8:1,1.5,6)
  }
  c.beginPath();
  for(let j=0;j<f.n;j++){
   const x=X(j),y=Y(series[i][j]);if(j===0)c.moveTo(x,y);else c.lineTo(x,y)
  }
  c.strokeStyle=col[i];c.lineWidth=i?1.8:3.4;c.stroke()
 });
 return {pic,w,h,series,X,Y}
}
function paintGraph(){
 if(!curve)curve=axes();
 const {pic,w,h,series,X,Y}=curve;
 const c=canvas($("graph"),w,h);c.clearRect(0,0,w,h);c.drawImage(pic,0,0,w,h);
 c.fillStyle="#dceae4aa";c.fillRect(X(frame),10,1,h-24);
 const labels=[];
 series.forEach((v,i)=>{
  let val="—";
  if(v&&frame<v.length){
   val=digits(v[frame],2);
   c.beginPath();c.fillStyle=col[i];c.arc(X(frame),Y(v[frame]),4,0,Math.PI*2);c.fill()
  }
  labels.push('<b class="'+(i?"b":"a")+'">'+(i?"B ":"A ")+val+'</b>')
 });
 $("readout").innerHTML=labels.join("　");
 set("plotKey",!current.end?t("没有放行记录。","No released segment."):metric===16?t("速度偏差、加速度与加加速度的加权代价。越低越平稳。","Weighted cost of speed error, acceleration and jerk. Lower is smoother."):metric>=8?t("水平航向系，前、左、上为正。先在惯性系求导，再投影。","Positive forward, left and up. Inertial derivatives projected into the level heading frame."):metric===4?t("虚线为巡航目标，受弯道与制动约束。","Dashed line is the cruise target before turn and brake limits."):metric===3?t("偏航角连续展开，避免跨 ±180° 的显示跳变。","Yaw is unwrapped through ±180°."):t("上方短线为改线，单击图表可定位。","Replan marks above. Click to seek."))
}
function render(){if(!current)return;paintMap();paintGraph()}
function syncPlay(){
 set("play",playing?t("Ⅱ 暂停","Ⅱ Pause"):current&&current.end&&frame===current.end?t("↺ 重播","↺ Replay"):t("▶ 播放","▶ Play"))
}
function seek(n){
 if(!current)return;
 frame=Math.min(current.end,Math.max(0,n));
 set("clock",digits(frame/10)+" / "+digits(current.end/10)+" s");
 $("scrub").value=frame;render();syncPlay()
}
function stop(){playing=false;syncPlay()}
let animation=0;
function play(){
 if(!current||!current.end)return;
 if(playing){stop();sync();return}
 if(frame===current.end)seek(0);
 playing=true;syncPlay();when=performance.now();const token=++animation;
 function tick(now){
  if(token!==animation||!playing||!current)return;
  const n=Math.floor((now-when)*Number($("rate").value)/100);
  if(n){when+=n*100/Number($("rate").value);seek(frame+n)}
  if(frame>=current.end){stop();sync();return}
  requestAnimationFrame(tick)
 }
 requestAnimationFrame(tick)
}
function detailFields(){
 const integer=x=>digits(x,0),prob=x=>pct(x),metres=x=>digits(x,2),axes=x=>x==null?"—":Number(x).toExponential(2);
 return [
  [t("轨迹长度 · m","Length · m"),"length",x=>digits(x)],
  [t("用时 · s","Elapsed · s"),"duration",x=>digits(x)],
  [t("改线次数","Replans"),"updates",integer],
  [t("航向反转 ≥10°","Yaw reversals ≥10°"),"reversals",integer],
  [t("速度反转","Speed reversals"),"oscillations",integer],
  [t("舒适度代价 ↓","Comfort cost ↓"),"comfort",x=>digits(x,3)],
  [t("在线观测","Sensor updates"),"scans",integer],
  [t("放行检查","Release checks"),"grants",integer],
  [t("连续轨迹在走廊内的比例","Continuous corridor fraction"),"band",x=>x?pct(x[0],2)+" – "+pct(x[1],2):"—"],
  [t("格心口径的走廊比例","Grid corridor fraction"),"grid",prob],
  [t("巡航时间占比","Cruise time share"),"cruise",prob],
  [t("水平速度峰值 · m/s","Peak horizontal speed · m/s"),"speed",metres],
  [t("水平限速 · m/s","Speed cap · m/s"),"cap",metres],
  [t("加加速度峰值 · m/s³","Peak jerk · m/s³"),"jerk",metres],
  [t("累计偏航 · °","Accumulated yaw · °"),"heading",metres],
  [t("切换前后采样的偏航差峰值 · °","Peak adjacent yaw difference at switches · °"),"direction",metres],
  [t("拼接速度残差峰值 · m/s","Peak seam velocity residual · m/s"),"dv",axes],
  [t("拼接残差最大分量","Largest seam residual"),"join",axes],
  [t("日志所记节点展开数","Logged expansions"),"pops",integer],
  [t("地图记录量 · MiB","Map storage · MiB"),"storage",v=>digits(v/1048576,2)],
  [t("触及禁区的采样数","Fence touches"),"exclusions",integer],
  [t("碰撞","Contact"),"contacts",v=>v?t("是","Yes"):t("无","No")]
 ]
}
function details(q,runs){
 const raw=q.task,labelsNow=labels();
 const band=raw.band[0]===raw.band[1]?raw.band[0]:raw.band.join("–");
 $("meta").innerHTML="<strong>"+names()[q.group]+" "+key.slice(-2)+" · "+raw.cruise_mps+" m/s</strong>"+raw.tile+"　"+t("高度 ","z ")+band+" m　"+(q.perturb?t("有扰动","Perturbed"):t("标准场景","Standard"));
 const fields=detailFields();
 runs.forEach((r,i)=>{
  const code=i?b:a;
  $("stat"+(i?"B":"A")).innerHTML="<strong>"+(i?"B":"A")+" · "+desc(r)+"</strong><span>"+labelsNow[code]+" · "+(r?"#"+r.file.slice(0,7):"—")+"</span>";
 });
 $("facts").replaceChildren();
 const rows=fields.slice(0,6);
 if(q.follow)rows.splice(5,1,[t("走廊比例下界","Corridor lower bound"),"band",v=>v?pct(v[0]):"—"]);
 rows.forEach(([label,f,format])=>{
  const tr=document.createElement("div");tr.innerHTML="<span>"+label+"</span>"+runs.map(r=>"<b>"+(r?format(r[f]):"—")+"</b>").join("");$("facts").append(tr)
 });
 $("notes").innerHTML=[a,b].map((s,i)=>'<div class="'+(i?"two":"one")+'"><b>'+(i?"B":"A")+" / "+labelsNow[s]+"</b>　"+explain(s)+"</div>").join("");
 $("extra").innerHTML="<thead><tr><th>"+t("指标","Measure")+"</th><th>A · "+labelsNow[a]+"</th><th>B · "+labelsNow[b]+"</th></tr></thead><tbody>"+fields.map(([label,f,fn])=>"<tr><td>"+label+"</td>"+runs.map(r=>"<td>"+(r?fn(r[f]):"—")+"</td>").join("")+"</tr>").join("")+"</tbody>";
 const text=runs.some(r=>!r)?t("起始速度下的预检未通过，拒绝起飞计为未完成。","Preflight failed at the specified initial velocity. A decline counts as a miss."):
 runs[0].file===runs[1].file?t("两种策略的记录完全相同。","The two policies have identical telemetry."):
 t("直线 ","Chord ")+digits(q.chord,0)+" m　·　"+t("穿过障碍格 ","Obstacle cells ")+q.obstacles+"　·　"+t("禁区格 ","Fence cells ")+q.blocked;
 set("summary",text);
 const demo=({"review/low-18":"barrier","review/road-24":"road","transfer/low_gate-03":"sight","transfer/low-16":"recovery"})[split+"/"+key];
 $("3d").hidden=!demo;if(demo)$("3d").href=liveSite+"courses/"+demo+".html?lang="+(zh?"zh":"en")+"&view=seen";
 set("audit",t("对照使用同一任务和初始状态。速度反转按 0.6 m/s 阈值计，巡航统计去掉首尾各 4 秒，目标容差 ±0.75 m/s。加加速度取加速度差除以 0.1 秒。拼接残差比较同一时刻的左右极限，采样差还有机体本身的转向。碰撞和闯禁区都算失败。沿河与沿路用 10 m 偏好带，验收要求 20 m 内的路径比例达 80%，同时核对栅格与连续航迹。","Both policies receive the same task and start. Speed reversals use a 0.6 m/s threshold. Cruise share excludes four seconds at each end and uses ±0.75 m/s. Jerk uses successive accelerations 0.1 s apart. Seam residuals compare both limits at the same instant. Adjacent yaw samples include actual turns. Contacts and fence violations fail. Road and river tasks prefer a 10 m band. Both the grid and continuous audits require 80% of the path within 20 m."));
}
function jumps(){
 const dom=$("revisions");dom.replaceChildren();
 current.tracks.forEach((f,i)=>{
  if(!f)return;
  for(const [j,why] of f.events.slice(1)){
   const bt=document.createElement("button");bt.type="button";bt.className=i?"b":"a";
   bt.textContent=(i?"B":"A")+" · "+digits(j/10)+" s · "+why;
   bt.onclick=()=>{stop();seek(j);sync();$("flight").scrollIntoView()};dom.append(bt)
  }
 })
}
function classify(k){
 const q=items[k],x=run(q,a),y=run(q,b);
 if(color==="turn")return !y?4:y.updates===0?0:y.updates<3?1:y.updates<6?2:3;
 if(color==="delta"){
  if(!x||!y)return 4;
  return passed(x)?(passed(y)?0:2):(passed(y)?1:3)
 }
 const z=color==="a"?x:y;
 return !z?4:z.unsafe?3:passed(z)?0:z.status==="arrived"?1:2
}
function scale(){
 if(color==="turn")return [
  ["#6be3cd",t("0 次","None")],["#94b9c4","1–2"],["#e1b768","3–5"],["#f78278","6+"],["#465257",t("拒绝","Declined")]
 ];
 if(color==="delta")return [
  ["#407671",t("都通过","Both pass")],["#7bfae2",t("B 改善","Gained")],["#ff9188",t("B 回退","Lost")],["#eac273",t("都未通过","Both miss")],["#465257",t("至少一方拒绝","Any decline")]
 ];
 return [["#6adac4",t("通过","Passed")],["#eac273",t("到达但未通过","Arrived but missed")],["#d79169",t("未到达","No arrival")],["#ff9188",t("安全约束失败","Safety failure")],["#465257",t("拒绝","Declined")]]
}
function matrix(){
 const bins=scale(),keys=allKeys(),count=m=>keys.filter(k=>passed(run(items[k],m))).length;
 const box=$("grid");box.replaceChildren();
 const title=labels();
 $("totals").innerHTML=[a,b].map((m,i)=>'<span class="'+(i?"b":"a")+'">'+(i?"B":"A")+" / "+title[m]+"　<b>"+count(m)+"</b> / "+keys.length+"　"+pct(count(m)/keys.length)+"</span>").join("");
 $("keys").innerHTML=bins.map(([c,txt])=>'<span><i class="swatch" style="--paint:'+c+'"></i>'+txt+"</span>").join("");
 const family=families();let good=0;
 for(const name of family){
  const tr=document.createElement("div");tr.className="strip"+(name===item().group?" on":"");
  const heading=document.createElement("strong");heading.textContent=names()[name];tr.append(heading);
  const cells=document.createElement("div");cells.className="cells";
  const keysIn=keys.filter(k=>items[k].group===name);
  let n=0,unsafe=0;
  for(const id of keysIn){
   const q=items[id],x=run(q,a),y=run(q,b),z=color==="a"?x:y;
   n+=Number(passed(z));unsafe+=Number(!!z?.unsafe);
   const btn=document.createElement("button");btn.type="button";
   const i=classify(id);
   btn.textContent=color==="turn"?(y?y.updates:"–"):id.slice(-2);
   btn.style.setProperty("--paint",bins[i][0]);
   if(i===4||(i===0&&color==="delta"))btn.style.setProperty("--ink","#f3f9f7");
   btn.title=names()[name]+" "+id.slice(-2)+" · A "+desc(x)+" · B "+desc(y);
   btn.setAttribute("aria-label",btn.title);btn.setAttribute("aria-current",String(id===key));
   btn.onclick=()=>{key=id;openCase(0);document.querySelector(".finder").scrollIntoView({block:"start"})};
   cells.append(btn)
  }
  const out=document.createElement("span");out.className="count";out.textContent=n+" / "+keysIn.length;
  if(n/keysIn.length>.9&&!unsafe){good++;out.style.color="var(--two)"}else out.style.color="var(--one)";
  tr.append(cells,out);box.append(tr)
 }
 set("gridHelp",t("每格对应一个固定起点和终点。点击回放。右侧为策略 "+(color==="a"?"A":"B")+" 的通过数。共有 "+good+" / "+family.length+" 类超过 90% 且无安全违规。","Select a cell to replay one fixed task. Right column counts passes for "+(color==="a"?"A":"B")+". "+good+" / "+family.length+" families exceed 90% with no safety failure."))
}
function selected(){
 return Object.values(items).filter(q=>scope==="all"||scope===q.group||scope==="v"+q.task.cruise_mps||(scope==="perturbed"&&q.perturb))
}
function effects(){
 const rows=selected(),n=rows.length;
 const group=rows.filter(q=>[a,b].every(m=>{const r=run(q,m);return r&&r.status==="arrived"&&!r.unsafe&&r.join<=1e-4&&r.speed<=r.cap+1e-6}));
 const sum=values=>values.reduce((total,v)=>total+v,0);
 const values=(m,key)=>group.map(q=>run(q,m)[key]).filter(v=>v!=null);
 const km=(m,k)=>sum(values(m,k))*1000/sum(values(m,"length"));
 const avg=(m,k)=>sum(values(m,k))/values(m,k).length;
 const reports=[
  [t("飞行任务","Assignments"),m=>m==="a"?"A · "+n:"B · "+n],
  [t("通过","Pass"),m=>rows.filter(q=>passed(run(q,m))).length+" / "+n],
  [t("改线 / km","Replans / km"),m=>digits(km(m,"updates"),2)],
  [t("航向反转 / km","Yaw flips / km"),m=>digits(km(m,"reversals"),2)],
  [t("速度反转 / km","Speed flips / km"),m=>digits(km(m,"oscillations"),2)],
  [t("平均舒适度代价 ↓","Mean comfort cost ↓"),m=>digits(avg(m,"comfort"),3)],
  [t("平均路程 · m","Mean length · m"),m=>digits(avg(m,"length"))],
  [t("平均用时 · s","Mean time · s"),m=>digits(avg(m,"duration"))]
 ];
 $("change").innerHTML=reports.map(([field,fn],j)=>"<div><span>"+field+'</span><b class="a">'+fn(j?a:"a")+'</b><b class="b">'+fn(j?b:"b")+"</b></div>").join("");
 const count=(m,o)=>rows.filter(q=>passed(run(q,m))&&!passed(run(q,o))).length;
 const gain=count(b,a),loss=count(a,b);
 set("difference",t("从 A 到 B，新增通过 "+gain+" 条，回退 "+loss+" 条。通过数包含全部任务，运动指标只比较双方都安全到达的 "+group.length+" 条。分母按任务计，同一条轨迹在多个策略中沿用时只代表同一份证据。","From A to B, "+gain+" gains and "+loss+" losses. Outcomes count every request. Motion uses "+group.length+" shared safe arrivals. Reused traces do not create new evidence."));
 const header=[t("阶段","Stage"),t("到达","Arrivals"),t("通过","Pass"),t("拒绝","Declines"),t("安全违规","Safety failures"),t("与前一阶段同轨迹","Same trace as previous"),t("与 B 比较","Compare with B")];
 $("board").innerHTML="<thead><tr>"+header.map(v=>"<th>"+v+"</th>").join("")+"</tr></thead><tbody>"+stages.map((m,i)=>{
  const r=rows.map(q=>run(q,m));
  const same=i?rows.filter(q=>run(q,m)&&run(q,m).file===run(q,stages[i-1])?.file).length:"—";
  return "<tr><td>"+labels()[m]+"</td><td>"+r.filter(v=>v?.status==="arrived").length+"</td><td>"+r.filter(passed).length+" / "+n+"</td><td>"+r.filter(v=>!v).length+"</td><td>"+r.filter(v=>v?.unsafe).length+"</td><td>"+same+'</td><td><button data-code="'+m+'">'+t("设为 A","Set A")+"</button></td></tr>"
 }).join("")+"</tbody>";
 $("board").querySelectorAll("button").forEach(bt=>bt.onclick=()=>{a=bt.dataset.code;openCase(frame/10);document.querySelector(".finder").scrollIntoView()})
}
function save(name,body,mime){
 const link=document.createElement("a"),u=URL.createObjectURL(new Blob([body],{type:mime}));
 link.href=u;link.download=name;link.click();setTimeout(()=>URL.revokeObjectURL(u),8000)
}
function exportCSV(name,rows){
 const quote=x=>x==null?"":'"'+String(x).replaceAll('"','""')+'"';
 save(name+".csv",rows.map(r=>r.map(quote).join(",")).join("\r\n")+"\r\n","text/csv;charset=utf-8")
}
$("download").onclick=()=>{
 const header=["panel","case","tile","speed_target_mps","policy","origin","verdict","trace_sha256","duration_s","length_m","updates","heading_reversals","speed_reversals","comfort_rms","seam","unsafe","corridor_lower","corridor_upper"];
 const rows=[header];
 for(const k of allKeys())for(const m of stages){
  const q=items[k],r=run(q,m);
  rows.push([split,k,q.task.tile,q.task.cruise_mps,m,q.origins[m],result(r),r?.file,r?.duration,r?.length,r?.updates,r?.reversals,r?.oscillations,r?.comfort,r?.join,r?.unsafe,r?.band?.[0],r?.band?.[1]])
 }
 exportCSV("zurich-"+split,rows)
};
$("request").onclick=()=>save(split+"-"+key+".json",JSON.stringify(item().task,null,2)+"\n","application/json");
$("csv").onclick=()=>{
 if(!current)return;
 const rows=[["policy","seconds","x_m","y_m","z_m","yaw_rad","horizontal_mps","climb_mps","accel_norm_mps2","jerk_norm_mps3","v_forward_mps","v_left_mps","accel_forward_mps2","accel_left_mps2","accel_up_mps2","jerk_forward_mps3","jerk_left_mps3","jerk_up_mps3","comfort","revision"]];
 current.tracks.forEach((f,i)=>{
  if(!f)return;
  const events=new Map(f.events);
  for(let j=0;j<f.n;j++)rows.push([i?b:a,j/10,...f.channels.map(v=>v[j]),events.get(j)])
 });
 exportCSV(split+"-"+key+"-"+a+"-"+b,rows)
};
$("link").onclick=async()=>{
 const path=new URL(liveSite+"missions/",location.href);path.search=query();
 try{
  await navigator.clipboard.writeText(path.href);set("link",t("已复制","Copied"));
  setTimeout(()=>set("link",t("复制链接","Copy link")),1800)
 }catch(e){window.prompt(t("复制链接","Copy link"),path.href)}
};
$("lang").onclick=()=>{zh=!zh;text();openCase(frame/10)};
$("family").onchange=e=>{key=allKeys().find(k=>items[k].group===e.target.value);openCase()};
$("case").onchange=e=>{key=e.target.value;openCase()};
$("left").onchange=e=>{a=e.target.value;openCase(frame/10)};
$("right").onchange=e=>{b=e.target.value;openCase(frame/10)};
function step(d){const keys=allKeys();key=keys[(keys.indexOf(key)+d+keys.length)%keys.length];openCase()}
$("back").onclick=()=>step(-1);$("next").onclick=()=>step(1);
$("focus").onclick=()=>{fit=!fit;backdrop=null;layers();render()};
$("colorBy").onchange=e=>{color=e.target.value;matrix()};
$("scope").onchange=e=>{scope=e.target.value;effects()};
$("metric").onchange=e=>{metric=Number(e.target.value);curve=null;render()};
$("play").onclick=play;
$("scrub").oninput=e=>{stop();seek(Number(e.target.value))};
$("scrub").onchange=sync;
$("graph").onpointerdown=e=>{
 if(!current)return;
 const r=$("graph").getBoundingClientRect();
 stop();seek(Math.round(current.end*(e.clientX-r.left-43)/(r.width-50)));sync()
};
document.addEventListener("visibilitychange",()=>{if(document.hidden)stop()});
new ResizeObserver(()=>{backdrop=null;curve=null;render()}).observe($("flight"));
text();
const initial=Number(params.get("at")??24);
openCase(Number.isFinite(initial)?initial:0);
})();
