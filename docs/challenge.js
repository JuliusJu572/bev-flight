"use strict";
const DB=window.CHALLENGE;
const $=key=>document.getElementById(key);
const params=new URLSearchParams(location.search);
let zh=params.get("lang")!=="en", signal="speed",layer="survey",groupView="heading",pairChoice="",key=null;
let clock=0,endTime=1,running=false,instant=0,generation=0,input=null,base=null,graph=null;
const t=(cn,en)=>zh?cn:en;
const archive=window.ARCHIVE||{},waiting={},tiles={};
const visual=["#53ffce","#ffb044"], ink=["#007061","#ac5412"],scale=[10,10,10,1000,100,100,100,100];
const offline=Boolean(window.LIVE);
const release="https://github.com/JuliusJu572/bev-flight/";
const strings=()=>({
  low:t("低空穿行","Low altitude"),canopy:t("绕开树冠","Tree canopy"),double:t("双重禁飞区","Two exclusions"),
  roofs:t("禁止越过屋顶","Roof exclusions"),relief:t("爬降与避障","Climb and descent"),
  checkpoints:t("多点停稳","Stop at waypoints"),road:t("沿路飞行","Follow a road"),river:t("沿水飞行","Follow water"),
  across:t("跨街区","Cross districts"),across_blocked:t("跨区绕三个禁区","Three exclusions across districts"),
  road_box:t("沿路绕禁区","Road with a closure"),river_box:t("沿水绕禁区","Water with a closure")
});
const names=()=>({standard:t("原代价","Original costs"),heading:t("速度相关代价","Speed-aware costs"),local:t("仅本次观测","Live only"),aerial:t("外部航片","Aerial prior")});
function armName(k,mode){
 if(!mode.includes("standard") && k==="heading")return t("自主测绘","Patrol prior");
 return names()[k]
}
const labels=()=>({speed:[4,"m/s",t("水平速度","Speed")],z:[2,"m",t("高度","Height")],yaw:[3,"°",t("航向","Heading")],vertical:[5,"m/s",t("升降速度","Vertical")],acc:[6,"m/s²",t("加速度","Accel.")],jerk:[7,"m/s³",t("加加速度","Jerk")]});
const percent=x=>x==null?"—":(100*x).toFixed(1)+"%";
const fmt=x=>Number(x).toFixed(1);
function set(id,text){$(id).textContent=text}
function label(id,text){$(id).title=text;$(id).setAttribute("aria-label",text)}
function options(id,vals,chosen){
 const e=$(id);e.replaceChildren();
 for(const [v,s] of vals){e.add(new Option(s,v,false,v===chosen))}
}
function buttons(id,choices,selected,select){
 const e=$(id);e.replaceChildren();
 for(const [value,name] of choices){
  const b=document.createElement("button");b.type="button";b.textContent=name;b.dataset.value=value;b.setAttribute("aria-pressed",value===selected);b.onclick=()=>select(value);e.append(b)
 }
}
function overview(){
 document.documentElement.lang=zh?"zh-CN":"en";
 set("lang",t("English","中文"));set("story",t("双语文章","Article"));set("maps",t("自主测绘","Mapping flights"));set("archive",t("下载记录","Get the logs"));
 const site=window.LIVE||"";
 $("home").href=$("story").href=site+(zh?"index.html":"en.html");
 $("maps").href=site+"patrol.html?lang="+(zh?"zh":"en");
 $("archive").href=release+"releases/download/v0.2.0/bev-flight-extended.zip";
 $("source").href=release+"tree/v0.2.0/reports/extended";set("source",t("任务与逐次成绩 ↗","Tasks and scores ↗"));
 set("title",t("同一起点，两条航迹","Two tracks from the same start"));document.title=$("title").textContent+" · BEV Flight";
 set("intro",t("在苏黎世河谷和东区，看看航线偏好、禁飞区和飞行速度怎样一起改变选择。拖动时间轴，对照两趟模拟飞行。",
 "Compare two simulated flights in the Limmat valley and eastern Zürich. Drag the timeline to see how preferences, closures and speed change a route."));
 const count=Object.keys(DB.items).length, flights=Object.values(DB.items).reduce((n,r)=>n+Object.keys(r.runs).length,0);
 $("total").innerHTML="<b>"+count+t(" 项任务"," missions")+"</b>"+flights+t(" 趟飞行 · 10 Hz 记录"," flights · 10 Hz records");
 $("experiment").hidden=!DB.partial;set("experiment",t("正在核对的样本 · 最终成绩以完整数据为准。","Preview of checked pairs. Full results are pending."));
 for(const [id,title] of Object.entries({
  family:t("任务类型","Mission family"),case:t("任务编号","Mission ID"),pair:t("选择比较条件","Comparison"),style:t("地图图层","Map layer"),prev:t("上一项","Previous"),next:t("下一项","Next"),finish:t("跳到最后","End of flight"),cursor:t("模拟飞行时间","Simulation time"),rate:t("回放速度","Playback speed"),plot:t("两趟飞行的同步曲线","Aligned flight traces"),map:t("北向上，自主测绘底图与两趟飞行的记录","North-up patrol mosaic with both recorded flights")}))label(id,title);
 set("event",t("下一次重规划 ↗","Next replan ↗"));set("matrixTitle",t("逐项检查","Browse every mission"));
 set("noteTitle",t("读图时需要知道的三件事","What the comparison measures"));
 const paragraphs=[
 [t("一次测绘，多次飞行","Map once, fly many times"),
  t("底图由另一次飞行的下视相机和测距拼接。中灰色块没有读数。只有沿路、沿水任务会读取先验，每格只存六个类别的分数。所有任务都由本次观测判断能否通行，禁区来自任务本身。",
  "The background comes from a separate nadir mapping pass. Grey holes mark missing returns. Only follow tasks can load prior scores, six per cell. Live observations determine traversability. Restrictions are given with the task.")],
 [t("对照改变了什么","Matched changes"),
  t("两版都使用同一套五帧感知和限速。新代价按转过 45° 所需时间给 A* 的转向计价，扩大速度平滑窗口，并让有地图的走廊引导线提前考虑转弯和禁飞区。更换地图来源时保持这套规则。",
  "Both use five frames and the same speed cap. The variant prices A* heading changes by the time for a 45° turn and broadens speed smoothing. With a prior it accounts for bends and exclusions on the guide line. Map comparisons keep this variant fixed.")],
 [t("到达与完成","Arrival and completion"),
  t("沿路或沿水还要求 80% 的航程距参考地物不超过 20 m。主评测按 5 m 格心统计。另按连续位置复算区间。参考图只供出题、评分和展示。这里的水体包括湖岸。高度相对本地图块基准面。",
  "Following requires 80% of travelled distance within 20 m of the reference feature. Primary grades use 5 m cell centres. Continuous positions give a second estimate. Reference layers are for setup, grading and display. Water includes lakes. Height uses a local datum.")]
 ];
 $("notes").innerHTML=paragraphs.map(([k,v])=>"<div><h3>"+k+"</h3><p>"+v+"</p></div>").join("");
 set("foot",t("苏黎世仿真研究 · 不用于真实飞行","Simulation study · No real-flight use"))
}
async function unpack(s){
 const a=Uint8Array.from(atob(s),x=>x.charCodeAt(0));
 const stream=new Blob([a]).stream().pipeThrough(new DecompressionStream("gzip"));
 return new Response(stream).arrayBuffer()
}
window.FlightChunk=(id,entry)=>{archive[id]=entry};
function get(id){
 if(archive[id])return Promise.resolve(archive[id]);
 if(waiting[id])return waiting[id];
 if(offline)return Promise.reject(Error("missing offline "+id));
 return waiting[id]=new Promise((resolve,reject)=>{
  const el=document.createElement("script");
  el.onload=()=>{el.remove();delete waiting[id];if(!archive[id])reject(Error("missing "+id));else resolve(archive[id])};
  el.onerror=()=>{el.remove();delete waiting[id];reject(Error("cannot read "+id))};
  el.src="challenge/"+id+".js";document.head.append(el)
 })
}
async function tile(id){
 if(!tiles[id]){
  tiles[id]=(async()=>{
   const data=await get(id),im=new Image();
   im.src=data.rgb;await im.decode();const arr=new Uint8Array(await unpack(data.cells));
   if(arr.length!==120000)throw Error("bad tile");
   return {im,arr}
  })()
 }
 return tiles[id]
}
async function flight(block){
 const d=new Int16Array(await unpack(block.deltas)), n=block.n;
 if(d.length!==8*n)throw Error("bad flight");
 let traces=scale.map((value,c)=>{
  let last=0,row=new Float64Array(n);
  for(let i=0;i<n;i++){last+=d[c*n+i];row[i]=last/value}
  return row
 });
 const degrees=new Float64Array(n);degrees[0]=traces[3][0]*180/Math.PI;
 for(let i=1;i<n;i++){let step=traces[3][i]-traces[3][i-1];degrees[i]=degrees[i-1]+Math.atan2(Math.sin(step),Math.cos(step))*180/Math.PI}
 return {n,traces,degrees,events:block.events.filter(x=>x[0]>0)}
}
function pairs(spec){
 const all=["heading+standard","heading+local","heading+aerial","aerial+local"];
 return all.map(s=>s.split("+")).filter(ids=>ids.every(k=>spec.runs[k])).map(ids=>[ids.join("+"),ids.map(k=>armName(k,ids)).join("  /  ")])
}
const layers=q=>[["survey",t("测绘拼图","Patrol image")],...(q.inside===null?[]:[["prob",t("测绘概率","Patrol scores")]]),["reference",t("参考标注 · 评分","Reference · grading")]];
function changeState(){
 $("play").textContent=running?t("暂停","Pause"):(clock>=endTime?t("重播","Replay"):t("播放","Play"));
 $("play").setAttribute("aria-pressed",running)
}
function selectPair(){
 const spec=DB.items[key];
 const choices=pairs(spec);
 if(!choices.some(x=>x[0]===pairChoice))pairChoice=choices[0][0];
 const opts=layers(spec);if(!opts.some(x=>x[0]===layer))layer=opts[0][0];
 options("family",DB.groups.map(k=>[k,strings()[k]]),spec.group);
 options("case",Object.keys(DB.items).filter(k=>DB.items[k].group===spec.group).map(k=>[k,k.replace("_"," ")]),key);
 options("pair",choices,pairChoice);options("style",opts,layer);
 $("pair").disabled=choices.length===1
}
async function show(k,startAt=null,autoplay=false){
 const token=++generation;
 key=k;running=false;
 document.documentElement.dataset.ready="false";delete document.documentElement.dataset.error;
 set("busy",t("载入航迹…","Loading flight records…"));$("busy").hidden=false;
 const q=DB.items[key];selectPair();
 const pair=pairChoice.split("+");
 try{
  const [chunk,parts]=await Promise.all([get(q.group),Promise.all(q.parts.map(async ([id,i,j])=>[await tile(id),i,j]))]);
  if(token!==generation)return;
  const tracks=await Promise.all(pair.map(m=>flight(chunk[k][m])));
  if(token!==generation)return;
  endTime=Math.max(...tracks.map(f=>f.n-1));
  input={q,parts,tracks,pair};
  base=graph=null;
  $("cursor").max=endTime;
  clock=startAt==null?Math.round(endTime*.38):Math.min(endTime,Math.max(0,Math.round(startAt)));
  staticPanel();matrix();render();$("busy").hidden=true;
  document.documentElement.dataset.ready="true";
  if(autoplay)run(true);
 }catch(e){
  if(token!==generation)return;
  input=null;set("busy",t("记录载入失败。请使用新版浏览器打开完整压缩包里的网页。","Could not load the recording. Try the complete offline archive in a recent browser.")+" "+e.message);
  document.documentElement.dataset.error=String(e);console.error(e)
 }
}

function explanation(){
 const {q,tracks,pair}=input, rows=pair.map(k=>q.runs[k]);
 const region=t(q.area==="east"?"东区":"河谷",q.area==="east"?"East":"Valley");
 set("place",region+" · "+q.parts[0][0]+(q.parts.length>1?" + 3":"")+" · "+(q.glare?t("曝光与噪声","Perturbed"):t("原图","Clean")));
 set("name",strings()[q.group]+"  /  "+q.cruise+" m/s");
 const common=t("直线 "+Math.round(q.direct)+" m · 限速 "+q.cap+" m/s","Direct "+Math.round(q.direct)+" m · Cap "+q.cap+" m/s");
 let extra=t("允许高度 ","Height ")+q.span.join("–")+" m";
 if(q.inside!==null)extra=t("直连贴合率 ","Straight-line share ")+percent(q.inside);
 if(q.span[0]===q.span[1])extra=t("固定高度 ","Hold ")+q.span[0]+" m";
 if(q.group==="relief")extra=t("目标高度变化 ","Height change ")+(q.end[2]-q.start[2])+" m";
 if(q.group==="checkpoints")extra=t("依次在两处停稳","Two intermediate stops");
 set("objective",common+" · "+extra);
 $("flights").innerHTML=rows.map((r,i)=>{
  const result=r.passed?t("通过","Passed"):!r.safe?t("违反约束","Violation"):r.status==="arrived"?t("已到达，未通过","Arrived, missed rule"):t("未到达","No arrival");
  return '<div style="--tone:'+ink[i]+'"><p>'+armName(pair[i],pair)+'</p><b>'+(q.inside!==null?percent(r.share):fmt(r.duration)+" s")+'</b><em class="'+(r.passed?"":"miss")+'">'+result+'</em></div>';
 }).join("");
 const fields=[
  ...(q.inside!==null?[[t("航程贴合率 · 10 m","Share at 10 m"),"share10",percent,0],[t("总用时","Elapsed"),"duration",v=>fmt(v)+" s",0]]:[]),
  [t("实际航程","Distance"),"length",v=>fmt(v)+" m",0],
  [t("重规划次数","Replans"),"replans",v=>v,1],
  [t("左右换向 ≥10°","Yaw reversals ≥10°"),"changes",v=>v,1],
  [t("速度反复次数","Speed reversals"),"speed_changes",v=>v,1],
  [t("巡航占比","Near cruise"),"cruise",percent,-1],
  [t("航向累计变化","Total yaw"),"yaw",v=>fmt(v)+"°",1],
  [t("拼接速度跳变","Seam jump"),"peakvel",v=>v.toFixed(3)+" m/s",0],
  ...(rows.every(r=>r.comfort!=null)?[[t("舒适度代价","Motion cost"),"comfort",v=>v.toFixed(3),1]]:[])
 ];
 $("metrics").innerHTML="<tbody>"+fields.map(([name,f,formatter,d])=>"<tr><th scope='row'>"+name+"</th>"+rows.map((r,i)=>'<td class="'+(d*(r[f]-rows[1-i][f])<0?"win":"")+'">'+formatter(r[f])+'</td>').join("")+"</tr>").join("")+"</tbody>";
 let line="";
 if(q.inside!==null){
  line=t("上方数字为航程中距参考地物 20 m 内的比例，80% 及格。","Large figures show distance within 20 m of the reference. Pass at 80%.");
  if(rows.every(r=>r.precise)){
   const ranges=rows.map(r=>{
    const lo=Math.floor(1000*r.precise[0])/10,hi=Math.ceil(1000*r.precise[1])/10;
    return lo===hi?lo.toFixed(1)+"%":lo.toFixed(1)+"–"+hi.toFixed(1)+"%"
   });
   line+=t(" 按连续位置复核为 "," Continuous checks give ")+ranges.join(" / ")+t("。","." )
  }
 }else if(q.group==="roofs"){
  line=t("红色是预先声明的屋顶禁区，升高也不能越过。直线会穿过 "+q.blocked+" 个禁入格。","Red roof exclusions apply at every altitude. The direct path touches "+q.blocked+" forbidden cells.")
 }else if(q.boxes.length){
  line=t("虚线直穿 "+q.blocked+" 个禁入格。禁飞区贯穿所有高度，需提前选择绕行方向。","The straight line hits "+q.blocked+" prohibited cells. Exclusions extend through the entire height band.")
 }else if(q.span[0]===q.span[1]){
  line=t("高度固定，无法靠爬升越障。切换参考图层，查看沿途的建筑和树木。","The altitude is fixed. A climb cannot solve this route. Select Reference to see buildings and trees.")
 }else if(q.via.length){
  line=t("先后两次停稳都是任务的一部分。检查这些位置附近的减速，和重规划时的速度变化。","Both stops are required. Compare the slowdown there with a replan in mid-flight.")
 }else{
  line=t("时间轴按同一模拟时刻对齐。两条航线可以有不同长度，较早结束的一条会留在最后位置。","Clocks share simulation time. When one route ends, the marker stays at its last position.")
 }
 if(!rows.every(r=>r.passed) && q.inside===null){
  const r=rows.find(r=>!r.passed);line=t("未通过记录保留在这里。结束状态为 ","The failed trial is retained. Terminal state ")+r.status+t("。",".")
 }
 set("comment",line);$("comment").className=rows.some(x=>!x.passed)?"caution":"";
 const events=tracks.flatMap((f,i)=>f.events.map(e=>[...e,i])).sort((a,b)=>a[0]-b[0]);
 input.events=events;$("visit").hidden=!events.length;
 const blocks=pair.map((m,i)=>[ink[i],armName(m,pair)]);
 if(q.boxes.length||q.group==="roofs")blocks.push(["#cb4436",t("禁飞","Excluded")]);
 blocks.push(["#6e8583",t("虚线为起终点直连","Dashed endpoint chord")],["#6b5392",t("圆环为重规划时刻","Rings mark revisions")]);
 if(layer==="reference")blocks.push(q.inside!==null?["#0089bc",t("评分参考地物","Scored feature")]:["#568e62",t("树木","Trees")]);
 if(layer==="prob")blocks.push(["#0089bc",t("颜色越深，先验越高","Deeper blue, higher prior")]);
 $("legend").innerHTML=blocks.map(([c,text])=>'<span><i style="background:'+c+'"></i>'+text+'</span>').join("")
}
function staticPanel(){
 explanation();
 buttons("signals",Object.entries(labels()).map(([k,s])=>[k,s[2]]),signal,v=>{
  signal=v;graph=null;staticPanel();render()
 })
}
function matrix(){
 const n=names();
 const present=Object.keys(n).filter(arm=>Object.values(DB.items).some(q=>q.runs[arm]));
 if(!present.includes(groupView))groupView=present[0];
 buttons("viewby",present.map(m=>[m,n[m]]),groupView,v=>{groupView=v;matrix()});
 set("matrixIntro",t("每格是一项任务。绿色通过，橙色未通过，深红表示违反物理约束。点编号回放。只有沿路、沿水任务有另外两组地图对照。",
 "Each cell is a mission. Green passed, orange missed a rule and dark red violated a physical constraint. Select a number to replay. Only follow missions have the extra prior comparisons."));
 let nAll=0,made=0,allPassed=0,failed=[],totalGroups=0;
 $("matrix").replaceChildren();
 for(const family of DB.groups){
  const list=Object.entries(DB.items).filter(([,q])=>q.group===family&&q.runs[groupView]);if(!list.length)continue;
  const el=document.createElement("div");el.className="swarm";
  let good=0;
  const strip=document.createElement("div");
  for(const [k,q] of list){
   const r=q.runs[groupView], b=document.createElement("button");
   const text=k+" · "+(r.passed?t("通过","Passed"):t("未通过","Failed"))+" · "+q.cruise+" m/s";
   b.title=text;b.setAttribute("aria-label",text);b.textContent=k.split("-").pop();b.dataset.case=k;
   b.className=(!r.safe?"issue":r.passed?"":"fail")+(k===key?" picked":"");
   b.onclick=()=>{
    const pair=pairs(q);if(!pairChoice.split("+").includes(groupView))pairChoice=pair.find(([m])=>m.split("+").includes(groupView))[0];
    show(k);$("dashboard").scrollIntoView({block:"start"})
   };
   strip.append(b);if(r.passed)good++;if(!r.safe)failed.push(k)
  }
  const title=document.createElement("b");title.textContent=strings()[family];
  const total=document.createElement("small");total.textContent=good+" / "+list.length;
  el.append(title,strip,total);$("matrix").append(el);nAll+=list.length;made+=good;if(good>.9*list.length)allPassed++;totalGroups++
 }
 set("matrixFoot",n[groupView]+" · "+made+" / "+nAll+"  ("+percent(made/nAll)+")  ·  "+allPassed+" / "+totalGroups+t(" 类超过 90%"," families above 90%")+"  ·  "+failed.length+t(" 次物理违规"," physical violations"))
}
function prepare(canvas,w,h){
 const px=Math.min(2,devicePixelRatio||1);
 const x=Math.round(w*px),y=Math.round(h*px);
 if(canvas.width!==x||canvas.height!==y){canvas.width=x;canvas.height=y}
 const context=canvas.getContext("2d");context.setTransform(px,0,0,px,0,0);return context
}
function dimensions(){
 const w=$("map").clientWidth,h=$("map").clientHeight,{tracks,q}=input;
 let left=1e6,right=-1e6,bottom=1e6,top=-1e6;
 function add(x,y){left=Math.min(left,x);right=Math.max(right,x);bottom=Math.min(bottom,y);top=Math.max(top,y)}
 for(const f of tracks)for(let i=0;i<f.n;i++)add(f.traces[0][i],f.traces[1][i]);
 [q.start,q.end,...q.via].forEach(([x,y])=>add(x,y));
 q.boxes.forEach(([a,b,c,d])=>{add(a,b);add(c,d)});
 const extent=q.parts.length===1?1000:2000;
 const k=Math.min((w-70)/Math.max(300,right-left),(h-121)/Math.max(250,top-bottom));
 const centre=(a,b,half)=>2*half>extent?extent*.5:Math.max(half,Math.min(extent-half,(a+b)/2));
 const cx=centre(left,right,w/2/k),cy=centre(bottom,top,h/2/k);
 return {w,h,k,X:x=>w*.5+(x-cx)*k,Y:y=>h*.5-(y-cy)*k}
}
function backdrop(){
 const spec=dimensions(), {w,h,k,X,Y}=spec,{parts,q}=input;
 const map=document.createElement("canvas");const c=prepare(map,w,h);
 c.fillStyle="#152a34";c.fillRect(0,0,w,h);
 for(const [tile,i,j] of parts){
  const x=X(1000*i),y=Y(1000*(j+1)),s=k*1000;
  c.drawImage(tile.im,x,y,s+.2,s+.2);
  c.fillStyle="rgba(5,23,35,.41)";c.fillRect(x,y,s,s);
  if(layer!=="survey"||q.group==="roofs"){
   const paint=document.createElement("canvas");paint.width=paint.height=200;
   const brush=paint.getContext("2d"),rgba=brush.createImageData(200,200),d=rgba.data;
   const wantWater=q.group.startsWith("river"),follow=q.inside!==null;
   for(let p=0;p<40000;p++){
    const y=Math.floor(p/200),f=tile.arr[p],index=4*(200*(199-y)+p%200);
    let color=null;
    if(layer==="prob"&&!(f&8))color=[14,172,255,225*tile.arr[p+(wantWater?40000:80000)]/(252+((f>>4)&7))];
    if(layer==="reference"&&follow&&(f&(wantWater?1:2)))color=[28,177,253,166];
    if(layer==="reference"&&!follow){
     if(f&4)color=[246,228,181,120];
     else if(f&128)color=[85,213,128,160];
    }
    if(q.group==="roofs" && f&4)color=[255,79,70,148];
    if(color)d.set(color,index)
   }
   brush.putImageData(rgba,0,0);c.imageSmoothingEnabled=false;
   c.drawImage(paint,x,y,s,s);c.imageSmoothingEnabled=true
  }
 }
 c.save();c.strokeStyle="#ff9990";c.fillStyle="#ec4d496e";c.lineWidth=1.8;
 for(const [x0,y0,x1,y1] of q.boxes){
  const x=X(x0),y=Y(y1),dx=(x1-x0)*k,dy=(y1-y0)*k;
  c.fillRect(x,y,dx,dy);c.strokeRect(x,y,dx,dy);
  c.save();c.beginPath();c.rect(x,y,dx,dy);c.clip();c.lineWidth=1;c.strokeStyle="#ffd3c19c";
  for(let off=-dy;off<dx;off+=8){c.beginPath();c.moveTo(x+off,y+dy);c.lineTo(x+off+dy,y);c.stroke()}c.restore()
 }
 c.setLineDash([6,6]);c.strokeStyle="#ffffffae";c.lineWidth=1.5;c.beginPath();c.moveTo(X(q.start[0]),Y(q.start[1]));c.lineTo(X(q.end[0]),Y(q.end[1]));c.stroke();c.restore();
 for(const [i,f] of input.tracks.entries()){
  c.strokeStyle=visual[i];c.globalAlpha=.5;c.lineWidth=1.85;
  c.beginPath();for(let p=0;p<f.n;p++)c.lineTo(X(f.traces[0][p]),Y(f.traces[1][p]));c.stroke();c.globalAlpha=1
 }
 const dist=k*100<48?200:k*100>155?50:100;
 set("distance",dist+" m");$("distance").style.width=(dist*k)+"px";
 base={...spec,map}
}

function drawMap(){
 if(!base)backdrop();
 const {map,w,h,X,Y}=base;
 const c=prepare($("map"),w,h);c.drawImage(map,0,0,w,h);
 const {q,tracks}=input;
 c.lineJoin="round";c.lineCap="round";
 const placed=[];
 function mark(pt,title){
  const x=X(pt[0]),y=Y(pt[1]);
  c.beginPath();c.arc(x,y,7,0,2*Math.PI);c.fillStyle="#102a34";c.fill();
  c.lineWidth=2;c.strokeStyle="#fff";c.stroke();
  c.fillStyle="#fff";c.font="600 11px system-ui";c.textAlign="center";c.textBaseline="middle";c.fillText(title,x,y)
 }
 for(const i of [1,0]){
  const f=tracks[i],pos=Math.min(clock,f.n-1);
  c.beginPath();
  for(let j=0;j<=pos;j++)c.lineTo(X(f.traces[0][j]),Y(f.traces[1][j]));
  if(i===1)c.setLineDash([7,6]);else c.setLineDash([]);
  c.lineWidth=i===1?7:5;c.strokeStyle="#112637ce";c.stroke();
  c.lineWidth=i===1?4.6:3;c.strokeStyle=visual[i];c.stroke();
  c.setLineDash([]);
  for(const [time] of f.events){
   const j=Math.min(f.n-1,time);
   c.beginPath();c.arc(X(f.traces[0][j]),Y(f.traces[1][j]),time===pos?7:4,0,Math.PI*2);
   c.fillStyle="#291551";c.lineWidth=1.4;c.strokeStyle=visual[i];c.globalAlpha=time>pos?.6:1;c.fill();c.stroke();c.globalAlpha=1
  }
  placed[i]=[X(f.traces[0][pos]),Y(f.traces[1][pos]),-f.traces[3][pos]]
 }
 mark(q.start,"S");mark(q.end,"G");q.via.forEach((p,i)=>mark(p,String(i+1)));
 const same=Math.hypot(placed[0][0]-placed[1][0],placed[0][1]-placed[1][1])<15;
 for(const i of [1,0]){
  const [x,y,yaw]=placed[i];c.save();c.translate(x,y);c.rotate(yaw);
  const size=same&&i===1?1.42:1;c.scale(size,size);
  c.lineWidth=1.7;c.strokeStyle="#0c2331";c.fillStyle=visual[i];c.beginPath();
  c.moveTo(13,0);c.lineTo(-9,-8);c.lineTo(-5,0);c.lineTo(-9,8);c.closePath();c.fill();c.stroke();c.restore()
 }
}
function series(f){return signal==="yaw"?f.degrees:f.traces[labels()[signal][0]]}
function plotBase(){
 const w=$("plot").clientWidth,h=$("plot").clientHeight;
 const chart=document.createElement("canvas"),c=prepare(chart,w,h),{q,tracks}=input;
 const lines=tracks.map(series);
 const target=signal==="speed"?q.cruise:signal==="jerk"?3.5:signal==="acc"?2.5:null;
 let lo=signal==="z"||signal==="yaw"?Infinity:0,hi=target??-Infinity;
 for(const data of lines)for(const x of data){lo=Math.min(x,lo);hi=Math.max(x,hi)}
 if(hi-lo<.5){lo-=1;hi+=1}
 const step=(hi-lo)/15;
 lo-=step;hi+=step;
 const X=p=>38+(w-48)*p/endTime,Y=v=>h-19-(h-31)*(v-lo)/(hi-lo);
 c.font="10px ui-monospace,monospace";c.fillStyle="#536970";c.textBaseline="middle";c.textAlign="right";
 for(let i=0;i<3;i++){
  const v=lo+step+(hi-lo-2*step)*i/2,y=Y(v);
  c.strokeStyle="#d3dfd8";c.lineWidth=1;
  c.fillText(v.toFixed(hi-lo<=10?1:0),32,y);
  c.beginPath();c.moveTo(X(0),y);c.lineTo(X(endTime),y);c.stroke()
 }
 c.textAlign="center";
 const ticks=w<440?4:8;
 for(let i=0;i<=ticks;i++){
  const time=Math.round(endTime*i/ticks);
  c.fillText(Math.round(time/10)+"s",Math.min(w-15,X(time)),h-6);
 }
 if(target!==null){
  c.strokeStyle="#80948c";c.setLineDash([4,5]);c.beginPath();c.moveTo(38,Y(target));c.lineTo(w-10,Y(target));c.stroke();c.setLineDash([])
 }
 for(const i of [1,0]){
  const data=lines[i];
  c.strokeStyle=ink[i];c.fillStyle=ink[i];c.lineWidth=i===1?2.4:1.65;
  c.setLineDash(i===1?[5,4]:[]);
  c.beginPath();for(let j=0;j<data.length;j++)c.lineTo(X(j),Y(data[j]));c.stroke();c.setLineDash([]);
  for(const [p] of tracks[i].events){
   c.globalAlpha=.25;c.fillRect(X(p),4,1,h-22);c.globalAlpha=1;
   c.beginPath();c.arc(X(p),Y(data[p]),2.8,0,2*Math.PI);c.fill()
  }
 }
 graph={chart,w,h,X,Y,lines}
}
function drawPlot(){
 if(!graph)plotBase();
 const {chart,w,h,X,Y,lines}=graph,c=prepare($("plot"),w,h);
 c.clearRect(0,0,w,h);c.drawImage(chart,0,0,w,h);
 c.fillStyle="#173944b3";c.fillRect(X(clock)-.7,2,1.4,h-20);
 const unit=labels()[signal][1];
 $("readouts").innerHTML=lines.map((data,i)=>{
  const v=data[clock];
  if(v!==undefined){
   c.beginPath();c.arc(X(clock),Y(v),4,0,Math.PI*2);
   c.fillStyle=ink[i];c.fill();c.lineWidth=1.3;c.strokeStyle="white";c.stroke()
  }
  return '<span style="color:'+ink[i]+'">'+(v===undefined?t("已结束","Ended"):v.toFixed(signal==="yaw"?1:2)+" "+unit)+'</span>'
 }).join("")
}
function jump(){
 const events=input.events;
 return events.find(([k])=>k>clock)||events[0]
}
function render(){
 if(!input)return;
 clock=Math.max(0,Math.min(endTime,Math.round(clock)));
 $("cursor").value=clock;
 set("clock",fmt(clock/10)+" / "+fmt(endTime/10)+" s");
 if(input.events.length){
  const [n,why,i]=jump(),when=n<=clock?t("回到 ","Back to "):"";
  const reasons={frontier:t("视野边缘","frontier"),horizon:t("计划距离","horizon"),blocked:t("遮挡","blocked"),"new risk":t("新风险","risk"),checkpoint:t("途经点","checkpoint"),"goal visible":t("终点可见","goal visible"),"after braking":t("制动后","after braking"),deviation:t("偏移","deviation")};
  $("change").style.color=ink[i];set("change",when+fmt(n/10)+" s · "+(reasons[why]||why))
 }
 changeState();drawMap();drawPlot()
}
function run(on){
 if(!input)return;
 if(on&&clock>=endTime)clock=0;
 running=on;instant=performance.now();
 changeState()
}
function loop(time){
 if(running&&input){
  const ticks=Math.floor((time-instant)*Number($("rate").value)/100);
  if(ticks>0){
   instant+=100*ticks/Number($("rate").value);
   clock=Math.min(endTime,clock+ticks);
   if(clock===endTime)run(false);render()
  }
 }
 requestAnimationFrame(loop)
}
function next(direction){
 const keys=Object.keys(DB.items).filter(k=>DB.items[k].group===DB.items[key].group);
 show(keys[(keys.indexOf(key)+direction+keys.length)%keys.length])
}
$("prev").onclick=()=>next(-1);$("next").onclick=()=>next(1);
$("case").onchange=e=>show(e.target.value);
$("family").onchange=e=>show(Object.keys(DB.items).find(k=>DB.items[k].group===e.target.value));
$("pair").onchange=e=>{pairChoice=e.target.value;show(key,clock)};
$("style").onchange=e=>{layer=e.target.value;base=null;explanation();render()};
$("lang").onclick=()=>{zh=!zh;overview();selectPair();staticPanel();matrix();base=graph=null;render()};
$("play").onclick=()=>run(!running);
$("cursor").oninput=e=>{run(false);clock=Number(e.target.value);render()};
$("finish").onclick=()=>{run(false);clock=endTime;render()};
$("event").onclick=()=>{run(false);clock=jump()[0];render()};
function scrub(e){
 if(!graph)return;
 const b=$("plot").getBoundingClientRect();
 run(false);clock=Math.round((e.clientX-b.left-38)*endTime/(b.width-48));render()
}
$("plot").onpointerdown=e=>{$("plot").setPointerCapture(e.pointerId);scrub(e)};
$("plot").onpointermove=e=>{if($("plot").hasPointerCapture(e.pointerId))scrub(e)};
new ResizeObserver(()=>{base=graph=null;render()}).observe($("stage"));
document.addEventListener("visibilitychange",()=>{if(document.hidden)run(false)});
overview();
const first=Object.hasOwn(DB.items,params.get("case"))?params.get("case"):
 ["river_box-01","road-03","low-01"].find(k=>DB.items[k])||Object.keys(DB.items)[0];
pairChoice=(params.get("arms")||"").replace(" ","+");
const at=params.has("at")&&Number.isFinite(Number(params.get("at")))?10*Number(params.get("at")):null;
show(first,at);requestAnimationFrame(loop);

