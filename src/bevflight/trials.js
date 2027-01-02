"use strict";
const $=id=>document.getElementById(id), Q=new URLSearchParams(location.search);
const F=window.FLIGHTS,items=F.items,ids=Object.keys(items),groups=[...new Set(ids.map(k=>items[k].group))];
const offline=!!window.NEARBY;
const site=offline?"https://juliusju572.github.io/bev-flight/":"";
const root="https://github.com/JuliusJu572/bev-flight/blob/v0.2.0/reports/expansion/";
const suffix=key=>key.split("-").at(-1);
const display=(key)=>F.names[items[key].group][zh?1:0]+" "+suffix(key);
const mint="#67f6cd",copper="#ffb952",strokes=[mint,copper],dark=["#007560","#b34b08"];
const clamp=(n,l,r)=>Math.min(r,Math.max(l,n)),n=(v,d=1)=>v==null?"—":v.toFixed(d),pc=(f)=>f==null?"—":n(f*100,1)+"%";
const set=(k,v)=>$(k).textContent=v;
const choice=(id,pairs,selected)=>$(id).replaceChildren(...pairs.map(([name,label])=>new Option(label,name,false,selected===name)));
function toggles(node,names,current,apply) {
 $(node).replaceChildren(...names.map(([k,label])=>{
    const b=document.createElement("button"); b.innerHTML=label;b.dataset.key=k;
    b.setAttribute("aria-pressed",String(current===k));b.onclick=()=>apply(k);return b
 }))
}
let zh=Q.get("lang")!=="en";
const t=(z,e)=>zh?z:e;
const C=Math.cos,S=Math.sin,PI=Math.PI;
let key="",item,loaded=null,tracks=[],end=0,time=0,last=0,playing=false,pending=false,ticket=0;
let graphMode="speed",mode="pair",layer="both",orbit=0,tilt=0,zoom=1;
const names=["Lite","FP8-fit"];
const film=$("film"),sky=$("sky"),overlay=$("overlay"),hud=overlay.getContext("2d"),graph=$("graph");
let gl,world,air,region,localBlock=null,dead=false;
const a2b=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0));
async function decompress(code){
  const stream=new Blob([a2b(code)]).stream().pipeThrough(new DecompressionStream("gzip"));
  return new Uint8Array(await new Response(stream).arrayBuffer())
}
async function unpack(run){
 const raw=await decompress(run.track),columns=F.scale.length,len=raw.length/(columns*4);
 if(!Number.isInteger(len)||len!==Math.round(run.time*10)+1)throw Error("Invalid clock");
 const rows=Array.from({length:len},()=>new Float64Array(columns));
 for(let j=0;j<columns;j++){
   let value=0;
   for(let i=0,k=j*4*len;i<len;i++){
     value+=raw[k+i]|raw[k+i+len]<<8|raw[k+i+len*2]<<16|raw[k+i+len*3]<<24;
     rows[i][j]=value/F.scale[j]
   }
 }
 return rows
}
const angle=a=>Math.atan2(S(a),C(a));
function position(rows,seconds) {
 const u=clamp(seconds*10,0,rows.length-1),i=Math.floor(u),a=rows[i],b=rows[Math.min(rows.length-1,i+1)];
 return [...a].map((v,j)=>v+(u-i)*(j===3?angle(b[j]-v):b[j]-v))
}
const currentPlan=(i,at)=>item.runs[i].events.filter(e=>e[0]*.1<=at+1e-6).at(-1);
const titleFor=(r)=>!r.safe?t("检查失败","Unsafe"):r.passed?t("任务通过","Passed"):r.status==="arrived"?t("仅到达","Arrival only"):t("未到达","No arrival");
const distance=(a,b)=>Math.hypot(...V3.sub(a,b));
const peakKey=k=>items[k].stats.peak_m;
const initial=ids.find(k=>!items[k].runs.every(r=>r.passed))||[...ids].sort((a,b)=>peakKey(b)-peakKey(a))[0];
function links(){
 for(const [id,label,path] of [["home",null,zh?"index.html":"en.html"],["article",t("读博客","Article"),zh?"index.html":"en.html"],
   ["routes",t("任务库","Mission library"),"districts.html"],["runtime",t("部署实验","Deployment"),"runtime.html"]]){
   $(id).href=site+path+"?lang="+(zh?"zh":"en");
   if(label)set(id,label)
 }
 for(const [id,label,file] of [["protocol",t("飞行前锁定的协议","Frozen protocol"),"protocol"],["lite",t("Lite 原始记录","Lite log"),"lite"],["fp8",t("FP8-fit 原始记录","FP8-fit log"),"fp8fit"]]){
   $(id).href=root+file+".json";set(id,label+" ↗")
 }
}
function strings(){
 links();
 document.documentElement.lang=zh?"zh-CN":"en";
 set("lang",t("EN","中文"));
 set("heading",t("换一套感知，飞机会换条路吗？","Would a different model change the route?"));
 document.title=$("heading").textContent+" · BEV Flight";
 set("kicker","ZÜRICH   /   "+ids.length+t(" 组配对飞行"," PAIRED FLIGHTS"));
 set("intro",t("同一起点、同一指令、同一副机体。拖动画面改变视角，点击曲线，检查两条航迹何时分开。","Same launch, instruction and airframe. Drag to orbit or pick a moment on the graph to inspect a split."));
 $("identity").innerHTML="<b>"+F.summary.within_one_metre_throughout+" / "+ids.length+"</b><br>"+t("全程相距不超过 1 m","Stayed within 1 m");
 set("credit","©swisstopo  ·  "+t("苏黎世三维仿真，机体图标已放大","Zürich simulation, aircraft enlarged for display"));
 set("peak",t("定位最大偏差","Largest gap"));
 set("gapLabel",t("此刻两机相距","Separation now"));
 $("prev").title=t("上一条","Previous route");$("next").title=t("下一条","Next route");
 set("scoreTitle",t("飞完之后，按任务打分","Scoring the completed flight"));
 set("imageTitle",t("起飞瞬间，两台模型看到了什么？","The first observation"));
 set("introImage",t("每张图上排是前视，下排是下视。两行都来自第 0 秒的原始记录。语义和深度取模型输出。","The front camera is above the nadir camera. Both come from the logged launch frame. Class and depth are predictions."));
 set("all",t("挑一条线路","Choose a flight"));
 const sort=$("sort").value||"type";
 choice("sort",[["type",t("按任务顺序","Task order")],["gap",t("按最大偏差","Largest gap first")],["class",t("按首帧类别分歧","Most label disagreement")],["miss",t("优先查看未通过","Failures first")]],sort);
 set("caveat",t("每个按钮显示任务代号和两架次的最大三维间距。深色表示正在查看，橙框表示至少一组未通过。飞行按同一仿真时钟对齐，先结束的一架保留最后位置。停留造成的间距也算在内。这是系统对照，包含相机数量、语义推理和融合方式的变化。精度格式单独比较见部署实验。",
 "Each button gives the task ID and maximum 3D separation. A dark button is selected. An orange border flags at least one failure. The same simulation clock drives both flights, with the earlier finisher held at its last position. Differences include timing, camera count, semantic inference and fusion. See Deployment to isolate numerical precision."));
 choice("measure",signals().map(([k,name,unit])=>[k,name+" · "+unit]),graphMode);
 toggles("families",groups.map(g=>[g,F.names[g][zh?1:0]+"<span>"+ids.filter(k=>items[k].group===g).length+"</span>"]),item.group,g=>openCase(ids.find(k=>items[k].group===g)));
 choice("select",ids.map(k=>[k,display(k)]),key);
 const s=item.stats;
 set("title",display(key));set("meta",item.tile+"  /  "+item.speed+" m/s  /  "+(item.perturb?t("曝光与噪声","Exposure + noise"):t("原图","Clean")));
 $("signature").innerHTML="<b>"+key+" · "+item.tile+"</b><br>"+t("直线","Direct")+" "+n(item.chord,0)+" m · "+t("高度","Z")+" "+(item.height[0]===item.height[1]?item.height[0]:item.height.join("–"))+" m";
 $("key").innerHTML='<span><i class="a"></i>Lite</span><span><i class="b"></i>FP8-fit</span><span><i class="plan"></i>'+t("当前规划","Current plan")+"</span>";
 const notice= {
  low:t("保持定高。从建筑间找通路，不能靠拉高来跳过障碍。","Hold altitude throughout. Find a gap between buildings without climbing."),
  canopy:t("穿过树冠和建筑之间的低空通道，按实际表面检查碰撞。","Find a low passage through trees and buildings. The simulation checks contact with the surface."),
  double:t("禁飞区限制整个高度范围。红框标出范围，不能穿越或从上方跨过。","Red outlines mark exclusion zones that apply at all altitudes. The path must go around."),
  roofs:t("屋顶上空全程禁飞。楼顶周围的 5 m 外扩带仍是可通行的高代价区域。","Overflight of roofs is forbidden. The outer 5 m risk band remains passable at a higher cost."),
  relief:t("飞行高度跨越大落差。切换下方的垂直速度曲线看爬升和下降。","Climb or descend across a large height change. Choose vertical speed below to inspect the manoeuvre."),
  checkpoints:t("依次到达编号巡检点。错过任何一站，即使抵达终点也不能通过。","Visit the numbered checkpoints in order. Skipping a stop fails the flight even after arrival.")
 };
 set("note",notice[item.group]||t("同一份航片概率先验引导两组。需要到达并有至少 80% 里程在目标地物 20 m 内，直飞仅有 "+pc(item.direct_share)+"。","Both share the same aerial RGB prior. Arrive with ≥80% of the path within 20 m of the feature. A straight line scores "+pc(item.direct_share)+"."));
 set("worst",t("最大 ","Max ")+n(s.peak_m)+" m / "+n(s.peak_at_s)+" s");
 $("peak").disabled=s.same;
 set("scoreText",t("包括起步和悬停。5 m 是软风险带，进入不扣除任务。完成判定还要检查碰撞、禁区、机体约束和任务条件。","Measured from launch through hover. Entering the soft 5 m risk band is allowed. The score checks contacts, fences, dynamics and task conditions."));
 set("legend",t("短竖线含首次规划，重规划计数从第二条开始。点击图上任意时刻可暂停检查。两条曲线完全重合时能看到虚线下的绿色。","Ticks include the initial plan. Replans exclude it. Click to pause at any sample. Green shows through the dashed line where traces coincide."));
 $("photos").replaceChildren(...item.runs.map((r,i)=>{
   const box=document.createElement("div"),im=new Image();
   box.innerHTML="<b>"+names[i]+"</b><div class='strip-top'><span>RGB</span><span>"+t("语义","Class")+"</span><span>"+t("深度","Depth")+"</span></div>";
   im.src="data:image/webp;base64,"+r.image;im.alt=names[i]+t(" 首帧"," at launch");box.append(im);return box
 }));
 $("details").innerHTML=[s.cells+t(" 个共同可见格"," visible cells"),s.different+t(" 格类别不同"," labels differ"),t("顶高平均绝对差 ","mean |Δtop| ")+n(s.top_delta_m,3)+" m"].map(v=>"<span>"+v+"</span>").join("");
 set("rgb",(s.max_dn===0?t("两组前视、下视 RGB 逐像素相同。","The front and nadir RGB match exactly. "):t("起点与随机种子相同。相机数量不同会改变扰动采样，RGB 通道值平均相差 "+n(s.input_delta,2)+" / 255。","Same start and seed. Different camera counts affect the noise stream. Mean absolute RGB difference is "+n(s.input_delta,2)+" / 255. "))+t("格子差异只统计起飞时刻，不能据此判定谁识别错了。","Launch-cell differences alone do not establish which predictor was correct."));
 table();selectList();controls();
}

function table(){
 const both=(name,fn)=>"<tr><th scope='row'>"+name+"</th>"+item.runs.map(r=>"<td>"+fn(r)+"</td>").join("")+"</tr>";
 const head=label=>"<thead><tr><th>"+label+"</th><th>Lite</th><th>FP8-fit</th></tr></thead>";
 $("outcomes").innerHTML=head(t("全程指标","Whole flight"))+"<tbody>"+
  both(t("任务判定","Task"),titleFor)+
  both(t("里程","Distance"),r=>n(r.distance)+" m")+
  both(t("耗时","Duration"),r=>n(r.time)+" s")+
  (item.runs[0].share!=null?both(t("走廊里程占比","Corridor share"),r=>pc(r.share)):"")+
  both(t("风险带内","Inside risk band"),r=>n(r.band)+" s")+
  both(t("航向累计变化","Yaw travel"),r=>n(r.yaw)+"°")+
  both(t("巡航占比","Cruise share"),r=>pc(r.cruise))+
  both(t("舒适度代价 RMS","Comfort cost RMS"),r=>n(r.comfort,3))+
  both(t("重规划 / 观测","Replans / scans"),r=>r.calls+" / "+r.observations)+
  both(t("搜索扩展数","Expanded states"),r=>r.expanded.toLocaleString("en-US"))+"</tbody>";
 const labels=[t("水平速度","Horizontal"),t("离地高度","Above ground"),t("垂直速度","Vertical"),t("横向加速度","Lateral acc."),t("加加速度","Jerk"),t("规划次数","Plans so far")];
 $("live").innerHTML=head(t("当前时刻","At cursor"))+"<tbody>"+labels.map((v,i)=>"<tr><th>"+v+"</th><td id='v0-"+i+"'></td><td id='v1-"+i+"'></td></tr>").join("")+
   both(t("全程判定","Task result"),r=>"<span class='status'>"+titleFor(r)+"</span>")+"</tbody>";
}
function selectList(){
 const sort=$("sort").value;
 const rank=k=>sort==="gap"?peakKey(k):sort==="class"?items[k].stats.different/items[k].stats.cells:sort==="miss"?items[k].runs.filter(r=>!r.passed).length:0;
 $("choices").replaceChildren(...[...ids].sort((a,b)=>rank(b)-rank(a)).map(k=>{
  const r=items[k],b=document.createElement("button");
  b.innerHTML="<b>"+k+"</b><span>"+n(peakKey(k),0)+" m</span>";
  b.setAttribute("aria-pressed",String(k===key));b.title=display(k)+" · "+r.runs.map(titleFor).join(" / ");
  if(!r.runs.every(f=>f.passed))b.className="miss";
  b.onclick=()=>{openCase(k);$("bench").scrollIntoView({block:"start"})};
  return b
 }))
}
function controls(){
 toggles("views",[["pair",t("双机","Pair")],["wide",t("全程","Route")],["a",t("跟随 A","Chase A")],["b",t("跟随 B","Chase B")]],mode,k=>{mode=k;orbit=tilt=0;zoom=1;controls();address();invalidate()});
 toggles("layers",[["both",t("叠加","Overlay")],["a","A · Lite"],["b","B · FP8-fit"]],layer,k=>{layer=k;controls();invalidate()});
 set("play",playing?t("暂停","Pause"):t("播放","Play"));$("play").setAttribute("aria-pressed",String(playing))
}
function setRunning(enable){
 playing=enable;last=0;controls();if(!enable)address();invalidate()
}
function seek(seconds){
 time=clamp(Number(seconds)||0,0,end);setRunning(false)
}
function live(states){
 $("pos").value=time;
 set("time",n(time)+" / "+n(end)+" s");
 set("gap",n(distance(...states),2)+" m");
 states.forEach((p,j)=>{
   const count=item.runs[j].events.filter(v=>v[0]<=time*10+.0001).length;
   [n(Math.hypot(p[5],p[6]))+" m/s",n(p[4])+" m",n(p[7])+" m/s",n(p[9],2)+" m/s²",n(Math.hypot(...p.slice(11,14)),2)+" m/s³",
     count+" / "+item.runs[j].events.length].forEach((v,i)=>set("v"+j+"-"+i,v))
 })
}
function signals(){
 return [
   ["speed",t("水平速度","Horizontal speed"),"m/s",s=>Math.hypot(s[5],s[6])],
   ["agl",t("离地高度","Above ground"),"m",s=>s[4]],
   ["climb",t("垂直速度","Vertical speed"),"m/s",s=>s[7]],
   ["long",t("纵向加速度","Forward acceleration"),"m/s²",s=>s[8]],
   ["lat",t("横向加速度","Lateral acceleration"),"m/s²",s=>s[9]],
   ["up",t("垂直加速度","Vertical acceleration"),"m/s²",s=>s[10]],
   ["jf",t("纵向加加速度","Forward jerk"),"m/s³",s=>s[11]],
   ["jl",t("横向加加速度","Lateral jerk"),"m/s³",s=>s[12]],
   ["ju",t("垂直加加速度","Vertical jerk"),"m/s³",s=>s[13]],
   ["jerk",t("合加加速度","Jerk magnitude"),"m/s³",s=>Math.hypot(s[11],s[12],s[13])],
 ]
}
function size(canvas,dpi) {
 const [w,h]=[canvas.clientWidth,canvas.clientHeight],px=Math.max(1,Math.round(w*dpi)),py=Math.max(1,Math.round(h*dpi));
 if(canvas.width!==px||canvas.height!==py){canvas.width=px;canvas.height=py}
 return [w,h]
}
let series;
function levels(){
 const read=signals().find(v=>v[0]===graphMode)[3];
 const values=tracks.map(r=>r.map(read));
 let hi=Math.max(.1,...values[0],...values[1],graphMode==="speed"?item.speed:0);
 let lo=Math.min(0,...values[0],...values[1]);
 const step=hi-lo>10?1:.1;hi=Math.ceil(hi/step)*step;lo=Math.floor(lo/step)*step;
 series={read,values,hi,lo}
}
function plot(states){
 const d=Math.min(devicePixelRatio||1,2),[w,h]=size(graph,d),ctx=graph.getContext("2d");
 ctx.setTransform(d,0,0,d,0,0);ctx.clearRect(0,0,w,h);
 const {read,values,hi,lo}=series;
 const X=s=>40+(w-56)*s/end, Y=v=>18+(h-47)*(hi-v)/(hi-lo);
 ctx.font="11px ui-monospace, monospace";ctx.textAlign="right";ctx.lineWidth=1;
 for(const level of [lo,(lo+hi)/2,hi]){
  const y=Y(level);
  ctx.fillStyle="#557072";ctx.fillText(n(level,1),34,y+4);
  ctx.strokeStyle="#dde5df";ctx.beginPath();ctx.moveTo(40,y);ctx.lineTo(w-16,y);ctx.stroke()
 }
 if(graphMode==="speed"){
   ctx.strokeStyle="#5c7081";ctx.setLineDash([3,5]);ctx.beginPath();ctx.moveTo(40,Y(item.speed));ctx.lineTo(w-16,Y(item.speed));ctx.stroke();ctx.setLineDash([])
 }
 ctx.textAlign="center";
 const m=w<480?3:6;
 for(let i=0;i<=m;i++){
   ctx.textAlign=i===m?"right":"center";const v=end*i/m;
   ctx.fillText(n(v,i===m?1:0)+"s",X(v),h-9)
 }
 values.forEach((seq,i)=>{
   ctx.strokeStyle=dark[i];ctx.fillStyle=dark[i];
   ctx.lineWidth=2;
   for(const e of item.runs[i].events)ctx.fillRect(X(.1*e[0]),3+7*i,2.5,6);
   ctx.lineWidth=i?2.2:2.6;ctx.setLineDash(i?[5,4]:[]);ctx.beginPath();
   for(let j=0;j<seq.length;j++)ctx.lineTo(X(j*.1),Y(seq[j]));
   ctx.stroke();ctx.setLineDash([]);
 });
 ctx.beginPath();ctx.lineWidth=1.5;ctx.strokeStyle="#0d2933";ctx.moveTo(X(time),1);ctx.lineTo(X(time),h-26);ctx.stroke();
 states.forEach((s,i)=>{
   if(time>item.runs[i].time+.01)return;
   ctx.fillStyle=dark[i];ctx.beginPath();ctx.arc(X(time),Y(read(s)),i?3:5,0,2*PI);ctx.fill();
 });
}
function makeAircraft(gl){
 // The two histories keep their own measured attitudes. Symbol size adapts to camera distance.
 const vs=`attribute vec3 point,normal,ink;
 uniform vec3 origin,look,right,down;
 uniform vec2 scale;
 varying vec3 color;
 void main(){
   vec3 a=point-origin;
   float z=dot(a,look);
   gl_Position=vec4(scale*vec2(dot(a,right),-dot(a,down)),1.00008*z-.800032,z);
   color=ink*(.5+.52*abs(dot(normal,normalize(vec3(.36,.21,.9)))));
 }`;
 const fs=`precision mediump float;varying vec3 color;void main(){gl_FragColor=vec4(color,1.);}`;
 const program=gl.createProgram();
 for(const [kind,code] of [[gl.VERTEX_SHADER,vs],[gl.FRAGMENT_SHADER,fs]]){
  const sh=gl.createShader(kind);gl.shaderSource(sh,code);gl.compileShader(sh);
  if(!gl.getShaderParameter(sh,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(sh));
  gl.attachShader(program,sh);gl.deleteShader(sh)
 }
 gl.linkProgram(program);if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(program));
 const geometry=new Mesh(),buf=gl.createBuffer(),u={};
 for(const k of ["origin","look","right","down","scale"])u[k]=gl.getUniformLocation(program,k);
 const a=["point","normal","ink"].map(k=>gl.getAttribLocation(program,k));
 return (cam,states,radius)=>{
   gl.useProgram(program);gl.bindBuffer(gl.ARRAY_BUFFER,buf);
   for(const k of ["look","right","down"])gl.uniform3fv(u[k],cam[k]);
   gl.uniform3fv(u.origin,cam.eye);gl.uniform2fv(u.scale,cam.scale);
   geometry.start();
   for(const i of [0,1]){
     if(!enabled(i))continue;
     if(i&&enabled(0)&&distance(...states)<.16)continue;
     const p=states[i],q=[time,p[0],p[1],p[2],p[3]];q[17]=p[14];q[18]=p[15];
     const start=geometry.size;
     airplane(geometry,q,radius);
     const tone=i?[1,.73,.34]:[.37,1,.86];
     for(let j=start+6;j<geometry.size;j+=10){
       if(geometry.data[j+1]>.63&&geometry.data[j+2]>.46)for(let k=0;k<3;k++)geometry.data[j+k]=tone[k]
     }
   }
   gl.bufferData(gl.ARRAY_BUFFER,geometry.data.subarray(0,geometry.size),gl.DYNAMIC_DRAW);
   a.forEach((id,i)=>{gl.enableVertexAttribArray(id);gl.vertexAttribPointer(id,3,gl.FLOAT,false,40,12*i)});
   gl.drawArrays(gl.TRIANGLES,0,geometry.size/10);a.forEach(k=>gl.disableVertexAttribArray(k))
 }
}
const enabled=i=>layer==="both"||(layer==="a"?i===0:i===1);
const mean3=(a,b)=>V3.mul(V3.add(a,b),.5);
function bearing(i){
 let x=0,y=0;
 for(let dt=-20;dt<=20;dt+=2){
   const w=22-Math.abs(dt),q=tracks[i][clamp(Math.round(time*10)+dt,0,tracks[i].length-1)];
   x+=w*C(q[3]); y+=w*S(q[3]);
 }
 return Math.atan2(y,x)
}
function camera(states,w,h) {
 let anchor,dist,yaw,inc;
 const wide=mode==="wide",pair=mode==="pair",span=distance(...states);
 let f=Math.max(.58*w,.86*h),i=mode==="b"?1:0;
 if(wide){
    const all=[...tracks[0],...tracks[1],...item.via,item.goal,item.start];
    const bounds=[0,1,2].map(j=>{const v=all.map(s=>s[j]);return [Math.min(...v),Math.max(...v)]});
    anchor=bounds.map(([a,b])=>(a+b)*.5);
    const [dx,dy,dz]=bounds.map(([a,b])=>b-a);
    inc=1.17;yaw=PI/2;dist=Math.max(105,1.47*f*Math.max(dx/w,dy/h)+dz*.43)
 }else if(pair){
    anchor=mean3(...states);
    const delta=V3.sub(item.goal,item.start);
    yaw=Math.atan2(delta[1],delta[0])+.45;inc=.77;
    dist=96+span*f/Math.min(w,h)*1.32;
 }else{
    yaw=bearing(i)+.34;inc=.54;
    anchor=V3.add(states[i],[7*C(yaw),7*S(yaw),-2.6]);dist=53;
 }
 yaw+=orbit;inc=clamp(inc+tilt,.14,1.55);dist=clamp(dist*zoom,24,2900);
 const look=[C(inc)*C(yaw),C(inc)*S(yaw),-S(inc)],right=[S(yaw),-C(yaw),0],down=V3.cross(look,right);
 const eye=V3.sub(anchor,V3.mul(look,dist));
 return {eye,look,right,down,scale:[2*f/w,2*f/h],focal:f,dist}
}
function annotations(cam,states,w,h){
 const c=hud,dot=V3.dot;
 const proj=p=>{
   const v=V3.sub(p,cam.eye),z=dot(v,cam.look);
   if(z<=.65)return null;
   return [w*.5+dot(v,cam.right)*cam.focal/z,h*.5+dot(v,cam.down)*cam.focal/z]
 };
 const line=(pts,color,weight,dash=[])=>{
   c.beginPath();let prev=false;
   for(const p of pts){
      const s=proj(p);
      if(!s){prev=false;continue}
      if(prev)c.lineTo(...s);else c.moveTo(...s);
      prev=true
   }
   c.setLineDash(dash);c.strokeStyle="rgba(6,28,35,.59)";c.lineWidth=weight+2.4;c.stroke();
   c.strokeStyle=color;c.lineWidth=weight;c.stroke();c.setLineDash([])
 };
 const tag=(p,label,color,offset=0)=>{
    const s=proj(p);if(!s)return;
    const [x,y]=s;
    if(x<0||x>w||y>h||y<0)return;
    c.textAlign="center";c.font="bold 12px ui-sans-serif, sans-serif";
    const width=10+c.measureText(label).width,tx=clamp(x,width*.5+2,w-width*.5-2),ty=clamp(y-24+offset,11,h-13);
    c.strokeStyle=color;c.lineWidth=1.35;c.beginPath();c.moveTo(x,y);c.lineTo(tx,ty);c.stroke();
    c.fillStyle="#08202ee8";c.beginPath();c.roundRect(tx-width*.5,ty-11,width,21,5);c.fill();
    c.fillStyle=color;c.fillText(label,tx,ty+4)
 };
 c.lineCap="round";c.lineJoin="round";
 for(const [x,y,u,v] of item.boxes){
   const block=z=>[[x,y,z],[u,y,z],[u,v,z],[x,v,z],[x,y,z]];
   const base=block(item.height[0]-3),top=block(item.height[1]+6);
   line(top,"#ff6d69",2,[6,4]);line(base,"#ff9386",1);
   for(let i=0;i<4;i++)line([base[i],top[i]],"#ff7667",1.5);
   tag(top[0],t("禁飞","NO FLY"),"#ff9386")
 }
 for(const i of [0,1])if(enabled(i)){
   const route=tracks[i],p=states[i],q=Math.min(route.length-1,Math.floor(time*10)),plan=currentPlan(i,time);
   if(plan&&time<item.runs[i].time){
     const pts=plan[3].map(v=>V3.mul(v,.1));
     let k=0,gap=Infinity;
     for(let j=0;j<pts.length;j++){
       const d=distance(pts[j],p);if(d<gap){k=j;gap=d}
     }
     line([p,...pts.slice(k+1)],strokes[i],1.9,i?[4,7]:[10,6])
   }
   const trail=[];
   for(let k=0;k<=q;k+=2)trail.push(route[k]);trail.push(p);
   line(trail,strokes[i],layer==="both"?(i?2.3:5.5):3.6);
 }
 tag(item.goal,t("终点","GOAL"),"#fff");
 tag(item.start,t("起点","START"),"#e1ffed",40);
 item.via.forEach((p,i)=>tag(p,String(i+1),"#ffde86"));
 const same=distance(...states)<.16&&layer==="both";
 if(same)tag(states[0],"A + B","#f6fff8",-15);
 else {
   for(const i of [0,1])if(enabled(i)){
     tag(states[i],(i?"B":"A")+(time>item.runs[i].time?t(" · 结束"," · END"):""),strokes[i],i?58:-10)
   }
 }
}
function draw(){
 if(!loaded||!world||tracks.length!==2)return;
 const states=tracks.map(s=>position(s,time));
 live(states);plot(states);
 if(!gl||gl.isContextLost())return;
 const d=Math.min(devicePixelRatio||1,1.65,1560/Math.max(1,sky.clientWidth));
 const [w,h]=size(sky,d);size(overlay,d);
 const cam=camera(states,w,h);
 gl.viewport(0,0,sky.width,sky.height);gl.clearColor(.63,.79,.82,1);
 gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
 world.scene(loaded,{...cam,focal:cam.focal*d});
 air(cam,states,clamp((mode==="wide"?.006:mode==="pair"?.010:.016)*cam.dist*570/Math.max(320,cam.focal),.44,mode==="wide"?4.1:1.35));
 hud.setTransform(d,0,0,d,0,0);hud.clearRect(0,0,w,h);annotations(cam,states,w,h)
}
function render(ts){
 pending=false;
 if(playing&&last&&!document.hidden){
   time=Math.min(end,time+Math.min((ts-last)/1000,.16)*parseFloat($("rate").value));
   if(time>=end)setRunning(false)
 }
 last=ts;draw();
 if(playing&&!document.hidden)invalidate()
}
function invalidate(){if(!pending){pending=true;requestAnimationFrame(render)}}
let waitingBlocks=new Map();
window.blockLoaded=data=>{
 const q=waitingBlocks.get(data.tile);
 if(q)q.resolve(data)
};
function localTile(key){
 if(waitingBlocks.has(key))return waitingBlocks.get(key).promise;
 let resolve,reject;
 const promise=new Promise((a,b)=>{resolve=a;reject=b});
 waitingBlocks.set(key,{promise,resolve});
 const el=document.createElement("script");el.src="blocks/"+key+".js";
 el.onerror=()=>reject(Error("Tile script unavailable"));
 document.head.append(el);
 return promise.finally(()=>{el.remove();waitingBlocks.delete(key)})
}
async function terrain(id){
 if(localBlock?.tile===id)return localBlock;
 let tile;
 if(offline){
    tile=await localTile(id);
    if(!region.texture)tile.region=region;
    await City3D.restore(tile,tile.photo);delete tile.photo
 }else{tile=await City3D.fetchTile("atlas/",id);tile.detail=region.detail.includes(id)}
 tile.region=region;return tile
}
function fail(error){
 setRunning(false);console.error(error);
 set("waiting",t("无法载入，检查 WebGL 和街区数据。","Check WebGL and the local tile files.")+" "+error.message.slice(0,80));
 $("waiting").hidden=false;
 document.documentElement.dataset.ready="error"
}
function address(){
 const u=new URL(location.href);
 u.searchParams.set("case",key);u.searchParams.set("lang",zh?"zh":"en");
 u.searchParams.set("at",time.toFixed(1));u.searchParams.set("view",mode);
 try{history.replaceState(null,"",u)}catch{}
}
async function openCase(k,stamp=null){
 if(!ids.includes(k))return;
 const seq=++ticket;
 key=k;item=items[k];end=Math.max(...item.runs.map(r=>r.time));
 playing=false;loaded=null;tracks=[];orbit=tilt=0;zoom=1;last=0;
 time=clamp(stamp??(item.stats.peak_m>.75?item.stats.peak_at_s:end*.45),0,end);
 $("pos").max=end;$("pos").value=time;
 $("play").disabled=true;set("waiting",t("正在载入街区","Loading city tile")+" · "+item.tile);$("waiting").hidden=false;
 document.documentElement.dataset.ready="loading";
 strings();
 try{
   const [map,rows]=await Promise.all([terrain(item.tile),Promise.all(item.runs.map(unpack))]);
   if(seq!==ticket)return;
   loaded=localBlock=map;tracks=rows;levels();draw();address();
   $("waiting").hidden=true;$("play").disabled=false;document.documentElement.dataset.ready="true";
 }catch(e){if(seq===ticket)fail(e)}
}
$("select").onchange=e=>openCase(e.target.value);
$("prev").onclick=()=>openCase(ids[(ids.indexOf(key)+ids.length-1)%ids.length]);
$("next").onclick=()=>openCase(ids[(ids.indexOf(key)+1)%ids.length]);
$("pos").oninput=e=>seek(e.target.value);
$("peak").onclick=()=>seek(item.stats.peak_at_s);
$("play").onclick=()=>{if(time>=end)time=0;setRunning(!playing)};
$("lang").onclick=()=>{zh=!zh;strings();address();invalidate()};
$("sort").onchange=selectList;
$("measure").onchange=e=>{graphMode=e.target.value;if(tracks.length){levels();invalidate()}};
let drag,slider=null;
overlay.onpointerdown=e=>{
  if(e.button!==0)return;
  overlay.setPointerCapture(e.pointerId);drag=[e.clientX,e.clientY,orbit,tilt];
};
overlay.onpointermove=e=>{
 if(!drag)return;orbit=drag[2]-(e.clientX-drag[0])*.008;tilt=clamp(drag[3]+(e.clientY-drag[1])*.006,-1,1.1);invalidate()
};
overlay.onlostpointercapture=()=>{drag=null};
overlay.ondblclick=()=>{orbit=tilt=0;zoom=1;invalidate()};
overlay.onwheel=e=>{
  if(!e.shiftKey&&!e.ctrlKey)return;
  e.preventDefault();zoom=clamp(zoom*Math.exp(e.deltaY*.002),.46,3.1);invalidate()
};
function readGraph(e){
 const r=graph.getBoundingClientRect();seek(end*clamp((e.clientX-r.left-40)/(r.width-56),0,1))
}
graph.onpointerdown=e=>{slider=e.pointerId;graph.setPointerCapture(slider);readGraph(e)};
graph.onlostpointercapture=()=>{slider=null};
graph.onpointermove=e=>{if(slider===e.pointerId)readGraph(e)};
document.addEventListener("visibilitychange",()=>{last=0;invalidate()});
window.addEventListener("resize",invalidate);
window.addEventListener("keydown",e=>{
  if(e.target!==document.body)return;
  if(e.key===" "){e.preventDefault();$("play").click()}
  if(e.key==="ArrowRight")seek(time+.5);
  if(e.key==="ArrowLeft")seek(time-.5)
});
function graphics(){
  gl=sky.getContext("webgl",{antialias:true,alpha:false,depth:true});
  if(!gl)throw Error("WebGL");
  world=City3D.renderer(gl,{atlas:offline?null:"atlas/",refresh:invalidate,density:44});
  world.enableDetail(!offline);air=makeAircraft(gl)
}
sky.addEventListener("webglcontextlost",e=>{e.preventDefault();setRunning(false);dead=true});
sky.addEventListener("webglcontextrestored",()=>{dead=false;graphics();invalidate()});
async function init(){
 graphics();
 region=offline?window.NEARBY:await City3D.fetchRegion("atlas/");
 mode=["wide","a","b","pair"].includes(Q.get("view"))?Q.get("view"):"pair";
 const id=ids.includes(Q.get("case"))?Q.get("case"):initial;
 await openCase(id,Q.has("at")?Number(Q.get("at")):null)
}
init().catch(fail);

