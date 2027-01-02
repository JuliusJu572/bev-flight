"use strict";
const $=id=>document.getElementById(id);
const query=new URLSearchParams(location.search);
let zh=query.get("lang")!=="en";
const t=(cn,en)=>zh?cn:en;
const copy=obj=>JSON.parse(JSON.stringify(obj));
const make=(name,value)=>{const n=document.createElement(name);if(value!==undefined)n.textContent=value;return n};
const C=$("board"),ctx=C.getContext("2d"),data=window.PLAN_DATA;
const names=data.labels;
let key=Object.hasOwn(names,query.get("case"))?query.get("case"):"bend";
let spec,points,selected=0,mode="move",drag,map,roofMask,heights,roofs,revision=0;
const rules=[
 ["water","follow",3.2,14,"沿河","Follow water"],
 ["road","follow",3.2,14,"沿路","Follow roads"],
 ["building","avoid",2.2,9,"避开建筑","Avoid buildings"],
 ["tree","avoid",.55,5,"避开树冠","Avoid trees"]
];
const texts={
 article:["回到文章","Article"],tour:["自由相机","Free camera"],language:["EN","中文"],
 heading:["在苏黎世设计飞行任务","Plan a flight over Zürich"],
 sub:["选一个例子，拖动航点或画禁区。虚线只连接任务点，实际航迹由本地仿真生成。","Move a waypoint or mark a restricted area. The dashed lines connect requests. Run the local simulator to obtain a trajectory."],
 places:["航点与搜索","Waypoints and search"],move:["移动航点","Move"],via:["加航点","Add point"],box:["画禁区","Draw fence"],
 reset:["恢复","Reset"],purpose:["终点条件","Finish at"],motion:["飞行状态","Flight state"],slow:["高度下限 m","Min Z · m"],
 shigh:["高度上限 m","Max Z · m"],scruise:["巡航 m/s","Cruise · m/s"],sspeed:["初速 m/s","Start · m/s"],
 syaw:["航向偏差 °","Yaw offset °"],spitch:["初始俯仰 °","Pitch °"],tasks:["约束与偏好","Constraints and preferences"],
 sroof:["禁止飞越建筑","Forbid roof overflight"],enabled:["软偏好","Preference"],weight:["权重","Weight"],scale:["尺度 m","Scale · m"],buffer:["缓冲 m","Buffer · m"],
 export:["本地运行","Run locally"],save:["下载 JSON","Save JSON"],copy:["复制","Copy JSON"],spec:["查看任务文件","Inspect task"],
 handoff:["安装项目后，将文件放到仓库根目录并运行下方命令。网页只生成任务，仿真和推理留在本地。","After installation, save the file in the repository root and run the command below. Inference and simulation run locally."],
 simulation:["仅供仿真研究 · 与飞控硬件没有连接","Simulation research only · No autopilot connection"],
 license:["源码可用 · 非商业许可","Source available · Noncommercial terms"]
};
function configure(){
 document.documentElement.lang=t("zh-CN","en");
 document.title=t("飞行任务设计","Mission editor")+" · BEV Flight";
 for(const [k,v] of Object.entries(texts))$(k).textContent=t(...v);
 $("home").href=$("article").href=t("index.html","en.html")+"?demo="+key;
 $("tour").href="city.html?lang="+t("zh","en")+"&site="+({"2681-1245":"courts","2680-1248":"arena","2679-1250":"river","2683-1247":"oldtown","2682-1247":"sihl"})[spec.tile];
 $("case").replaceChildren(...Object.entries(data.groups).map(([id,title])=>{
   const group=make("optgroup");
   group.label=t(...title);
   for(const [k,v] of Object.entries(names))if(v.group===id)group.append(new Option(t(...v.title),k));
   return group;
 }));
 $("case").value=key;$("case").setAttribute("aria-label",t("示例任务","Preset"));
 C.setAttribute("aria-label",t("苏黎世正射影像和航点。也可编辑坐标。","Aerial view of waypoints. Coordinates are editable in the form."));
 const kinds=t(["最后一个点","红土网球场","环形跑道体育场"],["Last waypoint","Clay tennis courts","Oval track stadium"]);
 Array.from($("target").options).forEach((el,i)=>el.textContent=kinds[i]);
 $("reference").textContent=t("Z 相对本图块基准 "+data.tiles[spec.tile].datum+" m。高度层间隔为 5 m。初始航向偏差相对第一航段。","Z is relative to the tile datum of "+data.tiles[spec.tile].datum+" m. Levels are 5 m apart. Yaw is relative to the first leg.");
 $("tile").textContent=spec.tile+"  /  LV95";
 try{history.replaceState(null,"","?lang="+t("zh","en")+"&case="+key)}catch{}
 controls()
}
function setMode(m){
 mode=m;
 for(const id of ["move","via","box"])$(id).setAttribute("aria-pressed",String(id===mode));
 $("guide").textContent=({
   move:t("拖动圆点，或选中航点后点按新位置。阴影区在本次任务范围外。","Drag a pin or select one and tap its new location. The shaded area is outside the task."),
   via:t("点按地图，在末段前插入一个航点。","Tap to insert a waypoint before the end of the route."),
   box:t("按住并拖动，添加矩形禁飞区。红色区域禁止飞越。","Drag a rectangle to add a hard no-fly zone. Red areas prohibit overflight.")
 })[m]
}
function dump(){
 const out={...spec,start:points[0]};
 if(spec.search){
    out.search={target:spec.search.target,legs:points.slice(1)};
    delete out.via;delete out.goal
 }else{
    out.via=points.slice(1,-1);out.goal=points.at(-1);delete out.search
 }
 return JSON.stringify(out,null,2)+"\n"
}
function choose(name){
 key=name;spec=copy(data.tasks[name]);selected=0;drag=null;mode="move";
 points=spec.search?[spec.start,...spec.search.legs]:[spec.start,...spec.via,spec.goal];
 const id=++revision;
 map=roofs=heights=roofMask=null;
 $("pos").textContent="LV95 · 1000 × 1000 m";
 $("live").textContent="";
 configure();
 const img=new Image();
 img.onload=()=>{if(id===revision){map=img;draw()}};
 img.onerror=()=>{if(id===revision)$("guide").textContent=t("未读到航片。请检查本地 atlas 目录。","Image unavailable. Check the local atlas directory.")};
 img.src="atlas/"+spec.tile+"/ortho.avif";
 const src=Uint8Array.from(atob(data.tiles[spec.tile].data),v=>v.charCodeAt(0));
 if("DecompressionStream" in window) decompress(src,id).catch(()=>{if(id===revision)refresh()});
}
async function decompress(bytes,id){
 const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
 const raw=await new Response(stream).arrayBuffer();
 if(id!==revision)return;
 const values=new DataView(raw);heights=new Float32Array(40000);roofs=new Uint8Array(raw,80000);
 const roof=make("canvas");roof.width=roof.height=200;
 const k=roof.getContext("2d");k.fillStyle="#ed453bb5";
 for(let i=0;i<40000;i++){
   heights[i]=values.getInt16(2*i,true)/10;
   if(roofs[i])k.fillRect(i%200,199-Math.floor(i/200),1,1)
 }
 roofMask=roof;refresh()
}
const clamp=(x,a,b)=>Math.max(a,Math.min(x,b));
const snap=(x,a,b)=>clamp(5*Math.floor(x/5)+2.5,a+2.5,b-2.5);
function updateBand(index,x){
 const b=spec.band;
 b[index]=b[0]+5*Math.round((x-b[0])/5);
 if(b[0]>b[1])b[1-index]=b[index];
 for(const p of points)p[2]=clamp(p[2],...b)
}
function editNumber(el,value,callback){
 el.value=value;
 el.onchange=()=>{
   let n=el.valueAsNumber;
   if(!Number.isFinite(n)){el.value=value;return}
   if(el.min!=="")n=Math.max(+el.min,n);if(el.max!=="")n=Math.min(+el.max,n);
   callback(n);controls()
 }
}
function presets(){
 const box=$("flightSpeeds");box.replaceChildren();
 const v=spec.cruise_mps,high=v>12,tilt=high?35:30,limit=high?21:12;
 $("speed").max=limit;$("pitch").min=-tilt;$("pitch").max=tilt;
 const launch=spec.launch;
 launch.speed_mps=Math.min(limit,launch.speed_mps);
 launch.pitch_deg=clamp(launch.pitch_deg,-tilt,tilt);
 for (const [speed,cn,en] of [[8,"巡航","Cruise"],[12,"快速","Rapid"],[20,"高速","High"]]){
   const item=make("button",t(cn,en));
   item.setAttribute("aria-pressed",String(v===speed));
   item.dataset.speed=speed;
   item.append(make("span",speed+" m/s"));
   item.onclick=()=>{spec.cruise_mps=speed;controls();box.querySelector('[data-speed="'+speed+'"]').focus()};
   box.append(item)
 }
 const km=(v*3.6).toFixed(1),radius=(v*v/2.5).toFixed(1);
 $("envelope").classList.toggle("fast",high);
 $("envelope").textContent=t("目标 "+km+" km/h，按 2.5 m/s² 横向加速度估算，等速转弯半径至少 "+radius+" m。弯道会减速。","At "+km+" km/h, a steady turn needs at least "+radius+" m radius at 2.5 m/s². Bends can require a slowdown.")+" "+
 (high?t("高速仅研究外部模拟传感器，不代表 Air 3 运动挡避障能力。","High speed assumes a separate simulated sensor. Air 3 Sport mode disables obstacle avoidance."):t("仿真水平上限 12 m/s。","Simulated horizontal cap 12 m/s."))+
 t(" 上升 3.5、下降 2.5 m/s，机头偏航限速 18°/s。"," Ascent 3.5 m/s, descent 2.5 m/s, yaw up to 18°/s.")
}
function controls(){
 presets();
 setMode(mode);
 $("target").value=spec.search?.target||"";
 $("target").onchange=()=>{spec.search=$("target").value?{target:$("target").value}:null;controls()};
 $("roof").checked=spec.forbid_roofs;
 $("roof").onchange=()=>{spec.forbid_roofs=$("roof").checked;refresh()};
 $("undo").disabled=!spec.no_fly_boxes.length;
 $("undo").textContent=t("撤销禁区","Remove last")+" · "+spec.no_fly_boxes.length;
 $("undo").onclick=()=>{spec.no_fly_boxes.pop();controls()};
 for(const [id,obj,k] of [["cruise",spec,"cruise_mps"],["speed",spec.launch,"speed_mps"],
     ["yaw",spec.launch,"yaw_offset_deg"],["pitch",spec.launch,"pitch_deg"]])editNumber($(id),obj[k],x=>obj[k]=x);
 for(const [i,id] of ["low","high"].entries()){
   const b=spec.band;
   $(id).min=String(b[0]%5);$(id).max=String(350+b[0]%5);
   editNumber($(id),b[i],x=>updateBand(i,x))
 }
 const holder=$("rules");holder.replaceChildren();
 for(const [kind,effect,weight,scale,cn,en] of rules){
    const value=spec.rules.find(x=>x.kind===kind&&x.effect===effect);
    const row=make("div"),tag=make("label"),box=make("input");row.className="rule";box.type="checkbox";
    box.checked=!!value;box.onchange=()=>{
      if(!box.checked)spec.rules=spec.rules.filter(x=>x!==value);
      else spec.rules.push({kind,effect,weight,scale,buffer:effect==="follow"?10:0});
      controls()
    };
    tag.append(box,document.createTextNode(t(cn,en)));row.append(tag);
    for(const [k,initial,min,max,step] of [["weight",weight,0,30,.05],["scale",scale,1,100,1],["buffer",effect==="follow"?10:0,0,100,1]]){
      const el=make("input");Object.assign(el,{type:"number",min,max,step,disabled:!value});
      el.setAttribute("aria-label",t(cn,en)+" "+$(k).textContent);
      editNumber(el,value?value[k]:initial,n=>value[k]=n);row.append(el)
    }
    holder.append(row)
 }
 list()
}
function pointName(i){
 if(i===0)return t("起点","Start");
 if(spec.search)return t("搜索段 ","Leg ")+i;
 return i===points.length-1?t("终点","Goal"):t("经停 ","Via ")+i
}
function list(){
 const host=$("points");host.replaceChildren();
 const header=make("div");header.className="point";
 for(const s of [t("点位","Point"),"X · m","Y · m","Z · m",""])header.append(make("label",s));
 host.append(header);
 for(const [i,p] of points.entries()){
    const row=make("div"),b=make("button",pointName(i));row.className="point";row.dataset.i=i;
    b.setAttribute("aria-pressed",String(i===selected));b.onclick=()=>{selected=i;setMode("move");list()};
    row.append(b);
    for(let j=0;j<3;j++){
      const el=make("input");el.setAttribute("aria-label",pointName(i)+" "+"XYZ"[j]);
      Object.assign(el,{type:"number",step:5,min:j===2?spec.band[0]:spec.crop[j]+2.5,max:j===2?spec.band[1]:spec.crop[j+2]-2.5});
      editNumber(el,p[j],q=>{p[j]=j===2?spec.band[0]+5*Math.round((q-spec.band[0])/5):snap(q,spec.crop[j],spec.crop[j+2]);selected=i});row.append(el)
    }
    if(i>0&&i<points.length-1){
      const remove=make("button","×");remove.setAttribute("aria-label",t("移除 ","Remove ")+pointName(i));
      remove.onclick=()=>{points.splice(i,1);selected=Math.min(selected,points.length-1);list()};row.append(remove)
    }
    host.append(row)
 }
 refresh()
}
// Square 1 m half-width vehicle and 5 m cells, in tile coordinates.
// This is a reference-only slice for editing. The planner never receives it.
function surfaceDistance(ix,iy,z){
 let d=5;
 for(let dy=-1;dy<=1;dy++)for(let dx=-1;dx<=1;dx++){
   const x=ix+dx,y=iy+dy;
   if(x<0||y<0||x>=200||y>=200)continue;
   const dz=Math.max(0,z-heights[x+200*y]);
   d=Math.min(d,Math.hypot(dx*1.5,dy*1.5,dz))
 }
 return d
}
let sliceKey="",sliceImage;
function showBand(){
 const z=points[Math.min(selected,points.length-1)][2];
 const key=revision+"/"+z;
 if(sliceKey!==key){
   sliceKey=key;sliceImage=make("canvas");sliceImage.width=sliceImage.height=200;
   const c=sliceImage.getContext("2d"),image=c.createImageData(200,200);
   for(let y=0;y<200;y++)for(let x=0;x<200;x++){
     const d=surfaceDistance(x,y,z);if(d>=5)continue;
     image.data.set(d<1e-6?[234,52,57,171]:[255,195,45,100+110*(1-d/5)],4*((199-y)*200+x))
   }
   c.putImageData(image,0,0)
 }
 ctx.imageSmoothingEnabled=false;ctx.drawImage(sliceImage,0,0,1000,1000);
 $("bandKey").textContent=t("所选点高度 "+z+" m · 黄为 5 m 风险带，仍可通行。红为当前高度的实体或禁飞区。","At z = "+z+" m, amber marks a passable 5 m band. Red marks occupied cells or exclusions.")
}
$("band").onchange=draw;
function refresh(){
 $("json").textContent=dump();
 $("bandText").textContent=t("查看所选高度的 5 米风险带","Inspect the 5 m band at the selected altitude");
 const bad=[],near=[];
 for(const [i,[x,y,z]] of points.entries()){
   const id=200*Math.floor(y/5)+Math.floor(x/5);
   const blocked=spec.no_fly_boxes.some(([a,b,c,d])=>x+2.5>=a&&x-2.5<=c&&y+2.5>=b&&y-2.5<=d)
      ||(spec.forbid_roofs&&roofs?.[id]);
   const d=heights?surfaceDistance(Math.floor(x/5),Math.floor(y/5),z):Infinity;
   if(blocked||d<1e-6)bad.push(pointName(i));
   else if(d<5)near.push(pointName(i));
   const classes=$("points").children[i+1].classList;
   classes.toggle("warn",!!(blocked||d<1e-6));
   classes.toggle("near",!blocked&&d>=1e-6&&d<5)
 }
 $("check").classList.toggle("warn",!!bad.length);
 $("check").textContent=bad.length?t("以下点接触实体或落在禁区内　","These points overlap solids or exclusions · ")+bad.join(" · "):
   near.length?t("以下点在风险带内，允许通行但代价较高　","Allowed at a higher cost inside the risk band · ")+near.join(" · "):
   heights?t("各点没有碰到实体或禁区。航点之间的可达性需要本地仿真验证。","Points avoid solids and fences. Verify the path in simulation."):t("仅显示坐标，地形检查暂不可用。","Displaying coordinates. Surface checks unavailable.");
 draw()
}

function draw(){
 const n=C.width;
 ctx.save();ctx.setTransform(n/1000,0,0,n/1000,0,0);
 ctx.fillStyle="#153641";ctx.fillRect(0,0,1000,1000);
 if(map)ctx.drawImage(map,0,0,1000,1000);
 $("bandKey").hidden=!heights||!$("band").checked;
 if(!$("bandKey").hidden)showBand();
 if(spec.forbid_roofs&&roofMask){
    ctx.imageSmoothingEnabled=false;ctx.drawImage(roofMask,0,0,1000,1000)
 }
 ctx.save();
 ctx.fillStyle="rgba(0,17,24,.65)";ctx.beginPath();ctx.rect(0,0,1000,1000);
 const [x0,y0,x1,y1]=spec.crop;ctx.rect(x0,1000-y1,x1-x0,y1-y0);ctx.fill("evenodd");
 ctx.lineWidth=2;ctx.strokeStyle="#f1f7f3dd";ctx.strokeRect(x0,1000-y1,x1-x0,y1-y0);ctx.restore();
 const boxes=spec.no_fly_boxes.slice();
 if(drag?.kind==="box")boxes.push(rect(drag.from,drag.to));
 ctx.fillStyle="#ed544d76";ctx.lineWidth=3;ctx.strokeStyle="#ffb7aa";
 for(const [x,y,u,v] of boxes){ctx.fillRect(x,1000-v,u-x,v-y);ctx.strokeRect(x,1000-v,u-x,v-y)}
 ctx.save();ctx.lineJoin="round";ctx.lineCap="round";ctx.setLineDash([13,11]);ctx.beginPath();
 for(const [x,y] of points)ctx.lineTo(x,1000-y);
 ctx.lineWidth=8;ctx.strokeStyle="#092530b5";ctx.stroke();
 ctx.lineWidth=4;ctx.strokeStyle="#fffbd4";ctx.stroke();ctx.restore();
 ctx.textBaseline="middle";ctx.textAlign="center";ctx.font="bold 21px system-ui";
 for(const [i,[x,y]] of points.entries()){
   const col=i===0?"#6dffd3":i===points.length-1?"#ffcd67":"#e8faff";
   const r=innerWidth<600?25:20;
   ctx.lineWidth=3;ctx.strokeStyle="#122f3d";ctx.fillStyle=col;
   if(selected===i){ctx.beginPath();ctx.arc(x,1000-y,r+6,0,2*Math.PI);ctx.strokeStyle="#fff";ctx.stroke();ctx.strokeStyle="#113241"}
   ctx.beginPath();ctx.arc(x,1000-y,r,0,2*Math.PI);ctx.fill();ctx.stroke();ctx.fillStyle="#132e37";
   ctx.fillText(i===0?"S":i===points.length-1&&!spec.search?"G":String(i),x,1000-y)
 }
 ctx.fillStyle="#102c37e9";ctx.fillRect(19,934,135,48);ctx.fillRect(918,21,60,72);
 ctx.fillStyle="#fff";ctx.fillText("N",948,73);ctx.fillText("↑",948,43);
 ctx.fillRect(35,967,100,3);ctx.font="600 18px system-ui";ctx.fillText("100 m",85,951);ctx.restore()
}
function point(event){
 const r=C.getBoundingClientRect(),b=spec.crop;
 return [snap((event.clientX-r.left)*1000/r.width,b[0],b[2]),
         snap((r.bottom-event.clientY)*1000/r.height,b[1],b[3])]
}
const rect=(a,b)=>[Math.min(a[0],b[0])-2.5,Math.min(a[1],b[1])-2.5,Math.max(a[0],b[0])+2.5,Math.max(a[1],b[1])+2.5];
C.onpointerdown=e=>{
 if(!e.isPrimary||e.button!==0||drag)return;
 const p=point(e),r=C.getBoundingClientRect();
 if(mode==="via"){
    const i=points.length-1;points.splice(i,0,[...p,points[i-1][2]]);selected=i;setMode("move");list();return
 }
 C.setPointerCapture(e.pointerId);
 if(mode==="box"){drag={kind:"box",from:p,to:p};draw();return}
 let d=28*1000/r.width,hit=-1;
 for(let i=0;i<points.length;i++){
   const q=Math.hypot(points[i][0]-p[0],points[i][1]-p[1]);
   if(q<d){d=q;hit=i}
 }
 if(hit!==-1)selected=hit;
 drag={kind:"move",from:points[selected].slice()};
 if(hit===-1)points[selected]=[...p,points[selected][2]];
 list()
};
C.onpointermove=e=>{
 if(!e.isPrimary)return;
 const p=point(e),id=200*Math.floor(p[1]/5)+Math.floor(p[0]/5);
 $("pos").textContent="X "+p[0]+"   Y "+p[1]+(heights?"   "+t("顶","TOP")+" "+heights[id].toFixed(1)+" m":"");
 if(drag?.kind==="move"){points[selected]=[...p,points[selected][2]];list()}
 else if(drag){drag.to=p;draw()}
};
C.onpointerup=e=>{
 if(!e.isPrimary||!drag)return;
 if(drag.kind==="box"){spec.no_fly_boxes.push(rect(drag.from,point(e)));setMode("move")}
 drag=null;controls()
};
C.onpointercancel=()=>{if(drag?.kind==="move")points[selected]=drag.from;drag=null;list()};
C.onpointerleave=()=>{if(!drag)$("pos").textContent="LV95 · 1000 × 1000 m"};
$("language").onclick=()=>{zh=!zh;configure()};
$("case").onchange=()=>choose($("case").value);
$("reset").onclick=()=>choose(key);
for(const id of ["move","via","box"])$(id).onclick=()=>setMode(id);
$("save").onclick=()=>{
 const link=make("a");link.href=URL.createObjectURL(new Blob([dump()],{type:"application/json"}));link.download="mission.json";
 document.body.append(link);link.click();link.remove();setTimeout(()=>URL.revokeObjectURL(link.href),2000)
};
$("copy").onclick=async()=>{
 try{await navigator.clipboard.writeText(dump());$("live").textContent=t("已复制","Copied")}
 catch{
   $("json").parentElement.open=true;
   const r=document.createRange();r.selectNodeContents($("json"));const s=getSelection();s.removeAllRanges();s.addRange(r);
   $("live").textContent=t("请复制选中的文本","Copy the selected text")
 }
 setTimeout(()=>$("live").textContent="",2400)
};
choose(key)
