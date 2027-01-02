"use strict";
const query=new URLSearchParams(location.search);
const data=window.GALLERY, all=Object.keys(data.items);
const $=id=>document.getElementById(id);
let cn=query.get("lang")!=="en", selected=Object.hasOwn(data.items,query.get("case"))?query.get("case"):"bend";
const tr=(zh,en)=>cn?zh:en;
const make=(tag,value,cls)=>{
  const n=document.createElement(tag);
  if(value!==undefined)n.textContent=value;
  if(cls)n.className=cls;
  return n
};
const districts={
  "2679-1250":["利马特河西段","West Limmat","river"],
  "2680-1248":["莱茨格伦德","Letzigrund","arena"],
  "2681-1245":["南区运动场","Southern pitches","courts"],
  "2682-1247":["锡尔河谷","Sihl valley","sihl"],
  "2683-1247":["老城与河岸","Old town","oldtown"]
};
const canvas=$("board"),map=canvas.getContext("2d");
let image=null, requestedTile="", entries=[], clock=0, playing=false,last=0;
const row=()=>data.items[selected];
const number=k=>String(all.indexOf(k)+1).padStart(2,"0");
const pathFor=r=>r.track||[r.start,...r.via,r.end];
function configure(){
 document.documentElement.lang=tr("zh-CN","en");
 $("lang").textContent=tr("EN","中文");
 $("title").textContent=tr("苏黎世航线图集","Zürich flight atlas");
 document.title=$("title").textContent+" · BEV Flight";
 $("intro").textContent=tr(all.length+" 条独立航线，"+Object.keys(data.groups).length+" 组任务。可以点选地图上的航迹，也可以按任务、速度和街区筛选。",all.length+" distinct routes in "+Object.keys(data.groups).length+" groups. Pick a track on the map or filter by task, speed and district.");
 $("clearFilters").textContent=tr("全部重置","Clear filters");
 $("speeds").textContent=tr("三档对照","Speed study");
 $("choose").textContent=tr("选择航线","Select a route");
 $("article").textContent=tr("回到文章","Article");
 $("city").textContent=tr("自由相机","Explore");
 $("design").textContent=tr("编辑航点","Edit route");
 $("task").textContent=tr("任务 JSON","Task JSON");
 $("open").textContent=tr("打开三维回放  ↗","Open 3D replay  ↗");
 $("profile").textContent=tr("相对高度 Z · 米","Relative z · m");
 $("foot").textContent=tr("苏黎世仿真研究 · 航迹按秒抽样，坐标仅限仿真","Zürich simulation · Tracks sampled each second. Simulation coordinates only.");
 $("audit").textContent=tr("坐标与结果核验","Endpoint audit");
 $("time").setAttribute("aria-label",tr("飞行时间","Flight time"));
 $("plot").setAttribute("aria-label",tr("高度变化","Altitude profile"));
 for(const [key,label,table] of [
  ["family",tr("所有任务","All tasks"),data.groups],
  ["pace",tr("全部速度","All speeds"),{8:["巡航 · 8 m/s","Cruise · 8 m/s"],12:["快速 · 12 m/s","Rapid · 12 m/s"],20:["高速 · 20 m/s","High · 20 m/s"]}],
  ["area",tr("全部街区","All districts"),districts]
 ]){
  const current=$(key).value;
  $(key).setAttribute("aria-label",label);
  $(key).replaceChildren(new Option(label,""),...Object.entries(table).map(([k,v])=>new Option(tr(...v),k)));
  $(key).value=current
 }
}
const filters={family:"group",area:"tile",pace:"speed"};
function filtered(include="",value=""){
 return all.filter(k=>Object.entries(filters).every(([name,field])=>{
   const chosen=name===include?value:$(name).value;
   return !chosen||String(data.items[k][field])===chosen
 }))
}
function list(change){
 entries=filtered();
 if(!entries.length){
    for(const name of Object.keys(filters))if(name!==change)$(name).value="";
    entries=filtered()
 }
 if(!entries.includes(selected))selected=entries[0];
 for(const key of Object.keys(filters)){
   for(const item of $(key).options)item.disabled=!!item.value&&!filtered(key,item.value).length
 }
 $("clearFilters").disabled=entries.length===all.length;
 $("count").textContent=entries.length+" / "+all.length;
 $("list").replaceChildren(...entries.map(k=>{
  const r=data.items[k],n=make("button");
  n.append(make("span",number(k),"serial"),make("b",tr(...r.title)),
    make("span",tr(...data.groups[r.group])+" · "+r.speed+" m/s · "+tr(...districts[r.tile]),"muted"));
  n.onclick=()=>select(k);
  n.dataset.name=k;
  n.setAttribute("aria-pressed",String(k===selected));
  return n
 }));
 select(selected)
}
function stat(label,value){
 const b=make("div");b.append(make("dt",label),make("dd",value));$("summary").append(b)
}
function fix(label,p){
 const b=make("div",undefined,"fix");
 b.append(make("span",label),make("code",p.map(v=>v.toFixed(1)).join(" / ")));
 $("coordinates").append(b)
}
function addLegend(icon,label,colour){
 const line=make("span"),s=make("b",icon);
 s.style.color=colour;line.append(s,label);$("legend").append(line)
}
function select(name){
 selected=name;playing=false;
 const r=row(),lang=tr("zh","en");
 for(const btn of $("list").children)btn.setAttribute("aria-pressed",String(btn.dataset.name===name));
 const n=$("list").querySelector('[aria-pressed="true"]'),l=$("list");
 const a=n.getBoundingClientRect(),b=l.getBoundingClientRect();
 if(a.top<b.top||a.bottom>b.bottom)l.scrollTop+=a.top-b.top-15;
 if(a.left<b.left||a.right>b.right)l.scrollLeft+=a.left-b.left-6;
 const url=tr("index.html","en.html")+"?demo="+name+"#lab";
 $("brand").href=$("article").href=url;
 $("city").href="city.html?lang="+lang+"&site="+districts[r.tile][2];
 $("open").href="demos/"+name+".html?lang="+lang+"&view="+r.view+"&feed="+r.feed+"&at="+r.at;
 $("speeds").href="speeds.html?lang="+lang+"&case="+name;
 $("design").href="plan.html?lang="+lang+"&case="+name;
 $("task").href="missions/"+name+".json";$("task").download=name+".json";
 $("site").textContent=tr(...districts[r.tile]);
 $("tile").textContent=r.tile+"  /  1 km²";
 $("routeTitle").textContent=tr(...r.title);
 $("category").textContent=number(name)+"  /  "+tr(...data.groups[r.group]);
 $("story").textContent=tr(...r.note);
 $("status").hidden=!r.status;
 $("status").textContent=({
   arrived:r.passed?tr("已到达","Arrived"):tr("偏离要求","Objective missed"),
   no_path:tr("无路可达","No path"),
   search_exhausted:tr("未确认目标","No lock"),
   timeout:tr("超时","Timed out"),
   zone_violation:tr("进入禁区","Zone violation"),
   collision:tr("碰撞","Collision")
 })[r.status]||r.status;
 $("status").classList.toggle("miss",r.passed===false);
 $("summary").replaceChildren();
 if(r.track){
   stat(tr("航程","Distance"),r.length_m.toFixed(0)+" m");
   stat(tr("飞行时间","Elapsed"),r.seconds.toFixed(1)+" s");
   stat(tr("目标速度","Target"),r.speed+" m/s");
   stat(tr("水平峰值","Peak horizontal"),r.peak.toFixed(1)+" m/s");
   stat(tr("重规划","Replans"),r.replans);
   stat(tr("风险带内时间","In 5 m band"),r.band_s.toFixed(1)+" s");
   stat(tr("累计偏航","Yaw travel"),Math.round(r.yaw)+"°");
   if(r.fit!=null)stat(tr("走廊占比","In corridor"),(100*r.fit).toFixed(1)+"%");
   else stat(tr("10° 转向反转","10° reversals"),r.turns)
 }else{
   stat(tr("巡航速度","Cruise"),r.speed+" m/s");
   stat(tr("高度范围","Z range"),r.band.join("–")+" m")
 }
 $("coordinates").replaceChildren(make("span",tr("图块内 X / Y / Z · 米","Local X / Y / Z · m"),"muted"));
 fix(tr("起飞","Launch"),r.start);
 fix(r.search?tr("搜索末端","End of scan"):tr("目标","Goal"),r.end);
 if(r.flown)fix(tr("实际停止","Final pose"),r.flown);
 $("legend").replaceChildren();
 addLegend("●",tr("起点","Start"),"#64f4c7");
 addLegend("◇",r.search?tr("搜索末端","Survey end"):tr("目标","Goal"),"#ffd182");
 if(r.track){
   addLegend("━",tr("已飞航迹","Track"),"#64f4c7");
   addLegend("◎",tr("停止","Stop"),"#fff")
 }
 if(r.via.length)addLegend("○",tr("航点","Fix"),"#ffd182");
 addLegend("┄",tr("请求连线","Requested legs"),"#e5d2ab");
 $("explain").textContent=(r.search?tr("搜索末端只规定扫描范围。确认目标后，实际停止位置由反投影决定。","A survey endpoint specifies the scan extent. Once confirmed, the detected target sets the stop. "):"")+tr("虚线连接请求点。地图按图块展示，淡色线条为本区其他任务。","Dashes connect requests. Faint lines show other missions on this tile.");
 canvas.setAttribute("aria-label",tr(...r.title)+" · "+tr(...districts[r.tile]));
 $("scrub").hidden=$("chart").hidden=$("open").hidden=!r.track;
 clock=r.track?r.seconds:0;$("time").max=clock;
 if(requestedTile!==r.tile){
  requestedTile=r.tile;image=null;
  const im=new Image();
  im.onload=()=>{if(row().tile===r.tile){image=im;draw()}};
  im.src="atlas/"+r.tile+"/ortho.avif"
 }
 const params=new URLSearchParams({lang,case:name});
 for(const id of Object.keys(filters))if($(id).value)params.set(id,$(id).value);
 try{history.replaceState(null,"","?"+params)}catch{}
 draw()
}
function current(){
 const r=row(),t=r.track;
 if(!t)return r.start;
 const i=Math.min(t.length-2,Math.floor(clock)),a=t[i],b=t[i+1];
 const u=Math.min(1,(clock-i)/Math.max(.01,Math.min(1,r.seconds-i)));
 return a.map((v,j)=>v+(b[j]-v)*u)
}
function line(pts,col,width,dash=[]){
 if(!pts.length)return;
 map.beginPath();map.moveTo(pts[0][0],1000-pts[0][1]);
 for(const [x,y] of pts.slice(1))map.lineTo(x,1000-y);
 map.strokeStyle=col;map.setLineDash(dash);map.lineWidth=width;map.stroke();map.setLineDash([])
}
function pin(p,col,label,diamond=false){
 const [x,y]=p;map.save();map.translate(x,1000-y);
 map.fillStyle="#0e2a34";map.strokeStyle=col;map.lineWidth=4;
 map.beginPath();
 if(diamond){map.moveTo(0,-19);map.lineTo(19,0);map.lineTo(0,19);map.lineTo(-19,0);map.closePath()}
 else map.arc(0,0,label?16:9,0,Math.PI*2);
 map.fill();map.stroke();
 if(label){map.font="bold 16px system-ui";map.textAlign="center";map.textBaseline="middle";map.fillStyle=col;map.fillText(label,0,0)}
 map.restore()
}
function draw(){
 const r=row(),now=current();
 map.setTransform(canvas.width/1000,0,0,canvas.height/1000,0,0);
 map.fillStyle="#0c2733";map.fillRect(0,0,1000,1000);
 if(image){map.drawImage(image,0,0,1000,1000);map.fillStyle="#0f283552";map.fillRect(0,0,1000,1000)}
 map.lineCap="round";map.lineJoin="round";
 for(const k of entries){
  const q=data.items[k];
  if(q!==r&&q.tile===r.tile){
   line(pathFor(q),"#0019226b",6);
   line(pathFor(q),"#c0e2ec88",2.6)
  }
 }
 for(const [a,b,c,d] of r.boxes){map.fillStyle="#f1406b83";map.fillRect(a,1000-d,c-a,d-b);map.strokeStyle="#ffbabb";map.lineWidth=2.6;map.strokeRect(a,1000-d,c-a,d-b)}
 const intended=[r.start,...r.via,r.end];
 line(intended,"#081d26ab",6,[11,9]);line(intended,"#ffdda0",3,[11,9]);
 if(r.track){
   line(r.track,"#eef9f872",3);
   const seg=[...r.track.slice(0,Math.floor(clock)+1),now];
   line(seg,"#04262eaa",11);line(seg,"#59ffd0",5)
 }
 r.via.forEach((v,i)=>pin(v,"#ffda96",String(i+1)));
 pin(r.start,"#64f4c7","S");pin(r.end,"#ffd085",r.search?"?":"G",true);
 if(r.track){
  pin(r.flown,"#fff","");
  if(clock<r.seconds)pin(now,"#fff","●")
 }
 map.fillStyle="#0c2534cf";map.fillRect(20,925,140,53);map.lineWidth=3;
 map.strokeStyle="#eee";map.strokeRect(40,961,100,3);
 map.fillStyle="#fff";map.font="600 19px system-ui";map.fillText("100 m",60,952);
 map.beginPath();map.moveTo(952,26);map.lineTo(965,65);map.lineTo(952,58);map.lineTo(939,65);map.closePath();map.fillStyle="white";map.fill();
 map.fillStyle="white";map.fillText("N",945,88);
 if(!r.track)return;
 $("now").textContent=clock.toFixed(1)+" s";$("time").value=clock;
 $("play").textContent=playing?"Ⅱ":"▶";
 $("play").setAttribute("aria-label",playing?tr("暂停","Pause"):tr("播放","Play"));
 $("alt").textContent=now[2].toFixed(1)+" m";
 const c=$("plot"),width=c.clientWidth,height=c.clientHeight;
 if(!width)return;
 const d=Math.min(2,devicePixelRatio||1);
 if(c.width!==Math.round(width*d)||c.height!==Math.round(height*d)){c.width=width*d;c.height=height*d}
 const ctx=c.getContext("2d");ctx.setTransform(d,0,0,d,0,0);ctx.clearRect(0,0,width,height);
 const zs=r.track.map(p=>p[2]),mi=Math.min(...zs)-2,mx=Math.max(...zs)+2;
 const x=t=>width*t/(r.seconds||1),y=z=>height-5-(height-10)*(z-mi)/(mx-mi);
 ctx.beginPath();zs.forEach((z,i)=>ctx.lineTo(x(Math.min(i,r.seconds)),y(z)));
 ctx.strokeStyle="#077b64";ctx.lineWidth=2;ctx.stroke();
 ctx.lineTo(width,height);ctx.lineTo(0,height);ctx.closePath();ctx.fillStyle="#097f6517";ctx.fill();
 ctx.strokeStyle="#315560";ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(x(clock),0);ctx.lineTo(x(clock),height);ctx.stroke();
 ctx.beginPath();ctx.arc(x(clock),y(now[2]),4,0,Math.PI*2);ctx.fillStyle="#f19743";ctx.fill()
}
canvas.onclick=e=>{
 const b=canvas.getBoundingClientRect(),x=1000*(e.clientX-b.left)/b.width,y=1000*(b.bottom-e.clientY)/b.height;
 let best=27,key=null;
 for(const k of entries){
  const q=data.items[k];if(q.tile!==row().tile)continue;
  const pts=pathFor(q);
  for(let i=1;i<pts.length;i++){
   const [a,b]=pts[i-1],[c,d]=pts[i],dx=c-a,dy=d-b;
   const t=Math.max(0,Math.min(1,((x-a)*dx+(y-b)*dy)/(dx*dx+dy*dy||1)));
   const distance=Math.hypot(x-a-dx*t,y-b-dy*t);
   if(distance<best){best=distance;key=k}
  }
 }
 if(key)select(key)
};
$("lang").onclick=()=>{cn=!cn;configure();list()};
for(const id of Object.keys(filters))$(id).onchange=()=>list(id);
$("clearFilters").onclick=()=>{for(const id of Object.keys(filters))$(id).value="";list()};
$("time").oninput=()=>{playing=false;clock=Number($("time").value);draw()};
$("plot").onclick=e=>{playing=false;clock=e.offsetX/e.target.clientWidth*row().seconds;draw()};
function advance(ms){
 if(!playing)return;
 clock=Math.min(row().seconds,clock+Math.min(.12,(ms-last)/1000)*6);last=ms;
 if(clock>=row().seconds)playing=false;
 draw();
 if(playing)requestAnimationFrame(advance)
}
$("play").onclick=()=>{
 if(playing){playing=false;draw();return}
 if(clock>=row().seconds)clock=0;
 playing=true;last=performance.now();requestAnimationFrame(advance)
};
window.addEventListener("resize",draw);
configure();
for(const id of Object.keys(filters))if(query.has(id)&&[...$(id).options].some(v=>v.value===query.get(id)))$(id).value=query.get(id);
list();

