"use strict";
(()=>{
const $=id=>document.getElementById(id),ledger=JSON.parse($("ledger").textContent);
const params=new URLSearchParams(location.search),old=ledger.original.samples,brake=ledger.braked.samples;
const tr={
kicker:["重规划笔记　·　移动起步","FLIGHT NOTES　/　MOVING START"],
title:["指令归零，飞机还会往前飞","Zero command, still moving"],
intro:["飞机以 2 m/s 飞向屋顶禁飞区。同一个起点，两条控制记录。拖动时间轴，看机体的南边缘何时触线。","Two simulated departures approach a roof exclusion at 2 m/s from the same point. Scrub the first three seconds to see which footprint crosses the line."],
same:["苏黎世 · 飞行日志","Zürich · sampled motion"],
first:["旧方案 · 零速度指令","Zero command"],second:["新方案 · 侧向制动","Steered stop"],
units:["同一初始状态　/　正北向上","Shared start　/　North up"],
plan:["机体占地与禁飞线","Footprint and fence"],history:["实测变化","Motion log"],
distance:["边距","Offset"],speed:["速度","Speed"],
a:["零速度指令","Zero command"],b:["侧向制动","Steered stop"],
inspect:["从失败中重建决策","RECONSTRUCTING THE DECISION"],
why:["为什么不能直接把速度设为零？","Why did the zero command cross the line?"],
lag:["飞机已经在运动。控制器每 0.1 秒更新一次，速度响应有 0.5 秒滞后，加速度和加加速度还受限。第一次规划额外预留了 18 cm 的跟踪误差，找不到能在这段空间内完全停住的曲线。之后指令归零，机体仍越过了禁飞线。","The aircraft is already moving. The model updates every 0.1 seconds with a 0.5 s velocity lag and bounded acceleration and jerk. The original planner reserved 18 cm for tracking error. When it could not fit a complete stop in the remaining space, it requested zero velocity. The aircraft still crossed the line."],
proof:["新方案先抵消朝向边界的速度，允许沿边界滑行，再把横向速度收回。程序用同一个控制器预演整段制动，检查每个时间步扫过的方形范围。这条曲线额外留出 5 cm，预演最大跟踪误差为 1.86 mm。3 秒后重回常规规划，恢复 18 cm 的预留。","The new controller first slows motion toward the fence while letting the aircraft move parallel to it. It then removes the remaining lateral speed. The controller simulates the whole stop and checks the swept square in every interval. This curve reserved an extra 5 cm, with a peak simulated tracking error of 1.86 mm. At 3 s, regular planning resumes with 18 cm reserved."],
limit:["两次试验都使用半边长 1 m 的水平包络，禁飞区没有移动。5 m 障碍邻近带只增加代价。此处的厘米级距离来自静态仿真，不能当作实飞安全余量。","Both runs use a square with a 1 m half-width against the same hard exclusion. The separate 5 m proximity band adds cost. These centimetre measurements describe this static simulator and cannot be used as flight safety margins."],
logs:["查看原始数据 ↗","Source record ↗"],code:["制动校验代码 ↗","Brake screen ↗"],csv:["导出这两段记录（CSV）","Download CSV"],
caption:["补充复飞的完整航迹。飞机 120.1 秒到达，共重规划 5 次。背景来自此前自主巡测拼成的图像，只用于此处展示。","Full path of the supplemental run. It arrived after 120.1 s with five replans. The background is a mosaic from a separate survey, shown here for context."],
foot:["仅限仿真 · 回忆复刻","Simulation only · personal reconstruction"],
play:["▶ 播放","▶ Play"],pause:["Ⅱ 暂停","Ⅱ Pause"],replay:["↺ 重播","↺ Replay"],
fence:["屋顶禁飞区","ROOF EXCLUSION"],north:["北","N"],source:["起点","Start"],goal:["终点","Goal"],
s0:["同一起点","Start"],s12:["最近点","Closest"],s16:["旧线越界","Crossing"],s23:["制动结束","Stop ends"],s30:["继续飞行","Resume"],
r0:["两个方框完全重合。机体中心在禁飞线以北 2.50 m，南边缘距线 1.50 m。","The footprints coincide. The aircraft centre is 2.50 m north of the fence. Its near edge is 1.50 m away."],
r12:["新轨迹在 1.2 秒时最接近边界。随后它开始向北收回，仍沿着边界滑行。","The new track comes closest at 1.2 s, then pulls north while moving along the edge."],
r16:["旧轨迹在 1.6 秒越界，记录到此结束。新轨迹的南边缘已经开始远离边界。","The original footprint crosses the fence at 1.6 s. Its record ends there. The new footprint is already moving away."],
r23:["侧向制动在 2.3 秒结束。继续检查剩余航迹和下一次观测，等待新的飞行许可。","The steered stop finishes at 2.3 s. The model checks the latest observations before resuming."],
r30:["第 3 秒，新规划从停稳的位置接上。下方的巡测图展示到终点的完整航迹。","The next plan starts from rest at 3 s. The map below shows the rest of the flight."],
end:["越界 · 记录止于 1.6 s","Crossed · ends at 1.6 s"],stop:["侧向制动完成","Stop complete"],go:["离开边界","Pulling away"],near:["靠近边界","Approaching fence"],
offset:["边缘到禁飞线 / cm","Edge offset / cm"],tick:["时间 / s","Time / s"],map:["苏黎世真实街区上的复飞航迹","Supplemental path on a Zürich survey"],rate:["播放速度","Playback speed"]
};
let lang=params.get("lang")==="en"?1:0,mode="dist",running=false;
const t=k=>tr[k][lang],colors=["#b03f27","#02725d"],ink="#112f36",sans='-apple-system,Arial,"PingFang SC",sans-serif';
const shown=params.has("at")?Math.round(Number(params.get("at"))*10):16;
let index=Number.isFinite(shown)?Math.max(0,Math.min(shown,30)):16;
let photo=new Image();
function canvas(id){
 const el=$(id),w=el.clientWidth,h=el.clientHeight,k=Math.min(3,window.devicePixelRatio||1);
 if(el.width!==Math.round(w*k)||el.height!==Math.round(h*k)){el.width=Math.round(w*k);el.height=Math.round(h*k)}
 const c=el.getContext("2d");c.setTransform(k,0,0,k,0,0);c.clearRect(0,0,w,h);return {c,w,h};
}
function label(c,s,x,y,color=ink,align="center",size=12,weight=600){
 c.fillStyle=color;c.textAlign=align;c.textBaseline="middle";c.font=weight+" "+size+"px "+sans;c.fillText(s,x,y)
}
function line(c,points,color,width=1,dash=[]){
 if(points.length<2)return;c.save();c.lineWidth=width;c.strokeStyle=color;c.setLineDash(dash);c.beginPath();
 points.forEach(([x,y],i)=>i?c.lineTo(x,y):c.moveTo(x,y));c.stroke();c.restore()
}
function dot(c,x,y,r,color,bd="#fff"){
 c.save();c.beginPath();c.arc(x,y,r,0,2*Math.PI);c.fillStyle=color;c.fill();c.lineWidth=1.7;c.strokeStyle=bd;c.stroke();c.restore()
}
function plan(){
 const {c,w,h}=canvas("plan"),s=Math.min((h-58)/3.65,(w-44)/4),cx=w*.5+.25*s,cy=h-40;
 const X=x=>cx+x*s,Y=y=>cy-y*s;
 c.fillStyle="#f1f6f3";c.fillRect(0,0,w,h);
 for(let i=-10;i<=10;i++)line(c,[[X(i*.5),0],[X(i*.5),cy]],"#dce6df");
 for(let i=1;i<12;i++)line(c,[[0,Y(i*.5)],[w,Y(i*.5)]],"#dce6df");
 c.fillStyle="#fce8dc";c.fillRect(0,cy,w,40);
 for(let i=-50;i<w;i+=9)line(c,[[i,cy+40],[i+40,cy]],"#efcfbd");
 line(c,[[0,cy],[w,cy]],"#ae432f",2);
 c.fillStyle="#fce8dc";c.fillRect(w*.5-72,cy+9,144,24);
 label(c,t("fence"),w*.5,cy+21,"#8c3d2a");
 line(c,[[23,42],[23,15],[18,23],[23,15],[28,23]],ink,1.4);label(c,t("north"),23,53);
 line(c,[[w-s-14,22],[w-14,22]],ink,1.5);[w-s-14,w-14].forEach(x=>line(c,[[x,18],[x,26]],ink,1.5));label(c,"1 m",w-s/2-14,34);
 const draw=(v,i)=>{
  const u=v[Math.min(index,v.length-1)],x=X(u[1]),y=Y(u[2]);c.save();c.lineWidth=2;c.strokeStyle=colors[i];
  c.fillStyle=i?"#02725d10":"#c847250a";if(!i)c.setLineDash([6,4]);
  c.fillRect(x-s,y-s,2*s,2*s);c.strokeRect(x-s,y-s,2*s,2*s);
  c.restore();
  line(c,v.slice(0,index+1).map(m=>[X(m[1]),Y(m[2])]),colors[i],2.8,i?[]:[5,3]);
  c.save();c.translate(x,y);c.rotate(-u[3]);c.beginPath();c.moveTo(12,0);c.lineTo(-8,7);c.lineTo(-4,0);c.lineTo(-8,-7);c.closePath();c.fillStyle=colors[i];c.fill();c.strokeStyle="white";c.lineWidth=1.5;c.stroke();c.restore();
  dot(c,x,y+s,3.6,colors[i]);
 };
 draw(brake,1);draw(old,0);dot(c,X(0),Y(2.5),3.6,ink);
 const boxLabels=[old[Math.min(old.length-1,index)],brake[index]];
 boxLabels.forEach((r,i)=>{
  const a=i?-1:1,b=X(r[1])+a*s,y=Y(r[2]-1),xx=b+a*10;
  line(c,[[b,y],[xx,y],[xx,y-14]],colors[i],1.3);
  label(c,(100*r[4]).toFixed(1)+" cm",xx,y-23,colors[i],i?"right":"left",w<340?10:12)
 });
}
function measure(){
 const {c,w,h}=canvas("measure"),offset=mode==="dist",l=38,r=w-16,top=28,btm=h-25;
 const begin=offset&&index>=8?.8:0,lo=offset?-5:0,hi=offset?(begin?35:160):2.2;
 const X=n=>l+(n-begin)/(3-begin)*(r-l),Y=n=>btm-(n-lo)/(hi-lo)*(btm-top),value=v=>offset?v[4]*100:v[5];
 label(c,offset?t("offset"):"m/s",1,10,"#45615d","left",11);
 label(c,t("tick"),r+6,10,"#45615d","right",11);
 const ys=offset?(begin?[0,10,20,30]:[0,50,100,150]):[0,0.5,1,1.5,2];
 if(offset){c.fillStyle="#fff0e6";c.fillRect(l,Y(0),r-l,btm-Y(0))}
 ys.forEach(y=>{line(c,[[l,Y(y)],[r,Y(y)]],y===0&&offset?"#b03f27":"#dbe3df");label(c,String(y),l-7,Y(y),"#51625f","right",11,450)});
 const ticks=begin?[.8,1.2,1.6,2,2.5,3]:[0,.6,1.2,1.8,2.4,3];
 ticks.forEach(x=>label(c,x.toFixed(1),X(x),h-11,"#51625f","center",11,450));
 line(c,[[X(index/10),top-5],[X(index/10),btm]],"#496761",1.2,[3,3]);
 [brake,old].forEach((d,j)=>{
  const i=1-j,xy=d.filter(q=>q[0]>=begin).map(v=>[X(v[0]),Y(value(v))]);
  c.save();c.beginPath();c.rect(l-6,top-6,r-l+12,btm-top+12);c.clip();
  c.globalAlpha=.25;line(c,xy,colors[i],2,i?[]:[6,3]);c.globalAlpha=1;
  line(c,xy.slice(0,index-10*begin+1),colors[i],2.6,i?[]:[6,3]);
  const q=d[Math.min(d.length-1,index)];dot(c,X(q[0]),Y(value(q)),4.6,colors[i]);c.restore()
 })
}
function overview(){
 if(!photo.complete||!photo.naturalWidth)return;
 const {c,w,h}=canvas("map"),track=ledger.flown_xy,first=track[0],last=track.at(-1);
 const points=track.map(v=>v[0]),north=track.map(v=>v[1]),mx=Math.max(...points),mn=Math.min(...points),my=Math.max(...north),ny=Math.min(...north);
 const s=Math.min((h-64)/(my-ny),(w-70)/(mx-mn)),ox=Math.max(w-1000*s,Math.min(0,w/2-(mx+mn)*s/2)),oy=Math.min(1000*s,Math.max(h,h/2+(my+ny)*s/2));
 const X=x=>ox+x*s,Y=y=>oy-y*s;
 c.fillStyle=ink;c.fillRect(0,0,w,h);
 c.drawImage(photo,X(0),Y(1000),s*1000,s*1000);
 c.fillStyle="#081a2544";c.fillRect(0,0,w,h);
 const path=track.map(p=>[X(p[0]),Y(p[1])]);line(c,path,"#102e32",5);line(c,path,"#8bffca",2.5);
 [first,last].forEach((p,i)=>{
  let x=X(p[0]),y=Y(p[1]);dot(c,x,y,5.5,i?"#f6ca72":"#7dffd0");
  let tx=x+(x<w/2?37:-37);tx=Math.max(30,Math.min(w-30,tx));
  c.fillStyle=ink;c.fillRect(tx-25,y-11,50,22);label(c,t(i?"goal":"source"),tx,y,"white","center",12)
 });
 line(c,[[13,h-20],[13+100*s,h-20]],"white",2);label(c,"100 m",13,h-33,"white","left",11)
}
function sync(){
 $("seconds").textContent=(index*.1).toFixed(1)+" s";$("t").value=index;
 $("play").textContent=t(running?"pause":index===30?"replay":"play");
 const event=[30,23,16,12,0].find(k=>index>=k);
 document.querySelectorAll("[data-step]").forEach(b=>b.setAttribute("aria-pressed",String(Number(b.dataset.step)===event)));
 $("status").textContent=t("r"+event);
 const show=d=>mode==="dist"?(d[4]>=0?"+":"−")+Math.abs(100*d[4]).toFixed(2)+" cm":d[5].toFixed(2)+" m/s";
 $("left").textContent=show(old[Math.min(index,16)]);$("right").textContent=show(brake[index]);
 $("aState").textContent=t(index>=16?"end":"near");$("bState").textContent=t(index>=23?"stop":index>12?"go":"near");
 $("dist").setAttribute("aria-pressed",String(mode==="dist"));$("vel").setAttribute("aria-pressed",String(mode==="vel"));
 $("t").setAttribute("aria-valuetext",$("seconds").textContent);
 plan();measure()
}
function language(){
 document.documentElement.lang=lang?"en":"zh-CN";document.title="BEV Flight · "+t("title");
 $("home").href="https://juliusju572.github.io/bev-flight/"+(lang?"en.html":"")+"#read-braking";
 $("lang").textContent=lang?"中文":"English";
 document.querySelectorAll("[data-i]").forEach(el=>el.textContent=t(el.dataset.i));
 document.querySelectorAll("[data-step]").forEach(b=>{
  const n=Number(b.dataset.step),span=document.createElement("span");span.textContent=(n/10).toFixed(1)+" s";b.replaceChildren(span,document.createTextNode(t("s"+n)))
 });
 for(let [id,key] of [["plan","plan"],["measure","history"],["map","map"],["t","tick"],["rate","rate"]])$(id).setAttribute("aria-label",t(key));
 sync();overview()
}
let raf=0,time=0,phase=0;
function frame(now){
 if(!running)return;
 phase+=Math.min(125,now-time)*Number($("rate").value)/100;time=now;
 const next=Math.min(30,Math.floor(phase+.000001));
 if(next!==index){index=next;if(index===30)running=false;sync()}
 if(running)raf=requestAnimationFrame(frame)
}
function jump(n){running=false;cancelAnimationFrame(raf);index=n;sync()}
$("t").oninput=e=>jump(Number(e.target.value));
document.querySelectorAll("[data-step]").forEach(b=>b.onclick=()=>jump(Number(b.dataset.step)));
$("play").onclick=()=>{if(running){jump(index);return} if(index>=30)index=0;running=true;phase=index;time=performance.now();sync();raf=requestAnimationFrame(frame)};
$("lang").onclick=()=>{lang=1-lang;language()};
["dist","vel"].forEach(id=>$(id).onclick=()=>{mode=id;sync()});
$("csv").onclick=()=>{
 const csv=["version,"+ledger.fields.join(",")];
 for(let name of ["original","braked"])ledger[name].samples.forEach(q=>csv.push([name,...q].join(",")));
 const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([csv.join("\r\n")+"\r\n"],{type:"text/csv"}));a.download="roofs-07-departure.csv";a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000);
};
photo.onload=()=>{overview();document.documentElement.dataset.ready="true"};
photo.src=ledger.rgb;window.addEventListener("resize",()=>{sync();overview()});
language();
})();
