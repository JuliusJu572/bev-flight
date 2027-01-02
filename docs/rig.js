"use strict";
const $=id=>document.getElementById(id), params=new URLSearchParams(location.search);
let english=params.get("lang")==="en", seq, index=0, timer=0, epoch=0, picked=null, az=.68, tilt=.55, zoom=1, drag=null;
const text=(zh,en)=>english?en:zh, cameras=["front","down"], codes=Object.keys(SEQUENCES);
const nounPanel=codes[0].startsWith("ask-");
const correct=o=>o.reference_class===seq.target&&(!seq.noun||o.subtype===seq.noun);
const fmt=(x,n=2)=>x==null?"—":Number(x).toFixed(n);
const vec=(a,n=1)=>a.map(x=>fmt(x,n)).join(" · ");
const sum=(a,b)=>a.map((x,i)=>x+b[i]),minus=(a,b)=>a.map((x,i)=>x-b[i]);
const scaled=(a,k)=>a.map(x=>x*k),len=a=>Math.hypot(...a),dot=(a,b)=>a.reduce((v,x,i)=>v+x*b[i],0);
const local=(a,M)=>M.map(row=>dot(a,row));
const rotate=(a,M)=>a.map((_,i)=>a.reduce((v,x,j)=>v+x*M[j][i],0));
const binary=data=>Uint8Array.from(atob(data),u=>u.charCodeAt(0));
const words=()=>english?["Other","Building","Tree","Water","Road","Field","Sky"]:["其他","建筑","树木","水体","道路","场地","天空"];
const viewName=i=>i===0?text("前视","Front"):text("下视","Down");
function version(layer) {
 return ({
  "ask-lake":text("找湖","Find a lake"),
  "ask-pool":text("找泳池","Find a pool"),
  "compact":text("基础版","Baseline"),
  "range":text("深度修正","Refined depth"),
  "ranked-range":text("置信度排序","Reliability ranking")
 })[layer]||layer;
}
function titleOf(code) {
 const [layer,,key]=code.split("/");
 const title=({
  "lake-02":text("水面 02 · 同一航线","Water 02 · Same launch"),
  "building-01":text("建筑 01 · 双视角","Building 01 · Both views"),
  "building-06":text("建筑 06 · 距离偏差","Building 06 · Depth bias"),
  "tree-08":text("树木 08 · 树冠","Tree 08 · Canopy"),
  "road-08":text("道路 08 · 下视框","Road 08 · Downward box"),
  "road-02":text("道路 02 · 类别误判","Road 02 · Class error"),
  "water-07":text("水体 07 · 语义补救","Water 07 · No box"),
  "absent-01":text("反例 01 · 错转","Absent 01 · False turn")
 })[key]||key;
 return title+" / "+version(layer);
}
function series(){
 const [layer,,key]=seq.key.split("/");
 const label=document.createElement("small");
 const siblings=codes.filter(s=>s.split("/")[2]===key);
 label.textContent=siblings.length>1?text("同一航线","Same launch"):text("本次模型","Model");
 $("series").setAttribute("aria-label",label.textContent);
 $("series").replaceChildren(label);
 for(const code of siblings){
   const button=document.createElement("button");
   button.textContent=version(code.split("/")[0]);
   button.setAttribute("aria-pressed",String(seq.key===code));
   button.onclick=()=>{if(seq.key!==code)show(code).catch(fail)};
   $("series").append(button);
 }
 const all=seq.frames.flatMap(f=>f.observations);
 const right=all.filter(correct).length;
 const withBox=all.filter(o=>o.box_weight>=.015);
 const wording=withBox.length?text("检测框支持 "+withBox.length+" 条射线",withBox.length+" box-supported rays"):text("无匹配框 · 语义补充","No matched box · dense fallback");
 const scores=text("类别吻合 "+right+"/"+all.length,"Class matches "+right+"/"+all.length);
 $("account").textContent=wording+($("compare").checked?"  ·  "+scores+"  ·  "+text("本段误差 ","Ray MAE ")+fmt(seq.mean_error)+" m":"");
 $("account").dataset.miss=String($("compare").checked&&right!==all.length);
 const whole=key==="absent-01", weak=right*2<all.length;
 const last=seq.frames.at(-1);
 const why=seq.noun==="pool"?text("误转发生在第 23 秒。9 条射线都落在湖上，只有下视相机给出了一个接近全图的泳池框，分数仅 0.017。六个机位确认的是同一片水面，泳池这个词只得到一次支持。","False turn at 23 s. All nine rays hit the lake. One near-full-frame box in the down camera scored just 0.017 for swimming pool. Six poses agreed about the water, but only one supported the noun."):
 seq.noun==="lake"?text("第 18 秒前视相机出现一个湖泊框。7 条射线都落在标注为湖泊的水面。两条指令在这一秒以前的轨迹和相机输入完全相同，这次飞机先转弯。","At 18 s the front camera returns a lake box. All seven rays hit water labelled lake. Both orders share the same approach and exposures up to this instant. This flight turns first."):
 whole?text("这是一个反例。航段内没有要求的目标，三个机位却都接受了错误类别，随后发生误转。","Negative control. The requested cue is absent. Three poses accepted the wrong class and triggered an incorrect turn."):
 weak?text("深度误差很小，但参与投票的像素没有认对类别。即使相邻格存在道路，也不能证明选中了路面的正确三维点。","The distance is accurate, but the voting pixels carry the wrong class. A road in a nearby cell cannot prove these rays hit the road."):
 key==="building-06"?text("在同一次飞行的第 7 秒，比较基础版、深度修正和置信度排序。后两种方法允许换用更可靠的像素。射线与机位数可能改变。","Compare all three methods at second 7 of the same flight. Reweighting can select different pixels, so the ray and pose counts can change."):
 key==="water-07"?text("此处没有 YOLO 框支持。仅靠两路语义、深度和机载 BEV 形成了三次独立的机位投票。","No YOLO box contributed. Only image semantics, depth and the onboard BEV supported three distinct poses."):
 key==="tree-08"?text("改进版在第 7 秒找到可用树冠，基础版到第 21 秒才确认。两次触发的位置不同，不能当作同一个像素的误差对照。","The refined method confirms a crown at 7 s. The baseline commits at 21 s. These are different triggers and the errors do not cover identical pixels."):
 key==="building-01"&&layer==="compact"?text("前视与下视在重叠区同时给出检测框。即使有两条射线，这一时刻也只算一个机位。","Both cameras detect the cue in their overlap. The two rays count as one pose at this instant."):
 text("这是一个定位片段。单段误差无法代表其余航线。","This is a single localization. It cannot represent performance on other routes.");
 $("hint").hidden=!$("compare").checked;
 $("hint").textContent=why;
 $("hint").dataset.miss=String(weak||whole);
 $("explain").textContent=text("最终采纳了 "+last.votes+" 个机位。点击时间可回看。误差比较像素预测点和仿真网格上首个可见点，红色表示类别不符。",last.votes+" distinct poses contributed. Select a time below. Error compares the lifted pixel to the first simulated surface along that ray. Red indicates a class mismatch.");
}
function probe(f) {
 const camIndex=picked?cameras.indexOf(picked.camera):0;
 const sample=picked||(seq.noun&&f.observations.find(o=>o.word))||f.observations.find(o=>o.camera==="front")||f.observations[0];
 if(!sample){$("readout").textContent=text("该帧没有入选像素。","No accepted pixel on this frame.");return}
 const z=sample.optical_z??(sample.world?dot(minus(sample.world,f.pos),f.optics[camIndex][2]):null);
 const parts=[viewName(cameras.indexOf(sample.camera))+" ("+sample.pixel.join(", ")+")",
   text("光轴深度 ","Optical Z ")+fmt(z)+" m",
   sample.body?"FRD  "+vec(sample.body,2)+" m":text("无位置","Unavailable")];
 if($("compare").checked)parts.push(text("首个可见面 ","First hit ")+words()[sample.reference_class]+(sample.subtype==="lake"?text(" · 湖"," · lake"):""));
 $("readout").textContent=parts.join("   /   ");
}
function i18n(){
 document.documentElement.lang=english?"en":"zh-CN";
 const labels={
 title:["从机载像素到三维位置","From a camera pixel to a 3D point"],
 intro:["同一时刻看前方和正下方。两台相机随飞机运动，目标在机体坐标系中越来越近，在世界坐标系中保持不动。","The front and downward cameras expose together. As the aircraft approaches, a stationary landmark changes position in the body frame."],
 article:["研究手记","Field notes"],lang:["EN","中文"],choose:["定位片段","SEQUENCE"],frontLabel:["前视相机","Front"],downLabel:["下视相机","Downward"],
 mapLabel:["五帧预测 BEV","5-frame BEV"],home:["复位视角","Reset view"],reset:["返回投票点","Follow votes"],
 chosen:["匹配框","Matched box"],measured:["估计位置","Estimate"],truth:["事后核对","Reference"],
 allBoxes:["全部框","All boxes"],reference:["显示真值","Reference"],labelF:["前向 F","Forward"],labelR:["右向 R","Right"],labelD:["下向 D","Down"],
 help:["点击画面可检查任意像素，取最近的深度预测点。◇ 标出有稀疏测距输入的位置。拖动三维视图可旋转，滚轮可缩放。画面按实际 1 Hz 观测回放。","Select a camera pixel to inspect the nearest prediction. ◇ marks a sparse range sample. Drag the 3D view to orbit and scroll to zoom. Replay uses the recorded 1 Hz cadence."],
 voteTitle:["哪些观测支持了这次判断？","Which observations agreed?"],modelTitle:["像素怎样变成坐标？","How the coordinates are computed"],
 footerText:["前视与下视同步曝光 · 无外部语义地图提示","Synchronized views · no external semantic prior"],
 save:["导出本次定位记录","Save the observation record"]};
 if(nounPanel)Object.assign(labels,{
  title:["换一个词，飞机为什么误转？","One noun changes the turn"],
  intro:["同一趟搜索，两条指令只差一个词。切换“找湖”和“找泳池”，核对转弯前五秒的图像、检测框和三维投票。","One approach, two otherwise identical instructions. Compare camera frames, detections and 3D votes over the five seconds leading up to each turn."],
  choose:["请求目标","Requested target"],
  footerText:["固定双相机 · 通用水体语义 + 一个同名检测框 · 无外部先验","Rigid cameras · broad water semantics and one matching box · no external prior"]
 });
 for(const [id,pair] of Object.entries(labels))$(id).textContent=text(...pair);
 document.title=$("title").textContent+" · BEV Flight";
 $("article").href=$("article").href.replace(/(en|index)\.html$/,english?"en.html":"index.html");
 const old=$("pick").value;
 $("pick").replaceChildren(...codes.map(k=>new Option(titleOf(k),k)));
 if(old)$("pick").value=old;
 $("clock").ariaLabel=text("观测时间","Time");
 for(let i=0;i<2;i++)$(cameras[i]).ariaLabel=viewName(i)+text("图像，点击查像素坐标"," image. Pick a pixel to inspect.");
 $("world").ariaLabel=text("预测高度图，方向键旋转","Predicted heights. Rotate using the arrow keys.");
 $("method").innerHTML=(english?[
 "YOLO-World sees only two 480 × 480 RGB frames rendered at the aircraft pose. Both lenses have a 100° field of view. Their optical centres coincide, so image overlap alone cannot provide stereo depth.",
 "A compact network estimates optical depth and semantics from each image and a 12 × 12 sparse depth scan. An independent simulation of noisy range returns supports the column map.",
 "For a pixel (u, v) of depth z, the camera ray is z × [(u − 239.5) / f, (v − 239.5) / f, 1]. Camera rotation gives body coordinates. Aircraft attitude and translation give east, north and up.",
 "A 5 m cell proposes a match. Within five seconds at least three positions 3 m apart must agree within 2.5 m of a current 3D proposal. The two cameras contribute only one time vote."
 ]:[
 "YOLO-World 只接收按机体位姿渲染的两张 480 × 480 彩色图像。两台相机的视场角都是 100°，光心重合，重叠部分没有可用于双目测距的基线。",
 "小模型利用图像和每台相机 12 × 12 个稀疏深度采样估计语义、光轴深度。另一路仿真带噪测距为 BEV 提供柱高依据。",
 "像素 (u, v) 在相机系中的位置为 z × [(u − 239.5) / f, (v − 239.5) / f, 1]。先按相机安装角转入机体系，再按飞机姿态和位置转入东、北、天坐标。",
 "先在 5 米格里找候选。5 秒内至少要有 3 个相隔不小于 3 米的机位，命中当前三维候选点 2.5 米内。同一时刻的两台相机合计只投一票。"
 ]).map(s=>"<li>"+s+"</li>").join("");
 if(nounPanel)$("method").insertAdjacentHTML("beforeend","<li>"+text("片段位于切片边缘。画面中的浅蓝色斜边是渲染范围截断，边缘以外没有有效深度。保留检测器实际收到的画面，不能据此推断真实湖岸。","The pale-blue diagonal edge is a rendering cutoff near the tile boundary. Outside it there is no valid depth. The detector received this image. The edge does not describe a physical shore.")+"</li>"+"<li>"+text("这个对照实验只要求一个同名框。用通用水体类别判断坐标，容易让错误的类别触发正确的几何证据。事后按瑞士联邦矢量图层核对。图层的 pool 是水池，范围比检测词 swimming pool 更广，标注也可能有误。","This control requires only one box matching the requested noun. A wrong label can borrow accurate water geometry. Subtypes are checked after flight against Swiss federal vector labels. The map category “pool” is broader than the detector term “swimming pool”. Map labels can contain errors.")+"</li>");
 if(seq)describe();
}
function describe(){
 $("order").textContent=seq.command[english?1:0];
 $("code").textContent=seq.tile+"  /  "+seq.speed+" m/s  /  "+(seq.noise?text("曝光与噪声扰动","perturbed"):text("标准曝光","clean"));
 $("explain").textContent=text("表中列出最终被采纳的像素。点击时间可回看。误差是同一条射线上，预测点与仿真网格实际首个交点之间的三维距离。","These are the pixels retained at confirmation. Select a time to replay it. Error is the 3D distance between the estimate and the simulated mesh’s first hit on that ray.");
 $("detail").textContent=text("屏幕按时间回溯最终入选点。数字只累计截至所选时刻的观测。网络输出、检测框与判定在读入评分真值前已固定。","The replay traces the final association. Coordinates accumulate only observations through the selected time. Estimates, boxes and decisions are fixed before reference data are read.");
 series();
 const proof=$("proof");proof.replaceChildren();
 const header=document.createElement("div");header.className="hit";
 for(const s of [text("时间","Time"),text("像素","Pixel"),text("检测分数","Box score"),text("三维误差","3D error")]){let b=document.createElement("small");b.textContent=s;header.append(b)}
 proof.append(header);
 for(const [i,f] of seq.frames.entries()){
  for(const o of f.observations){
   const el=document.createElement("div");el.className="hit";el.dataset.i=i;el.dataset.wrong=String($("compare").checked&&!correct(o));
   const b=document.createElement("button");b.textContent=fmt(f.t,0)+" s "+(o.camera==="front"?"F":"D");
   b.onclick=()=>{halt();jump(i);inspect(cameras.indexOf(o.camera),...o.pixel);};
   const show=val=>{let x=document.createElement("span");x.textContent=val;return x};
   el.append(b,show(o.pixel.join(", ")),show(o.conf?fmt(o.conf,3):text("仅语义","Dense")),show(!$("compare").checked||o.error_m==null?"—":fmt(o.error_m)+" m"));
   proof.append(el);
  }
 }
 draw();
}
function halt(){clearInterval(timer);timer=0;$("play").textContent=text("▶ 回放","▶ Play");}
function jump(i){index=i;picked=null;$("clock").value=i;draw();}
function play(){
 if(timer){halt();return}
 if(index===seq.frames.length-1)jump(0);
 $("play").textContent=text("Ⅱ 暂停","Ⅱ Pause");
 timer=setInterval(()=>{if(index>=seq.frames.length-1){halt();return}jump(index+1);if(index===seq.frames.length-1)halt()},1000);
}
async function show(key){
 halt();picked=null;let token=++epoch;
 $("pick").value=key;$("error").textContent=text("正在读入同步画面…","Loading matched exposures…");
 const bin=binary(SEQUENCES[key]);
 const decoded=await new Response(new Blob([bin]).stream().pipeThrough(new DecompressionStream("gzip"))).json();
 await Promise.all(decoded.frames.map(async f=>{
  f.cols=new Int16Array(binary(f.columns).buffer);
  f.depth=new Int16Array(binary(f.rays).buffer);
  f.im=await Promise.all(f.photos.map(async url=>{const im=new Image();im.src=url;await im.decode();return im}));
 }));
 if(epoch!==token)return;
 seq=decoded;index=seq.frames.length-1;az=.68;tilt=.55;zoom=1;
 $("clock").max=index;$("clock").value=index;$("error").textContent="";
 describe();
}
function fail(e){$("error").textContent=String(e?.message||e);console.error(e)}
function inspect(c,u,v){
 const f=seq.frames[index];
 const clamp=a=>Math.min(95,Math.max(0,Math.round((a-2)/5)));
 u=clamp(u);v=clamp(v);
 const i=4*((c*96+v)*96+u),d=f.depth[i]/100,z=f.depth[i+1]/100;
 const pixel=[u*5+2,v*5+2],scale=f.focal;
 const ray=rotate([(pixel[0]-239.5)/scale,(pixel[1]-239.5)/scale,1],f.optics[c]);
 const ground=a=>a?sum(f.pos,scaled(ray,a)):null;
 const obs={camera:cameras[c],pixel,world:ground(d),reference_point:ground(z),error_m:z&&d?len(ray)*Math.abs(d-z):null,body:d?local(scaled(ray,d),f.axes):null,reference_class:z?f.depth[i+3]:6,kind:f.depth[i+2],anchor:u%8===4&&v%8===4};
 picked=obs;halt();draw();
}
function canvasCamera(c){
 const f=seq.frames[index],name=cameras[c],ctx=$(name).getContext("2d");
 ctx.setTransform(2,0,0,2,0,0);ctx.drawImage(f.im[c],0,0,480,480);
 const chosen=f.observations.find(o=>o.camera===name),o=picked?(picked.camera===name?picked:null):chosen;
 const stroke=(rect,color,size)=>{let [x,y,x1,y1]=rect;ctx.strokeStyle=color;ctx.lineWidth=size;ctx.strokeRect(x,y,x1-x,y1-y)};
 if($("boxes").checked){
  for(const [k,q,...r] of f.detections[c]){stroke(r,"#eaf9ffb3",1.7)}
 }
 if(chosen?.xyxy&&!picked){
  const [a,b,x,y]=chosen.xyxy;
  stroke(chosen.xyxy,"#102931",6);stroke(chosen.xyxy,"#55ffba",3);
  const s=chosen.word+" "+fmt(chosen.conf,3);
  ctx.font="bold 15px ui-monospace,monospace";let w=ctx.measureText(s).width;
  const left=Math.min(a,480-w-13),top=b>35?b-27:(y<445?y+2:8);
  ctx.fillStyle="#062f32e8";ctx.fillRect(left,top,w+13,25);ctx.fillStyle="#8affce";ctx.fillText(s,left+6,top+18);
 }
 if(o){
  const [x,y]=o.pixel;
  for(let s of [0,1]){
   ctx.strokeStyle=s?"#ffe273":"#112331";ctx.lineWidth=s?2.8:6;ctx.beginPath();
   ctx.arc(x,y,7.5,0,Math.PI*2);ctx.stroke();
   ctx.beginPath();for(let [i,j] of [[1,0],[0,1],[-1,0],[0,-1]]){
    ctx.moveTo(x+11*i,y+11*j);ctx.lineTo(x+22*i,y+22*j);
   }ctx.stroke();
  }
  ctx.fillStyle="#ffe273";ctx.fillRect(x-2,y-2,4,4);
 }
 let sub=$(name+"Sub");
 sub.textContent="";
 if(o){
  const s=document.createElement("strong");s.textContent="("+o.pixel.join(", ")+")";sub.append(s);
  let tag=picked?words()[o.kind]:o.conf?"YOLO "+fmt(o.conf,3):text("语义","Dense");
  sub.append(document.createTextNode(" "+tag));
  if(o.anchor)sub.append(document.createTextNode(" ◇"));
 }else{
  const num=f.detections[c].length;
  sub.textContent=text("本帧未采用 · "+num+" 框","No vote · "+num+" boxes");
 }
}

function world(){
 const f=seq.frames[index],g=seq.grid,el=$("world"),w=el.clientWidth,h=el.clientHeight,ratio=Math.min(2.5,Math.max(1.6,devicePixelRatio));
 if(!w||!h)return;
 el.width=Math.round(w*ratio);el.height=Math.round(h*ratio);
 const ctx=el.getContext("2d");ctx.scale(ratio,ratio);
 const base=ctx.createLinearGradient(0,0,0,h);base.addColorStop(0,"#254852");base.addColorStop(1,"#112f3c");ctx.fillStyle=base;ctx.fillRect(0,0,w,h);
 const p=f.pos,target=picked?.world||f.point;
 const ref=$("compare").checked?(picked?[picked.reference_point].filter(Boolean):f.observations.map(o=>o.reference_point).filter(Boolean)):[];
 const yaw=Math.atan2(f.axes[0][1],f.axes[0][0])+az;
 const front=[Math.cos(yaw),Math.sin(yaw),0],right=[Math.sin(yaw),-Math.cos(yaw),0],up=[0,0,1];
 const ct=Math.cos(tilt),st=Math.sin(tilt);
 function plane(xyz){
  const d=minus(xyz,p),along=dot(d,front),across=dot(d,right);
  return [across,-along*st-d[2]*ct,along*ct-d[2]*st];
 }
 const t=plane(target);
 const span=seq.frames.reduce((v,r)=>Math.max(v,len(minus(r.point,r.pos))),0);
 const scale=Math.min(w/(Math.max(95,span*1.24)),h/(Math.max(72,span*.92)),.72*w/(1+Math.abs(t[0])),.64*h/(1+Math.abs(t[1])))*zoom;
 const ox=w*.49-t[0]*scale*.46,oy=h*.45-t[1]*scale*.47;
 const screen=a=>{const q=plane(a);return[ox+q[0]*scale,oy+q[1]*scale]};
 function path(vertices,fill,stroke,width=1){
  ctx.beginPath();vertices.forEach(([x,y],i)=>i?ctx.lineTo(x,y):ctx.moveTo(x,y));
  if(fill){ctx.closePath();ctx.fillStyle=fill;ctx.fill()}
  if(stroke){ctx.strokeStyle=stroke;ctx.lineWidth=width;ctx.stroke()}
 }
 function ring(x,y,color,r=4,lw=1.4,inside=null){
  ctx.beginPath();ctx.arc(x,y,r,0,Math.PI*2);if(inside){ctx.fillStyle=inside;ctx.fill()}ctx.strokeStyle=color;ctx.lineWidth=lw;ctx.stroke();
 }
 function tag(x,y,s,bg,fg){
  ctx.font="600 11px ui-monospace,monospace";let d=ctx.measureText(s).width+12;
  let a=Math.max(4,Math.min(x,w-d-4)),b=Math.max(5,Math.min(y,h-24));
  ctx.fillStyle=bg;ctx.beginPath();ctx.roundRect(a,b,d,19,4);ctx.fill();ctx.fillStyle=fg;ctx.fillText(s,a+6,b+13);
 }
 const cells=[],s=g.cell/2,half=g.cell;
 const colors=[["#516975","#395668","#3c6069"],["#9cb6c3","#536f80","#698696"],["#478374","#296453","#326e61"],["#2a8ba3","#226877","#196677"],["#74838c","#445363","#536371"],["#88a772","#547c62","#719567"]];
 let wanted=picked?Math.floor((target[0]-g.x0)/g.cell+.5)+g.width*Math.floor((target[1]-g.y0)/g.cell+.5):seq.cell;
 for(let i=0;i<f.cols.length;i+=4){
  const k=f.cols[i]&65535,x=g.x0+(k%g.width)*half,y=g.y0+Math.floor(k/g.width)*half,z=f.cols[i+1]/10;
  const code=f.cols[i+3],color=colors[code%8],loc=[x,y,z],pt=screen(loc);
  if(pt[0]<-17*scale||pt[0]>w+17*scale||pt[1]>h+12*scale||pt[1]<-65*scale)continue;
  cells.push([dot(front,minus(loc,p)),x,y,z,Math.min(f.cols[i+2]/10,z-1.1),color,k,code]);
 }
 cells.sort((a,b)=>b[0]-a[0]);
 let highlight;
 for(let [,x,y,z,z0,color,k,code] of cells){
  const xx=front[0]>0?-s:s,yy=front[1]>0?-s:s;
  const near=[x+xx,y+yy,z],a=[x+xx,y-yy,z],b=[x-xx,y+yy,z],back=[x-xx,y-yy,z];
  const floor=v=>[v[0],v[1],z0];
  const roof=[near,a,back,b].map(screen);
  const b1=screen(floor(near)),b2=screen(floor(a)),b3=screen(floor(b));
  ctx.globalAlpha=Math.min(1,.56+.08*((code>>3)%8)+.14*(code>>6)/100);
  path([roof[0],roof[1],b2,b1],color[1],"#132e3977",.38);
  path([roof[0],roof[3],b3,b1],color[2],"#132e3977",.38);
  path(roof,color[0],"#19364590",.50);
  if(k===wanted)highlight=[roof,code,z];
 }
 ctx.globalAlpha=1;
 if(highlight)path(highlight[0],"#f6d66799","#ffe474",1.8);
 const origin=screen(p),dest=screen(target);
 if(!picked){
  const track=seq.frames.slice(0,index+1).map(r=>screen(r.pos));
  path(track,null,"#0e2432",4);path(track,null,"#86eaef",2);
  for(let a of track.slice(0,-1))ring(...a,"#a5faff",2,1,"#93d9e7");
 }
 for(let x of ref){
  let d=screen(x);
  ctx.setLineDash([4,3]);path([dest,d],null,"#ffab86",1.5);ctx.setLineDash([]);
  path([[d[0],d[1]-5],[d[0]-5,d[1]],[d[0],d[1]+5],[d[0]+5,d[1]]],"#ff9276","#503335",1);
 }
 path([origin,dest],null,"#16252cab",4);path([origin,dest],null,"#ffe27d",1.9);
 ring(...dest,"#182c35",7.6,3);ring(...dest,"#ffe27d",7.5,2);ring(...dest,"#ffe990",2.8,1,"#ffe990");
 if(!picked)for(let o of f.observations)ring(...screen(o.world),"#fff4b7",2,1,"#ffe27d");
 const refRight=ref.some(a=>screen(a)[0]>dest[0]+4);
 tag(dest[0]+(refRight?-71:11),dest[1]+(refRight?-27:9),fmt(len(minus(target,p)),1)+" m","#ffdf78","#102933");
 // Aircraft glyph in the actual body orientation. Screen size is fixed for legibility.
 const glyph=a=>{
  const q=plane(sum(p,rotate(a,f.axes)));
  return [origin[0]+q[0],origin[1]+q[1]];
 };
 const pins=[[-9,-12,-1],[-9,12,-1],[10,12,-1],[10,-12,-1]].map(glyph);
 for(const v of pins){path([origin,v],null,"#102637",6);path([origin,v],null,"#d5e4ec",3)}
 for(const [x,y] of pins){
  ctx.beginPath();ctx.ellipse(x,y,6.7,Math.max(2,6.7*st),0,0,Math.PI*2);
  ctx.fillStyle="#0e314cbd";ctx.fill();ctx.strokeStyle="#e3faf8";ctx.lineWidth=1.1;ctx.stroke();
  ring(x,y,"#7af8cd",1.5,.6,"#7af8cd");
 }
 path([[13,0,-3],[3,-5,-3],[-9,-3,-3],[-9,3,-3],[3,5,-3]].map(glyph),"#effff8","#0e3341",1.7);
 path([[18,0,-3],[6,-3.5,-3],[6,3.5,-3]].map(glyph),"#68ffc5","#0e3341",1.1);
 const bar=scale>2?10:25,start=14;
 path([[start,h-18],[start+bar*scale,h-18]],null,"#162939",4);
 path([[start,h-18],[start+bar*scale,h-18]],null,"#e2f7ee",2);
 tag(8,h-42,bar+" m","#0f2c3aab","#effffa");
 const mx=w-35,my=h-36;
 for(const [dir,col,n] of [[front,"#8df2c1","F"],[right,"#ffc879","R"],[up,"#93dbfe","D"]]){
  const v=dir===up?f.axes[2]:n==="F"?f.axes[0]:f.axes[1],q=plane(sum(p,v));
  path([[mx,my],[mx+q[0]*16,my+q[1]*16]],null,col,2);
  ctx.font="bold 10px ui-monospace,monospace";ctx.fillStyle=col;ctx.fillText(n,mx+q[0]*23-3,my+q[1]*23+3);
 }
 const info=highlight?words()[highlight[1]%8]+" · "+fmt(highlight[2],1)+" m · "+((highlight[1]>>3)%8)+text(" 帧"," frames"):text("未观测","unobserved");
 $("mapSub").textContent="5 m BEV   /   "+info;
}
function draw(){
 if(!seq)return;
 const f=seq.frames[index],context=picked||f;probe(f);
 for(let c=0;c<2;c++)canvasCamera(c);
 world();
 $("now").textContent=fmt(f.t,1)+" s";
 $("votes").textContent=text(f.votes+" 个机位 ",f.votes+" poses ");
 for(let i=0;i<seq.frames.at(-1).votes;i++){const b=document.createElement("i");if(i<f.votes)b.className="on";$("votes").append(b)}
 $("coord").textContent=picked?text("单像素 · 机体系","Pixel · body frame"):text("多帧融合 · 机体系","Fused · body frame");
 $("point").textContent=picked?(picked.world?words()[picked.kind]+" · "+(picked.anchor?text("测距锚点","Anchor"):text("模型预测","Inferred")):text("无有效深度","Depth unavailable")):"ENU "+vec(f.point);
 for(const [i,n] of ["forward","right","downward"].entries())$(n).innerHTML=context.body?fmt(context.body[i])+"<small> m</small>":"—";
 const errors=f.observations.map(o=>o.error_m).filter(m=>m!==null);
 const e=picked?picked.error_m:errors.length?errors.reduce((a,b)=>a+b,0)/errors.length:null;
 $("statName").textContent=picked?text("像素误差","Pixel error"):text("本帧平均三维误差","Frame ray MAE");
 $("accuracy").innerHTML=$("compare").checked&&e!=null?fmt(e)+"<small> m</small>":"—";
 $("accuracy").parentNode.dataset.warn=Boolean(e>5);
 for(const r of document.querySelectorAll(".hit[data-i]"))r.classList.toggle("on",Number(r.dataset.i)===index);
 $("truth").hidden=!$("compare").checked;
}
$("pick").onchange=e=>show(e.target.value).catch(fail);
$("lang").onclick=()=>{halt();english=!english;i18n();halt()};
$("back").onclick=()=>{halt();jump(Math.max(0,index-1))};
$("next").onclick=()=>{halt();jump(Math.min(seq.frames.length-1,index+1))};
$("play").onclick=()=>{if(seq)play()};
$("clock").oninput=e=>{halt();jump(Number(e.target.value))};
$("reset").onclick=()=>{picked=null;draw()};
$("home").onclick=()=>{az=.68;tilt=.55;zoom=1;draw()};
$("boxes").onchange=draw;
$("compare").onchange=()=>{describe()};
for(const [c,n] of cameras.entries()){
 $(n).onclick=e=>{const b=$(n).getBoundingClientRect();inspect(c,(e.clientX-b.x)*480/b.width-.5,(e.clientY-b.y)*480/b.height-.5)};
 $(n).onkeydown=e=>{
  if(!["Enter","ArrowLeft","ArrowRight","ArrowUp","ArrowDown"].includes(e.key))return;
  e.preventDefault();
  let [u,v]=picked&&picked.camera===n?picked.pixel:[242,242];
  inspect(c,u+(e.key==="ArrowLeft"?-5:e.key==="ArrowRight"?5:0),v+(e.key==="ArrowUp"?-5:e.key==="ArrowDown"?5:0));
 };
}
const map=$("world");
map.onpointerdown=e=>{map.setPointerCapture(e.pointerId);drag=[e.clientX,e.clientY,az,tilt]};
map.onpointermove=e=>{if(!drag)return;az=drag[2]+(e.clientX-drag[0])*.011;tilt=Math.max(.18,Math.min(1.49,drag[3]+(e.clientY-drag[1])*.008));world()};
map.onlostpointercapture=map.onpointerup=map.onpointercancel=()=>{drag=null};
map.onwheel=e=>{e.preventDefault();zoom=Math.max(.5,Math.min(3,zoom*Math.exp(-e.deltaY*.0017)));world()};
map.onkeydown=e=>{if(!e.key.startsWith("Arrow"))return;e.preventDefault();az+=(e.key==="ArrowRight"?.15:e.key==="ArrowLeft"?-.15:0);tilt=Math.max(.18,Math.min(1.49,tilt+(e.key==="ArrowUp"?.12:e.key==="ArrowDown"?-.12:0)));world()};
$("save").onclick=()=>{
 const frames=seq.frames.map(({im,rays,columns,cols,depth,photos,...rest})=>rest);
 const blob=new Blob([JSON.stringify({...seq,frames},null,2)],{type:"application/json"});
 const u=URL.createObjectURL(blob),a=document.createElement("a");a.href=u;a.download=seq.key.replaceAll("/","-")+".json";a.click();setTimeout(()=>URL.revokeObjectURL(u),500);
};
window.addEventListener("resize",()=>{if(seq)world()});
i18n();show(codes.includes(params.get("case"))?params.get("case"):codes[0]).catch(fail);

