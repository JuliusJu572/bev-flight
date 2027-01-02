"use strict";
const $=id=>document.getElementById(id), params=new URLSearchParams(location.search);
let zh=(params.get("lang")||navigator.language).startsWith("zh"), selected=0, d, arms, cursor=0, duration=0,focus=0,rayIndex=0,busy=0,showing=0,playing=false,clock=0,raf=0,ids=[];
const alt=(c,e)=>zh?c:e;
const lang={
 desk:["转向复核","DECISIONS"],title:["飞机为什么在这里转弯？","What made the aircraft turn?"],
 aRay:["A 采纳的像素","A · selected"],bRay:["B 采纳的像素","B · selected"],
 showbox:["显示目标词相关的框","Boxes for this cue"],tight:["局部放大","Magnify"],jump:["回到首次决策","First decision"],
 front:["前视 · 12°","Forward · 12°"],down:["下视 · 90°","Down · 90°"],route:["实际轨迹 · 北朝上","Track · north up"],
 heading:["把一个转向决定拆回像素","Trace the turn back to the pixels"],
 detail:["选择 A 或 B，再点一行，跳回相机拍到它的那一秒。同一机位的前视和下视合计只投一票。机体系采用前、右、下，左侧为负。","Choose A or B and pick a row to inspect its exposure. Simultaneous camera views share one vote. Body axes are forward, right and down. Negative right means left."],
 visible:["这条搜索航线上有多少证据？","What could the search have seen?"],
 availableHelp:["依次列前视与下视。离线统计覆盖整段无转向的搜索录像。类别像素按 96 × 96 采样，框来自 480 × 480 原图。提前转弯的版本只接触到转向之前及当秒的图像。","Forward and down, in that order. Offline counts cover the entire no-turn reference scan. Class pixels are sampled at 96 × 96 and boxes at 480 × 480. Each flight sees images only through its own decision."],
 read:["如何看这次对照","Reading this comparison"],
 counts:["候选格来自实时感知，框支持指其中另有目标词框加权的格数。只有在多个不同机位上、同一 5 米格内、空间位置彼此吻合的射线才可能触发。不同版本对框的要求不同。","Eligible cells come from current perception. Box support counts eligible cells with matching box evidence. A turn needs spatially consistent rays from distinct poses in a common 5 m cell. Box requirements vary by policy."],
 readHelp:["“单射线误差”从该帧估计点量到对应射线的首个表面交点。“融合点间距”从最后确认的位置量到同一参考交点。两者均在飞行后计算。即使几何误差小也会认错地物。","Ray error compares one estimated pixel lift with the first surface hit along that ray. Fix distance compares the fused point with that same hit. Both are postflight checks. Good geometry can still accompany a wrong label."],
 all:["22 种配置的最终结果 · 点击切换 A","All 22 outcomes · click to change A"],
 limits:["七个例子是为解释机制选取的。每行是一种策略在同一任务的表现。它们共用一次起飞条件，不能当作 22 个独立样本。还需看完整任务集的成绩。","These seven illustrations were selected to explain behaviour. Each row runs a policy on the same launch. They are not 22 independent samples. Use the full evaluation for success rates."],
 integrity:["原始记录和复核","Records and verification"],
 integrityHint:["相机摘要针对两张原始 RGB 的连续字节，前视在先。画面为 WebP 预览。日志摘要针对原始压缩飞行记录。下载文件包含两种选择的射线、每秒统计和 5 Hz 展示轨迹。","The camera digest covers the two original RGB arrays, forward first. Previews use WebP. Track digests cover full compressed flight logs. Download the selected rays, per-second counts and 5 Hz display tracks here."],
 export:["下载 A / B 对照 JSON","Download A / B JSON"],
 source:["苏黎世三维场景 · 仿真机载相机与稀疏测距 · 地理数据 © swisstopo 与苏黎世州","Zürich · simulated cameras with sparse ranging · geodata © swisstopo and Canton of Zürich"],
 method:["相机与机体系说明 ↗","Camera geometry ↗"]
};
const topics=[
 [["误转","False turn"],["寻找水体，右转 180 m，再左转 150 m","Water → right 180 m → left 150 m"],
 ["基础版把运动场认成水。一个置信度约 0.020 的 swimming pool 框支持了最后一票。另一个版本搜到结束也没有转弯。","A compact model mistook a sports pitch for water. A swimming pool box with confidence near 0.020 supported the final vote. The adaptive model finished the search without turning."]],
 [["漏检","Missed water"],["寻找水体，右转 160 m，再左转 130 m","Water → right 160 m → left 130 m"],
 ["两路相机拍到了水。YOLO 没有给出任何水体框。只有结合既有巡测与公开地类比例的配置通过了这趟任务，它仍需三次机载观测。","Water was visible to both cameras. YOLO returned no water boxes. Only a policy using an earlier survey plus public land cover passed. It still required three current observations."]],
 [["树与三次转向","Tree & three turns"],["看到树后左转 160 m，右转 150 m，再右转 160 m","Tree → left 160 m → right 150 m → right 160 m"],
 ["第 7 秒的确认触发了三段相对指令。只用下视框的对照未确认。切到同系列的双视角配置可以缩小比较范围。","One fix at 7 s initiates three relative legs. The down-only box policy missed it. Compare other ranked-square-pupil options to narrow the comparison."]],
 [["道路","Road"],["看到道路后左转 170 m，再右转 160 m","Road → left 170 m → right 160 m"],
 ["前视限定版本未确认。自适应融合采纳了 8 条射线，其中 5 条来自下视。看两个视角中道路的大小和遮挡。","A forward-only policy missed this road. Adaptive fusion kept eight rays, five from the downward view. Compare the scale of the road and the occlusions."]],
 [["四次转向","Four turns"],["建筑物 → 右 150 m → 左 150 m → 右 160 m → 右 140 m","Building → R 150 m → L 150 m → R 160 m → R 140 m"],
 ["两种规则都在第 5 秒确认建筑。一种采纳 8 条无框支持的射线，另一种要求至少一个框。此后执行四段相对位移，不会每次转向都重新找楼。","Both policies confirmed a building at 5 s. One accepted eight rays without box support. The other required at least one box. Four relative legs followed a single recognition event."]],
 [["建筑与框","Boxes on/off"],["看到建筑物后左转 180 m，再右转 130 m","Building → left 180 m → right 130 m"],
 ["同一自适应模型，用框和关闭框的版本都完成了任务。可比较各自选中的像素与机体系位置。","The same adaptive model completed this task with and without boxes. Inspect the selected pixels and body coordinates in each run."]],
 [["树冠","Canopy"],["看到树木后左转 170 m，再右转 120 m","Tree → left 170 m → right 120 m"],
 ["两种策略在同一秒确认树木。它们选中的像素略有差异。无人机只需要从当前位置按指令飞，并不飞向树冠。","Both policies confirmed trees in the same second using different pixels. The aircraft executes relative legs from the present pose. It does not home in on the canopy."]]
];
const reasons={pass:["通过","Pass"],false_turn:["误转","False turn"],unconfirmed:["未确认","Unconfirmed"],wrong_cell:["位置错","Wrong location"],motion:["动作未通过","Motion"],safety:["安全检查失败","Safety"],stop:["未停稳","Did not stop"]};
const kinds=[["其他","Other"],["建筑","Building"],["树木","Tree"],["水体","Water"],["道路","Road"],["运动场","Sports pitch"],["无回波","No return"]];
const colors=["#4dffce","#dca4ff"], images=new Map();
const str=pair=>alt(...pair),f=(n,k=2)=>n==null?"—":n.toFixed(k),sum=(r,p)=>r.reduce((n,x)=>n+Number(!!x[p]),0),label=i=>i?"B":"A";
const stat=(name,val)=>'<span>'+name+'<b>'+val+'</b></span>';
const loc=name=>name==="reobserve-context"?alt("既有巡测 + 公开地类","Earlier survey + land cover"):
 (name.startsWith("patrol-")||name==="reobserve-patrol")?alt("既有巡测 + 机载","Earlier survey + onboard"):alt("仅当次机载","Onboard only");
function option(n){
 const info=loc(n);
 return n.startsWith("patrol")||n.startsWith("reobserve")?n+" · "+info:n;
}
function nouns(){
 document.documentElement.lang=zh?"zh-CN":"en";document.title="BEV Flight · "+str(lang.title);
 for(const t of document.querySelectorAll("[data-i]")) t.textContent=str(lang[t.dataset.i]);
 $("language").textContent=alt("English","中文");
 $("tabs").innerHTML=topics.map((v,i)=>'<button data-id="'+i+'">'+str(v[0])+'</button>').join("");
 $("tabs").querySelectorAll("button").forEach((b,i)=>b.onclick=()=>select(i));
 for(const key of ["a","b"])$(key).innerHTML=catalog.arms.map(n=>'<option value="'+n+'">'+option(n)+'</option>').join("");
 document.querySelector("footer a").href="https://github.com/JuliusJu572/bev-flight/blob/main/ONBOARD"+alt(".zh-CN","")+".md";
}
function title(){
 const c=catalog.cases[selected],t=topics[selected];
 [...$("tabs").children].forEach((b,i)=>{b.classList.toggle("sel",i===selected);b.setAttribute("aria-pressed",String(i===selected))});
 $("id").textContent=c.tile+"   /   "+c.k+"   /   "+c.passing+alt(" 个配置通过，共 22 个"," of 22 policies passed");
 $("task").textContent=str(t[1]);$("why").textContent=str(t[2]);
}
async function select(i,custom){
 stop();selected=i;title();let tag=++busy,key=catalog.cases[i].k;
 $("stage").hidden=true;$("pending").hidden=false;$("pending").textContent=alt("正在打开双路相机记录…","Opening camera records…");
 if(!cache.has(key)){
  try{await new Promise((resolve,reject)=>{const script=document.createElement("script");script.onload=resolve;script.onerror=reject;script.src=key+".js";document.head.appendChild(script)})}
  catch{if(busy===tag)$("pending").textContent=alt("文件读取失败，请检查网络后重试。","Could not load the recording. Try again after checking the connection.");return}
 }
 if(tag!==busy)return;
 d=cache.get(key);images.clear();showing++;$("stage").hidden=false;$("pending").hidden=true;
 setArms(custom||d.start);
}
function first(){
 let found=arms.filter(a=>a.point).map(a=>a.n-1);return found.length?Math.min(...found):Math.min(...arms.map(a=>a.n-1))
}
function setArms(names,t,keep){
 stop();ids=[...names];arms=ids.map(n=>d.arms[n]);
 duration=Math.max(...arms.map(a=>a.track.at(-1)[0]));$("frame").max=duration;
 $("marks").innerHTML=arms.map((a,i)=>a.steps.map(s=>'<span class="'+(i?"b":"")+'" style="left:'+s[0]*100/duration+'%"></span>').join("")).join("");
 for(const [i,a] of arms.entries()){
  $(i?"b":"a").value=ids[i];const card=$("card"+i),status=card.querySelector("strong");
  status.textContent=str(reasons[a.reason]);status.className=a.reason==="pass"?"":"fail";
  const count=new Set(a.rays.map(r=>r.time)).size;
  card.querySelector("p").textContent=loc(ids[i])+"  ·  "+(a.point?alt((a.n-1)+" s 确认 · "+count+" 个机位 · 有框支持 "+sum(a.rays,"supported")+"/"+a.rays.length+" 条射线","Fix at "+(a.n-1)+" s · "+count+" poses · box support on "+sum(a.rays,"supported")+"/"+a.rays.length+" rays"):alt(a.n+" 帧对，未发转向指令，末速 ","No turn in "+a.n+" pairs · end speed ")+f(a.speed)+" m/s");
 }
 focus=keep?focus:arms[0].rays.length?0:1;rayIndex=Math.max(0,arms[focus].rays.length-1);
 const v=d.visibility;
 $("available").innerHTML=[["frames",alt("相机对数","RGB pairs")],["pixels",alt("全图目标像素","All cue pixels")],["in_search",alt("范围内像素","Inside search")],["boxes",alt("目标词框数","Cue boxes")]].map(([n,k])=>stat(k,Array.isArray(v[n])?v[n].join(" / "):v[n])).join("");
 $("results").innerHTML=catalog.arms.map(n=>'<button data-key="'+n+'" class="'+(n===ids[0]?"sel":"")+'">'+n+'<b class="'+(d.arms[n].reason==="pass"||n===ids[0]?"":"fail")+'">'+str(reasons[d.arms[n].reason])+'</b></button>').join("");
 for(let b of $("results").children)b.onclick=()=>{setArms([b.dataset.key,ids[1]]);$("card0").scrollIntoView({block:"start"})};
 drawTable();seek(t??first());
}

function load(index,camera){
 const key=index*2+camera;
 if(!images.has(key)){
  const img=new Image();img.src=d.series[index].rgb[camera];
  images.set(key,img.decode().then(()=>img));
 }
 return images.get(key);
}
function ring(ctx,x,y,r,color){
 ctx.beginPath();ctx.arc(x,y,r,0,Math.PI*2);ctx.strokeStyle="#061c25";ctx.lineWidth=4;ctx.stroke();ctx.strokeStyle=color;ctx.lineWidth=2.4;ctx.stroke()
}
async function cameras(t){
 const seq=++showing;
 const i=Math.min(Math.floor(t),Math.max(...arms.map(a=>a.n-1)));
 const step=d.series[i], visible=arms.map((a,k)=>i<a.n?label(k):"").filter(Boolean).join(" + ");
 const prev=await Promise.all([load(i,0),load(i,1)]);if(seq!==showing)return;
 for(let c=0;c<2;c++){
  const canvas=$("view"+c),ctx=canvas.getContext("2d"),rays=arms.map(a=>a.rays.filter(r=>r.time===i&&r.camera===(c?"down":"front"))),center=rays[focus][0]||rays[1-focus][0];
  let zoom=$("crop").checked&&center?3:1,span=480/zoom;
  const bound=p=>Math.min(480-span,Math.max(0,p-span/2));
  const x=zoom>1?bound(center.u):0,y=zoom>1?bound(center.v):0;
  ctx.setTransform(2,0,0,2,0,0);
  ctx.drawImage(prev[c],x,y,span,span,0,0,480,480);
  if($("boxes").checked)for(let [idx,w,q,l,u,r,b] of step.boxes[c]){
    const accepted=rays.some(arr=>arr.some(v=>v.supported&&v.box===idx));
    const left=(l-x)*zoom,top=(u-y)*zoom;
    ctx.strokeStyle=accepted?"#ffe85e":"rgba(252,233,139,.86)";
    ctx.lineWidth=accepted?2.8:1.55;
    ctx.strokeRect(left,top,(r-l)*zoom,(b-u)*zoom);
    if(accepted||step.boxes[c].length<4){
     let text=w+'  '+f(q,3);ctx.font='bold 14px ui-monospace, monospace';
     let width=ctx.measureText(text).width+12,tx=Math.min(left,480-width),ty=Math.max(0,top-22);
     ctx.fillStyle="#14232bf2";ctx.fillRect(tx,ty,width,21);ctx.fillStyle="#ffe48a";ctx.fillText(text,tx+6,ty+15)
    }
  }
  for(const [k,group] of rays.entries())for(let ray of group){
   const px=(ray.u+0.5-x)*zoom,py=(ray.v+0.5-y)*zoom;
   ring(ctx,px,py,7+5*k,colors[k]);
   ctx.fillStyle=colors[k];ctx.fillRect(px-1,py-1,2,2)
  }
  canvas.parentElement.querySelector("b").textContent=i+" s · "+visible+" · "+step.boxes[c].length+alt(" 框",step.boxes[c].length===1?" box":" boxes");
 }
 $("caption").textContent=(t>=Math.max(...arms.map(a=>a.n))?
 alt("画面停在最后一对用于识别的图像。此时只有轨迹在更新。","Both cue streams ended. Images hold at the last observation while the tracks continue."):
 alt("当前相机对属于 "+visible+"。标记是事后回看的采纳像素，描边显示相关候选框。","Current pair belongs to "+visible+". Rings identify accepted pixels in hindsight. Outlines show cue boxes."))+" "+alt("轨迹按两次实际飞行绘制，浅线为全程，亮线为已飞部分。","Faint lines show the full logged paths. Bright lines show progress.");
 $("hashes").textContent="";
 for(let text of ["RGB · "+i+" s   "+step.sha,...arms.map((q,k)=>label(k)+" · "+ids[k]+"   "+q.sha)]){
  const v=document.createElement("div");v.textContent=text;$("hashes").appendChild(v);
 }
}
function plane(c,x,y,yaw,color){
 c.save();c.translate(x,y);c.rotate(-yaw);
 c.fillStyle=color;c.beginPath();c.moveTo(13,0);c.lineTo(-10,-9);c.lineTo(-5,0);c.lineTo(-10,9);c.closePath();c.fill();c.lineWidth=1.6;c.strokeStyle="#0b292c";c.stroke();c.restore();
}
function topview(t){
 let c=$("trace").getContext("2d");c.setTransform(2,0,0,2,0,0);
 c.fillStyle="#112c31";c.fillRect(0,0,480,480);
 let pts=arms.flatMap(a=>a.track.map(s=>s.slice(1,3)).concat(a.point?[a.point.point]:[]));
 let xx=pts.map(p=>p[0]),yy=pts.map(p=>p[1]);
 let l=Math.min(...xx),r=Math.max(...xx),b=Math.min(...yy),u=Math.max(...yy);
 let w=396/Math.max(80,r-l,u-b);const X=x=>240+w*(x-(l+r)/2),Y=y=>245-w*(y-(u+b)/2);
 c.beginPath();c.strokeStyle="#214449";c.lineWidth=1;
 for(let m=-50;m<1050;m+=50){c.moveTo(X(m),0);c.lineTo(X(m),480);c.moveTo(0,Y(m));c.lineTo(480,Y(m))}
 c.stroke();c.strokeStyle="#adc5c6";c.lineWidth=2;c.beginPath();c.moveTo(21,37);c.lineTo(21+50*w,37);c.stroke();
 c.fillStyle="#d3e5df";c.font='15px ui-monospace, monospace';c.fillText("50 m",21,27);c.fillText("N ↑",420,27);
 let cr=[];
 for(const [i,a] of arms.entries()){
  const q=a.track;let until=q.findLastIndex(row=>row[0]<=t);until=Math.max(0,until);let v=q[until];
  if(until+1<q.length){
   let next=q[until+1],k=(t-v[0])/(next[0]-v[0]);
   v=v.map((p,j)=>p+k*(j===4?Math.atan2(Math.sin(next[j]-p),Math.cos(next[j]-p)):next[j]-p));
  }
  for(let part=0;part<2;part++){
   c.strokeStyle=colors[i];c.lineWidth=i?3.2:5.5;c.globalAlpha=part?0.97:0.23;
   c.setLineDash(i?[9,6]:[]);c.lineJoin="round";c.beginPath();
   let end=part?until+1:q.length;for(let j=0;j<end;j++)c.lineTo(X(q[j][1]),Y(q[j][2]));if(part)c.lineTo(X(v[1]),Y(v[2]));
   c.stroke();
  }
  c.setLineDash([]);c.globalAlpha=1;
  for(const [j,[s,turn]] of a.steps.entries()){
   if(s>t)continue;
   const at=q.find(p=>p[0]>=s)||q.at(-1);
   const x=X(at[1]),y=Y(at[2]);ring(c,x,y,4+i*3,colors[i]);
   c.font='bold 14px ui-monospace, monospace';c.fillStyle=colors[i];c.fillText(label(i)+(j+1)+(turn==="right"?" R":" L"),Math.max(3,Math.min(438,x+8)),y+(i?22:-12));
  }
  if(a.point&&t>=a.n-1){
   const [gx,gy]=a.point.point,p=q.find(p=>p[0]>=a.n-1);
   const x=X(gx),y=Y(gy);c.setLineDash([4,4]);c.strokeStyle=colors[i];c.lineWidth=1.3;
   c.beginPath();c.moveTo(X(p[1]),Y(p[2]));c.lineTo(x,y);c.stroke();c.setLineDash([]);
   c.save();c.translate(x,y);c.rotate(Math.PI/4);c.strokeRect(-5-3*i,-5-3*i,10+6*i,10+6*i);c.restore()
  }
  cr.push([X(v[1]),Y(v[2]),v[4],colors[i]]);
 }
 for(let v of cr)plane(c,...v);
 if(Math.hypot(...[0,1].map(k=>cr[0][k]-cr[1][k]))<4)ring(c,cr[0][0],cr[0][1],16,colors[0]);
 c.font='14px -apple-system,sans-serif';c.fillStyle="#d5e6e0";c.fillText(alt("◇ 确认位置    ○ 发出转向指令","◇ accepted point     ○ turn issued"),18,466);
 $("routeHint").textContent=alt("实线 A · 虚线 B","A solid · B dashed");
}
function telemetry(){
 for(let [k,a] of arms.entries()){
  let n=Math.min(Math.floor(cursor),a.n-1),[cells,matches,count]=a.guard[n],p=a.point;
  const turned=a.steps.filter(s=>s[0]<=cursor);
  const landed=cursor>=a.track.at(-1)[0];
  const status=landed?(p?alt("动作结束","End of flight"):alt("停止搜索","Stopped")):turned.length?alt("执行动作 ","Leg ")+turned.length+"/"+a.steps.length:alt("搜索中","Searching");
  $("s"+k).innerHTML='<strong>'+label(k)+' · '+status+"</strong>　"+n+" s · "+alt("候选格 ","Eligible ")+cells+alt("　框支持 "," · boxed ")+matches+alt("　票 "," · votes ")+count+
   '<div class="fix">'+(p&&cursor>=a.n-1?alt("确认 前 / 右 / 下 ","Fix F / R / D ")+p.body.map(x=>f(x)).join(" / ")+" m":alt("尚无确认位置","No fix yet"))+'</div>';
 }
}
function drawTable(){
 const a=arms[focus],rays=a.rays;
 $("choose").innerHTML=arms.map((a,i)=>'<button class="'+(focus===i?"sel":"")+'">'+label(i)+" · "+a.rays.length+alt(" 条射线"," rays")+'</button>').join("");
 for(let [i,b] of [...$("choose").children].entries())b.onclick=()=>{focus=i;rayIndex=Math.max(0,arms[i].rays.length-1);stop();drawTable();seek(arms[i].n-1)};
 $("ledger").hidden=!rays.length;
 const ctx=$("lens").getContext("2d");
 ctx.fillStyle="#143337";ctx.fillRect(0,0,400,400);
 if(!rays.length){
  $("numbers").innerHTML=stat(alt("检查图像对","Image pairs"),a.n)+stat(alt("最终速度","End speed"),f(a.speed)+" m/s");
  $("proof").textContent=alt("没有采纳的射线。该配置未确认目标。","This policy made no fix and selected no rays.");$("lens").hidden=true;return;
 }
 $("lens").hidden=false;
 const r=rays[rayIndex];$("numbers").innerHTML=[alt("前向","Forward"),alt("右向","Right"),alt("下向","Down")].map((n,i)=>stat(n,f(r.frd[i])+" m")).join("")+stat(alt("光轴深度","Optical depth"),f(r.z_hat)+" m")+stat(alt("图像分数","Pixel score"),f(r.image,3))+stat(alt("BEV 分数","BEV score"),f(r.bev,3));
 const front=r.camera==="front";
 $("proof").innerHTML="<strong>"+r.time+" s · "+(front?alt("前视","Front"):alt("下视","Down"))+"   ("+r.u+", "+r.v+")</strong><p>"+(r.supported?r.label+"  · "+alt("加权值 ","weight ")+f(r.weight,4):alt("无框支持","No box support"))+"</p><p>"+alt("事后图层为 ","Postflight class · ")+str(kinds[r.reference_class])+"</p><p>"+alt("单射线误差 ","Ray error ")+f(r.error_m)+" m<br>"+alt("融合点间距 ","Fix distance ")+f(r.estimate_error_m)+" m</p>";
 load(r.time,front?0:1).then(img=>{
  if(arms[focus].rays[rayIndex]!==r)return;
  ctx.fillStyle="#102f36";ctx.fillRect(0,0,400,400);
  ctx.imageSmoothingEnabled=false;ctx.drawImage(img,200-(r.u+.5)*4,200-(r.v+.5)*4,1920,1920);ring(ctx,200,200,17,colors[focus]);
 });
 $("ledger").querySelector("thead").innerHTML="<tr>"+[alt("机位","Pose"),alt("相机","Camera"),"(u,v)",alt("支持框","Box"),alt("参考类别","Reference"),alt("单射线误差","Ray error"),alt("融合点间距","Fix distance"),alt("机身坐标 (m)","Body FRD (m)")].map(s=>"<th>"+s+"</th>").join("")+"</tr>";
 $("ledger").querySelector("tbody").innerHTML=rays.map((p,i)=>'<tr class="'+(i===rayIndex?"hi":"")+'"><td><button>'+p.time+" s ↗</button></td><td>"+(p.camera==="front"?alt("前视","Front"):alt("下视","Down"))+"</td><td>"+p.u+", "+p.v+"</td><td>"+(p.supported?p.label:"—")+"</td><td>"+str(kinds[p.reference_class])+"</td><td>"+f(p.error_m)+" m</td><td>"+f(p.estimate_error_m)+" m</td><td>"+p.frd.map(k=>f(k)).join(" / ")+"</td></tr>").join("");
 $("ledger").querySelectorAll("tbody button").forEach((b,i)=>b.onclick=()=>{stop();rayIndex=i;drawTable();seek(rays[i].time);$("view0").scrollIntoView({block:"center"})})
}

let paint=-1;
function seek(t,soft=false){
 cursor=Math.max(0,Math.min(duration,t));$("frame").value=cursor;$("now").textContent=f(cursor,1)+" / "+f(duration,1)+" s";
 if(paint!==Math.floor(cursor)||!soft)cameras(cursor);
 paint=Math.floor(cursor);topview(cursor);telemetry();
}
function stop(){
 playing=false;cancelAnimationFrame(raf);$("play").textContent=alt("▶ 播放","▶ Play");
}
function animate(t){
 if(!playing)return;
 const dt=Math.min(.25,(t-clock)*.001);clock=t;
 seek(cursor+dt*2,true);
 if(cursor>=duration){stop();return}
 raf=requestAnimationFrame(animate)
}
$("play").onclick=()=>{
 if(playing){stop();return}
 if(cursor>=duration)seek(0);
 clock=performance.now();playing=true;$("play").textContent=alt("暂停","Pause");
 raf=requestAnimationFrame(animate);
};
$("frame").oninput=()=>{stop();seek(+$("frame").value)};
$("prev").onclick=()=>{stop();seek(Math.ceil(cursor-.001)-1)};
$("next").onclick=()=>{stop();seek(Math.floor(cursor+.001)+1)};
$("jump").onclick=()=>{stop();seek(first())};
for(let name of ["a","b"])$(name).onchange=()=>setArms([$ ("a").value,$("b").value]);
for(let name of ["boxes","crop"])$(name).onchange=()=>cameras(cursor);
$("language").onclick=()=>{
 zh=!zh;nouns();title();if(!$("stage").hidden)setArms(ids,cursor,true)
};
$("download").onclick=()=>{
 const res={key:d.key,request:d.spec,visibility:d.visibility,grid:d.grid,arms:ids.map((name,i)=>({name,...arms[i]})),
   original:d.series.slice(0,Math.max(...arms.map(a=>a.n))).map(({sha,pose,boxes},t)=>({t,sha,pose,boxes})),
   track_columns:["s","east_m","north_m","up_m","yaw_rad"],guard_columns:["eligible","matched","votes"],box_columns:["id","label","confidence","left","top","right","bottom"],reference_labels:kinds.map(x=>x[1])};
 const link=document.createElement("a");link.href=URL.createObjectURL(new Blob([JSON.stringify(res)],{type:"application/json"}));link.download=d.key+"-comparison.json";link.click();setTimeout(()=>URL.revokeObjectURL(link.href),3000)
};
document.addEventListener("visibilitychange",()=>{if(document.hidden)stop()});
nouns();const initial=Math.max(0,catalog.cases.findIndex(c=>c.k===params.get("case")));
select(initial);
