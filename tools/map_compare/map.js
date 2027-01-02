"use strict";
(() => {
const $ = id=>document.getElementById(id), catalog=JSON.parse($("table").textContent);
const tags=catalog.tags, keys=Object.keys(catalog.tiles), areas=catalog.tiles;
const query=new URLSearchParams(location.search);
let zh=query.get("lang")!=="en";
const T=(a,b)=>zh?a:b, pct=(x,d=1)=>x==null?"—":(x*100).toFixed(d)+"%";
const number=x=>x.toLocaleString(zh?"zh-CN":"en-GB");
const lang={
 audit:["巡测核验","SURVEY AUDIT"], title:["一条航迹，两张预测图","One flight, two predictions"],
 area:["公里网格 · 瑞士 LV95","Tile · Swiss LV95"],pair:["同一批 5 m 方格","Matched 5 m cells"],
 probe:["查看一个格子","Inspect a cell"],different:["下一个分歧 ›","Next difference ›"],
 table:["各类交并比","Intersection over union"],
 head1:["哪些数据进了模型","Inputs to each model"],
 body1:["飞机先飞过六条测线。下视画面按位姿与测距拼成巡测图。仅巡测模型使用图像和测距，地表覆盖对照只用州级资料，联合模型同时使用两类输入。测试时改变拼图的亮度和噪声，飞行轨迹与对照标签不变。","The aircraft flies six strips. Pose and simulated range register the downward imagery. The survey model uses images and range. The land-cover control uses the cantonal data alone. Joint models combine both. Exposure tests change the completed mosaic while holding the flight and reference fixed."],
 head2:["空白格没有投票权","Blank cells carry no vote"],
 body2:["对照标签来自测后评估，和巡测测距是两个来源。未观测格不计入分数，也不给后续搜索提供线索。顶高相对于每块地图自己的零点。分类和概率是整趟结束后的结果，采集动画只显示首次看到的时刻。","The reference comes from the evaluation map. Unobserved cells contribute neither to the score nor to later evidence. Top elevations use the tile’s local datum. Class votes are final survey results. The acquisition animation only replays first visibility."],
 head3:["这张图能说明什么","What this measures"],
 body3:["这里比较先验地图质量。目标搜索中的 YOLO 只看前视与下视 RGB。只有明确启用先验的任务，才会在机载像素反投影后查询格子。地图分数不能代替在线目标识别率、到达率和碰撞复核。","This is an audit of survey maps. YOLO sees only the front and downward RGB views. Only an explicitly assisted run may query a prior after projecting camera pixels. Map scores cannot establish online recognition, arrivals or collision avoidance."],
 footer:["瑞士公开地理数据 · 飞行仿真","Swiss public geodata · simulated flight"]
};
const labels={
 patrol:["巡测图像与测距","Survey RGB + range"],canton:["仅地表覆盖","Land cover only"],joint:["联合预测","Joint"],pixels:["水体 · 像素","Water · pixels"],
 objects:["水体 · 对象","Water · objects"],context:["水体 · 上下文","Water · context"],
 extend:["延长训练","Longer training"],distil:["Large 蒸馏","Distilled from Large"],patch:["增加图块","Image patches"],"patch-distil":["图块与蒸馏","Patches + distillation"],
 small:["DA V2 · Small","DA V2 · Small"],base:["DA V2 · Base","DA V2 · Base"],large:["DA V2 · Large","DA V2 · Large"]
};
const name=k=>T(...labels[k]);
const regions={western:["西部","West"],southern:["南部","South"],southeastern:["东南部","Southeast"]};
const classes=()=>zh?["其他","建筑","树木","水体","道路","场地"]:["Other","Building","Tree","Water","Road","Field"];
const layers={surface:["巡测图","RGB"],classes:["类别","Class"],error:["错分","Errors"],wet:["水概率","Water"],height:["顶高","Height"],flight:["采集","Flight"]};
const colors=["#b4b9ad","#f3a472","#77c080","#43b7ed","#d9c1fc","#e4d66b"];
const blank="#172e37";
const palette=colors.map(hex=>[1,3,5].map(i=>parseInt(hex.slice(i,i+2),16)));
const compact=x=>Math.round(x*10)/10;
const pick=(arr,id,def)=>arr.includes(query.get(id))?query.get(id):def;
const start=keys.reduce((a,b)=>areas[b].matrices.patrol[0][3].reduce((x,y)=>x+y)>areas[a].matrices.patrol[0][3].reduce((x,y)=>x+y)?b:a);
let current=pick(keys,"tile",start),left=pick(tags,"a","patrol"),right=pick(tags,"b","context");
let mode=pick(Object.keys(layers),"layer","classes"),expo=Math.min(2,Math.max(0,parseInt(query.get("v"),10)||0));
let pooled=false,ratio=.5,focus={x:100,y:100},zoom=1,point=-1,time=0,playing=false,previous=0,stamp=0,ready=false;
let active=null,field=null,photo=null,banks={},textures=[],projection=null,busy=0,epoch=0;
const grid=200,N=grid*grid;
const view=$("surface"), ctx=view.getContext("2d");
const E=(x,a,b)=>Math.max(a,Math.min(x,b));
const dms=(idx,p)=>{const z=field[idx+p*N]+256*field[idx+(p+1)*N];return (z>32767?z-65536:z)/10};
const visible=idx=>field[idx]>0;
const px=(tag,c,i)=>banks[tag][(expo*3+c)*N+i];
function modal(tag,i){return px(tag,0,i)}
function miou(cm){
 const by=cm.map((row,k)=>{
  const n=row.reduce((a,b)=>a+b,0);
  if(!n)return null;
  const total=n+cm.reduce((a,r)=>a+r[k],0)-row[k];
  return row[k]/total
 });
 const use=by.filter(v=>v!=null);
 return {iou:by,m:use.length?use.reduce((a,b)=>a+b)/use.length:null}
}
function scores(tag,all=false){
 const cm=all?catalog.overall[tags.indexOf(tag)][expo]:areas[current].matrices[tag][expo];
 return miou(cm)
}
function tabs(host,list,selected,fn){
 const e=$(host);e.replaceChildren();
 for(const [id,val] of Object.entries(list)){
   let b=document.createElement("button");
   b.type="button";b.textContent=T(...val);b.className=String(selected)===id?"active":"";
   b.setAttribute("aria-pressed",String(String(selected)===id));
   b.onclick=()=>{fn(id);for(const x of e.children){x.classList.toggle("active",x===b);x.setAttribute("aria-pressed",String(x===b))}};
   e.append(b)
 }
}
function modelOptions(){
 for(const [id,k] of [["ma",left],["mb",right]]){
  const el=$(id);el.replaceChildren();
  for(const tag of tags)el.add(new Option(name(tag),tag));
  el.value=k
 }
}
function sync(){
 document.documentElement.lang=zh?"zh-CN":"en";$("lang").textContent=T("English","中文");
 document.title=T("苏黎世巡测图对照","Zürich survey comparison")+" · BEV Flight";
 document.querySelectorAll("[data-l]").forEach(e=>e.textContent=T(...lang[e.dataset.l]));
 $("area").replaceChildren();
 for(const k of keys)$("area").add(new Option(T(...regions[areas[k].area])+"  ·  "+k,k));
 $("area").value=current;
 $("lead").textContent=keys.length+" km²  ·  "+number(catalog.observed)+T(" 个实测格  ·  "," observed cells  ·  ")+tags.length+T(" 种模型  ·  3 种光照"," models  ·  3 exposure settings");
 $("back").setAttribute("aria-label",T("上一块","Previous tile"));$("next").setAttribute("aria-label",T("下一块","Next tile"));
 $("ma").setAttribute("aria-label",T("左侧模型","Left model"));$("mb").setAttribute("aria-label",T("右侧模型","Right model"));
 $("handle").setAttribute("aria-label",T("左右拖动以比较","Drag to compare"));
 $("seek").setAttribute("aria-label",T("巡测时间","Survey time"));view.setAttribute("aria-label",T("点选格子，方向键移动","Select a cell, move with arrow keys"));
 $("more").setAttribute("aria-label",T("放大","Zoom in"));$("less").setAttribute("aria-label",T("缩小","Zoom out"));
 $("reset").setAttribute("aria-label",T("复位","Reset"));
 modelOptions();
 tabs("layers",layers,mode,k=>{mode=k;pause();redraw()});
 tabs("exposure",{0:["原始","Original"],1:["偏暗与噪声","Dim + noise"],2:["偏亮与噪声","Bright + noise"]},expo,k=>{expo=+k;pause();redraw()});
 tabs("pool",{"0":["本图","Tile"],"1":[keys.length+" km²",keys.length+" km²"]},+pooled,k=>{pooled=k==="1";table()});
 if(ready)redraw()
}
function table(){
 const all=pooled,n=all?catalog.observed:areas[current].count;
 const cm=all?catalog.overall[0][expo]:areas[current].matrices[tags[0]][expo];
 const counts=cm.map(r=>r.reduce((a,b)=>a+b,0));
 $("th").innerHTML="<tr>"+[T("模型","Model"),"mIoU",...classes()].map((x,i)=>"<th scope=col>"+x+(i<2?"":'<small title="'+T("参考格子数","Reference cells")+'">n='+number(counts[i-2])+"</small>")+"</th>").join("")+"</tr>";
 $("tb").innerHTML=tags.map(k=>{
   const v=scores(k,all), who=k===left?"A":k===right?"B":"";
   return '<tr class="model'+who+'"><td><em>'+who+"</em>"+name(k)+"</td><td>"+pct(v.m,2)+"</td>"+v.iou.map(x=>"<td>"+pct(x)+"</td>").join("")+"</tr>"
 }).join("");
 $("metric").textContent=number(n)+T(" 个已观测格。n 是每类在对照图中的格数。先把混淆矩阵相加，再对有参考样本的类别取平均。横线表示这里没有该类样本。表格与上面的光照选择同步。"," observed cells. The counts n refer to reference cells per class. Pool the confusion matrices, then average IoU over classes present in the reference. A dash marks a class with no support. The table follows the exposure setting.")
}
function explain(tag){
 if(tag==="patrol")return T("下视拼图和测距","Nadir mosaic and range");
 if(tag==="canton")return T("仅用州地表覆盖，光照不影响输入","Cantonal land cover, unaffected by exposure");
 return T("巡测与州地表覆盖","Survey and cantonal land cover")+(["small","base","large"].includes(tag)?T("，另接冻结编码器",", plus frozen encoder"):"")
}
function summary(){
 $("lhs").textContent="A · "+name(left);$("rhs").textContent="B · "+name(right);
 const a=scores(left),b=scores(right),d=(b.m-a.m)*100;
 $("summary").innerHTML=[a,b].map((q,i)=>'<div class="score"><b>'+["A","B"][i]+T(" · 本图 mIoU"," · Tile mIoU")+"</b><strong>"+pct(q.m,2)+"</strong><span>"+T("水体","Water")+" IoU  "+pct(q.iou[3])+"</span></div>").join("")+
 '<div class="change"><span>B − A</span><b>'+(d>0?"+":"")+d.toFixed(2)+T(" 个百分点"," pp")+"</b></div>";
 $("source").innerHTML="A   "+explain(left)+"<br>B   "+explain(right);
 table()
}
function makeKey(){
 const both=["classes","wet","error"].includes(mode);
 for(const id of ["badges","divider","handle"])$(id).hidden=!both;
 $("time").hidden=mode!=="flight";
 $("different").hidden=mode==="flight";
 const block=(color,label)=>'<span><i style="background:'+color+'"></i>'+label+'</span>';
 const grad=(a,b,c)=>'<span>'+a+'<i class="ramp" style="background:linear-gradient(90deg,'+b+')"></i>'+c+"</span>";
 const unknown=block(blank,T("未观测","Unseen"));
 let html="",note="";
 if(mode==="classes")html=classes().map((c,i)=>block(colors[i],c)).join("")+unknown;
 if(mode==="wet")html=grad("0%","#243144,#1192af,#8dfff2","100%")+unknown;
 if(mode==="error")html=block("#466065",T("正确","Correct"))+block("#fc7c6b",T("错分","Error"))+unknown;
 if(mode==="height"){
    html=grad("0 m","#233850,#12887e,#ffd883,#fff9e0","180 m+")+unknown;
    note=T("本图为巡测测到的柱顶高。单位是相对街区零点的米数，最高一档包括超过 180 米的格子。","Measured column tops relative to this tile’s datum. The last shade includes elevations above 180 m.")
 }
 if(mode==="flight"){
    html=block("#47b9a1",T("已采集","Observed"))+block("#edcc7c",T("采集轮次","New cells"))+unknown;
    note=T("轨迹按原始时钟回放。颜色只表示首次观测时间。模型在整趟巡测之后推理，切换图层再看。","The trace uses the original flight clock. Colour shows first visibility only. Switch layers for predictions made after the entire survey.")
 }
 if(mode==="surface"){
    html=block("#47766e",T("下视拼图","Nadir mosaic"))+unknown;
    note=T("由仿真下视图拼接。这里始终展示原始曝光的缩略图，切换光照只改变分数和预测。","Simulated nadir images stitched after flight. The preview always shows the original exposure. The selector changes the predictions and scores.")
 }
 if(both)note=T("拖白线比较模型。点格子看数值，双击放大。两侧共用同一批实测格。","Drag the handle to compare. Select a cell to inspect it or double-click to zoom. Both sides use identical observed cells.");
 $("key").innerHTML=html;$("how").textContent=note
}
function selectCell(idx){
 point=E(idx,0,N-1);
 if(!ready||!field)return;
 const x=point%200,y=Math.floor(point/200), truth=field[2*N+point],yes=visible(point);
 $("pickrow").textContent="X "+(x*5+2.5).toFixed(1)+"  /  Y "+(y*5+2.5).toFixed(1)+" m";
 if(mode==="flight"){
   const n=field[point],at=active.shutter[n-1];
   $("cell").textContent=yes&&at<=time?T("首次进入观测范围 ","First seen ")+at.toFixed(1)+" s":T("当前还没有观测","Not yet seen");
   $("detail").innerHTML="";$("hoverinfo").textContent=T("动画中只显示到该时刻为止的覆盖。","Only coverage available by this time is shown.");return
 }
 $("cell").innerHTML=T("参考类别　","Reference　")+'<i class="block" style="background:'+colors[truth]+'"></i><b>'+classes()[truth]+'</b>';
 if(!yes){
  $("detail").textContent=T("两侧模型均无有效观测","No observation for either model");
  $("hoverinfo").textContent=T("这里的参考类别只用于测后核对。","The reference is for offline evaluation only.");return
 }
 $("detail").innerHTML='<div class="two">'+[left,right].map((tag,i)=>{
   const j=modal(tag,point);
   return '<div class="reading"><b><i class="block" style="background:'+colors[j]+'"></i>'+["A","B"][i]+" · "+classes()[j]+"</b><strong>"+pct(px(tag,1,point)/255)+'</strong><span>P('+T("水","water")+") "+pct(px(tag,2,point)/255)+"</span></div>"
 }).join("")+"</div>";
 $("hoverinfo").textContent=T("巡测 / 参考顶高 ","Survey / reference top ")+dms(point,3).toFixed(1)+" / "+dms(point,5).toFixed(1)+" m · "+field[N+point]+T(" 次回波。大号数字为所选类别概率，显示值量化到 8 位。"," returns. The larger percentage is the predicted class probability, displayed at 8-bit precision.")
}
function jump(){
 const begin=point<0?0:point+1;
 for(let i=0;i<N;i++){
  const k=(begin+i)%N;
  if(visible(k)&&modal(left,k)!==modal(right,k)){
    selectCell(k);
    if(zoom>1){focus={x:k%200+.5,y:199.5-Math.floor(k/200)};fit()}
    draw();return
  }
 }
 $("hoverinfo").textContent=T("两侧在本图的类别判定相同。","There are no class differences on this tile.")
}

const makeCanvas=(w,h)=>Object.assign(document.createElement("canvas"),{width:w,height:h});
const ramp=(v,anchors)=>{
 const x=E(v,0,1)*(anchors.length-1),i=Math.min(anchors.length-2,Math.floor(x));
 return anchors[i].map((a,c)=>Math.round(a+(anchors[i+1][c]-a)*(x-i)))
};
const water=Array.from({length:256},(_,i)=>ramp(i/255,[[36,49,68],[17,146,175],[141,255,242]]));
function texture(tag){
 const img=makeCanvas(grid,grid),c=img.getContext("2d"), buffer=c.createImageData(grid,grid);
 for(let i=0;i<N;i++){
   const j=4*((199-Math.floor(i/200))*200+i%200);
   let col=[23,46,55],alpha=255;
   if(visible(i)){
    const win=modal(tag,i);
    if(mode==="classes"){col=palette[win];alpha=205}
    else if(mode==="error"){const wrong=win!==field[2*N+i];col=wrong?[252,124,107]:[58,92,97];alpha=wrong?244:155}
    else if(mode==="wet")col=water[px(tag,2,i)];
    else if(mode==="height")col=ramp(dms(i,3)/180,[[35,56,80],[18,136,126],[255,216,131],[255,249,224]]);
    else if(mode==="surface")alpha=0
   }
   buffer.data[j]=col[0];buffer.data[j+1]=col[1];buffer.data[j+2]=col[2];buffer.data[j+3]=alpha
 }
 c.putImageData(buffer,0,0);
 return img
}
function indexAt(series,t,field=x=>x){
 let lo=-1,hi=series.length;
 while(hi-lo>1){const mid=(lo+hi)>>1;if(field(series[mid])<=t+1e-6)lo=mid;else hi=mid}
 return lo
}
let lastShutter=-1,visited=0;
const scan=makeCanvas(grid,grid), pen=scan.getContext("2d");
function acquisition(){
 const count=indexAt(active.shutter,time)+1;
 if(lastShutter!==count){
   const data=pen.createImageData(grid,grid),pixels=data.data;
   visited=0;
   for(let i=0;i<N;i++){
    const k=field[i],j=((199-Math.floor(i/200))*200+i%200)*4;
    const seen=k>0&&k<=count;
    if(seen)visited++;
    const c=seen?(k===count?[237,204,124]:[58,155+24*k/count,143]):[23,46,55];
    pixels[j]=c[0];pixels[j+1]=c[1];pixels[j+2]=c[2];pixels[j+3]=255
   }
   pen.putImageData(data,0,0);lastShutter=count
 }
 $("clock").textContent=time.toFixed(1)+" / "+active.duration.toFixed(1)+" s";
 $("seek").value=String(time);
 $("readout").textContent=pct(visited/N)+" · "+number(visited)+T(" 格"," cells");
 $("frame").textContent=count+" / "+active.shutter.length+T(" 次拍摄"," captures");
 return scan
}
function fit(){
 const w=view.clientWidth,h=view.clientHeight;
 if(!w||!h)return;
 const dpr=Math.min(devicePixelRatio||1,2),u=Math.min(w,h)*zoom/grid;
 for(const [k,sz] of [["x",w],["y",h]])focus[k]=sz>=grid*u?100:E(focus[k],sz/(2*u),grid-sz/(2*u));
 projection={w,h,dpr,u,x:w/2-focus.x*u,y:h/2-focus.y*u};
 view.width=Math.round(w*dpr);view.height=Math.round(h*dpr);
 $("reset").textContent=Number(zoom.toFixed(1))+"×";
 $("scale").style.width=(u*20/zoom)+"px";$("scale").textContent=compact(100/zoom)+" m";
 draw()
}
function plane(){
 const {x,y,u}=projection;
 const path=active.track;
 const toX=a=>x+u*a[1]/5,toY=a=>y+u*(200-a[2]/5);
 const i=Math.max(0,indexAt(path,time,p=>p[0])),a=path[i],b=path[Math.min(i+1,path.length-1)];
 const f=E((time-a[0])/(b[0]-a[0]||1),0,1);
 const yaw=a[4]+f*Math.atan2(Math.sin(b[4]-a[4]),Math.cos(b[4]-a[4]));
 const q=a.map((n,j)=>n+f*(b[j]-n));
 ctx.save();ctx.beginPath();ctx.moveTo(toX(path[0]),toY(path[0]));
 for(let j=1;j<=i;j++)ctx.lineTo(toX(path[j]),toY(path[j]));
 ctx.lineTo(toX(q),toY(q));ctx.lineWidth=4;ctx.strokeStyle="#083538";ctx.stroke();
 ctx.lineWidth=1.8;ctx.strokeStyle="#f6fff0";ctx.stroke();ctx.translate(toX(q),toY(q));
 ctx.rotate(-yaw);ctx.beginPath();ctx.moveTo(12,0);ctx.lineTo(-9,7);ctx.lineTo(-5,0);
 ctx.lineTo(-9,-7);ctx.closePath();ctx.fillStyle="#fff0aa";ctx.fill();ctx.strokeStyle="#203c40";ctx.stroke();
 ctx.restore()
}
function draw(){
 if(!ready||!projection||!textures.length)return;
 const {w,h,dpr,u,x,y}=projection;
 ctx.setTransform(dpr,0,0,dpr,0,0);
 ctx.clearRect(0,0,w,h);ctx.save();ctx.beginPath();ctx.rect(x,y,u*grid,u*grid);ctx.clip();
 if(mode==="flight"){
  ctx.imageSmoothingEnabled=false;
  ctx.drawImage(acquisition(),x,y,grid*u,grid*u);
  plane()
 }else{
  ctx.imageSmoothingEnabled=true;ctx.drawImage(photo,x,y,grid*u,grid*u);
  ctx.imageSmoothingEnabled=false;
  const compare=!$("divider").hidden;
  for(let j=0;j<(compare?2:1);j++){
    ctx.save();
    if(compare){
      ctx.beginPath();ctx.rect(j?w*ratio:0,0,j?w*(1-ratio):w*ratio,h);ctx.clip()
    }
    ctx.drawImage(textures[j],x,y,grid*u,grid*u);ctx.restore()
  }
 }
 if(u>11){
  ctx.lineWidth=.55;ctx.strokeStyle="#0d283135";ctx.beginPath();
  for(let i=0;i<=200;i++){
    ctx.moveTo(x+i*u,y);ctx.lineTo(x+i*u,y+200*u);ctx.moveTo(x,y+i*u);ctx.lineTo(x+200*u,y+i*u)
  }
  ctx.stroke()
 }
 if(point>=0&&mode!=="flight"){
  const a=x+(point%200+.5)*u,b=y+(199.5-Math.floor(point/200))*u;
  const r=Math.max(7,u*.58);
  ctx.beginPath();ctx.arc(a,b,r,0,2*Math.PI);
  ctx.strokeStyle="#0a2836";ctx.lineWidth=4;ctx.stroke();
  ctx.strokeStyle="white";ctx.lineWidth=2;ctx.stroke()
 }
 ctx.restore()
}
function setRatio(value){
 ratio=E(value,.02,.98);
 $("handle").setAttribute("aria-valuenow",Math.round(ratio*100));
 $("divider").style.left=$("handle").style.left=ratio*100+"%";draw()
}
function translate(e){
 const r=view.getBoundingClientRect();
 return {x:(e.clientX-r.left-projection.x)/projection.u,y:(e.clientY-r.top-projection.y)/projection.u}
}
function scaleBy(z,center){
 if(center)focus={x:center.x,y:center.y};
 zoom=E(z,1,6);if(zoom===1)focus={x:100,y:100};
 fit()
}
function redraw(){
 if(!ready)return;
 makeKey();summary();
 const one=mode==="flight"?scan:texture(left);
 textures=[one,$("divider").hidden?one:texture(right)];
 if(point<0){
   // Choose a central observed disagreement to explain what the slider does.
   let best=Infinity;
   for(let k=0;k<N;k++){
     if(!visible(k))continue;
     const q=(k%200-78)**2+(Math.floor(k/200)-95)**2+(modal(left,k)===modal(right,k)?2000:0);
     if(q<best){point=k;best=q}
   }
 }
 selectCell(point);fit()
}
async function unpack(text,size){
 const binary=atob(text),z=new Uint8Array(binary.length);
 for(let i=0;i<binary.length;i++)z[i]=binary.charCodeAt(i);
 const arr=new Uint8Array(await new Response(new Blob([z]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer());
 if(arr.length!==size)throw new Error("Grid size mismatch");
 return arr
}
function pause(){
 playing=false;$("play").textContent="▶";$("play").setAttribute("aria-label",T("播放","Play"));
 cancelAnimationFrame(stamp)
}
function play(now){
 if(!playing)return;
 if(now-previous>=42){
   time=Math.min(active.duration,time+Math.min(0.15,(now-previous)/1000)*12);
   previous=now;draw();selectCell(point);
   if(time>=active.duration){pause();return}
 }
 stamp=requestAnimationFrame(play)
}
async function load(k){
 const id=++epoch;
 pause();ready=false;busy=1;current=k;point=-1;zoom=1;ratio=.5;focus={x:100,y:100};time=0;
 $("area").value=k;$("status").hidden=false;$("status").textContent=T("正在读取巡测记录","Loading survey")+" · "+k;
 $("dashboard").setAttribute("aria-busy","true");
 $("dashboard").dataset.ready="false";
 $("surface").style.visibility="hidden";$("dashboard").classList.add("pending");
 try{
  const stored=$("d-"+k);
  let d;
  if(stored)d=JSON.parse(stored.textContent);
  else{
   const request=await fetch(k+".json");
   if(!request.ok)throw new Error(String(request.status));
   d=await request.json()
  }
  if(id!==epoch)return;
  const rgb=new Image();rgb.src=d.rgb;await rgb.decode();
  const raw=await unpack(d.field,7*N),outs={};
  for(const tag of tags){
    outs[tag]=await unpack(d.layers[tag],9*N);
    if(id!==epoch)return
  }
  if(d.key!==k||d.count!==areas[k].count||d.count!==raw.subarray(0,N).reduce((s,n)=>s+Number(n>0),0))
    throw new Error("Coverage mismatch");
  active=d;field=raw;banks=outs;photo=rgb;lastShutter=-1;
  $("seek").max=String(d.duration);$("seek").value=0;
  ready=true;busy=0;$("status").hidden=true;
  $("dashboard").setAttribute("aria-busy","false");$("dashboard").dataset.ready="true";
  $("surface").style.visibility="visible";$("dashboard").classList.remove("pending");
  setRatio(.5);redraw()
 }catch(e){
  if(id!==epoch)return;busy=0;
  $("status").hidden=false;$("status").textContent=T("载入失败。请使用新版浏览器或离线单文件。","Loading failed. Use a recent browser or the standalone file.")+" "+String(e);
  document.body.dataset.error=String(e)
 }
}
$("lang").onclick=()=>{zh=!zh;pause();sync()};
$("area").onchange=e=>load(e.target.value);
$("next").onclick=()=>load(keys[(keys.indexOf(current)+1)%keys.length]);
$("back").onclick=()=>load(keys[(keys.indexOf(current)+keys.length-1)%keys.length]);
$("ma").onchange=e=>{const old=left;left=e.target.value;if(right===left)right=old;modelOptions();redraw()};
$("mb").onchange=e=>{const old=right;right=e.target.value;if(right===left)left=old;modelOptions();redraw()};
$("different").onclick=()=>{if(ready)jump()};
$("more").onclick=()=>scaleBy(zoom*1.5);
$("less").onclick=()=>scaleBy(zoom/1.5);
$("reset").onclick=()=>scaleBy(1);
$("play").onclick=()=>{
 if(!ready||mode!=="flight")return;
 if(playing){pause();return}
 if(time>=active.duration)time=0;
 playing=true;previous=performance.now();$("play").textContent="Ⅱ";$("play").setAttribute("aria-label",T("暂停","Pause"));stamp=requestAnimationFrame(play)
};
$("seek").oninput=e=>{if(!ready)return;pause();time=+e.target.value;draw();selectCell(point)};
let drag=null;
view.onpointerdown=e=>{
 if(!ready)return;
 view.setPointerCapture(e.pointerId);
 drag={x:e.clientX,y:e.clientY,focus:{...focus}}
};
view.onpointermove=e=>{
 if(!drag||!ready||zoom<=1)return;
 const dx=e.clientX-drag.x,dy=e.clientY-drag.y;
 if(Math.abs(dx)+Math.abs(dy)>5){focus={x:drag.focus.x-dx/projection.u,y:drag.focus.y-dy/projection.u};fit()}
};
view.onpointerup=e=>{
 if(!drag||!ready)return;
 if(Math.abs(e.clientX-drag.x)+Math.abs(e.clientY-drag.y)<7){
   const {x,y}=translate(e);
   if(x>=0&&y>=0&&x<200&&y<200){selectCell((199-Math.floor(y))*200+Math.floor(x));draw()}
 }
 drag=null
};
view.onpointercancel=()=>drag=null;
view.ondblclick=e=>scaleBy(zoom>4?1:zoom*2,translate(e));
view.onkeydown=e=>{
 const offsets={ArrowUp:[0,1],ArrowDown:[0,-1],ArrowLeft:[-1,0],ArrowRight:[1,0]};
 if(!ready||!offsets[e.key])return;
 e.preventDefault();
 const [dx,dy]=offsets[e.key],x=E(point%200+dx,0,199),y=E(Math.floor(point/200)+dy,0,199);
 selectCell(x+y*200);
 if(zoom>1){focus={x:x+.5,y:199.5-y};fit()}else draw()
};
function move(e){const rect=view.getBoundingClientRect();setRatio((e.clientX-rect.left)/rect.width)}
$("handle").onpointerdown=e=>{e.currentTarget.setPointerCapture(e.pointerId);move(e)};
$("handle").onpointermove=e=>{if(e.currentTarget.hasPointerCapture(e.pointerId))move(e)};
$("handle").onkeydown=e=>{
 if(e.key==="ArrowRight"||e.key==="ArrowLeft"){e.preventDefault();setRatio(ratio+(e.key==="ArrowLeft"?-.05:.05))}
 if(e.key==="Home"||e.key==="End"){e.preventDefault();setRatio(e.key==="Home"?0:1)}
};
new ResizeObserver(()=>{if(!busy)fit()}).observe($("map"));
document.addEventListener("visibilitychange",()=>{if(document.hidden)pause()});
if(left===right)right=tags.find(t=>t!==left);
sync();load(current)
})();
