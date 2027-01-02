"use strict";
const $=id=>document.getElementById(id), put=(id,v)=>$(id).textContent=v;
const data=window.COLUMNS, keys=Object.keys(data.tiles), methods=data.methods;
const url=new URLSearchParams(location.search), choose=(k,allowed,fallback)=>allowed.includes(url.get(k))?url.get(k):fallback;
let zh=url.get("lang")!=="en", key=choose("tile",keys,"2686-1244"), left=choose("left",methods,"joint"),right=choose("right",methods,"context");
let mode=choose("map",["land","error","post","ref","photo"],"land"), species=+choose("class",["5","6","7"],"7"), zoom=+choose("zoom",["1","2","4","8"],"4");
let image=null, bytes=null, point=0, ox=0,oy=0,side=50,gen=0,split=.39,auto=false,direction=1,time=0,raf=0,dirty=true,drag=false;
const N=40000, S=1152, reduced=matchMedia("(prefers-reduced-motion:reduce)").matches;
const c=$("scene").getContext("2d"), mini=$("loc").getContext("2d");
const palette=["#a8b8b5","#ff9c62","#55b482","#d4bda3","#eade78","#41d3e3","#4586f5","#fe79cc"];
const errorColors=["#66ffba","#ff6e81","#ffb64c"], unknown="#162732";
const t=(cn,en)=>zh?cn:en, pct=(v,n=1)=>(v*100).toFixed(n)+"%", fmt=n=>n.toLocaleString("en-US"), clamp=(n,a,b)=>Math.max(a,Math.min(b,n));
const names=()=>t(["其他","建筑","树木","道路","运动场","河流","湖泊","水池"],["Other","Building","Tree","Road","Field","River","Lake","Pool"]);
const modelNames=()=>t({patrol:"仅巡测",joint:"联合基线",canton:"仅地表图",pixels:"按像素",objects:"按连通块",context:"连通块 + 门控"},{patrol:"Patrol only",joint:"Joint baseline",canton:"Cover only",pixels:"Pixel",objects:"Component",context:"Gated context"});
const region=()=>t({field:"近郊",outer:"外围",valley:"河谷",urban:"市区",east:"东部"},{field:"Field",outer:"Outer",valley:"Valley",urban:"Urban",east:"East"});
const opts=(id,pairs,val)=>{$(id).replaceChildren(...pairs.map(([k,v])=>new Option(v,k,false,String(k)===String(val))));$(id).value=val;};
const label=(id,msg)=>{$(id).setAttribute("aria-label",msg);$(id).title=msg;};
const head=m=>(1+4*methods.indexOf(m))*N, code=(m,p)=>bytes[head(m)+p], mass=(m,p,j)=>bytes[head(m)+(j-4)*N+p];
const water=(m,p)=>mass(m,p,5)+mass(m,p,6)+mass(m,p,7);
const xy=p=>[p%200,199-Math.floor(p/200)], from=(x,y)=>Math.floor(x)+200*(199-Math.floor(y));
let deck={},counts={};
function pageText(){
 document.documentElement.lang=t("zh-CN","en");
 const site=window.embedded?data.site:"", lang=t("zh","en");
 $("home").href=$("essay").href=site+t("index.html","en.html");
 $("flight").href=site+"patrol.html?lang="+lang;$("words").href=site+"words.html?lang="+lang;
 put("essay",t("技术博客","Field notes"));put("flight",t("自主测绘","Mapping flights"));put("words",t("语言任务","Word pairs"));put("lang",t("EN","中文"));
 put("headline",t("在城市里找出一格水","A pool in a sea of rooftops"));
 document.title=$("headline").textContent+" · BEV Flight";
 put("intro",t("同一趟飞行，同一格地面。拉动分界线，比较六种模型会把这里认成什么。","Same survey, same 5 m cell. Move the divider to compare how six models read the ground."));
 $("total").innerHTML=fmt(data.observed)+"<small>"+t("个已观测格 · 55 平方公里","observed cells across 55 km²")+"</small>";
 opts("tile",keys.map(k=>[k,k+"  ·  "+region()[data.tiles[k].region]]),key);
 opts("mode",Object.entries(t({land:"八类预测",error:"漏检与误报",post:"类别概率",ref:"参考标注",photo:"巡测拼图"},{land:"Prediction",error:"Errors",post:"Probability",ref:"Reference",photo:"Mosaic"})),mode);
 opts("species",[5,6,7].map(i=>[i,names()[i]]),species);
 opts("zoom",[1,2,4,8].map(v=>[v,"×"+v]),zoom);
 for(const [id,value] of [["left",left],["right",right]])opts(id,methods.map(k=>[k,modelNames()[k]]),value);
 for(const [id,cn,en] of [["prev","上一个区域","Previous tile"],["next","下一个区域","Next tile"],["left","左侧模型","Left model"],["right","右侧模型","Right model"],["tile","一公里切片","Kilometre tile"],["mode","显示内容","Layer"],["species","关注类别","Target class"],["zoom","缩放","Zoom"],["scene","选择网格，方向键微调","Select a cell. Nudge with arrow keys."],["loc","移动视窗","Move window"],["knob","移动分界线","Move divider"],["range","分界线","Divider"]])label(id,t(cn,en));
 put("centre",t("回到焦点","Refocus"));put("readout",t("格心坐标 · 局部东 / 北","Cell centre · local east / north"));
 put("help",t("点选大图，或用方向键逐格检查。点小图移动视窗。上方百分数是河、湖、池的概率之和。底图为无人机巡测拼图，深色网纹表示未观测。","Click a cell or use the arrow keys. Move via the inset. The large number sums river, lake and pool probabilities. Hatching marks unobserved cells in the flight mosaic."));
 put("disclose",t("开场选取了联合基线漏掉的水池较集中、门控版恢复较多的切片。每次切换区域都会优先定位到类似的格子。误报和漏检可单独跳转，均按 B 侧模型查找。","The opening example highlights a cluster of pool cells recovered by the gated model. Focus favours such recoveries on each tile. Jump to hits, misses and false alarms for side B separately."));
 put("scores",t("把 55 张地图放回同一张表","Across all 55 tiles"));put("source",t("同一批观测格 · 八类联合评分","Identical coverage · eight-way end-to-end scores"));
 const cols=t(["模型","ONNX 大小","原图 mIoU","暗光","过曝","水池 IoU","命中","误报","漏检","小水池片段"],["Model","ONNX","Clean mIoU","Dim","Bright","Pool IoU","TP","FP","FN","Small fragments"]);
 $("heads").innerHTML="<tr>"+cols.map(l=>"<th>"+l+"</th>").join("")+"</tr>";
 $("rows").innerHTML=methods.map(m=>{
  const q=data.scores[m],s=q.small,d=q.cells;
  const line=[(q.bytes/1024).toFixed(1)+" KiB",...[q.clean,q.dim,q.bright,q.pool].map(v=>pct(v,2)),...[d.tp,d.fp,d.fn].map(fmt),(s.small_overlap||0)+" / "+s.small];
  return '<tr class="'+(m===data.selection?"chosen":"")+'"><th scope="row">'+modelNames()[m]+"</th>"+line.map(v=>"<td>"+v+"</td>").join("")+"</tr>";
 }).join("");
 put("notes",t("绿色行由开发集选出。IoU 用浮点输出计算。命中、误报、漏检与地图使用同一份压缩概率，每格 8 字节。末列只问不超过 12 格的参考连通块里有没有一格命中。几个片段可能来自同一片水域。","Green marks the development-set choice. IoU uses floating-point output. Pool counts and maps use eight stored bytes per cell. The last column asks whether any cell was hit in reference fragments up to 12 cells. Several fragments may belong to one body of water."));
 put("why",t("先抽一片水，再抽一格","Draw a patch, then a cell"));
 put("method",t("如果均匀抽取水池像素，一座大泳池就能占据大部分训练样本。改为先选连通块，再从中抽一格，小水池也有机会被反复看到。门控分支再根据附近的颜色和表面测距决定补充多少巡测信息。","One large basin can dominate pixel sampling. Picking a connected component before a cell gives small pools repeated exposure. The gate then decides how much local colour and range information to add."));
 put("limits",t("识别到水，距离飞到还有多远","A hit is only the first step"));
 put("boundary",t("除仅巡测版外，各版都使用州级地表图。外部图层能提供很强的先验，也可能跟参考地图同源或滞后。这里衡量的是地图对齐，不能据此推断单目识别能力。目标确认、转向和抵达要在闭环飞行中另测。","All except the patrol-only model use cantonal land cover. It is a strong prior and may share upstream sources with the reference or be out of date. This measures map alignment. Confirmation, turning and arrival require separate closed-loop tests."));
 put("credit",t("苏黎世地理数据 ©swisstopo · 州级地表数据 GIS-ZH","Zürich geography ©swisstopo · Cantonal land cover GIS-ZH"));put("repo",t("源代码与实验记录 ↗","Code and study logs ↗"));
 if(bytes){show();stats();probe();render();}
}
function setAuto(v){
 auto=v&&mode!=="ref"&&mode!=="photo";put("auto",auto?t("暂停","Pause"):t("扫动","Sweep"));
 if(raf)cancelAnimationFrame(raf);raf=0;time=0;
 if(auto)raf=requestAnimationFrame(tick);
}
function tick(now){
 if(!auto)return;
 if(time){
  split+=direction*Math.min(now-time,80)/6300;
  if(split<.1||split>.9){direction*=-1;split=clamp(split,.1,.9);}
  render();
 }
 time=now;raf=requestAnimationFrame(tick);
}
function show(){
 const once=mode==="ref"||mode==="photo";
 $("leftKey").textContent=once?t("参考","Ref.")+" · "+$("mode").selectedOptions[0].textContent:"A · "+modelNames()[left];
 put("rightKey","B · "+modelNames()[right]);$("rightKey").hidden=once;
 $("divider").hidden=once;$("range").disabled=once;$("auto").disabled=once;
 setAuto(auto);
 let pairs=mode==="error"?t(["命中","漏检","误报"],["Hit","Miss","False alarm"]).map((d,i)=>[d,errorColors[i]]):mode==="photo"?[]:mode==="post"?[["0%",unknown],["50%","#397e9c"],["100%","#a1fff2"]]:names().map((n,i)=>[n,palette[i]]);
 $("legend").innerHTML=pairs.map(([n,v])=>'<span><i style="background:'+v+'"></i>'+n+'</span>').join("");
 put("local",t("本切片 · ","Tile · ")+names()[species]);
 put("fraction",t("已观测 ","Mapped ")+pct(data.tiles[key].seen/N)+" · 1 km²");
}
function tally(m){
 const r=[[],[],[]], offset=head(m);
 for(let i=0;i<N;i++){
  const yes=bytes[i]===species, seen=bytes[offset+i]===species;
  if(yes||seen)r[yes?seen?0:1:2].push(i);
 }
 return r;
}
function stats(){
 counts={};counts[left]=tally(left);counts[right]=tally(right);
 const labels=t(["命中","漏检","误报"],["Hit","Miss","False +"]);
 $("cellCounts").innerHTML="<span></span>"+labels.map(v=>"<small>"+v+"</small>").join("")+[left,right].map((m,j)=>"<b>"+"AB"[j]+"</b>"+counts[m].map(a=>"<span>"+fmt(a.length)+"</span>").join("")).join("");
 $("jump").replaceChildren(...t(["命中","漏检","误报"],["Hit","Miss","False alarm"]).map((msg,i)=>{
  const btn=document.createElement("button");btn.textContent="B · "+msg+" ›";btn.disabled=!counts[right][i].length;
  btn.onclick=()=>{const list=counts[right][i],next=list.find(n=>n>point)??list[0];point=next;
   if(zoom<4){zoom=4;$("zoom").value=zoom;}mode="error";$("mode").value=mode;split=.31;setAuto(false);show();center();};
  return btn;
 }));
}
function probe(){
 const [x,y]=xy(point), goal=bytes[point], known=goal!==255;
 put("column",(5*x+2.5).toFixed(1)+" / "+(997.5-5*y).toFixed(1)+" m");
 put("label",known?t("参考 · ","Ref · ")+names()[goal]:t("未观测","Unseen"));
 const target=code(right,point);
 const sign=goal===species?target===species?0:1:target===species?2:3;
 put("judgement",known?"B · "+names()[species]+" "+t(["命中","漏检","误报","正确排除"],["hit","miss","false +","true −"])[sign]:t("未观测","Unseen"));
 $("judgement").style.color=known&&sign<3?errorColors[sign]:"#fff";
 for(const [id,m] of [["a",left],["b",right]]){
  const w=water(m,point);
  const row='<div class="predict"><span>'+(known?names()[code(m,point)]:"—")+'</span><strong>'+(known?pct(w/255):"—")+"</strong></div>";
  $(id).innerHTML=row+[5,6,7].map(j=>{
   const p=mass(m,point,j)/255;
   return '<div class="pred"><span>'+names()[j]+'</span><div class="track"><i style="width:'+pct(p,3)+';background:'+palette[j]+'"></i></div><span>'+(known?pct(p,p>0&&p<.01?1:0):"—")+"</span></div>";
  }).join("");
 }
}
function overlay(m){
 const layer=document.createElement("canvas");layer.width=layer.height=200;
 const g=layer.getContext("2d"),offset=head(m);
 const draw=mode!=="photo";
 for(let i=0;i<N;i++){
  const x=i%200,y=199-Math.floor(i/200);
  let q=bytes[offset+i],val=bytes[i],color=null;
  if(val===255)color=(x+y)%4===0?"#334b55":unknown;
  else if(!draw)continue;
  else if(mode==="error"){
   if(val===species)color=errorColors[q===species?0:1];
   else if(q===species)color=errorColors[2];
  }else if(mode==="post"){
   const p=mass(m,i,species)/255;
   const a=p<.5?[22,39,50]:[57,126,156],b=p<.5?[57,126,156]:[161,255,242];
   color="rgb("+a.map((v,j)=>Math.round(v+(b[j]-v)*(p<.5?2*p:2*p-1))).join(",")+")";
  }else color=palette[mode==="ref"?val:q];
  if(color){g.fillStyle=color;g.fillRect(x,y,1,1);}
 }
 return layer;
}
function background(m){
 const el=document.createElement("canvas");el.width=el.height=S;const ctx=el.getContext("2d");
 ctx.drawImage(image,ox*image.width/200,oy*image.height/200,side*image.width/200,side*image.height/200,0,0,S,S);
 if(mode==="error"){ctx.fillStyle="rgba(7,26,38,.40)";ctx.fillRect(0,0,S,S);}
 ctx.imageSmoothingEnabled=false;
 ctx.globalAlpha=mode==="error"||mode==="photo"?1:mode==="post"?.9:.68;
 ctx.drawImage(overlay(m),ox,oy,side,side,0,0,S,S);ctx.globalAlpha=1;
 if(zoom>=4){
  ctx.beginPath();for(let i=1;i<side;i++){
   const v=Math.floor(S*i/side)+.5;ctx.moveTo(v,0);ctx.lineTo(v,S);ctx.moveTo(0,v);ctx.lineTo(S,v);
  }
  ctx.strokeStyle="#112b3828";ctx.stroke();
 }
 return el;
}
function overview(){
 mini.drawImage(image,0,0,400,400);
 mini.fillStyle="#061e2970";mini.beginPath();mini.rect(0,0,400,400);mini.rect(ox*2,oy*2,side*2,side*2);mini.fill("evenodd");
 mini.lineWidth=4;mini.strokeStyle="#7ff4ca";mini.strokeRect(ox*2,oy*2,side*2,side*2);
 const [x,y]=xy(point);mini.beginPath();mini.arc(x*2+1,y*2+1,8,0,2*Math.PI);mini.strokeStyle="#142737";mini.stroke();mini.fillStyle="#fff";mini.fill();
}
function render(){
 if(!bytes)return;
 if(dirty){
  deck={};deck[left]=background(left);if(left!==right)deck[right]=background(right);dirty=false;
  const metre=zoom===1?100:zoom===2?50:zoom===4?25:20;
  $("scale").style.width=($("scene").clientWidth*metre/(5*side))+"px";put("scale",metre+" m");
 }
 c.drawImage(deck[left],0,0);
 if(mode!=="photo"&&mode!=="ref"){
  const v=Math.ceil(split*S);c.drawImage(deck[right],v,0,S-v,S,v,0,S-v,S);
 }
 const [x,y]=xy(point), dx=S*(x-ox+.5)/side,dy=S*(y-oy+.5)/side,r=Math.max(11,S/side*.78);
 c.beginPath();c.arc(dx,dy,r,0,2*Math.PI);
 for(const [w,col] of [[8,"#112a35"],[4,"#fff"]]){c.lineWidth=w;c.strokeStyle=col;c.stroke();}
 $("range").value=split*100;$("divider").style.left=pct(split,2);
}
function center(){
 side=200/zoom;
 const [x,y]=xy(point);
 ox=clamp(x-Math.floor(side/2),0,200-side);oy=clamp(y-Math.floor(side/2),0,200-side);
 dirty=true;probe();overview();render();
}
function pick(x,y){
 point=from(clamp(x,0,199),clamp(y,0,199));
 if(x<ox||x>=ox+side||y<oy||y>=oy+side)center();else{probe();overview();render();}
}
function pointer(evt,id){
 const rect=$(id).getBoundingClientRect();
 return [clamp((evt.clientX-rect.left)/rect.width,0,.999999),clamp((evt.clientY-rect.top)/rect.height,0,.999999)];
}
function showFailure(e){
 const reason=e?.message||String(e);
 document.documentElement.dataset.error=reason;put("busy",t("地图加载失败 · ","Map failed · ")+reason);
}
window.paintTile=async q=>{
 const version=gen;
 if(q.key!==key)return;
 try{
  const raw=Uint8Array.from(atob(q.binary),v=>v.charCodeAt(0));
  const result=await new Response(new Blob([raw]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
  if(result.byteLength!==(methods.length*4+1)*N||q.sha256!==data.tiles[q.key].sha256)throw Error("tile mismatch");
  if(crypto.subtle){
   const digest=Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256",result)),i=>i.toString(16).padStart(2,"0")).join("");
   if(digest!==q.sha256)throw Error("changed posterior");
  }
  const photo=new Image();photo.src=q.mosaic;await photo.decode();
  if(version!==gen)return;
  image=photo;bytes=new Uint8Array(result);point=q.focus;
  show();stats();center();put("busy","");
  document.documentElement.dataset.ready="true";
 }catch(e){if(version===gen)showFailure(e);}
};
function fetchTile(k){
 gen++;const version=gen;key=k;$("tile").value=k;
 delete document.documentElement.dataset.error;document.documentElement.dataset.ready="false";put("busy",t("读取地图…","Loading map…"));
 image=bytes=null;deck={};dirty=true;
 if(window.embedded){window.paintTile(window.embedded[k]);return;}
 const node=document.createElement("script");node.src="columns/"+k+".js";
 node.onload=()=>node.remove();node.onerror=()=>{node.remove();if(version===gen)showFailure(Error(k));};document.body.appendChild(node);
}
function changed(){
 left=$("left").value;right=$("right").value;mode=$("mode").value;species=+$("species").value;zoom=+$("zoom").value;
 if(bytes){show();stats();center();}
}
for(const id of ["left","right","mode","species","zoom"])$(id).onchange=changed;
$("tile").onchange=e=>fetchTile(e.target.value);
for(const [id,n] of [["prev",-1],["next",1]])$(id).onclick=()=>fetchTile(keys[(keys.indexOf(key)+keys.length+n)%keys.length]);
$("lang").onclick=()=>{zh=!zh;pageText();};
$("centre").onclick=()=>{if(bytes){point=data.tiles[key].focus;center();}};
$("scene").onpointerdown=e=>{
 if(!bytes)return;const [x,y]=pointer(e,"scene");$("scene").focus({preventScroll:true});
 pick(ox+Math.floor(x*side),oy+Math.floor(y*side));
};
$("loc").onpointerdown=e=>{
 if(!bytes)return;const [x,y]=pointer(e,"loc");point=from(200*x,200*y);center();
};
function nudge(e){
 if(!bytes)return;
 const step=e.currentTarget.id==="loc"?10:1;
 const d={ArrowLeft:[-step,0],ArrowRight:[step,0],ArrowUp:[0,-step],ArrowDown:[0,step]}[e.key];
 if(d){e.preventDefault();const [x,y]=xy(point);pick(x+d[0],y+d[1]);if(step>1)center();}
}
$("scene").onkeydown=$("loc").onkeydown=nudge;
$("range").oninput=e=>{setAuto(false);split=+e.target.value/100;render();};
$("knob").onpointerdown=e=>{drag=true;setAuto(false);$("knob").setPointerCapture(e.pointerId);};
$("knob").onpointermove=e=>{if(!drag)return;split=clamp(pointer(e,"scene")[0],.02,.98);render();};
$("knob").onpointerup=$("knob").onlostpointercapture=()=>{drag=false;};
$("knob").onkeydown=e=>{if(e.key==="ArrowLeft"||e.key==="ArrowRight"){setAuto(false);split=clamp(split+(e.key==="ArrowLeft"?-.05:.05),.02,.98);render();}};
$("auto").onclick=()=>setAuto(!auto);
window.addEventListener("resize",()=>{dirty=true;render();});
pageText();setAuto(!reduced);fetchTile(key);
