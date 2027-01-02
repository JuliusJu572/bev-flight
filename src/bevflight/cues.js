"use strict";
// This page only reads measured traces. The scoring reference is drawn here,
// after the flight, and is never queried by the onboard decision code.
const $ = key => document.getElementById(key);
const args = new URLSearchParams(location.search);
const site = Q.local ? "https://juliusju572.github.io/bev-flight/" : "";
const repo = "https://github.com/JuliusJu572/bev-flight";
const armNames = [["航片","Aerial"],["地籍","Survey"],["校正","Learned"],["连通性","Topology"]];
const armLong = [
  ["正射影像分割","Orthophoto segmentation"],
  ["航片 + 州地籍覆盖","Orthophoto + canton cover"],
  ["小网络校正地籍","Learned map correction"],
  ["连通水域与实测屋顶","Water components and roof evidence"]
];
const names = {
  review:["复核区","Reviewed"], outer:["外围区","Outer"], valley:["利马特河谷","Limmat valley"],east:["东区留验","Held-out east"],
  road:["道路","Road"], building:["建筑","Building"], water:["水体","Water"], tree:["树木","Tree"],
  sequence:["多次转向","Sequence"], absent:["无目标对照","Absent control"],
  all:["全部","All"], fail:["任一失败","Any failure"], split:["结果分歧","Disagreement"],
  good:["全部通过","All pass"], wrong_cell:["位置偏差","Wrong location"],
  false_turn:["误转","False turn"], stop:["未停稳","Stop failed"], physical:["物理检查失败","Physical check"],
  displacement:["转向偏差","Leg error"], incomplete:["未完成","Incomplete"], unconfirmed:["未确认","No lock"],
  pass:["通过","Passed"], stopped:["正确停下","Stopped"], left:["左转","Left"], right:["右转","Right"]
};
const palette = ["#6af1ce","#ffbd68","#b9a4ff","#ff93b5"];
const letters = ["A","B","C","D"];
const keys = Q.local ? Object.keys(Q.rows) : Q.selected;
const scopes = Object.keys(Q.summary);
const clamp = (x,a,b) => Math.max(a,Math.min(b,x));
const fmt = (v,p=1) => v==null ? "—" : Number(v).toFixed(p);
const pc = v => v==null ? "—" : fmt(100*v,1)+"%";
const yes = s => s.result==="pass";
let zh=args.get("lang")!=="en", key=keys.includes(args.get("case")) ? args.get("case") : keys.includes("north-road-08") ? "north-road-08" : keys[0];
let row=Q.rows[key], arm=Math.max(0,Q.arm.indexOf(args.get("map"))), gridMode="prior", zoom=false;
let scope="all", filter="all", current=keys, selected=2, body=null, base=null, time=0, duration=0, playing=false, speed=4;
let gen=0, at=null, frame=0, background=null, camera=null, cursor=null;
const t = (cn,en) => zh?cn:en;
const tr = pair => pair[zh?0:1];
const label = v => names[v] ? tr(names[v]) : v;
const result = (s,r=row) => label(yes(s)&&r.truth_absent?"stopped":s.result);
const one = (i,c,h="") => '<button type="button" data-value="'+i+'" '+h+'>'+c+'</button>';
const active = x => 'aria-pressed="'+x+'"';
const activeColor = i => 'style="--accent:'+palette[i]+'"';
const put = (id,s) => { $(id).textContent=s; };
const fill = (id,s) => { $(id).innerHTML=s; };
function options(id,items,chosen,fn){
  const opts=items.map(x=>new Option(fn(x),x));
  $(id).replaceChildren(...opts); $(id).value=chosen;
}
function linkState(){
  const u=new URL(location.href);
  u.searchParams.set("lang",zh?"zh":"en"); u.searchParams.set("case",key);
  u.searchParams.set("map",Q.arm[arm]);
  try{history.replaceState(null,"",u.href);}catch{/* Some file: viewers block this. */}
}
function chooseList(){
  current=keys.filter(k=>{
    const r=Q.rows[k],s=r.scores;
    if (scope!=="all"&&r.scope!==scope)return false;
    return filter==="all" || (filter==="fail"&&s.some(v=>!yes(v))) ||
      (filter==="good"&&s.every(yes)) ||
      (filter==="split"&&s.some(yes)&&!s.every(yes)) || (r.group===filter);
  });
  if(!current.length){
    filter="all"; return chooseList();
  }
  options("slice",["all",...scopes],scope,label);
  const f=["all","fail","split","good","building","tree","road","water","sequence","absent"];
  options("result",f,filter,label);
  for (const opt of $("result").options) {
    opt.disabled=!keys.some(k=>{
      const r=Q.rows[k],s=r.scores;
      return (scope==="all"||r.scope===scope) && (opt.value==="all" ||
        (opt.value==="fail"&&s.some(v=>!yes(v))) || (opt.value==="good"&&s.every(yes)) ||
        (opt.value==="split"&&s.some(yes)&&!s.every(yes)) || r.group===opt.value);
    });
  }
  options("pick",current,key,k=>{
    const r=Q.rows[k];return k+"  ·  "+label(r.cue)+"  "+r.scores.map(s=>yes(s)?"✓":"×").join(" ");
  });
  if(!current.includes(key))return loadCase(current[0]);
  updateCount();
}
function updateCount(){
  $("pick").value=key;put("num",(current.indexOf(key)+1)+" / "+current.length);
  $("prev").disabled=$("next").disabled=current.length<2;
}
function legend(){
  const chips=Q.arm.map((k,i)=>'<span><i style="--color:'+palette[i]+'"></i>'+letters[i]+" "+tr(armNames[i])+'</span>');
  chips.push('<span><i class="hollow" style="--color:#f6fbff"></i>'+t("确认格","Lock")+'</span>');
  chips.push('<span><i class="scan"></i>'+t("搜索方向","Search")+'</span>');
  if(gridMode==="truth"||gridMode==="both")chips.push('<span>'+t("白边为评分区","White: scoring mask")+'</span>');
  if(gridMode==="prior"||gridMode==="both")chips.push('<span>'+t("色块越亮，地图支持越强","Brighter fill = stronger prior")+'</span>');
  fill("legend",chips.join(""));
}
function summary(){
  const header='<thead><tr><th>'+t("区域","Area")+'</th>'+Q.arm.map((v,i)=>'<th style="color:'+palette[i]+'">'+letters[i]+" · "+tr(armNames[i])+'</th>').join("")+'</tr></thead>';
  const rows=scopes.map(k=>'<tr><td>'+label(k)+'</td>'+Q.arm.map(v=>{
    const s=Q.summary[k][v];
    return '<td>'+s.passed+'/'+s.positive+' <small>· '+s.stopped+'/'+s.negative+'</small></td>';
  }).join("")+'</tr>').join("");
  fill("summary",header+'<tbody>'+rows+'</tbody>');
  put("counts",t("每格依次列出指令完成数和无目标时正确停下的次数。右侧分母独立计算。固定起点与指令，三次有效观测才转向。网页样本包含全部失败和分层选取的通过案例，表格与 CSV 覆盖全部任务。","Cells show completed commands, then correct stops without a target. The two rates use separate denominators. Each comparison keeps the launch and command fixed. The web exhibit includes every failure and selected passes. The table and CSV cover every trial."));
}
function copy(){
  document.documentElement.lang=zh?"zh-CN":"en";
  put("lang",zh?"EN":"中文"); $("back").href=site+(zh?"index.html":"en.html");
  put("title",t("看到地标，在哪一格转向？","Which cell triggered the turn?"));
  document.title=$("title").textContent+" · BEV Flight";
  const n=Object.keys(Q.rows).length;
  put("subtitle",t("同一条指令，"+Q.arm.length+" 套确认规则，"+n+" 组配对飞行。切换地图，逐帧检查转向前的证据。",Q.arm.length+" cue policies, "+n+" matched requests. Compare the evidence that caused a turn, one view at a time."));
  put("download",t("导出 "+n*Q.arm.length+" 次飞行 ↓","Export "+n*Q.arm.length+" flights ↓"));
  put("where",t("评估区域","Region"));put("what",t("按结果或任务筛选","Result or task"));put("which",t("回放编号 · 依次显示各版本结果","Replay · outcomes in order"));
  $("prev").ariaLabel=t("上一个","Previous");$("next").ariaLabel=t("下一个","Next");
  $("clock").ariaLabel=t("飞行时刻","Flight time");$("rate").ariaLabel=t("切换播放速度","Playback rate");
  $("map").ariaLabel=t("多组航迹、地标确认格与先验地图","Flight tracks, landmark cells and prior map");
  put("results",t("全量成绩 · 指令 / 停止","All flights · commands / stops"));
  put("notice",t("仿真回放。参考标注只用于飞后评分，图层间可能有配准和年代差异。","Simulation. Reference labels are for scoring after flight. Dates and registration may differ."));
  $("code").href=repo+"/tree/v0.2.0/reports"; $("full").href=repo+"/releases/download/v0.2.0/bev-flight-landmark-audit.zip";
  put("full",t("全部 "+n+" 组回放 ↓","All "+n+" replays ↓"));$("full").hidden=Q.local;
  chooseList();summary();refreshHeader();setPlay(playing);
  if(body)details();
  draw();
}
function refreshHeader(){
  put("order",row.text[zh?0:1]);
  put("setting",row.tile+" · "+row.speed+" m/s · "+row.scan+" m "+t("搜索", "scan")+" · "+(row.noisy?t("扰动","perturbed"):t("原图","clean")));
  fill("layers",[["prior","先验","Prior"],["truth","评分参照","Reference"],["both","叠加","Both"],["image","航片","Aerial photo"]].map(a=>one(a[0],t(a[1],a[2]),active(gridMode===a[0]))).join(""));
  put("zoom",zoom?t("全航迹 −","Fit route −"):t("看局部 +","Zoom in +"));
  fill("arms",Q.arm.map((item,i)=>one(i,'<b>'+letters[i]+'</b>'+tr(armNames[i])+'<span class="'+(yes(row.scores[i])?'':'miss')+'">'+result(row.scores[i])+'</span>',activeColor(i)+" "+active(arm===i))).join(""));
  document.documentElement.style.setProperty("--accent",palette[arm]);
  legend(); linkState();
}
function exportCsv(){
  const quote=v=>'"'+String(v??"").replaceAll('"','""')+'"';
  const lines=[["trial","scope","group","map","cue","speed_mps","perturb","scan_m","order_zh","order_en","result","safe","trigger_s","reference_gap_m","elapsed_s","distance_m","replans","scans","status","end_x","end_y","end_z","tile"]];
  for(const r of Object.values(Q.rows)){
    r.scores.forEach((s,i)=>lines.push([r.id,r.scope,r.group,Q.arm[i],r.cue,r.speed,r.noisy,r.scan,...r.text,s.result,s.safe,s.trigger,s.gap,s.elapsed,s.distance,s.replans,s.scans,s.status,...s.final,r.tile]));
  }
  const data="\uFEFF"+lines.map(l=>l.map(quote).join(",")).join("\r\n");
  $("download").href=URL.createObjectURL(new Blob([data],{type:"text/csv;charset=utf-8"}));
}
// A .js wrapper works offline without a local server. Keep a small working
// set so a long review does not retain the imagery of hundreds of flights.
const pending=new Map(), memo=new Map();
window.cueItem=(name,data)=>{
  if(!pending.has(name))return;
  const op=pending.get(name);
  memo.set(name,data); while(memo.size>6)memo.delete(memo.keys().next().value);
  pending.delete(name); op.resolve(data);op.script.remove();
};
function script(name){
  if(memo.has(name))return Promise.resolve(memo.get(name));
  if(pending.has(name))return pending.get(name).promise;
  const op={script:document.createElement("script")};
  op.promise=new Promise((yes,no)=>{op.resolve=yes;op.reject=no;});
  pending.set(name,op);op.script.src="cues/"+name+".js";
  op.script.onerror=()=>{pending.delete(name);op.script.remove();op.reject(Error(name));};
  document.head.append(op.script);return op.promise;
}
async function ortho(tile){
  const img=new Image();
  img.src=Q.local||Q.localTiles.includes(tile) ? await script(tile) : "atlas/"+tile+"/ortho.avif";
  await img.decode();return img;
}
async function inflate(g){
  const raw=Uint8Array.from(atob(g.mask),ch=>ch.charCodeAt(0));
  const stream=new Blob([raw]).stream().pipeThrough(new DecompressionStream("gzip"));
  const cells=new Uint8Array(await new Response(stream).arrayBuffer());
  if(cells.length!==g.width*g.height*(Q.arm.length+1))throw Error("map size");
  return cells;
}
async function loadCase(next){
  if(!keys.includes(next))return;
  const version=++gen;
  document.documentElement.dataset.ready="false";
  setPlay(false);key=next;row=Q.rows[key];body=null;cursor=null;zoom=false;
  background=null;camera=null;base=null;
  $("jump").disabled=$("focus").disabled=$("play").disabled=true;
  for(const id of ["proof","diagnosis","metrics","steps","votes","armName","verdict","oblique","marks"])fill(id,"");
  updateCount();refreshHeader();
  put("loading",t("载入观测与航迹…","Loading evidence and tracks…"));
  try{
    const [trace,img]=await Promise.all([script(key),ortho(row.tile)]);
    const cells=await inflate(trace.grid);
    if(version!==gen)return;
    body=trace;body.grid.cells=cells;base=img;
    duration=Math.max(...row.scores.map(s=>s.elapsed));
    $("clock").max=duration;$("play").disabled=false;
    selected=2;put("loading","");focusEvidence();details();
    document.documentElement.dataset.ready="true";
  }catch(err){
    if(version!==gen)return;
    console.error(err);
    put("loading",t("未能读取回放。请保留 cues 目录并用新版浏览器打开。","Unable to read evidence. Keep the cues directory beside the page and use a recent browser."));
  }
}

function assessment(s,view){
  const gap=fmt(s.gap);
  const on=fmt(s.trigger);
  switch(s.result){
    case "wrong_cell":
      return s.gap==null?t("执行了转向，但评分图里没有对应类别的格。","The turn was executed. The reference has no matching cells."):
        t(on+" 秒确认的格离最近参考区域 "+gap+" m，超出 10 m 评分容差。到达相对终点也不计通过。",
        "At "+on+" s the lock was "+gap+" m from the nearest reference cell, beyond the 10 m scoring tolerance. Finishing the legs cannot fix a wrong lock.");
    case "false_turn":
      return t("无目标对照在 "+on+" 秒触发了转向。应在搜索预算用完后停下。","A false turn at "+on+" s in an absent control. The expected response was to stop at the search limit.");
    case "unconfirmed":
      return t("搜索结束仍未取得三票。下方保留了票数最高时的前视和下视输入。","No three-view lock before the scan ended. The front/down strip below is from a peak-vote scan.");
    case "physical":
      return t("物理检查未通过，可能涉及接触、运动约束或重规划衔接。详见原始记录。","A physical check failed. Inspect contact, motion and plan seams in the log.");
    case "displacement":
      return t("地标已确认，但至少一段未通过方向或位移检查。","The cue matched, but at least one leg failed the heading or displacement check.");
    case "stop":
      return t("没有触发转向，但未按要求在搜索结束时停稳。","No turn was triggered, but the stop check failed at the scan limit.");
    case "incomplete":
      return t("已触发转向，但没有完整执行后续指令。","The turn triggered but the remaining instructions were incomplete.");
    default:
      if(row.truth_absent)return t("搜索过程中最多 "+view.glance.hits+" 票。未触发转向，飞行器在搜索结束时停稳。","At most "+view.glance.hits+" votes. The aircraft stopped at the scan limit without turning.");
      return t(on+" 秒完成三次确认，距参考区域 "+gap+" m。"+view.legs.length+" 段相对飞行都已通过。", "Three confirmations by "+on+" s. The lock was "+gap+" m from the reference. All "+view.legs.length+" relative legs passed.");
  }
}
function photograph(v){
  const ev=v.proof[selected]||v.glance;
  const ok=!!v.pin;
  const strip=t("前视 / 下视 · RGB、语义、深度","Front / down · RGB, labels, depth");
  const desc=ok ? (ev.uv?t("斜视 · 确认格投影","Oblique · projected cell"):t("该格在斜视画面外","Cell outside the oblique view")) : strip;
  const img=new Image();img.alt=desc;
  img.src=body.photos[ev.image];
  $("proof").classList.toggle("strip",!ok);
  $("proof").replaceChildren(img);
  const tag=(cls,text)=>{
    const span=document.createElement("span");span.className=cls;span.textContent=text;$("proof").append(span);
    return span;
  };
  tag("picText",fmt(ev.time)+" s  ·  "+(ok ? t("云台 ","Pan ")+fmt(ev.angle,0)+"°  ·  "+pc(ev.p):strip));
  if(ok&&ev.uv){
    const outline=tag("reticle","");
    // The image is letterboxed. Rotate and resize the page without
    // allowing the projected (u, v) to drift onto another building.
    const [u,v]=ev.uv;
    outline.dataset.u=u;outline.dataset.v=v;reticle();
  }
  tag("badge",ok?t("观测 ","View ")+(selected+1)+"/3":t("最高 ","Peak ")+ev.hits+"/3");
  put("oblique",ok?desc:t("未确认，保留原始观测","No lock · actual sensor strip"));
  fill("votes",v.proof.map((e,i)=>one(i,i+1,active(selected===i)+' title="'+fmt(e.time)+' s"')).join(""));
}
function reticle(){
  const marker=$("proof").querySelector(".reticle");if(!marker)return;
  const w=$("proof").clientWidth,h=$("proof").clientHeight,s=Math.min(w/512,h/336);
  marker.style.left=(w/2+(+marker.dataset.u-256)*s)+"px";
  marker.style.top=(h/2+(+marker.dataset.v-168)*s)+"px";
}
function details(){
  if(!body)return;
  const v=body.views[arm],s=row.scores[arm],pin=v.pin;
  const used=["water","road"].includes(row.cue);
  const roof=row.cue==="building",enhanced=roof&&arm===3;
  const caption=enhanced?t("屋顶轮廓与实测高度","Roof coverage and live relief"):
    used?(arm===3&&row.cue==="road"?tr(armLong[2]):tr(armLong[arm])):t("共用感知策略","Shared cue policy");
  put("armName",letters[arm]+" · "+caption);
  put("verdict",result(s));$("verdict").classList.toggle("bad",!yes(s));
  put("diagnosis",assessment(s,v));
  photograph(v);
  const cols=pin?[
    [t("BEV 初值","BEV input"),pc(pin.base)],
    [t("观测融合","Visual"),pc(pin.observed)],
    [t("地图支持","Map"),pc(pin.chart)],
    [t("判定分数","Score"),pc(pin.score)],
    [t("触发时刻","Lock time"),fmt(s.trigger)+" s"],
    [t("标注偏差","Ref. dist."),s.gap==null?"—":fmt(s.gap)+" m"],
    [t("全程距离","Distance"),fmt(s.distance,0)+" m"],
    [t("观测次数","Scans"),s.scans]
  ]:[
    [t("最多票数","Peak votes"),v.glance.hits+" / 3"],
    [t("飞行时长","Duration"),fmt(s.elapsed)+" s"],
    [t("全程距离","Distance"),fmt(s.distance,0)+" m"],
    [t("观测次数","Scans"),s.scans]
  ];
  fill("metrics",cols.map(([a,b])=>'<div><span>'+a+'</span><b>'+b+'</b></div>').join(""));
  put("jump",pin?t("跳到确认","Jump to lock"):t("最高票时刻","Peak votes"));
  $("jump").disabled=false;$("focus").disabled=false;
  put("focus",t("从头回放","From start"));
  const region={north:"n",south:"s",west:"w"}[row.panel];
  $("inspect").hidden=!(region&&arm===0);
  put("inspect",t("三维回放 ↗","3D replay ↗"));
  if(region&&arm===0)$("inspect").href=site+"demos/district.html?trial="+region+"-"+row.case+"&at="+(s.trigger??v.glance.time)+"&lang="+(zh?"zh":"en");
  put("observe",t("如何读这次转向","Reading the decision"));
  const explain=used?
    t("道路和水体会用地图给当前观测加权。A 从航片学习，B 加入州地籍覆盖，C 用小网络校正地类分布。D 沿用 C 的道路规则，按连通水域的面积或整段证据调整水体分数。","A learns from orthophotos. B adds canton cover. C learns a local correction. D retains C for roads and adjusts water scores over connected ponds and channels."):
    roof?t("前三版沿用同一套屋顶判定，可参考航片。D 在确认弱信号时加入州地籍屋顶覆盖，还会根据实测的局部高差与顶面平整度调整斜视观测分数。","The first three versions can consult an aerial roof prior. D also uses roof coverage for weak proposals and adjusts visual scores for locally raised, level surfaces."):
    t("树木沿用相同的机载判断。地图在此只用于对照，复飞用来检查改动有没有意外影响其他任务。","All four methods share the same onboard tree test. This map layer is for inspection. Repeat flights check for unintended regressions.");
  put("method",explain+t(" 同一个 5 m 格要在 5 秒内从不同位置获得三票。圈标出确认格，虚线连接观测位姿和该格。白边只用于核对，不参与飞行。下方列出各段启动时刻与实际沿目标方向的位移。"," Three votes from distinct positions within five seconds must select the same 5 m cell. Rings mark locks. The sight line connects the selected observation to the lock. White outlines are for scoring only. Each leg shows its start time and the displacement along the requested direction."));
  fill("steps",v.legs.length?v.legs.map(l=>'<div class="step '+(l.valid?'':'bad')+'">'+one(l.time,fmt(l.time)+" s")+'<b>'+label(l.turn)+' · '+fmt(l.length,0)+' m</b><span>'+t("沿向 ","Along ")+fmt(l.actual)+' m</span><small>'+t("方向误差 ","Angle error ")+fmt(l.angle)+'°</small></div>').join(""):
    '<div class="step">'+one(s.elapsed,fmt(s.elapsed)+" s")+'<b>'+t("搜索结束","End scan")+'</b><span>'+result(s)+'</span></div>');
  fill("marks",v.legs.map(l=>'<i style="left:'+l.time/duration*100+'%"></i>').join(""));
  readCell();
}
function evidence(){
  const v=body.views[arm];return v.proof[selected]||v.glance;
}
function focusEvidence(){
  if(!body)return;
  selected=2;cursor=null;background=null;
  seek(evidence().time);
}
function setPlay(value){
  playing=!!value&&!!body;put("play",playing?"Ⅱ":"▶");
  $("play").ariaLabel=playing?t("暂停","Pause"):t("播放","Play");
  cancelAnimationFrame(frame);
  if(playing){
    if(time>=duration)time=0;
    at=performance.now();frame=requestAnimationFrame(animate);
  }
}
function seek(value){
  if(!body)return;
  setPlay(false);time=clamp(value,0,duration);draw();
}
function animate(now){
  if(!playing)return;
  time=Math.min(duration,time+Math.min(0.12,(now-at)/1000)*speed);at=now;draw();
  if(time<duration)frame=requestAnimationFrame(animate);else setPlay(false);
}
function position(track,s){
  const i=clamp(Math.floor(2*s),0,track.length-1);
  const a=track[i],b=track[Math.min(i+1,track.length-1)];
  const f=a===b?0:clamp((10*s-a[0])/(b[0]-a[0]),0,1);
  const d=(b[4]-a[4])*.001;
  return [(a[1]+f*(b[1]-a[1]))*.1,(a[2]+f*(b[2]-a[2]))*.1,(a[3]+f*(b[3]-a[3]))*.1,
    a[4]*.001+f*Math.atan2(Math.sin(d),Math.cos(d))];
}
function readCell(){
  if(!body)return;
  const pin=body.views[arm].pin;
  const xy=cursor||(pin&&pin.point);
  if(!xy){put("reader",t("指向或轻触地图查看每个 5 m 格的支持分数。","Point to or tap a 5 m cell to inspect the map scores."));return;}
  const g=body.grid,[l,b]=g.bounds;
  const x=Math.floor((xy[0]-l)/5),y=Math.floor((xy[1]-b)/5);
  if(x<0||y<0||x>=g.width||y>=g.height){
    put("reader",t("飞行区外 · 无网格数据","Outside the local grid"));return;
  }
  const i=y*g.width+x;
  const scores=Q.arm.map((v,z)=>'<b style="color:'+palette[z]+'">'+letters[z]+" "+fmt(g.cells[(z+1)*g.width*g.height+i]/255,2)+'</b>').join("  ·  ");
  const pos='<b>'+fmt(l+x*5+2.5)+", "+fmt(b+y*5+2.5)+" m</b>";
  const ref=t("参照 ","Ref. ")+(g.cells[i]?label(row.cue):"—");
  fill("reader",(cursor?t("指向格 ","Cell "):t("确认格 ","Lock "))+pos+" &nbsp; "+scores+" &nbsp; "+ref);
}

function framing(w,h){
  const v=body.views[arm],s=position(v.track,evidence().time);
  const xy=zoom?[s,v.pin?.point||s]:[
    body.start,body.stop,...body.views.flatMap(u=>[...u.track.map(a=>[a[1]/10,a[2]/10]),...(u.pin?[u.pin.point]:[])])
  ];
  const range=i=>[Math.min(...xy.map(a=>a[i])),Math.max(...xy.map(a=>a[i]))];
  const [x0,x1]=range(0),[y0,y1]=range(1);
  const margin=zoom?65:100;
  const scale=Math.min(w/(x1-x0+margin),h/(y1-y0+margin));
  const cx=w/scale>1000?500:clamp((x0+x1)/2,w/scale/2,1000-w/scale/2);
  const cy=h/scale>1000?500:clamp((y0+y1)/2,h/scale/2,1000-h/scale/2);
  const x=m=>w/2+(m-cx)*scale,y=m=>h/2+(cy-m)*scale;
  return {x,y,cx,cy,scale,w,h};
}
function makeBase(cv,w,h,dpr){
  camera=framing(w,h);
  const {x,y,scale}=camera;
  const c=document.createElement("canvas");
  c.width=cv.width;c.height=cv.height;
  const g=c.getContext("2d");
  g.scale(dpr,dpr);g.fillStyle="#08131f";g.fillRect(0,0,w,h);
  g.imageSmoothingQuality="high";
  g.drawImage(base,x(0),y(1000),1000*scale,1000*scale);
  g.fillStyle=gridMode==="image"?"#0615253b":"#04132190";g.fillRect(0,0,w,h);
  const G=body.grid, [west,south]=G.bounds, nx=G.width,ny=G.height, n=nx*ny;
  if(gridMode==="prior"||gridMode==="both"){
    const plane=document.createElement("canvas");
    plane.width=nx;plane.height=ny;
    const ctx=plane.getContext("2d"),im=ctx.createImageData(nx,ny);
    for(let j=0;j<ny;j++)for(let i=0;i<nx;i++){
      const p=G.cells[(arm+1)*n+j*nx+i]/255;
      const ix=((ny-1-j)*nx+i)*4;
      im.data[ix]=28+p*70;im.data[ix+1]=133+122*p;im.data[ix+2]=252-62*p;
      im.data[ix+3]=p**1.4*204;
    }
    ctx.putImageData(im,0,0);g.imageSmoothingEnabled=false;
    g.drawImage(plane,x(west),y(south+5*ny),5*nx*scale,5*ny*scale);
  }
  if(gridMode==="truth"||gridMode==="both"){
    g.beginPath();g.strokeStyle="#ffffffdb";g.lineWidth=1.35;
    const segment=(x0,y0,x1,y1)=>{g.moveTo(x0,y0);g.lineTo(x1,y1);};
    for(let j=0;j<ny;j++)for(let i=0;i<nx;i++){
      const k=j*nx+i;if(!G.cells[k])continue;
      const l=x(west+i*5),r=l+5*scale,b=y(south+j*5),t=b-5*scale;
      if(!i||!G.cells[k-1])segment(l,b,l,t);
      if(i===nx-1||!G.cells[k+1])segment(r,b,r,t);
      if(!j||!G.cells[k-nx])segment(l,b,r,b);
      if(j===ny-1||!G.cells[k+nx])segment(l,t,r,t);
      if(gridMode==="truth"){g.fillStyle="#ffffff26";g.fillRect(l,t,5*scale,5*scale);}
    }
    g.stroke();
  }
  g.strokeStyle="#dfedffdf";g.setLineDash([5,6]);g.lineWidth=1.5;g.beginPath();
  g.moveTo(x(body.start[0]),y(body.start[1]));g.lineTo(x(body.stop[0]),y(body.stop[1]));g.stroke();g.setLineDash([]);
  g.strokeRect(x(body.stop[0])-3,y(body.stop[1])-3,6,6);
  const length=[1,2,5,10,20,25,50,100,200].filter(l=>l*scale<=Math.min(w*.24,108)).at(-1)||1;
  $("meter").style.width=length*scale+"px";put("meter",length+" m");
  return c;
}
function draw(){
  if(!body||!base)return;
  const cv=$("map"),w=cv.clientWidth,h=cv.clientHeight;
  if(w<1||h<1)return;
  const dpr=Math.min(2,window.devicePixelRatio||1),W=Math.round(w*dpr),H=Math.round(h*dpr);
  if(cv.width!==W||cv.height!==H){cv.width=W;cv.height=H;background=null;}
  if(!background)background=makeBase(cv,w,h,dpr);
  const g=cv.getContext("2d");
  g.setTransform(1,0,0,1,0,0);g.drawImage(background,0,0);
  g.scale(dpr,dpr);
  const {x,y,scale}=camera;
  const paint=(ax,ay,r,fill,stroke,width=2)=>{
    g.beginPath();g.arc(ax,ay,r,0,Math.PI*2);g.fillStyle=fill;g.fill();
    g.strokeStyle=stroke;g.lineWidth=width;g.stroke();
  };
  const line=(pts,col,width,dash=[])=>{
    g.beginPath();g.setLineDash(dash);g.lineJoin=g.lineCap="round";
    pts.forEach((p,j)=>j===0?g.moveTo(x(p[0]),y(p[1])):g.lineTo(x(p[0]),y(p[1])));
    g.strokeStyle=col;g.lineWidth=width;g.stroke();g.setLineDash([]);
  };
  const order=Q.arm.map((_,i)=>i).filter(i=>i!==arm).concat(arm);
  const view=body.views[arm],obs=position(view.track,evidence().time);
  for(const i of order){
    const v=body.views[i],col=palette[i],main=i===arm;
    const current=position(v.track,time);
    const full=v.track.map(p=>[p[1]*.1,p[2]*.1]);
    const flown=full.slice(0,Math.floor(time*2)+1);flown.push(current);
    line(full,"#00102180",main?5:3);
    line(full,col+(main?"ba":"87"),main?2.2:1.8,[3,4]);
    line(flown,"#031427",main?6.5:4.5);
    line(flown,col,main?3.7:2.5);
  }
  paint(x(body.start[0]),y(body.start[1]),5.5,"#09182a","#f7fcff");
  if(view.pin){
    line([obs,view.pin.point],"#0e1523aa",3.4);
    line([obs,view.pin.point],"#ffffff",1.6,[5,5]);
    for(const [i,f] of view.proof.entries()){
      const p=position(view.track,f.time);
      paint(x(p[0]),y(p[1]),i===selected?4.5:3,"#fff","#112131",1.3);
    }
  }
  for(const l of view.legs){
    const xy=position(view.track,l.time);
    paint(x(xy[0]),y(xy[1]),6,"#0b1a28",palette[arm],2.4);
  }
  const handled=new Set();
  for(const i of [...order].reverse()){
    const pin=body.views[i].pin;
    if(!pin)continue;
    const [px,py]=pin.point,ax=x(px),ay=y(py);
    const id=px+"/"+py;if(handled.has(id))continue;handled.add(id);
    const ids=order.filter(j=>body.views[j].pin?.point[0]===px&&body.views[j].pin?.point[1]===py).sort();
    const r=i===arm?10:8;
    if(i===arm){
      g.strokeStyle="#ffffffce";g.lineWidth=1;
      g.strokeRect(ax-2.5*scale,ay-2.5*scale,5*scale,5*scale);
    }
    paint(ax,ay,r,"#04111a44","#03111f",5);
    paint(ax,ay,r,"#04111a30",palette[i],2.5);
    paint(ax,ay,2,"white","#051527");
    const name=ids.map(j=>letters[j]).join("/");
    g.font="bold 12px ui-monospace, monospace";g.textAlign="center";g.textBaseline="middle";
    const ww=g.measureText(name).width+12, xx=clamp(ax,ww/2+3,w-ww/2-3), yy=ay<37?ay+24:ay-24;
    g.beginPath();g.roundRect(xx-ww/2,yy-9,ww,18,4);g.fillStyle="#091a28f5";g.fill();
    g.fillStyle=palette[i];g.fillText(name,xx,yy+1);
  }
  for(const i of order){
    const pos=position(body.views[i].track,time);
    g.save();g.translate(x(pos[0]),y(pos[1]));g.rotate(-pos[3]);
    if(i!==arm)g.scale(.8,.8);
    g.beginPath();g.moveTo(13,0);g.lineTo(-9,-8);g.lineTo(-6,0);g.lineTo(-9,8);g.closePath();
    g.fillStyle=palette[i];g.strokeStyle="#081423";g.lineWidth=2.3;g.fill();g.stroke();g.restore();
  }
  if(cursor){
    const [west,south]=body.grid.bounds;
    const cx=west+5*Math.floor((cursor[0]-west)/5),cy=south+5*Math.floor((cursor[1]-south)/5);
    g.strokeStyle="white";g.lineWidth=1.5;g.strokeRect(x(cx),y(cy+5),5*scale,5*scale);
  }
  $("clock").value=time;put("stamp",fmt(time)+" / "+fmt(duration)+" s");
}
function move(d){loadCase(current[(current.indexOf(key)+d+current.length)%current.length]);}
function clicks(name,fn){
  $(name).addEventListener("click",e=>{
    const b=e.target.closest("button[data-value]");if(b&&!b.disabled)fn(b.dataset.value);
  });
}
$("slice").onchange=e=>{scope=e.target.value;chooseList();};
$("result").onchange=e=>{filter=e.target.value;chooseList();};
$("pick").onchange=e=>loadCase(e.target.value);
$("prev").onclick=()=>move(-1);$("next").onclick=()=>move(1);
$("lang").onclick=()=>{zh=!zh;copy();};
$("play").onclick=()=>setPlay(!playing);
$("rate").onclick=()=>{speed=speed>=8?1:speed*2;put("rate",speed+"×");};
$("clock").oninput=e=>seek(+e.target.value);
$("focus").onclick=()=>{seek(0);setPlay(true);};
$("jump").onclick=()=>{focusEvidence();details();};
$("zoom").onclick=()=>{zoom=!zoom;background=null;refreshHeader();draw();};
clicks("layers",value=>{gridMode=value;background=null;refreshHeader();draw();});
clicks("arms",value=>{
  arm=+value;cursor=null;background=null;selected=2;refreshHeader();
  if(body){focusEvidence();details();}
});
clicks("votes",value=>{
  selected=+value;cursor=null;background=null;seek(evidence().time);details();
});
clicks("steps",value=>seek(+value));
function probe(e){
  if(!camera||!body)return;
  const {left,top}=$("map").getBoundingClientRect(),{w,h,cx,cy,scale}=camera;
  cursor=[cx+(e.clientX-left-w/2)/scale,cy-(e.clientY-top-h/2)/scale];
  readCell();draw();
}
$("map").addEventListener("pointermove",e=>{if(e.pointerType==="mouse")probe(e);});
$("map").addEventListener("click",probe);
$("map").addEventListener("pointerleave",e=>{if(e.pointerType==="mouse"){cursor=null;readCell();draw();}});
new ResizeObserver(()=>{background=null;draw();}).observe($("map"));
new ResizeObserver(reticle).observe($("proof"));
document.addEventListener("visibilitychange",()=>{if(document.hidden)setPlay(false);});
exportCsv();copy();loadCase(key);

