(()=>{
"use strict";
const $=id=>document.getElementById(id),set=(id,x)=>{$(id).textContent=x};
const data=window.RUNTIME,entries=Object.entries(data.cases).map(([key,r])=>({key,...r}));
const fmt=(n,d=1)=>n==null?"—":n.toFixed(d), pct=(n,d=2)=>n==null?"—":fmt(n*100,d)+"%";
const integer=n=>n.toLocaleString("en-US"),esc=s=>String(s).replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll('"',"&quot;");
const palette={lite:"#66e7bd",portable:"#ffca80",small:"#76bdff",base:"#b69af9",large:"#fe9097"};
const q=new URLSearchParams(location.search);
const site=location.protocol==="file:"?"https://juliusju572.github.io/bev-flight/":"";
const repo="https://github.com/JuliusJu572/bev-flight",source=repo+"/blob/v0.2.0/reports/";
let zh=q.get("lang")!=="en",selected=entries.find(r=>r.key===q.get("run"))||entries.find(r=>r.key==="portable-fp8fit-r1-fusion")||entries[0];
const t=(cn,en)=>zh?cn:en,upper=s=>s.charAt(0).toUpperCase()+s.slice(1),short=p=>p==="fp8fit"?"FP8 fit":p.toUpperCase();
const name=r=>upper(r.profile)+" · "+short(r.precision)+(r.fusion?" + Fusion":"");
const engine=r=>r.coreml?t("请求 Core ML","Core ML requested"):r.device==="mps"?"Metal · MPS":"ONNX · "+r.threads+"T";
const specs=[
 ["size","模型文件","Model files",[[0,"不限","Any"],[.7,"≤ 0.7 MiB"],[1,"≤ 1 MiB"],[3,"≤ 3 MiB"],[100,"≤ 100 MiB"]]],
 ["limit","整次更新 P95","Update P95",[[0,"不限","Any"],[100,"≤ 100 ms"],[250,"≤ 250 ms"],[500,"≤ 500 ms"],[1000,"≤ 1,000 ms"]]],
 ["ram","峰值 RSS","Peak RSS",[[0,"不限","Any"],[512,"≤ 512 MiB"],[768,"≤ 768 MiB"],[1024,"≤ 1 GiB"],[2048,"≤ 2 GiB"],[4096,"≤ 4 GiB"]]],
 ["platform","运行时","Runtime",[["any","全部","All"],["cpu","ONNX · CPU"],["mps","Metal · MPS"],["core","Core ML*"]]]
];
function selector(host,spec,change,def){
 const [id,a,b,list]=spec, label=document.createElement("label"),ctl=document.createElement("select");label.textContent=t(a,b);
 ctl.id=id;for(const [v,c,e] of list)ctl.add(new Option(t(c,e||c),v));if(def!==undefined&&list.some(x=>String(x[0])===String(def)))ctl.value=def;
 label.append(ctl);$(host).append(label);ctl.onchange=change
}
function matches(r){
 const device=$("platform").value,lim=+$("limit").value,ram=+$("ram").value,size=+$("size").value;
 return (!lim||r.p95_ms<=lim)&&(!size||r.bytes<=size*1048576)&&(!ram||r.peak_rss_kib&&r.peak_rss_kib<=ram*1024)&&
  (device==="any"||device===(r.coreml?"core":r.device==="mps"?"mps":"cpu"))
}
function rows(head,body){
 return "<table><thead><tr>"+head.map(s=>"<th scope='col'>"+s+"</th>").join("")+"</tr></thead><tbody>"+body.join("")+"</tbody></table>"
}
function line(items,props=""){
 return "<tr "+props+"><th scope='row'>"+items[0]+"</th>"+items.slice(1).map(v=>"<td>"+v+"</td>").join("")+"</tr>"
}
function select(r,move=false){
 selected=r;$("namePicker").value=r.key;
 sync();refresh();
 if(move)$("detail").scrollIntoView({block:"nearest",behavior:matchMedia("(prefers-reduced-motion: reduce)").matches?"auto":"smooth"})
}
function sync(){
 const next=new URL(location.href);next.searchParams.set("lang",zh?"zh":"en");next.searchParams.set("run",selected.key);
 for(const id of ["size","limit","ram","platform","architecture","light","region"])if($(id))next.searchParams.set(id,$(id).value);
 try{history.replaceState(null,"",next)}catch(_){}
}
function table(){
 const list=entries.slice().sort((a,b)=>Number(matches(b))-Number(matches(a))||b.miou-a.miou||a.p95_ms-b.p95_ms);
 $("cases").innerHTML=rows([t("点击查看配置","Select configuration"),t("相机","Cams"),"MiB","mIoU","MAE (m)","P50 (ms)","P95 (ms)","RSS (MiB)",t("MPS 驱动 (MiB)","MPS driver (MiB)")],
 list.map(r=>line(['<button>'+esc(r.key)+'</button>',r.cameras,fmt(r.bytes/1048576,3),pct(r.miou),fmt(r.mae_m,3),fmt(r.sensor_ms),fmt(r.p95_ms),fmt(r.peak_rss_kib/1024,0),fmt(r.sampled_driver_mib,0)],'data-key="'+esc(r.key)+'" class="'+(r===selected?"active ":"")+(matches(r)?"":"dim")+'"')));
 for(const el of $("cases").querySelectorAll("[data-key]"))el.onclick=()=>select(entries.find(r=>r.key===el.dataset.key),true);
}
function point(x,y,r,color,attr=""){return '<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="'+color+'" '+attr+'/>'}
function rule(x,y,u,v,style=""){return '<path d="M'+x+' '+y+'L'+u+' '+v+'" fill="none" stroke="#36515d" '+style+'/>'}
function txt(x,y,s,anchor="start",color="#b5cdd4"){return '<text x="'+x+'" y="'+y+'" font-size="11" font-family="monospace" text-anchor="'+anchor+'" fill="'+color+'">'+esc(s)+'</text>'}
function draw(){
 const root=$("cloud"),w=Math.max(224,root.clientWidth),h=Math.max(226,root.clientHeight),l=45,r=w-20,b=h-36,a=22;
 root.setAttribute("viewBox","0 0 "+w+" "+h);
 const min=Math.max(1,Math.min(...entries.map(d=>d.p95_ms))*.76),max=Math.max(min*1.6,Math.max(...entries.map(d=>d.p95_ms))*1.27);
 const lo=Math.floor(100*Math.min(...entries.map(d=>d.miou))/2)*2-1,hi=Math.ceil(100*Math.max(...entries.map(d=>d.miou))/2)*2+1;
 const x=ms=>l+(Math.log(ms/min)/Math.log(max/min))*(r-l),y=val=>b-(val-lo)*(b-a)/(hi-lo);
 let chart="";
 const steps=w>410?5:4;
 for(let i=0;i<=4;i++){
  const p=lo+(hi-lo)*i/4,yy=y(p);
  chart+=rule(l,yy,r,yy)+txt(l-8,yy+4,fmt(p,p%1!==0?1:0)+"%","end")
 }
 for(let i=0;i<=steps;i++){
  const p=min*(max/min)**(i/steps),xx=x(p);
  chart+=rule(xx,a,xx,b)+txt(i===steps?r+9:xx,b+20,fmt(p,p<15?1:0)+(i===steps?" ms":""),i===steps?"end":"middle")
 }
 const value=+$("limit").value;
 if(min<value&&value<max)chart+=rule(x(value),a,x(value),b,'style="stroke:#F9B061;stroke-dasharray:5 3"');
 const order=entries.slice().sort((a,b)=>Number(a===selected)-Number(b===selected)||Number(matches(a))-Number(matches(b)));
 const coords=[];
 for(const d of order){
   const xx=x(d.p95_ms),yy=y(d.miou*100),active=d===selected;
   coords.push([xx,yy,d]);
   if(active)chart+=point(xx,yy,10,"none",'stroke="white" stroke-width="1.5"');
   chart+='<g style="cursor:pointer" opacity="'+(matches(d)||active?1:.19)+'"><title>'+esc(d.key+"  "+pct(d.miou)+"  "+fmt(d.p95_ms)+" ms")+'</title>'+point(xx,yy,active?6:4.8,palette[d.profile],'stroke="#102733" stroke-width="1"')+'</g>';
 }
 root.innerHTML=chart;
 root.onclick=ev=>{
  const rect=root.getBoundingClientRect();
  const mx=(ev.clientX-rect.left)*w/rect.width,my=(ev.clientY-rect.top)*h/rect.height;
  const near=coords.map(([xx,yy,d])=>[Math.hypot(xx-mx,yy-my),d]).filter(v=>v[0]<=15).sort((a,b)=>a[0]-b[0]);
  if(!near.length)return;
  const closest=near.filter(v=>v[0]<near[0][0]+2.5),i=closest.findIndex(v=>v[1]===selected);
  select(closest[(i+1)%closest.length][1])
 }
}
function detail(){
 const r=selected,okay=matches(r);set("name",name(r));set("flag",okay?t("符合预算","WITHIN LIMITS"):t("超出筛选范围","OUTSIDE FILTER"));
 $("flag").classList.toggle("warn",!okay);
 set("engine",engine(r)+" · "+r.runtime+" · "+r.cameras+t(" 路相机"," cameras"));
 const cards=[
   [fmt(r.bytes/1048576,3),t("模型文件 MiB","Files in MiB")],[pct(r.miou),t("六类 BEV","BEV mIoU")],[fmt(r.mae_m,3),t("顶高 MAE / m","Top MAE / m")],
   [fmt(r.sensor_ms),t("每次 P50 / ms","Update P50 / ms")],[fmt(r.p95_ms),t("每次 P95 / ms","Update P95 / ms")],[fmt(r.peak_rss_kib/1024,0),t("RSS 峰值 MiB","Peak RSS MiB")]
 ];
 $("facts").innerHTML=cards.map(([v,l])=>"<div><b>"+v+"</b>"+l+"</div>").join("");
 const parts=r.mean_stages,all=parts.reduce((a,b)=>a+b,0),colors=["#6ce9b8","#f5c785","#80b7eb"];
 const captions=zh?["推理与投影","后验校正","渲染及其余步骤"]:["Infer + project","Correction","Render + rest"];
 $("stack").innerHTML=parts.map((p,i)=>'<i style="width:'+100*p/all+'%;background:'+colors[i]+'"></i>').join("");
 $("times").innerHTML=parts.map((p,i)=>'<span><i class="dot" style="background:'+colors[i]+'"></i>'+captions[i]+" "+fmt(p)+" ms</span>").join("");
 set("sampleTitle",t("75 次更新 · 以下用阶段均值","75 updates · mean times below"));
 const peak=Math.max(...r.strip);$("bars").setAttribute("aria-label",t("逐次总耗时","Individual update times"));
 $("bars").setAttribute("viewBox","0 0 388 50");$("bars").setAttribute("preserveAspectRatio","none");
 $("bars").innerHTML=r.strip.map((ms,i)=>{const height=46*ms/peak;return '<rect x="'+(i*5+Math.floor(i/15)*3)+'" width="3.5" y="'+(48-height)+'" height="'+height+'" rx=".7" fill="'+(ms>r.p95_ms?"#fdbb7c":"#7fb6b9")+'"><title>#'+(i+1)+" · "+fmt(ms,2)+" ms</title></rect>"}).join("");
 const items=[t("训练参数 ","Fitted ")+integer(r.fitted),t("冻结参数 ","Frozen ")+integer(r.frozen),t("加载 ","Load ")+fmt(r.load_s,3)+" s",t("历史缓存峰值 ","Peak history ")+fmt(r.history_bytes/1048576,2)+" MiB"];
 if(r.sampled_driver_mib!=null)items.push(t("MPS 驱动采样峰值 ","Sampled MPS driver ")+fmt(r.sampled_driver_mib,0)+" MiB");
 if(r.pack&&r.texture)items.push(t("原生纹理采样","Native sampler"));
 if(r.reuse)items.push(t("复用投影","Shared projection"));
 set("more",items.join("  ·  "));
 $("detailsource").href=source+"profiles/"+r.key+".json";set("detailsource",t("逐次计时与混淆矩阵 ↗","Inspect timings and confusion matrix ↗"))
}
function refresh(){
 const matched=entries.filter(matches).sort((a,b)=>b.miou-a.miou||a.p95_ms-b.p95_ms);
 set("fit",matched.length+" / "+entries.length+t(" 符合筛选"," within limits"));
 $("best").disabled=!matched.length;
 set("best",matched.length?t("选中其中 mIoU 最高者","Select highest mIoU"):t("放宽筛选范围","Relax a limit"));
 $("best").onclick=()=>{if(matched.length)select(matched[0])};
 detail();table();draw()
}
function slices(){
 const key=$("architecture").value,light=$("light").value,group=$("region").value;
 const d=data.strips[key][light][group],one=d.one,five=d.five;
 const change=100*(five.accuracy-one.accuracy);
 set("units",t("五帧减单帧 · BEV mIoU","Δ BEV mIoU · FIVE MINUS ONE"));
 set("delta",(change>0?"+":"")+fmt(change,2)+t(" 个百分点"," pp"));
 set("cellCount",integer(d.n)+t(" 个机位  ·  "," poses  ·  ")+integer(d.cells)+t(" 格次"," cell updates"));
 $("score").innerHTML='<span></span><small>'+t("单帧","One")+"</small><small>"+t("至多五帧","Up to five")+"</small>"+
 [[t("分割 mIoU","BEV mIoU"),"accuracy",v=>pct(v)],[t("顶高 MAE / m","Top MAE / m"),"height",v=>fmt(v,4)],["Brier ↓","brier",v=>fmt(v,4)]].map(([label,k,f])=>"<span>"+label+"</span><b>"+f(one[k])+"</b><b>"+f(five[k])+"</b>").join("");
 set("kinds",t("分地物 IoU","IoU BY CLASS"));
 $("markers").innerHTML='<small><i class="dot" style="background:#9caeae"></i>'+t("单帧","One")+'　<i class="dot" style="background:#0c8d70"></i>'+t("多帧","Fused")+"</small>";
 const labels=zh?["其他","建筑","树木","水面","道路","场地"]:["Other","Building","Tree","Water","Road","Field"];
 $("pairing").innerHTML=labels.map((kind,i)=>'<div class="pair"><span>'+kind+'</span><div class="band">'+[one,five].map(s=>'<i style="width:'+100*(s.iou[i]||0)+'%"></i>').join("")+'</div><small>'+fmt(one.iou[i]===null?null:one.iou[i]*100,1)+" → "+fmt(five.iou[i]===null?null:five.iou[i]*100,1)+"</small></div>").join("")
}
function region(key){
 if(key==="all")return t("全部 16 个街区","All 16 tiles");
 if(key==="reserve")return t("留出区域 · 8 块","Reserve · 8 tiles");
 if(key==="field")return t("指令测试区 · 8 块","Field · 8 tiles");
 const [kind,a,b]=key.split("-");
 if(kind==="launch")return t("起飞离地 ","Launch AGL ")+a+"–"+b+" m";
 if(kind==="range")return t("水平距离 ","Range ")+a+"–"+b+" m";
 if(kind==="speed")return t("标称速度 ","Speed ")+a+" m/s";
 if(kind==="length")return t("片段长度 ","Length ")+a+t(" 帧"," frames");
 return t("街区 ","Tile ")+key
}
function sliceMenu(values){
 $("slices").replaceChildren();
 const keys=Object.keys(data.strips),base=Object.keys(data.strips[keys[0]].clean);
 const order=["all","reserve","field","launch","range","speed","length"],rank=s=>{const p=order.indexOf(s.split("-")[0]);return p<0?99:p};
 const groups=base.sort((a,b)=>rank(a)-rank(b)||a.localeCompare(b,"en",{numeric:true}));
 for(const spec of [
  ["architecture","模型","Model",keys.map(k=>[k,k])],
  ["light","光照与噪声","Lighting and noise",[["clean","原图","Original"],["perturbed","加扰动","Perturbed"]]],
  ["region","筛选样本","Slice",groups.map(k=>[k,region(k)])]
 ])selector("slices",spec,()=>{slices();sync()},values[spec[0]]||({architecture:"portable-fp8fit",region:"all",light:"perturbed"})[spec[0]]);
 slices()
}
function search(){
 const m=data.memory,s=data.search;
 $("search").hidden=!s;
 if(!s)return;
 set("searchTitle",t("A* 每次搜索花多少时间？","How much does an A* search cost?"));
 set("searchNote",t("固定来自实际仿真航程的同一份代价图，轮换执行顺序，每次取三轮的中位数。参考路径已带部分 C 加速。新版把平面代价计算和稀疏开放集移到原生代码，逐次核对路径、代价与搜索结果。","Each search uses the same cost volume recorded in flight. Execution order alternates and each call uses the median of three repetitions. The reference already has C helpers. The updated path uses native planar sweeps and a sparse open set, with paths, costs and outcomes checked on each call."));
 const heading=[t("展开数","Expanded"),t("次数","Calls"),t("参考 P50","Ref P50"),t("原生 P50","Native P50"),t("原生 P95","Native P95"),t("总耗时比","Total ratio")];
 $("astar").innerHTML=rows(heading,[[t("全部","All"),s.all],["< 500",s.under_500],["≥ 500",s["500_plus"]]].filter(r=>r[1]).map(([name,d])=>line([name,d.calls,fmt(d.reference.p50_ms,2),fmt(d.native.p50_ms,2),fmt(d.native.p95_ms,2),fmt(d.aggregate_speedup,2)+"×"])));
 const x=fmt(m.python_peak.p95_bytes/1048576,2),y=fmt(m.native_peak.p95_bytes/1048576,2),z=pct(m.compression_saving,1);
 $("release").innerHTML="<p>"+t("表内耗时均为毫秒，总耗时比以参考版除以原生版。原生版实测快于参考版的有 ","Times in ms. The ratio divides reference by native totals. The native path was faster on ")+"<b>"+s.all.faster+"/"+s.all.calls+"</b>"+t(" 次。"," calls.")+"</p><p>"+
 t("另一次内存试验共测了 ","A separate memory audit measured ")+m.search_calls+t(" 次搜索，建好代价图后的额外分配峰值 P95 为 "," calls. P95 peak traced allocation beyond the prepared volume was ")+"<b>"+x+" → "+y+" MiB</b>"+t("。近细远粗的地图记录比全细格记录节省 ",". Coarser distant records reduced storage relative to fine-only records by ")+
 "<b>"+z+"</b>"+t("。这只计算地图记录。工作数组、推理库和显存另计。",". This comparison counts map records only. Scratch arrays, runtime and device allocations are separate.")+"</p>"
}
function init(){
 const values=Object.fromEntries(new URL(location.href).searchParams);
 document.documentElement.lang=zh?"zh-CN":"en";document.title=t("部署实验","Deployment lab")+" · BEV Flight";
 set("lang",zh?"English":"中文");$("lang").onclick=()=>{zh=!zh;init();sync()};
 $("home").href=$("article").href=site+(zh?"index.html":"en.html");
 $("flights").href=site+"districts.html?lang="+(zh?"zh":"en");$("github").href=repo;
 set("article",t("技术文章","Field notes"));set("flights",t("飞行日志","Flights"));
 set("title",data.preview?t("布局预览 · 非正式计时","Layout preview · provisional timings"):t("给感知模型一份计算预算","Choosing a compute budget"));
 set("intro",t("把模型放到相同的 75 个机位，测一次完整观测要多久。可以按文件大小、更新时间和进程内存筛选，看看哪些配置还保留了六类地物的识别能力。","Each configuration observes the same 75 poses. Filter by storage, update time and process memory to see how much of the six-class BEV segmentation accuracy survives."));
 const h=data.hardware;
 $("identity").innerHTML=esc(h.chip)+" · "+(h.memory?fmt(h.memory/1073741824,0)+" GiB":"")+"<br>"+esc(h.system)+" · "+entries.length+t(" 组实测"," profiles");
 $("filters").replaceChildren();specs.forEach(s=>selector("filters",s,()=>{sync();refresh()},values[s[0]]));
 set("axes",t("↑ BEV mIoU　 /　整次观测 P95 →","↑ BEV mIoU　 /　 Full update P95 →"));
 $("cloud").setAttribute("aria-label",t("按更新耗时和精度绘制的模型散点图，可在配置列表中选择","Update time versus accuracy. Use the profile selector for keyboard navigation."));
 set("hint",t("横轴为对数刻度，越靠左延迟越低。点击圆点查看记录，重叠时可重复点击。","Logarithmic time axis. Left is faster. Tap to inspect, or tap again to cycle overlapping points."));
 $("legend").innerHTML=Object.entries(palette).filter(([k])=>entries.some(r=>r.profile===k)).map(([k,c])=>'<span><i class="dot" style="background:'+c+'"></i>'+upper(k)+"</span>").join("");
 $("namePicker").replaceChildren();for(const r of entries)$("namePicker").add(new Option(r.key,r.key));$("namePicker").value=selected.key;
 $("namePicker").onchange=()=>select(entries.find(r=>r.key===$("namePicker").value));$("namePicker").setAttribute("aria-label",t("计时配置","Timing profile"));
 $("cut").innerHTML=t("<strong>FP8 的含义</strong>　MPS 卷积在本机拒绝了 E4M3FN 和 E5M2。这里的 FP8 将部分权重以 E4M3FN 保存，运行时转换。fit 版进一步拟合量化尺度。FP16 也要区分文件精度与执行精度。Core ML* 指请求该后端，节点可能回退到 CPU。","<strong>What FP8 measures</strong>　The MPS convolution probe rejected both E4M3FN and E5M2. FP8 stores eligible weights as E4M3FN with runtime casts. The fit variant also tunes the scale. FP16 storage and kernel precision can differ. Core ML* describes the requested provider. Nodes may fall back to CPU.");
 set("protocol",t("每个配置使用独立进程。每块预热 5 帧，再计三组五帧。整次含仿真渲染、测距、网络、投影和融合，不含加载、A* 和控制。橙色柱超过 P95。内存为该进程全程的驻留峰值。MPS 采样值与 RSS 可能重叠，不能相加。这里只比较本机的相对开销。","One process per configuration. Each tile gets five warm-up frames and three five-frame clips. Updates include rendering, ranging, network, projection and fusion. Loading, A* and control are excluded. Orange samples exceed P95. Process RSS and sampled MPS driver usage can overlap and should not be added. These timings are specific to this machine."));
 set("browse",t("展开全部配置与逐项计时","All configurations and timings")+"  ·  "+entries.length);
 set("frameTitle",t("同一格，多看几次有多大帮助？","What changes when we revisit a cell?"));
 set("frameNote",t("这一组换到 16 个街区，用 192 条不同长度和高度的片段录下 1,344 个机位。每种光照下，用相同的图像、姿态和测距比较单帧与多帧。可以按距离、飞行速度、起飞高度和区域检查差异。","A second study spans 1,344 poses in 192 varied clips across 16 tiles. At each light setting, both histories use identical images, poses and range measurements. Inspect changes by distance, speed, launch height or tile."));
 set("strataNote",t("每个片段都重置历史，起始帧和首次看到的格子也计入。分割按所选格次合并混淆矩阵，Brier 分数衡量六类概率与标签的平方误差，越小越好。道路和场地的参考标注并不完整。分组结果不能相加成新的独立样本。","History resets at every clip. First observations count. Segmentation pools the selected confusion matrices. Lower six-class Brier scores mean smaller squared probability errors. Road and field reference labels are incomplete. The slices overlap and must not be counted as independent samples."));
 const links=[[t("运行时记录","Runtime"),"deploy/runtime.json"],[t("按街区重采样","Tile resampling"),"fusion/transfer.json"],[t("精度探针","Precision probe"),"deploy/metal-capabilities.json"],["A*","search-timing.json"],[t("地图与内存","Map and memory"),"search-memory.json"]];
 $("sources").innerHTML=links.map(([l,k])=>'<a href="'+source+k+'">'+l+' ↗</a>').join("");
 sliceMenu(values);search();refresh()
}
init();new ResizeObserver(draw).observe($("cloud"));
})();
