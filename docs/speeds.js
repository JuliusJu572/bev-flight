"use strict";
const $=id=>document.getElementById(id), args=new URLSearchParams(location.search);
const S=window.SPEEDS, cases=Object.keys(S.items), speeds=[8,12,20];
const colors=["#60edbd","#ffbe6f","#bfa5ff"];
let chosen=Object.hasOwn(S.items,args.get("case"))?args.get("case"):"bend";
let cn=args.get("lang")!=="en", active=speeds.includes(+args.get("v"))?+args.get("v"):20;
let clock=0, last=0, playing=!matchMedia("(prefers-reduced-motion: reduce)").matches;
let photo=null, requested="", end=1, unit=0,field=0,mapBox=[0,0,1000];
const tr=(zh,en)=>cn?zh:en, get=()=>S.items[chosen], lang=()=>tr("zh","en"), title=r=>r.name[cn?0:1];
const name=group=>({road:tr("沿路","Road"),corridor:tr("沿河","River"),fixed:tr("定高绕障","Low altitude")})[group];
const types=()=>[tr("巡航","Cruise"),tr("快速","Rapid"),tr("高速","Fast")];
const marker=v=>speeds.indexOf(v), color=v=>colors[marker(v)];
const node=(tag,text)=>{const n=document.createElement(tag);if(text!=null)n.textContent=text;return n};
const pct=v=>(100*v).toFixed(1)+"%";
const fmt=(num,d=1)=>num.toFixed(d);
const signals=()=>[
 [tr("水平速度","Horizontal speed"),"m/s",0,22,4], [tr("前向速度","Forward speed"),"m/s",-4,22,4],
 [tr("横向速度","Lateral speed"),"m/s",-12,12,4], [tr("垂直速度","Vertical speed"),"m/s",-4,4,2],
 [tr("前向加速度","Forward acceleration"),"m/s²",-3,3,1.5],[tr("横向加速度","Lateral acceleration"),"m/s²",-3,3,1.5],[tr("垂直加速度","Vertical acceleration"),"m/s²",-3,3,1.5],
 [tr("前向加加速度","Forward jerk"),"m/s³",-4,4,2],[tr("横向加加速度","Lateral jerk"),"m/s³",-4,4,2],[tr("垂直加加速度","Vertical jerk"),"m/s³",-4,4,2],
 [tr("舒适度代价","Comfort cost"),tr("无量纲","unitless"),0,3,1]
 ];
const metrics=()=>[
 [tr("飞行时间","Elapsed time"),"s",r=>r.seconds,1],[tr("平均水平速度","Mean horizontal speed"),"m/s",r=>r.mean,1],
 [tr("巡航占比","Time near target"),"%",r=>100*r.share,1],[tr("累计转向","Total yaw"),"°",r=>r.yaw,0],
 [tr("重规划","Replans"),"",r=>r.events.length,0],[tr("舒适度代价","Comfort cost"),"RMS",r=>r.comfort,3],
 [tr("速度反复","Speed reversals"),"",r=>r.reversals,0]];
const raw=(tick,n)=>n===0?Math.hypot(tick[3],tick[4])/1000:tick[2+n]/1000;
function text(id,v){$(id).textContent=v}
function selector(id,options,n){const box=$(id);box.replaceChildren();options.forEach((o,k)=>box.add(new Option(o,String(k))));box.value=String(n)}
function renderLanguage(){
 document.documentElement.lang=tr("zh-CN","en");
 document.title=tr("巡航速度实验","Cruise study")+" · BEV Flight";
 text("lang",tr("EN","中文"));
 $("brand").href=$("article").href=tr("index.html","en.html");
 text("article",tr("技术博客","Article"));text("atlas",tr("航线图集","Atlas"));text("districts",tr("扩区实验","Districts"));
 $("districts").href="districts.html?lang="+lang();
 text("heading",tr("同一条航线，三档速度","One route, three cruise speeds"));
 text("intro",tr("起点、终点和初始状态相同。拖动时间轴，比较过弯减速、重规划和到达时间。","Identical endpoints and launch state. Scrub through the turn to compare braking, plan changes and arrival times."));
 text("all",tr("全部 12 条航线","All 12 routes"));
 text("status",tr("36 次配对飞行 · 12 次去掉沿路偏好的对照 · ","36 matched flights · 12 road controls · ")+S.profile+" / "+S.passed+" "+tr("条达标","passed"));
 text("method",tr("巡航占比统计去掉首尾各 4 秒后，水平速度在目标上下 0.75 m/s 内的时间。舒适度按机体三个方向统计速度误差、加速度与加加速度的归一化均方根，数值越低越平稳。它是工程代理指标。20 m/s 档依赖仿真的独立感知系统。","Time near target excludes the first and last four seconds and counts horizontal speeds within ±0.75 m/s. The comfort score is the RMS of a weighted, normalised combination of three-axis speed error, acceleration and jerk. This is an engineering proxy. The 20 m/s regime uses a simulated external sensor."));
 text("raw",tr("下载逐条数据 ↗","Read the trial CSV ↗"));
 $("cases").replaceChildren();
 for(const k of cases){const r=S.items[k];$("cases").add(new Option(name(r.group)+" · "+title(r),k))}
 $("cases").value=chosen;
 selector("signal",signals().map(a=>a[0]),unit);
 selector("metric",metrics().map(a=>a[0]+(a[1]?" / "+a[1]:"")),field);
 [["cases","选择航线","Choose route"],["signal","动力学曲线","Motion signal"],["metric","对比指标","Study metric"],["rate","回放倍速","Playback rate"],["map","仿真轨迹回放","Simulated trajectories"],["trace","同步记录","Playback telemetry"],["time","飞行时间","Flight time"]].forEach(([id,z,e])=>$(id).setAttribute("aria-label",tr(z,e)));
 text("cursorNote",tr("上沿短线标记选中档位的重规划时刻。指向曲线可定位。","Ticks at the top mark new plans for the selected speed. Select a point on the chart to seek."));
 text("mapnote",tr("实线为已飞轨迹，虚线为后续轨迹","Solid past · dashed future"));
}
function start(key,v,reset=false){
 chosen=key;active=v;
 const r=get(),langKey=lang();
 if(reset)clock=0;
 end=Math.max(...speeds.map(k=>r.runs[k].data.length-1));clock=Math.min(clock,end);
 $("time").max=end;$("cases").value=chosen;
 text("tile",r.tile+"   /   "+title(r));
 $("atlas").href="routes.html?case="+chosen+"&lang="+langKey;
 $("keys").replaceChildren();
 for(const k of speeds){
    const b=node("button");b.style.setProperty("--dot",color(k));b.dataset.v=k;
    b.setAttribute("aria-pressed",k===v);
    b.append(node("b",k+" m/s"),node("small",fmt(k*3.6)+" km/h"));
    b.onclick=()=>start(chosen,k);
    $("keys").append(b);
 }
 text("viewname",tr("机体遥测","Telemetry"));
 const all=speeds.flatMap(k=>r.runs[k].data);
 const xs=all.map(t=>t[0]/10),ys=all.map(t=>t[1]/10);
 mapBox=[Math.min(...xs),Math.min(...ys),Math.max(...xs),Math.max(...ys)];
 if(requested!==r.tile){
    requested=r.tile;photo=null;
    const img=new Image();img.onload=()=>{if(get().tile===r.tile){photo=img;paint()}};
    img.src="atlas/"+r.tile+"/ortho.avif"
 }
 const url="?"+new URLSearchParams({case:chosen,lang:langKey,v:active});
 history.replaceState(null,"",url);
 text("launch",tr("进入 "+active+" m/s 三维回放 ↗",active+" m/s · 3D replay ↗"));
 paintTable();matrix();paint()
}
function paintTable(){
 const q=get(),values=speeds.map(k=>q.runs[k]), focus=q.runs[active];
 const stats=$("stats");
 const th=node("tr");th.append(node("th",tr("本次飞行","Selected route")));
 speeds.forEach(k=>{const cell=node("th",k+" m/s");if(k===active)cell.className="chosen";th.append(cell)});
 const head=node("thead");head.append(th);
 const body=node("tbody");
 const add=(label,fn)=>{const line=node("tr");line.append(node("th",label));values.forEach((v,j)=>{
    const cell=node("td",fn(v));if(speeds[j]===active)cell.className="chosen";line.append(cell)
 });body.append(line)};
 add(tr("时间","Duration"),q=>fmt(q.seconds)+" s");
 add(tr("水平均速","Mean speed"),q=>fmt(q.mean)+" m/s");
 add(tr("峰值","Peak"),q=>fmt(q.peak)+" m/s");
 add(tr("巡航占比","Near target"),q=>pct(q.share));
 add(tr("重规划","Replans"),q=>String(q.events.length));
 add(tr("累计转向","Total yaw"),q=>Math.round(q.yaw)+"°");
 add(tr("舒适度代价","Comfort"),q=>fmt(q.comfort,3));
 if(q.group!=="fixed")add(tr("走廊内里程","Within 20 m"),q=>pct(q.corridor));
 if(q.group==="road")add(tr("关掉偏好后","Preference off"),q=>pct(q.without));
 stats.replaceChildren(head,body);
 const r=active*active/2.5;
 text("focus",types()[marker(active)]+"   /   "+active+" m/s   /   "+(focus.pass_task?tr("达标","PASS"):tr("未达标","MISS")));
 const compare=active===8?20:8;
 const delta=focus.seconds-q.runs[compare].seconds;
 const faster=delta<0;
 text("reading",tr("按 2.5 m/s² 的横向加速度上限，保持 "+active+" m/s 转弯至少需要 "+r.toFixed(1)+" 米半径。该航线实际均速为 "+fmt(focus.mean)+" m/s，比 "+compare+" m/s 档"+(faster?"少用":"多用")+" "+fmt(Math.abs(delta))+" 秒。",
 "At "+active+" m/s, a turn needs at least "+r.toFixed(1)+" m of radius under a 2.5 m/s² lateral limit. This run averaged "+fmt(focus.mean)+" m/s and took "+fmt(Math.abs(delta))+" s "+(faster?"less":"more")+" than the "+compare+" m/s run."));
}
function matrix(){
 const [label,u,metric,places]=metrics()[field];
 const vals=cases.flatMap(key=>speeds.map(v=>metric(S.items[key].runs[v])));
 const lo=Math.min(...vals),hi=Math.max(...vals);
 text("legend",tr("颜色越深，数值越大。点击一格切换航线和档位。","Darker cells indicate larger values. Choose a cell to load its flight."));
 const table=$("matrix");const header=node("thead"), row=node("tr");
 row.append(node("th",label+(u?" / "+u:"")));
 speeds.forEach(k=>{const h=node("th",k+" m/s");h.style.textAlign="center";row.append(h)});header.append(row);
 table.replaceChildren(header);
 const body=node("tbody");
 for(const key of cases){
    const q=S.items[key],line=node("tr");if(chosen===key)line.className="active";
    const first=node("th"), b=node("button",name(q.group)+" · "+title(q));
    b.className="pick"; b.onclick=()=>jump(key,active);first.append(b);line.append(first);
    for(const k of speeds){
       const n=metric(q.runs[k]),f=(n-lo)/Math.max(1e-7,hi-lo);
       const cell=node("td"), btn=node("button",n.toFixed(places));
       btn.setAttribute("aria-pressed",chosen===key&&active===k);
       btn.setAttribute("aria-label",title(q)+", "+k+" m/s, "+label+" "+n.toFixed(places)+" "+u);
       btn.style.setProperty("--shade","rgba(27,166,136,"+(.05+f*.48)+")");
       btn.onclick=()=>jump(key,k);cell.append(btn);line.append(cell)
    }
    body.append(line)
 }
 table.append(body);
}
function jump(key,k){start(key,k,true);$("viewport").scrollIntoView({block:"center",behavior:"instant"})}
function canvas(id){
 const c=$(id),width=c.clientWidth,height=c.clientHeight,d=Math.min(devicePixelRatio,2.5);
 if(c.width!==Math.round(width*d)||c.height!==Math.round(height*d)){c.width=Math.round(width*d);c.height=Math.round(height*d)}
 const ctx=c.getContext("2d");ctx.setTransform(d,0,0,d,0,0);ctx.clearRect(0,0,width,height);return [ctx,width,height]
}
function paintMap(){
 const [c,w,h]=canvas("map");
 const [west,south,east,north]=mapBox;
 const scale=Math.min((w-65)/(east-west+45),(h-98)/(north-south+45));
 const x0=w*.5-(west+east)*scale*.5,y0=h*.5+(south+north)*scale*.5;
 const x=p=>x0+p[0]*scale*.1,y=p=>y0-p[1]*scale*.1;
 if(photo){
    c.drawImage(photo,x0,y0-1000*scale,1000*scale,1000*scale);
    c.fillStyle="rgba(10,32,45,.39)";c.fillRect(0,0,w,h)
 }
 c.lineCap=c.lineJoin="round";
 const line=(points,from,to)=>{c.beginPath();for(let i=from;i<=to;i++)c.lineTo(x(points[i]),y(points[i]));c.stroke()};
 const order=speeds.filter(k=>k!==active).concat(active);
 for(const k of order){
    const r=get().runs[k],a=r.data,f=Math.min(Math.round(clock),a.length-1);
    c.strokeStyle=color(k);c.lineWidth=k===active?2.5:1.6;c.globalAlpha=k===active?.82:.45;
    c.setLineDash([4,5]);line(a,f,a.length-1);c.setLineDash([]);
    c.shadowColor="#081820";c.shadowBlur=3;c.lineWidth=k===active?3.6:2.4;c.globalAlpha=k===active?1:.82;line(a,0,f);c.shadowBlur=0;
    if(k===active)for(const i of r.events){
       const tick=a[i];c.beginPath();c.arc(x(tick),y(tick),3.7,0,Math.PI*2);
       c.lineWidth=1.6;c.fillStyle="#0b2834";c.fill();c.stroke()
    }
 }
 c.globalAlpha=1;
 const a=get().runs[active].data;
 for(const [p,txt] of [[a[0],tr("起","S")],[a.at(-1),tr("终","G")]]){
    c.fillStyle="#f8fffb";c.beginPath();c.arc(x(p),y(p),10,0,Math.PI*2);c.fill();
    c.fillStyle="#102c37";c.font="600 11px system-ui";c.textAlign="center";c.fillText(txt,x(p),y(p)+4)
 }
 for(const k of order){
    const r=get().runs[k],f=Math.round(clock);
    if(f>=r.data.length-1)continue;
    const p=r.data[f];c.save();c.translate(x(p),y(p));c.rotate(-p[2]/1000);
    c.scale(k===active?1:.82,k===active?1:.82);c.fillStyle=color(k);c.strokeStyle="#0a2430";c.lineWidth=1.7;
    c.beginPath();c.moveTo(13,0);c.lineTo(-9,-8);c.lineTo(-5,0);c.lineTo(-9,8);c.closePath();c.fill();c.stroke();c.restore()
 }
 const length=scale*100<108?100:50;
 c.strokeStyle="#fff";c.lineWidth=1.8;c.fillStyle="white";c.font="11px monospace";c.textAlign="right";
 c.beginPath();c.moveTo(w-18,39);c.lineTo(w-18-scale*length,39);c.stroke();c.fillText(length+" m",w-17,31)
}
let xBounds=[0,1];
function paintTrace(){
 const [c,w,h]=canvas("trace"),selected=get().runs[active];
 const [,suffix,min,max,step]=signals()[unit];let low=min,high=max;
 for(const r of Object.values(get().runs))for(const pt of r.data){const v=raw(pt,unit);if(v>high)high=step*Math.ceil(v/step);if(v<low)low=step*Math.floor(v/step)}
 const x=i=>34+i/end*(w-46),y=n=>h-25-(n-low)/(high-low)*(h-50);
 xBounds=[x(0),x(end)];
 c.font="11px ui-monospace, monospace";c.fillStyle="#bfd0d4";c.textAlign="right";
 c.fillText(suffix,Math.max(40,c.measureText(suffix).width+2),12);
 for(let j=low;j<=high;j+=step){
   c.strokeStyle=j===0?"#67808b":"#30505d";c.lineWidth=1;c.beginPath();c.moveTo(x(0),y(j));c.lineTo(x(end),y(j));c.stroke();
   c.fillText(String(j),x(0)-7,y(j)+4)
 }
 c.textAlign="center";const stride=Math.max(5,Math.ceil(end*65/w/50)*5);
 for(let i=0;i<=end;i+=stride*10)c.fillText(i/10+"s",x(i),h-6);
 c.fillStyle=color(active);for(const i of selected.events)c.fillRect(x(i)-1,9,2,9);
 for(const k of speeds){
   const r=get().runs[k];c.globalAlpha=k===active?1:.75;c.strokeStyle=color(k);c.lineWidth=k===active?2.5:1.7;
   c.beginPath();r.data.forEach((p,i)=>c.lineTo(x(i),y(raw(p,unit))));c.stroke()
 }
 c.globalAlpha=1;c.strokeStyle="#cde0eb";c.lineWidth=1;c.beginPath();c.moveTo(x(clock),16);c.lineTo(x(clock),h-22);c.stroke();
 $("readout").replaceChildren();
 for(const k of speeds){
    const r=get().runs[k],i=Math.round(clock);
    const item=node("span",k+" → "+(i>=r.data.length?tr("已到达","done"):raw(r.data[i],unit).toFixed(2)));
    item.style.color=color(k);$("readout").append(item);
    if(i>=r.data.length)continue;
    c.fillStyle=color(k);c.beginPath();c.arc(x(i),y(raw(r.data[i],unit)),3.7,0,Math.PI*2);c.fill()
 }
}
function paint(){
 paintMap();paintTrace();
 $("time").value=Math.round(clock);
 $("clock").textContent=(clock/10).toFixed(1)+" / "+(end/10).toFixed(1)+" s";
 $("play").textContent=playing?"Ⅱ":"▶";
 $("play").setAttribute("aria-label",playing?tr("暂停","Pause"):tr("播放","Play"));
 const at=Math.min(clock/10,Math.max(0,get().runs[active].seconds-.1));
 $("launch").href="demos/speed-"+chosen+".html?lang="+lang()+"&variant=v"+active+"&at="+at.toFixed(1)+"&view=seen";
}
function frame(t){
 if(playing&&last){
    clock+=Math.min(100,t-last)*.01*parseFloat($("rate").value);
    if(clock>=end){clock=end;playing=false}paint()
 }
 last=t;requestAnimationFrame(frame)
}
function seek(e){
 const x=e.clientX-$("trace").getBoundingClientRect().left;
 clock=end*Math.max(0,Math.min(1,(x-xBounds[0])/(xBounds[1]-xBounds[0])));playing=false;paint()
}
$("trace").onpointerdown=e=>{$("trace").setPointerCapture(e.pointerId);seek(e)};
$("trace").onpointermove=e=>{if(e.buttons===1)seek(e)};
$("play").onclick=()=>{if(clock>=end)clock=0;playing=!playing;paint()};
$("time").oninput=e=>{playing=false;clock=+e.target.value;paint()};
$("signal").onchange=e=>{unit=+e.target.value;paint()};
$("metric").onchange=e=>{field=+e.target.value;matrix()};
$("lang").onclick=()=>{cn=!cn;renderLanguage();start(chosen,active)};
$("cases").onchange=e=>start(e.target.value,active,true);
$("back").onclick=()=>start(cases[(cases.indexOf(chosen)+cases.length-1)%cases.length],active,true);
$("advance").onclick=()=>start(cases[(cases.indexOf(chosen)+1)%cases.length],active,true);
window.addEventListener("resize",paint);
renderLanguage();start(chosen,active);clock=end*.32;paint();requestAnimationFrame(frame);
