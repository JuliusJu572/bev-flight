"use strict";
const zh=document.documentElement.lang.startsWith("zh");
const say=(cn,en)=>zh?cn:en;
const el=id=>document.getElementById(id);
const make=(tag,txt,cls)=>{
  const node=document.createElement(tag);
  if(txt!==undefined)node.textContent=txt;
  if(cls)node.className=cls;
  return node;
};
const frame=el("replay"), choices=[], groups=new Map();
const index=window.GALLERY,lang=say("zh","en");
for(const [key,titles] of Object.entries(index.groups)){
  const tab=make("button",titles[zh?0:1]);
  const cases=Object.keys(index.items).filter(keyName=>index.items[keyName].group===key);
  tab.append(make("small"," "+cases.length));
  tab.onclick=()=>show(choices.find(b=>b.dataset.name===tab.dataset.last));
  tab.dataset.last=cases[0];
  groups.set(key,tab);
  el("groups").append(tab);
}
for(const [key,r] of Object.entries(index.items)){
  const btn=make("button",r.title[zh?0:1]);
  Object.assign(btn.dataset,{name:key,at:r.at,view:r.view,note:r.note[zh?0:1],feed:r.feed,group:r.group});
  choices.push(btn);el("choices").append(btn);
}
function centre(item){
  const box=item.parentElement;
  if(box.scrollWidth>box.clientWidth){
    const dx=item.getBoundingClientRect().left-box.getBoundingClientRect().left;
    if(dx<2||dx+item.offsetWidth>box.clientWidth-6)
      box.scrollLeft+=dx-(box.clientWidth-item.offsetWidth)/2;
  }
}
function show(button,custom){
  const {name,at,note,view,feed,group}=button.dataset;
  choices.forEach(n=>{
    n.hidden=n.dataset.group!==group;
    n.setAttribute("aria-pressed",String(n===button));
  });
  for(const [key,tab] of groups)tab.setAttribute("aria-pressed",String(group===key));
  groups.get(group).dataset.last=name;
  centre(groups.get(group));centre(button);
  el("routes").href="routes.html?lang="+lang+"&case="+name;
  el("plan").href="plan.html?lang="+lang+"&case="+name;
  el("mission").href="missions/"+name+".json";
  const r=index.items[name];
  el("readout").textContent=r.seconds===undefined?r.tile:
    (r.contact?say("接触","Contact"):r.passed?say("通过","Passed"):say("未通过","Miss"))+"  /  "+r.length_m.toFixed(0)+" m  /  "+r.seconds.toFixed(1)+" s  /  "+say("进入风险带 ","In band ")+r.band_s.toFixed(1)+" s";
  el("notes").textContent=note;
  const address="demos/"+name+".html?lang="+say("zh","en");
  frame.title=button.textContent;
  frame.dataset.demo=name+".html";
  el("pending").textContent=say("载入回放 · ","Loading · ")+frame.title;
  el("loading").hidden=false;
  frame.setAttribute("aria-busy","true");
  const timing="&at="+(custom??at)+"&view="+(custom!==undefined?"seen":view||"seen")+"&feed="+(feed||"pov")+(custom!==undefined?"&paused":"");
  frame.src=address+"&v=3&compact&embed&speed="+(r.search?2:4)+timing;
  el("full").href=address+timing;
  for(const a of document.querySelectorAll("a[data-translation]"))a.href=a.dataset.translation+"?demo="+name;
  try{history.replaceState(null,"","?demo="+name+location.hash)}catch{}
}
for(const btn of choices)btn.onclick=()=>show(btn);
window.addEventListener("message",ev=>{
  if(ev.source!==frame.contentWindow||(ev.origin!==location.origin&&location.protocol!=="file:")||!ev.data)return;
  if(ev.data.demo!==frame.dataset.demo)return;
  const height=ev.data.bevHeight;
  if(Number.isFinite(height)&&height>=200&&height<2400){
    frame.style.height=(height+3)+"px";
    el("loading").hidden=true;
    frame.setAttribute("aria-busy","false");
  }
});
const nameFromURL=new URLSearchParams(location.search).get("demo");
show(choices.find(b=>b.dataset.name===nameFromURL)||choices[0]);
for(const a of document.querySelectorAll("[data-case]"))a.onclick=e=>{
  if(e.metaKey||e.ctrlKey||e.shiftKey||e.altKey)return;
  const btn=choices.find(b=>b.dataset.name===a.dataset.case);
  if(btn){
    e.preventDefault();show(btn);el("lab").scrollIntoView({block:"start"});
  }
};
function band(){
  const d=Number(el("range").value)/10;
  const charge=.85*Math.max(1-d/5,0)**2;
  el("metres").textContent=d.toFixed(1)+" m";
  el("slice").style.setProperty("--spot",Math.max(0,d)/8*100+"%");
  el("plane").classList.toggle("hit",d<=0);
  el("surcharge").textContent=d<=0?say("发生接触，禁止通过","Contact. Blocked."):
    (d>=5?say("风险带外","Outside band"):say("带内可通行","Traversable in band"))+
    "  ·  +"+(charge*100).toFixed(3)+"%";
  el("bandResult").textContent=d<=0?say("机体碰到了障碍物，这一步不可执行。","The swept body touches the obstacle. This move cannot be executed."):
    say("若该项作用满 10 秒，额外代价为 "+(charge*10).toFixed(4)+" 秒等价量。","Over 10 seconds at this distance the term adds "+(charge*10).toFixed(4)+" seconds of cost.");
}
el("range").oninput=band;
for(const b of document.querySelectorAll("[data-d]"))b.onclick=()=>{el("range").value=b.dataset.d;band()};
band();

// Normalised response of a single footprint at distance d. Hard fences stay hard.
function graph(){
  const canvas=el("plot"),ctx=canvas.getContext("2d");
  const s=Number(el("scale").value),p=Number(el("prob").value)/100;
  const w=canvas.clientWidth,h=canvas.clientHeight,r=Math.min(2,devicePixelRatio||1);
  canvas.width=Math.round(w*r);canvas.height=Math.round(h*r);ctx.scale(r,r);
  const X=a=>34+(w-57)*a/60,Y=b=>h-26-(h-44)*b;
  el("value").textContent=s+" m";el("probValue").textContent=Math.round(p*100)+"%";
  ctx.font="12px ui-monospace,monospace";ctx.fillStyle="#c7dddc";ctx.textAlign="right";
  for(let i=0;i<=4;i++){
    const n=i*.25;ctx.strokeStyle="#29444c";ctx.lineWidth=1;
    ctx.beginPath();ctx.moveTo(X(0),Y(n));ctx.lineTo(X(60),Y(n));ctx.stroke();
    if(i%2===0)ctx.fillText(n.toFixed(1),X(0)-8,Y(n)+4);
  }
  ctx.textAlign="center";
  for(let i=0;i<=60;i+=w<400?20:10)ctx.fillText(i+" m",X(i),h-5);
  const values=[];
  for(const [fn,color] of [[u=>u>4?0:p*Math.exp(-u),"#ffb04e"],[u=>u>4?1:1-p*Math.exp(-u*u),"#62e9c0"]]){
    ctx.lineWidth=2.6;ctx.strokeStyle=color;ctx.beginPath();
    for(let i=0;i<=240;i++){
      const a=i/4,b=fn(a/s);
      if(i===0)ctx.moveTo(X(a),Y(b));else ctx.lineTo(X(a),Y(b));
    }
    ctx.stroke();const y=fn(10/s);
    ctx.fillStyle=color;ctx.beginPath();ctx.arc(X(10),Y(y),4,0,2*Math.PI);ctx.fill();
    values.push(y.toFixed(2));
  }
  el("sampleCost").textContent=say("距格边 10 m 时，建筑代价为 "+values[0]+"，沿河代价为 "+values[1]+"。","At 10 m from the edge, the building cost is "+values[0]+" and the river cost is "+values[1]+".");
}
el("scale").oninput=el("prob").oninput=graph;
window.addEventListener("resize",graph);graph();

function fusion(cell){
  const labels=say(["其他","建筑","树木","水体","道路","运动场"],["Other","Building","Tree","Water","Road","Sports"]);
  const colors=["#c2b897","#e19678","#79d591","#63bbef","#b8c5d6","#e6c664"];
  const tracks=labels.map((name,i)=>{
    const row=make("div",undefined,"probRow");
    const line=make("span"),bar=make("i"),percent=make("b");
    bar.style.background=colors[i];line.append(bar);
    row.append(make("span",name),line,percent);el("dist").append(row);
    return [bar,percent];
  });
  el("tile").textContent=cell.tile+"    /    "+cell.xy.join(", ")+" m";
  const tick=()=>{
    const f=cell.frames[+el("frames").value-1];
    el("frameN").textContent=f.n+" / 5";
    el("timeCell").textContent=f.t.toFixed(1)+" s";
    el("heightCell").textContent=f.z.toFixed(1)+" m";
    el("spreadCell").textContent=f.sigma.toFixed(2)+" m";
    el("costCell").textContent=f.soft_cost.toFixed(2);
    f.p.forEach((q,i)=>{
      tracks[i][0].style.width=(100*q)+"%";
      tracks[i][1].textContent=(100*q).toFixed(1)+"%";
    });
    el("seeCell").onclick=()=>{
      show(choices.find(b=>b.dataset.name==="river"),f.t);
      el("lab").scrollIntoView({block:"start"});
    };
  };
  el("frames").oninput=tick;tick();
  el("reference").textContent=say("地图弱标签为","The map gives a weak label of ")+labels[cell.classes.indexOf(cell.reference)]+say("，表面参考高度为 ",". Reference surface ")+cell.surface.toFixed(1)+" m"+say("。",".");
}
function trials(records){
  const names=say(
    {fixed:"固定高度",corridor:"沿河走廊",bend:"弯曲支流",roofs:"楼顶禁飞",closures:"多重禁区",relief:"大落差",patrol:"多点巡检",search:"视觉搜索",absent:"目标缺席",enclosed:"封闭院落"},
    {fixed:"Level",corridor:"River",bend:"Bends",roofs:"Roofs",closures:"Zones",relief:"Relief",patrol:"Patrol",search:"Visual search",absent:"No target",enclosed:"Enclosed"}
  );
  const launches=say({level:"平飞",rest:"静止起步",glare:"光照扰动"},{level:"Level",rest:"From rest",glare:"Perturbed"});
  const states=say({arrived:"到达并悬停",search_exhausted:"搜索结束，未确认",no_path:"无路可达",timeout:"超时",stopped:"停止"},{arrived:"Arrived and held",search_exhausted:"No lock",no_path:"No path",timeout:"Timeout",stopped:"Stopped"});
  const stacks={large:records,portable:records.alternatives.portable,lite:records.alternatives.lite};
  const labels={large:"Large",portable:"Portable",lite:"Lite"};
  const scales={time_in_band_s:" s",replans:"",speed_reversals:""};
  const all=Object.values(stacks).flatMap(s=>s.flights);
  const title=say(["模型","耗时","航程","巡航波动","速度反转"],["Model","Time","Length","Speed SD","Reversals"]);
  const stackButtons=Array.from(el("trialStack").querySelectorAll("button"));
  let current,chosen,active="large",bad;
  function compare(id){
    const host=el("matchedFlights");host.replaceChildren();
    for(const cell of title)host.append(make("span",cell));
    for(const [k,rows] of Object.entries(stacks)){
      const r=rows.flights.find(f=>f.case===id);
      const row=make("button",labels[k]+(rows.failed.includes(id)?" ×":""));
      row.setAttribute("aria-pressed",String(active===k));
      row.setAttribute("aria-label",say("查看 ","Inspect ")+labels[k]);
      row.onclick=()=>{draw(k);el("matchedFlights").querySelector('[aria-pressed="true"]').focus({preventScroll:true})};
      host.append(row);
      const cells=[r.time_s.toFixed(1)+" s",Math.round(r.distance_m)+" m",
        r.cruise_std_mps!=null?r.cruise_std_mps.toFixed(2)+" m/s":"—",
        r.cruise_std_mps!=null?String(r.speed_reversals):"—"];
      for(const label of cells)host.append(make("b",label,active===k?"highlight":""));
    }
  }
  function inspect(btn,r){
    if(current)current.setAttribute("aria-pressed","false");
    chosen=r.case;current=btn;btn.setAttribute("aria-pressed","true");
    compare(chosen);
    el("trialTitle").textContent=names[r.group]+"　·　"+r.case+"　/　"+r.tile;
    el("trialResult").textContent=(bad.has(r.case)?"×  ":"✓  ")+(states[r.status]||r.status);
    el("trialResult").classList.toggle("miss",bad.has(r.case));
    const stats=el("trialStats");stats.replaceChildren();
    const value=(label,n,k=1,unit="")=>{
      const block=make("div");
      block.append(make("span",label),make("b",n===null?"—":n.toFixed(k)+unit));stats.append(block);
    };
    value(say("飞行时间","Duration"),r.time_s,1," s");
    value(say("路径长度","Length"),r.distance_m,0," m");
    value(say("风险带内时间","In 5 m band"),r.time_in_band_s,1," s");
    value(say("重规划","Replans"),r.replans,0);
    value(say("峰值加速度","Peak accel."),r.peak_accel_mps2,2," m/s²");
    value(say("峰值 jerk","Peak jerk"),r.peak_jerk_mps3,2," m/s³");
    value(say("速度标准差","Cruise SD"),r.cruise_std_mps,2," m/s");
    if(r.group==="search")value(say("定位误差","Target error"),r.target_error_m??null,2," m");
    else if(r.group==="corridor"||r.group==="bend")value(say("近水里程","Near water"),100*r.within_20m_water,1,"%");
    else if(["closures","roofs","enclosed"].includes(r.group))value(say("直线穿禁区格数","Fence hits on chord"),r.fence_cells_on_chord,0);
    else value(say("高度差","Altitude span"),r.peak_z_m-r.min_z_m,1," m");
  }
  function draw(key){
    active=key;
    stackButtons.forEach(b=>b.setAttribute("aria-pressed",String(b.dataset.model===key)));
    const study=stacks[key],mode=el("trialColour").value,outcome=mode==="state";
    bad=new Set(study.failed);
    const max=outcome?0:Math.max(1,...all.map(r=>r[mode]||0));
    const legend=el("trialLegend");
    legend.replaceChildren();
    const passed=study.flights.filter(r=>!["absent","enclosed"].includes(r.group)&&!bad.has(r.case)).length;
    legend.append(make("b",labels[key]+" · "+passed+"/96"));
    if(outcome){
      legend.append(make("span",say("绿色为通过，× 为未通过","Green for pass, × for miss")));
    }else{
      legend.append(make("span","0"),make("i"),make("span",max.toFixed(mode==="time_in_band_s"?1:0)+scales[mode]));
    }
    el("trialRows").replaceChildren();
    let first,firstMiss,match;
    for(const [group,name] of Object.entries(names)){
    const rows=study.flights.filter(r=>r.group===group);
    const line=make("div",undefined,"trialRow");
    if(group==="absent")line.classList.add("controls");
    line.append(make("span",name));
    const wrap=make("div",undefined,"marks");
    for(const r of rows){
      const fail=bad.has(r.case);
      const launch=r.case.split("-").at(-1);
      const label=r.case+" · "+launches[launch]+" · "+(states[r.status]||r.status);
      const btn=make("button",fail?"×":r.case.split("-")[1],fail?"miss":"");
      let description=labels[key]+" · "+label+(fail?say(" · 未通过"," · miss"):"");
      if(!outcome){
        const amount=r[mode]||0;
        const level=amount/max;
        const colour=[232,244,239].map((n,i)=>Math.round(n+([18,95,88][i]-n)*level));
        if(!fail){btn.style.background="rgb("+colour.join(",")+")";btn.style.color=level>.55?"#fff":"#14312d";}
        description+=" · "+el("trialColour").selectedOptions[0].textContent+" "+amount+scales[mode];
      }
      btn.dataset.case=r.case;
      if(r.case===chosen)match=btn;
      btn.title=description;btn.setAttribute("aria-label",description);btn.setAttribute("aria-pressed","false");
      btn.onclick=()=>inspect(btn,r);wrap.append(btn);
      if(!first)first=btn;
      if(!firstMiss&&fail)firstMiss=btn;
    }
    line.append(wrap,make("b",rows.filter(r=>!bad.has(r.case)).length+"/"+rows.length));
    el("trialRows").append(line);
  }
    (match||firstMiss||first).click();
  }
  stackButtons.forEach(b=>{b.onclick=()=>draw(b.dataset.model)});
  el("trialColour").onchange=()=>draw(active);
  draw(active);
}
if(window.RECORDS){fusion(window.RECORDS.cell);trials(window.RECORDS)}
