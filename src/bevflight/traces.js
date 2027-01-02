// Time-aligned engineering traces. Use the recorded plant derivatives.
let traceMode="cruising";
const traceColours=["#00705b","#9050a6","#c46038"];
function telemetryControls(){
 segments("traceTabs",["cruising","yawTrace","velocity","acceleration","jerk","effort"],traceMode,k=>{
   traceMode=k;telemetryControls();plotTrace()
 });
 $("telemetry").setAttribute("aria-label",label(traceMode));
}
function plotTrace(){
 if(!$("telemetry").clientWidth)return;
 const {ctx:c,w,h}=prepare($("telemetry")),m=run.metrics,yData=run.dynamics;
 const x0=38,x1=w-16,y0=8,y1=h-25;
 const series=[],units={yawTrace:"°",velocity:"m/s",acceleration:"m/s²",jerk:"m/s³",cruising:"m/s",effort:""};
 const field=traceMode==="effort"?r=>r.dynamics.map(t=>t[9]):r=>r.dynamics.map(t=>Math.hypot(t[0],t[1]));
 const cruise=traceMode==="cruising";
 let horizon=end;
 if(traceMode==="yawTrace"){
   let h=0;
   const values=run.ticks.map((a,i)=>{
     if(i){const delta=a[4]-run.ticks[i-1][4];h+=Math.atan2(Math.sin(delta),Math.cos(delta))*180/Math.PI}
     return h
   });
   series.push({name:pick("Yaw from start","相对初始航向"),r:run,v:values,c:traceColours[0]})
 }else if(cruise||traceMode==="effort"){
   series.push({name:run.id==="main"?label(traceMode):label(run.id),r:run,v:field(run),c:traceColours[0]});
   for(const other of DATA.runs){
     if(other===run)continue;
     series.push({name:label(other.id),r:other,v:field(other),c:traceColours[series.length%3]});horizon=Math.max(horizon,other.ticks.at(-1)[0])
   }
 }else{
   const col={velocity:0,acceleration:3,jerk:6}[traceMode];
   for(let k=0;k<3;k++)series.push({name:pick(["Forward","Left","Up"][k],["前向","左向","垂向"][k]),r:run,v:yData.map(t=>t[col+k]),c:traceColours[k]})
 }
 const all=series.flatMap(s=>s.v);
 const high=Math.max(cruise?m.cruise_target_mps:1,all.reduce((v,p)=>Math.max(v,p),0))*1.06;
 const low=Math.min(0,all.reduce((v,p)=>Math.min(v,p),0))*1.06;
 const x=t=>x0+t/(horizon||1)*(x1-x0);
 const y=v=>y1-(v-low)/(high-low)*(y1-y0);
 if(cruise){
   const upper=y(Math.min(high,m.cruise_target_mps+.75)),lower=y(Math.max(low,m.cruise_target_mps-.75));
   c.fillStyle="#e3f3eb";c.fillRect(x0,upper,x1-x0,lower-upper);
   path(c,[[x0,y(m.cruise_target_mps)],[x1,y(m.cruise_target_mps)]],"#77bfa6",1.25,[5,4])
 }
 for(let i=0;i<=3;i++){
   const value=low+(high-low)*i/3;
   path(c,[[x0,y(value)],[x1,y(value)]],"#d5dfe280",1);
   type(c,format(value),x0-7,y(value)+3,"#647680","right",10)
 }
 if(low<0)path(c,[[x0,y(0)],[x1,y(0)]],"#bdced1",1.2);
 const steps=Math.max(2,Math.floor(w/95));
 for(let i=0;i<=steps;i++){
    const t=horizon*i/steps;
    type(c,t.toFixed(0)+"s",x(t),h-5,"#5d747b","center",10)
 }
 for(const e of run.events.slice(1))path(c,[[x(e.time),y0],[x(e.time),y1]],"#95aaac83",.9,[2,3]);
 const legend=$("legend");
 for(let k=series.length-1;k>=0;k--){
   const s=series[k];
   const points=s.v.map((v,i)=>[x(s.r.ticks[i][0]),y(v)]);
   path(c,points,s.c,k?1.35:1.9,(k===1&&series.length===2)?[4,3]:[]);
   let entry=legend.children[k];
   if(!entry){while(legend.children.length<=k)legend.append(document.createElement("span"));entry=legend.children[k]}
   const idx=Math.round(clock/(s.r.ticks[1]?.[0]||1));
   entry.style.color=s.c;entry.textContent=s.name+"  "+(s.v[idx]==null?"—":format(s.v[idx],2))+" "+units[traceMode];
   if(s.v[idx]!=null)disk(c,x(clock),y(s.v[idx]),3.9,s.c,"white",1.4)
 }
 while(legend.children.length>series.length)legend.lastChild.remove();
 path(c,[[x(clock),y0-3],[x(clock),y1+3]],"#172c36",1.1);
 if(traceMode==="yawTrace"){
    const turn=series[0].v.reduce((s,v,i,a)=>s+(i?Math.abs(v-a[i-1]):0),0);
    txt("traceSummary",pick("Total turn ","累计转角 ")+format(turn,0)+"° · "+pick("Replans ","重规划 ")+m.replans)
 }else txt("traceSummary",cruise?pick("Target ","目标 ")+format(m.cruise_target_mps)+" m/s · "+pick("In band ","巡航带内 ")+(m.cruise_share==null?"—":format(m.cruise_share*100)+"%")+" · "+pick("Reversals ","反转 ")+m.speed_reversals:
    pick("Comfort proxy · RMS ","舒适度代价 · RMS ")+format(m.comfort_rms,3)+"  /  P95 "+format(m.comfort_p95,3));
 $("telemetry").onclick=ev=>seek((ev.offsetX-x0)*horizon/(x1-x0));
}
