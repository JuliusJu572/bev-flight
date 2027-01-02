"use strict";
function compareBend(pair){
  const board=el("bendTrack"),slider=el("bendTime"),play=el("bendPlay");
  const map=new Image(),ctx=board.getContext("2d");
  const paths=[pair.loop,pair.recovery],colours=["#ffb04e","#65ffcb"];
  const last=Math.max(...paths.map(p=>p.seconds));
  slider.max=last;
  let time=Number(slider.value),running=false,t0=0;
  const size=()=>Math.min(2,window.devicePixelRatio||1);
  function paint(){
    const w=board.clientWidth,h=board.clientHeight,r=size();
    board.width=w*r;board.height=h*r;ctx.scale(r,r);
    ctx.fillStyle="#244653";ctx.fillRect(0,0,w,h);
    // The ortho is north-up. Flight coordinates below are east and north.
    const px=x=>x*w/785,py=y=>(610-y)*h/415;
    if(map.naturalWidth)ctx.drawImage(map,0,.39*map.naturalHeight,.785*map.naturalWidth,.415*map.naturalHeight,0,0,w,h);
    ctx.fillStyle="#00182565";ctx.fillRect(0,0,w,h);
    ctx.lineCap="round";ctx.lineJoin="round";
    const dot=(p,color,radius)=>{
      ctx.fillStyle=color;ctx.strokeStyle="#0b2530";ctx.lineWidth=2;
      ctx.beginPath();ctx.arc(px(p[0]),py(p[1]),radius,0,Math.PI*2);ctx.fill();ctx.stroke();
    };
    paths.forEach((p,i)=>{
      const current=p.track.filter(v=>v[0]<=time);
      const [sec,x,y]=current.at(-1);
      ctx.beginPath();
      for(const v of current)ctx.lineTo(px(v[1]),py(v[2]));
      ctx.strokeStyle="#061b25b0";ctx.lineWidth=i?5:7;ctx.stroke();
      ctx.strokeStyle=colours[i];ctx.lineWidth=i?2.7:4.5;
      if(!i)ctx.setLineDash([7,4]);
      ctx.stroke();ctx.setLineDash([]);
      dot([x,y],colours[i],i?5:6.8);
      const left=Math.hypot(x-p.goal[0],y-p.goal[1]);
      el(i?"afterLeft":"beforeLeft").textContent=sec>=p.seconds?(p.status==="arrived"?say("已到达","Arrived"):say("超时","Timed out")):left.toFixed(0)+" m";
    });
    ctx.font="bold "+(w<460?11:14)+"px system-ui";
    for(const [p,txt] of [[pair.loop.start,say("起点","Start")],[pair.loop.goal,say("终点","Goal")]]){
      dot(p,"#ffffff",4.5);
      ctx.textAlign="center";ctx.lineWidth=4;ctx.strokeStyle="#0b2530";
      ctx.strokeText(txt,px(p[0]),py(p[1])-10);ctx.fillText(txt,px(p[0]),py(p[1])-10)
    }
    ctx.fillStyle="#ffffff";ctx.textAlign="right";ctx.font="11px system-ui";
    ctx.fillText("©swisstopo",w-8,h-8);
    el("bendSeconds").textContent=time.toFixed(0)+" s";
    slider.value=time;
  }
  const stop=()=>{running=false;play.textContent=say("播放","Play")};
  function tick(stamp){
    if(!running)return;
    time=Math.min(last,time+Math.min(.1,(stamp-t0)/1000)*6);
    t0=stamp;paint();
    if(time>=last)stop();else requestAnimationFrame(tick)
  }
  play.onclick=()=>{
    if(running)return stop();
    if(time>=last)time=0;
    running=true;play.textContent=say("暂停","Pause");t0=performance.now();requestAnimationFrame(tick)
  };
  for(const btn of document.querySelectorAll("[data-jump]"))btn.onclick=()=>{
    stop();time=btn.dataset.jump==="first"?pair.recovery.changes[0]:last;paint()
  };
  slider.oninput=()=>{stop();time=Number(slider.value);paint()};
  if("IntersectionObserver" in window)new IntersectionObserver(entries=>{
    if(!entries[0].isIntersecting)stop()
  }).observe(board);
  map.onload=paint;map.src="atlas/2679-1250/ortho.avif";
  window.addEventListener("resize",paint);paint()
}
if(window.RECORDS?.recovery)compareBend(window.RECORDS.recovery)
