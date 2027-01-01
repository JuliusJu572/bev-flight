"use strict";
const zh=document.documentElement.lang.startsWith("zh");
const select=id=>document.getElementById(id);
const frame=select("replay");
const cases=Array.from(document.querySelectorAll(".switch button"));
function show(button){
  cases.forEach(el=>el.setAttribute("aria-pressed",String(el===button)));
  const {name,at,note}=button.dataset;
  select("notes").textContent=note;
  const address="demos/"+name+".html?lang="+(zh?"zh":"en");
  frame.title=button.textContent;
  frame.dataset.demo=name+".html";
  select("pending").textContent=(zh?"正在载入 · ":"Loading · ")+frame.title;
  select("loading").hidden=false;
  frame.setAttribute("aria-busy","true");
  frame.src=address+"&v=1&compact&embed&at="+at+"&speed="+(name==="zurich"?2:4);
  select("full").href=address+"&at="+at;
  document.querySelectorAll("a[data-translation]").forEach(a=>a.href=a.dataset.translation+"?demo="+name);
}
for(const button of cases)button.addEventListener("click",()=>{
  show(button);
  try{history.replaceState(null,"","?demo="+button.dataset.name+"#lab")}catch{}
});
window.addEventListener("message",ev=>{
 if(ev.source!==frame.contentWindow||(ev.origin!==location.origin&&location.protocol!=="file:")||!ev.data)return;
 if(ev.data.demo!==frame.dataset.demo)return;
 const height=ev.data.bevHeight;
 if(Number.isFinite(height)&&height>=200&&height<2200){
   frame.style.height=(height+3)+"px";
   select("loading").hidden=true;
   frame.setAttribute("aria-busy","false");
 }
});
const activeCase=new URLSearchParams(location.search).get("demo");
show(cases.find(b=>b.dataset.name===activeCase)||cases[0]);

// The two plots use the same distance-to-square rule as mission.Rule.apply().
const control=select("scale");
function graph(){
 const canvas=select("plot"),c=canvas.getContext("2d"),scale=Number(control.value);
 const w=canvas.clientWidth,h=canvas.clientHeight,d=Math.min(2,devicePixelRatio||1);
 canvas.width=Math.round(w*d);canvas.height=Math.round(h*d);c.scale(d,d);
 const X=a=>29+(w-43)*a/55,Y=b=>h-26-(h-40)*b;
 select("value").textContent=scale+" m";
 c.font="11px ui-monospace, monospace";c.fillStyle="#bdd8d7";
 c.fillStyle="#e669504d";c.fillRect(X(0),Y(1),X(3)-X(0),Y(0)-Y(1));
 for(let i=0;i<=4;i++){
    const n=i*.25;c.strokeStyle="#27434b";c.beginPath();c.moveTo(28,Y(n));c.lineTo(w-13,Y(n));c.stroke();
    if(i%2===0){c.fillStyle="#c5d9df";c.fillText(String(n),4,Y(n)+3)}
 }
 for(let i=0;i<=50;i+=10)c.fillText(i+"m",X(i)-6,h-7);
 for(const [fn,color] of [[u=>Math.exp(-u),"#ffb04e"],[u=>1-Math.exp(-u*u),"#62e9c0"]]){
    c.lineWidth=2.7;c.strokeStyle=color;c.beginPath();
    for(let i=0;i<=220;i++){
      const a=i/4,b=fn(Math.max(a-3,0)/scale);
      if(i===0)c.moveTo(X(a),Y(b));else c.lineTo(X(a),Y(b))
    }
    c.stroke()
 }
}
control.oninput=graph;
window.addEventListener("resize",graph);
graph();
