// Standalone film renderer. Camera pixels and poses are held at the 1 Hz
// exposure rate. Only the orbit of the observer and the film clock interpolate.
const film = document.createElement("canvas");
film.width=1920;film.height=1080;
const screen=film.getContext("2d",{alpha:false});
const mint="#86e8c8", sky="#89cfea", contrast="#ffd671", coral="#ff9f82",paper="#f3f7f6", ash="#adc9ca";
const ui='-apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif';
const mono='ui-monospace, "SF Mono", Menlo, monospace';
function letters(x,y,message,size,ink,weight=500,family=ui,align="left",space=0) {
  screen.fillStyle=ink;
  screen.font=weight+" "+size+"px "+family;
  screen.letterSpacing=space+"px";
  screen.textAlign=align;
  screen.fillText(message,x,y);
}
function box(x,y,w,h,r,color) {
  screen.beginPath();
  screen.roundRect(x,y,w,h,r);
  screen.fillStyle=color;
  screen.fill();
}
function pad(n){return String(n).padStart(2,"0")}
function timeCode(t){return pad(Math.floor(t/60))+":"+pad(Math.floor(t)%60)}
function view(id,x,tag,label,degrees,color) {
  const source=$(id);
  letters(x,202,tag,20,color,650,mono);
  letters(x+50,202,label,26,paper,600);
  letters(x+562,202,degrees,19,ash,600,mono,"right");
  const y=223;
  screen.save();
  screen.beginPath();screen.roundRect(x,y,562,562,12);screen.clip();
  screen.drawImage(source,x,y,562,562);
  screen.restore();
}
function filmFrame(c,shot,part,progress,frameNo) {
  const focus=document.getElementById("world");
  Object.assign(focus.style,{width:"562px",height:"562px",maxWidth:"none",position:"fixed",left:"0",top:"0"});
  if(focus.clientWidth!==562||focus.clientHeight!==562)throw new Error("unexpected 3D viewport "+[focus.clientWidth,focus.clientHeight]);
  az=.54+.43*part;tilt=.55+.055*Math.sin(Math.PI*part);
  jump(frameNo);
  const f=seq.frames[index],last=index===seq.frames.length-1;
  const color=last&&c.error?coral:mint;
  const gradient=screen.createLinearGradient(0,0,1840,1120);
  gradient.addColorStop(0,"#123642");gradient.addColorStop(.8,"#0b222f");
  screen.fillStyle=gradient;screen.fillRect(0,0,1920,1080);
  letters(72,58,"BEV FLIGHT   /   ZÜRICH",22,mint,650,mono,"left",1.9);
  letters(72,132,c.zh,56,paper,700,ui,"left",-1);
  const x2=72+screen.measureText(c.zh).width+34;
  letters(x2,129,c.en,34,ash,500);
  letters(1848,58,"SIMULATION     •     ©swisstopo",20,ash,550,mono,"right");
  letters(1848,127,pad(shot+1)+"   /   06",31,contrast,650,mono,"right");
  box(72,156,1776,1,0,"#33515c");
  view("front",72,"01","前视   Front","−12°",mint);
  view("down",679,"02","下视   Down","−90°",mint);
  view("world",1286,"03","预测高度图   BEV","5 m   /   5 frames",mint);
  const sources=[...new Set(f.observations.map(o=>o.word).filter(Boolean))];
  const detected=sources.length>0;
  const count=f.observations.length;
  const sample=detected?"YOLO  /  "+sources.join("  ·  "):count?"语义与深度    Dense cues":"未采用    No vote";
  letters(72,839,timeCode(f.t)+"    "+f.votes+" / "+seq.frames.at(-1).votes+" 机位  POSES",24,paper,600,mono);
  letters(679,839,sample,24,detected?mint:ash,600);
  letters(1286,839,"FRD   "+f.body.map(n=>n.toFixed(1)).join("   ")+" m",24,contrast,650,mono);
  box(72,879,1776,1,0,"#385763");
  box(72,915,7,82,3,color);
  letters(100,947,c.noteZh,32,paper,600);
  letters(100,992,c.noteEn,25,ash,500);
  const badge=last?c.end:"观察中    Observing";
  screen.font="600 23px "+ui;
  const bWidth=screen.measureText(badge).width+58;
  box(1848-bWidth,926,bWidth,57,28,color);
  letters(1848-bWidth/2,963,badge,23,"#0c2a32",650,ui,"center");
  box(72,1042,1776,4,2,"#39555e");box(72,1042,1776*progress,4,2,mint);
  return film.toDataURL("image/jpeg",.955).split(",")[1];
}
