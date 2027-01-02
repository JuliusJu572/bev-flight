(() => {
'use strict';
const $=id=>document.getElementById(id);
const opts=new URLSearchParams(location.search), en=opts.get('lang')==='en';
const t=(zh,eng)=>en?eng:zh;
const data=window.targetProbe, select=$('survey');
const names=t(['红土网球场','跑道体育场','无网球场 · 运动场','无网球场 · 老城','无体育场 · 河道'],
  ['Clay courts','Track stadium','No courts · grass','No courts · city','No stadium · river']);
const labels=t(['红土网球场','带跑道的体育场','足球场','学校','建筑群','城市街道','树木','河流','停车场','施工现场','草地'],data.tags);
const boxLabels=t(['网球场','红土网球场','多片网球场','跑道','田径场','体育场','椭圆跑道','足球场','足球场','树木','河流','建筑'],data.words);
const page=t('index.html','en.html');
if(en){
 document.title='Finding a visual target · BEV Flight';
 document.documentElement.lang='en';
 const v={
  article:'Article',collect:'Pixels',lang:'中文',title:'Can a name give us a location?',
  lead:'Compare the same nadir image at 20 equally spaced positions on each of five surveys. Choose a survey with no target and see how the models interpret a patch of grass.',
  routeLabel:'Survey',cropLabel:'Show CLIP centre crop',drawLabel:'Show boxes',
  which:'CLIP · image and text',relative:'Scores compare 11 phrases for the central square crop. A high score alone gives no coordinates.',
  threshold:'Raw candidates from 12 text prompts at a permissive 0.02 threshold. Every box comes from the detector.',
  play:'Play',from:'Start',to:'End of survey',scope:'What the probe measures',
  detail:'These are 100 fixed camera poses on development tiles. Some views show only part of the venue. There are no hand-drawn boxes or per-frame target labels. Counts along a survey cannot establish precision or recall.',
  raw:'Inspect the logs ↗',ground:'How a flight confirms the target',
  explain:'An optional search ranks text, then checks the outline of court banks or an oval track. It projects sparse depths into the map and requires three agreeing sightings from distinct poses. The main benchmark uses the shape detector separately.',
  replay:'Watch the primary replay ↗',credit:'Development views · Simulation · Maps and imagery ©swisstopo',source:'Probe code ↗'
 };
 Object.entries(v).forEach(([key,value])=>$(key).textContent=value);
}
$('home').href=page;$('article').href=page+'#control';$('collect').href='collect.html?lang='+t('zh','en');
data.keys.forEach((k,i)=>select.add(new Option(names[i],k)));
select.value=data.keys.includes(opts.get('survey'))?opts.get('survey'):'zurich';
const canvas=$('image'),ctx=canvas.getContext('2d');
const buttons=[], sheets={};
let run=null;
const initialFrame=()=>({zurich:14,stadium:11,negative:13,missing:8,empty:10})[select.value];
let frame=initialFrame();
if(opts.has('frame')&&/^(?:[0-9]|1[0-9])$/.test(opts.get('frame')))frame=Number(opts.get('frame'));
const row=(k,i)=>data.rows[k+'-'+String(i).padStart(2,'0')];
const targetIndex=()=>['stadium','empty'].includes(select.value)?1:0;
function stop(){
 if(run)clearInterval(run);
 run=null;
 $('play').textContent=t('播放','Play');
}
function draw(){
 const id=select.value,pic=sheets[id], info=row(id,frame);
 if(!pic||!pic.complete||!pic.naturalWidth)return;
 ctx.drawImage(pic,(frame%4)*384,Math.floor(frame/4)*256,384,256,0,0,768,512);
 if($('crop').checked){
   ctx.fillStyle='rgba(7,25,35,.39)';
   ctx.fillRect(0,0,128,512);ctx.fillRect(640,0,128,512);
   ctx.strokeStyle='#c6ffe8';ctx.lineWidth=2;ctx.setLineDash([12,8]);
   ctx.beginPath();ctx.moveTo(128,0);ctx.lineTo(128,512);ctx.moveTo(640,0);ctx.lineTo(640,512);ctx.stroke();ctx.setLineDash([]);
 }
 if($('draw').checked)for(const [id,score,x1,y1,x2,y2] of info.boxes){
   ctx.lineWidth=3;ctx.strokeStyle='#ffd785';ctx.strokeRect(2*x1,2*y1,2*(x2-x1),2*(y2-y1));
   const txt=boxLabels[id]+' '+score.toFixed(3);
   ctx.font='600 18px system-ui';const w=ctx.measureText(txt).width+18;
   const x=Math.min(768-w,x1*2),y=Math.max(0,y1*2-32);
   ctx.fillStyle='#ffda8d';ctx.fillRect(x,y,w,30);ctx.fillStyle='#0a2934';ctx.fillText(txt,x+9,y+21);
 }
}
function show(){
 const id=select.value,r=row(id,frame),k=targetIndex();
 const order=r.p.map((s,i)=>i).sort((a,b)=>r.p[b]-r.p[a]);
 $('rank').textContent=labels[order[0]];$('bars').replaceChildren();
 const visible=order.slice(0,3);
 if(!visible.includes(k))visible[2]=k;
 for(const i of visible){
   const line=document.createElement('div');line.className='score';
   const name=document.createElement('span');name.textContent=labels[i];
   const value=document.createElement('b');value.textContent=(r.p[i]*100).toFixed(1)+'%';
   const track=document.createElement('i'),bar=document.createElement('u');
   bar.style.width=(100*r.p[i])+'%';if(i===k)bar.style.background='#6df4c6';
   track.append(bar);line.append(name,value,track);$('bars').append(line);
 }
 $('position').textContent=r.xyz.map(n=>n.toFixed(1)).join(' , ')+' m';
 $('frame').textContent=(frame+1)+' / 20';
 const n=r.boxes.filter(b=>b[0]<7).length;
 $('boxLabel').textContent=t('球场与跑道 '+n+' 框，其他 '+(r.boxes.length-n)+' 框',
   n+' court or track boxes · '+(r.boxes.length-n)+' other');
 const num=data.summary[id][k?'stadium_top':'clay_top'];
 $('hint').textContent=t('每根柱代表「'+labels[k]+'」的相对分数。它在这 20 帧中有 '+num+' 帧排第一。',
   'Bars show the score for “'+labels[k]+'”. It ranks first in '+num+' of 20 views.');
 $('lang').href='?lang='+t('en','zh')+'&survey='+id+'&frame='+frame;
 $('replay').href=page+'?demo='+id+'#lab';
 buttons.forEach((el,j)=>{
  const val=row(id,j).p[k];
  el.firstElementChild.style.height=Math.max(3,val*100)+'%';
  el.setAttribute('aria-pressed',String(frame===j));
  el.title=el.ariaLabel=t('第 '+(j+1)+' 帧','Frame '+(j+1))+' · '+(val*100).toFixed(2)+'%';
 });
 if(!sheets[id]){
   ctx.clearRect(0,0,768,512);
   const image=new Image();
   sheets[id]=image;
   image.onload=()=>{if(select.value===id)draw();};
   image.onerror=()=>{if(select.value===id)$('position').textContent=t('图像未载入','Could not load image');};
   image.src='targets/'+id+'.jpg';
 } else draw();
}
for(let i=0;i<20;i++){
 const button=document.createElement('button');button.append(document.createElement('i'));
 button.onclick=()=>{stop();frame=i;show();};
 button.onkeydown=e=>{
  if(['ArrowLeft','ArrowRight'].includes(e.key)){
   stop();frame=Math.max(0,Math.min(19,i+(e.key==='ArrowRight'?1:-1)));show();buttons[frame].focus();e.preventDefault();
  }
 };
 $('progress').append(button);buttons.push(button);
}
$('progress').setAttribute('aria-label',t('按采样点查看','Inspect frame'));
$('crop').onchange=draw;$('draw').onchange=draw;
$('play').onclick=()=>{
 if(run){stop();return;}
 if(frame===19)frame=0;
 show();$('play').textContent=t('暂停','Pause');
 run=setInterval(()=>{frame++;show();if(frame===19)stop();},520);
};
document.addEventListener('visibilitychange',()=>{if(document.hidden)stop();});
select.onchange=()=>{stop();frame=initialFrame();show();};show();
})();
