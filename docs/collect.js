(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const q = new URLSearchParams(location.search);
  const en = q.get('lang') === 'en';
  const t = (zh,english) => en ? english : zh;
  const page = en ? 'en.html' : 'index.html';
  if (en) {
    document.documentElement.lang = 'en';
    document.title = 'One pixel on the map · BEV Flight';
    const labels = {
      title:'One pixel on the map', article:'Article', supplement:'Extra flights', routes:'Routes', lang:'中文',
      lead:'Pick a roof, a tree or a patch of road and find its 5 m cell. All three panels show one camera at the same moment. Depth and class labels come from the simulator for supervision.',
      tTile:'Tile', tCam:'Camera', tColor:'Input RGB', tDepth:'Depth', tLabel:'Weak labels',
      tPixel:'Pixel', tClass:'Class', tDepthM:'Depth', tCell:'5 m cell', dScale:'Bright near',
      tMap:'Reprojection', unit:'Local · m', play:'Play', code:'Collection code ↗',
      hint:'Click or use the arrow keys. The white dot is the camera. A green ray points to the chosen surface. Sky has no valid depth.',
      zip:'Download the five-camera samples ↗', how:'One flight, three clips',
      story:'Portable flew once on each of the 19 training tiles. We saved three frames near launch, five around a heading change and seven near the end, from five cameras each. Time jumps between clips. This collection example was recorded after the evaluation model was frozen.',
      math:'Which distance do we use?',
      why:'A depth sample measures distance along the optical axis. Scale the pixel ray by this depth, rotate into the map frame and add the camera origin. This preview rounds to centimetres. The archive preserves float values. The dense targets shown here are kept separate from sparse observations in flight.',
      credit:'Training areas · Simulation · Maps and imagery ©swisstopo'
    };
    Object.entries(labels).forEach(([k,v]) => $(k).textContent=v);
  }
  $('article').href=page+'#perception';
  $('home').href=page;
  $('supplement').href='sorties.html?lang='+t('zh','en');
  $('routes').href='routes.html?lang='+t('zh','en');
  const cameras=t(['前视','下视','左视','后视','右视'],['Front','Nadir','Left','Rear','Right']);
  const classes=t(['其他','建筑','树冠','水体','道路','运动场','天空 / 无返回'],
                  ['Other','Building','Tree','Water','Road','Field','No hit']);
  const colors=['#738888','#eb936c','#50ba7f','#48b0fc','#d3d0b8','#f7d54a','#263d50'];
  const clips=t(['起步 · 3 帧','中段 · 5 帧','末段 · 7 帧'],['Start · 3','Middle · 5','End · 7']);
  const tiles=window.sampleTiles||[];
  const filter=(n,max) => Math.min(max,Math.max(0,Number.isFinite(n)?n:0));
  const get=(id,fallback,max) => q.has(id)?filter(Math.round(Number(q.get(id))),max):fallback;
  const views=['rgb','depth','label'];
  const sprite=document.createElement('canvas');
  const ctx=sprite.getContext('2d',{willReadFrequently:true});
  sprite.width=960; sprite.height=960;
  const map=$('map').getContext('2d');
  let u=get('u',48,95),v=get('v',41,63), state=null, paper=null, buf=null;
  let timer=null, version=0, task=null;
  function img(src) {
    return new Promise((ok,fail) => {
      const value=new Image();
      value.onload=()=>ok(value);
      value.onerror=fail;
      value.src=src;
    });
  }
  function stop(){
    if(timer) clearInterval(timer);
    timer=null;
    $('play').textContent=t('播放','Play');
  }
  function syncLink(){
    const p=new URLSearchParams({lang:t('en','zh'),tile:$('tile').value,cam:$('cam').value,
      frame:$('time').value,u:String(u),v:String(v)});
    $('lang').href='?'+p.toString();
  }
  function failed(){
    stop();
    $('notice').textContent=t('无法载入这块街区，请检查 samples 文件夹或网络。','Cannot open this tile. Check the samples folder or network.');
    $('status').textContent='—';
  }
  async function load(){
    stop();
    const requested=++version;
    $('notice').textContent='';
    $('status').textContent=t('载入相机片段…','Loading camera clips…');
    $('play').disabled=true;
    state=null;buf=null;
    map.clearRect(0,0,530,530);
    for(const k of views) $(k).getContext('2d').clearRect(0,0,96,64);
    for(const k of ['meta','tag','pixel','dist','projection','cell']) $(k).textContent='—';
    if(task)task.remove();
    const id=$('tile').value;
    if(!tiles.includes(id)||!/^\d{4}-\d{4}$/.test(id)) { failed();return; }
    window.receiveSamples=async data=>{
      if(data.tile!==id || requested!==version)return;
      try{
        const [sheet,photo]=await Promise.all([img(data.pixels),img(data.photo)]);
        if(requested!==version)return;
        if(sheet.width!==960||sheet.height!==960||data.poses.length!==15)throw new Error('bad sheet');
        ctx.drawImage(sheet,0,0);
        paper=photo;
        state=data.poses;
        $('play').disabled=false;
        render();
      }catch(err){if(requested===version)failed();}
    };
    task=document.createElement('script');
    task.src='samples/'+id+'.js';
    task.onerror=()=>{if(requested===version)failed();};
    document.head.append(task);
  }
  const palette=colors.map(hex=>[1,3,5].map(j=>parseInt(hex.slice(j,j+2),16)));
  function render(){
    if(!state)return;
    const f=Number($('time').value),c=Number($('cam').value);
    const p=state[f];
    const pixelX=192*c,pixelY=64*f;
    $('rgb').getContext('2d').drawImage(sprite,pixelX,pixelY,96,64,0,0,96,64);
    buf=ctx.getImageData(pixelX+96,pixelY,96,64).data;
    const a=new ImageData(96,64),b=new ImageData(96,64);
    for(let i=0;i<buf.length;i+=4){
      const d=(buf[i]*256+buf[i+1])/100;
      const k=1-Math.log1p(d/25)/Math.log(11);
      const rgb=d?[18+216*k*k,42+202*k,64+138*Math.sin(k*2.3)]:[13,29,44];
      a.data.set(rgb,i);b.data.set(palette[buf[i+2]],i);
      a.data[i+3]=255;b.data[i+3]=255;
    }
    $('depth').getContext('2d').putImageData(a,0,0);
    $('label').getContext('2d').putImageData(b,0,0);
    $('meta').textContent='T + '+p.t.toFixed(1)+' s  ·  AGL '+p.agl.toFixed(1)+' m  ·  '+p.speed.toFixed(1)+' m/s';
    $('status').textContent= t('片段 ','Clip ')+(p.clip+1)+' / 3   ·   '+t('第 ','Frame ')+(p.frame+1)+' / '+[3,5,7][p.clip]+
      t(' 帧   ·   ','   ·   ')+p.hits.toLocaleString(en?'en-US':'zh-CN')+t(' 个测高格',' range cells');
    [...$('clips').children].forEach((b,i)=>b.setAttribute('aria-pressed',String(i===p.clip)));
    probe();
  }
  function point(x,y,r,fill,stroke){
    map.beginPath();map.arc(x,y,r,0,Math.PI*2);
    map.fillStyle=fill;map.fill();map.lineWidth=2;map.strokeStyle=stroke;map.stroke();
  }
  function probe(){
    syncLink();
    if(!buf)return;
    const p=state[Number($('time').value)];
    const [r,du,dv]=p.rays[Number($('cam').value)];
    const at=(96*v+u)*4,d=(buf[at]*256+buf[at+1])/100;
    const xyz=p.xyz.map((n,j)=>n+(r[j]+du[j]*u+dv[j]*v)*d);
    const hit=d>0&&xyz.slice(0,2).every(n=>n>=0&&n<1000);
    const cells=xyz.slice(0,2).map(n=>Math.floor(n/5));
    document.querySelectorAll('.mark').forEach(marker=>{
      marker.style.left=(100*(u+.5)/96)+'%';
      marker.style.top=(100*(v+.5)/64)+'%';
    });
    $('pixel').textContent=u+' , '+v;
    $('dist').textContent=d?d.toFixed(2)+' m':'—';
    $('tag').textContent=classes[buf[at+2]];
    $('cell').textContent=hit?cells.join(' , '):'—';
    $('projection').textContent=d?xyz.map(n=>n.toFixed(1)).join(' , '):t('无深度返回','No depth return');
    map.drawImage(paper,0,0,530,530);
    map.fillStyle='#0c212851';map.fillRect(0,0,530,530);
    const x=p.xyz[0]*.53,y=530-p.xyz[1]*.53;
    for(const pose of state) point(pose.xyz[0]*.53,530-pose.xyz[1]*.53,2.6,'#f5f3c9','#19353cbb');
    if(hit){
      const a=xyz[0]*.53,b=530-xyz[1]*.53;
      map.beginPath();map.moveTo(x,y);map.lineTo(a,b);
      map.lineWidth=7;map.strokeStyle='#052e38dc';map.stroke();
      map.lineWidth=3;map.strokeStyle='#54ffd1';map.stroke();
      point(a,b,12,'#00b68e33','#72ffd1');
      map.fillStyle='#72ffd1';map.fillRect(cells[0]*2.65,530-(cells[1]+1)*2.65,2.65,2.65);
    }
    point(x,y,7,'#fff','#112830');
    map.lineWidth=3;map.strokeStyle='white';map.beginPath();
    map.moveTo(25,501);map.lineTo(78,501);map.stroke();
    map.font='18px system-ui';map.fillStyle='white';map.fillText('100 m',23,493);
  }
  for(const id of views){
    const canvas=$(id);
    canvas.setAttribute('aria-label',$(id==='rgb'?'tColor':id==='depth'?'tDepth':'tLabel').textContent);
    const move=e=>{
      const b=canvas.getBoundingClientRect();
      u=filter(Math.floor(96*(e.clientX-b.left)/b.width),95);
      v=filter(Math.floor(64*(e.clientY-b.top)/b.height),63);
      probe();
    };
    canvas.addEventListener('pointerdown',move);
    canvas.addEventListener('pointermove',e=>{if(e.buttons===1)move(e);});
    canvas.addEventListener('keydown',e=>{
      const delta={ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,-1],ArrowDown:[0,1]}[e.key];
      if(delta){e.preventDefault();u=filter(u+delta[0],95);v=filter(v+delta[1],63);probe();}
    });
  }
  classes.forEach((label,i)=>{
    const a=document.createElement('span'),b=document.createElement('i');
    b.style.backgroundColor=colors[i];a.append(b,label);$('legend').append(a);
  });
  tiles.forEach(id=>$('tile').add(new Option(id,id)));
  cameras.forEach((name,i)=>$('cam').add(new Option(name,i)));
  clips.forEach((txt,i)=>{
    const b=document.createElement('button');
    b.textContent=txt;b.onclick=()=>{stop();$('time').value=[0,3,8][i];render();};
    $('clips').append(b);
  });
  $('tile').onchange=load;
  $('cam').onchange=render;
  $('time').oninput=()=>{stop();render();};
  $('play').onclick=()=>{
    if(timer){stop();return;}
    if(Number($('time').value)===14){$('time').value=0;render();}
    $('play').textContent=t('暂停','Pause');
    timer=setInterval(()=>{
      const f=Number($('time').value)+1;
      $('time').value=Math.min(14,f);
      render();
      if(f>=14)stop();
    },660);
  };
  document.addEventListener('visibilitychange',()=>{if(document.hidden)stop();});
  if(tiles.includes(q.get('tile')))$('tile').value=q.get('tile');
  $('cam').value=get('cam',0,4);$('time').value=get('frame',4,14);
  $('time').setAttribute('aria-label',t('帧','Frame'));
  load();
})();
