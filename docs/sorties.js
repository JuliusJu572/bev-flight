(() => {
  'use strict';
  const D = window.SORTIES, $ = id => document.getElementById(id);
  const offline = document.documentElement.dataset.offline === 'yes';
  const base = offline ? 'https://juliusju572.github.io/bev-flight/' : '';
  const gh = 'https://github.com/JuliusJu572/bev-flight';
  const archives = gh + '/releases/download/v0.2.0/';
  const keys = Object.keys(D.pairs), arms = ['random','targeted'];
  const colours = ['#9aa7a8','#ff8454','#53cf86','#3cb8ff','#e4d6ff','#ffcf42'];
  const q = new URLSearchParams(location.search);
  let en = q.get('lang') === 'en';
  const t = (zh, english) => en ? english : zh;
  const sum = a => a.reduce((s,x)=>s+x,0);
  const n = i => i.toLocaleString('en-US');
  const pct = m => m === null ? '—' : (100*m).toFixed(2) + '%';
  const pp = m => (m>0?'+':'')+m.toFixed(2);
  const classes = () => t(['其他','建筑','树冠','水体','道路','运动场'],
                            ['Other','Building','Tree','Water','Road','Sports field']);
  const names = () => t(['随机补飞','按缺失类别补飞'],['Random routes','Targeted routes']);
  const choice = (id,arr,idx) => {
    $(id).innerHTML=arr.map((tag,k)=>`<option value="${k}">${tag}</option>`).join('');
    $(id).selectedIndex=idx;
  };
  const group = (id,arr,idx,action) => {
    $(id).innerHTML=arr.map((tag,k)=>`<button type="button" aria-pressed="${k===idx}">${tag}</button>`).join('');
    [...$(id).children].forEach((b,k)=>b.onclick=()=>action(k));
  };
  const active = (id,idx) => [...$(id).children].forEach((b,k)=>b.setAttribute('aria-pressed',String(idx===k)));
  let site=Math.max(keys.indexOf(q.get('tile')),0), mode=0, full=0, light=1, score=0;
  let tick = null;
  const tile=new Image();
  function stop(){
    clearInterval(tick); tick=null;
    $('play').textContent=t('▶ 播放','▶ Play');
  }
  function go(i){
    site=(i+keys.length)%keys.length;
    $('region').selectedIndex=site;
    const item=D.pairs[keys[site]];
    tile.onload=()=>{ if(item===D.pairs[keys[site]]) update(); };
    tile.src=item.photo;
    update();
  }
  function totals() {
    const col = [D.initial,...arms.map(key=>D.extra[key])];
    $('result').innerHTML=arms.map((key,i)=>`<div><b>${n(D.extra[key][5])}</b><span>${names()[i]}${t(' · 运动场观测',' · field returns')}</span></div>`).join('');
    $('facts').textContent=t('16 条原航线 + 6 对补飞','16 base routes + 6 pairs');
    $('thead').innerHTML='<tr>'+[t('类别','Class'),t('初始训练','Base fit'),...names(),t('定向补采占比','% of targeted')].map(x=>`<th scope="col">${x}</th>`).join('')+'</tr>';
    $('breakdown').innerHTML=classes().concat(t('合计','Total')).map((s,i)=>{
      const dot=i<6?`<i style="background:${colours[i]}"></i>`:'';
      const counts=col.map(v=>i===6?sum(v):v[i]);
      return `<tr class="${i===5?'hit':i===6?'total':''}"><th scope="row"><span>${dot}${s}</span></th>`+
        counts.map(c=>`<td>${n(c)}</td>`).join('')+`<td>${pct(counts[2]/sum(col[2]))}</td></tr>`;
    }).join('');
  }
  function transfer(){
    const ev=D.eval;
    if(!ev) return;
    $('test').hidden=false;
    const names=t(['Lite · 冻结参考','原航线','原航线 + 光照增强','增强 + 随机补飞','增强 + 定向补飞'],
                  ['Lite · frozen','Base routes','Base + lighting','Aug. + random','Aug. + targeted']);
    const cond=light?'perturbed':'clean';
    const pair=ev.paired.targeted_minus_random[cond];
    active('conditions',light);
    $('bars').innerHTML=['lite','original','augmented','random','targeted'].map((label,i)=>{
      const stats=ev.stats[label][cond];
      const value=score===0?stats.miou:stats.iou[score-1];
      return `<div class="bar"><span>${names[i]}</span><div><i style="width:${100*value}%"></i></div><b>${pct(value)}</b></div>`;
    }).join('');
    const range=pair.tile_resampling_pp.map(pp).join(' … ');
    const delta=pp(pair.delta_pp);
    const effects=ev.stats.targeted[cond].iou.map((x,i)=>x===null||ev.stats.random[cond].iou[i]===null?null:100*(x-ev.stats.random[cond].iou[i]));
    const dir=score&&effects[score-1]!==null?t(classes()[score-1]+' IoU 相差 '+pp(effects[score-1])+' 个百分点。',classes()[score-1]+' IoU changes by '+pp(effects[score-1])+' pp. '):'';
    $('insight').textContent=dir+t(
      `在当前光照下，定向补飞减随机补飞的六类 mIoU 差值为 ${delta} 个百分点。按街区配对重采样 4,096 次，中央 95% 的差值为 ${range} 个百分点。这个范围只描述这批地图。`,
      `Targeted minus random under this lighting is ${delta} pp in six-class mIoU. The middle 95% of 4,096 paired tile resamples spans ${range} pp. This describes variability within this panel only.`);
  }
  function labels(){
    document.documentElement.lang=t('zh-CN','en');
    document.title=t('自动补采','Autonomous collection')+' · BEV Flight';
    const link=t('index.html','en.html');
    $('home').href=$('story').href=base+link;
    $('lab').href=base+'collect.html?lang='+t('zh','en');
    $('compare').href=base+'trials.html?lang='+t('zh','en');
    const labels={
      story:t('博客','Article'),lab:t('逐像素标注','Pixels'),compare:t('模型对飞','Trials'),lang:t('EN','中文'),
      heading:t('同样飞六趟，能补上缺失的类别吗？','Six more flights. Which routes help?'),
      intro:t('首批训练航线里，运动场一次也没出现。我们在苏黎世的同六块街区各飞两次，一次随机选线，一次让航线穿过运动场集中的区域。拖动下方滑块，对比两组相机实际看到的内容。',
              'The first training routes missed every sports field. We flew two routes over each of six Zürich tiles, one at random and one near a cluster of fields. Scrub to compare what the cameras saw.'),
      site:t('街区','Tile'),view:t('范围','View'),
      how:t('两个画面按样本序号对齐，各自显示实际仿真时刻。每次取起步 3 帧、中段 5 帧和末段 7 帧，片段之间有跳时。绿色轨迹来自控制器记录，黄色格子是飞行结束后赋给可见测量的弱标签。角落里是模型收到的前视和下视原图。',
            'Samples align by index. Each panel shows its own simulation clock. There are gaps between the three clips of 3, 5 and 7 frames. The mint path comes from the controller log. Yellow cells are weak labels assigned to visible returns after flight. The two insets are the actual RGB inputs.'),
      label1:t('01  /  数据覆盖','01  /  COVERAGE'),
      exposure:t('采得多，也可能漏掉整类','More observations can still miss a class'),
      scope:t('按每帧可见的 5 米格计数。同一格跨帧会重复出现。中间两列各有 90 个新增姿态，只列新增量。最初的 3 个校准街区全程保留，不参与补飞或训练。',
              'Count visible 5 m cells at each pose. The same cell can recur. The two additional sets each contain 90 poses and exclude the base counts. Three calibration tiles stay out of fitting and collection.'),
      label2:t('02  /  地理迁移','02  /  GEOGRAPHIC TRANSFER'),
      results:t('换到另外 16 块街区再看一次','How does it transfer to 16 other tiles?'),
      held:t('冻结双阶段 Lite 感知，在其五帧融合结果上训练小型语义修正网络。四个版本和冻结参考都使用同一批 1,344 个相机姿态，每个姿态分别测试原始图像和光照噪声扰动。这里衡量可见格的识别效果，任务完成率单独评估。',
             'Freeze both Lite stages and train a small semantic correction network on top of five-frame fusion. The four fits and frozen reference see the same 1,344 poses, each rendered clean and with light changes and noise. This measures visible-cell accuracy. Flight completion is evaluated separately.'),
      target:t('指标','Measure'),title:t('如何选线，如何防止标签泄漏？','How were routes selected and labels kept separate?'),
      credit:t('苏黎世仿真 · 地图和影像 ©swisstopo','Zürich simulation · Maps and imagery ©swisstopo'),
      code:t('源代码 ↗','Source code ↗')
    };
    Object.entries(labels).forEach(([id,text])=>$(id).textContent=text);
    const facts=[
      t('训练区的地图只在离线选点时提供类别。定向组统计每个 105 米见方邻域内的运动场格子数量，优先从密度高的位置取航线中点。对照组从可用位置随机抽取。两条航线的方向、长度、目标离地高、速度设定和随机种子配对，真实地形及可见格数会不同。',
        'The targeted design ranks midpoints by field coverage in 105 m squares on training maps. The control samples feasible midpoints at random. Direction, route length, nominal height above terrain, speed and noise seed match within each pair. Local terrain and visibility can differ.'),
      t('控制器只接收起终点和飞行条件。回放用留存的相机画面和测距值核对输入指纹，然后才给观测格赋标签。图上显示的正射影像只用于定位展示。采样的相机输入按无损格式打包，保留原始像素分辨率。',
        'The controller receives endpoints and flight settings. RGB and range data are checked against the input fingerprints before assigning weak labels. The aerial photo here is a visual reference. Camera tiles preserve their original pixels losslessly.'),
      t('运动场类别来自地图的近似标注。自动仿真可以减少手工飞行和逐帧描图的工作，仍要检查地图覆盖、时间差和少数类误标。这里演示如何利用已有训练地图补采，不能据此推断陌生城市里也会找到目标。',
        'Sports fields have approximate map labels. Automatic simulation reduces manual piloting and annotation. It still needs checks for coverage, acquisition dates and label errors. This experiment uses known training maps and cannot establish target discovery in an unfamiliar city.')
    ];
    $('explain').innerHTML=facts.map(x=>'<p>'+x+'</p>').join('');
    $('links').innerHTML=[
      [archives+'bev-flight-autoflight-19.zip',t('首批 19 条航线','Original 19 flights')],
      [archives+'bev-flight-autoflight-extra.zip',t('12 条补采航线','12 additional flights')],
      [gh+'/blob/v0.2.0/tools/collect_tail.py',t('选线与采集代码','Collection code')],
      [gh+'/blob/v0.2.0/reports/sorties/recovery.json',t('逐次记录','Flight log')],
      ...(D.eval?[[gh+'/blob/v0.2.0/reports/sorties/transfer.json',t('评估原始结果','Evaluation data')]]:[])
    ].map(([url,title])=>`<a href="${url}">${title} ↗</a>`).join('');
    choice('region',keys,site);
    choice('framing',t(['航线附近','完整街区'],['Around route','Full tile']),full);
    choice('score',['mIoU',...classes().map(k=>k+' IoU')],score);
    group('conditions',t(['原图','曝光与噪声'],['Clean','Light + noise']),light,i=>{light=i;transfer();});
    group('modes',t(['运动场','全部标签','仅底图'],['Fields','All labels','Photo']),mode,i=>{mode=i;update();});
    group('cuts',t(['起步 · 3','中段 · 5','末段 · 7'],['Start · 3','Middle · 5','End · 7']),0,
      i=>{stop();$('sample').value=[0,3,8][i];update();});
    document.querySelector('.cards').innerHTML=arms.map((key,i)=>`
      <div class="card"><div class="row"><h3>${names()[i]}<span id="meta${i}"></span></h3>
      <div class="cell"><div id="hits${i}"></div><small>${t('本帧运动场格','field cells now')}</small></div></div>
      <div class="capture"><canvas id="map${i}" aria-label="${names()[i]}"></canvas>
        <div id="time${i}" class="floater"></div>
        <div class="frames" id="inset${i}"><img alt="${t('模型输入','Model inputs')}" id="rgb${i}">
        <span>${t('前视','Front')}</span><span>${t('下视','Nadir')}</span></div>
      </div></div>`).join('');
    totals();transfer();stop();go(site);
  }
  function paint(i,r,f){
    const cv=$('map'+i),ctx=cv.getContext('2d');
    const w=cv.clientWidth,h=cv.clientHeight;
    if(!w || !h || !tile.complete || tile.naturalWidth<1) return;
    const dpr=Math.min(devicePixelRatio||1,2);
    cv.width=Math.round(w*dpr); cv.height=Math.round(h*dpr);
    ctx.scale(dpr,dpr);
    const [left,bottom,width]=r.crop;
    const extent=full?1000:width;
    const scale=full?Math.min(w,h)/extent:Math.min(w/extent,h/490);
    function offset(c,pixels){
      const a=(pixels-1000*scale)/2;
      return a>=0?a:Math.min(0,Math.max(2*a,pixels/2-c*scale));
    }
    const x0=offset(full?500:left+width/2,w);
    const y0=offset(full?500:1000-bottom-width/2,h);
    const xy=([x,y])=>[x0+x*scale,y0+(1000-y)*scale];
    const coverage=1000*scale;
    ctx.fillStyle='#0b2330'; ctx.fillRect(0,0,w,h);
    ctx.drawImage(tile,x0,y0,coverage,coverage);
    if(mode!==2){
      ctx.fillStyle='rgba(3,23,36,.36)';ctx.fillRect(x0,y0,coverage,coverage);
      const mask=atob(f.mask);
      for(let j=0;j<mask.length;j+=4){
        const [x,y]=xy([5*mask.charCodeAt(j),5*(1+mask.charCodeAt(j+1))]);
        const len=mask.charCodeAt(j+2),cls=mask.charCodeAt(j+3);
        ctx.fillStyle=cls===5?'#ffcf42e8':mode===1?colours[cls]+'b5':'#ddfeff54';
        ctx.fillRect(x,y,5*len*scale,5*scale);
      }
    }
    const route=r.track.map(xy);
    const [gx,gy]=xy(r.goal),[fx,fy]=xy([f.x,f.y]);
    const split=Math.min(route.length-1,Math.round(f.time));
    const track=(points,colour,thickness,dash=[])=>{
      ctx.lineCap='round';ctx.lineJoin='round';ctx.setLineDash(dash);ctx.lineWidth=thickness;
      ctx.strokeStyle=colour;ctx.beginPath();
      points.forEach(([x,y],j)=>j===0?ctx.moveTo(x,y):ctx.lineTo(x,y));
      ctx.stroke();ctx.setLineDash([]);
    };
    const rest=[[fx,fy],...route.slice(split+1),[gx,gy]];
    track(rest,'#0d223aae',4,[5,6]);track(rest,'#faeecf',1.8,[5,6]);
    const path=[...route.slice(0,split),[fx,fy]];
    track(path,'#072638',5);track(path,'#67efc0',2.7);
    function dot(x,y,radius,fill){
      ctx.beginPath();ctx.arc(x,y,radius,0,2*Math.PI);ctx.fillStyle=fill;ctx.fill();
      ctx.lineWidth=1.8;ctx.strokeStyle='#102d38';ctx.stroke();
    }
    dot(...route[0],4,'#67efc0');dot(gx,gy,6,'#fff');dot(gx,gy,2,'#102d38');
    ctx.save();ctx.translate(fx,fy);ctx.rotate(-f.yaw);
    ctx.lineWidth=2;ctx.strokeStyle='#0c2738';ctx.fillStyle='#67efc0';
    ctx.beginPath();ctx.moveTo(13,0);ctx.lineTo(-9,-8);ctx.lineTo(-5,0);ctx.lineTo(-9,8);ctx.closePath();
    ctx.fill();ctx.stroke();ctx.restore();
    // Keep the cameras away from the active part of the track.
    const inset=$('inset'+i);
    const margin=w<450?7:12;
    const side=fx>w*0.57 && fy>h*0.55?'left':'right';
    inset.style.left=side==='left'?margin+'px':'auto';
    inset.style.right=side==='right'?margin+'px':'auto';
    const a=side==='right'?14:w-14-100*scale;
    const bar=[[a,h-20],[a,h-15],[a+100*scale,h-15],[a+100*scale,h-20]];
    ctx.fillStyle='rgba(6,28,39,.81)';ctx.fillRect(a-5,h-39,100*scale+10,30);
    track(bar,'#fff',1.6);
    ctx.fillStyle='#fff';ctx.font='11px system-ui';ctx.textAlign='center';
    ctx.fillText('100 m',a+50*scale,h-24);
    cv.dataset.pose=String(f.time);
  }
  function update(){
    const k=Number($('sample').value),p=D.pairs[keys[site]];
    active('modes',mode);active('cuts',k<3?0:k<8?1:2);
    $('stamp').textContent=String(k+1).padStart(2,'0')+' / 15';
    const entries=[
      [t('已飞','Flown'),'#67efc0','line'],
      [t('后续记录','Later track'),'#faeecf','line'],
      ...(mode===1?classes().map((c,i)=>[c,colours[i]]):mode===0?
        [[t('可见格','Visible cells'),'#a7c3cb'],[classes()[5],colours[5]]]:[])
    ];
    $('legend').innerHTML=entries.map(([name,c,cls])=>`<span><i class="${cls||''}" style="background:${c}"></i>${name}</span>`).join('');
    arms.forEach((key,i)=>{
      const r=p[key],f=r.frames[k];
      $('hits'+i).textContent=n(f.counts[5]);
      $('meta'+i).textContent=`${r.speed} m/s · ${t('中点离地','Mid AGL')} ${r.agl.toFixed(1)} m`;
      $('time'+i).textContent='T + '+f.time.toFixed(1)+' s';
      $('rgb'+i).src=f.rgb;
      paint(i,r,f);
    });
  }
  $('region').onchange=e=>{stop(); go(e.target.selectedIndex);};
  $('prev').onclick=()=>{stop();go(site-1);};
  $('next').onclick=()=>{stop();go(site+1);};
  $('framing').onchange=e=>{full=e.target.selectedIndex;update();};
  $('score').onchange=e=>{score=e.target.selectedIndex;transfer();};
  $('sample').oninput=()=>{stop();update();};
  $('lang').onclick=()=>{en=!en;labels();};
  $('play').onclick=()=>{
    if(tick) return stop();
    $('play').textContent=t('Ⅱ 暂停','Ⅱ Pause');
    if(Number($('sample').value)===14){$('sample').value=0;update();}
    tick=setInterval(()=>{
      const v=Number($('sample').value);
      if(v===14) return stop();
      $('sample').value=v+1;update();
    },720);
  };
  window.addEventListener('resize',update);
  document.addEventListener('visibilitychange',()=>{ if(document.hidden) stop(); });
  labels();
})();
