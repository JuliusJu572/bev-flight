// A small solid-column renderer. The camera basis matches vision.camera.rig.
// 3D is a diagnostic truth view; RGB and labels are the saved observation frames.
const vertexSource=`
attribute vec3 world;
attribute vec3 norm;
attribute float material;
attribute vec3 colour;
uniform vec3 eye;
uniform vec3 rightAxis;
uniform vec3 downAxis;
uniform vec3 forwardAxis;
varying vec3 pos,normal,albedo;
varying float kind,dist;
void main(){
  vec3 p=world-eye;
  float z=dot(forwardAxis,p);
  gl_Position=vec4(.83909963*dot(rightAxis,p),-1.25864945*dot(downAxis,p),1.0006*z-.22,z);
  pos=world;normal=norm;albedo=colour;kind=material;dist=z;
}`;
const fragmentSource=`
precision highp float;
varying vec3 pos,normal,albedo;
varying float kind,dist;
uniform float tick;
uniform float usePhoto;
uniform vec4 footprint;
uniform sampler2D orthophoto;
uniform float cell;
float hash(vec2 p){return fract(sin(dot(p,vec2(12.9898,78.233)))*43758.5453);}
void main(){
   vec3 c=albedo;
   float shade=.73+.32*dot(normal,normalize(vec3(-.35,.45,1.)));
   vec2 p=pos.xy;
   float farFade=1.-smoothstep(30.,130.,dist);
   float grain=hash(floor(p*.6));
   if(usePhoto>.5){
      vec2 uv=(p-footprint.xy)/footprint.zw;
      c=texture2D(orthophoto,vec2(uv.x,1.-uv.y)).rgb;
      float vertical=1.-smoothstep(.13,.45,normal.z);
      float foliage=smoothstep(.0,.07,c.g-.5*(c.r+c.b));
      vec3 wall=mix(vec3(.53,.51,.48),c,.43);
      float uWall=abs(normal.x)>abs(normal.y)?p.y:p.x;
      vec2 pane=fract(vec2(uWall/3.45,pos.z/3.25));
      float windows=step(.19,pane.x)*step(pane.x,.81)*step(.24,pane.y)*step(pane.y,.8);
      wall=mix(wall,vec3(.16,.235,.255),.42*windows);
      c=mix(c,wall,vertical*(1.-foliage)*.86);
      shade=.87+.23*dot(normal,normalize(vec3(-.32,.38,1.)));
   }else if(kind>1.5&&kind<2.5){
      float wave=sin(p.x*1.6+sin(p.y*.8+tick*.7)+tick*.9)*sin(p.y*3.+tick);
      c+=vec3(.08,.16,.15)*smoothstep(.58,1.,wave)*farFade;
      c+=vec3(.04,.11,.13)*(1.-farFade);
   }else if((kind>3.5&&kind<4.5)||(kind>13.5&&kind<15.5)){
      if(normal.z<.5){
         float u=abs(normal.x)>.5?pos.y:pos.x;
         vec2 frame=fract(vec2(u/3.7,pos.z/3.4));
         float windowMask=step(.15,frame.x)*step(frame.x,.85)*step(.16,frame.y)*step(frame.y,.78);
         vec3 glass=mix(vec3(.16,.28,.35),vec3(.45,.61,.65),hash(floor(vec2(u/3.7,pos.z/3.4))));
         c=mix(c,glass,windowMask*(.35+.65*farFade));
      }else{
         vec2 f=abs(fract((p+vec2(.5*cell))/cell)-.5);
         c*=1.-.16*step(.474,max(f.x,f.y))*farFade;
      }
   }else if(kind>.5&&kind<1.5){
      c+=.048*(grain-.5)*farFade;
   }else{
      c+=vec3(.05,.08,.04)*(grain-.45)*farFade;
      c+=vec3(.045,.035,.018)*sin(.27*p.x)*cos(.37*p.y);
   }
   float fog=1.-exp(-(usePhoto>.5?.0012:.0042)*max(dist,0.));
   gl_FragColor=vec4(mix(c*shade,vec3(.74,.84,.88),fog),1.);
}`;
const materialRGB=["9a9e99","596879","207ca8","388358","d6ad91","80ad6b","a68770","767983","c4b363","99aeb0","464859","b8ad9d","798e98","599463","ccb9aa","ba705f","e4ce99","7c96ac"].map(hex=>[0,2,4].map(j=>parseInt(hex.slice(j,j+2),16)/255));
function buildMesh(r){
  const g=r.grid,z=r.truth.top,vertices=[],d=.5*g.cell;
  function quad(a,b,c,e,n,k){
    const rgb=materialRGB[k];
    for(const p of [a,b,c,a,c,e])vertices.push(...p,...n,k,...rgb)
  }
  for(let i=0;i<z.length;i++){
    const x=i%g.width,y=Math.floor(i/g.width),cx=g.x0+x*g.cell,cy=g.y0+y*g.cell;
    const h=z[i],k=r.truth.labels[i];
    const q=[[cx-d,cy-d,h],[cx+d,cy-d,h],[cx+d,cy+d,h],[cx-d,cy+d,h]];
    quad(...q,[0,0,1],k);
    [[0,-1],[1,0],[0,1],[-1,0]].forEach(([dx,dy],j)=>{
      const u=x+dx,v=y+dy;
      if(u<0||v<0||u>=g.width||v>=g.height)return;
      const h0=z[v*g.width+u];if(h0>=h-.001)return;
      const a=q[j],b=q[(j+1)%4];
      quad(a,b,[b[0],b[1],h0],[a[0],a[1],h0],[dx,dy,0],k);
    });
  }
  return Float32Array.from(vertices)
}
function makeRenderer(){
  const target=document.createElement("canvas");
  const gl=target.getContext("webgl",{alpha:true,premultipliedAlpha:false,antialias:true,depth:true});
  if(!gl)return null;
  const program=gl.createProgram();
  for(const [source,type] of [[vertexSource,gl.VERTEX_SHADER],[fragmentSource,gl.FRAGMENT_SHADER]]){
    const shader=gl.createShader(type);gl.shaderSource(shader,source);gl.compileShader(shader);
    if(!gl.getShaderParameter(shader,gl.COMPILE_STATUS))return null;
    gl.attachShader(program,shader)
  }
  gl.linkProgram(program);if(!gl.getProgramParameter(program,gl.LINK_STATUS))return null;
  gl.useProgram(program);
  const buffer=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,buffer);
  for(const [k,n,offset] of [["world",3,0],["norm",3,3],["material",1,6],["colour",3,7]]){
    const loc=gl.getAttribLocation(program,k);gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc,n,gl.FLOAT,false,40,offset*4)
  }
  const u={};for(const k of ["eye","rightAxis","downAxis","forwardAxis","tick","cell","usePhoto","footprint"])u[k]=gl.getUniformLocation(program,k);
  gl.enable(gl.DEPTH_TEST);gl.clearColor(0,0,0,0);
  const photo=photoTexture(gl);
  let activeRun,count=0,oldKey="",cityViewer=null;
  return function(r,row,w,h){
    if(gl.isContextLost())return null;
    const g=r.grid,urban=r.truth.mesh;
    const stamp=urban?[Math.round(row[1]/48),Math.round(row[2]/48)].join("x"):"";
    if(!r.truth.city&&(r!==activeRun||stamp!==oldKey)){
      oldKey=stamp;
      const mesh=urban?cityMesh(r,row.slice(1,4)):buildMesh(r);
      gl.bufferData(gl.ARRAY_BUFFER,mesh,gl.STATIC_DRAW);count=mesh.length/10;activeRun=r;
      for(const [k,n,offset] of [["material",1,urban?9:6],["colour",3,urban?6:7]]){
        gl.vertexAttribPointer(gl.getAttribLocation(program,k),n,gl.FLOAT,false,40,offset*4)
      }
    }
    if(!r.truth.city){
      gl.uniform1f(u.usePhoto,photo(r.truth.photo,r.truth.city?.photo_mime)?1:0);
      gl.uniform4f(u.footprint,...meshBounds(r))
    }
    if(target.width!==w||target.height!==2*h){target.width=w;target.height=2*h}
    gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
    const yaw=row[4],pitch=row[17]||0,roll=row[18]||0,C=Math.cos,S=Math.sin;
    const f=[C(yaw)*C(pitch),S(yaw)*C(pitch),S(pitch)];
    const side=[S(yaw),-C(yaw),0],down=[S(pitch)*C(yaw),S(pitch)*S(yaw),-C(pitch)];
    const mix=(a,b,x,y)=>a.map((n,i)=>n*x+b[i]*y);
    const right=mix(side,down,C(roll),S(roll)),under=mix(down,side,C(roll),-S(roll));
    if(r.truth.city){
       if(!cityViewer){
         cityViewer=City3D.renderer(gl,{density:20,atlas:atlasURL,refresh:()=>{feedKey="";draw()}});
         cityViewer.enableDetail(false)
       }
       for(let j=0;j<2;j++){
         const tilt=(j?90:12)*Math.PI/180;
         const cam={eye:row.slice(1,4),right,down:mix(under,f,C(tilt),-S(tilt)),look:mix(f,under,C(tilt),S(tilt)),
            scale:[.83909963,.83909963*w/h],focal:.419549815*w};
         gl.viewport(0,(1-j)*h,w,h);cityViewer.scene(r.truth.city,cam,nearViews)
       }
       return target
    }
    gl.uniform3fv(u.eye,row.slice(1,4));gl.uniform3fv(u.rightAxis,right);
    gl.uniform1f(u.tick,row[0]);gl.uniform1f(u.cell,r.grid.cell);
    for(let j=0;j<2;j++){
       const tilt=(j?90:12)*Math.PI/180;
       gl.uniform3fv(u.forwardAxis,mix(f,under,C(tilt),S(tilt)));
       gl.uniform3fv(u.downAxis,mix(under,f,C(tilt),-S(tilt)));
       gl.viewport(0,(1-j)*h,w,h);gl.drawArrays(urban?gl.TRIANGLE_STRIP:gl.TRIANGLES,0,count)
    }
    return target
  }
}
let renderer,feedMode=["rgb","sem","depth","target","paired"].includes(query.get("feed"))?query.get("feed"):"pov";
let strips=new Map(),feedKey="",feedClock=0;
function positionControls(){
  const names=renderer===null?["rgb","sem","depth"]:["pov","rgb","sem","depth"];
  if(run.maps[0]?.nadir)names.push("target");
  if(run.rig)names.unshift("paired");
  if(!names.includes(feedMode))feedMode=names[0];
  segments("feedTabs",names,feedMode,k=>{feedMode=k;feedKey="";positionControls();draw()});
  txt("frontLabel",pick("01   FRONT","01   前视"));
  txt("downLabel",pick("02   DOWN","02   下视"));
  $("front").setAttribute("aria-label",label("front"));
  $("down").setAttribute("aria-label",label("down"));
  const learned=["onnx","temporal","single","two-stage","torch-bev","urban-one","urban-five"].includes(run.mode);
  txt("source",feedMode==="pov"?pick("3D from pose · full scene","三维场景 · 位姿渲染"):
    feedMode==="rgb"?(learned?pick("Camera input","模型输入"):pick("Rendered RGB","仿真相机画面")):
    (learned?pick("Model prediction","模型预测"):pick("Synthetic labels","仿真真值")));
  txt("feedNote",feedMode==="depth"?pick("Near  ↔  Far","近  ↔  远"):feedMode==="pov"?pick("100° horizontal","水平视场 100°"):"96 × 64");
  $("feedNote").classList.toggle("heat",feedMode==="depth");
  if(feedMode==="paired"){
    txt("source",pick("Input pair · JPEG","双视角输入 · JPEG"));
    txt("feedNote","480 × 480");
  }
  if(feedMode==="target"){
    txt("source",pick("Nadir detector · JPEG preview","搜索下视图 · JPEG 预览"));
    txt("feedNote","384 × 256");txt("downLabel",pick("02   SEARCH","02   搜索"));
  }
  if(run.search?.length&&!urbanMode()){
    txt("source",feedMode==="pov"?pick("Textured surface · simulation","实景贴图 · 仿真视角"):feedMode==="sem"?pick("Nadir predictions only","仅下视语义预测"):feedMode==="depth"?pick("Simulated range","仿真测距"):pick("Camera preview","相机缩略图"));
    if(feedMode==="sem")txt("frontLabel",pick("01  NO SEMANTIC HEAD","01  前视未做分割"));
    if(feedMode==="sem")txt("downLabel",pick("02  NADIR · CITYNET","02  下视 · 城市语义"))
  }
}
function drawPair(frameKey,key,t){
  const frames=run.rig.frames;
  const idx=Math.max(0,getIndex(frames,t));
  const f=frames[idx],id="rig-"+index+"-"+idx;
  const frozen=t>f.time+.999&&idx===frames.length-1;
  const final=run.rig.confirmed,locked=final&&idx===frames.length-1;
  const support=locked&&frames.some(frame=>frame.rays.some(v=>v.box_weight>=.015));
  const source=locked?(support?"YOLO + BEV":"BEV"):run.rig.detector?"YOLO":"RGB";
  const src=source+" · "+format(f.time)+" s";
  txt("source",src+(frozen?pick(" · held"," · 定格"):""));
  txt("feedNote",locked?pick("Confirmed","已确认"):pick("Votes ","命中 ")+f.hits);
  key+="/"+idx;
  if(feedKey===key)return;
  if(!strips.has(id)){
    const img=new Image();
    img.onload=()=>{if(run.rig&&feedMode==="paired"){feedKey="";draw()}};
    img.src="data:image/jpeg;base64,"+f.rgb;strips.set(id,img);
    if(strips.size>8)strips.delete(strips.keys().next().value);
  }
  const sheet=strips.get(id);
  if(!sheet.complete||!sheet.naturalWidth)return;
  feedKey=key;
  ["front","down"].forEach((name,j)=>{
    const {ctx:c,w,h}=prepare($(name));
    if(!w||!h)return;
    const d=Math.min(w,h),left=(w-d)/2,top=(h-d)/2,s=d/480;
    c.fillStyle="#0c2330";c.fillRect(0,0,w,h);
    c.drawImage(sheet,0,480*j,480,480,left,top,d,d);
    const used=f.rays.find(o=>o.camera===name);
    f.boxes[j].forEach(([word,p,x,y,a,b])=>{
      const selected=used&&used.box_weight>=.015&&word===used.word&&used.xyxy&&
        [x,y,a,b].every((value,i)=>Math.abs(value-used.xyxy[i])<.002);
      c.lineWidth=selected?1.6:1;
      c.strokeStyle=selected?"#ffe583":"rgba(247,192,80,.64)";
      c.strokeRect(left+x*s,top+y*s,(a-x)*s,(b-y)*s);
    });
    if(used){
      const [u,v]=used.pixel;
      disk(c,left+u*s,top+v*s,6,null,"#063733",4.5);
      disk(c,left+u*s,top+v*s,6,null,"#64ffbd",2);
      disk(c,left+u*s,top+v*s,1.4,"#fff");
    }
    if(w>145){
      const shown=used?used.pixel.join(", "):f.boxes[j].length?String(f.boxes[j].length)+pick(" boxes"," 框"):"";
      if(shown){
        c.font="bold 10px system-ui";const tw=c.measureText(shown).width+8;
        c.fillStyle="#08212cda";c.fillRect(2,h-19,tw,17);
        type(c,shown,6,h-7,used?"#8dffd2":"#ffe599","left",10);
      }
    }
  });
}
function drawFeeds(row,mi){
  const frameKey=index+"-"+mi;
  const key=[feedMode,frameKey,lang,$("front").clientWidth,devicePixelRatio].join("/");
  if(feedMode==="paired"&&run.rig)return drawPair(frameKey,key,row[0]);
  if(feedMode!=="pov"&&feedKey===key)return;
  if(feedMode==="pov"&&feedKey===key&&Math.abs(row[0]-feedClock)<.025)return;
  feedClock=row[0];
  const fronts=[$("front"),$("down")];let sheet=null;
  if(feedMode==="pov"){
    if(renderer===undefined)renderer=makeRenderer();
    const width=clamp(Math.round(fronts[0].clientWidth*devicePixelRatio),240,840);
    sheet=renderer&&renderer(run,row,width,Math.round(width/1.5));
    if(!sheet){renderer=null;feedMode="rgb";positionControls();feedKey="";return drawFeeds(row,mi)}
  }else{
    if(!run.feeds[mi])return;
    if(!strips.has(frameKey)){
       const img=new Image();
       img.onload=()=>{if((index+"-"+mapIndex)===frameKey){feedKey="";draw()}};
       const data=run.feeds[mi],mime=run.preview_metrics&&!data.startsWith("UklG")?"avif":run.preview_webp?"webp":"png";
       img.src="data:image/"+mime+";base64,"+data;strips.set(frameKey,img);
       if(strips.size>8)strips.delete(strips.keys().next().value)
    }
    sheet=strips.get(frameKey);
    if(!sheet.complete||!sheet.naturalWidth)return
  }
  let targetFrame;
  if(feedMode==="target"){
    const id="d"+frameKey;
    if(!strips.has(id)){
        const img=new Image();
        img.onload=()=>{if((index+"-"+mapIndex)===frameKey){feedKey="";draw()}};
        img.src="data:image/jpeg;base64,"+run.maps[mi].nadir;strips.set(id,img);
        if(strips.size>8)strips.delete(strips.keys().next().value);
    }
    targetFrame=strips.get(id);
    if(!targetFrame.complete||!targetFrame.naturalWidth)return;
  }
  feedKey=key;
  for(let j=0;j<2;j++){
    const {ctx:c,w,h}=prepare(fronts[j]);if(!w||!h)continue;
    const sky=c.createLinearGradient(0,0,0,h*.68);
    sky.addColorStop(0,"#739ab9");sky.addColorStop(.53,"#d4e8ec");sky.addColorStop(1,"#afbfc4");
    c.fillStyle=sky;c.fillRect(0,0,w,h);
    if(feedMode==="pov"){
       c.drawImage(sheet,0,j*sheet.height/2,sheet.width,sheet.height/2,0,0,w,h)
    }else if(j===1&&targetFrame){
       c.drawImage(targetFrame,0,0,w,h)
    }else{
       c.imageSmoothingEnabled=false;
       const col=Math.max(0,["rgb","sem","depth"].indexOf(feedMode));
       c.drawImage(sheet,col*sheet.width/3,j*sheet.height/2,sheet.width/3,sheet.height/2,0,0,w,h)
    }
    const shade=c.createLinearGradient(0,0,0,h);
    shade.addColorStop(0,"#06202f9e");shade.addColorStop(.23,"#02132100");shade.addColorStop(.77,"#02132100");shade.addColorStop(1,"#06152292");
    c.fillStyle=shade;c.fillRect(0,0,w,h);
    const x=w/2,y=h/2;
    for(const a of [-1,1]){
      path(c,[[x+4*a,y],[x+11*a,y]],"#ffffffc7",1.1);
      path(c,[[x,y+4*a],[x,y+11*a]],"#ffffffc7",1.1)
    }
    const detect=currentSearch()?.det;
    if(detect?.uv&&j===1&&feedMode!=="pov"){
       const [u,v]=detect.uv;
       const z=Math.max(7,detect.radius*w/384);
       disk(c,u*w/384,v*h/256,z,null,"#0d2739",4);
       disk(c,u*w/384,v*h/256,z,null,"#62ffbd",2);
       type(c,Math.round(detect.score*100)+"%",clamp(u*w/384+z+3,4,w-35),clamp(v*h/256-5,26,h-12),"#e5ffaf","left",11)
    }
    const at=feedMode==="pov"?row[0]:run.maps[mi].time;
    type(c,format(at)+"s",w-9,17,"#ffffff","right",w<200?10:11);
    if(feedMode==="pov"){
      const hud=j?("AGL "+format(row[11])+" m"):("Z "+format(row[3])+" m   "+format(row[5])+" m/s");
      type(c,hud,9,h-9,"white","left",w<200?10:11);
      if(w>218)type(c,"HDG "+((Math.round(90-row[4]*180/Math.PI)+360)%360)+"°",w-9,h-9,"#efffff","right",10)
    }
  }
}
