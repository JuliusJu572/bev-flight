const $=id=>document.getElementById(id);
const param=new URLSearchParams(location.search);
let zh=param.get("lang")!=="en";
const t=(a,b)=>zh?a:b;
const stops=[
  ["arena","莱茨格伦德体育场","Letzigrund stadium",2680752,1248532,510,180,-24,2680432,1248533],
  ["street","体育场北侧 · 低空","Stadium approach",2680373,1248813,459,-62,-20,2680432,1248533],
  ["river","利马特河走廊","Limmat corridor",2679595,1250350,501,138,-26,2679470,1250450],
  ["oldtown","老城与河岸","Old town and river",2683580,1247390,548,145,-27,2683310,1247600],
  ["courts","红土网球场","Clay courts",2681356,1245795,554,145,-22.5,2681151,1245938],
  ["sihl","锡尔河街区","Sihl district",2682240,1247211,504,39,-22,2682480,1247430],
  ["east","东部丘陵 · 跨街区","Eastern hills",2684475,1246455,595,35,-25,2684750,1246660]
];
const canvas=$("view"),root="atlas/",rad=Math.PI/180;
const clamp=(x,a,b)=>Math.min(b,Math.max(a,x));
let current=stops.find(s=>s[0]===param.get("site"))||stops[0];
let gl,world,pose,region,catalog,area,activeKey="",loading="",generation=0;
let tour=false,hd=param.get("hd")!=="0",pendingFrame=false,previous=performance.now(),pointer=null,orbit=null;
const keys=new Set();
function copy(){
 document.documentElement.lang=zh?"zh-CN":"en";
 $("sites").replaceChildren(...stops.map(s=>new Option(s[zh?1:2],s[0],false,s===current)));
 $("sites").setAttribute("aria-label",t("选择机位","Camera presets"));
 $("place").textContent=current[zh?1:2];
 $("home").href=$("back").dataset.target=(zh?"index.html":"en.html");
 $("back").textContent=t("读文章","Article");
 $("language").textContent=t("EN","中文");
 $("help").setAttribute("aria-label",t("操作说明","Camera help"));
 $("east").textContent=t("东坐标 · 米","EAST / m");
 $("north").textContent=t("北坐标 · 米","NORTH / m");
 $("height").textContent=t("高程 · 米","HEIGHT / m");
 $("reset").textContent=t("复位","Reset");
 $("down").textContent=t("正下方","Nadir");
 $("tour").textContent=tour?t("暂停环绕","Pause orbit"):t("环绕","Orbit");
 $("tour").setAttribute("aria-pressed",String(tour));
 $("hd").setAttribute("aria-pressed",String(hd));
 $("hd").title=t("按需加载 10 厘米航片","Stream the 10 cm aerial layer");
 $("info").innerHTML=t(
   "<p>拖动改变朝向，滚轮前后移动。W A S D 平移，Q E 升降，Shift 加速。按空格环绕，R 复位。</p><p>相机可以在相连的街区间移动。楼体和地形来自测绘，外墙、窗户和树冠为估算。地面车辆随航片静止。</p><p>此页供自由观察。回到文章可看飞行器的实际规划、模型输入和预测。</p>",
   "<p>Drag to look, scroll to move. Use W A S D to translate, Q E to change height and Shift to move faster. Space toggles orbit. R resets.</p><p>Cross tile boundaries where the surveyed blocks connect. The façades, windows and tree crowns are approximations. Vehicles in the aerial imagery are static.</p><p>This is a free camera. The article shows recorded flights, sensor inputs and model predictions.</p>");
}
function reset(s=current){
 current=s;pose=s.slice(3,8);tour=false;orbit=null;keys.clear();copy();loadHere();invalidate()
}
function fail(error){
 console.error(error);$("notice").hidden=false;
 $("notice").textContent=location.protocol==="file:"?
  t("本地浏览时请从 HTTP 服务打开此页，详见 README。","To view local tiles, serve this folder over HTTP as described in the README."):
  t("未能加载三维数据。请确认浏览器支持 WebGL，然后重新载入。","Could not load this 3D tile. Check WebGL support and reload.")
}
function tileAt(x,y){return Math.floor(x/1000)+"-"+Math.floor(y/1000)}
function ground(x,y){
 const a=region,n=1000/a.step*a.size+1;
 const ix=clamp(Math.round((x-1000*a.west)/a.step),0,n-1),
       iy=clamp(Math.round((y-1000*a.south)/a.step),0,n-1);
 return a.grid[iy*n+ix]/10
}
// One primary block with up to three neighbours at the corner. Further streets
// remain visible through the coarse regional model. Keep moving while loading.
const resident=new Map();
let nextRefresh=0,desired=[],outstanding=0;
function adjacent(){
 if(!area||loading||performance.now()<nextRefresh)return;
 nextRefresh=performance.now()+500;
 const [cx,cy]=activeKey.split("-").map(Number);
 const yaw=pose[3]*rad;
 const x=pose[0]+Math.cos(yaw)*Math.cos(pose[4]*rad)*235;
 const y=pose[1]+Math.sin(yaw)*Math.cos(pose[4]*rad)*235;
 desired=catalog.tiles.map(tile=>{
    const [a,b]=tile.split("-").map(Number);
    const distance=Math.hypot(Math.max(0,Math.abs((a+.5)*1000-x)-500),Math.max(0,Math.abs((b+.5)*1000-y)-500));
    return {tile,distance,dx:a-cx,dy:b-cy}
 }).filter(q=>q.tile!==activeKey&&Math.abs(q.dx)<=1&&Math.abs(q.dy)<=1&&q.distance<525)
   .sort((a,b)=>a.distance-b.distance).slice(0,innerWidth<620?1:(navigator.deviceMemory||8)<6?2:3);
 for(const [key] of resident)if(!desired.some(q=>q.tile===key))resident.delete(key);
 for(const q of desired){
    if(resident.has(q.tile)||outstanding>=2)continue;
    outstanding++;resident.set(q.tile,null);
    City3D.fetchTile(root,q.tile).then(data=>{
      if(resident.has(q.tile))resident.set(q.tile,data)
    }).catch(()=>resident.delete(q.tile)).finally(()=>{outstanding--;nextRefresh=0;invalidate()})
 }
}
async function loadHere(){
 if(!catalog||!pose)return;
 const key=tileAt(...pose);
 if(!catalog.tiles.includes(key))return;
 if(key===activeKey){
   if(loading&&loading!==key){generation++;loading="";$("notice").hidden=true}
   return
 }
 if(loading===key)return;
 const ticket=++generation;
 loading=key;$("notice").textContent=t("加载三维街区","Loading block")+" · "+key;$("notice").hidden=false;
 try{
    const block=resident.get(key)||await City3D.fetchTile(root,key);
    if(ticket!==generation)return;
    block.detail=catalog.detail.includes(key);block.region=region;area=block;activeKey=key;
    resident.delete(key);desired=[];nextRefresh=0;
    world.trim([block]);loading="";$("notice").hidden=true;invalidate()
 }catch(e){if(ticket===generation){loading="";fail(e)}}
}
function invalidate(){
 if(pendingFrame)return;
 pendingFrame=true;requestAnimationFrame(draw)
}
function place(x,y,h){
 if(!catalog.tiles.includes(tileAt(x,y)))return false;
 pose[0]=x;pose[1]=y;pose[2]=clamp(h,ground(x,y)+12,ground(x,y)+450);
 loadHere();return true
}
function setTour(value){
 tour=value;
 if(tour){
   const dx=pose[0]-current[8],dy=pose[1]-current[9],d=Math.hypot(dx,dy);
   const radius=clamp(d,68,420);
   orbit={x:current[8],y:current[9],r:radius,theta:Math.atan2(dy,dx),h:pose[2]};
   pose[4]=clamp(-Math.atan2(pose[2]-ground(orbit.x,orbit.y)-10,radius)/rad-5,-59,-15)
 }
 $("tour").textContent=tour?t("暂停环绕","Pause orbit"):t("环绕","Orbit");
 $("tour").setAttribute("aria-pressed",String(tour));invalidate()
}
function draw(now){
 pendingFrame=false;
 const dt=Math.min(.08,(now-previous)/1000);previous=now;
 if(!area||!world||gl.isContextLost())return;
 if(tour){
   orbit.theta+=dt*.097;
   if(!place(orbit.x+orbit.r*Math.cos(orbit.theta),orbit.y+orbit.r*Math.sin(orbit.theta),orbit.h))setTour(false);
   pose[3]=orbit.theta/rad+180
 }else if(keys.size){
    const speed=dt*(keys.has("shift")?86:27);
    const delta=(a,b)=>speed*(Number(keys.has(a))-Number(keys.has(b)));
    const a=pose[3]*rad,f=delta("w","s"),l=delta("a","d");
    place(pose[0]+f*Math.cos(a)-l*Math.sin(a),pose[1]+f*Math.sin(a)+l*Math.cos(a),pose[2]+delta("e","q")*.64)
 }
 const density=Math.min(1.6,devicePixelRatio,1950/Math.max(1,canvas.clientWidth));
 const w=Math.max(1,Math.round(canvas.clientWidth*density)),h=Math.max(1,Math.round(canvas.clientHeight*density));
 if(w!==canvas.width||h!==canvas.height){canvas.width=w;canvas.height=h}
 const yaw=pose[3]*rad,pitch=pose[4]*rad,C=Math.cos,S=Math.sin;
 const [x,y]=activeKey.split("-").map(Number);
 const eye=[pose[0]-x*1000,pose[1]-y*1000,pose[2]-area.datum_m];
 const focal=Math.max(w/1.59,h/1.48);
 const cam={eye,look:[C(yaw)*C(pitch),S(yaw)*C(pitch),S(pitch)],right:[S(yaw),-C(yaw),0],
   down:[S(pitch)*C(yaw),S(pitch)*S(yaw),-C(pitch)],scale:[2*focal/w,2*focal/h],focal};
 gl.viewport(0,0,w,h);gl.clearColor(.77,.87,.93,1);gl.clear(gl.DEPTH_BUFFER_BIT|gl.COLOR_BUFFER_BIT);
 adjacent();
 const extra=desired.filter(q=>resident.get(q.tile));
 world.trim([area,...extra.map(q=>resident.get(q.tile))]);
 cam.occupied=extra;
 world.begin(cam);world.tile(area,cam);
 for(const q of extra){
    const data=resident.get(q.tile);
    const local=[eye[0]-q.dx*1000,eye[1]-q.dy*1000,eye[2]+area.datum_m-data.datum_m];
    world.tile(data,{...cam,eye:local},false)
 }
 for(const [id,v] of [["x",pose[0]],["y",pose[1]],["z",pose[2]]])$(id).textContent=v.toFixed(1);
 const heading=((90-pose[3])%360+360)%360;
 $("needle").style.transform="rotate("+(-heading)+"deg)";
 $("direction").textContent=String(Math.round(heading)%360).padStart(3,"0")+"°";
 const high=hd&&area.detail&&world.hasDetail(area.tile);
 const count=area.triangles+extra.reduce((total,q)=>total+resident.get(q.tile).triangles,0);
 $("status").innerHTML="<b>"+(high?"10 cm":"50 cm")+"</b> "+t("航片","aerial")+" · "+activeKey+" · "+Math.round(count/1000)+"k △";
 $("hd").hidden=!area.detail;
 document.documentElement.dataset.ready="true";
 if(tour||keys.size)invalidate()
}
$("language").onclick=()=>{zh=!zh;copy();invalidate()};
$("sites").onchange=e=>reset(stops.find(s=>s[0]===e.target.value));
$("reset").onclick=()=>reset();
$("back").onclick=()=>{location.href=$("back").dataset.target};
$("help").onclick=()=>{$("info").hidden=!$("info").hidden;$("help").setAttribute("aria-expanded",String(!$("info").hidden))};
$("down").onclick=()=>{setTour(false);pose[4]=-90;pose[3]=90;invalidate()};
$("tour").onclick=()=>{if(area)setTour(!tour)};
$("hd").onclick=()=>{hd=!hd;world?.enableDetail(hd);copy();invalidate()};
$("expand").onclick=()=>document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen?.();
canvas.onpointerdown=e=>{if(!pose)return;setTour(false);pointer=[e.clientX,e.clientY,pose[3],pose[4]];canvas.setPointerCapture(e.pointerId)};
canvas.onpointermove=e=>{if(!pointer)return;pose[3]=pointer[2]-(e.clientX-pointer[0])*.18;pose[4]=clamp(pointer[3]+(e.clientY-pointer[1])*.15,-90,35);invalidate()};
canvas.onlostpointercapture=()=>{pointer=null};
canvas.onwheel=e=>{e.preventDefault();if(!pose||!area)return;setTour(false);
 const d=clamp(-e.deltaY*.16,-41,41),a=pose[3]*rad,p=pose[4]*rad;
 place(pose[0]+d*Math.cos(a)*Math.cos(p),pose[1]+d*Math.sin(a)*Math.cos(p),pose[2]+d*Math.sin(p));invalidate()};
window.onkeydown=e=>{
 if(!area||e.altKey||e.ctrlKey||e.metaKey||e.target.tagName==="SELECT")return;
 const k=e.key.toLowerCase();
 if(["w","a","s","d","q","e","shift"].includes(k)){e.preventDefault();keys.add(k);setTour(false);invalidate()}
 if(k==="r")reset();
 if(k===" "&&e.target.tagName!=="BUTTON"){e.preventDefault();setTour(!tour)}
};
window.onkeyup=e=>keys.delete(e.key.toLowerCase());
window.onblur=()=>keys.clear();
for(const btn of document.querySelectorAll("#touch button")){
 btn.onpointerdown=e=>{setTour(false);btn.setPointerCapture(e.pointerId);keys.add(btn.dataset.key);invalidate()};
 btn.onlostpointercapture=()=>keys.delete(btn.dataset.key)
}
window.onresize=invalidate;
async function main(){
 copy();
 gl=canvas.getContext("webgl",{depth:true,antialias:true,alpha:false});
 if(!gl)throw Error("WebGL unavailable");
 world=City3D.renderer(gl,{atlas:root,refresh:invalidate,density:48});world.enableDetail(hd);
 const landscape=new Image();landscape.src=root+"horizon.jpg";
 const [index,meta,compressed]=await Promise.all(["index.json","horizon.json","elevation.gz"].map(async name=>{
   const r=await fetch(root+name);
   if(!r.ok)throw Error(name+" "+r.status);
   return name.endsWith("json")?r.json():r.arrayBuffer()
 }));
 const raw=new Uint8Array(compressed);
 const heights=raw[0]===31&&raw[1]===139?
    new Uint8Array(await new Response(new Blob([raw]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer()):raw;
 await landscape.decode();region={...meta,texture:landscape,heights,grid:new Uint16Array(heights.buffer)};
 catalog=index;reset();
 if(param.has("orbit")&&!matchMedia("(prefers-reduced-motion: reduce)").matches)setTour(true)
}
main().catch(fail);
