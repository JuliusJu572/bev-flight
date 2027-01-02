// The geographic display mesh never enters the simulator's collision field.
let relief=null,reliefData,reliefKey,terrainBuffer;
function meshBounds(r){
  const g=r.grid;
  if(r.truth.city)return r.truth.city.adjacent?.length?[0,0,2000,2000]:[0,0,1000,1000];
  return r.truth.mesh?.bounds||[g.x0-g.cell/2,g.y0-g.cell/2,g.cell*g.width,g.cell*g.height]
}
function cityMesh(r,at){
 const raw=r.truth.mesh;
 if(!raw)return null;
 if(relief!==raw){
   relief=raw;reliefData=Uint8Array.from(atob(raw.data),c=>c.charCodeAt(0));reliefKey=null
 }
 const [h,w]=raw.shape;
 const [x0,y0,width,height]=meshBounds(r);
 const dx=width/w,dy=height/h;
 const cx=Math.round((at[0]-x0)/dx/48)*48,cy=Math.round((at[1]-y0)/dy/48)*48;
 const key=[cx,cy].join("/");
 if(key===reliefKey)return terrainBuffer;
 function axis(mid,n){
    const vals=[];
    for(let i=0;i<n;i++){
      const delta=Math.abs(i-mid);
      if(delta<=105||(delta<245?i%2===0:i%6===0)||i===n-1)vals.push(i)
    }
    return vals
 }
 const X=axis(cx,w),Y=axis(cy,h),size=(Y.length-1)*(X.length*2+2);
 const a=new Float32Array(size*10);let i=0;
 function emit(x,y){
    const off=x+y*w;
    const nx=.25*(reliefData[off-(x>0?1:0)]-reliefData[off+(x+1<w?1:0)])/dx;
    const ny=.25*(reliefData[off-(y>0?w:0)]-reliefData[off+(y+1<h?w:0)])/dy;
    const inv=1/Math.sqrt(1+nx*nx+ny*ny);
    a[i++]=x0+(x+.5)*dx;a[i++]=y0+(y+.5)*dy;a[i++]=reliefData[off]*.5;
    a[i++]=nx*inv;a[i++]=ny*inv;a[i++]=inv;
    a[i++]=.43;a[i++]=.53;a[i++]=.48;a[i++]=19
 }
 for(let j=0;j<Y.length-1;j++){
   emit(X[0],Y[j]);
   for(const x of X){emit(x,Y[j]);emit(x,Y[j+1])}
   emit(X.at(-1),Y[j+1])
 }
 reliefKey=key;terrainBuffer=a;
 return a
}
// Chase camera for the actual BEV columns. No remote engine or assets required.
const V3={
  add:(a,b)=>[a[0]+b[0],a[1]+b[1],a[2]+b[2]],
  sub:(a,b)=>[a[0]-b[0],a[1]-b[1],a[2]-b[2]],
  mul:(a,k)=>[a[0]*k,a[1]*k,a[2]*k],
  cross:(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]],
  dot:(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2],
  unit:a=>V3.mul(a,1/(Math.hypot(...a)||1)),
  lerp:(a,b,f)=>V3.add(a,V3.mul(V3.sub(b,a),f))
};
const skyVert=`
attribute vec3 pos;
attribute vec3 normal;
attribute vec3 ink;
attribute float cls;
uniform vec3 eye,cvRight,cvUp,cvLook;
uniform float invtan,aspect;
varying vec3 p,n,rgb;
varying float k,d;
void main(){
 vec3 off=pos-eye;
 float z=dot(off,cvLook);
 gl_Position=vec4(invtan*dot(off,cvRight)/aspect,invtan*dot(off,cvUp),1.00008*z-.800032,z);
 n=normal;p=pos;k=cls;rgb=ink;d=z;
}`;
const skyFrag=`
precision highp float;
varying vec3 p,n,rgb;
varying float k,d;
uniform vec3 fogColor,focus;
uniform float tick,cell,farPlane,planeDist,photo;
uniform vec4 bounds;
uniform sampler2D ortho;
float grid(float x){return abs(fract(x)-.5);}
float rand(vec2 a){return fract(sin(dot(floor(a),vec2(13.27,63.83)))*4377.1);}
void main(){
 vec3 c=rgb;
 if(k>89.5){gl_FragColor=vec4(c,1.);return;}
 if(k>69.5){gl_FragColor=vec4(c*(.77+.27*max(0.,dot(n,normalize(vec3(-.55,-.28,1.))))),1.);return;}
 vec2 u=p.xy;
 float cam=max(d,0.);
 float nearFade=1.-smoothstep(planeDist*.6,planeDist*2.8,cam);
 float fade=smoothstep(planeDist*.8,farPlane,cam);
 float gridline=max(grid((p.x-bounds.x)/cell),grid((p.y-bounds.y)/cell));
 if(k<-.5){
    float major=max(grid((p.x-bounds.x)/(4.*cell)),grid((p.y-bounds.y)/(4.*cell)));
    c=mix(c,vec3(.16,.35,.40),.26*step(.482,gridline)*nearFade+.47*step(.492,major));
    c+=vec3(.035,.065,.09)*exp(-length(u-focus.xy)*.008);
 }else{
    float light=.7+.33*dot(n,normalize(vec3(-.55,-.36,.98)));
    c*=light;
    float isGround=step(.96,n.z);
    if(photo>.5 && k<20.){
       vec2 uv=vec2((u.x-bounds.x)/bounds.z,1.-(u.y-bounds.y)/bounds.w);
       c=texture2D(ortho,uv).rgb;
       float vertical=1.-smoothstep(.13,.45,n.z);
       float green=smoothstep(.0,.07,c.g-.5*(c.r+c.b));
       vec3 wall=mix(vec3(.53,.51,.48),c,.43);
       float uWall=abs(n.x)>abs(n.y)?p.y:p.x;
       vec2 pane=fract(vec2(uWall/3.45,p.z/3.25));
       float shade=step(.19,pane.x)*step(pane.x,.81)*step(.24,pane.y)*step(pane.y,.8);
       wall=mix(wall,vec3(.16,.235,.255),.42*shade);
       c=mix(c,wall,vertical*(1.-green)*.86)*(light+.15);
    }else if(k>1.5&&k<2.5){
       float wave=sin(p.x*1.4+p.y*.46+tick*.7)*sin(p.y*3.-tick);
       c+=vec3(.10,.20,.18)*smoothstep(.43,.98,wave)*nearFade;
       c+=vec3(.02,.12,.13)*(1.-nearFade);
    }else if((k>3.5&&k<4.5)||(k>13.5&&k<15.5)){
       if(n.z<.5){
          float x=abs(n.x)>.5?p.y:p.x;
          vec2 window=fract(vec2(x/3.15,p.z/3.3));
          float panes=step(.09,window.x)*step(window.x,.91)*step(.23,window.y)*step(window.y,.83);
          vec3 glass=mix(vec3(.08,.19,.26),vec3(.33,.5,.55),rand(vec2(x/3.15,p.z/3.3)));
          c=mix(c,glass,panes*mix(.40,.88,nearFade));
          c*=1.-step(.92,window.y)*.20*nearFade;
       }else{
          c*=1.-.10*step(.478,gridline)*nearFade;
          c+=.03*rand(u/cell);
       }
    }else if(k<30.){
       c+=.03*(rand((u-bounds.xy)/cell)-.5);
       c*=1.-.11*step(.484,gridline)*nearFade*isGround;
    }
    // Make close occluders translucent by screen-door sampling. This only
    // affects presentation, never collision checks or camera inference.
    if(k<40.&&cam<planeDist*.95&&p.z>focus.z-1.&&mod(gl_FragCoord.x+floor(gl_FragCoord.y)*3.,4.)>1.1)discard;
 }
 gl_FragColor=vec4(mix(c,fogColor,fade*.98),1.);
}`;
class Mesh {
 constructor(){this.data=new Float32Array(60000);this.size=0}
 start(){this.size=0}
 tri(a,b,c,color,kind,normal){
   if(this.size+30>this.data.length){const tmp=new Float32Array(this.data.length*2);tmp.set(this.data);this.data=tmp}
   if(!normal)normal=V3.unit(V3.cross(V3.sub(b,a),V3.sub(c,a)));
   let i=this.size;const d=this.data;
   for(let j=0;j<3;j++){
     const p=j===0?a:j===1?b:c;
     d[i++]=p[0];d[i++]=p[1];d[i++]=p[2];
     d[i++]=normal[0];d[i++]=normal[1];d[i++]=normal[2];
     d[i++]=color[0];d[i++]=color[1];d[i++]=color[2];d[i++]=kind
   }
   this.size=i
 }
 quad(a,b,c,d,color,kind,n){this.tri(a,b,c,color,kind,n);this.tri(a,c,d,color,kind,n)}
 rod(a,b,r,col,kind=90,sides=5,thin=1){
   const axis=V3.unit(V3.sub(b,a));if(Math.hypot(...axis)<.001)return;
   const u=V3.mul(V3.unit(V3.cross(axis,Math.abs(axis[2])>.95?[1,0,0]:[0,0,1])),r),v=V3.cross(axis,u);
   let p=u;
   for(let j=1;j<=sides;j++){
     const theta=j*2*Math.PI/sides;
     const q=V3.add(V3.mul(u,Math.cos(theta)),V3.mul(v,Math.sin(theta)));
     this.quad(V3.add(a,p),V3.add(a,q),V3.add(b,V3.mul(q,thin)),V3.add(b,V3.mul(p,thin)),col,kind);
     p=q
   }
 }
 band(center,radius,thickness,col,kind=90,sides=30){
   const t=2*Math.PI/sides;let prev=[radius,0,0];
   for(let j=1;j<=sides;j++){
     const v=[Math.cos(j*t)*radius,Math.sin(j*t)*radius,0];
     this.quad(V3.add(center,prev),V3.add(center,v),V3.add(center,V3.mul(v,1-thickness/radius)),V3.add(center,V3.mul(prev,1-thickness/radius)),col,kind);
     prev=v
   }
 }
}
const turf=[
 [.38,.44,.44],[.31,.385,.46],[.045,.41,.58],[.19,.51,.35],[.88,.78,.63],[.25,.52,.40],
 [.55,.39,.28],[.48,.52,.52],[.59,.65,.35],[.63,.69,.7],[.23,.25,.31],[.68,.66,.58],
 [.45,.48,.51],[.33,.56,.32],[.70,.62,.55],[.83,.48,.36],[.87,.80,.58],[.4,.61,.69]
];
const cool=[.18,.98,.77],cream=[1,.75,.25],pink=[.98,.61,1],pale=[.92,.96,1],orange=[1,.39,.22];
function columnMesh(m,run,at){
  m.start();
  const g=run.grid,c=g.cell,d=c/2,width=g.width,height=g.height;
  const cost=run.truth.cost,hot=cost.reduce((a,b)=>Math.max(a,b),.001),mode=layer;
  const limit=245;
  const idAt=(x,y)=>x>=0&&y>=0&&x<width&&y<height?x+y*width:-1;
  const zbase=Math.min(-3,run.limits.z_min-12);
  const center=[at[0],at[1],zbase];
  m.quad([at[0]-800,at[1]-800,zbase],[at[0]+800,at[1]-800,zbase],[at[0]+800,at[1]+800,zbase],[at[0]-800,at[1]+800,zbase],[.04,.13,.18],-1,[0,0,1]);
  const photo=mode==="world"&&run.truth.photo;
  const sample=id=>id<0?null:worldCell(id);
  function tile(i,j){
    const id=i+j*width,cell=sample(id);
    const x=g.x0+i*c,y=g.y0+j*c;
    if(!cell)return;
    const [,ground,top,kind,coarse]=cell;
    const plant=!photo&&Math.hypot(x-at[0],y-at[1])<123&&(kind===3||kind===13)&&top-ground>1.4;
    const z=plant?ground:top,baseColor=turf[kind]||turf[0];
    const gain=mode==="seen"&&!visible.has(id)?coarse?.58:.77:1;
    const record=localMap()&&evidence.get(id);
    const blend=record?[0,1,2].map(k=>record.p.reduce((s,p,j)=>s+p*turf[evidenceKinds[j]][k],0)):baseColor;
    let colour=V3.mul(blend,gain);
    if(mode==="risk"){
       colour=blocked.has(id)?[.98,.25,.67]:bandColor(record)
    }else if(mode==="cost"){
       const v=urbanMode()?Math.min(1,(record?.cost||0)/Math.max(.001,...run.rules.rules.map(r=>r.weight))):cost[id]/hot;
       colour=blocked.has(id)?[1,.21,.24]:V3.lerp(colour,[1,.43,.13],.85*v)
    }else if(mode==="seen"&&urbanMode()&&blocked.has(id)){
       colour=V3.lerp(colour,[1,.19,.18],.72)
    }
    const q=[[x-d,y-d,z],[x+d,y-d,z],[x+d,y+d,z],[x-d,y+d,z]];
    m.quad(...q,colour,kind,[0,0,1]);
    for(let dir=0;dir<4;dir++){
      const dx=[0,1,0,-1][dir],dy=[-1,0,1,0][dir];
      const next=sample(idAt(i+dx,j+dy));
      const low=next?(!photo&&[3,13].includes(next[3])?next[1]:next[2]):zbase;
      if(z<=low+.025)continue;
      const a=q[dir],b=q[(dir+1)%4],floor=Math.max(low,ground);
      if(z>floor+.025)m.quad(a,b,[b[0],b[1],floor],[a[0],a[1],floor],colour,kind,[dx,dy,0]);
      if(floor>low+.025)m.quad([a[0],a[1],floor],[b[0],b[1],floor],[b[0],b[1],low],[a[0],a[1],low],[.24,.38,.39],21,[dx,dy,0])
    }
    if(plant){
      const s=(id*7919%151)/151,spread=c*(.39+.12*s);
      const mid=Math.max(ground+.4,top-(top-ground)*(.28+.2*s));
      const shaft=[x,y,ground+.08],stem=[x,y,mid];
      m.rod(shaft,stem,.23,[.32,.26,.19],32,4);
      m.rod(stem,[x,y,top],spread,V3.mul(colour,1.36+.15*s),32,6,.23);
      m.rod([x,y,ground+(mid-ground)*.45],stem,.5*spread,V3.mul(colour,.87+.25*s),32,6,2);
      m.band([x+.2,y+.25,ground+.035],spread,.93*spread,[.13,.34,.26],32,8)
    }
    if(kind===1&&mode!=="cost"&&!photo){
       const same=(dx,dy)=>sample(idAt(i+dx,j+dy))?.[3]===1;
       if(i%2===0&&same(1,0)&&same(-1,0)&&same(0,-1)&&same(0,1)&&!same(0,-2)&&!same(0,2))
         m.rod([x-d,y,z+.05],[x+.05,y,z+.05],.095,[.87,.85,.72],32,3)
    }
  }
  for(let j=Math.max(0,Math.floor((at[1]-limit-g.y0)/c));j<Math.min(height,(at[1]+limit-g.y0)/c);j++)
    for(let i=Math.max(0,Math.floor((at[0]-limit-g.x0)/c));i<Math.min(width,(at[0]+limit-g.x0)/c);i++)tile(i,j);
}
function airplane(m,row,scale){
 const yaw=row[4],pitch=row[17]||0,roll=row[18]||0;
 const C=Math.cos,S=Math.sin;
 const f=[C(yaw)*C(pitch),S(yaw)*C(pitch),S(pitch)];
 const cross=[-S(yaw),C(yaw),0],up=V3.cross(f,cross);
 const left=V3.add(V3.mul(cross,C(roll)),V3.mul(up,S(roll)));
 const above=V3.cross(f,left);
 const here=row.slice(1,4);
 const pt=(x,y,z)=>V3.add(here,V3.mul(V3.add(V3.add(V3.mul(f,x),V3.mul(left,y)),V3.mul(above,z)),scale));
 const white=[.95,.97,.98],carbon=[.08,.14,.20],glass=[.09,.29,.39],aqua=[.03,.75,.65];
 // A faceted central fairing and a smoked canopy.
 const sections=[[-3.1,.10,.14,.32],[-1.8,.59,.53,.08],[-.55,.93,.69,0],[.65,.97,.77,.02],[1.55,.80,.53,.015],[2.4,.26,.28,-.08],[2.55,.01,.02,-.08]];
 const ring=([x,r,h,z])=>Array.from({length:12},(_,i)=>pt(x,r*C(i*Math.PI/6),z+h*S(i*Math.PI/6)));
 let prev=ring(sections[0]);
 for(let i=1;i<sections.length;i++){
   const cur=ring(sections[i]);
   for(let j=0;j<12;j++){
      const tint=i>=3&&i<=5&&j>=1&&j<5?glass:j>6?carbon:(i===2&&j===3)?aqua:white;
      const k=(j+1)%12;
      m.quad(prev[j],prev[k],cur[k],cur[j],tint,70)
   }
   prev=cur
 }
 for(const v of [-1,1]){
    const tail=[pt(-2.95,.06*v,.30),pt(-1.7,.06*v,.42),pt(-2.6,.06*v,1.37),pt(-3.2,.06*v,1.25)];
    m.quad(...tail,aqua,70);
    m.rod(pt(-2.55,0,.4),pt(-2.78,1.15*v,.48),.13*scale,white,70,6);
    m.rod(pt(.05,.56*v,0),pt(-.18,3.55*v,.24),.38*scale,white,70,7,.46);
    m.rod(pt(-2.55,3.16*v,.23),pt(2.15,3.16*v,.23),.13*scale,carbon,70,7);
    for(const a of [-1,1]){
      const x=a*2.08-.18,y=3.16*v;
      m.rod(pt(x,y,.02),pt(x,y,.66),.32*scale,white,70,10,.8);
      m.rod(pt(x,y,.53),pt(x,y,.75),.24*scale,carbon,70,10);
      const angle=a*v*row[0]*10+a,color=v>0?[1,.31,.22]:cool;
      for(let j=0;j<24;j++){
         const t=j*Math.PI/12,u=(j+1)*Math.PI/12;
         m.rod(pt(x+1.35*C(t),y+1.35*S(t),.75),pt(x+1.35*C(u),y+1.35*S(u),.75),.04*scale,[.79,.9,.93],90,3)
      }
      m.rod(pt(x-1.30*C(angle),y-1.30*S(angle),.75),pt(x+1.30*C(angle),y+1.30*S(angle),.75),.085*scale,carbon,70,4);
      m.rod(pt(x,y,.75),pt(x,y,.83),.155*scale,color,90,8);
    }
 }
 m.rod(pt(-3.1,0,.34),pt(-3.22,0,.34),.145*scale,orange,90,8)
}

function overlays(m,row,e,distance){
 m.start();
 const at=row.slice(1,4),g=run.grid,s=distance/75;
 const line=(ps,r,col,hop=1)=>{
   let a=ps[0];if(!a)return;
   for(let i=1;i<ps.length;i+=hop){
     let b=ps[Math.min(i+hop-1,ps.length-1)];
     if(Math.hypot(...V3.sub(a,b))>.03){m.rod(a,b,r,col,90,5);a=b}
   }
 };
 const dash=(ps,r,col,period)=>{
   for(let i=1;i<ps.length;i++){
     const a=ps[i-1],b=ps[i],l=Math.hypot(...V3.sub(b,a));
     for(let t=0;t<l;t+=period)m.rod(V3.lerp(a,b,t/l),V3.lerp(a,b,Math.min((t+period*.52)/l,1)),r,col,90,4)
   }
 };
 if(urbanMode())for(const [x,y,x2,y2] of run.rules.no_fly_boxes){
   const z=at[2]+.65*s;
   const edge=[[x,y,z],[x2,y,z],[x2,y2,z],[x,y2,z],[x,y,z]];
   dash(edge,.18*s,[1,.34,.29],4*s);
   for(let j=0;j<4;j++){
     const [a,b]=edge[j];m.rod([a,b,z-7*s],[a,b,z+4*s],.13*s,[1,.3,.25],90,6)
   }
 }
 const c=run.ticks;
 const last=clamp(Math.floor(clock/(c[1]?.[0]||1)),0,c.length-1);
 const trail=c.slice(Math.max(0,last-600),last+1).map(t=>t.slice(1,4));trail.push(at);
 const goal=currentGoal();
 if(e){
   const age=clock-e.time,j=Math.max(0,Math.floor(age/e.dt));
   const next=e.path.slice(j);
   if(e.frontier&&e.nodes.length&&!e.indirect)dash([e.nodes.at(-1),goal],.136*s,[.65,.74,.83],4.4*s);
   dash(e.nodes.map(a=>V3.add(a,[0,0,.44*s])),.128*s,pale,2.65*s);
   for(let i=0;i<e.nodes.length;i+=2)m.band(V3.add(e.nodes[i],[0,0,.49*s]),.45*s,.32*s,pale,90,9);
   if(e.frontier&&e.nodes.length)m.band(e.nodes.at(-1),1.65*s,.34*s,cream);
   const grant=releaseAt();
   if(grant){
     let walked=0;
     for(let l=1;l<next.length;l++){
       const a=next[l-1],b=next[l],h=Math.hypot(...V3.sub(b,a));
       if(h>.02&&walked%(6*s)<3.5*s)m.rod(a,b,.195*s,cream,90,5);
       walked+=h;
     }
     line(grant.path,.46*s,[.57,.8,1]);
     if(grant.brake.length){
       line(grant.brake,.34*s,[1,.5,.54]);
       m.band(grant.brake.at(-1),1.4*s,.23*s,[1,.5,.54])
     }
   }else line(next,.305*s,cream,2);
   if(e.seam){
     const kept=e.seam.retained||0,split=Math.round(kept/e.dt);
     if(age<kept)line(e.path.slice(j,split+1),.39*s,cool,2);
     if(age<kept+e.seam.duration+.5)
       line(e.path.slice(Math.max(split,j),Math.round((kept+e.seam.duration)/e.dt)+1),.375*s,pink,2);
   }
   if(age>=0&&age<2.3&&e.path.length){
     const prev=run.events[getIndex(run.events,clock)-1];
     if(prev){
       const start=Math.max(0,Math.floor((e.time-prev.time)/prev.dt));
       line(prev.path.slice(start),(.19-.065*age)*s,[.97,.48,.4],3)
     }
     if(prev)m.band(e.path[0],s*2.3,s*.17*(1-age/2.3),cream)
   }
 }
 line(trail,.31*s,cool,2);
 for(const compare of DATA.runs){
   if(compare===run)continue;
   const other=compare.ticks,p=other[Math.min(other.length-1,Math.round(clock/(other[1]?.[0]||1)))].slice(1,4);
   if(Math.hypot(...V3.sub(at,p))>2)m.band(p,2.7*s,.25*s,pink)
 }
 if(goal){
   const search=currentSearch();
   if(search?.cue&&search.det){
     const base=V3.add(search.det.point,[0,0,1]);
     m.band(base,6.8,.62,search.leg?cool:pink);
     m.band(base,9.2+Math.sin(clock*2)*.6,.3,cream);
   }else if(search?.locked){
     const loc=run.search.find(x=>x.locked&&x.det)?.det.point;
     if(loc){
        const anchor=[goal[0],goal[1],loc[2]+.85];
        m.band(anchor,9.15,.74,cool);
        dash([anchor,goal],.17,[.97,.91,.45],4);
        m.band(anchor,12+Math.sin(clock*3)*.9,.34,cream)
     }
   }else if(search?.det){
     m.band(V3.add(search.det.point,[0,0,.95]),9.15,.64,pink)
   }
   m.band(goal,3.9*s,.55*s,cream);
   m.band(goal,s*2.6,s*.18,cream);
   m.rod(goal,V3.add(goal,[0,0,5.7*s]),.14*s,cream);
   m.rod(V3.add(goal,[0,0,5.7*s]),V3.add(goal,[0,0,7.2*s]),1.04*s,cream,90,6,.03)
 }
 const gx=Math.round((at[0]-g.x0)/g.cell),gy=Math.round((at[1]-g.y0)/g.cell);
 const under=worldCell(gx+gy*g.width);
 if(under&&under[2]<at[2]){
   const spot=[at[0],at[1],under[2]+.12];
   dash([spot,at],.065*s,[.59,.97,.94],1.65*s);
   m.band(spot,2.2*s,.24*s,cool)
 }
 airplane(m,row,clamp(1.53*s,.83,2.75))
}
function photoTexture(gl){
 const texture=gl.createTexture();gl.bindTexture(gl.TEXTURE_2D,texture);
 for(const name of [gl.TEXTURE_MIN_FILTER,gl.TEXTURE_MAG_FILTER])gl.texParameteri(gl.TEXTURE_2D,name,gl.LINEAR);
 for(const name of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T])gl.texParameteri(gl.TEXTURE_2D,name,gl.CLAMP_TO_EDGE);
 gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,1,1,0,gl.RGBA,gl.UNSIGNED_BYTE,new Uint8Array([0,0,0,255]));
 let source=null,ready=false;
 return function(image,mime="image/jpeg"){
   if(source===image)return ready;
   source=image;ready=false;
   if(image){
     const img=new Image();img.onload=()=>{
       if(source!==image||gl.isContextLost())return;
       gl.bindTexture(gl.TEXTURE_2D,texture);gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,img);
       ready=true;feedKey="";draw()
     };
     img.src="data:"+mime+";base64,"+image
   }
   return false
 }
}
function makeChase(){
 const canvas=$("orbit");
 const gl=canvas.getContext("webgl",{alpha:false,depth:true,antialias:true});
 if(!gl)return null;
 const program=gl.createProgram();
 for(const [source,type] of [[skyVert,gl.VERTEX_SHADER],[skyFrag,gl.FRAGMENT_SHADER]]){
   const shader=gl.createShader(type);gl.shaderSource(shader,source);gl.compileShader(shader);
   if(!gl.getShaderParameter(shader,gl.COMPILE_STATUS)){
     console.warn(gl.getShaderInfoLog(shader));return null
   }
   gl.attachShader(program,shader);gl.deleteShader(shader)
 }
 gl.linkProgram(program);
 if(!gl.getProgramParameter(program,gl.LINK_STATUS)){console.warn(gl.getProgramInfoLog(program));return null}
 gl.useProgram(program);
 const fmt=[["pos",3,0],["normal",3,12],["ink",3,24],["cls",1,36]].map(([n,b,o])=>[gl.getAttribLocation(program,n),b,o]);
 for(const [loc] of fmt)gl.enableVertexAttribArray(loc);
 const u={};
 for(const name of ["eye","cvRight","cvLook","cvUp","aspect","invtan","tick","cell","planeDist","fogColor","focus","farPlane","bounds","photo"])u[name]=gl.getUniformLocation(program,name);
 const photo=photoTexture(gl);
 const mesh=new Mesh(),base=gl.createBuffer(),motion=gl.createBuffer();
 gl.enable(gl.DEPTH_TEST);
 let old="",count=0;
 const drawBuffer=(buf,num,strip=false)=>{
   gl.bindBuffer(gl.ARRAY_BUFFER,buf);
   for(const [loc,b,o] of fmt)gl.vertexAttribPointer(loc,b,gl.FLOAT,false,40,o);
   gl.drawArrays(strip?gl.TRIANGLE_STRIP:gl.TRIANGLES,0,num)
 };
 return function(row,e){
   if(gl.isContextLost())return false;
   const dpi=Math.min(window.devicePixelRatio||1,1.65,1440/Math.max(1,canvas.clientWidth));
   const w=Math.max(1,Math.round(canvas.clientWidth*dpi)),h=Math.max(1,Math.round(canvas.clientHeight*dpi));
   if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h}
   const g=run.grid,at=row.slice(1,4),rot=chaseBearing(run.ticks,clock,row[4])+chaseYaw,inc=chaseTilt,C=Math.cos,S=Math.sin;
   const look=[C(inc)*C(rot),C(inc)*S(rot),-S(inc)],right=[S(rot),-C(rot),0],up=V3.cross(right,look);
   const dist=clamp((62+Math.min(75,Math.max(0,(run.limits.z_max>80?55:run.limits.z_min)-8)))*zoom,23,204);
   const focus=V3.add(at,V3.mul([C(rot),S(rot),-.34],dist*.108));
   const eye=V3.add(focus,V3.mul(look,-dist));
   const surveyed=layer==="world"&&run.truth.city;
   const fog=localMap()?[.055,.145,.192]:run.truth.photo?[.63,.73,.75]:[.38,.54,.60];
   gl.viewport(0,0,w,h);gl.clearColor(...fog,1);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
   if(surveyed){
     if(!cityWorld)cityWorld=City3D.renderer(gl,{atlas:atlasURL,refresh:()=>{feedKey="";draw()}});
     const cam={eye,right,down:up.map(x=>-x),look,scale:[1.83*h/w,1.83],clip:[1.00008,-.800032],focal:.915*h};
     cityWorld.scene(surveyed,cam,nearViews);
     gl.useProgram(program);for(const [loc] of fmt)gl.enableVertexAttribArray(loc)
   }
   for(const [name,value] of [["eye",eye],["cvRight",right],["cvLook",look],["cvUp",up],["focus",focus],["fogColor",fog]])gl.uniform3fv(u[name],value);
   gl.uniform4f(u.bounds,...meshBounds(run));
   gl.uniform1f(u.invtan,1.83);gl.uniform1f(u.aspect,w/h);gl.uniform1f(u.planeDist,dist);
   gl.uniform1f(u.tick,row[0]);gl.uniform1f(u.cell,g.cell);gl.uniform1f(u.farPlane,dist+(run.truth.photo&&layer==="world"?470:240));
   gl.uniform1f(u.photo,!run.truth.city&&photo(run.truth.photo)&&layer==="world"?1:0);
   const urban=layer==="world"&&run.truth.mesh;
   const key=[index,layer,localMap()?mapIndex:0,Math.round(at[0]/48),Math.round(at[1]/48)].join("_");
   if(!surveyed&&key!==old){
     old=key;
     gl.bindBuffer(gl.ARRAY_BUFFER,base);
     if(urban){
       const data=cityMesh(run,at);count=data.length/10;
       gl.bufferData(gl.ARRAY_BUFFER,data,gl.STATIC_DRAW)
     }else{
       columnMesh(mesh,run,at);count=mesh.size/10;
       gl.bufferData(gl.ARRAY_BUFFER,mesh.data.subarray(0,mesh.size),gl.STATIC_DRAW)
     }
   }
   if(!surveyed)drawBuffer(base,count,urban);
   overlays(mesh,row,e,dist);
   gl.bindBuffer(gl.ARRAY_BUFFER,motion);
   gl.bufferData(gl.ARRAY_BUFFER,mesh.data.subarray(0,mesh.size),gl.DYNAMIC_DRAW);
   drawBuffer(motion,mesh.size/10);
   return true
 }
}
// Time-based circular mean for the trailing camera only. The airframe, POV
// feeds and engineering traces always use the actual simulated attitude.
function chaseBearing(ticks,t,fallback){
 const dt=ticks[1]?.[0]||1, i=t/dt, extent=1.35/dt;
 let x=0,y=0;
 for(let k=Math.max(0,Math.ceil(i-extent));k<=Math.min(ticks.length-1,i+extent);k++){
   const weight=1+Math.cos(Math.PI*(k-i)/extent);
   x+=weight*Math.cos(ticks[k][4]);y+=weight*Math.sin(ticks[k][4])
 }
 return Math.hypot(x,y)>1e-5?Math.atan2(y,x):fallback
}
let chaseYaw=.44,chaseTilt=.58,zoom=1,chase,angle=query.get("angle")==="map2d"?"map2d":"chase";
let drag=null;
const orbit=$("orbit");
function angleControls(){
 const is3d=angle==="chase";
 $("map").hidden=is3d;orbit.hidden=!is3d;$("orbitTools").hidden=!is3d;
 $("hud").hidden=!is3d;
 orbit.setAttribute("aria-label",label("chase"));
 txt("reset",pick("Recenter","回正"));$("reset").title=pick("Drag to turn · scroll to zoom","拖动旋转 · 滚轮缩放");
 $("closer").setAttribute("aria-label",pick("Zoom in","放大"));$("wider").setAttribute("aria-label",pick("Zoom out","缩小"));
 segments("angles",chase===null?["map2d"]:["chase","map2d"],angle,k=>{angle=k;angleControls();cache="";draw()})
}
function drawScene(row,e){
 if(angle==="chase"){
   if(chase===undefined)chase=makeChase();
   if(chase&&chase(row,e)){
     txt("extra",layer==="risk"?bandLegend():layer==="seen"?pick("Dark grid · unknown","深色网格 · 未知"):layer==="cost"?pick("Orange · cost / Red · ban","橙 · 高代价 / 红 · 禁飞"):pick("Full scene","全场景"));
     const hdg=(Math.round(90-row[4]*180/Math.PI)+360)%360;
     txt("hud","HDG "+String(hdg).padStart(3,"0")+"°   ·   "+format(row[5])+" m/s   ·   Z "+format(row[3])+" m");
     return
   }
   chase=null;angle="map2d";angleControls()
 }
 drawMap(row,e)
}
orbit.onpointerdown=ev=>{orbit.setPointerCapture(ev.pointerId);drag=[ev.clientX,ev.clientY,chaseYaw,chaseTilt]};
orbit.onpointermove=ev=>{if(!drag)return;chaseYaw=drag[2]-(ev.clientX-drag[0])*.009;chaseTilt=clamp(drag[3]+(ev.clientY-drag[1])*.007,.12,1.52);draw()};
orbit.onlostpointercapture=()=>{drag=null};
orbit.onwheel=ev=>{if(embed&&!ev.shiftKey)return;ev.preventDefault();zoom=clamp(zoom*Math.exp(.0015*ev.deltaY),.38,2.45);draw()};
$("reset").onclick=()=>{chaseYaw=.44;chaseTilt=.58;zoom=1;draw()};
$("closer").onclick=()=>{zoom=Math.max(.38,zoom*.80);draw()};
$("wider").onclick=()=>{zoom=Math.min(2.45,zoom*1.25);draw()};
orbit.ondblclick=$("reset").onclick;
orbit.addEventListener("webglcontextlost",ev=>{ev.preventDefault();angle="map2d";angleControls();draw()});
orbit.addEventListener("webglcontextrestored",()=>{chase=undefined;angleControls();draw()});
