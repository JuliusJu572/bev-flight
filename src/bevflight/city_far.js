// Display terrain and the actual, coarser, neighbouring Swiss roof geometry.
// No values from this pass are exposed to the online map or detector.
const distant=compile(gl,`
precision highp float;
attribute vec3 terrain;
attribute float packedType;
uniform vec3 eye, rightAxis, downAxis, frontAxis, offset;
uniform vec2 scale, clip;
uniform float house;
varying vec3 pos;
varying vec2 style;
void main(){
    pos=terrain*(house>.5?.5:1.)+offset;
    vec3 ray=pos-eye;
    float z=dot(frontAxis,ray);
    float code=packedType<0.?packedType+65536.:packedType;
    style=vec2(mod(floor(code/256.),16.),floor(code/4096.)/15.);
    gl_Position=vec4(scale*vec2(dot(rightAxis,ray),-dot(downAxis,ray)),clip.x*z+clip.y,z);
}`,`
precision highp float;
uniform sampler2D garden;
uniform vec3 eye;
uniform vec3 extent;
uniform vec2 hotA,hotB,hotC;
uniform float house;
varying vec3 pos;
varying vec2 style;
void main(){
    vec2 a=pos.xy-hotA,b=pos.xy-hotB,c=pos.xy-hotC;
    if(min(pos.x,pos.y)>=2.&&max(pos.x,pos.y)<998.)discard;
    if((min(a.x,a.y)>2.&&max(a.x,a.y)<998.)||(min(b.x,b.y)>2.&&max(b.x,b.y)<998.)||
       (min(c.x,c.y)>2.&&max(c.x,c.y)<998.))discard;
    vec2 uv=(pos.xy-extent.xy)/extent.z;
    vec3 albedo=texture2D(garden,vec2(uv.x,1.-uv.y)).rgb;
    if(house>.5) {
      if(style.x<.5) albedo=mix(albedo,vec3(.43,.392,.357),.31);
      else {
         float tone=fract(style.x*.319);
         float bands=smoothstep(.09,.19,abs(fract(pos.z/3.35)-.5));
         float glass=mix(.35,1.,bands);
         float windows=step(.49,fract((pos.x+pos.y*.788)/2.9));
         albedo=mix(vec3(.725,.776,.785),vec3(.861,.751,.565),tone);
         albedo*=mix(mix(1.,glass,windows),.79,smoothstep(480.,1250.,length(pos-eye)));
      }
      albedo*=style.y;
    }
    float d=length(pos-eye);
    float haze=1.-exp(-.00029*d-.000000232*d*d);
    gl_FragColor=vec4(mix(albedo,vec3(.807,.865,.917),haze),1.);
}`);
let land=null;
const farCache=new Map();
async function farBlock(path){
   if(!farCache.has(path))farCache.set(path,(async()=>{
     const res=await fetch(path);
     if(!res.ok)return null;
     const input=new Uint8Array(await res.arrayBuffer());
     let raw=input[0]===31&&input[1]===139?await unzip(input):input;
     if(raw.byteLength%24)throw Error("Invalid background triangle count");
     const src=new Int16Array(raw.buffer,raw.byteOffset,raw.byteLength/2),out=new Int16Array(src.length);
     const count=src.length/4;
     for(let k=0;k<4;k++)for(let i=0;i<count;i++)out[4*i+k]=src[k*count+i];
     return out
   })().catch(()=>null));
   while(farCache.size>12)farCache.delete(farCache.keys().next().value);
   return farCache.get(path)
}
function makeLand(data){
   if(land){
      gl.deleteBuffer(land.points);gl.deleteBuffer(land.elements);gl.deleteTexture(land.photo);
      for(const b of land.blocks)gl.deleteBuffer(b.buffer)
   }
   const r=data.region,[tx,ty]=data.tile.split("-").map(Number),span=r.size*1000,
     ox=(r.west-tx)*1000,oy=(r.south-ty)*1000;
   const num=1000/r.step,N=num+1,row=r.size*num+1,grid=new Uint16Array(r.heights.buffer,r.heights.byteOffset,r.heights.byteLength/2);
   const points=new Float32Array(r.size*r.size*N*N*3),elements=new Uint16Array(num*num*6);
   const patches=[];let k=0;
   for(let y=0;y<num;y++)for(let x=0;x<num;x++){
      const i=y*N+x;
      for(const j of [i,i+1,i+N+1,i,i+N+1,i+N])elements[k++]=j
   }
   k=0;
   for(let j=0;j<r.size;j++)for(let i=0;i<r.size;i++){
      const a=ox+i*1000,b=oy+j*1000,first=k*4;
      let low=Infinity,high=-Infinity;
      for(let y=0;y<N;y++)for(let x=0;x<N;x++){
         const z=grid[(j*num+y)*row+i*num+x]*.1-data.datum_m-.48;
         points[k++]=a+x*r.step;points[k++]=b+y*r.step;points[k++]=z;
         low=Math.min(z,low);high=Math.max(z,high)
      }
      patches.push({first,box:[a,b,low,a+1000,b+1000,high]})
   }
   const result={key:data,points:upload(points),elements:gl.createBuffer(),count:elements.length,
      offset:[ox,oy,span],photo:texture(r.texture,2048),patches,blocks:[]};
   gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,result.elements);gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,elements,gl.STATIC_DRAW);
   if(atlas)result.loaded=(async()=>{
      const files=(await fetch(atlas+"far/index.json").then(r=>r.ok?r.json():null))?.files||{};
      const batch=[];
      for(let j=-1;j<=1;j++)for(let i=-1;i<=1;i++){
         const name=(tx+i)+"-"+(ty+j);
         if((!i&&!j)||!files[name])continue;
         batch.push(farBlock(atlas+"far/"+name+".gz").then(block=>{
            if(!block||land!==result||gl.isContextLost())return;
            const count=block.length/4;
            result.blocks.push({buffer:upload(block),count,offset:[i*1000,j*1000,-data.datum_m],
                 box:[i*1000,j*1000,-260,i*1000+1000,j*1000+1000,450]})
         }))
      }
      await Promise.all(batch);refresh()
   })().catch(()=>{});
   return result
}
function distancePass(data,cam){
   if(land?.key!==data)land=makeLand(data);
   const cuts=planes(cam),{u,a}=distant;
   prepare(distant,cam);attributes();
   gl.uniform3fv(u.extent,land.offset);gl.uniform1f(u.house,0);
   for(let i=0;i<3;i++){
      const p=cam.occupied?.[i];
      gl.uniform2f([u.hotA,u.hotB,u.hotC][i],p?p.dx*1000:1e6,p?p.dy*1000:1e6)
   }
   gl.uniform3f(u.offset,0,0,0);gl.uniform1i(u.garden,0);bind(land.photo,0);
   gl.bindBuffer(gl.ARRAY_BUFFER,land.points);
   gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,land.elements);
   gl.vertexAttrib1f(a.packedType,0);
   for(const p of land.patches)if(visible(p.box,cam.eye,cuts)){
      enable(a.terrain,3,gl.FLOAT,12,p.first);
      gl.drawElements(gl.TRIANGLES,land.count,gl.UNSIGNED_SHORT,0)
   }
   gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,null);
   gl.uniform1f(u.house,1);
   for(const b of land.blocks)if(visible(b.box,cam.eye,cuts)){
      if(cam.occupied?.some(p=>p.dx*1000===b.offset[0]&&p.dy*1000===b.offset[1]))continue;
      gl.bindBuffer(gl.ARRAY_BUFFER,b.buffer);gl.uniform3fv(u.offset,b.offset);
      enable(a.terrain,3,gl.SHORT,8,0);enable(a.packedType,1,gl.SHORT,8,6);
      gl.drawArrays(gl.TRIANGLES,0,b.count)
   }
   attributes()
}
