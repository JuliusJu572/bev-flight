// Surveyed city mesh renderer. Works in a self-contained replay and the map viewer.
const City3D=(()=>{
 const material=__CITY_MATERIAL__, detail=__CITY_DETAIL__;
 const treeVert=__TREE_VERT__, treeFrag=__TREE_FRAG__;
 const bytes=s=>{
   const raw=atob(s), a=new Uint8Array(raw.length);
   for(let i=0;i<a.length;i++)a[i]=raw.charCodeAt(i);
   return a
 };
 const unzip=async a=>new Uint8Array(await new Response(
   new Blob([a]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer());
 async function picture(url) {
    const image=new Image();image.decoding="async";image.src=url;
    await image.decode();return image
 }
 // Only the optional 10 cm window is split out of GitHub Pages. The
 // release gallery contains the exact same images alongside the base atlas.
 async function detailPatch(atlas,tile,x,y,isAvif){
    if(!/^\d{4}-\d{4}$/.test(tile)||x<0||y<0||x>4||y>4)throw Error("Invalid patch");
    const rel=tile+"/photo-"+x+"-"+y+(isAvif?".avif":".jpg");
    if(!isAvif)return picture(atlas+rel);
    if(location.origin==="https://juliusju572.github.io"&&location.pathname.startsWith("/bev-flight/")){
       // Fetch only imagery from the same release. No executable code, flight
       // history or telemetry is exchanged. Failure leaves the 0.5 m base.
       const response=await fetch("https://raw.githubusercontent.com/JuliusJu572/bev-flight/v0.2.0/textures/"+rel,
          {credentials:"omit",referrerPolicy:"no-referrer"});
       if(!response.ok)throw Error("Unavailable high resolution tile");
       const uri=URL.createObjectURL(new Blob([await response.arrayBuffer()],{type:"image/avif"}));
       try{return await picture(uri)}finally{URL.revokeObjectURL(uri)}
    }
    // python -m http.server from the repository root or serve.py in
    // the self-contained viewer, whose HTTP root is the bundled docs/.
    const root=new URL(atlas,location.href);
    if(root.pathname.endsWith("/docs/atlas/"))return picture(new URL("../../textures/"+rel,root).href);
    return picture(atlas+rel)
 }
 async function restore(city,photo){
    if(city.vbo)return;
    const [raw,ortho,shadow]=await Promise.all([
      unzip(bytes(city.geometry)),picture("data:"+(city.photo_mime||"image/jpeg")+";base64,"+photo),
      picture("data:image/png;base64,"+city.shadow)
    ]);
    const vertices=city.web_codec==="BFV2"?restoreVertices(raw,city.triangles):raw;
    if(vertices.length!==city.triangles*36)throw Error("Invalid city mesh");
    city.vbo=vertices;city.ortho=ortho;city.shade=shadow;
    city.canopy=bytes(city.foliage);
    if(city.region) {
        const r=city.region;
        [r.texture,r.heights]=await Promise.all([picture("data:image/jpeg;base64,"+r.photo),unzip(bytes(r.z))]);
        delete r.photo;delete r.z
    }
    delete city.geometry;delete city.shadow;delete city.foliage
 }
 async function fetchRegion(prefix){
    const read=async(name,kind)=>{
       const response=await fetch(prefix+name);
       if(!response.ok)throw Error(name+" "+response.status);
       return response[kind]()
    };
    const [catalog,info,elev,texture]=await Promise.all([read("index.json","json"),
       read("horizon.json","json"),read("elevation.gz","arrayBuffer"),picture(prefix+"horizon.jpg")]);
    const a=new Uint8Array(elev),heights=a[0]===31&&a[1]===139?await unzip(a):a;
    if(heights.length!==2*(1000*info.size/info.step+1)**2)throw Error("Invalid terrain");
    return {...info,texture,heights,detail:catalog.detail||[]}
 }
 function restoreVertices(raw,triangles){
   const view=new DataView(raw.buffer,raw.byteOffset,raw.byteLength);
   if(raw.length<16||view.getUint32(0)!==0x42465632)throw Error("Unknown atlas encoding");
   const n=view.getUint32(4,true),sizes=[view.getUint32(8,true),view.getUint32(12,true)];
   if(n!==triangles*3||sizes.some(v=>v<1||v>n)||raw.length!==16+6*(n+sizes[0]+sizes[1]))throw Error("Invalid mesh dimensions");
   // Restore each attribute dictionary once in the decompressed buffer.
   // Distinct position and normal indices preserve sharp building edges.
   const result=new Uint8Array(12*n);
   let base=16;
   for(let slot=0;slot<2;slot++){
     const m=sizes[slot],indices=base+6*m;
     if(!slot)for(let axis=0;axis<3;axis++){
        const start=base+axis*2*m;
        let value=0;
        for(let j=0;j<m;j++){
          value=(value+raw[start+j]+(raw[start+m+j]<<8))&65535;
          raw[start+j]=value;raw[start+m+j]=value>>8
        }
     }
     let used=0;
     for(let v=0;v<n;v++){
        const off=indices+v;
        const back=raw[off]+(raw[off+n]<<8)+(raw[off+2*n]<<16);
        const item=back?used-back:used++;
        if(item<0||item>=m)throw Error("Invalid atlas index");
        const start=v*12+slot*6,key=base+item;
        result[start]=raw[key];result[start+1]=raw[key+m];result[start+2]=raw[key+2*m];
        result[start+3]=raw[key+3*m];result[start+4]=raw[key+4*m];result[start+5]=raw[key+5*m];
     }
     if(used!==m)throw Error("Unused atlas vertex");
     base=indices+3*n;
   }
   return result
 }
 async function fetchTile(prefix,tile){
   const url=prefix+tile+"/";
   async function get(file,method){
     const response=await fetch(url+file);
     if(!response.ok)throw Error(tile+" "+file+" "+response.status);
     return response[method]()
   }
   const [city,vertices,ortho,shade,canopy]=await Promise.all([
     get("geometry.json","json"),get("geometry.gz","arrayBuffer"),picture(url+"ortho.avif").catch(()=>picture(url+"ortho.jpg")),
     picture(url+"shadow.png"),get("trees.bin","arrayBuffer")
   ]);
   const compressed=new Uint8Array(vertices);
   const raw=compressed[0]===31&&compressed[1]===139?await unzip(compressed):compressed;
   const vbo=city.web_codec==="BFV2"?restoreVertices(raw,city.triangles):raw;
   if(vbo.length!==city.triangles*36)throw Error("Truncated city geometry");
   return Object.assign(city,{vbo,ortho,shade,canopy:new Uint8Array(canopy)})
 }
 const vert=`
precision highp float;
attribute vec3 coord, normal;
attribute float materialIndex, extra;
uniform vec3 eye, rightAxis, downAxis, frontAxis;
uniform vec2 scale, clip;
varying vec3 pos, n;
varying float kind, aux;
void main(){
    pos=coord/32.-vec3(512.,512.,128.);
    vec3 ray=pos-eye;
    n=normal/127.;
    kind=materialIndex;aux=extra;
    float z=dot(frontAxis,ray);
    gl_Position=vec4(scale*vec2(dot(rightAxis,ray),-dot(downAxis,ray)),clip.x*z+clip.y,z);
}`;
 const frag=`
varying vec3 pos, n;
varying float kind, aux;
uniform vec3 eye;
void main(){
    if (min(pos.x,pos.y)<0.||max(pos.x,pos.y)>=1000.||kind>75.)discard;
    gl_FragColor=vec4(shadeDetailed(pos,n,kind,aux,eye,length(pos-eye)),1.);
}`;
 const skyV=`precision highp float;
attribute vec2 corner;
varying vec2 ndc;
void main(){ndc=corner;gl_Position=vec4(corner,.999999,1.);}`;
 const skyF=`
varying vec2 ndc;
uniform vec3 rightAxis, downAxis, frontAxis;
void main(){gl_FragColor=vec4(cityAtmosphere(normalize(frontAxis+ndc.x*rightAxis-ndc.y*downAxis)),1.);}`;
 const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
 function planes({right,down,look,scale}){
    return [look, ...[right,down].flatMap((d,i)=>[1,-1].map(s=>look.map((x,k)=>x+s*scale[i]*d[k])))]
 }
 function visible(bounds,eye,planes){
   const [x,y,z,X,Y,Z]=bounds;
   return planes.every(a=>dot(a,[(a[0]>0?X:x)-eye[0],(a[1]>0?Y:y)-eye[1],(a[2]>0?Z:z)-eye[2]])>-.1)
 }
 function compile(gl,vs,fs){
   const program=gl.createProgram();
   for(const [code,type] of [[vs,gl.VERTEX_SHADER],[fs,gl.FRAGMENT_SHADER]]){
      const shader=gl.createShader(type);gl.shaderSource(shader,code);gl.compileShader(shader);
      if(!gl.getShaderParameter(shader,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(shader));
      gl.attachShader(program,shader);gl.deleteShader(shader)
   }
   gl.linkProgram(program);
   if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(program));
   const u={},a={};
   for(let i=0;i<gl.getProgramParameter(program,gl.ACTIVE_UNIFORMS);i++){
      const name=gl.getActiveUniform(program,i).name;u[name]=gl.getUniformLocation(program,name)
   }
   for(let i=0;i<gl.getProgramParameter(program,gl.ACTIVE_ATTRIBUTES);i++){
      const name=gl.getActiveAttrib(program,i).name;a[name]=gl.getAttribLocation(program,name)
   }
   return {program,u,a}
 }
 function renderer(gl,{atlas=null,refresh=()=>{},density=32}={}){
   const derivatives=gl.getExtension("OES_standard_derivatives");
   const header=(derivatives?"#extension GL_OES_standard_derivatives : enable\n":"")+
       "precision highp float;\n"+material+"\n"+(derivatives?detail:detail.replaceAll("fwidth(g)","vec2(.06)").replaceAll("fwidth(g.x)",".06").replaceAll("fwidth(g.y)",".06"))+"\n";
   const city=compile(gl,vert,header+frag),sky=compile(gl,skyV,header+skyF);
   const trees=compile(gl,"precision highp float;\n#define ATTR attribute\n#define VARY varying\n"+treeVert,
     "precision highp float;\n#define VARY varying\n"+treeFrag.replace("TREEOUT","gl_FragColor=vec4(c,1.);"));
   const extend=gl.getExtension("EXT_texture_filter_anisotropic");
   const upload=arr=>{
     const b=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,b);gl.bufferData(gl.ARRAY_BUFFER,arr,gl.STATIC_DRAW);return b
   };
   const quad=upload(new Float32Array([-1,-1,3,-1,-1,3]));
   const maxSlots=gl.getParameter(gl.MAX_VERTEX_ATTRIBS);
   const active=new Map();
   function texture(image,size=0){
     const tex=gl.createTexture();gl.bindTexture(gl.TEXTURE_2D,tex);
     gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.LINEAR);
     for(const axis of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T])gl.texParameteri(gl.TEXTURE_2D,axis,gl.CLAMP_TO_EDGE);
     let source=image;
     if(size&&image.width!==size){
       source=document.createElement("canvas");source.width=source.height=size;
       source.getContext("2d").drawImage(image,0,0,size,size)
     }
     gl.texImage2D(gl.TEXTURE_2D,0,gl.RGB,gl.RGB,gl.UNSIGNED_BYTE,source);
     if(size){
       gl.generateMipmap(gl.TEXTURE_2D);
       if(extend)gl.texParameterf(gl.TEXTURE_2D,extend.TEXTURE_MAX_ANISOTROPY_EXT,Math.min(4,gl.getParameter(extend.MAX_TEXTURE_MAX_ANISOTROPY_EXT)))
     }
     gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,size?gl.LINEAR_MIPMAP_LINEAR:gl.LINEAR);
     return tex
   }
   function bind(tex,unit){
      gl.activeTexture(gl.TEXTURE0+unit);gl.bindTexture(gl.TEXTURE_2D,tex)
   }
   function create(data){
     const seed=new Uint16Array(data.canopy.buffer,data.canopy.byteOffset,data.canopy.byteLength/2);
     const total=seed.length/6*density, foliage=new Uint16Array(total*8);
     let k=0;
     for(let i=0;i<seed.length;i+=6){
       for(let j=0;j<density;j++){
         for(let n=0;n<6;n++)foliage[k++]=seed[i+n];
         foliage[k++]=j;foliage[k++]=density
       }
     }
     const obj={mesh:upload(data.vbo),leaves:upload(foliage),total,
       ortho:texture(data.ortho,2048),shade:texture(data.shade)};
     active.set(data,obj);
     return obj
   }
   function trim(keep){
      for(const [data,o] of active)if(!keep.includes(data)){
         gl.deleteBuffer(o.mesh);gl.deleteBuffer(o.leaves);gl.deleteTexture(o.ortho);gl.deleteTexture(o.shade);active.delete(data)
      }
   }
   // Just one four-patch 10 cm window. A missing optional texture leaves the
   // embedded orthophoto in place, including when the HTML is opened offline.
   let high=null,wanted="",pending=null,allowHD=true,failed=new Set();
   function enhance(data,cam){
     if(!atlas||!allowHD||failed.has(data.tile)||!data.detail)return;
     const dist=Math.max(30,Math.min(135,cam.eye[2]/Math.max(.25,-cam.look[2])));
     const axis=[0,1].map(k=>Math.min(3,Math.max(0,Math.round((cam.eye[k]+cam.look[k]*dist-200)/200))));
     const key=[data.tile,...axis].join("/");
     wanted=key;
     if(pending||high?.key===key)return;
     const span=Math.min(4096,gl.getParameter(gl.MAX_TEXTURE_SIZE));
     const sheet=document.createElement("canvas");sheet.width=sheet.height=span;
     const ctx=sheet.getContext("2d",{alpha:false});
     pending=Promise.all([0,1,2,3].map(async i=>{
        const a=i%2,b=i>>1;
        const img=await detailPatch(atlas,data.tile,axis[0]+a,axis[1]+b,data.ortho.src.endsWith(".avif"));
        ctx.drawImage(img,a*span/2,(1-b)*span/2,span/2,span/2)
     })).then(()=>{
       if(gl.isContextLost()||key!==wanted)return;
       if(high)gl.deleteTexture(high.tex);
       high={tex:texture(sheet,span),tile:data.tile,key,area:[axis[0]*200,axis[1]*200,.0025,.0025]}
     }).catch(()=>failed.add(data.tile)).finally(()=>{
       sheet.width=sheet.height=1;pending=null;refresh()
     })
   }
   const enable=(i,n,type,stride,offset)=>{
     gl.enableVertexAttribArray(i);gl.vertexAttribPointer(i,n,type,false,stride,offset)
   };
   function attributes(){
     for(let i=0;i<maxSlots;i++)gl.disableVertexAttribArray(i)
   }
   function prepare(p,cam){
     gl.useProgram(p.program);
     const {u}=p;
     for(const [name,v] of [["eye",cam.eye],["rightAxis",cam.right],["downAxis",cam.down],["frontAxis",cam.look]])gl.uniform3fv(u[name],v);
     gl.uniform2fv(u.scale,cam.scale);gl.uniform2fv(u.clip,cam.clip||[1.00008,-.800032])
   }
   __CITY_FAR__
   function begin(cam){
     const u=sky.u;
     gl.disable(gl.BLEND);gl.disable(gl.CULL_FACE);gl.disable(gl.DEPTH_TEST);
     attributes();gl.useProgram(sky.program);
     gl.uniform3fv(u.rightAxis,cam.right.map(x=>x/cam.scale[0]));
     gl.uniform3fv(u.downAxis,cam.down.map(x=>x/cam.scale[1]));
     gl.uniform3fv(u.frontAxis,cam.look);
     gl.bindBuffer(gl.ARRAY_BUFFER,quad);enable(sky.a.corner,2,gl.FLOAT,8,0);
     gl.drawArrays(gl.TRIANGLES,0,3);
     gl.enable(gl.DEPTH_TEST)
   }
   function tile(data,cam,near=true){
     if(near&&data.region)distancePass(data,cam);
     const cuts=planes(cam);
     if(!visible([0,0,-128,1000,1000,640],cam.eye,cuts))return;
     const v=active.get(data)||create(data);
     if(near)enhance(data,cam);
     const {u,a}=city;
     prepare(city,cam);attributes();
     gl.bindBuffer(gl.ARRAY_BUFFER,v.mesh);
     enable(a.coord,3,gl.UNSIGNED_SHORT,12,0);enable(a.normal,3,gl.BYTE,12,6);
     enable(a.materialIndex,1,gl.UNSIGNED_BYTE,12,9);enable(a.extra,1,gl.UNSIGNED_SHORT,12,10);
     const sharp=allowHD&&high?.tile===data.tile;
     bind(v.ortho,0);bind(v.shade,1);bind(sharp?high.tex:v.ortho,2);
     gl.uniform1i(u.cityOrtho,0);gl.uniform1i(u.cityShadow,1);gl.uniform1i(u.cityDetail,2);
     gl.uniform1f(u.detailPixels,sharp?4096:0);
     gl.uniform4fv(u.detailArea,sharp?high.area:[0,0,0,0]);
     for(const [start,n,...box] of data.patches)
        if(visible(box,cam.eye,cuts))gl.drawArrays(gl.TRIANGLES,start,n);
     prepare(trees,cam);attributes();
     gl.uniform1f(trees.u.focal,cam.focal);
     gl.bindBuffer(gl.ARRAY_BUFFER,v.leaves);
     enable(trees.a.trunk,3,gl.UNSIGNED_SHORT,16,0);
     enable(trees.a.crown,3,gl.UNSIGNED_SHORT,16,6);
     enable(trees.a.element,2,gl.UNSIGNED_SHORT,16,12);
     gl.drawArrays(gl.POINTS,0,v.total);
     attributes();gl.activeTexture(gl.TEXTURE0)
   }
   function scene(data,cam,nearby=[]){
     trim([data,...nearby.map(n=>n.data)]);
     cam.occupied=nearby;
     begin(cam);tile(data,cam);
     for(const n of nearby){
       const local=[cam.eye[0]-1000*n.dx,cam.eye[1]-1000*n.dy,
                    cam.eye[2]+data.datum_m-n.data.datum_m];
       tile(n.data,{...cam,eye:local},false)
     }
   }
   async function ready(){
     for(let i=0;i<3&&pending;i++)await pending;
     if(land?.loaded)await land.loaded
   }
   return {begin,tile,trim,scene,ready,hasDetail:tileKey=>!!high&&(!tileKey||tileKey===high.tile),
      enableDetail:b=>{allowHD=b;if(!b){wanted="";if(high)gl.deleteTexture(high.tex);high=null}}}
 }
 return {restore,fetchTile,fetchRegion,renderer,visible,planes}
})();
