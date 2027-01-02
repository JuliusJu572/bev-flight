
"use strict";
async function startReplay(encoded){
if(encoded&&Object.hasOwn(encoded,"catalogue")){
 const trial=encoded.catalogue||"";
 if(!/^[a-z0-9_-]{1,64}$/.test(trial))throw Error("Select a trial / 请选择一趟飞行");
 encoded={file:"trial-"+trial+".bev"}
}
let DATA=encoded;
if(encoded?.file){
  if(location.protocol==="file:")throw Error("Use the local web server or a standalone replay / 请用本地服务器打开网页，或使用单文件回放");
  const external=/^trial-(?:[ctfnsw]|d-across(?:_blocked)?)-[a-z0-9_-]+\.bev$/.test(encoded.file);
  const web=external&&location.origin==="https://juliusju572.github.io"&&location.pathname.startsWith("/bev-flight/");
  const checkout=external&&location.pathname.endsWith("/docs/demos/district.html");
  const dataURL=(web?"https://raw.githubusercontent.com/JuliusJu572/bev-flight/v0.2.0/recordings/":checkout?"../../recordings/":"")+encoded.file;
  const response=await fetch(dataURL,{credentials:"omit",referrerPolicy:"no-referrer"});
  if(!response.ok)throw Error(encoded.file+" "+response.status);
  const bytes=new Uint8Array(await response.arrayBuffer());
  if(web){
    const digests=await (await fetch("recordings.json")).json();
    const sha=Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256",bytes)), x=>x.toString(16).padStart(2,"0")).join("");
    if(sha!==digests[encoded.file])throw Error("Different log / 记录校验失败");
  }
  const stream=new Blob([bytes]).stream();
  DATA=await new Response(bytes[0]===31&&bytes[1]===139?stream.pipeThrough(new DecompressionStream("gzip")):stream).json();
}
if(typeof encoded==="string"){
  if(!("DecompressionStream" in window))throw Error("Use a recent browser with gzip support / 请升级浏览器");
  const s=atob(encoded), bytes=new Uint8Array(s.length);
  for(let i=0;i<bytes.length;i++)bytes[i]=s.charCodeAt(i);
  const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
  DATA=await new Response(stream).json();
}
if(DATA.display_tile){
  if(window.BEV_DISPLAY?.city?.tile!==DATA.display_tile)
    throw Error("Keep the shared/ directory next to the gallery HTML / 请一并保留 shared 目录");
  Object.assign(DATA.runs[0].truth,window.BEV_DISPLAY);
  delete window.BEV_DISPLAY;
}
// Surveyed city mesh renderer. Works in a self-contained replay and the map viewer.
const City3D=(()=>{
 const material="// Fragment material code shared between OpenGL (camera export) and WebGL (replay).\nuniform sampler2D cityOrtho;\nuniform sampler2D cityShadow;\nfloat cityHash(vec2 p) {\n    vec3 p3 = fract(vec3(p.xyx) * vec3(.1031,.1030,.0973));\n    p3 += dot(p3, p3.yzx + 33.33);\n    return fract((p3.x + p3.y) * p3.z);\n}\nfloat cityNoise(vec2 p) {\n    vec2 a = floor(p), b = fract(p);\n    b = b*b*(3.-2.*b);\n    return mix(mix(cityHash(a),cityHash(a+vec2(1.,0.)),b.x),\n               mix(cityHash(a+vec2(0.,1.)),cityHash(a+1.),b.x),b.y);\n}\nvec3 citySky(vec3 dir) {\n    vec3 sun = normalize(vec3(-1.,-1.,1.57));\n    float day = pow(max(0.,dot(dir,sun)),10.);\n    return mix(vec3(.80,.873,.919),vec3(.276,.57,.815),\n               smoothstep(-.13,.68,dir.z)) + day*vec3(.15,.125,.090);\n}\nvec3 cityWall(vec3 p, vec3 n, float style, float base, vec3 v, float dist) {\n    float k=fract(style*.382);\n    float u=dot(p.xy, normalize(vec2(-n.y,n.x)+vec2(.000001,0.)));\n    float h=p.z-base;\n    float rowHeight=mix(2.88,3.62,fract(style*.217));\n    vec2 grid=vec2(u/mix(2.17,3.5,k)+k*11.,h/rowHeight);\n    vec2 cell=floor(grid);\n    vec2 uv=fract(grid);\n    float pane=cityHash(cell+style*11.);\n    float halfW=mix(.23,.38,fract(style*.754));\n    float halfH=mix(.238,.315,fract(style*.316));\n    vec2 d=abs(uv-vec2(.5,.54))-vec2(halfW,halfH);\n    float aa=clamp(.005+dist*.00038,.006,.19);\n    float opening=1.-smoothstep(-aa,aa,max(d.x,d.y));\n    vec3 plaster=mix(vec3(.89,.855,.77),vec3(.72,.64,.54),k);\n    if (style<11.) plaster=mix(vec3(.57,.60,.614),vec3(.80,.795,.765),k);\n    if (style>58.) plaster=mix(vec3(.65,.415,.295),vec3(.75,.623,.51),k);\n    vec3 glass=mix(vec3(.094,.138,.176),vec3(.325,.426,.503),pane);\n    float blind=smoothstep(.64,.81,pane)*(1.-smoothstep(.75*pane,.76*pane+aa,uv.y));\n    glass=mix(glass,vec3(.616,.622,.588),blind);\n    glass+=.19*pow(1.-abs(dot(n,v)),3.);\n    float frame=1.-smoothstep(.012,.026+aa,min(abs(uv.x-.5),abs(max(d.x,d.y))));\n    glass=mix(glass,vec3(.74,.764,.755),frame*clamp(1.-2.*aa,0.,.9));\n    glass*=1.-.42*smoothstep(.54+halfH-.091,.54+halfH,uv.y);\n    float sill=1.-smoothstep(.015,.031+aa,abs(d.y-.034));\n    plaster*=1.-.24*sill*step(d.x,.052)*(1.-step(.5,uv.y));\n    plaster*=mix(.67,1.,smoothstep(0.,2.,h));\n    plaster*=.965+.046*cityNoise(vec2(u,h)*1.45);\n    vec3 wall=mix(plaster,glass,opening*smoothstep(.3,.76,h));\n    return mix(wall,mix(plaster,vec3(.32,.395,.456),4.*halfW*halfH),smoothstep(170.,490.,dist));\n}\nvec3 shadeCity(vec3 p,vec3 norm,float kind,float aux,vec3 eye,float dist) {\n    vec3 v=normalize(eye-p);\n    vec3 n=normalize(norm);\n    if (dot(n,v)<0.) n=-n;\n    vec3 sun=normalize(vec3(-1.,-1.,1.57));\n    float l=max(0.,dot(sun,n));\n    vec2 st=p.xy*.001;\n    vec3 tex=texture2D(cityOrtho,vec2(st.x,1.-st.y)).rgb;\n    float height=(texture2D(cityShadow,st).r*255.-24.)/1.5;\n    float occlusion=smoothstep(.8,2.7,height-p.z);\n    vec3 light=mix(vec3(.655,.724,.805),vec3(1.10,1.075,1.),l*(1.-occlusion));\n    vec3 col;\n    if (kind<1.5) {\n        col=tex*mix(vec3(1.),light,kind<.5?.24:.63);\n        col=pow(max(vec3(.001),col),vec3(.88,.906,.908));\n    } else if (kind<69.) {\n        col=cityWall(p,n,kind,aux/32.-128.,v,dist)*light;\n    } else if (kind<75.) {\n        col=vec3(.224,.188,.143)*light;\n    } else {\n        float x=floor(aux+.5);\n        vec3 tint=vec3(floor(x/2048.),mod(floor(x/32.),64.),mod(x,32.))/vec3(31.,63.,31.);\n        vec2 uv=p.xy+vec2(.476,.636)*p.z;\n        float noise=.54*cityNoise(uv*1.55)+.32*cityNoise(uv*4.1)+.14*cityNoise(uv*12.8);\n        col=mix(tint,.27*tex+vec3(.12,.19,.05),.28);\n        col*=mix(vec3(.61,.694,.62),vec3(1.31,1.36,1.03),.27+.73*l);\n        col*=.557+1.07*noise;\n    }\n    float fog=1.-exp(-.00049*dist-.00000075*dist*dist);\n    return mix(col,citySky(-v),fog);\n}\n", detail="// Visualization-only surface detail. Neither imagery outside the sensor\n// footprint nor the identifiers of these materials are fed to the aircraft.\nuniform sampler2D cityDetail;\nuniform vec4 detailArea; // lower left and inverse width, height in metres\nuniform float detailPixels;\nfloat cityCloud(vec2 x) {\n    mat2 turn=mat2(1.62,-1.16,1.16,1.62);\n    float f=.49*cityNoise(x);\n    x=turn*x; f+=.27*cityNoise(x);\n    x=turn*x; f+=.132*cityNoise(x);\n    x=turn*x; f+=.064*cityNoise(x);\n    x=turn*x; f+=.033*cityNoise(x);\n    return f;\n}\nvec3 cityAtmosphere(vec3 d) {\n    vec3 sky=mix(vec3(.815,.874,.921),vec3(.22,.52,.81),smoothstep(-.081,.49,d.z));\n    vec2 uv=d.xy/max(.03,d.z+.058)+vec2(10.,7.);\n    float clouds=cityCloud(uv*1.48+cityNoise(uv*2.9)*.21);\n    sky=mix(sky,vec3(.987,.980,.974),.82*smoothstep(.48,.738,clouds)*smoothstep(-.025,.23,d.z));\n    vec3 sun=normalize(vec3(-.54,-1.,1.47));\n    return sky+vec3(.21,.185,.143)*pow(max(0.,dot(d,sun)),12.);\n}\nvec3 aerial(vec2 xy, float range) {\n    vec2 st=xy*.001;\n    vec2 fine=(xy-detailArea.xy)*detailArea.zw;\n    vec2 edge=min(fine,1.-fine);\n    float hi=smoothstep(.002,.043,min(edge.x,edge.y))*step(1.,detailPixels);\n    vec3 base=texture2D(cityOrtho,vec2(st.x,1.-st.y)).rgb;\n    vec3 detail=texture2D(cityDetail,vec2(fine.x,1.-fine.y)).rgb;\n    return mix(base,detail,hi);\n}\nvec3 cityElevation(vec3 p,vec3 n,float k,float baseline,vec3 v,float dist) {\n    // Create different wall finishes without projecting the roof photo down the walls.\n    float u=dot(p.xy, normalize(vec2(-n.y,n.x)+vec2(.000001,0.)));\n    float h=p.z-baseline;\n    float r=fract(k*.7287);\n    float t=fract(k*.3593);\n    float aspect=fract(k*.6147);\n    float light=cityHash(vec2(k,floor((h+.15)/3.2)));\n    bool office=(t<.14 || h>40.);\n    bool masonry=t>.83;\n    float scale=office?1.82:mix(2.2,3.7,aspect);\n    float floorSize=office?3.44:mix(2.98,3.48,r);\n    float width=office?.461:mix(.22,.335,t);\n    float extent=office?.325:mix(.216,.291,aspect);\n    vec2 g=vec2(u/scale+aspect*11.,h/floorSize);\n    vec2 f=fract(g);\n    vec2 panel=floor(g);\n    float pane=cityHash(panel+k*11.);\n    vec2 e=abs(f-vec2(.5,.544))-vec2(width,extent);\n    vec2 fw=clamp(fwidth(g)*.59,vec2(.003),vec2(.13));\n    vec2 alpha=1.-smoothstep(-fw,fw,e);\n    float area=alpha.x*alpha.y*smoothstep(.5,.92,h);\n    vec3 plaster=mix(vec3(.936,.903,.823),vec3(.75,.674,.552),r);\n    if (office) plaster=mix(vec3(.51,.535,.55),vec3(.84,.845,.818),r);\n    else if (masonry) plaster=mix(vec3(.62,.381,.242),vec3(.741,.557,.431),r);\n    else if (aspect<.26) plaster=mix(vec3(.852,.869,.865),vec3(.619,.64,.612),r);\n    vec3 mirror=reflect(-v,n);\n    float reflection=smoothstep(-.42,.02,mirror.z+.17*cityNoise(mirror.xy*9.+panel));\n    vec3 glass=mix(vec3(.059,.099,.135),vec3(.223,.277,.314),pane);\n    glass=mix(glass,vec3(.43,.572,.678),.19+.35*reflection+.19*pow(1.-abs(dot(n,v)),3.));\n    float blind=step(.615,pane)*(1.-smoothstep(.55*pane-fw.y,.55*pane+fw.y,f.y));\n    glass=mix(glass,vec3(.728,.718,.655)*(.68+.31*light),blind);\n    float trim=1.-smoothstep(.013,.024+fw.x,min(abs(f.x-.5),abs(max(e.x,e.y))));\n    float shutter=smoothstep(-.142,-.037,e.x)*step(f.x,.5)+.48*smoothstep(-.093,-.042,e.y)*step(.5,f.y);\n    glass*=1.-.316*shutter;\n    glass=mix(glass,masonry?vec3(.868,.854,.798):vec3(.58,.635,.655),trim*(1.-4.*fw.x));\n    float sill=1.-smoothstep(.018,.029+fw.y,abs(e.y-.036));\n    plaster*=1.-.302*sill*step(e.x,.052)*(1.-step(.5,f.y));\n    float lintel=1.-smoothstep(.015,.023+fw.y,abs(f.y-.109));\n    plaster*=1.-.13*lintel*(office?1.:.32);\n    plaster*=.945+.058*cityNoise(vec2(u*.61,h*.093))+.031*cityNoise(vec2(u,h)*3.01);\n    plaster*=mix(.46,1.,smoothstep(.12,2.52,h));\n    vec3 result=mix(plaster,glass,area);\n    return mix(result,mix(plaster,vec3(.315,.37,.414),4.*width*extent),\n               smoothstep(.25,.93,max(fwidth(g.x),fwidth(g.y))));\n}\nvec3 shadeDetailed(vec3 p,vec3 norm,float kind,float aux,vec3 eye,float dist) {\n    vec3 v=normalize(eye-p);\n    vec3 n=normalize(norm);\n    if (dot(n,v)<0.) n=-n;\n    vec3 sun=normalize(vec3(-.87,-1.,1.53));\n    float l=max(0.,dot(sun,n));\n    vec3 tex=aerial(p.xy,dist);\n    vec2 offset=(kind>1.5 && kind<69.)?n.xy*1.51:vec2(0.);\n    float height=(texture2D(cityShadow,(p.xy+offset)*.001).r*255.-24.)/1.5;\n    float occlusion=smoothstep(.7,3.75,height-p.z);\n    vec3 light=mix(vec3(.634,.696,.79),vec3(1.20,1.135,.995),l*(1.-occlusion));\n    vec3 col;\n    if (kind<1.5) {\n        col=tex*mix(vec3(1.),light,kind<.5?.34:.63);\n        col=pow(max(vec3(.001),col),vec3(.922,.93,.96));\n    } else if(kind<69.) {\n        col=cityElevation(p,n,kind,aux/32.-128.,v,dist)*light;\n    } else if(kind<75.) {\n        col=vec3(.265,.222,.176)*light;\n    } else {\n        float x=floor(aux+.5);\n        vec3 tint=vec3(floor(x/2048.),mod(floor(x/32.),64.),mod(x,32.))/vec3(31.,63.,31.);\n        vec2 uv=p.xy+vec2(.476,.636)*p.z;\n        float leaf=cityCloud(uv*1.27+cityNoise(uv*3.2)*.48);\n        float clump=cityNoise(uv*2.11);\n        float coverage=leaf+.14*clump+.17*abs(dot(n,v));\n        if(coverage<.344 && dist<580.) discard;\n        float green=smoothstep(-.038,.044,min(tex.g-tex.r*.95,tex.g-tex.b));\n        col=mix(tint*vec3(.94,.96,.85),tex,.27+.44*green);\n        col*=vec3(.91,1.014,.869)*(.34+1.38*leaf);\n        col*=mix(vec3(.565,.63,.691),vec3(1.33,1.34,1.18),.21+.79*l);\n        col*=mix(.76,1.,smoothstep(.36,.71,coverage));\n    }\n    float fog=1.-exp(-.000235*dist-.00000032*dist*dist);\n    col=clamp((col-.34)*1.069+.346,.012,1.);\n    return mix(col,mix(vec3(.714,.804,.89),vec3(.841,.897,.932),smoothstep(320.,1480.,dist)),fog);\n}\n";
 const treeVert="// Expand a measured, colour-sampled canopy seed into a 3-D crown.\n// Vertex number i is in [0,count). Attribute groups use raw uint16 units.\nATTR vec3 trunk;\nATTR vec3 crown;\nATTR vec2 element;\nuniform vec3 eye, rightAxis, downAxis, frontAxis;\nuniform vec2 scale, clip;\nuniform float focal;\nVARY vec3 pigment;\nVARY vec4 leaf;\nVARY float axial;\nfloat rnd(vec2 p) {\n    vec3 a=fract(vec3(p.xyx)*vec3(.1031,.1030,.0973));\n    a+=dot(a,a.yzx+33.33);\n    return fract((a.x+a.y)*a.z);\n}\nvoid main(){\n    vec3 base=trunk/32.-vec3(0.,0.,128.);\n    float h=crown.x/64.;\n    float radius=crown.y/512.;\n    vec3 tint=vec3(floor(crown.z/2048.),mod(floor(crown.z/32.),64.),mod(crown.z,32.))/vec3(31.,63.,31.);\n    float tree=rnd(trunk.xy*.047);\n    float i=element.x;\n    float count=element.y;\n    float t=(i+.5)/count;\n    float seed=tree*100.;\n    float k=rnd(vec2(i,seed));\n    float r=rnd(vec2(seed,i+19.));\n    float a=i*2.39996323+seed+k*.68;\n    float z=mix(-.96,.96,t);\n    float spread=sqrt(max(0.,1.-z*z));\n    float rw=radius*mix(.81,1.21,tree);\n    float rw2=rw*(.24+.65*sqrt(r))*spread;\n    float width=rw*(.37+.28*k)*sqrt(36./count)*mix(.68,1.,spread);\n    float bottom=mix(.265,.49,rnd(trunk.yx));\n    vec3 offset=vec3(cos(a)*rw2,sin(a)*rw2,h*mix(bottom,.976,t));\n    offset.xy+=rw*.14*vec2(sin(seed),cos(seed))*(2.*t-1.);\n    vec3 point=base+offset;\n    point.z=min(base.z+h-width*.72,point.z);\n    vec3 view=point-eye;\n    float depth=dot(frontAxis,view);\n    axial=depth;\n    gl_Position=vec4(scale*vec2(dot(rightAxis,view),-dot(downAxis,view)),\n                     clip.x*depth+clip.y,depth);\n    float diameter=2.*width*focal/max(depth,.1);\n    gl_PointSize=clamp(diameter,1.2,192.);\n    float direct=dot(normalize(vec3(offset.xy/rw,z)),normalize(vec3(-.87,-1.,1.53)));\n    float lum=(.65+.34*t)*mix(.78,1.50,direct*.5+.5)*(.72+.47*k);\n    tint=mix(tint,vec3(.207,.267,.128)*(.73+.64*tree),.39);\n    tint*=vec3(.94+tree*.18,1.,.85+.23*r);\n    pigment=tint*lum;\n    leaf=vec4(k*77.,r*25.,diameter,tree);\n    if (point.x<0. || point.x>=1000. || point.y<0. || point.y>=1000.) gl_Position=vec4(2.);\n}\n", treeFrag="VARY vec3 pigment;\nVARY vec4 leaf;\nVARY float axial;\nfloat leafHash(vec2 p) {\n    vec3 a=fract(vec3(p.xyx)*vec3(.1031,.1030,.0973));\n    a+=dot(a,a.yzx+33.33);\n    return fract((a.x+a.y)*a.z);\n}\nfloat leafNoise(vec2 uv) {\n    vec2 p=floor(uv), q=fract(uv);\n    q=q*q*(3.-2.*q);\n    return mix(mix(leafHash(p),leafHash(p+vec2(1.,0.)),q.x),\n               mix(leafHash(p+vec2(0.,1.)),leafHash(p+1.),q.x),q.y);\n}\nvoid main(){\n    vec2 p=gl_PointCoord*2.-1.;\n    float r=dot(p,p);\n    if (r>1.) discard;\n    vec2 uv=p+leaf.xy;\n    float small=smoothstep(2.,14.,leaf.z);\n    float n=.47*leafNoise(uv*3.21)+.3*leafNoise(uv*8.09)+.23*leafNoise(uv*21.);\n    float mask=n-.48*r;\n    if(mask<mix(.18,.26,small)) discard;\n    float rim=1.-smoothstep(.12,.91,r);\n    float light=.73+.36*rim+.97*(n-.43)+.077*p.x-.11*p.y;\n    vec3 c=pigment*light;\n    float haze=1.-exp(-.000235*axial-.00000032*axial*axial);\n    c=mix(c,vec3(.775,.847,.914),haze);\n    TREEOUT\n}\n";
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

// Inverse of replay_codec.pack_maps. The viewer operates on the same
// records for local exports and the column-compressed web gallery.
async function inflateDeltas(encoded){
 const text=atob(encoded),buf=new Uint8Array(text.length);
 for(let i=0;i<buf.length;i++)buf[i]=text.charCodeAt(i);
 const stream=new Blob([buf]).stream().pipeThrough(new DecompressionStream("deflate"));
 return new Uint8Array(await new Response(stream).arrayBuffer())
}
async function restoreLayers(run){
 const n=run.grid.width*run.grid.height,m=run.layers.rows;
 if(!Number.isSafeInteger(n)||n<1||n>4000000||!Number.isSafeInteger(m)||m<1||m>1000000)throw Error("Invalid log dimensions");
 const data=await inflateDeltas(run.layers.z);
 if(data.length!==8*n+116*m)throw Error("Truncated log");
 delete run.layers;
 const ground=new Float64Array(n),top=new Float64Array(n),cost=new Float64Array(n),labels=new Int16Array(n);
 const accum=new Int16Array(4),row=new Int32Array(29);
 for(let i=0;i<n;i++){
   for(let c=0;c<4;c++)accum[c]+=data[i+c*2*n]|(data[i+(c*2+1)*n]<<8);
   ground[i]=accum[0]/10;
   top[i]=(((accum[1]+accum[0])<<16)>>16)/10;
   cost[i]=accum[2]/100;
   labels[i]=accum[3]
 }
 Object.assign(run.truth,{ground:Array.from(ground),top:Array.from(top),cost:Array.from(cost),labels:Array.from(labels)});
 run.ticks=[];run.dynamics=[];
 for(let i=0;i<m;i++){
   const rec=[];
   for(let k=0;k<29;k++){
     const a=8*n+i+4*k*m;
     row[k]+=data[a]|(data[a+m]<<8)|(data[a+2*m]<<16)|(data[a+3*m]<<24);
     rec.push(row[k]===-2147483648?null:row[k]/10000)
   }
   run.ticks.push(rec.slice(0,19));run.dynamics.push(rec.slice(19))
 }
}
async function restoreMaps(run){
 if(run.layers)await restoreLayers(run);
 if(!run.map_columns)return;
 const raw=await inflateDeltas(run.map_columns);
 delete run.map_columns;
 const count=run.grid.width*run.grid.height;
 if(!Number.isSafeInteger(count)||count<1||count>4000000)throw Error("Invalid grid size");
 let start=0;
 const groups=[4,4,10,6,12].map((width,g)=>{
   const stride=run.maps.reduce((sum,f)=>sum+f.sizes[g],0);
   const offsets=Array.from({length:width},(_,i)=>start+stride*i);
   start+=stride*width;
   return offsets
 });
 if(raw.length!==start)throw Error("Truncated map stream");
 const semantic=run.map_transform===2;
 if(run.map_transform!==undefined){
   if(!semantic&&run.map_transform!==1)throw Error("Unrecognized map transform");
   for(const [group,high] of [[2,5],[2,7],[3,5]]){
     const p=groups[group],n=p[1]-p[0];
     for(let i=0;i<n;i++)raw[p[high]+i]-=raw[p[high-1]+i]>>7
   }
   const o=groups[4],n=o[1]-o[0];
   if(!semantic)for(let j=0;j<n;j++)raw[o[0]+j]-=raw[o[1]+j]+raw[o[2]+j]+raw[o[3]+j]+raw[o[4]+j]+raw[o[5]+j];
   delete run.map_transform
 }
 const cells=new Uint8Array(12*count), floors=new Int16Array(2*count),heights=new Int16Array(count);
 const kinds=new Uint8Array(count),seen=new Uint8Array(count);
 const slot=[0,4,3,2,1,0,0,0,5];
 const read=(a,k)=>raw[a[k]++];
 const word=(a,k)=>read(a,k)|(read(a,k+1)<<8);
 const idx=(a,n,fn)=>{
    let id=0;
    for(let j=0;j<n;j++){
       id+=word(a,0)|(word(a,2)<<16);
       if(id<0||id>=count)throw Error("Invalid map index");
       fn(id)
    }
 };
 const encode=a=>{
    let s="";
    for(let i=0;i<a.length;i+=8192)s+=String.fromCharCode(...a.subarray(i,i+8192));
    return btoa(s)
 };
 for(const f of run.maps){
   const [nv,nr,nu,na,n]=f.sizes,[v,r,u,a,obs]=groups;
   delete f.sizes;
   f.visible=[];f.remove=[];f.update=[];f.air=[];
   idx(v,nv,id=>f.visible.push(id));
   idx(r,nr,id=>f.remove.push(id));
   let lastFloor=0;
   idx(u,nu,id=>{
     const k=2*id,first=semantic&&!seen[id];
     floors[k]=(first?lastFloor:floors[k])+word(u,4);
     floors[k+1]=(first?floors[k]:floors[k+1])+word(u,6);
     lastFloor=floors[k];seen[id]=1;
     kinds[id]=(semantic?kinds[id]:0)+read(u,8);
     f.update.push([id,floors[k]/10,floors[k+1]/10,kinds[id],read(u,9)])
   });
   idx(a,na,id=>{heights[id]+=word(a,4);f.air.push([id,heights[id]/10])});
   const evidence=new Uint8Array(n*11),bands=new Uint8Array(n);
   let j=0;
   for(let i=0;i<nv;i+=2)for(let id=f.visible[i];id<=f.visible[i+1];id++,j++){
      if(semantic){
        const off=12*id,peak=slot[kinds[id]]||0;
        let total=read(obs,0)-1;
        for(let k=1;k<6;k++){
          const idx=off+(k===peak?0:k);
          cells[idx]+=read(obs,k);total-=cells[idx]
        }
        cells[off+peak]=total;
        const lo=read(obs,6),hi=read(obs,7)-(lo>>7);
        const mean=lo+(hi<<8)+1000+floors[2*id+1];
        cells[off+6]=mean;cells[off+7]=mean>>8;
        cells[off+8]+=read(obs,8);
        cells[off+9]=Math.min(5,(cells[off+9]+1)&255)+read(obs,9);
        cells[off+10]+=read(obs,10);cells[off+11]+=read(obs,11)
      }else for(let k=0;k<12;k++)cells[12*id+k]+=read(obs,k);
      for(let k=0;k<11;k++)evidence[11*j+k]=cells[12*id+k];
      bands[j]=cells[12*id+11]
   }
   if(j!==n)throw Error("Map cell count mismatch");
   f.evidence=encode(evidence);f.band=encode(bands)
 }
}

if(DATA.atlas){
  for(const run of DATA.runs)await restoreMaps(run);
  const root="../atlas/",[main,...neighbors]=DATA.atlas;
  const [data,region]=await Promise.all([City3D.fetchTile(root,main.key),City3D.fetchRegion(root)]);
  data.region=region;
  data.detail=region.detail.includes(main.key);
  // Sequential loads bound the peak on four-tile replays.
  data.adjacent=[];
  for(const n of neighbors)data.adjacent.push({...n,data:await City3D.fetchTile(root,n.key)});
  Object.assign(DATA.runs[0].truth,{photo:true,city:data});
}
for(const r of DATA.runs)if(r.truth.city){
  await City3D.restore(r.truth.city,r.truth.photo);
  for(const n of r.truth.city.adjacent||[])await City3D.restore(n.data,n.photo);
}
for(const r of DATA.runs)if(r.truth.shared_display){
  r.truth.city=DATA.runs[0].truth.city;
  r.truth.mesh=DATA.runs[0].truth.mesh;
  r.truth.photo=DATA.runs[0].truth.photo;
}
document.getElementById("loading").hidden=true;

const $=id=>document.getElementById(id), query=new URLSearchParams(location.search);
const atlasURL=/^https?:$/.test(location.protocol)&&location.pathname.includes("/demos/")&&query.get("hd")!=="0"?"../atlas/":null;
let cityWorld=null;
// Both WebGL contexts share decoded neighbourhood data. The aircraft always
// uses the sensor observations in its log, never these optional display tiles.
let nearViews=DATA.runs[0].truth.city?.adjacent||[],nearCatalog,nearChoice="",nearSwap;
const nearFailed=new Set();
function loadStreets(row){
 const data=run.truth.city;
 if(data?.adjacent?.length||!atlasURL||!data||navigator.connection?.saveData||nearSwap||
    (layer!=="world"&&feedMode!=="pov"))return;
 function refresh(){nearSwap=null;feedKey="";draw()}
 if(!nearCatalog){
   nearSwap=fetch(atlasURL+"index.json").then(r=>r.ok?r.json():null)
     .then(info=>{nearCatalog=info?.tiles||[]}).catch(()=>{nearCatalog=[]}).finally(refresh);
   return
 }
 const [tx,ty]=data.tile.split("-").map(Number),x=row[1],y=row[2];
 const key=[data.tile,Math.round(x/32),Math.round(y/32),Math.round(row[4]*4),innerWidth<620].join("/");
 if(key===nearChoice)return;
 nearChoice=key;
 const fx=x+Math.cos(row[4])*175,fy=y+Math.sin(row[4])*175;
 const desired=[];
 for(const id of nearCatalog){
    if(id===data.tile||nearFailed.has(id))continue;
    const [a,b]=id.split("-").map(Number),dx=a-tx,dy=b-ty;
    if(Math.max(Math.abs(dx),Math.abs(dy))>1)continue;
    const distance=(u,v)=>Math.hypot(Math.max(0,Math.abs(u-1000*dx-500)-500),
                                      Math.max(0,Math.abs(v-1000*dy-500)-500));
    const weight=.56*distance(x,y)+.44*distance(fx,fy)-(nearViews.some(n=>n.key===id)?54:0);
    if(weight<392)desired.push({key:id,dx,dy,weight})
 }
 // At a corner the two edge neighbours alone leave a diagonal hole.
 const limit=innerWidth<620?1:(navigator.deviceMemory||8)<6?2:3;
 const keep=desired.sort((a,b)=>a.weight-b.weight).slice(0,limit);
 nearViews=nearViews.filter(n=>keep.some(q=>q.key===n.key));
 const add=keep.find(q=>!nearViews.some(n=>n.key===q.key));
 if(add){
   nearSwap=City3D.fetchTile(atlasURL,add.key).then(block=>nearViews.push({...add,data:block}))
     .catch(()=>nearFailed.add(add.key)).finally(()=>{nearChoice="";refresh()})
 }
}
async function streetsReady(){
 for(let i=0;i<5&&nearSwap;i++)await nearSwap;
 if(cityWorld)await cityWorld.ready();
 feedKey="";draw();
 return !!cityWorld?.hasDetail()
}
let lang=query.get("lang")==="zh"?"zh":query.get("lang")==="en"?"en":DATA.language;
const pick=(en,zh)=>lang==="zh"?zh:en;
const words={
 baseline:["First run","首次飞行"],checked:["Revised","调整后"],aided:["Aerial prior","航拍辅助"],onboard:["Onboard only","仅机载"],oldend:["Original approach","原进场"],newend:["Near-side approach","近侧进场"],
 main:["Flight","主航迹"],v8:["Cruise · 8 m/s","巡航 · 8 m/s"],v12:["Rapid · 12 m/s","快速 · 12 m/s"],v20:["High · 20 m/s","高速 · 20 m/s"],
 sourceCode:["Source · NC license","源码 · 非商业许可"],
 "urban-five":["RGB + range · 5-frame BEV","图像与测距 · 五帧 BEV"],"urban-one":["RGB + range · single frame","图像与测距 · 单帧 BEV"],
 paired:["Onboard","双视角"],target:["Search","搜索"],five:["5 frames","五帧"],one:["Single frame","单帧"],comfort:["Cruise through Zürich","苏黎世 · 稳定巡航"],stadium:["Zürich · Stadium","苏黎世 · 体育场"],checkpoint:["Checkpoint hover","巡检点悬停"],patrol:["Zürich · Patrol","苏黎世 · 多点巡检"],
 "clay tennis courts":["Clay courts","红土网球场"],"running track stadium":["Athletics stadium","环形跑道体育场"],"checkpoint patrol":["Checkpoint patrol","多点巡检"],
 zurich:["Zürich · Find the pitch","苏黎世 · 寻找足球场"],city:["Aerial RGB + simulated range · CityNet","正射影像与仿真测距 · CityNet"],"city-world":["YOLO-World + range","YOLO-World 与测距"],"city-hybrid":["YOLO-World + CityNet","YOLO-World 与城市语义"],"target confirmed":["Target confirmed","目标已确认"],"scan leg":["Next scan leg","下一条搜索航段"],search_exhausted:["Search exhausted","未找到目标"],
 "torch-bev":["PyTorch · RGB → depth + semantics → BEV","PyTorch 双阶段 · 图像 → 深度和语义 → BEV"],
 "two-stage":["ONNX · RGB → depth + semantics → BEV","ONNX 双阶段 · 图像 → 深度和语义 → BEV"],
 chase:["3D follow","3D 跟飞"],map2d:["2D map","俯视图"],
 yawTrace:["Heading","航向"],cruising:["Cruise","巡航"],velocity:["Velocity","速度"],acceleration:["Acceleration","加速度"],jerk:["Jerk","加加速度"],effort:["Comfort","舒适度"],
arrival:["Hover reserve","悬停余量"],link:["Second route","走廊复核"],sightline:["Sight distance","视距调速"],"sight distance":["Retimed","视距调速"],elastic:["Constrained curve","约束平滑"],renewal:["Risk review","风险复核"],repair:["Survey + repair","巡测与绕行"],passage:["Survey","巡测基线"],brake:["Departure guard","起飞复核"],
standard:["Original price","原代价"],heading:["Heading price","转向计价"],local:["Onboard","仅本次观测"],aerial:["Orthophoto","外部航片"],
"interval-heading":["Interval","周期前馈"],"interval-local":["Onboard + interval","本次观测 + 周期前馈"],"interval-aerial":["Photo + interval","航片 + 周期前馈"],
"glide-heading":["Retimed","局部调速"],"glide-local":["Onboard + retiming","本次观测 + 调速"],"glide-aerial":["Photo + retiming","航片 + 调速"],
asked:["Requested cue","原指令"],foil:["Changed noun","换词后"],
cells:["Cell costs","逐格代价"],connected:DATA.runs.some(item=>item.id==="connected"&&item.releases?.length)?["Remaining distance","可通行距离"]:["Linked corridor","连通走廊"],
capped:["Mission speed cap","任务限速"],headroom:["Airframe limit","机体限速"],
steady:["Cruise + comfort","舒适巡航"],fast:["Original timing","原速度规划"],front:["Forward camera","前视相机"],down:["Downward camera","下视相机"],pov:["3D","3D"],rgb:["RGB","原图"],sem:["Labels","语义"],depth:["Depth","深度"],skyline:["Long-range skyline","长航线越楼"],greenway:["Low greenway","低空林间长航线"],estuary:["River and rooftops","河口与建筑禁飞"],foothills:["Cross the foothills","山麓长航线"],
 flown:["Flown","已飞轨迹"],ref:["Reference","平滑参考"],forecast:["Estimate only","未知段估价"],
 height:["World z","世界高度"],speed:["Speed","实际速度"],agl:["Est. AGL","估算离地高"],error:["Path error","跟踪误差"],
 planning:["Planner","在线规划"],frontier:["Candidates / expanded","候选点 / 扩展数"],bridge:["Keep / blend","保留段 / 过渡段"],jump:["Reference |Δv|","参考速度跳变"],
 altitude:["Altitude · m","高度 · m"],profile:["Aircraft / surface","飞行器 / 下方表面"],step:["Command |Δv|","速度指令步差"],
 hint:["Tick marks jump to a new plan","点击刻度跳到重规划时刻"],
 risk:["5 m band","5 米风险带"],seen:["Observed","已观测"],world:["Truth","全图真值"],cost:["Mission cost","任务代价"],smooth:["C² handoff","C² 拼接"],raw:["Hard switch","直接切换"],rules:["Preferences on","启用偏好"],plain:["Preferences off","关闭偏好"],follow:["Follow water","沿河偏好"],no_follow:["No river preference","取消沿河偏好"],
 visible:["Visible columns","局部真值"],camera:["Exact pixels","相机真值"],global:["Full map","全图真值"],noisy:["Noisy observations","带噪观测"],onnx:["ONNX · 3 frames","ONNX 三帧"],temporal:["Torch · 3 frames","Torch 三帧"],single:["Torch · 1 frame","Torch 单帧"],
 horizon:["Lookahead consumed","已飞完观测航程"],"new risk":["New risk ahead","前方新增风险"],initial:["First plan","首次规划"],blocked:["Path obstructed","原参考受阻"],frontierReason:["Extend before braking","制动前续接航段"],
 "new shortcut":["Recheck a detour","重查绕行路径"],"new cells":["New map evidence","新区域进入视野"],"goal visible":["Goal in view","检测到终点区域"],deviation:["Tracking deviation","跟踪偏差"],"turn left":["Turn left","向左转"],"turn right":["Turn right","向右转"],"after braking":["Restart after braking","制动后重启"],
 arrived:["Arrived","到达终点"],timeout:["Time limit","任务超时"],collision:["Collision","发生碰撞"],zone_violation:["Violation","进入禁飞区"],outside:["Outside grid","超出地图"],no_path:["No path","无可行路径"],perception_stop:["Sensor hold","感知触发停止"],
 play:["Play","播放"],pause:["Pause","暂停"],back:["Previous plan","上一处规划"],next:["Next plan","下一处规划"],rate:["Playback speed","回放倍速"],seek:["Flight time","飞行时间"],map:["Top view of flight","飞行俯视图"],
 clear:["Open sky","开阔空域"],district:["City blocks","街区穿行"],crossing:["Over the roof","越过屋顶"],river:["Follow the river","沿河飞行"],canal:["Canal and no-fly zones","沿河走廊与禁飞区"],campus:["No flights over buildings","禁止飞越建筑"],grove:["Low-level slalom","超低空绕障"],orchard:["Between the trees","林间避障"],airspace:["Restricted airspace","划定禁飞区"],offset:["Off-grid endpoints","非网格端点"],port:["Port approach","港口进近"],terraces:["Road above hills","丘陵道路"],ridge:["Across the ridge","穿越山脊"],basin:["Closed basin","封闭盆地"],sealed:["Impassable wall","封闭高墙"],detour:["Around a tower","绕过高楼"]
};
function label(k){
 if(k==="world"&&run?.truth?.city)return pick("3D city","三维城市");
 if(k==="seen"&&run?.truth?.city)return pick("Predicted BEV","预测 BEV");
 return words[k]?pick(...words[k]):k;
}
const landZh=["其他","道路","水域","树木","建筑","草地","土壤","岩石","运动场","桥梁","铁路","铺装","停车区","灌木","墙体","高塔","沙地","平台"];
const palette=["#4d6571","#647384","#176e9b","#307866","#c29e83","#294e48","#614f49","#655f67","#617052","#91a6af","#474b57","#7b786d","#5f6a75","#46826a","#a9908b","#bd6a63","#a58c63","#657f9a"];
const reduced=matchMedia("(prefers-reduced-motion: reduce)").matches;
const embed=query.has("embed");
if(embed)document.body.classList.add("embedded");
const clamp=(v,a,b)=>Math.min(b,Math.max(a,v));
const format=(n,d=1)=>n==null?"—":n.toFixed(d);
function txt(id,val){const el=$(id),v=String(val);if(el.textContent!==v)el.textContent=v}
let run,clock=0,playing=!reduced&&!query.has("paused"),layer=["seen","world","cost","risk"].includes(query.get("view"))?query.get("view"):"seen";
let index=0,visible=new Set(),cells=new Map(),air=new Map(),blocked=new Set(),mapIndex=-1,cache="",step=[],surface=[],mapInfo=null;
const evidence=new Map(),evidenceKinds=[0,4,3,2,1,8],roofs=new Set();
const probabilityRGB=["#9cabb5","#ffbf88","#69cf8c","#44b9fa","#dddfe4","#dbca61"];
const urbanMode=()=>run?.mode.startsWith("urban-");
const localMap=()=>layer==="seen"||(urbanMode()&&(layer==="cost"||layer==="risk"));
function bandLegend(){
 return pick("Current z · amber passable / red occupied / pink banned","当前高度 · 黄可通行 / 红占用 / 粉禁飞")
}
function bandInfo(id,q){
 if(blocked.has(id))return pick("No overflight","禁飞区");
 if(q.band===255)return pick("Occupied at this altitude","此高度被占用");
 if(!q.band)return pick("Outside the 5 m band","风险带外");
 return pick("Passable · proximity +","可通过 · 近障代价 +")+format(run.proximity*(q.band/254)**2,2)
}
function bandColor(q){
 if(!q)return [0.14,0.23,0.28];
 if(q.band===255)return [0.95,0.2,0.12];
 if(!q.band)return [0.14,0.44,0.46];
 const f=q.band/254;return [1,.91-.38*f,.35-.27*f]
}
function readEvidence(frame){
 evidence.clear();
 if(!frame?.evidence)return;
 const s=atob(frame.evidence),b=frame.band?atob(frame.band):"";
 let k=0;
 for(const id of visible){
    const p=Array.from({length:6},(_,j)=>s.charCodeAt(k+j));
    const sum=p.reduce((a,b)=>a+b,0)||1;
    const h=(s.charCodeAt(k+6)+256*s.charCodeAt(k+7))/10-100;
    evidence.set(id,{p:p.map(v=>v/sum),h,sigma:s.charCodeAt(k+8)/60,n:s.charCodeAt(k+9),cost:s.charCodeAt(k+10)/32,band:b.charCodeAt(k/11)||0});
    k+=11;
 }
}
function classText(q,n=2){
 const name=j=>j===5?pick("sports ground","运动场"):pick(DATA.kinds[evidenceKinds[j]],landZh[evidenceKinds[j]]);
 return q.p.map((v,j)=>[v,j]).sort((a,b)=>b[0]-a[0]).slice(0,n).filter(([v])=>v>=.005).map(([v,j])=>name(j)+" "+Math.round(v*100)+"%").join("  ·  ");
}
function cellMeter(row){
 const g=run.grid,x=Math.round((row[1]-g.x0)/g.cell),y=Math.round((row[2]-g.y0)/g.cell);
 const q=evidence.get(x+y*g.width);
 $("cell").hidden=!q;
 if(!q)return;
 txt("cellLabel",pick("Below · ","正下方 · ")+q.n+pick(q.n===1?" frame":" frames"," 帧"));
 txt("cellClasses",classText(q));
 txt("cellStats",layer==="risk"?bandInfo(x+y*g.width,q):pick("Top ","顶高 ")+format(q.h)+" ± "+format(q.sigma,2)+" m   ·   "+pick("Soft cost ","偏好代价 ")+format(q.cost,2));
 let end=0;
 const stops=q.p.map((p,j)=>{const start=end;end+=100*p;return probabilityRGB[j]+" "+start+"% "+end+"%"});
 $("cellBar").style.background="linear-gradient(90deg,"+stops.join(",")+")";
}
let end=0,prev=performance.now(),active=true,stalled=0,eventIndex=-1;
const groundLayer=document.createElement("canvas");
if(query.has("compact"))document.body.classList.add("compact");
const media=matchMedia("(max-width:780px)");
function layout(){
 $("board").after($("playwrap"));
 cache=""; draw();
}
function prepare(canvas,w=canvas.clientWidth,h=canvas.clientHeight){
 const d=Math.min(3,window.devicePixelRatio||1.0);
 if(canvas.width!==Math.round(w*d)||canvas.height!==Math.round(h*d)){
     canvas.width=Math.round(w*d);canvas.height=Math.round(h*d);
 }
 const cx=canvas.getContext("2d");cx.setTransform(d,0,0,d,0,0);cx.clearRect(0,0,w,h);
 return {ctx:cx,w,h};
}
function segments(root,keys,selected,action){
 const el=$(root);el.replaceChildren();el.hidden=keys.length<2;
 keys.forEach((k,i)=>{const b=document.createElement("button");b.textContent=label(k);b.setAttribute("aria-pressed",String(k===selected));b.onclick=()=>{action(k,i);el.children[i]?.focus({preventScroll:true})};el.append(b)})
}
function getIndex(rows,t){
 let low=0,high=rows.length;
 while(low<high){let mid=(low+high)>>1;if(rows[mid].time>t+1e-7)high=mid;else low=mid+1}
 return low-1
}
// A long proposal and the finite command held by the tracker are different.
function releaseAt(t=clock){
 const samples=run.releases;
 if(!samples?.length)return null;
 const v=samples[getIndex(samples,t)];
 if(!v||t>=v.time+1-1e-7||t>=end-1e-7)return null;
 const i=Math.max(0,Math.floor((t-v.time)/v.dt+1e-7));
 if(i>=v.path.length-1)return null;
 return {path:v.path.slice(i,v.through+1),brake:v.terminal?[]:v.path.slice(v.through),
   seconds:v.through*v.dt,stop:(v.path.length-1-v.through)*v.dt,terminal:v.terminal}
}
function grantLabels(){
 const now=releaseAt();
 $("planLegend").hidden=!!now;
 $("liveLegend").hidden=$("permitLegend").hidden=!now;
 $("stopLegend").hidden=!now||now.terminal;
 if(!now)return;
 txt("intentLabel",pick("Proposed course","远端意图"));
 txt("approvedLabel",(now.terminal?pick("Arrival ","到点段 "):pick("Released ","已放行 "))+format(now.seconds,1)+" s");
 txt("brakeLabel",pick("Backup stop +","备停 +")+format(now.stop,1)+" s");
}
function currentSearch(){return run.search?.length?run.search[getIndex(run.search,clock)]:null}
function currentGoal(){return currentSearch()?.goal||run.goal}
function switchRun(i,first=false){
 index=i;run=DATA.runs[i];
 if(first&&run.rig&&!query.has("feed"))feedMode="paired";
 if(layer==="risk"&&!run.maps[0]?.band)layer="seen";
 if(first&&run.truth.photo&&(run.truth.city||!urbanMode())&&!query.has("view")&&!run.rig)layer="world";
 roofs.clear();(run.rules.roof_cells||[]).forEach(id=>roofs.add(id));
 end=run.ticks.at(-1)[0];clock=first?clamp(Number(query.get("at"))||0,0,end):Math.min(clock,end);
 const g=run.grid;blocked=new Set(run.truth.blocked);mapIndex=-1;cells.clear();visible.clear();air.clear();cache="";eventIndex=-1;
 step=run.ticks.map((t,i)=>i?Math.hypot(...t.slice(13,16).map((x,j)=>x-run.ticks[i-1][j+13])):0);
 surface=run.ticks.map(t=>run.truth.top[Math.round((t[2]-g.y0)/g.cell)*g.width+Math.round((t[1]-g.x0)/g.cell)]||0);
 $("seek").max=end||1;txt("end","/ "+format(end)+" s");
 const pins=$("pins");pins.replaceChildren();
 run.events.forEach((e,j)=>{const b=document.createElement("button");b.style.left=(e.time/(end||1)*100)+"%";b.onclick=()=>seek(e.time);pins.append(b)});
 translate();draw()
}
function translate(){
 document.documentElement.lang=pick("en","zh-CN");txt("language",pick("中文","English"));
 document.querySelectorAll("[data-k]").forEach(el=>el.textContent=label(el.dataset.k));
 for(const k of ["map","seek","back","next","rate","alt","delta"]){
   const s=label(k==="alt"?"altitude":k==="delta"?"step":k);$(k).setAttribute("aria-label",s);if(k!=="map")$(k).title=s
 }
 let title=label(run.scene);
 if(urbanMode()){
    const names={custom:["Custom mission","自定义任务"],bend:["Follow the fork","沿弯曲支流飞行"],river:["Along the Limmat","沿利马特河飞行"],canal:["River bend and closed airspace","河道转弯与禁飞区"],grove:["Fixed-height slalom","固定高度穿行"],crossing:["Joining new plans","重规划轨迹拼接"],skyline:["Fusing five frames","五帧融合"],estuary:["Roof exclusion near the Sihl","锡尔河畔禁飞屋顶"],campus:["No flights over roofs","禁止飞越屋顶"],comfort:["Steady cruise","稳定巡航"],closures:["Three closures","三段禁飞区"],relief:["Changing altitude","大高差飞行"]};
    title=pick("Zürich · ","苏黎世 · ")+(run.display_title?pick(...run.display_title):run.prompt?label(run.prompt):names[run.scene]?pick(...names[run.scene]):label(run.scene));
 }else if(run.prompt&&run.prompt!=="找到足球场")title=pick("Zürich · ","苏黎世 · ")+run.prompt;
 txt("scene",title);document.title=title+" · BEV Flight";
 txt("mode",label(run.mode)+"  /  "+run.grid.cell+" m "+pick("cells","栅格")+"  /  z "+(run.limits.z_max===run.limits.z_min?run.limits.z_min:run.limits.z_min+"–"+run.limits.z_max)+" m");
 txt("diagnostic",pick("Drag the main view to orbit. The observed map shows what the planner knew. The camera preview, truth and cost use the full scene. Pink marks a blend or the other run, red shows the previous plan briefly.","拖动主视图旋转。已观测层展示规划器当时知道的地图。相机三维预览、真值与任务代价使用全场景。紫色标注拼接段或另一趟飞行的位置，旧计划短暂显示为红线。"));
 if(run.search?.[0]?.cue)txt("diagnostic",pick("Directions are relative to the previous leg. The first gold marker limits the scan. A turn requires three observations of the same BEV cell from different positions.","指令以此前航向为基准。最初的金色标记是搜索边界。同一格在三个不同位置重复命中才触发转弯。"));
 else if(run.search?.length)txt("diagnostic",pick("Search uses a down-facing RGB image and simulated range. Before confirmation the gold marker is a survey waypoint. The ground ring appears after localization. The textured mesh is for display only.","搜索输入是下视图与仿真测距。确认前的金色标记是扫描航点，确认后地面圆环显示反投影位置。实景网格仅供展示。"));
 if(run.rig){
   const accepted=run.rig.frames.filter(f=>f.rays.length);
   const rays=accepted.flatMap(f=>f.rays), boxed=rays.filter(r=>r.box_weight>=.015);
   const evidence=!rays.length?pick("No confirmed pixels. ","没有确认目标。"):
      pick(`Turn evidence from ${accepted.length} poses. ${boxed.length} of ${rays.length} pixels had box support. `,
           `转向依据来自 ${accepted.length} 个机位。最终采用 ${rays.length} 个像素，其中 ${boxed.length} 个有检测框支持。`);
   const fallback=rays.length&&!boxed.length?
      pick(run.rig.detector?"The detector ran. Dense semantics and range supplied the point. ":"The detector was off. ",
      run.rig.detector?"检测器已运行，这次依靠稠密语义与测距定位。":"这次没有启动检测器。"):"";
   txt("diagnostic",evidence+fallback+pick("Gold boxes are proposals. Green rings show the selected pixels in hindsight. Both full camera views freeze at confirmation. RGB, labels and depth show central crops.","金框是候选，绿色圆环事后标出采纳的像素。两路完整画面在确认时定格。原图、语义与深度显示中央裁剪。"));
 }
 else if(urbanMode())txt("diagnostic",pick("Drag to orbit or hover over a visible 2D cell for the class mix and height spread. The cost layer shows current soft preferences in orange and supplied exclusions in red. The textured scene and 3D camera views are reconstructions. RGB, labels and depth show the model pipeline.","拖动可旋转视角，悬停在俯视图的可见格上可查类别概率和顶高离散度。橙色显示当前偏好代价，红色是给定禁区。实景贴图与三维相机是仿真重建，原图、语义和深度来自模型输入与输出。"));
 if(run.limits.body_model){
   const v=run.metrics.cruise_target_mps;
   $("mode").textContent+="  /  "+pick("Target ","目标 ")+v+" m/s"+(v>12?pick(" · External sim sensor"," · 独立仿真传感器"):"");
   if(v>12)$("diagnostic").textContent=pick("High speed assumes independent simulated sensing. DJI Air 3 Sport mode disables obstacle avoidance. ","高速使用独立的模拟感知输入。DJI Air 3 运动挡不支持自动避障。")+$("diagnostic").textContent;
 }
 txt("bad",run.detail?label(run.metrics.status)+" · "+run.detail:"");
 txt("maxStep",pick("Peak ","峰值 ")+format(Math.max(...step),2)+" m/s");
 segments("variants",DATA.runs.map(r=>r.id),run.id,(k,i)=>switchRun(i));
 segments("layers",run.maps[0]?.band?["seen","world","cost","risk"]:["seen","world","cost"],layer,k=>{layer=k;translate();draw()});
 [...$("pins").children].forEach((b,i)=>{const e=run.events[i];b.title=format(e.time)+" s · "+label(e.reason==="frontier"?"frontierReason":e.reason);b.setAttribute("aria-label",b.title)});
 feedKey="";angleControls();positionControls();telemetryControls();cache="";setPlay(playing);$("credit").hidden=!run.truth.photo;
 $("credit").textContent="©swisstopo"+(run.survey_prior?" · Kanton Zürich, GIS-ZH / AV 401.1":"")
}
function setPlay(active){
 playing=active;stalled=0;prev=performance.now();
 const t=label(playing?"pause":"play");txt("play",playing?"Ⅱ":"▶");$("play").title=t;$("play").setAttribute("aria-label",t)
}
function seek(t,pause=true){if(pause)setPlay(false);clock=clamp(t,0,end);draw()}
function updateMap(mi){
 if(mi===mapIndex)return;
 if(mi<mapIndex){cells.clear();mapIndex=-1}
 for(let i=mapIndex+1;i<=mi;i++){const m=run.maps[i];m.remove.forEach(id=>cells.delete(id));m.update.forEach(a=>cells.set(a[0],a))}
 mapIndex=mi;const frame=run.maps[mi];visible.clear();air.clear();
 if(frame){for(let i=0;i<frame.visible.length;i+=2){for(let id=frame.visible[i];id<=frame.visible[i+1];id++)visible.add(id)}
  frame.air.forEach(([i,z])=>air.set(i,z))
 }
 readEvidence(frame)
}
function path(c,points,colour,size,dash=[]){
 if(points.length<2)return;
 c.save();c.strokeStyle=colour;c.lineJoin="round";c.lineCap="round";c.lineWidth=size;c.setLineDash(dash);
 c.beginPath();points.forEach(([x,y],i)=>i?c.lineTo(x,y):c.moveTo(x,y));c.stroke();c.restore()
}
function disk(c,x,y,r,fill,line,width=1){
 c.beginPath();c.arc(x,y,r,0,2*Math.PI);if(fill){c.fillStyle=fill;c.fill()}
 if(line){c.lineWidth=width;c.strokeStyle=line;c.stroke()}
}
function type(c,text,x,y,col="#c3d6dd",align="left",size=11){
 c.save();c.fillStyle=col;c.textAlign=align;c.font="550 "+size+"px ui-monospace,Menlo,monospace";c.fillText(text,x,y);c.restore()
}
function gridInfo(w,h){
 const g=run.grid,pad=w<500?10:17;
 const u=Math.min((w-2*pad)/g.width,(h-2*pad)/g.height);
 const left=(w-g.width*u)/2, top=(h-g.height*u)/2;
 const X=x=>left+((x-g.x0)/g.cell+.5)*u;
 const Y=y=>top+(g.height-.5-(y-g.y0)/g.cell)*u;
 return {u,left,top,X,Y,right:w-left,bottom:h-top}
}
const localPalette=evidenceKinds.map(i=>[1,3,5].map(k=>parseInt(palette[i].slice(k,k+2),16)));
function mixHex(p){
 const rgb=[0,1,2].map(i=>Math.round(p.reduce((acc,v,j)=>acc+v*localPalette[j][i],0)));
 return "rgb("+rgb.join(",")+")"
}
function worldCell(id){
 if(localMap())return cells.get(id);
 return [id,run.truth.ground[id],run.truth.top[id],run.truth.labels[id],0]
}
function terrain(w,h){
 const key=[index,lang,w,h,layer,localMap()?mapIndex:0,devicePixelRatio,...currentGoal()].join("-");
 if(key===cache)return;cache=key;
 const {ctx:c}=prepare(groundLayer,w,h);
 const {width:cols,height:rows}=run.grid;
 const {u,left,top,right,bottom,X,Y}=mapInfo;
 c.fillStyle="#0d202d";c.fillRect(0,0,w,h);
 const maxCost=urbanMode()?Math.max(.001,...run.rules.rules.map(r=>r.weight)):run.truth.cost.reduce((a,b)=>Math.max(a,b),.001);
 const prior=run.rules.no_fly_boxes;
 const knownBox=(id)=>prior.some(([a,b,d,e])=>{
     const g=run.grid,x=(id%cols)*g.cell+g.x0,y=Math.floor(id/cols)*g.cell+g.y0,q=g.cell/2;
     return x+q>=a&&x-q<=d&&y+q>=b&&y-q<=e});
 const pending=[];
 for(let j=0;j<rows;j++)for(let i=0;i<cols;i++){
   const id=j*cols+i,p=worldCell(id);
   const x=left+i*u,y=bottom-(j+1)*u;
   const k=p?.[3],seen=visible.has(id),a=layer==="seen"&&!seen;
   const block=layer==="seen"?(roofs.has(id)||knownBox(id)):blocked.has(id);
   const hot=layer==="cost"&&maxCost>.001;
   const haze=p?clamp((p[2]-p[1])/85,0,.30):0;
   const q=localMap()&&evidence.get(id);
   c.fillStyle=q?mixHex(q.p):p?palette[k]:air.has(id)?"#223c49":"#152e3d";
   c.fillRect(x,y,u+.3,u+.3);
   if(p){
      if(haze>0){c.fillStyle="rgba(244,221,175,"+haze+")";c.fillRect(x,y,u+.1,u+.1)}
      if(k===3||k===13){
        disk(c,x+u*.47,y+u*.51,u*.40,"#225247");
        disk(c,x+u*.40,y+u*.39,u*.33,"#579978");
      }else if([4,14,15,17].includes(k)){
        if(i===0||worldCell(id-1)?.[3]!==k)path(c,[[x,y],[x,y+u]],"#fff4d784",1.2);
        if(j===rows-1||worldCell(id+cols)?.[3]!==k)path(c,[[x,y],[x+u,y]],"#fff4d784",1.2);
        if(j===0||worldCell(id-cols)?.[3]!==k)path(c,[[x,y+u-1],[x+u,y+u-1]],"#59413780",2.1);
        if(u>8&&k!==14)pending.push([x+u*.5,y+u*.5,p[2],k])
      }else if(k===2&&((i+2*j)%4===0)){
        path(c,[[x+u*.1,y+u*.5],[x+u*.75,y+u*.5]],"#57c9ea8c",1.1)
      }
      if(a){c.fillStyle=p[4]?"#041b2ba8":"#071c286e";c.fillRect(x,y,u+.3,u+.3)}
      if(p[4])path(c,[[x,y+u],[x+u,y]],"#b9cdda38",.9);
      if(hot){
        const cst=Math.min(1,(urbanMode()?q?.cost||0:run.truth.cost[id])/maxCost);
        c.fillStyle="rgba(7,25,35,.34)";c.fillRect(x,y,u+.4,u+.4);
        if(cst>.005){c.fillStyle="rgba(236,125,56,"+(cst*.79)+")";c.fillRect(x,y,u+.4,u+.4)}
      }
   }else if(u>6)disk(c,x+u/2,y+u/2,.65,"#54708070");
   if(layer==="risk"&&p){
     c.fillStyle="rgb("+bandColor(q).map(v=>Math.round(255*v)).join(",")+")";
     c.fillRect(x,y,u+.3,u+.3)
   }
   if(block){
     c.fillStyle=layer==="risk"?"#f144a6":"#b5434dcc";c.fillRect(x,y,u+.3,u+.3);
     path(c,[[x,y+u],[x+u,y]],"#ffd8c973",Math.max(.65,u*.09))
   }
 }
 for(let i=0;i<=cols;i++)path(c,[[left+u*i,top],[left+u*i,bottom]],i%4?"#04182633":"#08192761",.75);
 for(let j=0;j<=rows;j++)path(c,[[left,top+u*j],[right,top+u*j]],(rows-j)%4?"#04182633":"#08192761",.75);
 if(layer==="seen"){
   for(const id of visible){
     const i=id%cols,j=Math.floor(id/cols),x=left+i*u,y=bottom-(j+1)*u;
     if(!visible.has(id+1)||i===cols-1)path(c,[[x+u,y],[x+u,y+u]],"#6cddce6b",1);
     if(!visible.has(id-1)||i===0)path(c,[[x,y],[x,y+u]],"#6cddce6b",1);
     if(!visible.has(id+cols))path(c,[[x,y],[x+u,y]],"#6cddce6b",1);
     if(!visible.has(id-cols))path(c,[[x,y+u],[x+u,y+u]],"#6cddce6b",1)
   }
 }
 const printed=[];
 for(const [x,y,z,k] of pending.reverse()){
    if(printed.some(([a,b])=>Math.hypot(a-x,b-y)<75))continue;
    if(x>right-45||y>bottom-20||x<left+20||y<top+10)continue;
    c.fillStyle="#1c2537b9";c.fillRect(x-15,y-7,30,14);type(c,Math.round(z)+"m",x,y+3.5,"#fff","center",10);printed.push([x,y])
 }
 c.lineWidth=1;c.strokeStyle="#8baabb52";c.strokeRect(left,top,right-left,bottom-top);
 const a=right-19,b=top+23;
 disk(c,a,b,15,"#0a2131c9");type(c,"N",a,b+10,"#d9e3e9","center",9);
 c.fillStyle="#d9e3e9";c.beginPath();c.moveTo(a,b-11);c.lineTo(a-5,b);c.lineTo(a,b-3);c.lineTo(a+5,b);c.closePath();c.fill();
 const width=25*u/run.grid.cell,x=left+10,y=bottom-11;
 c.fillStyle="#081f2ec0";c.fillRect(x-6,y-14,width+49,20);
 path(c,[[x,y-5],[x,y],[x+width,y],[x+width,y-5]],"#e3edf4",1.6);type(c,"25 m",x+width+6,y+1,"#e3edf4","left",10);
 const [sx,sy]=run.start,[gx,gy]=currentGoal();
 disk(c,X(sx),Y(sy),5,"#142537","#e8fff9",2);
 disk(c,X(gx),Y(gy),8,"#102332b3","#ffdf9d",1.9);disk(c,X(gx),Y(gy),3,"#ffdf9d");
 txt("extra",layer==="risk"?bandLegend():layer==="seen"?pick("Hatching · coarse memory","斜纹 · 压缩记忆"):layer==="cost"&&maxCost>.001?pick("Orange · penalty / Red · ban","橙 · 高代价 / 红 · 禁飞"):pick("Evaluation layer","仅用于评估"))
}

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

// Time-aligned engineering traces. Use the recorded plant derivatives.
let traceMode="cruising";
const traceColours=["#00705b","#9050a6","#c46038"];
function telemetryControls(){
 segments("traceTabs",["cruising","yawTrace","velocity","acceleration","jerk","effort"],traceMode,k=>{
   traceMode=k;telemetryControls();plotTrace()
 });
 $("telemetry").setAttribute("aria-label",label(traceMode));
}
function plotTrace(){
 if(!$("telemetry").clientWidth)return;
 const {ctx:c,w,h}=prepare($("telemetry")),m=run.metrics,yData=run.dynamics;
 const x0=38,x1=w-16,y0=8,y1=h-25;
 const series=[],units={yawTrace:"°",velocity:"m/s",acceleration:"m/s²",jerk:"m/s³",cruising:"m/s",effort:""};
 const field=traceMode==="effort"?r=>r.dynamics.map(t=>t[9]):r=>r.dynamics.map(t=>Math.hypot(t[0],t[1]));
 const cruise=traceMode==="cruising";
 let horizon=end;
 if(traceMode==="yawTrace"){
   let h=0;
   const values=run.ticks.map((a,i)=>{
     if(i){const delta=a[4]-run.ticks[i-1][4];h+=Math.atan2(Math.sin(delta),Math.cos(delta))*180/Math.PI}
     return h
   });
   series.push({name:pick("Yaw from start","相对初始航向"),r:run,v:values,c:traceColours[0]})
 }else if(cruise||traceMode==="effort"){
   series.push({name:run.id==="main"?label(traceMode):label(run.id),r:run,v:field(run),c:traceColours[0]});
   for(const other of DATA.runs){
     if(other===run)continue;
     series.push({name:label(other.id),r:other,v:field(other),c:traceColours[series.length%3]});horizon=Math.max(horizon,other.ticks.at(-1)[0])
   }
 }else{
   const col={velocity:0,acceleration:3,jerk:6}[traceMode];
   for(let k=0;k<3;k++)series.push({name:pick(["Forward","Left","Up"][k],["前向","左向","垂向"][k]),r:run,v:yData.map(t=>t[col+k]),c:traceColours[k]})
 }
 const all=series.flatMap(s=>s.v);
 const high=Math.max(cruise?m.cruise_target_mps:1,all.reduce((v,p)=>Math.max(v,p),0))*1.06;
 const low=Math.min(0,all.reduce((v,p)=>Math.min(v,p),0))*1.06;
 const x=t=>x0+t/(horizon||1)*(x1-x0);
 const y=v=>y1-(v-low)/(high-low)*(y1-y0);
 if(cruise){
   const upper=y(Math.min(high,m.cruise_target_mps+.75)),lower=y(Math.max(low,m.cruise_target_mps-.75));
   c.fillStyle="#e3f3eb";c.fillRect(x0,upper,x1-x0,lower-upper);
   path(c,[[x0,y(m.cruise_target_mps)],[x1,y(m.cruise_target_mps)]],"#77bfa6",1.25,[5,4])
 }
 for(let i=0;i<=3;i++){
   const value=low+(high-low)*i/3;
   path(c,[[x0,y(value)],[x1,y(value)]],"#d5dfe280",1);
   type(c,format(value),x0-7,y(value)+3,"#647680","right",10)
 }
 if(low<0)path(c,[[x0,y(0)],[x1,y(0)]],"#bdced1",1.2);
 const steps=Math.max(2,Math.floor(w/95));
 for(let i=0;i<=steps;i++){
    const t=horizon*i/steps;
    type(c,t.toFixed(0)+"s",x(t),h-5,"#5d747b","center",10)
 }
 for(const e of run.events.slice(1))path(c,[[x(e.time),y0],[x(e.time),y1]],"#95aaac83",.9,[2,3]);
 const legend=$("legend");
 for(let k=series.length-1;k>=0;k--){
   const s=series[k];
   const points=s.v.map((v,i)=>[x(s.r.ticks[i][0]),y(v)]);
   path(c,points,s.c,k?1.35:1.9,(k===1&&series.length===2)?[4,3]:[]);
   let entry=legend.children[k];
   if(!entry){while(legend.children.length<=k)legend.append(document.createElement("span"));entry=legend.children[k]}
   const idx=Math.round(clock/(s.r.ticks[1]?.[0]||1));
   entry.style.color=s.c;entry.textContent=s.name+"  "+(s.v[idx]==null?"—":format(s.v[idx],2))+" "+units[traceMode];
   if(s.v[idx]!=null)disk(c,x(clock),y(s.v[idx]),3.9,s.c,"white",1.4)
 }
 while(legend.children.length>series.length)legend.lastChild.remove();
 path(c,[[x(clock),y0-3],[x(clock),y1+3]],"#172c36",1.1);
 if(traceMode==="yawTrace"){
    const turn=series[0].v.reduce((s,v,i,a)=>s+(i?Math.abs(v-a[i-1]):0),0);
    txt("traceSummary",pick("Total turn ","累计转角 ")+format(turn,0)+"° · "+pick("Replans ","重规划 ")+m.replans)
 }else txt("traceSummary",cruise?pick("Target ","目标 ")+format(m.cruise_target_mps)+" m/s · "+pick("In band ","巡航带内 ")+(m.cruise_share==null?"—":format(m.cruise_share*100)+"%")+" · "+pick("Reversals ","反转 ")+m.speed_reversals:
    pick("Comfort proxy · RMS ","舒适度代价 · RMS ")+format(m.comfort_rms,3)+"  /  P95 "+format(m.comfort_p95,3));
 $("telemetry").onclick=ev=>seek((ev.offsetX-x0)*horizon/(x1-x0));
}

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

function drawMap(tick,e){
 const {ctx:c,w,h}=prepare($("map"));if(!w||!h)return;
 mapInfo=gridInfo(w,h);const {X,Y,left,right,top,bottom,u}=mapInfo;
 terrain(w,h);c.drawImage(groundLayer,0,0,w,h);
 const toPoint=p=>[X(p[0]),Y(p[1])],s=clamp(w/720,.72,1.2);
 const px=X(tick[1]),py=Y(tick[2]);
 c.save();c.beginPath();c.rect(left,top,right-left,bottom-top);c.clip();
 if(run.footprint){
   const g=run.footprint,k=u/run.grid.cell;
   c.save();c.translate(px,py);c.rotate(-tick[4]);c.setLineDash([4,5]);
   c.strokeStyle="#b2e8ff9c";c.lineWidth=1.1;
   c.strokeRect(-g.rear*k,-g.side*k,(g.front+g.rear)*k,2*g.side*k);c.restore()
 }
 if(e){
   const nodes=e.nodes.map(toPoint), goal=toPoint(currentGoal());
   if(e.frontier&&nodes.length&&!e.indirect)path(c,[nodes.at(-1),goal],"#c4d7e6b3",1.6*s,[3*s,6*s]);
   if(nodes.length){
     path(c,nodes,"#e4efffbe",1.5*s,[4*s,4*s]);
     if(e.frontier){const [x,y]=nodes.at(-1);disk(c,x,y,6*s,"#132633","#fbd386",1.7*s);disk(c,x,y,2*s,"#fbd386")}
     nodes.forEach(([x,y],i)=>{if(i%2===0)disk(c,x,y,2.3*s,"#e8f3f8","#102638",.8)})
   }
   const i=Math.max(0,Math.floor((clock-e.time)/e.dt));
   const future=e.path.slice(i).map(toPoint);
   const permit=releaseAt();
   if(permit){
     path(c,future,"#ffcd86cc",2.1*s,[6*s,5*s]);
     path(c,permit.path.map(toPoint),"#a7ccff",5*s);
     if(permit.brake.length){
       const stop=permit.brake.map(toPoint);
       path(c,stop,"#ff9999",3.5*s);
       const [x,y]=stop.at(-1);disk(c,x,y,4*s,null,"#ff9999",1.7);
     }
   }else{
     path(c,future,"#311f17b8",4.8*s);
     path(c,future,"#ffd180",2.5*s)
   }
   nodes.forEach(([x,y],j)=>{if(j%2===0)disk(c,x,y,2.4*s,"#f1f5ff","#102638",.9)});
   if(e.seam&&e.seam.duration>0){
     const keep=e.seam.retained||0;
     const bridge=e.path.slice(Math.round(keep/e.dt),Math.round((keep+e.seam.duration)/e.dt)+1).map(toPoint);
     if(clock<e.time+keep+e.seam.duration+.5)path(c,bridge,"#e5b2ff",3.8*s)
   }
   const age=clock-e.time;
   if(age<1.6&&age>=0&&e.path.length){
       const [x,y]=toPoint(e.path[0]);
       c.save();c.globalAlpha=1-age/1.6;disk(c,x,y,(6+age*18)*s,null,"#ffe7ad",1.6);c.restore()
   }
 }
 const trail=run.ticks.slice(0,Math.floor(clock/(run.ticks[1]?.[0]||1))+1).map(p=>[X(p[1]),Y(p[2])]);
 trail.push([px,py]);path(c,trail,"#03262fbe",6.5*s);path(c,trail,"#58f3c7",3.45*s);
 for(const other of DATA.runs){
   if(other===run)continue;
   const p=other.ticks[Math.min(other.ticks.length-1,Math.round(clock/(other.ticks[1]?.[0]||1)))];
   disk(c,X(p[1]),Y(p[2]),6*s,"#18243690",other.id==="v20"?"#ffd1ad":"#f4b8e6bd",1.5)
 }
 c.save();c.translate(px,py);c.rotate(-tick[4]);c.scale(s,s);
 c.shadowColor="#061621bf";c.shadowBlur=6;
 disk(c,0,0,16,"#0a2432e8","#71f4cb",1.4);c.shadowBlur=0;
 c.fillStyle="#e4fff7";c.beginPath();c.moveTo(12.3,0);c.lineTo(-8.5,-8);c.lineTo(-4.7,0);c.lineTo(-8.5,8);c.closePath();c.fill();
 c.restore();c.restore()
}
function chart(id,values,colour,bg){
 const cv=$(id),{ctx:c,w,h}=prepare(cv);if(!w||!h)return;
 const low=Math.min(0,...values,...(bg||[])),high=Math.max(1,...values,...(bg||[]))*1.12;
 const x=t=>5+((w-10)*t/(end||1)),y=a=>h-9-(h-18)*(a-low)/(high-low);
 for(let i=0;i<3;i++){const yy=9+i*(h-18)/2;path(c,[[5,yy],[w-5,yy]],"#dbe4e5",1)}
 for(const e of run.events){
   if(!e.time)continue;
   const ex=x(e.time);path(c,[[ex,7],[ex,h-7]],"#b6c9c9",.7,[2,3])
 }
 const points=ys=>ys.map((v,i)=>[x(run.ticks[i][0]),y(v)]);
 if(bg){
    c.fillStyle="#d6e2df";c.beginPath();c.moveTo(5,h-9);
    for(const [a,b] of points(bg))c.lineTo(a,b);c.lineTo(w-5,h-9);c.fill()
 }
 const p=points(values);path(c,p,colour+"73",1.4);path(c,p.slice(0,Math.floor(clock/(run.ticks[1]?.[0]||1))+1),colour,1.7);
 const v=values[Math.min(values.length-1,Math.round(clock/(run.ticks[1]?.[0]||1)))];
 path(c,[[x(clock),4],[x(clock),h-5]],"#345058",1);
 disk(c,x(clock),y(v),3.6,colour,"white",1.5)
}
function draw(){
 if(!run)return;
 const mi=getIndex(run.maps,clock);updateMap(mi);
 const m=run.maps[mi],ei=getIndex(run.events,clock),e=run.events[ei];
 const ticks=run.ticks,i=clamp(clock/(ticks[1]?.[0]||1),0,ticks.length-1),k=Math.floor(i),a=i-k;
 const one=ticks[k],two=ticks[k+1]||one;
 const row=one.map((v,j)=>{
    if(v==null||two[j]==null||j===11)return v;
    const diff=two[j]-v;
    return v+a*(j===4?Math.atan2(Math.sin(diff),Math.cos(diff)):diff)
 });
 loadStreets(row);drawScene(row,e);drawFeeds(row,mi);plotTrace();cellMeter(row);
 chart("alt",ticks.map(t=>t[3]),"#046d60",surface);
 chart("delta",step,"#b35328");
 txt("now",format(clock));$("seek").value=clock;
 txt("z",format(row[3]));txt("speed",format(row[5]));txt("agl",format(row[11]));
 txt("err",format(Math.hypot(row[1]-row[8],row[2]-row[9],row[3]-row[10]),2));
 const done=clock>=end-.001;
 const phase=done?label(run.metrics.status):(run.metrics.stop_at_s!=null&&clock>=run.metrics.stop_at_s)?
       pick("Braking","制动中"):e?.frontier?pick("Exploring","局部探索"):pick("Goal approach","终点进近");
 const search=currentSearch();
 $("detection").hidden=!search;
 if(search){
   const state=search.cue?(search.leg?pick("Leg ","指令段 ")+search.leg+"/"+search.turns:pick("Cue · ","等待地标 · ")+label(search.cue)):run.prompt==="checkpoint patrol"?pick("Checkpoints","巡检点"):search.locked?pick("Target confirmed","目标已确认"):pick("Scanning","正在搜索");
   const pos=search.locked?search.goal:search.det?.point;
   const rig=run.rig,at=rig?.frames.at(-1).time,hit=rig?.confirmed;
   let info=state+(search.leg&&search.cue?"":"  "+search.hits+"/"+search.required)+(pos?"\nX "+format(pos[0])+"   Y "+format(pos[1])+" m":"");
   if(hit&&clock>=at&&search.leg){
     const [f,r,d]=hit.body;
     info=state+"  ·  "+pick("Fix at ","定位于 ")+format(at)+" s"+
       "\n"+pick("F / R / D  ","前 / 右 / 下  ")+[f,r,d].map(x=>format(x)).join(" / ")+" m"+
       "\n"+pick("Target  ","目标  ")+"X "+format(hit.point[0])+"  Y "+format(hit.point[1])+"  Z "+format(hit.point[2])+" m";
   }
   txt("detection",info);
 }
 txt("phase",search&&!done&&run.prompt!=="checkpoint patrol"?(search.cue&&search.leg?pick("Turn sequence","执行转向"):search.locked?pick("Approach","转向目标"):pick("Area search","区域搜索")):phase);$("phase").classList.toggle("bad",done&&run.metrics.status!=="arrived");
 if($("permitLegend")&&(run.releases?.length||!$("permitLegend").hidden))grantLabels();
 txt("rev",String(ei+1).padStart(2,"0")+" / "+String(run.events.length).padStart(2,"0"));
 txt("event",e?label(e.reason==="frontier"?"frontierReason":e.reason)+" · "+format(e.time)+" s":"—");
 const adjust=e?.reason==="sight distance"?run.clock_notes?.find(q=>Math.abs(q.time-e.time)<1e-6):null;
 if($("sightNote")){
   $("sightNote").hidden=!adjust;
   if(adjust){
     txt("sightTitle",pick("Vision / trigger","可见段 / 触发距离"));
     txt("sightRange",(adjust.unseen_m==null?"—":format(adjust.unseen_m,2))+" / "+format(adjust.trigger_m,2)+" m");
     txt("clockTitle",pick("Rate / delay","时间倍率 / 延时"));
     txt("clockRate",format(adjust.rate,2)+"× / +"+format(adjust.delay_s,1)+" s");
   }
 }
 txt("cands",e?e.candidates+" / "+e.expanded:"—");
 txt("bridge",e?.seam?format(e.seam.retained||0,1)+" / "+format(e.seam.duration,1)+" s":"—");
 txt("jump",e?.seam?format(e.seam.after[1],3)+" m/s":"—");
 txt("mapstatus",pick("Seen ","已建图 ")+cells.size+" / "+run.grid.width*run.grid.height+"  ·  +"+(m?.new||0)+"  ·  "+format((m?.bytes||0)/1024,1)+" KiB");
 if(ei!==eventIndex){[...$("pins").children].forEach((b,j)=>b.classList.toggle("on",j===ei));eventIndex=ei}
}
function playLoop(now){
 if(now-prev<1000/28){requestAnimationFrame(playLoop);return}
 const dt=Math.min(.2,(now-prev)/1000);prev=now;
 if(playing&&active&&!document.hidden&&end>0){
   if(clock>=end){stalled+=dt;if(stalled>=1.25){clock=0;stalled=0}}
   else clock=Math.min(end,clock+dt*Number($("rate").value));
   draw()
 }
 requestAnimationFrame(playLoop)
}
$("map").addEventListener("pointermove",ev=>{
 if(!mapInfo||ev.pointerType==="touch")return;
 const b=$("map").getBoundingClientRect(),px=ev.clientX-b.left,py=ev.clientY-b.top;
 const {u,left,bottom}=mapInfo;
 const col=Math.floor((px-left)/u),row=Math.floor((bottom-py)/u),g=run.grid;
 const el=$("tip");
 if(col<0||col>=g.width||row<0||row>=g.height){el.style.display="none";return}
 const id=row*g.width+col,p=worldCell(id);
 const x=g.x0+col*g.cell,y=g.y0+row*g.cell;
 const name=p?pick(DATA.kinds[p[3]],landZh[p[3]]):pick("Unknown","未观测");
 let text=name+"   ("+x+", "+y+") m";
 if(p)text+="\n"+pick("Ground / top ","地面 / 顶高 ")+format(p[1])+" / "+format(p[2])+" m";
 const q=evidence.get(id);
 if(localMap()&&q)text+="\n"+classText(q,3)+"\n"+q.n+pick(" obs · top "," 帧 · 顶高 ")+format(q.h)+" ± "+format(q.sigma,2)+" m";
 if(layer==="risk"&&q)text+="\n"+bandInfo(id,q);
 if(layer==="cost")text+="\n"+(blocked.has(id)?pick("No overflight","禁止飞越"):pick("Penalty ","代价 ")+format(urbanMode()?q?.cost:run.truth.cost[id],2));
 if(layer==="seen"&&p?.[4])text+="\n"+pick("Coarse estimate","压缩估计");
 if(layer==="seen"&&air.has(id))text+="\n"+pick("Ray bound ","射线高度界 ")+format(air.get(id))+" m";
 el.textContent=text;el.style.display="block";
 el.style.left=clamp(px+10,4,b.width-el.offsetWidth-4)+"px";
 el.style.top=clamp(py+10,4,b.height-el.offsetHeight-4)+"px"
});
$("map").addEventListener("pointerleave",()=>{$("tip").style.display="none"});
$("language").onclick=()=>{lang=lang==="zh"?"en":"zh";translate();draw()};
$("play").onclick=()=>{if(!playing&&clock>=end)seek(0);setPlay(!playing)};
$("seek").oninput=()=>seek(Number($("seek").value));
$("back").onclick=()=>seek(run.events.slice().reverse().find(e=>e.time<clock-.04)?.time??0);
$("next").onclick=()=>seek(run.events.find(e=>e.time>clock+.04)?.time??end);
for(const id of ["alt","delta"]){
 $(id).onclick=e=>seek(end*(e.offsetX-5)/Math.max(1,$(id).clientWidth-10))
}
if(["0.5","1","2","4","8"].includes(query.get("speed")))$("rate").value=query.get("speed");
window.addEventListener("keydown",e=>{
 if(e.target!==document.body)return;
 if(e.key===" "){e.preventDefault();$("play").click()}
 if(e.key==="ArrowRight")seek(clock+1);
 if(e.key==="ArrowLeft")seek(clock-1)
});
switchRun(Math.max(0,DATA.runs.findIndex(r=>r.id===query.get("variant"))),true);layout();media.addEventListener("change",layout);
window.addEventListener("resize",()=>{cache="";draw()});
if("IntersectionObserver" in window)new IntersectionObserver(es=>{active=es[0].isIntersecting}).observe($("mapbox"));
if(embed&&"ResizeObserver" in window)new ResizeObserver(()=>{
  parent.postMessage({demo:location.pathname.split("/").pop(),bevHeight:Math.ceil(document.querySelector(".wrap").getBoundingClientRect().height)},"*")
}).observe(document.querySelector(".wrap"));
requestAnimationFrame(playLoop);
window.player={seek,switchRun,layout,draw,setPlay,detail:streetsReady,feed(k){feedMode=k;feedKey="";positionControls();draw()},get run(){return run},get data(){return DATA},get time(){return clock},
  camera(yaw,tilt,scale){chaseYaw=yaw;chaseTilt=tilt;zoom=scale},
  layer(k){if(!["seen","world","cost","risk"].includes(k))return;if(k==="risk"&&!run.maps[0]?.band)return;layer=k;translate();draw()}};
document.documentElement.dataset.ready="true";
}
