// Visualization-only surface detail. Neither imagery outside the sensor
// footprint nor the identifiers of these materials are fed to the aircraft.
uniform sampler2D cityDetail;
uniform vec4 detailArea; // lower left and inverse width, height in metres
uniform float detailPixels;
float cityCloud(vec2 x) {
    mat2 turn=mat2(1.62,-1.16,1.16,1.62);
    float f=.49*cityNoise(x);
    x=turn*x; f+=.27*cityNoise(x);
    x=turn*x; f+=.132*cityNoise(x);
    x=turn*x; f+=.064*cityNoise(x);
    x=turn*x; f+=.033*cityNoise(x);
    return f;
}
vec3 cityAtmosphere(vec3 d) {
    vec3 sky=mix(vec3(.815,.874,.921),vec3(.22,.52,.81),smoothstep(-.081,.49,d.z));
    vec2 uv=d.xy/max(.03,d.z+.058)+vec2(10.,7.);
    float clouds=cityCloud(uv*1.48+cityNoise(uv*2.9)*.21);
    sky=mix(sky,vec3(.987,.980,.974),.82*smoothstep(.48,.738,clouds)*smoothstep(-.025,.23,d.z));
    vec3 sun=normalize(vec3(-.54,-1.,1.47));
    return sky+vec3(.21,.185,.143)*pow(max(0.,dot(d,sun)),12.);
}
vec3 aerial(vec2 xy, float range) {
    vec2 st=xy*.001;
    vec2 fine=(xy-detailArea.xy)*detailArea.zw;
    vec2 edge=min(fine,1.-fine);
    float hi=smoothstep(.002,.043,min(edge.x,edge.y))*step(1.,detailPixels);
    vec3 base=texture2D(cityOrtho,vec2(st.x,1.-st.y)).rgb;
    vec3 detail=texture2D(cityDetail,vec2(fine.x,1.-fine.y)).rgb;
    return mix(base,detail,hi);
}
vec3 cityElevation(vec3 p,vec3 n,float k,float baseline,vec3 v,float dist) {
    // Create different wall finishes without projecting the roof photo down the walls.
    float u=dot(p.xy, normalize(vec2(-n.y,n.x)+vec2(.000001,0.)));
    float h=p.z-baseline;
    float r=fract(k*.7287);
    float t=fract(k*.3593);
    float aspect=fract(k*.6147);
    float light=cityHash(vec2(k,floor((h+.15)/3.2)));
    bool office=(t<.14 || h>40.);
    bool masonry=t>.83;
    float scale=office?1.82:mix(2.2,3.7,aspect);
    float floorSize=office?3.44:mix(2.98,3.48,r);
    float width=office?.461:mix(.22,.335,t);
    float extent=office?.325:mix(.216,.291,aspect);
    vec2 g=vec2(u/scale+aspect*11.,h/floorSize);
    vec2 f=fract(g);
    vec2 panel=floor(g);
    float pane=cityHash(panel+k*11.);
    vec2 e=abs(f-vec2(.5,.544))-vec2(width,extent);
    vec2 fw=clamp(fwidth(g)*.59,vec2(.003),vec2(.13));
    vec2 alpha=1.-smoothstep(-fw,fw,e);
    float area=alpha.x*alpha.y*smoothstep(.5,.92,h);
    vec3 plaster=mix(vec3(.936,.903,.823),vec3(.75,.674,.552),r);
    if (office) plaster=mix(vec3(.51,.535,.55),vec3(.84,.845,.818),r);
    else if (masonry) plaster=mix(vec3(.62,.381,.242),vec3(.741,.557,.431),r);
    else if (aspect<.26) plaster=mix(vec3(.852,.869,.865),vec3(.619,.64,.612),r);
    vec3 mirror=reflect(-v,n);
    float reflection=smoothstep(-.42,.02,mirror.z+.17*cityNoise(mirror.xy*9.+panel));
    vec3 glass=mix(vec3(.059,.099,.135),vec3(.223,.277,.314),pane);
    glass=mix(glass,vec3(.43,.572,.678),.19+.35*reflection+.19*pow(1.-abs(dot(n,v)),3.));
    float blind=step(.615,pane)*(1.-smoothstep(.55*pane-fw.y,.55*pane+fw.y,f.y));
    glass=mix(glass,vec3(.728,.718,.655)*(.68+.31*light),blind);
    float trim=1.-smoothstep(.013,.024+fw.x,min(abs(f.x-.5),abs(max(e.x,e.y))));
    float shutter=smoothstep(-.142,-.037,e.x)*step(f.x,.5)+.48*smoothstep(-.093,-.042,e.y)*step(.5,f.y);
    glass*=1.-.316*shutter;
    glass=mix(glass,masonry?vec3(.868,.854,.798):vec3(.58,.635,.655),trim*(1.-4.*fw.x));
    float sill=1.-smoothstep(.018,.029+fw.y,abs(e.y-.036));
    plaster*=1.-.302*sill*step(e.x,.052)*(1.-step(.5,f.y));
    float lintel=1.-smoothstep(.015,.023+fw.y,abs(f.y-.109));
    plaster*=1.-.13*lintel*(office?1.:.32);
    plaster*=.945+.058*cityNoise(vec2(u*.61,h*.093))+.031*cityNoise(vec2(u,h)*3.01);
    plaster*=mix(.46,1.,smoothstep(.12,2.52,h));
    vec3 result=mix(plaster,glass,area);
    return mix(result,mix(plaster,vec3(.315,.37,.414),4.*width*extent),
               smoothstep(.25,.93,max(fwidth(g.x),fwidth(g.y))));
}
vec3 shadeDetailed(vec3 p,vec3 norm,float kind,float aux,vec3 eye,float dist) {
    vec3 v=normalize(eye-p);
    vec3 n=normalize(norm);
    if (dot(n,v)<0.) n=-n;
    vec3 sun=normalize(vec3(-.87,-1.,1.53));
    float l=max(0.,dot(sun,n));
    vec3 tex=aerial(p.xy,dist);
    vec2 offset=(kind>1.5 && kind<69.)?n.xy*1.51:vec2(0.);
    float height=(texture2D(cityShadow,(p.xy+offset)*.001).r*255.-24.)/1.5;
    float occlusion=smoothstep(.7,3.75,height-p.z);
    vec3 light=mix(vec3(.634,.696,.79),vec3(1.20,1.135,.995),l*(1.-occlusion));
    vec3 col;
    if (kind<1.5) {
        col=tex*mix(vec3(1.),light,kind<.5?.34:.63);
        col=pow(max(vec3(.001),col),vec3(.922,.93,.96));
    } else if(kind<69.) {
        col=cityElevation(p,n,kind,aux/32.-128.,v,dist)*light;
    } else if(kind<75.) {
        col=vec3(.265,.222,.176)*light;
    } else {
        float x=floor(aux+.5);
        vec3 tint=vec3(floor(x/2048.),mod(floor(x/32.),64.),mod(x,32.))/vec3(31.,63.,31.);
        vec2 uv=p.xy+vec2(.476,.636)*p.z;
        float leaf=cityCloud(uv*1.27+cityNoise(uv*3.2)*.48);
        float clump=cityNoise(uv*2.11);
        float coverage=leaf+.14*clump+.17*abs(dot(n,v));
        if(coverage<.344 && dist<580.) discard;
        float green=smoothstep(-.038,.044,min(tex.g-tex.r*.95,tex.g-tex.b));
        col=mix(tint*vec3(.94,.96,.85),tex,.27+.44*green);
        col*=vec3(.91,1.014,.869)*(.34+1.38*leaf);
        col*=mix(vec3(.565,.63,.691),vec3(1.33,1.34,1.18),.21+.79*l);
        col*=mix(.76,1.,smoothstep(.36,.71,coverage));
    }
    float fog=1.-exp(-.000235*dist-.00000032*dist*dist);
    col=clamp((col-.34)*1.069+.346,.012,1.);
    return mix(col,mix(vec3(.714,.804,.89),vec3(.841,.897,.932),smoothstep(320.,1480.,dist)),fog);
}
