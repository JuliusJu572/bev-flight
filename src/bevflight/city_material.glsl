// Fragment material code shared between OpenGL (camera export) and WebGL (replay).
uniform sampler2D cityOrtho;
uniform sampler2D cityShadow;
float cityHash(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * vec3(.1031,.1030,.0973));
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}
float cityNoise(vec2 p) {
    vec2 a = floor(p), b = fract(p);
    b = b*b*(3.-2.*b);
    return mix(mix(cityHash(a),cityHash(a+vec2(1.,0.)),b.x),
               mix(cityHash(a+vec2(0.,1.)),cityHash(a+1.),b.x),b.y);
}
vec3 citySky(vec3 dir) {
    vec3 sun = normalize(vec3(-1.,-1.,1.57));
    float day = pow(max(0.,dot(dir,sun)),10.);
    return mix(vec3(.80,.873,.919),vec3(.276,.57,.815),
               smoothstep(-.13,.68,dir.z)) + day*vec3(.15,.125,.090);
}
vec3 cityWall(vec3 p, vec3 n, float style, float base, vec3 v, float dist) {
    float k=fract(style*.382);
    float u=dot(p.xy, normalize(vec2(-n.y,n.x)+vec2(.000001,0.)));
    float h=p.z-base;
    float rowHeight=mix(2.88,3.62,fract(style*.217));
    vec2 grid=vec2(u/mix(2.17,3.5,k)+k*11.,h/rowHeight);
    vec2 cell=floor(grid);
    vec2 uv=fract(grid);
    float pane=cityHash(cell+style*11.);
    float halfW=mix(.23,.38,fract(style*.754));
    float halfH=mix(.238,.315,fract(style*.316));
    vec2 d=abs(uv-vec2(.5,.54))-vec2(halfW,halfH);
    float aa=clamp(.005+dist*.00038,.006,.19);
    float opening=1.-smoothstep(-aa,aa,max(d.x,d.y));
    vec3 plaster=mix(vec3(.89,.855,.77),vec3(.72,.64,.54),k);
    if (style<11.) plaster=mix(vec3(.57,.60,.614),vec3(.80,.795,.765),k);
    if (style>58.) plaster=mix(vec3(.65,.415,.295),vec3(.75,.623,.51),k);
    vec3 glass=mix(vec3(.094,.138,.176),vec3(.325,.426,.503),pane);
    float blind=smoothstep(.64,.81,pane)*(1.-smoothstep(.75*pane,.76*pane+aa,uv.y));
    glass=mix(glass,vec3(.616,.622,.588),blind);
    glass+=.19*pow(1.-abs(dot(n,v)),3.);
    float frame=1.-smoothstep(.012,.026+aa,min(abs(uv.x-.5),abs(max(d.x,d.y))));
    glass=mix(glass,vec3(.74,.764,.755),frame*clamp(1.-2.*aa,0.,.9));
    glass*=1.-.42*smoothstep(.54+halfH-.091,.54+halfH,uv.y);
    float sill=1.-smoothstep(.015,.031+aa,abs(d.y-.034));
    plaster*=1.-.24*sill*step(d.x,.052)*(1.-step(.5,uv.y));
    plaster*=mix(.67,1.,smoothstep(0.,2.,h));
    plaster*=.965+.046*cityNoise(vec2(u,h)*1.45);
    vec3 wall=mix(plaster,glass,opening*smoothstep(.3,.76,h));
    return mix(wall,mix(plaster,vec3(.32,.395,.456),4.*halfW*halfH),smoothstep(170.,490.,dist));
}
vec3 shadeCity(vec3 p,vec3 norm,float kind,float aux,vec3 eye,float dist) {
    vec3 v=normalize(eye-p);
    vec3 n=normalize(norm);
    if (dot(n,v)<0.) n=-n;
    vec3 sun=normalize(vec3(-1.,-1.,1.57));
    float l=max(0.,dot(sun,n));
    vec2 st=p.xy*.001;
    vec3 tex=texture2D(cityOrtho,vec2(st.x,1.-st.y)).rgb;
    float height=(texture2D(cityShadow,st).r*255.-24.)/1.5;
    float occlusion=smoothstep(.8,2.7,height-p.z);
    vec3 light=mix(vec3(.655,.724,.805),vec3(1.10,1.075,1.),l*(1.-occlusion));
    vec3 col;
    if (kind<1.5) {
        col=tex*mix(vec3(1.),light,kind<.5?.24:.63);
        col=pow(max(vec3(.001),col),vec3(.88,.906,.908));
    } else if (kind<69.) {
        col=cityWall(p,n,kind,aux/32.-128.,v,dist)*light;
    } else if (kind<75.) {
        col=vec3(.224,.188,.143)*light;
    } else {
        float x=floor(aux+.5);
        vec3 tint=vec3(floor(x/2048.),mod(floor(x/32.),64.),mod(x,32.))/vec3(31.,63.,31.);
        vec2 uv=p.xy+vec2(.476,.636)*p.z;
        float noise=.54*cityNoise(uv*1.55)+.32*cityNoise(uv*4.1)+.14*cityNoise(uv*12.8);
        col=mix(tint,.27*tex+vec3(.12,.19,.05),.28);
        col*=mix(vec3(.61,.694,.62),vec3(1.31,1.36,1.03),.27+.73*l);
        col*=.557+1.07*noise;
    }
    float fog=1.-exp(-.00049*dist-.00000075*dist*dist);
    return mix(col,citySky(-v),fog);
}
