VARY vec3 pigment;
VARY vec4 leaf;
VARY float axial;
float leafHash(vec2 p) {
    vec3 a=fract(vec3(p.xyx)*vec3(.1031,.1030,.0973));
    a+=dot(a,a.yzx+33.33);
    return fract((a.x+a.y)*a.z);
}
float leafNoise(vec2 uv) {
    vec2 p=floor(uv), q=fract(uv);
    q=q*q*(3.-2.*q);
    return mix(mix(leafHash(p),leafHash(p+vec2(1.,0.)),q.x),
               mix(leafHash(p+vec2(0.,1.)),leafHash(p+1.),q.x),q.y);
}
void main(){
    vec2 p=gl_PointCoord*2.-1.;
    float r=dot(p,p);
    if (r>1.) discard;
    vec2 uv=p+leaf.xy;
    float small=smoothstep(2.,14.,leaf.z);
    float n=.47*leafNoise(uv*3.21)+.3*leafNoise(uv*8.09)+.23*leafNoise(uv*21.);
    float mask=n-.48*r;
    if(mask<mix(.18,.26,small)) discard;
    float rim=1.-smoothstep(.12,.91,r);
    float light=.73+.36*rim+.97*(n-.43)+.077*p.x-.11*p.y;
    vec3 c=pigment*light;
    float haze=1.-exp(-.000235*axial-.00000032*axial*axial);
    c=mix(c,vec3(.775,.847,.914),haze);
    TREEOUT
}
