// Expand a measured, colour-sampled canopy seed into a 3-D crown.
// Vertex number i is in [0,count). Attribute groups use raw uint16 units.
ATTR vec3 trunk;
ATTR vec3 crown;
ATTR vec2 element;
uniform vec3 eye, rightAxis, downAxis, frontAxis;
uniform vec2 scale, clip;
uniform float focal;
VARY vec3 pigment;
VARY vec4 leaf;
VARY float axial;
float rnd(vec2 p) {
    vec3 a=fract(vec3(p.xyx)*vec3(.1031,.1030,.0973));
    a+=dot(a,a.yzx+33.33);
    return fract((a.x+a.y)*a.z);
}
void main(){
    vec3 base=trunk/32.-vec3(0.,0.,128.);
    float h=crown.x/64.;
    float radius=crown.y/512.;
    vec3 tint=vec3(floor(crown.z/2048.),mod(floor(crown.z/32.),64.),mod(crown.z,32.))/vec3(31.,63.,31.);
    float tree=rnd(trunk.xy*.047);
    float i=element.x;
    float count=element.y;
    float t=(i+.5)/count;
    float seed=tree*100.;
    float k=rnd(vec2(i,seed));
    float r=rnd(vec2(seed,i+19.));
    float a=i*2.39996323+seed+k*.68;
    float z=mix(-.96,.96,t);
    float spread=sqrt(max(0.,1.-z*z));
    float rw=radius*mix(.81,1.21,tree);
    float rw2=rw*(.24+.65*sqrt(r))*spread;
    float width=rw*(.37+.28*k)*sqrt(36./count)*mix(.68,1.,spread);
    float bottom=mix(.265,.49,rnd(trunk.yx));
    vec3 offset=vec3(cos(a)*rw2,sin(a)*rw2,h*mix(bottom,.976,t));
    offset.xy+=rw*.14*vec2(sin(seed),cos(seed))*(2.*t-1.);
    vec3 point=base+offset;
    point.z=min(base.z+h-width*.72,point.z);
    vec3 view=point-eye;
    float depth=dot(frontAxis,view);
    axial=depth;
    gl_Position=vec4(scale*vec2(dot(rightAxis,view),-dot(downAxis,view)),
                     clip.x*depth+clip.y,depth);
    float diameter=2.*width*focal/max(depth,.1);
    gl_PointSize=clamp(diameter,1.2,192.);
    float direct=dot(normalize(vec3(offset.xy/rw,z)),normalize(vec3(-.87,-1.,1.53)));
    float lum=(.65+.34*t)*mix(.78,1.50,direct*.5+.5)*(.72+.47*k);
    tint=mix(tint,vec3(.207,.267,.128)*(.73+.64*tree),.39);
    tint*=vec3(.94+tree*.18,1.,.85+.23*r);
    pigment=tint*lum;
    leaf=vec4(k*77.,r*25.,diameter,tree);
    if (point.x<0. || point.x>=1000. || point.y<0. || point.y>=1000.) gl_Position=vec4(2.);
}
