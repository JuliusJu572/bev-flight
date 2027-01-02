/* Optional equivalents of the two virtual, non-executable bounds in planner.py.
   No Python object is accessed from the numerical loops. Arguments are bytes
   to keep this module independent of NumPy's binary interface. */
static int cheaper(const double *d, int a, int b) {
    return d[a]<d[b] || (d[a]==d[b] && a<b);
}

static void insert_or_decrease(int *heap,int *where,int *n,const double *d,int v) {
    int at=where[v];
    if (at<0) at=(*n)++;
    while (at>0) {
        int parent=(at-1)/2;
        int p=heap[parent];
        if (!cheaper(d,v,p)) break;
        heap[at]=p;
        where[p]=at;
        at=parent;
    }
    heap[at]=v;
    where[v]=at;
}

static int take_min(int *heap,int *where,int *n,const double *d) {
    int v=heap[0], last=heap[--(*n)], at=0;
    where[v]=-2;
    if (!*n) return v;
    while (at<*n/2) {
        int child=2*at+1;
        if (child+1<*n && cheaper(d,heap[child+1],heap[child])) ++child;
        if (!cheaper(d,heap[child],last)) break;
        int u=heap[child];
        heap[at]=u;
        where[u]=at;
        at=child;
    }
    heap[at]=last;
    where[last]=at;
    return v;
}

static PyObject *distances(PyObject *self,PyObject *args) {
    PyObject *seeds,*offsets,*costs;
    if (!PyArg_ParseTuple(args,"SSS:distances",&seeds,&offsets,&costs)) return NULL;
    Py_ssize_t n=PyBytes_GET_SIZE(seeds)/8;
    Py_ssize_t k=PyBytes_GET_SIZE(offsets)/8;
    if (n<=0 || n>INT32_MAX || k<=0 || k>64 || n>PY_SSIZE_T_MAX/8/k ||
        PyBytes_GET_SIZE(seeds)!=8*n || PyBytes_GET_SIZE(offsets)!=8*k ||
        PyBytes_GET_SIZE(costs)!=8*n*k) {
        PyErr_SetString(PyExc_ValueError,"invalid distance field dimensions");
        return NULL;
    }
    int64_t delta[64];
    memcpy(delta,PyBytes_AS_STRING(offsets),8*k);
    for (int a=0;a<k;++a) if (delta[a]>INT32_MAX || delta[a]<INT32_MIN) {
        PyErr_SetString(PyExc_ValueError,"invalid step");
        return NULL;
    }
    double *d=PyMem_Malloc(n*sizeof(double));
    int *heap=PyMem_Malloc(n*sizeof(int)),*where=PyMem_Malloc(n*sizeof(int));
    if (!heap || !where || !d) {
        PyMem_Free(d);PyMem_Free(heap);PyMem_Free(where);
        return PyErr_NoMemory();
    }
    memcpy(d,PyBytes_AS_STRING(seeds),8*n);
    const char *w=PyBytes_AS_STRING(costs);
    int size=0;
    Py_BEGIN_ALLOW_THREADS
    for (int i=0;i<n;++i) {
        where[i]=-1;
        if (isfinite(d[i])) insert_or_decrease(heap,where,&size,d,i);
    }
    while (size) {
        int i=take_min(heap,where,&size,d);
        for (int a=0;a<k;++a) {
            int64_t j=(int64_t)i+delta[a];
            if (j<0 || j>=n || where[j]==-2) continue;
            double edge=get_f64(w,a*n+i);
            if (edge<0. || !isfinite(edge)) continue;
            double candidate=d[i]+edge;
            if (candidate<d[j]) {
                d[j]=candidate;
                insert_or_decrease(heap,where,&size,d,(int)j);
            }
        }
    }
    Py_END_ALLOW_THREADS
    PyObject *result=PyBytes_FromStringAndSize((const char *)d,n*8);
    PyMem_Free(d);PyMem_Free(heap);PyMem_Free(where);
    return result;
}

/* A shift by the aircraft's radius turns each cell into a closed slab. Check
   identical y/x order and edge ties to vision-independent crossed_cells. */
static double tail_floor(const char *required,int w,int h,double x0,double y0,
          double cell,int sx,int sy,double gx,double gy,double gz,double radius,
          double zmin,double zmax,double eps) {
    double ax=x0+cell*sx,ay=y0+cell*sy,dx=gx-ax,dy=gy-ay;
    double half=cell*.5+radius, value=zmin;
    int xa=(int)ceil((fmin(ax,ax+dx)-half-x0)/cell-eps);
    int xb=(int)floor((fmax(ax,ax+dx)+half-x0)/cell+eps);
    int ya=(int)ceil((fmin(ay,ay+dy)-half-y0)/cell-eps);
    int yb=(int)floor((fmax(ay,ay+dy)+half-y0)/cell+eps);
    for (int y=ya;y<=yb;++y) {
        double cy=y0+cell*y;
        double lo=0,hi=1;
        if (fabs(dy)>eps) {
            double p=(cy-ay-half)/dy,q=(cy-ay+half)/dy;
            lo=fmax(0.,fmin(p,q));hi=fmin(1.,fmax(p,q));
        }
        if (lo>hi+eps) continue;
        int left=xa,right=xb;
        if (xb-xa>3) {
            double a0=ax+dx*lo,a1=ax+dx*hi,margin=eps*(1.+fabs(dx)/cell);
            int l=(int)ceil((fmin(a0,a1)-half-x0)/cell-margin);
            int r=(int)floor((fmax(a0,a1)+half-x0)/cell+margin);
            if (l>left) left=l;
            if (r<right) right=r;
        }
        for (int x=left;x<=right;++x) {
            double enter=lo,leave=hi;
            if (fabs(dx)>eps) {
                double cx=x0+cell*x;
                double p=(cx-ax-half)/dx,q=(cx-ax+half)/dx;
                enter=fmax(lo,fmin(p,q));leave=fmin(hi,fmax(p,q));
            }
            if (enter>leave+eps) continue;
            if (x<0 || x>=w || y<0 || y>=h) return INFINITY;
            double req=get_f64(required,y*w+x);
            if (req==-INFINITY) continue;
            if (!isfinite(req)) return INFINITY;
            double f=req>gz?leave:enter;
            if (f>=1.-eps) {
                if (req>gz+eps) return INFINITY;
            } else {
                value=fmax(value,(req-f*gz)/(1.-f));
            }
            if (value>zmax+eps) return value;
        }
    }
    return value;
}

static PyObject *tails(PyObject *self,PyObject *args) {
    PyObject *required,*mask;
    int w,h;
    double x0,y0,cell,gx,gy,gz,radius,zmin,zmax,eps;
    if (!PyArg_ParseTuple(args,"SSiidddddddddd:tails",&required,&mask,&w,&h,&x0,&y0,&cell,
            &gx,&gy,&gz,&radius,&zmin,&zmax,&eps)) return NULL;
    int64_t n=(int64_t)w*h;
    if (w<=0 || h<=0 || w>1000000 || h>1000000 || n>INT32_MAX ||
        n>PY_SSIZE_T_MAX/8 || PyBytes_GET_SIZE(required)!=8*n || PyBytes_GET_SIZE(mask)!=n ||
        !(cell>=1.e-5 && cell<=1.e6 && fabs(x0)<1.e9 && fabs(y0)<1.e9 &&
          fabs(gx-x0)<=(w+1)*cell && fabs(gy-y0)<=(h+1)*cell &&
          radius>=0 && radius<=cell*10 && eps>=0. && eps<=.0001)) {
        PyErr_SetString(PyExc_ValueError,"invalid tail dimensions or bounds");
        return NULL;
    }
    PyObject *out=PyBytes_FromStringAndSize(NULL,8*n);
    if (!out) return NULL;
    char *result=PyBytes_AS_STRING(out);
    const char *r=PyBytes_AS_STRING(required),*active=PyBytes_AS_STRING(mask);
    Py_BEGIN_ALLOW_THREADS
    for (int i=0;i<n;++i) {
        double floor_z=active[i]?
            tail_floor(r,w,h,x0,y0,cell,i%w,i/w,gx,gy,gz,radius,zmin,zmax,eps):INFINITY;
        memcpy(result+8*(Py_ssize_t)i,&floor_z,8);
    }
    Py_END_ALLOW_THREADS
    return out;
}


/* Reverse relaxation over (x, y, z). A move's critical departure floor
   depends on x and y, not on the level. Keep it in 2D instead of allocating
   26 copies of the full 3D lattice. Inputs come from altitude_bound(). */
static PyObject *layer_distances(PyObject *self, PyObject *args) {
    PyObject *ends, *levels, *extra, *floors, *steps;
    int width, height;
    if (!PyArg_ParseTuple(args, "SSSSSii:layer_distances",
                          &ends, &levels, &extra, &floors, &steps, &width, &height))
        return NULL;
    int64_t plane = (int64_t)width * height;
    Py_ssize_t nz = PyBytes_GET_SIZE(levels) / 8;
    Py_ssize_t moves = PyBytes_GET_SIZE(steps) / 40;
    if (width <= 0 || height <= 0 || plane > INT32_MAX ||
        nz < 1 || nz > INT32_MAX / plane || moves < 1 || moves > 26 ||
        plane > PY_SSIZE_T_MAX / 8 / nz || plane > PY_SSIZE_T_MAX / 8 / moves ||
        PyBytes_GET_SIZE(levels) != 8 * nz || PyBytes_GET_SIZE(steps) != 40 * moves ||
        PyBytes_GET_SIZE(ends) != 8 * plane * nz || PyBytes_GET_SIZE(extra) != 8 * plane * nz ||
        PyBytes_GET_SIZE(floors) != 8 * plane * moves) {
        PyErr_SetString(PyExc_ValueError, "invalid altitude field dimensions");
        return NULL;
    }
    const char *step = PyBytes_AS_STRING(steps);
    int dx[26], dy[26], dk[26];
    double duration[26], climb[26];
    for (int a = 0; a < moves; a++) {
        double x = get_f64(step, 5*a), y = get_f64(step, 5*a+1), k = get_f64(step, 5*a+2);
        duration[a] = get_f64(step, 5*a+3);
        climb[a] = get_f64(step, 5*a+4);
        if (!(fabs(x) <= 1 && fabs(y) <= 1 && fabs(k) <= 1) ||
            trunc(x) != x || trunc(y) != y || trunc(k) != k ||
            !(duration[a] > 0) || !(climb[a] >= 0)) {
            PyErr_SetString(PyExc_ValueError, "invalid altitude primitive");
            return NULL;
        }
        dx[a] = (int)x; dy[a] = (int)y; dk[a] = (int)k;
    }

    int n = (int)(plane * nz);
    double *d = PyMem_Malloc(n * sizeof(double));
    int *heap = PyMem_Malloc(n * sizeof(int)), *where = PyMem_Malloc(n * sizeof(int));
    if (!d || !heap || !where) {
        PyMem_Free(d); PyMem_Free(heap); PyMem_Free(where);
        return PyErr_NoMemory();
    }
    memcpy(d, PyBytes_AS_STRING(ends), n * sizeof(double));
    const char *z = PyBytes_AS_STRING(levels);
    const char *cost = PyBytes_AS_STRING(extra);
    const char *floor = PyBytes_AS_STRING(floors);
    int size = 0;
    Py_BEGIN_ALLOW_THREADS
    for (int i = 0; i < n; i++) {
        where[i] = -1;
        if (isfinite(d[i])) insert_or_decrease(heap, where, &size, d, i);
    }
    while (size) {
        int i = take_min(heap, where, &size, d);
        int k = i / plane, cell = i % plane;
        int x = cell % width, y = cell / width;
        double multiplier = 1.0 + get_f64(cost, i);
        if (!(multiplier >= 1.0)) continue;
        for (int a = 0; a < moves; a++) {
            int px = x-dx[a], py = y-dy[a], pk = k-dk[a];
            if (px < 0 || py < 0 || pk < 0 || px >= width || py >= height || pk >= nz)
                continue;
            int p = py*width + px;
            int j = (int)(pk*plane + p);
            if (where[j] == -2 || get_f64(z, pk) < get_f64(floor, a*plane+p)) continue;
            double edge = duration[a] * multiplier + climb[a];
            double proposal = d[i] + edge;
            if (proposal < d[j]) {
                d[j] = proposal;
                insert_or_decrease(heap, where, &size, d, j);
            }
        }
    }
    Py_END_ALLOW_THREADS
    PyObject *result = PyBytes_FromStringAndSize((const char *)d, n * sizeof(double));
    PyMem_Free(d); PyMem_Free(heap); PyMem_Free(where);
    return result;
}

/* Fused reverse search. Borrow the eight already-computed swept-edge
   floors and read the current cell's semantic cost just once. Avoid
   constructing and copying eight full double cost grids per level. */
static int doubles_buffer(PyObject *item,Py_buffer *view,Py_ssize_t n) {
    if(PyObject_GetBuffer(item,view,PyBUF_CONTIG_RO|PyBUF_FORMAT)<0) return 0;
    if(!view->format || strcmp(view->format,"d")!=0 || view->len!=8*n ||
       view->itemsize!=8 || !PyBuffer_IsContiguous(view,'C')) {
        PyErr_SetString(PyExc_ValueError,"expected a contiguous float64 field");
        return 0;
    }
    return 1;
}

static PyObject *planar(PyObject *self,PyObject *args) {
    PyObject *seeds,*actions,*extra;
    double z;
    if(!PyArg_ParseTuple(args,"OOdO!:planar",&seeds,&extra,&z,&PyTuple_Type,&actions)) return NULL;
    const Py_ssize_t k=PyTuple_GET_SIZE(actions);
    Py_buffer src={0},cost={0},floor[8]={{0}};
    int offset[8],*heap=NULL,*where=NULL;
    double time[8],*d=NULL;
    PyObject *out=NULL;
    if(!k || k>8 || !isfinite(z)) {
        PyErr_SetString(PyExc_ValueError,"invalid level or moves");return NULL;
    }
    if(PyObject_GetBuffer(seeds,&src,PyBUF_CONTIG_RO|PyBUF_FORMAT)<0) return NULL;
    const Py_ssize_t n=src.len/8;
    if(n<=0 || n>INT32_MAX || n*8!=src.len || src.itemsize!=8 || !src.format ||
       strcmp(src.format,"d")!=0 || !PyBuffer_IsContiguous(&src,'C')){
        PyErr_SetString(PyExc_ValueError,"expected nonempty float64 seeds");goto done;
    }
    if(extra!=Py_None && !doubles_buffer(extra,&cost,n)) goto done;
    for(Py_ssize_t j=0;j<k;++j) {
        PyObject *array;
        if(!PyArg_ParseTuple(PyTuple_GET_ITEM(actions,j),"idO",&offset[j],&time[j],&array))goto done;
        if(!(time[j]>0. && isfinite(time[j]))) {
            PyErr_SetString(PyExc_ValueError,"invalid move time");goto done;
        }
        if(!doubles_buffer(array,&floor[j],n))goto done;
    }
    d=PyMem_Malloc(n*8);heap=PyMem_Malloc(n*sizeof(int));where=PyMem_Malloc(n*sizeof(int));
    if(!d || !heap || !where){PyErr_NoMemory();goto done;}
    memcpy(d,src.buf,n*8);
    int size=0;
    /* The caller owns the borrowed cost grids. Hold the GIL while reading. */
    for(int i=0;i<n;++i) {
        where[i]=-1;
        if(isfinite(d[i])) insert_or_decrease(heap,where,&size,d,i);
    }
    while(size) {
        int i=take_min(heap,where,&size,d);
        double scale=cost.obj?1.+get_f64(cost.buf,i):1.;
        if(!(scale>=0.))continue;
        for(int j=0;j<k;++j){
            int64_t into=(int64_t)i+offset[j];
            if(into<0 || into>=n || where[into]==-2 || !(get_f64(floor[j].buf,i)<=z))continue;
            /* Match the two rounded operations of NumPy then Dijkstra. */
            volatile double step=time[j]*scale;
            double candidate=d[i]+step;
            if(candidate<d[into]){
                d[into]=candidate;
                insert_or_decrease(heap,where,&size,d,(int)into);
            }
        }
    }
    out=PyBytes_FromStringAndSize((const char*)d,n*8);
done:
    for(int j=0;j<k;++j) if(floor[j].obj) PyBuffer_Release(&floor[j]);
    if(cost.obj) PyBuffer_Release(&cost);
    PyBuffer_Release(&src);
    PyMem_Free(heap); PyMem_Free(where); PyMem_Free(d);
    return out;
}
