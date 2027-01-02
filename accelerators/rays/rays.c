/* Optional accelerator for vision/camera.py. The dependency-free NumPy
   implementation defines the first-hit, near-parallel and corner-tie rules. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

static double get_f64(const char *data, Py_ssize_t i) {
    double x;
    memcpy(&x, data + sizeof(double)*i, sizeof(x));
    return x;
}

static PyObject *cast(PyObject *self, PyObject *args) {
    PyObject *rays, *top;
    int nx, ny, ix, iy;
    double x0, y0, cell, ox, oy, oz, span, eps;
    if (!PyArg_ParseTuple(args, "SSiiiidddddddd:cast",
                          &rays, &top, &nx, &ny, &ix, &iy, &x0, &y0, &cell,
                          &ox, &oy, &oz, &span, &eps)) return NULL;
    const Py_ssize_t nr = PyBytes_GET_SIZE(rays);
    if (nx <= 0 || ny <= 0 || (int64_t)nx*ny > INT32_MAX ||
        (int64_t)nx*ny > PY_SSIZE_T_MAX/8 ||
        PyBytes_GET_SIZE(top) != (int64_t)nx*ny*8 || nr%24 ||
        !(cell>0) || !(span>0) || !(eps>0)) {
        PyErr_SetString(PyExc_ValueError, "invalid raster or rays");
        return NULL;
    }
    const char *ray = PyBytes_AS_STRING(rays), *terrain = PyBytes_AS_STRING(top);
    const Py_ssize_t n = nr/24;
    PyObject *d = PyBytes_FromStringAndSize(NULL, n*4);
    PyObject *h = PyBytes_FromStringAndSize(NULL, n*4);
    PyObject *s = PyBytes_FromStringAndSize(NULL, n);
    if (d==NULL || h==NULL || s==NULL) {
        Py_XDECREF(d); Py_XDECREF(h); Py_XDECREF(s);
        return NULL;
    }
    char *depth=PyBytes_AS_STRING(d), *hits=PyBytes_AS_STRING(h), *sides=PyBytes_AS_STRING(s);
    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t i=0; i<n; ++i) {
        const double dx=get_f64(ray,i*3), dy=get_f64(ray,i*3+1), dz=get_f64(ray,i*3+2);
        int64_t x=ix, y=iy;
        const int sx=(dx>0)-(dx<0), sy=(dy>0)-(dy<0);
        double tx=fabs(dx)>eps ? (x0+(ix+sx*0.5)*cell-ox)/dx : INFINITY;
        double ty=fabs(dy)>eps ? (y0+(iy+sy*0.5)*cell-oy)/dy : INFINITY;
        const double stepx=cell/fmax(fabs(dx),eps), stepy=cell/fmax(fabs(dy),eps);
        const double end=span/sqrt(dx*dx+dy*dy+dz*dz);
        double enter=0.;
        float value=0.f;
        int32_t id=-1;
        char side=0;
        int64_t remaining=(int64_t)nx+ny+1;
        while (remaining-- && enter<end && x>=0 && x<nx && y>=0 && y<ny) {
            const double z=get_f64(terrain,y*nx+x);
            const double exit=fmin(fmin(tx,ty),end);
            const int wall=oz+enter*dz<=z+eps;
            const double t=wall ? enter : (dz < -eps ? (z-oz)/dz : INFINITY);
            if (t<=exit+eps && t>=enter-eps) {
                value=(float)fmax(t,1.e-4);
                side=(char)wall;
                id=(int32_t)(y*nx+x);
                break;
            }
            const int ax=tx<=ty+eps, ay=ty<=tx+eps;
            enter=fmin(tx,ty);
            if (ax) {x+=sx;tx+=stepx;}
            if (ay) {y+=sy;ty+=stepy;}
        }
        memcpy(depth+4*i,&value,4);
        memcpy(hits+4*i,&id,4);
        sides[i]=side;
    }
    Py_END_ALLOW_THREADS
    return Py_BuildValue("NNN",d,h,s);
}

#include "bounds.h"

static PyMethodDef entries[] = {
    {"planar", planar, METH_VARARGS, "Fused reverse bound at one height."},
    {"layer_distances", layer_distances, METH_VARARGS, "Altitude-aware reverse field."},
    {"distances", distances, METH_VARARGS, "Multi-source distance field."},
    {"tails", tails, METH_VARARGS, "Frontier departure height bounds."},
    {"cast", cast, METH_VARARGS, "Intersect camera rays with a height field."},
    {NULL, NULL, 0, NULL}
};
static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_bevflight_rays", NULL, -1, entries
};
PyMODINIT_FUNC PyInit__bevflight_rays(void) { return PyModule_Create(&module); }
