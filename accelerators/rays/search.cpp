// Optional sparse frontier search. The Python planner constructs every
// edge and all costs. It still handles terminal scoring and optional re-keying.
// Preserve Python heap order (f, -g, (x,y,k,h,code)) and double rounding.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <new>
#include <cstddef>
#include <memory>
#include <utility>
#include <unordered_map>
#include <vector>

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

namespace {
using Key = std::uint64_t;
using Node = std::array<int,5>;
constexpr double infinity = std::numeric_limits<double>::infinity();
struct InputError {};

// All calls below hold the GIL, as do the C planar helpers. Route allocations
// through CPython so tracemalloc covers the records, buckets and heap during
// memory audits. No tracing is enabled by the extension itself.
template <typename T>
struct PyAllocator {
    using value_type=T;
    using size_type=std::size_t;
    using difference_type=std::ptrdiff_t;
    template <class U> struct rebind { using other=PyAllocator<U>; };
    PyAllocator() noexcept = default;
    template <class U> PyAllocator(const PyAllocator<U>&) noexcept {}
    T *allocate(std::size_t n) {
        if(n>PY_SSIZE_T_MAX/sizeof(T)) throw std::bad_alloc();
        void *p=PyMem_Malloc(n*sizeof(T));
        if(!p) throw std::bad_alloc();
        return static_cast<T*>(p);
    }
    void deallocate(T *p,std::size_t) noexcept {PyMem_Free(p);}
};
template <typename T, typename U>
bool operator==(PyAllocator<T> const&,PyAllocator<U> const&) noexcept {return true;}
template <typename T, typename U>
bool operator!=(PyAllocator<T> const&,PyAllocator<U> const&) noexcept {return false;}

void require(bool ok) {
    if (!ok) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "invalid sparse A* input");
        throw InputError{};
    }
}

struct Owned {
    PyObject *obj;
    explicit Owned(PyObject *o):obj(o){require(o!=nullptr);}
    ~Owned(){Py_DECREF(obj);}
    Owned(const Owned&)=delete;
    Owned& operator=(const Owned&)=delete;
};

// Borrow contiguous float64 arrays without copying a [moves,y,x] tensor.
// Acquire a separate buffer for each edge. Keep it pinned over both callbacks.
struct Buffer {
    Py_buffer view{};
    Buffer()=default;
    Buffer(const Buffer&)=delete;
    Buffer& operator=(const Buffer&)=delete;
    ~Buffer(){if(view.obj) PyBuffer_Release(&view);}
    void bind(PyObject *src, std::int64_t count){
        require(!view.obj && count>0 && count<=PY_SSIZE_T_MAX/8);
        require(PyObject_GetBuffer(src,&view,PyBUF_CONTIG_RO | PyBUF_FORMAT)==0);
        require(view.buf && view.format && std::strcmp(view.format,"d")==0 &&
                view.itemsize==8 && view.len==count*8 && PyBuffer_IsContiguous(&view,'C'));
    }
    double operator[](std::size_t i) const {
        double value;
        std::memcpy(&value,static_cast<const char*>(view.buf)+8*i,8);
        return value;
    }
};

struct Step {
    int x,y,k,h,code;
    double duration, vertical;
    Buffer floor;
};

struct Record {double cost; Key parent;};
struct Entry {double bound, neg; Key key;};
struct Greater {
    bool operator()(const Entry &a,const Entry &b)const {
        if(a.bound!=b.bound) return a.bound>b.bound;
        if(a.neg!=b.neg) return a.neg>b.neg;
        return a.key>b.key;
    }
};

PyObject *tuple_for(const Node& p) {
    return Py_BuildValue("(iiiii)",p[0],p[1],p[2],p[3],p[4]);
}

PyObject *run(PyObject *args) {
    int w,h,layers,budget,refine;
    Node start;
    double eps;
    PyObject *a,*b,*c,*d,*e,*f,*moves,*terminal,*improve;
    require(PyArg_ParseTuple(args,"(iii)(iiiii)iidOOOOOOOOO:solve",
        &w,&h,&layers,&start[0],&start[1],&start[2],&start[3],&start[4],&budget,&refine,&eps,
        &a,&b,&c,&d,&e,&f,&moves,&terminal,&improve));
    require(w>0 && h>0 && layers>0 && std::int64_t(w)*h<=INT32_MAX/layers &&
            start[0]>=0 && start[0]<w && start[1]>=0 && start[1]<h &&
            start[2]>=0 && start[2]<layers && start[3]>=0 && start[3]<8 &&
            start[4]>=0 && start[4]<6 && budget>=0 && refine>=0 && eps>0 &&
            PyTuple_Check(moves) && PyCallable_Check(terminal) && PyCallable_Check(improve));
    const int n=static_cast<int>(PyTuple_GET_SIZE(moves));
    require(n>0 && n<=26 && PyTuple_GET_SIZE(moves)==n);
    const std::int64_t cells=std::int64_t(w)*h, volume=cells*layers;
    Buffer z,extra,initial,turnHeuristic,surcharge,seeds,refined;
    z.bind(a,layers); extra.bind(b,volume); initial.bind(c,volume);
    turnHeuristic.bind(d,8*cells); surcharge.bind(e,48*n+64); seeds.bind(f,cells);
    const Buffer *potential=&initial;
    std::array<Step,26> steps;
    for(int j=0;j<n;j++){
        Step &s=steps[j]; PyObject *buf;
        require(PyArg_ParseTuple(PyTuple_GET_ITEM(moves,j),"iiiiiddO",
            &s.x,&s.y,&s.k,&s.h,&s.code,&s.duration,&s.vertical,&buf));
        require(s.x>=-1 && s.x<=1 && s.y>=-1 && s.y<=1 && s.k>=-1 && s.k<=1 &&
                s.h>=-1 && s.h<8 && s.code>=0 && s.code<6 && s.duration>0 &&
                std::isfinite(s.duration) && s.vertical>=0);
        s.floor.bind(buf,cells);
    }
    auto pack=[=](const Node& p)->Key {
        return ((Key(p[0])*h+p[1])*layers+p[2])*48+p[3]*6+p[4];
    };
    auto unpack=[=](Key key)->Node {
        int code=key%6; key/=6;
        int yaw=key%8; key/=8;
        int k=key%layers; key/=layers;
        return {int(key/h),int(key%h),k,yaw,code};
    };
    auto bound=[&](const Node& p,double cost){
        std::int64_t xy=p[1]*w+p[0];
        return cost+(*potential)[p[2]*cells+xy]+turnHeuristic[p[3]*cells+xy];
    };
    using Element=std::pair<const Key,Record>;
    std::unordered_map<Key,Record,std::hash<Key>,std::equal_to<Key>,
                       PyAllocator<Element>> records;
    records.reserve(512);
    const Key origin=pack(start);
    records.emplace(origin,Record{0.,origin});
    std::vector<Entry,PyAllocator<Entry>> heap{{0.,0.,origin}};
    Greater cmp;
    Key finish=origin;
    double best=infinity, tail=0.;
    int count=0;
    while(!heap.empty()){
        if(refine && count>=refine){
            Owned result(PyObject_CallNoArgs(improve));
            refined.bind(result.obj,volume);
            potential=&refined;
            std::size_t size=0;
            for(auto item:heap){
                if(-item.neg>records.at(item.key).cost) continue;
                item.bound=bound(unpack(item.key),-item.neg);
                if(item.bound<best-eps) heap[size++]=item;
            }
            heap.resize(size);
            std::make_heap(heap.begin(),heap.end(),cmp);
            refine=0;
            if(heap.empty()) break;
        }
        std::pop_heap(heap.begin(),heap.end(),cmp);
        Entry item=heap.back(); heap.pop_back();
        if(item.bound>=best-eps) break;
        const double cost=-item.neg;
        if(cost>records.at(item.key).cost) continue;
        if(count>=budget) Py_RETURN_FALSE;
        if((++count&4095)==0) require(PyErr_CheckSignals()==0);
        Node p=unpack(item.key);
        int xy=p[1]*w+p[0], index=6*p[3]+p[4];
        if(std::isfinite(seeds[xy])){
            Owned node(tuple_for(p));
            Owned value(PyObject_CallOneArg(terminal,node.obj));
            double last=PyFloat_AsDouble(value.obj);
            require(!PyErr_Occurred() && last>=0);
            if(cost+last<best){best=cost+last;tail=last;finish=item.key;}
        }
        const double height=z[p[2]]+eps;
        for(int j=0;j<n;j++){
            const Step &s=steps[j];
            int k=p[2]+s.k;
            if(k<0 || k>=layers || height<s.floor[xy]) continue;
            Node next{p[0]+s.x,p[1]+s.y,k,s.h<0?p[3]:s.h,s.code};
            if(next[0]<0 || next[0]>=w || next[1]<0 || next[1]>=h) continue;
            const auto to=k*cells+next[1]*w+next[0];
            // Use the same sequence of additions as the reference loop.
            // The small table stores turn cost after the 48 comfort rows.
            double motion=s.duration*(1.+extra[to]);
            double fee=motion+surcharge[48*n+8*p[3]+next[3]]+s.vertical+surcharge[index*n+j];
            const double candidate=cost+fee;
            Key key=pack(next);
            auto prev=records.find(key);
            if(prev!=records.end() && candidate>=prev->second.cost-eps) continue;
            double score=bound(next,candidate);
            if(score>=best-eps) continue;
            if(prev==records.end()) records.emplace(key,Record{candidate,item.key});
            else prev->second=Record{candidate,item.key};
            heap.push_back({score,-candidate,key});
            std::push_heap(heap.begin(),heap.end(),cmp);
        }
    }
    if(!std::isfinite(best)) Py_RETURN_NONE;
    Owned path(PyList_New(0));
    for(Key key=finish;;key=records.at(key).parent){
        require(std::size_t(PyList_GET_SIZE(path.obj))<records.size());
        Owned node(tuple_for(unpack(key)));
        require(PyList_Append(path.obj,node.obj)==0);
        if(key==origin) break;
    }
    require(PyList_Reverse(path.obj)==0);
    return Py_BuildValue("Oddi",path.obj,best,tail,count);
}

PyObject *solve(PyObject *,PyObject *args) {
    try {return run(args);}
    catch(const InputError&){return nullptr;}
    catch(const std::bad_alloc&){return PyErr_NoMemory();}
    catch(const std::exception&){PyErr_SetString(PyExc_RuntimeError,"sparse search failed");return nullptr;}
}
PyMethodDef methods[]={{"solve",solve,METH_VARARGS,"Search a checked discrete cost volume."},
                       {nullptr,nullptr,0,nullptr}};
PyModuleDef module={PyModuleDef_HEAD_INIT,"_bevflight_astar",nullptr,-1,methods};
} // namespace
PyMODINIT_FUNC PyInit__bevflight_astar(){
    PyObject *m=PyModule_Create(&module);
    if(m && PyModule_AddIntConstant(m,"tracked_allocator",1)<0) {
        Py_DECREF(m);
        return nullptr;
    }
    return m;
}

