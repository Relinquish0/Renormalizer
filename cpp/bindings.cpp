// LP64 CBLAS ABI. No BLAS implementation is bundled; link an explicitly selected library.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <climits>
#include <complex>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>
namespace py = pybind11;
using Shape = std::vector<py::ssize_t>;
extern "C" {
void cblas_sgemm(int,int,int,int,int,int,float,const float*,int,const float*,int,float,float*,int);
void cblas_dgemm(int,int,int,int,int,int,double,const double*,int,const double*,int,double,double*,int);
void cblas_cgemm(int,int,int,int,int,int,const void*,const void*,int,const void*,int,const void*,void*,int);
void cblas_zgemm(int,int,int,int,int,int,const void*,const void*,int,const void*,int,const void*,void*,int);
}
static size_t product(const Shape& s) {
    size_t p = 1;
    for (auto n:s) {
        if(n<0) throw std::invalid_argument("negative dimension");
        if(n && p>size_t(PY_SSIZE_T_MAX)/size_t(n)) throw std::overflow_error("shape product overflow");
        p *= size_t(n);
    }
    return p;
}
static Shape normalize(Shape a, size_t rank) {
    Shape seen;
    for(auto& x:a) {
        if(x<0) x+=py::ssize_t(rank);
        if(x<0 || size_t(x)>=rank || std::find(seen.begin(),seen.end(),x)!=seen.end())
            throw std::invalid_argument("invalid or duplicate contraction axis");
        seen.push_back(x);
    }
    return a;
}
static Shape complement(const Shape& a,size_t rank) {
    Shape result;
    for(size_t i=0;i<rank;++i) if(std::find(a.begin(),a.end(),i)==a.end()) result.push_back(i);
    return result;
}
static Shape concat(Shape a,const Shape& b) { a.insert(a.end(),b.begin(),b.end()); return a; }
static Shape select(const Shape& s,const Shape& axes) { Shape r; for(auto a:axes) r.push_back(s[a]); return r; }
struct View { const char* data; Shape shape,strides; };
struct Step {
    size_t left,right;
    Shape a,b,pa,pb,out;
    int m,n,k;
    Step(size_t l,size_t r,Shape aa,Shape bb,const Shape& ax,const Shape& bx):left(l),right(r),a(aa),b(bb) {
        auto ca=normalize(ax,a.size()), cb=normalize(bx,b.size());
        if(ca.size()!=cb.size()) throw std::invalid_argument("axis lengths differ");
        for(size_t i=0;i<ca.size();++i) if(a[ca[i]]!=b[cb[i]]) throw std::invalid_argument("contracted dimensions differ");
        auto fa=complement(ca,a.size()), fb=complement(cb,b.size());
        pa=concat(fa,ca); pb=concat(cb,fb); out=concat(select(a,fa),select(b,fb));
        auto mm=product(select(a,fa)), nn=product(select(b,fb)), kk=product(select(a,ca));
        if(mm>INT_MAX || nn>INT_MAX || kk>INT_MAX) throw std::overflow_error("LP64 GEMM dimension exceeds INT_MAX");
        product(out); m=int(mm); n=int(nn); k=int(kk);
    }
};
static bool contiguous(const View& v,const Shape& order,size_t bytes) {
    size_t stride=bytes;
    for(auto i=order.rbegin();i!=order.rend();++i) {
        if(v.shape[*i]>1 && (v.strides[*i]<0 || size_t(v.strides[*i])!=stride)) return false;
        stride*=size_t(v.shape[*i]);
    }
    return true;
}
template<class T> struct MatrixArg { const T* data; int trans,ld; std::vector<T> packed; };
template<class T> static MatrixArg<T> matrix_arg(const View& v,const Shape& perm,int rows,int cols,size_t& copied) {
    MatrixArg<T> result;
    bool aligned=reinterpret_cast<uintptr_t>(v.data)%alignof(T)==0;
    if(aligned && contiguous(v,perm,sizeof(T))) {
        result.data=reinterpret_cast<const T*>(v.data); result.trans=111; result.ld=std::max(1,cols); return result;
    }
    // A transpose of a contiguous matrix can go directly to BLAS, without packing.
    size_t split=0, extent=1;
    while(split<perm.size() && extent<size_t(rows)) extent*=size_t(v.shape[perm[split++]]);
    Shape swapped(perm.begin()+split,perm.end()); swapped.insert(swapped.end(),perm.begin(),perm.begin()+split);
    if(extent==size_t(rows) && aligned && contiguous(v,swapped,sizeof(T))) {
        result.data=reinterpret_cast<const T*>(v.data); result.trans=112; result.ld=std::max(1,rows); return result;
    }
    result.packed.resize(size_t(rows)*size_t(cols));
    // Compute row/column offsets once rather than divide once per tensor axis
    // for every element. Contiguous rows use memcpy, including unaligned data.
    auto offsets = [&](size_t begin,size_t end,size_t count) {
        std::vector<py::ssize_t> out(count);
        for(size_t i=0;i<count;++i) {
            size_t rem=i; py::ssize_t offset=0;
            for(size_t j=end;j>begin;--j) {
                auto axis=perm[j-1], dim=v.shape[axis];
                offset+=py::ssize_t(rem%size_t(dim))*v.strides[axis]; rem/=size_t(dim);
            }
            out[i]=offset;
        }
        return out;
    };
    auto row_offsets=offsets(0,split,rows);
    Shape col_axes(perm.begin()+split,perm.end());
    if(contiguous(v,col_axes,sizeof(T))) {
        for(int i=0;i<rows;++i)
            std::memcpy(result.packed.data()+size_t(i)*cols,v.data+row_offsets[i],size_t(cols)*sizeof(T));
    } else {
        auto col_offsets=offsets(split,perm.size(),cols);
        for(int i=0;i<rows;++i) for(int j=0;j<cols;++j)
            std::memcpy(&result.packed[size_t(i)*cols+j],v.data+row_offsets[i]+col_offsets[j],sizeof(T));
    }
    copied+=result.packed.size()*sizeof(T);
    result.data=result.packed.data(); result.trans=111; result.ld=std::max(1,cols); return result;
}
template<class T> static void gemm(const Step& s,const MatrixArg<T>& a,const MatrixArg<T>& b,T* out) {
    if constexpr(std::is_same_v<T,float>) cblas_sgemm(101,a.trans,b.trans,s.m,s.n,s.k,1,a.data,a.ld,b.data,b.ld,0,out,s.n);
    else if constexpr(std::is_same_v<T,double>) cblas_dgemm(101,a.trans,b.trans,s.m,s.n,s.k,1,a.data,a.ld,b.data,b.ld,0,out,s.n);
    else {
        const T one(1),zero(0);
        if constexpr(std::is_same_v<T,std::complex<float>>) cblas_cgemm(101,a.trans,b.trans,s.m,s.n,s.k,&one,a.data,a.ld,b.data,b.ld,&zero,out,s.n);
        else cblas_zgemm(101,a.trans,b.trans,s.m,s.n,s.k,&one,a.data,a.ld,b.data,b.ld,&zero,out,s.n);
    }
}
class Plan {
    std::vector<Shape> shapes;
    std::vector<Step> steps;
    py::dtype dtype;
    int type;
public:
    Plan(std::vector<Shape> input_shapes,const std::vector<std::tuple<size_t,size_t,Shape,Shape>>& path,const std::string& name)
        :shapes(input_shapes),dtype(py::dtype(name)) {
        if(name=="float32") type=0; else if(name=="float64") type=1;
        else if(name=="complex64") type=2; else if(name=="complex128") type=3;
        else throw std::invalid_argument("unsupported dtype");
        auto current=shapes;
        for(auto& s:current) { auto count=product(s); if(count>size_t(PY_SSIZE_T_MAX)/dtype.itemsize()) throw std::overflow_error("array byte size overflow"); }
        for(auto& entry:path) {
            auto l=std::get<0>(entry),r=std::get<1>(entry);
            if(l==r || l>=current.size() || r>=current.size()) throw std::invalid_argument("invalid operand indices");
            steps.emplace_back(l,r,current[l],current[r],std::get<2>(entry),std::get<3>(entry));
            if(product(steps.back().out)>size_t(PY_SSIZE_T_MAX)/dtype.itemsize()) throw std::overflow_error("output byte size overflow");
            current.erase(current.begin()+std::max(l,r)); current.erase(current.begin()+std::min(l,r)); current.push_back(steps.back().out);
        }
        if(steps.empty() || current.size()!=1) throw std::invalid_argument("plan must reduce to one output");
    }
    template<class T> size_t compute(std::vector<View> views,std::vector<py::array>& outputs) const {
        // Obtain Python-owned output pointers before releasing the GIL.
        std::vector<T*> pointers; std::vector<View> out_views;
        for(auto& out:outputs) {
            pointers.push_back(static_cast<T*>(out.mutable_data()));
            auto info=out.request(); out_views.push_back({static_cast<const char*>(info.ptr),info.shape,info.strides});
        }
        size_t copied=0;
        py::gil_scoped_release release;
        for(size_t i=0;i<steps.size();++i) {
            const auto& s=steps[i]; auto* dest=pointers[i];
            if(s.m && s.n) {
                if(!s.k) std::fill(dest,dest+size_t(s.m)*s.n,T(0));
                else { auto a=matrix_arg<T>(views[s.left],s.pa,s.m,s.k,copied);
                       auto b=matrix_arg<T>(views[s.right],s.pb,s.k,s.n,copied); gemm(s,a,b,dest); }
            }
            views.erase(views.begin()+std::max(s.left,s.right)); views.erase(views.begin()+std::min(s.left,s.right)); views.push_back(out_views[i]);
        }
        return copied;
    }
    py::tuple execute(const py::list& inputs) const {
        if(inputs.size()!=shapes.size()) throw std::invalid_argument("wrong number of inputs");
        std::vector<py::array> owners,outputs; std::vector<View> views;
        for(size_t i=0;i<shapes.size();++i) {
            if(!py::isinstance<py::array>(inputs[i])) throw py::type_error("inputs must be NumPy arrays");
            auto array=py::reinterpret_borrow<py::array>(inputs[i]);
            if(!array.dtype().is(dtype)) throw py::type_error("dtype differs from plan");
            auto info=array.request();
            if(info.shape!=shapes[i]) throw std::invalid_argument("shape differs from plan");
            owners.push_back(array); views.push_back({static_cast<const char*>(info.ptr),info.shape,info.strides});
        }
        for(auto& s:steps) outputs.emplace_back(dtype,s.out);
        size_t copied=0;
        switch(type) {
            case 0: copied=compute<float>(views,outputs); break;
            case 1: copied=compute<double>(views,outputs); break;
            case 2: copied=compute<std::complex<float>>(views,outputs); break;
            case 3: copied=compute<std::complex<double>>(views,outputs); break;
        }
        return py::make_tuple(outputs.back(),copied);
    }
};
#ifdef RENO_QN_CORE
void bind_qn(py::module_&);
#endif
PYBIND11_MODULE(_native,m) {
#ifdef RENO_QN_CORE
    bind_qn(m);
#endif
    m.attr("blas_library")=RENO_BLAS_PATH;
    py::class_<Plan>(m,"Plan")
        .def(py::init<std::vector<Shape>,const std::vector<std::tuple<size_t,size_t,Shape,Shape>>&,const std::string&>())
        .def("execute",&Plan::execute);
}
