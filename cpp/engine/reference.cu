// Native arithmetic compatibility adapter. Uses the already installed CuPy
// complex headers/CUB binary and NumPy BLAS, without Python calls in kernels.
// Reference semantics: CuPy 12.3 _norms.py, _routines_linalg.pyx, _routines_math.pyx.
#include "core.hpp"
#include <cmath>
#include <stdexcept>
#ifdef RENO_REFERENCE_ARITHMETIC
#include <cupy/complex.cuh>
#include <dlfcn.h>
#endif

namespace reno {
#ifdef RENO_REFERENCE_ARITHMETIC
namespace {
using C = ::complex<double>;
using CubReduce = void (*)(void *, size_t &, void *, void *, int, cudaStream_t, int, int);
using Gemv64 = void (*)(int, int, int64_t, int64_t, const void *, const void *, int64_t,
                       const void *, int64_t, const void *, void *, int64_t);
struct Runtime {
    void *cub = nullptr, *blas = nullptr;
    CubReduce reduce = nullptr;
    Gemv64 gemv = nullptr;
    std::string cub_path, blas_path;
    std::mutex mutex;
    ~Runtime() { if (blas) dlclose(blas); if (cub) dlclose(cub); }
};
Runtime runtime;
void valid(const Tensor &a) {
    if (!runtime.reduce || a.context()->device < 0 || a.dtype != DType::c128 || !a.contiguous())
        throw std::invalid_argument("reference arithmetic requires configured CUDA complex128 storage");
}
int blocks(size_t n) { return int(std::min(size_t(65535), (n+255)/256)); }
__global__ void magnitude_square(const C *a, double *out, size_t n) {
    for (size_t i=blockIdx.x*blockDim.x+threadIdx.x; i<n; i+=size_t(blockDim.x)*gridDim.x) {
        double magnitude=thrust::abs(a[i]);
        out[i]=__dmul_rn(magnitude,magnitude);
    }
}
__global__ void dot_product(const C *a, const C *b, C *out, size_t n) {
    for (size_t i=blockIdx.x*blockDim.x+threadIdx.x; i<n; i+=size_t(blockDim.x)*gridDim.x)
        out[i]=thrust::conj(a[i])*b[i];
}
__global__ void divide_vector(const C *a, C *out, size_t n, C divisor) {
    for (size_t i=blockIdx.x*blockDim.x+threadIdx.x; i<n; i+=size_t(blockDim.x)*gridDim.x)
        out[i]=a[i]/divisor;
}
__global__ void multiply_vector(const C *a, C *out, size_t n, C factor) {
    for (size_t i=blockIdx.x*blockDim.x+threadIdx.x; i<n; i+=size_t(blockDim.x)*gridDim.x)
        out[i]=factor*a[i];
}
__global__ void add_vector(const C *a, const C *b, C *out, size_t n) {
    for (size_t i=blockIdx.x*blockDim.x+threadIdx.x; i<n; i+=size_t(blockDim.x)*gridDim.x)
        out[i]=a[i]+(b?b[i]:C(0));
}
__global__ void subtract_vector(C *w, const C *a, size_t n) {
    for (size_t i=blockIdx.x*blockDim.x+threadIdx.x; i<n; i+=size_t(blockDim.x)*gridDim.x)
        w[i]=w[i]-a[i];
}
void reduce(const Tensor &a, Tensor &result, int dtype) {
    auto c=a.context();
    if(a.size()>INT32_MAX) throw std::overflow_error("reference CUB size exceeds int32");
    size_t bytes=0;
    runtime.reduce(nullptr,bytes,a.data(),result.data(),int(a.size()),c->stream,0,dtype);
    Storage workspace(c,bytes);
    runtime.reduce(workspace.pointer,bytes,a.data(),result.data(),int(a.size()),c->stream,0,dtype);
    check(cudaGetLastError(),"reference CUB sum");
}
}
void configure_reference_runtime(const std::string &cub, const std::string &blas) {
    std::lock_guard<std::mutex> lock(runtime.mutex);
    if(runtime.reduce) {
        if(cub!=runtime.cub_path || blas!=runtime.blas_path)
            throw std::invalid_argument("reference runtime already configured with different libraries");
        return;
    }
    void *ch=dlopen(cub.c_str(),RTLD_NOW|RTLD_LOCAL);
    if(!ch) throw std::runtime_error(dlerror());
    void *bh=dlopen(blas.c_str(),RTLD_NOW|RTLD_LOCAL);
    if(!bh) { std::string error=dlerror(); dlclose(ch); throw std::runtime_error(error); }
    auto sum=reinterpret_cast<CubReduce>(dlsym(ch,"_Z17cub_device_reducePvRmS_S_iP11CUstream_stii"));
    auto gemv=reinterpret_cast<Gemv64>(dlsym(bh,"cblas_zgemv64_"));
    if(!sum || !gemv) { dlclose(ch); dlclose(bh); throw std::runtime_error("unsupported reference CUB/BLAS ABI"); }
    runtime.cub=ch;runtime.blas=bh;runtime.reduce=sum;runtime.gemv=gemv;
    runtime.cub_path=cub;runtime.blas_path=blas;
}
bool reference_runtime_ready() { return runtime.reduce!=nullptr; }
double reference_norm(const Tensor &a) {
    valid(a); auto c=a.context(); std::lock_guard<std::recursive_mutex> lock(c->mutex); DeviceGuard guard(c->device);
    if(!a.size())return 0;
    Tensor squares(c,{int64_t(a.size())},DType::f64), sum(c,{1},DType::f64);
    magnitude_square<<<blocks(a.size()),256,0,c->stream>>>((const C*)a.data(),(double*)squares.data(),a.size());
    check(cudaGetLastError(),"reference magnitude squared"); reduce(squares,sum,10);
    double result;sum.copy_to_host(&result);return std::sqrt(result);
}
Complex reference_dot(const Tensor &a,const Tensor &b) {
    valid(a);valid(b);
    if(a.shape!=b.shape || a.context()!=b.context())throw std::invalid_argument("reference dot shape/context");
    auto c=a.context(); std::lock_guard<std::recursive_mutex> lock(c->mutex); DeviceGuard guard(c->device);
    if(!a.size())return 0;
    Tensor products(c,a.shape,DType::c128), sum(c,{1},DType::c128);
    dot_product<<<blocks(a.size()),256,0,c->stream>>>((const C*)a.data(),(const C*)b.data(),(C*)products.data(),a.size());
    check(cudaGetLastError(),"reference dot products");reduce(products,sum,12);
    Complex result;sum.copy_to_host(&result);return result;
}
void reference_divide(Tensor &out,const Tensor &a,double divisor) {
    valid(a);valid(out);
    if(a.shape!=out.shape || a.context()!=out.context())throw std::invalid_argument("reference divide shape/context");
    auto c=a.context(); std::lock_guard<std::recursive_mutex> lock(c->mutex); DeviceGuard guard(c->device);
    if(!a.size())return;
    divide_vector<<<blocks(a.size()),256,0,c->stream>>>((const C*)a.data(),(C*)out.data(),a.size(),C(divisor));
    check(cudaGetLastError(),"reference divide");
}
void reference_residual(Tensor &w,const Tensor &q,double alpha,const Tensor *previous,double beta) {
    valid(w);valid(q);if(previous)valid(*previous);
    auto c=w.context(); std::lock_guard<std::recursive_mutex> lock(c->mutex); DeviceGuard guard(c->device);
    Tensor current(c,w.shape,DType::c128), prev(c,w.shape,DType::c128), sum(c,w.shape,DType::c128);
    multiply_vector<<<blocks(w.size()),256,0,c->stream>>>((const C*)q.data(),(C*)current.data(),w.size(),C(alpha));
    if(previous)multiply_vector<<<blocks(w.size()),256,0,c->stream>>>((const C*)previous->data(),(C*)prev.data(),w.size(),C(beta));
    add_vector<<<blocks(w.size()),256,0,c->stream>>>((const C*)current.data(),previous?(const C*)prev.data():nullptr,(C*)sum.data(),w.size());
    subtract_vector<<<blocks(w.size()),256,0,c->stream>>>((C*)w.data(),(const C*)sum.data(),w.size());
    check(cudaGetLastError(),"reference Lanczos recurrence");
}
Tensor reference_project(const Tensor &first,size_t count,const std::vector<Complex>& coefficients) {
    valid(first);auto c=first.context(); std::lock_guard<std::recursive_mutex> lock(c->mutex); DeviceGuard guard(c->device);
    Tensor out(c,first.shape,DType::c128), weights(c,{int64_t(count)},DType::c128);
    weights.copy_from_host(coefficients.data());
    Complex one=1,zero=0;int n=int(first.size()), k=int(count);
    check(cublasGemmEx(c->blas,CUBLAS_OP_T,CUBLAS_OP_T,1,n,k,&one,weights.data(),CUDA_C_64F,k,
                      first.data(),CUDA_C_64F,n,&zero,out.data(),CUDA_C_64F,1,CUBLAS_COMPUTE_64F,CUBLAS_GEMM_DEFAULT),"reference basis projection");
    return out;
}
std::vector<Complex> reference_weight_product(const std::vector<double>& z,const std::vector<Complex>& x) {
    if(!runtime.gemv)throw std::runtime_error("reference NumPy BLAS is not configured");
    int64_t n=x.size();std::vector<Complex> a(z.begin(),z.end()),out(n);Complex one=1,zero=0;
    runtime.gemv(102,111,n,n,&one,a.data(),n,x.data(),1,&zero,out.data(),1);
    return out;
}
#else
void configure_reference_runtime(const std::string&,const std::string&){throw std::runtime_error("build with RENO_REFERENCE_ARITHMETIC=ON");}
bool reference_runtime_ready(){return false;}
double reference_norm(const Tensor&){throw std::runtime_error("reference arithmetic not built");}
Complex reference_dot(const Tensor&,const Tensor&){throw std::runtime_error("reference arithmetic not built");}
void reference_divide(Tensor&,const Tensor&,double){throw std::runtime_error("reference arithmetic not built");}
void reference_residual(Tensor&,const Tensor&,double,const Tensor*,double){throw std::runtime_error("reference arithmetic not built");}
Tensor reference_project(const Tensor&,size_t,const std::vector<Complex>&){throw std::runtime_error("reference arithmetic not built");}
std::vector<Complex> reference_weight_product(const std::vector<double>&,const std::vector<Complex>&){throw std::runtime_error("reference arithmetic not built");}
#endif
}
