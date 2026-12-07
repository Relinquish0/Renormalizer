#include "core.hpp"
#include <tuple>
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
namespace reno {
extern "C" {
void cblas_sgemm(int, int, int, int, int, int, float, const float *, int, const float *, int, float,
                 float *, int);
void cblas_dgemm(int, int, int, int, int, int, double, const double *, int, const double *, int,
                 double, double *, int);
void cblas_cgemm(int, int, int, int, int, int, const void *, const void *, int, const void *, int,
                 const void *, void *, int);
void cblas_zgemm(int, int, int, int, int, int, const void *, const void *, int, const void *, int,
                 const void *, void *, int);
}
void check(cudaError_t e, const char *at) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string(at) + ": " + cudaGetErrorString(e));
}
void check(cublasStatus_t e, const char *at) {
    if (e != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(at) + ": cuBLAS " + std::to_string(e));
}
void check(cusolverStatus_t e, const char *at) {
    if (e != CUSOLVER_STATUS_SUCCESS)
        throw std::runtime_error(std::string(at) + ": cuSOLVER " + std::to_string(e));
}
size_t itemsize(DType t) {
    return t == DType::f32 ? 4 : t == DType::c128 ? 16 : 8;
}
size_t product(const Shape &shape) {
    size_t n = 1;
    for (auto d : shape) {
        if (d < 0)
            throw std::invalid_argument("negative shape");
        if (d && n > size_t(INT64_MAX) / size_t(d))
            throw std::overflow_error("shape overflow");
        n *= size_t(d);
    }
    return n;
}
DeviceGuard::DeviceGuard(int d) {
    if (d >= 0) {
        check(cudaGetDevice(&previous), "get device");
        check(cudaSetDevice(d), "set device");
    }
}
DeviceGuard::~DeviceGuard() {
    if (previous >= 0)
        cudaSetDevice(previous);
}
Context::Context(int d) : device(d) {
    if (d < -1)
        throw std::invalid_argument("device must be -1 (CPU) or a CUDA ordinal");
    if (d >= 0) {
        DeviceGuard g(d);
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create stream");
        check(cublasCreate(&blas), "create BLAS");
        check(cublasSetStream(blas, stream), "BLAS stream");
        check(cusolverDnCreate(&solver), "create solver");
        check(cusolverDnSetStream(solver, stream), "solver stream");
    }
}
Context::~Context() {
    if (device >= 0) {
        int previous = -1;
        cudaGetDevice(&previous);
        cudaSetDevice(device);
        cudaStreamSynchronize(stream);
        for (auto p : pool)
            cudaFree(p.second);
        if (blas)
            cublasDestroy(blas);
        if (solver)
            cusolverDnDestroy(solver);
        if (stream)
            cudaStreamDestroy(stream);
        if (previous >= 0)
            cudaSetDevice(previous);
    } else
        for (auto p : pool)
            std::free(p.second);
}
void *Context::allocate(size_t bytes, size_t &capacity) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    bytes = std::max(size_t(1), bytes);
    auto it = pool.lower_bound(bytes);
    void *p = nullptr;
    if (it != pool.end() && it->first <= bytes * 2) {
        capacity = it->first;
        p = it->second;
        cached_bytes -= capacity;
        pool.erase(it);
    } else {
        capacity = bytes;
        if (device >= 0) {
            DeviceGuard g(device);
            check(cudaMalloc(&p, bytes), "allocate");
        } else {
            p = std::malloc(bytes);
            if (!p)
                throw std::bad_alloc();
        }
        ++system_allocations;
    }
    live_bytes += capacity;
    peak_bytes = std::max(peak_bytes, live_bytes);
    return p;
}
void Context::release(void *p, size_t bytes) noexcept {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    live_bytes -= bytes;
    if (bytes <= cache_limit_bytes && cached_bytes <= cache_limit_bytes-bytes) {
        pool.emplace(bytes, p);
        cached_bytes += bytes;
    } else if (device >= 0) {
        int previous = -1;
        cudaGetDevice(&previous);
        cudaSetDevice(device);
        cudaFree(p);
        ++system_frees;
        if (previous >= 0)
            cudaSetDevice(previous);
    } else {
        std::free(p);
        ++system_frees;
    }
}
void Context::set_cache_limit(size_t bytes) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    DeviceGuard guard(device);
    cache_limit_bytes=bytes;
    while(cached_bytes>cache_limit_bytes && !pool.empty()) {
        auto it=std::prev(pool.end());
        if(device>=0) check(cudaFree(it->second), "trim cache");
        else std::free(it->second);
        cached_bytes-=it->first;
        ++system_frees;
        pool.erase(it);
    }
}
void Context::synchronize() const {
    if (device >= 0) {
        DeviceGuard g(device);
        check(cudaStreamSynchronize(stream), "synchronize");
    }
}
Storage::Storage(std::shared_ptr<Context> c, size_t b) : context(c), bytes(b) {
    pointer = context->allocate(b, capacity);
}
Storage::~Storage() {
    context->release(pointer, capacity);
}
static Shape cstrides(const Shape &shape) {
    product(shape); // Validate before signed stride arithmetic.
    Shape s(shape.size());
    int64_t v = 1;
    for (int i = int(shape.size()) - 1; i >= 0; --i) {
        s[i] = v;
        if (shape[i] && v > INT64_MAX / shape[i])
            throw std::overflow_error("stride overflow");
        v *= shape[i];
    }
    return s;
}
Tensor::Tensor(std::shared_ptr<Context> c, Shape sh, DType dt, bool zero)
    : shape(sh), strides(cstrides(sh)), dtype(dt) {
    if (!c)
        throw std::invalid_argument("tensor requires a context");
    auto n = product(sh);
    if (n > size_t(INT64_MAX) / itemsize(dt))
        throw std::overflow_error("byte size overflow");
    storage = std::make_shared<Storage>(c, n * itemsize(dt));
    if (zero && n) {
        if (c->device >= 0) {
            DeviceGuard g(c->device);
            check(cudaMemsetAsync(data(), 0, nbytes(), c->stream), "zero");
        } else
            std::memset(data(), 0, nbytes());
    }
}
bool Tensor::contiguous() const {
    int64_t stride = 1;
    for (int i = int(shape.size()) - 1; i >= 0; --i) {
        if (shape[i] > 1 && strides[i] != stride)
            return false;
        stride *= shape[i];
    }
    return true;
}
struct Meta {
    int rank;
    int64_t shape[16], strides[16];
};
static Meta meta(const Tensor &t) {
    if (t.shape.size() > 16)
        throw std::invalid_argument("rank exceeds 16");
    Meta m{};
    m.rank = int(t.shape.size());
    for (int i = 0; i < m.rank; ++i) {
        m.shape[i] = t.shape[i];
        m.strides[i] = t.strides[i];
    }
    return m;
}
__host__ __device__ static int64_t address(size_t i, Meta m) {
    int64_t p = 0;
    for (int j = m.rank - 1; j >= 0; --j) {
        p += int64_t(i % size_t(m.shape[j])) * m.strides[j];
        i /= size_t(m.shape[j]);
    }
    return p;
}
__global__ static void pack_kernel(char *out, const char *in, size_t n, int bytes, Meta m) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += size_t(blockDim.x) * gridDim.x) {
        auto p = address(i, m);
        for (int b = 0; b < bytes; ++b)
            out[i * bytes + b] = in[p * bytes + b];
    }
}
template<class T>
__global__ static void pack_elements(T *out, const T *in, size_t n, Meta m) {
    for(size_t i=blockIdx.x*blockDim.x+threadIdx.x; i<n; i+=size_t(blockDim.x)*gridDim.x)
        out[i]=in[address(i,m)];
}
static int grid(size_t n) {
    return int(std::min(size_t(65535), (n + 255) / 256));
}
Tensor Tensor::packed() const {
    if (contiguous())
        return *this;
    return clone();
}
Tensor Tensor::clone() const {
    auto c = context();
    std::lock_guard<std::recursive_mutex> lock(c->mutex);
    Tensor out(c, shape, dtype);
    if (!size())
        return out;
    if (c->device >= 0) {
        DeviceGuard g(c->device);
        if (contiguous())
            check(
                cudaMemcpyAsync(out.data(), data(), nbytes(), cudaMemcpyDeviceToDevice, c->stream),
                "clone");
        else {
            ++c->pack_calls;
            c->pack_bytes += nbytes();
            if(c->strided_gemm) {
                // Tensor offsets are in elements and owned CUDA storage is
                // aligned. Copy a complete element rather than 4/8/16 byte lanes.
                auto layout=meta(*this);
                if(dtype==DType::f32)
                    pack_elements<<<grid(size()),256,0,c->stream>>>((float*)out.data(),(const float*)data(),size(),layout);
                else if(dtype==DType::f64)
                    pack_elements<<<grid(size()),256,0,c->stream>>>((double*)out.data(),(const double*)data(),size(),layout);
                else if(dtype==DType::c64)
                    pack_elements<<<grid(size()),256,0,c->stream>>>((cuComplex*)out.data(),(const cuComplex*)data(),size(),layout);
                else
                    pack_elements<<<grid(size()),256,0,c->stream>>>((cuDoubleComplex*)out.data(),(const cuDoubleComplex*)data(),size(),layout);
            } else pack_kernel<<<grid(size()), 256, 0, c->stream>>>(
                    static_cast<char *>(out.data()), static_cast<const char *>(data()), size(),
                    int(itemsize(dtype)), meta(*this));
            check(cudaGetLastError(), "pack");
        }
    } else if (contiguous()) {
        std::memcpy(out.data(), data(), nbytes());
    } else {
        auto m = meta(*this);
        ++c->pack_calls;c->pack_bytes+=nbytes();
        // Advance a strided odometer, copying contiguous tails in blocks.
        // The former per-element modulo/divide loop dominated host-stored
        // sweeps after a QR/SVD axis permutation. This copies identical bytes.
        int outer=m.rank-1;size_t block=1,bytes=itemsize(dtype);
        while(outer>=0 && (m.shape[outer]<=1 || m.strides[outer]==int64_t(block))) {
            block*=size_t(m.shape[outer]);--outer;
        }
        size_t block_bytes=block*bytes,count=size()/block;
        int64_t indices[16]{},offset=0;
        auto *dest=static_cast<char*>(out.data());const auto *source=static_cast<const char*>(data());
        for(size_t i=0;i<count;++i,dest+=block_bytes) {
            const auto *from=source+offset*int64_t(bytes);
            if(block_bytes==16)std::memcpy(dest,from,16);
            else if(block_bytes==8)std::memcpy(dest,from,8);
            else if(block_bytes==4)std::memcpy(dest,from,4);
            else std::memcpy(dest,from,block_bytes);
            for(int axis=outer;axis>=0;--axis) {
                ++indices[axis];offset+=m.strides[axis];
                if(indices[axis]<m.shape[axis])break;
                offset-=m.shape[axis]*m.strides[axis];indices[axis]=0;
            }
        }
    }
    return out;
}
Tensor Tensor::reshape(const Shape &sh) const {
    if (product(sh) != size())
        throw std::invalid_argument("reshape size mismatch");
    if (context()->reference_flags & 64)
        return reference_reshape(*this, sh);
    auto out = packed();
    out.shape = sh;
    out.strides = cstrides(sh);
    return out;
}
Tensor Tensor::transpose(const Shape &axes) const {
    if (axes.size() != shape.size())
        throw std::invalid_argument("transpose rank mismatch");
    std::vector<bool> seen(axes.size());
    Tensor out = *this;
    for (size_t i = 0; i < axes.size(); ++i) {
        auto a = axes[i];
        if (a < 0 || a >= int64_t(axes.size()) || seen[a])
            throw std::invalid_argument("invalid permutation");
        seen[a] = true;
        out.shape[i] = shape[a];
        out.strides[i] = strides[a];
    }
    return out;
}
void Tensor::copy_from_host(const void *p) {
    if (!contiguous())
        throw std::invalid_argument("copy destination must be contiguous");
    if (!nbytes())
        return;
    auto c = context();
    std::lock_guard<std::recursive_mutex> lock(c->mutex);
    if (c->device >= 0) {
        DeviceGuard g(c->device);
        check(cudaMemcpyAsync(data(), p, nbytes(), cudaMemcpyHostToDevice, c->stream), "H2D");
        c->h2d_bytes += nbytes();
        c->synchronize();
    } else
        std::memcpy(data(), p, nbytes());
}
void Tensor::copy_to_host(void *p) const {
    if (!nbytes())
        return;
    auto a = packed();
    auto c = context();
    std::lock_guard<std::recursive_mutex> lock(c->mutex);
    if (c->device >= 0) {
        DeviceGuard g(c->device);
        check(cudaMemcpyAsync(p, a.data(), nbytes(), cudaMemcpyDeviceToHost, c->stream), "D2H");
        c->d2h_bytes += nbytes();
        c->synchronize();
    } else
        std::memcpy(p, a.data(), nbytes());
}
Tensor Tensor::to(std::shared_ptr<Context> dest) const {
    if (dest == context())
        return clone();
    Tensor out(dest, shape, dtype);
    if (!nbytes())
        return out;
    if (context()->device >= 0 && dest->device >= 0) {
        const char *transport=std::getenv("RENO_GPU_PEER_COPY");
        if(transport && std::string(transport)=="host") {
            // Explicit byte-preserving transport for machines whose advertised
            // PCIe P2P route fails an integrity test. Reuse CPU staging space;
            // both copies are fenced before the staging buffer is reused.
            thread_local std::vector<unsigned char> staging;
            staging.resize(nbytes());
            copy_to_host(staging.data());out.copy_from_host(staging.data());
            dest->peer_bytes+=nbytes();
            return out;
        }
        auto a = packed();
        std::scoped_lock lock(context()->mutex, dest->mutex);
        context()->synchronize();
        DeviceGuard g(dest->device);
        check(cudaMemcpyPeerAsync(out.data(), dest->device, a.data(), context()->device, nbytes(),
                                  dest->stream),
              "peer copy");
        dest->peer_bytes += nbytes();
        dest->synchronize();
    } else if (dest->device < 0) {
        copy_to_host(out.data());
    } else {
        auto a = packed();
        out.copy_from_host(a.data());
    }
    return out;
}
__host__ __device__ static cuDoubleComplex load(const void *p, size_t i, DType d) {
    switch (d) {
    case DType::f32:
        return make_cuDoubleComplex(static_cast<const float *>(p)[i], 0);
    case DType::f64:
        return make_cuDoubleComplex(static_cast<const double *>(p)[i], 0);
    case DType::c64: {
        auto x = static_cast<const cuComplex *>(p)[i];
        return make_cuDoubleComplex(x.x, x.y);
    }
    default:
        return static_cast<const cuDoubleComplex *>(p)[i];
    }
}
__host__ __device__ static void store(void *p, size_t i, DType d, cuDoubleComplex x) {
    switch (d) {
    case DType::f32:
        static_cast<float *>(p)[i] = float(x.x);
        break;
    case DType::f64:
        static_cast<double *>(p)[i] = x.x;
        break;
    case DType::c64:
        static_cast<cuComplex *>(p)[i] = make_cuComplex(float(x.x), float(x.y));
        break;
    default:
        static_cast<cuDoubleComplex *>(p)[i] = x;
    }
}
__global__ static void unary_kernel(void *a, size_t n, DType d, cuDoubleComplex alpha,
                                    bool conjugate) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += size_t(blockDim.x) * gridDim.x) {
        auto x = load(a, i, d);
        if (conjugate)
            x.y = -x.y;
        store(a, i, d, cuCmul(alpha, x));
    }
}
Tensor Tensor::conjugate() const {
    if (context()->reference_flags & 64)
        return reference_conjugate(*this);
    auto out = clone();
    auto c = context();
    if (!size())
        return out;
    if (c->device >= 0) {
        DeviceGuard g(c->device);
        unary_kernel<<<grid(size()), 256, 0, c->stream>>>(out.data(), size(), dtype,
                                                          make_cuDoubleComplex(1, 0), true);
        check(cudaGetLastError(), "conjugate");
    } else
        for (size_t i = 0; i < size(); ++i) {
            auto x = load(out.data(), i, dtype);
            x.y = -x.y;
            store(out.data(), i, dtype, x);
        }
    return out;
}
Tensor Tensor::scaled(Complex alpha) const {
    if ((dtype == DType::f32 || dtype == DType::f64) && alpha.imag() != 0)
        throw std::invalid_argument("complex scaling of real tensor");
    auto out = (context()->reference_flags & 64) ? reference_clone_layout(*this) : clone();
    auto c = context();
    auto z = make_cuDoubleComplex(alpha.real(), alpha.imag());
    if (size()) {
        if (c->device >= 0) {
            DeviceGuard g(c->device);
            unary_kernel<<<grid(size()), 256, 0, c->stream>>>(out.data(), size(), dtype, z, false);
            check(cudaGetLastError(), "scale");
        } else
            for (size_t i = 0; i < size(); ++i)
                store(out.data(), i, dtype, cuCmul(z, load(out.data(), i, dtype)));
    }
    return out;
}
static void vector_check(const Tensor &a, const Tensor &b) {
    if (a.dtype != b.dtype || a.shape != b.shape || a.context() != b.context() || !a.contiguous() ||
        !b.contiguous())
        throw std::invalid_argument("incompatible contiguous tensors");
    if (a.size() > INT_MAX)
        throw std::overflow_error("BLAS vector exceeds INT_MAX");
}
void Tensor::axpy(Complex alpha, const Tensor &x) {
    vector_check(*this, x);
    auto c = context();
    std::lock_guard<std::recursive_mutex> lock(c->mutex);
    int n = int(size());
    if (!n)
        return;
    if ((dtype == DType::f32 || dtype == DType::f64) && alpha.imag() != 0)
        throw std::invalid_argument("complex axpy on real tensor");
    if (c->device >= 0) {
        DeviceGuard g(c->device);
        float f = float(alpha.real());
        double d = alpha.real();
        cuComplex zf = make_cuComplex(float(alpha.real()), float(alpha.imag()));
        cuDoubleComplex zd = make_cuDoubleComplex(alpha.real(), alpha.imag());
        switch (dtype) {
        case DType::f32:
            check(cublasSaxpy(c->blas, n, &f, (const float *)x.data(), 1, (float *)data(), 1),
                  "axpy");
            break;
        case DType::f64:
            check(cublasDaxpy(c->blas, n, &d, (const double *)x.data(), 1, (double *)data(), 1),
                  "axpy");
            break;
        case DType::c64:
            check(cublasCaxpy(c->blas, n, &zf, (const cuComplex *)x.data(), 1, (cuComplex *)data(),
                              1),
                  "axpy");
            break;
        case DType::c128:
            check(cublasZaxpy(c->blas, n, &zd, (const cuDoubleComplex *)x.data(), 1,
                              (cuDoubleComplex *)data(), 1),
                  "axpy");
            break;
        }
    } else {
        auto z = make_cuDoubleComplex(alpha.real(), alpha.imag());
        for (int i = 0; i < n; ++i)
            store(data(), i, dtype,
                  cuCadd(load(data(), i, dtype), cuCmul(z, load(x.data(), i, dtype))));
    }
}
double Tensor::norm() const {
    auto a = packed();
    if (context()->reference_flags & 1)
        return reference_norm(a);
    if (a.size() > INT_MAX)
        throw std::overflow_error("norm exceeds INT_MAX");
    if (!size())
        return 0;
    auto c = context();
    std::lock_guard<std::recursive_mutex> lock(c->mutex);
    if (c->device >= 0) {
        DeviceGuard g(c->device);
        double d = 0;
        float f = 0;
        switch (dtype) {
        case DType::f32:
            check(cublasSnrm2(c->blas, int(size()), (const float *)a.data(), 1, &f), "norm");
            d = f;
            break;
        case DType::f64:
            check(cublasDnrm2(c->blas, int(size()), (const double *)a.data(), 1, &d), "norm");
            break;
        case DType::c64:
            check(cublasScnrm2(c->blas, int(size()), (const cuComplex *)a.data(), 1, &f), "norm");
            d = f;
            break;
        case DType::c128:
            check(cublasDznrm2(c->blas, int(size()), (const cuDoubleComplex *)a.data(), 1, &d),
                  "norm");
        }
        c->synchronize();
        return d;
    }
    double v = 0;
    for (size_t i = 0; i < size(); ++i) {
        auto x = load(a.data(), i, dtype);
        v += x.x * x.x + x.y * x.y;
    }
    return std::sqrt(v);
}
Complex Tensor::dot(const Tensor &b, bool conjugate) const {
    auto a = packed(), bb = b.packed();
    vector_check(a, bb);
    if (conjugate && (context()->reference_flags & 2))
        return reference_dot(a, bb);
    if (dtype != DType::c128)
        throw std::invalid_argument("native dot currently requires complex128");
    auto c = context();
    std::lock_guard<std::recursive_mutex> lock(c->mutex);
    cuDoubleComplex z = make_cuDoubleComplex(0, 0);
    if (size() && c->device >= 0) {
        DeviceGuard g(c->device);
        if (conjugate)
            check(cublasZdotc(c->blas, int(size()), (const cuDoubleComplex *)a.data(), 1,
                              (const cuDoubleComplex *)bb.data(), 1, &z),
                  "dotc");
        else
            check(cublasZdotu(c->blas, int(size()), (const cuDoubleComplex *)a.data(), 1,
                              (const cuDoubleComplex *)bb.data(), 1, &z),
                  "dotu");
        c->synchronize();
    } else
        for (size_t i = 0; i < size(); ++i) {
            auto x = load(a.data(), i, dtype);
            if (conjugate)
                x.y = -x.y;
            z = cuCadd(z, cuCmul(x, load(bb.data(), i, dtype)));
        }
    return {z.x, z.y};
}
static Shape axes_normalize(Shape a, size_t rank) {
    std::vector<bool> seen(rank);
    for (auto &i : a) {
        if (i < 0)
            i += rank;
        if (i < 0 || i >= int64_t(rank) || seen[i])
            throw std::invalid_argument("invalid contraction axes");
        seen[i] = true;
    }
    return a;
}
static Shape free_axes(const Shape &axes, size_t rank) {
    Shape r;
    for (size_t i = 0; i < rank; ++i)
        if (std::find(axes.begin(), axes.end(), i) == axes.end())
            r.push_back(i);
    return r;
}
static Shape append(Shape a, const Shape &b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}
static Shape selected(const Shape &s, const Shape &a) {
    Shape r;
    for (auto i : a)
        r.push_back(s[i]);
    return r;
}
Tensor contract(const Tensor &a, const Tensor &b, Shape ax, Shape bx) {
    if (a.dtype != b.dtype || a.context() != b.context())
        throw std::invalid_argument("contraction dtype/context mismatch");
    ax = axes_normalize(ax, a.shape.size());
    bx = axes_normalize(bx, b.shape.size());
    if (ax.size() != bx.size())
        throw std::invalid_argument("axes length mismatch");
    for (size_t i = 0; i < ax.size(); ++i)
        if (a.shape[ax[i]] != b.shape[bx[i]])
            throw std::invalid_argument("axis size mismatch");
    if ((a.context()->reference_flags & 64) && a.dtype == DType::c128)
        return reference_contract(a, b, ax, bx);
    auto af = free_axes(ax, a.shape.size()), bf = free_axes(bx, b.shape.size());
    auto m = product(selected(a.shape, af)), n = product(selected(b.shape, bf)),
         k = product(selected(a.shape, ax));
    if (m > INT_MAX || n > INT_MAX || k > INT_MAX)
        throw std::overflow_error("GEMM dimension exceeds INT_MAX");
    auto c = a.context();
    std::lock_guard<std::recursive_mutex> lock(c->mutex);
    Tensor out(c, append(selected(a.shape, af), selected(b.shape, bf)), a.dtype, k == 0);
    if (!m || !n || !k)
        return out;
    // A grouped tensor can already be a contiguous transpose of the logical
    // matrix. Pass that layout to BLAS instead of materializing a permutation.
    // No contraction or summation axes are reordered by this choice.
    auto av=a.transpose(append(af,ax)), bv=b.transpose(append(bx,bf));
    bool at=c->strided_gemm && !av.contiguous() && a.transpose(append(ax,af)).contiguous();
    bool bt=c->strided_gemm && !bv.contiguous() && b.transpose(append(bf,bx)).contiguous();
    auto aa=at?a:av.packed(), bb=bt?b:bv.packed();
    auto opa=at?CUBLAS_OP_T:CUBLAS_OP_N, opb=bt?CUBLAS_OP_T:CUBLAS_OP_N;
    int lda=int(at?m:k), ldb=int(bt?k:n);
    if(at || bt) ++c->transpose_gemms;
    float f1 = 1, f0 = 0;
    double d1 = 1, d0 = 0;
    cuComplex zf1 = make_cuComplex(1, 0), zf0 = make_cuComplex(0, 0);
    cuDoubleComplex z1 = make_cuDoubleComplex(1, 0), z0 = make_cuDoubleComplex(0, 0);
    if (c->device >= 0) {
        DeviceGuard g(c->device);
        switch (a.dtype) {
        case DType::f32:
            check(cublasSgemm(c->blas, opb, opa, n, m, k, &f1, (float *)bb.data(),
                              ldb, (float *)aa.data(), lda, &f0, (float *)out.data(), n),
                  "gemm");
            break;
        case DType::f64:
            check(cublasDgemm(c->blas, opb, opa, n, m, k, &d1, (double *)bb.data(),
                              ldb, (double *)aa.data(), lda, &d0, (double *)out.data(), n),
                  "gemm");
            break;
        case DType::c64:
            check(cublasCgemm(c->blas, opb, opa, n, m, k, &zf1,
                              (cuComplex *)bb.data(), ldb, (cuComplex *)aa.data(), lda, &zf0,
                              (cuComplex *)out.data(), n),
                  "gemm");
            break;
        case DType::c128:
            check(cublasZgemm(c->blas, opb, opa, n, m, k, &z1,
                              (cuDoubleComplex *)bb.data(), ldb, (cuDoubleComplex *)aa.data(), lda, &z0,
                              (cuDoubleComplex *)out.data(), n),
                  "gemm");
        }
    } else
        switch (a.dtype) {
        case DType::f32:
            cblas_sgemm(101, at?112:111, bt?112:111, m, n, k, 1, (float *)aa.data(), lda, (float *)bb.data(), ldb, 0,
                        (float *)out.data(), n);
            break;
        case DType::f64:
            cblas_dgemm(101, at?112:111, bt?112:111, m, n, k, 1, (double *)aa.data(), lda, (double *)bb.data(), ldb,
                        0, (double *)out.data(), n);
            break;
        case DType::c64:
            cblas_cgemm(101, at?112:111, bt?112:111, m, n, k, &zf1, aa.data(), lda, bb.data(), ldb, &zf0, out.data(),
                        n);
            break;
        case DType::c128:
            cblas_zgemm(101, at?112:111, bt?112:111, m, n, k, &z1, aa.data(), lda, bb.data(), ldb, &z0, out.data(),
                        n);
        }
    return out;
}
std::vector<Tensor> contract_many(const std::vector<Tensor> &left, const std::vector<Tensor> &right,
                                 Shape ax, Shape bx, BatchGemmWorkspace &work) {
    if(left.empty() || left.size()!=right.size()) throw std::invalid_argument("batched contraction count");
    const auto &a=left[0], &b=right[0]; auto c=a.context();
    if(c->device<0 || left.size()==1) {
        std::vector<Tensor> out;
        for(size_t i=0;i<left.size();++i) out.push_back(contract(left[i],right[i],ax,bx));
        return out;
    }
    std::lock_guard<std::recursive_mutex> lock(c->mutex);
    if(a.dtype!=DType::c128 || b.dtype!=a.dtype || b.context()!=c || left.size()>INT_MAX)
        throw std::invalid_argument("batched contraction context/dtype");
    ax=axes_normalize(ax,a.shape.size());bx=axes_normalize(bx,b.shape.size());
    if(ax.size()!=bx.size()) throw std::invalid_argument("batched contraction axes");
    for(size_t i=0;i<ax.size();++i) if(a.shape[ax[i]]!=b.shape[bx[i]])
        throw std::invalid_argument("batched contraction dimensions");
    auto af=free_axes(ax,a.shape.size()),bf=free_axes(bx,b.shape.size());
    auto m=product(selected(a.shape,af)),n=product(selected(b.shape,bf)),k=product(selected(a.shape,ax));
    if(m>INT_MAX || n>INT_MAX || k>INT_MAX) throw std::overflow_error("batched GEMM dimensions");
    Shape output_shape=append(selected(a.shape,af),selected(b.shape,bf));
    Shape bank_shape=output_shape;bank_shape.insert(bank_shape.begin(),left.size());
    Tensor bank(c,bank_shape,DType::c128,k==0);
    std::vector<Tensor> outputs;
    for(size_t i=0;i<left.size();++i) {
        auto out=bank;out.offset+=i*m*n;out.shape=output_shape;out.strides=cstrides(output_shape);
        outputs.push_back(out);
    }
    if(!m || !n || !k) return outputs;
    auto ap=append(af,ax),bp=append(bx,bf);
    bool at=c->strided_gemm && !a.transpose(ap).contiguous() && a.transpose(append(ax,af)).contiguous();
    bool bt=c->strided_gemm && !b.transpose(bp).contiguous() && b.transpose(append(bf,bx)).contiguous();
    std::map<std::tuple<const Storage*,size_t,Shape,Shape>,Tensor> packed;
    auto prepare=[&](const Tensor &value,const Shape &permutation,bool transposed) {
        if(transposed)return value;
        auto view=value.transpose(permutation);
        if(view.contiguous())return view;
        auto key=std::make_tuple(view.storage.get(),view.offset,view.shape,view.strides);
        auto found=packed.find(key);
        if(found==packed.end())found=packed.emplace(key,view.packed()).first;
        return found->second;
    };
    size_t count=left.size();work.pointers.resize(3*count);
    // Tensor copies retain packed input storage until every GEMM is queued.
    std::vector<Tensor> owners;owners.reserve(2*count);
    for(size_t i=0;i<count;++i) {
        if(left[i].shape!=a.shape || right[i].shape!=b.shape || left[i].strides!=a.strides || right[i].strides!=b.strides ||
           left[i].dtype!=a.dtype || right[i].dtype!=b.dtype || left[i].context()!=c || right[i].context()!=c)
            throw std::invalid_argument("heterogeneous batched GEMM");
        auto aa=prepare(left[i],ap,at),bb=prepare(right[i],bp,bt);
        owners.push_back(aa);owners.push_back(bb);
        work.pointers[i]=bb.data();work.pointers[count+i]=aa.data();work.pointers[2*count+i]=outputs[i].data();
    }
    size_t bytes=work.pointers.size()*sizeof(void*);
    if(!work.device_pointers || work.device_pointers->bytes<bytes)
        work.device_pointers=std::make_unique<Storage>(c,bytes);
    DeviceGuard guard(c->device);
    check(cudaMemcpyAsync(work.device_pointers->pointer,work.pointers.data(),bytes,cudaMemcpyHostToDevice,c->stream),"batch pointer upload");
    c->h2d_bytes+=bytes;c->pointer_h2d_bytes+=bytes;
    auto pointers=static_cast<cuDoubleComplex**>(work.device_pointers->pointer);
    cuDoubleComplex one=make_cuDoubleComplex(1,0),zero=make_cuDoubleComplex(0,0);
    check(cublasZgemmBatched(c->blas,bt?CUBLAS_OP_T:CUBLAS_OP_N,at?CUBLAS_OP_T:CUBLAS_OP_N,
          int(n),int(m),int(k),&one,static_cast<const cuDoubleComplex*const*>(pointers),int(bt?k:n),
          static_cast<const cuDoubleComplex*const*>(pointers+count),int(at?m:k),&zero,
          pointers+2*count,int(n),int(count)),"batched TTNS GEMM");
    ++c->batched_gemms;c->batched_pairs+=count;
    return outputs;
}
__global__ static void index_kernel(char *out, const char *in, size_t n, int bytes, Meta block,
                                    Meta dense, const int64_t *indices, Meta index_meta,
                                    bool scatter_mode) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += size_t(blockDim.x) * gridDim.x) {
        size_t rem = i;
        int64_t off = 0;
        for (int ax = block.rank - 1; ax >= 0; --ax) {
            auto j = rem % block.shape[ax];
            rem /= block.shape[ax];
            off += indices[index_meta.strides[ax] + j] * dense.strides[ax];
        }
        if (scatter_mode) {
            for (int b = 0; b < bytes; ++b)
                out[off * bytes + b] = in[i * bytes + b];
        } else {
            for (int b = 0; b < bytes; ++b)
                out[i * bytes + b] = in[off * bytes + b];
        }
    }
}
static void indexed_copy(Tensor &out, const Tensor &in, const std::vector<Shape> &indices,
                         bool reverse) {
    const auto &dense = reverse ? out : in;
    const auto &block = reverse ? in : out;
    std::lock_guard<std::recursive_mutex> lock(dense.context()->mutex);
    if (dense.shape.size() > 16 || block.shape.size() > 16)
        throw std::invalid_argument("indexed tensor rank exceeds 16");
    if (indices.size() != dense.shape.size())
        throw std::invalid_argument("index rank mismatch");
    std::vector<int64_t> flat;
    Meta im{};
    for (size_t a = 0; a < indices.size(); ++a) {
        if (int64_t(indices[a].size()) != block.shape[a])
            throw std::invalid_argument("index shape mismatch");
        im.strides[a] = flat.size();
        for (auto i : indices[a]) {
            if (i < 0 || i >= dense.shape[a])
                throw std::invalid_argument("index out of bounds");
            flat.push_back(i);
        }
    }
    if (!block.size())
        return;
    auto c = dense.context();
    if (c->device >= 0) {
        DeviceGuard g(c->device);
        auto storage = std::make_shared<Storage>(c, flat.size() * sizeof(int64_t));
        if (!flat.empty())
            check(cudaMemcpyAsync(storage->pointer, flat.data(), flat.size() * 8,
                                  cudaMemcpyHostToDevice, c->stream),
                  "index upload");
        c->h2d_bytes += flat.size() * 8;
        index_kernel<<<grid(block.size()), 256, 0, c->stream>>>(
            (char *)out.data(), (const char *)in.data(), block.size(), int(itemsize(dense.dtype)),
            meta(block), meta(dense), (const int64_t *)storage->pointer, im, reverse);
        check(cudaGetLastError(), "indexed copy");
        c->synchronize();
    } else {
        auto bm = meta(block), dm = meta(dense);
        for (size_t i = 0; i < block.size(); ++i) {
            size_t rem = i;
            int64_t off = 0;
            for (int a = bm.rank - 1; a >= 0; --a) {
                auto j = rem % bm.shape[a];
                rem /= bm.shape[a];
                off += indices[a][j] * dm.strides[a];
            }
            std::memcpy((char *)out.data() + (reverse ? off : i) * itemsize(dense.dtype),
                        (const char *)in.data() + (reverse ? i : off) * itemsize(dense.dtype),
                        itemsize(dense.dtype));
        }
    }
}
Tensor gather(const Tensor &a, const std::vector<Shape> &indices) {
    Shape sh;
    for (auto &i : indices)
        sh.push_back(i.size());
    Tensor out(a.context(), sh, a.dtype);
    indexed_copy(out, a, indices, false);
    return out;
}
void scatter(Tensor &out, const Tensor &b, const std::vector<Shape> &indices) {
    if (out.dtype != b.dtype || out.context() != b.context())
        throw std::invalid_argument("scatter mismatch");
    auto src = b.packed();
    indexed_copy(out, src, indices, true);
}
Tensor assemble(const std::vector<Tensor> &blocks, const std::vector<Shape> &rows, int64_t nrows) {
    if (blocks.empty() || blocks.size() != rows.size())
        throw std::invalid_argument("assembly blocks mismatch");
    int64_t ncols = 0;
    for (auto &b : blocks) {
        if (b.shape.size() != 2)
            throw std::invalid_argument("assembly requires matrices");
        ncols += b.shape[1];
    }
    Tensor out(blocks[0].context(), {nrows, ncols}, blocks[0].dtype, true);
    int64_t offset = 0;
    for (size_t i = 0; i < blocks.size(); ++i) {
        Shape col(blocks[i].shape[1]);
        std::iota(col.begin(), col.end(), offset);
        scatter(out, blocks[i], {rows[i], col});
        offset += col.size();
    }
    return out;
}
Tensor project(const std::vector<Tensor> &basis, const std::vector<Complex> &coeff) {
    if (basis.empty() || basis.size() != coeff.size())
        throw std::invalid_argument("projection mismatch");
    bool contiguous_basis = basis[0].dtype == DType::c128;
    const auto n = basis[0].size();
    for (size_t i = 0; i < basis.size(); ++i)
        contiguous_basis &= basis[i].storage == basis[0].storage && basis[i].contiguous() &&
                            basis[i].shape == basis[0].shape &&
                            basis[i].offset == basis[0].offset + i * n;
    if (contiguous_basis) {
        if (basis[0].context()->reference_flags & 16)
            return reference_project(basis[0], basis.size(), coeff);
        auto c = basis[0].context();
        std::lock_guard<std::recursive_mutex> lock(c->mutex);
        Tensor out(c, basis[0].shape, DType::c128);
        Complex one(1), zero(0);
        if (c->device >= 0) {
            DeviceGuard guard(c->device);
            Tensor weights(c, {int64_t(coeff.size())}, DType::c128);
            weights.copy_from_host(coeff.data());
            check(cublasZgemv(c->blas, CUBLAS_OP_N, int(n), int(coeff.size()),
                              reinterpret_cast<const cuDoubleComplex *>(&one),
                              static_cast<const cuDoubleComplex *>(basis[0].data()), int(n),
                              static_cast<const cuDoubleComplex *>(weights.data()), 1,
                              reinterpret_cast<const cuDoubleComplex *>(&zero),
                              static_cast<cuDoubleComplex *>(out.data()), 1),
                  "basis projection");
        } else {
            cblas_zgemm(101, 112, 111, int(n), 1, int(coeff.size()), &one, basis[0].data(), int(n),
                        coeff.data(), 1, &zero, out.data(), 1);
        }
        return out;
    }
    auto out = basis[0].scaled(coeff[0]);
    for (size_t i = 1; i < basis.size(); ++i)
        out.axpy(coeff[i], basis[i]);
    return out;
}
__global__ static void assign_kernel(void *out, const void *in, size_t n, DType d,
                                     cuDoubleComplex alpha) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += size_t(blockDim.x) * gridDim.x)
        store(out, i, d, cuCmul(alpha, load(in, i, d)));
}
void assign_scaled(Tensor &out, const Tensor &input, Complex alpha) {
    auto in = input.packed();
    vector_check(out, in);
    auto c = out.context();
    std::lock_guard<std::recursive_mutex> lock(c->mutex);
    auto z = make_cuDoubleComplex(alpha.real(), alpha.imag());
    if (!out.size())
        return;
    if (c->device >= 0) {
        DeviceGuard guard(c->device);
        assign_kernel<<<grid(out.size()), 256, 0, c->stream>>>(out.data(), in.data(), out.size(),
                                                               out.dtype, z);
        check(cudaGetLastError(), "assign scaled");
    } else {
        for (size_t i = 0; i < out.size(); ++i)
            store(out.data(), i, out.dtype, cuCmul(z, load(in.data(), i, in.dtype)));
    }
}
__global__ static void close_kernel(const void *a, const void *b, size_t n, DType d, double rt,
                                    double at, int *good) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += size_t(blockDim.x) * gridDim.x) {
        auto x = load(a, i, d), y = load(b, i, d);
        double diff = hypot(x.x - y.x, x.y - y.y);
        if (!(diff <= at + rt * hypot(y.x, y.y)))
            atomicExch(good, 0);
    }
}
bool allclose(const Tensor &a, const Tensor &b, double rt, double at) {
    auto aa = a.packed(), bb = b.packed();
    vector_check(aa, bb);
    auto c = a.context();
    int good = 1;
    std::lock_guard<std::recursive_mutex> lock(c->mutex);
    if (!a.size())
        return true;
    if (c->device >= 0) {
        DeviceGuard g(c->device);
        auto flag = std::make_shared<Storage>(c, sizeof(int));
        check(cudaMemcpyAsync(flag->pointer, &good, 4, cudaMemcpyHostToDevice, c->stream),
              "close upload");
        close_kernel<<<grid(a.size()), 256, 0, c->stream>>>(aa.data(), bb.data(), a.size(), a.dtype,
                                                            rt, at, (int *)flag->pointer);
        check(cudaGetLastError(), "close");
        check(cudaMemcpyAsync(&good, flag->pointer, 4, cudaMemcpyDeviceToHost, c->stream),
              "close download");
        c->synchronize();
    } else
        for (size_t i = 0; i < a.size(); ++i) {
            auto x = load(aa.data(), i, a.dtype), y = load(bb.data(), i, a.dtype);
            if (!(std::hypot(x.x - y.x, x.y - y.y) <= at + rt * std::hypot(y.x, y.y))) {
                good = 0;
                break;
            }
        }
    return good;
}
} // namespace reno
