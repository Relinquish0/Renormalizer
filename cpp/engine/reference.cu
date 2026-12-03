// Native arithmetic compatibility adapter. Uses the already installed CuPy
// complex headers/CUB binary and NumPy BLAS, without Python calls in kernels.
// Reference semantics: CuPy 12.3 _norms.py, _routines_linalg.pyx, _routines_math.pyx.
#include "core.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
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
struct NpyComplex {
    double real, imag;
};
using NpyExp = NpyComplex (*)(NpyComplex);
struct Runtime {
    void *cub = nullptr, *blas = nullptr, *math = nullptr;
    CubReduce reduce = nullptr;
    Gemv64 gemv = nullptr;
    NpyExp exp = nullptr;
    std::string cub_path, blas_path, math_path;
    std::mutex mutex;
    ~Runtime() {
        if (math)
            dlclose(math);
        if (blas)
            dlclose(blas);
        if (cub)
            dlclose(cub);
    }
};
Runtime runtime;
void valid(const Tensor &a) {
    if (!runtime.reduce || a.context()->device < 0 || a.dtype != DType::c128 || !a.contiguous())
        throw std::invalid_argument(
            "reference arithmetic requires configured CUDA complex128 storage");
}
int blocks(size_t n) {
    return int(std::min(size_t(65535), (n + 255) / 256));
}
__global__ void magnitude_square(const C *a, double *out, size_t n) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += size_t(blockDim.x) * gridDim.x) {
        double magnitude = thrust::abs(a[i]);
        out[i] = __dmul_rn(magnitude, magnitude);
    }
}
__global__ void dot_product(const C *a, const C *b, C *out, size_t n, bool conjugate = true) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += size_t(blockDim.x) * gridDim.x)
        out[i] = (conjugate ? thrust::conj(a[i]) : a[i]) * b[i];
}
__global__ void divide_vector(const C *a, C *out, size_t n, C divisor) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += size_t(blockDim.x) * gridDim.x)
        out[i] = a[i] / divisor;
}
__global__ void multiply_vector(const C *a, C *out, size_t n, C factor) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += size_t(blockDim.x) * gridDim.x)
        out[i] = factor * a[i];
}
__global__ void add_vector(const C *a, const C *b, C *out, size_t n) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += size_t(blockDim.x) * gridDim.x)
        out[i] = a[i] + (b ? b[i] : C(0));
}
__global__ void subtract_vector(C *w, const C *a, size_t n) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += size_t(blockDim.x) * gridDim.x)
        w[i] = w[i] - a[i];
}
__global__ void conjugate_vector(C *a, size_t n) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += size_t(blockDim.x) * gridDim.x)
        a[i] = thrust::conj(a[i]);
}
void reduce(const Tensor &a, Tensor &result, int dtype) {
    auto c = a.context();
    if (a.size() > INT32_MAX)
        throw std::overflow_error("reference CUB size exceeds int32");
    size_t bytes = 0;
    runtime.reduce(nullptr, bytes, a.data(), result.data(), int(a.size()), c->stream, 0, dtype);
    Storage workspace(c, bytes);
    runtime.reduce(workspace.pointer, bytes, a.data(), result.data(), int(a.size()), c->stream, 0,
                   dtype);
    check(cudaGetLastError(), "reference CUB sum");
}
} // namespace
void configure_reference_runtime(const std::string &cub, const std::string &blas,
                                 const std::string &math) {
    std::lock_guard<std::mutex> lock(runtime.mutex);
    if (runtime.reduce) {
        if (cub != runtime.cub_path || blas != runtime.blas_path || math != runtime.math_path)
            throw std::invalid_argument(
                "reference runtime already configured with different libraries");
        return;
    }
    void *ch = dlopen(cub.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!ch)
        throw std::runtime_error(dlerror());
    void *bh = dlopen(blas.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!bh) {
        std::string error = dlerror();
        dlclose(ch);
        throw std::runtime_error(error);
    }
    auto sum =
        reinterpret_cast<CubReduce>(dlsym(ch, "_Z17cub_device_reducePvRmS_S_iP11CUstream_stii"));
    auto gemv = reinterpret_cast<Gemv64>(dlsym(bh, "cblas_zgemv64_"));
    if (!sum || !gemv) {
        dlclose(ch);
        dlclose(bh);
        throw std::runtime_error("unsupported reference CUB/BLAS ABI");
    }
    void *mh = dlopen(math.c_str(), RTLD_NOW | RTLD_LOCAL);
    auto exp = mh ? reinterpret_cast<NpyExp>(dlsym(mh, "npy_cexp")) : nullptr;
    if (!exp) {
        if (mh)
            dlclose(mh);
        dlclose(ch);
        dlclose(bh);
        throw std::runtime_error("unsupported NumPy complex-exp ABI");
    }
    runtime.cub = ch;
    runtime.blas = bh;
    runtime.math = mh;
    runtime.reduce = sum;
    runtime.gemv = gemv;
    runtime.exp = exp;
    runtime.cub_path = cub;
    runtime.blas_path = blas;
    runtime.math_path = math;
}
bool reference_runtime_ready() {
    return runtime.reduce != nullptr;
}
double reference_norm(const Tensor &a) {
    valid(a);
    auto c = a.context();
    std::lock_guard<std::recursive_mutex> lock(c->mutex);
    DeviceGuard guard(c->device);
    if (!a.size())
        return 0;
    Tensor squares(c, {int64_t(a.size())}, DType::f64), sum(c, {1}, DType::f64);
    magnitude_square<<<blocks(a.size()), 256, 0, c->stream>>>((const C *)a.data(),
                                                              (double *)squares.data(), a.size());
    check(cudaGetLastError(), "reference magnitude squared");
    reduce(squares, sum, 10);
    double result;
    sum.copy_to_host(&result);
    return std::sqrt(result);
}
Complex reference_dot(const Tensor &a, const Tensor &b) {
    valid(a);
    valid(b);
    if (a.shape != b.shape || a.context() != b.context())
        throw std::invalid_argument("reference dot shape/context");
    auto c = a.context();
    std::lock_guard<std::recursive_mutex> lock(c->mutex);
    DeviceGuard guard(c->device);
    if (!a.size())
        return 0;
    Tensor products(c, a.shape, DType::c128), sum(c, {1}, DType::c128);
    dot_product<<<blocks(a.size()), 256, 0, c->stream>>>((const C *)a.data(), (const C *)b.data(),
                                                         (C *)products.data(), a.size());
    check(cudaGetLastError(), "reference dot products");
    reduce(products, sum, 12);
    Complex result;
    sum.copy_to_host(&result);
    return result;
}
void reference_divide(Tensor &out, const Tensor &a, double divisor) {
    valid(a);
    valid(out);
    if (a.shape != out.shape || a.context() != out.context())
        throw std::invalid_argument("reference divide shape/context");
    auto c = a.context();
    std::lock_guard<std::recursive_mutex> lock(c->mutex);
    DeviceGuard guard(c->device);
    if (!a.size())
        return;
    divide_vector<<<blocks(a.size()), 256, 0, c->stream>>>((const C *)a.data(), (C *)out.data(),
                                                           a.size(), C(divisor));
    check(cudaGetLastError(), "reference divide");
}
void reference_residual(Tensor &w, const Tensor &q, double alpha, const Tensor *previous,
                        double beta) {
    valid(w);
    valid(q);
    if (previous)
        valid(*previous);
    if (w.shape != q.shape || w.context() != q.context() ||
        (previous && (previous->shape != w.shape || previous->context() != w.context())))
        throw std::invalid_argument("reference residual shape/context mismatch");
    if (!w.size())
        return;
    auto c = w.context();
    std::lock_guard<std::recursive_mutex> lock(c->mutex);
    DeviceGuard guard(c->device);
    Tensor current(c, w.shape, DType::c128), prev(c, w.shape, DType::c128),
        sum(c, w.shape, DType::c128);
    multiply_vector<<<blocks(w.size()), 256, 0, c->stream>>>(
        (const C *)q.data(), (C *)current.data(), w.size(), C(alpha));
    if (previous)
        multiply_vector<<<blocks(w.size()), 256, 0, c->stream>>>(
            (const C *)previous->data(), (C *)prev.data(), w.size(), C(beta));
    add_vector<<<blocks(w.size()), 256, 0, c->stream>>>((const C *)current.data(),
                                                        previous ? (const C *)prev.data() : nullptr,
                                                        (C *)sum.data(), w.size());
    subtract_vector<<<blocks(w.size()), 256, 0, c->stream>>>((C *)w.data(), (const C *)sum.data(),
                                                             w.size());
    check(cudaGetLastError(), "reference Lanczos recurrence");
}
Tensor reference_project(const Tensor &first, size_t count,
                         const std::vector<Complex> &coefficients) {
    valid(first);
    auto c = first.context();
    std::lock_guard<std::recursive_mutex> lock(c->mutex);
    DeviceGuard guard(c->device);
    if (count != coefficients.size() || !count || !first.size() || first.size() > INT32_MAX ||
        count > INT32_MAX || first.offset > first.storage->bytes / itemsize(first.dtype) ||
        count > (first.storage->bytes / itemsize(first.dtype) - first.offset) / first.size())
        throw std::invalid_argument("invalid reference basis workspace");
    Tensor out(c, first.shape, DType::c128), weights(c, {int64_t(count)}, DType::c128);
    weights.copy_from_host(coefficients.data());
    Complex one = 1, zero = 0;
    int n = int(first.size()), k = int(count);
    check(cublasGemmEx(c->blas, CUBLAS_OP_T, CUBLAS_OP_T, 1, n, k, &one, weights.data(), CUDA_C_64F,
                       k, first.data(), CUDA_C_64F, n, &zero, out.data(), CUDA_C_64F, 1,
                       CUBLAS_COMPUTE_64F, CUBLAS_GEMM_DEFAULT),
          "reference basis projection");
    return out;
}
std::vector<Complex> reference_weight_product(const std::vector<double> &z,
                                              const std::vector<Complex> &x) {
    if (!runtime.gemv)
        throw std::runtime_error("reference NumPy BLAS is not configured");
    if (x.empty() || z.size() / x.size() != x.size() || z.size() % x.size())
        throw std::invalid_argument("reference weight matrix shape");
    int64_t n = x.size();
    std::vector<Complex> a(z.size()), out(n);
    Complex one = 1, zero = 0;
    // NumPy's mixed real-matrix/complex-vector matmul casts the matrix into
    // C-order complex storage before GEMV, even when the real input is F-order.
    for (int64_t i = 0; i < n; ++i)
        for (int64_t j = 0; j < n; ++j)
            a[i * n + j] = z[i + j * n];
    runtime.gemv(101, 111, n, n, &one, a.data(), n, x.data(), 1, &zero, out.data(), 1);
    return out;
}
Complex reference_exp(Complex z) {
    if (!runtime.exp)
        throw std::runtime_error("reference NumPy math is not configured");
    auto out = runtime.exp({z.real(), z.imag()});
    return {out.real, out.imag};
}
Tensor reference_conjugate(const Tensor &a) {
    if (a.dtype != DType::c128 || a.context()->device < 0 || !runtime.reduce)
        throw std::invalid_argument("reference conjugate context/dtype");
    auto out = reference_clone_layout(a);
    auto c = a.context();
    std::lock_guard<std::recursive_mutex> lock(c->mutex);
    DeviceGuard guard(c->device);
    if (a.size()) {
        conjugate_vector<<<blocks(a.size()), 256, 0, c->stream>>>((C *)out.data(), a.size());
        check(cudaGetLastError(), "reference conjugate");
    }
    return out;
}
#else
void configure_reference_runtime(const std::string &, const std::string &, const std::string &) {
    throw std::runtime_error("build with RENO_REFERENCE_ARITHMETIC=ON");
}
bool reference_runtime_ready() {
    return false;
}
double reference_norm(const Tensor &) {
    throw std::runtime_error("reference arithmetic not built");
}
Complex reference_dot(const Tensor &, const Tensor &) {
    throw std::runtime_error("reference arithmetic not built");
}
void reference_divide(Tensor &, const Tensor &, double) {
    throw std::runtime_error("reference arithmetic not built");
}
void reference_residual(Tensor &, const Tensor &, double, const Tensor *, double) {
    throw std::runtime_error("reference arithmetic not built");
}
Tensor reference_project(const Tensor &, size_t, const std::vector<Complex> &) {
    throw std::runtime_error("reference arithmetic not built");
}
std::vector<Complex> reference_weight_product(const std::vector<double> &,
                                              const std::vector<Complex> &) {
    throw std::runtime_error("reference arithmetic not built");
}
Complex reference_exp(Complex) {
    throw std::runtime_error("reference arithmetic not built");
}
Tensor reference_conjugate(const Tensor &) {
    throw std::runtime_error("reference arithmetic not built");
}
#endif

Tensor reference_reshape(const Tensor &a, const Shape &shape) {
    if (a.shape == shape)
        return a;
    if (product(shape) != a.size())
        throw std::invalid_argument("reshape size mismatch");
    Shape old, stride;
    for (size_t i = 0; i < a.shape.size(); ++i)
        if (a.shape[i] != 1) {
            old.push_back(a.shape[i]);
            stride.push_back(a.strides[i]);
        }
    Tensor out = a;
    out.shape = shape;
    out.strides.assign(shape.size(), 1);
    size_t oi = 0, ni = 0;
    bool view = a.size() > 0;
    while (view && oi < old.size() && ni < shape.size()) {
        size_t oe = oi + 1, ne = ni + 1;
        int64_t op = old[oi], np = shape[ni];
        while (op != np) {
            if (op < np) {
                if (oe == old.size()) {
                    view = false;
                    break;
                }
                op *= old[oe++];
            } else {
                if (ne == shape.size()) {
                    view = false;
                    break;
                }
                np *= shape[ne++];
            }
        }
        if (!view)
            break;
        for (size_t j = oi; j + 1 < oe; ++j)
            if (stride[j] != old[j + 1] * stride[j + 1])
                view = false;
        int64_t step = stride[oe - 1];
        for (size_t j = ne; j-- > ni;) {
            out.strides[j] = step;
            step *= shape[j];
        }
        oi = oe;
        ni = ne;
    }
    if (view) {
        int64_t step = ni ? out.strides[ni - 1] : 1;
        for (; ni < shape.size(); ++ni)
            out.strides[ni] = step;
        return out;
    }
    out = a.clone();
    out.shape = shape;
    out.strides.resize(shape.size());
    int64_t step = 1;
    for (size_t i = shape.size(); i-- > 0;) {
        out.strides[i] = step;
        step *= shape[i];
    }
    return out;
}
Tensor reference_clone_layout(const Tensor &a) {
    size_t span = 0;
    for (size_t i = 0; i < a.shape.size(); ++i)
        if (a.shape[i])
            span += (a.shape[i] - 1) * a.strides[i];
    if (!a.size() || span + 1 != a.size())
        return a.clone();
    auto c = a.context();
    std::lock_guard<std::recursive_mutex> lock(c->mutex);
    Tensor out(c, a.shape, a.dtype);
    out.strides = a.strides;
    if (c->device >= 0) {
        DeviceGuard guard(c->device);
        check(
            cudaMemcpyAsync(out.data(), a.data(), a.nbytes(), cudaMemcpyDeviceToDevice, c->stream),
            "layout copy");
    } else
        std::memcpy(out.data(), a.data(), a.nbytes());
    return out;
}
Tensor reference_contract(const Tensor &a, const Tensor &b, Shape ax, Shape bx) {
    Shape af, bf, ash, bsh, output, pa = ax, pb = bx;
    size_t k = 1, m = 1, n = 1;
    for (auto i : ax)
        k *= a.shape[i];
    for (size_t i = 0; i < a.shape.size(); ++i)
        if (std::find(ax.begin(), ax.end(), i) == ax.end()) {
            af.push_back(i);
            m *= a.shape[i];
            output.push_back(a.shape[i]);
        }
    for (size_t i = 0; i < b.shape.size(); ++i)
        if (std::find(bx.begin(), bx.end(), i) == bx.end()) {
            bf.push_back(i);
            n *= b.shape[i];
            output.push_back(b.shape[i]);
        }
    if (m > INT32_MAX || n > INT32_MAX || k > INT32_MAX)
        throw std::overflow_error("reference GEMM dimensions");
    auto c = a.context();
    std::lock_guard<std::recursive_mutex> lock(c->mutex);
    DeviceGuard guard(c->device);
    Tensor out(c, output, a.dtype, k == 0);
    if (!m || !n || !k)
        return out;
    pa.insert(pa.end(), af.begin(), af.end());
    pb.insert(pb.end(), bf.begin(), bf.end());
    auto aa = reference_reshape(a.transpose(pa), {int64_t(k), int64_t(m)});
    auto bb = reference_reshape(b.transpose(pb), {int64_t(k), int64_t(n)});
#ifdef RENO_REFERENCE_ARITHMETIC
    if (m == 1 && n == 1) {
        aa = aa.packed();
        bb = bb.packed();
        Tensor products(c, {int64_t(k)}, DType::c128);
        dot_product<<<blocks(k), 256, 0, c->stream>>>((const C *)aa.data(), (const C *)bb.data(),
                                                      (C *)products.data(), k, false);
        check(cudaGetLastError(), "reference scalar product");
        reduce(products, out, 12);
        return out;
    }
#endif
    auto fortran = [](const Tensor &t) {
        return (t.shape[0] <= 1 || t.strides[0] == 1) &&
               (t.shape[1] <= 1 || t.strides[1] == t.shape[0]);
    };
    cublasOperation_t ta, tb;
    int lda, ldb;
    if (fortran(aa)) {
        ta = CUBLAS_OP_N;
        lda = int(std::max<int64_t>(aa.shape[0], aa.strides[1]));
    } else {
        aa = aa.packed();
        ta = CUBLAS_OP_T;
        lda = int(aa.strides[0]);
    }
    if (fortran(bb)) {
        tb = CUBLAS_OP_T;
        ldb = int(std::max<int64_t>(bb.shape[0], bb.strides[1]));
    } else {
        bb = bb.packed();
        tb = CUBLAS_OP_N;
        ldb = int(bb.strides[0]);
    }
    Complex one = 1, zero = 0;
    check(cublasGemmEx(c->blas, tb, ta, int(n), int(m), int(k), &one, bb.data(), CUDA_C_64F, ldb,
                       aa.data(), CUDA_C_64F, lda, &zero, out.data(), CUDA_C_64F, int(n),
                       CUBLAS_COMPUTE_64F, CUBLAS_GEMM_DEFAULT),
          "reference contraction");
    return out;
}
namespace {
const std::vector<ReferenceStep> &
lookup(const std::string &equation, const std::vector<Tensor> &args, const Shape *input = nullptr) {
    std::vector<Shape> shapes;
    for (auto &a : args)
        shapes.push_back(a.shape);
    if (input)
        shapes.push_back(*input);
    auto &plans = args[0].context()->reference_plans;
    auto found = plans.find({equation, shapes});
    if (found == plans.end())
        throw std::invalid_argument("missing reference plan: " + equation);
    return found->second;
}
void execute_step(std::vector<Tensor> &values, const ReferenceStep &step) {
    auto result =
        contract(values.at(step.left), values.at(step.right), step.left_axes, step.right_axes)
            .transpose(step.permutation);
    values.erase(values.begin() + std::max(step.left, step.right));
    values.erase(values.begin() + std::min(step.left, step.right));
    values.push_back(result);
}
class PreparedOperator : public Operator {
    std::vector<Tensor> initial;
    std::vector<ReferenceStep> steps;
    size_t variable;

  public:
    PreparedOperator(std::string equation, std::vector<Tensor> constants, Shape input)
        : initial(constants) {
        steps = lookup(equation, constants, &input);
        initial.emplace_back();
        size_t first = 0;
        while (first < steps.size() && initial[steps[first].left].storage &&
               initial[steps[first].right].storage)
            execute_step(initial, steps[first++]);
        steps.erase(steps.begin(), steps.begin() + first);
        variable = 0;
        while (variable < initial.size() && initial[variable].storage)
            ++variable;
        if (variable == initial.size())
            throw std::invalid_argument("reference plan lost its input");
    }
    Tensor apply(const Tensor &x) const override {
        auto values = initial;
        values[variable] = x;
        for (const auto &step : steps)
            execute_step(values, step);
        return values.at(0);
    }
};
} // namespace
Tensor reference_einsum(const std::string &equation, const std::vector<Tensor> &args) {
    auto values = args;
    for (auto &step : lookup(equation, args))
        execute_step(values, step);
    return values.at(0);
}
std::shared_ptr<Operator> reference_local_operator(Tensor l, Tensor r, Tensor w) {
    if (w.storage)
        return std::make_shared<PreparedOperator>("abc,bdef,lfk,cek->adl",
                                                  std::vector<Tensor>{l, w, r},
                                                  Shape{l.shape[2], w.shape[2], r.shape[2]});
    return std::make_shared<PreparedOperator>("abc,lbk,ck->al", std::vector<Tensor>{l, r},
                                              Shape{l.shape[2], r.shape[2]});
}
} // namespace reno
