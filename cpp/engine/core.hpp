#pragma once
#include <complex>
#include <cstdint>
#include <cuComplex.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace reno {
using Shape = std::vector<int64_t>;
using Charge = std::vector<int64_t>;
using Charges = std::vector<Charge>;
using Complex = std::complex<double>;
enum class DType { f32, f64, c64, c128 };
struct ReferenceStep {
    int left, right;
    Shape left_axes, right_axes, permutation;
};
size_t itemsize(DType);
size_t product(const Shape &);
void check(cudaError_t, const char *);
void check(cublasStatus_t, const char *);
void check(cusolverStatus_t, const char *);
struct DeviceGuard {
    int previous = -1;
    explicit DeviceGuard(int device);
    ~DeviceGuard();
};
struct Context {
    int device;
    unsigned reference_flags = 0;
    bool strided_gemm = false;
    size_t pack_calls = 0, pack_bytes = 0, transpose_gemms = 0;
    size_t batched_gemms = 0, batched_pairs = 0, pointer_h2d_bytes = 0;
    std::map<std::pair<std::string, std::vector<Shape>>, std::vector<ReferenceStep>>
        reference_plans;
    cudaStream_t stream = nullptr;
    cublasHandle_t blas = nullptr;
    cusolverDnHandle_t solver = nullptr;
    std::recursive_mutex mutex;
    std::multimap<size_t, void *> pool;
    size_t cached_bytes = 0, live_bytes = 0, peak_bytes = 0, h2d_bytes = 0, d2h_bytes = 0,
           peer_bytes = 0;
    size_t cache_limit_bytes = size_t(512)*1024*1024, system_allocations = 0, system_frees = 0;
    explicit Context(int device = -1);
    ~Context();
    void *allocate(size_t bytes, size_t &capacity);
    void release(void *, size_t) noexcept;
    void synchronize() const;
    void set_cache_limit(size_t);
};
struct Storage {
    std::shared_ptr<Context> context;
    void *pointer = nullptr;
    size_t bytes = 0, capacity = 0;
    Storage(std::shared_ptr<Context>, size_t);
    ~Storage();
};
struct Tensor {
    std::shared_ptr<Storage> storage;
    Shape shape, strides;
    size_t offset = 0;
    DType dtype = DType::c128;
    Tensor() = default;
    Tensor(std::shared_ptr<Context>, Shape, DType, bool zero = false);
    std::shared_ptr<Context> context() const {
        return storage->context;
    }
    void *data() const {
        return static_cast<char *>(storage->pointer) + offset * itemsize(dtype);
    }
    size_t size() const {
        return product(shape);
    }
    size_t nbytes() const {
        return size() * itemsize(dtype);
    }
    bool contiguous() const;
    Tensor clone() const;
    Tensor packed() const;
    Tensor reshape(const Shape &) const;
    Tensor transpose(const Shape &) const;
    Tensor to(std::shared_ptr<Context>) const;
    void copy_from_host(const void *);
    void copy_to_host(void *) const;
    Tensor conjugate() const;
    Tensor scaled(Complex) const;
    void axpy(Complex, const Tensor &);
    double norm() const;
    Complex dot(const Tensor &, bool conjugate = true) const;
};
Tensor contract(const Tensor &, const Tensor &, Shape, Shape);
struct BatchGemmWorkspace {
    std::vector<void*> pointers;
    std::unique_ptr<Storage> device_pointers;
};
std::vector<Tensor> contract_many(const std::vector<Tensor>&, const std::vector<Tensor>&,
                                  Shape, Shape, BatchGemmWorkspace&);
Tensor gather(const Tensor &, const std::vector<Shape> &);
void scatter(Tensor &, const Tensor &, const std::vector<Shape> &);
Tensor assemble(const std::vector<Tensor> &, const std::vector<Shape> &, int64_t rows);
Tensor project(const std::vector<Tensor> &, const std::vector<Complex> &);
void assign_scaled(Tensor &, const Tensor &, Complex);
bool allclose(const Tensor &, const Tensor &, double rtol = 1e-5, double atol = 1e-8);
// Optional, pinned native arithmetic matching the reference CuPy/NumPy runtime.
void configure_reference_runtime(const std::string &cub, const std::string &numpy_blas,
                                 const std::string &numpy_math);
bool reference_runtime_ready();
double reference_norm(const Tensor &);
Complex reference_dot(const Tensor &, const Tensor &);
void reference_divide(Tensor &, const Tensor &, double);
void reference_residual(Tensor &, const Tensor &, double, const Tensor *, double);
Tensor reference_project(const Tensor &, size_t, const std::vector<Complex> &);
std::vector<Complex> reference_weight_product(const std::vector<double> &,
                                              const std::vector<Complex> &);
Complex reference_exp(Complex);
Tensor reference_contract(const Tensor &, const Tensor &, Shape, Shape);
Tensor reference_reshape(const Tensor &, const Shape &);
Tensor reference_clone_layout(const Tensor &);
Tensor reference_conjugate(const Tensor &);
Tensor reference_einsum(const std::string &, const std::vector<Tensor> &);
std::vector<Complex> exponential_coefficients(const std::vector<double> &,
                                              const std::vector<double> &, double, Complex,
                                              bool reference = false);

struct BlockSparseTensor {
    Shape shape;
    Shape preferred_strides;
    std::vector<Charges> axes;
    Shape flows;
    Charge total;
    struct Block {
        std::vector<Charge> key;
        std::vector<Shape> indices;
        Tensor values;
    };
    std::vector<Block> blocks;
    std::shared_ptr<Context> context;
    DType dtype;
    BlockSparseTensor() = default;
    static BlockSparseTensor from_dense(const Tensor &, std::vector<Charges>, Shape, Charge,
                                        bool validate = true);
    Tensor dense() const;
    size_t stored_elements() const;
    BlockSparseTensor scaled(Complex) const;
    BlockSparseTensor to(std::shared_ptr<Context>) const;
    BlockSparseTensor contract(const BlockSparseTensor &, Shape, Shape) const;
};
struct Operator {
    virtual ~Operator() = default;
    virtual Tensor apply(const Tensor &) const = 0;
};
struct LocalOperator : Operator {
    Tensor left, right, mpo;
    bool bond;
    std::shared_ptr<Operator> reference;
    LocalOperator(Tensor l, Tensor r, Tensor w = Tensor());
    Tensor apply(const Tensor &) const override;
};
std::shared_ptr<Operator> reference_local_operator(Tensor, Tensor, Tensor);
struct DenseOperator : Operator {
    Tensor matrix;
    explicit DenseOperator(Tensor t) : matrix(t) {}
    Tensor apply(const Tensor &x) const override {
        auto out = contract(matrix, x.reshape({int64_t(x.size())}), {1}, {0});
        return matrix.shape[0] == int64_t(x.size()) ? out.reshape(x.shape) : out;
    }
};
struct GraphOperator : Operator {
    struct Step {
        int left, right;
        Shape left_axes, right_axes;
    };
    std::vector<Tensor> constants;
    Shape input_shape, output_permutation;
    std::vector<Step> steps;
    GraphOperator(std::vector<Tensor>, Shape, std::vector<Shape>, Shape,
                  std::vector<std::vector<int>>);
    Tensor apply(const Tensor &) const override;
};
struct KrylovResult {
    Tensor value;
    int iterations;
};
KrylovResult krylov(const Operator &, const Tensor &, Complex dt, int block_size = 50,
                    double rtol = 1e-5, double atol = 1e-8);
KrylovResult krylov_reusing(const Operator &, const Tensor &, Complex dt, int block_size,
                           double rtol, double atol, std::vector<Tensor> *basis_cache);
struct QRResult {
    Tensor u, v;
    Charges left, right;
};
QRResult qn_qr(const Tensor &, const Charges &, const Charges &, const Charge &, bool left_system);
Tensor environment(const Tensor &, const Tensor &, const Tensor &, bool left);

struct MpsEngine {
    std::shared_ptr<Context> context;
    std::vector<BlockSparseTensor> sites;
    std::vector<Tensor> mpo;
    std::vector<Charges> bonds, physical;
    Charge total;
    int center;
    bool to_right;
    std::vector<int> last_iterations;
    MpsEngine(std::vector<Tensor>, std::vector<Tensor>, std::vector<Charges>, std::vector<Charges>,
              Charge, int, bool);
    Tensor site(size_t i) const {
        return sites.at(i).dense();
    }
    void set_site(size_t, const Tensor &);
    double norm() const;
    void step(Complex dt);
    std::vector<Tensor> export_sites() const;
    MpsEngine clone() const {
        std::lock_guard<std::recursive_mutex> lock(context->mutex);
        return *this;
    }
};

struct BlockVector {
    std::vector<Tensor> parts;
    size_t size() const;
    double norm() const;
    Complex dot(const BlockVector &) const;
    BlockVector scaled(Complex) const;
    void axpy(Complex, const BlockVector &);
};
struct CoupledOperator {
    struct Term {
        size_t target, source;
        std::shared_ptr<Operator> op;
    };
    std::vector<Term> terms;
    std::vector<Shape> shapes;
    std::vector<std::shared_ptr<Context>> contexts;
    BlockVector apply(const BlockVector &) const;
};
struct BlockKrylovResult {
    BlockVector value;
    int iterations;
};
BlockKrylovResult krylov(const CoupledOperator &, const BlockVector &, Complex, int = 50,
                         double = 1e-5, double = 1e-8);
} // namespace reno
