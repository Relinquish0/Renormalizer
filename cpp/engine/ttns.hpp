#pragma once
#include "core.hpp"
#include <array>
#include <functional>
#ifdef RENO_MPI_ENGINE
#include <mpi.h>
#endif

namespace reno {
// An import-time compiled tree program. No Python objects/callbacks are retained.
struct TtnsInstruction {
    std::string kind;
    Shape inputs, outputs, shape, permutation;
    std::vector<ReferenceStep> plan;
    int node = -1, sign = 1;
    struct Term {
        int target, source;
        Shape inputs;
        std::vector<ReferenceStep> plan;
    };
    std::vector<Term> terms;
};
// Scratch never aliases an exported state or a returned solver result.
struct TtnsWorkspace {
    Tensor svd_work, svd_s;
    Tensor qr_work,qr_tau;
    std::unique_ptr<Storage> svd_info;
    std::map<std::pair<int, int>, int> svd_sizes;
    std::vector<Tensor> basis;
};
std::pair<Tensor, Tensor> svd_split(const Tensor &);
std::pair<Tensor, Tensor> svd_split_reusing(const Tensor &, TtnsWorkspace *);
struct TtnsSvdPool;
std::vector<std::pair<Tensor,Tensor>> svd_split_many(const std::vector<Tensor>&,
    std::shared_ptr<TtnsSvdPool>&,int,TtnsWorkspace*);
std::vector<std::pair<Tensor,Tensor>> qr_split_many(const std::vector<Tensor>&,TtnsWorkspace&);
KrylovResult matched_krylov(const Operator &, const Tensor &, double tau,
                           double rtol = 1e-10, double atol = 1e-12, int cap = 12);
struct TtnsEngine {
    std::shared_ptr<Context> context;
    std::vector<Tensor> registers;
    std::vector<TtnsInstruction> program;
    std::vector<int> last_use;
    std::vector<std::array<int, 4>> trace;
    size_t nsites, persistent, immutable_end;
    int steps = 0;
    bool reuse_workspace = true;
    bool batch_pairs = true;
    int krylov_cap = 12;
    // The normal solver follows the Python reference, including dynamic
    // growth, breakdown and successive-approximation allclose. The capped
    // compatibility entry point also grows dynamically (its former cap is a
    // growth quantum), with the old explicitly selected tolerance settings.
    bool python_lanczos = true;
    int krylov_block_size = 50;
    double krylov_rtol = 1e-8, krylov_atol = 1e-10;
    int svd_workers = 1;
    std::shared_ptr<TtnsSvdPool> svd_pool;
    TtnsWorkspace workspace;
    TtnsEngine(std::vector<Tensor>, size_t nsites, size_t nregisters, size_t persistent,
               std::vector<TtnsInstruction>);
    void step(double dt);
    std::vector<Tensor> export_sites() const;
    Tensor observe(size_t count, const std::vector<TtnsInstruction> &, size_t output) const;
    Tensor root_populations(size_t nset) const;
};
struct TtnsDeviceExecutor;
struct ShardedTtnsEngine {
    std::vector<std::shared_ptr<Context>> contexts;
    std::shared_ptr<Context> host_context;
    std::vector<Tensor> registers;
    std::vector<TtnsInstruction> program;
    std::vector<int> owners,placement,last_use,peer_access;
    std::vector<uint64_t> generations;
    struct Remote { uint64_t generation=0; Tensor value; };
    std::vector<std::map<int,Remote>> remote;
    std::vector<TtnsWorkspace> workspaces;
    std::vector<std::shared_ptr<TtnsSvdPool>> svd_pools;
    std::vector<std::array<int,4>> trace;
    size_t nsites,persistent,immutable_end;
    int steps=0,krylov_cap=50,krylov_block_size=50,svd_workers=4;
    bool reuse_workspace=true,batch_pairs=true,python_lanczos=true;
    double krylov_rtol=1e-8,krylov_atol=1e-10;
    mutable std::recursive_mutex mutex;
    std::unique_ptr<TtnsDeviceExecutor> executor;
    ShardedTtnsEngine(std::vector<Tensor>,size_t,size_t,size_t,std::vector<TtnsInstruction>,
                     std::vector<std::shared_ptr<Context>>,std::vector<int>,std::vector<int>);
    ~ShardedTtnsEngine();
    Tensor on(int reg,int rank);
    void publish(int reg,Tensor);
    void fence() const;
    void step(double);
    std::vector<Tensor> export_sites() const;
    Tensor root_populations(size_t) const;
};
#ifdef RENO_MPI_ENGINE
// Owned registers stay on the host; compute tensors last one local solve.
std::pair<int,int> mpi_initialize();
void mpi_finalize();
void mpi_agree_error(std::string);
std::string mpi_broadcast_string(std::string);
struct MpiHostTtnsEngine {
    MPI_Comm comm=MPI_COMM_NULL;
    int rank=0,size=1,steps=0,svd_workers=1;
    double krylov_rtol=1e-8,krylov_atol=1e-10;
    bool batch_pairs=true;
    bool cache_environments=false,environment_valid=false,transactional=true,normalize_roots=false,failed=false;
    size_t persistent_env_end=0;
    int basis_chunk_size=0;
    double hamiltonian_shift=0;
    std::shared_ptr<Context> host_context,compute_context;
    std::vector<Tensor> registers;
    std::vector<Shape> shapes;
    std::vector<int> owners,placement,last_use;
    std::vector<TtnsInstruction> program;
    std::vector<std::array<int,4>> trace;
    size_t nsites,immutable_end,halo_sent_bytes=0,halo_received_bytes=0;
    size_t basis_peak_bytes=0,local_vector_peak_bytes=0,staged_constants_peak_bytes=0;
    std::string pending_error;
    TtnsWorkspace workspace;
    std::shared_ptr<TtnsSvdPool> svd_pool;
    mutable std::recursive_mutex mutex;
    MpiHostTtnsEngine(std::vector<Tensor>,Shape,std::vector<Shape>,size_t,size_t,
                     std::vector<TtnsInstruction>,std::vector<int>,std::vector<int>,
                     std::shared_ptr<Context>,std::shared_ptr<Context>);
    ~MpiHostTtnsEngine();
    void checked(const std::function<void()> &);
    Tensor fetch(int,int);
    void publish(int,Tensor);
    void coupled(const TtnsInstruction&,double);
    void step(double);
    Tensor populations();
    std::vector<Tensor> export_sites();
    std::vector<std::pair<int,Tensor>> export_owned_sites() const;
    Tensor export_owned_site(size_t) const;
};
#endif
} // namespace reno
