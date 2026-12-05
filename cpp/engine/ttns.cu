#include "ttns.hpp"
#include <algorithm>
#include <climits>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace reno {
extern "C" {
void dstev_(const char *, const int *, double *, double *, double *, const int *, double *, int *);
void zgesdd_(const char *, const int *, const int *, Complex *, const int *, double *, Complex *,
             const int *, Complex *, const int *, Complex *, const int *, double *, int *, int *);
}

__global__ void weight_rows_kernel(cuDoubleComplex *out, const cuDoubleComplex *v,
                                   const double *s, size_t n, int cols) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += size_t(blockDim.x) * gridDim.x) {
        double value = s[i / cols];
        out[i] = make_cuDoubleComplex(value * v[i].x, value * v[i].y);
    }
}

static Tensor scratch(Tensor &buffer, const std::shared_ptr<Context> &c, size_t n, DType dtype) {
    if (!buffer.storage || buffer.size()<n) buffer=Tensor(c,{int64_t(n)},dtype);
    auto view=buffer;
    view.shape={int64_t(n)};
    view.strides={1};
    return view;
}
static std::pair<Tensor, Tensor> svd_split_impl(const Tensor &input, TtnsWorkspace *workspace) {
    if (input.dtype != DType::c128 || input.shape.size() != 2 || !input.size())
        throw std::invalid_argument("TTNS SVD requires a nonempty complex128 matrix");
    if (input.shape[0] > INT_MAX || input.shape[1] > INT_MAX)
        throw std::overflow_error("TTNS SVD exceeds LAPACK dimensions");
    auto c = input.context();
    std::lock_guard<std::recursive_mutex> lock(c->mutex);
    const int rows = int(input.shape[0]), cols = int(input.shape[1]), k = std::min(rows, cols);
    if (c->device >= 0) {
        DeviceGuard guard(c->device);
        // Match CuPy 12.3's two-dimensional svd(full_matrices=False):
        // gesvd with jobu=O, jobvt=S, transposing wide/tall inputs as CuPy does.
        const bool tall = rows > cols;
        int m = std::max(rows, cols), n = k, lwork = 0;
        auto x = tall ? input.transpose({1, 0}).clone() : input.clone();
        Tensor vt(c, {k, k}, DType::c128);
        auto key=std::make_pair(m,n);
        if(workspace && workspace->svd_sizes.count(key)) lwork=workspace->svd_sizes.at(key);
        else {
            check(cusolverDnZgesvd_bufferSize(c->solver, m, n, &lwork), "TTNS SVD workspace");
            if(workspace) workspace->svd_sizes[key]=lwork;
        }
        Tensor s=workspace?scratch(workspace->svd_s,c,k,DType::f64):Tensor(c,{k},DType::f64);
        Tensor work=workspace?scratch(workspace->svd_work,c,lwork,DType::c128):Tensor(c,{lwork},DType::c128);
        std::unique_ptr<Storage> temporary_info;
        if(workspace) {
            if(!workspace->svd_info) workspace->svd_info=std::make_unique<Storage>(c,sizeof(int));
        } else temporary_info=std::make_unique<Storage>(c,sizeof(int));
        void *info=workspace?workspace->svd_info->pointer:temporary_info->pointer;
        check(cusolverDnZgesvd(c->solver, 'O', 'S', m, n,
                              static_cast<cuDoubleComplex *>(x.data()), m,
                              static_cast<double *>(s.data()),
                              static_cast<cuDoubleComplex *>(x.data()), m,
                              static_cast<cuDoubleComplex *>(vt.data()), n,
                              static_cast<cuDoubleComplex *>(work.data()), lwork, nullptr,
                              static_cast<int *>(info)), "TTNS gesvd");
        int status = 0;
        check(cudaMemcpyAsync(&status, info, sizeof(int), cudaMemcpyDeviceToHost, c->stream),
              "TTNS SVD info");
        c->d2h_bytes += sizeof(int);
        c->synchronize();
        if (status)
            throw std::runtime_error("TTNS gesvd failed: " + std::to_string(status));
        auto u = tall ? x.transpose({1, 0}) : vt;
        auto vh = tall ? vt.transpose({1, 0}).packed() : x;
        Tensor r(c, {k, cols}, DType::c128);
        weight_rows_kernel<<<std::min<size_t>(65535, (r.size()+255)/256), 256, 0, c->stream>>>(
            static_cast<cuDoubleComplex *>(r.data()), static_cast<const cuDoubleComplex *>(vh.data()),
            static_cast<const double *>(s.data()), r.size(), cols);
        check(cudaGetLastError(), "TTNS singular-value multiplication");
        return {u, r};
    }
    // NumPy's CPU thin SVD uses gesdd. Keep this separate from QR/RQ.
    auto host = input.packed();
    std::vector<Complex> row(host.size()), a(host.size()), u(size_t(rows)*k), vt(size_t(k)*cols);
    host.copy_to_host(row.data());
    for (int i=0;i<rows;++i) for (int j=0;j<cols;++j) a[i+j*rows]=row[i*cols+j];
    std::vector<double> s(k), rwork(std::max<size_t>(1, size_t(k)*(10*size_t(k)+4*size_t(std::max(rows,cols))+16)));
    std::vector<int> iwork(8*k);
    int lwork=-1, status=0;
    Complex query;
    zgesdd_("S", &rows, &cols, a.data(), &rows, s.data(), u.data(), &rows, vt.data(), &k,
            &query, &lwork, rwork.data(), iwork.data(), &status);
    if (status) throw std::runtime_error("TTNS gesdd workspace failed");
    lwork=std::max(1,int(query.real()));
    std::vector<Complex> work(lwork);
    zgesdd_("S", &rows, &cols, a.data(), &rows, s.data(), u.data(), &rows, vt.data(), &k,
            work.data(), &lwork, rwork.data(), iwork.data(), &status);
    if (status) throw std::runtime_error("TTNS gesdd failed");
    std::vector<Complex> ur(size_t(rows)*k), rr(size_t(k)*cols);
    for(int i=0;i<rows;++i) for(int j=0;j<k;++j) ur[i*k+j]=u[i+j*rows];
    for(int i=0;i<k;++i) for(int j=0;j<cols;++j) rr[i*cols+j]=s[i]*vt[i+j*k];
    Tensor out_u(c,{rows,k},DType::c128), out_r(c,{k,cols},DType::c128);
    out_u.copy_from_host(ur.data()); out_r.copy_from_host(rr.data());
    return {out_u,out_r};
}
std::pair<Tensor, Tensor> svd_split(const Tensor &input) { return svd_split_impl(input,nullptr); }

// The same projected exponential and residual criterion as lattice5's matched.cpp.
// No restart, reorthogonalization, rank truncation or tolerance adjustment.
static KrylovResult matched_krylov_impl(const Operator &op, const Tensor &input, double tau,
                           double rtol, double atol, int cap, TtnsWorkspace *workspace) {
    if (input.dtype != DType::c128 || !input.size() || input.size() > INT_MAX ||
        !std::isfinite(tau) || !(rtol>0) || !(atol>=0) || cap<1)
        throw std::invalid_argument("invalid matched TTNS Lanczos input");
    const int n=int(input.size()), limit=std::min(n,cap);
    auto x=input.packed();
    double norm=x.norm();
    if (!(norm>0) || !std::isfinite(norm)) throw std::invalid_argument("zero/nonfinite TTNS norm");
    auto basis_vector=[&](int j, const Tensor &source, double scale) {
        if(!workspace) return source.scaled(scale);
        if(workspace->basis.size()<=size_t(j)) workspace->basis.resize(j+1);
        auto out=scratch(workspace->basis[j],input.context(),n,DType::c128).reshape(x.shape);
        assign_scaled(out,source,scale);
        return out;
    };
    std::vector<Tensor> q{ basis_vector(0,x,1.0/norm) };
    std::vector<double> alpha(limit), beta(limit);
    for (int j=0;j<limit;++j) {
        auto w=op.apply(q[j]).packed();
        alpha[j]=q[j].dot(w).real();
        w.axpy(-alpha[j],q[j]);
        if (j) w.axpy(-beta[j-1],q[j-1]);
        beta[j]=w.norm();
        int m=j+1, info=0;
        std::vector<double> eig(alpha.begin(),alpha.begin()+m), off(std::max(1,m-1)),
                            vec(size_t(m)*m), work(std::max(1,2*m));
        std::copy_n(beta.begin(),m-1,off.begin());
        dstev_("V",&m,eig.data(),off.data(),vec.data(),&m,work.data(),&info);
        if(info) throw std::runtime_error("TTNS dstev failed");
        std::vector<Complex> y(m);
        for(int row=0;row<m;++row) {
            Complex sum{};
            for(int k=0;k<m;++k)
                sum+=vec[k*m+row]*vec[k*m]*std::exp(Complex(0,tau*eig[k]));
            y[row]=norm*sum;
        }
        const double residual=std::abs(tau)*beta[j]*std::abs(y[j]);
        const double breakdown=64*std::numeric_limits<double>::epsilon()*
            std::max({1.0,std::abs(alpha[j]),j ? beta[j-1] : 0.0});
        if(!std::isfinite(residual)) throw std::runtime_error("nonfinite TTNS Lanczos residual");
        if (beta[j]<=breakdown || m==n || residual<=atol+rtol*norm) {
            auto result=q[0].scaled(y[0]);
            for(int k=1;k<m;++k) result.axpy(y[k],q[k]);
            return {result,m};
        }
        if(m==limit) throw std::runtime_error("matched TTNS Lanczos did not converge");
        q.push_back(basis_vector(j+1,w,1.0/beta[j]));
    }
    throw std::runtime_error("unreachable TTNS Lanczos limit");
}
KrylovResult matched_krylov(const Operator &op, const Tensor &input, double tau,
                           double rtol, double atol, int cap) {
    return matched_krylov_impl(op,input,tau,rtol,atol,cap,nullptr);
}

static Tensor binary(const Tensor &a, const Tensor &b, const ReferenceStep &s) {
    return contract(a,b,s.left_axes,s.right_axes).transpose(s.permutation);
}
static Tensor execute_plan(std::vector<Tensor> values, const std::vector<ReferenceStep> &plan) {
    for(const auto &s:plan) {
        if(s.left<0 || s.right<0 || s.left==s.right ||
           size_t(std::max(s.left,s.right))>=values.size()) throw std::invalid_argument("TTNS plan index");
        auto out=binary(values[s.left],values[s.right],s);
        values.erase(values.begin()+std::max(s.left,s.right));
        values.erase(values.begin()+std::min(s.left,s.right));
        values.push_back(out);
    }
    if(values.size()!=1) throw std::invalid_argument("incomplete TTNS plan");
    return values[0];
}
// Fold constant-only subgraphs once per local solve, keeping all arrays on device.
struct TtnsLocalOperator : Operator {
    struct Value { Tensor constant; int dynamic=-1; };
    struct Op { Value a,b; ReferenceStep plan; };
    std::vector<Op> operations;
    Shape shape;
    static void prepare_constant(Value &v, const Shape &axes, bool left) {
        if(v.dynamic>=0 || !v.constant.context()->strided_gemm) return;
        Shape free;
        for(size_t i=0;i<v.constant.shape.size();++i)
            if(std::find(axes.begin(),axes.end(),int64_t(i))==axes.end()) free.push_back(i);
        Shape order=left?free:axes, other=left?axes:free;
        order.insert(order.end(),other.begin(),other.end());
        auto view=v.constant.transpose(order);
        Shape opposite=other;
        opposite.insert(opposite.end(),order.begin(),order.begin()+(left?free.size():axes.size()));
        if(view.contiguous() || v.constant.transpose(opposite).contiguous()) return;
        Shape inverse(order.size());
        for(size_t i=0;i<order.size();++i) inverse[order[i]]=i;
        // Constants do not change during a local Lanczos solve. Retain their
        // useful layout once, rather than repacking them for every matvec.
        v.constant=view.packed().transpose(inverse);
    }
    TtnsLocalOperator(std::vector<Tensor> inputs, const std::vector<ReferenceStep> &plan)
        : shape(inputs.back().shape) {
        std::vector<Value> values;
        for(size_t i=0;i<inputs.size();++i) values.push_back({inputs[i],int(i+1==inputs.size()?0:-1)});
        for(const auto &s:plan) {
            auto a=values.at(s.left), b=values.at(s.right);
            Value out;
            if(a.dynamic<0 && b.dynamic<0) out.constant=binary(a.constant,b.constant,s);
            else {
                prepare_constant(a,s.left_axes,true);
                prepare_constant(b,s.right_axes,false);
                operations.push_back({a,b,s}); out.dynamic=int(operations.size());
            }
            values.erase(values.begin()+std::max(s.left,s.right));
            values.erase(values.begin()+std::min(s.left,s.right)); values.push_back(out);
        }
        if(values.size()!=1 || operations.empty() || values[0].dynamic!=int(operations.size()))
            throw std::invalid_argument("invalid TTNS local operator plan");
    }
    Tensor apply(const Tensor &x) const override {
        std::vector<Tensor> values(operations.size()+1); values[0]=x.reshape(shape);
        for(size_t i=0;i<operations.size();++i) {
            const auto &op=operations[i];
            const auto &a=op.a.dynamic<0?op.a.constant:values[op.a.dynamic];
            const auto &b=op.b.dynamic<0?op.b.constant:values[op.b.dynamic];
            values[i+1]=binary(a,b,op.plan);
            if(op.a.dynamic>=0) values[op.a.dynamic]=Tensor();
            if(op.b.dynamic>=0) values[op.b.dynamic]=Tensor();
        }
        return values.back().packed();
    }
};

TtnsEngine::TtnsEngine(std::vector<Tensor> initial, size_t nodes, size_t count, size_t keep,
                       std::vector<TtnsInstruction> instructions)
    : registers(count), program(std::move(instructions)), last_use(count,-1), nsites(nodes), persistent(keep), immutable_end(initial.size()) {
    if(!nodes || initial.size()<nodes || initial.size()>keep || keep>count)
        throw std::invalid_argument("invalid TTNS registers");
    context=initial[0].context();
    for(size_t i=0;i<initial.size();++i) {
        if(initial[i].context()!=context || initial[i].dtype!=DType::c128)
            throw std::invalid_argument("TTNS tensors must share a complex128 context");
        registers[i]=initial[i];
    }
    for(size_t pc=0;pc<program.size();++pc) {
        const auto &op=program[pc];
        if(op.kind!="conjugate" && op.kind!="transform" && op.kind!="contract" &&
           op.kind!="svd" && op.kind!="evolve") throw std::invalid_argument("unknown TTNS instruction");
        if(op.inputs.empty() || op.outputs.size()!=(op.kind=="svd"?2:1))
            throw std::invalid_argument("invalid TTNS instruction arity");
        for(auto id:op.inputs) {
            if(id<0 || size_t(id)>=count) throw std::invalid_argument("TTNS input register");
            last_use[id]=int(pc);
        }
        for(auto id:op.outputs) if(id<0 || size_t(id)>=count)
            throw std::invalid_argument("TTNS output register");
        for(auto id:op.outputs) if(size_t(id)>=nsites && size_t(id)<immutable_end)
            throw std::invalid_argument("TTNS program cannot overwrite an operator or root environment");
    }
}
void TtnsEngine::step(double dt) {
    std::lock_guard<std::recursive_mutex> lock(context->mutex);
    if(!std::isfinite(dt) || dt==0) throw std::invalid_argument("invalid TTNS timestep");
    // Environments are derived and rebuilt at the start of every step. Only
    // wavefunction sites need a transactional backup; no tensor is modified
    // in-place by the program. Do not retain a second full set of environments.
    std::vector<Tensor> backup(registers.begin(),registers.begin()+nsites);
    const size_t trace_start=trace.size();
    try {
        for(size_t pc=0;pc<program.size();++pc) {
            const auto &op=program[pc];
            std::vector<Tensor> inputs;
            for(auto id:op.inputs) {
                if(!registers[id].storage) throw std::runtime_error("uninitialized TTNS register");
                inputs.push_back(registers[id]);
            }
            Tensor value;
            if(op.kind=="conjugate") value=inputs[0].conjugate();
            else if(op.kind=="transform") {
                value=op.permutation.empty()?inputs[0]:inputs[0].transpose(op.permutation);
                if(!op.shape.empty()) value=value.reshape(op.shape);
            } else if(op.kind=="contract") value=execute_plan(inputs,op.plan);
            else if(op.kind=="svd") {
                auto result=svd_split_impl(inputs[0],reuse_workspace?&workspace:nullptr);
                registers[op.outputs[0]]=result.first;
                registers[op.outputs[1]]=result.second;
            } else {
                TtnsLocalOperator local(inputs,op.plan);
                auto result=matched_krylov_impl(local,inputs.back(),-op.sign*dt/2,1e-10,1e-12,12,
                                                reuse_workspace?&workspace:nullptr);
                value=result.value;
                trace.push_back({op.node,int(inputs.back().size()),result.iterations,op.sign});
            }
            if(op.kind!="svd") registers[op.outputs[0]]=value;
            for(auto id:op.inputs) if(size_t(id)>=immutable_end && last_use[id]==int(pc)) registers[id]=Tensor();
        }
        context->synchronize();
        for(size_t i=immutable_end;i<registers.size();++i) registers[i]=Tensor();
        ++steps;
    } catch(...) {
        for(size_t i=0;i<nsites;++i) registers[i]=backup[i];
        for(size_t i=immutable_end;i<registers.size();++i) registers[i]=Tensor();
        trace.resize(trace_start);
        throw;
    }
}
std::vector<Tensor> TtnsEngine::export_sites() const {
    std::lock_guard<std::recursive_mutex> lock(context->mutex);
    std::vector<Tensor> result;
    for(size_t i=0;i<nsites;++i) result.push_back(registers[i].clone());
    return result;
}
Tensor TtnsEngine::observe(size_t count, const std::vector<TtnsInstruction> &ops, size_t output) const {
    std::lock_guard<std::recursive_mutex> lock(context->mutex);
    if(count<=nsites || output>=count) throw std::invalid_argument("observation registers");
    std::vector<Tensor> values(count);
    for(size_t i=0;i<nsites;++i) values[i]=registers[i];
    // Root parent bond is dimension one; use the immutable identity already on device.
    values[nsites]=registers[2*nsites].reshape({1,1});
    for(const auto &op:ops) {
        if(op.outputs.size()!=1 || op.outputs[0]<int64_t(nsites+1) || size_t(op.outputs[0])>=count)
            throw std::invalid_argument("observation output");
        std::vector<Tensor> inputs;
        for(auto id:op.inputs) {
            if(id<0 || size_t(id)>=count || !values[id].storage) throw std::invalid_argument("observation input");
            inputs.push_back(values[id]);
        }
        if(op.kind=="conjugate" && inputs.size()==1) values[op.outputs[0]]=inputs[0].conjugate();
        else if(op.kind=="contract") values[op.outputs[0]]=execute_plan(inputs,op.plan);
        else throw std::invalid_argument("invalid observation operation");
    }
    if(!values[output].storage) throw std::invalid_argument("missing observation result");
    return values[output];
}
} // namespace reno
