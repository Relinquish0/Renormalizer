#include "ttns.hpp"
#include <algorithm>
#include <climits>
#include <stdexcept>

namespace reno {
static Tensor qr_buffer(Tensor &buffer,std::shared_ptr<Context> c,size_t size) {
    if(!buffer.storage || buffer.size()<size)buffer=Tensor(c,{int64_t(size)},DType::c128);
    auto out=buffer;out.shape={int64_t(size)};out.strides={1};return out;
}
__global__ static void qr_upper(cuDoubleComplex *out,const cuDoubleComplex *a,int m,int n) {
    for(size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<size_t(n)*n;i+=size_t(blockDim.x)*gridDim.x) {
        int row=i/n,col=i%n;out[i]=row<=col?a[row+size_t(col)*m]:make_cuDoubleComplex(0,0);
    }
}
std::vector<std::pair<Tensor,Tensor>> qr_split_many(const std::vector<Tensor> &inputs,TtnsWorkspace &workspace) {
    if(inputs.empty())return {};
    auto c=inputs[0].context();const auto shape=inputs[0].shape;
    if(shape.size()!=2 || shape[0]<shape[1] || !shape[1] || shape[0]>INT_MAX || shape[1]>INT_MAX)
        throw std::invalid_argument("fixed QR requires m>=n>0 within solver dimensions");
    for(const auto &x:inputs)if(x.context()!=c || x.dtype!=DType::c128 || x.shape!=shape)
        throw std::invalid_argument("heterogeneous QR batch");
    int m=shape[0],n=shape[1];std::vector<std::pair<Tensor,Tensor>> results;
    if(c->device<0) {
        Charges left(m,Charge{0}),right(n,Charge{0});
        for(const auto &x:inputs){auto q=qn_qr(x,left,right,Charge{0},true);results.emplace_back(q.u,q.v.transpose({1,0}));}
        return results;
    }
    std::lock_guard<std::recursive_mutex> lock(c->mutex);DeviceGuard guard(c->device);
    auto tau=qr_buffer(workspace.qr_tau,c,n);Storage info(c,inputs.size()*2*sizeof(int));
    auto *statuses=static_cast<int*>(info.pointer);
    int lwork=0,qwork=0;
    // Row-major n-by-m storage represents the column-major m-by-n input
    // expected by geqrf/ungqr, exactly as in CuPy's stacked reduced QR.
    auto prototype=inputs[0].transpose({1,0}).clone();
    check(cusolverDnZgeqrf_bufferSize(c->solver,m,n,static_cast<cuDoubleComplex*>(prototype.data()),m,&lwork),"QR workspace");
    check(cusolverDnZungqr_bufferSize(c->solver,m,n,n,static_cast<cuDoubleComplex*>(prototype.data()),m,
        static_cast<cuDoubleComplex*>(tau.data()),&qwork),"QR Q workspace");
    auto work=qr_buffer(workspace.qr_work,c,std::max(lwork,qwork));
    for(size_t i=0;i<inputs.size();++i) {
        auto a=i?inputs[i].transpose({1,0}).clone():prototype;
        auto *data=static_cast<cuDoubleComplex*>(a.data());
        check(cusolverDnZgeqrf(c->solver,m,n,data,m,static_cast<cuDoubleComplex*>(tau.data()),
            static_cast<cuDoubleComplex*>(work.data()),lwork,statuses+2*i),"QR factorization");
        Tensor r(c,{n,n},DType::c128);
        qr_upper<<<std::min<size_t>(65535,(size_t(n)*n+255)/256),256,0,c->stream>>>(
            static_cast<cuDoubleComplex*>(r.data()),data,m,n);
        check(cudaGetLastError(),"QR upper triangle");
        check(cusolverDnZungqr(c->solver,m,n,n,data,m,static_cast<cuDoubleComplex*>(tau.data()),
            static_cast<cuDoubleComplex*>(work.data()),qwork,statuses+2*i+1),"QR Q generation");
        results.emplace_back(a.transpose({1,0}),std::move(r));
    }
    std::vector<int> status(inputs.size()*2);
    check(cudaMemcpyAsync(status.data(),info.pointer,status.size()*sizeof(int),cudaMemcpyDeviceToHost,c->stream),"QR status");
    c->d2h_bytes+=status.size()*sizeof(int);c->synchronize();
    for(int value:status)if(value)throw std::runtime_error("QR solver info="+std::to_string(value));
    return results;
}
} // namespace reno
