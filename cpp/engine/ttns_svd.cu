#include "ttns.hpp"
#include <algorithm>
#include <climits>
#include <condition_variable>
#include <exception>
#include <functional>
#include <thread>

namespace reno {
// Independent component decompositions retain the existing gesvd arithmetic.
// Launcher threads inherit the caller's CPU affinity; each has its own CUDA
// handle and stream. Tensor allocation and register publication stay on the
// calling thread, which owns the Context mutex for the complete sweep.
struct TtnsSvdPool {
    struct Lane {
        std::shared_ptr<Context> context;
        cudaStream_t stream=nullptr;
        cusolverDnHandle_t solver=nullptr;
        cudaEvent_t completed=nullptr;
        Tensor work;
        explicit Lane(std::shared_ptr<Context> c):context(c) {
            DeviceGuard guard(c->device);
            check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"SVD lane stream");
            try {check(cusolverDnCreate(&solver),"SVD lane solver");
                 check(cusolverDnSetStream(solver,stream),"SVD lane solver stream");
                 check(cudaEventCreateWithFlags(&completed,cudaEventDisableTiming|cudaEventBlockingSync),"SVD lane completion event");}
            catch(...) {if(solver)cusolverDnDestroy(solver);cudaStreamDestroy(stream);throw;}
        }
        ~Lane() {
            int old=-1;cudaGetDevice(&old);cudaSetDevice(context->device);
            if(solver)cusolverDnDestroy(solver);if(stream)cudaStreamDestroy(stream);
            if(completed)cudaEventDestroy(completed);
            if(old>=0)cudaSetDevice(old);
        }
    };
    std::shared_ptr<Context> context;
    std::vector<std::unique_ptr<Lane>> lanes;
    std::vector<std::thread> threads;
    std::mutex mutex;
    std::condition_variable ready,done;
    std::function<void(size_t)> task;
    std::exception_ptr failure;
    uint64_t generation=0;
    size_t finished=0;
    bool stop=false;
    cudaEvent_t inputs_ready=nullptr;
    int *host_status=nullptr;
    size_t status_capacity=0;
    explicit TtnsSvdPool(std::shared_ptr<Context> c,size_t count):context(c) {
        DeviceGuard guard(c->device);
        for(size_t i=0;i<count;++i)lanes.push_back(std::make_unique<Lane>(c));
        check(cudaEventCreateWithFlags(&inputs_ready,cudaEventDisableTiming),"SVD input event");
        try {
            for(size_t i=0;i<count;++i)threads.emplace_back([this,i] {
                uint64_t seen=0;
                for(;;) {
                    std::function<void(size_t)> run;
                    {std::unique_lock<std::mutex> lock(mutex);
                     ready.wait(lock,[&]{return stop || generation!=seen;});
                     if(stop)return;seen=generation;run=task;}
                    try {run(i);}
                    catch(...) {std::lock_guard<std::mutex> lock(mutex);if(!failure)failure=std::current_exception();}
                    {std::lock_guard<std::mutex> lock(mutex);++finished;if(finished==lanes.size())done.notify_one();}
                }
            });
        } catch(...) {
            {std::lock_guard<std::mutex> lock(mutex);stop=true;}ready.notify_all();
            for(auto &thread:threads)thread.join();cudaEventDestroy(inputs_ready);throw;
        }
    }
    ~TtnsSvdPool() {
        {std::lock_guard<std::mutex> lock(mutex);stop=true;}ready.notify_all();
        for(auto &thread:threads)thread.join();
        int old=-1;cudaGetDevice(&old);cudaSetDevice(context->device);
        if(inputs_ready)cudaEventDestroy(inputs_ready);if(old>=0)cudaSetDevice(old);
        if(host_status)cudaFreeHost(host_status);
    }
    void execute(std::function<void(size_t)> fn) {
        {std::lock_guard<std::mutex> lock(mutex);task=std::move(fn);failure=nullptr;finished=0;++generation;}
        ready.notify_all();
        {std::unique_lock<std::mutex> lock(mutex);done.wait(lock,[&]{return finished==lanes.size();});}
        if(failure) {
            DeviceGuard guard(context->device);
            for(auto &lane:lanes)cudaStreamSynchronize(lane->stream);
            std::rethrow_exception(failure);
        }
    }
};

__global__ static void svd_many_weight_rows(cuDoubleComplex *out,const cuDoubleComplex *v,
                                           const double *s,size_t count,int columns) {
    for(size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<count;i+=size_t(blockDim.x)*gridDim.x) {
        double value=s[i/columns];out[i]=make_cuDoubleComplex(value*v[i].x,value*v[i].y);
    }
}

std::vector<std::pair<Tensor,Tensor>> svd_split_many(const std::vector<Tensor> &input,
    std::shared_ptr<TtnsSvdPool> &pool,int workers,TtnsWorkspace *workspace) {
    if(input.empty())throw std::invalid_argument("empty Multiset SVD batch");
    auto c=input[0].context();
    if(c->device<0 || workers<=1 || input.size()==1 || !workspace) {
        std::vector<std::pair<Tensor,Tensor>> out;
        for(const auto &matrix:input)out.push_back(svd_split_reusing(matrix,workspace));
        return out;
    }
    std::lock_guard<std::recursive_mutex> lock(c->mutex);DeviceGuard guard(c->device);
    const auto shape=input[0].shape;
    if(shape.size()!=2 || input[0].dtype!=DType::c128 || !input[0].size() || shape[0]>INT_MAX || shape[1]>INT_MAX)
        throw std::invalid_argument("Multiset SVD matrix shape/dtype");
    for(const auto &matrix:input)if(matrix.shape!=shape || matrix.dtype!=DType::c128 || matrix.context()!=c)
        throw std::invalid_argument("heterogeneous Multiset SVD batch");
    int rows=int(shape[0]),cols=int(shape[1]),k=std::min(rows,cols),m=std::max(rows,cols),n=k,lwork=0;
    bool tall=rows>cols;
    size_t count=input.size(),nworkers=std::min(size_t(workers),count);
    if(!pool || pool->context!=c || pool->lanes.size()!=nworkers)pool=std::make_shared<TtnsSvdPool>(c,nworkers);
    auto key=std::make_pair(m,n);
    if(workspace->svd_sizes.count(key))lwork=workspace->svd_sizes.at(key);
    else {check(cusolverDnZgesvd_bufferSize(c->solver,m,n,&lwork),"Multiset SVD workspace");workspace->svd_sizes[key]=lwork;}
    for(auto &lane:pool->lanes)if(!lane->work.storage || lane->work.size()<size_t(lwork))lane->work=Tensor(c,{lwork},DType::c128);
    std::vector<Tensor> x;
    for(const auto &matrix:input)x.push_back(tall?matrix.transpose({1,0}).clone():matrix.clone());
    Tensor vt(c,{int64_t(count),k,k},DType::c128),s(c,{int64_t(count),k},DType::f64);
    Storage info(c,count*sizeof(int));
    if(pool->status_capacity<count) {
        if(pool->host_status)check(cudaFreeHost(pool->host_status),"release SVD host status");
        pool->host_status=nullptr;pool->status_capacity=0;
        check(cudaMallocHost(reinterpret_cast<void**>(&pool->host_status),count*sizeof(int)),"SVD pinned status");
        pool->status_capacity=count;
    }
    check(cudaEventRecord(pool->inputs_ready,c->stream),"record Multiset SVD inputs");
    pool->execute([&](size_t worker) {
        DeviceGuard guard(c->device);auto &lane=*pool->lanes[worker];
        check(cudaStreamWaitEvent(lane.stream,pool->inputs_ready,0),"wait Multiset SVD inputs");
        for(size_t i=worker;i<count;i+=nworkers) {
            auto *matrix=static_cast<cuDoubleComplex*>(x[i].data());
            check(cusolverDnZgesvd(lane.solver,'O','S',m,n,matrix,m,
                  static_cast<double*>(s.data())+i*k,matrix,m,
                  static_cast<cuDoubleComplex*>(vt.data())+i*size_t(k)*k,n,
                  static_cast<cuDoubleComplex*>(lane.work.data()),lwork,nullptr,
                  static_cast<int*>(info.pointer)+i),"Multiset gesvd");
            check(cudaMemcpyAsync(pool->host_status+i,static_cast<int*>(info.pointer)+i,sizeof(int),
                  cudaMemcpyDeviceToHost,lane.stream),"Multiset SVD info");
            check(cudaEventRecord(lane.completed,lane.stream),"record Multiset SVD completion");
            check(cudaEventSynchronize(lane.completed),"Multiset SVD lane completion");
        }
    });
    c->d2h_bytes+=count*sizeof(int);
    for(size_t i=0;i<count;++i)if(pool->host_status[i])throw std::runtime_error("Multiset gesvd failed: "+std::to_string(pool->host_status[i]));
    std::vector<std::pair<Tensor,Tensor>> outputs;
    for(size_t i=0;i<count;++i) {
        auto v=vt;v.offset+=i*size_t(k)*k;v.shape={k,k};v.strides={k,1};
        auto u=tall?x[i].transpose({1,0}):v;
        auto vh=tall?v.transpose({1,0}).packed():x[i];
        Tensor r(c,{k,cols},DType::c128);
        svd_many_weight_rows<<<std::min<size_t>(65535,(r.size()+255)/256),256,0,c->stream>>>(
            static_cast<cuDoubleComplex*>(r.data()),static_cast<const cuDoubleComplex*>(vh.data()),
            static_cast<const double*>(s.data())+i*k,r.size(),cols);
        check(cudaGetLastError(),"Multiset SVD row weighting");outputs.emplace_back(u,r);
    }
    return outputs;
}
} // namespace reno
