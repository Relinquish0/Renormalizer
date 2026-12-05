// Optional, benchmark-scoped memory policy for smaller GPUs. All arithmetic,
// dimensions and pointers remain unchanged; the driver can migrate managed
// pages between device and host. This is not the resident A100 benchmark.
#include <cuda_runtime_api.h>
#include <atomic>
#include <cstdlib>
#include <dlfcn.h>

static std::atomic<unsigned long long> allocations{0},bytes_requested{0},failures{0};
extern "C" cudaError_t cudaMalloc(void **pointer,size_t bytes) {
    const char *mode=std::getenv("AMTTN_MANAGED_ALLOC");
    if(mode && mode[0]=='1') {
        auto status=cudaMallocManaged(pointer,bytes,cudaMemAttachGlobal);
        if(status==cudaSuccess) {++allocations;bytes_requested+=bytes;} else ++failures;
        return status;
    }
    using Native=cudaError_t(*)(void**,size_t);
    static auto native=reinterpret_cast<Native>(dlsym(RTLD_NEXT,"cudaMalloc"));
    return native?native(pointer,bytes):cudaErrorNotSupported;
}
extern "C" unsigned long long amttn_managed_allocations(){return allocations.load();}
extern "C" unsigned long long amttn_managed_bytes_requested(){return bytes_requested.load();}
extern "C" unsigned long long amttn_managed_failures(){return failures.load();}
