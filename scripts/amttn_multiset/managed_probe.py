"""Verify the opt-in allocation policy before attempting an oversized case."""
import renormalizer
import ctypes,json,os
from pathlib import Path
import numpy as np
import cupy as cp
import model
from renormalizer._core.engine import require

assert os.environ['AMTTN_MANAGED_ALLOC']=='1'
root=Path(__file__).resolve().parent
api=ctypes.CDLL(None)
def counters():
    out={}
    for name in ['allocations','bytes_requested','failures']:
        fn=getattr(api,'amttn_managed_'+name);fn.restype=ctypes.c_ulonglong
        out[name]=int(fn())
    return out
props=cp.cuda.runtime.getDeviceProperties(0)
assert props['managedMemory'] and props['concurrentManagedAccess']
pool=cp.cuda.MemoryPool(cp.cuda.malloc_managed);cp.cuda.set_allocator(pool.malloc)
array=cp.ones(32,dtype=cp.complex128)
def attributes(pointer):
    value=cp.cuda.runtime.pointerGetAttributes(pointer)
    if isinstance(value,dict):return value
    return {key:int(getattr(value,key)) for key in ['device','devicePointer','hostPointer','type','memoryType','isManaged']
            if hasattr(value,key)}
cupy_attributes=attributes(array.data.ptr)
engine=require();context=engine.Context(0)
before=counters()
tensor=engine.Tensor.from_numpy(np.ones(32,dtype=np.complex128),context)
context.synchronize()
core_attributes=attributes(tensor.__cuda_array_interface__['data'][0])
after_core=counters();assert after_core['allocations']>before['allocations']
for attributes in [cupy_attributes,core_attributes]:
    assert attributes.get('type',attributes.get('memoryType'))==3 or attributes.get('isManaged')==1,attributes
initial=root/'initial-n4-d2-chi4'
state,operator,sweep=model.build_pyttn(initial,model.load_spec(initial))
cp.cuda.runtime.deviceSynchronize();after_pyttn=counters()
assert after_pyttn['allocations']>after_core['allocations']
assert after_pyttn['failures']==0
report=dict(passed=True,gpu=props['name'].decode(),managedMemory=props['managedMemory'],
            concurrentManagedAccess=props['concurrentManagedAccess'],cupy=cupy_attributes,
            core=core_attributes,before=before,after_core=after_core,after_pyttn=after_pyttn)
(root/('managed-probe-'+os.environ['SLURM_JOB_ID']+'.json')).write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
