"""Bit-exact host permutation validation and measured packing throughput."""
import argparse,json
from pathlib import Path
from time import perf_counter
import numpy as np
from mpi_loader import load
p=argparse.ArgumentParser();p.add_argument('--engine',type=Path,required=True);p.add_argument('--repo',type=Path,required=True)
args=p.parse_args();core,_=load(args.engine,args.repo);context=core.Context(-1);results=[]
rng=np.random.default_rng(992)
for dtype in [np.float32,np.float64,np.complex64,np.complex128]:
    array=np.arange(24).reshape(3,1,2,4).astype(dtype)
    if np.iscomplexobj(array):array+=.5j*array
    tensor=core.Tensor.from_numpy(array,context)
    for p in [(2,0,1,3),(3,1,0,2)]:np.testing.assert_array_equal(tensor.transpose(p).clone().to_numpy(),array.transpose(p))
for shape in [(80,80,80),(128,128,128),(64,8,64)]:
    array=rng.normal(size=shape)+1j*rng.normal(size=shape)
    source=core.Tensor.from_numpy(array,context)
    for permutation in [(1,2,0),(0,2,1),(2,1,0),(1,0,2)]:
        value=source.transpose(permutation);expected=array.transpose(permutation)
        np.testing.assert_array_equal(value.clone().to_numpy(),expected)
        start=perf_counter()
        for _ in range(10):copy=value.clone()
        elapsed=(perf_counter()-start)/10
        start=perf_counter()
        for _ in range(10):numpy_copy=np.array(expected,order='C',copy=True)
        numpy_seconds=(perf_counter()-start)/10
        results.append(dict(shape=shape,permutation=permutation,seconds=elapsed,numpy_seconds=numpy_seconds,
                            effective_gib_per_second=array.nbytes/elapsed/1024**3))
print(json.dumps(dict(passed=True,results=results),indent=2))
