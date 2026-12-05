"""Capture one warmed native step, separately from accepted benchmark timings."""
import ctypes
import inspect
import json
from pathlib import Path
import sys
import time
import numpy as np
import cupy as cp

root = Path('/home/225010024/renormalizer-cpp-audit/ttns-workspace-20261205')
ref = Path('/home/225010024/renormalizer-cpp-audit/lattice5-matched-20261203')
sys.path.insert(0, str(ref))
import benchmark_lattice5 as model
import run as matched
from renormalizer._core.ttns import NativeTtns
model.CHI = int(sys.argv[1])
matched.install()
initial = ref.parent/'lattice5-rank20-20261203'/('initial-singleset-%d.npz' % model.CHI)
getter = []
step, _, _ = model.build_reno(False, True, initial, getter.append)
operator = inspect.getclosurevars(step).nonlocals['op']
native = NativeTtns.from_python(getter[0](), operator, 0, policy='matched-svd-v1', cache_bytes=8*1024**3, reuse_workspace=sys.argv[2]=='optimized', strided_gemm=sys.argv[2]=='optimized')
native.step(model.DT)
cp.cuda.runtime.deviceSynchronize()
cudart = ctypes.CDLL('libcudart.so.12')
assert cudart.cudaProfilerStart() == 0
cp.cuda.nvtx.RangePush('native-ttns-step-2')
start = time.perf_counter()
native.step(model.DT)
cp.cuda.runtime.deviceSynchronize()
elapsed = time.perf_counter()-start
cp.cuda.nvtx.RangePop()
assert cudart.cudaProfilerStop() == 0
print(json.dumps(dict(seconds=elapsed, context=native.context.stats)), flush=True)
