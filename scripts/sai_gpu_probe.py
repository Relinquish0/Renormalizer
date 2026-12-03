"""Validate the isolated SAI runtime on an allocated GPU."""
import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import platform
import sys
import renormalizer
from renormalizer.mps.backend import USE_GPU, xp
import numpy as np

p=argparse.ArgumentParser(); p.add_argument('--output',type=Path,required=True); args=p.parse_args()
assert USE_GPU, 'GPU backend unavailable; do not benchmark CPU fallback as GPU'
with xp.cuda.Device(0):
    a=xp.asarray(np.arange(16.,dtype=np.float64).reshape(4,4))
    out=xp.asnumpy(a@a.T)
    np.testing.assert_allclose(out,np.arange(16.).reshape(4,4)@np.arange(16.).reshape(4,4).T)
    xp.cuda.get_current_stream().synchronize()
    props=xp.cuda.runtime.getDeviceProperties(0)
    buf=io.StringIO()
    with contextlib.redirect_stdout(buf): xp.show_config()
    info={'hostname':platform.node(),'python':sys.executable,'prefix':sys.prefix,
          'module':renormalizer.__file__,'cupy':xp.__version__,'numpy':np.__version__,
          'visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),'job':os.environ.get('SLURM_JOB_ID'),
          'device_name':props['name'].decode() if isinstance(props['name'],bytes) else props['name'],
          'total_memory':int(props['totalGlobalMem']),'cupy_config':buf.getvalue(),'gemm_check':'passed'}
args.output.parent.mkdir(parents=True,exist_ok=True)
args.output.write_text(json.dumps(info,indent=2))
print(json.dumps(info,indent=2))
