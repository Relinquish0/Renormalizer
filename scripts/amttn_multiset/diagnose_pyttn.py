"""One unaccepted sweep for CUDA diagnostics, separate from benchmark records."""
import renormalizer
import os
from pathlib import Path
import cupy as cp
import model
from policy import library
root=Path(__file__).resolve().parent
folder=root/'initial-n25-d128-chi80'
state,operator,sweep=model.build_pyttn(folder,model.load_spec(folder))
cp.cuda.runtime.deviceSynchronize()
lib=library(root);assert lib.matched_open(os.fsencode(root/('diagnostic-'+os.environ['SLURM_JOB_ID']+'.trace')))==0
sweep.dt=model.physical_substeps(1)[0]
print('diagnostic first sweep',sweep.dt,flush=True)
sweep.step(state,operator);cp.cuda.runtime.deviceSynchronize()
print('diagnostic populations',state.set_weights(),flush=True)
assert lib.matched_close()==0
