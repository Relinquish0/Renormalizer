"""Measure GPU environment residency without changing TDVP or factorization."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import time
import renormalizer
import numpy as np
from renormalizer import BasisHalfSpin,Model,Mps,Mpo
from renormalizer.model.model import heisenberg_ops
from renormalizer.mps.backend import USE_GPU,xp
from renormalizer.mps.lib import Environ
from renormalizer.utils import EvolveConfig,EvolveMethod


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--output',type=Path,required=True); args=parser.parse_args()
    assert USE_GPU,'GPU backend required'
    os.environ['RENO_CONTRACTION_BACKEND']='python'; os.environ['RENO_QN_BACKEND']='python'
    os.environ['RENO_OE_PATH_CACHE']='1'
    np.random.seed(20261203)
    sync=xp.cuda.get_current_stream().synchronize
    props=xp.cuda.runtime.getDeviceProperties(0)
    result={'complete':False,'metadata':{'hostname':platform.node(),'job':os.environ.get('SLURM_JOB_ID'),
        'commit':os.environ.get('AUDIT_SOURCE_COMMIT'),'device':props['name'].decode(),
        'cupy':xp.__version__,'numpy':np.__version__,'runtime':xp.cuda.runtime.runtimeGetVersion(),
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'warmups':2,'samples':7,'steps':3,'QN':'reference Python/SciPy','timing':'wall-clock with GPU synchronization'},'cases':[]}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    for n,m in ((8,16),(12,32),(20,64)):
        model=Model([BasisHalfSpin(i) for i in range(n)],heisenberg_ops(n))
        state=Mps.random(model,0,m); op=Mpo(model)
        for method in (EvolveMethod.tdvp_ps,EvolveMethod.tdvp_ps2):
            state.evolve_config=EvolveConfig(method)
            def run():
                out=state.copy()
                for _ in range(3): out=out.evolve(op,0.01)
                return out
            outputs={}; samples={mode:[] for mode in ('host','device')}
            for mode in samples:
                os.environ['RENO_ENV_STORAGE']=mode
                for _ in range(2): outputs[mode]=run(); sync()
            ref,dev=outputs['host'],outputs['device']
            energy_diff=float(abs(dev.expectation(op)-ref.expectation(op)))
            assert energy_diff<1e-9,energy_diff
            assert list(dev.bond_dims)==list(ref.bond_dims)
            if n<=12:
                error=float(np.linalg.norm(dev.todense()-ref.todense())/np.linalg.norm(ref.todense()))
                assert error<1e-10,error
                metric='relative_dense_state_error'
            else:
                error=dev.distance(ref); assert error<1e-6,error
                metric='MPS_distance_with_roundoff_cancellation'
            for repeat in range(7):
                for mode in (('host','device') if repeat%2==0 else ('device','host')):
                    os.environ['RENO_ENV_STORAGE']=mode
                    sync(); start=time.perf_counter(); run(); sync(); samples[mode].append(time.perf_counter()-start)
            # Instrument only an EXTRA run. Count traffic through the Environ
            # cache, not total program transfers or hardware PCIe traffic.
            profiles={}
            for mode in samples:
                os.environ['RENO_ENV_STORAGE']=mode
                counts={'reads':0,'writes':0,'cache_h2d_bytes':0,'cache_d2h_bytes':0,'cache_d2d_copy_bytes':0}
                old_read,old_write=Environ.read,Environ.write
                def read(env,domain,index):
                    value=env._virtual_disk[(domain,index)]
                    counts['reads']+=1
                    counts['cache_h2d_bytes' if env.storage=='host' else 'cache_d2d_copy_bytes']+=value.nbytes
                    return old_read(env,domain,index)
                def write(env,domain,index,value):
                    counts['writes']+=1
                    if env.storage=='host' and isinstance(value,xp.ndarray): counts['cache_d2h_bytes']+=value.nbytes
                    elif env.storage=='device': counts['cache_d2d_copy_bytes' if isinstance(value,xp.ndarray) else 'cache_h2d_bytes']+=value.nbytes
                    return old_write(env,domain,index,value)
                gc.collect(); sync(); xp.get_default_memory_pool().free_all_blocks()
                try:
                    Environ.read,Environ.write=read,write
                    run(); sync()
                finally:
                    Environ.read,Environ.write=old_read,old_write
                counts['pool_used_after']=xp.get_default_memory_pool().used_bytes()
                counts['pool_reserved_after']=xp.get_default_memory_pool().total_bytes()
                profiles[mode]=counts
            assert profiles['device']['cache_h2d_bytes']==0 and profiles['device']['cache_d2h_bytes']==0,profiles
            row={'name':'mps_n{}_m{}_{}'.format(n,m,method.name),'seconds':samples,
                 'median_s':{key:statistics.median(value) for key,value in samples.items()},
                 'checks':{metric:error,'energy_difference':energy_diff,'final_bond_dims':list(map(int,dev.bond_dims))},
                 'cache_transfer_profile':profiles}
            result['cases'].append(row); args.output.write_text(json.dumps(result,indent=2))
            print(row['name'],row['median_s'],row['checks'],flush=True)
    result['complete']=True; args.output.write_text(json.dumps(result,indent=2))


if __name__=='__main__': main()
