"""Compare reference, cached Python plans, and native plans on identical inputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import statistics
import time
import renormalizer
import numpy as np
from renormalizer import _core, BasisHalfSpin, Model, Mpo, Mps
from renormalizer.model.model import heisenberg_ops
from renormalizer.mps.lib import contract_one_site
from renormalizer.utils import EvolveConfig, EvolveMethod
import mkl

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    assert _core.native_available(), _core.native_status()
    rng=np.random.RandomState(20261203)
    np.random.seed(20261203)
    result={'complete':False,'metadata':{'hostname':platform.node(),'python':platform.python_version(),
        'numpy':np.__version__,'commit':os.environ.get('AUDIT_SOURCE_COMMIT'),
        'native':_core.native_status(),'mkl_threads':mkl.get_max_threads(),'mkl_version':mkl.get_version_string(),
        'affinity':sorted(os.sched_getaffinity(0)),'job':os.environ.get('SLURM_JOB_ID'),
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'native_sha256':hashlib.sha256(Path(_core._native.__file__).read_bytes()).hexdigest(),
        'seed':20261203,'warmups':2,'samples':9},'cases':[]}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    def measure(name,fn,check,details):
        modes=['python','python-plan','native']
        values={}; samples={m:[] for m in modes}
        for mode in modes:
            os.environ['RENO_CONTRACTION_BACKEND']=mode
            values[mode]=fn(); fn()
        checks=check(values)
        # Rotate order to reduce systematic drift between execution paths.
        for repeat in range(9):
            for mode in modes[repeat%3:]+modes[:repeat%3]:
                os.environ['RENO_CONTRACTION_BACKEND']=mode
                start=time.perf_counter(); fn(); samples[mode].append(time.perf_counter()-start)
        row={'name':name,'details':details,'checks':checks,'seconds':samples,
             'median_s':{m:statistics.median(v) for m,v in samples.items()},
             'process_peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
        result['cases'].append(row)
        args.output.write_text(json.dumps(result,indent=2))
        print(name,row['median_s'],flush=True)
    def compare_arrays(values):
        out={}
        for mode in ('python-plan','native'):
            error=float(np.linalg.norm(values[mode]-values['python'])/max(np.linalg.norm(values['python']),1e-30))
            assert error<2e-5,error
            out[mode]=error
        return out
    for dtype in (np.float32,np.float64,np.complex64,np.complex128):
        def arr(shape):
            a=rng.normal(size=shape)
            if np.issubdtype(dtype,np.complexfloating): a=a+1j*rng.normal(size=shape)
            return a.astype(dtype)
        for m in (16,64,128):
            e,a,w=arr((m,4,m)),arr((m,2,m)),arr((4,2,2,4))
            measure('env_{}_m{}'.format(np.dtype(dtype).name,m),
                    lambda:contract_one_site(e,a,w,'L'),compare_arrays,{'m':m,'dtype':np.dtype(dtype).name})
    # Pair GEMM measures the boundary when no packing is needed.
    for n in (32,128,512):
        a=rng.normal(size=(n,n)); b=rng.normal(size=(n,n))
        pp=_core.ContractionPlan(((1,),(0,)),[a.shape,b.shape],a.dtype,'python')
        pn=_core.ContractionPlan(((1,),(0,)),[a.shape,b.shape],a.dtype,'native')
        def pair():
            mode=os.environ['RENO_CONTRACTION_BACKEND']
            if mode=='python': return np.tensordot(a,b,axes=((1,),(0,)))
            return (pn if mode=='native' else pp).execute([a,b])
        measure('pair_f64_n{}'.format(n),pair,compare_arrays,{'packed_bytes':pn.execute_with_info([a,b])[1]['packed_bytes']})
    for n,m in ((8,16),(12,16)):
        model=Model([BasisHalfSpin(i) for i in range(n)],heisenberg_ops(n)); mpo=Mpo(model)
        state=Mps.random(model,0,m); state.evolve_config=EvolveConfig(EvolveMethod.tdvp_ps)
        def evolve(): return state.copy().evolve(mpo,0.01)
        def check_states(values):
            errors=compare_arrays({mode:value.todense() for mode,value in values.items()})
            for mode,value in values.items():
                norm=abs(np.linalg.norm(value.todense())-np.linalg.norm(state.todense()))
                energy=abs(value.expectation(mpo)-state.expectation(mpo))
                assert norm<1e-8 and energy<1e-6,(norm,energy)
                errors[mode+'_norm_drift']=float(norm); errors[mode+'_energy_drift']=float(energy)
            return errors
        measure('mps_tdvp_n{}'.format(n),evolve,check_states,{'dt':0.01,'m':m,'copy_included':True})
    result['complete']=True
    args.output.write_text(json.dumps(result,indent=2))

if __name__=='__main__': main()
