"""Matched CPU TDVP baseline; native environment contraction is disabled."""
import argparse
import cProfile
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import pstats
import statistics
import time
import renormalizer
import numpy as np
import mkl
from renormalizer import BasisHalfSpin, Model, Mps, Mpo
from renormalizer.model import Phonon, Mol, HolsteinModel
from renormalizer.model.model import heisenberg_ops
from renormalizer.utils import Quantity
from renormalizer.tn import BasisTree, TTNS, TTNO
from renormalizer.utils import EvolveConfig,EvolveMethod
from renormalizer.mps.oe_contract_wrap import clear_path_cache,path_cache_info


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    os.environ['RENO_CONTRACTION_BACKEND']='python'
    np.random.seed(20261203)
    result={'complete':False,'metadata':{
        'commit':os.environ.get('AUDIT_SOURCE_COMMIT'),'node':platform.node(),
        'affinity':sorted(os.sched_getaffinity(0)), 'mkl_threads':mkl.get_max_threads(),
        'mkl_version':mkl.get_version_string(),'job':os.environ.get('SLURM_JOB_ID'),
        'python':platform.python_version(),'numpy':np.__version__,
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'warmups':2,'samples':9,'native_environment':False},'cases':[]}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    for label,n,m,qn in (('n8',8,16,0),('n12',12,16,0),('holstein3',3,5,1)):
        if label=='holstein3':
            ph=Phonon.simple_phonon(Quantity(1),Quantity(1),2)
            mol=Mol(Quantity(0),[ph])
            model=HolsteinModel([mol]*n,Quantity(1),3)
            basis,terms=model.basis,model.ham_terms
        else:
            basis=[BasisHalfSpin(i) for i in range(n)]
            terms=heisenberg_ops(n); model=Model(basis,terms)
        mpo=Mpo(model); tree=BasisTree.binary(basis); ttno=TTNO(tree,terms)
        states=[('mps',Mps.random(model,qn,m),mpo),('ttns',TTNS.random(tree,qn,m),ttno)]
        for kind,state,op in states:
            for steps in (1,5):
                state.evolve_config=EvolveConfig(EvolveMethod.tdvp_ps)
                def run():
                    value=state.copy()
                    for _ in range(steps): value=value.evolve(op,0.01)
                    return value
                def dense(value):
                    return value.todense().ravel() if kind=='mps' else value.todense(basis).ravel()
                samples={key:[] for key in ('off','cold','warm')}; values={}; infos={}
                def mode_run(mode):
                    os.environ['RENO_OE_PATH_CACHE']='0' if mode=='off' else '1'
                    if mode=='cold': clear_path_cache()
                    return run()
                for mode in samples:
                    for _ in range(2): values[mode]=mode_run(mode)
                ref=dense(values['off']); e0=state.expectation(op)
                errors={}
                for mode in ('cold','warm'):
                    d=dense(values[mode]); v=values[mode]
                    error=float(np.linalg.norm(d-ref)/np.linalg.norm(ref))
                    drift=float(abs(v.expectation(op)-e0))
                    assert error<1e-10 and drift<1e-7,(error,drift)
                    errors[mode]={'relative_state_error':error,'energy_drift':drift,
                                  'norm_drift':float(abs(np.linalg.norm(d)-np.linalg.norm(ref)))}
                order=list(samples)
                for repeat in range(9):
                    for mode in order[repeat%3:]+order[:repeat%3]:
                        start=time.perf_counter(); mode_run(mode); samples[mode].append(time.perf_counter()-start)
                # Separate profiling and cache counters from timing and checks.
                profiles={}
                for mode in ('off','cold','warm'):
                    if mode in ('off','cold'): clear_path_cache()
                    before=path_cache_info()
                    p=cProfile.Profile(); p.runcall(mode_run,mode)
                    after=path_cache_info()
                    infos[mode]={'before':before,'after':after}
                    out=io.StringIO(); pstats.Stats(p,stream=out).strip_dirs().sort_stats('cumulative').print_stats(22)
                    profiles[mode]=out.getvalue()
                row={'name':'{}_{}_steps{}'.format(kind,label,steps),'seconds':samples,
                     'median_s':{k:statistics.median(v) for k,v in samples.items()},
                     'errors':errors,'cache':infos,'profiles':profiles,
                     'details':{'n':n,'m':m,'qntot':qn,'model':label,'dt':0.01,'steps':steps,'includes_copy':True,'method':'tdvp_ps'}}
                result['cases'].append(row)
                args.output.write_text(json.dumps(result,indent=2))
                print(row['name'],row['median_s'],flush=True)
    result['complete']=True
    args.output.write_text(json.dumps(result,indent=2))


if __name__=='__main__': main()
