"""Matched resident TDVP and GPU QN calibration on an allocated SAI GPU."""
import argparse
import contextlib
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
import cupy as cp
from renormalizer import BasisHalfSpin,Model,Mps,Mpo,Op
from renormalizer.model.model import heisenberg_ops
from renormalizer.mps.backend import USE_GPU
from renormalizer._core.gpu_qn import GPUQNContext
from renormalizer.utils import EvolveConfig,EvolveMethod
from renormalizer.tn import BasisTree,TTNS,TTNO


@contextlib.contextmanager
def transfer_counts():
    """Logical explicit array conversions, not implicit scalar sync/PCIe tracing."""
    result={'h2d_bytes':0,'d2h_bytes':0,'h2d_calls':0,'d2h_calls':0}
    old_asarray,old_array,old_asnumpy=cp.asarray,cp.array,cp.asnumpy
    def upload(fn):
        def wrapped(value,*args,**kwargs):
            if isinstance(value,np.ndarray):
                result['h2d_bytes']+=value.nbytes; result['h2d_calls']+=1
            return fn(value,*args,**kwargs)
        return wrapped
    def download(value,*args,**kwargs):
        if isinstance(value,cp.ndarray):
            result['d2h_bytes']+=value.nbytes; result['d2h_calls']+=1
        return old_asnumpy(value,*args,**kwargs)
    cp.asarray,cp.array,cp.asnumpy=upload(old_asarray),upload(old_array),download
    try: yield result
    finally: cp.asarray,cp.array,cp.asnumpy=old_asarray,old_array,old_asnumpy


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--output',type=Path,required=True); args=parser.parse_args()
    assert USE_GPU
    os.environ['RENO_ENV_STORAGE']='device'; os.environ['RENO_CONTRACTION_BACKEND']='python'
    os.environ['RENO_QN_BACKEND']='native'; os.environ['RENO_OE_PATH_CACHE']='1'
    np.random.seed(20261203); rng=np.random.RandomState(20261203)
    props=cp.cuda.runtime.getDeviceProperties(0); sync=cp.cuda.get_current_stream().synchronize
    result={'complete':False,'metadata':{'hostname':platform.node(),'job':os.environ.get('SLURM_JOB_ID'),
        'commit':os.environ.get('AUDIT_SOURCE_COMMIT'),'device':props['name'].decode(),
        'cupy':cp.__version__,'numpy':np.__version__,'samples':5,'warmups':2,
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'auto_thresholds_complex128':{'qr':32768,'svd':131072},'baseline':'reference sweep + device environments + native CPU QN; GPU planning cache off'},'decompositions':[],'trajectories':[],'ttns':[]}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    def save(): args.output.write_text(json.dumps(result,indent=2))
    for size,sectors in ((32,1),(128,1),(256,1),(512,1),(256,8),(512,8)):
        left=(np.arange(2*size)%sectors).reshape(-1,1); right=-(np.arange(size)%sectors).reshape(-1,1); total=np.array([0])
        a=rng.normal(size=(2*size,size))+1j*rng.normal(size=(2*size,size)); a[(left+right.T)!=0]=0
        device=cp.asarray(a)
        for kind in ('qr','rq','svd'):
            ctxs={m:GPUQNContext(m) for m in ('host','device','auto')}
            def run(mode): return ctxs[mode].decompose(device,left,right,total,QR=kind!='svd',system='R' if kind=='rq' else 'L')
            outputs={}; samples={m:[] for m in ctxs}
            for mode in ctxs:
                for _ in range(2): outputs[mode]=run(mode); sync()
            errors={}
            for mode,out in outputs.items():
                if kind=='svd': u,s,_,v,_,_=out; reconstructed=(u*s)@v.T
                else: u,_,v,_=out; reconstructed=u@v.T
                error=float(cp.linalg.norm(reconstructed-device)/cp.linalg.norm(device)); assert error<1e-10,error
                errors[mode]=error
            modes=list(ctxs)
            for i in range(5):
                for mode in modes[i%3:]+modes[:i%3]:
                    sync(); start=time.perf_counter(); run(mode); sync(); samples[mode].append(time.perf_counter()-start)
            result['decompositions'].append({'name':'{}_{}x{}_q{}'.format(kind,2*size,size,sectors),'seconds':samples,
                'median_s':{k:statistics.median(v) for k,v in samples.items()},'errors':errors,
                'routing':{k:v.stats for k,v in ctxs.items()}}); save()
            print('decomposition',result['decompositions'][-1]['name'],result['decompositions'][-1]['median_s'],flush=True)

    # Calibration tensors must not inflate trajectory memory observations.
    del device,outputs,ctxs,u,s,v,out,reconstructed
    gc.collect(); sync(); cp.get_default_memory_pool().free_all_blocks()
    def select(mode):
        os.environ['RENO_GPU_TDVP']='reference' if mode in ('reference','cached-reference') else 'resident'
        os.environ['RENO_GPU_QN']='host' if mode in ('reference','cached-reference') else mode
        os.environ['RENO_OE_PATH_CACHE']='0' if mode=='reference' else '1'
    for n,bond,qn in ((8,16,0),(12,32,6),(20,64,0),(20,128,0),(20,256,0)):
        select('reference')
        if qn:
            basis=[BasisHalfSpin(i,[0,1]) for i in range(n)]; terms=[]
            for i in range(n-1): terms.extend([Op('sigma_z sigma_z',[i,i+1],0.25,qn=[0,0]),
                Op('sigma_+ sigma_-',[i,i+1],0.5,qn=[-1,1]),Op('sigma_- sigma_+',[i,i+1],0.5,qn=[1,-1])])
        else: basis=[BasisHalfSpin(i) for i in range(n)]; terms=heisenberg_ops(n)
        model=Model(basis,terms); op=Mpo(model); initial=Mps.random(model,qn,bond)
        initial.evolve_config=EvolveConfig(EvolveMethod.tdvp_ps)
        def run():
            out=initial.copy(); details=[]
            for _ in range(3):
                out=out.evolve(op,0.01)
                details.append(getattr(out.evolve_config,'gpu_stats',{}))
            return out,details
        modes=['reference','cached-reference','host','device','auto']; samples={m:[] for m in modes}; outputs={}; details={}
        for mode in modes:
            select(mode)
            for _ in range(2): outputs[mode],details[mode]=run(); sync()
        # Explicit bounded validation (20 spins = 2^20 complex amplitudes).
        # This avoids relying on the cancellation-prone overlap distance; it is
        # outside all timing samples and does not change Mps.todense's guard.
        def dense(s):
            a=s[0].array[0]
            for tensor in list(s)[1:]: a=np.tensordot(a,tensor.array,axes=(-1,0))
            return a[...,0].ravel()*s.coeff
        checks={}; ref=outputs['reference']; e0=ref.expectation(op); ref_dense=dense(ref)
        for mode in modes[1:]:
            out=outputs[mode]
            err=float(np.linalg.norm(dense(out)-ref_dense)/np.linalg.norm(ref_dense)); assert err<1e-8,err
            ed=float(abs(out.expectation(op)-e0)); assert ed<1e-8,ed
            assert list(out.bond_dims)==list(ref.bond_dims)
            checks[mode]={'relative_dense_state_error':err,'energy_difference':ed,'bond_dims':list(map(int,out.bond_dims))}
        for repeat in range(5):
            for mode in modes[repeat%len(modes):]+modes[:repeat%len(modes)]:
                select(mode); sync(); start=time.perf_counter(); run(); sync(); samples[mode].append(time.perf_counter()-start)
        transfers={}; memory={}
        for mode in modes:
            select(mode); gc.collect(); sync(); cp.get_default_memory_pool().free_all_blocks()
            with transfer_counts() as counts: run(); sync()
            transfers[mode]=counts
            memory[mode]={'pool_used_after':cp.get_default_memory_pool().used_bytes(),'pool_reserved_after':cp.get_default_memory_pool().total_bytes()}
        row={'name':'mps_n{}_m{}_q{}'.format(n,bond,qn),'seconds':samples,'median_s':{k:statistics.median(v) for k,v in samples.items()},
             'checks':checks,'routing':details,'transfers':transfers,'memory':memory,'steps':3,'dt':0.01}
        result['trajectories'].append(row); save(); print('trajectory',row['name'],row['median_s'],flush=True)
    # TTNS retains its existing sweep/storage; isolate the shared CuPy plan cache.
    os.environ['RENO_GPU_TDVP']='reference'
    for n,bond in ((12,16),(20,32)):
        basis=[BasisHalfSpin(i) for i in range(n)]; tree=BasisTree.binary(basis)
        op=TTNO(tree,heisenberg_ops(n)); initial=TTNS.random(tree,0,bond)
        initial.evolve_config=EvolveConfig(EvolveMethod.tdvp_ps)
        def run_ttn():
            out=initial.copy()
            for _ in range(3): out=out.evolve(op,0.01)
            return out
        samples={m:[] for m in ('off','on')}; outputs={}
        for mode in samples:
            os.environ['RENO_OE_PATH_CACHE']='0' if mode=='off' else '1'
            for _ in range(2): outputs[mode]=run_ttn(); sync()
        ref=outputs['off'].todense(basis).ravel(); d=outputs['on'].todense(basis).ravel()
        error=float(np.linalg.norm(d-ref)/np.linalg.norm(ref)); assert error<1e-8,error
        energy=float(abs(outputs['on'].expectation(op)-outputs['off'].expectation(op))); assert energy<1e-8,energy
        for repeat in range(5):
            for mode in (('off','on') if repeat%2==0 else ('on','off')):
                os.environ['RENO_OE_PATH_CACHE']='0' if mode=='off' else '1'
                sync(); start=time.perf_counter(); run_ttn(); sync(); samples[mode].append(time.perf_counter()-start)
        row={'name':'ttns_n{}_m{}'.format(n,bond),'seconds':samples,'median_s':{k:statistics.median(v) for k,v in samples.items()},
             'relative_dense_state_error':error,'energy_difference':energy,'steps':3,'dt':0.01}
        result['ttns'].append(row); save(); print('TTNS',row['name'],row['median_s'],flush=True)
    result['complete']=True; save()


if __name__=='__main__': main()
