"""Matched QN data-movement, decomposition and complete TDVP measurements."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import time
import renormalizer
import numpy as np
import mkl
from renormalizer import _core, BasisHalfSpin, Model, Mps, Mpo, Op
from renormalizer._core.qn import get_qn_layout, clear_qn_cache, qn_cache_info, qn_native_available
from renormalizer.mps.svd_qn import svd_qn
from renormalizer.model import Phonon,Mol,HolsteinModel
from renormalizer.model.model import heisenberg_ops
from renormalizer.tn import BasisTree,TTNS,TTNO
from renormalizer.utils import Quantity,EvolveConfig,EvolveMethod


def main():
    p=argparse.ArgumentParser(); p.add_argument('--output',type=Path,required=True); args=p.parse_args()
    assert qn_native_available(),'Rebuild native QN extension'
    os.environ['RENO_CONTRACTION_BACKEND']='python'; os.environ['RENO_OE_PATH_CACHE']='1'
    np.random.seed(20261203); rng=np.random.RandomState(20261203)
    result={'complete':False,'metadata':{'commit':os.environ.get('AUDIT_SOURCE_COMMIT'),
        'job':os.environ.get('SLURM_JOB_ID'),'hostname':platform.node(),'affinity':sorted(os.sched_getaffinity(0)),
        'mkl_threads':mkl.get_max_threads(),'mkl_version':mkl.get_version_string(),
        'python':platform.python_version(),'numpy':np.__version__,
        'native_sha256':hashlib.sha256(Path(_core._native.__file__).read_bytes()).hexdigest(),
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'samples':7,'warmups':2,'path_cache':'on','native_contractions':'off'},'cases':[]}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    def save(): args.output.write_text(json.dumps(result,indent=2))
    def measure(name,fn,check,details):
        modes=['python','indexed','native']; samples={m:[] for m in modes}; values={}
        for mode in modes:
            os.environ['RENO_QN_BACKEND']=mode
            values[mode]=fn(); fn()
        errors=check(values)
        for repeat in range(7):
            for mode in modes[repeat%3:]+modes[:repeat%3]:
                os.environ['RENO_QN_BACKEND']=mode
                start=time.perf_counter(); fn(); samples[mode].append(time.perf_counter()-start)
        row={'name':name,'seconds':samples,'median_s':{k:statistics.median(v) for k,v in samples.items()},
             'checks':errors,'details':details,'cache':qn_cache_info()}
        if details.get('steps'):
            cold=[]
            os.environ['RENO_QN_BACKEND']='native'
            for _ in range(7):
                clear_qn_cache()
                start=time.perf_counter(); cold_out=fn(); cold.append(time.perf_counter()-start)
            values['native-cold']=cold_out
            row['checks']=check(values)
            row['cold_native_seconds']=cold
            row['cold_native_median_s']=statistics.median(cold)
            row['cold_native_cache']=qn_cache_info()
        result['cases'].append(row); save(); print(name,row['median_s'],flush=True)
    def exact(values):
        for mode in ('indexed','native'):
            for x,y in zip(values['python'],values[mode]): np.testing.assert_array_equal(x,y)
        return {'exact_match':True}
    for dtype in (np.float64,np.complex128):
        for sectors in (1,8,32):
            n=256; q=(np.arange(n)%sectors).reshape(-1,1); r=-q; t=np.array([0])
            a=rng.normal(size=(n,n))
            if dtype==np.complex128: a=a+1j*rng.normal(size=(n,n))
            a=a.astype(dtype); a[(q+r.T)!=0]=0
            def decompose(qr=False): return svd_qn(a,q,r,t,QR=qr,system='L',full_matrices=False)
            for qr in (False,True):
                measure('{}_{}_q{}'.format('qr' if qr else 'svd',np.dtype(dtype).name,sectors),
                        lambda:decompose(qr),exact,{'shape':[n,n],'sectors':sectors,'full_matrices':False})
            # Isolate indexing + extraction + zero-fill recovery, no decomposition.
            def movement():
                mode=os.environ['RENO_QN_BACKEND']
                if mode=='python':
                    recovered=[]
                    for nl in set(tuple(x) for x in q):
                        ri=np.where(np.all(r==t-nl,axis=1))[0]
                        if not len(ri): continue
                        li=np.where(np.all(q==nl,axis=1))[0]
                        block=a.ravel().take(li[:,None]*n+ri)
                        out=np.zeros((n,len(ri)),dtype=a.dtype); out[li]=block; recovered.append(out)
                    return [np.concatenate(recovered,axis=1)]
                layout=get_qn_layout(q,r,t,mode)
                return [layout.assemble(layout.gather(a),'L',False)]
            measure('movement_{}_q{}'.format(np.dtype(dtype).name,sectors),movement,exact,{'shape':[n,n],'sectors':sectors})
            # Cold layout creation is separate from cached assembly/gather timing.
            layout_times={}
            for mode in ('indexed','native'):
                timings=[]
                for _ in range(7):
                    clear_qn_cache(); start=time.perf_counter(); get_qn_layout(q,r,t,mode); timings.append(time.perf_counter()-start)
                layout_times[mode]=timings
            result['cases'][-1]['cold_layout_seconds']=layout_times; save()
    # End-to-end baseline with the path-cache improvement held fixed in all modes.
    for label in ('spin12','spin12_u1','holstein3'):
        if label=='spin12':
            basis=[BasisHalfSpin(i) for i in range(12)]; terms=heisenberg_ops(12)
            model=Model(basis,terms); qntot=0; m=16
        elif label=='spin12_u1':
            basis=[BasisHalfSpin(i,sigmaqn=[0,1]) for i in range(12)]
            terms=[]
            for i in range(11):
                terms.extend([Op('sigma_z sigma_z',[i,i+1],0.25,qn=[0,0]),
                              Op('sigma_+ sigma_-',[i,i+1],0.5,qn=[-1,1]),
                              Op('sigma_- sigma_+',[i,i+1],0.5,qn=[1,-1])])
            model=Model(basis,terms); qntot=6; m=32
        else:
            ph=Phonon.simple_phonon(Quantity(1),Quantity(1),2)
            model=HolsteinModel([Mol(Quantity(0),[ph])]*3,Quantity(1),3)
            basis,terms=model.basis,model.ham_terms; qntot=1; m=5
        os.environ['RENO_QN_BACKEND']='python'
        tree=BasisTree.binary(basis)
        states=[('mps',Mps.random(model,qntot,m),Mpo(model)),('ttns',TTNS.random(tree,qntot,m),TTNO(tree,terms))]
        for kind,state,op in states:
            for method in (EvolveMethod.tdvp_ps,EvolveMethod.tdvp_ps2):
                state.evolve_config=EvolveConfig(method)
                def run():
                    out=state.copy()
                    for _ in range(3): out=out.evolve(op,0.01)
                    return out
                def dense(s): return s.todense().ravel() if kind=='mps' else s.todense(basis).ravel()
                e0=state.expectation(op)
                def check(values):
                    ref=dense(values['python']); checks={}
                    for mode in (key for key in values if key!='python'):
                        d=dense(values[mode]); err=float(np.linalg.norm(d-ref)/np.linalg.norm(ref))
                        assert err<1e-9,err
                        assert list(values[mode].bond_dims)==list(values['python'].bond_dims)
                        energy=float(abs(values[mode].expectation(op)-values['python'].expectation(op)))
                        assert energy<1e-9,energy
                        forbidden=0.0
                        if label=='spin12_u1':
                            mask=np.array([bin(i).count('1')==qntot for i in range(2**12)])
                            forbidden=float(np.linalg.norm(d[~mask])); assert forbidden<1e-12,forbidden
                        checks[mode]={'state_error':err,'energy_difference':energy,'forbidden_qn_norm':forbidden,
                                     'final_bond_dims':list(map(int,values[mode].bond_dims)),
                                     'energy_drift':float(abs(values[mode].expectation(op)-e0)),
                                     'norm_difference':float(abs(np.linalg.norm(d)-np.linalg.norm(ref)))}
                    return checks
                measure('{}_{}_{}'.format(kind,label,method.name),run,check,{'steps':3,'dt':0.01,'m':m,'qntot':qntot,'input_bond_dims':list(map(int,state.bond_dims)),'includes_copy':True})
    result['complete']=True; save()


if __name__=='__main__': main()
