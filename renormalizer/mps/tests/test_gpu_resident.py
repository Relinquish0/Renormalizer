import renormalizer
import numpy as np
import pytest
from renormalizer.mps.backend import USE_GPU,xp
from renormalizer import BasisHalfSpin,Model,Mps,Mpo,Op
from renormalizer.mps import MpDm
from renormalizer.model.model import heisenberg_ops
from renormalizer.mps.svd_qn import svd_qn
from renormalizer.utils import EvolveConfig,EvolveMethod

pytestmark=pytest.mark.skipif(not USE_GPU,reason='allocated CuPy GPU required')


@pytest.mark.parametrize('dtype',[np.float32,np.float64,np.complex64,np.complex128])
@pytest.mark.parametrize('shape',[(12,9),(9,12)])
@pytest.mark.parametrize('kind',['svd','qr','rq'])
def test_device_decompositions(dtype,shape,kind):
    from renormalizer._core.gpu_qn import GPUQNContext
    rng=np.random.RandomState(29)
    l=(np.arange(shape[0])%3).reshape(-1,1); r=-(np.arange(shape[1])%3).reshape(-1,1); t=np.array([0])
    l=np.concatenate([l,l%2],axis=1); r=np.concatenate([r,-((-r)%2)],axis=1); t=np.zeros(2,dtype=int)
    a=rng.normal(size=shape)
    if np.issubdtype(dtype,np.complexfloating): a=a+1j*rng.normal(size=shape)
    a=a.astype(dtype); a[~np.all(l[:,None,:]+r[None,:,:]==t,axis=-1)]=0
    device=xp.asarray(a[::-1].copy())[::-1]  # same values, negative leading stride
    ctx=GPUQNContext('device')
    out=ctx.decompose(device,l,r,t,QR=kind!='svd',system='R' if kind=='rq' else 'L')
    atol=4e-5 if np.dtype(dtype).itemsize in (4,8) and dtype in (np.float32,np.complex64) else 1e-10
    if kind=='svd':
        u,s,ql,v,_,qr=out
        ref=svd_qn(a,l,r,t,full_matrices=False)
        np.testing.assert_allclose(xp.asnumpy(s),ref[1],rtol=atol,atol=atol)
        restored=(u*s)@v.T
    else:
        u,ql,v,qr=out; restored=u@v.T
    np.testing.assert_allclose(xp.asnumpy(restored),a,rtol=atol,atol=atol)
    iso=u.conj().T@u if kind!='rq' else v.T@v.conj()
    np.testing.assert_allclose(xp.asnumpy(iso),np.eye(iso.shape[0]),rtol=atol,atol=atol)
    assert np.count_nonzero(xp.asnumpy(u)[~np.all(l[:,None,:]==np.array(ql)[None,:,:],axis=-1)])==0
    assert np.count_nonzero(xp.asnumpy(v)[~np.all(r[:,None,:]==np.array(qr)[None,:,:],axis=-1)])==0
    assert ctx.stats['gpu_blocks']>0


def test_capability_fallback_and_errors(monkeypatch):
    from renormalizer._core.gpu_qn import GPUQNContext
    q=np.zeros((4,1),int); t=np.array([0]); a=xp.eye(4)
    ctx=GPUQNContext('auto',10**9)
    u,ql,v,qr=ctx.decompose(a,q,q,t,QR=True,system='L')
    np.testing.assert_allclose(xp.asnumpy(u@v.T),np.eye(4)); assert ctx.stats['host_calls']==1
    ctx=GPUQNContext('auto',0)
    out=ctx.decompose(a,q,q,t,full_matrices=True)
    assert ctx.stats['host_calls']==1
    with pytest.raises(NotImplementedError): GPUQNContext('device').decompose(a,q,q,t,full_matrices=True)
    with pytest.raises(ValueError): GPUQNContext('device').decompose(a*xp.nan,q,q,t)
    with pytest.raises(ValueError): GPUQNContext('device').decompose(a,q,q,t+10)
    with pytest.raises(ValueError): GPUQNContext('device').decompose(a,q,q,t,QR=True,system=None)
    with pytest.raises(TypeError): GPUQNContext('device').decompose(np.eye(4),q,q,t)
    # Zero/rank-deficient QR must use the reference null-space convention.
    ctx=GPUQNContext('device'); ctx.decompose(xp.zeros((4,4)),q,q,t,QR=True,system='R')
    assert ctx.stats['rank_fallback_blocks']==1
    # Non-integer charge conventions must retain the legacy CPU behavior.
    monkeypatch.setenv('RENO_QN_BACKEND','python')
    charge=np.array([[0.0],[0.5]])
    ctx=GPUQNContext('auto',0)
    u,s,_,v,_,_=ctx.decompose(xp.eye(2),charge,-charge,np.array([0.0]))
    np.testing.assert_allclose(xp.asnumpy((u*s)@v.T),np.eye(2))
    assert ctx.stats['host_calls']==1


def model(n,qn):
    if not qn: return Model([BasisHalfSpin(i) for i in range(n)],heisenberg_ops(n))
    terms=[]
    for i in range(n-1): terms.extend([Op('sigma_z sigma_z',[i,i+1],0.25,qn=[0,0]),
        Op('sigma_+ sigma_-',[i,i+1],0.5,qn=[-1,1]),Op('sigma_- sigma_+',[i,i+1],0.5,qn=[1,-1])])
    return Model([BasisHalfSpin(i,[0,1]) for i in range(n)],terms)


@pytest.mark.parametrize('qn',[0,4])
@pytest.mark.parametrize('dt',[0.01,-0.01j])
@pytest.mark.parametrize('mode',['host','device','auto'])
def test_resident_trajectory(monkeypatch,qn,dt,mode):
    np.random.seed(56); mdl=model(8,qn); op=Mpo(mdl); initial=Mps.random(mdl,qn,16)
    initial.evolve_config=EvolveConfig(EvolveMethod.tdvp_ps)
    def run(resident):
        monkeypatch.setenv('RENO_GPU_TDVP',resident)
        out=initial.copy()
        for _ in range(5): out=out.evolve(op,dt)
        return out
    monkeypatch.setenv('RENO_ENV_STORAGE','device'); monkeypatch.setenv('RENO_GPU_QN',mode)
    ref=run('reference'); out=run('resident')
    np.testing.assert_allclose(out.todense()*out.coeff,ref.todense()*ref.coeff,rtol=2e-8,atol=2e-9)
    assert list(out.bond_dims)==list(ref.bond_dims)
    assert abs(out.expectation(op)-ref.expectation(op))<2e-8
    assert len(out.evolve_config.gpu_stats['local_steps'])==ref.evolve_config.stat.nobs
    if qn:
        mask=np.array([bin(i).count('1')!=qn for i in range(256)])
        assert np.linalg.norm(out.todense()[mask])<1e-12


def test_mpdm_and_adaptive(monkeypatch):
    np.random.seed(81); mdl=model(4,0); op=Mpo(mdl); base=Mps.random(mdl,0,4)
    for initial,adaptive in ((MpDm.from_mps(base),False),(base,True)):
        initial.evolve_config=EvolveConfig(EvolveMethod.tdvp_ps,adaptive=adaptive,guess_dt=0.01,adaptive_rtol=1e-5)
        monkeypatch.setenv('RENO_GPU_TDVP','reference'); ref=initial.evolve(op,0.01)
        monkeypatch.setenv('RENO_GPU_TDVP','resident'); monkeypatch.setenv('RENO_GPU_QN','device')
        out=initial.evolve(op,0.01)
        assert out.distance(ref)<2e-6
        assert abs(out.expectation(op)-ref.expectation(op))<1e-8


def test_unsupported_method_fallback(monkeypatch):
    mdl=model(4,0); op=Mpo(mdl); state=Mps.random(mdl,0,4)
    state.evolve_config=EvolveConfig(EvolveMethod.tdvp_ps2)
    monkeypatch.setenv('RENO_GPU_TDVP','resident')
    with pytest.raises(NotImplementedError): state.evolve(op,0.01)
    monkeypatch.setenv('RENO_GPU_TDVP','auto'); out=state.evolve(op,0.01)
    monkeypatch.setenv('RENO_GPU_TDVP','reference'); ref=state.evolve(op,0.01)
    np.testing.assert_allclose(out.todense(),ref.todense(),rtol=1e-10,atol=1e-10)


def test_gpu_planning_cache_live_arrays(monkeypatch):
    import gc,weakref
    from renormalizer.mps import oe_contract_wrap as wrap
    monkeypatch.setenv('RENO_OE_PATH_CACHE','1'); wrap.clear_path_cache()
    a=xp.arange(12.).reshape(3,4); b=xp.ones((4,2))
    for i in range(3):
        np.testing.assert_allclose(xp.asnumpy(wrap.oe_contract('ab,bc->ac',a,b)),xp.asnumpy(a@b))
        a+=1
    info=wrap.path_cache_info(); assert info['expressions']['misses']==1 and info['expressions']['hits']==2
    for i in range(3):
        a+=1
        expr=wrap.oe_contract_expression('ab,bc->ac',a,b.shape,constants=[0])
        np.testing.assert_allclose(xp.asnumpy(expr(b)),xp.asnumpy(a@b))
    assert wrap.path_cache_info()['paths']['misses']==1
    ref=weakref.ref(a); del expr,a; gc.collect(); assert ref() is None
    wrap.clear_path_cache()


def test_degenerate_spectrum_and_nullspace_reference():
    from renormalizer._core.gpu_qn import GPUQNContext
    l=(np.arange(8)%2).reshape(-1,1); r=-l; t=np.array([0])
    ref=svd_qn(np.eye(8,dtype=complex),l,r,t,full_matrices=False)
    u,s,ql,v,_,qr=GPUQNContext('device').decompose(xp.eye(8,dtype=complex),l,r,t)
    np.testing.assert_allclose(xp.asnumpy((u*s)@v.T),np.eye(8),atol=1e-12)
    np.testing.assert_array_equal(ql,ref[2]); np.testing.assert_array_equal(qr,ref[5])
    q=np.zeros((4,1),int)
    ref=svd_qn(np.zeros((4,4)),q,q,t,QR=True,system='R',full_matrices=False)
    out=GPUQNContext('device').decompose(xp.zeros((4,4)),q,q,t,QR=True,system='R')
    np.testing.assert_array_equal(xp.asnumpy(out[0]),ref[0]); np.testing.assert_array_equal(xp.asnumpy(out[2]),ref[2])


def test_resident_save_load(monkeypatch,tmp_path):
    mdl=model(4,0); op=Mpo(mdl); state=Mps.random(mdl,0,4)
    state.evolve_config=EvolveConfig(EvolveMethod.tdvp_ps)
    monkeypatch.setenv('RENO_GPU_TDVP','resident'); monkeypatch.setenv('RENO_GPU_QN','auto')
    out=state.evolve(op,0.01)
    assert all(isinstance(tensor.array,np.ndarray) for tensor in out)
    path=str(tmp_path/'resident.npz'); out.dump(path); loaded=Mps.load(mdl,path)
    np.testing.assert_allclose(loaded.todense()*loaded.coeff,out.todense()*out.coeff,atol=1e-12)
