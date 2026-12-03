import gc
import numpy as np
import pytest
import renormalizer
from scipy.linalg import expm
from renormalizer._core.engine import available,require,NativeMps,ExecutionGroup
from renormalizer import BasisHalfSpin,Model,Mps,Mpo,Op
from renormalizer.model.model import heisenberg_ops
from renormalizer.utils import EvolveConfig,EvolveMethod

pytestmark=pytest.mark.skipif(not available(),reason='native engine not built')


@pytest.mark.parametrize('device',[-1,0])
@pytest.mark.parametrize('dtype',[np.float32,np.float64,np.complex64,np.complex128])
def test_owned_tensor_and_views(device,dtype):
    core=require(); ctx=core.Context(device)
    a=np.arange(24.).reshape(2,3,4).astype(dtype)
    if np.iscomplexobj(a): a+=1j*a
    t=core.Tensor.from_numpy(a,ctx); a[...] = 0
    original=t.to_numpy(); view=t.transpose([2,0,1]); assert view.shares_storage(t)
    del t; gc.collect(); np.testing.assert_array_equal(view.to_numpy(),original.transpose(2,0,1))
    c=view.clone(); assert not c.shares_storage(view)
    out=core.contract(view,c.conjugate(),[0,2],[0,2])
    np.testing.assert_allclose(out.to_numpy(),np.tensordot(original.transpose(2,0,1),original.transpose(2,0,1).conj(),axes=([0,2],[0,2])),rtol=1e-5,atol=1e-5)


@pytest.mark.parametrize('device',[-1,0])
def test_block_storage_and_contraction(device):
    core=require(); ctx=core.Context(device)
    q=[[0],[1],[0],[1]]; a=np.arange(16.).reshape(4,4).astype(complex)
    a[np.array(q)!=np.array(q).T]=0
    t=core.Tensor.from_numpy(a,ctx)
    b=core.BlockSparseTensor.from_dense(t,[q,q],[1,-1],[0])
    assert b.stored_elements==8
    np.testing.assert_array_equal(b.dense().to_numpy(),a)
    prod=b.contract(b,[1],[0]); np.testing.assert_allclose(prod.dense().to_numpy(),a@a)
    with pytest.raises(ValueError): core.BlockSparseTensor.from_dense(core.Tensor.from_numpy(np.ones((4,4),complex),ctx),[q,q],[1,-1],[0])


@pytest.mark.parametrize('device',[-1,0])
def test_native_krylov_and_local_operator(device):
    core=require(); ctx=core.Context(device); rng=np.random.RandomState(93)
    h=rng.normal(size=(12,12))+1j*rng.normal(size=(12,12)); h=(h+h.conj().T)/20
    x=rng.normal(size=12)+1j*rng.normal(size=12)
    op=core.DenseOperator(core.Tensor.from_numpy(h,ctx))
    out,n=core.krylov(op,core.Tensor.from_numpy(x,ctx),-0.1j)
    np.testing.assert_allclose(out.to_numpy(),expm(-0.1j*h)@x,rtol=1e-9,atol=1e-10); assert n>0
    l=rng.normal(size=(3,2,3)).astype(complex); r=rng.normal(size=(4,2,4)).astype(complex)
    w=rng.normal(size=(2,2,2,2)).astype(complex); v=rng.normal(size=(3,2,4)).astype(complex)
    op=core.LocalOperator(core.Tensor.from_numpy(l,ctx),core.Tensor.from_numpy(r,ctx),core.Tensor.from_numpy(w,ctx))
    np.testing.assert_allclose(op.apply(core.Tensor.from_numpy(v,ctx)).to_numpy(),np.einsum('abc,bdef,lfk,cek->adl',l,w,r,v),rtol=1e-12,atol=1e-12)


@pytest.mark.parametrize('device',[-1,0])
@pytest.mark.parametrize('qn',[0,3])
def test_complete_native_sweep(monkeypatch,device,qn):
    monkeypatch.setenv('RENO_GPU_TDVP','reference'); monkeypatch.setenv('RENO_ENV_STORAGE','host')
    monkeypatch.setenv('RENO_QN_BACKEND','python'); monkeypatch.setenv('RENO_OE_PATH_CACHE','0')
    np.random.seed(33)
    if qn:
        basis=[BasisHalfSpin(i,[0,1]) for i in range(6)]; terms=[]
        for i in range(5): terms.extend([Op('sigma_z sigma_z',[i,i+1],0.25,qn=[0,0]),Op('sigma_+ sigma_-',[i,i+1],0.5,qn=[-1,1]),Op('sigma_- sigma_+',[i,i+1],0.5,qn=[1,-1])])
    else: basis=[BasisHalfSpin(i) for i in range(6)]; terms=heisenberg_ops(6)
    model=Model(basis,terms); op=Mpo(model); state=Mps.random(model,qn,8)
    state.evolve_config=EvolveConfig(EvolveMethod.tdvp_ps)
    engine=NativeMps.from_python(state,op,device); before=engine.copy(); ref=state.copy()
    for _ in range(3):
        ref=ref.evolve(op,0.01); engine.step(0.01)
        out=engine.to_python()
        np.testing.assert_allclose(out.todense(),ref.todense(),rtol=1e-8,atol=1e-9)
        assert abs(engine.state.norm()-1)<1e-10
    np.testing.assert_allclose(before.to_python().todense(),state.todense(),atol=1e-13)


@pytest.mark.parametrize('devices',[[-1,-1],[0,0],[0,1]])
def test_coupled_native_execution(devices):
    if 1 in devices:
        import cupy
        if cupy.cuda.runtime.getDeviceCount()<2: pytest.skip('requires two allocated GPUs')
    rng=np.random.RandomState(12); shapes=[(5,),(7,)]
    h=rng.normal(size=(12,12))+1j*rng.normal(size=(12,12)); h=(h+h.conj().T)/10
    x=rng.normal(size=12)+1j*rng.normal(size=12)
    group=ExecutionGroup(devices); op=group.dense_operator({(0,0):h[:5,:5],(0,1):h[:5,5:],(1,0):h[5:,:5],(1,1):h[5:,5:]},shapes)
    v=group.vector([x[:5],x[5:]]); out,n=group.propagate(op,v,-0.1j)
    np.testing.assert_allclose(np.concatenate([t.to_numpy() for t in out.parts]),expm(-0.1j*h)@x,rtol=1e-9,atol=1e-10)


def test_cuda_import_ownership_and_device_restore():
    import cupy as cp
    core=require()
    original=cp.arange(24,dtype=cp.complex128).reshape(2,3,4)
    expected=cp.asnumpy(original)
    context=core.Context(0)
    tensor=core.Tensor.from_cuda(original,context)
    original[:]=0
    np.testing.assert_array_equal(tensor.to_numpy(),expected)
    view=cp.asarray(tensor)
    del tensor; gc.collect()
    np.testing.assert_array_equal(cp.asnumpy(view),expected)
    if cp.cuda.runtime.getDeviceCount()>1:
        cp.cuda.Device(1).use()
        other=core.Context(0)
        assert cp.cuda.runtime.getDevice()==1
        del other; gc.collect()
        assert cp.cuda.runtime.getDevice()==1
        cp.cuda.Device(0).use()


@pytest.mark.parametrize('device',[-1,0])
def test_graph_operator(device):
    core=require(); ctx=core.Context(device); rng=np.random.RandomState(26)
    a=rng.randn(3,4)+1j*rng.randn(3,4)
    b=rng.randn(5,6)+1j*rng.randn(5,6)
    x=rng.randn(4,6)+1j*rng.randn(4,6)
    op=core.GraphOperator([core.Tensor.from_numpy(a,ctx),core.Tensor.from_numpy(b,ctx)],
                          [4,6],[[0,1],[2,3],[1,3]],[0,2],[[0,2],[0,1]])
    np.testing.assert_allclose(op.apply(core.Tensor.from_numpy(x,ctx)).to_numpy(),a@x@b.T,atol=1e-12)
