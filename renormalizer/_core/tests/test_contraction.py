import concurrent.futures
import gc
import weakref
import renormalizer
import numpy as np
import pytest
from renormalizer import _core
from renormalizer.mps.lib import contract_one_site

DTYPES = [np.float32,np.float64,np.complex64,np.complex128]
BACKENDS = ['python'] + (['native'] if _core.native_available() else [])

def data(shape, dtype, seed=1):
    rng = np.random.RandomState(seed)
    x = rng.normal(size=shape)
    if np.issubdtype(dtype,np.complexfloating):
        x = x + 1j*rng.normal(size=shape)
    return x.astype(dtype)

@pytest.mark.parametrize('backend',BACKENDS)
@pytest.mark.parametrize('dtype',DTYPES)
@pytest.mark.parametrize('layout',['c','f','negative','broadcast','unaligned'])
def test_layouts(backend,dtype,layout):
    a,b = data((3,4,5),dtype),data((5,4,2),dtype,2)
    if layout=='f': a,b=np.asfortranarray(a),np.asfortranarray(b)
    elif layout=='negative': a,b=a[::-1,:,::-1],b[::-1,:,::-1]
    elif layout=='broadcast': a=np.broadcast_to(a[:1],a.shape)
    elif layout=='unaligned':
        raw=np.empty(a.nbytes+1,np.uint8); view=np.ndarray(a.shape,dtype,buffer=raw,offset=1); view[:]=a; a=view
    a.flags.writeable=False
    plan=_core.ContractionPlan(((2,1),(0,1)),[a.shape,b.shape],dtype,backend)
    out,info=plan.execute_with_info([a,b])
    np.testing.assert_allclose(out,np.tensordot(a,b,axes=((2,1),(0,1))),rtol=2e-5,atol=2e-5)
    assert not np.shares_memory(out,a) and out.dtype==dtype
    if backend=='native' and layout in ('negative','broadcast','unaligned'):
        assert info['packed_bytes']>0

@pytest.mark.parametrize('backend',BACKENDS)
@pytest.mark.parametrize('shapes,axes',[
    (((0,3),(3,2)),((1,),(0,))), (((2,0),(0,3)),((1,),(0,))),
    (((),()),((),())), (((2,3),(3,2)),((0,1),(1,0))),
    (((2,),(3,)),((),())), (((2,3),(3,4)),((-1,),(-2,)))])
def test_degenerate(backend,shapes,axes):
    a,b=[data(s,np.float64) for s in shapes]
    p=_core.ContractionPlan(axes,shapes,np.float64,backend)
    np.testing.assert_allclose(p.execute([a,b]),np.tensordot(a,b,axes=axes))

@pytest.mark.parametrize('backend',BACKENDS)
def test_validation_and_out(backend):
    p=_core.ContractionPlan(((1,),(0,)),[(2,2),(2,2)],np.float64,backend)
    a=np.eye(2); b=a.copy(); out=np.empty((2,2))
    assert p.execute([a,b],out=out) is out
    np.testing.assert_equal(out,a)
    for bad in [a,a.T]:
        with pytest.raises(ValueError): p.execute([a,b],out=bad)
    del bad
    readonly=np.empty_like(out); readonly.flags.writeable=False
    with pytest.raises(ValueError): p.execute([a,b],out=readonly)
    with pytest.raises(TypeError): p.execute([a.astype('f4'),b])
    with pytest.raises(ValueError): p.execute([a[:1],b])
    with pytest.raises(ValueError): p.execute([a])
    with pytest.raises(TypeError): p.execute([a.tolist(),b])
    with pytest.raises(NotImplementedError): p.execute([a,b],workspace=object())
    for axes in [((1,1),(0,0)),((2,),(0,)),((1,),())]:
        with pytest.raises(ValueError): _core.ContractionPlan(axes,[a.shape,b.shape],a.dtype,backend)
    with pytest.raises(TypeError): _core.ContractionPlan(((1,),(0,)),[a.shape,b.shape],'>f8',backend)
    ref=weakref.ref(a); p.execute([a,b]); del a; gc.collect(); assert ref() is None

def test_fallback(monkeypatch):
    monkeypatch.setattr(_core,'_native',None)
    p=_core.ContractionPlan(((1,),(0,)),[(2,2),(2,2)],'float64')
    assert p.backend=='python'
    np.testing.assert_equal(p.execute([np.eye(2),np.eye(2)]),np.eye(2))
    with pytest.raises(RuntimeError): _core.ContractionPlan(((1,),(0,)),[(2,2),(2,2)],'float64','native')

@pytest.mark.parametrize('dtype',DTYPES)
@pytest.mark.parametrize('domain',['L','R'])
@pytest.mark.parametrize('ancilla',[False,True])
def test_environment(monkeypatch,dtype,domain,ancilla):
    a=data((3,2,2,4) if ancilla else (3,2,4),dtype)
    w=data((5,2,2,6),dtype,2)
    e=data((3,5,3) if domain=='L' else (4,6,4),dtype,3)
    monkeypatch.setenv('RENO_CONTRACTION_BACKEND','python')
    reference=contract_one_site(e,a,w,domain)
    for mode in ['python-plan','auto'] + (['native'] if _core.native_available() else []):
        monkeypatch.setenv('RENO_CONTRACTION_BACKEND',mode)
        np.testing.assert_allclose(contract_one_site(e,a,w,domain),reference,rtol=2e-5,atol=2e-4)

@pytest.mark.skipif(not _core.native_available(),reason='extension not built')
def test_concurrent_and_direct_validation():
    a=data((32,16),np.complex128); b=data((16,20),np.complex128)
    p=_core.ContractionPlan(((1,),(0,)),[a.shape,b.shape],a.dtype,'native')
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        results=list(pool.map(lambda _:p.execute([a,b]),range(12)))
    for r in results: np.testing.assert_allclose(r,a@b)
    with pytest.raises(ValueError): p._plan.execute([a[:1],b])
    with pytest.raises(TypeError): p._plan.execute([a.real,b])

@pytest.mark.parametrize('backend',BACKENDS)
def test_qn_zero_structure(backend):
    q=np.arange(12)%3; a=data((12,12),np.complex128); b=a.copy()
    a[q[:,None]!=q[None,:]]=0; b[q[:,None]!=q[None,:]]=0
    p=_core.ContractionPlan(((1,),(0,)),[a.shape,b.shape],a.dtype,backend)
    out=p.execute([a,b]); np.testing.assert_allclose(out,a@b)
    assert np.count_nonzero(out[q[:,None]!=q[None,:]])==0

@pytest.mark.parametrize('backend',BACKENDS)
@pytest.mark.parametrize('dtype',DTYPES)
def test_random_axis_permutations(backend,dtype):
    rng=np.random.RandomState(71)
    for _ in range(30):
        a=data((2,3,4,2),dtype); perm=rng.permutation(4); b=data(tuple(a.shape[i] for i in perm),dtype,7)
        la=tuple(rng.permutation(4)[:rng.randint(0,5)])
        ra=tuple(int(np.where(perm==i)[0][0]) for i in la)
        if rng.randint(2): a=a.transpose(3,1,2,0)
        p=_core.ContractionPlan((la,ra),[a.shape,b.shape],dtype,backend)
        np.testing.assert_allclose(p.execute([a,b]),np.tensordot(a,b,axes=(la,ra)),rtol=3e-5,atol=3e-5)

def test_missing_extension_fresh_process():
    import subprocess,sys
    code='''
import sys, importlib.abc
class HideNative(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'renormalizer._core._native':
            raise ImportError('deliberately absent for fallback test')
sys.meta_path.insert(0, HideNative())
from renormalizer import _core
import numpy as np
assert not _core.native_available()
p=_core.ContractionPlan(((1,),(0,)),[(2,2),(2,2)],'float64')
assert p.backend == 'python'
np.testing.assert_equal(p.execute([np.eye(2),np.eye(2)]),np.eye(2))
'''
    subprocess.run([sys.executable,'-c',code],check=True)

def test_wrapped_mixed_environment(monkeypatch):
    from renormalizer.mps.matrix import Matrix
    a=Matrix(data((3,2,4),np.complex128)); w=Matrix(data((5,2,2,6),np.float64))
    e=data((3,5,3),np.float64)
    monkeypatch.setenv('RENO_CONTRACTION_BACKEND','python')
    ref=contract_one_site(e,a,w,'L',a.conj())
    for mode in ['python-plan','auto'] + (['native'] if _core.native_available() else []):
        monkeypatch.setenv('RENO_CONTRACTION_BACKEND',mode)
        np.testing.assert_allclose(contract_one_site(e,a,w,'L',a.conj()),ref,rtol=1e-12,atol=1e-12)
