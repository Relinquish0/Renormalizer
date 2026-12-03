import concurrent.futures
import gc
import weakref
import renormalizer
import numpy as np
import pytest
from renormalizer._core import qn
from renormalizer.mps.svd_qn import svd_qn

MODES=['indexed']+(['native'] if qn.qn_native_available() else [])
DTYPES=[np.float32,np.float64,np.complex64,np.complex128]


def inputs(dtype=np.complex128,shape=(12,10),multi=True):
    rng=np.random.RandomState(7)
    l=(np.arange(shape[0])%3).reshape(-1,1)
    r=-(np.arange(shape[1])%3).reshape(-1,1)
    if multi: l=np.concatenate([l,l%2],axis=1); r=np.concatenate([r,-((-r)%2)],axis=1)
    t=np.zeros(l.shape[1],dtype=np.int64)
    a=rng.normal(size=shape)
    if np.issubdtype(dtype,np.complexfloating): a=a+1j*rng.normal(size=shape)
    a=a.astype(dtype); a[~np.all(l[:,None,:]+r[None,:,:]==t,axis=-1)]=0
    return a,l,r,t


@pytest.mark.parametrize('mode',MODES)
@pytest.mark.parametrize('dtype',DTYPES)
@pytest.mark.parametrize('method',['svd','qr','rq'])
@pytest.mark.parametrize('full',[False,True])
def test_decomposition_contract(monkeypatch,mode,dtype,method,full):
    a,l,r,t=inputs(dtype)
    kwargs={'QR':method!='svd','system':'R' if method=='rq' else 'L','full_matrices':full}
    monkeypatch.setenv('RENO_QN_BACKEND','python'); np.random.seed(73)
    ref=svd_qn(a,l,r,t,**kwargs)
    monkeypatch.setenv('RENO_QN_BACKEND',mode); np.random.seed(73)
    out=svd_qn(a,l,r,t,**kwargs)
    # Exact arrays are expected: only byte copying/indexing changed, not LAPACK.
    for x,y in zip(ref,out): np.testing.assert_array_equal(x,y)
    if method=='svd':
        u,s,ql,v,sv,qr=out
        reconstructed=(u[:,:min(len(s),len(sv))]*s[:min(len(s),len(sv))])@v[:,:min(len(s),len(sv))].T
        # Full rectangular output has separately padded U/V columns. Compare
        # primary sector columns via reference output, not an assumed alignment
        # of unrelated null-space columns.
        if not full: np.testing.assert_allclose(reconstructed,a,rtol=3e-5,atol=3e-5)
        else: np.testing.assert_allclose(u.conj().T@u,np.eye(u.shape[1]),rtol=3e-5,atol=3e-5)
    else:
        u,ql,v,qr=out
        if not full: np.testing.assert_allclose(u@v.T,a,rtol=3e-5,atol=3e-5)


@pytest.mark.parametrize('mode',MODES)
@pytest.mark.parametrize('shape',[(24,3),(3,24)])
@pytest.mark.parametrize('dtype',[np.float64,np.complex128])
def test_optimized_nullspace_order(monkeypatch,mode,shape,dtype):
    a,l,r,t=inputs(dtype,shape,False)
    monkeypatch.setenv('RENO_QN_BACKEND','python'); np.random.seed(31)
    ref=svd_qn(a,l,r,t,full_matrices=True,opt_full_matrices=True)
    next_ref=np.random.random()
    monkeypatch.setenv('RENO_QN_BACKEND',mode); np.random.seed(31)
    out=svd_qn(a,l,r,t,full_matrices=True,opt_full_matrices=True)
    assert np.random.random()==next_ref
    for x,y in zip(ref,out): np.testing.assert_array_equal(x,y)


@pytest.mark.parametrize('mode',MODES)
@pytest.mark.parametrize('layout',['C','F','negative','unaligned'])
def test_layout_gather_assemble(mode,layout):
    a,l,r,t=inputs()
    if layout=='F': a=np.asfortranarray(a)
    elif layout=='negative': a=a[::-1,::-1]
    elif layout=='unaligned':
        raw=np.empty(a.nbytes+1,np.uint8); b=np.ndarray(a.shape,a.dtype,buffer=raw,offset=1); b[:]=a; a=b
    plan=qn.get_qn_layout(l,r,t,mode)
    a.flags.writeable=False
    blocks=plan.gather(a)
    for record,block in zip(plan.records,blocks):
        np.testing.assert_array_equal(block,a[np.ix_(record[2],record[3])])
        assert not np.shares_memory(a,block)
    compact=[b[:,::-1] for b in blocks]
    recovered=plan.assemble(compact,'L',False)
    offset=0
    for record,b in zip(plan.records,compact):
        np.testing.assert_array_equal(recovered[list(record[2]),offset:offset+b.shape[1]],b)
        other=[i for i in range(len(a)) if i not in record[2]]
        assert np.count_nonzero(recovered[other,offset:offset+b.shape[1]])==0
        offset+=b.shape[1]


@pytest.mark.parametrize('mode',MODES)
def test_snapshot_cache_and_ownership(mode):
    qn.clear_qn_cache(); a,l,r,t=inputs()
    p=qn.get_qn_layout(l,r,t,mode)
    assert qn.get_qn_layout(l.copy(),r.copy(),t.copy(),mode) is p
    old=p.records; l[0]=9
    new=qn.get_qn_layout(l,r,t,mode)
    assert new is not p and p.records==old
    ref=weakref.ref(a); blocks=p.gather(a); del a; gc.collect(); assert ref() is None
    assert qn.qn_cache_info()['hits']>=1
    if mode=='native':
        records=p._native.records; records[0][2][0]=1000000
        assert p.records==old


@pytest.mark.parametrize('mode',MODES)
def test_errors_and_empty(monkeypatch,mode):
    a,l,r,t=inputs(); p=qn.get_qn_layout(l,r,t,mode)
    with pytest.raises(ValueError): p.gather(a[:1])
    with pytest.raises(TypeError): p.gather(a.real.astype(int))
    with pytest.raises(ValueError): p.assemble([], 'L',False)
    blocks=p.gather(a)
    with pytest.raises(ValueError): p.assemble(blocks,'bad',False)
    with pytest.raises(ValueError): p.assemble([b[:0] for b in blocks],'L',False)
    with pytest.raises(TypeError): qn.get_qn_layout(l.astype(float),r,t,mode)
    with pytest.raises(ValueError): qn.get_qn_layout(l,r,t[:0],mode)
    monkeypatch.setenv('RENO_QN_BACKEND',mode)
    with pytest.raises(ValueError,match='Invalid quantum number'): svd_qn(a,l,r,t+100)
    empty=np.empty((0,10),complex)
    with pytest.raises(ValueError,match='Invalid quantum number'): svd_qn(empty,l[:0],r,t)
    # No legal sector also leaves the input untouched.
    np.testing.assert_equal(a,inputs()[0])


def test_auto_fallback(monkeypatch):
    from renormalizer import _core
    a,l,r,t=inputs(); monkeypatch.setattr(_core,'_native',None)
    monkeypatch.setenv('RENO_QN_BACKEND','auto'); ref=svd_qn(a,l,r,t,full_matrices=False)
    monkeypatch.setenv('RENO_QN_BACKEND','python'); out=svd_qn(a,l,r,t,full_matrices=False)
    for x,y in zip(ref,out): np.testing.assert_array_equal(x,y)
    with pytest.raises(RuntimeError): qn.get_qn_layout(l,r,t,'native')


@pytest.mark.parametrize('mode',MODES)
def test_concurrent_gather(mode):
    a,l,r,t=inputs(); p=qn.get_qn_layout(l,r,t,mode)
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        outputs=list(pool.map(lambda k:p.gather(k*a),range(12)))
    for k,blocks in enumerate(outputs):
        for record,b in zip(p.records,blocks): np.testing.assert_array_equal(b,(k*a)[np.ix_(record[2],record[3])])


@pytest.mark.parametrize('mode',MODES)
def test_degenerate_spectra_and_sector_order(monkeypatch,mode):
    l=np.array([[q, q%2] for q in [5,-1,0,5,17,0,-1,17]],dtype=np.int64)
    r=-l; t=np.zeros(2,dtype=np.int64); a=np.eye(8,dtype=np.complex128)
    monkeypatch.setenv('RENO_QN_BACKEND','python'); ref=svd_qn(a,l,r,t,full_matrices=False)
    monkeypatch.setenv('RENO_QN_BACKEND',mode); out=svd_qn(a,l,r,t,full_matrices=False)
    for x,y in zip(ref,out): np.testing.assert_array_equal(x,y)


@pytest.mark.parametrize('mode',MODES)
def test_cache_bounds_and_overflow(mode):
    qn.clear_qn_cache()
    for i in range(70): qn.get_qn_layout(np.array([[i]]),np.array([[-i]]),np.array([0]),mode)
    assert qn.qn_cache_info()['currsize']==64
    qn.clear_qn_cache()
    left=np.zeros((5000,2),dtype=np.int64); right=np.zeros((1,2),dtype=np.int64); total=np.zeros(2,dtype=np.int64)
    assert qn.get_qn_layout(left,right,total,mode) is not qn.get_qn_layout(left,right,total,mode)
    assert qn.qn_cache_info()['currsize']==0
    for dtype in (np.int32,np.int64):
        limit=np.iinfo(dtype)
        with pytest.raises(OverflowError):
            qn.get_qn_layout(np.array([[1]],dtype=dtype),np.array([[limit.max]],dtype=dtype),np.array([limit.min],dtype=dtype),mode)


def test_auto_unsupported_metadata(monkeypatch):
    a,l,r,t=inputs()
    monkeypatch.setenv('RENO_QN_BACKEND','python'); ref=svd_qn(a,l.astype(float),r.astype(float),t.astype(float),full_matrices=False)
    monkeypatch.setenv('RENO_QN_BACKEND','auto'); out=svd_qn(a,l.astype(float),r.astype(float),t.astype(float),full_matrices=False)
    for x,y in zip(ref,out): np.testing.assert_array_equal(x,y)


@pytest.mark.parametrize('mode',MODES)
def test_mixed_qn_integer_widths(monkeypatch,mode):
    l=np.array([[2**33],[0]],dtype=np.int64); r=-l; t=np.array([0],dtype=np.int32)
    a=np.eye(2)
    monkeypatch.setenv('RENO_QN_BACKEND','python'); ref=svd_qn(a,l,r,t,full_matrices=True)
    monkeypatch.setenv('RENO_QN_BACKEND',mode); out=svd_qn(a,l,r,t,full_matrices=True)
    for x,y in zip(ref,out): np.testing.assert_array_equal(x,y)
    assert out[-1][0].dtype==ref[-1][0].dtype
    assert type(out[2][0][0]) is type(ref[2][0][0])


@pytest.mark.parametrize('mode',MODES)
def test_many_sector_iteration_order(monkeypatch,mode):
    l=np.array([[i] for i in range(32)]*3,dtype=np.int64); r=-l; t=np.array([0])
    p=qn.get_qn_layout(l,r,t,mode)
    assert [record[0] for record in p.records]==list(set(tuple(x) for x in l))
    a=np.eye(len(l),dtype=np.complex128)
    monkeypatch.setenv('RENO_QN_BACKEND','python'); ref=svd_qn(a,l,r,t,full_matrices=True)
    monkeypatch.setenv('RENO_QN_BACKEND',mode); out=svd_qn(a,l,r,t,full_matrices=True)
    for x,y in zip(ref,out): np.testing.assert_array_equal(x,y)
