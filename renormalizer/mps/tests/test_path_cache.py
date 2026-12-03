"""Path reuse must never reuse numerical operands or constant environments."""
import concurrent.futures
import gc
import weakref
import pytest
import renormalizer
import numpy as np
import opt_einsum as oe
from renormalizer.mps import oe_contract_wrap as wrap


@pytest.fixture(autouse=True)
def clean_cache(monkeypatch):
    monkeypatch.setenv('RENO_OE_PATH_CACHE','1')
    wrap.clear_path_cache()
    yield
    wrap.clear_path_cache()


@pytest.mark.parametrize('dtype',[np.float32,np.float64,np.complex64,np.complex128])
@pytest.mark.parametrize('layout',['C','F','reverse'])
def test_live_operands_and_layout(dtype,layout):
    rng=np.random.RandomState(18)
    a=rng.random((3,4)).astype(dtype); b=rng.random((4,5)).astype(dtype)
    if np.iscomplexobj(a): a+=1j*a; b-=2j*b
    if layout=='F': a,b=np.asfortranarray(a),np.asfortranarray(b)
    elif layout=='reverse': a,b=a[::-1,::-1],b[::-1,::-1]
    for _ in range(3):
        np.testing.assert_allclose(wrap.oe_contract('ab,bc->ac',a,b),a@b,rtol=2e-6,atol=2e-6)
        a*=2; b/=3
    assert wrap.path_cache_info()['expressions']['misses']==1
    assert wrap.path_cache_info()['expressions']['hits']==2


def test_renamed_interleaved_labels():
    a=np.arange(12.).reshape(3,4); b=np.ones((4,2))
    for prefix in ('tree-1','tree-9234'):
        x,y,z=[(prefix,s) for s in ('x','y','z')]
        np.testing.assert_equal(wrap.oe_contract(a,[x,y],b,[y,z],[z,x]),(a@b).T)
    assert wrap.path_cache_info()['expressions']['misses']==1
    assert wrap.path_cache_info()['expressions']['hits']==1


@pytest.mark.parametrize('equation,shapes',[
    ('...ij,...jk->...ik',[(2,3,4),(1,4,5)]),
    ('ii->',[(4,4)]), ('ij,j',[(3,4),(4,)]),
    ('ij,jk->ik',[(2,0),(0,3)]),('i,j->ij',[(0,),(3,)]),
    (',i->i',[(),(3,)])])
def test_general_einsum(equation,shapes):
    arrays=[np.ones(s) for s in shapes]
    for _ in range(2):
        np.testing.assert_allclose(wrap.oe_contract(equation,*arrays),oe.contract(equation,*arrays,optimize='optimal'))


def test_invalidation_options_and_out():
    a=np.ones((2,3)); b=np.ones((3,4)); out=np.empty((2,4))
    assert wrap.oe_contract('ab,bc->ac',a,b,out=out) is out
    np.testing.assert_equal(out,a@b)
    calls=[('ab,bc->ac',a,b,{}),('ab,bc->ca',a,b,{}),
           ('ab,bc->ac',a.astype('f4'),b.astype('f4'),{}),
           ('ab,bc->ac',a[:,::-1],b,{}),
           ('ab,bc->ac',a,b,{'optimize':'greedy'}),
           ('ab,bc->ac',a,b,{'memory_limit':20}),
           ('ab,bc->ac',a,b,{'use_blas':False}),
           ('ab,bc->ac',a[:1],b,{})]
    for equation,x,y,options in calls:
        np.testing.assert_allclose(wrap.oe_contract(equation,x,y,**options),
                                   oe.contract(equation,x,y,**dict({'optimize':'optimal'},**options)))
    assert wrap.path_cache_info()['expressions']['misses']==8


def test_constants_are_always_rebound():
    a=np.arange(6.).reshape(2,3); b=np.ones((3,4)); x=np.ones((4,2))
    for step in range(3):
        a+=1; b*=2
        f=wrap.oe_contract_expression('ab,bc,cd->ad',a,b,x.shape,constants=[0,1])
        np.testing.assert_allclose(f(x),a@b@x)
        # Runtime arrays may change without replanning or numerical caching.
        np.testing.assert_allclose(f(3*x),3*(a@b@x))
    assert wrap.path_cache_info()['paths']['misses']==1
    assert wrap.path_cache_info()['paths']['hits']==2
    refs=[weakref.ref(a),weakref.ref(b)]
    del f,a,b; gc.collect()
    assert all(ref() is None for ref in refs)


def test_no_array_retention_and_bound():
    a=np.ones((2,3)); b=np.ones((3,2)); ref=weakref.ref(a)
    wrap.oe_contract('ab,bc->ac',a,b)
    del a; gc.collect(); assert ref() is None
    for n in range(1,270):
        wrap.oe_contract('i,i->',np.ones(n),np.ones(n))
    assert wrap.path_cache_info()['expressions']['currsize']==256
    assert wrap.path_cache_info()['paths']['currsize']==0


def test_bypass_custom_optimizer_and_disabled(monkeypatch):
    a=np.ones((3,3))
    for options in ({'optimize':False},{'optimize':[(0,1)]},{'dtype':np.float64}):
        np.testing.assert_allclose(wrap.oe_contract('ab,bc->ac',a,a,**options),a@a)
    assert wrap.path_cache_info()['expressions']['misses']==0
    monkeypatch.setenv('RENO_OE_PATH_CACHE','0')
    wrap.oe_contract('ab,bc->ac',a,a)
    f=wrap.oe_contract_expression('ab,bc->ac',a,a.shape,constants=[0]); f(a)
    assert wrap.path_cache_info()['paths']['misses']==0
    assert wrap.path_cache_info()['expressions']['misses']==0


def test_concurrent_calls():
    def call(i):
        a=np.ones((4,5))*i; b=np.ones((5,2))
        return wrap.oe_contract('ab,bc->ac',a,b)
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        results=list(pool.map(call,range(20)))
    for i,out in enumerate(results): np.testing.assert_equal(out,np.full((4,2),5*i))


def test_shape_only_ttn_expression(monkeypatch):
    from renormalizer.tn.hop_expr import _contract_expression
    a=np.arange(6.).reshape(2,3)
    def fail(*args,**kwargs): raise AssertionError('unexpected allocation')
    monkeypatch.setattr(np,'empty',fail)
    expr=_contract_expression([a,['a','b']],(3,),['b'],['a'])
    np.testing.assert_allclose(expr(np.ones(3)),a@np.ones(3))


def test_invalid_shapes_not_hidden_by_cache():
    a=np.ones((2,3)); b=np.ones((3,4))
    wrap.oe_contract('ab,bc->ac',a,b)
    with pytest.raises(ValueError): wrap.oe_contract('ab,bc->ac',a,b[:2])
