"""Regression: a local exponential must continue beyond the old 24-vector cap."""
import numpy as np
import pytest
from scipy.linalg import expm
from renormalizer._core.engine import available,require

pytestmark=pytest.mark.skipif(not available(),reason='CUDA engine not built')

@pytest.mark.parametrize('device',[-1,0])
@pytest.mark.parametrize('reuse',[False,True])
@pytest.mark.parametrize('block_size',[2,24])
def test_sweep_exceeds_24_and_matches_python(device,reuse,block_size):
    from renormalizer.lib import expm_krylov
    from renormalizer.mps.backend import xp
    core=require();ctx=core.Context(device)
    rng=np.random.RandomState(182)
    h=np.diag(np.linspace(-30.,30.,96)).astype(complex)
    backing=rng.normal(size=192)+1j*rng.normal(size=192)
    x=backing[::2]  # noncontiguous complex input
    ref,m=expm_krylov(lambda v:xp.asarray(h)@v,-1j,xp.asarray(x),block_size=block_size,rtol=1e-10,atol=1e-12)
    ref=np.asarray(ref) if xp is np else xp.asnumpy(ref)
    initial=[core.Tensor.from_numpy(x,ctx),core.Tensor.from_numpy(h,ctx)]
    program=[dict(kind='evolve',inputs=[1,0],outputs=[0],node=0,sign=1,
                  plan=[(0,1,[1],[0],[0])])]
    engine=core.TtnsEngine(initial,1,2,2,program)
    engine.python_lanczos=True;engine.krylov_cap=24
    engine.krylov_block_size=block_size;engine.krylov_rtol=1e-10;engine.krylov_atol=1e-12
    engine.reuse_workspace=reuse
    engine.step(2.)
    value=engine.export_sites()[0].to_numpy()
    assert m>24 and engine.trace[0][2]>24
    np.testing.assert_allclose(value,ref,rtol=2e-9,atol=2e-10)
    np.testing.assert_allclose(value,expm(-1j*h)@x,rtol=2e-9,atol=2e-10)
    engine.step(2.)
    np.testing.assert_allclose(engine.export_sites()[0].to_numpy(),expm(-2j*h)@x,rtol=3e-9,atol=3e-10)
    np.testing.assert_array_equal(initial[0].to_numpy(),x)

@pytest.mark.parametrize('device',[-1,0])
def test_compatibility_entry_has_no_hard_limit(device):
    core=require();ctx=core.Context(device)
    h=np.diag(np.linspace(-30.,30.,96)).astype(complex)
    x=np.ones(96,complex)*(1+.3j)
    value,m=core.matched_krylov(core.DenseOperator(core.Tensor.from_numpy(h,ctx)),
                                core.Tensor.from_numpy(x,ctx),-1.)
    assert m>24
    np.testing.assert_allclose(value.to_numpy(),np.exp(-1j*np.diag(h))*x,rtol=2e-9,atol=2e-10)

@pytest.mark.parametrize('device',[-1,0])
def test_successive_approximation_schedule(device):
    # A tiny time interval would pass the old residual test before m=7.
    # The Python policy must first compare its m=5 and m=7 approximations.
    from renormalizer.lib import expm_krylov
    from renormalizer.mps.backend import xp
    core=require();ctx=core.Context(device)
    h=np.diag(np.linspace(-.1,.1,64)).astype(complex);x=np.ones(64,complex)*(1+.3j)
    reference,m=expm_krylov(lambda v:xp.asarray(h)@v,-.03j,xp.asarray(x),rtol=1e-8,atol=1e-10)
    reference=np.asarray(reference) if xp is np else xp.asnumpy(reference)
    engine=core.TtnsEngine([core.Tensor.from_numpy(x,ctx),core.Tensor.from_numpy(h,ctx)],1,2,2,
        [dict(kind='evolve',inputs=[1,0],outputs=[0],node=0,sign=1,plan=[(0,1,[1],[0],[0])])])
    engine.step(.06)
    assert m==engine.trace[0][2]==7
    np.testing.assert_allclose(engine.export_sites()[0].to_numpy(),reference,rtol=1e-12,atol=1e-12)

@pytest.mark.parametrize('device',[-1,0])
def test_full_space_and_breakdown(device):
    core=require();ctx=core.Context(device)
    for h in [np.array([[3.]],complex),np.eye(8,dtype=complex)*3]:
        x=np.ones(len(h),complex)*(1+.3j)
        engine=core.TtnsEngine([core.Tensor.from_numpy(x,ctx),core.Tensor.from_numpy(h,ctx)],1,2,2,
            [dict(kind='evolve',inputs=[1,0],outputs=[0],node=0,sign=1,plan=[(0,1,[1],[0],[0])])])
        engine.step(.2)
        assert engine.trace[0][2]==1
        np.testing.assert_allclose(engine.export_sites()[0].to_numpy(),np.exp(-.3j)*x,atol=1e-12)
