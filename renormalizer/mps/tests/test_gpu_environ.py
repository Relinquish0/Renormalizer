import os
import renormalizer
import numpy as np
import pytest
from renormalizer import BasisHalfSpin,Model,Mps,Mpo
from renormalizer.model.model import heisenberg_ops
from renormalizer.mps.backend import USE_GPU,xp
from renormalizer.mps.lib import Environ
from renormalizer.utils import EvolveConfig,EvolveMethod

pytestmark=pytest.mark.skipif(not USE_GPU,reason='allocated CuPy GPU required')


def state_and_operator():
    np.random.seed(32)
    model=Model([BasisHalfSpin(i) for i in range(8)],heisenberg_ops(8))
    return Mps.random(model,0,16),Mpo(model)


@pytest.mark.parametrize('dtype',[np.float32,np.float64,np.complex64,np.complex128])
def test_gpu_snapshot_and_read_ownership(monkeypatch,dtype):
    state,op=state_and_operator()
    for storage in ('host','device'):
        monkeypatch.setenv('RENO_ENV_STORAGE',storage)
        env=Environ(state,op)
        a=xp.arange(24,dtype=np.float64).reshape(2,3,4).astype(dtype)
        if np.issubdtype(dtype,np.complexfloating): a=a+1j*a
        ref=xp.asnumpy(a)
        env.write('L',100,a)
        a[...] = 0
        np.testing.assert_array_equal(xp.asnumpy(env.read('L',100)),ref)
        read=env.read('L',100); read[...] = 7
        np.testing.assert_array_equal(xp.asnumpy(env.read('L',100)),ref)
        assert isinstance(env._virtual_disk[('L',100)],xp.ndarray if storage=='device' else np.ndarray)


def test_environment_values(monkeypatch):
    state,op=state_and_operator()
    monkeypatch.setenv('RENO_ENV_STORAGE','host'); ref=Environ(state,op)
    monkeypatch.setenv('RENO_ENV_STORAGE','device'); dev=Environ(state,op)
    for key in ref._virtual_disk:
        np.testing.assert_allclose(xp.asnumpy(dev.read(*key)),xp.asnumpy(ref.read(*key)),rtol=1e-12,atol=1e-12)


@pytest.mark.parametrize('method',[EvolveMethod.tdvp_ps,EvolveMethod.tdvp_ps2])
def test_tdvp_storage_equivalence(monkeypatch,method):
    state,op=state_and_operator(); state.evolve_config=EvolveConfig(method)
    def run(storage):
        monkeypatch.setenv('RENO_ENV_STORAGE',storage)
        out=state.copy()
        for _ in range(3): out=out.evolve(op,0.01)
        xp.cuda.get_current_stream().synchronize()
        return out
    ref,dev=run('host'),run('device')
    np.testing.assert_allclose(dev.todense(),ref.todense(),rtol=1e-10,atol=1e-11)
    assert list(dev.bond_dims)==list(ref.bond_dims)
    assert abs(dev.expectation(op)-ref.expectation(op))<1e-10


def test_invalid_storage(monkeypatch):
    state,op=state_and_operator()
    monkeypatch.setenv('RENO_ENV_STORAGE','invalid')
    with pytest.raises(ValueError): Environ(state,op)
