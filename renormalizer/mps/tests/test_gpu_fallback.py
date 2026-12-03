"""The optional GPU modules must remain importable without CuPy installed."""
import importlib
import renormalizer
import numpy as np
import pytest
from renormalizer import BasisHalfSpin,Model,Mps,Mpo
from renormalizer.model.model import heisenberg_ops
from renormalizer.mps.backend import USE_GPU
from renormalizer.utils import EvolveConfig,EvolveMethod

pytestmark=pytest.mark.skipif(USE_GPU,reason='CPU fallback test')


def test_cpu_import_and_reference_fallback(monkeypatch):
    gpu_qn=importlib.import_module('renormalizer._core.gpu_qn')
    importlib.import_module('renormalizer.mps.gpu_tdvp')
    with pytest.raises(RuntimeError): gpu_qn.GPUQNContext('auto')
    model=Model([BasisHalfSpin(i) for i in range(4)],heisenberg_ops(4))
    state=Mps.random(model,0,4); op=Mpo(model)
    state.evolve_config=EvolveConfig(EvolveMethod.tdvp_ps)
    monkeypatch.setenv('RENO_GPU_TDVP','reference'); ref=state.evolve(op,0.01)
    monkeypatch.setenv('RENO_GPU_TDVP','auto'); out=state.evolve(op,0.01)
    np.testing.assert_array_equal(out.todense(),ref.todense())
    monkeypatch.setenv('RENO_GPU_TDVP','resident')
    with pytest.raises(NotImplementedError): state.evolve(op,0.01)
