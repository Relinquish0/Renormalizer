"""Singleset API remains usable without the optional CUDA engine."""
import renormalizer
import numpy as np
import pytest
from types import SimpleNamespace
from renormalizer import BasisHalfSpin, Model, Mps, Mpo
from renormalizer.model.model import heisenberg_ops
from renormalizer.utils import EvolveConfig, EvolveMethod
from renormalizer._core import engine


def test_python_singleset_when_native_missing(monkeypatch):
    monkeypatch.setenv("RENO_GPU_TDVP", "reference")
    monkeypatch.setenv("RENO_QN_BACKEND", "python")
    model = Model([BasisHalfSpin(i) for i in range(4)], heisenberg_ops(4))
    state = Mps.random(model, 0, 4)
    state.evolve_config = EvolveConfig(EvolveMethod.tdvp_ps)
    operator = Mpo(model)
    expected = state.evolve(operator, 0.01)
    monkeypatch.setattr(engine, "native", None)
    assert not engine.available()
    actual = state.evolve(operator, 0.01)
    np.testing.assert_allclose(actual.todense(), expected.todense(), rtol=1e-12, atol=1e-13)
    with pytest.raises(RuntimeError, match="Build cpp"):
        engine.NativeMps.from_python(state, operator, -1)


def test_old_extension_requests_explicit_rebuild(monkeypatch):
    monkeypatch.setattr(engine, "native", SimpleNamespace())
    with pytest.raises(RuntimeError, match="Rebuild"):
        engine.configure_reference_arithmetic(SimpleNamespace(device=0))
