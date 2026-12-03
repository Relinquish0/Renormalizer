"""These tests must run without CUDA or the optional native engine installed."""
import numpy as np
import pytest
from renormalizer._core import engine, multiset


def test_multiset_python_and_auto_fallback(monkeypatch):
    monkeypatch.setattr(multiset, 'available', lambda: False)
    monkeypatch.setenv('RENO_MULTISET_CORE', 'python')
    assert multiset.propagate(None, None, 0.1j) is None
    monkeypatch.setenv('RENO_MULTISET_CORE', 'auto')
    with pytest.warns(RuntimeWarning, match='using Python'):
        assert multiset.propagate(None, None, 0.1j) is None


def test_explicit_native_missing_is_not_silent(monkeypatch):
    monkeypatch.setattr(engine, 'native', None)
    monkeypatch.setattr(multiset, 'available', lambda: False)
    monkeypatch.setenv('RENO_MULTISET_CORE', 'native')
    with pytest.raises(RuntimeError, match='RENO_BUILD_CUDA_ENGINE'):
        multiset.propagate(None, None, 0.1j)
    monkeypatch.setenv('RENO_MULTISET_CORE', 'unknown')
    with pytest.raises(ValueError, match='RENO_MULTISET_CORE'):
        multiset.propagate(None, None, 0.1j)


def test_native_qn_requires_integer_labels():
    assert engine.charges(np.array([[0, 1], [-1, 0]], dtype=np.int32)) == [[0, 1], [-1, 0]]
    with pytest.raises(TypeError):
        engine.charges(np.array([[0.5]]))
