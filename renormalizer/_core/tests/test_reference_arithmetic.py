"""Reference-order numerical tests, restricted to singleset V100 execution."""
import renormalizer
import numpy as np
import pytest
from scipy.linalg import eigh_tridiagonal
from renormalizer._core.engine import (
    available,
    require,
    configure_reference_arithmetic,
    _import_owned_array,
    NativeMps,
)
from renormalizer._core.reference_plans import install_plan, SITE

cp = pytest.importorskip("cupy")
pytestmark = pytest.mark.skipif(not available(), reason="native engine not built")


@pytest.fixture
def context():
    ctx = require().Context(0)
    try:
        configure_reference_arithmetic(ctx)
    except (NotImplementedError, RuntimeError) as error:
        pytest.skip(str(error))
    return ctx


@pytest.mark.parametrize("size", [4, 64, 8192])
def test_reference_reductions_and_recurrence(context, size):
    core = require()
    rng = np.random.RandomState(19)
    x = rng.randn(size) + 1j * rng.randn(size)
    y = rng.randn(size) + 1j * rng.randn(size)
    a, b = _import_owned_array(x, context), _import_owned_array(y, context)
    cx, cy = cp.asarray(x), cp.asarray(y)
    assert a.norm() == float(cp.linalg.norm(cx))
    assert a.dot(b) == complex(cp.vdot(cx, cy))
    np.testing.assert_array_equal(
        core._reference_divide(a, 1.2345).to_numpy(), cp.asnumpy(cx / 1.2345)
    )
    expected = cp.asnumpy(cx - (np.float64(0.27) * cx + np.float64(0.59) * cy))
    np.testing.assert_array_equal(
        core._reference_residual(a.clone(), a, 0.27, b, 0.59).to_numpy(), expected
    )


@pytest.mark.parametrize("size", [2, 7, 9, 17])
def test_reference_projected_exponential(context, size):
    rng = np.random.RandomState(44)
    alpha = rng.randn(size) * 0.01
    beta = rng.rand(size - 1) * 0.01
    w, u = eigh_tridiagonal(alpha, beta)
    expected = u @ (1.123 * np.exp(-80j * w) * u[0])
    np.testing.assert_array_equal(
        require()._krylov_weights(alpha, beta, 1.123, -80j, True), expected
    )


@pytest.mark.parametrize("fortran", [False, True])
def test_reference_tensor_layout(context, fortran):
    rng = np.random.RandomState(39)
    a = rng.randn(2, 3, 4) + 1j * rng.randn(2, 3, 4)
    b = rng.randn(4, 3, 5) + 1j * rng.randn(4, 3, 5)
    if fortran:
        a, b = np.asfortranarray(a), np.asfortranarray(b)
    left, right = _import_owned_array(a, context), _import_owned_array(b, context)
    out = require().contract(left, right, [2, 1], [0, 1]).to_numpy()
    expected = cp.asnumpy(cp.tensordot(cp.asarray(a), cp.asarray(b), axes=([2, 1], [0, 1])))
    np.testing.assert_array_equal(out, expected)
    value = left.transpose([2, 0, 1]).reshape([4, 6])
    reference = cp.asarray(a).transpose(2, 0, 1).reshape(4, 6)
    np.testing.assert_array_equal(value.to_numpy(), cp.asnumpy(reference))
    assert tuple(value.strides) == reference.strides


def test_reference_local_operator_rebinds_values(context):
    from renormalizer.mps.hop_expr import hop_expr
    from renormalizer.lib import expm_krylov

    rng = np.random.RandomState(29)
    left = rng.randn(5, 2, 5) + 1j * rng.randn(5, 2, 5)
    left = (left + left.transpose(2, 1, 0).conj()) / 10
    right = rng.randn(4, 2, 4) + 1j * rng.randn(4, 2, 4)
    right = (right + right.transpose(2, 1, 0).conj()) / 10
    w = rng.randn(2, 3, 3, 2) + 1j * rng.randn(2, 3, 3, 2)
    w = (w + w.transpose(0, 2, 1, 3).conj()) / 10
    x = rng.randn(5, 3, 4) + 1j * rng.randn(5, 3, 4)
    install_plan(context, SITE, [left.shape, w.shape, right.shape, x.shape])
    for factor in [1.0, 1.1]:
        l = left * factor
        op = require().LocalOperator(
            _import_owned_array(l, context),
            _import_owned_array(right, context),
            _import_owned_array(w, context),
        )
        ref = hop_expr(cp.asarray(l), cp.asarray(right), [cp.asarray(w)], x.shape)
        np.testing.assert_array_equal(
            op.apply(_import_owned_array(x, context)).to_numpy(), cp.asnumpy(ref(cp.asarray(x)))
        )
        result, n = require().krylov(op, _import_owned_array(x, context), -0.1j)
        expected, m = expm_krylov(
            lambda a: ref(a.reshape(x.shape)).ravel(), -0.1j, cp.asarray(x.ravel())
        )
        assert n == m
        np.testing.assert_array_equal(result.to_numpy().ravel(), cp.asnumpy(expected))


def test_reference_plan_rejects_invalid_metadata(context):
    core = require()
    with pytest.raises(ValueError):
        core._register_reference_plan(
            context, "ab,bc->ac", [[2, 3], [3, 4]], [(0, 9, [1], [0], [0, 1])]
        )
    with pytest.raises(ValueError):
        core._register_reference_plan(
            context, "ab,bc->ac", [[2, 3], [3, 4]], [(0, 1, [1], [0], [0, 0])]
        )


def test_reference_native_sweep_has_no_python_solver(monkeypatch):
    from renormalizer import BasisHalfSpin, Model, Mps, Mpo
    from renormalizer.model.model import heisenberg_ops
    from renormalizer.utils import EvolveConfig, EvolveMethod

    model = Model([BasisHalfSpin(i) for i in range(6)], heisenberg_ops(6))
    op = Mpo(model)
    state = Mps.random(model, 0, 8)
    state.evolve_config = EvolveConfig(EvolveMethod.tdvp_ps)
    expected = state.evolve(op, 0.01)
    try:
        native = NativeMps.from_python(state, op, 0, arithmetic="reference")
    except (NotImplementedError, RuntimeError) as error:
        pytest.skip(str(error))

    def fail(*a, **kw):
        raise AssertionError("Python evolution called from native sweep")

    monkeypatch.setattr(Mps, "evolve", fail)
    native.step(0.01)
    np.testing.assert_allclose(
        native.to_python().todense(), expected.todense(), rtol=1e-12, atol=1e-13
    )
