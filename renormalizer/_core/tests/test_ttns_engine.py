"""Independent dense/SVD checks for the optional complete TTNS engine."""
import numpy as np
import pytest
from scipy.linalg import expm
from renormalizer._core.ttns import NativeTtns, available
from renormalizer._core.engine import require

pytestmark = pytest.mark.skipif(not available(), reason="native TTNS engine not built")


@pytest.mark.parametrize('device', [-1, 0])
@pytest.mark.parametrize('shape', [(7, 3), (3, 7), (4, 4)])
def test_svd_complex_views(device, shape):
    core = require()
    context = core.Context(device)
    rng = np.random.RandomState(9)
    source = rng.normal(size=shape)+1j*rng.normal(size=shape)
    # Exercise an owned, noncontiguous view in both orientations.
    value = core.Tensor.from_numpy(source.T.copy(), context).transpose([1, 0])
    u, r = core.svd_split(value)
    u, r = u.to_numpy(), r.to_numpy()
    np.testing.assert_allclose(u@r, source, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(u.conj().T@u, np.eye(min(shape)), rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(value.to_numpy(), source)
    if device >= 0:
        import cupy as cp
        ref_u, s, vh = cp.linalg.svd(cp.asarray(source), full_matrices=False)
        np.testing.assert_allclose(u, cp.asnumpy(ref_u), rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(r, cp.asnumpy(s[:, None]*vh), rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize('device', [-1, 0])
def test_matched_lanczos_dense(device):
    core = require()
    context = core.Context(device)
    rng = np.random.RandomState(31)
    a = rng.normal(size=(8, 8))+1j*rng.normal(size=(8, 8))
    h = (a+a.conj().T)/10
    x = rng.normal(size=8)+1j*rng.normal(size=8)
    op = core.DenseOperator(core.Tensor.from_numpy(h, context))
    value, iterations = core.matched_krylov(op, core.Tensor.from_numpy(x, context), -.03)
    assert 1 <= iterations <= 8
    np.testing.assert_allclose(value.to_numpy(), expm(-.03j*h)@x, rtol=1e-10, atol=1e-11)


@pytest.mark.parametrize('device', [-1, 0])
def test_bounded_cache_trim_preserves_live_tensor(device):
    import gc
    core = require()
    context = core.Context(device)
    context.set_cache_limit(1024*1024)
    live = core.Tensor.from_numpy(np.eye(8, dtype=complex), context)
    work = live.clone()
    context.synchronize()
    del work
    gc.collect()
    assert context.stats['cached_bytes'] > 0
    context.set_cache_limit(0)
    assert context.stats['cached_bytes'] == 0
    np.testing.assert_array_equal(live.to_numpy(), np.eye(8))
    assert context.stats['system_allocations'] >= 2


@pytest.mark.parametrize('device', [-1, 0])
@pytest.mark.parametrize('optimized', [False, True])
def test_complete_two_leaf_sweep_exact(device, optimized):
    from renormalizer import BasisSHO, Op
    from renormalizer.tn import BasisTree, TTNS, TTNO
    from renormalizer.utils import EvolveConfig, EvolveMethod
    bases = [BasisSHO(0, 1, 2), BasisSHO(1, 1, 2)]
    basis = BasisTree.binary(bases)
    state = TTNS.random(basis, 0, 2).to_complex()
    state.evolve_config = EvolveConfig(EvolveMethod.tdvp_ps, adaptive=False)
    op = TTNO(basis, [Op(r'b^\dagger b', 0), Op(r'b^\dagger b', 1, .7),
                     Op(r'b^\dagger + b', 0)*Op(r'b^\dagger + b', 1)*.1])
    before = state.todense(order=bases).reshape(-1)
    n = np.diag([0., 1.])
    x = np.array([[0., 1.], [1., 0.]])
    h = np.kron(n, np.eye(2))+.7*np.kron(np.eye(2), n)+.1*np.kron(x, x)
    native = NativeTtns.from_python(state, op, device, policy='matched-svd-v1',
                                    reuse_workspace=optimized, strided_gemm=optimized)
    native.step(.02)
    result = native.to_python()
    for inode, bnode in enumerate(basis.node_list):
        for axis, basis_set in enumerate(bnode.basis_sets):
            expected = np.diag(result.calc_1dof_rdm(basis_set.dofs[0])[basis_set.dofs[0]]).real
            np.testing.assert_allclose(native.populations(inode, axis), expected, atol=1e-11, rtol=1e-10)
    np.testing.assert_allclose(result.todense(order=bases).reshape(-1), expm(-.02j*h)@before,
                               rtol=1e-9, atol=1e-10)
    np.testing.assert_array_equal(state.todense(order=bases).reshape(-1), before)
    assert len(native.trace) == 2*(2*len(state.node_list)-1)
    # Invalid timesteps leave the exported state unchanged.
    prior = result.todense(order=bases)
    with pytest.raises(ValueError):
        native.step(float('nan'))
    np.testing.assert_array_equal(native.to_python().todense(order=bases), prior)
    # Reused scratch must not overwrite an earlier exported snapshot or the
    # committed state when another local solve/step starts.
    for _ in range(2):
        native.step(.02)
    np.testing.assert_array_equal(result.todense(order=bases), prior)
    np.testing.assert_allclose(native.to_python().todense(order=bases).reshape(-1),
                               expm(-.06j*h)@before, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize('device', [-1, 0])
@pytest.mark.parametrize('left_t,right_t', [(False, True), (True, False), (True, True)])
def test_transposed_gemm_complex(device, left_t, right_t):
    core = require()
    context = core.Context(device)
    context.strided_gemm = True
    rng = np.random.RandomState(71)
    a = rng.normal(size=(3, 5))+1j*rng.normal(size=(3, 5))
    b = rng.normal(size=(5, 4))+1j*rng.normal(size=(5, 4))
    x = core.Tensor.from_numpy(a.T.copy() if left_t else a, context)
    y = core.Tensor.from_numpy(b.T.copy() if right_t else b, context)
    if left_t: x = x.transpose([1, 0])
    if right_t: y = y.transpose([1, 0])
    value = core.contract(x, y, [1], [0])
    np.testing.assert_allclose(value.to_numpy(), a@b, rtol=1e-12, atol=1e-12)
    assert context.stats['transpose_gemms'] == 1
    assert context.stats['pack_calls'] == 0


@pytest.mark.parametrize('dtype', ['float32', 'float64', 'complex64', 'complex128'])
def test_element_pack_preserves_bits(dtype):
    core = require()
    context = core.Context(0)
    context.strided_gemm = True
    raw = np.arange(2*3*5*7).reshape(2,3,5,7).astype(dtype)
    if np.iscomplexobj(raw): raw += (raw[::-1]*.25j).astype(dtype)
    source = core.Tensor.from_numpy(raw, context)
    view = source.transpose([2,0,3,1])
    np.testing.assert_array_equal(view.clone().to_numpy(), raw.transpose(2,0,3,1))
    np.testing.assert_array_equal(source.to_numpy(), raw)
    assert context.stats['pack_bytes'] == raw.nbytes
