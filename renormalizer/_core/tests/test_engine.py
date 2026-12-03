import gc
import numpy as np
import pytest
import renormalizer
from scipy.linalg import expm
from renormalizer._core.engine import available, require, NativeMps, ExecutionGroup
from renormalizer import BasisHalfSpin, Model, Mps, Mpo, Op
from renormalizer.model.model import heisenberg_ops
from renormalizer.utils import EvolveConfig, EvolveMethod

pytestmark = pytest.mark.skipif(not available(), reason="native engine not built")


@pytest.mark.parametrize("device", [-1, 0])
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_owned_tensor_and_views(device, dtype):
    core = require()
    ctx = core.Context(device)
    a = np.arange(24.0).reshape(2, 3, 4).astype(dtype)
    if np.iscomplexobj(a):
        a += 1j * a
    t = core.Tensor.from_numpy(a, ctx)
    a[...] = 0
    original = t.to_numpy()
    view = t.transpose([2, 0, 1])
    assert view.shares_storage(t)
    del t
    gc.collect()
    np.testing.assert_array_equal(view.to_numpy(), original.transpose(2, 0, 1))
    c = view.clone()
    assert not c.shares_storage(view)
    out = core.contract(view, c.conjugate(), [0, 2], [0, 2])
    np.testing.assert_allclose(
        out.to_numpy(),
        np.tensordot(
            original.transpose(2, 0, 1), original.transpose(2, 0, 1).conj(), axes=([0, 2], [0, 2])
        ),
        rtol=1e-5,
        atol=1e-5,
    )


@pytest.mark.parametrize("device", [-1, 0])
def test_block_storage_and_contraction(device):
    core = require()
    ctx = core.Context(device)
    q = [[0], [1], [0], [1]]
    a = np.arange(16.0).reshape(4, 4).astype(complex)
    a[np.array(q) != np.array(q).T] = 0
    t = core.Tensor.from_numpy(a, ctx)
    b = core.BlockSparseTensor.from_dense(t, [q, q], [1, -1], [0])
    assert b.stored_elements == 8
    np.testing.assert_array_equal(b.dense().to_numpy(), a)
    prod = b.contract(b, [1], [0])
    np.testing.assert_allclose(prod.dense().to_numpy(), a @ a)
    with pytest.raises(ValueError):
        core.BlockSparseTensor.from_dense(
            core.Tensor.from_numpy(np.ones((4, 4), complex), ctx), [q, q], [1, -1], [0]
        )


@pytest.mark.parametrize("device", [-1, 0])
def test_native_krylov_and_local_operator(device):
    core = require()
    ctx = core.Context(device)
    rng = np.random.RandomState(93)
    h = rng.normal(size=(12, 12)) + 1j * rng.normal(size=(12, 12))
    h = (h + h.conj().T) / 20
    x = rng.normal(size=12) + 1j * rng.normal(size=12)
    op = core.DenseOperator(core.Tensor.from_numpy(h, ctx))
    out, n = core.krylov(op, core.Tensor.from_numpy(x, ctx), -0.1j)
    np.testing.assert_allclose(out.to_numpy(), expm(-0.1j * h) @ x, rtol=1e-9, atol=1e-10)
    assert n > 0
    l = rng.normal(size=(3, 2, 3)).astype(complex)
    r = rng.normal(size=(4, 2, 4)).astype(complex)
    w = rng.normal(size=(2, 2, 2, 2)).astype(complex)
    v = rng.normal(size=(3, 2, 4)).astype(complex)
    op = core.LocalOperator(
        core.Tensor.from_numpy(l, ctx),
        core.Tensor.from_numpy(r, ctx),
        core.Tensor.from_numpy(w, ctx),
    )
    np.testing.assert_allclose(
        op.apply(core.Tensor.from_numpy(v, ctx)).to_numpy(),
        np.einsum("abc,bdef,lfk,cek->adl", l, w, r, v),
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.parametrize("device", [-1, 0])
@pytest.mark.parametrize("qn", [0, 3])
@pytest.mark.parametrize("to_right", [False, True])
def test_complete_native_sweep(monkeypatch, device, qn, to_right):
    monkeypatch.setenv("RENO_GPU_TDVP", "reference")
    monkeypatch.setenv("RENO_ENV_STORAGE", "host")
    monkeypatch.setenv("RENO_QN_BACKEND", "python")
    monkeypatch.setenv("RENO_OE_PATH_CACHE", "0")
    np.random.seed(33)
    if qn:
        basis = [BasisHalfSpin(i, [0, 1]) for i in range(6)]
        terms = []
        for i in range(5):
            terms.extend(
                [
                    Op("sigma_z sigma_z", [i, i + 1], 0.25, qn=[0, 0]),
                    Op("sigma_+ sigma_-", [i, i + 1], 0.5, qn=[-1, 1]),
                    Op("sigma_- sigma_+", [i, i + 1], 0.5, qn=[1, -1]),
                ]
            )
    else:
        basis = [BasisHalfSpin(i) for i in range(6)]
        terms = heisenberg_ops(6)
    model = Model(basis, terms)
    op = Mpo(model)
    state = Mps.random(model, qn, 8)
    if to_right:
        state.ensure_right_canonical()
    else:
        state.ensure_left_canonical()
    state.evolve_config = EvolveConfig(EvolveMethod.tdvp_ps)
    engine = NativeMps.from_python(state, op, device)
    before = engine.copy()
    ref = state.copy()
    for _ in range(3):
        ref = ref.evolve(op, 0.01)
        engine.step(0.01)
        out = engine.to_python()
        np.testing.assert_allclose(out.todense(), ref.todense(), rtol=1e-8, atol=1e-9)
        assert abs(engine.state.norm() - 1) < 1e-10
    np.testing.assert_allclose(before.to_python().todense(), state.todense(), atol=1e-13)


@pytest.mark.parametrize("devices", [[-1, -1], [0, 0], [0, 1]])
def test_coupled_native_execution(devices):
    if 1 in devices:
        import cupy

        if cupy.cuda.runtime.getDeviceCount() < 2:
            pytest.skip("requires two allocated GPUs")
    rng = np.random.RandomState(12)
    shapes = [(5,), (7,)]
    h = rng.normal(size=(12, 12)) + 1j * rng.normal(size=(12, 12))
    h = (h + h.conj().T) / 10
    x = rng.normal(size=12) + 1j * rng.normal(size=12)
    group = ExecutionGroup(devices)
    op = group.dense_operator(
        {(0, 0): h[:5, :5], (0, 1): h[:5, 5:], (1, 0): h[5:, :5], (1, 1): h[5:, 5:]}, shapes
    )
    v = group.vector([x[:5], x[5:]])
    out, n = group.propagate(op, v, -0.1j)
    np.testing.assert_allclose(
        np.concatenate([t.to_numpy() for t in out.parts]),
        expm(-0.1j * h) @ x,
        rtol=1e-9,
        atol=1e-10,
    )


def test_cuda_import_ownership_and_device_restore():
    import cupy as cp

    core = require()
    original = cp.arange(24, dtype=cp.complex128).reshape(2, 3, 4)
    expected = cp.asnumpy(original)
    context = core.Context(0)
    tensor = core.Tensor.from_cuda(original, context)
    original[:] = 0
    np.testing.assert_array_equal(tensor.to_numpy(), expected)
    view = cp.asarray(tensor)
    del tensor
    gc.collect()
    np.testing.assert_array_equal(cp.asnumpy(view), expected)
    if cp.cuda.runtime.getDeviceCount() > 1:
        cp.cuda.Device(1).use()
        other = core.Context(0)
        assert cp.cuda.runtime.getDevice() == 1
        del other
        gc.collect()
        assert cp.cuda.runtime.getDevice() == 1
        cp.cuda.Device(0).use()


@pytest.mark.parametrize("device", [-1, 0])
def test_graph_operator(device):
    core = require()
    ctx = core.Context(device)
    rng = np.random.RandomState(26)
    a = rng.randn(3, 4) + 1j * rng.randn(3, 4)
    b = rng.randn(5, 6) + 1j * rng.randn(5, 6)
    x = rng.randn(4, 6) + 1j * rng.randn(4, 6)
    op = core.GraphOperator(
        [core.Tensor.from_numpy(a, ctx), core.Tensor.from_numpy(b, ctx)],
        [4, 6],
        [[0, 1], [2, 3], [1, 3]],
        [0, 2],
        [[0, 2], [0, 1]],
    )
    np.testing.assert_allclose(
        op.apply(core.Tensor.from_numpy(x, ctx)).to_numpy(), a @ x @ b.T, atol=1e-12
    )


@pytest.mark.parametrize("dt", [0.02, -0.02j])
@pytest.mark.parametrize("density", [False, True])
def test_native_imaginary_time_and_mpdm(monkeypatch, dt, density):
    from renormalizer.mps import MpDm

    model = Model([BasisHalfSpin(i) for i in range(4)], heisenberg_ops(4))
    op = Mpo(model)
    initial = Mps.random(model, 0, 4)
    if density:
        initial = MpDm.from_mps(initial)
    initial.evolve_config = EvolveConfig(EvolveMethod.tdvp_ps)
    monkeypatch.setenv("RENO_GPU_TDVP", "reference")
    state = NativeMps.from_python(initial, op, 0)
    ref = initial
    for _ in range(3):
        state.step(dt)
        ref = ref.evolve(op, dt)
    out = state.to_python()
    np.testing.assert_allclose(
        out.todense() * out.coeff, ref.todense() * ref.coeff, atol=1e-9, rtol=1e-8
    )
    saved = state.to_python().todense()
    with pytest.raises(ValueError):
        state.step(float("nan"))
    np.testing.assert_array_equal(state.to_python().todense(), saved)


@pytest.mark.parametrize("devices", ["-1", "0", "0,1"])
def test_multiset_native_trajectory(monkeypatch, devices):
    import cupy as cp
    from renormalizer import BasisSHO
    from renormalizer.tn import BasisTree, TTNS, MsTTNS, MsTTNO

    if devices == "0,1" and cp.cuda.runtime.getDeviceCount() < 2:
        pytest.skip("two GPUs required")
    basis = [BasisSHO("v" + str(i), 0.1, 3) for i in range(3)]
    tree = BasisTree.linear(basis)
    diagonal = Model(basis, [Op(r"b^\dagger b", "v" + str(i), 0.1 * (i + 1)) for i in range(3)])
    coupling = Model(basis, [Op(r"b^\dagger+b", "v0", 0.02), Op(r"b^\dagger+b", "v2", 0.03)])
    initial = MsTTNS.from_ttns_list(
        [TTNS.random(tree, 0, 3).canonicalise(), TTNS.random(tree, 0, 3).canonicalise()]
    )
    operator = MsTTNO(tree, [[diagonal, coupling], [coupling, diagonal]], nset=2)

    def evolve(mode):
        monkeypatch.setenv("RENO_MULTISET_CORE", mode)
        state = initial.copy()
        for _ in range(4):
            state = state.evolve(operator, 0.2)
        return state

    ref = evolve("python")
    monkeypatch.setenv("RENO_MULTISET_DEVICES", devices)
    out = evolve("native")
    for i in range(2):
        np.testing.assert_allclose(out.todense(i), ref.todense(i), atol=1e-9, rtol=1e-8)


@pytest.mark.parametrize("shape", [(2, 3, 2), (2, 3, 2, 2), (2, 2)])
def test_multiset_mps_graph_and_offset(monkeypatch, shape):
    import cupy as cp
    from renormalizer._core.multiset import propagate_mps
    from renormalizer.multiset.multiset_model import MultisetModel

    rng = np.random.RandomState(83)
    # Identity environments and Hermitian site terms make the full local matrix explicit.
    groups = []
    nset = 2
    h = rng.randn(3, 3) + 1j * rng.randn(3, 3)
    h = (h + h.conj().T) / 10
    for i in range(nset):
        groups.append(
            dict(
                L=cp.asarray(np.eye(2)[None, :, None, :]),
                R=cp.asarray(np.eye(2)[None, :, None, :]),
                W=None if len(shape) == 2 else cp.asarray(h[None, None, :, :, None]),
                alpha_idx=cp.asarray([i]),
                beta_idx=cp.asarray([i]),
                nsite=int(len(shape) != 2),
                n_pairs=1,
            )
        )
    mock = object.__new__(MultisetModel)
    mock.N_electron = 2
    mock._energy_offset = 0.17
    x = rng.randn(nset * int(np.prod(shape))) + 1j * rng.randn(nset * int(np.prod(shape)))
    from renormalizer.lib import expm_krylov

    ref, _ = expm_krylov(
        lambda v: mock._apply_hop_batched(v, groups, int(np.prod(shape)), shape),
        -0.2j,
        cp.asarray(x),
        rtol=1e-8,
        atol=1e-10,
    )
    monkeypatch.setenv("RENO_MULTISET_CORE", "native")
    monkeypatch.setenv("RENO_MULTISET_DEVICES", "0")
    out, _ = propagate_mps(groups, cp.asarray(x), shape, nset, -0.2j, 0.17)
    np.testing.assert_allclose(out, cp.asnumpy(ref), atol=1e-10, rtol=1e-9)


def test_native_capabilities_are_explicit():
    model = Model([BasisHalfSpin(i) for i in range(4)], heisenberg_ops(4))
    op = Mpo(model)
    state = Mps.random(model, 0, 4)
    state.evolve_config = EvolveConfig(EvolveMethod.tdvp_ps2)
    with pytest.raises(NotImplementedError, match="single-site"):
        NativeMps.from_python(state, op, -1)
    state.evolve_config = EvolveConfig(EvolveMethod.tdvp_ps, adaptive=True)
    with pytest.raises(NotImplementedError, match="fixed-step"):
        NativeMps.from_python(state, op, -1)
    state.evolve_config = EvolveConfig(EvolveMethod.tdvp_ps)
    with pytest.raises(NotImplementedError, match="fixed MPO"):
        NativeMps.from_python(state, lambda t: op, -1)
    state._mp[0] = "a-disk-backed-tensor.npy"
    with pytest.raises(NotImplementedError, match="disk-backed"):
        NativeMps.from_python(state, op, -1)


@pytest.mark.parametrize("device", [-1, 0])
@pytest.mark.parametrize("left_system", [False, True])
def test_native_multicharge_qr(device, left_system):
    core = require()
    ctx = core.Context(device)
    rng = np.random.RandomState(719)
    left = np.array([[0, 1], [1, 0], [2, 1]] * 5)
    right = np.array([[2, 0], [1, 1], [0, 0]] * 3)
    total = np.array([2, 1])
    a = rng.randn(15, 9) + 1j * rng.randn(15, 9)
    a[~np.all(left[:, None, :] + right[None, :, :] == total, axis=-1)] = 0
    a = a[::-1]
    left = left[::-1]
    tensor = core.Tensor.from_numpy(a, ctx)
    u, ql, v, qr = core.qn_qr(tensor, left.tolist(), right.tolist(), total.tolist(), left_system)
    u, v = u.to_numpy(), v.to_numpy()
    np.testing.assert_allclose(u @ v.T, a, rtol=1e-12, atol=1e-12)
    iso = u.conj().T @ u if left_system else v.T @ v.conj()
    np.testing.assert_allclose(iso, np.eye(len(ql)), atol=1e-12)
    assert np.count_nonzero(u[~np.all(left[:, None, :] == np.array(ql)[None, :, :], axis=-1)]) == 0
    assert np.count_nonzero(v[~np.all(right[:, None, :] == np.array(qr)[None, :, :], axis=-1)]) == 0


@pytest.mark.parametrize("device", [-1, 0])
def test_empty_and_noncontiguous_storage(device):
    core = require()
    ctx = core.Context(device)
    source = np.arange(24.0).reshape(2, 3, 4)[::-1, :, ::2]
    tensor = core.Tensor.from_numpy(source, ctx)
    np.testing.assert_array_equal(tensor.to_numpy(), source)
    a = core.Tensor.from_numpy(np.empty((2, 0), complex), ctx)
    b = core.Tensor.from_numpy(np.empty((0, 3), complex), ctx)
    np.testing.assert_array_equal(core.contract(a, b, [1], [0]).to_numpy(), np.zeros((2, 3)))
    empty = core.Tensor.from_numpy(np.empty((0, 3)), ctx)
    assert empty.clone().to_numpy().shape == (0, 3)
    with pytest.raises(ValueError):
        core.Tensor(None, [2], core.DType.complex128)
    with pytest.raises(ValueError):
        core.Tensor(ctx, [-1, 2], core.DType.complex128)
    high = core.Tensor.from_numpy(np.zeros((1,) * 17), ctx)
    with pytest.raises(ValueError, match="rank"):
        core.BlockSparseTensor.from_dense(high, [[[0]]] * 17, [1] * 17, [0])


def test_failed_local_solve_restores_state():
    model = Model([BasisHalfSpin(i) for i in range(4)], heisenberg_ops(4))
    op = Mpo(model)
    initial = Mps.random(model, 0, 4)
    initial.evolve_config = EvolveConfig(EvolveMethod.tdvp_ps)
    op[0] = np.full(op[0].shape, np.nan)
    state = NativeMps.from_python(initial, op, 0)
    before = [t.to_numpy() for t in state.state.export_sites()]
    center, direction = state.state.center, state.state.to_right
    with pytest.raises(RuntimeError, match="nonfinite"):
        state.step(0.1)
    assert (state.state.center, state.state.to_right) == (center, direction)
    for a, b in zip(before, state.state.export_sites()):
        np.testing.assert_array_equal(a, b.to_numpy())


def test_snapshot_during_background_steps():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    model = Model([BasisHalfSpin(i) for i in range(6)], heisenberg_ops(6))
    initial = Mps.random(model, 0, 8)
    initial.evolve_config = EvolveConfig(EvolveMethod.tdvp_ps)
    initial.coeff = 2 + 1j
    operator = Mpo(model)
    state = NativeMps.from_python(initial, operator, 0)
    reference = initial.copy()
    expected = [reference.todense() * reference.coeff]
    for _ in range(8):
        reference = reference.evolve(operator, -0.01j)
        expected.append(reference.todense() * reference.coeff)
    started = Event()

    def advance():
        started.set()
        for _ in range(8):
            state.step(-0.01j)

    snapshots = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(advance)
        started.wait()
        for _ in range(8):
            snapshots.append(state.to_python())
        future.result()
    for snapshot in snapshots:
        assert snapshot.qnidx == initial.qnidx
        assert snapshot.to_right == initial.to_right
        assert snapshot.check_left_canonical() or snapshot.check_right_canonical()
        assert abs(snapshot.mp_norm - 1) < 1e-10
        assert np.isclose(abs(snapshot.coeff), 1) or np.isclose(abs(snapshot.coeff), np.sqrt(5))
        value = snapshot.todense() * snapshot.coeff
        assert min(np.linalg.norm(value - target) for target in expected) < 1e-9
