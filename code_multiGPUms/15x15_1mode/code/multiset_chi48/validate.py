"""Full-wavefunction validation against an independent Holstein Hamiltonian."""
import os
import sys
from pathlib import Path
CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE / 'source'))
sys.path.insert(0, str(CODE))
import mpi_common as common
common.configure_rank_gpu()
import numpy as np
from scipy.linalg import expm
from renormalizer.mps.backend import USE_GPU, xp
from renormalizer.utils import EvolveConfig, EvolveMethod
from renormalizer.tn.multiset_ttn import MsTTNO, MsTTNS, MsTreeNodeTensor
from holstein import HolsteinConfig, build_model, build_2d_j_matrix
from holstein_tree import build_tree, split_hamiltonian, initial_state, topology
import ttn_memory
ttn_memory.install()
import mpi_krylov_patch as krylov
from sharded_tree import ShardedTree


def main():
    # Check both outcomes of the chunked Gram-matrix criterion, at chi=64.
    rng = np.random.RandomState(654)
    q, _ = np.linalg.qr(rng.normal(size=(128,64))+1j*rng.normal(size=(128,64)))
    for perturb in (0., .01):
        tensor = np.repeat(q[None], 10, axis=0)
        tensor[-1,0,0] += perturb
        reference = np.allclose(np.einsum('nli,nlj->nij',tensor.conj(),tensor),np.eye(64),atol=1e-6)
        node = MsTreeNodeTensor(tensor,np.zeros((64,1),dtype=int))
        assert node.check_canonical(atol=1e-6,assertion=False) == reference
        assert reference == (perturb == 0.)
    ncol = int(os.getenv('VALIDATE_COLS', '4'))
    nset = ncol
    nmodes = nset
    chi = 2**(nmodes//2)
    dim = 2**nmodes
    os.environ.update(NROW='1', NCOL=str(ncol), NU_MAX='2', MAX_BONDDIM=str(chi), INITIAL_SITE=str(nset-1),
                      EVOLVE_DT='.05',NSTEPS='2')
    cfg = HolsteinConfig()
    basis, models, offset = split_hamiltonian(build_model(cfg))
    assert np.isclose(offset, .5*nset*sum(cfg.mode_frequencies) + sum(g*g*w for g,w in zip(cfg.mode_couplings,cfg.mode_frequencies)))
    tree = build_tree(basis, 1, ncol, chi)
    operator = MsTTNO(tree, models, nset=nset)
    blocks = np.zeros((nset, nset, dim, dim))
    for (a, b), ttno in zip(operator.active_pairs_index, operator.active_pair_ttnos):
        blocks[a, b] = ttno.todense(order=basis).reshape(dim, dim)
    got_h = blocks.transpose(0, 2, 1, 3).reshape(nset*dim, nset*dim)
    # Independent truncated Fock construction, with the same constant shift.
    number, ladder = np.diag([0., 1.]), np.array([[0., 1.], [0., 0.]])
    def lift(matrix, site):
        out = np.ones((1, 1))
        for mode in range(nmodes):
            out = np.kron(out, matrix if mode == site else np.eye(2))
        return out
    phonons = sum(cfg.mode_frequencies[s%len(cfg.mode_frequencies)]*lift(number, s) for s in range(nmodes))
    want = np.kron(build_2d_j_matrix(1, ncol, 1.), np.eye(dim))
    for alpha in range(nset):
        sl = slice(alpha * dim, (alpha + 1) * dim)
        want[sl, sl] += phonons
        for mode, (g, w) in enumerate(zip(cfg.mode_couplings, cfg.mode_frequencies)):
            want[sl, sl] -= g*w*lift(ladder+ladder.T, len(cfg.mode_frequencies)*alpha+mode)
    assert np.max(np.abs(got_h - want)) < 1e-12
    state = initial_state(tree, range(nset), nset-1, chi)
    expected = np.concatenate([state.todense(i, order=basis).ravel() for i in range(nset)])
    expected /= np.linalg.norm(expected)
    shard = ShardedTree(tree, models, nset, chi, nset-1)
    shard.state.evolve_config = EvolveConfig(EvolveMethod.tdvp_ps, adaptive=False)
    krylov.install_patch()
    identity, node_ids = id(shard.state), [id(n) for n in shard.state.node_list]
    old_copy, old_meta = MsTTNS.copy, MsTTNS.metacopy
    def forbidden(*args, **kwargs):
        raise AssertionError('Unexpected whole-state TTNS copy during in-place evolution')
    MsTTNS.copy = MsTTNS.metacopy = forbidden
    eigenvalues, eigenvectors = np.linalg.eigh(want)
    propagator = (eigenvectors*np.exp(-.05j*eigenvalues)) @ eigenvectors.T
    worst = 0.
    for step in range(2):
        shard.evolve(.05)
        assert id(shard.state) == identity and [id(n) for n in shard.state.node_list] == node_ids
        own = [(row, shard.state.todense(i, order=basis).ravel())
               for i, row in enumerate(shard.layout.owned)]
        gathered = common.COMM.allgather(own)
        assembled = {row: vector for rank in gathered for row, vector in rank}
        actual = np.concatenate([assembled[row] for row in range(nset)])
        expected = propagator @ expected
        err = float(np.linalg.norm(actual - expected))
        worst = max(worst, err)
        assert err < 1e-8, err
        assert shard.ghost_error() < 1e-9
    MsTTNS.copy, MsTTNS.metacopy = old_copy, old_meta
    checkpoint_error = phase_error = 0.
    resumed_propagation_error = 0.
    checkpoint_dir = os.getenv('VALIDATION_CHECKPOINT_DIR')
    if checkpoint_dir:
        import checkpoint
        checkpoint.save_complete(shard,cfg,checkpoint_dir,2,.1,offset,{})
        for local,alpha in enumerate(shard.layout.owned):
            component,meta = checkpoint.load_component(checkpoint_dir,alpha)
            original = shard.state.todense(local,order=basis).ravel()
            checkpoint_error=max(checkpoint_error,float(np.linalg.norm(component.todense(order=basis).ravel()-original)))
            assert meta['global_row']==alpha and meta['time']==.1
            phased,_=checkpoint.load_component(checkpoint_dir,alpha,physical_phase=True)
            phase_error=max(phase_error,float(np.linalg.norm(phased.coeff*phased.todense(order=basis).ravel()
                                                           -np.exp(-1j*offset*.1)*original)))
        if common.RANK==0:
            restored,meta=checkpoint.load_multiset(checkpoint_dir)
            whole=np.concatenate([restored.todense(i,order=basis).ravel() for i in range(nset)])
            checkpoint_error=max(checkpoint_error,float(np.linalg.norm(whole-actual)))
            assert meta['global_rows']==list(range(nset))
            assert checkpoint.read_manifest(checkpoint_dir)['components']==nset
        checkpoint_error=common.COMM.allreduce(checkpoint_error,op=common.MPI.MAX)
        phase_error=common.COMM.allreduce(phase_error,op=common.MPI.MAX)
        assert checkpoint_error<1e-12 and phase_error<1e-12
        # Exercise the exact continuation path, then compare a new propagated
        # step against exp(-i H dt), beyond merely reading checkpoint metadata.
        resumed=ShardedTree(tree,models,nset,chi,nset-1)
        checkpoint.restore_into(resumed,cfg,checkpoint_dir,offset)
        resumed.state.evolve_config=EvolveConfig(EvolveMethod.tdvp_ps,adaptive=False)
        resumed.evolve(.05)
        own=[(row,resumed.state.todense(i,order=basis).ravel())
             for i,row in enumerate(resumed.layout.owned)]
        assembled={row:value for rank in common.COMM.allgather(own) for row,value in rank}
        reconstructed=np.concatenate([assembled[row] for row in range(nset)])
        resumed_propagation_error=float(np.linalg.norm(reconstructed-propagator@expected))
        assert resumed_propagation_error<1e-8,resumed_propagation_error
    assert len(shard.operator.node_groups.cache) <= 2
    assert len(shard.operator.hop_expr_cache) <= 4
    # Force segmented growth and check dense reconstruction separately.
    class NoHalo:
        def exchange(self, value):
            return value
    krylov.set_layout(krylov.KrylovLayout(1, 1, NoHalo(), False, False))
    rng = np.random.RandomState(42)
    h = rng.normal(size=(10, 10)); h = h + h.T
    v = rng.normal(size=10) + 1j * rng.normal(size=10)
    before = krylov.STATS.reallocations
    value, _ = krylov.expm_krylov_distributed(lambda x: xp.asarray(h) @ x,
                                            -.2j, xp.asarray(v), block_size=2)
    if USE_GPU:
        value = value.get()
    growth_error = float(np.linalg.norm(value - expm(-.2j * h) @ v))
    assert growth_error < 1e-8 and krylov.STATS.reallocations > before
    if common.RANK == 0:
        import json
        print(json.dumps(dict(ok=True, ranks=common.SIZE, nset=nset, gpu=USE_GPU,modes_per_site=1,frequencies=cfg.mode_frequencies,couplings=cfg.mode_couplings,
                             hamiltonian_max_error=float(np.max(np.abs(got_h-want))),
                             full_wavefunction_max_error=worst, forced_growth_error=growth_error,
                             checkpoint_components=nset if checkpoint_dir else 0,
                             checkpoint_roundtrip_error=checkpoint_error,physical_phase_error=phase_error,
                             resumed_propagation_error=resumed_propagation_error,
                             no_whole_state_copy=True, bounded_device_cache=True), indent=2), flush=True)


if __name__ == '__main__':
    main()
