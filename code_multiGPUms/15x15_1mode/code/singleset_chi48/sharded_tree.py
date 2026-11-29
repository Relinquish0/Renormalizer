"""Electronic-row sharding over native batched MsTTNS node tensors."""
import gc
import numpy as np
from mpi4py import MPI
import mpi_common as common
import mpi_krylov_patch as krylov
from holstein_tree import initial_state
from renormalizer.tn.multiset_ttn import MsTTNO
from renormalizer.tn.multiset_time_evolution import evolve_ms_tdvp_ps


class ShardedTree:
    def __init__(self, tree, models, nset, chi, initial_site, perturbation=1e-10):
        self.tree, self.nset = tree, nset
        pairs = [(a, b) for a in range(nset) for b in range(nset)
                 if len(MsTTNO._terms_from_entry(models[a][b]))]
        self.layout = common.RowLayout(nset, pairs)
        self.halo = krylov.Halo(common.HaloPlan(self.layout))
        self.state = initial_state(tree, self.layout.resident, initial_site, chi,
                                   perturbation=perturbation)
        local = [[None] * self.layout.n_resident for _ in self.layout.resident]
        self.global_pairs = []
        for _, a, b in self.layout.local_pairs(pairs):
            ga, gb = self.layout.resident[a], self.layout.resident[b]
            local[a][b] = models[ga][gb]
            self.global_pairs.append((ga, gb))
        self.operator = MsTTNO(tree, local, nset=self.layout.n_resident)
        krylov.set_layout(krylov.KrylovLayout(self.layout.n_resident, self.layout.n_owned,
                                            self.halo, distributed=True, reduce_partial=False))
        self.normalize()

    def normalize(self):
        self.state._population_cache = None
        p = self.state.population()
        norm2 = common.COMM.allreduce(float(p[:self.layout.n_owned].sum()), op=MPI.SUM)
        if not np.isfinite(norm2) or norm2 <= 0:
            raise RuntimeError('Invalid global norm: %r' % norm2)
        self.state.root.tensor /= np.sqrt(norm2)
        self.state._population_cache = p / norm2
        return norm2

    def population(self):
        p = self.state.population()[:self.layout.n_owned]
        counts, displs = common.partition_counts(self.nset)
        out = np.empty(self.nset)
        common.COMM.Allgatherv([np.ascontiguousarray(p), MPI.DOUBLE], [out, counts, displs, MPI.DOUBLE])
        return out

    def evolve(self, dt):
        if self.state.evolve_config.adaptive:
            raise ValueError('In-place TTNS cannot retry partially updated adaptive steps')
        identity = id(self.state)
        result = evolve_ms_tdvp_ps(self.state, self.operator, -1j, dt)
        assert result is self.state and id(self.state) == identity
        self.state._population_cache = None
        self.normalize()
        # Each node owns its numerical tensor; never replace/copy the whole tree.
        gc.collect()
        return self

    def ghost_error(self):
        error = 0.
        for node in self.state.node_list:
            flat = node.tensor.reshape(self.layout.n_resident, -1)
            check = flat.copy()
            self.halo.exchange(check)
            if self.layout.n_ghost:
                error = max(error, float(np.max(np.abs(check[self.layout.n_owned:] - flat[self.layout.n_owned:]))))
        return common.COMM.allreduce(error, op=MPI.MAX)
