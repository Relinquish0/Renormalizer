"""Optional native MPI sweeps with owned tensors/environments in host memory.

All methods involving communication must be called by every rank, in order.
No Python callback participates in the native sweep or distributed Lanczos.
MPI support is opt-in at build time. Normal MsTTNS.evolve stays available.
"""
import atexit
import copy
import threading
import pickle
import numpy as np
from .engine import require
from .ms_ttns import _MsCompiler

_finalizer_registered = False

def initialize():
    global _finalizer_registered
    core = require()
    if not hasattr(core, 'MpiHostTtnsEngine'):
        raise RuntimeError('Build with RENO_BUILD_MPI_ENGINE=ON for native MPI sweeps')
    info = tuple(core.mpi_initialize())
    if not _finalizer_registered:
        atexit.register(core.mpi_finalize)
        _finalizer_registered = True
    return info

class NativeMpiMsTtns:
    @classmethod
    def from_python(cls, state, operator, device=0, *, cache_bytes=256*1024**2,
                    svd_workers=4, batch_pairs=True):
        initialize();prepared=None;message=''
        try:
            prepared=cls._prepare(state,operator,device,cache_bytes=cache_bytes,
                                  svd_workers=svd_workers,batch_pairs=batch_pairs)
        except Exception as error:
            message=repr(error)
        core=require();core.mpi_agree_error(message)
        out,initial,ids,shapes,sites,immutable,program,owners,placement,host,compute=prepared
        # Only import-time metadata is broadcast. Numeric tensors stay owned.
        # A single root plan also avoids hash-seed/tie-breaking differences in
        # opt_einsum planning silently changing the inter-rank instruction order.
        packet=b'';message=''
        try:
            if out.rank==0:packet=pickle.dumps((shapes,sites,immutable,program,owners,placement),protocol=4)
        except Exception as error:message=repr(error)
        core.mpi_agree_error(message)
        shapes,sites,immutable,program,owners,placement=pickle.loads(core.mpi_broadcast_bytes(packet))
        out.state=core.MpiHostTtnsEngine(initial,ids,shapes,sites,immutable,program,owners,placement,host,compute)
        out.state.svd_workers=int(svd_workers);out.state.batch_pairs=bool(batch_pairs)
        return out

    @classmethod
    def _prepare(cls, state, operator, device, *, cache_bytes, svd_workers, batch_pairs):
        from renormalizer.tn import MsTTNS, MsTTNO
        from renormalizer.utils import EvolveMethod
        rank, size = initialize()
        if type(state) is not MsTTNS or type(operator) is not MsTTNO:
            raise TypeError('Native MPI requires MsTTNS / MsTTNO')
        if state.nset != operator.nset or state.nset < size:
            raise ValueError('Every MPI rank must own at least one electronic set')
        if state.evolve_config.method != EvolveMethod.tdvp_ps or state.evolve_config.adaptive:
            raise NotImplementedError('MPI core requires fixed-rank single-site TDVP-PS')
        if cache_bytes < 0 or svd_workers < 1:
            raise ValueError('Invalid cache or SVD worker configuration')
        state._require_common_layout()
        parents=lambda tree:[-1 if n.parent is None else tree.node_idx[n.parent] for n in tree.node_list]
        if any(parents(op)!=parents(state) for op in operator.active_pair_ttnos):
            raise ValueError('MPI state/operator topology differs')
        if state.coeff != 1 or any(np.any(b.sigmaqn) for bn in state.basis.node_list for b in bn.basis_sets):
            raise NotImplementedError('MPI core currently requires zero physical QN and unit coefficients')
        placement = [min(a*size//state.nset, size-1) for a in range(state.nset)]
        for a, component in enumerate(state.ttns_list):
            if component.coeff != 1 or np.any(component.qntot) or any(np.any(n.qn) for n in component.node_list):
                raise NotImplementedError('MPI core currently requires zero QN and unit coefficients')
            if placement[a] == rank:
                component.check_canonical()
        compiler = _MsCompiler(state, operator); program = compiler.compile()
        sources = [c.node_list[i].tensor for i in range(len(state.node_list)) for c in state.ttns_list]
        sources += compiler.operator_data
        sources.append(np.ones((1,1,1), dtype=complex))
        if any(np.asarray(x).dtype not in (np.dtype('float64'),np.dtype('complex128')) for x in sources):
            raise TypeError('MPI core requires float64/complex128 input')
        owners = [placement[a] for a in compiler.register_sets()]
        core = require(); host = core.Context(-1); host.set_cache_limit(64*1024**2)
        compute = core.Context(device); compute.set_cache_limit(int(cache_bytes)); compute.strided_gemm=True
        ids = [i for i in range(len(sources)) if owners[i] == rank]
        initial = [core.Tensor.from_numpy(np.asarray(sources[i], dtype=np.complex128), host) for i in ids]
        out = cls(); out._lock = threading.RLock(); out.rank=rank; out.size=size
        out.nset=state.nset; out.nn=len(state.node_list); out.placement=tuple(placement)
        out._templates=[c.metacopy() for c in state.ttns_list]
        out._qns=[[n.qn.copy() for n in c.node_list] for c in state.ttns_list]
        out._config=copy.deepcopy(state.evolve_config);out._compress=copy.deepcopy(state.compress_config)
        out.host_context=host;out.compute_context=compute
        return out,initial,ids,compiler.shapes,compiler.n,len(sources),program,owners,placement,host,compute

    def step(self, dt):
        # Validation is collective in C++, so a bad argument on just one rank
        # is propagated to every rank and cannot strand peers in a collective.
        with self._lock:
            value=0.;message=''
            try:value=float(dt)
            except Exception as error:message=repr(error)
            require().mpi_agree_error(message)
            self.state.step(value)

    def populations(self):
        with self._lock: return self.state.populations().to_numpy()

    @property
    def trace(self):
        return np.asarray(self.state.trace, dtype=np.int32).reshape(-1,4)

    def to_python(self):
        """Collective snapshot. Rank zero receives a copy; peers return None."""
        from renormalizer.tn import MsTTNS
        with self._lock:
            values=self.state.export_sites()
            if self.rank: return None
            components=[c.metacopy() for c in self._templates]
            for a,c in enumerate(components):
                for i,node in enumerate(c.node_list):
                    node.tensor=values[i*self.nset+a].to_numpy();node.qn=self._qns[a][i].copy()
            result=MsTTNS(components[0].basis,ttns_list=components,_copy_components=False)
            result.evolve_config=copy.deepcopy(self._config);result.compress_config=copy.deepcopy(self._compress)
            return result

    def owned_arrays(self):
        """Independent local host snapshots, indexed by global node/set id."""
        return [(i, t.to_numpy()) for i,t in self.state.export_owned_sites()]
