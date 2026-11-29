"""Optional TTNS-style full-electronic-graph hints for sharded MS-MPS.

Only initialization is changed. Compressed, row-normalized H-action hints are
auxiliary basis directions, NOT a replacement physical wavefunction or an exact
global Krylov polynomial. No dependency on the TTNS example is required.
"""

from collections import deque

from mpi4py import MPI

from mpi_common import COMM, RANK
from renormalizer.utils.log import package_logger as logger


def graph_radius(nrows, pairs, initial):
    if not 0 <= initial < nrows:
        raise ValueError("initial electronic row outside model")
    adjacency = [set() for _ in range(nrows)]
    for alpha, beta in pairs:
        adjacency[beta].add(alpha)
    distance = {initial: 0}
    queue = deque([initial])
    while queue:
        beta = queue.popleft()
        for alpha in sorted(adjacency[beta]):
            if alpha not in distance:
                distance[alpha] = distance[beta] + 1
                queue.append(alpha)
    if len(distance) != nrows:
        raise ValueError("full_graph requires every row reachable from initial row")
    return max(1, max(distance.values()))


def build_full_graph_hints(model, originals, layout, resident, initial,
                           rounds=0, hint_maxdim=8):
    """Parallel H actions on owned rows; exchange only compressed ghost hints."""
    if hint_maxdim < 1:
        raise ValueError("RENO_MS_GRAPH_HINT_MAXDIM must be positive")
    pairs = [pair for group in COMM.allgather(model._active_pairs_index)
             for pair in group]
    required = graph_radius(model.N_electron, pairs, initial)
    rounds = required if rounds <= 0 else rounds
    if rounds < required:
        raise ValueError("full_graph needs at least %d rounds, got %d" % (required, rounds))
    residents = [set(rows) for rows in COMM.allgather(sorted(resident))]

    def compress(hint):
        if hint is None or hint.norm == 0:
            return None
        hint.compress_config = model.compress_config.copy()
        hint.normalize("mps_and_coeff")
        hint.canonicalise().compress(hint_maxdim)
        return hint.normalize("mps_and_coeff")

    def sum_hints(terms):
        # Match current MsTTNS._sum_ttns sequential truncation, not a batched
        # MPS direct sum: finite-rank compression and addition do not commute.
        if not terms:
            return None
        result = terms[0].copy()
        for term in terms[1:]:
            result = result.add(term).canonicalise().compress(hint_maxdim)
        if len(terms) == 1:
            result.canonicalise().compress(hint_maxdim)
        return result

    def exchange(owned):
        frontier = dict(owned)
        # All ranks traverse the same row order: blocking sends cannot form a
        # cycle. Like the existing setup exchange, MPS objects are host-backed.
        for alpha in range(model.N_electron):
            owner = layout.owner_of(alpha)
            for peer, rows in enumerate(residents):
                if peer == owner or alpha not in rows:
                    continue
                if RANK == owner:
                    COMM.send(owned[alpha], dest=peer, tag=12000)
                elif RANK == peer:
                    frontier[alpha] = COMM.recv(source=owner, tag=12000)
        return frontier

    frontier = exchange({a: compress(originals[a].copy()) if a == initial else None
                         for a in layout.owned})
    accumulated = {a: None for a in layout.owned}
    for iround in range(1, rounds + 1):
        next_owned = {}
        for alpha in layout.owned:
            terms = []
            for pair_id in model._active_pairs_by_alpha[alpha]:
                beta = model._active_pairs_index[pair_id][1]
                if frontier[beta] is not None:
                    terms.append(model._active_pair_mpos[pair_id].apply(frontier[beta]))
            hint = compress(sum_hints(terms))
            next_owned[alpha] = hint
            if hint is not None:
                combined = (hint.copy() if accumulated[alpha] is None else
                            sum_hints([accumulated[alpha], hint]))
                accumulated[alpha] = compress(combined)
        frontier = exchange(next_owned)
        active = COMM.allreduce(sum(h is not None for h in next_owned.values()), op=MPI.SUM)
        if RANK == 0:
            logger.info("multiset MPS global Krylov enrichment round %d/%d: %d active rows",
                        iround, rounds, active)
    missing = [a for group in COMM.allgather(
        [a for a, h in accumulated.items() if h is None]) for a in group]
    if missing:
        raise RuntimeError("full_graph failed to seed rows %s" % missing)
    return accumulated
