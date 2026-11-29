# -*- coding: utf-8 -*-

"""What this rank is actually holding, in GiB, broken down by role.

The analytic budget in ``bond_dim_budget.py`` predicts the footprint from the
tree and chi before anything is allocated; this module measures it afterwards.
Both exist because the interesting question -- what chi can be evolved on four
V100s -- is answered by an estimate that has to be confirmed cheaply, and
``SETUP_ONLY=2`` in the driver is where the two meet.

Three roles are separated, because they scale differently and live in different
places:

state (resident vs owned)
    Resident is what this rank's footprint is made of: its own electronic rows
    plus the ghost halo.  Owned excludes the ghosts, so *summing* owned across
    ranks gives the size of the whole multiset state without counting a halo row
    four times.  Both matter and neither alone is the answer.
operator
    The local ``MsTTNO``: one TTNO per active Hamiltonian block plus the stacked
    ``W`` tensors the batched hop contracts against.  Small here -- the P3HT TTNO
    bonds max out at 2 -- but it is the term that scales with the number of pairs
    a rank owns, which is exactly what shard stage 2 divides.
environment
    ``MsTTNEnviron``: one child and one parent environment per (pair, edge), held
    on the host by the library.  Transient in the sense that the sweep rebuilds
    it every step, so it is only visible if measured while one exists.

Device and host are reported separately. The multiset TTN state migrates between
them during a sweep -- component decomposition returns host arrays, while the
Krylov basis and hop intermediates are on the device -- so a single number for
"memory used" would be wrong on both counts.
"""

from typing import Dict, List

import numpy as np

GIB = 1024.0**3


def _is_device(array) -> bool:
    return not isinstance(array, np.ndarray)


def _nbytes(array) -> int:
    return int(array.nbytes)


def state_snapshot(ms_ttns, n_owned: int = None) -> Dict:
    """Bytes held by a (possibly sharded) multiset TTNS.

    ``n_owned`` is the number of leading components this rank owns; the rest are
    ghosts.  Current ``MsTTNS`` stores components as independent TTNS objects,
    so count those tensors directly instead of interpreting any single node
    tensor as a leading multiset batch.
    """
    nset = int(ms_ttns.nset)
    n_owned = nset if n_owned is None else int(n_owned)

    resident = 0
    device = 0
    owned = 0
    largest_node = 0
    for iset, component in enumerate(ms_ttns.to_ttns_list(copy=False)):
        row_bytes = 0
        for node in component.node_list:
            total = _nbytes(node.tensor)
            resident += total
            row_bytes += total
            if _is_device(node.tensor):
                device += total
            largest_node = max(largest_node, total)
        if iset < n_owned:
            owned += row_bytes
    per_row = resident / max(nset, 1)

    return {
        "n_sets": nset,
        "n_owned": n_owned,
        "n_nodes": len(ms_ttns.node_list),
        "resident_gb": resident / GIB,
        "owned_gb": owned / GIB,
        "per_row_gb": per_row / GIB,
        "device_gb": device / GIB,
        "host_gb": (resident - device) / GIB,
        "largest_node_mb": largest_node / 1024.0**2,
        "max_bond_dim": int(max(ms_ttns.bond_dims)),
        "mean_bond_dim": float(np.mean(ms_ttns.bond_dims)),
    }


def operator_snapshot(ms_ttno) -> Dict:
    """Bytes held by a local MsTTNO, split into the TTNOs and the batched W."""
    pair_bytes = sum(
        _nbytes(tensor) for tensors in ms_ttno.pair_node_tensors for tensor in tensors
    )
    group_bytes = 0
    n_groups = 0
    for groups in ms_ttno.node_groups:
        for group in groups:
            n_groups += 1
            group_bytes += _nbytes(group["W"]) + _nbytes(group["S"])
    return {
        "n_pairs": len(ms_ttno.active_pairs_index),
        "n_groups": n_groups,
        "pair_ttno_gb": pair_bytes / GIB,
        "batched_w_gb": group_bytes / GIB,
        "total_gb": (pair_bytes + group_bytes) / GIB,
        # MsTTNO has no bond_dims of its own -- the operator is stored as one
        # TTNO per active pair -- so this is the widest bond any of them carries.
        "max_bond_dim": int(
            max(max(ttno.bond_dims) for ttno in ms_ttno.active_pair_ttnos)
        ),
    }


def environ_snapshot(ms_ttne) -> Dict:
    """Bytes held by an environment cache, if one is alive."""
    if ms_ttne is None:
        return {}
    total = 0
    count = 0
    for envs in ms_ttne.children_envs:
        for node_envs in envs:
            for env in node_envs:
                if env is None:
                    continue
                total += _nbytes(env)
                count += 1
    for envs in ms_ttne.parent_envs:
        for env in envs:
            if env is None:
                continue
            total += _nbytes(env)
            count += 1
    return {"n_environ": count, "total_gb": total / GIB}


def snapshot(phase: str, sharded=None, ms_ttne=None) -> Dict:
    """The full per-rank picture for one phase of the run."""
    record = {"phase": phase}
    if sharded is not None:
        record["state"] = state_snapshot(sharded.ms_ttns, n_owned=sharded.n_owned)
        record["operator"] = operator_snapshot(sharded.ms_ttno)
        record["shard"] = sharded.describe()
    environ = environ_snapshot(ms_ttne)
    if environ:
        record["environ"] = environ
    return record


def format_snapshot(record: Dict) -> List[str]:
    """One short line per role, for the log."""
    lines = []
    state = record.get("state")
    if state:
        lines.append(
            "state: resident %.2f GiB over %d rows (%d owned), %.3f GiB per row, "
            "%.2f GiB on device, largest node %.1f MiB, bond dims max %d mean %.1f"
            % (
                state["resident_gb"],
                state["n_sets"],
                state["n_owned"],
                state["per_row_gb"],
                state["device_gb"],
                state["largest_node_mb"],
                state["max_bond_dim"],
                state["mean_bond_dim"],
            )
        )
    operator = record.get("operator")
    if operator:
        lines.append(
            "operator: %.3f GiB over %d pairs / %d node groups (TTNO bonds max %d)"
            % (
                operator["total_gb"],
                operator["n_pairs"],
                operator["n_groups"],
                operator["max_bond_dim"],
            )
        )
    environ = record.get("environ")
    if environ:
        lines.append(
            "environments: %.3f GiB over %d tensors"
            % (environ["total_gb"], environ["n_environ"])
        )
    return lines
