# -*- coding: utf-8 -*-

"""Analytic memory budget for the sharded P3HT:PCBM multiset TTN.

This is the tool that picks ``MAX_BONDDIM``.  It builds the real TreeX basis
tree and the real active-pair list, works out the bond dimension every edge
would end up with, and adds up the four terms that actually dominate:

======================  ======  =================================================
term                    where   why it is what it is
======================  ======  =================================================
state                   device  after the first sweep every node tensor is a
                                CuPy array (``expm_krylov`` returns one and the
                                sweep assigns it straight back into the node)
Krylov basis            device  ``block_size`` vectors of the largest 1-site
                                local problem, sharded over the owned rows.
                                ``block_size`` must be the depth the solves
                                actually reach, not a smaller nominal value:
                                the basis grows in place when it runs out, so
                                a small block spends the same memory and adds a
                                copy on top of it
hop scratch             device  ``y[beta_idx]`` and the contraction output, both
                                ``(n_pairs_in_group, dim)``
environments            host    ``MsTTNEnviron`` stores ``asnumpy(...)``, so the
                                two environments per edge per pair stay on the
                                host and are staged to the device by the hop
======================  ======  =================================================

Bond dimensions are *not* guessed.  ``_expand_component_bond_dimension``
compresses every component to ``min(max_dims, bond_dims_exact)``, and the rank
across an edge is additionally bounded by the Hilbert dimension on the far
side, so the converged bond is exactly ``min(chi, dim_below, dim_above)``.
That is data-independent, which is also why the sharding needs no communication
to agree on shapes.

Usage::

    python bond_dim_budget.py                     # the default sweep
    python bond_dim_budget.py --chi 128 --ranks 4
    python bond_dim_budget.py --chi 96 --ranks 4 --krylov-block 112 --json
"""

import argparse
import json
import sys

import numpy as np

GIB = 1024.0**3
COMPLEX = 16  # bytes, complex128


# ---------------------------------------------------------------------------
# Structure, measured once from the real model
# ---------------------------------------------------------------------------


def measure_structure():
    """Return the tree shape, the exact Hilbert dimensions and the pair list."""
    import p3ht_treeX
    from renormalizer.multiset.multiset_model import MultisetModel
    from renormalizer.tn.multiset_ttn import MsTTNO

    model_module = p3ht_treeX.load_model_module()
    model = model_module.P3HTPCBMModel()
    ms_model = MultisetModel(
        model,
        max_bonddim=32,  # irrelevant here; nothing is evolved
        evolve_config=p3ht_treeX.make_evolve_config(),
        compress_config=p3ht_treeX.make_compress_config(32),
        auto_init=False,
    )
    basis_tree = p3ht_treeX.build_treeX_basis_tree(
        ms_model.init_model.basis, model_module.N_OT, model_module.N_MODE
    )
    ms_ttno = MsTTNO.from_multiset_model(basis_tree, ms_model)

    nodes = basis_tree.node_list
    index = {node: i for i, node in enumerate(nodes)}
    pbond = [list(basis_tree.pbond_dims[i]) for i in range(len(nodes))]
    children = [[index[c] for c in node.children] for node in nodes]
    parent = [None if node.parent is None else index[node.parent] for node in nodes]

    # Hilbert dimension of the subtree at and below each node ...
    below = [None] * len(nodes)
    for node in basis_tree.postorder_list():
        i = index[node]
        dim = float(np.prod(pbond[i])) if pbond[i] else 1.0
        for c in children[i]:
            dim *= below[c]
        below[i] = dim
    total = 1.0
    for i in range(len(nodes)):
        if pbond[i]:
            total *= float(np.prod(pbond[i]))
    # ... and everything outside it.
    above = [total / below[i] for i in range(len(nodes))]

    # TTNO bond dimension per (pair, node); this is the operator bond the
    # environments carry.  For P3HT it is 1 or 2.
    mpo_bonds = np.array([ttno.bond_dims for ttno in ms_ttno.active_pair_ttnos], dtype=np.int64)

    return {
        "n_nodes": len(nodes),
        "pbond": pbond,
        "children": children,
        "parent": parent,
        "below": below,
        "above": above,
        "nset": int(ms_ttno.nset),
        "pairs": [tuple(int(x) for x in p) for p in ms_ttno.active_pairs_index],
        "mpo_bonds": mpo_bonds,
        "n_phonon_modes": sum(1 for p in pbond if p),
    }


def bond_dims(struct, chi):
    """The converged bond dimension of every edge: min(chi, below, above)."""
    out = []
    for i in range(struct["n_nodes"]):
        if struct["parent"][i] is None:
            out.append(1)
        else:
            out.append(int(min(chi, struct["below"][i], struct["above"][i])))
    return out


def node_local_dims(struct, bond):
    """``prod(shape[1:])`` per node: the size of one electronic row's tensor."""
    dims = []
    for i in range(struct["n_nodes"]):
        dim = 1
        for c in struct["children"][i]:
            dim *= bond[c]
        for p in struct["pbond"][i]:
            dim *= p
        dim *= bond[i]
        dims.append(int(dim))
    return dims


# ---------------------------------------------------------------------------
# Sharding layout
# ---------------------------------------------------------------------------


def w_shape(struct, pid, inode):
    """The TTNO node tensor's shape, which is what groups the pairs."""
    bonds = struct["mpo_bonds"][pid]
    shape = [int(bonds[c]) for c in struct["children"][inode]]
    for p in struct["pbond"][inode]:
        shape.extend([int(p), int(p)])
    shape.append(int(bonds[inode]))
    return tuple(shape)


def max_group_size(struct, pair_ids, inode):
    """Largest group of local pairs sharing a W shape at ``inode``."""
    counts = {}
    for pid in pair_ids:
        key = w_shape(struct, pid, inode)
        counts[key] = counts.get(key, 0) + 1
    return max(counts.values()) if counts else 0


def contiguous_layout(nset, ranks):
    base, rem = divmod(nset, ranks)
    counts = [base + (1 if r < rem else 0) for r in range(ranks)]
    displs = np.concatenate(([0], np.cumsum(counts[:-1]))).astype(int).tolist()
    return counts, displs


def resident_rows(struct, ranks):
    """Owned rows plus the ghost rows the active pairs reach into."""
    counts, displs = contiguous_layout(struct["nset"], ranks)
    out = []
    for r in range(ranks):
        owned = set(range(displs[r], displs[r] + counts[r]))
        ghost = set()
        for alpha, beta in struct["pairs"]:
            if alpha in owned and beta not in owned:
                ghost.add(beta)
        out.append((sorted(owned), sorted(ghost)))
    return out


def owned_pairs(struct, owned):
    owned = set(owned)
    return [pid for pid, (alpha, _) in enumerate(struct["pairs"]) if alpha in owned]


# ---------------------------------------------------------------------------
# The budget itself
# ---------------------------------------------------------------------------


def budget(struct, chi, ranks, krylov_block=24, stage=3):
    bond = bond_dims(struct, chi)
    dims = node_local_dims(struct, bond)
    dim_max = max(dims)
    inode_max = int(np.argmax(dims))
    nset = struct["nset"]

    whole_state_gb = nset * sum(dims) * COMPLEX / GIB

    if stage >= 3:
        layout = resident_rows(struct, ranks)
    else:
        # stages 1-2 keep every row on every rank
        layout = [(list(range(nset)), []) for _ in range(ranks)]

    rows = []
    for r in range(ranks):
        owned, ghost = layout[r]
        n_res = len(owned) + len(ghost)
        n_own = len(owned)
        pair_ids = owned_pairs(struct, owned) if stage >= 2 else list(range(len(struct["pairs"])))

        state_gb = n_res * sum(dims) * COMPLEX / GIB

        # Krylov: one allocated block of basis vectors over the owned rows of
        # the largest 1-site problem, plus w / res_local / vstart.
        krylov_gb = (krylov_block + 3) * n_own * dim_max * COMPLEX / GIB

        # hop scratch: ``y[beta_idx]`` and the contraction output, both
        # ``(n_pairs_in_group, dim)``.  The groups are the real ones -- keyed by
        # the W tensor's shape, exactly as ``MsTTNO._build_node_groups`` does --
        # and the maximum is taken over every node, not just the widest one,
        # because a node with a smaller ``dim`` can still hold more pairs in one
        # group.  Doubled once more for the opt_einsum intermediate.
        n_pairs_here = len(pair_ids)
        hop_bytes = 0
        for i in range(struct["n_nodes"]):
            biggest_group = max_group_size(struct, pair_ids, i)
            hop_bytes = max(hop_bytes, 2 * 2 * biggest_group * dims[i] * COMPLEX)
        hop_gb = hop_bytes / GIB

        # Environments, host side: two per edge per pair, (b, w, b).
        env_bytes = 0
        for pid in pair_ids:
            w = struct["mpo_bonds"][pid]
            for i in range(struct["n_nodes"]):
                if struct["parent"][i] is None:
                    env_bytes += 1 * int(w[i]) * 1 * COMPLEX
                else:
                    env_bytes += 2 * bond[i] * bond[i] * int(w[i]) * COMPLEX
        env_gb = env_bytes / GIB

        # Halo staging on the host: the ghost rows of the largest node, sent
        # and received, plus the same again inside every hop matvec.
        halo_gb = 2 * max(len(ghost), 1) * dim_max * COMPLEX / GIB

        rows.append(
            {
                "rank": r,
                "owned_rows": n_own,
                "ghost_rows": len(ghost),
                "resident_rows": n_res,
                "pairs": n_pairs_here,
                "device_state_gb": state_gb,
                "device_krylov_gb": krylov_gb,
                "device_hop_gb": hop_gb,
                "device_total_gb": state_gb + krylov_gb + hop_gb,
                "host_environ_gb": env_gb,
                "host_halo_gb": halo_gb,
            }
        )

    return {
        "chi": chi,
        "ranks": ranks,
        "stage": stage,
        "krylov_block": krylov_block,
        "nset": nset,
        "n_nodes": struct["n_nodes"],
        "n_pairs": len(struct["pairs"]),
        "max_bond": max(bond),
        "whole_state_gb": whole_state_gb,
        "largest_node": {
            "inode": inode_max,
            "row_dim": dim_max,
            "row_gb": dim_max * COMPLEX / GIB,
        },
        "per_rank": rows,
        "peak_device_gb": max(row["device_total_gb"] for row in rows),
        "peak_host_gb": max(row["host_environ_gb"] + row["host_halo_gb"] for row in rows),
        "sum_host_gb": sum(row["host_environ_gb"] + row["host_halo_gb"] for row in rows),
    }


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

# weitang-gpu02: 8 x V100-PCIE-32GB, 48 CPUs, 515000 MB.  A 4-GPU job takes
# half the node; the cgroup hands out AllowedRAMSpace=90 % of --mem.
DEVICE_GB = 32.0
DEVICE_USABLE_GB = 0.85 * DEVICE_GB  # CuPy pool fragmentation + cuBLAS workspace
HOST_REQUEST_GB = 250.0
HOST_USABLE_GB = 0.90 * HOST_REQUEST_GB


def format_report(reports):
    lines = []
    head = reports[0]
    lines.append(
        f"P3HT:PCBM multiset TTN, TreeX topology: {head['n_nodes']} tree nodes, "
        f"{head['nset']} electronic rows, {head['n_pairs']} active Hamiltonian blocks"
    )
    lines.append(
        f"device limit {DEVICE_GB:.0f} GiB/GPU (usable {DEVICE_USABLE_GB:.1f}); "
        f"host limit {HOST_REQUEST_GB:.0f} GiB requested (usable {HOST_USABLE_GB:.1f})"
    )
    lines.append("")
    header = (
        f"{'chi':>5} {'maxbond':>8} {'whole':>9} {'res.rows':>9} {'state':>8} "
        f"{'krylov':>8} {'hop':>7} {'DEV':>8} {'env(h)':>8} {'verdict':>10}"
    )
    lines.append(header)
    lines.append(
        f"{'':>5} {'':>8} {'GiB':>9} {'per rank':>9} {'GiB':>8} {'GiB':>8} "
        f"{'GiB':>7} {'GiB':>8} {'GiB':>8}"
    )
    lines.append("-" * len(header))
    for rep in reports:
        peak = max(rep["per_rank"], key=lambda row: row["device_total_gb"])
        fits = peak["device_total_gb"] <= DEVICE_USABLE_GB and rep["sum_host_gb"] <= HOST_USABLE_GB
        verdict = "fits" if fits else "OVER"
        lines.append(
            f"{rep['chi']:>5d} {rep['max_bond']:>8d} {rep['whole_state_gb']:>9.2f} "
            f"{peak['resident_rows']:>4d}/{rep['nset']:<4d} {peak['device_state_gb']:>8.2f} "
            f"{peak['device_krylov_gb']:>8.2f} {peak['device_hop_gb']:>7.2f} "
            f"{peak['device_total_gb']:>8.2f} {peak['host_environ_gb']:>8.2f} {verdict:>10}"
        )
    lines.append("")
    big = head["largest_node"]
    lines.append(
        f"largest 1-site local problem: node {big['inode']}, "
        f"one row = {big['row_dim']} elements ({big['row_gb'] * 1024:.1f} MiB) at chi={head['chi']}"
    )
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--chi", type=int, nargs="*", default=None)
    parser.add_argument("--ranks", type=int, default=4)
    # 112: the driver measured mean 69 and max 87 Lanczos iterations per local
    # solve at DT_FS=1.0 on the real Hamiltonian, and the basis is allocated in
    # one block, so the budget has to carry the depth the solver actually
    # reaches -- not a smaller nominal block size -- with some headroom above
    # the observed maximum.
    parser.add_argument("--krylov-block", type=int, default=112)
    parser.add_argument("--stage", type=int, default=3, choices=(1, 2, 3))
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    chis = args.chi if args.chi else [32, 64, 96, 128, 160, 192, 256]
    struct = measure_structure()
    reports = [
        budget(struct, chi, args.ranks, krylov_block=args.krylov_block, stage=args.stage)
        for chi in chis
    ]
    if args.json:
        json.dump(reports, sys.stdout, indent=2)
        sys.stdout.write("\n")
    else:
        print(format_report(reports))
    return 0


if __name__ == "__main__":
    sys.exit(main())
