# -*- coding: utf-8 -*-

"""The P3HT ``Tree`` topology used for the ``Tree`` curve in figure 7.

The source topology is ``build_tree5`` in
``plot/251103_mctdh_repo/main/run.py``.  The singleset tree has three root
branches: F/R vibrations, the electronic basis, and OT vibrations.  In a
multiset wavefunction the electronic state is the component index, so this
version removes exactly that electronic leaf and retains the two vibrational
branches unchanged.

``chi`` is the maximum virtual dimension.  As in the source Tree calculation,
selected terminal OT(11--13) branches use ``max(chi // 8, 16)`` while the
remaining virtual bonds use ``chi``.
"""

from typing import Dict, List

from renormalizer.model.basis import BasisDummy
from renormalizer.tn import BasisTree, TreeNodeBasis


TREE_REFERENCE = "tree5_reference"


def _dof_name(basis):
    dof = basis.dofs[0]
    if isinstance(dof, tuple) and len(dof) == 1:
        return dof[0]
    return dof


def _perfect_four(
    children: List[TreeNodeBasis], label, parent_dim: int, child_dim: int
) -> TreeNodeBasis:
    if len(children) != 4:
        raise ValueError(f"perfect-four subtree requires 4 children, got {len(children)}")
    root = TreeNodeBasis(BasisDummy((label, 1)), parent_dim)
    left = TreeNodeBasis(BasisDummy((label, 2)), child_dim)
    right = TreeNodeBasis(BasisDummy((label, 3)), child_dim)
    root.add_children([left, right])
    left.add_children(children[:2])
    right.add_children(children[2:])
    return root


def build_tree_basis_tree(
    basis_list,
    n_ot: int,
    n_mode: int,
    max_bonddim: int,
) -> BasisTree:
    """Build figure-7 ``Tree`` (source ``tree_type=5``) without electronics."""
    if n_ot != 13 or n_mode != 8:
        raise ValueError("the published P3HT Tree topology requires 13 OT sites x 8 modes")
    chi = int(max_bonddim)
    if chi < 1:
        raise ValueError("max_bonddim must be positive")
    # The published Tree profile keeps the terminal OT11--13 branches at at
    # least 16 for the production chi values (32 and above).  For convergence
    # tests below 16, however, ``chi`` must remain the global upper bound;
    # otherwise a nominal chi=8 calculation silently contains dimension-16
    # bonds and is not a chi=8 data point.
    chi_small = min(chi, max(chi // 8, 16))

    by_name: Dict[str, object] = {_dof_name(basis): basis for basis in basis_list}

    def require(name):
        if name not in by_name:
            raise KeyError(f"basis {name!r} missing from the model")
        return by_name[name]

    basis_f = [require(f"F{i}") for i in range(1, 9)]
    basis_ot = {
        site: [require(f"OT{site}_m{mode}") for mode in range(1, 9)]
        for site in range(1, 14)
    }

    # F/R branch: two balanced four-mode F subtrees beside R.
    f_nodes = [TreeNodeBasis(basis, chi) for basis in basis_f]
    f_first = _perfect_four(f_nodes[:4], "F1 to F4", chi, chi)
    f_second = _perfect_four(f_nodes[4:], "F5 to F8", chi, chi)
    f_root = TreeNodeBasis(BasisDummy("Vib F"), chi)
    f_root.add_children([f_first, f_second])
    node_f_r = TreeNodeBasis(BasisDummy("F/R"), chi)
    node_f_r.add_children([f_root, TreeNodeBasis(require("R"), chi)])

    # OT low-frequency modes are m3..m8.  Keep the source child order exactly:
    # its first virtual child holds m6..m8 and its second holds m3..m5 (the
    # historical dummy labels say "1-3"/"4-6", but labels do not carry DOFs).
    # Sites 11--13 carry the smaller published bonds.
    low_site_roots = []
    for site in range(1, 14):
        site_dim = chi_small if site in (11, 12, 13) else chi
        site_root = TreeNodeBasis(BasisDummy(f"OT{site} low"), site_dim)
        first = TreeNodeBasis(BasisDummy(f"OT{site} 1-3 low"), chi_small)
        second = TreeNodeBasis(BasisDummy(f"OT{site} 4-6 low"), chi_small)
        first.add_children(
            [TreeNodeBasis(basis_ot[site][mode - 1], chi_small) for mode in (6, 7, 8)]
        )
        second.add_children(
            [TreeNodeBasis(basis_ot[site][mode - 1], chi_small) for mode in (3, 4, 5)]
        )
        site_root.add_children([first, second])
        low_site_roots.append(site_root)

    low_1_2 = TreeNodeBasis(BasisDummy("OT 1-2 low"), chi).add_children(low_site_roots[0:2])
    low_3_4 = TreeNodeBasis(BasisDummy("OT 3-4 low"), chi).add_children(low_site_roots[2:4])
    low_5_6 = TreeNodeBasis(BasisDummy("OT 5-6 low"), chi).add_children(low_site_roots[4:6])
    low_7_8 = TreeNodeBasis(BasisDummy("OT 7-8 low"), chi).add_children(low_site_roots[6:8])
    low_1_4 = TreeNodeBasis(BasisDummy("OT 1-4 low"), chi).add_children([low_1_2, low_3_4])
    low_5_8 = TreeNodeBasis(BasisDummy("OT 5-8 low"), chi).add_children([low_5_6, low_7_8])
    low_9_10 = TreeNodeBasis(BasisDummy("OT 9-10 low"), chi).add_children(low_site_roots[8:10])
    low_11_13 = TreeNodeBasis(BasisDummy("OT 11-13 low"), chi_small).add_children(low_site_roots[10:13])
    low_1_8 = TreeNodeBasis(BasisDummy("OT 1-8 low"), chi).add_children([low_1_4, low_5_8])
    low_9_13 = TreeNodeBasis(BasisDummy("OT 9-13 low"), chi).add_children([low_9_10, low_11_13])
    low_root = TreeNodeBasis(BasisDummy("OT low"), chi).add_children([low_1_8, low_9_13])

    # OT high-frequency modes are m1 and m2.  Sites 1--10 are paired before
    # entering the two large branches; sites 11--13 form a ternary branch.
    high_pair_roots = []
    for first_site in (1, 3, 5, 7, 9):
        leaves = [
            TreeNodeBasis(basis_ot[site][mode - 1], chi)
            for site in (first_site, first_site + 1)
            for mode in (1, 2)
        ]
        high_pair_roots.append(
            _perfect_four(leaves, f"OT {first_site}-{first_site + 1} high", chi, chi)
        )
    high_1_8 = _perfect_four(high_pair_roots[:4], "OT 1-8 high", chi, chi)

    high_11_13 = TreeNodeBasis(BasisDummy("OT 11-13 high"), chi_small)
    high_11_13_sites = []
    for site in (11, 12, 13):
        site_root = TreeNodeBasis(BasisDummy(f"OT {site} high"), chi_small)
        site_root.add_children(
            [TreeNodeBasis(basis_ot[site][mode - 1], chi_small) for mode in (1, 2)]
        )
        high_11_13_sites.append(site_root)
    high_11_13.add_children(high_11_13_sites)

    high_9_13 = TreeNodeBasis(BasisDummy("OT 9-13 high"), chi)
    high_9_13.add_children([high_pair_roots[4], high_11_13])
    high_root = TreeNodeBasis(BasisDummy("OT high"), chi)
    high_root.add_children([high_1_8, high_9_13])

    node_ot = TreeNodeBasis(BasisDummy("OT"), chi)
    node_ot.add_children([low_root, high_root])

    # The source root's middle electronic child is intentionally absent: its
    # role is carried by the multiset row index.
    root = TreeNodeBasis(BasisDummy("root"), 1)
    root.add_children([node_f_r, node_ot])
    return BasisTree(root)


__all__ = ["TREE_REFERENCE", "build_tree_basis_tree"]
