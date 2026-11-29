"""Spatial binary tree with two physical phonon leaves below each site."""
import numpy as np
from renormalizer.model.basis import BasisDummy
from renormalizer.tn import BasisTree, TreeNodeBasis
from renormalizer.tn.multiset_ttn import MsTTNS, MsTreeNodeTensor
from renormalizer.tn.node import copy_connection


def split_hamiltonian(model):
    """Use the native electronic decomposition without constructing any MPS/MPO.

    MultisetModel.__init__ eagerly creates the full MPS operator and all its
    CUDA templates even with auto_init=False. TTNS needs only its term splitter.
    """
    from renormalizer.multiset.multiset_model import MultisetModel
    from renormalizer import Op
    split = object.__new__(MultisetModel)
    split.model = model
    split.N_electron = model.n_edofs
    split.electron_index = {dof: i for i, dof in enumerate(model.e_dofs)}
    split.basis_set = [b for b in model.basis if not b.is_electron]
    split.MsOp = [[[] for _ in range(split.N_electron)] for _ in range(split.N_electron)]
    split.SplitHamTerm()
    # Same FC reference-energy shift as the MPS job: changes only global phase.
    offset = sum(float(split.basis_set[next(i for i, b in enumerate(split.basis_set)
                                            if op.dofs[0] in b.dofs)].op_mat(op)[0, 0])
                 for op in split.MsOp[0][0])
    for alpha in range(split.N_electron):
        split.MsOp[alpha][alpha] = split.MsOp[alpha][alpha] + [Op('I', split.basis_set[0].dofs[0], -offset)]
    return split.basis_set, split.MsOp, offset


def build_tree(basis, nrow, ncol, chi):
    assert len(basis) == 2 * nrow * ncol

    def branch(r0, r1, c0, c1):
        sites = tuple(r * ncol + c for r in range(r0, r1) for c in range(c0, c1))
        if len(sites) == 1:
            node = TreeNodeBasis(BasisDummy(('site_pair', sites[0])), chi)
            node.kind = 'site_pair'
            children = [TreeNodeBasis(basis[2*sites[0]+mode], chi) for mode in range(2)]
            for mode, leaf in enumerate(children):
                leaf.sites = sites
                leaf.kind = 'phonon'
                leaf.mode = mode
            node.add_children(children)
        else:
            node = TreeNodeBasis(BasisDummy(('binary', r0, r1, c0, c1)), chi)
            node.kind = 'spatial'
            if r1 - r0 >= c1 - c0 and r1 - r0 > 1:
                middle = (r0 + r1) // 2
                children = [branch(r0, middle, c0, c1), branch(middle, r1, c0, c1)]
            else:
                middle = (c0 + c1) // 2
                children = [branch(r0, r1, c0, middle), branch(r0, r1, middle, c1)]
            node.add_children(children)
        node.sites = sites
        return node

    root = branch(0, nrow, 0, ncol)
    root.bond_dim = 1
    return BasisTree(root)


def dimensions(tree, chi):
    # For tiny exact-validation models, respect the finite Hilbert spaces.
    hilbert = {}
    for node in tree.postorder_list():
        h = int(np.prod(node.pbond_dims))
        for child in node.children:
            h *= hilbert[child]
        hilbert[node] = h
    total = hilbert[tree.root]
    return [1 if node is tree.root else min(chi, hilbert[node], total // hilbert[node])
            for node in tree.node_list]


def initial_state(tree, resident, initial_site, chi, seed=20261105, perturbation=1e-10):
    """Allocate each resident node once; no list of copied full component trees."""
    dims = dimensions(tree, chi)
    nodes = []
    for inode, bn in enumerate(tree.node_list):
        target = dims[inode]
        child_dims = [dims[tree.node_idx[c]] for c in bn.children]
        shape = tuple(child_dims + bn.pbond_dims + [target])
        batch = np.empty((len(resident),) + shape, dtype=np.complex128)
        local = int(np.prod(shape[:-1]))
        base = np.zeros((local, target), dtype=np.complex128)
        base[0, 0] = 1
        if target > 1:
            if not bn.children:
                base[:target] = np.eye(target)
            elif getattr(bn, 'kind', None) == 'site_pair':
                # Both modes must be represented in the initially unoccupied
                # Schmidt directions. Ordering by total quanta keeps the
                # vacuum and single excitations of BOTH modes exactly.
                tuples = sorted(np.ndindex(*child_dims), key=lambda x: (sum(x), x))
                for column, indices in enumerate(tuples[:target]):
                    base[np.ravel_multi_index(indices, child_dims), column] = 1
            else:
                rng = np.random.RandomState(seed + inode)
                q, _ = np.linalg.qr(rng.normal(size=(local - 1, target - 1)))
                base[1:, 1:] = q
        base = base.reshape(shape)
        focus = []
        for which, dim in enumerate(child_dims):
            if dim >= target:
                f = np.zeros(shape, dtype=np.complex128)
                for k in range(target):
                    idx = [0] * len(shape)
                    idx[which], idx[-1] = k, k
                    f[tuple(idx)] = 1
                focus.append(f)
            else:
                focus.append(base)
        for slot, alpha in enumerate(resident):
            if bn is tree.root:
                rng = np.random.RandomState(seed + 100000 + alpha)
                noise = rng.normal(size=shape) + 1j * rng.normal(size=shape)
                noise.flat[0] = 0
                norm = np.linalg.norm(noise.ravel())
                batch[slot] = perturbation * noise / norm if norm else noise
                batch[slot].flat[0] = 1
                batch[slot] /= np.linalg.norm(batch[slot].ravel())
                if alpha != initial_site:
                    batch[slot] *= 1e-10
            else:
                chosen = base
                if getattr(bn, 'kind', None) != 'site_pair':
                    for which, child in enumerate(bn.children):
                        if alpha in child.sites:
                            chosen = focus[which]
                            break
                batch[slot] = chosen
        nodes.append(MsTreeNodeTensor(batch, np.zeros((target, tree.qn_size), dtype=int)))
    root = copy_connection(tree.node_list, nodes)
    state = MsTTNS(tree, nset=len(resident), root=root)
    state.check_canonical()
    assert state.bond_dims == dims
    return state


def topology(tree, chi):
    dims = dimensions(tree, chi)
    return dict(nodes=len(tree), leaves=sum(not n.children for n in tree.node_list),
                maximum_children=max(len(n.children) for n in tree.node_list),
                depth=max(len(n.ancestors) - 1 for n in tree.node_list),
                edge_dimensions=sorted(set(dims[1:])), requested_chi=chi,
                nodes_description=[dict(inode=i, sites=list(n.sites),
                                        children=[tree.node_idx[c] for c in n.children],
                                        parent_dim=dims[i], physical_dims=n.pbond_dims,
                                        kind=getattr(n, 'kind', 'unknown'),
                                        mode=getattr(n, 'mode', None), dofs=[repr(x) for x in n.dofs])
                                   for i, n in enumerate(tree.node_list)])
