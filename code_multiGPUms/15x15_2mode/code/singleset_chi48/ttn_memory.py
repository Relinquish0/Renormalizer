"""Keep only the currently visited TTNO nodes/expressions on the GPU."""
from collections import OrderedDict
import numpy as np
from renormalizer.mps.backend import xp


class NodeExpressionCache(dict):
    """Expressions embed device constants: discard them on a node change."""
    def __init__(self):
        super().__init__()
        self.inode = None

    def get(self, key, default=None):
        if key[1] != self.inode:
            self.clear()
            self.inode = key[1]
        return super().get(key, default)


class DeviceNodeGroups:
    def __init__(self, groups, nset):
        self.host = groups
        self.nset = nset
        self.cache = OrderedDict()

    def __len__(self):
        return len(self.host)

    def __getitem__(self, inode):
        if inode not in self.cache:
            device = []
            for g in self.host[inode]:
                alpha = np.asarray(g['alpha_idx'], dtype=np.int64)
                scatter = np.zeros((self.nset, len(alpha)), dtype=g['W'][0].real.dtype)
                scatter[alpha, np.arange(len(alpha))] = 1
                device.append(dict(pair_ids=tuple(g['pair_ids']),
                                   alpha_idx=xp.asarray(alpha),
                                   beta_idx=xp.asarray(g['beta_idx'], dtype=np.int64),
                                   S=xp.asarray(scatter),
                                   W=xp.asarray(np.stack(g['W'])), n_pairs=len(alpha)))
            self.cache[inode] = device
            while len(self.cache) > 2:
                self.cache.popitem(last=False)
        self.cache.move_to_end(inode)
        return self.cache[inode]

    def device_bytes(self):
        return sum(x.nbytes for groups in self.cache.values() for group in groups
                   for x in group.values() if hasattr(x, 'nbytes'))


def install():
    from renormalizer.tn.multiset_ttn import MsTTNO
    original = MsTTNO.__init__

    def groups(self):
        nodes = []
        for inode in range(len(self.active_pair_ttnos[0])):
            current = {}
            for pid, (alpha, beta) in enumerate(self.active_pairs_index):
                w = self.pair_node_tensors[pid][inode]
                g = current.setdefault(tuple(w.shape), dict(pair_ids=[], alpha_idx=[], beta_idx=[], W=[]))
                for key, value in (('pair_ids', pid), ('alpha_idx', alpha), ('beta_idx', beta), ('W', w)):
                    g[key].append(value)
            nodes.append([current[key] for key in sorted(current)])
        return DeviceNodeGroups(nodes, self.nset)

    def init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        self.hop_expr_cache = NodeExpressionCache()

    MsTTNO._build_node_groups = groups
    MsTTNO.__init__ = init
