"""One TTNS in the N-state one-electron Hilbert space and all N phonons."""
import numpy as np
from renormalizer import Op
from renormalizer.model import BasisMultiElectron, BasisSHO, Model
from renormalizer.tn import BasisTree, TreeNodeBasis, TTNS
from renormalizer.tn.node import TreeNodeTensor,copy_connection
from holstein import HolsteinConfig,build_2d_j_matrix
from holstein_tree import build_tree,dimensions,initial_state,topology


def build(cfg):
 electron=BasisMultiElectron(list(range(cfg.n_sites)),[0]*cfg.n_sites)
 phonons=[BasisSHO((i,m),w,cfg.nu_max) for i in range(cfg.n_sites) for m,w in enumerate(cfg.mode_frequencies)]
 vibrational=build_tree(phonons,cfg.nrow,cfg.ncol,cfg.max_bonddim)
 root=TreeNodeBasis(electron,1);root.kind='electronic';root.sites=tuple(range(cfg.n_sites))
 vibrational.root.bond_dim=cfg.max_bonddim
 root.add_child(vibrational.root);tree=BasisTree(root)
 groups=[]
 for i in range(cfg.n_sites):
  for m,(w,g) in enumerate(zip(cfg.mode_frequencies,cfg.mode_couplings)):
   groups.append((i,Op(r'b^\dagger b',(i,m),w)))
   groups.append((i,Op(r'a^\dagger a',i)*Op(r'b^\dagger + b',(i,m),-g*w)))
 matrix=build_2d_j_matrix(cfg.nrow,cfg.ncol,cfg.j,cfg.periodic)
 for i,j in zip(*np.nonzero(matrix)):
  groups.append((int(i),Op(r'a^\dagger a',[int(i),int(j)],float(matrix[i,j]))))
 offset=.5*cfg.n_sites*sum(cfg.mode_frequencies)+sum(g*g*w for g,w in zip(cfg.mode_couplings,cfg.mode_frequencies))
 return tree,[electron]+phonons,groups,offset


def state(tree,cfg):
 # Spatial binary phonon directions use the reference initializer. All-electronic
 # amplitudes are encoded in ONE electronic root, not N independent trees.
 batch=initial_state(tree,[cfg.initial_site],cfg.initial_site,cfg.max_bonddim)
 nodes=[TreeNodeTensor(n.tensor[0].copy(),n.qn.copy()) for n in batch.node_list]
 result=TTNS(tree,root=copy_connection(tree.node_list,nodes))
 rng=np.random.RandomState(20261108)
 noise=rng.normal(size=result.root.shape)+1j*rng.normal(size=result.root.shape)
 noise[0,cfg.initial_site,0]=0
 result.root.tensor=1e-10*noise/np.linalg.norm(noise)
 result.root.tensor[0,cfg.initial_site,0]=1
 result.root.tensor/=np.linalg.norm(result.root.tensor)
 result.check_canonical();return result


def populations(ttns):
 assert ttns.root.tensor.shape[-1]==1
 return np.sum(np.abs(ttns.root.tensor)**2,axis=(0,2))*abs(ttns.coeff)**2
