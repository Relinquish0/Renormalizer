"""Native tensor-byte capacity calculation; does not allocate a wavefunction."""
import os
os.environ['RENO_NO_GPU'] = '1'
os.environ['RENO_LOG_LEVEL'] = '40'
from pathlib import Path
import sys
CODE=Path(__file__).resolve().parent
sys.path[:0]=[str(CODE/'source'),str(CODE)]
import json
import numpy as np
from holstein import HolsteinConfig,build_model
from holstein_tree import build_tree,dimensions,split_hamiltonian,topology
from renormalizer.tn import TTNO
from mpi_common import RowLayout

cfg=HolsteinConfig()
basis,models,offset=split_hamiltonian(build_model(cfg))
tree=build_tree(basis,cfg.nrow,cfg.ncol,cfg.max_bonddim)
dims=dimensions(tree,cfg.max_bonddim)
diag=TTNO(tree,models[0][0]);hop=TTNO(tree,models[0][1])
shapes=[n.shape for n in diag.node_list]
for alpha in (cfg.initial_site,cfg.n_sites-1):
 other=TTNO(tree,models[alpha][alpha]);assert [n.shape for n in other.node_list]==shapes
 del other
sizes=[int(np.prod([dims[tree.node_idx[c]] for c in node.children]+node.pbond_dims+[dims[i]]))*16 for i,node in enumerate(tree.node_list)]
one=sum(sizes)
def env(ttno):return sum(2*dims[i]**2*ttno.node_list[i].shape[-1]*16 for i in range(1,len(tree)))+8
pairs=[(a,b) for a in range(cfg.n_sites) for b in range(cfg.n_sites) if models[a][b]]
rows=[]
nranks=int(os.getenv('PLANNING_RANKS','4'))
for r in range(nranks):
 lay=RowLayout(cfg.n_sites,pairs,size=nranks,rank=r)
 nh=sum(lay.owns(a) and a!=b for a,b in pairs)
 st=one*lay.n_resident;op=lay.n_owned*sum(n.tensor.nbytes for n in diag.node_list)+nh*sum(n.tensor.nbytes for n in hop.node_list)
 en=lay.n_owned*env(diag)+nh*env(hop)
 rows.append(dict(rank=r,owned=lay.n_owned,ghost=lay.n_ghost,state_gib=st/2**30,operator_gib=op/2**30,environment_gib=en/2**30,structural_gib=(st+op+en)/2**30,largest_owned_vector_gib=max(sizes)*lay.n_owned/2**30))
total=sum(r['structural_gib'] for r in rows)
result=dict(config=cfg.as_dict(),tree={k:v for k,v in topology(tree,cfg.max_bonddim).items() if k!='nodes_description'},energy_offset=offset,by_rank=rows,structural_host_gib=total,planning_host_gib=1.25*total+8,one_checkpoint_tensor_gib=one*cfg.n_sites/2**30,two_checkpoints_tensor_gib=2*one*cfg.n_sites/2**30,native_TTNO_verified=True)
print(json.dumps(result,indent=2))
