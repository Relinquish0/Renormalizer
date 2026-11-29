import os,sys,json,gc
os.environ['RENO_NO_GPU']='1';os.environ['RENO_LOG_LEVEL']='40'
from pathlib import Path
CODE=Path(__file__).resolve().parent;sys.path[:0]=[str(CODE/'source'),str(CODE)]
import numpy as np
from renormalizer.tn import TTNO
from holstein import HolsteinConfig
from holstein_tree import dimensions
from single_model import build
cfg=HolsteinConfig();tree,basis,groups,offset=build(cfg);dims=dimensions(tree,cfg.max_bonddim)
one=sum(int(np.prod([dims[tree.node_idx[c]] for c in node.children]+node.pbond_dims+[dims[i]]))*16 for i,node in enumerate(tree.node_list))
rows=[]
ranks=int(os.getenv("PREFLIGHT_RANKS","1"))
for rank in range(ranks):
 op=TTNO(tree,[term for owner,term in groups if owner%ranks==rank])
 size=sum(n.tensor.nbytes for n in op.node_list)
 env=sum(2*dims[i]**2*op.node_list[i].shape[-1]*16 for i in range(1,len(tree)))+8
 rows.append(dict(rank=rank,state_gib=one/2**30,operator_gib=size/2**30,environment_gib=env/2**30,structural_gib=(one+size+env)/2**30,max_operator_node_gib=max(n.tensor.nbytes for n in op.node_list)/2**30))
 del op;gc.collect()
print(json.dumps(dict(config=cfg.as_dict(),ranks=ranks,method='singleset_ttns',electronic_physical_dimension=cfg.n_sites,tree_nodes=len(tree),phonon_leaves=len(cfg.mode_frequencies)*cfg.n_sites,by_rank=rows,total_host_structural_gib=sum(r['structural_gib'] for r in rows),checkpoint_tensor_gib=one/2**30,planning_host_gib=max(16.,sum(r["structural_gib"] for r in rows)*2+8),tree=dict(nodes=len(tree),leaves=len(cfg.mode_frequencies)*cfg.n_sites,maximum_children=max(len(n.children) for n in tree.node_list),edge_dimensions=sorted(set(dims[1:]))),native_electronic_root=True),indent=2))
