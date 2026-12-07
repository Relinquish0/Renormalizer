"""Shape-only full-size compiler check; this is not an evolution benchmark."""
import argparse,importlib.util,json,math,pickle,resource,sys,time
from pathlib import Path
import numpy as np
from mpi_loader import load
p=argparse.ArgumentParser();p.add_argument('--engine',type=Path,required=True);p.add_argument('--repo',type=Path,required=True)
p.add_argument('--output',type=Path,required=True);args=p.parse_args();load(args.engine,args.repo)
name='renormalizer._core.mpi_mps';spec=importlib.util.spec_from_file_location(name,str(args.repo/'renormalizer/_core/mpi_mps.py'))
m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m)
n=441;d=8;chi=64;bonds=[min(chi,d**min(i,n-i)) for i in range(n+1)]
nodes=[m._Node() for _ in range(n)]
for i in range(n-1):nodes[i].children=[nodes[i+1]];nodes[i+1].parent=nodes[i]
state=m._Protocol();state.nset=n;state.node_list=nodes;state.node_idx={v:i for i,v in enumerate(nodes)}
state.postorder_list=lambda:list(reversed(nodes));state.ttns_list=[]
zero=np.array(0j)
for a in range(n):
    c=m._Protocol();c.node_list=[]
    for inode in range(n):
        site=n-1-inode;shape=(bonds[site],d,bonds[site+1]) if site else (d,bonds[1])
        c.node_list.append(m._Tensor(np.broadcast_to(zero,shape)))
    state.ttns_list.append(c)
pairs=[]
for a in range(n):
    neighbors={a}
    if a%21:neighbors.add(a-1)
    if a%21<20:neighbors.add(a+1)
    if a>=21:neighbors.add(a-21)
    if a<420:neighbors.add(a+21)
    pairs.extend((a,b) for b in sorted(neighbors))
operator=m._Protocol();operator.active_pairs_index=pairs;operator.pair_node_tensors=[]
identity=np.eye(d,dtype=complex)
for a,b in pairs:
    values=[]
    for inode in range(n):
        site=n-1-inode
        if a==b:
            shape=((1 if site==0 else 2),d,d,(1 if site==n-1 else 2));w=np.broadcast_to(zero,shape)
        else:w=identity.reshape(1,d,d,1)
        if site==0:w=w.reshape(w.shape[1:])
        values.append(w)
    operator.pair_node_tensors.append(values)
groups={}
for i,(a,b) in enumerate(pairs):groups.setdefault(a==b,[]).append(i)
operator.node_groups=[[dict(pair_ids=v) for v in groups.values()] for _ in range(n)]
operator.bond_groups=operator.node_groups
start=time.perf_counter();compiler=m._MpsCompiler(state,operator);program=compiler.compile();owners=compiler.register_sets()
packet=pickle.dumps((compiler.shapes,program,owners,compiler.persistent),protocol=4)
largest=max(math.prod(compiler.shapes[op['outputs'][0]])*n for op in program if op['kind']=='coupled')
assert largest<2**31 and sum(op['kind']=='coupled' for op in program)==4*n-2
result=dict(passed=True,kind='shape-only compiler check, no numerical evolution',N=n,D=d,chi=chi,
    pairs=len(pairs),registers=len(compiler.shapes),instructions=len(program),packet_bytes=len(packet),
    compile_seconds=time.perf_counter()-start,host_peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,
    max_global_local_vector=largest,state_logical_gib=n*sum(bonds[i]*d*bonds[i+1]*16 for i in range(n))/1024**3)
args.output.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
