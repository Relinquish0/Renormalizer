"""Complete native singleset TTNS checkpoint, root electron + phonon tree."""
from pathlib import Path
import hashlib,json,os
import numpy as np
from renormalizer.tn import TTNS
from renormalizer.tn.node import TreeNodeTensor,copy_connection
from holstein import HolsteinConfig
from holstein_tree import topology
from single_model import build


def save(ttns,cfg,directory,step,time,offset):
 directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
 topo=topology(ttns.basis,cfg.max_bonddim)
 arrays={f'node_{i}':n.tensor for i,n in enumerate(ttns.node_list)}
 arrays.update({f'qn_{i}':n.qn for i,n in enumerate(ttns.node_list)})
 arrays.update(coefficient=np.asarray(ttns.coeff),qntot=ttns.qntot,step=step,time=time,energy_offset=offset,config_json=json.dumps(cfg.as_dict()))
 path=directory/'wavefunction.npz';tmp=directory/'wavefunction.npz.tmp'
 with tmp.open('wb') as f:np.savez(f,**arrays);f.flush();os.fsync(f.fileno())
 tmp.replace(path)
 h=hashlib.sha256()
 with path.open('rb') as f:
  for chunk in iter(lambda:f.read(8*1024**2),b''):h.update(chunk)
 manifest=dict(complete=True,method='singleset_ttns',config=cfg.as_dict(),step=step,time=time,energy_offset=offset,coefficient=[complex(ttns.coeff).real,complex(ttns.coeff).imag],file=path.name,bytes=path.stat().st_size,sha256=h.hexdigest(),topology=topo,phase_convention='stored H-offset; multiply coefficient by exp(-i*offset*time) to recover physical phase')
 tmp=directory/'manifest.json.tmp';tmp.write_text(json.dumps(manifest,indent=2)+'\n');tmp.replace(directory/'manifest.json');return manifest


def load(directory,verify=True,physical_phase=False):
 directory=Path(directory);m=json.loads((directory/'manifest.json').read_text());data=m['config']
 cfg=object.__new__(HolsteinConfig)
 for k in ('nrow','ncol','omega_0','nu_max','max_bonddim','evolve_dt','nsteps','initial_site','periodic','mode_frequencies','mode_couplings'):setattr(cfg,k,data[k])
 cfg.j=data['J'];cfg.g=data['g'];tree,_,_,_=build(cfg)
 path=directory/m['file']
 if verify:
  h=hashlib.sha256()
  with path.open('rb') as f:
   for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
  assert h.hexdigest()==m['sha256']
 with np.load(path,allow_pickle=False) as z:
  nodes=[TreeNodeTensor(z[f'node_{i}'].copy(),z[f'qn_{i}'].copy()) for i in range(len(tree))]
  ttns=TTNS(tree,root=copy_connection(tree.node_list,nodes));ttns.coeff=complex(z['coefficient'])
 if physical_phase:ttns.coeff*=np.exp(-1j*m['energy_offset']*m['time'])
 return ttns,m
