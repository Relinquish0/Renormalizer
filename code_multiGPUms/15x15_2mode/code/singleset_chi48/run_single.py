"""Single-GPU singleset TTNS: one state and the complete Hamiltonian."""
import os,sys
from pathlib import Path
CODE=Path(__file__).resolve().parent;sys.path[:0]=[str(CODE/'source'),str(CODE)]
import mpi_common as common
common.configure_rank_gpu()
if common.RANK:os.environ['RENO_LOG_LEVEL']='30'
import json,time,traceback,hashlib
import numpy as np
from renormalizer.tn import TTNO
from renormalizer.tn import time_evolution as evolution
from renormalizer.utils import EvolveConfig,EvolveMethod,CompressConfig,CompressCriteria
from renormalizer.mps.backend import USE_GPU,xp
from renormalizer.utils.log import package_logger as logger
from holstein import HolsteinConfig
from holstein_tree import topology
from single_model import build,state,populations
from resources import Probe
import mpi_krylov_patch as krylov
import single_checkpoint
COMM,RANK,SIZE=common.COMM,common.RANK,common.SIZE

def write(path,value):
 tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)

class NoHalo:
 def exchange(self,value):return value

def install_solver():
 krylov.set_layout(krylov.KrylovLayout(1,1,NoHalo(),False,True))
 evolution.expm_krylov=krylov.expm_krylov_distributed


def main():
 cfg=HolsteinConfig();out=Path(os.environ['OUTPUT_DIR']);out.mkdir(parents=True,exist_ok=True)
 if USE_GPU:
  assert SIZE==1 and xp.cuda.runtime.getDeviceCount()==1
  assert (cfg.nrow,cfg.ncol,cfg.nu_max,cfg.max_bonddim)==(15,15,32,48)
  assert cfg.mode_frequencies==[.5,2.] and np.allclose(np.square(cfg.mode_couplings),[8/3,4/3],rtol=0,atol=1e-14)
  assert cfg.j==1 and not cfg.periodic and cfg.initial_site==112
  assert cfg.evolve_dt==.02 and cfg.nsteps==500
 assert SIZE==1, 'Production uses one native singleset state and complete Hamiltonian' 
 install_solver();start=time.perf_counter();probe=Probe(out)
 if not RANK:
  logger.info('SINGLESET TTNS: config=%s; one complete Hamiltonian, one native singleset state; electronic physical root has %d states',cfg.as_dict(),cfg.n_sites)
  write(out/'config.json',cfg.as_dict())
  logger.info('PHYSICS: omega=(0.5,2), g=(sqrt(8/3),sqrt(4/3)), S=lambda=4; each phonon mode has32 states0..31; chi48; dt=.02 x500 to t10; complete global wavefunctions at t5,t10.')
  write(out/'provenance.json',dict(ranks=SIZE,source_sha256={str(p.relative_to(CODE)):hashlib.sha256(p.read_bytes()).hexdigest() for p in CODE.rglob('*') if p.is_file() and p.suffix in ('.py','.slurm','.sh')}))
 tree,basis,groups,offset=build(cfg);terms=[op for owner,op in groups if owner%SIZE==RANK]
 if not terms:
  from renormalizer import Op
  terms=[Op('I',basis[0].dofs[0],0.)]
 operator=TTNO(tree,terms);ttns=state(tree,cfg)
 ttns.evolve_config=EvolveConfig(EvolveMethod.tdvp_ps,adaptive=False)
 ttns.compress_config=CompressConfig(CompressCriteria.fixed,max_bonddim=cfg.max_bonddim)
 dims=ttns.bond_dims
 layouts=COMM.gather(dict(rank=RANK,terms=len(terms),state_gib=sum(n.tensor.nbytes for n in ttns.node_list)/2**30,operator_gib=sum(n.tensor.nbytes for n in operator.node_list)/2**30),root=0)
 if not RANK:
  topo=topology(tree,cfg.max_bonddim);write(out/'topology.json',topo)
  logger.info('Tree: %s', {k:v for k,v in topo.items() if k!='nodes_description'})
  for desc in topo['nodes_description']:logger.info('TREE %s',json.dumps(desc))
  logger.info('Complete Hamiltonian and singleset state memory: %s; offset=%g; setup=%.3fs',layouts,offset,time.perf_counter()-start)
 times=[0.];occ=[populations(ttns)];history=[];calls=[0]
 start_step=0
 resume_path=os.getenv('RESUME_FROM','')
 if resume_path:
  resume_path=Path(resume_path).resolve()
  ttns,manifest=single_checkpoint.load(resume_path)
  assert manifest['config']==cfg.as_dict()
  assert np.isclose(manifest['energy_offset'],offset,rtol=0,atol=1e-12)
  ttns.evolve_config=EvolveConfig(EvolveMethod.tdvp_ps,adaptive=False)
  ttns.compress_config=CompressConfig(CompressCriteria.fixed,max_bonddim=cfg.max_bonddim)
  start_step=manifest['step'];parent=resume_path.parent.parent
  with np.load(parent/'observables.npz',allow_pickle=False) as old:
   times=old['time_series'][:start_step+1].tolist()
   occ=[a.copy() for a in old['e_occupations'][:start_step+1]]
  history=json.loads((parent/'step_stats.json').read_text())[:start_step]
  assert len(history)==start_step and len(times)==start_step+1
  np.testing.assert_allclose(populations(ttns),occ[-1],rtol=0,atol=1e-12)
 old1,old0=evolution.evolve_1site,evolution.evolve_0site
 def record_local(old):
  def wrapped(*args,**kwargs):
   value,j=old(*args,**kwargs);calls[0]+=1
   if calls[0]%128==0:
    memory=COMM.gather(probe.record('local-'+str(calls[0])),root=0)
    if not RANK:
     write(out/'local_progress.json',dict(calls=calls[0],step=len(history)+1,maximum_iterations=krylov.STATS.max_iterations,basis_capacity_peak=krylov.STATS.max_basis_rows,memory=memory))
     logger.info('Local solve %d step=%d j=%d capacity=%d GPU GiB=%s',calls[0],len(history)+1,j,krylov.STATS.max_basis_rows,[round(x['sampled_peak']['gpu_device_used_gib'],3) for x in memory])
   return value,j
  return wrapped
 evolution.evolve_1site=record_local(old1);evolution.evolve_0site=record_local(old0)
 yy,xx=np.indices((cfg.nrow,cfg.ncol));y0,x0=divmod(cfg.initial_site,cfg.ncol);r2=((yy-y0)**2+(xx-x0)**2).ravel()
 def save(status):
  if RANK:return
  a=np.asarray(occ);tmp=out/'observables.tmp.npz'
  np.savez(tmp,time_series=times,e_occupations=a,r_square=a@r2,rmsd=np.sqrt(np.maximum(0,a@r2)),config_json=json.dumps(cfg.as_dict()),method='singleset_ttns',energy_offset=offset)
  tmp.replace(out/'observables.npz');write(out/'step_stats.json',history)
  write(out/'progress.json',dict(status=status,steps_done=len(history),latest_time=times[-1],config=cfg.as_dict()))
 save('running')
 for step in range(start_step+1,cfg.nsteps+1):
  COMM.Barrier();tic=time.perf_counter()
  ttns=ttns.evolve(operator,cfg.evolve_dt)
  p=populations(ttns)
  assert np.isfinite(p).all() and np.isclose(p.sum(),1,rtol=0,atol=1e-8)
  assert ttns.bond_dims==dims
  all_p=COMM.allgather(p);assert max(np.max(abs(p-q)) for q in all_p)<1e-10
  times.append(step*cfg.evolve_dt);occ.append(p)
  memory=COMM.gather(probe.record('step-'+str(step)),root=0)
  elapsed=time.perf_counter()-tic
  history.append(dict(step=step,time=times[-1],wall_seconds=elapsed,population_sum=float(p.sum()),krylov_max=krylov.STATS.max_iterations))
  if not RANK:
   write(out/f'memory_step-{step}.json',memory)
   logger.info('step %d complete, time cost %.3fs, t=%g, population sum %.12f',step,elapsed,times[-1],p.sum())
  if any(np.isclose(times[-1],t,rtol=0,atol=1e-12) for t in (5.,10.)):
   save('checkpointing')
   if not RANK:single_checkpoint.save(ttns,cfg,out/'checkpoints'/f't{round(times[-1])}',step,times[-1],offset)
   COMM.Barrier()
  save('running')
  deadline=float(os.getenv('REPRO_JOB_END_EPOCH',os.getenv('SLURM_JOB_END_TIME','inf')))
  segment=int(os.getenv('REPRO_SEGMENT_STEPS','0'))
  if step<cfg.nsteps and (deadline-time.time()<float(os.getenv('RECOVERY_MARGIN_SECONDS','14400')) or (segment and step-start_step>=segment)):
   directory=out/'checkpoints'/('recovery_%06d'%step)
   single_checkpoint.save(ttns,cfg,directory,step,times[-1],offset)
   save('continuation_required')
   write(out/'continuation_request.json',dict(checkpoint=str(directory),step=step,time=times[-1],config=cfg.as_dict()))
   probe.close();return
 save('complete')
 if not RANK:write(out/'summary.json',dict(ok=True,steps=cfg.nsteps,latest_time=times[-1],wall_seconds=time.perf_counter()-start))
 probe.close()

if __name__=='__main__':
 try:main()
 except BaseException:
  p=Path(os.getenv('OUTPUT_DIR','.'));p.mkdir(parents=True,exist_ok=True);(p/f'error_rank{RANK}.txt').write_text(traceback.format_exc());traceback.print_exc()
  if SIZE>1:COMM.Abort(1)
  raise
