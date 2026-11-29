"""Independent Fock Hamiltonian, distributed propagation and checkpoint check."""
import os,sys
from pathlib import Path
CODE=Path(__file__).resolve().parent;sys.path[:0]=[str(CODE/'source'),str(CODE)]
import mpi_common as common
common.configure_rank_gpu()
import numpy as np,json
from scipy.linalg import eigh
from renormalizer.tn import TTNO
from renormalizer.utils import EvolveConfig,EvolveMethod
from holstein import HolsteinConfig,build_2d_j_matrix
from single_model import build,state,populations
from run_single import install_solver
import single_checkpoint
nsteps=int(os.getenv('VALIDATE_STEPS','8'))
os.environ.update(NROW='1',NCOL='4',NU_MAX='2',MAX_BONDDIM='16',INITIAL_SITE='1',EVOLVE_DT='.02',NSTEPS=str(nsteps))
cfg=HolsteinConfig();tree,basis,groups,offset=build(cfg)
op=TTNO(tree,[term for owner,term in groups if owner%common.SIZE==common.RANK])
dim=2**8
local=op.todense(order=basis).reshape(4*dim,4*dim)
h=np.empty_like(local);common.COMM.Allreduce(local,h)
number=np.diag([0.,1.]);ladder=np.array([[0.,1.],[0.,0.]])
def lift(a,mode):
 result=np.ones((1,1))
 for k in range(8):result=np.kron(result,a if k==mode else np.eye(2))
 return result
vib=sum(cfg.mode_frequencies[k%2]*lift(number,k) for k in range(8))
want=np.kron(build_2d_j_matrix(1,4,1.),np.eye(dim))
for i in range(4):
 sl=slice(i*dim,(i+1)*dim);want[sl,sl]+=vib
 for m,(g,w) in enumerate(zip(cfg.mode_couplings,cfg.mode_frequencies)):want[sl,sl]-=g*w*lift(ladder+ladder.T,2*i+m)
err=np.max(abs(want-h));assert err<1e-12,err
psi=state(tree,cfg);psi.evolve_config=EvolveConfig(EvolveMethod.tdvp_ps,adaptive=False)
expected=psi.todense(order=basis).ravel();e,u=eigh(want);prop=(u*np.exp(-.02j*e))@u.T
install_solver();worst=0
for k in range(nsteps):
 psi=psi.evolve(op,.02);expected=prop@expected
 actual=psi.coeff*psi.todense(order=basis).ravel();delta=np.linalg.norm(actual-expected);worst=max(worst,delta);assert delta<1e-8,delta
 assert np.allclose(populations(psi),np.sum(abs(actual.reshape(4,dim))**2,axis=1),rtol=0,atol=1e-10)
cp=os.getenv('VALIDATION_CHECKPOINT_DIR')
if cp and common.RANK==0:
 single_checkpoint.save(psi,cfg,cp,nsteps,nsteps*.02,offset)
 restored,_=single_checkpoint.load(cp);assert np.linalg.norm(restored.coeff*restored.todense(order=basis).ravel()-actual)<1e-12
common.COMM.Barrier()
if common.RANK==0:print(json.dumps(dict(ok=True,method='native_singleset_ttns',ranks=common.SIZE,hamiltonian_max_error=float(err),full_wavefunction_max_error=float(worst),checkpoint_roundtrip=bool(cp),propagation_steps=nsteps),indent=2))
