"""Single-mode singleset versus an independent truncated Fock Hamiltonian."""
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
nsteps=int(os.getenv('VALIDATE_STEPS','8'))
os.environ.update(NROW='1',NCOL='4',NU_MAX='3',MAX_BONDDIM='24',INITIAL_SITE='1',EVOLVE_DT='.02',NSTEPS=str(nsteps))
cfg=HolsteinConfig();assert common.SIZE==1 and cfg.mode_frequencies==[1.] and cfg.mode_couplings==[2.]
tree,basis,groups,offset=build(cfg);op=TTNO(tree,[term for _,term in groups])
n=cfg.nu_max;dim=n**cfg.n_sites
h=op.todense(order=basis).reshape(cfg.n_sites*dim,cfg.n_sites*dim)
number=np.diag(np.arange(n,dtype=float));ladder=np.diag(np.sqrt(np.arange(1,n,dtype=float)),1)
def lift(a,mode):
 result=np.ones((1,1))
 for k in range(cfg.n_sites):result=np.kron(result,a if k==mode else np.eye(n))
 return result
vib=sum(cfg.omega_0*lift(number,k) for k in range(cfg.n_sites))
want=np.kron(build_2d_j_matrix(1,cfg.n_sites,1.),np.eye(dim))
for i in range(cfg.n_sites):
 sl=slice(i*dim,(i+1)*dim);want[sl,sl]+=vib-cfg.g*cfg.omega_0*lift(ladder+ladder.T,i)
err=float(np.max(abs(want-h)));assert err<1e-12,err
psi=state(tree,cfg);psi.evolve_config=EvolveConfig(EvolveMethod.tdvp_ps,adaptive=False)
expected=psi.coeff*psi.todense(order=basis).ravel();e,u=eigh(want);prop=(u*np.exp(-.02j*e))@u.T
install_solver();worst=0
for k in range(nsteps):
 psi=psi.evolve(op,.02);expected=prop@expected
 actual=psi.coeff*psi.todense(order=basis).ravel();delta=float(np.linalg.norm(actual-expected));worst=max(worst,delta);assert delta<1e-8,delta
 assert np.allclose(populations(psi),np.sum(abs(actual.reshape(cfg.n_sites,dim))**2,axis=1),rtol=0,atol=1e-10)
cp=None;roundtrip=phase_error=None
print(json.dumps(dict(ok=True,method='native_singleset_ttns',ranks=common.SIZE,model='one_mode_omega1_g2',hamiltonian_max_error=err,full_wavefunction_max_error=worst,checkpoint_roundtrip=bool(cp),checkpoint_error=roundtrip,physical_phase_error=phase_error,propagation_steps=nsteps),indent=2))
