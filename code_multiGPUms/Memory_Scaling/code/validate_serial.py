"""Small CPU checks of the single-GPU driver's numerical paths; no GPU use."""
import json
import os
from pathlib import Path
import sys

CODE=Path(__file__).resolve().parent
os.environ['RENO_NO_GPU']='1'
os.environ['CUDA_VISIBLE_DEVICES']='-1'
os.environ['RENO_LOG_LEVEL']='30'
os.environ['RENO_MS_KRYLOV_BLOCK']='24'
os.environ.update(NROW='3',NCOL='3',NU_MAX='3',MAX_BONDDIM='4',EVOLVE_DT='0.1',NSTEPS='2')
sys.path.insert(0,str(CODE/'source'))
import numpy as np
from scipy.linalg import expm
import mpi_common
import mpi_krylov_patch as krylov
krylov.install_patch()
from holstein import HolsteinConfig,build_model,LIGHTWEIGHT_OBSERVABLES
from renormalizer.multiset import MultisetChargeDiffusionDynamics
from renormalizer.multiset.multiset_mps import _state_inner_product


def main():
    assert mpi_common.SIZE==1
    rng=np.random.default_rng(81)
    a=rng.normal(size=(16,16))+1j*rng.normal(size=(16,16))
    h=(a+a.conj().T)/2
    v=rng.normal(size=16)+1j*rng.normal(size=16)
    got,iterations=krylov.expm_krylov_sync(lambda x:h@x,-.1j,v,block_size=24)
    exact=expm(-.1j*h)@v
    solver_error=float(np.linalg.norm(got-exact))
    assert solver_error<1e-8,solver_error
    # A broad Hermitian spectrum exercises an actual 24-to-48 allocation/copy.
    diagonal=np.linspace(-100,100,96)
    growth_vector=np.ones(96,dtype=complex)
    before_growth=krylov._CTX.basis_growth_calls
    growth_result,growth_iterations=krylov.expm_krylov_sync(lambda x:diagonal*x,-.1j,growth_vector,block_size=24)
    growth_error=float(np.linalg.norm(growth_result-np.exp(-.1j*diagonal)*growth_vector))
    growth_calls=krylov._CTX.basis_growth_calls-before_growth
    assert growth_error<1e-8 and growth_calls==1,(growth_error,growth_calls,growth_iterations)
    cfg=HolsteinConfig()
    job=MultisetChargeDiffusionDynamics(model=build_model(cfg),max_bonddim=cfg.max_bonddim,
        initial_site=cfg.initial_site,stop_at_edge=False,if_rdm=False,observables=LIGHTWEIGHT_OBSERVABLES)
    initial=job.latest_mps.copy()
    job.ms_model._tdvp_inplace=False
    for _ in range(2):
        previous=job.latest_mps
        job.latest_mps=job.evolve_single_step(cfg.evolve_dt)
        assert job.latest_mps is not previous
    reference=job.latest_mps.copy()
    reference_population=reference.e_occupations_multiset.copy()
    job.latest_mps=initial
    job.ms_model.set_mps(initial)
    job.ms_model._invalidate_environ_cache()
    job.ms_model._tdvp_inplace=True
    for _ in range(2):
        previous=job.latest_mps
        job.latest_mps=job.evolve_single_step(cfg.evolve_dt)
        assert job.latest_mps is previous
    result=job.latest_mps
    error2=float(sum((_state_inner_product(a,a)+_state_inner_product(b,b)
                     -2*_state_inner_product(a,b).real).real
                    for a,b in zip(reference.msmps,result.msmps)))
    population_error=float(np.max(abs(reference_population-result.e_occupations_multiset)))
    assert abs(error2)<1e-10 and population_error<1e-10,(error2,population_error)
    rejected=[]
    for mode in ['imaginary-time','adaptive','ancilla']:
        job.ms_model.evolve_config.adaptive=mode=='adaptive'
        result.electronic_ancilla=mode=='ancilla'
        try:
            job.ms_model._prepare_tdvp_state_inplace(result,-.02j if mode=='imaginary-time' else .02)
        except ValueError:rejected.append(mode)
        else:raise AssertionError('Invalid in-place mode accepted: '+mode)
    payload=dict(status='ok',mode='CPU numerical validation',world_size=1,
        evolve_dt=.1,krylov_block=24,krylov_growth=24,
        krylov_exact_error=solver_error,krylov_iterations=iterations,
        growth_case_error=growth_error,growth_case_iterations=growth_iterations,growth_case_calls=growth_calls,
        copy_vs_inplace_wavefunction_squared_error=error2,
        copy_vs_inplace_population_max_error=population_error,
        identity_preserved=True,invalid_modes_rejected=rejected)
    out=CODE.parent/'result/validation'
    out.mkdir(parents=True,exist_ok=True)
    (out/'numerical_validation_dt0p1_block24.json').write_text(json.dumps(payload,indent=2))
    print(json.dumps(payload),flush=True)


if __name__=='__main__':main()
