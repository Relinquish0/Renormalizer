"""Validate one-process / one-GPU memory measurements without four-rank sums."""
import argparse
import json
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parent
ROOT = CODE.parent


def analyze_single(run, expected_steps=None, reference=None, compare_reference=False):
    run = Path(run)
    record = json.loads((run/'rank0_run_summary.json').read_text())
    profile = json.loads((run/'rank0_profile.json').read_text())
    cfg = record['config']
    expected_steps = cfg['nsteps'] if expected_steps is None else expected_steps
    assert cfg['nsteps'] == expected_steps
    cpu_smoke=record['gpu_name']=='CPU smoke'
    assert record['status']=='ok' and record['mpi_size']==1 and record['active_gpus']==(0 if cpu_smoke else 1)
    assert record['tdvp_inplace'] and record['krylov_block']==record['krylov_growth']==24
    assert cfg['evolve_dt']==.1
    assert [s['step'] for s in record['steps']]==list(range(1,expected_steps+1))
    assert not profile['errors'] and profile['pending_events']==0
    assert all(s['tdvp_state_identity_preserved'] and abs(s['population_sum']-1)<1e-8 for s in record['steps'])
    peak=profile['global_peak']
    final=next(c for c in profile['checkpoints'] if c['label']=='after-evolution')
    owned=final['state']['mps_owned']['host_gb']
    resident=final['state']['mps']['host_gb']
    assert abs(owned-resident)<1e-9, 'A one-rank state must not contain ghost duplication'
    comparison={'status':'not-requested'}
    if compare_reference and reference is None:
        raise ValueError('Pass an explicit reference NPZ; historical run directories are not required.')
    if reference is not None:
        ref=Path(reference)
        with np.load(ref, allow_pickle=False) as archive:
            reference_times=archive['time_series']
            ref_dt=float(reference_times[1]-reference_times[0])
        if not np.isclose(cfg['evolve_dt'],ref_dt,rtol=0,atol=1e-12):
            comparison=dict(status='no-matched-dt-reference',source=str(ref),reference_dt=ref_dt,
                target_dt=cfg['evolve_dt'],reason='Do not compare different-timestep trajectories as numerical equivalence.')
    if reference is not None and comparison['status']!='no-matched-dt-reference':
        with np.load(ref) as old, np.load(run/f'{cfg["nrow"]}x{cfg["ncol"]}_1gpu_{expected_steps}step_result.npz') as new:
            count = expected_steps + 1  # Include the initial state at t=0.
            assert len(new['time_series']) == len(new['e_occupations']) == count
            assert len(old['time_series']) >= count
            assert np.allclose(old['time_series'][:count],new['time_series'],rtol=0,atol=1e-12)
            delta=np.abs(old['e_occupations'][:count]-new['e_occupations'])
            comparison=dict(status='ok' if delta.max()<1e-7 else 'mismatch',source=str(ref),
                compared_evolution_steps=expected_steps,includes_initial_state=True,
                max_abs_error=float(delta.max()),l1_error_per_time=delta.sum(axis=1).tolist())
            assert comparison['status']=='ok', comparison
    summary=dict(status='ok',measurement_kind='cpu-smoke' if cpu_smoke else 'measured-one-GPU',run=str(run.resolve()),
        config=cfg,mpi_size=1,active_gpus=record['active_gpus'],gpu_name=record['gpu_name'],
        krylov_block=record['krylov_block'],krylov_growth=record['krylov_growth'],
        krylov_basis_growth_calls=record['mpi_krylov_usage']['basis_growth_calls'],
        maximum_basis_rows=record['mpi_krylov_usage']['max_basis_rows'],
        peak_gpu_memory_gib=peak['gpu_device_used_gib'],gpu_pool_reserved_peak_gib=peak['gpu_pool_total_gib'],
        gpu_pool_used_peak_gib=peak['gpu_pool_used_gib'],
        nonpool_peak_residual_gib=max(0,peak['gpu_device_used_gib']-peak['gpu_pool_total_gib']),
        host_memory_gib=peak['host_rss_gib'],host_hwm_gib=peak['host_hwm_gib'],
        unique_mps_gib=owned,environment_gib=final['structures']['environments']['host_bytes']/2**30,
        structures=final['structures'],reference_comparison=comparison,
        notes=['One Python process and one visible/active GPU; whole-state multiset, not singleset.',
               f'Full {expected_steps}-step peak; dt=0.1, no-copy and initial/growth Krylov block 24.',
               'Normal convergence controls actual growth; no forced growth and no 48-row cap.',
               'No streaming-environment optimization; host MPS and environments retained as in the reference.',
               'Hardware is recorded in gpu_name; no GPU model is assumed.'])
    (run/'summary.json').write_text(json.dumps(summary,indent=2))
    print('One-GPU measurement validated:',cfg['nrow'],'GPU',summary['peak_gpu_memory_gib'],'Host',summary['host_memory_gib'])
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--reference',type=Path,help='Optional, explicitly selected matching-time-grid trajectory')
    parser.add_argument('--steps',type=int,help='Expected number of steps; defaults to the run configuration')
    args=parser.parse_args()
    analyze_single(args.run,expected_steps=args.steps,reference=args.reference)
