"""One-GPU multiset scan; native serial TDVP, no-copy and block/growth 24."""
import json
import logging
import os
from pathlib import Path
import sys
import time

CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE/'source'))
import mpi_common as common
common.configure_rank_gpu()
COMM, RANK = common.COMM, common.RANK
if RANK:
    os.environ['RENO_LOG_LEVEL'] = '30'
import numpy as np
import mpi_apply_hop_patch as hop
import mpi_krylov_patch as krylov
import mpi_shard_patch as shard
krylov.install_patch()
# Native serial MPS/MPO and Hamiltonian-action paths: no MPI sharding patch.
from renormalizer.mps.backend import USE_GPU, xp, backend
from renormalizer.multiset import MultisetChargeDiffusionDynamics
from holstein import HolsteinConfig, build_model, LIGHTWEIGHT_OBSERVABLES
from profiler import Profiler, install_hooks


def warmup():
    # Same context/cuBLAS/cuSOLVER/contraction initialization on every rank.
    # Only the single visible GPU is queried or initialized.
    a = xp.eye(32, dtype=xp.complex128)
    q, r = xp.linalg.qr(a)
    b = a @ q
    c = xp.tensordot(a, b, axes=1)
    float(xp.linalg.norm(c))
    del a, q, r, b, c
    xp.cuda.get_current_stream().synchronize()
    xp.get_default_memory_pool().free_all_blocks()


def main():
    out = Path(os.environ['OUTPUT_DIR'])
    out.mkdir(parents=True, exist_ok=True)
    cfg = HolsteinConfig()
    testing = os.getenv('SCAN_CPU_SMOKE') == '1'
    if not testing:
        assert USE_GPU and COMM.Get_size() == 1
        assert os.getenv('CUDA_VISIBLE_DEVICES') and xp.cuda.runtime.getDeviceCount() == 1
        assert cfg.nrow == cfg.ncol and cfg.nrow in [5, 9, 13, 17, 21, 25, 29]
        assert (cfg.nsteps, cfg.evolve_dt, cfg.max_bonddim, cfg.nu_max) == (2, .1, 64, 8)
        assert (cfg.omega_0, cfg.j, cfg.g, cfg.periodic) == (1., 1., .5, False)
        assert cfg.initial_site == (cfg.n_sites-1)//2 and COMM.Get_size() == 1
        assert os.getenv('RENO_MS_KRYLOV_BLOCK') == '24'
    p = Profiler(out, RANK)
    p.start()
    p.checkpoint('after-imports')
    if USE_GPU:
        with p.phase('cuda/warmup'):
            with p.event('cuda/warmup'):
                warmup()
        # Validate the real allocation/event probes at a setup boundary, before
        # expensive expansion. No synchronization is added to solver hot loops.
        xp.cuda.get_current_stream().synchronize()
        p.drain_events()
        assert not p.pending and p.hook_calls > 0, 'CUDA probe startup check failed'
    p.checkpoint('after-identical-cuda-warmup')
    install_hooks(p)
    from renormalizer.multiset.multiset_model import MultisetModel
    p.wrap(MultisetModel, '_prepare_tdvp_state_inplace', 'tdvp/state-preparation')
    p.wrap(krylov, 'expm_krylov_sync', 'tdvp/krylov-solver')
    p.wrap(krylov.krylov_mod, '_expm_krylov', 'krylov/reconstruction', event=True)
    start = time.perf_counter()
    with p.phase('model/build'):
        model = build_model(cfg)
    model_seconds = time.perf_counter()-start
    start = time.perf_counter()
    with p.phase('setup/job'):
        job = MultisetChargeDiffusionDynamics(model=model, max_bonddim=cfg.max_bonddim,
            initial_site=cfg.initial_site, stop_at_edge=False, if_rdm=False,
            observables=LIGHTWEIGHT_OBSERVABLES)
    job.ms_model._tdvp_inplace = True
    job.ms_model._tdvp_memory_checkpoint = p.checkpoint
    setup_seconds = time.perf_counter()-start
    p.checkpoint('after-setup', job)
    steps = []
    for step in range(1, cfg.nsteps+1):
        COMM.Barrier()  # Original driver boundary, never inside Krylov/sweep.
        before_wall, before_cuda = dict(p.wall), dict(p.cuda_seconds)
        before_exclusive = dict(p.exclusive)
        begin = time.perf_counter()
        previous = job.latest_mps
        with p.phase('tdvp/step'):
            state = job.evolve_single_step(cfg.evolve_dt)
        assert state is previous, 'no-copy state identity was lost'
        del previous
        with p.phase('observables'):
            job.process_mps(state)
        # Existing scalar operations already wait on GPU work; explicit sync is
        # confined to this measurement boundary, outside the TDVP hot loops.
        if USE_GPU:
            xp.cuda.get_current_stream().synchronize()
        elapsed = time.perf_counter()-begin
        job.latest_mps = state
        job.evolve_times.append(job.evolve_times[-1]+cfg.evolve_dt)
        p.drain_events()
        population = np.asarray(job.e_occupations_array[-1])
        stat = job.ms_model.evolve_config.stat
        record = dict(step=step, wall_seconds=elapsed,
            wall_scopes_s={k:v-before_wall.get(k, 0) for k,v in p.wall.items()},
            exclusive_wall_scopes_s={k:v-before_exclusive.get(k, 0) for k,v in p.exclusive.items()},
            cuda_scopes_s={k:v-before_cuda.get(k, 0) for k,v in p.cuda_seconds.items()},
            krylov_minmax=[int(v) for v in stat.minmax], krylov_mean=float(stat.mean),
            population_sum=float(population.sum()), population_min=float(population.min()),
            tdvp_state_identity_preserved=True)
        assert abs(record['population_sum']-1) < 1e-8 and np.isfinite(population).all()
        steps.append(record)
        p.steps = steps
        p.checkpoint(f'after-step-{step}', job)
        # Boundary persistence allows incomplete jobs to be diagnosed.
        (out/f'rank{RANK}_progress.json').write_text(json.dumps(steps, indent=2))
        if RANK == 0:
            np.savez(out/f'{cfg.tag}_1gpu_{cfg.nsteps}step_result.npz',
                     time_series=np.asarray(job.evolve_times),
                     e_occupations=np.asarray(job.e_occupations_array))
            print(f'{cfg.tag}: step {step}/{cfg.nsteps} complete; {elapsed:.1f} s', flush=True)
    p.checkpoint('after-evolution', job)
    profile = p.stop()
    if profile['errors'] or profile['pending_events']:
        raise RuntimeError(f'profiling incomplete: {profile["errors"]}, pending={profile["pending_events"]}')
    summary = dict(status='ok', rank=RANK, mpi_size=COMM.Get_size(), config=cfg.as_dict(),
        tdvp_inplace=True, krylov_block=int(os.environ['RENO_MS_KRYLOV_BLOCK']),
        krylov_growth=int(os.environ['RENO_MS_KRYLOV_BLOCK']), shard_stage=0,
        active_gpus=(1 if USE_GPU else 0), execution_path="native-serial-TDVP; size-one synchronized Krylov",
        cuda_visible_devices=os.getenv('CUDA_VISIBLE_DEVICES'),
        backend_gpu=0, gpu_name=(xp.cuda.runtime.getDeviceProperties(0)['name'].decode()
                               if USE_GPU else 'CPU smoke'),
        cupy_version=(xp.__version__ if USE_GPU else None),
        cuda_event_readiness_api=('Event.done' if USE_GPU else None),
        model_seconds=model_seconds, setup_seconds=setup_seconds,
        evolution_seconds=sum(s['wall_seconds'] for s in steps), steps=steps,
        mpi_krylov_usage={k:v for k,v in vars(krylov._CTX).items() if k != 'comm'})
    (out/f'rank{RANK}_run_summary.json').write_text(json.dumps(summary, indent=2))
    (out/f'rank{RANK}_detailed_timing.json').write_text(json.dumps(dict(
        schema='lattice-scan-v1', rank=RANK, steps=steps,
        wall_seconds=profile['wall_seconds'], exclusive_wall_seconds=profile['exclusive_wall_seconds']), indent=2))
    (out/f'rank{RANK}_krylov_timing.json').write_text(json.dumps(dict(
        schema='lattice-scan-v1', rank=RANK, steps=[dict(step=s['step'],
            minmax=s['krylov_minmax'], mean=s['krylov_mean'],
            cuda_scopes_s=s['cuda_scopes_s'],
            solver_wall_s=s['wall_scopes_s'].get('tdvp/krylov-solver', 0)) for s in steps],
        usage=summary['mpi_krylov_usage'], pending_events=profile['pending_events']), indent=2))
    COMM.Barrier()


if __name__ == '__main__':
    try:
        main()
    except Exception:
        import traceback
        message = traceback.format_exc()
        Path(os.environ['OUTPUT_DIR'], f'rank{RANK}_error.txt').write_text(message)
        print(message, file=sys.stderr, flush=True)
        sys.stdout.flush()
        COMM.Abort(1)
