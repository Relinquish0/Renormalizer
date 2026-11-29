# -*- coding: utf-8 -*-

"""Run a five-step 21x21 multi-GPU Krylov timing experiment."""

import json
import os
import sys
import time
import traceback

from mpi4py import MPI


HERE = os.path.dirname(os.path.abspath(__file__))
NO_COPY_DIR = os.path.dirname(HERE)
MEMORY_DIR = os.path.dirname(NO_COPY_DIR)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "source"))
sys.path.insert(0, NO_COPY_DIR)
sys.path.insert(0, MEMORY_DIR)

COMM = MPI.COMM_WORLD
RANK = COMM.Get_rank()
SIZE = COMM.Get_size()
EXPECTED_SIZE = int(os.environ.get("EXPECTED_GPU_COUNT", str(SIZE)))
if SIZE != EXPECTED_SIZE:
    raise RuntimeError("expected %d MPI ranks, received %d" % (EXPECTED_SIZE, SIZE))

# Select the rank-local GPU before importing the Renormalizer backend.
import mpi_common

mpi_common.configure_rank_gpu()

# Keep the common Slurm log readable; every rank still writes structured JSON.
if RANK != 0:
    _devnull_fd = os.open(os.devnull, os.O_WRONLY)
    os.dup2(_devnull_fd, sys.stdout.fileno())
    os.dup2(_devnull_fd, sys.stderr.fileno())
    os.close(_devnull_fd)

import numpy as np

import mpi_apply_hop_patch as mpi_hop
import mpi_krylov_patch as mpi_krylov
import mpi_shard_patch as mpi_shard
import renormalizer.multiset.multiset_model as multiset_model_module
from holstein import LIGHTWEIGHT_OBSERVABLES, HolsteinConfig, build_model
from mpi_krylov_probe import MpiKrylovProbe
from krylov_probe import KrylovProbe
from memory_checkpoint import MemoryCheckpoints
from renormalizer.mps.backend import GPU_ID, USE_GPU, xp
from renormalizer.mps.lib import Environ
from renormalizer.multiset import MultisetChargeDiffusionDynamics
from renormalizer.multiset.multiset_mps import MultisetMps
from detailed_timing import DetailedTimer
from module_profiler import ModuleProfiler, install_hooks, structure_breakdown


if SIZE > 1:
    mpi_hop.install_patch()
    mpi_krylov.install_patch()
    mpi_shard.install_patch()

OUTPUT_DIR = os.environ["OUTPUT_DIR"]


def _atomic_json(path, payload):
    temporary = path + ".tmp"
    with open(temporary, "w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
    os.replace(temporary, path)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    if SIZE not in (1, 2, 4, 6, 8):
        raise RuntimeError("This experiment requires 1, 2, 4, 6 or 8 MPI ranks")
    memory = MemoryCheckpoints(OUTPUT_DIR, RANK, mpi_common.AlphaLayout(441).owned)
    memory("after-imports")
    cfg = HolsteinConfig()
    if (cfg.nrow, cfg.ncol, cfg.nsteps) != (21, 21, 5):
        raise RuntimeError(
            "This experiment requires NROW=21, NCOL=21 and NSTEPS=5; got %dx%d/%d"
            % (cfg.nrow, cfg.ncol, cfg.nsteps)
        )
    if not USE_GPU:
        raise RuntimeError("CuPy backend is not active; refusing a GPU timing job")

    profile_path = os.path.join(OUTPUT_DIR, "rank%d_profile.json" % RANK)
    detail_path = os.path.join(OUTPUT_DIR, "rank%d_detailed_timing.json" % RANK)
    profiler = ModuleProfiler(
        profile_path,
        sample_interval=float(os.environ.get("MEM_SAMPLE_INTERVAL", "0.1")),
        metadata={
            "mode": "1gpu-growth24-profiled",
            "rank": RANK,
            "world_size": SIZE,
            "backend_gpu_id": int(GPU_ID),
            "cupy_device_id": int(xp.cuda.Device().id),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "use_gpu": bool(USE_GPU),
            "config": cfg.as_dict(),
            "tdvp_inplace": True,
            "measurement_note": (
                "Identical ModuleProfiler and DetailedTimer definitions as "
                "results_10steps_detailed; no extra CUDA sync or MPI barrier "
                "inside the hot sweep. CUDA visibility is isolated per rank."
            ),
        },
    ).start()
    timer = DetailedTimer(
        detail_path,
        metadata={"mode": "1gpu-growth24-profiled",
                  "rank": RANK, "world_size": SIZE, "config": cfg.as_dict()},
    )
    install_hooks(profiler)
    # In-place preparation bypasses MultisetMps.to_complex; label the actual
    # serial/MPI preparation entry point so the detailed timing category
    # retains its meaning without reintroducing a state copy.
    if SIZE == 1:
        model_class = multiset_model_module.MultisetModel
        model_class._prepare_tdvp_state_inplace = profiler.wrap(
            model_class._prepare_tdvp_state_inplace, "tdvp/state-to-complex"
        )
    else:
        mpi_shard._prepare_tdvp_state = profiler.wrap(
            mpi_shard._prepare_tdvp_state, "tdvp/state-to-complex"
        )
    profiler.checkpoint("after-imports")

    krylov_path = os.path.join(
        OUTPUT_DIR, "rank%d_krylov_timing.json" % RANK
    )
    run_path = os.path.join(OUTPUT_DIR, "rank%d_run_summary.json" % RANK)
    probe_class = KrylovProbe if SIZE == 1 else MpiKrylovProbe
    probe = probe_class(
        krylov_path,
        metadata={
            "experiment": "21x21-5steps-1gpu-krylov-growth24",
            "rank": RANK,
            "world_size": SIZE,
            "backend_gpu_id": int(GPU_ID),
            "cupy_device_id": int(xp.cuda.Device().id),
            "config": cfg.as_dict(),
            "krylov_block_size": int(os.environ.get("RENO_MS_KRYLOV_BLOCK", "24")),
            "krylov_growth_step": 24,
            "mpi_krylov_mode": os.environ.get("RENO_MPI_KRYLOV_MODE"),
            "mpi_allreduce_mode": os.environ.get("RENO_MPI_ALLREDUCE_MODE"),
            "tdvp_inplace": True,
            "source_directory": os.path.join(HERE, "source"),
            "single_rank_serial_solver": SIZE == 1,
            "measurement": (
                "CUDA events resolved only at existing scalar synchronization "
                "points; no hot-loop synchronization or I/O"
            ),
        },
    )

    # The stage-4 sweep calls this module alias directly.
    # install_hooks wraps the production alias first; the CUDA-event solver
    # replaces only its implementation, retaining the same outer module timer.
    production_expm_krylov = multiset_model_module.expm_krylov
    multiset_model_module.expm_krylov = profiler.wrap(
        probe.expm_krylov, "tdvp/krylov-solver"
    )

    run_started = time.perf_counter()
    try:
        if RANK == 0:
            print(
                "Building 21x21 Holstein model for %d GPUs, 5 steps" % SIZE,
                flush=True,
            )
        COMM.Barrier()
        with profiler.phase("model/holstein-builder"):
            model = build_model(cfg)
        COMM.Barrier()
        profiler.checkpoint("after-holstein-model")
        with profiler.phase("setup/job-total"):
            job = MultisetChargeDiffusionDynamics(
                model=model,
                max_bonddim=cfg.max_bonddim,
                initial_site=cfg.initial_site,
                stop_at_edge=False,
                if_startup_substeps=False,
                if_rdm=False,
                observables=LIGHTWEIGHT_OBSERVABLES,
            )
        COMM.Barrier()
        if job.evolve_config.adaptive or job.if_startup_substeps:
            raise RuntimeError("In-place experiment requires fixed steps, no startup")
        job.ms_model._tdvp_inplace = True
        job.ms_model._tdvp_memory_checkpoint = memory
        profiler.checkpoint(
            "after-setup",
            structures=structure_breakdown(
                job.latest_mps, job.ms_model,
                set(mpi_common.AlphaLayout(cfg.n_sites).owned),
            ),
        )
        timer.install(
            job.ms_model, MultisetMps, Environ,
            mpi_shard if SIZE > 1 else multiset_model_module,
            mpi=SIZE > 1,
        )
        memory("after-setup", job.latest_mps)
        memory.step = 1

        completed_steps = 0
        original_process_mps = job.process_mps

        def process_mps_with_step_marker(mps):
            nonlocal completed_steps
            result = timer.measure("post/observables", original_process_mps, mps)
            completed_steps += 1
            probe.finish_step(completed_steps)
            checkpoint_started = time.perf_counter_ns()
            profiler.checkpoint(
                "after-step-%d" % completed_steps,
                extra={"completed_tdvp_steps": completed_steps},
            )
            memory("after-step", mps, completed_steps=completed_steps)
            timer.add(
                "post/profile-checkpoint",
                (time.perf_counter_ns() - checkpoint_started) * 1e-9,
            )
            timer.finish_step(completed_steps)
            memory.step = completed_steps + 1
            if RANK == 0:
                print(
                    "Krylov timing step %d/%d complete"
                    % (completed_steps, cfg.nsteps),
                    flush=True,
                )
            return result

        job.process_mps = process_mps_with_step_marker
        COMM.Barrier()
        timer.start_evolution()
        probe.start_evolution()
        evolution_started = time.perf_counter()
        with profiler.phase("tdvp/full-evolution"):
            job.evolve(evolve_dt=cfg.evolve_dt, nsteps=cfg.nsteps)
            COMM.Barrier()
        local_evolution_seconds = time.perf_counter() - evolution_started
        evolution_seconds = COMM.allreduce(local_evolution_seconds, op=MPI.MAX)
        profiler.checkpoint(
            "after-evolution",
            structures=structure_breakdown(
                job.latest_mps, job.ms_model,
                set(mpi_common.AlphaLayout(cfg.n_sites).owned),
            ),
            extra={"evolve_seconds_global": evolution_seconds},
        )
        memory("after-evolution", job.latest_mps)

        population_sum_final = None
        result_path = os.path.join(
            OUTPUT_DIR, "21x21_%dgpu_5step_krylov_result.npz" % SIZE
        )
        if RANK == 0:
            populations = np.asarray(job.e_occupations_array)
            np.savez(
                result_path,
                time_series=np.asarray(job.evolve_times),
                e_occupations=populations,
                evolve_seconds=np.asarray(evolution_seconds),
            )
            population_sum_final = float(populations[-1].sum())

        _atomic_json(
            run_path,
            {
                "status": "ok",
                "rank": RANK,
                "world_size": SIZE,
                "completed_steps": int(completed_steps),
                "local_evolution_seconds": float(local_evolution_seconds),
                "evolution_seconds_global_max": float(evolution_seconds),
                "total_program_seconds": float(time.perf_counter() - run_started),
                "population_sum_final_rank0": population_sum_final,
                "result_path_rank0": result_path if RANK == 0 else None,
                "config": cfg.as_dict(),
                "tdvp_inplace": True,
                "krylov_growth_step": 24,
                "memory_checkpoint_seconds": memory.elapsed_seconds,
            },
        )
        timer.dump(status="ok")
        probe.dump(status="ok")
        profiler.stop("ok")
        COMM.Barrier()
        if RANK == 0:
            print(
                "Evolution finished in %.6f s (global max)" % evolution_seconds,
                flush=True,
            )
    except BaseException as exc:
        error = {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }
        try:
            timer.dump(status="failed", error=error)
            probe.dump(status="failed", error=error)
            profiler.stop("failed", error=error)
            _atomic_json(
                run_path,
                {
                    "status": "failed",
                    "rank": RANK,
                    "world_size": SIZE,
                    "error": error,
                    "total_program_seconds": float(time.perf_counter() - run_started),
                    "config": cfg.as_dict(),
                },
            )
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
        COMM.Abort(1)
        raise
    finally:
        multiset_model_module.expm_krylov = production_expm_krylov


if __name__ == "__main__":
    main()
