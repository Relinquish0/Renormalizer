"""Isolated TreeX strong-scaling driver; never patches shared files."""
import json
import os
from pathlib import Path
import sys
import traceback
import copy
import time

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "code_snapshot"), str(HERE / "runtime")]
steps = int(os.environ.get("BENCH_STEPS", "10"))
os.environ.update(TOTAL_FS=str(steps * float(os.environ.get("DT_FS", "1"))),
                  IF_RDM="0", IF_BOND_ENTROPY="0", MEMORY_INTERVAL="0",
                  STARTUP_SUBSTEPS_N="1", SETUP_ONLY="0", EARLY_DT_FS="0", EARLY_UNTIL_FS="0")
import run_dynamics_ttn as driver
from mpi4py import MPI
from renormalizer.mps.backend import xp, GPU_ID
from scaling_profiler import ScalingProfiler, install_ttn_hooks
from krylov_events import Events, instrument_solver
import mpi_krylov_patch
import numpy as np
import state_replay

out = Path(os.environ["OUTPUT_DIR"])
out.mkdir(parents=True, exist_ok=True)
rank, size = driver.RANK, driver.SIZE
assert size == int(os.environ["EXPECTED_GPU_COUNT"])
profile_mode = os.environ.get("PROFILE_MODE", "full")
if profile_mode not in ("plain", "full"):
    raise ValueError("PROFILE_MODE must be plain or full")
prof = ScalingProfiler(str(out / ("rank%d_profile.json" % rank)), sample_interval=0.5,
    metadata={"rank": rank, "world_size": size, "gpu_id": int(GPU_ID),
              "profile_mode": profile_mode, "memory_probe_start": "first TDVP step" if profile_mode == "full" else "disabled",
              "cpu_affinity": sorted(os.sched_getaffinity(0)),
              "omp_proc_bind": os.environ.get("OMP_PROC_BIND"),
              "kmp_affinity": os.environ.get("KMP_AFFINITY"),
              "nsteps": steps, "dt_fs": float(os.environ["DT_FS"]),
              "max_bonddim": int(os.environ["MAX_BONDDIM"]), "krylov_block": mpi_krylov_patch.BLOCK_SIZE,
              "job_id": os.environ.get("SLURM_JOB_ID"), "numpy": np.__version__,
              "numpy_file": np.__file__, "cupy": xp.__version__,
              "mpi": MPI.Get_library_version(), "threads": os.environ.get("OMP_NUM_THREADS"),
              "gpu_name": xp.cuda.runtime.getDeviceProperties(int(GPU_ID))["name"].decode()})
events = Events(xp)
if profile_mode == "full" and os.environ.get("BENCH_EVENTS", "1") == "1":
    prof.metadata["solver_source_sha256"] = instrument_solver(mpi_krylov_patch, events)
iteration_trace = []
if os.environ.get('BENCH_TRACE_KRYLOV', '0') == '1':
    # Diagnostic only: same wrapper in both passes, disabled for production.
    traced_solver = mpi_krylov_patch.expm_krylov_distributed
    def trace_solver(*args, **kwargs):
        result, count = traced_solver(*args, **kwargs)
        iteration_trace.append(int(count))
        return result, count
    mpi_krylov_patch.expm_krylov_distributed = trace_solver
prof.start(enable_memory=False)
if profile_mode == "full":
    install_ttn_hooks(prof, driver)
else:
    # Same whole-step timing boundaries, but no events, allocator hooks,
    # background sampler, environment inspection or module wrappers.
    original_evolve = driver.ms_ttn_shard.ShardedMsTTN.evolve
    def plain_evolve(self, *args, **kwargs):
        driver.COMM.Barrier()
        xp.cuda.get_current_stream().synchronize()
        started = time.perf_counter()
        result = original_evolve(self, *args, **kwargs)
        xp.cuda.get_current_stream().synchronize()
        elapsed = time.perf_counter() - started
        prof.steps.append({"step": len(prof.steps)+1, "wall_seconds": elapsed,
                           "krylov_stats": copy.deepcopy(vars(mpi_krylov_patch.STATS)), "modules": {}})
        prof.checkpoint("after-step-%d" % len(prof.steps))
        return result
    driver.ms_ttn_shard.ShardedMsTTN.evolve = plain_evolve
# Flush events after each synchronized step, outside its timing denominator.
state_replay.install(driver, prof, out)
evolve = driver.ms_ttn_shard.ShardedMsTTN.evolve
def tracked_evolve(self, *args, **kwargs):
    if not prof.steps:
        state_replay.record_step_input(self, out, rank)
    result = evolve(self, *args, **kwargs)
    events.drain()
    with open(out / ("rank%d_krylov.json" % rank), "w") as f:
        json.dump({"device_stream_intervals": events.device, "host_nested": events.host}, f, indent=2)
    if iteration_trace:
        (out/('rank%d_iteration_trace.json' % rank)).write_text(json.dumps(iteration_trace))
    return result
driver.ms_ttn_shard.ShardedMsTTN.evolve = tracked_evolve
try:
    driver.main()
    xp.cuda.get_current_stream().synchronize()
    events.drain()
    driver.COMM.Barrier()
    prof.stop("ok")
except BaseException:
    error = traceback.format_exc()
    prof.stop("failed", {"traceback": error})
    with open(out / ("rank%d_failure.txt" % rank), "w") as f:
        f.write(error)
    driver.COMM.Abort(1)
    raise
