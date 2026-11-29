# -*- coding: utf-8 -*-

"""4xV100 multiset-MPS driver for the 2D Holstein scaling ladder.

Patch installation order matters and is enforced here:

1. ``mpi_common.configure_rank_gpu`` before anything imports the Renormalizer
   backend, because ``RENO_GPU`` is read at import time.
2. ``mpi_apply_hop_patch`` / ``mpi_krylov_patch`` -- the Krylov and Hamiltonian
   action decomposition, needed at every stage.
3. ``mpi_shard_patch`` -- alpha-row sharding, which must be installed *before*
   the ``MultisetModel`` is constructed since it intercepts the pair grouping
   that runs on the last line of ``MultisetModel.__init__``.
4. ``mpi_expand_patch`` -- only for stage 1; from stage 2 the shard patch owns
   ``expand_bond_dimension_multiset``.

Set ``RENO_MS_SHARD_STAGE`` to 1..4 to select how much is distributed; see
``mpi_shard_patch`` for what each stage covers.
"""

import json
import logging
import os
import sys
import time

from mpi4py import MPI

# The patch modules import each other by flat name, so this directory has to be
# importable however the driver was launched.  scaling/run_scaling.py sets both
# cwd and PYTHONPATH, but a bare `srun ... python .../code/run_dynamics.py` does
# not, and the resulting ModuleNotFoundError kills every rank a second after the
# job starts -- which reads like an allocation failure rather than an import one.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mpi_common as mpi_common

mpi_common.configure_rank_gpu()

COMM = mpi_common.COMM
RANK = mpi_common.RANK
SIZE = mpi_common.SIZE

# Only rank 0 writes to the log.  All ranks share one SLURM output file, so
# without this every INFO line lands in it once per rank -- that is most of why
# the 29x29 run produced a 182 MB log.  WARNING and above still pass on every
# rank: a failure that hits only one rank has to stay visible.
#
# RENO_LOG_LEVEL is the hook renormalizer itself reads when it configures the
# logger during import, which is the only thing early enough to also silence the
# backend's own start-up lines.  Setting the level afterwards is too late for
# those, and a filter on the "renormalizer" logger does not catch records made
# through child loggers such as renormalizer.mps.backend, because logging
# applies a logger's filters only to the records it creates itself.
LOG_ALL_RANKS = os.environ.get("MPI_LOG_ALL_RANKS", "0").strip().lower() not in {
    "0",
    "false",
    "no",
    "off",
    "",
}
if RANK != 0 and not LOG_ALL_RANKS:
    os.environ["RENO_LOG_LEVEL"] = str(logging.WARNING)

import numpy as np

import mpi_apply_hop_patch as mpi_hop
import mpi_krylov_patch as mpi_krylov
import mpi_shard_patch as mpi_shard

mpi_hop.install_patch()
mpi_krylov.install_patch()
mpi_shard.install_patch()

if mpi_shard.STAGE < 2:
    import mpi_expand_patch as mpi_expand

    mpi_expand.install_patch()
else:
    mpi_expand = None

from renormalizer.mps.backend import GPU_ID as BACKEND_GPU_ID
from renormalizer.mps.backend import USE_GPU
from renormalizer.multiset import MultisetChargeDiffusionDynamics
from renormalizer.utils.log import package_logger as logger

if RANK != 0 and not LOG_ALL_RANKS:
    logger.setLevel(logging.WARNING)

import checkpoint
import memory
from holstein import LIGHTWEIGHT_OBSERVABLES, HolsteinConfig, build_model

OUTPUT_DIR = os.environ.get("OUTPUT_DIR", ".")
RUN_LABEL = os.environ.get("RUN_LABEL", "")
# SETUP_ONLY stops the run early so the host-side ceiling can be measured on a
# CPU node, without a GPU and without paying for a full TDVP sweep:
#
#   0  full run
#   1  stop after the model, MPOs and the initial state are built
#   2  also build the per-pair environment cache before stopping
#
# Level 2 exists because level 1 systematically *understates* the footprint:
# ``conj_mps`` is built lazily, so the environment cache -- the largest host
# term and the one the alpha sharding is aimed at -- is only allocated on the
# first evolution step.  Building it directly costs a small fraction of a step
# while measuring exactly the term that decides whether a lattice fits.
# Write the final multiset state so a later job can carry the evolution on
# instead of repeating it.  Only the last step is kept: intermediate checkpoints
# would cost 344 GiB of writes each at 29x29 and buy nothing, since a resumed
# run continues from the end anyway.
SAVE_FINAL_MPS = os.environ.get("SAVE_FINAL_MPS", "1").strip().lower() not in {
    "0",
    "false",
    "no",
    "off",
    "",
}
# Directory of a previous checkpoint to continue from (the *_final_mps folder,
# or any of the *_t<time>_mps snapshots written by CKPT_INTERVAL_TIME).
RESUME_FROM = os.environ.get("RESUME_FROM", "").strip()
# Wall-clock insurance for the long runs.  CKPT_INTERVAL_TIME is a simulated
# time in a.u.: every that much of evolution the whole multiset state is written
# to ${OUTPUT_DIR}/<tag><RUN_LABEL>_t<time>_mps, so a job killed weeks in loses
# at most one interval rather than everything.  0 (the default) keeps the old
# behaviour of a single checkpoint after the last step.
#
# It is not free: one snapshot is the size of the whole state -- 271 GiB at
# 29x29 with m=64 -- so the interval is chosen against the disk as much as
# against the risk.  SAVE_FINAL_MPS=0 still turns every state write off.
CKPT_INTERVAL_TIME = float(os.environ.get("CKPT_INTERVAL_TIME", "0") or 0)

_SETUP_ONLY_RAW = os.environ.get("SETUP_ONLY", "0").strip().lower()
if _SETUP_ONLY_RAW in {"2", "environ", "environment"}:
    SETUP_ONLY, PROBE_ENVIRON = True, True
else:
    SETUP_ONLY = _SETUP_ONLY_RAW not in {"0", "false", "no", "", "off"}
    PROBE_ENVIRON = False


def _time_tag(t):
    """Snapshot suffix for a simulated time: 2.0000000000000013 -> 't2'.

    ``%g`` rounds to six significant digits, which both absorbs the drift of
    summing dt 500 times and keeps a genuinely fractional time readable ('t2.5').
    """
    return "t%g" % t


def _write_populations(job, cfg, stem, wall, t_model, t_setup, t_resume,
                       memory_log, status):
    """Rank-0 dump of the populations and the summary.  Cheap, so it is written
    at every checkpoint instead of only at the end: the evolution itself is
    weeks long and the npz is the part that cannot be recomputed from a state.
    """
    populations = np.array(job.e_occupations_array)
    times = np.array(job.evolve_times)
    np.savez(
        stem + ".npz",
        time_series=times,
        e_occupations=populations,
        wall_time_seconds=np.array(wall),
        setup_seconds=np.array(t_setup),
        model_seconds=np.array(t_model),
        mpi_size=np.array(SIZE),
        shard_stage=np.array(mpi_shard.STAGE),
    )
    n_done = len(times) - 1
    summary = {
        "config": cfg.as_dict(),
        "mpi_size": SIZE,
        "shard_stage": mpi_shard.STAGE,
        "krylov_mode": os.environ.get("RENO_MPI_KRYLOV_MODE", "distributed"),
        "krylov_block": int(os.environ.get("RENO_MS_KRYLOV_BLOCK", "24")),
        "model_seconds": t_model,
        "setup_seconds": t_setup,
        "evolve_seconds": wall,
        "seconds_per_step": wall / max(n_done, 1),
        "resumed_from": RESUME_FROM or None,
        "start_time": t_resume,
        "steps_done": n_done,
        "latest_time": float(job.latest_evolve_time),
        "checkpoint_interval_time": CKPT_INTERVAL_TIME or None,
        "memory": memory_log,
        "status": status,
    }
    with open(stem + "_summary.json", "w") as handle:
        json.dump(summary, handle, indent=2)


def _report_memory(phase, ms_mps=None, ms_model=None):
    """Log per-rank host and GPU high-water marks; returns rank 0's view.

    When a state is passed in, the multiset MPS and the environment cache are
    broken out as well.  Two MPS totals are reported: what this rank has
    *resident* (its own alpha rows plus the ghost halo, i.e. what its footprint
    is actually made of) and what it *owns* -- only the latter sums across ranks
    to the size of the whole multiset state without counting a halo row twice.
    """
    host = mpi_common.host_peak_gb()
    pool_used, pool_total, dev_used, dev_total = mpi_common.gpu_report()
    hosts = mpi_common.gather_all(host)
    devs = mpi_common.gather_all(dev_used)
    pools = mpi_common.gather_all(pool_total)

    state = {}
    if ms_mps is not None:
        layout = mpi_common.AlphaLayout(len(ms_mps.msmps))
        record = memory.snapshot(
            phase, ms_mps=ms_mps, ms_model=ms_model, owned_alphas=layout.owned
        )
        resident = record["mps"]
        owned = record["mps_owned"]
        state = {
            "mps_resident_gb": mpi_common.gather_all(resident["total_gb"]),
            "mps_resident_sets": mpi_common.gather_all(resident["n_sets"]),
            "mps_owned_gb": mpi_common.gather_all(owned["total_gb"]),
            "mps_owned_sets": mpi_common.gather_all(owned["n_sets"]),
            "mps_per_set_max_gb": mpi_common.gather_all(resident["per_set_max_gb"]),
            "mps_device_gb": mpi_common.gather_all(resident["device_gb"]),
        }
        environ = record.get("environ")
        if environ:
            state["environ_gb"] = mpi_common.gather_all(environ["total_gb"])
            state["environ_pairs"] = mpi_common.gather_all(environ["n_environ"])

    if RANK == 0:
        logger.info(
            "[mem/%s] host peak GiB per rank: %s (sum %.1f); "
            "GPU used GiB per rank: %s; cupy pool GiB per rank: %s",
            phase,
            ["%.1f" % v for v in hosts],
            sum(hosts),
            ["%.2f" % v for v in devs],
            ["%.2f" % v for v in pools],
        )
        if state:
            logger.info(
                "[mem/%s] multiset MPS: whole state %.2f GiB over %d sets; "
                "largest single set %.1f MiB; resident per rank %s GiB "
                "(%s sets incl. ghosts); on device per rank %s GiB",
                phase,
                sum(state["mps_owned_gb"]),
                int(sum(state["mps_owned_sets"])),
                max(state["mps_per_set_max_gb"]) * 1024,
                ["%.1f" % v for v in state["mps_resident_gb"]],
                ["%d" % v for v in state["mps_resident_sets"]],
                ["%.2f" % v for v in state["mps_device_gb"]],
            )
            if "environ_gb" in state:
                logger.info(
                    "[mem/%s] environments: %.1f GiB total over %d pairs; "
                    "per rank %s GiB",
                    phase,
                    sum(state["environ_gb"]),
                    int(sum(state["environ_pairs"])),
                    ["%.1f" % v for v in state["environ_gb"]],
                )
    out = {
        "phase": phase,
        "host_peak_gb": hosts,
        "gpu_used_gb": devs,
        "gpu_pool_gb": pools,
        "gpu_total_gb": dev_total,
    }
    out.update(state)
    return out


def main():
    cfg = HolsteinConfig()
    memory_log = []

    if RANK == 0:
        logger.info("=" * 72)
        logger.info(
            "lattice %s (%d sites), m=%d, dt=%s, steps=%d",
            cfg.tag,
            cfg.n_sites,
            cfg.max_bonddim,
            cfg.evolve_dt,
            cfg.nsteps,
        )
        logger.info(
            "ranks=%d, shard stage=%d, krylov mode=%s, krylov block=%s, GPU=%s",
            SIZE,
            mpi_shard.STAGE,
            os.environ.get("RENO_MPI_KRYLOV_MODE", "distributed"),
            os.environ.get("RENO_MS_KRYLOV_BLOCK", "24"),
            USE_GPU,
        )
        logger.info("output dir: %s", os.path.abspath(OUTPUT_DIR))
        logger.info("=" * 72)
    # Gathered rather than logged per rank, so silencing the other ranks does
    # not lose the confirmation that each one opened a different device.
    gpu_ids = COMM.gather(str(BACKEND_GPU_ID), root=0)
    if RANK == 0:
        logger.info("rank -> backend GPU: %s", gpu_ids)

    COMM.Barrier()
    t_model = time.perf_counter()
    model = build_model(cfg)
    t_model = time.perf_counter() - t_model

    t_setup = time.perf_counter()
    job = MultisetChargeDiffusionDynamics(
        model=model,
        max_bonddim=cfg.max_bonddim,
        initial_site=cfg.initial_site,
        stop_at_edge=False,
        if_rdm=False,
        observables=LIGHTWEIGHT_OBSERVABLES,
    )
    COMM.Barrier()
    t_setup = time.perf_counter() - t_setup
    memory_log.append(
        _report_memory("after-setup", ms_mps=job.latest_mps, ms_model=job.ms_model)
    )
    if RANK == 0:
        logger.info(
            "model build %.1f s, multiset setup + init + expand %.1f s",
            t_model,
            t_setup,
        )

    t_environ = 0.0
    if SETUP_ONLY and PROBE_ENVIRON:
        COMM.Barrier()
        t_environ = time.perf_counter()
        # Same entry point the sweep uses, so this measures the cache the
        # evolution would really hold -- including the alpha sharding, which
        # only gives each rank the pairs it owns.
        job.ms_model._get_or_build_environ_list(job.latest_mps)
        COMM.Barrier()
        t_environ = time.perf_counter() - t_environ
        memory_log.append(
            _report_memory(
                "after-environ", ms_mps=job.latest_mps, ms_model=job.ms_model
            )
        )
        if RANK == 0:
            logger.info("environment cache built in %.1f s", t_environ)

    if SETUP_ONLY:
        if RANK == 0:
            os.makedirs(OUTPUT_DIR, exist_ok=True)
            stem = os.path.join(OUTPUT_DIR, f"{cfg.tag}{RUN_LABEL}_setup")
            with open(stem + "_summary.json", "w") as handle:
                json.dump(
                    {
                        "config": cfg.as_dict(),
                        "mpi_size": SIZE,
                        "shard_stage": mpi_shard.STAGE,
                        "model_seconds": t_model,
                        "setup_seconds": t_setup,
                        "environ_seconds": t_environ,
                        "memory": memory_log,
                        "status": "setup+environ" if PROBE_ENVIRON else "setup-only",
                    },
                    handle,
                    indent=2,
                )
            logger.info("setup only: wrote %s_summary.json", stem)
        return

    ckpt_dir = os.path.join(OUTPUT_DIR, f"{cfg.tag}{RUN_LABEL}_final_mps")

    t_resume = 0.0
    if RESUME_FROM:
        # Read back only the rows this rank will hold.  The partition comes from
        # the current rank count rather than the checkpoint's, so a run can be
        # resumed on a different number of ranks.
        if mpi_shard.STAGE >= 3:
            resident = mpi_shard.resident_alphas(job.ms_model)
        else:
            resident = range(job.latest_mps.N_electron)
        with open(os.path.join(RESUME_FROM, 'checkpoint.json')) as handle:
            saved_config = json.load(handle).get('config')
        if saved_config != cfg.as_dict():
            raise ValueError('Checkpoint model or final target differs from the requested run.')
        t_resume = checkpoint.load_final_state(job, RESUME_FROM, resident, RANK)
        # NSTEPS is the final target; retain all samples from earlier segments.
        old_path = os.path.join(OUTPUT_DIR, f"{cfg.tag}{RUN_LABEL}.npz")
        if not os.path.isfile(old_path):
            old_path = os.path.join(os.path.dirname(RESUME_FROM), f"{cfg.tag}{RUN_LABEL}.npz")
        with np.load(old_path, allow_pickle=False) as old:
            keep = old['time_series'] <= t_resume + 1e-10
            job.evolve_times = old['time_series'][keep].tolist()
            job.e_occupations_array = [a.copy() for a in old['e_occupations'][keep]]
        assert np.isclose(job.evolve_times[-1], t_resume, rtol=0, atol=1e-10)
        COMM.Barrier()
        if RANK == 0:
            logger.info(
                "continuing from t=%.6f for %d more steps -> t=%.6f",
                t_resume,
                max(0, cfg.nsteps - int(round(t_resume/cfg.evolve_dt))),
                cfg.nsteps * cfg.evolve_dt,
            )

    # Checkpoint cadence in steps.  Rounded rather than floored so an interval
    # that is not an exact multiple of dt (2.0 / 0.02 lands on 99.9999... in
    # binary floating point) still gives the 100 steps it obviously means.
    if CKPT_INTERVAL_TIME > 0:
        ckpt_every = int(round(CKPT_INTERVAL_TIME / abs(cfg.evolve_dt)))
        if ckpt_every < 1:
            raise ValueError(
                f"CKPT_INTERVAL_TIME={CKPT_INTERVAL_TIME} is shorter than one "
                f"step of dt={cfg.evolve_dt}"
            )
        if RANK == 0:
            logger.info(
                "checkpointing every %d steps (%.6g a.u.); %d snapshot(s) over "
                "%d steps",
                ckpt_every,
                CKPT_INTERVAL_TIME,
                -(-cfg.nsteps // ckpt_every),
                cfg.nsteps,
            )
    else:
        ckpt_every = 0

    stem = os.path.join(OUTPUT_DIR, f"{cfg.tag}{RUN_LABEL}")
    if RANK == 0:
        os.makedirs(OUTPUT_DIR, exist_ok=True)

    # One evolve() call per checkpoint interval.  TdMpsJob.evolve continues from
    # self.evolve_times[-1], so chunking it is equivalent to one long call --
    # it only gives the driver a place to write the state from.
    t_evolve = 0.0
    steps_left = cfg.nsteps - int(round(t_resume / cfg.evolve_dt))
    segment_steps = 0
    last_step_seconds = 0.0
    snapshots = []
    while steps_left > 0:
        chunk = min(ckpt_every, steps_left) if ckpt_every else steps_left
        if segment_steps:
            budget = float(os.getenv('REPRO_JOB_END_EPOCH','inf'))-time.time()-float(os.getenv('RECOVERY_MARGIN_SECONDS','14400'))
            estimate = max(t_evolve/segment_steps, last_step_seconds)*2
            if np.isfinite(budget):
                chunk = min(chunk,max(1,int(max(0,budget)/max(estimate,1e-6))))
        t_chunk = time.perf_counter()
        job.evolve(evolve_dt=cfg.evolve_dt, nsteps=chunk)
        COMM.Barrier()
        elapsed_chunk = time.perf_counter() - t_chunk
        t_evolve += elapsed_chunk
        last_step_seconds = elapsed_chunk/chunk
        steps_left -= chunk
        segment_steps += chunk

        # Collective: every rank has to reach the reduce, and every rank has to
        # reach dump_final_state, which is collective itself.
        wall_so_far = COMM.reduce(t_evolve, op=MPI.MAX, root=0)
        if ckpt_every and SAVE_FINAL_MPS:
            snap_dir = os.path.join(
                OUTPUT_DIR,
                f"{cfg.tag}{RUN_LABEL}_{_time_tag(job.latest_evolve_time)}_mps",
            )
            # Populations first, so a checkpoint that dies half-written -- the
            # most failure-prone step, 271 GiB across 841 files -- costs the
            # restart point and not the physics.
            if RANK == 0:
                _write_populations(
                    job, cfg, stem, wall_so_far, t_model, t_setup, t_resume,
                    memory_log, "ok" if steps_left == 0 else "running",
                )
            COMM.Barrier()
            layout = mpi_common.AlphaLayout(job.latest_mps.N_electron)
            checkpoint.dump_final_state(job, snap_dir, layout, COMM, RANK, cfg=cfg)
            snapshots.append(snap_dir)
            deadline = float(os.getenv('REPRO_JOB_END_EPOCH', 'inf'))
            limit = int(os.getenv('REPRO_SEGMENT_STEPS', '0'))
            if steps_left and (deadline-time.time() < float(os.getenv('RECOVERY_MARGIN_SECONDS','14400')) or (limit and segment_steps >= limit)):
                if RANK == 0:
                    done = len(job.evolve_times)-1
                    with open(os.path.join(snap_dir,'manifest.json'),'w') as handle:
                        json.dump(dict(complete=True,step=done),handle)
                    with open(os.path.join(OUTPUT_DIR,'continuation_request.json'),'w') as handle:
                        json.dump(dict(checkpoint=snap_dir,step=done,resume_kind='multiset_mps'),handle)
                COMM.Barrier()
                return
            if RANK == 0:
                logger.info(
                    "checkpoint %d/%d at t=%.6f -> %s (%d steps to go)",
                    len(snapshots),
                    len(snapshots) + -(-steps_left // ckpt_every),
                    float(job.latest_evolve_time),
                    snap_dir,
                    steps_left,
                )

    memory_log.append(
        _report_memory("after-evolve", ms_mps=job.latest_mps, ms_model=job.ms_model)
    )

    wall = COMM.reduce(t_evolve, op=MPI.MAX, root=0)
    mpi_krylov.summarize_patch_usage()
    mpi_hop.summarize_patch_usage()
    if mpi_expand is not None:
        mpi_expand.summarize_patch_usage()

    if RANK == 0:
        populations = np.array(job.e_occupations_array)
        times = np.array(job.evolve_times)
        logger.info(
            "evolve wall time %.1f s for %d steps (%.1f s/step)",
            wall,
            cfg.nsteps,
            wall / max(cfg.nsteps, 1),
        )
        logger.info("final population sum: %.12f", populations[-1].sum())
        logger.info("final population max: %.6e", populations[-1].max())

        os.makedirs(OUTPUT_DIR, exist_ok=True)
        _write_populations(
            job, cfg, stem, wall, t_model, t_setup, t_resume, memory_log, "ok"
        )
        logger.info("wrote %s.npz and %s_summary.json", stem, stem)

    # Deliberately the last thing the program does, and on every rank.  The
    # populations and the summary are already on disk by this point, so if the
    # checkpoint fails -- and it is the most failure-prone step, writing 344 GiB
    # across 841 files -- it costs the restart point, not the run.  The failure
    # is not swallowed: dump_final_state is collective, so a rank that returned
    # early while the others waited in its barrier would hang the job instead.
    if SAVE_FINAL_MPS and not snapshots:
        COMM.Barrier()
        layout = mpi_common.AlphaLayout(job.latest_mps.N_electron)
        checkpoint.dump_final_state(job, ckpt_dir, layout, COMM, RANK, cfg=cfg)
        if RANK == 0:
            logger.info(
                "to continue this evolution: RESUME_FROM=%s", os.path.abspath(ckpt_dir)
            )
    elif snapshots and RANK == 0:
        # The last interval checkpoint already holds the final state, and a
        # second copy of it under _final_mps would cost another 271 GiB.
        logger.info(
            "final state is the last interval checkpoint; "
            "to continue this evolution: RESUME_FROM=%s",
            os.path.abspath(snapshots[-1]),
        )

    if RANK == 0:
        with open(os.path.join(OUTPUT_DIR,'progress.json'),'w') as handle:
            json.dump(dict(status='complete',steps_done=len(job.evolve_times)-1,latest_time=float(job.latest_evolve_time)),handle)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logger.exception("rank %d failed; aborting the MPI job.", RANK)
        sys.stdout.flush()
        sys.stderr.flush()
        COMM.Abort(1)
        sys.exit(1)
