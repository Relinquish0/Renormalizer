# -*- coding: utf-8 -*-

"""Four-GPU zero-temperature multiset-MPS driver for Holstein 11x11, g=1.

The implementation is adapted from ``../../2DHolstein_11x11_ft/4gpu_ft``.
Four MPI ranks shard the 121 electronic alpha rows, their environments, and the
Lanczos basis across four GPUs.  Results use the same npz/xlsx names and fields
as the single-GPU coupling sweep, plus a JSON resource/timing summary.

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
``mpi_shard_patch`` for what each stage covers.  Production uses stage 4, where
each rank holds about 31 owned rows plus the nearest-neighbour ghost halo.
"""

import json
import os
import sys
import time

from mpi4py import MPI

# The patch modules import each other by flat name, so this directory has to be
# importable however the driver was launched.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mpi_common as mpi_common

mpi_common.configure_rank_gpu()

COMM = mpi_common.COMM
RANK = mpi_common.RANK
SIZE = mpi_common.SIZE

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

import memory
from holstein_g import LIGHTWEIGHT_OBSERVABLES, HolsteinGConfig, build_model

OUTPUT_DIR = os.environ.get("OUTPUT_DIR", ".")
RUN_LABEL = os.environ.get("RUN_LABEL", "")
# SETUP_ONLY stops the run early so the host-side ceiling can be measured
# cheaply, without paying for a full TDVP sweep:
#
#   0  full run
#   1  stop after the model, MPOs and the initial state are built
#   2  also build the per-pair environment cache before stopping
#
# Level 2 exists because level 1 systematically *understates* the footprint: the
# environment cache is only allocated on the first evolution step.  Level 2
# builds it explicitly so a memory probe measures the deciding host-side term.
_SETUP_ONLY_RAW = os.environ.get("SETUP_ONLY", "0").strip().lower()
if _SETUP_ONLY_RAW in {"2", "environ", "environment"}:
    SETUP_ONLY, PROBE_ENVIRON = True, True
else:
    SETUP_ONLY = _SETUP_ONLY_RAW not in {"0", "false", "no", "", "off"}
    PROBE_ENVIRON = False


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


def _log_header(cfg):
    logger.info("=" * 72)
    logger.info(
        "lattice %dx%d (%d sites), m=%d, dt=%s, steps=%d (snapshots %d)",
        cfg.nrow,
        cfg.ncol,
        cfg.n_sites,
        cfg.max_bonddim,
        cfg.evolve_dt,
        cfg.nsteps,
        cfg.n_snapshots,
    )
    logger.info(
        "parameters: omega0=%s, J=%s, g=%s, nu_max=%d, periodic=%s, scheme=2",
        cfg.omega_0,
        cfg.j,
        cfg.g,
        cfg.nu_max,
        cfg.periodic,
    )
    logger.info("temperature: zero")
    logger.info("initial FC site: %d", cfg.initial_site)
    logger.info(
        "startup substeps enabled: %s, count: %d",
        cfg.if_startup_substeps,
        cfg.startup_substeps_n,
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


def _write_results(cfg, stem, job, times, populations, timings, memory_log):
    np.savez(
        stem + ".npz",
        coupling=cfg.g,
        nrow=cfg.nrow,
        ncol=cfg.ncol,
        initial_site=cfg.initial_site,
        max_bonddim=cfg.max_bonddim,
        evolve_dt=cfg.evolve_dt,
        nsteps=cfg.nsteps,
        time_series=times,
        e_occupations=populations,
        if_rdm=False,
        bond_entropy_observables=False,
        mpi_size=np.array(SIZE),
        shard_stage=np.array(mpi_shard.STAGE),
        wall_time_seconds=np.array(timings["evolve_seconds"]),
        setup_seconds=np.array(timings["setup_seconds"]),
        model_seconds=np.array(timings["model_seconds"]),
    )

    # The xlsx mirrors the sweep's format (bare population matrix, no header) so
    # the existing plotting scripts read it unchanged.  A missing openpyxl must
    # not throw away a multi-day run, hence the guard.
    try:
        import pandas as pd

        pd.DataFrame(populations).to_excel(stem + ".xlsx", index=False, header=False)
    except Exception:
        logger.exception("failed to write %s.xlsx; the npz is already on disk.", stem)

    summary = {"config": cfg.as_dict(), "memory": memory_log, "status": "ok"}
    summary.update(timings)
    summary.update(
        {
            "mpi_size": SIZE,
            "shard_stage": mpi_shard.STAGE,
            "krylov_mode": os.environ.get("RENO_MPI_KRYLOV_MODE", "distributed"),
            "krylov_block": int(os.environ.get("RENO_MS_KRYLOV_BLOCK", "24")),
            "final_population_sum": float(populations[-1].sum()),
            "final_population_max": float(populations[-1].max()),
        }
    )
    with open(stem + "_summary.json", "w") as handle:
        json.dump(summary, handle, indent=2)
    logger.info("wrote %s.npz, %s.xlsx and %s_summary.json", stem, stem, stem)


def main():
    cfg = HolsteinGConfig()
    memory_log = []

    if RANK == 0:
        _log_header(cfg)
    logger.info("rank %d/%d -> backend GPU %s", RANK, SIZE, BACKEND_GPU_ID)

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
        if_startup_substeps=cfg.if_startup_substeps,
        startup_substeps_n=cfg.startup_substeps_n,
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
        logger.info("0th population: %s", np.asarray(job.e_occupations_array[0]))

    t_environ = 0.0
    if SETUP_ONLY and PROBE_ENVIRON:
        COMM.Barrier()
        t_environ = time.perf_counter()
        # Same entry point the evolution uses, so this measures the cache the
        # sweep would really hold -- including the alpha sharding, which only
        # gives each rank the pairs it owns.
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

    t_evolve = time.perf_counter()
    job.evolve(evolve_dt=cfg.evolve_dt, nsteps=cfg.nsteps)
    COMM.Barrier()
    t_evolve = time.perf_counter() - t_evolve
    memory_log.append(
        _report_memory("after-evolve", ms_mps=job.latest_mps, ms_model=job.ms_model)
    )

    wall = COMM.reduce(t_evolve, op=MPI.MAX, root=0)
    mpi_krylov.summarize_patch_usage()
    mpi_hop.summarize_patch_usage()
    if mpi_expand is not None:
        mpi_expand.summarize_patch_usage()

    if RANK == 0:
        populations = np.asarray(job.e_occupations_array)
        times = np.asarray(job.evolve_times)
        logger.info(
            "evolve wall time %.1f s for %d steps (%.1f s/step)",
            wall,
            cfg.nsteps,
            wall / max(cfg.nsteps, 1),
        )
        logger.info("final population sum: %.12f", populations[-1].sum())
        logger.info("final population max: %.6e", populations[-1].max())

        os.makedirs(OUTPUT_DIR, exist_ok=True)
        _write_results(
            cfg,
            os.path.join(OUTPUT_DIR, f"{cfg.tag}{RUN_LABEL}"),
            job,
            times,
            populations,
            {
                "model_seconds": t_model,
                "setup_seconds": t_setup,
                "evolve_seconds": wall,
                "seconds_per_step": wall / max(cfg.nsteps, 1),
            },
            memory_log,
        )


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logger.exception("rank %d failed; aborting the MPI job.", RANK)
        sys.stdout.flush()
        sys.stderr.flush()
        COMM.Abort(1)
        sys.exit(1)
