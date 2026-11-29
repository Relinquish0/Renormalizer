# -*- coding: utf-8 -*-

"""4-GPU multiset-TTN driver for P3HT:PCBM at zero temperature.

Layout and conventions follow
``multiset_202608/2DHolstein_11x11_ft/4gpu_ft/code/run_dynamics_ft.py``; the
physics and the ansatz are the established P3HT:PCBM TreeX case, reproduced on
four GPUs at a bond dimension the single card cannot reach.

Patch installation order matters and is enforced here:

1. ``mpi_common.configure_rank_gpu()`` *before* anything imports the Renormalizer
   backend -- ``RENO_GPU`` is read at import time and never re-read, so a later
   call would leave every rank on GPU 0.
2. ``mpi_krylov_patch.install_patch()`` before the first evolution step, which
   redirects ``renormalizer.tn.multiset_time_evolution.expm_krylov`` at the
   distributed Lanczos.  Unlike the finite-temperature MPS case there is no hop
   patch and no expand patch: the multiset TTN's Hamiltonian action already
   batches over active pairs, and the expansion is sharded inside
   ``ms_ttn_shard.ShardedMsTTN`` rather than by patching the library.
3. ``ShardedMsTTN`` last, because it needs the pair list to decide its row
   layout and it registers that layout with the Krylov patch.

``SETUP_ONLY`` stops the run early so the footprint can be measured without
paying for a sweep:

    0  full run
    1  stop after the tree, the local MsTTNO and the expanded initial state
    2  also build one environment cache and take one TDVP step, then stop

Level 2 is the one worth running before committing days of queue time: the
environment cache and the Krylov basis are only allocated once the sweep starts,
and they are the two terms the bond-dimension budget is most exposed on.  It
costs minutes.

Zero temperature: no purification, no thermal field, no ancilla.  The initial
state is the vibrational vacuum on one electronic row (``INITIAL_SITE``, LE1 by
default), which is the same initial condition as the single-GPU treeX runs.
"""

import json
import logging
import os
import sys
import time

from mpi4py import MPI

# The modules in this directory import each other by flat name, so the directory
# has to be importable however the driver was launched.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mpi_common

mpi_common.configure_rank_gpu()

COMM = mpi_common.COMM
RANK = mpi_common.RANK
SIZE = mpi_common.SIZE

# Slurm merges every MPI process into one output stream. Keep that stream a
# rank-0 record: non-root ranks still participate in every collective but do
# not emit Python stdout/stderr. OpenMPI's own same-node transport warning is
# disabled by the launcher's ``--mca btl ^openib`` option.
if RANK != 0:
    _quiet_fd = os.open(os.devnull, os.O_WRONLY)
    os.dup2(_quiet_fd, sys.stdout.fileno())
    os.dup2(_quiet_fd, sys.stderr.fileno())
    os.close(_quiet_fd)

import numpy as np

import mpi_krylov_patch as mpi_krylov

mpi_krylov.install_patch()

from renormalizer.mps.backend import GPU_ID as BACKEND_GPU_ID
from renormalizer.mps.backend import USE_GPU
from renormalizer.multiset.multiset_model import MultisetModel
from renormalizer.tn.multiset_ttn import MsTTNEnviron
from renormalizer.utils.log import package_logger as logger

# Sweep timing lives at DEBUG, while one complete SciPy ``DescribeResult`` of
# Krylov iteration counts is emitted at INFO after every TDVP step.  The
# process-level rank filter below keeps this rank-0-only in the Slurm log.
logging.getLogger("renormalizer.tn.multiset_time_evolution").setLevel(logging.INFO)
if RANK == 0:
    logger.setLevel(logging.INFO)
else:
    logger.setLevel(logging.CRITICAL + 1)

import memory
import ms_ttn_shard
import p3ht_treeX

OUTPUT_DIR = os.environ.get("OUTPUT_DIR", ".")
# Appended to the file stem, which is otherwise ``<job>_m<chi>``.  A separator is
# added here so callers can pass a bare word ("probe") and still get
# ``..._m96_probe.npz`` rather than ``..._m96probe.npz``.
RUN_LABEL = os.environ.get("RUN_LABEL", "").strip()
if RUN_LABEL and not RUN_LABEL.startswith(("_", "-", ".")):
    RUN_LABEL = "_" + RUN_LABEL

_SETUP_ONLY_RAW = os.environ.get("SETUP_ONLY", "0").strip().lower()
if _SETUP_ONLY_RAW in {"2", "environ", "environment"}:
    SETUP_ONLY, PROBE_ENVIRON = True, True
else:
    SETUP_ONLY, PROBE_ENVIRON = (
        _SETUP_ONLY_RAW not in {"0", "false", "no", "", "off"},
        False,
    )


def _is_measurement_step(istep, interval, nsteps):
    """Measure at the final state and optionally at a positive interval.

    Step zero still records populations, but deliberately skips the expensive
    RDM and bond-entropy contractions requested only along the trajectory.
    An interval less than or equal to zero means final-only.
    """
    if istep <= 0:
        return False
    if istep == nsteps:
        return True
    return interval > 0 and istep % interval == 0


def _report_memory(phase, sharded=None, ms_ttne=None):
    """Log per-rank host and GPU high-water marks; return rank 0's view."""
    host = mpi_common.host_peak_gb()
    host_current = mpi_common.host_rss_gb()
    _pool_used, pool_total, dev_used, dev_total = mpi_common.gpu_report()
    hosts = mpi_common.gather_all(host)
    hosts_current = mpi_common.gather_all(host_current)
    devs = mpi_common.gather_all(dev_used)
    pools = mpi_common.gather_all(pool_total)

    record = memory.snapshot(phase, sharded=sharded, ms_ttne=ms_ttne)
    state = {}
    if "state" in record:
        state = {
            "state_resident_gb": mpi_common.gather_all(record["state"]["resident_gb"]),
            "state_owned_gb": mpi_common.gather_all(record["state"]["owned_gb"]),
            "state_device_gb": mpi_common.gather_all(record["state"]["device_gb"]),
            "state_rows": mpi_common.gather_all(record["state"]["n_sets"]),
            "operator_gb": mpi_common.gather_all(record["operator"]["total_gb"]),
        }
    if "environ" in record:
        state["environ_gb"] = mpi_common.gather_all(record["environ"]["total_gb"])
        state["environ_tensors"] = mpi_common.gather_all(record["environ"]["n_environ"])

    if RANK == 0:
        logger.info(
            "[mem/%s] host current/peak GiB per rank: %s / %s (current sum %.1f, peak sum %.1f); "
            "GPU used GiB per rank: %s "
            "(of %.1f); cupy pool GiB per rank: %s",
            phase,
            ["%.1f" % v for v in hosts_current],
            ["%.1f" % v for v in hosts],
            sum(hosts_current),
            sum(hosts),
            ["%.2f" % v for v in devs],
            dev_total,
            ["%.2f" % v for v in pools],
        )
        if state:
            logger.info(
                "[mem/%s] whole state %.2f GiB (sum of owned rows); resident per rank "
                "%s GiB over %s rows; on device %s GiB; local operator %s GiB",
                phase,
                sum(state["state_owned_gb"]),
                ["%.2f" % v for v in state["state_resident_gb"]],
                ["%d" % v for v in state["state_rows"]],
                ["%.2f" % v for v in state["state_device_gb"]],
                ["%.3f" % v for v in state["operator_gb"]],
            )
        if "environ_gb" in state:
            logger.info(
                "[mem/%s] environments: %.2f GiB total over %d tensors; per rank %s GiB",
                phase,
                sum(state["environ_gb"]),
                int(sum(state["environ_tensors"])),
                ["%.2f" % v for v in state["environ_gb"]],
            )
        for line in memory.format_snapshot(record):
            logger.info("[mem/%s] rank 0 %s", phase, line)

    out = {
        "phase": phase,
        "host_current_gb": hosts_current,
        "host_peak_gb": hosts,
        "gpu_used_gb": devs,
        "gpu_pool_gb": pools,
        "gpu_total_gb": dev_total,
    }
    out.update(state)
    return out


def _report_step_memory(istep):
    """Cheap leak probe after a step has released its environment."""
    current = mpi_common.gather_all(mpi_common.host_rss_gb())
    peak = mpi_common.gather_all(mpi_common.host_peak_gb())
    pool_used, pool_total, dev_used, _dev_total = mpi_common.gpu_report()
    gpu_used = mpi_common.gather_all(dev_used)
    gpu_pool_used = mpi_common.gather_all(pool_used)
    gpu_pool_total = mpi_common.gather_all(pool_total)
    if RANK == 0:
        logger.info(
            "[mem/step=%d] host current GiB/rank=%s sum=%.2f; host peak sum=%.2f; "
            "GPU device used GiB/rank=%s; CuPy pool used/total GiB/rank=%s/%s",
            istep,
            ["%.2f" % value for value in current],
            sum(current),
            sum(peak),
            ["%.2f" % value for value in gpu_used],
            ["%.2f" % value for value in gpu_pool_used],
            ["%.2f" % value for value in gpu_pool_total],
        )
    return {
        "phase": f"step={istep}",
        "host_current_gb": current,
        "host_peak_gb": peak,
        "gpu_used_gb": gpu_used,
        "gpu_pool_used_gb": gpu_pool_used,
        "gpu_pool_gb": gpu_pool_total,
    }


def _log_header(cfg, model_module, sharded):
    logger.info("=" * 78)
    logger.info(
        "P3HT:PCBM multiset TTN (%s), %d electronic rows, chi=%d, "
        "%d steps to %.1f fs",
        cfg.tree_family,
        sharded.nset,
        cfg.max_bonddim,
        cfg.nsteps,
        cfg.total_fs,
    )
    if cfg.early_dt_fs > 0:
        n_early = cfg._segment_steps(
            cfg.early_until_fs, cfg.early_dt_fs, "early"
        )
        logger.info(
            "time grid: %d x %.3f fs through %.1f fs, then %d x %.3f fs",
            n_early,
            cfg.early_dt_fs,
            cfg.early_until_fs,
            cfg.nsteps - n_early,
            cfg.dt_fs,
        )
    else:
        logger.info("time grid: %d x %.3f fs", cfg.nsteps, cfg.dt_fs)
    logger.info(
        "model: %d OT sites x %d modes + %d F modes + R, initial row %d (%s)",
        model_module.N_OT,
        model_module.N_MODE,
        model_module.N_MODE,
        cfg.initial_site,
        sharded.state_labels[cfg.initial_site],
    )
    logger.info(
        "comparison settings: primitive_basis=%s tree_family=%s tree_topology=%s",
        cfg.primitive_basis,
        cfg.tree_family,
        cfg.topology_label,
    )
    # Dummy nodes carry a BasisDummy and so appear in basis_list; the vibrational
    # modes are the ones with nbas > 1.
    vibrational = [
        dim for dims in sharded.basis.pbond_dims for dim in dims if dim > 1
    ]
    logger.info(
        "tree: %d nodes, %d vibrational modes, largest physical bond %d",
        len(sharded.basis.node_list),
        len(vibrational),
        max(vibrational),
    )
    logger.info(
        "shard: stage=%d, ranks=%d, %d active pairs, krylov block=%d, GPU=%s",
        sharded.stage,
        SIZE,
        len(sharded.global_pairs),
        mpi_krylov.BLOCK_SIZE,
        USE_GPU,
    )
    entropy_schedule = (
        "final only"
        if cfg.entropy_interval <= 0
        else f"every {cfg.entropy_interval} step(s) + final"
    )
    rdm_schedule = (
        "final only"
        if cfg.rdm_interval <= 0
        else f"every {cfg.rdm_interval} step(s) + final"
    )
    logger.info(
        "observables: bond entropy %s (%s), rdm_el %s (%s)",
        entropy_schedule,
        cfg.if_bond_entropy,
        rdm_schedule,
        cfg.if_rdm,
    )
    logger.info("output dir: %s", os.path.abspath(OUTPUT_DIR))
    logger.info("=" * 78)


def _write_results(cfg, stem, series, timings, memory_log, sharded, model_module):
    times = np.asarray(series["time_fs"], dtype=float)
    populations = np.asarray(series["e_occupations"], dtype=float)
    n_ot = model_module.N_OT
    payload = dict(
        time_fs=times,
        state_labels=np.asarray(sharded.state_labels, dtype=object),
        e_occupations=populations,
        le_occupations=populations[:, :n_ot],
        cs_occupations=populations[:, n_ot:],
        le1_occupation=populations[:, 0],
        max_bonddim=np.array(cfg.max_bonddim),
        bond_dims=np.asarray(series["bond_dims"], dtype=object),
        active_pairs=np.asarray(sharded.global_pairs, dtype=int),
        mpi_size=np.array(SIZE),
        shard_stage=np.array(sharded.stage),
        primitive_basis=np.array(cfg.primitive_basis),
        tree_family=np.array(cfg.tree_family),
        tree_topology=np.array(cfg.topology_label),
        owned_rows=np.asarray(sharded.owned_global_rows(), dtype=int),
        wall_time_seconds=np.array(timings["evolve_seconds"]),
        setup_seconds=np.array(timings["setup_seconds"]),
    )
    if series["S_maxbond_normed"]:
        payload["entropy_time_fs"] = np.asarray(series["entropy_time_fs"], dtype=float)
        payload["S_maxbond"] = np.asarray(series["S_maxbond_normed"], dtype=float)
        payload["S_maxbond_normed"] = np.asarray(series["S_maxbond_normed"], dtype=float)
        payload["S_maxbond_unnormed"] = np.asarray(
            series["S_maxbond_unnormed"], dtype=float
        )
    if series["rdm_el"]:
        payload["rdm_time_fs"] = np.asarray(series["rdm_time_fs"], dtype=float)
        payload["rdm_el"] = np.asarray(series["rdm_el"])
        payload["S_el"] = np.asarray(series["S_el"], dtype=float)
    np.savez(stem + ".npz", **payload)

    # The xlsx mirrors the single-GPU treeX output (bare population matrix, no
    # header) so the existing plotting scripts read it unchanged.  A missing
    # openpyxl must not throw away a multi-day run, hence the guard.
    try:
        import pandas as pd

        pd.DataFrame(populations).to_excel(stem + ".xlsx", index=False, header=False)
    except Exception:
        logger.exception("failed to write %s.xlsx; the npz is already on disk.", stem)

    summary = {
        "config": cfg.as_dict(),
        "shard": sharded.describe(),
        "memory": memory_log,
        "mpi_size": SIZE,
        "krylov_block": mpi_krylov.BLOCK_SIZE,
        "final_population_sum": float(populations[-1].sum()),
        "final_le1_population": float(populations[-1][0]),
        "final_cs_population": float(populations[-1][n_ot:].sum()),
        "status": "ok",
    }
    summary.update(timings)
    with open(stem + "_summary.json", "w") as handle:
        json.dump(summary, handle, indent=2, default=str)
    logger.info("wrote %s.npz, %s.xlsx and %s_summary.json", stem, stem, stem)


def _observables(sharded, cfg, istep):
    """Populations always; the expensive two on their own intervals."""
    populations = sharded.population()
    entropy = None
    if cfg.if_bond_entropy and _is_measurement_step(
        istep, cfg.entropy_interval, cfg.nsteps
    ):
        entropy = sharded.bond_entropy_summary()
    rdm = None
    if cfg.if_rdm and _is_measurement_step(istep, cfg.rdm_interval, cfg.nsteps):
        rdm = sharded.rdm_el()
    return populations, entropy, rdm


def _electronic_entropy(rdm):
    from renormalizer.utils import calc_vn_entropy_dm

    hermitian = (rdm + rdm.conj().T) / 2
    return float(calc_vn_entropy_dm(hermitian))


def main():
    cfg = p3ht_treeX.TreeXConfig()
    memory_log = []

    model_module = p3ht_treeX.load_model_module()
    model = model_module.P3HTPCBMModel(primitive_basis=cfg.primitive_basis)
    compress_config = p3ht_treeX.make_compress_config(cfg.max_bonddim)
    evolve_config = p3ht_treeX.make_evolve_config()

    COMM.Barrier()
    t_model = time.perf_counter()
    ms_model = MultisetModel(
        model,
        max_bonddim=cfg.max_bonddim,
        evolve_config=evolve_config,
        compress_config=compress_config,
        auto_init=False,
    )
    basis_tree = p3ht_treeX.build_basis_tree(
        ms_model.init_model.basis,
        model_module.N_OT,
        model_module.N_MODE,
        max_bonddim=cfg.max_bonddim,
        family=cfg.tree_family,
        tree_x_topology=cfg.tree_topology,
    )
    final_tree_max_dims = None
    if cfg.tree_family == p3ht_treeX.TREE_FAMILY_TREE:
        # Reproduce the published Tree ansatz: chi is the maximum dimension,
        # while the terminal OT11--13 branches use max(chi/8, 16).
        final_tree_max_dims = np.asarray(basis_tree.bond_dims, dtype=int)
        compress_config.max_dims = final_tree_max_dims.copy()
        compress_config.bond_dim_max_value = int(np.max(compress_config.max_dims))
        if cfg.bootstrap_bonddim > 0:
            # Bond-dimension continuation: the published Tree keeps terminal
            # OT11--13 branches at 16 for both chi=64 and chi=128.  Form that
            # physically validated terminal basis at the bootstrap rank first;
            # the second expansion then has zero target on those bonds and can
            # only enrich central bonds.
            compress_config.max_dims = np.minimum(
                final_tree_max_dims, int(cfg.bootstrap_bonddim)
            )
            compress_config.bond_dim_max_value = int(
                np.max(compress_config.max_dims)
            )
    t_model = time.perf_counter() - t_model

    t_setup = time.perf_counter()
    sharded = ms_ttn_shard.ShardedMsTTN(
        basis_tree,
        ms_model.MsModel,
        ms_model.N_electron,
        compress_config,
        evolve_config,
        initial_site=cfg.initial_site,
        stage=cfg.shard_stage,
    )
    sharded.state_labels = list(model.state_labels)
    if RANK == 0:
        _log_header(cfg, model_module, sharded)
    logger.info("rank %d/%d -> backend GPU %s", RANK, SIZE, BACKEND_GPU_ID)

    if cfg.bootstrap_bonddim > 0:
        # At chi=64 the historical batch union is both affordable and known to
        # produce the correct P3HT terminal populations.  It avoids the order
        # dependence of repeated fixed-rank truncations.  The high-rank stage
        # below switches back to the memory-safe sequential union.
        previous_sum_mode = os.environ.get("RENO_MS_TTN_SUM_MODE")
        os.environ["RENO_MS_TTN_SUM_MODE"] = "batch"
        if RANK == 0:
            logger.info(
                "staged TTN expansion 1/2: bootstrap max bond %d with batch Krylov union",
                cfg.bootstrap_bonddim,
            )
        sharded.expand_bond_dimension()
        COMM.Barrier()
        if RANK == 0:
            logger.info(
                "staged TTN expansion 1/2 complete: max %d mean %.2f",
                max(sharded.bond_dims),
                float(np.mean(sharded.bond_dims)),
            )

        sharded.compress_config.max_dims = final_tree_max_dims.copy()
        sharded.compress_config.bond_dim_max_value = int(
            np.max(final_tree_max_dims)
        )
        os.environ["RENO_MS_TTN_SUM_MODE"] = "sequential"
        if RANK == 0:
            logger.info(
                "staged TTN expansion 2/2: central bonds %d -> %d; "
                "saturated terminal bonds remain fixed",
                cfg.bootstrap_bonddim,
                cfg.max_bonddim,
            )
        sharded.expand_bond_dimension()
        if previous_sum_mode is None:
            os.environ.pop("RENO_MS_TTN_SUM_MODE", None)
        else:
            os.environ["RENO_MS_TTN_SUM_MODE"] = previous_sum_mode
    else:
        sharded.expand_bond_dimension()
    COMM.Barrier()
    t_setup = time.perf_counter() - t_setup

    # Keep the Slurm log rank-0-only while still printing every globally-owned
    # electronic component exactly once.  Each rank renders its owned TTNS
    # trees through Renormalizer's MsTTNS.print_shape; rank 0 only gathers and
    # writes those already-formatted lines.  Ghost components are omitted
    # because their owner prints the same tree.
    owned_rows = sharded.owned_global_rows()
    local_shape_lines = []
    sharded.ms_ttns.print_shape(
        full=True,
        print_function=local_shape_lines.append,
        component_indices=range(sharded.n_owned),
        component_labels=[
            f"{global_row} ({model.state_labels[global_row]})"
            for global_row in owned_rows
        ],
    )
    shape_lines_by_rank = COMM.gather(local_shape_lines, root=0)
    if RANK == 0:
        logger.info(
            "expanded TTNS tree tensor shapes for all %d electronic components:",
            sharded.nset,
        )
        for rank, shape_lines in enumerate(shape_lines_by_rank):
            logger.info("component trees owned by MPI rank %d:", rank)
            for line in shape_lines:
                logger.info(line)
        logger.info("end expanded TTNS tree tensor shapes")
    memory_log.append(_report_memory("after-setup", sharded=sharded))

    t_environ = t_first_step = 0.0
    if SETUP_ONLY and PROBE_ENVIRON:
        COMM.Barrier()
        t_environ = time.perf_counter()
        # The same object the sweep builds on its first line, so this measures the
        # cache the evolution really holds -- including the pair sharding, which
        # gives each rank only the blocks it owns.
        sharded.ensure_complex_state()
        ms_ttne = MsTTNEnviron(sharded.ms_ttns, sharded.ms_ttno)
        COMM.Barrier()
        t_environ = time.perf_counter() - t_environ
        memory_log.append(_report_memory("after-environ", sharded=sharded, ms_ttne=ms_ttne))
        ms_ttne.release()
        del ms_ttne
        sharded._release_step_memory()

        COMM.Barrier()
        t_first_step = time.perf_counter()
        sharded.evolve(cfg.step_au)
        COMM.Barrier()
        t_first_step = time.perf_counter() - t_first_step
        memory_log.append(_report_memory("after-first-step", sharded=sharded))
        drift = sharded.check_row_consistency()
        # population() performs an MPI Allgatherv; every rank must enter the
        # collective even though only rank 0 writes the diagnostic.
        population_after_first_step = sharded.population()
        if RANK == 0:
            logger.info("setup probe ghost drift %.2e", drift)
            logger.info("population after one step: %s", np.array2string(population_after_first_step, precision=8))
        # A level-2 probe exists specifically to validate the preallocated
        # Krylov depth. Report it here because SETUP_ONLY skips production.
        mpi_krylov.summarize(logger, label="probe-first-step")

    if SETUP_ONLY:
        if RANK == 0:
            os.makedirs(OUTPUT_DIR, exist_ok=True)
            stem = os.path.join(OUTPUT_DIR, f"{cfg.tag}{RUN_LABEL}_setup")
            with open(stem + "_summary.json", "w") as handle:
                json.dump(
                    {
                        "config": cfg.as_dict(),
                        "shard": sharded.describe(),
                        "mpi_size": SIZE,
                        "model_seconds": t_model,
                        "setup_seconds": t_setup,
                        "environ_seconds": t_environ,
                        "first_step_seconds": t_first_step,
                        "memory": memory_log,
                        "status": "setup+environ" if PROBE_ENVIRON else "setup-only",
                    },
                    handle,
                    indent=2,
                    default=str,
                )
            logger.info("setup only: wrote %s_summary.json", stem)
        return

    series = {
        "time_fs": [0.0],
        "e_occupations": [],
        "bond_dims": [],
        "entropy_time_fs": [],
        "S_maxbond_normed": [],
        "S_maxbond_unnormed": [],
        "rdm_time_fs": [],
        "rdm_el": [],
        "S_el": [],
    }

    def record(istep, time_fs):
        populations, entropy, rdm = _observables(sharded, cfg, istep)
        series["e_occupations"].append(populations)
        series["bond_dims"].append(sharded.bond_dims)
        if entropy is not None:
            series["entropy_time_fs"].append(time_fs)
            series["S_maxbond_normed"].append(entropy[0])
            series["S_maxbond_unnormed"].append(entropy[1])
        if rdm is not None:
            series["rdm_time_fs"].append(time_fs)
            series["rdm_el"].append(rdm)
            series["S_el"].append(_electronic_entropy(rdm))
        if RANK == 0 and istep % max(cfg.log_interval, 1) == 0:
            logger.info(
                "step=%d time_fs=%.3f le1=%.10f cs_total=%.10f norm=%.12f "
                "S_maxbond=%s S_el=%s bond_dim_max=%d",
                istep,
                time_fs,
                populations[0],
                populations[model_module.N_OT :].sum(),
                populations.sum(),
                "%.8g" % entropy[0] if entropy is not None else "-",
                "%.8g" % series["S_el"][-1] if rdm is not None else "-",
                max(sharded.bond_dims),
            )
            logger.info(
                "electronic occupations step=%d time_fs=%.3f: %s",
                istep,
                time_fs,
                " ".join(
                    "%s=%.10e" % (label, population)
                    for label, population in zip(
                        sharded.state_labels, populations
                    )
                ),
            )
        # Keep Krylov convergence information in the production log even when
        # the library's sweep timing profiler is disabled. The final checkpoint
        # is emitted once after the loop below.
        checkpoint = (
            istep > 0
            and istep < cfg.nsteps
            and (
                _is_measurement_step(
                    istep, cfg.entropy_interval, cfg.nsteps
                )
                or _is_measurement_step(istep, cfg.rdm_interval, cfg.nsteps)
            )
        )
        if checkpoint:
            mpi_krylov.summarize(logger, label=f"step={istep}")

    # The initial state is normalised here so step 0's populations are directly
    # comparable with the single-GPU run, where ms_normalize runs inside evolve().
    sharded.normalize()
    record(0, 0.0)

    COMM.Barrier()
    t_evolve = time.perf_counter()
    current_time_fs = 0.0
    for istep, (step_fs, step_au) in enumerate(
        zip(cfg.step_schedule_fs, cfg.step_schedule_au), start=1
    ):
        if istep == 1 and cfg.startup_substeps_n > 1:
            absolute_times = np.logspace(
                np.log10(step_au * cfg.startup_substeps_min_ratio),
                np.log10(step_au),
                cfg.startup_substeps_n,
            )
            previous_time = 0.0
            if RANK == 0:
                logger.info(
                    "first %.3f fs TDVP step uses %d logarithmic startup "
                    "substeps (minimum ratio %.3g)",
                    step_fs,
                    cfg.startup_substeps_n,
                    cfg.startup_substeps_min_ratio,
                )
            for absolute_time in absolute_times:
                sharded.evolve(float(absolute_time - previous_time))
                previous_time = float(absolute_time)
        else:
            sharded.evolve(step_au)
        if cfg.memory_interval > 0 and istep % cfg.memory_interval == 0:
            memory_log.append(_report_step_memory(istep))
        current_time_fs += step_fs
        series["time_fs"].append(current_time_fs)
        record(istep, current_time_fs)
    COMM.Barrier()
    t_evolve = time.perf_counter() - t_evolve

    memory_log.append(_report_memory("after-evolve", sharded=sharded))
    drift = sharded.check_row_consistency()
    wall = COMM.reduce(t_evolve, op=MPI.MAX, root=0)
    mpi_krylov.summarize(logger)

    if RANK == 0:
        logger.info("evolution completed: steps=%d ghost drift=%.2e", cfg.nsteps, drift)
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        _write_results(
            cfg,
            os.path.join(OUTPUT_DIR, f"{cfg.tag}{RUN_LABEL}"),
            series,
            {
                "model_seconds": t_model,
                "setup_seconds": t_setup,
                "evolve_seconds": wall,
                "seconds_per_step": wall / max(cfg.nsteps, 1),
                "ghost_drift": drift,
            },
            memory_log,
            sharded,
            model_module,
        )


if __name__ == "__main__":
    try:
        main()
    except Exception:
        # Non-root stdout/stderr are intentionally quiet during a healthy run,
        # but losing the traceback from the failing rank makes an MPI_Abort
        # impossible to diagnose.  Persist one small file per failed rank in
        # the result directory before terminating the world communicator.
        import socket
        import traceback

        try:
            os.makedirs(OUTPUT_DIR, exist_ok=True)
            failure_path = os.path.join(
                OUTPUT_DIR, "rank_%02d_failure.log" % RANK
            )
            with open(failure_path, "a", buffering=1) as failure_file:
                failure_file.write("=" * 78 + "\n")
                failure_file.write(
                    "time=%s rank=%d/%d host=%s pid=%d\n"
                    % (
                        time.strftime("%Y-%m-%d %H:%M:%S"),
                        RANK,
                        SIZE,
                        socket.gethostname(),
                        os.getpid(),
                    )
                )
                traceback.print_exc(file=failure_file)
                failure_file.flush()
                os.fsync(failure_file.fileno())
        except Exception:
            # The original exception remains the important one.  Rank 0 still
            # has a live logger/stderr fallback if the result filesystem fails.
            pass

        if RANK == 0:
            logger.exception(
                "rank %d failed; traceback saved to %s; aborting MPI.",
                RANK,
                os.path.join(OUTPUT_DIR, "rank_%02d_failure.log" % RANK),
            )
            sys.stdout.flush()
            sys.stderr.flush()
        COMM.Abort(1)
        sys.exit(1)
