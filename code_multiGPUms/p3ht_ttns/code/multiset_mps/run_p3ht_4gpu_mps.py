# -*- coding: utf-8 -*-

"""Multi-GPU, zero-temperature multiset-MPS dynamics for P3HT:PCBM.

The generic alpha-row sharding, Hamiltonian action and distributed Krylov
implementation is shared with the validated 4-GPU 2D-Holstein driver.  This
file supplies the P3HT model, observables and final-only RDM/entropy pass.
"""

import json
import logging
import os
import sys
import time
from pathlib import Path

from mpi4py import MPI


CODE_DIR = Path(__file__).resolve().parent

# The MPI kernels live beside this driver so that the complete dynamics case
# consists only of p3ht/ plus the modified Renormalizer library.  They import
# one another by flat names and must be importable before anything imports
# renormalizer.mps.backend and reads RENO_GPU.
sys.path.insert(0, str(CODE_DIR))

import mpi_common

mpi_common.configure_rank_gpu()

COMM = mpi_common.COMM
RANK = mpi_common.RANK
SIZE = mpi_common.SIZE

import numpy as np

import memory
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

from p3ht_model import LIGHTWEIGHT_OBSERVABLES, N_OT, P3HTConfig, P3HTPCBMModel
from renormalizer.mps.backend import GPU_ID as BACKEND_GPU_ID
from renormalizer.mps.backend import USE_GPU
from renormalizer.multiset import MultisetChargeDiffusionDynamics
from renormalizer.multiset.multiset_mps import _state_inner_product
from renormalizer.utils import EvolveConfig, EvolveMethod, Quantity
from renormalizer.utils.log import package_logger as logger


# The repository-wide default is DEBUG.  Keep the production log at INFO on
# rank 0 so MPS compression internals do not generate gigabytes of output.
logger.setLevel(logging.INFO)
if RANK != 0:
    # Keep the shared Slurm log readable while retaining warnings and failures
    # from every rank.
    logger.setLevel(logging.WARNING)

OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", ".")).resolve()
VALIDATE_ONLY = os.environ.get("VALIDATE_ONLY", "0").lower() not in {
    "0", "false", "no", "off", ""
}
_SETUP_ONLY = os.environ.get("SETUP_ONLY", "0").strip().lower()
SETUP_ONLY = _SETUP_ONLY not in {"0", "false", "no", "off", ""}
PROBE_ENVIRON = _SETUP_ONLY in {"2", "environ", "environment"}


class P3HTDynamics(MultisetChargeDiffusionDynamics):
    """Add one rank-0 Krylov diagnostic after every physical time step."""

    def process_mps(self, mps):
        super().process_mps(mps)
        if RANK == 0 and len(self.evolve_times) > 1:
            stat = getattr(self.evolve_config, "stat", None)
            if stat is not None:
                logger.info("TDVP-PS Krylov space: %s", stat)


def _report_memory(phase, state=None, model=None):
    hosts = mpi_common.gather_all(mpi_common.host_peak_gb())
    pool_used, pool_total, dev_used, dev_total = mpi_common.gpu_report()
    devs = mpi_common.gather_all(dev_used)
    pools = mpi_common.gather_all(pool_total)
    out = {
        "phase": phase,
        "host_peak_gb": hosts,
        "gpu_used_gb": devs,
        "gpu_pool_gb": pools,
        "gpu_total_gb": dev_total,
    }
    if state is not None:
        layout = mpi_common.AlphaLayout(len(state.msmps))
        snap = memory.snapshot(
            phase, ms_mps=state, ms_model=model, owned_alphas=layout.owned
        )
        out["mps_resident_gb"] = mpi_common.gather_all(snap["mps"]["total_gb"])
        out["mps_owned_gb"] = mpi_common.gather_all(snap["mps_owned"]["total_gb"])
        out["mps_resident_sets"] = mpi_common.gather_all(snap["mps"]["n_sets"])
        if snap.get("environ"):
            out["environ_gb"] = mpi_common.gather_all(snap["environ"]["total_gb"])
    if RANK == 0:
        logger.info(
            "[mem/%s] host peak GiB/rank=%s (sum %.1f), GPU used=%s, pool=%s",
            phase,
            [round(x, 2) for x in hosts],
            sum(hosts),
            [round(x, 2) for x in devs],
            [round(x, 2) for x in pools],
        )
        if "mps_owned_gb" in out:
            logger.info(
                "[mem/%s] whole MPS %.2f GiB; resident/rank=%s GiB over %s rows",
                phase,
                sum(out["mps_owned_gb"]),
                [round(x, 2) for x in out["mps_resident_gb"]],
                [int(x) for x in out["mps_resident_sets"]],
            )
        if "environ_gb" in out:
            logger.info(
                "[mem/%s] environments/rank=%s GiB (sum %.2f)",
                phase,
                [round(x, 2) for x in out["environ_gb"]],
                sum(out["environ_gb"]),
            )
    return out


def _model_summary(model):
    vib_basis = [basis for basis in model.basis if not basis.is_electron]
    nbas = np.asarray([basis.nbas for basis in vib_basis], dtype=int)
    return {
        "topology": model.topology,
        "vibrational_order": [str(basis.dofs[0]) for basis in vib_basis],
        "electronic_states": len(model.state_labels),
        "vibrational_modes": len(vib_basis),
        "hamiltonian_terms": len(model.ham_terms),
        "primitive_nbas_min": int(nbas.min()),
        "primitive_nbas_max": int(nbas.max()),
        "primitive_nbas_sum": int(nbas.sum()),
    }


def _final_observables(state):
    """Compute bond entropy and the full electronic RDM only at the last step."""
    layout = mpi_common.AlphaLayout(state.N_electron)

    local_entropy = np.zeros(state.N_electron, dtype=float)
    for alpha in layout.owned:
        mps = state.msmps[alpha]
        if mps is None or np.isclose(mps.mp_norm, 0):
            continue
        entropy = np.asarray(mps.calc_bond_entropy(), dtype=float)
        local_entropy[alpha] = float(np.max(entropy)) if entropy.size else 0.0
    entropy_each = np.empty_like(local_entropy)
    COMM.Allreduce(local_entropy, entropy_each, op=MPI.SUM)

    # Stage-4 keeps only owned rows and coupling ghosts.  Broadcast one ket row
    # at a time so no rank ever materialises a second complete 26-row state.
    rho_local = np.zeros((state.N_electron, state.N_electron), dtype=np.complex128)
    for beta in range(state.N_electron):
        owner = layout.owner_of(beta)
        ket = state.msmps[beta] if RANK == owner else None
        ket = COMM.bcast(ket, root=owner)
        for alpha in layout.owned:
            rho_local[alpha, beta] = _state_inner_product(state.msmps[alpha], ket)
        del ket
    rho = np.empty_like(rho_local)
    COMM.Allreduce(rho_local, rho, op=MPI.SUM)
    rho = (rho + rho.conj().T) / 2.0

    eigenvalues = np.linalg.eigvalsh(rho)
    eigenvalues = eigenvalues[eigenvalues > np.finfo(float).eps]
    electronic_entropy = float(-np.sum(eigenvalues * np.log(eigenvalues)))
    return {
        "S_maxbond_eachset_final": entropy_each,
        "S_maxbond_final": float(np.max(entropy_each)),
        # Match MultisetChargeDiffusionDynamics.rdm_el_array convention.
        "rdm_el_final": rho.T,
        "S_el_final": electronic_entropy,
    }


def _write_results(cfg, model, job, final_obs, timings, memory_log):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = OUTPUT_DIR / cfg.tag
    populations = np.asarray(job.e_occupations_array)
    times_fs = np.asarray(job.evolve_times) * Quantity(1, "a.u.").as_unit("fs").value
    np.savez(
        str(stem) + ".npz",
        time_fs=times_fs,
        time_series=np.asarray(job.evolve_times),
        state_labels=np.asarray(model.state_labels, dtype=object),
        e_occupations=populations,
        le_occupations=populations[:, :N_OT],
        cs_occupations=populations[:, N_OT:],
        le1_occupation=populations[:, 0],
        max_bonddim=np.array(cfg.max_bonddim),
        dt_fs=np.array(cfg.dt_fs),
        total_fs=np.array(cfg.total_fs),
        primitive_basis=np.array(model.primitive_basis),
        topology=np.array(model.topology),
        mpi_size=np.array(SIZE),
        shard_stage=np.array(mpi_shard.STAGE),
        initial_expansion_mode=np.array(os.environ.get("RENO_MS_EXPANSION_MODE", "one_hop")),
        initial_expansion_coef=np.array(
            float(os.environ.get("RENO_MS_EXPANSION_COEF", "1e-10"))
        ),
        initial_graph_hint_maxdim=np.array(
            int(os.environ.get("RENO_MS_GRAPH_HINT_MAXDIM", "8"))
        ),
        initial_expansion_seed=np.array(
            os.environ.get("RENO_MS_EXPANSION_SEED", ""), dtype=str
        ),
        measurements=np.array("populations_each_step; RDM_and_bond_entropy_final_only"),
        **final_obs,
    )
    try:
        import pandas as pd

        pd.DataFrame(populations, columns=model.state_labels).to_excel(
            str(stem) + ".xlsx", index=False
        )
    except Exception:
        logger.exception("NPZ was saved, but XLSX export failed")

    summary = {
        "status": "ok",
        "config": cfg.as_dict(),
        "model": _model_summary(model),
        "mpi_size": SIZE,
        "shard_stage": mpi_shard.STAGE,
        "row_counts": mpi_common.partition_counts(2 * N_OT, SIZE)[0].tolist(),
        "krylov_mode": os.environ.get("RENO_MPI_KRYLOV_MODE", "distributed"),
        "krylov_block": int(os.environ.get("RENO_MS_KRYLOV_BLOCK", "64")),
        "initial_expansion": {
            "mode": os.environ.get("RENO_MS_EXPANSION_MODE", "one_hop"),
            "graph_rounds": int(os.environ.get("RENO_MS_GRAPH_ROUNDS", "0")),
            "graph_hint_maxdim": int(os.environ.get("RENO_MS_GRAPH_HINT_MAXDIM", "8")),
            "coef": float(os.environ.get("RENO_MS_EXPANSION_COEF", "1e-10")),
            "row_seed": os.environ.get("RENO_MS_EXPANSION_SEED"),
        },
        "final_population_sum": float(populations[-1].sum()),
        "final_S_maxbond": final_obs["S_maxbond_final"],
        "final_S_el": final_obs["S_el_final"],
        "timings": timings,
        "memory": memory_log,
    }
    with open(str(stem) + "_summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    logger.info("saved %s.npz, %s.xlsx and %s_summary.json", stem, stem, stem)


def main():
    if os.environ.get("RENO_MS_EXPANSION_MODE", "one_hop") == "full_graph" and mpi_shard.STAGE < 2:
        raise ValueError("full_graph expansion requires RENO_MS_SHARD_STAGE >= 2")
    if SIZE not in {4, 8} and not VALIDATE_ONLY:
        raise RuntimeError(
            f"production P3HT driver requires 4 or 8 MPI ranks, got {SIZE}"
        )

    cfg = P3HTConfig()
    if RANK == 0:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    COMM.Barrier()

    if RANK == 0:
        logger.info("=" * 72)
        logger.info(
            "P3HT:PCBM multiset-MPS (%s), %d GPUs, 26 rows, chi=%d, "
            "dt=%.3f fs, %d steps to %.1f fs",
            cfg.topology,
            SIZE,
            cfg.max_bonddim,
            cfg.dt_fs,
            cfg.nsteps,
            cfg.total_fs,
        )
        logger.info(
            "primitive_basis=%s, initial=%s, ranks=%d, row split=%s",
            cfg.primitive_basis,
            "LE1" if cfg.initial_site == 0 else cfg.initial_site,
            SIZE,
            mpi_common.partition_counts(2 * N_OT, SIZE)[0].tolist(),
        )
        logger.info(
            "stage=%d, krylov=%s/%s, rtol=%g, atol=%g, GPU=%s",
            mpi_shard.STAGE,
            os.environ.get("RENO_MPI_KRYLOV_MODE", "distributed"),
            os.environ.get("RENO_MS_KRYLOV_BLOCK", "64"),
            cfg.ivp_rtol,
            cfg.ivp_atol,
            USE_GPU,
        )
        logger.info("RDM and maximum bond entropy: final step only")
        logger.info("=" * 72)
    logger.info("rank %d/%d uses backend GPU %s", RANK, SIZE, BACKEND_GPU_ID)

    t0 = time.perf_counter()
    model = P3HTPCBMModel(cfg.primitive_basis, cfg.topology)
    model_seconds = time.perf_counter() - t0
    if RANK == 0:
        logger.info("model summary: %s", _model_summary(model))

    if VALIDATE_ONLY:
        if RANK == 0:
            logger.info("VALIDATE_ONLY completed")
        return

    evolve_config = EvolveConfig(
        method=EvolveMethod.tdvp_ps,
        guess_dt=cfg.evolve_dt_au,
        adaptive=False,
        ivp_rtol=cfg.ivp_rtol,
        ivp_atol=cfg.ivp_atol,
        ivp_solver="krylov",
    )
    t0 = time.perf_counter()
    job = P3HTDynamics(
        model=model,
        max_bonddim=cfg.max_bonddim,
        temperature=Quantity(0, "K"),
        evolve_config=evolve_config,
        initial_site=cfg.initial_site,
        stop_at_edge=False,
        use_init_hint=cfg.use_init_hint,
        if_startup_substeps=cfg.if_startup_substeps,
        startup_substeps_n=cfg.startup_substeps_n,
        if_rdm=False,
        observables=LIGHTWEIGHT_OBSERVABLES,
    )
    COMM.Barrier()
    setup_seconds = time.perf_counter() - t0
    memory_log = [_report_memory("after-setup", job.latest_mps, job.ms_model)]

    if SETUP_ONLY and PROBE_ENVIRON:
        job.ms_model._get_or_build_environ_list(job.latest_mps)
        COMM.Barrier()
        memory_log.append(
            _report_memory("after-environ", job.latest_mps, job.ms_model)
        )
    if SETUP_ONLY:
        if RANK == 0:
            with open(OUTPUT_DIR / f"{cfg.tag}_setup_summary.json", "w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "status": "setup-only",
                        "config": cfg.as_dict(),
                        "model": _model_summary(model),
                        "memory": memory_log,
                    },
                    handle,
                    indent=2,
                )
        return

    t0 = time.perf_counter()
    job.evolve(evolve_dt=cfg.evolve_dt_au, nsteps=cfg.nsteps)
    COMM.Barrier()
    evolve_seconds = time.perf_counter() - t0
    memory_log.append(_report_memory("after-evolve", job.latest_mps, job.ms_model))

    if RANK == 0:
        logger.info("starting final-only bond entropy and electronic RDM")
    t0 = time.perf_counter()
    final_obs = _final_observables(job.latest_mps)
    COMM.Barrier()
    measurement_seconds = time.perf_counter() - t0
    memory_log.append(_report_memory("after-final-observables", job.latest_mps, job.ms_model))

    mpi_krylov.summarize_patch_usage()
    mpi_hop.summarize_patch_usage()
    if mpi_expand is not None:
        mpi_expand.summarize_patch_usage()

    if RANK == 0:
        populations = np.asarray(job.e_occupations_array)
        logger.info("final population sum: %.12f", populations[-1].sum())
        logger.info("final maximum bond entropy: %.12g", final_obs["S_maxbond_final"])
        logger.info("final electronic entropy: %.12g", final_obs["S_el_final"])
        _write_results(
            cfg,
            model,
            job,
            final_obs,
            {
                "model_seconds": model_seconds,
                "setup_seconds": setup_seconds,
                "evolve_seconds": evolve_seconds,
                "final_measurement_seconds": measurement_seconds,
            },
            memory_log,
        )


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logger.exception("rank %d failed; aborting MPI job", RANK)
        sys.stdout.flush()
        sys.stderr.flush()
        COMM.Abort(1)
        raise
