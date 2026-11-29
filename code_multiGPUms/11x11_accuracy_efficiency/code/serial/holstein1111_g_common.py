# -*- coding: utf-8 -*-

"""Zero-temperature 11 x 11 Holstein coupling sweep."""

import os

import numpy as np
import pandas as pd

from renormalizer.model import HolsteinModel, Mol, Phonon
from renormalizer.mps.backend import USE_GPU
from renormalizer.multiset import MultisetChargeDiffusionDynamics
from renormalizer.transport import ChargeDiffusionDynamics, InitElectron
from renormalizer.utils import (
    CompressConfig,
    CompressCriteria,
    EvolveConfig,
    EvolveMethod,
    Quantity,
)
from renormalizer.utils.log import package_logger as logger


NROW = int(os.environ.get("NROW", "11"))
NCOL = int(os.environ.get("NCOL", "11"))
OMEGA_0 = float(os.environ.get("OMEGA_0", "1.0"))
J = float(os.environ.get("J", "1.0"))
G = float(os.environ.get("G", "1.0"))
NU_MAX = int(os.environ.get("NU_MAX", "16"))
MODEL_SCHEME = int(os.environ.get("MODEL_SCHEME", "2"))
PERIODIC = os.environ.get("PERIODIC", "0").lower() in {"1", "true", "yes"}

MAX_BONDDIM = int(os.environ.get("MAX_BONDDIM", "16"))
EVOLVE_DT = float(os.environ.get("EVOLVE_DT", "0.1"))
N_STEPS = int(os.environ.get("N_STEPS", "125"))
INITIAL_SITE = os.environ.get("INITIAL_SITE")
IF_STARTUP_SUBSTEPS = os.environ.get("IF_STARTUP_SUBSTEPS", "1").lower() not in {
    "0",
    "false",
    "no",
}
STARTUP_SUBSTEPS_N = int(os.environ.get("STARTUP_SUBSTEPS_N", "10"))


def site_index(ix, iy, ncol):
    return ix * ncol + iy


def center_site():
    return site_index(NROW // 2, NCOL // 2, NCOL)


def build_2d_j_matrix(nrow, ncol, j, periodic=False):
    j_matrix = np.zeros((nrow * ncol, nrow * ncol), dtype=float)
    for ix in range(nrow):
        for iy in range(ncol):
            current = site_index(ix, iy, ncol)

            if periodic or ix + 1 < nrow:
                neighbor = site_index((ix + 1) % nrow, iy, ncol)
                if neighbor != current:
                    j_matrix[current, neighbor] = j
                    j_matrix[neighbor, current] = j

            if periodic or iy + 1 < ncol:
                neighbor = site_index(ix, (iy + 1) % ncol, ncol)
                if neighbor != current:
                    j_matrix[current, neighbor] = j
                    j_matrix[neighbor, current] = j

    return j_matrix


def build_model(scheme):
    lam = G**2 * OMEGA_0
    displacement = np.sqrt(2.0 * lam) / OMEGA_0
    ph = Phonon.simple_phonon(
        Quantity(OMEGA_0),
        Quantity(displacement),
        NU_MAX,
    )
    mol = Mol(Quantity(0), [ph])
    j_matrix = build_2d_j_matrix(NROW, NCOL, J, periodic=PERIODIC)
    return HolsteinModel([mol] * (NROW * NCOL), j_matrix, scheme=scheme)


def _coupling_tag():
    return f"g{G:g}"


def _output_paths(label):
    coupling_tag = _coupling_tag()
    output_xlsx = os.environ.get(
        "OUTPUT_XLSX",
        f"Holstein1111_{coupling_tag}_{MAX_BONDDIM}bd_{label}.xlsx",
    )
    output_npz = os.environ.get(
        "OUTPUT_NPZ",
        f"Holstein1111_{coupling_tag}_{MAX_BONDDIM}bd_{label}.npz",
    )
    return output_xlsx, output_npz


def _initial_site():
    return center_site() if INITIAL_SITE is None else int(INITIAL_SITE)


def _log_common(label, output_xlsx, output_npz, scheme):
    logger.info("GPU enabled: %s", USE_GPU)
    logger.info("job type: %s", label)
    logger.info("temperature: zero")
    logger.info("lattice: %d x %d (%d sites)", NROW, NCOL, NROW * NCOL)
    logger.info(
        "parameters: omega0=%s, J=%s, g=%s, nu_max=%d",
        OMEGA_0,
        J,
        G,
        NU_MAX,
    )
    logger.info("periodic nearest-neighbor lattice: %s", PERIODIC)
    logger.info("model scheme: %d", scheme)
    logger.info("phonon local dimension: %d", NU_MAX)
    logger.info("initial FC site: %d", _initial_site())
    logger.info("maximum bond dimension: %d", MAX_BONDDIM)
    logger.info("evolve time step: %s", EVOLVE_DT)
    logger.info("number of evolution steps: %d", N_STEPS)
    logger.info("number of stored snapshots (including t=0): %d", N_STEPS + 1)
    logger.info(
        "startup substeps enabled: %s, count: %d",
        IF_STARTUP_SUBSTEPS,
        STARTUP_SUBSTEPS_N,
    )
    logger.info("output xlsx: %s", output_xlsx)
    logger.info("output npz: %s", output_npz)


def run_multiset():
    if N_STEPS < 0:
        raise ValueError("N_STEPS must be non-negative.")

    output_xlsx, output_npz = _output_paths("multiset")
    model = build_model(scheme=2)
    lightweight_observables = {
        "S_all": False,
        "S_maxbond_eachset": False,
        "S_maxbond": False,
        "S_maxbond_normed": False,
        "S_maxbond_unnormed": False,
    }
    dynamics_job = MultisetChargeDiffusionDynamics(
        model=model,
        max_bonddim=MAX_BONDDIM,
        initial_site=_initial_site(),
        stop_at_edge=False,
        if_startup_substeps=IF_STARTUP_SUBSTEPS,
        startup_substeps_n=STARTUP_SUBSTEPS_N,
        if_rdm=False,
        observables=lightweight_observables,
    )

    _log_common("multiset", output_xlsx, output_npz, scheme=2)
    logger.info("multiset RDM and bond-entropy observables disabled")
    logger.info("0th population: %s", dynamics_job.e_occupations_array[0])
    dynamics_job.evolve(evolve_dt=EVOLVE_DT, nsteps=N_STEPS)

    populations = np.asarray(dynamics_job.e_occupations_array)
    pd.DataFrame(populations).to_excel(output_xlsx, index=False, header=False)
    np.savez(
        output_npz,
        coupling=G,
        nrow=NROW,
        ncol=NCOL,
        initial_site=_initial_site(),
        evolve_dt=EVOLVE_DT,
        nsteps=N_STEPS,
        time_series=np.asarray(dynamics_job.evolve_times),
        e_occupations=populations,
        if_rdm=False,
        bond_entropy_observables=False,
    )


def run_singleset():
    if N_STEPS < 0:
        raise ValueError("N_STEPS must be non-negative.")
    if _initial_site() != center_site():
        raise ValueError("Singleset FC initialization requires the center site.")

    output_xlsx, output_npz = _output_paths("singleset")
    model = build_model(scheme=MODEL_SCHEME)
    evolve_config = EvolveConfig(EvolveMethod.tdvp_ps, guess_dt=EVOLVE_DT)
    evolve_config.if_startup_substeps = IF_STARTUP_SUBSTEPS
    evolve_config.startup_substeps_n = STARTUP_SUBSTEPS_N
    compress_config = CompressConfig(
        CompressCriteria.fixed,
        max_bonddim=MAX_BONDDIM,
    )
    dynamics_job = ChargeDiffusionDynamics(
        model,
        evolve_config=evolve_config,
        compress_config=compress_config,
        init_electron=InitElectron.fc,
        stop_at_edge=False,
        rdm=False,
    )

    _log_common("singleset", output_xlsx, output_npz, scheme=MODEL_SCHEME)
    logger.info("singleset electronic RDM observables disabled")
    logger.info("0th population: %s", dynamics_job.e_occupations_array[0])
    dynamics_job.evolve(evolve_dt=EVOLVE_DT, nsteps=N_STEPS)

    populations = np.asarray(dynamics_job.e_occupations_array)
    pd.DataFrame(populations).to_excel(output_xlsx, index=False, header=False)
    np.savez(
        output_npz,
        coupling=G,
        nrow=NROW,
        ncol=NCOL,
        initial_site=_initial_site(),
        evolve_dt=EVOLVE_DT,
        nsteps=N_STEPS,
        time_series=np.asarray(dynamics_job.evolve_times),
        e_occupations=populations,
        r_square=np.asarray(dynamics_job.r_square_array),
        energies=np.asarray(dynamics_job.energies),
        ph_occupations=np.asarray(dynamics_job.ph_occupations_array),
        bond_vn_entropy=np.asarray(dynamics_job.bond_vn_entropy_array),
        if_rdm=False,
    )
