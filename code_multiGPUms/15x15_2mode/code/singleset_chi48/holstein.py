# -*- coding: utf-8 -*-

"""Two independent local Holstein modes per electronic site; FC, T=0, OBC."""

import os

import numpy as np

from renormalizer.model import HolsteinModel, Mol, Phonon
from renormalizer.utils import Quantity


def _env_int(name, default):
    return int(os.environ.get(name, str(default)))


def _env_float(name, default):
    return float(os.environ.get(name, str(default)))


def _env_flag(name, default=False):
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off", ""}


class HolsteinConfig:
    """Resolved run configuration, read once from the environment."""

    def __init__(self):
        self.nrow = _env_int("NROW", 15)
        self.ncol = _env_int("NCOL", self.nrow)
        self.omega_0 = _env_float("OMEGA_0", 1.0)
        self.mode_frequencies = [float(x) for x in os.getenv("MODE_FREQUENCIES", "0.5,2.0").split(",")]
        if len(self.mode_frequencies) != 2 or min(self.mode_frequencies) <= 0:
            raise ValueError("Exactly two positive mode frequencies required")
        self.j = _env_float("J", 1.0)
        self.mode_couplings = [float(x) for x in os.getenv("MODE_COUPLINGS", "1.6329931618554521,1.1547005383792515").split(",")]
        if len(self.mode_couplings) != 2:
            raise ValueError("Exactly two dimensionless mode couplings required")
        self.nu_max = _env_int("NU_MAX", 32)
        self.max_bonddim = _env_int("MAX_BONDDIM", 32)
        self.evolve_dt = _env_float("EVOLVE_DT", 0.02)
        self.nsteps = _env_int("NSTEPS", 500)
        self.periodic = _env_flag("PERIODIC", False)
        initial = os.environ.get("INITIAL_SITE")
        self.initial_site = (
            site_index(self.nrow // 2, self.ncol // 2, self.ncol)
            if initial is None
            else int(initial)
        )
        if self.nrow < 1 or self.ncol < 1:
            raise ValueError("NROW and NCOL must both be positive")
        if not 0 <= self.initial_site < self.nrow * self.ncol:
            raise ValueError(
                f"INITIAL_SITE must lie in [0, {self.nrow * self.ncol})"
            )

    @property
    def n_sites(self):
        return self.nrow * self.ncol

    @property
    def tag(self):
        return f"{self.nrow}x{self.ncol}"

    def as_dict(self):
        return {
            "nrow": self.nrow,
            "ncol": self.ncol,
            "n_sites": self.n_sites,
            "omega_0": self.omega_0,
            "mode_frequencies": self.mode_frequencies,
            "mode_couplings": self.mode_couplings,
            "modes_per_site": 2,
            "occupation_range": [0, self.nu_max - 1],
            "coupling_convention": "-g_m*omega_m*n_e*(b_m+b_m^dagger)",
            "J": self.j,
            "g": self.mode_couplings,
            "mode_couplings_exact": ["sqrt(8/3)", "sqrt(4/3)"],
            "mode_huang_rhys_factors": [g*g for g in self.mode_couplings],
            "mode_reorganization_energies": [g*g*w for g,w in zip(self.mode_couplings,self.mode_frequencies)],
            "total_huang_rhys_factor": sum(g*g for g in self.mode_couplings),
            "total_reorganization_energy": sum(g*g*w for g,w in zip(self.mode_couplings,self.mode_frequencies)),
            "nu_max": self.nu_max,
            "max_bonddim": self.max_bonddim,
            "evolve_dt": self.evolve_dt,
            "nsteps": self.nsteps,
            "initial_site": self.initial_site,
            "periodic": self.periodic,
        }


def site_index(ix, iy, ncol):
    return ix * ncol + iy


def build_2d_j_matrix(nrow, ncol, j, periodic=False):
    """Nearest-neighbour transfer integrals on a rectangular lattice.

    Row-major site numbering means a coupling reaches alpha +- 1 (within a row)
    or alpha +- ncol (between rows); that bound is what the halo width in
    ``mpi_shard_patch`` relies on.
    """
    j_matrix = np.zeros((nrow * ncol, nrow * ncol))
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


def build_model(cfg: HolsteinConfig):
    # g_m is dimensionless: lambda_m=g_m**2*omega_m and d_m=sqrt(2)*g_m/sqrt(omega_m).
    phonons = [Phonon.simple_phonon(Quantity(w), Quantity(np.sqrt(2.0)*g/np.sqrt(w)), cfg.nu_max)
               for w, g in zip(cfg.mode_frequencies, cfg.mode_couplings)]
    mol = Mol(Quantity(0), phonons)
    j_matrix = build_2d_j_matrix(cfg.nrow, cfg.ncol, cfg.j, periodic=cfg.periodic)
    return HolsteinModel([mol] * cfg.n_sites, j_matrix, scheme=2)


LIGHTWEIGHT_OBSERVABLES = {
    "energy": False,
    "r_square": False,
    "e_occupations": True,
    "ph_occupations": False,
    "S_all": False,
    "S_maxbond_eachset": False,
    "S_maxbond": False,
    "S_maxbond_normed": False,
    "S_maxbond_unnormed": False,
    "rho": False,
    "coherent_length": False,
    "trace": False,
    "purity": False,
}
