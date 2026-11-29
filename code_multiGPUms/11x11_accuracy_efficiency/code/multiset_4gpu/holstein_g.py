# -*- coding: utf-8 -*-

"""Zero-temperature 11x11 Holstein configuration for the 4-GPU driver.

The defaults match ``../../holstein1111_g_common.py`` for the g=1 benchmark:
an open 11x11 lattice, omega0 = J = g = 1, nu_max = 16, scheme 2, a
Franck-Condon excitation on the centre site, dt = 0.1, and 100 evolution steps.
"""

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


def site_index(ix, iy, ncol):
    return ix * ncol + iy


class HolsteinGConfig:
    """Resolved run configuration, read once from the environment."""

    def __init__(self):
        self.nrow = _env_int("NROW", 11)
        self.ncol = _env_int("NCOL", 11)
        self.omega_0 = _env_float("OMEGA_0", 1.0)
        self.j = _env_float("J", 1.0)
        self.g = _env_float("G", 1.0)
        self.nu_max = _env_int("NU_MAX", 16)
        self.max_bonddim = _env_int("MAX_BONDDIM", 128)
        self.evolve_dt = _env_float("EVOLVE_DT", 0.1)
        self.n_snapshots = _env_int("N_SNAPSHOTS", 101)
        self.periodic = _env_flag("PERIODIC", False)
        self.if_startup_substeps = _env_flag("IF_STARTUP_SUBSTEPS", True)
        self.startup_substeps_n = _env_int("STARTUP_SUBSTEPS_N", 10)

        initial = os.environ.get("INITIAL_SITE")
        self.initial_site = (
            site_index(self.nrow // 2, self.ncol // 2, self.ncol)
            if initial is None
            else int(initial)
        )

        if self.nrow < 1 or self.ncol < 1:
            raise ValueError("NROW and NCOL must both be positive")
        if self.n_snapshots < 1:
            raise ValueError("N_SNAPSHOTS must be at least 1")
        if self.max_bonddim < 1:
            raise ValueError("MAX_BONDDIM must be positive")
        if not 0 <= self.initial_site < self.nrow * self.ncol:
            raise ValueError(f"INITIAL_SITE must lie in [0, {self.nrow * self.ncol})")

    @property
    def n_sites(self):
        return self.nrow * self.ncol

    @property
    def nsteps(self):
        return self.n_snapshots - 1

    @property
    def coupling_tag(self):
        return f"g{self.g:g}"

    @property
    def tag(self):
        return (
            f"Holstein{self.nrow}{self.ncol}_{self.coupling_tag}"
            f"_{self.max_bonddim}bd_multiset"
        )

    def as_dict(self):
        return {
            "nrow": self.nrow,
            "ncol": self.ncol,
            "n_sites": self.n_sites,
            "omega_0": self.omega_0,
            "J": self.j,
            "g": self.g,
            "nu_max": self.nu_max,
            "max_bonddim": self.max_bonddim,
            "evolve_dt": self.evolve_dt,
            "n_snapshots": self.n_snapshots,
            "nsteps": self.nsteps,
            "initial_site": self.initial_site,
            "periodic": self.periodic,
            "temperature": "zero",
            "if_startup_substeps": self.if_startup_substeps,
            "startup_substeps_n": self.startup_substeps_n,
        }


def build_2d_j_matrix(nrow, ncol, j, periodic=False):
    """Build the row-major nearest-neighbour transfer matrix."""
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


def build_model(cfg: HolsteinGConfig):
    lam = cfg.g**2 * cfg.omega_0
    displacement = np.sqrt(2.0 * lam) / cfg.omega_0
    ph = Phonon.simple_phonon(
        Quantity(cfg.omega_0), Quantity(displacement), cfg.nu_max
    )
    mol = Mol(Quantity(0), [ph])
    j_matrix = build_2d_j_matrix(cfg.nrow, cfg.ncol, cfg.j, periodic=cfg.periodic)
    return HolsteinModel([mol] * cfg.n_sites, j_matrix, scheme=2)


# Population-only observables, matching the single-GPU multiset sweep.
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
