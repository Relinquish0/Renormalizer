"""The same 29x29 Holstein Hamiltonian as ../29x29/holstein.py."""

import os

import numpy as np

from renormalizer.model import HolsteinModel, Mol, Phonon
from renormalizer.utils import Quantity


def _env_int(name, default):
    return int(os.environ.get(name, default))


def _env_float(name, default):
    return float(os.environ.get(name, default))


class Config:
    def __init__(self):
        self.nrow = _env_int("NROW", 29)
        self.ncol = _env_int("NCOL", 29)
        self.omega_0 = _env_float("OMEGA_0", 1.0)
        self.j = _env_float("J", 1.0)
        self.g = _env_float("G", 0.5)
        self.nu_max = _env_int("NU_MAX", 8)
        self.max_bonddim = _env_int("MAX_BONDDIM", 32)
        self.evolve_dt = _env_float("EVOLVE_DT", 0.05)
        self.nsteps = _env_int("NSTEPS", 200)
        self.periodic = os.environ.get("PERIODIC", "0").lower() in {"1", "true", "yes"}
        self.initial_site = _env_int("INITIAL_SITE", (self.nrow // 2) * self.ncol + self.ncol // 2)
        if self.nrow < 1 or self.ncol < 1 or self.nu_max < 2:
            raise ValueError("Invalid lattice or phonon dimension")
        if self.max_bonddim < 1 or self.nsteps < 0 or self.evolve_dt <= 0:
            raise ValueError("Invalid evolution settings")
        if self.initial_site != (self.nrow // 2) * self.ncol + self.ncol // 2:
            raise ValueError("The singleset FC initializer requires the central site")

    def as_dict(self):
        return vars(self).copy()


def build_2d_j_matrix(nrow, ncol, j, periodic=False):
    matrix = np.zeros((nrow * ncol, nrow * ncol))
    for ix in range(nrow):
        for iy in range(ncol):
            current = ix * ncol + iy
            if periodic or ix + 1 < nrow:
                neighbor = ((ix + 1) % nrow) * ncol + iy
                if neighbor != current:
                    matrix[current, neighbor] = matrix[neighbor, current] = j
            if periodic or iy + 1 < ncol:
                neighbor = ix * ncol + (iy + 1) % ncol
                if neighbor != current:
                    matrix[current, neighbor] = matrix[neighbor, current] = j
    return matrix


def build_model(cfg):
    lam = cfg.g ** 2 * cfg.omega_0
    displacement = np.sqrt(2.0 * lam) / cfg.omega_0
    ph = Phonon.simple_phonon(Quantity(cfg.omega_0), Quantity(displacement), cfg.nu_max)
    mol = Mol(Quantity(0), [ph])
    j_matrix = build_2d_j_matrix(cfg.nrow, cfg.ncol, cfg.j, cfg.periodic)
    return HolsteinModel([mol] * (cfg.nrow * cfg.ncol), j_matrix, scheme=2)
