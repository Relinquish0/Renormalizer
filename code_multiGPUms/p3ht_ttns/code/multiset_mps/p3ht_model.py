# -*- coding: utf-8 -*-

"""Self-contained 26-state P3HT:PCBM Hamiltonian for multiset-MPS runs."""

import os

import numpy as np

from renormalizer.model import BasisMultiElectronVac, BasisSHO, Model, Op
from renormalizer.utils import Quantity


N_OT = 13
N_MODE = 8
NBAS_OFFSET = 18

PRIMITIVE_BASIS_ABS_CEIL = "abs_ceil"
PRIMITIVE_BASIS_SINGLESET_NB18 = "singleset_nb18"
CHAINX_OT_ORDER = (12, 10, 8, 6, 4, 2, 1, 3, 5, 7, 9, 11, 13)

EPS_LE = 100.0
EPS_CS = np.array(
    [0.0, 33.6, 47.4, 56.0, 61.8, 65.7, 68.4, 70.0, 70.9, 71.2, 71.1, 70.5, 69.5]
)
J_LE = 100.0
T_CS = -120.0
LAMBDA_LE1_CS1 = -200.0

W_R = 10.0
W_F = np.array([200.025, 184.269, 177.853, 141.11, 93.952, 79.933, 55.892, 33.264])
W_OT = np.array([401.283, 397.773, 182.714, 178.531, 134.550, 111.848, 42.621, 18.316])

G_R_DIAG = 30.0 / np.sqrt(2.0)
G_R_OFFDIAG = -10.0 / np.sqrt(2.0)
G_F = np.array([45.246, 65.701, -40.280, -17.511, 28.026, -13.629, -23.732, 9.86])
G_OT_CS = np.array([7.017, -0.077, -67.849, 57.668, -40.145, 11.68, -10.784, -12.309])
G_OT_LE = np.array([4.035, 2.921, -129.712, 46.885, -32.908, 36.591, -20.211, -7.77])


def _env_int(name, default):
    return int(os.environ.get(name, str(default)))


def _env_float(name, default):
    return float(os.environ.get(name, str(default)))


def _env_flag(name, default=False):
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off", ""}


def nbas_abs_ceil(g_mev, w_mev, offset=NBAS_OFFSET):
    ratio = abs(g_mev) / w_mev
    return int(np.ceil(ratio**2 + 3.0 * ratio + offset))


def nbas_singleset_nb18(g_mev, w_mev, offset=NBAS_OFFSET):
    """Match 251103_mctdh_repo/main/run.py, including signed F couplings."""
    ratio = g_mev / w_mev
    return int(round(ratio**2 + 3.0 * ratio + offset))


def _nbas_function(scheme):
    scheme = str(scheme).strip().lower()
    if scheme in {"singleset", "reference", PRIMITIVE_BASIS_SINGLESET_NB18}:
        return PRIMITIVE_BASIS_SINGLESET_NB18, nbas_singleset_nb18
    if scheme in {"current", PRIMITIVE_BASIS_ABS_CEIL}:
        return PRIMITIVE_BASIS_ABS_CEIL, nbas_abs_ceil
    raise ValueError(f"unknown primitive basis: {scheme!r}")


class P3HTPCBMModel(Model):
    """P3HT:PCBM model: 26 electronic states and 113 vibrational modes."""

    def __init__(self, primitive_basis=PRIMITIVE_BASIS_SINGLESET_NB18, topology="chain"):
        self.primitive_basis, nbas = _nbas_function(primitive_basis)
        self.topology = str(topology).strip().lower()
        if self.topology not in {"chain", "chainx"}:
            raise ValueError(f"unknown P3HT MPS topology: {topology!r}")
        self.le_states = [f"LE{i}" for i in range(1, N_OT + 1)]
        self.cs_states = [f"CS{i}" for i in range(1, N_OT + 1)]
        self.state_labels = self.le_states + self.cs_states
        self.r_mode = "R"
        self.f_modes = [f"F{i}" for i in range(1, N_MODE + 1)]
        self.ot_modes = [
            [f"OT{i}_m{j}" for j in range(1, N_MODE + 1)]
            for i in range(1, N_OT + 1)
        ]

        electronic_basis = BasisMultiElectronVac(self.state_labels)
        r_basis = BasisSHO(
            self.r_mode,
            Quantity(W_R, "meV").as_au(),
            nbas(max(abs(G_R_DIAG), abs(G_R_OFFDIAG)), W_R),
        )
        f_basis = []
        for mode, omega, coupling in zip(self.f_modes, W_F, G_F):
            f_basis.append(
                BasisSHO(mode, Quantity(omega, "meV").as_au(), nbas(coupling, omega))
            )
        ot_basis = []
        for modes in self.ot_modes:
            molecule_basis = []
            for mode, omega, g_cs, g_le in zip(modes, W_OT, G_OT_CS, G_OT_LE):
                molecule_basis.append(
                    BasisSHO(
                        mode,
                        Quantity(omega, "meV").as_au(),
                        nbas(max(abs(g_cs), abs(g_le)), omega),
                    )
                )
            ot_basis.append(molecule_basis)

        # Singleset run.py tree_type=8 (ChainX) orders the vibrational sites
        # F1..F8, OT12,10,8,6,4,2, R, OT1,3,5,7,9,11,13.  Its local
        # electronic nodes are absent from a multiset MPS; the 26 electronic
        # states instead live in separate wavefunction rows.
        if self.topology == "chainx":
            basis = [electronic_basis, *f_basis]
            for molecule in CHAINX_OT_ORDER:
                if molecule == 1:
                    basis.append(r_basis)
                basis.extend(ot_basis[molecule - 1])
        else:
            basis = [electronic_basis, r_basis, *f_basis]
            for molecule_basis in ot_basis:
                basis.extend(molecule_basis)

        terms = []
        for i, state in enumerate(self.le_states):
            terms.append(Op(r"a^\dagger a", state, Quantity(EPS_LE, "meV")))
            if i + 1 < N_OT:
                terms.append(Op(r"a^\dagger a", [state, self.le_states[i + 1]], Quantity(J_LE, "meV")))
                terms.append(Op(r"a^\dagger a", [self.le_states[i + 1], state], Quantity(J_LE, "meV")))
        for i, state in enumerate(self.cs_states):
            terms.append(Op(r"a^\dagger a", state, Quantity(EPS_CS[i], "meV")))
            if i + 1 < N_OT:
                terms.append(Op(r"a^\dagger a", [state, self.cs_states[i + 1]], Quantity(T_CS, "meV")))
                terms.append(Op(r"a^\dagger a", [self.cs_states[i + 1], state], Quantity(T_CS, "meV")))

        terms.append(Op(r"a^\dagger a", [self.le_states[0], self.cs_states[0]], Quantity(LAMBDA_LE1_CS1, "meV")))
        terms.append(Op(r"a^\dagger a", [self.cs_states[0], self.le_states[0]], Quantity(LAMBDA_LE1_CS1, "meV")))

        terms.append(Op(r"b^\dagger b", self.r_mode, Quantity(W_R, "meV")))
        for mode, omega in zip(self.f_modes, W_F):
            terms.append(Op(r"b^\dagger b", mode, Quantity(omega, "meV")))
        for modes in self.ot_modes:
            for mode, omega in zip(modes, W_OT):
                terms.append(Op(r"b^\dagger b", mode, Quantity(omega, "meV")))

        terms.append(
            Op(r"a^\dagger a", self.cs_states[0])
            * Op(r"b^\dagger + b", self.r_mode, Quantity(G_R_DIAG, "meV"))
        )
        for pair in (
            [self.le_states[0], self.cs_states[0]],
            [self.cs_states[0], self.le_states[0]],
        ):
            terms.append(
                Op(r"a^\dagger a", pair)
                * Op(r"b^\dagger + b", self.r_mode, Quantity(G_R_OFFDIAG, "meV"))
            )

        for mode, coupling in zip(self.f_modes, G_F):
            vib = Op(r"b^\dagger + b", mode, Quantity(coupling, "meV"))
            for state in self.cs_states:
                terms.append(Op(r"a^\dagger a", state) * vib)
        for i, modes in enumerate(self.ot_modes):
            for mode, g_cs, g_le in zip(modes, G_OT_CS, G_OT_LE):
                terms.append(
                    Op(r"a^\dagger a", self.cs_states[i])
                    * Op(r"b^\dagger + b", mode, Quantity(g_cs, "meV"))
                )
                terms.append(
                    Op(r"a^\dagger a", self.le_states[i])
                    * Op(r"b^\dagger + b", mode, Quantity(g_le, "meV"))
                )

        super().__init__(basis, terms)
        self.mol_num = len(self.state_labels)


class P3HTConfig:
    def __init__(self):
        self.max_bonddim = _env_int("MAX_BONDDIM", 64)
        self.dt_fs = _env_float("DT_FS", 1.0)
        self.total_fs = _env_float("TOTAL_FS", 200.0)
        self.initial_site = _env_int("INITIAL_SITE", 0)
        self.primitive_basis = os.environ.get(
            "PRIMITIVE_BASIS", PRIMITIVE_BASIS_SINGLESET_NB18
        )
        self.topology = os.environ.get("P3HT_TOPOLOGY", "chain").strip().lower()
        if self.topology not in {"chain", "chainx"}:
            raise ValueError("P3HT_TOPOLOGY must be chain or chainx")
        self.use_init_hint = _env_flag("USE_INIT_HINT", True)
        self.if_startup_substeps = _env_flag("IF_STARTUP_SUBSTEPS", False)
        self.startup_substeps_n = _env_int("STARTUP_SUBSTEPS_N", 10)
        self.ivp_rtol = _env_float("IVP_RTOL", 1e-5)
        self.ivp_atol = _env_float("IVP_ATOL", 1e-8)

        if self.max_bonddim < 1 or self.dt_fs <= 0 or self.total_fs < 0:
            raise ValueError("MAX_BONDDIM and DT_FS must be positive; TOTAL_FS must be nonnegative")
        if not 0 <= self.initial_site < 2 * N_OT:
            raise ValueError("INITIAL_SITE must be in [0, 26)")
        raw_steps = self.total_fs / self.dt_fs
        self.nsteps = int(round(raw_steps))
        if not np.isclose(raw_steps, self.nsteps):
            raise ValueError("TOTAL_FS must be an integer multiple of DT_FS")

    @property
    def evolve_dt_au(self):
        return Quantity(self.dt_fs, "fs").as_au()

    @property
    def tag(self):
        override = os.environ.get("P3HT_OUTPUT_TAG")
        if override:
            return override
        topology = "_chainx" if self.topology == "chainx" else ""
        return f"p3ht_multiset_mps{topology}_4gpu_chi{self.max_bonddim}"

    def as_dict(self):
        return {
            "max_bonddim": self.max_bonddim,
            "dt_fs": self.dt_fs,
            "total_fs": self.total_fs,
            "nsteps": self.nsteps,
            "initial_site": self.initial_site,
            "primitive_basis": self.primitive_basis,
            "topology": self.topology,
            "use_init_hint": self.use_init_hint,
            "if_startup_substeps": self.if_startup_substeps,
            "startup_substeps_n": self.startup_substeps_n,
            "ivp_rtol": self.ivp_rtol,
            "ivp_atol": self.ivp_atol,
        }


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


__all__ = [
    "P3HTPCBMModel",
    "P3HTConfig",
    "LIGHTWEIGHT_OBSERVABLES",
    "N_OT",
    "N_MODE",
    "CHAINX_OT_ORDER",
]
