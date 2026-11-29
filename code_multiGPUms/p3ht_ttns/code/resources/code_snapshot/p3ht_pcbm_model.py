# -*- coding: utf-8 -*-

"""Self-contained P3HT:PCBM multiset Hamiltonian for this 4-GPU case.

The physical parameters are the same as
``pyttn/examples/p3ht_pcbm_heterojunction/p3ht_pcbm_hamiltonian.py``.  pyTTN
orders the electronic states as ``LE1, CS1, LE2, CS2, ...`` and stores several
vibrational modes in a different order; this module keeps the historical
Renormalizer ordering ``LE1..LE13, CS1..CS13`` and names modes explicitly.
Those are basis permutations, not changes to the Hamiltonian.

Energies below are specified in meV and converted by Renormalizer's
``Quantity`` class.  Keeping that conversion is intentional: it makes this
local definition numerically identical to the chi=48 calculation and to the
former Renormalizer reference source, while removing that runtime dependency.
"""

import numpy as np

from renormalizer.model import BasisMultiElectronVac, BasisSHO, Model, Op
from renormalizer.utils import Quantity


N_OT = 13
N_MODE = 8
NBAS_OFFSET = 18

PRIMITIVE_BASIS_ABS_CEIL = "abs_ceil"
PRIMITIVE_BASIS_SINGLESET_NB18 = "singleset_nb18"

# Electronic Hamiltonian, meV.
EPS_LE = 100.0
EPS_CS = np.array(
    [0.0, 33.6, 47.4, 56.0, 61.8, 65.7, 68.4, 70.0, 70.9, 71.2, 71.1, 70.5, 69.5]
)
J_LE = 100.0
T_CS = -120.0
LAMBDA_LE1_CS1 = -200.0

# Vibrational frequencies and couplings, meV.  F modes are ordered as the
# historical Renormalizer model; reversing both W_F and G_F recovers the pyTTN
# list exactly.
W_R = 10.0
W_F = np.array([200.025, 184.269, 177.853, 141.11, 93.952, 79.933, 55.892, 33.264])
W_OT = np.array([401.283, 397.773, 182.714, 178.531, 134.550, 111.848, 42.621, 18.316])

G_R_DIAG = 30.0 / np.sqrt(2.0)
G_R_OFFDIAG = -10.0 / np.sqrt(2.0)
G_F = np.array([45.246, 65.701, -40.280, -17.511, 28.026, -13.629, -23.732, 9.86])
G_OT_CS = np.array([7.017, -0.077, -67.849, 57.668, -40.145, 11.68, -10.784, -12.309])
G_OT_LE = np.array([4.035, 2.921, -129.712, 46.885, -32.908, 36.591, -20.211, -7.77])


def nbas_from_gw(g_mev, w_mev, offset=NBAS_OFFSET):
    """Historical local SHO truncation used by the Renormalizer calculations."""
    ratio = abs(g_mev) / w_mev
    return int(np.ceil(ratio**2 + 3.0 * ratio + offset))


def nbas_from_gw_singleset(g_mev, w_mev, offset=NBAS_OFFSET):
    """Primitive SHO truncation used to generate the singleset TreeX data.

    This deliberately reproduces ``251103_mctdh_repo/main/run.py`` exactly,
    including Python's ``round`` and the signed F-mode coupling.  R and OT
    pass a positive maximum absolute coupling in both implementations.
    """
    ratio = g_mev / w_mev
    return int(round(ratio**2 + 3.0 * ratio + offset))


def _primitive_nbas_function(scheme):
    aliases = {
        PRIMITIVE_BASIS_ABS_CEIL: PRIMITIVE_BASIS_ABS_CEIL,
        "current": PRIMITIVE_BASIS_ABS_CEIL,
        PRIMITIVE_BASIS_SINGLESET_NB18: PRIMITIVE_BASIS_SINGLESET_NB18,
        "singleset": PRIMITIVE_BASIS_SINGLESET_NB18,
        "reference": PRIMITIVE_BASIS_SINGLESET_NB18,
    }
    try:
        canonical = aliases[str(scheme).strip().lower()]
    except KeyError as exc:
        raise ValueError(
            f"unknown primitive-basis scheme {scheme!r}; expected one of "
            f"{sorted(aliases)}"
        ) from exc
    if canonical == PRIMITIVE_BASIS_SINGLESET_NB18:
        return canonical, nbas_from_gw_singleset
    return canonical, nbas_from_gw


class P3HTPCBMModel(Model):
    """26-state, 113-mode P3HT:PCBM heterojunction Hamiltonian."""

    def __init__(self, primitive_basis=PRIMITIVE_BASIS_ABS_CEIL):
        self.primitive_basis, nbas = _primitive_nbas_function(primitive_basis)
        self.le_states = [f"LE{i}" for i in range(1, N_OT + 1)]
        self.cs_states = [f"CS{i}" for i in range(1, N_OT + 1)]
        self.state_labels = self.le_states + self.cs_states

        self.r_mode = "R"
        self.f_modes = [f"F{i}" for i in range(1, N_MODE + 1)]
        self.ot_modes = [
            [f"OT{i}_m{j}" for j in range(1, N_MODE + 1)]
            for i in range(1, N_OT + 1)
        ]

        basis = [BasisMultiElectronVac(self.state_labels)]
        basis.append(
            BasisSHO(
                self.r_mode,
                Quantity(W_R, "meV").as_au(),
                # The primitive-basis prescription uses the largest coupling
                # attached to a mode, irrespective of whether that coupling is
                # diagonal or off-diagonal in the electronic basis.
                nbas(max(abs(G_R_DIAG), abs(G_R_OFFDIAG)), W_R),
            )
        )
        for i in range(N_MODE):
            basis.append(
                BasisSHO(
                    self.f_modes[i],
                    Quantity(W_F[i], "meV").as_au(),
                    nbas(G_F[i], W_F[i]),
                )
            )
        for i in range(N_OT):
            for j in range(N_MODE):
                gmax = max(abs(G_OT_CS[j]), abs(G_OT_LE[j]))
                basis.append(
                    BasisSHO(
                        self.ot_modes[i][j],
                        Quantity(W_OT[j], "meV").as_au(),
                        nbas(gmax, W_OT[j]),
                    )
                )

        ham_terms = []

        for i, state in enumerate(self.le_states):
            ham_terms.append(Op(r"a^\dagger a", state, Quantity(EPS_LE, "meV")))
            if i < N_OT - 1:
                ham_terms.append(
                    Op(
                        r"a^\dagger a",
                        [self.le_states[i], self.le_states[i + 1]],
                        Quantity(J_LE, "meV"),
                    )
                )
                ham_terms.append(
                    Op(
                        r"a^\dagger a",
                        [self.le_states[i + 1], self.le_states[i]],
                        Quantity(J_LE, "meV"),
                    )
                )

        for i, state in enumerate(self.cs_states):
            ham_terms.append(Op(r"a^\dagger a", state, Quantity(EPS_CS[i], "meV")))
            if i < N_OT - 1:
                ham_terms.append(
                    Op(
                        r"a^\dagger a",
                        [self.cs_states[i], self.cs_states[i + 1]],
                        Quantity(T_CS, "meV"),
                    )
                )
                ham_terms.append(
                    Op(
                        r"a^\dagger a",
                        [self.cs_states[i + 1], self.cs_states[i]],
                        Quantity(T_CS, "meV"),
                    )
                )

        ham_terms.append(
            Op(
                r"a^\dagger a",
                [self.le_states[0], self.cs_states[0]],
                Quantity(LAMBDA_LE1_CS1, "meV"),
            )
        )
        ham_terms.append(
            Op(
                r"a^\dagger a",
                [self.cs_states[0], self.le_states[0]],
                Quantity(LAMBDA_LE1_CS1, "meV"),
            )
        )

        ham_terms.append(Op(r"b^\dagger b", self.r_mode, Quantity(W_R, "meV")))
        for i in range(N_MODE):
            ham_terms.append(
                Op(r"b^\dagger b", self.f_modes[i], Quantity(W_F[i], "meV"))
            )
        for i in range(N_OT):
            for j in range(N_MODE):
                ham_terms.append(
                    Op(
                        r"b^\dagger b",
                        self.ot_modes[i][j],
                        Quantity(W_OT[j], "meV"),
                    )
                )

        ham_terms.append(
            Op(r"a^\dagger a", self.cs_states[0])
            * Op(
                r"b^\dagger + b",
                self.r_mode,
                Quantity(G_R_DIAG, "meV"),
            )
        )
        ham_terms.append(
            Op(r"a^\dagger a", [self.le_states[0], self.cs_states[0]])
            * Op(
                r"b^\dagger + b",
                self.r_mode,
                Quantity(G_R_OFFDIAG, "meV"),
            )
        )
        ham_terms.append(
            Op(r"a^\dagger a", [self.cs_states[0], self.le_states[0]])
            * Op(
                r"b^\dagger + b",
                self.r_mode,
                Quantity(G_R_OFFDIAG, "meV"),
            )
        )

        for i in range(N_MODE):
            f_op = Op(
                r"b^\dagger + b",
                self.f_modes[i],
                Quantity(G_F[i], "meV"),
            )
            for state in self.cs_states:
                ham_terms.append(Op(r"a^\dagger a", state) * f_op)

        for i in range(N_OT):
            for j in range(N_MODE):
                ot_op_cs = Op(
                    r"b^\dagger + b",
                    self.ot_modes[i][j],
                    Quantity(G_OT_CS[j], "meV"),
                )
                ot_op_le = Op(
                    r"b^\dagger + b",
                    self.ot_modes[i][j],
                    Quantity(G_OT_LE[j], "meV"),
                )
                ham_terms.append(Op(r"a^\dagger a", self.cs_states[i]) * ot_op_cs)
                ham_terms.append(Op(r"a^\dagger a", self.le_states[i]) * ot_op_le)

        super().__init__(basis, ham_terms)
        self.mol_num = len(self.state_labels)


__all__ = [
    "P3HTPCBMModel",
    "N_OT",
    "N_MODE",
    "NBAS_OFFSET",
    "PRIMITIVE_BASIS_ABS_CEIL",
    "PRIMITIVE_BASIS_SINGLESET_NB18",
    "EPS_LE",
    "EPS_CS",
    "J_LE",
    "T_CS",
    "LAMBDA_LE1_CS1",
    "W_R",
    "W_F",
    "W_OT",
    "G_R_DIAG",
    "G_R_OFFDIAG",
    "G_F",
    "G_OT_CS",
    "G_OT_LE",
    "nbas_from_gw",
    "nbas_from_gw_singleset",
]
