# -*- coding: utf-8 -*-

"""P3HT:PCBM TreeX topology and run configuration.

The Hamiltonian is defined locally in :mod:`p3ht_pcbm_model`, so a production
run reads only this case directory and the installed Renormalizer library. Its
parameters are locked by a regression test against the former reference model
and by the documented comparison with the pyTTN example. What this module owns
is the part specific to the tree ansatz:

* ``build_basis_tree`` -- dispatch between the published ``Tree`` and ``TreeX``
  vibrational topologies;
* ``build_treeX_basis_tree`` -- the established TreeX topology retained as a
  public compatibility entry point;
* ``TreeXConfig`` -- the environment-driven run configuration;
* ``build_initial_components`` -- the zero-temperature initial condition,
  built one electronic row at a time so a sharded run never materialises the
  rows it does not own.

Zero temperature only: there is no purification, no thermal field, and the
initial state is a single vibrational vacuum on one electronic row.  That is
the whole reason this case is simpler than
``multiset_202608/2DHolstein_11x11_ft/4gpu_ft`` -- every node tensor is rank
``1 + n_children + 1``, with one physical leg at most, and no ancilla axis.
"""

import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

from renormalizer.model.basis import BasisDummy
from renormalizer.tn import BasisTree, TreeNodeBasis
from renormalizer.tn.tree import TTNS
from renormalizer.utils import CompressConfig, CompressCriteria, EvolveConfig, EvolveMethod

import p3ht_pcbm_model
import p3ht_tree

# 1 fs in atomic units of time.
FS_TO_AU = 41.341374575751

TREE_TOPOLOGY_BALANCED_LEGACY = "balanced_legacy"
TREE_TOPOLOGY_SINGLESET_REFERENCE = "singleset_reference"
TREE_FAMILY_TREEX = "treex"
TREE_FAMILY_TREE = "tree"


def load_model_module():
    """Return the case-local P3HT:PCBM Hamiltonian module."""
    return p3ht_pcbm_model


# ---------------------------------------------------------------------------
# TreeX topology
# ---------------------------------------------------------------------------


def _dof_name(basis):
    dof = basis.dofs[0]
    if isinstance(dof, tuple) and len(dof) == 1:
        return dof[0]
    return dof


def _leaf(basis) -> TreeNodeBasis:
    return TreeNodeBasis([basis])


def _dummy(label) -> TreeNodeBasis:
    return TreeNodeBasis([BasisDummy(label)])


def _balanced_subtree(label, children: List[TreeNodeBasis]) -> TreeNodeBasis:
    """Bind ``children`` under a balanced binary tree of dummy nodes.

    Balanced rather than a chain because the bond a dummy node carries is
    bounded by the product of the leaf dimensions below it: a chain of eight
    nbas~20 modes puts 20^k on the k-th bond, while a balanced binary tree caps
    the deepest bonds at 20 and 400 and only the top bond at chi.
    """
    if len(children) == 1:
        return children[0]
    node = _dummy(label)
    if len(children) <= 2:
        node.add_child(children)
        return node
    mid = (len(children) + 1) // 2
    node.add_child(_balanced_subtree((label, "L"), children[:mid]))
    node.add_child(_balanced_subtree((label, "R"), children[mid:]))
    return node


def _perfect_four_subtree(label, children: List[TreeNodeBasis]) -> TreeNodeBasis:
    """The four-leaf helper used by the original singleset ``run.py``."""
    if len(children) != 4:
        raise ValueError(f"perfect-four subtree requires 4 children, got {len(children)}")
    root = _dummy((label, 1))
    left = _dummy((label, 2))
    right = _dummy((label, 3))
    root.add_child([left, right])
    left.add_child(children[:2])
    right.add_child(children[2:])
    return root


def build_treeX_basis_tree(
    basis_list,
    n_ot: int,
    n_mode: int,
    topology: str = TREE_TOPOLOGY_BALANCED_LEGACY,
) -> BasisTree:
    """The TreeX vibrational tree.

    Three branches hang off a dummy root:

    * ``child1`` -- OT1 (with the R mode beside it, because R couples to the
      LE1/CS1 block that the initial excitation sits on) and OT2;
    * ``child2`` -- OT3..OT6;
    * ``child3`` -- OT7..OT13 and the eight delocalised F modes.

    Each ``OT{i}`` is a balanced binary subtree over its eight local modes.
    The electronic degree of freedom is *not* in the tree at all -- it is the
    multiset index.
    """
    topology_aliases = {
        TREE_TOPOLOGY_BALANCED_LEGACY: TREE_TOPOLOGY_BALANCED_LEGACY,
        "legacy": TREE_TOPOLOGY_BALANCED_LEGACY,
        TREE_TOPOLOGY_SINGLESET_REFERENCE: TREE_TOPOLOGY_SINGLESET_REFERENCE,
        "singleset": TREE_TOPOLOGY_SINGLESET_REFERENCE,
        "reference": TREE_TOPOLOGY_SINGLESET_REFERENCE,
    }
    try:
        topology = topology_aliases[str(topology).strip().lower()]
    except KeyError as exc:
        raise ValueError(
            f"unknown TreeX topology {topology!r}; expected one of "
            f"{sorted(topology_aliases)}"
        ) from exc

    by_name = {_dof_name(basis): basis for basis in basis_list}

    def require(name):
        if name not in by_name:
            raise KeyError(f"basis {name!r} missing from the model")
        return by_name[name]

    def ot_subtree(i: int) -> TreeNodeBasis:
        modes = [_leaf(require(f"OT{i}_m{j}")) for j in range(1, n_mode + 1)]
        return _balanced_subtree(("TreeX", f"OT{i}", "modes"), modes)

    r_leaf = _leaf(require("R"))
    f_subtree = _balanced_subtree(
        ("TreeX", "F modes"), [_leaf(require(f"F{i}")) for i in range(1, n_mode + 1)]
    )

    ot_subtrees = {i: ot_subtree(i) for i in range(1, n_ot + 1)}

    ot1_with_r = _dummy(("TreeX", "OT1 and R"))
    if topology == TREE_TOPOLOGY_SINGLESET_REFERENCE:
        # In run.py's tree_type=4 the electronic/R branch precedes the OT1
        # vibrational subtree.  The electronic leaf becomes the multiset index,
        # so suppress its now-unary parent and retain R first in the sweep.
        ot1_with_r.add_child([r_leaf, ot_subtrees[1]])
    else:
        ot1_with_r.add_child([ot_subtrees[1], r_leaf])

    child1 = _dummy(("TreeX", "OT1-2 and R"))
    child1.add_child([ot1_with_r, ot_subtrees[2]])

    child2 = _perfect_four_subtree(
        ("TreeX", "OT3-6"), [ot_subtrees[i] for i in range(3, 7)]
    )

    if topology == TREE_TOPOLOGY_SINGLESET_REFERENCE:
        # Exact vibrational partition of run.py tree_type=4:
        # OT7 + (OT8, OT9), beside ((OT10, OT11), (OT12, OT13)).
        ot8_9 = _dummy(("TreeX", "OT8-9"))
        ot8_9.add_child([ot_subtrees[8], ot_subtrees[9]])
        ot7_9 = _dummy(("TreeX", "OT7-9"))
        ot7_9.add_child([ot_subtrees[7], ot8_9])
        ot10_13 = _perfect_four_subtree(
            ("TreeX", "OT10-13"), [ot_subtrees[i] for i in range(10, 14)]
        )
        ot7_13 = _dummy(("TreeX", "OT7-13"))
        ot7_13.add_child([ot7_9, ot10_13])
    else:
        ot7_13 = _balanced_subtree(
            ("TreeX", "OT7-13"), [ot_subtrees[i] for i in range(7, n_ot + 1)]
        )
    child3 = _dummy(("TreeX", "OT7-13 and F"))
    child3.add_child([ot7_13, f_subtree])

    root = _dummy(("TreeX", "Root"))
    root.add_child([child1, child2, child3])
    return BasisTree(root)


def normalize_tree_family(family: str) -> str:
    aliases = {
        "treex": TREE_FAMILY_TREEX,
        "tree_x": TREE_FAMILY_TREEX,
        "tree4": TREE_FAMILY_TREEX,
        "tree": TREE_FAMILY_TREE,
        "tree5": TREE_FAMILY_TREE,
        "figure7_tree": TREE_FAMILY_TREE,
    }
    try:
        return aliases[str(family).strip().lower()]
    except KeyError as exc:
        raise ValueError(
            f"unknown P3HT tree family {family!r}; expected one of {sorted(aliases)}"
        ) from exc


def build_basis_tree(
    basis_list,
    n_ot: int,
    n_mode: int,
    max_bonddim: int,
    family: str = TREE_FAMILY_TREEX,
    tree_x_topology: str = TREE_TOPOLOGY_BALANCED_LEGACY,
) -> BasisTree:
    """Build the selected multiset vibrational topology.

    ``treex`` is the former behavior.  ``tree`` is figure 7's source
    ``build_tree5`` with only its electronic leaf removed.
    """
    family = normalize_tree_family(family)
    if family == TREE_FAMILY_TREE:
        return p3ht_tree.build_tree_basis_tree(
            basis_list, n_ot, n_mode, max_bonddim=max_bonddim
        )
    return build_treeX_basis_tree(
        basis_list, n_ot, n_mode, topology=tree_x_topology
    )


# ---------------------------------------------------------------------------
# Run configuration
# ---------------------------------------------------------------------------


def _env_int(name, default):
    return int(os.environ.get(name, default))


def _env_float(name, default):
    return float(os.environ.get(name, default))


def _env_bool(name, default):
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off", ""}


@dataclass
class TreeXConfig:
    """Everything the driver reads out of the environment.

    ``max_bonddim`` defaults to the current production value 64.
    The memory budget in ``../README.md`` estimates larger values on four
    V100-32GB with the electronic rows sharded four ways. Run
    ``python bond_dim_budget.py --chi <n> --krylov-block <depth>`` before
    raising it, and keep ``krylov_block`` at or above the ``max_iter`` the
    previous run reported.
    """

    job_name: str = field(default_factory=lambda: os.environ.get("JOB_NAME", "p3ht_ms_ttn_treeX_4gpu"))
    primitive_basis: str = field(
        default_factory=lambda: os.environ.get(
            "P3HT_PRIMITIVE_BASIS", p3ht_pcbm_model.PRIMITIVE_BASIS_ABS_CEIL
        )
    )
    tree_family: str = field(
        default_factory=lambda: os.environ.get(
            "P3HT_TREE_TOPOLOGY", os.environ.get("TREE_TOPOLOGY", TREE_FAMILY_TREEX)
        )
    )
    tree_topology: str = field(
        default_factory=lambda: os.environ.get(
            "TREE_X_TOPOLOGY", TREE_TOPOLOGY_BALANCED_LEGACY
        )
    )
    max_bonddim: int = field(default_factory=lambda: _env_int("MAX_BONDDIM", 64))
    dt_fs: float = field(default_factory=lambda: _env_float("DT_FS", 1.0))
    total_fs: float = field(default_factory=lambda: _env_float("TOTAL_FS", 200.0))
    # Optional two-stage time grid.  When both values are positive, the
    # trajectory uses ``early_dt_fs`` through ``early_until_fs`` and ``dt_fs``
    # afterwards.  Keeping both at zero preserves the historical uniform grid.
    early_dt_fs: float = field(default_factory=lambda: _env_float("EARLY_DT_FS", 0.0))
    early_until_fs: float = field(
        default_factory=lambda: _env_float("EARLY_UNTIL_FS", 0.0)
    )
    initial_site: int = field(default_factory=lambda: _env_int("INITIAL_SITE", 0))
    shard_stage: int = field(default_factory=lambda: _env_int("RENO_MS_SHARD_STAGE", 3))
    krylov_block: int = field(default_factory=lambda: _env_int("RENO_MS_KRYLOV_BLOCK", 112))
    # rdm_el needs every (bra, ket) electronic row pair, while bond entropy
    # canonicalises every owned component.  Both default to final-only;
    # interval=0 is the explicit final-only sentinel in the driver.
    if_rdm: bool = field(default_factory=lambda: _env_bool("IF_RDM", True))
    rdm_interval: int = field(default_factory=lambda: _env_int("RDM_INTERVAL", 0))
    if_bond_entropy: bool = field(default_factory=lambda: _env_bool("IF_BOND_ENTROPY", True))
    entropy_interval: int = field(default_factory=lambda: _env_int("ENTROPY_INTERVAL", 0))
    log_interval: int = field(default_factory=lambda: _env_int("LOG_INTERVAL", 1))
    # Current RSS (not only ru_maxrss) is the useful leak diagnostic.  Zero
    # keeps production logs compact; memory probes set this to one.
    memory_interval: int = field(default_factory=lambda: _env_int("MEMORY_INTERVAL", 0))
    # Optional logarithmic subdivision of the first physical time step.  This
    # can ease a difficult one-site-TDVP startup, but it is deliberately off by
    # default: a deficient initial tangent space must be fixed at expansion.
    startup_substeps_n: int = field(
        default_factory=lambda: _env_int("STARTUP_SUBSTEPS_N", 1)
    )
    startup_substeps_min_ratio: float = field(
        default_factory=lambda: _env_float("STARTUP_SUBSTEPS_MIN_RATIO", 1e-5)
    )
    # Optional continuation in virtual-bond dimension.  For the published
    # Tree, bootstrap=64 first constructs its proven 64/16 central/terminal
    # basis and only then enlarges the unsaturated central bonds to chi=128.
    bootstrap_bonddim: int = field(
        default_factory=lambda: _env_int("RENO_MS_BOOTSTRAP_BONDDIM", 0)
    )

    def __post_init__(self):
        self.tree_family = normalize_tree_family(self.tree_family)
        if self.dt_fs <= 0 or self.total_fs <= 0:
            raise ValueError("DT_FS and TOTAL_FS must be positive")
        if self.early_dt_fs < 0 or self.early_until_fs < 0:
            raise ValueError("EARLY_DT_FS and EARLY_UNTIL_FS must be non-negative")
        if (self.early_dt_fs > 0) != (self.early_until_fs > 0):
            raise ValueError(
                "EARLY_DT_FS and EARLY_UNTIL_FS must either both be positive "
                "or both be zero"
            )
        if self.early_until_fs > self.total_fs:
            raise ValueError("EARLY_UNTIL_FS cannot exceed TOTAL_FS")
        # Evaluate the schedule here so a malformed grid fails before model or
        # GPU allocation begins.
        if self.early_dt_fs > 0:
            self._segment_steps(self.early_until_fs, self.early_dt_fs, "early")
            self._segment_steps(
                self.total_fs - self.early_until_fs, self.dt_fs, "late"
            )
        else:
            self._segment_steps(self.total_fs, self.dt_fs, "trajectory")
        if self.startup_substeps_n < 1:
            raise ValueError("STARTUP_SUBSTEPS_N must be at least one")
        if not 0 < self.startup_substeps_min_ratio <= 1:
            raise ValueError(
                "STARTUP_SUBSTEPS_MIN_RATIO must lie in (0, 1]"
            )
        if self.bootstrap_bonddim < 0:
            raise ValueError("RENO_MS_BOOTSTRAP_BONDDIM must be non-negative")
        if self.bootstrap_bonddim >= self.max_bonddim:
            # A bootstrap equal to the final rank is just the ordinary single
            # expansion and should not silently perform it twice.
            self.bootstrap_bonddim = 0

    @property
    def topology_label(self) -> str:
        if self.tree_family == TREE_FAMILY_TREE:
            return p3ht_tree.TREE_REFERENCE
        return f"treex:{self.tree_topology}"

    @staticmethod
    def _segment_steps(duration_fs: float, dt_fs: float, label: str) -> int:
        """Return an exact integral step count for one time-grid segment."""
        if duration_fs == 0:
            return 0
        nsteps = int(round(duration_fs / dt_fs))
        if nsteps < 1 or not math.isclose(
            nsteps * dt_fs, duration_fs, rel_tol=0.0, abs_tol=1e-10
        ):
            raise ValueError(
                f"{label} duration {duration_fs:g} fs is not an integer "
                f"multiple of dt={dt_fs:g} fs"
            )
        return nsteps

    @property
    def step_schedule_fs(self) -> Tuple[float, ...]:
        """Physical step sizes in fs, including an optional early segment."""
        if self.early_dt_fs <= 0:
            nsteps = self._segment_steps(self.total_fs, self.dt_fs, "trajectory")
            return (self.dt_fs,) * nsteps
        n_early = self._segment_steps(
            self.early_until_fs, self.early_dt_fs, "early"
        )
        n_late = self._segment_steps(
            self.total_fs - self.early_until_fs, self.dt_fs, "late"
        )
        return (self.early_dt_fs,) * n_early + (self.dt_fs,) * n_late

    @property
    def step_schedule_au(self) -> Tuple[float, ...]:
        return tuple(step_fs * FS_TO_AU for step_fs in self.step_schedule_fs)

    @property
    def nsteps(self) -> int:
        return len(self.step_schedule_fs)

    @property
    def step_au(self) -> float:
        # Compatibility alias used by setup probes: it must represent the
        # first actual physical step on a segmented grid.
        return self.step_schedule_au[0]

    @property
    def tag(self) -> str:
        return f"{self.job_name}_m{self.max_bonddim}"

    def as_dict(self) -> Dict:
        out = {k: getattr(self, k) for k in self.__dataclass_fields__}
        out["nsteps"] = self.nsteps
        out["step_au"] = self.step_au
        out["n_early_steps"] = (
            self._segment_steps(self.early_until_fs, self.early_dt_fs, "early")
            if self.early_dt_fs > 0
            else 0
        )
        out["n_late_steps"] = self.nsteps - out["n_early_steps"]
        out["tag"] = self.tag
        return out


def make_compress_config(max_bonddim: int) -> CompressConfig:
    return CompressConfig(CompressCriteria.fixed, max_bonddim=max_bonddim)


def make_evolve_config() -> EvolveConfig:
    return EvolveConfig(EvolveMethod.tdvp_ps)


# ---------------------------------------------------------------------------
# Initial condition (zero temperature)
# ---------------------------------------------------------------------------

# Match MultisetChargeDiffusionDynamics._fc_excitation: inactive electronic
# components carry the same vibrational vacuum with a tiny amplitude instead
# of being exact zeros.  Their initial populations are therefore ~1e-20.
INACTIVE_ELECTRONIC_AMPLITUDE = 1e-10


def build_initial_components(
    basis_tree: BasisTree,
    rows: List[int],
    initial_site: int,
    compress_config: CompressConfig,
    evolve_config: EvolveConfig,
) -> List[TTNS]:
    """Build the MPS-compatible localized electronic initial condition.

    ``rows`` are the *global* electronic indices this rank needs, in the order
    it wants them; only those are constructed.  Every component has the same
    node shapes (all bonds 1), which is what ``MsTTNS.from_ttns_list``
    requires.  Inactive rows are the same vibrational vacuum scaled by
    ``1e-10``, exactly as the multiset-MPS Franck-Condon initialization does.
    """
    vacuum = TTNS(basis_tree, condition={})
    vacuum.compress_config = compress_config.copy()
    vacuum.evolve_config = evolve_config.copy()

    components = []
    for row in rows:
        component = vacuum.copy()
        if row != initial_site:
            component.scale(INACTIVE_ELECTRONIC_AMPLITUDE, inplace=True)
        component.compress_config = compress_config.copy()
        component.evolve_config = evolve_config.copy()
        components.append(component)
    return components


# ---------------------------------------------------------------------------
# State labels / observables bookkeeping
# ---------------------------------------------------------------------------


def state_label_groups(state_labels) -> Tuple[List[int], List[int]]:
    """Split the 26 electronic labels into the LE and CS index lists."""
    le = [i for i, label in enumerate(state_labels) if str(label).startswith("LE")]
    cs = [i for i, label in enumerate(state_labels) if str(label).startswith("CS")]
    return le, cs


def nbas_summary(basis_list) -> Dict[str, int]:
    return {str(_dof_name(b)): int(b.nbas) for b in basis_list}
