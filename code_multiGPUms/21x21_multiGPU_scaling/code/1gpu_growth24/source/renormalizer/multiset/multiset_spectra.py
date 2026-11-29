# -*- coding: utf-8 -*-

import logging
from typing import Union

import numpy as np

from renormalizer.model.basis import BasisSHO
from renormalizer.mps import Mpo, MpDm, Mps, ThermalProp
from renormalizer.mps.lib import _sum
from renormalizer.multiset.multiset_model import MultisetModel
from renormalizer.multiset.multiset_mps import (
    ElectronicAncillaMultisetMps,
    MsEvolveMethod,
    MultisetMps,
    _state_inner_product,
)
from renormalizer.multiset.multiset_tdjob import MultisetTdJob, _state_bond_dims
from renormalizer.utils import CompressConfig, EvolveConfig, EvolveMethod, Quantity


logger = logging.getLogger(__name__)


def _multiset_pair_overlaps(bra: MultisetMps, ket: MultisetMps) -> np.ndarray:
    overlaps = np.zeros((bra.N_electron, ket.N_electron), dtype=np.complex128)
    if getattr(bra, "electronic_ancilla", False):
        for alpha in range(bra.N_electron):
            for beta in range(ket.N_electron):
                for ancilla in range(bra.n_anc):
                    overlaps[alpha, beta] += _state_inner_product(
                        bra.get_electron_ancilla_state(alpha, ancilla),
                        ket.get_electron_ancilla_state(beta, ancilla),
                    )
        return overlaps

    for alpha in range(bra.N_electron):
        for beta in range(ket.N_electron):
            overlaps[alpha, beta] = _state_inner_product(bra.msmps[alpha], ket.msmps[beta])
    return overlaps


def _multiset_overlap(
    bra: MultisetMps, ket: MultisetMps, return_pair_overlaps: bool = False
) -> Union[complex, np.ndarray]:
    overlaps = _multiset_pair_overlaps(bra, ket)
    if return_pair_overlaps:
        return overlaps
    return complex(np.trace(overlaps))


def _scale_multiset_state(state: MultisetMps, factor: float) -> MultisetMps:
    for mps in state.msmps:
        mps.scale(factor, inplace=True)
    return state


class MultisetSpectraBase(MultisetTdJob):
    def __init__(
        self,
        ms_model: MultisetModel,
        spectratype: str,
        temperature: Quantity,
        evolve_config: EvolveConfig,
        dump_mps: str = None,
        dump_dir: str = None,
        job_name: str = None,
    ):
        if spectratype not in ["abs", "emi"]:
            raise ValueError(f"Unsupported spectratype: {spectratype}")

        self.ms_model = ms_model
        self.model = self.ms_model.model
        self.spectratype = spectratype
        self.temperature = temperature
        self._autocorr = []
        self._autocorr_components = []
        self._bond_dims = []
        super().__init__(
            evolve_config=evolve_config,
            dump_mps=dump_mps,
            dump_dir=dump_dir,
            job_name=job_name,
        )

    def init_mps(self):
        if self.spectratype == "emi":
            return self.init_mps_emi()
        return self.init_mps_abs()

    def init_mps_abs(self):
        raise NotImplementedError

    def init_mps_emi(self):
        raise NotImplementedError

    def evolve_single_step(self, evolve_dt):
        raise NotImplementedError

    def process_mps(self, mps):
        raise NotImplementedError

    def _record_autocorr_data(self, ft, component_autocorr, mps):
        self._autocorr.append(ft)
        self._autocorr_components.append(component_autocorr)
        self._bond_dims.append(_state_bond_dims(mps))

    @property
    def autocorr(self):
        return np.array(self._autocorr)

    @property
    def autocorr_components(self):
        return np.array(self._autocorr_components)

    @property
    def bond_dims(self):
        return np.array(self._bond_dims, dtype=object)

    def get_dump_dict(self):
        return {
            "temperature": self.temperature.as_au(),
            "time series": self.evolve_times,
            "time_series": self.evolve_times,
            "autocorr": self.autocorr,
            "autocorr_components": self.autocorr_components,
            "bond_dims": self.bond_dims,
            "carrier_energy": getattr(self, "carrier_energy", 0.0),
        }

    def _get_dipole(self) -> np.ndarray:
        dipole = getattr(self.model, "dipole", None)
        if dipole is None:
            raise ValueError(f"`model.dipole` is required for {type(self).__name__}.")

        if isinstance(dipole, dict):
            try:
                dipole = [dipole[dof] for dof in self.model.e_dofs]
            except KeyError as exc:
                raise ValueError(
                    "`model.dipole` must contain one absorption coefficient per electronic dof."
                ) from exc

        dipole = np.asarray(dipole, dtype=float)
        if dipole.ndim == 0:
            dipole = np.repeat(dipole, self.model.n_edofs)
        elif dipole.ndim > 1:
            dipole = dipole.reshape(-1)

        if len(dipole) != self.model.n_edofs:
            raise ValueError(
                f"`model.dipole` must resolve to one absorption coefficient per electronic excitation. "
                f"Expected {self.model.n_edofs}, got {len(dipole)}."
            )
        return dipole

    def _expand_ket_bonddim(
        self,
        ket: MultisetMps,
        coef: float = 1e-10,
        use_hint: bool = True,
        preserve_norm: bool = False,
        reset_configs: bool = False,
    ) -> MultisetMps:
        initial_norm = None
        if preserve_norm:
            initial_norm = _multiset_overlap(ket, ket).real

        self.ms_model.set_mps(ket)
        self.ms_model.expand_bond_dimension_multiset(coef=coef, use_hint=use_hint)
        expanded_ket = self.ms_model.MsMps

        if preserve_norm:
            expanded_norm = _multiset_overlap(expanded_ket, expanded_ket).real
            if expanded_norm <= 0:
                raise ValueError("Expanded multiset spectra initial state has non-positive norm.")
            if not np.isclose(initial_norm, expanded_norm):
                _scale_multiset_state(expanded_ket, np.sqrt(initial_norm / expanded_norm))

        if reset_configs:
            for component in expanded_ket.msmps:
                component.compress_config = self.icompress_config
                component.evolve_config = self.evolve_config

        return expanded_ket


class MultisetSpectraZeroT(MultisetSpectraBase):
    def __init__(
        self,
        model=None,
        spectratype: str = "abs",
        max_bonddim=None,
        evolve_config: EvolveConfig = None,
        compress_config: CompressConfig = None,
        offset: Quantity = Quantity(0),
        dump_mps: str = None,
        dump_dir: str = None,
        job_name: str = None,
        expand: bool = False,
    ):
        self.offset = offset
        self.expand = expand

        if model is None or max_bonddim is None:
            raise ValueError("Both `model` and `max_bonddim` are required.")
        self.ms_model = MultisetModel(
            model,
            max_bonddim=max_bonddim,
            temperature=Quantity(0, "K"),
            evolve_config=evolve_config,
            compress_config=compress_config,
            auto_init=False,
        )

        self.h_mpo = Mpo(self.ms_model.init_model, offset=self.offset)
        super().__init__(
            ms_model=self.ms_model,
            spectratype=spectratype,
            temperature=Quantity(0, "K"),
            evolve_config=self.ms_model.evolve_config,
            dump_mps=dump_mps,
            dump_dir=dump_dir,
            job_name=job_name,
        )

    def init_mps_abs(self):
        ket = self._init_dipole()
        if self.expand:
            ket = self._expand_ket_bonddim(ket)
        return ket.copy(), ket

    def init_mps_emi(self):
        ket = self._init_dipole()
        if self.expand:
            ket = self._expand_ket_bonddim(ket)
        return ket.copy(), ket

    def evolve_single_step(self, evolve_dt):
        bra, ket = self.latest_mps
        if isinstance(ket, MultisetMps):
            ket = self.ms_model.evolve_state(ket, evolve_dt, normalize=False)
        else:
            ket = ket.evolve(self.h_mpo, evolve_dt, normalize=False)
        return bra, ket

    def process_mps(self, mps):
        bra, ket = mps
        if isinstance(bra, MultisetMps):
            component_autocorr = _multiset_overlap(bra, ket, return_pair_overlaps=True)
            if self.spectratype == "emi":
                ft = complex(component_autocorr.sum())
            else:
                ft = complex(np.trace(component_autocorr))
        else:
            component_autocorr = np.asarray([[complex(bra.conj().dot(ket))]])
            ft = component_autocorr[0, 0]
        self._record_autocorr_data(ft, component_autocorr, mps)

    def _init_dipole(self):
        dipole_weights = self._get_dipole()
        phi_g = Mps.hartree_product_state(model=self.ms_model.init_model)  # HF state
        phi_g.compress_config = self.ms_model.compress_config
        dipole_weights = np.asarray(dipole_weights, dtype=float)
        msmps = []
        for alpha in range(self.ms_model.N_electron):
            state = phi_g.copy()
            state.scale(float(dipole_weights[alpha]), inplace=True)
            state.compress_config = self.ms_model.compress_config
            msmps.append(state)

        ket = MultisetMps(
            self.ms_model.MsModel,
            self.ms_model.N_electron,
            temperature=Quantity(0, "K"),
            init_model=self.ms_model.init_model,
            method=self.ms_model.method,
            msmps=msmps,
        )

        return ket



class MultisetSpectraFiniteT(MultisetSpectraBase):
    def __init__(
        self,
        model=None,
        spectratype: str = "abs",
        temperature: Quantity = Quantity(298, "K"),
        insteps: int = 1,
        thermal_init_method: str = "imaginary_time_exact",
        max_bonddim=None,
        evolve_config: EvolveConfig = None,
        compress_config: CompressConfig = None,
        ievolve_config: EvolveConfig = None,
        offset: Quantity = Quantity(0),
        dump_mps: str = None,
        dump_dir: str = None,
        job_name: str = None,
        expand: bool = True,
        use_electronic_ancilla: bool = False,
    ):
        if temperature == 0:
            raise ValueError("`MultisetSpectraFiniteT` requires a non-zero temperature.")
        if thermal_init_method not in ["imaginary_time_exact", "imaginary_time_propagate"]:
            raise ValueError(f"Unsupported thermal_init_method: {thermal_init_method}")
        self.insteps = insteps
        self.thermal_init_method = thermal_init_method # "imaginary_time_exact" or "imaginary_time_propagate"
        self.offset = offset
        self.expand = expand
        self.use_electronic_ancilla = use_electronic_ancilla
        self.carrier_energy = 0.0
        if model is None or max_bonddim is None:
            raise ValueError("Both `model` and `max_bonddim` are required.")
        self.ms_model = MultisetModel(
            model,
            max_bonddim=max_bonddim,
            temperature=temperature,
            method=self.thermal_init_method,
            evolve_config=evolve_config,
            compress_config=compress_config,
            auto_init=False,
        )

        self.icompress_config = self.ms_model.compress_config
        self.local_evolve_config = EvolveConfig(method=EvolveMethod.tdvp_ps, adaptive=False)
        self.ievolve_config = (
            EvolveConfig(method=MsEvolveMethod.ms_evolve_tdvp_ps)
            if ievolve_config is None else ievolve_config
        )

        job_evolve_config = self.ms_model.evolve_config if spectratype == "abs" else self.local_evolve_config
        super().__init__(
            ms_model=self.ms_model,
            spectratype=spectratype,
            temperature=temperature,
            evolve_config=job_evolve_config,
            dump_mps=dump_mps,
            dump_dir=dump_dir,
            job_name=job_name,
        )

    def init_mps_abs(self):
        thermal_mpdm = self._init_ground_thermal_state()
        ket = self._init_dipole(thermal_mpdm)
        if self.expand:
            ket = self._expand_ket_bonddim(ket, preserve_norm=False, reset_configs=True)
        self._set_multiset_hamiltonian_offset(self.offset)
        return ket.copy(), ket

    def init_mps_emi(self):
        thermal_state = self._init_excited_thermal_state()
        # The product purification was already expanded before imaginary-time
        # TDVP. Expanding the thermalized state again can introduce zero-norm
        # expansion directions when its bonds have reached the requested size.
        self._emission_dipole = self._get_dipole()
        ground_branch = self._build_emission_ground_branch(thermal_state)
        self.ms_model.set_mps(thermal_state)
        excited_energy = Quantity(self.ms_model.Hamiltonian())
        logger.info(
            "Finite-temperature multiset emission subtracts excited-state carrier energy %s au (%s eV)",
            excited_energy.as_au(),
            excited_energy.as_au() / Quantity(1, "eV").as_au(),
        )
        self.carrier_energy = excited_energy.as_au()
        self._set_multiset_hamiltonian_offset(excited_energy + self.offset)
        return ground_branch, thermal_state

    def _build_emission_ground_branch(self, thermal_state):
        electronic_ancilla = getattr(thermal_state, "electronic_ancilla", False)
        n_anc = thermal_state.n_anc if electronic_ancilla else 1
        ground_branch = []
        for ancilla in range(n_anc):
            components = []
            for alpha in range(thermal_state.N_electron):
                component = (thermal_state.get_electron_ancilla_state(alpha, ancilla)
                             if electronic_ancilla else thermal_state.msmps[alpha]).copy()
                component.scale(float(self._emission_dipole[alpha]), inplace=True)
                components.append(component)
            ground_state = _sum(components, compress=True)
            ground_state.compress_config = self.icompress_config
            ground_branch.append(ground_state)
        return ground_branch

    def _build_ancilla_purification_coefficients(self) -> np.ndarray:
        # Any orthogonal rotation of the electronic ancilla leaves the initial
        # reduced density matrix proportional to the identity. A dense rotation
        # keeps every electronic component nonzero during one-site TDVP.
        n_electron = self.ms_model.N_electron
        vector = np.arange(1, n_electron + 1, dtype=float)
        rotation = np.eye(n_electron) - 2.0 * np.outer(vector, vector) / np.dot(vector, vector)
        return rotation / np.sqrt(n_electron)

    def _build_electronic_ancilla_state(self, local_state, weights=None):
        coeff = self._build_ancilla_purification_coefficients()
        if weights is None:
            weights = np.ones(self.ms_model.N_electron, dtype=np.complex128)
        weights = np.asarray(weights, dtype=np.complex128).reshape(-1)
        msmps = []
        for alpha in range(self.ms_model.N_electron):
            for ancilla in range(self.ms_model.N_electron):
                component = local_state.copy()
                # The coupled TDVP step evolves site tensors, not MPS.coeff.
                component.scale(weights[alpha] * coeff[alpha, ancilla], inplace=True)
                component.compress_config = self.icompress_config
                component.evolve_config = self.evolve_config
                msmps.append(component)
        return ElectronicAncillaMultisetMps(
            self.ms_model.MsModel,
            self.ms_model.N_electron,
            temperature=self.temperature,
            init_model=self.ms_model.init_model,
            method=self.thermal_init_method,
            msmps=msmps,
            n_anc=self.ms_model.N_electron,
        )

    def _init_ground_thermal_state(self):
        if self.thermal_init_method == "imaginary_time_exact":
            return self._exact_ground_thermal_mpdm(self.ms_model.init_model)
        elif self.thermal_init_method == "imaginary_time_propagate":
            return self._propagate_ground_thermal_mpdm(self.ms_model.init_model)

    def _exact_ground_thermal_mpdm(self, model):
        '''
        Build the ground state in finite temperature
        Only phonon terms are purification
        '''
        beta = self.temperature.to_beta()
        condition = {}
        for basis in model.basis:
            if not isinstance(basis, BasisSHO):
                continue
            weights = np.exp(-0.5 * beta * basis.omega * np.arange(basis.nbas, dtype=float))
            weights /= np.linalg.norm(weights)
            condition[basis.dof] = weights

        thermal_mps = Mps.hartree_product_state(model=model, condition=condition)
        thermal_mpdm = MpDm.from_mps(thermal_mps)
        thermal_mpdm.compress_config = self.icompress_config
        thermal_mpdm.evolve_config = self.evolve_config
        return thermal_mpdm

    def _propagate_ground_thermal_mpdm(self, model):
        '''
        Build the ground matrix product density matrix in finite temperature
        by using singleset imagine time evolution
        Because in absorption spectra, only ground state are purification.
        There is no electron-phonon coupling in the system-bath
        '''
        local_state = self._max_entangled_ground_mpdm(model, set_evolve_config=False)
        tp = ThermalProp(
            local_state,
            h_mpo_model=model,
            evolve_config=EvolveConfig(method=EvolveMethod.tdvp_ps, adaptive=False),
            auto_expand=False,
        )
        tp.evolve(None, self.insteps, self.temperature.to_beta() / 2j)
        thermal_state = tp.latest_mps
        thermal_state.compress_config = self.icompress_config
        thermal_state.evolve_config = self.evolve_config
        return thermal_state
    
    def _max_entangled_ground_mpdm(self, model, set_evolve_config=True):
        state = MpDm.max_entangled_gs(model)
        state.compress_config = self.icompress_config
        if set_evolve_config:
            state.evolve_config = self.evolve_config
        return state

    def _init_excited_thermal_state(self):
        method = self.thermal_init_method
        if method == "imaginary_time_exact":
            raise ValueError(
                "Finite-temperature excited-state thermal initialisation does not support "
                "`imaginary_time_exact`. Use `imaginary_time_propagate` instead."
            )
        if method != "imaginary_time_propagate":
            raise ValueError(f"Unsupported thermal_init_method: {method}")

        if self.use_electronic_ancilla:
            local_state = self._max_entangled_ground_mpdm(self.ms_model.init_model)
            excited_thermal_state = self._build_electronic_ancilla_state(local_state)
            # One-site TDVP cannot grow bonds from the product purification.
            excited_thermal_state = self._expand_ket_bonddim(
                excited_thermal_state, coef=1e-8, preserve_norm=True, reset_configs=True
            )
            return self._propagate_excited_thermal_msmpdm(excited_thermal_state)

        msmps = [
            self._max_entangled_ground_mpdm(self.ms_model.MsModel[alpha][alpha])
            for alpha in range(self.ms_model.N_electron)
        ]
        excited_thermal_state = self._build_multiset_state(msmps)
        excited_thermal_state = self._expand_ket_bonddim(
            excited_thermal_state, coef=1e-8, preserve_norm=True, reset_configs=True
        )
        return self._propagate_excited_thermal_msmpdm(excited_thermal_state)

    def _propagate_excited_thermal_msmpdm(self, state: MultisetMps):
        '''
        Build the excited multiset matrix product density matrix in finite temperature
        by using multiset imagine time evolution
        Because in emission spectra, electron-phonon coupling is considered
        '''
        if self.insteps is None:
            raise ValueError("`insteps` must be defined for imaginary-time propagation.")
        evolve_dt = self.temperature.to_beta() / (2j * self.insteps)
        original_evolve_config = self.ms_model.evolve_config
        self.ms_model.evolve_config = self.ievolve_config
        try:
            for _ in range(self.insteps):
                state = self.ms_model.evolve_state(state, evolve_dt, normalize=True)
            return state
        finally:
            self.ms_model.evolve_config = original_evolve_config

    def _build_multiset_state(self, msmps):
        for state in msmps:
            state.compress_config = self.icompress_config
            state.evolve_config = self.evolve_config
        if self.use_electronic_ancilla:
            return ElectronicAncillaMultisetMps(
                self.ms_model.MsModel,
                self.ms_model.N_electron,
                temperature=self.temperature,
                init_model=self.ms_model.init_model,
                method=self.thermal_init_method,
                msmps=msmps,
                n_anc=self.ms_model.N_electron,
            )
        return MultisetMps(
            self.ms_model.MsModel,
            self.ms_model.N_electron,
            temperature=self.temperature,
            init_model=self.ms_model.init_model,
            method=self.thermal_init_method,
            msmps=msmps,
        )

    def _broadcast_local_state(self, local_state, weights=None):
        if self.use_electronic_ancilla:
            return self._build_electronic_ancilla_state(local_state, weights)

        if weights is None:
            weights = np.ones(self.ms_model.N_electron)
        weights = np.asarray(weights, dtype=float)
        msmps = []
        for alpha in range(self.ms_model.N_electron):
            state = local_state.copy()
            state.scale(float(weights[alpha]), inplace=True)
            state.compress_config = self.icompress_config
            state.evolve_config = self.evolve_config
            msmps.append(state)

        return self._build_multiset_state(msmps)

    def _init_dipole(self, state):
        dipole = self._get_dipole()
        if not isinstance(state, MultisetMps):
            return self._broadcast_local_state(state, dipole)

        if getattr(state, "electronic_ancilla", False):
            msmps = []
            for alpha in range(state.N_electron):
                for ancilla in range(state.n_anc):
                    component = state.get_electron_ancilla_state(alpha, ancilla).copy()
                    component.scale(float(dipole[alpha]), inplace=True)
                    component.compress_config = self.icompress_config
                    component.evolve_config = self.evolve_config
                    msmps.append(component)
            return self._build_multiset_state(msmps)

        msmps = []
        for alpha in range(state.N_electron):
            component = state.msmps[alpha].copy()
            component.scale(float(dipole[alpha]), inplace=True)
            component.compress_config = self.icompress_config
            component.evolve_config = self.evolve_config
            msmps.append(component)
        return self._build_multiset_state(msmps)

    def _set_multiset_hamiltonian_offset(self, energy):
        if not isinstance(energy, Quantity):
            energy = Quantity(energy)
        for alpha in range(self.ms_model.N_electron):
            for beta in range(self.ms_model.N_electron):
                if len(self.ms_model.MsModel[alpha][beta].ham_terms) == 0:
                    self.ms_model.MsMpo.msmpo[alpha][beta] = []
                elif alpha == beta:
                    self.ms_model.MsMpo.msmpo[alpha][beta] = Mpo(
                        model=self.ms_model.MsModel[alpha][beta],
                        terms=None,
                        offset=energy,
                    )
                else:
                    self.ms_model.MsMpo.msmpo[alpha][beta] = Mpo(
                        model=self.ms_model.MsModel[alpha][beta],
                        terms=None,
                        offset=Quantity(0),
                    )
        self.ms_model._active_mpo_select_grouping()

    def evolve_single_step(self, evolve_dt):
        if self.spectratype == "emi":
            ground_branch, excited_branch = self.latest_mps
            ground_branch = [self._evolve_ground_physical_mpdm(state, evolve_dt) for state in ground_branch]
            excited_branch = self.ms_model.evolve_state(excited_branch, evolve_dt, normalize=False)
            return ground_branch, excited_branch

        bra, ket = self.latest_mps
        if len(self.evolve_times) % 2 == 1:
            ket = self._evolve_finite_temperature_branch(ket, evolve_dt)
        else:
            bra = self._evolve_finite_temperature_branch(bra, -evolve_dt)
        return bra, ket

    def _evolve_finite_temperature_branch(self, state, evolve_dt):
        if not isinstance(state, MultisetMps):
            raise TypeError(
                f"Finite-temperature spectra branches should be multiset states. Got {type(state)}."
            )

        msmps = []
        for mpdm in state.msmps:
            msmps.append(self._evolve_ground_mpdm(mpdm, -evolve_dt))
        state = self._build_multiset_state(msmps)
        return self.ms_model.evolve_state(state, evolve_dt, normalize=False)

    def _evolve_ground_mpdm(self, mpdm, evolve_dt):
        mpdm = self._ensure_array_qn(mpdm)
        mpdm.compress_config = self.icompress_config
        mpo_prop = self._exact_local_ground_propagator(-1.0j * evolve_dt)
        new_mpdm = mpdm.apply(mpo_prop, canonicalise=True)
        new_mpdm.evolve_config = self.local_evolve_config
        new_mpdm.compress_config = self.icompress_config
        return new_mpdm

    def _evolve_ground_physical_mpdm(self, mpdm, evolve_dt):
        mpdm = self._ensure_array_qn(mpdm)
        mpdm.compress_config = self.icompress_config
        mpo_prop = self._exact_local_ground_propagator(-1.0j * evolve_dt)
        # MpDm.apply acts on the auxiliary index; emission needs the physical
        # ground-state evolution after the electronic dipole has been removed.
        new_mpdm = mpo_prop.apply(mpdm, canonicalise=True)
        new_mpdm.evolve_config = self.local_evolve_config
        new_mpdm.compress_config = self.icompress_config
        return new_mpdm

    def _exact_local_ground_propagator(self, x):
        mpo = Mpo()
        if np.iscomplex(x):
            mpo.to_complex(inplace=True)
        mpo.model = self.ms_model.init_model

        for basis in self.ms_model.init_model.basis:
            if not isinstance(basis, BasisSHO):
                raise TypeError("Exact multiset finite-T ground propagation only supports BasisSHO.")
            omega = basis.omega[0] if np.ndim(basis.omega) > 0 else basis.omega
            diag = np.exp(x * omega * np.arange(basis.nbas, dtype=float))
            mpo.append(np.diag(diag).reshape(1, basis.nbas, basis.nbas, 1))

        qn_size = mpo.model.qn_size
        mpo.qn = [np.zeros((1, qn_size), dtype=int)] * (len(mpo) + 1)
        mpo.qnidx = len(mpo) - 1
        mpo.qntot = np.zeros(qn_size, dtype=int)
        mpo.to_right = False
        return mpo

    @staticmethod
    def _ensure_array_qn(mpdm):
        mpdm.qn = [np.asarray(qn) for qn in mpdm.qn]
        return mpdm

    def process_mps(self, mps):
        if self.spectratype == "emi":
            ground_branch, excited_branch = mps
            n_anc = len(ground_branch)
            component_autocorr = np.empty((excited_branch.N_electron, n_anc), dtype=np.complex128)
            for alpha in range(excited_branch.N_electron):
                for ancilla, ground_state in enumerate(ground_branch):
                    excited_state = (excited_branch.get_electron_ancilla_state(alpha, ancilla)
                                     if getattr(excited_branch, "electronic_ancilla", False)
                                     else excited_branch.msmps[alpha])
                    component_autocorr[alpha, ancilla] = (
                        self._emission_dipole[alpha]
                        * _state_inner_product(excited_state, ground_state)
                    )
            self._record_autocorr_data(complex(component_autocorr.sum()), component_autocorr, mps)
            return

        bra, ket = mps
        if isinstance(bra, MultisetMps):
            component_autocorr = _multiset_pair_overlaps(bra, ket)
            ft = complex(np.trace(component_autocorr))
        else:
            ft = _state_inner_product(bra, ket)
            component_autocorr = np.asarray([[ft]])
        self._record_autocorr_data(ft, component_autocorr, mps)

    def stop_evolve_criteria(self):
        return False
