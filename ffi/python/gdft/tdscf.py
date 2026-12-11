r"""Linear-response excited-state solvers (TDA/CIS, TDHF, TDDFT) mirroring pyscf.tdscf.

All excitation energies, transition dipoles, and excited-state nuclear gradients are returned in atomic units (Hartree, :math:`e\,a_0`, :math:`\mathrm{Hartree}/\mathrm{bohr}`); spin-orbit coupling RMS values are additionally reported in :math:`\mathrm{cm}^{-1}`.
"""

from __future__ import annotations

import ctypes
import math
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Self

import numpy as np

from . import _ffi as ffi
from ._bridge import HARTREE_TO_EV, copy_double_ptr, copy_int_ptr, require_lib_gdft
from ._intor import get_blas_ptr
from .errors import GDFTValidationError, check_rc
from .gto import Mole
from .scf import _SCFBase


class _TdXyRes(ctypes.Structure):
    _fields_ = [
        ("converged", ctypes.c_int),
        ("nstates", ctypes.c_int),
        ("has_osc", ctypes.c_int),
        ("unres", ctypes.c_int),
        ("nocc_a", ctypes.c_int),
        ("nvir_a", ctypes.c_int),
        ("nocc_b", ctypes.c_int),
        ("nvir_b", ctypes.c_int),
        ("e_gs", ctypes.c_double),
        ("exc_ha", ctypes.POINTER(ctypes.c_double)),
        ("osc", ctypes.POINTER(ctypes.c_double)),
        ("trans_dip", ctypes.POINTER(ctypes.c_double)),
        ("mult", ctypes.POINTER(ctypes.c_int)),
        ("x", ctypes.POINTER(ctypes.c_double)),
        ("y", ctypes.POINTER(ctypes.c_double)),
    ]


def _bind_td_parity() -> Any:
    lib = require_lib_gdft()
    if not getattr(lib, "_gdft_td_parity_bound", False):
        lib.gdft_td_contract_multipole.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.gdft_td_contract_multipole.restype = ctypes.c_int
        lib.gdft_td_osc_strength.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.gdft_td_osc_strength.restype = ctypes.c_int
        lib._gdft_td_parity_bound = True
    return lib


def _bind_td_xy() -> Any:
    lib = require_lib_gdft()
    if not getattr(lib, "_gdft_td_xy_bound", False):
        lib.gdft_exec_td_xy.argtypes = [
            ctypes.POINTER(ffi.gdft_mol_spec),
            ctypes.POINTER(ffi.gdft_scf_cfg),
            ctypes.POINTER(ffi.gdft_mf_res),
            ctypes.POINTER(ffi.gdft_td_cfg),
            ctypes.c_int,
            ctypes.POINTER(_TdXyRes),
            ctypes.POINTER(ffi.gdft_diag),
        ]
        lib.gdft_exec_td_xy.restype = ctypes.c_int
        lib.gdft_td_xy_res_free.argtypes = [ctypes.POINTER(_TdXyRes)]
        lib.gdft_td_xy_res_free.restype = None
        lib._gdft_td_xy_bound = True
    return lib


class _ConvergedArray(np.ndarray):
    """Boolean 1D ``ndarray`` of per-state convergence flags supporting scalar truthiness."""

    def __new__(cls, values: Any) -> Self:
        return np.asarray(values, dtype=np.bool_).view(cls)

    def __bool__(self) -> bool:
        return bool(self.size > 0 and np.all(np.asarray(self)))


def _charge_center(mol: Mole) -> np.ndarray:
    """Return the nuclear charge center in Bohr matching PySCF ``_charge_center``."""
    charges = mol.atom_charges().astype(np.float64)
    coords = mol.atom_coords()
    return (charges @ coords) / float(np.sum(charges))


class _TDBase:
    _is_tda: bool = False

    def __init__(
        self,
        mf: _SCFBase,
        *,
        nstates: int = 3,
        singlet: bool = True,
        triplet: bool = False,
        frozen: int = 0,
        conv_tol: float = 0.0,
        max_cycle: int = 0,
        noneq_solv: bool = True,
        ris: bool = False,
    ) -> None:
        self._scf = mf
        self.mol = mf.mol
        self.nstates = int(nstates)
        self.singlet = bool(singlet)
        self.triplet = bool(triplet)
        self.frozen = int(frozen)
        self.conv_tol = float(conv_tol)
        self.max_cycle = int(max_cycle)
        self.noneq_solv = bool(noneq_solv)
        self.with_ris = bool(ris)

        self.e: np.ndarray = np.empty(0, dtype=np.float64)
        self.e_tot: np.ndarray = np.empty(0, dtype=np.float64)
        self.e_gs: float = 0.0
        self.osc: np.ndarray = np.empty(0, dtype=np.float64)
        self.trans_dip: np.ndarray = np.empty((0, 3), dtype=np.float64)
        self.mult: np.ndarray = np.empty(0, dtype=np.int32)
        self.xy: list[Any] = []
        self.converged: np.ndarray = _ConvergedArray([])

    def RIS(self, enabled: bool = True) -> _TDBase:
        """Enable or disable explicit TDDFT-ris semi-empirical RI screening on a cloned TD solver."""
        return type(self)(
            self._scf,
            nstates=self.nstates,
            singlet=self.singlet,
            triplet=self.triplet,
            frozen=self.frozen,
            conv_tol=self.conv_tol,
            max_cycle=self.max_cycle,
            noneq_solv=self.noneq_solv,
            ris=bool(enabled),
        )

    ris = RIS

    def apply_job_config(self, job: ffi.gdft_job) -> None:
        """Populate explicit TDDFT-ris flag onto a C ``gdft_job`` struct.

        Args:
            job: Initialized ``gdft_job`` structure updated in place.
        """
        job.td_ris = 1 if self.with_ris else 0

    def kernel(self, nstates: int | None = None, x0: Any = None) -> tuple[np.ndarray, list[Any]]:
        r"""Solve linear-response excited states and return ``(excitation_energies_ha, xy)``.

        Populates ``self.xy`` as a PySCF-compatible list of ``(X, Y)`` transition amplitudes
        normalized so that :math:`\sum (X^2 - Y^2) = 0.5` for restricted references (``1.0``
        for unrestricted references), with :math:`Y = 0` for TDA.
        """
        if nstates is not None:
            self.nstates = int(nstates)
        self._scf.validate()
        spec, _k1 = self.mol._c_spec()
        scfg, _k2 = self._scf._c_cfg()
        tcfg = ffi.gdft_td_cfg()
        tcfg.tda = 1 if self._is_tda else 0
        tcfg.nstates = int(self.nstates)
        if self.singlet and self.triplet:
            tcfg.mult = ffi.GDFT_BOTH
        elif self.triplet or not self.singlet:
            tcfg.mult = ffi.GDFT_TRIPLET
        else:
            tcfg.mult = ffi.GDFT_SINGLET
        tcfg.frozen = int(self.frozen)
        tcfg.conv_tol = float(self.conv_tol)
        tcfg.max_cycle = int(self.max_cycle)
        tcfg.noneq_solv = 1 if self.noneq_solv else 0

        mf_ptr = ctypes.byref(self._scf._c_res) if self._scf._c_res is not None else None
        out = _TdXyRes()
        diag = ffi.gdft_diag()
        lib = _bind_td_xy()
        rc = lib.gdft_exec_td_xy(
            ctypes.byref(spec),
            ctypes.byref(scfg),
            mf_ptr,
            ctypes.byref(tcfg),
            1 if self.with_ris else 0,
            ctypes.byref(out),
            ctypes.byref(diag),
        )
        try:
            check_rc(rc, diag)
            self.e_gs = float(out.e_gs)
            n = int(out.nstates)
            self.converged = _ConvergedArray(np.full(n, bool(out.converged), dtype=np.bool_))
            self.e = copy_double_ptr(out.exc_ha, (n,)) if n > 0 else np.empty(0, dtype=np.float64)
            assert self.e is not None
            self.e_tot = self.e_gs + self.e
            self.osc = copy_double_ptr(out.osc, (n,)) if n > 0 else np.empty(0, dtype=np.float64)
            self.trans_dip = copy_double_ptr(out.trans_dip, (n, 3)) if n > 0 else np.empty((0, 3), dtype=np.float64)
            self.mult = copy_int_ptr(out.mult, (n,)) if n > 0 else np.empty(0, dtype=np.int32)
            no_a, nv_a = int(out.nocc_a), int(out.nvir_a)
            no_b, nv_b = int(out.nocc_b), int(out.nvir_b)
            dim_a, dim_b = no_a * nv_a, no_b * nv_b
            dim = dim_a + dim_b
            if n > 0 and dim > 0 and out.x and out.y:
                x_all = copy_double_ptr(out.x, (n, dim))
                y_all = copy_double_ptr(out.y, (n, dim))
                assert x_all is not None and y_all is not None
                if int(out.unres):
                    self.xy = [
                        (
                            (x_all[s, :dim_a].reshape(no_a, nv_a).copy(), x_all[s, dim_a:].reshape(no_b, nv_b).copy()),
                            (y_all[s, :dim_a].reshape(no_a, nv_a).copy(), y_all[s, dim_a:].reshape(no_b, nv_b).copy()),
                        )
                        for s in range(n)
                    ]
                else:
                    self.xy = [
                        (x_all[s].reshape(no_a, nv_a).copy(), y_all[s].reshape(no_a, nv_a).copy()) for s in range(n)
                    ]
            else:
                self.xy = []
        finally:
            lib.gdft_td_xy_res_free(ctypes.byref(out))
        return self.e, self.xy

    def __repr__(self) -> str:
        return f"<gdft.tdscf.{type(self).__name__} nstates={self.nstates} converged={self.converged}>"

    def run(self, *args: Any, **kwargs: Any) -> _TDBase:
        """Execute ``kernel()`` and return ``self`` for method chaining."""
        self.kernel(*args, **kwargs)
        return self

    def _contract_multipole(self, ints: np.ndarray, *, hermi: bool = True, xy: Any = None) -> np.ndarray:
        """Contract AO-basis spin-independent multipole integrals with ``(X, Y)`` transition amplitudes."""
        xy_list = self.xy if xy is None else xy
        nstates = len(xy_list)
        pol_shape = ints.shape[:-2]
        nao = int(ints.shape[-1])
        if nstates == 0:
            return np.empty((0,) + pol_shape, dtype=np.float64)
        if self._scf.mo_coeff is None or self._scf.mo_occ is None:
            raise GDFTValidationError("Underlying SCF has not been run yet", code=ffi.GDFT_ERR_STATE, field="mf")
        mo_c = self._scf.mo_coeff
        mo_o = self._scf.mo_occ
        ints_2d = np.ascontiguousarray(ints.reshape(-1, nao, nao), dtype=np.float64)
        ncomp = int(ints_2d.shape[0])
        lib = _bind_td_parity()
        bl = get_blas_ptr(self.mol)
        c_hermi = 1 if hermi else 0
        dbl_p = ctypes.POINTER(ctypes.c_double)

        def _call_c(
            orbo: np.ndarray, orbv: np.ndarray, x_arr: np.ndarray, y_arr: np.ndarray | None, scale: float
        ) -> np.ndarray:
            co = np.ascontiguousarray(orbo, dtype=np.float64)
            cv = np.ascontiguousarray(orbv, dtype=np.float64)
            xa = np.ascontiguousarray(x_arr, dtype=np.float64)
            ya = np.ascontiguousarray(y_arr, dtype=np.float64) if y_arr is not None else None
            out = np.empty((nstates, ncomp), dtype=np.float64)
            rc = lib.gdft_td_contract_multipole(
                nao,
                int(co.shape[1]),
                int(cv.shape[1]),
                ncomp,
                nstates,
                c_hermi,
                float(scale),
                ints_2d.ctypes.data_as(dbl_p),
                co.ctypes.data_as(dbl_p),
                cv.ctypes.data_as(dbl_p),
                xa.ctypes.data_as(dbl_p),
                ya.ctypes.data_as(dbl_p) if ya is not None else ctypes.cast(0, dbl_p),
                bl,
                out.ctypes.data_as(dbl_p),
            )
            check_rc(rc, "gdft_td_contract_multipole")
            return out

        if isinstance(xy_list[0][0], tuple):
            orbo_a = mo_c[0][:, mo_o[0] > 0]
            orbv_a = mo_c[0][:, mo_o[0] == 0]
            orbo_b = mo_c[1][:, mo_o[1] > 0]
            orbv_b = mo_c[1][:, mo_o[1] == 0]
            no_a = int(xy_list[0][0][0].shape[0])
            no_b = int(xy_list[0][0][1].shape[0])
            if no_a < orbo_a.shape[1]:
                orbo_a = orbo_a[:, orbo_a.shape[1] - no_a :]
            if no_b < orbo_b.shape[1]:
                orbo_b = orbo_b[:, orbo_b.shape[1] - no_b :]
            has_y = isinstance(xy_list[0][1], tuple) and isinstance(xy_list[0][1][0], np.ndarray)
            xa = np.stack([x[0] for x, _y in xy_list], axis=0)
            xb = np.stack([x[1] for x, _y in xy_list], axis=0)
            ya = np.stack([y[0] for _x, y in xy_list], axis=0) if has_y else None
            yb = np.stack([y[1] for _x, y in xy_list], axis=0) if has_y else None
            pol = _call_c(orbo_a, orbv_a, xa, ya, 1.0) + _call_c(orbo_b, orbv_b, xb, yb, 1.0)
            return pol.reshape((nstates,) + pol_shape)
        if not self.singlet:
            return np.zeros((nstates,) + pol_shape, dtype=np.float64)
        orbo = mo_c[:, mo_o > 0]
        orbv = mo_c[:, mo_o == 0]
        no = int(xy_list[0][0].shape[0])
        if no < orbo.shape[1]:
            orbo = orbo[:, orbo.shape[1] - no :]
        has_y = isinstance(xy_list[0][1], np.ndarray)
        x_arr = np.stack([x for x, _y in xy_list], axis=0)
        y_arr = np.stack([y for _x, y in xy_list], axis=0) if has_y else None
        pol = _call_c(orbo, orbv, x_arr, y_arr, 2.0)
        return pol.reshape((nstates,) + pol_shape)

    def transition_dipole(self, xy: Any = None) -> np.ndarray:
        r"""Return electric transition dipole vectors in the length gauge (atomic units, shape ``(nstates, 3)``)."""
        if xy is None and self.trans_dip.size > 0:
            return self.trans_dip.copy()
        orig = _charge_center(self.mol)
        r_int = self.mol.intor("int1e_r")
        s_int = self.mol.intor("int1e_ovlp")
        ints = r_int - orig[:, None, None] * s_int[None, :, :]
        return self._contract_multipole(ints, hermi=True, xy=xy)

    def transition_velocity_dipole(self, xy: Any = None) -> np.ndarray:
        r"""Return imaginary part of electric transition dipole moments in the velocity gauge (atomic units, shape ``(nstates, 3)``)."""
        ints_p = self.mol.intor("int1e_ipovlp")
        return -self._contract_multipole(ints_p, hermi=False, xy=xy)

    def transition_magnetic_dipole(self, xy: Any = None) -> np.ndarray:
        r"""Return imaginary part of magnetic transition dipole moments about the nuclear charge center (atomic units, shape ``(nstates, 3)``)."""
        orig = _charge_center(self.mol)
        rxp = self.mol.intor("int1e_rxp")
        ip = self.mol.intor("int1e_ipovlp")
        oxp = np.stack(
            [
                orig[1] * ip[2] - orig[2] * ip[1],
                orig[2] * ip[0] - orig[0] * ip[2],
                orig[0] * ip[1] - orig[1] * ip[0],
            ],
            axis=0,
        )
        return -self._contract_multipole(rxp + oxp, hermi=False, xy=xy)

    def transition_quadrupole(self, xy: Any = None) -> np.ndarray:
        r"""Return electric transition quadrupole tensors in the length gauge about the nuclear charge center (atomic units, shape ``(nstates, 3, 3)``)."""
        nao = int(self.mol.nao)
        orig = _charge_center(self.mol)
        rr = self.mol.intor("int1e_rr").reshape(3, 3, nao, nao)
        r_int = self.mol.intor("int1e_r").reshape(3, nao, nao)
        s_int = self.mol.intor("int1e_ovlp")
        rr_shifted = (
            rr
            - orig[:, None, None, None] * r_int[None, :, :, :]
            - orig[None, :, None, None] * r_int[:, None, :, :]
            + np.outer(orig, orig)[:, :, None, None] * s_int[None, None, :, :]
        )
        return self._contract_multipole(rr_shifted, hermi=True, xy=xy)

    def oscillator_strength(
        self,
        e: Any = None,
        xy: Any = None,
        gauge: str = "length",
        order: int = 0,
    ) -> np.ndarray:
        r"""Return dimensionless oscillator strengths in the length or velocity gauge.

        In the length gauge :math:`f_n = \frac{2}{3} \omega_n |\boldsymbol{\mu}_n|^2`;
        in the velocity gauge :math:`f_n = \frac{2}{3} \omega_n^{-1} |\mathbf{p}_n|^2`.
        """
        g = gauge.strip().lower()
        if e is None and xy is None and g == "length" and order == 0 and self.osc.size > 0:
            return self.osc.copy()
        e_arr = np.ascontiguousarray(self.e if e is None else e, dtype=np.float64)
        nstates = int(e_arr.shape[0])
        lib = _bind_td_parity()
        dbl_p = ctypes.POINTER(ctypes.c_double)
        f_out = np.empty(nstates, dtype=np.float64)
        if g == "length":
            tdip = np.ascontiguousarray(self.transition_dipole(xy=xy), dtype=np.float64)
            rc = lib.gdft_td_osc_strength(
                nstates,
                0,
                0,
                e_arr.ctypes.data_as(dbl_p),
                tdip.ctypes.data_as(dbl_p),
                ctypes.cast(0, dbl_p),
                f_out.ctypes.data_as(dbl_p),
            )
            check_rc(rc, "gdft_td_osc_strength")
            return f_out
        if g == "velocity":
            tdip = np.ascontiguousarray(self.transition_velocity_dipole(xy=xy), dtype=np.float64)
            m_dip = (
                np.ascontiguousarray(0.5 * self.transition_magnetic_dipole(xy=xy), dtype=np.float64)
                if order > 0
                else None
            )
            rc = lib.gdft_td_osc_strength(
                nstates,
                1,
                int(order),
                e_arr.ctypes.data_as(dbl_p),
                tdip.ctypes.data_as(dbl_p),
                m_dip.ctypes.data_as(dbl_p) if m_dip is not None else ctypes.cast(0, dbl_p),
                f_out.ctypes.data_as(dbl_p),
            )
            check_rc(rc, "gdft_td_osc_strength")
            return f_out
        raise GDFTValidationError(
            f"unknown oscillator strength gauge '{gauge}'", code=ffi.GDFT_ERR_PARAM, field="gauge"
        )

    def analyze(self, verbose: int | None = None) -> _TDBase:
        r"""Analyze excited states (energies, oscillator strengths, dominant :math:`i \to a` amplitudes) and return ``self``."""
        del verbose
        if self.e.size == 0 and self.nstates > 0:
            self.kernel()
        e_ev = self.e * HARTREE_TO_EV
        f_osc = self.oscillator_strength()
        summary: list[dict[str, Any]] = []
        for s_idx in range(len(self.e)):
            dom: list[tuple[int, int, float]] = []
            if s_idx < len(self.xy):
                x_amp = self.xy[s_idx][0]
                if isinstance(x_amp, tuple):
                    for spin_arr in x_amp:
                        occ_i, vir_a = np.where(np.abs(spin_arr) > 0.1)
                        for oi, va in zip(occ_i, vir_a, strict=True):
                            dom.append((int(oi), int(va), float(spin_arr[oi, va])))
                else:
                    occ_i, vir_a = np.where(np.abs(x_amp) > 0.1)
                    for oi, va in zip(occ_i, vir_a, strict=True):
                        dom.append((int(oi), int(va), float(x_amp[oi, va])))
            summary.append(
                {
                    "state": s_idx + 1,
                    "e_ha": float(self.e[s_idx]),
                    "e_ev": float(e_ev[s_idx]),
                    "f_osc": float(f_osc[s_idx]),
                    "transitions": dom,
                }
            )
        self._analysis = summary
        return self

    def get_nto(
        self,
        state: int = 1,
        threshold: float = 0.3,
    ) -> tuple[np.ndarray | tuple[np.ndarray, np.ndarray], np.ndarray | tuple[np.ndarray, np.ndarray]]:
        r"""Compute Natural Transition Orbitals (NTOs) for an excited state via SVD of :math:`X`.

        Follows the PySCF/Martin convention: the excitation amplitude matrix :math:`X_{ia}` is
        normalized to unit Frobenius norm and decomposed as :math:`X = O \sqrt{\lambda} V^T`,
        returning eigenvalues :math:`\lambda` (weights summing to 1) and AO-basis NTO coefficients
        ``[C_occ @ O, C_vir @ V]`` in atomic units.

        Args:
            state: 1-based excited state index (``state=1`` is the lowest excited state; negative
                indices count from the end).
            threshold: Retained for PySCF signature compatibility.

        Returns:
            Tuple ``(weights, nto_coeff)`` where ``weights`` has shape ``(min(nocc, nvir),)`` and
            ``nto_coeff`` has shape ``(nao, nocc_act + nvir)`` for restricted references, or pairs
            ``((weights_a, weights_b), (nto_a, nto_b))`` for unrestricted references.
        """
        del threshold
        if not self.xy:
            raise GDFTValidationError(
                "td.xy is empty; call kernel() before get_nto()",
                code=ffi.GDFT_ERR_STATE,
                field="xy",
            )
        if state == 0:
            state_id = 0
        elif state < 0:
            state_id = state
        else:
            state_id = state - 1
        if state_id < -len(self.xy) or state_id >= len(self.xy):
            raise GDFTValidationError(
                f"state={state} out of range for {len(self.xy)} solved states",
                code=ffi.GDFT_ERR_PARAM,
                field="state",
            )
        if self._scf.mo_coeff is None or self._scf.mo_occ is None:
            raise GDFTValidationError(
                "Reference SCF orbitals are unavailable; run SCF before get_nto()",
                code=ffi.GDFT_ERR_STATE,
                field="mo_coeff",
            )

        lib = require_lib_gdft()
        bl = None

        def _nto_spin(
            t_arr: np.ndarray, mo_arr: np.ndarray, occ_arr: np.ndarray, scl: float
        ) -> tuple[np.ndarray, np.ndarray]:
            t_c = np.ascontiguousarray(t_arr, dtype=np.float64)
            mo_c = np.ascontiguousarray(mo_arr, dtype=np.float64)
            nao, nmo = int(mo_c.shape[0]), int(mo_c.shape[1])
            nocc_tot = int(np.sum(np.asarray(occ_arr, dtype=np.float64) > 0.5))
            occ0 = int(self.frozen)
            nocc_act = int(t_c.shape[0])
            nvir = int(t_c.shape[1])
            weights = np.zeros(min(nocc_act, nvir), dtype=np.float64)
            nto_coeff = np.zeros((nao, nocc_act + nvir), dtype=np.float64)
            rc = int(
                lib.gdft_td_nto(
                    bl,
                    nao,
                    nmo,
                    occ0,
                    nocc_act,
                    nocc_tot,
                    nvir,
                    scl,
                    t_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if t_c.size > 0 else None,
                    mo_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    weights.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if weights.size > 0 else None,
                    nto_coeff.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                )
            )
            check_rc(rc)
            return weights, nto_coeff

        x_state = self.xy[state_id][0]
        if isinstance(x_state, tuple):
            xa = np.ascontiguousarray(x_state[0], dtype=np.float64)
            xb = np.ascontiguousarray(x_state[1], dtype=np.float64)
            norm = math.sqrt(float(np.dot(xa.ravel(), xa.ravel()) + np.dot(xb.ravel(), xb.ravel())))
            scl = 1.0 / norm if norm > 0.0 else 0.0
            wa, ca = _nto_spin(xa, self._scf.mo_coeff[0], self._scf.mo_occ[0], scl)
            wb, cb = _nto_spin(xb, self._scf.mo_coeff[1], self._scf.mo_occ[1], scl)
            return (wa, wb), (ca, cb)

        return _nto_spin(np.asarray(x_state, dtype=np.float64), self._scf.mo_coeff, self._scf.mo_occ, 0.0)

    def apply(self, cls: Any, *args: Any, **kwargs: Any) -> Any:
        """Instantiate a downstream method ``cls`` bound to this excited-state object."""
        return cls(self, *args, **kwargs)

    def nuc_grad_method(self, *args: Any, state: int = 1, **kwargs: Any) -> Any:
        """Return an analytic nuclear gradient driver for 1-based excited state ``state``."""
        del args, kwargs
        from . import grad

        class _TDGradients(grad.Gradients):
            @property
            def state(self) -> int:
                """Return the 1-based excited-state root index."""
                return self.root

            @state.setter
            def state(self, value: int) -> None:
                """Set the 1-based excited-state root index."""
                self.root = int(value)

        return _TDGradients(self._scf, root=int(state), root_tda=self._is_tda, td_noneq=self.noneq_solv)

    Gradients = nuc_grad_method

    def Hessian(self, state: int = 1, *, temp_k: float = 298.15, press_atm: float = 1.0) -> Any:
        """Return an analytic Hessian driver associated with the underlying SCF object."""
        del state
        from . import hessian

        return hessian.Hessian(self._scf, temp_k=temp_k, press_atm=press_atm)

    def as_scanner(self) -> Any:
        """Return a callable geometry scanner returning excitation energies in Hartree."""

        def _scanner(mol_or_geom: Mole | Any) -> np.ndarray:
            m = mol_or_geom if isinstance(mol_or_geom, Mole) else self.mol.set_geom_(mol_or_geom, inplace=False)
            mf_clone = self._scf._clone_cfg()
            mf_clone.mol = m
            td_obj = type(self)(
                mf_clone,
                nstates=self.nstates,
                singlet=self.singlet,
                triplet=self.triplet,
                frozen=self.frozen,
                conv_tol=self.conv_tol,
                max_cycle=self.max_cycle,
                noneq_solv=self.noneq_solv,
                ris=self.with_ris,
            )
            td_obj.kernel()
            self.e_gs = td_obj.e_gs
            self.e = td_obj.e
            self.e_tot = td_obj.e_tot
            self.osc = td_obj.osc
            self.trans_dip = td_obj.trans_dip
            self.mult = td_obj.mult
            self.xy = td_obj.xy
            self.converged = td_obj.converged
            return td_obj.e_tot

        return _scanner


class TDA(_TDBase):
    """Tamm-Dancoff approximation (TDA) excited-state driver backed by C11 ``gdft_exec_td``."""

    _is_tda = True


class TDHF(_TDBase):
    """Full time-dependent Hartree-Fock (TDHF/RPA) excited-state driver backed by C11 ``gdft_exec_td``."""

    _is_tda = False


class TDDFT(_TDBase):
    """Full time-dependent DFT (TDDFT) excited-state driver backed by C11 ``gdft_exec_td``."""

    _is_tda = False


CIS = TDA
RPA = TDDFT
dRPA = TDDFT
dTDA = TDA

rhf = SimpleNamespace(TDA=TDA, TDHF=TDHF, CIS=CIS, RPA=RPA)
uhf = SimpleNamespace(TDA=TDA, TDHF=TDHF, CIS=CIS, RPA=RPA)
rks = SimpleNamespace(TDA=TDA, TDDFT=TDDFT, dRPA=dRPA, dTDA=dTDA)
uks = SimpleNamespace(TDA=TDA, TDDFT=TDDFT, dRPA=dRPA, dTDA=dTDA)


_C_DBL_P = ctypes.POINTER(ctypes.c_double)
_C_INT_P = ctypes.POINTER(ctypes.c_int)


_Adc2Cfg = ffi.gdft_adc2_cfg


_SOC_MODES = {"bp1e": 0, "zeff": 1, "somf": 2}


def _bind_adc_soc() -> Any:
    lib = require_lib_gdft()
    if not getattr(lib, "_gdft_adc_soc_bound", False):
        lib.gdft_adc2_df.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            _C_DBL_P,
            _C_DBL_P,
            _C_DBL_P,
            _C_DBL_P,
            _C_DBL_P,
            _C_DBL_P,
            ctypes.POINTER(_Adc2Cfg),
            _C_DBL_P,
            _C_DBL_P,
            _C_DBL_P,
            _C_DBL_P,
            _C_DBL_P,
            _C_INT_P,
        ]
        lib.gdft_adc2_df.restype = ctypes.c_int

        lib.gdft_soc_ao_ints.argtypes = [
            ctypes.POINTER(ffi.gdft_job),
            _C_DBL_P,
            ctypes.c_int,
            ctypes.c_int64,
            _C_DBL_P,
        ]
        lib.gdft_soc_ao_ints.restype = ctypes.c_int

        lib.gdft_soc_st.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.c_int,
            _C_DBL_P,
            _C_DBL_P,
            _C_DBL_P,
            _C_DBL_P,
            _C_DBL_P,
            _C_DBL_P,
            _C_DBL_P,
            _C_DBL_P,
            _C_DBL_P,
            _C_DBL_P,
        ]
        lib.gdft_soc_st.restype = ctypes.c_int

        lib.gdft_td_xy_run.argtypes = [
            ctypes.POINTER(ffi.gdft_job),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            _C_DBL_P,
            _C_DBL_P,
            _C_DBL_P,
            _C_DBL_P,
            _C_INT_P,
        ]
        lib.gdft_td_xy_run.restype = ctypes.c_int
        lib._gdft_adc_soc_bound = True
    return lib


def _lookup_p1vxp1(cart: bool) -> int:
    from ._intor import lookup_cint_symbol

    return lookup_cint_symbol("int2e_p1vxp1_cart" if cart else "int2e_p1vxp1_sph")


class ADC2:
    """Matrix-free density-fitted strict EE-ADC(2) solver backed by C11 gdft_adc2_df."""

    def __init__(
        self,
        mf: _SCFBase,
        *,
        nstates: int = 3,
        singlet: bool = True,
        triplet: bool = False,
        frozen: int = 0,
        conv_tol: float = 1e-6,
        max_cycle: int = 80,
        max_macro: int = 12,
        auxbasis: str | None = None,
    ) -> None:
        if not isinstance(mf, _SCFBase):
            raise GDFTValidationError("mf must be a gdft SCF/DFT object", code=ffi.GDFT_ERR_NULL, field="mf")
        self._scf = mf
        self.mol = mf.mol
        self.nstates = int(nstates)
        self.singlet = bool(singlet)
        self.triplet = bool(triplet)
        self.frozen = int(frozen)
        self.conv_tol = float(conv_tol)
        self.max_cycle = int(max_cycle)
        self.max_macro = int(max_macro)
        self.auxbasis = auxbasis

        self.converged: bool = False
        self.e_gs: float = 0.0
        self.e: np.ndarray | None = None
        self.e_tot: np.ndarray | None = None
        self.xy: np.ndarray | None = None
        self.osc: np.ndarray = np.empty(0, dtype=np.float64)
        self.trans_dip: np.ndarray = np.empty((0, 3), dtype=np.float64)
        self.r2_norm: np.ndarray = np.empty(0, dtype=np.float64)
        self.mult: np.ndarray = np.empty(0, dtype=np.int32)

    def kernel(self, nroots: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Compute DF-ADC(2) excitation energies (Hartree) and normalized singles amplitudes."""
        from ._intor import _init_c_job, build_df_factors

        if nroots is not None:
            self.nstates = int(nroots)
        if not self._scf.converged or self._scf.mo_coeff is None or self._scf.mo_energy is None:
            self._scf.kernel()
        assert self._scf.mo_coeff is not None and self._scf.mo_energy is not None

        c_mo = np.ascontiguousarray(self._scf.mo_coeff, dtype=np.float64)
        eps = np.ascontiguousarray(self._scf.mo_energy, dtype=np.float64)
        if c_mo.ndim != 2:
            raise GDFTValidationError(
                "ADC2 currently supports closed-shell RHF references", code=ffi.GDFT_ERR_STATE, field="mf"
            )

        nao, nmo = c_mo.shape
        nocc = self.mol.nelectron // 2
        nvirt = nmo - nocc
        if self.frozen < 0 or self.frozen >= nocc or nvirt <= 0:
            raise GDFTValidationError("invalid active space for ADC2", code=ffi.GDFT_ERR_STATE, field="frozen")
        o_act = nocc - self.frozen
        dim = o_act * nvirt
        ns = min(self.nstates, dim)
        is_trip = 1 if (self.triplet or not self.singlet) else 0

        aux = self.auxbasis if self.auxbasis is not None else self._scf.auxbasis
        facs = np.ascontiguousarray(build_df_factors(self.mol, auxbasis=aux), dtype=np.float64)
        naux = int(facs.shape[0])
        c_occ = np.ascontiguousarray(c_mo[:, :nocc], dtype=np.float64)
        c_virt = np.ascontiguousarray(c_mo[:, nocc:], dtype=np.float64)
        eps_occ = np.ascontiguousarray(eps[:nocc], dtype=np.float64)
        eps_virt = np.ascontiguousarray(eps[nocc:], dtype=np.float64)
        dip_ao = np.ascontiguousarray(self.mol.intor("int1e_r"), dtype=np.float64)

        job, _keep_j, _keep_b, _keep_a = _init_c_job(self.mol)
        lib = _bind_adc_soc()
        cfg = _Adc2Cfg(
            nstates=ns,
            triplet=is_trip,
            frozen=self.frozen,
            max_cycle=self.max_cycle,
            max_macro=self.max_macro,
            conv_tol=self.conv_tol,
        )
        exc = np.zeros(ns, dtype=np.float64)
        amps = np.zeros((ns, o_act, nvirt), dtype=np.float64)
        osc = np.zeros(ns, dtype=np.float64)
        tdip = np.zeros((ns, 3), dtype=np.float64)
        r2n = np.zeros(ns, dtype=np.float64)
        conv = ctypes.c_int(0)
        from .scf import _resolve_nthreads

        nth = max(_resolve_nthreads(getattr(self._scf, "nthreads", 0)), 1)
        rc = lib.gdft_adc2_df(
            ctypes.cast(job.bl, ctypes.c_void_p),
            naux,
            nao,
            nocc,
            nvirt,
            nth,
            facs.ctypes.data_as(_C_DBL_P),
            c_occ.ctypes.data_as(_C_DBL_P),
            c_virt.ctypes.data_as(_C_DBL_P),
            eps_occ.ctypes.data_as(_C_DBL_P),
            eps_virt.ctypes.data_as(_C_DBL_P),
            dip_ao.ctypes.data_as(_C_DBL_P),
            ctypes.byref(cfg),
            exc.ctypes.data_as(_C_DBL_P),
            amps.ctypes.data_as(_C_DBL_P),
            osc.ctypes.data_as(_C_DBL_P),
            tdip.ctypes.data_as(_C_DBL_P),
            r2n.ctypes.data_as(_C_DBL_P),
            ctypes.byref(conv),
        )
        if rc != 0:
            raise GDFTValidationError(f"gdft_adc2_df failed with rc={rc}", code=rc, field="adc2")

        self.converged = bool(conv.value)
        self.e_gs = float(self._scf.e_tot)
        self.e = exc
        self.e_tot = self.e_gs + exc
        self.xy = amps
        self.osc = osc
        self.trans_dip = tdip
        self.r2_norm = r2n
        self.mult = np.full(ns, 3 if is_trip else 1, dtype=np.int32)
        return self.e, self.xy

    def run(self, *args: Any, **kwargs: Any) -> ADC2:
        """Run the DF-ADC(2) solver and return self."""
        self.kernel(*args, **kwargs)
        return self

    def oscillator_strength(self) -> np.ndarray:
        """Return 1st-order dimensionless oscillator strengths for converged roots."""
        return self.osc.copy()

    def transition_dipole(self) -> np.ndarray:
        """Return 1st-order transition dipole moments in atomic units, shape `(nstates, 3)`."""
        return self.trans_dip.copy()


def soc_ao_ints(mf: _SCFBase, *, mode: str = "somf") -> np.ndarray:
    """Compute AO-basis Breit-Pauli, Koseki Zeff, or SOMF-1X spin-orbit integrals (3, nao, nao) in Hartree."""
    from ._intor import _init_c_job

    key = mode.lower()
    if key not in _SOC_MODES:
        raise GDFTValidationError(f"unknown SOC mode '{mode}'", code=ffi.GDFT_ERR_STATE, field="mode")
    if key == "somf" and (not mf.converged or mf.mo_coeff is None):
        mf.kernel()
    mol = mf.mol
    job, _kj, _kb, _ka = _init_c_job(mol)
    nao = int(mol.nao)
    h_so = np.zeros((3, nao, nao), dtype=np.float64)
    dm = np.ascontiguousarray(mf.make_rdm1(), dtype=np.float64) if key == "somf" else None
    dm_p = dm.ctypes.data_as(_C_DBL_P) if dm is not None else ctypes.cast(0, _C_DBL_P)
    fn_p1 = _lookup_p1vxp1(bool(mol.cart)) if key == "somf" else 0
    lib = _bind_adc_soc()
    rc = lib.gdft_soc_ao_ints(ctypes.byref(job), dm_p, _SOC_MODES[key], fn_p1, h_so.ctypes.data_as(_C_DBL_P))
    if rc != 0:
        raise GDFTValidationError(f"gdft_soc_ao_ints failed with rc={rc}", code=rc, field="soc")
    return h_so


def td_xy(
    mf: _SCFBase,
    *,
    nstates: int = 3,
    triplet: bool = False,
    tda: bool = True,
    frozen: int = 0,
    conv_tol: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray]:
    """Solve closed-shell TDA or RPA/TDDFT roots in C11 and return (energies_ha, X, Y, mo_coeff)."""
    from ._intor import _init_c_job

    if not mf.converged or mf.mo_coeff is None:
        mf.kernel()
    mol = mf.mol
    from .scf import _resolve_nthreads

    job, _kj, _kb, _ka = _init_c_job(mol)
    try:
        job.nthreads = max(_resolve_nthreads(getattr(mf, "nthreads", 0)), 1)
        tol = conv_tol
        if tol is None:
            mf_td_conv = float(getattr(mf, "td_conv", 0.0) or 0.0)
            if mf_td_conv > 0.0:
                tol = mf_td_conv
            else:
                mf_conv_tol = float(getattr(mf, "conv_tol", 0.0) or 0.0)
                if mf_conv_tol > 0.0:
                    tol = mf_conv_tol
        if tol is not None and float(tol) > 0.0:
            job.td_tol = float(tol)
            job.td_conv = float(tol)
        nocc = mol.nelectron // 2
        nmo = int(mf.mo_coeff.shape[1]) if mf.mo_coeff is not None else int(mol.nao)
        o_act = nocc - int(frozen)
        nvirt = nmo - nocc
        ns = min(int(nstates), o_act * nvirt)
        exc = np.zeros(ns, dtype=np.float64)
        x_arr = np.zeros((ns, o_act, nvirt), dtype=np.float64)
        y_arr = None if tda else np.zeros((ns, o_act, nvirt), dtype=np.float64)
        c_mo_out = np.zeros((int(mol.nao), nmo), dtype=np.float64)
        n_out = ctypes.c_int(0)
        lib = _bind_adc_soc()
        rc = lib.gdft_td_xy_run(
            ctypes.byref(job),
            ns,
            1 if triplet else 0,
            0 if tda else 1,
            int(frozen),
            exc.ctypes.data_as(_C_DBL_P),
            x_arr.ctypes.data_as(_C_DBL_P),
            y_arr.ctypes.data_as(_C_DBL_P) if y_arr is not None else ctypes.cast(0, _C_DBL_P),
            c_mo_out.ctypes.data_as(_C_DBL_P),
            ctypes.byref(n_out),
        )
        if rc != 0:
            raise GDFTValidationError(f"gdft_td_xy_run failed with rc={rc}", code=rc, field="td_xy")
    finally:
        _kb.gdft_func_close(_kj)
    k = int(n_out.value)
    return exc[:k], x_arr[:k], (y_arr[:k] if y_arr is not None else None), c_mo_out


def soc_matrix(
    mf: _SCFBase,
    singlet_td: Any = None,
    triplet_td: Any = None,
    *,
    mode: str = "somf",
    include_s0: bool = True,
    nstates: int = 3,
    tda: bool = True,
    frozen: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Compute complex :math:`\langle S_i | H_{\mathrm{SO}} | T_j(m_s) \rangle` (:math:`m_s = -1, 0, +1`) in Ha and RMS SOC in :math:`\mathrm{cm}^{-1}`."""
    from ._intor import _init_c_job

    if not mf.converged or mf.mo_coeff is None:
        mf.kernel()
    assert mf.mo_coeff is not None
    c_mo = np.ascontiguousarray(mf.mo_coeff, dtype=np.float64)
    nao, nmo = c_mo.shape
    nocc = mf.mol.nelectron // 2
    nvirt = nmo - nocc

    def _extract_xy(obj: Any, is_trip: bool) -> tuple[np.ndarray, np.ndarray | None, int, np.ndarray | None]:
        if obj is None:
            _, x, y, c_out = td_xy(mf, nstates=nstates, triplet=is_trip, tda=tda, frozen=frozen)
            return x, y, int(frozen), c_out
        if isinstance(obj, ADC2):
            if obj.xy is None:
                obj.kernel()
            assert obj.xy is not None
            return np.ascontiguousarray(obj.xy, dtype=np.float64), None, int(obj.frozen), None
        if isinstance(obj, tuple) and len(obj) == 2:
            x = np.ascontiguousarray(obj[0], dtype=np.float64)
            y = np.ascontiguousarray(obj[1], dtype=np.float64) if obj[1] is not None else None
            return x, y, int(frozen), None
        x = np.ascontiguousarray(obj, dtype=np.float64)
        return x, None, int(frozen), None

    def _align_mo_xy(
        x: np.ndarray,
        y: np.ndarray | None,
        c_src: np.ndarray,
        c_dst: np.ndarray,
        ovlp: np.ndarray,
        frz: int,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        u_o = c_dst[:, frz:nocc].T @ ovlp @ c_src[:, frz:nocc]
        u_v = c_dst[:, nocc:].T @ ovlp @ c_src[:, nocc:]
        x_3d = x.reshape(-1, nocc - frz, nvirt)
        x_rot = np.ascontiguousarray(np.matmul(np.matmul(u_o, x_3d), u_v.T), dtype=np.float64)
        y_rot = None
        if y is not None:
            y_3d = y.reshape(-1, nocc - frz, nvirt)
            y_rot = np.ascontiguousarray(np.matmul(np.matmul(u_o, y_3d), u_v.T), dtype=np.float64)
        return x_rot, y_rot

    x_s, y_s, frz_s, c_s = _extract_xy(singlet_td, False)
    x_t, y_t, frz_t, c_t = _extract_xy(triplet_td, True)
    if frz_s != frz_t:
        raise GDFTValidationError(
            "singlet and triplet frozen core counts must match", code=ffi.GDFT_ERR_STATE, field="frozen"
        )
    if c_s is not None and c_t is not None:
        c_mo = c_s
        ovlp = np.ascontiguousarray(mf.mol.intor("int1e_ovlp"), dtype=np.float64)
        x_t, y_t = _align_mo_xy(x_t, y_t, c_t, c_s, ovlp, frz_t)
    elif c_s is not None:
        ovlp = np.ascontiguousarray(mf.mol.intor("int1e_ovlp"), dtype=np.float64)
        x_s, y_s = _align_mo_xy(x_s, y_s, c_s, c_mo, ovlp, frz_s)
    elif c_t is not None:
        ovlp = np.ascontiguousarray(mf.mol.intor("int1e_ovlp"), dtype=np.float64)
        x_t, y_t = _align_mo_xy(x_t, y_t, c_t, c_mo, ovlp, frz_t)
    o_act = nocc - frz_s
    x_s = np.ascontiguousarray(x_s.reshape(-1, o_act * nvirt), dtype=np.float64)
    x_t = np.ascontiguousarray(x_t.reshape(-1, o_act * nvirt), dtype=np.float64)
    y_s = np.ascontiguousarray(y_s.reshape(-1, o_act * nvirt), dtype=np.float64) if y_s is not None else None
    y_t = np.ascontiguousarray(y_t.reshape(-1, o_act * nvirt), dtype=np.float64) if y_t is not None else None

    h_so = soc_ao_ints(mf, mode=mode)
    c_occ = np.ascontiguousarray(c_mo[:, frz_s:nocc], dtype=np.float64)
    c_virt = np.ascontiguousarray(c_mo[:, nocc:], dtype=np.float64)
    n_sing = int(x_s.shape[0])
    n_trip = int(x_t.shape[0])
    n_rows = n_sing + (1 if include_s0 else 0)
    soc_re = np.zeros((n_rows, n_trip, 3), dtype=np.float64)
    soc_im = np.zeros((n_rows, n_trip, 3), dtype=np.float64)
    soc_rms = np.zeros((n_rows, n_trip), dtype=np.float64)

    from .scf import _resolve_nthreads

    job, _kj, _kb, _ka = _init_c_job(mf.mol)
    nth = max(_resolve_nthreads(getattr(mf, "nthreads", 0)), 1)
    lib = _bind_adc_soc()
    rc = lib.gdft_soc_st(
        ctypes.cast(job.bl, ctypes.c_void_p),
        nao,
        o_act,
        nvirt,
        n_sing,
        n_trip,
        1 if include_s0 else 0,
        nth,
        c_occ.ctypes.data_as(_C_DBL_P),
        c_virt.ctypes.data_as(_C_DBL_P),
        h_so.ctypes.data_as(_C_DBL_P),
        x_s.ctypes.data_as(_C_DBL_P) if n_sing > 0 else ctypes.cast(0, _C_DBL_P),
        y_s.ctypes.data_as(_C_DBL_P) if y_s is not None else ctypes.cast(0, _C_DBL_P),
        x_t.ctypes.data_as(_C_DBL_P),
        y_t.ctypes.data_as(_C_DBL_P) if y_t is not None else ctypes.cast(0, _C_DBL_P),
        soc_re.ctypes.data_as(_C_DBL_P),
        soc_im.ctypes.data_as(_C_DBL_P),
        soc_rms.ctypes.data_as(_C_DBL_P),
    )
    if rc != 0:
        raise GDFTValidationError(f"gdft_soc_st failed with rc={rc}", code=rc, field="soc")
    return soc_re + 1j * soc_im, soc_rms


ADC = ADC2
SOC = soc_matrix


@dataclass
class VibronicConfig:
    """Configuration for time-dependent Franck-Condon / Herzberg-Teller vibronic spectra (``gdft_vibronic_cfg``)."""

    nmodes: int = 0
    spec_type: int = 0
    n_fft: int = 4096
    nthreads: int = 0
    use_ht: bool = False
    temp_k: float = 300.0
    e_00: float = 0.0
    gamma_hwhm: float = 2e-4
    sigma_gauss: float = 0.0
    dt: float = 0.0
    K_shift: np.ndarray | None = None

    def to_c(
        self,
        *,
        w_init: Any = None,
        w_final: Any = None,
        J_dusch: Any = None,
        mu_0: Any = None,
        m_0: Any = None,
        dmu_dq: Any = None,
    ) -> tuple[ffi.gdft_vibronic_cfg, list[np.ndarray]]:
        """Convert to a C11 ``gdft_vibronic_cfg`` structure and keep-alive buffer list."""
        keep: list[np.ndarray] = []
        c = ffi.gdft_vibronic_cfg()
        c.nmodes = int(self.nmodes)
        c.spec_type = int(self.spec_type)
        c.n_fft = int(self.n_fft)
        c.nthreads = int(self.nthreads)
        c.use_ht = int(bool(self.use_ht))
        c.temp_k = float(self.temp_k)
        c.e_00 = float(self.e_00)
        c.gamma_hwhm = float(self.gamma_hwhm)
        c.sigma_gauss = float(self.sigma_gauss)
        c.dt = float(self.dt)
        for name, val in (
            ("w_init", w_init),
            ("w_final", w_final),
            ("J_dusch", J_dusch),
            ("K_shift", self.K_shift),
            ("dmu_dq", dmu_dq),
        ):
            if val is not None:
                arr = np.ascontiguousarray(val, dtype=np.float64)
                keep.append(arr)
                setattr(c, name, arr.ctypes.data_as(_C_DBL_P))
        if mu_0 is not None:
            for i in range(3):
                c.mu_0[i] = float(mu_0[i])
        if m_0 is not None:
            for i in range(3):
                c.m_0[i] = float(m_0[i])
        return c, keep


@dataclass
class CVSConfig:
    """Configuration for Core-Valence Separated TDDFT XAS / RIXS (``gdft_cvs_cfg``)."""

    core_lo: int = 0
    core_hi: int = 0
    atom_idx: int = -1
    shell_l: int = 0
    nstates: int = 5
    paired: bool = False
    triplet: bool = False
    use_rel_shift: bool = False
    n_rixs_out: int = 0
    rixs_w_in: float = 0.0
    rixs_w_min: float = 0.0
    rixs_w_max: float = 0.0
    rixs_gamma: float = 0.005

    def to_c(self) -> ffi.gdft_cvs_cfg:
        """Convert to a C11 ``gdft_cvs_cfg`` structure."""
        c = ffi.gdft_cvs_cfg()
        c.core_lo = int(self.core_lo)
        c.core_hi = int(self.core_hi)
        c.atom_idx = int(self.atom_idx)
        c.shell_l = int(self.shell_l)
        c.nstates = int(self.nstates)
        c.paired = int(bool(self.paired))
        c.triplet = int(bool(self.triplet))
        c.use_rel_shift = int(bool(self.use_rel_shift))
        c.n_rixs_out = int(self.n_rixs_out)
        c.rixs_w_in = float(self.rixs_w_in)
        c.rixs_w_min = float(self.rixs_w_min)
        c.rixs_w_max = float(self.rixs_w_max)
        c.rixs_gamma = float(self.rixs_gamma)
        return c


@dataclass
class DavidsonConfig:
    """Configuration for block-Davidson Hermitian eigensolver (``gdft_dav_cfg``)."""

    nroots: int = 1
    ntrack: int = 1
    maxsub: int = 64
    maxit: int = 100
    tol: float = 1e-6
    precond_flr: float = 1e-4
    orth_tol: float = 1e-12
    probe_tol: float = 0.0
    use_max_norm: bool = False
    nthreads: int = 0

    def to_c(self) -> ffi.gdft_dav_cfg:
        """Convert to a C11 ``gdft_dav_cfg`` structure."""
        c = ffi.gdft_dav_cfg()
        c.nroots = int(self.nroots)
        c.ntrack = int(self.ntrack)
        c.maxsub = int(self.maxsub)
        c.maxit = int(self.maxit)
        c.tol = float(self.tol)
        c.precond_flr = float(self.precond_flr)
        c.orth_tol = float(self.orth_tol)
        c.probe_tol = float(self.probe_tol)
        c.use_max_norm = int(bool(self.use_max_norm))
        c.nthreads = int(self.nthreads)
        return c


@dataclass
class BPCGConfig:
    """Configuration for block Preconditioned Conjugate Gradient solver (``gdft_bpcg_cfg``)."""

    maxit: int = 100
    tol: float = 1e-8
    denom_flr: float = 1e-30
    use_max_norm: bool = False
    rel_tol: bool = True
    nthreads: int = 0

    def to_c(self) -> ffi.gdft_bpcg_cfg:
        """Convert to a C11 ``gdft_bpcg_cfg`` structure."""
        c = ffi.gdft_bpcg_cfg()
        c.maxit = int(self.maxit)
        c.tol = float(self.tol)
        c.denom_flr = float(self.denom_flr)
        c.use_max_norm = int(bool(self.use_max_norm))
        c.rel_tol = int(bool(self.rel_tol))
        c.nthreads = int(self.nthreads)
        return c


__all__ = [
    "ADC",
    "ADC2",
    "CIS",
    "RPA",
    "SOC",
    "TDA",
    "TDDFT",
    "TDHF",
    "BPCGConfig",
    "CVSConfig",
    "DavidsonConfig",
    "VibronicConfig",
    "dRPA",
    "dTDA",
    "rhf",
    "rks",
    "soc_ao_ints",
    "soc_matrix",
    "td_xy",
    "uhf",
    "uks",
]
