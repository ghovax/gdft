r"""Analytic nuclear Hessians, harmonic vibrational analysis, and thermochemistry mirroring pyscf.hessian.

All nuclear Hessians are returned in atomic units (:math:`\mathrm{Hartree}/\mathrm{bohr}^2`); harmonic vibrational frequencies are returned in :math:`\mathrm{cm}^{-1}` and thermochemical energies in Hartree.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np

from . import _ffi as ffi
from ._bridge import (
    copy_double_ptr,
    require_lib_gdft,
)
from ._intor import get_blas_ptr
from ._units import AMU_ME as _AMU_TO_AU
from ._units import AU_KELVIN as _AU_KELVIN
from ._units import BOHR as _BOHR_ANG
from ._units import HARTREE_CM as CM_PER_HARTREE
from ._units import HARTREE_J as _HARTREE_TO_J
from ._units import bohr_value as _bohr_value
from ._units import is_pint_quantity as _is_pint_quantity
from ._units import kelvin_value as _kelvin_value
from .errors import GDFTValidationError, check_rc
from .gto import Mole
from .scf import _SCFBase

_KB_AU = 1.0 / _AU_KELVIN
_BOHR_TO_M = _BOHR_ANG * 1e-10
_AMU_TO_KG = 1.66053906660e-27
_PLANCK_SI = 6.62607015e-34
_KB_SI = 1.380649e-23
_HZ_PER_HARTREE = _HARTREE_TO_J / _PLANCK_SI
_DYNE_PER_AU = (_HARTREE_TO_J / (_BOHR_TO_M * _BOHR_TO_M)) * 1e-2  # mDyne / Angstrom
_GHZ_PER_AU_ROT = _HZ_PER_HARTREE * 1e-9


def _atm_value(val: Any) -> float:
    """Convert a scalar or duck-typed ``pint.Quantity`` pressure into float64 atm."""
    if _is_pint_quantity(val):
        return float(val.to("atm").magnitude)
    return float(val)


def _pascal_value(val: Any) -> float:
    """Convert a scalar or duck-typed ``pint.Quantity`` pressure into float64 Pa."""
    if _is_pint_quantity(val):
        return float(val.to("pascal").magnitude)
    return float(val)


class Hessian:
    """Analytic nuclear Hessian and harmonic frequency solver backed by C11 gdft_exec_hess."""

    def __init__(
        self,
        base: _SCFBase,
        *,
        temp_k: Any = 298.15,
        press_atm: Any = 1.0,
        cphf_maxit: int = 0,
        cphf_tol: float = 0.0,
    ) -> None:
        self.base = base
        self.mol = base.mol
        self.temp_k = _kelvin_value(temp_k)
        self.press_atm = _atm_value(press_atm)
        self.cphf_maxit = int(cphf_maxit)
        self.cphf_tol = float(cphf_tol)

        self.converged: bool = False
        self.e_tot: float = 0.0
        self.zpe: float = 0.0
        self.e_thermal: float = 0.0
        self.h_thermal: float = 0.0
        self.g_thermal: float = 0.0
        self.s_tot: float = 0.0
        self.nimag: int = 0
        self.grad: np.ndarray | None = None
        self.hess_2d: np.ndarray | None = None
        self.de: np.ndarray | None = None  # PySCF shape (natm, natm, 3, 3)
        self.dipd: np.ndarray | None = None
        self.polar: np.ndarray | None = None
        self.freq_cm: np.ndarray | None = None
        self.ir_int: np.ndarray | None = None
        self.modes: np.ndarray | None = None

    def __repr__(self) -> str:
        nmode = len(self.freq_cm) if self.freq_cm is not None else 0
        return f"<gdft.hessian.Hessian natm={self.mol.natm} nmode={nmode} converged={self.converged}>"

    def kernel(self) -> np.ndarray:
        r"""Compute and return the analytic nuclear Hessian ``(natm, natm, 3, 3)`` in :math:`\mathrm{Hartree}/\mathrm{bohr}^2`."""
        self.base.validate()
        spec, _k1 = self.mol._c_spec()
        scfg, _k2 = self.base._c_cfg()
        hcfg = ffi.gdft_hess_cfg()
        hcfg.temp_k = self.temp_k
        hcfg.press_atm = self.press_atm
        hcfg.cphf_maxit = int(self.cphf_maxit)
        hcfg.cphf_tol = float(self.cphf_tol)
        mf_ptr = ctypes.byref(self.base._c_res) if self.base._c_res is not None else None
        out = ffi.gdft_hess_res()
        diag = ffi.gdft_diag()
        rc = require_lib_gdft().gdft_exec_hess(
            ctypes.byref(spec),
            ctypes.byref(scfg),
            mf_ptr,
            ctypes.byref(hcfg),
            ctypes.byref(out),
            ctypes.byref(diag),
        )
        try:
            check_rc(rc, diag)
            natm = int(out.natm)
            self.converged = bool(out.converged)
            self.e_tot = float(out.e_tot)
            self.zpe = float(out.zpe)
            self.nimag = int(out.nimag)
            self.e_thermal = float(out.e_thermal)
            self.h_thermal = float(out.h_thermal)
            self.g_thermal = float(out.g_thermal)
            self.s_tot = float(out.s_tot)
            self.polar = np.array([out.polar[i] for i in range(9)], dtype=np.float64).reshape(3, 3)
            self.grad = copy_double_ptr(out.grad, (natm, 3))
            self.hess_2d = copy_double_ptr(out.hess, (3 * natm, 3 * natm))
            self.dipd = copy_double_ptr(out.dipd, (3 * natm, 3))
            self.freq_cm = copy_double_ptr(out.freq_cm, (out.nmode,)) if out.nmode > 0 else np.empty(0)
            self.ir_int = copy_double_ptr(out.ir_int, (out.nmode,)) if out.nmode > 0 else np.empty(0)
            self.modes = copy_double_ptr(out.modes, (out.nmode, 3 * natm)) if out.nmode > 0 else np.empty((0, 3 * natm))
            assert self.hess_2d is not None
            # Convert (3*natm, 3*natm) -> PySCF (natm, natm, 3, 3)
            self.de = self.hess_2d.reshape(natm, 3, natm, 3).transpose(0, 2, 1, 3).copy()
        finally:
            require_lib_gdft().gdft_hess_res_free(ctypes.byref(out))
        assert self.de is not None
        return self.de

    def run(self) -> Hessian:
        """Execute ``kernel()`` and return ``self`` for method chaining."""
        self.kernel()
        return self

    def apply(self, cls: Any, *args: Any, **kwargs: Any) -> Any:
        """Instantiate and return ``cls(self, *args, **kwargs)`` following the PySCF convention."""
        return cls(self, *args, **kwargs)

    def as_scanner(self) -> Any:
        r"""Return a callable scanner mapping a ``Mole`` or coordinates to the nuclear Hessian in :math:`\mathrm{Hartree}/\mathrm{bohr}^2`."""

        def _scanner(mol_or_geom: Mole | Any) -> np.ndarray:
            m = mol_or_geom if isinstance(mol_or_geom, Mole) else self.mol.set_geom_(mol_or_geom, inplace=False)
            b = self.base._clone_cfg()
            b.mol = m
            h = Hessian(b, temp_k=self.temp_k, press_atm=self.press_atm)
            return h.kernel()

        return _scanner


def _rotation_const(
    mass: np.ndarray,
    atom_coords: Any,
    unit: str = "GHz",
) -> np.ndarray:
    """Compute principal rotational constants from atomic masses (amu) and coordinates (bohr or ``pint.Quantity``)."""
    m = np.ascontiguousarray(mass, dtype=np.float64).reshape(-1)
    xyz = np.ascontiguousarray(_bohr_value(atom_coords, 1.0), dtype=np.float64).reshape(-1, 3)
    if m.size == 0 or float(np.sum(m)) <= 0.0:
        return np.zeros(3, dtype=np.float64)
    lib = require_lib_gdft()
    bl = ctypes.cast(lib.gdft_default_blas(), ctypes.c_void_p)
    moments = np.zeros(3, dtype=np.float64)
    axes = np.zeros((3, 3), dtype=np.float64)
    rc = int(
        lib.gdft_inertia(
            bl,
            int(m.size),
            m.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            xyz.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            moments.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            axes.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
    )
    if rc != 0:
        return np.zeros(3, dtype=np.float64)
    # Convert amu * bohr^2 to rotational constant B = h / (8 * pi^2 * I)
    # 1 amu * bohr^2 in kg * m^2: AMU_KG * BOHR_M^2
    amu_kg = 1.66053906660e-27
    bohr_m = 5.29177210903e-11
    h_planck = 6.62607015e-34
    c_light = 299792458.0
    i_si = moments * (amu_kg * bohr_m * bohr_m)
    u = unit.strip().lower()
    with np.errstate(divide="ignore", invalid="ignore"):
        if u == "ghz":
            fac = h_planck / (8.0 * np.pi * np.pi) * 1e-9
            rot = np.where(i_si > 1e-50, fac / i_si, np.inf)
        elif u in ("cm-1", "cm^-1", "wavenumber"):
            fac = h_planck / (8.0 * np.pi * np.pi * c_light * 100.0)
            rot = np.where(i_si > 1e-50, fac / i_si, np.inf)
        elif u in ("au", "hartree", "eh"):
            # B in Hartree = 1 / (2 * I_au) where I_au = moments * AMU_ME
            i_au = moments * 1822.888486209
            rot = np.where(i_au > 1e-12, 0.5 / i_au, np.inf)
        else:
            raise GDFTValidationError(
                f"unsupported rotation_const unit '{unit}'", code=ffi.GDFT_ERR_PARAM, field="unit"
            )
    return np.ascontiguousarray(rot, dtype=np.float64)


def _harmonic_analysis(
    mol_or_hess: Mole | Hessian,
    hess: np.ndarray | None = None,
    *,
    exclude_trans: bool = True,
    exclude_rot: bool = True,
    imaginary_freq: bool = True,
    mass: np.ndarray | None = None,
) -> dict[str, Any]:
    """Harmonic vibrational analysis matching pyscf.hessian.thermo.harmonic_analysis.

    Accepts either a converged gdft.hessian.Hessian instance or PySCF's (mol, hess) pair.
    """
    if isinstance(mol_or_hess, Hessian) and hess is None:
        freq_cm = mol_or_hess.freq_cm if mol_or_hess.freq_cm is not None else np.empty(0, dtype=np.float64)
        freq_au = freq_cm / CM_PER_HARTREE
        natm = mol_or_hess.mol.natm
        modes_3d = (
            mol_or_hess.modes.reshape(-1, natm, 3)
            if (mol_or_hess.modes is not None and mol_or_hess.modes.size > 0)
            else np.empty((0, natm, 3), dtype=np.float64)
        )
        return {
            "freq_error": np.int64(0),
            "freq_au": freq_au,
            "freq_wavenumber": freq_cm,
            "norm_mode": modes_3d,
            "ir_intensity": mol_or_hess.ir_int,
            "zpe": mol_or_hess.zpe,
            "nimag": mol_or_hess.nimag,
        }

    if not isinstance(mol_or_hess, Mole) or hess is None:
        raise GDFTValidationError(
            "harmonic_analysis expects (mol, hess) or a Hessian instance",
            code=ffi.GDFT_ERR_PARAM,
            field="hess",
        )

    mol = mol_or_hess
    mol._ensure_built()
    natm = mol.natm
    ncoord = 3 * natm
    h_arr = np.asarray(hess, dtype=np.float64)
    if h_arr.shape == (natm, natm, 3, 3):
        h2d = h_arr.transpose(0, 2, 1, 3).reshape(ncoord, ncoord)
    elif h_arr.shape == (ncoord, ncoord):
        h2d = h_arr
    else:
        raise GDFTValidationError(
            f"unexpected Hessian shape {h_arr.shape} for natm={natm}",
            code=ffi.GDFT_ERR_PARAM,
            field="hess",
        )
    h2d = np.ascontiguousarray(h2d, dtype=np.float64)
    masses = np.ascontiguousarray(
        (mol.atom_mass_list() if mass is None else np.asarray(mass, dtype=np.float64)), dtype=np.float64
    )
    masses_au = np.ascontiguousarray(masses * _AMU_TO_AU, dtype=np.float64)
    xyz = np.ascontiguousarray(mol.atom_coords(unit="Bohr"), dtype=np.float64)
    lib = require_lib_gdft()
    bl = get_blas_ptr(mol)
    basis = np.zeros((6, ncoord), dtype=np.float64)
    nrigid = 0
    if exclude_trans or exclude_rot:
        rank = ctypes.c_int64(0)
        rc_rig = int(
            lib.gdft_rigid_modes(
                bl,
                natm,
                masses.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                xyz.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                1e-8,
                basis.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.byref(rank),
            )
        )
        nrigid = int(rank.value) if rc_rig == 0 else 0

    nmodes = max(0, ncoord - nrigid)
    wnums = np.zeros(nmodes, dtype=np.float64)
    modes_flat = np.zeros((nmodes, ncoord), dtype=np.float64)
    zpe_c = ctypes.c_double(0.0)
    rc_harm = int(
        lib.gdft_harm(
            bl,
            natm,
            masses_au.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            h2d.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            basis.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if nrigid > 0 else None,
            nrigid,
            None,
            1.0,
            1.0,
            0.0,
            wnums.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if nmodes > 0 else None,
            modes_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if nmodes > 0 else None,
            ctypes.byref(zpe_c),
            None,
        )
    )
    if rc_harm != 0:
        raise GDFTValidationError(f"gdft_harm failed with status {rc_harm}", code=ffi.GDFT_ERR_RUNTIME, field="hess")

    evals = np.where(wnums >= 0.0, wnums * wnums, -(wnums * wnums))
    if imaginary_freq:
        freq_au = np.where(wnums >= 0.0, wnums, 1j * np.abs(wnums))
        if not np.any(wnums < 0.0):
            freq_au = freq_au.real
    else:
        freq_au = wnums

    freq_cm = freq_au * CM_PER_HARTREE
    norm_mode = modes_flat.reshape(nmodes, natm, 3)
    reduced_mass = np.sum(masses[None, :, None] * (norm_mode * norm_mode), axis=(1, 2))
    force_const_au = evals * (reduced_mass * _AMU_TO_AU)
    force_const_dyne = force_const_au * _DYNE_PER_AU
    vib_temp = np.real(freq_au) / _KB_AU

    return {
        "freq_error": np.int64(0),
        "freq_au": freq_au,
        "freq_wavenumber": freq_cm,
        "norm_mode": norm_mode,
        "reduced_mass": reduced_mass,
        "vib_temperature": vib_temp,
        "force_const_au": force_const_au,
        "force_const_dyne": force_const_dyne,
    }


def _thermo_dict(
    model: Hessian | _SCFBase,
    freq_au: np.ndarray | None = None,
    temperature: Any = 298.15,
    pressure: Any = 101325.0,
    qrrho: bool = False,
    qrrho_enthalpy: bool = False,
    qrrho_freq0: float = 100.0,
    qrrho_bav: float | None = None,
) -> dict[str, tuple[Any, str]]:
    del qrrho, qrrho_enthalpy, qrrho_freq0, qrrho_bav
    """Ideal-gas RRHO thermochemistry matching pyscf.hessian.thermo.thermo.

    Accepts either a converged gdft.hessian.Hessian or PySCF's (mf, freq_au, temperature, pressure).
    """
    if isinstance(model, Hessian) and freq_au is None:
        return {
            "temperature": (model.temp_k, "K"),
            "pressure": (model.press_atm * 101325.0, "Pa"),
            "E0": (model.e_tot, "Eh"),
            "ZPE": (model.zpe, "Eh"),
            "E_0K": (model.e_tot + model.zpe, "Eh"),
            "E_tot": (model.e_tot + model.e_thermal, "Eh"),
            "H_tot": (model.e_tot + model.h_thermal, "Eh"),
            "G_tot": (model.e_tot + model.g_thermal, "Eh"),
            "S_tot": (model.s_tot, "Eh/K"),
        }

    mol = model.mol
    mol._ensure_built()
    t_k = _kelvin_value(temperature)
    p_pa = _pascal_value(pressure)
    e0 = float(model.e_tot)
    kt = _KB_AU * t_k

    # Electronic contribution
    mult = int(mol.spin) + 1
    s_elec = _KB_AU * float(np.log(mult)) if mult > 1 else 0.0
    e_elec = e0
    h_elec = e0
    g_elec = e0 - t_k * s_elec

    # Translational contribution (ideal gas Sackur-Tetrode)
    masses = np.ascontiguousarray(mol.atom_mass_list(), dtype=np.float64)
    tot_mass_kg = float(np.sum(masses)) * _AMU_TO_KG
    q_trans = ((2.0 * np.pi * tot_mass_kg * _KB_SI * t_k / (_PLANCK_SI * _PLANCK_SI)) ** 1.5) * (_KB_SI * t_k / p_pa)
    s_trans = _KB_AU * (float(np.log(q_trans)) + 2.5)
    cv_trans = 1.5 * _KB_AU
    cp_trans = 2.5 * _KB_AU
    e_trans = 1.5 * kt
    h_trans = 2.5 * kt
    g_trans = h_trans - t_k * s_trans

    # Rotational contribution via C11 gdft_inertia + gdft_rot_terms
    xyz = np.ascontiguousarray(mol.atom_coords(unit="Bohr"), dtype=np.float64)
    bl = get_blas_ptr(mol)
    lib = require_lib_gdft()
    moments_amu = np.zeros(3, dtype=np.float64)
    axes_tmp = np.zeros((3, 3), dtype=np.float64)
    lib.gdft_inertia(
        bl,
        mol.natm,
        masses.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        xyz.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        moments_amu.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        axes_tmp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    inertia_au = moments_amu * _AMU_TO_AU
    safe_inertia = np.where(inertia_au > 1e-8, inertia_au, 1.0)
    rot_const_ghz = np.where(inertia_au > 1e-8, _GHZ_PER_AU_ROT / (4.0 * np.pi * safe_inertia), 0.0)
    rot_const_ghz = np.sort(rot_const_ghz)[::-1]

    sym_num = 1
    e_rot_c = ctypes.c_double(0.0)
    s_rot_c = ctypes.c_double(0.0)
    lib.gdft_rot_terms(
        bl,
        mol.natm,
        masses.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        xyz.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        t_k,
        sym_num,
        1e-6,
        ctypes.byref(e_rot_c),
        ctypes.byref(s_rot_c),
    )
    n_rot = int(np.sum(inertia_au > 1e-6))
    if n_rot <= 0:
        e_rot = h_rot = s_rot = cv_rot = cp_rot = 0.0
    elif n_rot == 2:
        e_rot = h_rot = float(e_rot_c.value)
        s_rot = float(s_rot_c.value)
        cv_rot = cp_rot = _KB_AU
    else:
        e_rot = h_rot = float(e_rot_c.value)
        s_rot = float(s_rot_c.value)
        cv_rot = cp_rot = 1.5 * _KB_AU
    g_rot = h_rot - t_k * s_rot

    # Vibrational contribution via C11 gdft_vib_terms
    f_arr = np.asarray(freq_au if freq_au is not None else np.empty(0), dtype=np.complex128)
    real_mask = (np.abs(f_arr.imag) < 1e-10) & (f_arr.real > 0.0)
    pos_au = np.ascontiguousarray(f_arr.real[real_mask], dtype=np.float64)
    pos_cm = np.ascontiguousarray(pos_au * CM_PER_HARTREE, dtype=np.float64)
    zpe = 0.5 * float(np.sum(pos_au))

    e_vib_c = ctypes.c_double(0.0)
    s_vib_c = ctypes.c_double(0.0)
    if len(pos_cm) > 0:
        require_lib_gdft().gdft_vib_terms(
            len(pos_cm),
            pos_cm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            t_k,
            0.0,
            1.0 / CM_PER_HARTREE,
            _HZ_PER_HARTREE,
            ctypes.byref(e_vib_c),
            ctypes.byref(s_vib_c),
        )
    e_vib = float(e_vib_c.value)
    h_vib = e_vib
    s_vib = float(s_vib_c.value)
    g_vib = h_vib - t_k * s_vib

    # Heat capacity Cv_vib = sum_i kB * x^2 * exp(x) / (exp(x) - 1)^2
    if len(pos_au) > 0 and t_k > 0.0:
        x = pos_au / kt
        valid = x < 500.0
        xv = x[valid]
        ex = np.exp(xv)
        cv_vib = float(_KB_AU * np.sum((xv * xv * ex) / ((ex - 1.0) ** 2)))
    else:
        cv_vib = 0.0
    cp_vib = cv_vib

    s_tot = s_elec + s_trans + s_rot + s_vib
    cv_tot = cv_trans + cv_rot + cv_vib
    cp_tot = cp_trans + cp_rot + cp_vib
    e_0k = e0 + zpe
    e_tot = e0 + e_trans + e_rot + e_vib
    h_tot = e0 + h_trans + h_rot + h_vib
    g_tot = h_tot - t_k * s_tot

    return {
        "temperature": (t_k, "K"),
        "pressure": (p_pa, "Pa"),
        "E0": (e0, "Eh"),
        "S_elec": (s_elec, "Eh/K"),
        "Cv_elec": (0.0, "Eh/K"),
        "Cp_elec": (0.0, "Eh/K"),
        "E_elec": (e_elec, "Eh"),
        "H_elec": (h_elec, "Eh"),
        "S_trans": (s_trans, "Eh/K"),
        "Cv_trans": (cv_trans, "Eh/K"),
        "Cp_trans": (cp_trans, "Eh/K"),
        "E_trans": (e_trans, "Eh"),
        "H_trans": (h_trans, "Eh"),
        "rot_const": (rot_const_ghz, "GHz"),
        "sym_number": (sym_num, ""),
        "S_rot": (s_rot, "Eh/K"),
        "Cv_rot": (cv_rot, "Eh/K"),
        "Cp_rot": (cp_rot, "Eh/K"),
        "E_rot": (e_rot, "Eh"),
        "H_rot": (h_rot, "Eh"),
        "ZPE": (zpe, "Eh"),
        "S_vib": (s_vib, "Eh/K"),
        "Cv_vib": (cv_vib, "Eh/K"),
        "Cp_vib": (cp_vib, "Eh/K"),
        "E_vib": (e_vib, "Eh"),
        "H_vib": (h_vib, "Eh"),
        "G_elec": (g_elec, "Eh"),
        "G_trans": (g_trans, "Eh"),
        "G_rot": (g_rot, "Eh"),
        "G_vib": (g_vib, "Eh"),
        "S_tot": (s_tot, "Eh/K"),
        "Cv_tot": (cv_tot, "Eh/K"),
        "Cp_tot": (cp_tot, "Eh/K"),
        "E_0K": (e_0k, "Eh"),
        "E_tot": (e_tot, "Eh"),
        "H_tot": (h_tot, "Eh"),
        "G_tot": (g_tot, "Eh"),
    }


def _dump_normal_mode(mol: Mole, results: dict[str, Any]) -> str:
    """Format harmonic vibrational frequencies and reduced masses as a string (mirrors pyscf.hessian.thermo.dump_normal_mode)."""
    del mol
    freqs = np.asarray(results.get("freq_wavenumber", []), dtype=np.float64)
    rmass = np.asarray(results.get("reduced_mass", np.ones_like(freqs)), dtype=np.float64)
    lines = ["Mode   Freq (cm^-1)   Reduced Mass (amu)"]
    for idx, (fr, rm) in enumerate(zip(freqs, rmass)):
        lines.append(f"{idx + 1:4d}   {float(fr):12.4f}   {float(rm):12.4f}")
    return "\n".join(lines)


def _dump_thermo(mol: Mole, results: dict[str, Any]) -> str:
    """Format thermochemistry summary dictionary as a string (mirrors pyscf.hessian.thermo.dump_thermo)."""
    del mol
    lines = ["Thermochemistry Summary"]
    for key in ("temperature", "pressure", "E0", "ZPE", "E_tot", "H_tot", "S_tot", "G_tot"):
        if key in results:
            val, unit = results[key]
            if isinstance(val, (int, float, np.floating)):
                lines.append(f"  {key:12s}: {float(val):16.8f} {unit}")
    return "\n".join(lines)


thermo = SimpleNamespace(
    rotation_const=_rotation_const,
    harmonic_analysis=_harmonic_analysis,
    thermo=_thermo_dict,
    dump_normal_mode=_dump_normal_mode,
    dump_thermo=_dump_thermo,
)

RHF = Hessian
UHF = Hessian
RKS = Hessian
UKS = Hessian

rhf = SimpleNamespace(Hessian=Hessian)
uhf = SimpleNamespace(Hessian=Hessian)
rks = SimpleNamespace(Hessian=Hessian)
uks = SimpleNamespace(Hessian=Hessian)
mp2 = SimpleNamespace(Hessian=lambda mp_obj: Hessian(mp_obj._scf if hasattr(mp_obj, "_scf") else mp_obj))
ccsd = SimpleNamespace(Hessian=lambda cc_obj: Hessian(cc_obj._scf if hasattr(cc_obj, "_scf") else cc_obj))
tdscf = SimpleNamespace(Hessian=lambda td_obj: Hessian(td_obj._scf if hasattr(td_obj, "_scf") else td_obj))


@dataclass
class ModeTrackConfig:
    """Configuration for Davidson mode-tracking vibrational analysis (``gdft_mode_track_cfg``)."""

    max_iter: int = 20
    track_lowest: bool = True
    res_tol: float = 1e-6
    fd_step: float = 1e-4
    use_analytic_hv: bool = True

    def to_c(self) -> ffi.gdft_mode_track_cfg:
        """Convert to a C11 ``gdft_mode_track_cfg`` structure."""
        c = ffi.gdft_mode_track_cfg()
        c.max_iter = int(self.max_iter)
        c.track_lowest = int(bool(self.track_lowest))
        c.res_tol = float(self.res_tol)
        c.fd_step = float(self.fd_step)
        c.use_analytic_hv = int(bool(self.use_analytic_hv))
        return c


@dataclass
class HutchPPConfig:
    """Configuration for stochastic Hutch++ zero-point energy estimation (``gdft_hutchpp_cfg``)."""

    n_sketch: int = 12
    n_probes: int = 12
    lanczos_steps: int = 14
    rng_seed: int = 0
    fd_step: float = 1e-4

    def to_c(self) -> ffi.gdft_hutchpp_cfg:
        """Convert to a C11 ``gdft_hutchpp_cfg`` structure."""
        c = ffi.gdft_hutchpp_cfg()
        c.n_sketch = int(self.n_sketch)
        c.n_probes = int(self.n_probes)
        c.lanczos_steps = int(self.lanczos_steps)
        c.rng_seed = int(self.rng_seed)
        c.fd_step = float(self.fd_step)
        return c


@dataclass
class TTVibConfig:
    """Configuration for Tensor-Train vibrational CI / vDMRG solver (``gdft_tt_vib_cfg``)."""

    d_modal: int = 8
    max_rank: int = 16
    n_sweeps: int = 4
    n_states: int = 1
    target_cm: float = 0.0

    def to_c(self) -> ffi.gdft_tt_vib_cfg:
        """Convert to a C11 ``gdft_tt_vib_cfg`` structure."""
        c = ffi.gdft_tt_vib_cfg()
        c.d_modal = int(self.d_modal)
        c.max_rank = int(self.max_rank)
        c.n_sweeps = int(self.n_sweeps)
        c.n_states = int(self.n_states)
        c.target_cm = float(self.target_cm)
        return c


__all__ = [
    "RHF",
    "RKS",
    "UHF",
    "UKS",
    "Hessian",
    "HutchPPConfig",
    "ModeTrackConfig",
    "TTVibConfig",
    "ccsd",
    "mp2",
    "rhf",
    "rks",
    "tdscf",
    "thermo",
    "uhf",
    "uks",
]
