r"""Native C11 float64 GIPAW solid-state NMR chemical shielding tensors, periodic
Ewald EFG/NQR tensors, periodic RPA EELS spectra, and X-ray/neutron scattering
structure factors S(Q) and reduced pair distribution functions :math:`G(r)`.

All GIPAW NMR/EFG tensors, EELS loss functions, and scattering factors use atomic units (Hartree, bohr, :math:`\mathrm{bohr}^{-1}`, :math:`\mathrm{bohr}^{-3}`) unless physical units (e.g., ppm, :math:`\mathrm{m}^2`) are explicitly documented.
"""

from __future__ import annotations

import ctypes
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .. import _ffi as ffi
from .._bridge import require_lib_gdft
from .._units import AU_MHZ, BOHR
from ..errors import GDFTValidationError, check_rc
from .gto import Cell
from .mp import _init_pbc_c_job

SCAT_XRAY: int = int(ffi.GDFT_GIPAW_SCAT_XRAY)
"""Radiation mode constant for X-ray scattering (Cromer-Mann form factors)."""

SCAT_NEUTRON: int = int(ffi.GDFT_GIPAW_SCAT_NEUTRON)
"""Radiation mode constant for neutron scattering (coherent scattering lengths)."""

_BARN_BOHR2: float = 1.0e-28 / ((BOHR * 1.0e-10) ** 2)


def _f64_ptr(arr: np.ndarray) -> ctypes.POINTER(ctypes.c_double):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _i32_ptr(arr: np.ndarray) -> ctypes.POINTER(ctypes.c_int):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int))


def _c128_ptr(arr: np.ndarray) -> ctypes.POINTER(ctypes.c_double):
    return arr.view(np.float64).ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _as_f64(arr: Any, name: str) -> np.ndarray:
    out = np.ascontiguousarray(arr, dtype=np.float64)
    if not np.all(np.isfinite(out)):
        raise GDFTValidationError(f"{name} contains non-finite values", code=ffi.GDFT_ERR_PARAM, field=name)
    return out


def _as_c128(arr: Any, name: str) -> np.ndarray:
    out = np.ascontiguousarray(arr, dtype=np.complex128)
    if not np.all(np.isfinite(out)):
        raise GDFTValidationError(f"{name} contains non-finite values", code=ffi.GDFT_ERR_PARAM, field=name)
    return out


def _as_lat3(a_lat: Any) -> np.ndarray:
    arr = _as_f64(a_lat, "a_lat")
    if arr.shape != (3, 3):
        raise GDFTValidationError("a_lat must have shape (3, 3)", code=ffi.GDFT_ERR_PARAM, field="a_lat")
    return arr


def _as_lat_c9(arr: np.ndarray) -> Any:
    return (ctypes.c_double * 9)(*arr.ravel())


def _as_vec3_c(arr: np.ndarray) -> Any:
    return (ctypes.c_double * 3)(*arr.ravel())


def _as_i3_c(vals: Sequence[int], name: str) -> Any:
    seq = [int(v) for v in vals]
    if len(seq) != 3 or any(v < 1 for v in seq):
        raise GDFTValidationError(
            f"{name} must be a length-3 sequence of positive integers", code=ffi.GDFT_ERR_PARAM, field=name
        )
    return (ctypes.c_int * 3)(*seq)


def _cell_lat3(cell: Cell) -> np.ndarray:
    cell._ensure_built()
    a_lat = np.zeros((3, 3), dtype=np.float64)
    n_tv = int(cell._n_tv)
    for d in range(min(n_tv, 3)):
        a_lat[d] = cell._a_bohr[d]
    if n_tv == 1:
        u = a_lat[0] / np.linalg.norm(a_lat[0])
        ref = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        v1 = np.cross(u, ref)
        v1 = 10.0 * v1 / np.linalg.norm(v1)
        a_lat[1] = v1
        a_lat[2] = np.cross(u, v1)
    elif n_tv == 2:
        v2 = np.cross(a_lat[0], a_lat[1])
        a_lat[2] = 10.0 * v2 / np.linalg.norm(v2)
    return a_lat


@dataclass
class GipawConfig:
    r"""Configurable tolerances, cutoffs, and grids mirroring C11 ``gdft_gipaw_cfg``.

    Attributes:
        q_fd: Finite-difference wavevector step in :math:`\mathrm{bohr}^{-1}` (default ``1e-4``).
        eta: Lorentzian broadening width in Hartree for EELS (default ``1e-2``).
        ewald_alpha: Ewald splitting parameter alpha in :math:`\mathrm{bohr}^{-1}` (default ``0.5``).
        ewald_rmax: Dimensionless Ewald real-space cutoff ``alpha * R_max`` (default ``8.0``).
        ewald_gmax: Dimensionless Ewald reciprocal-space cutoff ``G_max / (2 * alpha)`` (default ``8.0``).
        n_omega: Default number of EELS frequency grid points (default ``128``).
        n_q: Default number of scattering Q grid points (default ``256``).
        n_r: Default number of pair distribution r grid points (default ``256``).
        omega_max: Default maximum EELS frequency in Hartree (default ``2.0``).
        q_max: Default maximum scattering momentum transfer Q in :math:`\mathrm{bohr}^{-1}` (default ``16.0``).
        r_max: Default maximum pair distribution radius r in bohr (default ``16.0``).
        sigma_q: Optional Gaussian thermal damping width in bohr for :math:`S(Q)` (default ``0.0``).
        deg_tol: Energy denominator degeneracy cutoff in Hartree (default ``1e-10``).
        zero_tol: Numerical zero guard for overlap, traceless, and isotropy ratios (default ``1e-12``).
        eps: Numerical zero guard for cell volumes, distances, and denominators (default ``1e-14``).
        mic_tol: Fractional zone-boundary tolerance for minimum-image convention (default ``1e-9``).
        sinc_cut_lo: Small-argument Taylor cutoff for ``sin(qr)/(qr)`` in :math:`S(Q)` (default ``1e-8``).
        sinc_cut_hi: Small-argument Taylor cutoff for spherical Bessel term in :math:`S(Q)` (default ``1e-4``).
        nthreads: OpenMP thread count (0 uses runtime default, default ``0``).
    """

    q_fd: float = 1e-4
    eta: float = 1e-2
    ewald_alpha: float = 0.5
    ewald_rmax: float = 8.0
    ewald_gmax: float = 8.0
    n_omega: int = 128
    n_q: int = 256
    n_r: int = 256
    omega_max: float = 2.0
    q_max: float = 16.0
    r_max: float = 16.0
    sigma_q: float = 0.0
    deg_tol: float = 1e-10
    zero_tol: float = 1e-12
    eps: float = 1e-14
    mic_tol: float = 1e-9
    sinc_cut_lo: float = 1e-8
    sinc_cut_hi: float = 1e-4
    nthreads: int = 0

    def as_c(self) -> ffi.gdft_gipaw_cfg:
        """Convert this configuration into a C11 ``gdft_gipaw_cfg`` struct.

        Returns:
            Populated ``gdft_gipaw_cfg`` ctypes structure.
        """
        lib = require_lib_gdft()
        c_cfg = ffi.gdft_gipaw_cfg()
        lib.gdft_gipaw_cfg_init(ctypes.byref(c_cfg))
        c_cfg.q_fd = float(self.q_fd)
        c_cfg.eta = float(self.eta)
        c_cfg.ewald_alpha = float(self.ewald_alpha)
        c_cfg.ewald_rmax = float(self.ewald_rmax)
        c_cfg.ewald_gmax = float(self.ewald_gmax)
        c_cfg.n_omega = int(self.n_omega)
        c_cfg.n_q = int(self.n_q)
        c_cfg.n_r = int(self.n_r)
        c_cfg.omega_max = float(self.omega_max)
        c_cfg.q_max = float(self.q_max)
        c_cfg.r_max = float(self.r_max)
        c_cfg.sigma_q = float(self.sigma_q)
        c_cfg.deg_tol = float(self.deg_tol)
        c_cfg.zero_tol = float(self.zero_tol)
        c_cfg.eps = float(self.eps)
        c_cfg.mic_tol = float(self.mic_tol)
        c_cfg.sinc_cut_lo = float(self.sinc_cut_lo)
        c_cfg.sinc_cut_hi = float(self.sinc_cut_hi)
        c_cfg.nthreads = int(self.nthreads)
        return c_cfg


@dataclass
class EFGResult:
    """Periodic Electric Field Gradient (EFG) and NQR tensor results.

    Attributes:
        tensors: Total symmetric traceless EFG tensors in au, shape ``(natm, 3, 3)``.
        tensors_ion: Ewald-summed ionic EFG tensors in au, shape ``(natm, 3, 3)``.
        tensors_val: Valence electronic density EFG tensors in au, shape ``(natm, 3, 3)``.
        tensors_paw: PAW core augmentation EFG tensors in au, shape ``(natm, 3, 3)``.
        eigvals: Principal values ``(V_xx, V_yy, V_zz)`` ordered by ascending magnitude, shape ``(natm, 3)``.
        eigvecs: Principal axis eigenvectors as columns, shape ``(natm, 3, 3)``.
        v_zz: Principal EFG component ``V_zz`` in au, shape ``(natm,)``.
        eta_q: Asymmetry parameter ``eta_Q = (V_xx - V_yy) / V_zz`` in ``[0, 1]``, shape ``(natm,)``.
        cq_au: Quadrupole coupling constant ``Q_au * V_zz`` in atomic units, shape ``(natm,)``.
        cq_mhz: Quadrupole coupling constant ``C_Q = e * Q * V_zz / h`` in MHz, shape ``(natm,)``.
        trace: Residual tensor traces ``Tr(V_I)`` in au, shape ``(natm,)``.
    """

    tensors: np.ndarray
    tensors_ion: np.ndarray
    tensors_val: np.ndarray
    tensors_paw: np.ndarray
    eigvals: np.ndarray
    eigvecs: np.ndarray
    v_zz: np.ndarray
    eta_q: np.ndarray
    cq_au: np.ndarray
    cq_mhz: np.ndarray
    trace: np.ndarray


@dataclass
class NMRResult:
    r"""GIPAW solid-state NMR chemical shielding tensor results in ppm.

    Attributes:
        sigma: Total 3x3 shielding tensors in ppm, shape ``(natm, 3, 3)``.
        sigma_dia: Diamagnetic shielding contributions in ppm, shape ``(natm, 3, 3)``.
        sigma_para: Paramagnetic shielding contributions in ppm, shape ``(natm, 3, 3)``.
        sigma_macro: Macroscopic susceptibility ``G=0`` sphere term in ppm, shape ``(natm, 3, 3)``.
        eigvals_hb: Symmetric principal values ``sigma_11 <= sigma_22 <= sigma_33`` in ppm, shape ``(natm, 3)``.
        sigma_iso: Isotropic chemical shielding in ppm, shape ``(natm,)``.
        delta_sigma: Haeberlen anisotropy ``Delta_sigma`` in ppm, shape ``(natm,)``.
        eta: Haeberlen asymmetry ``eta`` in ``[0, 1]``, shape ``(natm,)``.
        span: Herzfeld-Berger span ``Omega >= 0`` in ppm, shape ``(natm,)``.
        skew: Herzfeld-Berger skew ``kappa`` in ``[-1, 1]``, shape ``(natm,)``.
        chi0: Macroscopic magnetic susceptibility tensor :math:`\chi_0` in au, shape ``(3, 3)``.
    """

    sigma: np.ndarray
    sigma_dia: np.ndarray
    sigma_para: np.ndarray
    sigma_macro: np.ndarray
    eigvals_hb: np.ndarray
    sigma_iso: np.ndarray
    delta_sigma: np.ndarray
    eta: np.ndarray
    span: np.ndarray
    skew: np.ndarray
    chi0: np.ndarray


@dataclass
class EELSResult:
    r"""Periodic RPA EELS polarizability, dielectric function, and loss spectrum.

    Attributes:
        omega: Frequency grid in Hartree, shape ``(n_omega,)``.
        chi0: Complex independent-particle polarizability ``chi_0(q, omega)`` in au, shape ``(n_omega,)``.
        eps: Complex RPA dielectric function ``eps(q, omega)``, shape ``(n_omega,)``.
        loss: EELS loss function ``L(q, omega) = -Im[ep:math:`\mathrm{s}^{-1}`(q, omega)] >= 0``, shape ``(n_omega,)``.
        q_norm: Momentum transfer magnitude :math:`|\mathbf{q}|` in :math:`\mathrm{bohr}^{-1}`.
        omega_peak: Frequency of maximum EELS loss in Hartree.
        loss_peak: Peak EELS loss value.
        f_sum_loss: Quadrature f-sum integral of :math:`\omega L(\mathbf{q}, \omega)` in :math:`\mathrm{Ha}^2`.
        f_sum_eps: Quadrature f-sum integral of :math:`\omega\,\mathrm{Im}[\varepsilon(\mathbf{q}, \omega)]` in :math:`\mathrm{Ha}^2`.
        omega_p_eff: Effective plasmon frequency ``sqrt((2 / pi) * f_sum_loss)`` in Hartree.
    """

    omega: np.ndarray
    chi0: np.ndarray
    eps: np.ndarray
    loss: np.ndarray
    q_norm: float
    omega_peak: float
    loss_peak: float
    f_sum_loss: float
    f_sum_eps: float
    omega_p_eff: float


@dataclass
class ScatResult:
    r"""X-ray or neutron scattering structure factor :math:`S(Q)` and PDF :math:`:math:`G(r)``.

    Attributes:
        q: Momentum transfer grid in :math:`\mathrm{bohr}^{-1}`, shape ``(n_q,)``.
        s_q: Total scattering structure factor :math:`S(Q)`, shape ``(n_q,)``.
        r: Pair distance grid in bohr, shape ``(n_r,)``.
        g_r: Reduced pair distribution function :math:`:math:`G(r)`` in :math:`\mathrm{bohr}^{-2}`, shape ``(n_r,)``.
        q_ang_inv: Momentum transfer grid in Angstro:math:`\mathrm{m}^{-1}`, shape ``(n_q,)``.
        r_ang: Pair distance grid in Angstrom, shape ``(n_r,)``.
    """

    q: np.ndarray
    s_q: np.ndarray
    r: np.ndarray
    g_r: np.ndarray
    q_ang_inv: np.ndarray
    r_ang: np.ndarray


def efg(
    a_lat: Any,
    xyz: Any,
    z_ion: Any,
    *,
    q_nuc_barn: Any = None,
    rho_val: Any = None,
    v_paw: Any = None,
    cfg: GipawConfig | None = None,
) -> EFGResult:
    r"""Compute exact periodic Ewald Electric Field Gradient (EFG) and NQR tensors.

    Args:
        a_lat: Row-major direct lattice vectors in bohr, shape ``(3, 3)``.
        xyz: Cartesian atomic coordinates in bohr, shape ``(natm, 3)``.
        z_ion: Ionic charges in elementary charges, shape ``(natm,)``.
        q_nuc_barn: Optional nuclear quadrupole moments in barns (:math:`10^{-28}\,\mathrm{m}^2`), shape ``(natm,)``.
        rho_val: Optional 3D real-space valence electron density grid :math:`n(\mathbf{r})` in ``e/:math:`\mathrm{bohr}^3`, shape ``(nx, ny, nz)``.
        v_paw: Optional per-atom PAW core augmentation EFG tensors in au, shape ``(natm, 3, 3)``.
        cfg: Optional ``GipawConfig`` controlling Ewald cutoffs, tolerances, and threads.

    Returns:
        ``EFGResult`` containing symmetric traceless EFG tensors, eigenvalues, ``eta_Q``, and ``C_Q`` in MHz.
    """
    lib = require_lib_gdft()
    lat = _as_lat3(a_lat)
    pos = _as_f64(xyz, "xyz")
    if pos.ndim != 2 or pos.shape[1] != 3 or pos.shape[0] < 1:
        raise GDFTValidationError("xyz must have shape (natm, 3)", code=ffi.GDFT_ERR_PARAM, field="xyz")
    natm = int(pos.shape[0])
    zion = _as_f64(z_ion, "z_ion").reshape(-1)
    if zion.shape != (natm,):
        raise GDFTValidationError("z_ion must have length natm", code=ffi.GDFT_ERR_PARAM, field="z_ion")

    q_au = None
    if q_nuc_barn is not None:
        qb = _as_f64(q_nuc_barn, "q_nuc_barn").reshape(-1)
        if qb.shape != (natm,):
            raise GDFTValidationError("q_nuc_barn must have length natm", code=ffi.GDFT_ERR_PARAM, field="q_nuc_barn")
        q_au = np.ascontiguousarray(qb * _BARN_BOHR2, dtype=np.float64)

    nfft_c = None
    rho_arr = None
    if rho_val is not None:
        rho_arr = _as_f64(rho_val, "rho_val")
        if rho_arr.ndim != 3:
            raise GDFTValidationError(
                "rho_val must be a 3D array (nx, ny, nz)", code=ffi.GDFT_ERR_PARAM, field="rho_val"
            )
        nfft_c = _as_i3_c(rho_arr.shape, "rho_val.shape")

    paw_arr = None
    if v_paw is not None:
        paw_arr = _as_f64(v_paw, "v_paw").reshape(natm, 9)

    c_cfg = (cfg or GipawConfig()).as_c()
    out_arr = (ffi.gdft_gipaw_efg_atom * natm)()
    rc = lib.gdft_gipaw_efg(
        ctypes.byref(c_cfg),
        _as_lat_c9(lat),
        natm,
        _f64_ptr(pos),
        _f64_ptr(zion),
        None if q_au is None else _f64_ptr(q_au),
        nfft_c,
        None if rho_arr is None else _f64_ptr(rho_arr),
        None if paw_arr is None else _f64_ptr(paw_arr),
        out_arr,
    )
    check_rc(rc, "gdft_gipaw_efg")

    tensors = np.array([list(out_arr[i].tensor) for i in range(natm)], dtype=np.float64).reshape(natm, 3, 3)
    tensors_ion = np.array([list(out_arr[i].tensor_ion) for i in range(natm)], dtype=np.float64).reshape(natm, 3, 3)
    tensors_val = np.array([list(out_arr[i].tensor_val) for i in range(natm)], dtype=np.float64).reshape(natm, 3, 3)
    tensors_paw = np.array([list(out_arr[i].tensor_paw) for i in range(natm)], dtype=np.float64).reshape(natm, 3, 3)
    eigvals = np.array([list(out_arr[i].eigvals) for i in range(natm)], dtype=np.float64)
    eigvecs = np.array([list(out_arr[i].eigvecs) for i in range(natm)], dtype=np.float64).reshape(natm, 3, 3)
    v_zz = np.array([float(out_arr[i].v_zz) for i in range(natm)], dtype=np.float64)
    eta_q = np.array([float(out_arr[i].eta_q) for i in range(natm)], dtype=np.float64)
    cq_au = np.array([float(out_arr[i].cq_au) for i in range(natm)], dtype=np.float64)
    trace = np.array([float(out_arr[i].trace) for i in range(natm)], dtype=np.float64)
    return EFGResult(
        tensors=tensors,
        tensors_ion=tensors_ion,
        tensors_val=tensors_val,
        tensors_paw=tensors_paw,
        eigvals=eigvals,
        eigvecs=eigvecs,
        v_zz=v_zz,
        eta_q=eta_q,
        cq_au=cq_au,
        cq_mhz=cq_au * AU_MHZ,
        trace=trace,
    )


def _unpack_nmr(out_arr: Any, natm: int, chi0_c: Any) -> NMRResult:
    return NMRResult(
        sigma=np.array([list(out_arr[i].sigma) for i in range(natm)], dtype=np.float64).reshape(natm, 3, 3),
        sigma_dia=np.array([list(out_arr[i].sigma_dia) for i in range(natm)], dtype=np.float64).reshape(natm, 3, 3),
        sigma_para=np.array([list(out_arr[i].sigma_para) for i in range(natm)], dtype=np.float64).reshape(natm, 3, 3),
        sigma_macro=np.array([list(out_arr[i].sigma_macro) for i in range(natm)], dtype=np.float64).reshape(natm, 3, 3),
        eigvals_hb=np.array([list(out_arr[i].eigvals_hb) for i in range(natm)], dtype=np.float64),
        sigma_iso=np.array([float(out_arr[i].sigma_iso) for i in range(natm)], dtype=np.float64),
        delta_sigma=np.array([float(out_arr[i].delta_sigma) for i in range(natm)], dtype=np.float64),
        eta=np.array([float(out_arr[i].eta) for i in range(natm)], dtype=np.float64),
        span=np.array([float(out_arr[i].span) for i in range(natm)], dtype=np.float64),
        skew=np.array([float(out_arr[i].skew) for i in range(natm)], dtype=np.float64),
        chi0=np.array(list(chi0_c), dtype=np.float64).reshape(3, 3),
    )


def nmr(
    a_lat: Any,
    z: Any,
    kpts_wgt: Any,
    eigvals: Any,
    occ: Any,
    v_mat: Any,
    h_pso: Any,
    *,
    sigma_dia: Any = None,
    sigma_aug_dia: Any = None,
    sigma_aug_para: Any = None,
    chi0_macro: Any = None,
    cfg: GipawConfig | None = None,
) -> NMRResult:
    r"""Compute GIPAW solid-state NMR chemical shielding tensors from Bloch eigenstates.

    Args:
        a_lat: Row-major direct lattice vectors in bohr, shape ``(3, 3)``.
        z: Atomic numbers, shape ``(natm,)``.
        kpts_wgt: Normalized k-point weights summing to 1, shape ``(nk,)``.
        eigvals: Bloch eigenvalues in Hartree, shape ``(nk, nb)``.
        occ: Band occupations (including spin degeneracy), shape ``(nk, nb)``.
        v_mat: Complex velocity matrices ``<n,k|v_a|m,k>`` in au, shape ``(nk, 3, nb, nb)``.
        h_pso: Complex local paramagnetic hyperfine matrices in au, shape ``(natm, nk, 3, nb, nb)``.
        sigma_dia: Optional bare+valence diamagnetic shielding tensors in ppm, shape ``(natm, 3, 3)``.
        sigma_aug_dia: Optional GIPAW diamagnetic core augmentation tensors in ppm, shape ``(natm, 3, 3)``.
        sigma_aug_para: Optional GIPAW paramagnetic core augmentation tensors in ppm, shape ``(natm, 3, 3)``.
        chi0_macro: Optional macroscopic susceptibility tensor :math:`\chi_0` in au, shape ``(3, 3)``.
        cfg: Optional ``GipawConfig``.

    Returns:
        ``NMRResult`` with full 3x3 shielding tensors and Haeberlen / Herzfeld-Berger invariants in ppm.
    """
    lib = require_lib_gdft()
    lat = _as_lat3(a_lat)
    z_arr = np.ascontiguousarray(z, dtype=np.int32).reshape(-1)
    natm = int(z_arr.shape[0])
    wgt = _as_f64(kpts_wgt, "kpts_wgt").reshape(-1)
    eig = _as_f64(eigvals, "eigvals")
    occ_arr = _as_f64(occ, "occ")
    if eig.ndim != 2 or occ_arr.shape != eig.shape:
        raise GDFTValidationError("eigvals and occ must share shape (nk, nb)", code=ffi.GDFT_ERR_PARAM, field="eigvals")
    nk, nb = int(eig.shape[0]), int(eig.shape[1])
    if wgt.shape != (nk,):
        raise GDFTValidationError("kpts_wgt must have length nk", code=ffi.GDFT_ERR_PARAM, field="kpts_wgt")

    vm = _as_c128(v_mat, "v_mat")
    hp = _as_c128(h_pso, "h_pso")
    if vm.shape != (nk, 3, nb, nb):
        raise GDFTValidationError("v_mat must have shape (nk, 3, nb, nb)", code=ffi.GDFT_ERR_PARAM, field="v_mat")
    if hp.shape != (natm, nk, 3, nb, nb):
        raise GDFTValidationError("h_pso must have shape (natm, nk, 3, nb, nb)", code=ffi.GDFT_ERR_PARAM, field="h_pso")

    sd = None if sigma_dia is None else _as_f64(sigma_dia, "sigma_dia").reshape(natm, 9)
    sad = None if sigma_aug_dia is None else _as_f64(sigma_aug_dia, "sigma_aug_dia").reshape(natm, 9)
    sap = None if sigma_aug_para is None else _as_f64(sigma_aug_para, "sigma_aug_para").reshape(natm, 9)
    chi_in = None if chi0_macro is None else _as_lat_c9(_as_lat3(chi0_macro))

    c_cfg = (cfg or GipawConfig()).as_c()
    out_arr = (ffi.gdft_gipaw_nmr_atom * natm)()
    chi0_c = (ctypes.c_double * 9)()
    rc = lib.gdft_gipaw_nmr(
        ctypes.byref(c_cfg),
        _as_lat_c9(lat),
        natm,
        _i32_ptr(z_arr),
        nk,
        nb,
        _f64_ptr(wgt),
        _f64_ptr(eig),
        _f64_ptr(occ_arr),
        _c128_ptr(vm),
        _c128_ptr(hp),
        None if sd is None else _f64_ptr(sd),
        None if sad is None else _f64_ptr(sad),
        None if sap is None else _f64_ptr(sap),
        chi_in,
        out_arr,
        chi0_c,
    )
    check_rc(rc, "gdft_gipaw_nmr")
    return _unpack_nmr(out_arr, natm, chi0_c)


def nmr_pbc(
    cell: Cell,
    nk: Sequence[int] = (2, 2, 2),
    *,
    cfg: GipawConfig | None = None,
) -> NMRResult:
    """Compute gauge- and translation-invariant GIPAW NMR shielding tensors on a ``gdft.pbc.gto.Cell``.

    Args:
        cell: Built ``gdft.pbc.gto.Cell`` crystal object.
        nk: Uniform k-point mesh ``(nk0, nk1, nk2)`` (default ``(2, 2, 2)``).
        cfg: Optional ``GipawConfig``.

    Returns:
        ``NMRResult`` with per-atom 3x3 shielding tensors and Haeberlen / Herzfeld-Berger invariants in ppm.
    """
    lib = require_lib_gdft()
    cell._ensure_built()
    c_cfg = (cfg or GipawConfig()).as_c()
    nk_c = _as_i3_c(nk, "nk")
    job, _in_job, _fn_handle = _init_pbc_c_job(cell, nthreads=int(c_cfg.nthreads))
    natm = int(cell.natm)
    out_arr = (ffi.gdft_gipaw_nmr_atom * natm)()
    chi0_c = (ctypes.c_double * 9)()
    rc = lib.gdft_gipaw_nmr_pbc(
        ctypes.byref(job),
        ctypes.byref(c_cfg),
        nk_c,
        out_arr,
        chi0_c,
    )
    check_rc(rc, "gdft_gipaw_nmr_pbc")
    return _unpack_nmr(out_arr, natm, chi0_c)


def eels(
    volume: float,
    q_vec: Any,
    kpts_wgt: Any,
    eig_k: Any,
    eig_kq: Any,
    occ_k: Any,
    occ_kq: Any,
    m_kq: Any,
    *,
    omega: Any = None,
    cfg: GipawConfig | None = None,
) -> EELSResult:
    r"""Compute periodic Adler-Wiser RPA dielectric function and EELS loss spectrum.

    Args:
        volume: Unit-cell volume in :math:`\mathrm{bohr}^3`.
        q_vec: Momentum transfer vector ``q`` in :math:`\mathrm{bohr}^{-1}`, shape ``(3,)``.
        kpts_wgt: Normalized k-point weights summing to 1, shape ``(nk,)``.
        eig_k: Eigenvalues :math:`\varepsilon_{n,\mathbf{k}}` in Hartree, shape ``(nk, nb)``.
        eig_kq: Eigenvalues :math:`\varepsilon_{m,\mathbf{k}+\mathbf{q}}` in Hartree, shape ``(nk, nb)``.
        occ_k: Occupations ``f_{n,k}`` (including spin degeneracy), shape ``(nk, nb)``.
        occ_kq: Occupations ``f_{m,k+q}`` (including spin degeneracy), shape ``(nk, nb)``.
        m_kq: Complex transition matrix elements ``<u_{n,k}|exp(-i q.r)|u_{m,k+q}>``, shape ``(nk, nb, nb)``.
        omega: Optional frequency grid in Hartree (default uniform grid from ``cfg``).
        cfg: Optional ``GipawConfig`` controlling ``eta``, ``n_omega``, ``omega_max``, and ``nthreads``.

    Returns:
        ``EELSResult`` with ``chi0``, ``eps``, ``loss``, peak plasmon frequency, and f-sum rule integrals.
    """
    lib = require_lib_gdft()
    lcfg = cfg or GipawConfig()
    c_cfg = lcfg.as_c()
    qv = _as_f64(q_vec, "q_vec").reshape(-1)
    if qv.shape != (3,):
        raise GDFTValidationError("q_vec must have length 3", code=ffi.GDFT_ERR_PARAM, field="q_vec")
    wgt = _as_f64(kpts_wgt, "kpts_wgt").reshape(-1)
    ek = _as_f64(eig_k, "eig_k")
    ekq = _as_f64(eig_kq, "eig_kq")
    fk = _as_f64(occ_k, "occ_k")
    fkq = _as_f64(occ_kq, "occ_kq")
    if ek.ndim != 2 or ekq.shape != ek.shape or fk.shape != ek.shape or fkq.shape != ek.shape:
        raise GDFTValidationError("eig/occ arrays must share shape (nk, nb)", code=ffi.GDFT_ERR_PARAM, field="eig_k")
    nk, nb = int(ek.shape[0]), int(ek.shape[1])
    if wgt.shape != (nk,):
        raise GDFTValidationError("kpts_wgt must have length nk", code=ffi.GDFT_ERR_PARAM, field="kpts_wgt")
    mkq = _as_c128(m_kq, "m_kq")
    if mkq.shape != (nk, nb, nb):
        raise GDFTValidationError("m_kq must have shape (nk, nb, nb)", code=ffi.GDFT_ERR_PARAM, field="m_kq")

    w_arr = (
        np.linspace(0.0, float(lcfg.omega_max), int(lcfg.n_omega), dtype=np.float64)
        if omega is None
        else _as_f64(omega, "omega").reshape(-1)
    )
    n_omega = int(w_arr.shape[0])
    chi0 = np.zeros(n_omega, dtype=np.complex128)
    eps = np.zeros(n_omega, dtype=np.complex128)
    loss = np.zeros(n_omega, dtype=np.float64)
    summary = ffi.gdft_gipaw_eels_res()

    rc = lib.gdft_gipaw_eels(
        ctypes.byref(c_cfg),
        float(volume),
        _as_vec3_c(qv),
        nk,
        nb,
        _f64_ptr(wgt),
        _f64_ptr(ek),
        _f64_ptr(ekq),
        _f64_ptr(fk),
        _f64_ptr(fkq),
        _c128_ptr(mkq),
        n_omega,
        _f64_ptr(w_arr),
        _c128_ptr(chi0),
        _c128_ptr(eps),
        _f64_ptr(loss),
        ctypes.byref(summary),
    )
    check_rc(rc, "gdft_gipaw_eels")
    return EELSResult(
        omega=w_arr,
        chi0=chi0,
        eps=eps,
        loss=loss,
        q_norm=float(summary.q_norm),
        omega_peak=float(summary.omega_peak),
        loss_peak=float(summary.loss_peak),
        f_sum_loss=float(summary.f_sum_loss),
        f_sum_eps=float(summary.f_sum_eps),
        omega_p_eff=float(summary.omega_p_eff),
    )


def eels_lindhard(
    n_elec_dens: float,
    q_norm: float,
    *,
    omega: Any = None,
    cfg: GipawConfig | None = None,
) -> EELSResult:
    r"""Compute exact 3D homogeneous electron gas Lindhard RPA EELS spectrum.

    Args:
        n_elec_dens: Homogeneous electron density :math:`n_0` in :math:`\mathrm{bohr}^{-3}` (``> 0``).
        q_norm: Momentum transfer magnitude :math:`|\mathbf{q}|` in :math:`\mathrm{bohr}^{-1}` (``> 0``).
        omega: Optional frequency grid in Hartree (default uniform grid from ``cfg``).
        cfg: Optional ``GipawConfig`` controlling ``eta``, ``n_omega``, and ``omega_max``.

    Returns:
        ``EELSResult`` with Lindhard ``chi0``, RPA ``eps``, ``loss``, and f-sum rule integrals.
    """
    lib = require_lib_gdft()
    lcfg = cfg or GipawConfig()
    c_cfg = lcfg.as_c()
    w_arr = (
        np.linspace(0.0, float(lcfg.omega_max), int(lcfg.n_omega), dtype=np.float64)
        if omega is None
        else _as_f64(omega, "omega").reshape(-1)
    )
    n_omega = int(w_arr.shape[0])
    chi0 = np.zeros(n_omega, dtype=np.complex128)
    eps = np.zeros(n_omega, dtype=np.complex128)
    loss = np.zeros(n_omega, dtype=np.float64)
    summary = ffi.gdft_gipaw_eels_res()

    rc = lib.gdft_gipaw_eels_lindhard(
        ctypes.byref(c_cfg),
        float(n_elec_dens),
        float(q_norm),
        n_omega,
        _f64_ptr(w_arr),
        _c128_ptr(chi0),
        _c128_ptr(eps),
        _f64_ptr(loss),
        ctypes.byref(summary),
    )
    check_rc(rc, "gdft_gipaw_eels_lindhard")
    return EELSResult(
        omega=w_arr,
        chi0=chi0,
        eps=eps,
        loss=loss,
        q_norm=float(summary.q_norm),
        omega_peak=float(summary.omega_peak),
        loss_peak=float(summary.loss_peak),
        f_sum_loss=float(summary.f_sum_loss),
        f_sum_eps=float(summary.f_sum_eps),
        omega_p_eff=float(summary.omega_p_eff),
    )


def xray_ff(z: int, q_bohr: float) -> float:
    r"""Evaluate the Cromer-Mann X-ray atomic form factor ``f_Z(Q)``.

    Args:
        z: Atomic number ``Z >= 1``.
        q_bohr: Momentum transfer magnitude ``Q`` in :math:`\mathrm{bohr}^{-1}` (``>= 0``).

    Returns:
        Atomic form factor ``f_Z(Q)`` (equals ``Z`` at ``Q = 0``).
    """
    lib = require_lib_gdft()
    return float(lib.gdft_gipaw_xray_ff(int(z), float(q_bohr)))


def neutron_b(z: int) -> float:
    """Return the NIST coherent neutron scattering length ``b_Z`` in femtometers (fm).

    Args:
        z: Atomic number ``Z >= 1``.

    Returns:
        Coherent neutron scattering length ``b_Z`` in fm.
    """
    lib = require_lib_gdft()
    return float(lib.gdft_gipaw_neutron_b(int(z)))


def scat(
    z: Any,
    xyz: Any,
    *,
    a_lat: Any = None,
    mode: str | int = "xray",
    q_grid: Any = None,
    r_grid: Any = None,
    cfg: GipawConfig | None = None,
) -> ScatResult:
    r"""Compute X-ray or neutron scattering structure factor :math:`S(Q)` and PDF :math:`:math:`G(r)``.

    Args:
        z: Atomic numbers, shape ``(natm,)``.
        xyz: Cartesian atomic coordinates in bohr, shape ``(natm, 3)``.
        a_lat: Optional row-major 3x3 lattice vectors in bohr (``None`` for isolated molecule).
        mode: Radiation mode (``"xray"``, ``"neutron"``, ``SCAT_XRAY``, or ``SCAT_NEUTRON``).
        q_grid: Optional uniform Q grid in :math:`\mathrm{bohr}^{-1}` (default from ``cfg.n_q`` and ``cfg.q_max``).
        r_grid: Optional pair distance grid in bohr (default from ``cfg.n_r`` and ``cfg.r_max``).
        cfg: Optional ``GipawConfig`` controlling ``n_q``, ``n_r``, ``q_max``, ``r_max``, ``sigma_q``, and ``nthreads``.

    Returns:
        ``ScatResult`` with ``q``, ``s_q``, ``r``, ``g_r``, ``q_ang_inv``, and ``r_ang``.
    """
    lib = require_lib_gdft()
    lcfg = cfg or GipawConfig()
    c_cfg = lcfg.as_c()
    if isinstance(mode, str):
        key = mode.strip().lower()
        if key in ("xray", "x-ray", "x"):
            m_int = SCAT_XRAY
        elif key in ("neutron", "n"):
            m_int = SCAT_NEUTRON
        else:
            raise GDFTValidationError(f"unsupported scattering mode '{mode}'", code=ffi.GDFT_ERR_PARAM, field="mode")
    else:
        m_int = int(mode)

    z_arr = np.ascontiguousarray(z, dtype=np.int32).reshape(-1)
    pos = _as_f64(xyz, "xyz")
    if pos.ndim != 2 or pos.shape[1] != 3 or pos.shape[0] != z_arr.shape[0]:
        raise GDFTValidationError("xyz must have shape (natm, 3) matching z", code=ffi.GDFT_ERR_PARAM, field="xyz")
    natm = int(z_arr.shape[0])
    lat_c = None if a_lat is None else _as_lat_c9(_as_lat3(a_lat))

    q_arr = (
        np.linspace(0.0, float(lcfg.q_max), int(lcfg.n_q), dtype=np.float64)
        if q_grid is None
        else _as_f64(q_grid, "q_grid").reshape(-1)
    )
    r_arr = (
        np.linspace(0.0, float(lcfg.r_max), int(lcfg.n_r), dtype=np.float64)
        if r_grid is None
        else _as_f64(r_grid, "r_grid").reshape(-1)
    )
    s_q = np.zeros(int(q_arr.shape[0]), dtype=np.float64)
    g_r = np.zeros(int(r_arr.shape[0]), dtype=np.float64)

    rc = lib.gdft_gipaw_scat(
        ctypes.byref(c_cfg),
        m_int,
        lat_c,
        natm,
        _i32_ptr(z_arr),
        _f64_ptr(pos),
        int(q_arr.shape[0]),
        _f64_ptr(q_arr),
        int(r_arr.shape[0]),
        _f64_ptr(r_arr),
        _f64_ptr(s_q),
        _f64_ptr(g_r),
    )
    check_rc(rc, "gdft_gipaw_scat")
    return ScatResult(
        q=q_arr,
        s_q=s_q,
        r=r_arr,
        g_r=g_r,
        q_ang_inv=q_arr / BOHR,
        r_ang=r_arr * BOHR,
    )


__all__ = [
    "SCAT_NEUTRON",
    "SCAT_XRAY",
    "EELSResult",
    "EFGResult",
    "GipawConfig",
    "NMRResult",
    "ScatResult",
    "eels",
    "eels_lindhard",
    "efg",
    "neutron_b",
    "nmr",
    "nmr_pbc",
    "scat",
    "xray_ff",
]
