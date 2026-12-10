"""Native C11 float64 Non-Equilibrium Green's Functions (NEGF) quantum transport.

Provides Sancho-Rubio semi-infinite lead surface Green's functions (orthogonal and
non-orthogonal GTO/PBC bases), Landauer-Buttiker transmission, projected DOS,
eigenchannel decomposition, Gauss-Legendre non-equilibrium I-V curves, and
Lowest-Order Expansion (LOE) inelastic electron tunneling spectroscopy (IETS).
All energies, Hamiltonians, biases, and phonon frequencies use atomic units (Hartree).
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import Any

import numpy as np

from .. import _ffi as ffi
from .._bridge import require_lib_gdft
from .._intor import get_blas_ptr
from ..errors import GDFTValidationError, check_rc
from ..gto import Mole

_BLAS_CACHE: Any = None


def _blas_ptr() -> ctypes.POINTER(ffi.gdft_blas):
    global _BLAS_CACHE
    if _BLAS_CACHE is None:
        _BLAS_CACHE = get_blas_ptr(Mole(atom="H 0 0 0", basis="sto-3g", spin=1).build())
    return ctypes.cast(_BLAS_CACHE, ctypes.POINTER(ffi.gdft_blas))


LEAD_RIGHT: int = int(ffi.GDFT_NEGF_LEAD_RIGHT)
LEAD_LEFT: int = int(ffi.GDFT_NEGF_LEAD_LEFT)
G0_AU: float = 1.0 / float(np.pi)


def _as_c128_mat(arr: Any, name: str, shape: tuple[int, int] | None = None) -> np.ndarray:
    out = np.ascontiguousarray(arr, dtype=np.complex128)
    if out.ndim != 2:
        raise GDFTValidationError(f"{name} must be a 2D matrix", code=ffi.GDFT_ERR_PARAM, field=name)
    if shape is not None and out.shape != shape:
        raise GDFTValidationError(
            f"{name} must have shape {shape}, got {out.shape}", code=ffi.GDFT_ERR_PARAM, field=name
        )
    if not np.all(np.isfinite(out)):
        raise GDFTValidationError(f"{name} contains non-finite values", code=ffi.GDFT_ERR_PARAM, field=name)
    return out


def _as_opt_c128_mat(arr: Any | None, name: str, shape: tuple[int, int]) -> np.ndarray | None:
    if arr is None:
        return None
    return _as_c128_mat(arr, name, shape=shape)


def _as_f64_vec(arr: Any, name: str) -> np.ndarray:
    out = np.ascontiguousarray(arr, dtype=np.float64).ravel()
    if out.size == 0 or not np.all(np.isfinite(out)):
        raise GDFTValidationError(f"{name} must be a non-empty finite 1D array", code=ffi.GDFT_ERR_PARAM, field=name)
    return out


def _c128_ptr(arr: np.ndarray | None) -> Any:
    if arr is None:
        return None
    return arr.view(np.float64).ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _f64_ptr(arr: np.ndarray | None) -> Any:
    if arr is None:
        return None
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


@dataclass
class NEGFConfig:
    """Configurable tolerances and solver limits mirroring C11 ``gdft_negf_cfg``.

    Attributes:
        sr_tol: Sancho-Rubio coupling norm convergence tolerance (default ``1e-12``).
        sr_max_iter: Maximum Sancho-Rubio quadratic decimation iterations (default ``64``).
        eta: Retarded Green's function broadening in Hartree (default ``1e-6``).
        eta_dev: Device Green's function broadening in Hartree (default ``1e-12``).
        temp_k: Electronic temperature in Kelvin for Fermi-Dirac smearing (default ``300.0``).
        n_quad: Number of Gauss-Legendre quadrature nodes for I-V integration (default ``64``).
        fermi_cut: Fermi-Dirac tail cutoff in units of :math:`k_B T_e` (default ``32.0``).
        spin_deg: Spin degeneracy factor ``g_s`` (default ``2.0``).
        gl_tol: Newton root tolerance for Gauss-Legendre I-V quadrature (default ``1e-15``).
        gl_max_iter: Maximum Newton iterations for Gauss-Legendre quadrature (default ``64``).
        bose_taylor: Small-argument Taylor cutoff for LOE Bose derivatives (default ``1e-4``).
        exp_clamp: Exponential clamp threshold for Fermi-Dirac and Bose factors (default ``64.0``).
        nthreads: OpenMP thread count (0 uses runtime default, default ``0``).
    """

    sr_tol: float = 1e-12
    sr_max_iter: int = 64
    eta: float = 1e-6
    eta_dev: float = 1e-12
    temp_k: float = 300.0
    n_quad: int = 64
    fermi_cut: float = 32.0
    spin_deg: float = 2.0
    gl_tol: float = 1e-15
    gl_max_iter: int = 64
    bose_taylor: float = 1e-4
    exp_clamp: float = 64.0
    nthreads: int = 0

    def as_c(self) -> Any:
        """Convert this configuration to a populated C ``gdft_negf_cfg`` struct.

        Returns:
            Initialized ``ffi.gdft_negf_cfg`` ctypes structure.
        """
        lib = require_lib_gdft()
        c_cfg = ffi.gdft_negf_cfg()
        lib.gdft_negf_cfg_init(ctypes.byref(c_cfg))
        c_cfg.sr_tol = float(self.sr_tol)
        c_cfg.sr_max_iter = int(self.sr_max_iter)
        c_cfg.eta = float(self.eta)
        c_cfg.eta_dev = float(self.eta_dev)
        c_cfg.temp_k = float(self.temp_k)
        c_cfg.n_quad = int(self.n_quad)
        c_cfg.fermi_cut = float(self.fermi_cut)
        c_cfg.spin_deg = float(self.spin_deg)
        c_cfg.gl_tol = float(self.gl_tol)
        c_cfg.gl_max_iter = int(self.gl_max_iter)
        c_cfg.bose_taylor = float(self.bose_taylor)
        c_cfg.exp_clamp = float(self.exp_clamp)
        c_cfg.nthreads = int(self.nthreads)
        return c_cfg


@dataclass
class TransPointResult:
    r"""Single-energy Landauer-Buttiker transmission, DOS, and eigenchannels.

    Attributes:
        trans: Total dimensionless Landauer-Buttiker transmission :math:`T(E)`.
        dos: Projected device density of states :math:`\mathrm{DOS}(E)` in :math:`\mathrm{Hartree}^{-1}`.
        channels: Optional descending eigenchannel transmissions of shape ``(nd,)``.
    """

    trans: float
    dos: float
    channels: np.ndarray | None = None


@dataclass
class SpectrumResult:
    r"""Energy-resolved transmission, projected DOS, and eigenchannel spectrum.

    Attributes:
        energies: Energy grid in Hartree, shape ``(n_e,)``.
        trans: Transmission :math:`T(E)`, shape ``(n_e,)``.
        dos: Projected device DOS :math:`\mathrm{DOS}(E)` in :math:`\mathrm{Hartree}^{-1}`, shape ``(n_e,)``.
        channels: Optional eigenchannel transmissions, shape ``(n_e, nd)``.
    """

    energies: np.ndarray
    trans: np.ndarray
    dos: np.ndarray
    channels: np.ndarray | None = None


@dataclass
class LOEResult:
    r"""Lowest-Order Expansion (LOE) inelastic conductance and IETS spectrum.

    Attributes:
        gamma_sym: Dimensionless symmetric LOE step amplitudes per mode, shape ``(n_modes,)``.
        gamma_asym: Dimensionless asymmetric LOE amplitudes per mode, shape ``(n_modes,)``.
        dg_inel: Optional inelastic differential conductance ``dG_inel(V)`` in a.u., shape ``(n_bias,)``.
        iets: Optional IETS signal :math:`\mathrm{d}^2 I_{\mathrm{inel}} / \mathrm{d}V^2` in a.u., shape ``(n_bias,)``.
    """

    gamma_sym: np.ndarray
    gamma_asym: np.ndarray
    dg_inel: np.ndarray | None = None
    iets: np.ndarray | None = None


def _cfg_ref(cfg: NEGFConfig | None) -> Any:
    if cfg is None:
        return None
    return ctypes.byref(cfg.as_c())


def conductance(trans_ef: float, spin_deg: float = 2.0) -> float:
    r"""Compute ballistic linear-response conductance :math:`G = (g_s / 2\pi) T(E_F)` in atomic units.

    Args:
        trans_ef: Dimensionless transmission :math:`T(E_F)` at the Fermi level.
        spin_deg: Spin degeneracy factor ``g_s`` (default ``2.0``).

    Returns:
        Ballistic conductance in atomic units (where ``G_0 = 1 / pi`` for ``g_s = 2``).
    """
    return (float(spin_deg) / (2.0 * float(np.pi))) * float(trans_ef)


def surface_gf(
    h0: Any,
    h1: Any,
    energy: float,
    s0: Any | None = None,
    s1: Any | None = None,
    side: int = LEAD_RIGHT,
    cfg: NEGFConfig | None = None,
) -> tuple[np.ndarray, int]:
    """Compute semi-infinite lead surface Green's function via Sancho-Rubio decimation.

    Args:
        h0: Onsite principal-layer Hamiltonian :math:`H_0` in Hartree, shape ``(nb, nb)``.
        h1: Inter-layer hopping Hamiltonian ``H_1`` (+x direction) in Hartree, shape ``(nb, nb)``.
        energy: Real energy ``E`` in Hartree.
        s0: Optional onsite overlap ``S_0``, shape ``(nb, nb)`` (``None`` implies identity).
        s1: Optional inter-layer overlap ``S_1``, shape ``(nb, nb)`` (``None`` implies zero).
        side: ``LEAD_RIGHT`` (bulk along ``+H_1``) or ``LEAD_LEFT`` (bulk along ``-H_1``).
        cfg: Optional ``NEGFConfig`` solver settings.

    Returns:
        Tuple ``(g_surf, iters)`` where ``g_surf`` has shape ``(nb, nb)`` (``complex128``)
        and ``iters`` is the number of Sancho-Rubio decimation iterations performed.
    """
    lib = require_lib_gdft()
    h0_c = _as_c128_mat(h0, "h0")
    nb = h0_c.shape[0]
    if h0_c.shape[1] != nb:
        raise GDFTValidationError("h0 must be square", code=ffi.GDFT_ERR_PARAM, field="h0")
    h1_c = _as_c128_mat(h1, "h1", shape=(nb, nb))
    s0_c = _as_opt_c128_mat(s0, "s0", shape=(nb, nb))
    s1_c = _as_opt_c128_mat(s1, "s1", shape=(nb, nb))
    g_surf = np.empty((nb, nb), dtype=np.complex128)
    iters = ctypes.c_int(0)
    rc = lib.gdft_negf_surface_gf(
        _blas_ptr(),
        nb,
        _c128_ptr(h0_c),
        _c128_ptr(s0_c),
        _c128_ptr(h1_c),
        _c128_ptr(s1_c),
        float(energy),
        int(side),
        _cfg_ref(cfg),
        _c128_ptr(g_surf),
        ctypes.byref(iters),
    )
    check_rc(rc)
    return g_surf, int(iters.value)


def self_energy(
    v_dl: Any,
    g_surf: Any,
    energy: float,
    s_dl: Any | None = None,
    cfg: NEGFConfig | None = None,
    return_gamma: bool = True,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    r"""Compute lead self-energy :math:`\Sigma^r(E)` and optional broadening :math:`\Gamma(E)`.

    Args:
        v_dl: Device-to-lead coupling Hamiltonian ``V_DL`` in Hartree, shape ``(nd, nb)``.
        g_surf: Retarded lead surface Green's function :math:`g_s^r(E)`, shape ``(nb, nb)``.
        energy: Real energy ``E`` in Hartree.
        s_dl: Optional device-to-lead overlap ``S_DL``, shape ``(nd, nb)``.
        cfg: Optional ``NEGFConfig`` solver settings.
        return_gamma: When ``True``, return ``(sigma, gamma)``; otherwise return ``sigma``.

    Returns:
        ``(sigma, gamma)`` each of shape ``(nd, nd)`` (``complex128``), or ``sigma`` alone.
    """
    lib = require_lib_gdft()
    v_c = _as_c128_mat(v_dl, "v_dl")
    nd, nb = v_c.shape
    g_c = _as_c128_mat(g_surf, "g_surf", shape=(nb, nb))
    s_c = _as_opt_c128_mat(s_dl, "s_dl", shape=(nd, nb))
    sigma = np.empty((nd, nd), dtype=np.complex128)
    gamma = np.empty((nd, nd), dtype=np.complex128) if return_gamma else None
    rc = lib.gdft_negf_self_energy(
        _blas_ptr(),
        nd,
        nb,
        _c128_ptr(v_c),
        _c128_ptr(s_c),
        _c128_ptr(g_c),
        float(energy),
        _cfg_ref(cfg),
        _c128_ptr(sigma),
        _c128_ptr(gamma),
    )
    check_rc(rc)
    if return_gamma:
        assert gamma is not None
        return sigma, gamma
    return sigma


def device_gf(
    h_d: Any,
    energy: float,
    s_d: Any | None = None,
    sigma_l: Any | None = None,
    sigma_r: Any | None = None,
    cfg: NEGFConfig | None = None,
) -> np.ndarray:
    r"""Compute the retarded device Green's function :math:`G^r(E)`.

    Args:
        h_d: Device Hamiltonian ``H_D`` in Hartree, shape ``(nd, nd)``.
        energy: Real energy ``E`` in Hartree.
        s_d: Optional device overlap ``S_D``, shape ``(nd, nd)`` (``None`` implies identity).
        sigma_l: Optional left lead self-energy :math:`\Sigma_L^r(E)`, shape ``(nd, nd)``.
        sigma_r: Optional right lead self-energy :math:`\Sigma_R^r(E)`, shape ``(nd, nd)``.
        cfg: Optional ``NEGFConfig`` solver settings.

    Returns:
        Retarded device Green's function :math:`G^r(E)` of shape ``(nd, nd)`` (``complex128``).
    """
    lib = require_lib_gdft()
    h_c = _as_c128_mat(h_d, "h_d")
    nd = h_c.shape[0]
    if h_c.shape[1] != nd:
        raise GDFTValidationError("h_d must be square", code=ffi.GDFT_ERR_PARAM, field="h_d")
    s_c = _as_opt_c128_mat(s_d, "s_d", shape=(nd, nd))
    sl_c = _as_opt_c128_mat(sigma_l, "sigma_l", shape=(nd, nd))
    sr_c = _as_opt_c128_mat(sigma_r, "sigma_r", shape=(nd, nd))
    g_r = np.empty((nd, nd), dtype=np.complex128)
    rc = lib.gdft_negf_device_gf(
        _blas_ptr(),
        nd,
        _c128_ptr(h_c),
        _c128_ptr(s_c),
        _c128_ptr(sl_c),
        _c128_ptr(sr_c),
        float(energy),
        _cfg_ref(cfg),
        _c128_ptr(g_r),
    )
    check_rc(rc)
    return g_r


def trans_point(
    g_r: Any,
    gamma_l: Any,
    gamma_r: Any,
    s_d: Any | None = None,
    return_channels: bool = False,
) -> TransPointResult:
    r"""Evaluate transmission :math:`T(E)`, projected :math:`\mathrm{DOS}(E)`, and optional eigenchannels.

    Args:
        g_r: Retarded device Green's function :math:`G^r(E)`, shape ``(nd, nd)``.
        gamma_l: Left lead broadening ``Gamma_L(E)``, shape ``(nd, nd)``.
        gamma_r: Right lead broadening ``Gamma_R(E)``, shape ``(nd, nd)``.
        s_d: Optional device overlap ``S_D``, shape ``(nd, nd)`` (``None`` implies identity).
        return_channels: When ``True``, compute descending eigenchannel transmissions.

    Returns:
        ``TransPointResult`` containing ``trans``, ``dos``, and optional ``channels``.
    """
    lib = require_lib_gdft()
    gr_c = _as_c128_mat(g_r, "g_r")
    nd = gr_c.shape[0]
    if gr_c.shape[1] != nd:
        raise GDFTValidationError("g_r must be square", code=ffi.GDFT_ERR_PARAM, field="g_r")
    gl_c = _as_c128_mat(gamma_l, "gamma_l", shape=(nd, nd))
    grr_c = _as_c128_mat(gamma_r, "gamma_r", shape=(nd, nd))
    sd_c = _as_opt_c128_mat(s_d, "s_d", shape=(nd, nd))
    tr = ctypes.c_double(0.0)
    dos = ctypes.c_double(0.0)
    ch = np.empty(nd, dtype=np.float64) if return_channels else None
    rc = lib.gdft_negf_trans_point(
        _blas_ptr(),
        nd,
        _c128_ptr(gr_c),
        _c128_ptr(sd_c),
        _c128_ptr(gl_c),
        _c128_ptr(grr_c),
        ctypes.byref(tr),
        ctypes.byref(dos),
        _f64_ptr(ch),
    )
    check_rc(rc)
    return TransPointResult(trans=float(tr.value), dos=float(dos.value), channels=ch)


def _validate_junction(
    h_d: Any,
    hl0: Any,
    hl1: Any,
    v_dl: Any,
    hr0: Any,
    hr1: Any,
    v_dr: Any,
    s_d: Any | None,
    sl0: Any | None,
    sl1: Any | None,
    s_dl: Any | None,
    sr0: Any | None,
    sr1: Any | None,
    s_dr: Any | None,
) -> tuple[Any, ...]:
    hd_c = _as_c128_mat(h_d, "h_d")
    hl0_c = _as_c128_mat(hl0, "hl0")
    hr0_c = _as_c128_mat(hr0, "hr0")
    nd, nl, nr = hd_c.shape[0], hl0_c.shape[0], hr0_c.shape[0]
    if hd_c.shape != (nd, nd) or hl0_c.shape != (nl, nl) or hr0_c.shape != (nr, nr):
        raise GDFTValidationError("Onsite Hamiltonians must be square", code=ffi.GDFT_ERR_PARAM, field="h_d")
    return (
        nd,
        nl,
        nr,
        hd_c,
        _as_opt_c128_mat(s_d, "s_d", (nd, nd)),
        hl0_c,
        _as_opt_c128_mat(sl0, "sl0", (nl, nl)),
        _as_c128_mat(hl1, "hl1", (nl, nl)),
        _as_opt_c128_mat(sl1, "sl1", (nl, nl)),
        _as_c128_mat(v_dl, "v_dl", (nd, nl)),
        _as_opt_c128_mat(s_dl, "s_dl", (nd, nl)),
        hr0_c,
        _as_opt_c128_mat(sr0, "sr0", (nr, nr)),
        _as_c128_mat(hr1, "hr1", (nr, nr)),
        _as_opt_c128_mat(sr1, "sr1", (nr, nr)),
        _as_c128_mat(v_dr, "v_dr", (nd, nr)),
        _as_opt_c128_mat(s_dr, "s_dr", (nd, nr)),
    )


def spectrum(
    h_d: Any,
    hl0: Any,
    hl1: Any,
    v_dl: Any,
    hr0: Any,
    hr1: Any,
    v_dr: Any,
    energies: Any,
    s_d: Any | None = None,
    sl0: Any | None = None,
    sl1: Any | None = None,
    s_dl: Any | None = None,
    sr0: Any | None = None,
    sr1: Any | None = None,
    s_dr: Any | None = None,
    cfg: NEGFConfig | None = None,
    return_channels: bool = False,
) -> SpectrumResult:
    """Compute Landauer-Buttiker transmission, DOS, and eigenchannels over an energy grid.

    Args:
        h_d: Device Hamiltonian ``H_D`` in Hartree, shape ``(nd, nd)``.
        hl0: Left lead onsite Hamiltonian ``H_L0`` in Hartree, shape ``(nl, nl)``.
        hl1: Left lead hopping ``H_L1`` (+x direction) in Hartree, shape ``(nl, nl)``.
        v_dl: Device-to-left-lead coupling ``V_DL`` in Hartree, shape ``(nd, nl)``.
        hr0: Right lead onsite Hamiltonian ``H_R0`` in Hartree, shape ``(nr, nr)``.
        hr1: Right lead hopping ``H_R1`` (+x direction) in Hartree, shape ``(nr, nr)``.
        v_dr: Device-to-right-lead coupling ``V_DR`` in Hartree, shape ``(nd, nr)``.
        energies: Real energy grid in Hartree, shape ``(n_e,)``.
        s_d: Optional device overlap ``S_D``, shape ``(nd, nd)``.
        sl0: Optional left lead onsite overlap ``S_L0``, shape ``(nl, nl)``.
        sl1: Optional left lead hopping overlap ``S_L1``, shape ``(nl, nl)``.
        s_dl: Optional device-to-left-lead overlap ``S_DL``, shape ``(nd, nl)``.
        sr0: Optional right lead onsite overlap ``S_R0``, shape ``(nr, nr)``.
        sr1: Optional right lead hopping overlap ``S_R1``, shape ``(nr, nr)``.
        s_dr: Optional device-to-right-lead overlap ``S_DR``, shape ``(nd, nr)``.
        cfg: Optional ``NEGFConfig`` solver settings.
        return_channels: When ``True``, return eigenchannels of shape ``(n_e, nd)``.

    Returns:
        ``SpectrumResult`` containing ``energies``, ``trans``, ``dos``, and ``channels``.
    """
    lib = require_lib_gdft()
    nd, nl, nr, hd_c, sd_c, hl0_c, sl0_c, hl1_c, sl1_c, vdl_c, sdl_c, hr0_c, sr0_c, hr1_c, sr1_c, vdr_c, sdr_c = (
        _validate_junction(h_d, hl0, hl1, v_dl, hr0, hr1, v_dr, s_d, sl0, sl1, s_dl, sr0, sr1, s_dr)
    )
    e_arr = _as_f64_vec(energies, "energies")
    n_e = int(e_arr.size)
    tr = np.empty(n_e, dtype=np.float64)
    dos = np.empty(n_e, dtype=np.float64)
    ch = np.empty((n_e, nd), dtype=np.float64) if return_channels else None
    rc = lib.gdft_negf_spectrum(
        _blas_ptr(),
        nd,
        nl,
        nr,
        _c128_ptr(hd_c),
        _c128_ptr(sd_c),
        _c128_ptr(hl0_c),
        _c128_ptr(sl0_c),
        _c128_ptr(hl1_c),
        _c128_ptr(sl1_c),
        _c128_ptr(vdl_c),
        _c128_ptr(sdl_c),
        _c128_ptr(hr0_c),
        _c128_ptr(sr0_c),
        _c128_ptr(hr1_c),
        _c128_ptr(sr1_c),
        _c128_ptr(vdr_c),
        _c128_ptr(sdr_c),
        n_e,
        _f64_ptr(e_arr),
        _cfg_ref(cfg),
        _f64_ptr(tr),
        _f64_ptr(dos),
        _f64_ptr(ch),
    )
    check_rc(rc)
    return SpectrumResult(energies=e_arr, trans=tr, dos=dos, channels=ch)


def iv_curve(
    h_d: Any,
    hl0: Any,
    hl1: Any,
    v_dl: Any,
    hr0: Any,
    hr1: Any,
    v_dr: Any,
    e_fermi: float,
    biases: Any,
    s_d: Any | None = None,
    sl0: Any | None = None,
    sl1: Any | None = None,
    s_dl: Any | None = None,
    sr0: Any | None = None,
    sr1: Any | None = None,
    s_dr: Any | None = None,
    cfg: NEGFConfig | None = None,
) -> np.ndarray:
    r"""Compute non-equilibrium Landauer-Buttiker :math:`I(V)` via Gauss-Legendre quadrature.

    Args:
        h_d: Device Hamiltonian ``H_D`` in Hartree, shape ``(nd, nd)``.
        hl0: Left lead onsite Hamiltonian ``H_L0`` in Hartree, shape ``(nl, nl)``.
        hl1: Left lead hopping ``H_L1`` (+x direction) in Hartree, shape ``(nl, nl)``.
        v_dl: Device-to-left-lead coupling ``V_DL`` in Hartree, shape ``(nd, nl)``.
        hr0: Right lead onsite Hamiltonian ``H_R0`` in Hartree, shape ``(nr, nr)``.
        hr1: Right lead hopping ``H_R1`` (+x direction) in Hartree, shape ``(nr, nr)``.
        v_dr: Device-to-right-lead coupling ``V_DR`` in Hartree, shape ``(nd, nr)``.
        e_fermi: Fermi energy :math:`E_F` in Hartree.
        biases: Bias voltages ``V`` in Hartree, shape ``(n_bias,)``.
        s_d: Optional device overlap ``S_D``, shape ``(nd, nd)``.
        sl0: Optional left lead onsite overlap ``S_L0``, shape ``(nl, nl)``.
        sl1: Optional left lead hopping overlap ``S_L1``, shape ``(nl, nl)``.
        s_dl: Optional device-to-left-lead overlap ``S_DL``, shape ``(nd, nl)``.
        sr0: Optional right lead onsite overlap ``S_R0``, shape ``(nr, nr)``.
        sr1: Optional right lead hopping overlap ``S_R1``, shape ``(nr, nr)``.
        s_dr: Optional device-to-right-lead overlap ``S_DR``, shape ``(nd, nr)``.
        cfg: Optional ``NEGFConfig`` solver settings.

    Returns:
        Currents :math:`I(V)` in atomic units (:math:`e E_h / \hbar`), shape ``(n_bias,)``.
    """
    lib = require_lib_gdft()
    nd, nl, nr, hd_c, sd_c, hl0_c, sl0_c, hl1_c, sl1_c, vdl_c, sdl_c, hr0_c, sr0_c, hr1_c, sr1_c, vdr_c, sdr_c = (
        _validate_junction(h_d, hl0, hl1, v_dl, hr0, hr1, v_dr, s_d, sl0, sl1, s_dl, sr0, sr1, s_dr)
    )
    v_arr = _as_f64_vec(biases, "biases")
    n_bias = int(v_arr.size)
    currents = np.empty(n_bias, dtype=np.float64)
    rc = lib.gdft_negf_iv(
        _blas_ptr(),
        nd,
        nl,
        nr,
        _c128_ptr(hd_c),
        _c128_ptr(sd_c),
        _c128_ptr(hl0_c),
        _c128_ptr(sl0_c),
        _c128_ptr(hl1_c),
        _c128_ptr(sl1_c),
        _c128_ptr(vdl_c),
        _c128_ptr(sdl_c),
        _c128_ptr(hr0_c),
        _c128_ptr(sr0_c),
        _c128_ptr(hr1_c),
        _c128_ptr(sr1_c),
        _c128_ptr(vdr_c),
        _c128_ptr(sdr_c),
        float(e_fermi),
        n_bias,
        _f64_ptr(v_arr),
        _cfg_ref(cfg),
        _f64_ptr(currents),
    )
    check_rc(rc)
    return currents


def loe_iets(
    g_r: Any,
    gamma_l: Any,
    gamma_r: Any,
    omega: Any,
    ep_mats: Any,
    biases: Any | None = None,
    cfg: NEGFConfig | None = None,
) -> LOEResult:
    r"""Compute LOE inelastic conductance steps and IETS signal :math:`\mathrm{d}^2 I / \mathrm{d}V^2`.

    Args:
        g_r: Retarded device Green's function :math:`G^r(E_F)`, shape ``(nd, nd)``.
        gamma_l: Left lead broadening :math:`\Gamma_L(E_F)`, shape ``(nd, nd)``.
        gamma_r: Right lead broadening :math:`\Gamma_R(E_F)`, shape ``(nd, nd)``.
        omega: Vibrational energies :math:`\hbar\omega_\lambda > 0` in Hartree, shape ``(n_modes,)``.
        ep_mats: Electron-phonon coupling matrices ``M^lambda``, shape ``(n_modes, nd, nd)``
            (or ``(nd, nd)`` for a single mode).
        biases: Optional bias voltages ``V`` in Hartree, shape ``(n_bias,)``.
        cfg: Optional ``NEGFConfig`` solver settings.

    Returns:
        ``LOEResult`` containing ``gamma_sym``, ``gamma_asym``, and optional ``dg_inel`` and ``iets``.
    """
    lib = require_lib_gdft()
    gr_c = _as_c128_mat(g_r, "g_r")
    nd = gr_c.shape[0]
    if gr_c.shape[1] != nd:
        raise GDFTValidationError("g_r must be square", code=ffi.GDFT_ERR_PARAM, field="g_r")
    gl_c = _as_c128_mat(gamma_l, "gamma_l", shape=(nd, nd))
    grr_c = _as_c128_mat(gamma_r, "gamma_r", shape=(nd, nd))
    w_arr = _as_f64_vec(omega, "omega")
    n_modes = int(w_arr.size)
    ep_c = np.ascontiguousarray(ep_mats, dtype=np.complex128)
    if ep_c.ndim == 2 and n_modes == 1:
        ep_c = ep_c.reshape((1, nd, nd))
    if ep_c.shape != (n_modes, nd, nd) or not np.all(np.isfinite(ep_c)):
        raise GDFTValidationError(
            f"ep_mats must have finite shape {(n_modes, nd, nd)}", code=ffi.GDFT_ERR_PARAM, field="ep_mats"
        )
    v_arr = _as_f64_vec(biases, "biases") if biases is not None else None
    n_bias = int(v_arr.size) if v_arr is not None else 0
    g_sym = np.empty(n_modes, dtype=np.float64)
    g_asym = np.empty(n_modes, dtype=np.float64)
    dg = np.empty(n_bias, dtype=np.float64) if n_bias > 0 else None
    iets_arr = np.empty(n_bias, dtype=np.float64) if n_bias > 0 else None
    rc = lib.gdft_negf_loe_iets(
        _blas_ptr(),
        nd,
        _c128_ptr(gr_c),
        _c128_ptr(gl_c),
        _c128_ptr(grr_c),
        n_modes,
        _f64_ptr(w_arr),
        _c128_ptr(ep_c),
        n_bias,
        _f64_ptr(v_arr),
        _cfg_ref(cfg),
        _f64_ptr(g_sym),
        _f64_ptr(g_asym),
        _f64_ptr(dg),
        _f64_ptr(iets_arr),
    )
    check_rc(rc)
    return LOEResult(gamma_sym=g_sym, gamma_asym=g_asym, dg_inel=dg, iets=iets_arr)


class NEGF:
    """Two-terminal NEGF quantum transport calculator over GTO or PBC Hamiltonians.

    Attributes:
        h_d: Device Hamiltonian ``H_D``, shape ``(nd, nd)``.
        s_d: Optional device overlap ``S_D``, shape ``(nd, nd)``.
        hl0: Left lead onsite Hamiltonian ``H_L0``, shape ``(nl, nl)``.
        sl0: Optional left lead onsite overlap ``S_L0``, shape ``(nl, nl)``.
        hl1: Left lead hopping ``H_L1`` (+x direction), shape ``(nl, nl)``.
        sl1: Optional left lead hopping overlap ``S_L1``, shape ``(nl, nl)``.
        v_dl: Device-to-left-lead coupling ``V_DL``, shape ``(nd, nl)``.
        s_dl: Optional device-to-left-lead overlap ``S_DL``, shape ``(nd, nl)``.
        hr0: Right lead onsite Hamiltonian ``H_R0``, shape ``(nr, nr)``.
        sr0: Optional right lead onsite overlap ``S_R0``, shape ``(nr, nr)``.
        hr1: Right lead hopping ``H_R1`` (+x direction), shape ``(nr, nr)``.
        sr1: Optional right lead hopping overlap ``S_R1``, shape ``(nr, nr)``.
        v_dr: Device-to-right-lead coupling ``V_DR``, shape ``(nd, nr)``.
        s_dr: Optional device-to-right-lead overlap ``S_DR``, shape ``(nd, nr)``.
        cfg: ``NEGFConfig`` solver settings.
    """

    def __init__(
        self,
        h_d: Any,
        hl0: Any,
        hl1: Any,
        v_dl: Any,
        hr0: Any,
        hr1: Any,
        v_dr: Any,
        s_d: Any | None = None,
        sl0: Any | None = None,
        sl1: Any | None = None,
        s_dl: Any | None = None,
        sr0: Any | None = None,
        sr1: Any | None = None,
        s_dr: Any | None = None,
        cfg: NEGFConfig | None = None,
    ) -> None:
        """Initialize a two-terminal NEGF transport calculator.

        Args:
            h_d: Device Hamiltonian ``H_D`` in Hartree, shape ``(nd, nd)``.
            hl0: Left lead onsite Hamiltonian ``H_L0`` in Hartree, shape ``(nl, nl)``.
            hl1: Left lead hopping ``H_L1`` (+x direction) in Hartree, shape ``(nl, nl)``.
            v_dl: Device-to-left-lead coupling ``V_DL`` in Hartree, shape ``(nd, nl)``.
            hr0: Right lead onsite Hamiltonian ``H_R0`` in Hartree, shape ``(nr, nr)``.
            hr1: Right lead hopping ``H_R1`` (+x direction) in Hartree, shape ``(nr, nr)``.
            v_dr: Device-to-right-lead coupling ``V_DR`` in Hartree, shape ``(nd, nr)``.
            s_d: Optional device overlap ``S_D``, shape ``(nd, nd)``.
            sl0: Optional left lead onsite overlap ``S_L0``, shape ``(nl, nl)``.
            sl1: Optional left lead hopping overlap ``S_L1``, shape ``(nl, nl)``.
            s_dl: Optional device-to-left-lead overlap ``S_DL``, shape ``(nd, nl)``.
            sr0: Optional right lead onsite overlap ``S_R0``, shape ``(nr, nr)``.
            sr1: Optional right lead hopping overlap ``S_R1``, shape ``(nr, nr)``.
            s_dr: Optional device-to-right-lead overlap ``S_DR``, shape ``(nd, nr)``.
            cfg: Optional ``NEGFConfig`` solver settings.
        """
        (
            _nd,
            _nl,
            _nr,
            self.h_d,
            self.s_d,
            self.hl0,
            self.sl0,
            self.hl1,
            self.sl1,
            self.v_dl,
            self.s_dl,
            self.hr0,
            self.sr0,
            self.hr1,
            self.sr1,
            self.v_dr,
            self.s_dr,
        ) = _validate_junction(h_d, hl0, hl1, v_dl, hr0, hr1, v_dr, s_d, sl0, sl1, s_dl, sr0, sr1, s_dr)
        self.cfg = cfg if cfg is not None else NEGFConfig()

    @classmethod
    def partition_scf(
        cls,
        mf: Any,
        left_ao: Any,
        dev_ao: Any,
        right_ao: Any,
        left_bulk_ao: Any | None = None,
        right_bulk_ao: Any | None = None,
        cfg: NEGFConfig | None = None,
    ) -> NEGF:
        """Partition a converged ``gdft.scf.RHF`` or ``gdft.dft.RKS`` Fock/overlap pair into a junction.

        Extracts non-orthogonal ``F = mf.get_fock()`` and ``S = mf.get_ovlp()`` and slices the
        left lead, central device, and right lead blocks by AO index arrays.

        Args:
            mf: Converged ``gdft.scf.RHF`` or ``gdft.dft.RKS`` calculator.
            left_ao: AO indices of the left-lead surface principal layer ``L0``.
            dev_ao: AO indices of the central scattering device ``D``.
            right_ao: AO indices of the right-lead surface principal layer ``R0``.
            left_bulk_ao: Optional AO indices of the adjacent left bulk layer ``L1``
                (defaults to ``dev_ao`` when ``len(left_ao) == len(dev_ao)``).
            right_bulk_ao: Optional AO indices of the adjacent right bulk layer ``R1``
                (defaults to ``dev_ao`` when ``len(right_ao) == len(dev_ao)``).
            cfg: Optional ``NEGFConfig`` solver settings.

        Returns:
            Configured ``NEGF`` instance built directly on ``(F, S)``.
        """
        fock = np.asarray(mf.get_fock(), dtype=np.float64)
        ovlp = np.asarray(mf.get_ovlp(), dtype=np.float64)
        l0 = np.asarray(left_ao, dtype=np.intp).ravel()
        d0 = np.asarray(dev_ao, dtype=np.intp).ravel()
        r0 = np.asarray(right_ao, dtype=np.intp).ravel()
        if left_bulk_ao is not None:
            l1 = np.asarray(left_bulk_ao, dtype=np.intp).ravel()
            hl1 = fock[np.ix_(l1, l0)]
            sl1 = ovlp[np.ix_(l1, l0)]
        elif l0.size == d0.size:
            hl1 = fock[np.ix_(l0, d0)]
            sl1 = ovlp[np.ix_(l0, d0)]
        else:
            raise GDFTValidationError(
                "left_bulk_ao is required when len(left_ao) != len(dev_ao)",
                code=ffi.GDFT_ERR_PARAM,
                field="left_bulk_ao",
            )
        if right_bulk_ao is not None:
            r1 = np.asarray(right_bulk_ao, dtype=np.intp).ravel()
            hr1 = fock[np.ix_(r0, r1)]
            sr1 = ovlp[np.ix_(r0, r1)]
        elif r0.size == d0.size:
            hr1 = fock[np.ix_(d0, r0)]
            sr1 = ovlp[np.ix_(d0, r0)]
        else:
            raise GDFTValidationError(
                "right_bulk_ao is required when len(right_ao) != len(dev_ao)",
                code=ffi.GDFT_ERR_PARAM,
                field="right_bulk_ao",
            )
        return cls(
            h_d=fock[np.ix_(d0, d0)],
            s_d=ovlp[np.ix_(d0, d0)],
            hl0=fock[np.ix_(l0, l0)],
            sl0=ovlp[np.ix_(l0, l0)],
            hl1=hl1,
            sl1=sl1,
            v_dl=fock[np.ix_(d0, l0)],
            s_dl=ovlp[np.ix_(d0, l0)],
            hr0=fock[np.ix_(r0, r0)],
            sr0=ovlp[np.ix_(r0, r0)],
            hr1=hr1,
            sr1=sr1,
            v_dr=fock[np.ix_(d0, r0)],
            s_dr=ovlp[np.ix_(d0, r0)],
            cfg=cfg,
        )

    def spectrum(self, energies: Any, return_channels: bool = False) -> SpectrumResult:
        r"""Compute transmission :math:`T(E)`, projected :math:`\mathrm{DOS}(E)`, and optional eigenchannels.

        Args:
            energies: Real energy grid in Hartree, shape ``(n_e,)``.
            return_channels: When ``True``, compute eigenchannel transmissions ``(n_e, nd)``.

        Returns:
            ``SpectrumResult`` over ``energies``.
        """
        return spectrum(
            self.h_d,
            self.hl0,
            self.hl1,
            self.v_dl,
            self.hr0,
            self.hr1,
            self.v_dr,
            energies,
            s_d=self.s_d,
            sl0=self.sl0,
            sl1=self.sl1,
            s_dl=self.s_dl,
            sr0=self.sr0,
            sr1=self.sr1,
            s_dr=self.s_dr,
            cfg=self.cfg,
            return_channels=return_channels,
        )

    def iv(self, e_fermi: float, biases: Any) -> np.ndarray:
        """Compute non-equilibrium Landauer-Buttiker :math:`I(V)` in atomic units.

        Args:
            e_fermi: Fermi energy :math:`E_F` in Hartree.
            biases: Bias voltages ``V`` in Hartree, shape ``(n_bias,)``.

        Returns:
            Currents :math:`I(V)` in atomic units, shape ``(n_bias,)``.
        """
        return iv_curve(
            self.h_d,
            self.hl0,
            self.hl1,
            self.v_dl,
            self.hr0,
            self.hr1,
            self.v_dr,
            e_fermi,
            biases,
            s_d=self.s_d,
            sl0=self.sl0,
            sl1=self.sl1,
            s_dl=self.s_dl,
            sr0=self.sr0,
            sr1=self.sr1,
            s_dr=self.s_dr,
            cfg=self.cfg,
        )

    def conductance(self, e_fermi: float) -> float:
        r"""Evaluate linear-response ballistic conductance :math:`G = (g_s / 2\pi) T(E_F)` in atomic units.

        Args:
            e_fermi: Fermi energy :math:`E_F` in Hartree.

        Returns:
            Ballistic conductance in atomic units.
        """
        spec = self.spectrum([float(e_fermi)], return_channels=False)
        return conductance(float(spec.trans[0]), spin_deg=self.cfg.spin_deg)

    def device_state(self, energy: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute ``(G^r, Gamma_L, Gamma_R)`` at a single energy ``E`` in Hartree.

        Args:
            energy: Real energy ``E`` in Hartree.

        Returns:
            Tuple ``(g_r, gamma_l, gamma_r)``, each of shape ``(nd, nd)`` (``complex128``).
        """
        gl, _ = surface_gf(self.hl0, self.hl1, energy, s0=self.sl0, s1=self.sl1, side=LEAD_LEFT, cfg=self.cfg)
        gr, _ = surface_gf(self.hr0, self.hr1, energy, s0=self.sr0, s1=self.sr1, side=LEAD_RIGHT, cfg=self.cfg)
        sig_l, gam_l = self_energy(self.v_dl, gl, energy, s_dl=self.s_dl, cfg=self.cfg, return_gamma=True)
        sig_r, gam_r = self_energy(self.v_dr, gr, energy, s_dl=self.s_dr, cfg=self.cfg, return_gamma=True)
        g_r = device_gf(self.h_d, energy, s_d=self.s_d, sigma_l=sig_l, sigma_r=sig_r, cfg=self.cfg)
        return g_r, gam_l, gam_r

    def loe_iets(
        self,
        e_fermi: float,
        omega: Any,
        ep_mats: Any,
        biases: Any | None = None,
    ) -> LOEResult:
        r"""Evaluate LOE inelastic conductance steps and IETS signal :math:`\mathrm{d}^2 I / \mathrm{d}V^2` at :math:`E_F`.

        Args:
            e_fermi: Fermi energy :math:`E_F` in Hartree.
            omega: Vibrational energies :math:`\hbar\omega_\lambda > 0` in Hartree, shape ``(n_modes,)``.
            ep_mats: Electron-phonon coupling matrices ``M^lambda``, shape ``(n_modes, nd, nd)``.
            biases: Optional bias voltages ``V`` in Hartree, shape ``(n_bias,)``.

        Returns:
            ``LOEResult`` containing ``gamma_sym``, ``gamma_asym``, ``dg_inel``, and ``iets``.
        """
        g_r, gam_l, gam_r = self.device_state(e_fermi)
        return loe_iets(g_r, gam_l, gam_r, omega, ep_mats, biases=biases, cfg=self.cfg)


__all__ = [
    "G0_AU",
    "LEAD_LEFT",
    "LEAD_RIGHT",
    "NEGF",
    "LOEResult",
    "NEGFConfig",
    "SpectrumResult",
    "TransPointResult",
    "conductance",
    "device_gf",
    "iv_curve",
    "loe_iets",
    "self_energy",
    "spectrum",
    "surface_gf",
    "trans_point",
]
