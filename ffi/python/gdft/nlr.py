r"""Native C11 quadratic and cubic optical response (:math:`\beta`, :math:`\gamma`, SHG, EOPE, TPA, ORD, ECD, MCD).

All dynamic polarizabilities, hyperpolarizabilities (:math:`\beta`, :math:`\gamma`), TPA tensors, and optical response quantities are returned in atomic units; ORD specific optical rotation is additionally reported in :math:`\mathrm{deg}\,\mathrm{dm}^{-1}\,(\mathrm{g}/\mathrm{mL})^{-1}`.
"""

from __future__ import annotations

import ctypes
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import _ffi as ffi
from ._bridge import require_lib_gdft
from ._units import BOHR, HARTREE_CM
from .ad import _c_job_mf
from .errors import GDFTValidationError, check_rc
from .scf import _resolve_nthreads, _SCFBase

_GAUGE_MAP: dict[str, int] = {
    "len": ffi.GDFT_NLR_LEN,
    "length": ffi.GDFT_NLR_LEN,
    "vel": ffi.GDFT_NLR_VEL,
    "velocity": ffi.GDFT_NLR_VEL,
    "modvel": ffi.GDFT_NLR_MODVEL,
    "mvg": ffi.GDFT_NLR_MODVEL,
}

_AVOGADRO: float = 6.02214076e23
_BOHR_CM: float = BOHR * 1.0e-8
_ORD_PREF_NU2: float = 28800.0 * (math.pi**2) * _AVOGADRO * (_BOHR_CM**4)


def _as_f64_ptr(arr: np.ndarray) -> ctypes.POINTER(ctypes.c_double):
    """Return a ctypes double pointer to a contiguous float64 NumPy array."""
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _resolve_gauge(gauge: str | int) -> int:
    """Resolve a gauge selector string or enum value into a C ``gdft_nlr_gauge`` integer."""
    if isinstance(gauge, int):
        if gauge in (ffi.GDFT_NLR_LEN, ffi.GDFT_NLR_VEL, ffi.GDFT_NLR_MODVEL):
            return gauge
        raise GDFTValidationError(f"invalid gauge enum {gauge}", code=ffi.GDFT_ERR_PARAM, field="gauge")
    key = str(gauge).strip().lower()
    if key not in _GAUGE_MAP:
        raise GDFTValidationError(
            f"unknown gauge '{gauge}' (expected 'len', 'vel', or 'modvel')",
            code=ffi.GDFT_ERR_PARAM,
            field="gauge",
        )
    return _GAUGE_MAP[key]


@dataclass
class NLRConfig:
    """Tunable solver configuration mirroring C ``gdft_nlr_cfg``.

    Attributes:
        resp_tol: TD-CPHF / CPHF Krylov relative residual tolerance (default ``1e-10``).
        resp_max_iter: Maximum Krylov linear solver iterations (default ``64``).
        resp_subspace: Maximum Krylov subspace dimension parameter (default ``32``).
        n_states: Number of lowest singlet TD-SCF states for TPA, ECD, and MCD (default ``8``).
        damping: Lorentzian damping parameter in Hartree for damped response (default ``0.0``).
        gauge: Electric-dipole gauge selector (``'len'``, ``'vel'``, or ``'modvel'``; default ``'modvel'``).
        res_slop: Krylov acceptance multiplier >= 1.0 (default ``10.0``).
        diag_flr: Krylov diagonal preconditioner floor in Hartree (default ``1e-12``).
        dir_flr: Krylov candidate direction drop threshold (default ``1e-12``).
        rank_flr: Krylov Gram eigendecomposition rank cutoff (default ``1e-12``).
        xc_fd_step: Central finite-difference step for 3rd and 4th XC derivatives (default ``1e-5``).
        mcd_deg_cut: Near-degeneracy energy denominator cutoff in Hartree for MCD B-term (default ``1e-6``).
        op_cap: Maximum simultaneous trial vectors per TD-SCF operator batch (default ``16``).
        tk_blk: Auxiliary fitting block size for DF transition-exchange contractions (default ``64``).
        xc_blk: Grid point block size for XC response contractions (default ``64``).
        freq_cut: Minimum non-zero optical frequency magnitude in Hartree for ORD (default ``1e-12``).
        freq_eq: Frequency deduplication equality tolerance in Hartree for hyperpolarizability (default ``1e-14``).
        origin: Optional explicit gauge origin ``(x, y, z)`` in bohr; ``None`` uses nuclear charge center.
        nthreads: OpenMP thread count; ``0`` uses the default runtime thread count.
    """

    resp_tol: float = 1e-10
    resp_max_iter: int = 64
    resp_subspace: int = 32
    n_states: int = 8
    damping: float = 0.0
    gauge: str = "modvel"
    res_slop: float = 10.0
    diag_flr: float = 1e-12
    dir_flr: float = 1e-12
    rank_flr: float = 1e-12
    xc_fd_step: float = 1e-5
    mcd_deg_cut: float = 1e-6
    op_cap: int = 16
    tk_blk: int = 64
    xc_blk: int = 64
    freq_cut: float = 1e-12
    freq_eq: float = 1e-14
    origin: tuple[float, float, float] | None = None
    nthreads: int = 0

    def to_c(self, *, nthreads: int = 0) -> ffi.gdft_nlr_cfg:
        """Convert this configuration into a populated C ``gdft_nlr_cfg`` structure.

        Args:
            nthreads: Optional resolved OpenMP thread count override when ``self.nthreads == 0``.

        Returns:
            Populated ``ffi.gdft_nlr_cfg`` ctypes struct.
        """
        c = ffi.gdft_nlr_cfg()
        require_lib_gdft().gdft_nlr_cfg_init(ctypes.byref(c))
        c.resp_tol = float(self.resp_tol)
        c.resp_max_iter = int(self.resp_max_iter)
        c.resp_subspace = int(self.resp_subspace)
        c.n_states = int(self.n_states)
        c.damping = float(self.damping)
        c.gauge = _resolve_gauge(self.gauge)
        c.res_slop = float(self.res_slop)
        c.diag_flr = float(self.diag_flr)
        c.dir_flr = float(self.dir_flr)
        c.rank_flr = float(self.rank_flr)
        c.xc_fd_step = float(self.xc_fd_step)
        c.mcd_deg_cut = float(self.mcd_deg_cut)
        c.op_cap = int(self.op_cap)
        c.tk_blk = int(self.tk_blk)
        c.xc_blk = int(self.xc_blk)
        c.freq_cut = float(self.freq_cut)
        c.freq_eq = float(self.freq_eq)
        if self.origin is not None:
            if len(self.origin) != 3:
                raise GDFTValidationError("origin must have length 3", code=ffi.GDFT_ERR_PARAM, field="origin")
            c.origin[0] = float(self.origin[0])
            c.origin[1] = float(self.origin[1])
            c.origin[2] = float(self.origin[2])
            c.use_origin = 1
        else:
            c.use_origin = 0
        c.nthreads = int(self.nthreads) if self.nthreads > 0 else int(nthreads)
        return c


def default_config() -> NLRConfig:
    """Return an ``NLRConfig`` populated directly from C11 ``gdft_nlr_cfg_init`` defaults.

    Returns:
        ``NLRConfig`` instance matching the compiled C library defaults.
    """
    c = ffi.gdft_nlr_cfg()
    require_lib_gdft().gdft_nlr_cfg_init(ctypes.byref(c))
    inv_gauge = {ffi.GDFT_NLR_LEN: "len", ffi.GDFT_NLR_VEL: "vel", ffi.GDFT_NLR_MODVEL: "modvel"}
    return NLRConfig(
        resp_tol=float(c.resp_tol),
        resp_max_iter=int(c.resp_max_iter),
        resp_subspace=int(c.resp_subspace),
        n_states=int(c.n_states),
        damping=float(c.damping),
        gauge=inv_gauge.get(int(c.gauge), "modvel"),
        res_slop=float(c.res_slop),
        diag_flr=float(c.diag_flr),
        dir_flr=float(c.dir_flr),
        rank_flr=float(c.rank_flr),
        xc_fd_step=float(c.xc_fd_step),
        mcd_deg_cut=float(c.mcd_deg_cut),
        op_cap=int(c.op_cap),
        tk_blk=int(c.tk_blk),
        xc_blk=int(c.xc_blk),
        freq_cut=float(c.freq_cut),
        freq_eq=float(c.freq_eq),
        origin=None,
        nthreads=int(c.nthreads),
    )


@dataclass
class BetaResult:
    r"""First hyperpolarizability and dynamic polarizability result in atomic units.

    Attributes:
        omega1: First incident optical frequency in Hartree.
        omega2: Second incident optical frequency in Hartree.
        alpha_w1: Dynamic polarizability :math:`\alpha(-\omega_1; \omega_1)`, shape ``(3, 3)`` in a.u.
        alpha_w2: Dynamic polarizability :math:`\alpha(-\omega_2; \omega_2)`, shape ``(3, 3)`` in a.u.
        alpha_ws: Dynamic polarizability :math:`\alpha(-\omega_\sigma; \omega_\sigma)`, shape ``(3, 3)`` in a.u.
        beta: First hyperpolarizability :math:`\beta_{ijk}(-\omega_\sigma; \omega_1, \omega_2)`, shape ``(3, 3, 3)`` in a.u.
        beta_vec: Vector projection ``beta_i`` of shape ``(3,)`` in a.u.
        beta_tot: Euclidean norm ``||beta_vec||_2`` in a.u.
    """

    omega1: float
    omega2: float
    alpha_w1: np.ndarray
    alpha_w2: np.ndarray
    alpha_ws: np.ndarray
    beta: np.ndarray
    beta_vec: np.ndarray
    beta_tot: float


@dataclass
class GammaResult:
    r"""Static second hyperpolarizability result in atomic units.

    Attributes:
        alpha: Static polarizability :math:`\alpha_{ij}(0; 0)`, shape ``(3, 3)`` in a.u.
        beta: Static first hyperpolarizability :math:`\beta_{ijk}(0; 0, 0)`, shape ``(3, 3, 3)`` in a.u.
        gamma: Static second hyperpolarizability :math:`\gamma_{ijkl}(0; 0, 0, 0)`, shape ``(3, 3, 3, 3)`` in a.u.
        gamma_iso: Isotropic average ``gamma_bar`` in a.u.
    """

    alpha: np.ndarray
    beta: np.ndarray
    gamma: np.ndarray
    gamma_iso: float


@dataclass
class ORDResult:
    r"""Frequency-dependent optical rotation dispersion (ORD) result.

    Attributes:
        omega: Incident optical frequency in Hartree.
        g_prime: Electric-dipole magnetic-dipole Rosenfeld tensor :math:`G'_{ij}(\omega)`, shape ``(3, 3)`` in a.u.
        beta_opt: Isotropic optical rotation parameter :math:`-\mathrm{Tr}(G') / (3\omega)` in a.u.
        alpha_iso: Isotropic dynamic polarizability :math:`\mathrm{Tr}(\alpha(-\omega; \omega)) / 3` in a.u.
        specific_rotation: Specific optical rotation :math:`[\alpha]_\omega` in :math:`\mathrm{deg}\,\mathrm{dm}^{-1}\,(\mathrm{g}/\mathrm{mL})^{-1}`.
    """

    omega: float
    g_prime: np.ndarray
    beta_opt: float
    alpha_iso: float
    specific_rotation: float


@dataclass
class TPACDResult:
    r"""Excited-state TPA, ECD, and MCD nonlinear optical properties in atomic units.

    Attributes:
        n_states: Number of solved singlet excited states.
        exc_e: Singlet excitation energies in Hartree, shape ``(n_states,)``.
        osc: Dipole oscillator strengths (dimensionless), shape ``(n_states,)``.
        rot_len: ECD rotatory strengths in length gauge in a.u., shape ``(n_states,)``.
        rot_vel: ECD rotatory strengths in velocity gauge in a.u., shape ``(n_states,)``.
        tpa_tensor: Symmetric TPA transition tensors :math:`S_{ab}^{0 \to n}` in a.u., shape ``(n_states, 3, 3)``.
        tpa_lin: Linearly polarized TPA strengths ``delta_TPA^lin`` in a.u., shape ``(n_states,)``.
        tpa_circ: Circularly polarized TPA strengths ``delta_TPA^circ`` in a.u., shape ``(n_states,)``.
        mcd_b: MCD Faraday B-terms in a.u., shape ``(n_states,)``.
    """

    n_states: int
    exc_e: np.ndarray
    osc: np.ndarray
    rot_len: np.ndarray
    rot_vel: np.ndarray
    tpa_tensor: np.ndarray
    tpa_lin: np.ndarray
    tpa_circ: np.ndarray
    mcd_b: np.ndarray


def _molar_mass_amu(mf: _SCFBase) -> float:
    """Return the molecular mass in amu (g/mol) from ``mf.mol``."""
    masses = mf.mol.atom_mass_list()
    return float(np.sum(masses))


def _prep_job(mf: _SCFBase, cfg: NLRConfig) -> tuple[Any, Any, Any, Any, int]:
    """Build a C ``gdft_job`` handle from a closed-shell SCF object and ``NLRConfig``."""
    if getattr(mf, "unrestricted", False) or int(mf.mol.spin) != 0:
        raise GDFTValidationError("nonlinear response requires a closed-shell RHF/RKS object", field="mf")
    nth = _resolve_nthreads(cfg.nthreads)
    job, inp, func, buf = _c_job_mf(mf, nthreads=nth)
    if getattr(mf, "grid_level", 0):
        job.grid_lvl = int(mf.grid_level)
    return job, inp, func, buf, nth


class NLR:
    """Closed-shell nonlinear and chiroptical optical response driver over C11 ``libgdft``.

    Computes static and dynamic first hyperpolarizabilities (static, EOPE, SHG, SFG),
    static second hyperpolarizability ``gamma``, gauge-invariant optical rotation dispersion
    (ORD), two-photon absorption (TPA), electronic circular dichroism (ECD), and magnetic
    circular dichroism (MCD) Faraday B-terms.
    """

    def __init__(self, mf: _SCFBase, cfg: NLRConfig | None = None) -> None:
        """Initialize the nonlinear response driver for a closed-shell SCF/DFT object.

        Args:
            mf: Closed-shell ``RHF`` or ``RKS`` mean-field object.
            cfg: Optional ``NLRConfig``; ``None`` loads C11 ``gdft_nlr_cfg_init`` defaults.
        """
        self.mf = mf
        self.mol = mf.mol
        self.cfg = default_config() if cfg is None else cfg

    def beta(self, omega1: float = 0.0, omega2: float = 0.0) -> BetaResult:
        r"""Compute first hyperpolarizability :math:`\beta(-\omega_\sigma; \omega_1, \omega_2)` in a.u.

        Args:
            omega1: First incident frequency in Hartree (default ``0.0``).
            omega2: Second incident frequency in Hartree (default ``0.0``).

        Returns:
            ``BetaResult`` containing ``beta`` (3, 3, 3), ``beta_vec`` (3,), ``beta_tot``,
            and dynamic polarizabilities ``alpha_w1``, ``alpha_w2``, ``alpha_ws``.
        """
        lib = require_lib_gdft()
        job, _inp, func, _buf, nth = _prep_job(self.mf, self.cfg)
        try:
            c_cfg = self.cfg.to_c(nthreads=nth)
            c_res = ffi.gdft_nlr_beta_res()
            rc = lib.gdft_nlr_beta(
                ctypes.byref(job),
                ctypes.byref(c_cfg),
                ctypes.c_double(float(omega1)),
                ctypes.c_double(float(omega2)),
                ctypes.byref(c_res),
            )
            check_rc(rc)
            return BetaResult(
                omega1=float(c_res.omega1),
                omega2=float(c_res.omega2),
                alpha_w1=np.array(c_res.alpha_w1, dtype=np.float64).reshape(3, 3),
                alpha_w2=np.array(c_res.alpha_w2, dtype=np.float64).reshape(3, 3),
                alpha_ws=np.array(c_res.alpha_ws, dtype=np.float64).reshape(3, 3),
                beta=np.array(c_res.beta, dtype=np.float64).reshape(3, 3, 3),
                beta_vec=np.array(c_res.beta_vec, dtype=np.float64),
                beta_tot=float(c_res.beta_tot),
            )
        finally:
            if func:
                lib.gdft_func_close(func)

    def shg(self, omega: float) -> BetaResult:
        r"""Compute Second Harmonic Generation :math:`\beta(-2\omega; \omega, \omega)` in a.u.

        Args:
            omega: Incident optical frequency in Hartree.

        Returns:
            ``BetaResult`` evaluated at ``omega1 = omega2 = omega``.
        """
        return self.beta(omega, omega)

    def eope(self, omega: float) -> BetaResult:
        r"""Compute Electro-Optic Pockels Effect :math:`\beta(-\omega; \omega, 0)` in a.u.

        Args:
            omega: Incident optical frequency in Hartree.

        Returns:
            ``BetaResult`` evaluated at :math:`\omega_1 = \omega, \omega_2 = 0`.
        """
        return self.beta(omega, 0.0)

    def gamma(self) -> GammaResult:
        r"""Compute static second hyperpolarizability :math:`\gamma(0; 0, 0, 0)` in a.u.

        Returns:
            ``GammaResult`` containing static ``alpha`` (3, 3), ``beta`` (3, 3, 3),
            ``gamma`` (3, 3, 3, 3), and isotropic ``gamma_iso`` in atomic units.
        """
        lib = require_lib_gdft()
        job, _inp, func, _buf, nth = _prep_job(self.mf, self.cfg)
        try:
            c_cfg = self.cfg.to_c(nthreads=nth)
            c_res = ffi.gdft_nlr_gamma_res()
            rc = lib.gdft_nlr_gamma(ctypes.byref(job), ctypes.byref(c_cfg), ctypes.byref(c_res))
            check_rc(rc)
            return GammaResult(
                alpha=np.array(c_res.alpha, dtype=np.float64).reshape(3, 3),
                beta=np.array(c_res.beta, dtype=np.float64).reshape(3, 3, 3),
                gamma=np.array(c_res.gamma, dtype=np.float64).reshape(3, 3, 3, 3),
                gamma_iso=float(c_res.gamma_iso),
            )
        finally:
            if func:
                lib.gdft_func_close(func)

    def ord(self, omega: float, *, gauge: str | None = None) -> ORDResult:
        r"""Compute frequency-dependent Optical Rotation Dispersion (ORD) tensor :math:`G'(\omega)`.

        Args:
            omega: Non-zero incident optical frequency in Hartree.
            gauge: Optional gauge override (``'len'``, ``'vel'``, or ``'modvel'``).

        Returns:
            ``ORDResult`` containing Rosenfeld tensor ``g_prime`` (3, 3) in a.u.,
            ``beta_opt`` in a.u., ``alpha_iso`` in a.u., and ``specific_rotation`` in
            :math:`\mathrm{deg}\,\mathrm{dm}^{-1}\,(\mathrm{g}/\mathrm{mL})^{-1}`.
        """
        if abs(float(omega)) < 1e-12:
            raise GDFTValidationError("ORD frequency omega must be non-zero", code=ffi.GDFT_ERR_PARAM, field="omega")
        lib = require_lib_gdft()
        job, _inp, func, _buf, nth = _prep_job(self.mf, self.cfg)
        try:
            c_cfg = self.cfg.to_c(nthreads=nth)
            if gauge is not None:
                c_cfg.gauge = _resolve_gauge(gauge)
            c_res = ffi.gdft_nlr_ord_res()
            rc = lib.gdft_nlr_ord(
                ctypes.byref(job),
                ctypes.byref(c_cfg),
                ctypes.c_double(float(omega)),
                ctypes.byref(c_res),
            )
            check_rc(rc)
            mass = _molar_mass_amu(self.mf)
            nu_cm = float(omega) * HARTREE_CM
            spec_rot = (_ORD_PREF_NU2 * (nu_cm**2) / mass) * float(c_res.beta_opt) if mass > 0.0 else 0.0
            return ORDResult(
                omega=float(c_res.omega),
                g_prime=np.array(c_res.g_prime, dtype=np.float64).reshape(3, 3),
                beta_opt=float(c_res.beta_opt),
                alpha_iso=float(c_res.alpha_iso),
                specific_rotation=float(spec_rot),
            )
        finally:
            if func:
                lib.gdft_func_close(func)

    def tpa_cd(self, *, n_states: int | None = None) -> TPACDResult:
        """Compute excited-state TPA tensors, ECD rotatory strengths, and MCD Faraday B-terms.

        Args:
            n_states: Optional override for the number of lowest singlet TD-SCF states.

        Returns:
            ``TPACDResult`` containing excitation energies, oscillator strengths, length and
            velocity ECD rotatory strengths, symmetric TPA transition tensors, linear and
            circular TPA strengths, and MCD Faraday B-terms in atomic units.
        """
        lib = require_lib_gdft()
        job, _inp, func, _buf, nth = _prep_job(self.mf, self.cfg)
        try:
            c_cfg = self.cfg.to_c(nthreads=nth)
            if n_states is not None:
                c_cfg.n_states = int(n_states)
            cap = int(c_cfg.n_states)
            if cap <= 0:
                raise GDFTValidationError("n_states must be positive", code=ffi.GDFT_ERR_PARAM, field="n_states")
            exc_e = np.empty(cap, dtype=np.float64)
            osc = np.empty(cap, dtype=np.float64)
            rot_len = np.empty(cap, dtype=np.float64)
            rot_vel = np.empty(cap, dtype=np.float64)
            tpa_tensor = np.empty((cap, 9), dtype=np.float64)
            tpa_lin = np.empty(cap, dtype=np.float64)
            tpa_circ = np.empty(cap, dtype=np.float64)
            mcd_b = np.empty(cap, dtype=np.float64)

            c_res = ffi.gdft_nlr_spec_res()
            c_res.exc_e = _as_f64_ptr(exc_e)
            c_res.osc = _as_f64_ptr(osc)
            c_res.rot_len = _as_f64_ptr(rot_len)
            c_res.rot_vel = _as_f64_ptr(rot_vel)
            c_res.tpa_tensor = _as_f64_ptr(tpa_tensor)
            c_res.tpa_lin = _as_f64_ptr(tpa_lin)
            c_res.tpa_circ = _as_f64_ptr(tpa_circ)
            c_res.mcd_b = _as_f64_ptr(mcd_b)

            rc = lib.gdft_nlr_tpa_cd(ctypes.byref(job), ctypes.byref(c_cfg), ctypes.byref(c_res))
            check_rc(rc)
            ns = int(c_res.n_states)
            return TPACDResult(
                n_states=ns,
                exc_e=exc_e[:ns].copy(),
                osc=osc[:ns].copy(),
                rot_len=rot_len[:ns].copy(),
                rot_vel=rot_vel[:ns].copy(),
                tpa_tensor=tpa_tensor[:ns].reshape(ns, 3, 3).copy(),
                tpa_lin=tpa_lin[:ns].copy(),
                tpa_circ=tpa_circ[:ns].copy(),
                mcd_b=mcd_b[:ns].copy(),
            )
        finally:
            if func:
                lib.gdft_func_close(func)


def hyperpolar_beta(
    mf: _SCFBase,
    omega1: float = 0.0,
    omega2: float = 0.0,
    *,
    cfg: NLRConfig | None = None,
) -> BetaResult:
    r"""Compute first hyperpolarizability :math:`\beta(-\omega_\sigma; \omega_1, \omega_2)` in atomic units.

    Args:
        mf: Closed-shell ``RHF`` or ``RKS`` mean-field object.
        omega1: First incident frequency in Hartree (default ``0.0``).
        omega2: Second incident frequency in Hartree (default ``0.0``).
        cfg: Optional ``NLRConfig`` solver configuration.

    Returns:
        ``BetaResult`` containing ``beta``, ``beta_vec``, ``beta_tot``, and dynamic polarizabilities.
    """
    return NLR(mf, cfg=cfg).beta(omega1, omega2)


def hyperpolar_gamma(mf: _SCFBase, *, cfg: NLRConfig | None = None) -> GammaResult:
    r"""Compute static second hyperpolarizability :math:`\gamma(0; 0, 0, 0)` in atomic units.

    Args:
        mf: Closed-shell ``RHF`` or ``RKS`` mean-field object.
        cfg: Optional ``NLRConfig`` solver configuration.

    Returns:
        ``GammaResult`` containing static ``alpha``, ``beta``, ``gamma``, and ``gamma_iso``.
    """
    return NLR(mf, cfg=cfg).gamma()


def optical_rotation(
    mf: _SCFBase,
    omega: float,
    *,
    gauge: str | None = None,
    cfg: NLRConfig | None = None,
) -> ORDResult:
    """Compute frequency-dependent optical rotation dispersion (ORD) tensor and specific rotation.

    Args:
        mf: Closed-shell ``RHF`` or ``RKS`` mean-field object.
        omega: Non-zero incident frequency in Hartree.
        gauge: Optional gauge override (``'len'``, ``'vel'``, or ``'modvel'``).
        cfg: Optional ``NLRConfig`` solver configuration.

    Returns:
        ``ORDResult`` containing Rosenfeld tensor ``g_prime``, ``beta_opt``, and ``specific_rotation``.
    """
    return NLR(mf, cfg=cfg).ord(omega, gauge=gauge)


def tpa_cd(mf: _SCFBase, *, n_states: int | None = None, cfg: NLRConfig | None = None) -> TPACDResult:
    """Compute excited-state TPA tensors, ECD rotatory strengths, and MCD Faraday B-terms.

    Args:
        mf: Closed-shell ``RHF`` or ``RKS`` mean-field object.
        n_states: Optional override for the number of singlet TD-SCF states.
        cfg: Optional ``NLRConfig`` solver configuration.

    Returns:
        ``TPACDResult`` containing excitation energies, oscillator strengths, ECD, TPA, and MCD results.
    """
    return NLR(mf, cfg=cfg).tpa_cd(n_states=n_states)


__all__ = [
    "NLR",
    "BetaResult",
    "GammaResult",
    "NLRConfig",
    "ORDResult",
    "TPACDResult",
    "default_config",
    "hyperpolar_beta",
    "hyperpolar_gamma",
    "optical_rotation",
    "tpa_cd",
]
