r"""Native C11 float64 sparse :math:`O(N)` anharmonic phonons, SSCHA, and Wannier EPW / Migdal-Eliashberg.

Provides sparse triplet/quadruplet 3rd/4th-order anharmonic force-constant Acoustic Sum Rule
(ASR) projection, mode Gruneisen parameters, 3-phonon scattering linewidths, Relaxation-Time
Approximation (RTA) lattice thermal conductivity, Stochastic Self-Consistent Harmonic
Approximation (SSCHA) ensemble sampling, variational free energy, analytical gradients, and
self-consistent solver, plus sparse double-Fourier Wannier electron-phonon interpolation,
Eliashberg spectral function :math:`\alpha^2 F(\omega)`, Allen-Dynes / McMillan :math:`T_c`, and isotropic
Matsubara Migdal-Eliashberg superconductivity gap solver.
All energies, frequencies, forces, and force constants use atomic units (Hartree, bohr, m_e);
temperatures use Kelvin.
"""

from __future__ import annotations

import ctypes
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from .. import _ffi as ffi
from .. import _units
from .._bridge import require_lib_gdft
from .._intor import get_blas_ptr
from ..errors import GDFTValidationError, check_rc
from ..gto import Mole
from ..scf import _resolve_nthreads

_BLAS_CACHE: Any = None


def _blas_ptr() -> Any:
    global _BLAS_CACHE
    if _BLAS_CACHE is None:
        _BLAS_CACHE = get_blas_ptr(Mole(atom="H 0 0 0", basis="sto-3g", spin=1).build())
    return _BLAS_CACHE


_FORCE_CB_T = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_void_p,
)

SMEAR_LORENTZ: int = int(ffi.GDFT_ANHARM_SMEAR_LORENTZ)
SMEAR_GAUSS: int = int(ffi.GDFT_ANHARM_SMEAR_GAUSS)

_HBAR_JS: float = _units.HARTREE_J / (2.0 * float(np.pi) * _units.AU_MHZ * 1.0e6)
_KB_JK: float = _units.HARTREE_J / _units.AU_KELVIN
_BOHR_M: float = _units.BOHR * 1.0e-10
AU_KAPPA_WMK: float = (_KB_JK * _units.HARTREE_J) / (_BOHR_M * _HBAR_JS)


def _as_f64(arr: Any, name: str, ndim: int | None = None, shape: tuple[int, ...] | None = None) -> np.ndarray:
    out = np.ascontiguousarray(arr, dtype=np.float64)
    if ndim is not None and out.ndim != ndim:
        raise GDFTValidationError(f"{name} must be {ndim}D, got {out.ndim}D", code=ffi.GDFT_ERR_PARAM, field=name)
    if shape is not None and out.shape != shape:
        raise GDFTValidationError(
            f"{name} must have shape {shape}, got {out.shape}", code=ffi.GDFT_ERR_PARAM, field=name
        )
    if out.size == 0 or not np.all(np.isfinite(out)):
        raise GDFTValidationError(f"{name} must be non-empty and finite", code=ffi.GDFT_ERR_PARAM, field=name)
    return out


def _as_i32(arr: Any, name: str, shape: tuple[int, ...] | None = None) -> np.ndarray:
    out = np.ascontiguousarray(arr, dtype=np.int32)
    if shape is not None and out.shape != shape:
        raise GDFTValidationError(
            f"{name} must have shape {shape}, got {out.shape}", code=ffi.GDFT_ERR_PARAM, field=name
        )
    if out.size == 0:
        raise GDFTValidationError(f"{name} must be non-empty", code=ffi.GDFT_ERR_PARAM, field=name)
    return out


def _as_c128(arr: Any, name: str, shape: tuple[int, ...] | None = None) -> np.ndarray:
    out = np.ascontiguousarray(arr, dtype=np.complex128)
    if shape is not None and out.shape != shape:
        raise GDFTValidationError(
            f"{name} must have shape {shape}, got {out.shape}", code=ffi.GDFT_ERR_PARAM, field=name
        )
    if out.size == 0 or not np.all(np.isfinite(out)):
        raise GDFTValidationError(f"{name} must be non-empty and finite", code=ffi.GDFT_ERR_PARAM, field=name)
    return out


def _f64_ptr(arr: np.ndarray | None) -> Any:
    if arr is None:
        return None
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _i32_ptr(arr: np.ndarray | None) -> Any:
    if arr is None:
        return None
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))


def _c128_ptr(arr: np.ndarray | None) -> Any:
    if arr is None:
        return None
    return arr.view(np.float64).ctypes.data_as(ctypes.POINTER(ctypes.c_double))


@dataclass
class AnharmConfig:
    r"""Configurable tolerances and solver limits mirroring C11 ``gdft_anharm_cfg``.

    Attributes:
        temp_k: Temperature in Kelvin (default ``300.0``).
        smear: Energy conservation smearing width in Hartree (default ``1e-3``).
        smear_kind: Smearing kernel (``SMEAR_GAUSS`` or ``SMEAR_LORENTZ``, default ``SMEAR_GAUSS``).
        sscha_samples: Number of SSCHA stochastic configurations (default ``256``).
        sscha_max_iter: Maximum SSCHA self-consistent iterations (default ``64``).
        sscha_tol: SSCHA frequency convergence tolerance in Hartree (default ``1e-6``).
        sscha_step: SSCHA force-constant update step size (default ``0.25``).
        mu_star: Morel-Anderson Coulomb pseudopotential (default ``0.1``).
        n_matsubara: Number of positive fermionic Matsubara frequencies (default ``64``).
        me_tol: Migdal-Eliashberg gap convergence tolerance in Hartree (default ``1e-8``).
        me_max_iter: Maximum Migdal-Eliashberg fixed-point iterations (default ``256``).
        me_mix: Migdal-Eliashberg linear mixing factor (default ``0.5``).
        freq_cut: Low-frequency acoustic cutoff in Hartree (default ``1e-6``).
        asr_tol: Iterative ASR projection tolerance (default ``1e-12``).
        asr_max_iter: Maximum iterative ASR passes when symmetrized (default ``64``).
        seed: Deterministic xoshiro256** PRNG seed (default ``42``).
        nthreads: OpenMP thread count (default ``0`` resolves via OMP_NUM_THREADS or os.cpu_count()).
        exp_clamp: Exponential argument clamp for Bose/Gaussian kernels (default ``512.0``).
        delta_init: Default initial Migdal-Eliashberg gap guess in Hartree (default ``1e-3``).
        taylor_cut: Small-argument Taylor cutoff for mode heat capacity (default ``1e-4``).
        deg_cut: Relative frequency degeneracy cutoff in SSCHA :math:`\Lambda` (default ``1e-10``).
        diag_floor: Diagonal curvature floor for SSCHA centroid step (default ``1e-6``).
    """

    temp_k: float = 300.0
    smear: float = 1e-3
    smear_kind: int = SMEAR_GAUSS
    sscha_samples: int = 256
    sscha_max_iter: int = 64
    sscha_tol: float = 1e-6
    sscha_step: float = 0.25
    mu_star: float = 0.1
    n_matsubara: int = 64
    me_tol: float = 1e-8
    me_max_iter: int = 256
    me_mix: float = 0.5
    freq_cut: float = 1e-6
    asr_tol: float = 1e-12
    asr_max_iter: int = 64
    seed: int = 42
    nthreads: int = 0
    exp_clamp: float = 512.0
    delta_init: float = 1e-3
    taylor_cut: float = 1e-4
    deg_cut: float = 1e-10
    diag_floor: float = 1e-6

    def as_c(self) -> Any:
        """Convert this configuration into a C ``gdft_anharm_cfg`` struct.

        Returns:
            Populated ``gdft_anharm_cfg`` ctypes structure.
        """
        lib = require_lib_gdft()
        c = ffi.gdft_anharm_cfg()
        lib.gdft_anharm_cfg_init(ctypes.byref(c))
        c.temp_k = float(self.temp_k)
        c.smear = float(self.smear)
        c.smear_kind = int(self.smear_kind)
        c.sscha_samples = int(self.sscha_samples)
        c.sscha_max_iter = int(self.sscha_max_iter)
        c.sscha_tol = float(self.sscha_tol)
        c.sscha_step = float(self.sscha_step)
        c.mu_star = float(self.mu_star)
        c.n_matsubara = int(self.n_matsubara)
        c.me_tol = float(self.me_tol)
        c.me_max_iter = int(self.me_max_iter)
        c.me_mix = float(self.me_mix)
        c.freq_cut = float(self.freq_cut)
        c.asr_tol = float(self.asr_tol)
        c.asr_max_iter = int(self.asr_max_iter)
        c.seed = int(self.seed)
        c.nthreads = _resolve_nthreads(self.nthreads)
        c.exp_clamp = float(self.exp_clamp)
        c.delta_init = float(self.delta_init)
        c.taylor_cut = float(self.taylor_cut)
        c.deg_cut = float(self.deg_cut)
        c.diag_floor = float(self.diag_floor)
        return c


@dataclass
class SSCHAResult:
    r"""Result container for self-consistent SSCHA optimization.

    Attributes:
        centroid: Converged centroid coordinates in bohr, shape ``(n_dof,)``.
        phi_aux: Converged auxiliary force-constant matrix in :math:`\mathrm{Ha}/\mathrm{bohr}^2`, shape ``(n_dof, n_dof)``.
        omega: Converged renormalized anharmonic frequencies in Hartree, shape ``(n_dof,)``.
        free_energy: Converged SSCHA variational free energy in Hartree.
        iters: Number of self-consistent iterations performed.
        converged: True if convergence criteria were satisfied.
    """

    centroid: np.ndarray
    phi_aux: np.ndarray
    omega: np.ndarray
    free_energy: float
    iters: int
    converged: bool


@dataclass
class TCResult:
    """Result container for Eliashberg moments and McMillan / Allen-Dynes T_c.

    Attributes:
        lam: Total electron-phonon coupling constant lambda.
        omega_log: Logarithmic average phonon frequency in Hartree.
        omega_2: RMS phonon frequency in Hartree.
        tc_mcmillan_k: McMillan critical temperature in Kelvin.
        tc_ad_k: Allen-Dynes critical temperature in Kelvin.
    """

    lam: float
    omega_log: float
    omega_2: float
    tc_mcmillan_k: float
    tc_ad_k: float


@dataclass
class EliashbergResult:
    r"""Result container for isotropic Matsubara Migdal-Eliashberg gap solver.

    Attributes:
        omega_n: Positive fermionic Matsubara frequencies in Hartree, shape ``(n_matsubara,)``.
        z_n: Mass renormalization function ``Z(i*omega_n)``, shape ``(n_matsubara,)``.
        delta_n: Superconducting gap function :math:`\Delta(i\omega_n)` in Hartree, shape ``(n_matsubara,)``.
        iters: Number of fixed-point iterations performed.
        converged: True if gap and Z converged within ``me_tol``.
    """

    omega_n: np.ndarray
    z_n: np.ndarray
    delta_n: np.ndarray
    iters: int
    converged: bool


def _cfg_ptr(cfg: AnharmConfig | None) -> tuple[Any, Any]:
    if cfg is None:
        return None, None
    c = cfg.as_c()
    return c, ctypes.byref(c)


def fc3_asr(
    idx_i: Any,
    idx_j: Any,
    idx_k: Any,
    val: Any,
    sym: bool = False,
    cfg: AnharmConfig | None = None,
) -> tuple[np.ndarray, float]:
    r"""Project sparse 3rd-order force constants onto the translational ASR subspace.

    Args:
        idx_i: First atom index per triplet, shape ``(nnz,)``.
        idx_j: Second atom index per triplet, shape ``(nnz,)``.
        idx_k: Third atom index per triplet, shape ``(nnz,)``.
        val: Input FC3 tensors in :math:`\mathrm{Ha}/\mathrm{bohr}^3`, shape ``(nnz, 3, 3, 3)`` or ``(nnz, 27)``.
        sym: Apply iterative symmetric ASR across all three atom indices when True.
        cfg: Optional ``AnharmConfig`` instance.

    Returns:
        Tuple ``(val_out, max_res)`` where ``val_out`` has the same shape as ``val`` and
        ``max_res`` is the maximum residual ``|sum_k Phi^(3)|``.
    """
    lib = require_lib_gdft()
    ii = _as_i32(idx_i, "idx_i").ravel()
    nnz = int(ii.size)
    ij = _as_i32(idx_j, "idx_j", shape=(nnz,))
    ik = _as_i32(idx_k, "idx_k", shape=(nnz,))
    v_in = _as_f64(val, "val")
    orig_shape = v_in.shape
    v_flat = v_in.reshape(nnz, 27)
    v_out = np.empty_like(v_flat)
    max_res = ctypes.c_double(0.0)
    _keep, cptr = _cfg_ptr(cfg)
    rc = lib.gdft_anharm_fc3_asr(
        nnz,
        _i32_ptr(ii),
        _i32_ptr(ij),
        _i32_ptr(ik),
        _f64_ptr(v_flat),
        int(bool(sym)),
        cptr,
        _f64_ptr(v_out),
        ctypes.byref(max_res),
    )
    check_rc(rc)
    return v_out.reshape(orig_shape), float(max_res.value)


def fc4_asr(
    idx_i: Any,
    idx_j: Any,
    idx_k: Any,
    idx_l: Any,
    val: Any,
    cfg: AnharmConfig | None = None,
) -> tuple[np.ndarray, float]:
    r"""Project sparse 4th-order force constants onto the translational ASR subspace.

    Args:
        idx_i: First atom index per quadruplet, shape ``(nnz,)``.
        idx_j: Second atom index per quadruplet, shape ``(nnz,)``.
        idx_k: Third atom index per quadruplet, shape ``(nnz,)``.
        idx_l: Fourth atom index per quadruplet, shape ``(nnz,)``.
        val: Input FC4 tensors in :math:`\mathrm{Ha}/\mathrm{bohr}^4`, shape ``(nnz, 3, 3, 3, 3)`` or ``(nnz, 81)``.
        cfg: Optional ``AnharmConfig`` instance.

    Returns:
        Tuple ``(val_out, max_res)`` where ``val_out`` has the same shape as ``val`` and
        ``max_res`` is the maximum residual ``|sum_l Phi^(4)|``.
    """
    lib = require_lib_gdft()
    ii = _as_i32(idx_i, "idx_i").ravel()
    nnz = int(ii.size)
    ij = _as_i32(idx_j, "idx_j", shape=(nnz,))
    ik = _as_i32(idx_k, "idx_k", shape=(nnz,))
    il = _as_i32(idx_l, "idx_l", shape=(nnz,))
    v_in = _as_f64(val, "val")
    orig_shape = v_in.shape
    v_flat = v_in.reshape(nnz, 81)
    v_out = np.empty_like(v_flat)
    max_res = ctypes.c_double(0.0)
    _keep, cptr = _cfg_ptr(cfg)
    rc = lib.gdft_anharm_fc4_asr(
        nnz,
        _i32_ptr(ii),
        _i32_ptr(ij),
        _i32_ptr(ik),
        _i32_ptr(il),
        _f64_ptr(v_flat),
        cptr,
        _f64_ptr(v_out),
        ctypes.byref(max_res),
    )
    check_rc(rc)
    return v_out.reshape(orig_shape), float(max_res.value)


def gruneisen(
    masses: Any,
    idx_i: Any,
    idx_j: Any,
    r_j: Any,
    r_k: Any,
    fc3: Any,
    qpts: Any,
    omega: Any,
    evec: Any,
    cfg: AnharmConfig | None = None,
) -> np.ndarray:
    r"""Compute mode Gruneisen parameters from sparse 3rd-order force constants.

    Args:
        masses: Primitive-cell atomic masses in electron masses m_e, shape ``(n_atom,)``.
        idx_i: Primitive atom index i per triplet, shape ``(nnz,)``.
        idx_j: Primitive atom index j per triplet, shape ``(nnz,)``.
        r_j: Relative lattice/position vector R_j - R_i in bohr, shape ``(nnz, 3)``.
        r_k: Relative position vector r_k - r_i in bohr, shape ``(nnz, 3)``.
        fc3: Sparse FC3 tensors in :math:`\mathrm{Ha}/\mathrm{bohr}^3`, shape ``(nnz, 3, 3, 3)`` or ``(nnz, 27)``.
        qpts: Cartesian q-points in inverse bohr, shape ``(n_q, 3)``.
        omega: Phonon frequencies in Hartree, shape ``(n_q, 3*n_atom)``.
        evec: Complex phonon eigenvectors, shape ``(n_q, 3*n_atom, 3*n_atom)``.
        cfg: Optional ``AnharmConfig`` instance.

    Returns:
        Mode Gruneisen parameters ``gamma``, shape ``(n_q, 3*n_atom)``.
    """
    lib = require_lib_gdft()
    m_arr = _as_f64(masses, "masses", ndim=1)
    n_atom = int(m_arr.size)
    n_mode = 3 * n_atom
    ii = _as_i32(idx_i, "idx_i").ravel()
    nnz = int(ii.size)
    ij = _as_i32(idx_j, "idx_j", shape=(nnz,))
    rj = _as_f64(r_j, "r_j", shape=(nnz, 3))
    rk = _as_f64(r_k, "r_k", shape=(nnz, 3))
    f3 = _as_f64(fc3, "fc3").reshape(nnz, 27)
    q_arr = _as_f64(qpts, "qpts", ndim=2)
    n_q = int(q_arr.shape[0])
    if q_arr.shape[1] != 3:
        raise GDFTValidationError("qpts must have shape (n_q, 3)", code=ffi.GDFT_ERR_PARAM, field="qpts")
    om = _as_f64(omega, "omega", shape=(n_q, n_mode))
    ev = _as_c128(evec, "evec", shape=(n_q, n_mode, n_mode))
    gamma = np.empty((n_q, n_mode), dtype=np.float64)
    _keep, cptr = _cfg_ptr(cfg)
    rc = lib.gdft_anharm_gruneisen(
        n_atom,
        _f64_ptr(m_arr),
        nnz,
        _i32_ptr(ii),
        _i32_ptr(ij),
        _f64_ptr(rj),
        _f64_ptr(rk),
        _f64_ptr(f3),
        n_q,
        _f64_ptr(q_arr),
        _f64_ptr(om),
        _c128_ptr(ev),
        cptr,
        _f64_ptr(gamma),
    )
    check_rc(rc)
    return gamma


def linewidth(
    masses: Any,
    idx_i: Any,
    idx_j: Any,
    idx_k: Any,
    r_j: Any,
    r_k: Any,
    fc3: Any,
    qpts: Any,
    q_sub: Any,
    q_add: Any,
    omega: Any,
    evec: Any,
    cfg: AnharmConfig | None = None,
) -> np.ndarray:
    r"""Compute 3-phonon scattering linewidths :math:`\Gamma_{\mathbf{q},\nu}(T)` in Hartree.

    Args:
        masses: Primitive-cell atomic masses in electron masses m_e, shape ``(n_atom,)``.
        idx_i: Primitive atom index i per triplet, shape ``(nnz,)``.
        idx_j: Primitive atom index j per triplet, shape ``(nnz,)``.
        idx_k: Primitive atom index k per triplet, shape ``(nnz,)``.
        r_j: Relative lattice/position vector R_j - R_i in bohr, shape ``(nnz, 3)``.
        r_k: Relative lattice/position vector R_k - R_i in bohr, shape ``(nnz, 3)``.
        fc3: Sparse FC3 tensors in :math:`\mathrm{Ha}/\mathrm{bohr}^3`, shape ``(nnz, 3, 3, 3)`` or ``(nnz, 27)``.
        qpts: Cartesian q-points in inverse bohr, shape ``(n_q, 3)``.
        q_sub: Commensurate index table for ``(q - q') mod G``, shape ``(n_q, n_q)``.
        q_add: Commensurate index table for ``(q + q') mod G``, shape ``(n_q, n_q)``.
        omega: Phonon frequencies in Hartree, shape ``(n_q, 3*n_atom)``.
        evec: Complex phonon eigenvectors, shape ``(n_q, 3*n_atom, 3*n_atom)``.
        cfg: Optional ``AnharmConfig`` instance.

    Returns:
        3-phonon scattering linewidths (HWHM) in Hartree, shape ``(n_q, 3*n_atom)``.
    """
    lib = require_lib_gdft()
    m_arr = _as_f64(masses, "masses", ndim=1)
    n_atom = int(m_arr.size)
    n_mode = 3 * n_atom
    ii = _as_i32(idx_i, "idx_i").ravel()
    nnz = int(ii.size)
    ij = _as_i32(idx_j, "idx_j", shape=(nnz,))
    ik = _as_i32(idx_k, "idx_k", shape=(nnz,))
    rj = _as_f64(r_j, "r_j", shape=(nnz, 3))
    rk = _as_f64(r_k, "r_k", shape=(nnz, 3))
    f3 = _as_f64(fc3, "fc3").reshape(nnz, 27)
    q_arr = _as_f64(qpts, "qpts", ndim=2)
    n_q = int(q_arr.shape[0])
    qs = _as_i32(q_sub, "q_sub", shape=(n_q, n_q))
    qa = _as_i32(q_add, "q_add", shape=(n_q, n_q))
    om = _as_f64(omega, "omega", shape=(n_q, n_mode))
    ev = _as_c128(evec, "evec", shape=(n_q, n_mode, n_mode))
    lw = np.empty((n_q, n_mode), dtype=np.float64)
    _keep, cptr = _cfg_ptr(cfg)
    rc = lib.gdft_anharm_linewidth(
        n_atom,
        _f64_ptr(m_arr),
        nnz,
        _i32_ptr(ii),
        _i32_ptr(ij),
        _i32_ptr(ik),
        _f64_ptr(rj),
        _f64_ptr(rk),
        _f64_ptr(f3),
        n_q,
        _f64_ptr(q_arr),
        _i32_ptr(qs),
        _i32_ptr(qa),
        _f64_ptr(om),
        _c128_ptr(ev),
        cptr,
        _f64_ptr(lw),
    )
    check_rc(rc)
    return lw


def kappa_rta(
    cell_vol: float,
    omega: Any,
    vel: Any,
    gamma_lw: Any,
    cfg: AnharmConfig | None = None,
    si: bool = False,
) -> np.ndarray:
    r"""Compute RTA lattice thermal conductivity tensor ``kappa_L(T)``.

    Args:
        cell_vol: Primitive cell volume in :math:`\mathrm{bohr}^3`.
        omega: Phonon frequencies in Hartree, shape ``(n_q, n_mode)``.
        vel: Phonon group velocities in atomic units (:math:`\mathrm{bohr}\cdot\mathrm{Ha}/\hbar`), shape ``(n_q, n_mode, 3)``.
        gamma_lw: Phonon linewidths :math:`\Gamma_{\mathbf{q},\nu}(T)` in Hartree, shape ``(n_q, n_mode)``.
        cfg: Optional ``AnharmConfig`` instance.
        si: Return thermal conductivity in W/(m*K) when True, otherwise atomic units.

    Returns:
        Symmetric 3x3 lattice thermal conductivity tensor, shape ``(3, 3)``.
    """
    lib = require_lib_gdft()
    om = _as_f64(omega, "omega", ndim=2)
    n_q, n_mode = int(om.shape[0]), int(om.shape[1])
    v_arr = _as_f64(vel, "vel", shape=(n_q, n_mode, 3))
    lw = _as_f64(gamma_lw, "gamma_lw", shape=(n_q, n_mode))
    kap = np.empty((3, 3), dtype=np.float64)
    _keep, cptr = _cfg_ptr(cfg)
    rc = lib.gdft_anharm_kappa_rta(
        n_q,
        n_mode,
        float(cell_vol),
        _f64_ptr(om),
        _f64_ptr(v_arr),
        _f64_ptr(lw),
        cptr,
        _f64_ptr(kap),
    )
    check_rc(rc)
    if si:
        kap *= AU_KAPPA_WMK
    return kap


def sscha_sample(
    masses: Any,
    centroid: Any,
    phi_aux: Any,
    n_samples: int | None = None,
    cfg: AnharmConfig | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Generate deterministic antithetic Gaussian SSCHA displacement ensemble.

    Args:
        masses: Masses per degree of freedom in electron masses m_e, shape ``(n_dof,)``.
        centroid: Centroid coordinates in bohr, shape ``(n_dof,)``.
        phi_aux: Symmetric auxiliary force-constant matrix in :math:`\mathrm{Ha}/\mathrm{bohr}^2`, shape ``(n_dof, n_dof)``.
        n_samples: Number of configurations (defaults to ``cfg.sscha_samples``).
        cfg: Optional ``AnharmConfig`` instance.

    Returns:
        Tuple ``(omega, disp, pos)`` containing auxiliary frequencies ``(n_dof,)`` in Hartree,
        displacements ``(n_samples, n_dof)`` in bohr, and positions ``(n_samples, n_dof)`` in bohr.
    """
    lib = require_lib_gdft()
    m_arr = _as_f64(masses, "masses", ndim=1)
    n_dof = int(m_arr.size)
    cent = _as_f64(centroid, "centroid", shape=(n_dof,))
    phi = _as_f64(phi_aux, "phi_aux", shape=(n_dof, n_dof))
    ns = int(n_samples) if n_samples is not None else (cfg.sscha_samples if cfg is not None else 256)
    omega = np.empty((n_dof,), dtype=np.float64)
    disp = np.empty((ns, n_dof), dtype=np.float64)
    pos = np.empty((ns, n_dof), dtype=np.float64)
    _keep, cptr = _cfg_ptr(cfg)
    rc = lib.gdft_anharm_sscha_sample(
        _blas_ptr(),
        n_dof,
        _f64_ptr(m_arr),
        _f64_ptr(cent),
        _f64_ptr(phi),
        ns,
        cptr,
        _f64_ptr(omega),
        _f64_ptr(disp),
        _f64_ptr(pos),
    )
    check_rc(rc)
    return omega, disp, pos


def sscha_eval(
    masses: Any,
    phi_aux: Any,
    disp: Any,
    energies: Any,
    forces: Any,
    cfg: AnharmConfig | None = None,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    r"""Evaluate SSCHA variational free energy and analytical stochastic gradients.

    Args:
        masses: Masses per degree of freedom in electron masses m_e, shape ``(n_dof,)``.
        phi_aux: Symmetric auxiliary force-constant matrix in :math:`\mathrm{Ha}/\mathrm{bohr}^2`, shape ``(n_dof, n_dof)``.
        disp: Ensemble displacements in bohr, shape ``(n_samples, n_dof)``.
        energies: Potential energies in Hartree, shape ``(n_samples,)``.
        forces: Cartesian forces :math:`-\mathrm{d}V/\mathrm{d}\mathbf{R}` in :math:`\mathrm{Ha}/\mathrm{bohr}`, shape ``(n_samples, n_dof)``.
        cfg: Optional ``AnharmConfig`` instance.

    Returns:
        Tuple ``(free_energy, grad_centroid, grad_phi, dphi)`` containing the SSCHA free energy
        in Hartree, centroid gradient ``(n_dof,)``, exact force-constant gradient ``(n_dof, n_dof)``,
        and preconditioned force-constant update ``(n_dof, n_dof)``.
    """
    lib = require_lib_gdft()
    m_arr = _as_f64(masses, "masses", ndim=1)
    n_dof = int(m_arr.size)
    phi = _as_f64(phi_aux, "phi_aux", shape=(n_dof, n_dof))
    u_arr = _as_f64(disp, "disp", ndim=2)
    ns = int(u_arr.shape[0])
    if u_arr.shape[1] != n_dof:
        raise GDFTValidationError("disp shape mismatch", code=ffi.GDFT_ERR_PARAM, field="disp")
    en = _as_f64(energies, "energies", shape=(ns,))
    fo = _as_f64(forces, "forces", shape=(ns, n_dof))
    fe = ctypes.c_double(0.0)
    g_cent = np.empty((n_dof,), dtype=np.float64)
    g_phi = np.empty((n_dof, n_dof), dtype=np.float64)
    dphi = np.empty((n_dof, n_dof), dtype=np.float64)
    _keep, cptr = _cfg_ptr(cfg)
    rc = lib.gdft_anharm_sscha_eval(
        _blas_ptr(),
        n_dof,
        _f64_ptr(m_arr),
        _f64_ptr(phi),
        ns,
        _f64_ptr(u_arr),
        _f64_ptr(en),
        _f64_ptr(fo),
        cptr,
        ctypes.byref(fe),
        _f64_ptr(g_cent),
        _f64_ptr(g_phi),
        _f64_ptr(dphi),
    )
    check_rc(rc)
    return float(fe.value), g_cent, g_phi, dphi


def sscha_solve(
    masses: Any,
    centroid: Any,
    phi_aux: Any,
    force_fn: Callable[[np.ndarray], tuple[float, np.ndarray]],
    fix_centroid: bool = False,
    cfg: AnharmConfig | None = None,
) -> SSCHAResult:
    r"""Run self-consistent SSCHA optimization for renormalized anharmonic frequencies.

    Args:
        masses: Masses per degree of freedom in electron masses m_e, shape ``(n_dof,)``.
        centroid: Initial centroid coordinates in bohr, shape ``(n_dof,)``.
        phi_aux: Initial symmetric auxiliary force-constant matrix in :math:`\mathrm{Ha}/\mathrm{bohr}^2`, shape ``(n_dof, n_dof)``.
        force_fn: Callable ``(pos) -> (energy, force)`` returning energy (Ha) and force (:math:`\mathrm{Ha}/\mathrm{bohr}`).
        fix_centroid: Keep centroids fixed while optimizing ``phi_aux`` when True.
        cfg: Optional ``AnharmConfig`` instance.

    Returns:
        ``SSCHAResult`` containing converged centroids, force constants, frequencies, and free energy.
    """
    lib = require_lib_gdft()
    m_arr = _as_f64(masses, "masses", ndim=1)
    n_dof = int(m_arr.size)
    cent = _as_f64(centroid, "centroid", shape=(n_dof,)).copy()
    phi = _as_f64(phi_aux, "phi_aux", shape=(n_dof, n_dof)).copy()
    omega = np.empty((n_dof,), dtype=np.float64)
    fe = ctypes.c_double(0.0)
    iters = ctypes.c_int(0)
    conv = ctypes.c_int(0)
    _keep, cptr = _cfg_ptr(cfg)

    cb_err: list[BaseException] = []

    def _c_force(nd: int, pos_ptr: Any, e_ptr: Any, f_ptr: Any, _ctx: Any) -> int:
        try:
            pos_view = np.ctypeslib.as_array(pos_ptr, shape=(nd,))
            e_val, f_val = force_fn(pos_view)
            f_arr = np.asarray(f_val, dtype=np.float64).ravel()
            if f_arr.size != nd:
                return int(ffi.GDFT_ERR_PARAM)
            e_ptr[0] = float(e_val)
            f_out = np.ctypeslib.as_array(f_ptr, shape=(nd,))
            f_out[:] = f_arr
            return int(ffi.GDFT_OK)
        except Exception as exc:  # noqa: BLE001
            cb_err.append(exc)
            return int(ffi.GDFT_ERR_RUNTIME)

    c_cb = _FORCE_CB_T(_c_force)
    c_cb_ptr = ctypes.cast(c_cb, ctypes.c_void_p)
    rc = lib.gdft_anharm_sscha_solve(
        _blas_ptr(),
        n_dof,
        _f64_ptr(m_arr),
        _f64_ptr(cent),
        _f64_ptr(phi),
        int(bool(fix_centroid)),
        c_cb_ptr,
        None,
        cptr,
        _f64_ptr(omega),
        ctypes.byref(fe),
        ctypes.byref(iters),
        ctypes.byref(conv),
    )
    if cb_err:
        raise cb_err[0]
    check_rc(rc)
    return SSCHAResult(
        centroid=cent,
        phi_aux=phi,
        omega=omega,
        free_energy=float(fe.value),
        iters=int(iters.value),
        converged=bool(conv.value),
    )


def epw_interp(
    n_w: int,
    n_p: int,
    re_vec: Any,
    rp_vec: Any,
    idx_m: Any,
    idx_n: Any,
    idx_p: Any,
    g_r: Any,
    kpts: Any,
    qpts: Any,
    u_k: Any | None = None,
    u_kq: Any | None = None,
    u_q: Any | None = None,
    cfg: AnharmConfig | None = None,
) -> np.ndarray:
    r"""Perform sparse :math:`O(\mathrm{nnz})` double-Fourier Wannier interpolation of :math:`g_{mn,\nu}(\mathbf{k}, \mathbf{q})`.

    Args:
        n_w: Number of Wannier / electronic bands.
        n_p: Number of phonon modes.
        re_vec: Electronic lattice vectors R_e (fractional), shape ``(nnz, 3)``.
        rp_vec: Phonon lattice vectors R_p (fractional), shape ``(nnz, 3)``.
        idx_m: Left Wannier index m per entry, shape ``(nnz,)``.
        idx_n: Right Wannier index n per entry, shape ``(nnz,)``.
        idx_p: Phonon index p per entry, shape ``(nnz,)``.
        g_r: Complex real-space couplings ``g(R_e, R_p)``, shape ``(nnz,)``.
        kpts: Fractional k-points, shape ``(n_kq, 3)``.
        qpts: Fractional q-points, shape ``(n_kq, 3)``.
        u_k: Optional unitary rotation :math:`U(\mathbf{k})`, shape ``(n_kq, n_w, n_w)``.
        u_kq: Optional unitary rotation ``U(k+q)``, shape ``(n_kq, n_w, n_w)``.
        u_q: Optional phonon eigenvectors :math:`\mathbf{e}(\mathbf{q})`, shape ``(n_kq, n_p, n_p)``.
        cfg: Optional ``AnharmConfig`` instance.

    Returns:
        Interpolated complex couplings :math:`g_{mn,\nu}(\mathbf{k}, \mathbf{q})`, shape ``(n_kq, n_w, n_w, n_p)``.
    """
    lib = require_lib_gdft()
    re_a = _as_f64(re_vec, "re_vec", ndim=2)
    nnz = int(re_a.shape[0])
    if re_a.shape[1] != 3:
        raise GDFTValidationError("re_vec must have shape (nnz, 3)", code=ffi.GDFT_ERR_PARAM, field="re_vec")
    rp_a = _as_f64(rp_vec, "rp_vec", shape=(nnz, 3))
    im = _as_i32(idx_m, "idx_m", shape=(nnz,))
    in_ = _as_i32(idx_n, "idx_n", shape=(nnz,))
    ip = _as_i32(idx_p, "idx_p", shape=(nnz,))
    gr = _as_c128(g_r, "g_r", shape=(nnz,))
    ka = _as_f64(kpts, "kpts", ndim=2)
    n_kq = int(ka.shape[0])
    if ka.shape[1] != 3:
        raise GDFTValidationError("kpts must have shape (n_kq, 3)", code=ffi.GDFT_ERR_PARAM, field="kpts")
    qa = _as_f64(qpts, "qpts", shape=(n_kq, 3))
    uk_a = _as_c128(u_k, "u_k", shape=(n_kq, n_w, n_w)) if u_k is not None else None
    ukq_a = _as_c128(u_kq, "u_kq", shape=(n_kq, n_w, n_w)) if u_kq is not None else None
    uq_a = _as_c128(u_q, "u_q", shape=(n_kq, n_p, n_p)) if u_q is not None else None
    g_out = np.empty((n_kq, n_w, n_w, n_p), dtype=np.complex128)
    _keep, cptr = _cfg_ptr(cfg)
    rc = lib.gdft_anharm_epw_interp(
        int(n_w),
        int(n_p),
        nnz,
        _f64_ptr(re_a),
        _f64_ptr(rp_a),
        _i32_ptr(im),
        _i32_ptr(in_),
        _i32_ptr(ip),
        _c128_ptr(gr),
        n_kq,
        _f64_ptr(ka),
        _f64_ptr(qa),
        _c128_ptr(uk_a),
        _c128_ptr(ukq_a),
        _c128_ptr(uq_a),
        cptr,
        _c128_ptr(g_out),
    )
    check_rc(rc)
    return g_out


def eliashberg_a2f(
    eig_k: Any,
    eig_kq: Any,
    omega_q: Any,
    g_kq: Any,
    e_fermi: float,
    dos_ef: float,
    w_grid: Any,
    weights: Any | None = None,
    smear_el: float = 0.0,
    cfg: AnharmConfig | None = None,
) -> np.ndarray:
    r"""Compute isotropic Eliashberg spectral function :math:`\alpha^2 F(\omega)`.

    Args:
        eig_k: Electronic eigenvalues ``e_{n,k}`` in Hartree, shape ``(n_kq, n_b)``.
        eig_kq: Electronic eigenvalues ``e_{m,k+q}`` in Hartree, shape ``(n_kq, n_b)``.
        omega_q: Phonon frequencies ``omega_{q,nu}`` in Hartree, shape ``(n_kq, n_p)``.
        g_kq: Complex couplings :math:`g_{mn,\nu}(\mathbf{k}, \mathbf{q})`, shape ``(n_kq, n_b, n_b, n_p)``.
        e_fermi: Fermi energy in Hartree.
        dos_ef: Electronic density of states at :math:`E_F` per spin in :math:`\mathrm{Hartree}^{-1}`.
        w_grid: Strictly increasing phonon frequency grid in Hartree, shape ``(n_w,)``.
        weights: Optional joint ``(k, q)`` integration weights, shape ``(n_kq,)``.
        smear_el: Electronic smearing width in Hartree (``<= 0`` uses ``cfg.smear``).
        cfg: Optional ``AnharmConfig`` instance.

    Returns:
        Eliashberg spectral function :math:`\alpha^2 F(\omega)`, shape ``(n_w,)``.
    """
    lib = require_lib_gdft()
    ek = _as_f64(eig_k, "eig_k", ndim=2)
    n_kq, n_b = int(ek.shape[0]), int(ek.shape[1])
    ekq = _as_f64(eig_kq, "eig_kq", shape=(n_kq, n_b))
    omq = _as_f64(omega_q, "omega_q", ndim=2)
    if omq.shape[0] != n_kq:
        raise GDFTValidationError("omega_q first axis mismatch", code=ffi.GDFT_ERR_PARAM, field="omega_q")
    n_p = int(omq.shape[1])
    g_arr = _as_c128(g_kq, "g_kq", shape=(n_kq, n_b, n_b, n_p))
    wg = _as_f64(w_grid, "w_grid", ndim=1)
    n_w = int(wg.size)
    wt = _as_f64(weights, "weights", shape=(n_kq,)) if weights is not None else None
    a2f = np.empty((n_w,), dtype=np.float64)
    _keep, cptr = _cfg_ptr(cfg)
    rc = lib.gdft_anharm_a2f(
        n_kq,
        n_b,
        n_p,
        _f64_ptr(wt),
        _f64_ptr(ek),
        _f64_ptr(ekq),
        _f64_ptr(omq),
        _c128_ptr(g_arr),
        float(e_fermi),
        float(dos_ef),
        float(smear_el),
        n_w,
        _f64_ptr(wg),
        cptr,
        _f64_ptr(a2f),
    )
    check_rc(rc)
    return a2f


def tc_allen_dynes(
    w_grid: Any,
    a2f: Any,
    cfg: AnharmConfig | None = None,
) -> TCResult:
    r"""Compute coupling constant lambda, omega_log, omega_2, and McMillan / Allen-Dynes T_c.

    Args:
        w_grid: Strictly increasing phonon frequency grid in Hartree, shape ``(n_w,)``.
        a2f: Eliashberg spectral function :math:`\alpha^2 F(\omega)`, shape ``(n_w,)``.
        cfg: Optional ``AnharmConfig`` instance.

    Returns:
        ``TCResult`` containing ``lam``, ``omega_log``, ``omega_2``, ``tc_mcmillan_k``, and ``tc_ad_k``.
    """
    lib = require_lib_gdft()
    wg = _as_f64(w_grid, "w_grid", ndim=1)
    n_w = int(wg.size)
    af = _as_f64(a2f, "a2f", shape=(n_w,))
    lam = ctypes.c_double(0.0)
    w_log = ctypes.c_double(0.0)
    w_2 = ctypes.c_double(0.0)
    tc_mcm = ctypes.c_double(0.0)
    tc_ad = ctypes.c_double(0.0)
    _keep, cptr = _cfg_ptr(cfg)
    rc = lib.gdft_anharm_tc_ad(
        n_w,
        _f64_ptr(wg),
        _f64_ptr(af),
        cptr,
        ctypes.byref(lam),
        ctypes.byref(w_log),
        ctypes.byref(w_2),
        ctypes.byref(tc_mcm),
        ctypes.byref(tc_ad),
    )
    check_rc(rc)
    return TCResult(
        lam=float(lam.value),
        omega_log=float(w_log.value),
        omega_2=float(w_2.value),
        tc_mcmillan_k=float(tc_mcm.value),
        tc_ad_k=float(tc_ad.value),
    )


def eliashberg_solve(
    w_grid: Any,
    a2f: Any,
    delta_init: float = 1e-3,
    cfg: AnharmConfig | None = None,
) -> EliashbergResult:
    r"""Solve isotropic Matsubara Migdal-Eliashberg gap equations.

    Args:
        w_grid: Strictly increasing phonon frequency grid in Hartree, shape ``(n_w,)``.
        a2f: Eliashberg spectral function :math:`\alpha^2 F(\omega)`, shape ``(n_w,)``.
        delta_init: Initial superconducting gap seed in Hartree (default ``1e-3``).
        cfg: Optional ``AnharmConfig`` instance (uses ``temp_k``, ``mu_star``, ``n_matsubara``).

    Returns:
        ``EliashbergResult`` containing ``omega_n``, ``z_n``, ``delta_n``, ``iters``, and ``converged``.
    """
    lib = require_lib_gdft()
    wg = _as_f64(w_grid, "w_grid", ndim=1)
    n_w = int(wg.size)
    af = _as_f64(a2f, "a2f", shape=(n_w,))
    nm = cfg.n_matsubara if cfg is not None else 64
    om_n = np.empty((nm,), dtype=np.float64)
    z_n = np.empty((nm,), dtype=np.float64)
    d_n = np.empty((nm,), dtype=np.float64)
    iters = ctypes.c_int(0)
    conv = ctypes.c_int(0)
    _keep, cptr = _cfg_ptr(cfg)
    rc = lib.gdft_anharm_eliashberg(
        n_w,
        _f64_ptr(wg),
        _f64_ptr(af),
        float(delta_init),
        cptr,
        _f64_ptr(om_n),
        _f64_ptr(z_n),
        _f64_ptr(d_n),
        ctypes.byref(iters),
        ctypes.byref(conv),
    )
    check_rc(rc)
    return EliashbergResult(
        omega_n=om_n,
        z_n=z_n,
        delta_n=d_n,
        iters=int(iters.value),
        converged=bool(conv.value),
    )


__all__ = [
    "AU_KAPPA_WMK",
    "SMEAR_GAUSS",
    "SMEAR_LORENTZ",
    "AnharmConfig",
    "EliashbergResult",
    "SSCHAResult",
    "TCResult",
    "eliashberg_a2f",
    "eliashberg_solve",
    "epw_interp",
    "fc3_asr",
    "fc4_asr",
    "gruneisen",
    "kappa_rta",
    "linewidth",
    "sscha_eval",
    "sscha_sample",
    "sscha_solve",
    "tc_allen_dynes",
]
