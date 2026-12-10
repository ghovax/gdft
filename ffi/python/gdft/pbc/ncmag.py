r"""Native C11 float64 periodic non-collinear spin DFT, spin-orbit coupling,
Generalized Bloch Theorem spin-spirals, magnetocrystalline anisotropy energy (MAE),
and Magnetic Force Theorem (LKAG) exchange tensor and DMI extraction.

All non-collinear magnetic energies, spin-spiral dispersions, MAE values, and LKAG exchange tensors are returned in atomic units (Hartree, :math:`\mathrm{bohr}^{-3}`).
"""

from __future__ import annotations

import ctypes
from collections.abc import Sequence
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


SPIRAL_SCF: int = int(ffi.GDFT_NCMAG_SPIRAL_SCF)
SPIRAL_FORCE_N: int = int(ffi.GDFT_NCMAG_SPIRAL_FORCE_N)
SPIRAL_FORCE_MU: int = int(ffi.GDFT_NCMAG_SPIRAL_FORCE_MU)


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


def _norm_wk(wk: Any | None, nk: int) -> np.ndarray:
    if wk is None:
        return np.full(nk, 1.0 / float(nk), dtype=np.float64)
    arr = _as_f64(wk, "wk")
    if arr.shape != (nk,):
        raise GDFTValidationError(f"wk must have shape ({nk},)", code=ffi.GDFT_ERR_PARAM, field="wk")
    return arr


@dataclass
class NcmagConfig:
    r"""Configurable tolerances and solver limits mirroring C11 ``gdft_ncmag_cfg``.

    Attributes:
        scf_tol: SCF density and magnetization L2 residual tolerance (default 1e-10).
        max_iter: Maximum SCF iterations (default 128).
        mix: Linear and Anderson DIIS mixing step factor in (0, 1] (default 0.5).
        smear: Fermi-Dirac electronic smearing width in Hartree (default 1e-2).
        n_contour: Gauss-Legendre nodes per complex contour segment (default 32).
        eta: Infinitesimal Green's function broadening in Hartree (default 1e-4).
        diis_space: Pulay/Anderson DIIS history depth (default 8).
        diis_reg: DIIS B-matrix diagonal regularization (default 1e-12).
        n_matsubara: Number of Matsubara poles enclosed by finite-T contour (default 8).
        eps: Numerical zero guard for densities, occupations, and norms (default 1e-14).
        s_min: Minimum overlap eigenvalue for Lowdin orthogonalization (default 1e-12).
        mu_tol: Bisection convergence tolerance for chemical potential mu in Hartree (default 1e-13).
        mu_maxit: Maximum bisection iterations for chemical potential :math:`\mu` (default 128).
        fd_clip: Dimensionless Fermi-Dirac exponent clip threshold (default 64.0).
        gl_tol: Newton tolerance for Gauss-Legendre contour quadrature nodes (default 1e-14).
        gl_maxit: Maximum Newton iterations for Gauss-Legendre contour quadrature nodes (default 64).
        m_norm_cut: Relative magnetization norm cutoff ``|m|/n`` for the LSDA :math:`|m| \to 0` limit (default 1e-12).
        nthreads: OpenMP thread count (<= 0 uses runtime default, default 0).
    """

    scf_tol: float = 1e-10
    max_iter: int = 128
    mix: float = 0.5
    smear: float = 1e-2
    n_contour: int = 32
    eta: float = 1e-4
    diis_space: int = 8
    diis_reg: float = 1e-12
    n_matsubara: int = 8
    eps: float = 1e-14
    s_min: float = 1e-12
    mu_tol: float = 1e-13
    mu_maxit: int = 128
    fd_clip: float = 64.0
    gl_tol: float = 1e-14
    gl_maxit: int = 64
    m_norm_cut: float = 1e-12
    nthreads: int = 0

    def c_struct(self) -> ffi.gdft_ncmag_cfg:
        """Convert this configuration into a C ``gdft_ncmag_cfg`` struct.

        Returns:
            Initialized ``ffi.gdft_ncmag_cfg`` instance.
        """
        lib = require_lib_gdft()
        c = ffi.gdft_ncmag_cfg()
        lib.gdft_ncmag_cfg_init(ctypes.byref(c))
        c.scf_tol = float(self.scf_tol)
        c.max_iter = int(self.max_iter)
        c.mix = float(self.mix)
        c.smear = float(self.smear)
        c.n_contour = int(self.n_contour)
        c.eta = float(self.eta)
        c.diis_space = int(self.diis_space)
        c.diis_reg = float(self.diis_reg)
        c.n_matsubara = int(self.n_matsubara)
        c.eps = float(self.eps)
        c.s_min = float(self.s_min)
        c.mu_tol = float(self.mu_tol)
        c.mu_maxit = int(self.mu_maxit)
        c.fd_clip = float(self.fd_clip)
        c.gl_tol = float(self.gl_tol)
        c.gl_maxit = int(self.gl_maxit)
        c.m_norm_cut = float(self.m_norm_cut)
        c.nthreads = int(self.nthreads)
        return c


@dataclass
class NcmagScfResult:
    """Outputs of a periodic 2-component non-collinear spinor SCF calculation.

    Attributes:
        e_tot: Variational total free energy per unit cell in Hartree.
        e_band: Kohn-Sham band energy per unit cell in Hartree.
        e_dc: Double-counting energy correction in Hartree.
        e_ent: Electronic Fermi-Dirac entropy contribution -T*S in Hartree.
        mu: Chemical potential (Fermi level) in Hartree.
        m_tot: Total unit-cell magnetic moment vector (3,) in Bohr magnetons.
        n_orb_dens: Converged per-orbital electron densities (n_orb,).
        m_orb: Converged per-orbital magnetization vectors (n_orb, 3).
        residual: Final L2 norm of the (n, m) density residual.
        n_iter: Number of SCF iterations performed.
        converged: True if SCF converged within ``scf_tol``.
        evals: Optional k-resolved spinor eigenvalues (nk, 2*n_orb) in Hartree.
        evecs: Optional k-resolved spinor eigenvectors (nk, 2*n_orb, 2*n_orb).
    """

    e_tot: float
    e_band: float
    e_dc: float
    e_ent: float
    mu: float
    m_tot: np.ndarray
    n_orb_dens: np.ndarray
    m_orb: np.ndarray
    residual: float
    n_iter: int
    converged: bool
    evals: np.ndarray | None = None
    evecs: np.ndarray | None = None


@dataclass
class SpiralResult:
    """Outputs of a Generalized Bloch Theorem spin-spiral calculation.

    Attributes:
        e_tot: Total free energy (SCF/FORCE_N) or grand potential (FORCE_MU) in Hartree.
        e_band: Band energy per unit cell in Hartree.
        mu: Chemical potential in Hartree.
        m_mag: Per-orbital moment magnitudes (n_orb,) in Bohr magnetons.
    """

    e_tot: float
    e_band: float
    mu: float
    m_mag: np.ndarray


@dataclass
class MaeResult:
    """Outputs of a Magnetocrystalline Anisotropy Energy calculation.

    Attributes:
        mae: Anisotropy energy ``e1 - e2`` in Hartree.
        e1: Frozen-potential free energy along ``dir1`` in Hartree.
        e2: Frozen-potential free energy along ``dir2`` in Hartree.
    """

    mae: float
    e1: float
    e2: float


@dataclass
class LkagResult:
    """Relativistic Magnetic Force Theorem (LKAG) exchange tensor and DMI vector.

    Attributes:
        j_iso: Transverse isotropic Heisenberg exchange 0.5*(J_xx + J_yy) in Hartree.
        j_tensor: Full 3x3 relativistic exchange tensor :math:`J_{ij}^{ab}` in Hartree.
        j_sym: Traceless symmetric anisotropic exchange tensor (3, 3) in Hartree.
        dmi: Antisymmetric Dzyaloshinskii-Moriya vector (Dx, Dy, Dz) in Hartree.
    """

    j_iso: float
    j_tensor: np.ndarray
    j_sym: np.ndarray
    dmi: np.ndarray


def pauli_decomp(p_spinor: Any) -> tuple[np.ndarray, np.ndarray]:
    """Decompose a 2-component spinor density matrix into orbital charge and magnetization.

    Args:
        p_spinor: Complex spinor density matrix of shape ``(2*n_orb, 2*n_orb)`` in block
            ordering (spin-up block followed by spin-down block).

    Returns:
        Tuple ``(n_orb_dens, m_orb)`` with per-orbital electron densities ``(n_orb,)``
        and magnetization vectors ``(n_orb, 3)``.
    """
    lib = require_lib_gdft()
    p = _as_c128(p_spinor, "p_spinor")
    if p.ndim != 2 or p.shape[0] != p.shape[1] or p.shape[0] < 2 or p.shape[0] % 2 != 0:
        raise GDFTValidationError(
            "p_spinor must have shape (2*n_orb, 2*n_orb)", code=ffi.GDFT_ERR_PARAM, field="p_spinor"
        )
    n_orb = p.shape[0] // 2
    n_out = np.empty(n_orb, dtype=np.float64)
    m_out = np.empty((n_orb, 3), dtype=np.float64)
    rc = lib.gdft_ncmag_pauli_decomp(n_orb, _c128_ptr(p), _f64_ptr(n_out), _f64_ptr(m_out))
    check_rc(rc, "gdft_ncmag_pauli_decomp")
    return n_out, m_out


def vxc_grid(
    n_pts: Any,
    m_pts: Any,
    cfg: NcmagConfig | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Evaluate spin-rotationally invariant non-collinear LSDA energy and magnetic field.

    Args:
        n_pts: Electron density array ``(n_grid,)`` in :math:`\mathrm{bohr}^{-3}`.
        m_pts: Magnetization vector array ``(n_grid, 3)`` in :math:`\mathrm{bohr}^{-3}`.
        cfg: Optional ``NcmagConfig`` solver parameters.

    Returns:
        Tuple ``(e_xc, v_n, b_xc)`` with XC energy density ``(n_grid,)`` in :math:`\mathrm{Ha}/\mathrm{bohr}^3`,
        scalar potential ``(n_grid,)`` in Hartree, and XC magnetic field ``(n_grid, 3)`` in Hartree.
    """
    lib = require_lib_gdft()
    n_arr = _as_f64(n_pts, "n_pts")
    m_arr = _as_f64(m_pts, "m_pts")
    if n_arr.ndim != 1 or m_arr.shape != (n_arr.shape[0], 3):
        raise GDFTValidationError(
            "n_pts must have shape (n_grid,) and m_pts shape (n_grid, 3)",
            code=ffi.GDFT_ERR_PARAM,
            field="m_pts",
        )
    c_cfg = (cfg or NcmagConfig()).c_struct()
    ng = n_arr.shape[0]
    e_xc = np.empty(ng, dtype=np.float64)
    v_n = np.empty(ng, dtype=np.float64)
    b_xc = np.empty((ng, 3), dtype=np.float64)
    rc = lib.gdft_ncmag_vxc_grid(
        ctypes.byref(c_cfg), ng, _f64_ptr(n_arr), _f64_ptr(m_arr), _f64_ptr(e_xc), _f64_ptr(v_n), _f64_ptr(b_xc)
    )
    check_rc(rc, "gdft_ncmag_vxc_grid")
    return e_xc, v_n, b_xc


def soc_ls(xi: Any, lx: Any, ly: Any, lz: Any) -> np.ndarray:
    """Build the Hermitian spin-orbit coupling spinor matrix ``H_SOC = xi * L . S``.

    Args:
        xi: Per-orbital SOC coupling constants ``(n_orb,)`` in Hartree.
        lx: Orbital angular momentum matrix ``Lx`` of shape ``(n_orb, n_orb)``.
        ly: Orbital angular momentum matrix ``Ly`` of shape ``(n_orb, n_orb)``.
        lz: Orbital angular momentum matrix ``Lz`` of shape ``(n_orb, n_orb)``.

    Returns:
        Hermitian complex spinor matrix ``(2*n_orb, 2*n_orb)`` in Hartree.
    """
    lib = require_lib_gdft()
    xi_a = _as_f64(xi, "xi")
    lx_a = _as_c128(lx, "lx")
    ly_a = _as_c128(ly, "ly")
    lz_a = _as_c128(lz, "lz")
    if xi_a.ndim != 1 or xi_a.shape[0] < 1:
        raise GDFTValidationError("xi must be a non-empty 1D array", code=ffi.GDFT_ERR_PARAM, field="xi")
    n_orb = xi_a.shape[0]
    for name, mat in (("lx", lx_a), ("ly", ly_a), ("lz", lz_a)):
        if mat.shape != (n_orb, n_orb):
            raise GDFTValidationError(f"{name} must have shape ({n_orb}, {n_orb})", code=ffi.GDFT_ERR_PARAM, field=name)
    out = np.empty((2 * n_orb, 2 * n_orb), dtype=np.complex128)
    rc = lib.gdft_ncmag_soc_ls(n_orb, _f64_ptr(xi_a), _c128_ptr(lx_a), _c128_ptr(ly_a), _c128_ptr(lz_a), _c128_ptr(out))
    check_rc(rc, "gdft_ncmag_soc_ls")
    return out


def ncmag_scf(
    h0_k: Any,
    n_elec: float,
    i_stoner: Any,
    m_init: Any,
    *,
    wk: Any | None = None,
    h_soc_k: Any | None = None,
    s_k: Any | None = None,
    u_hub: Any | None = None,
    b_ext: Any | None = None,
    cfg: NcmagConfig | None = None,
    return_eig: bool = False,
) -> NcmagScfResult:
    """Solve periodic 2-component non-collinear spinor SCF with DIIS mixing.

    Args:
        h0_k: Spin-independent Bloch Hamiltonians ``(nk, n_orb, n_orb)`` in Hartree.
        n_elec: Target electron count per unit cell in ``(0, 2*n_orb)``.
        i_stoner: Per-orbital Stoner exchange parameters ``(n_orb,)`` in Hartree.
        m_init: Initial orbital magnetization vectors ``(n_orb, 3)``.
        wk: Optional k-point weights ``(nk,)`` summing to 1 (default uniform).
        h_soc_k: Optional spinor SOC Hamiltonians ``(nk, 2*n_orb, 2*n_orb)`` in Hartree.
        s_k: Optional spatial overlap matrices ``(nk, n_orb, n_orb)``.
        u_hub: Optional per-orbital Hartree parameters ``(n_orb,)`` in Hartree.
        b_ext: Optional external Zeeman field ``(n_orb, 3)`` in Hartree.
        cfg: Optional ``NcmagConfig`` solver configuration.
        return_eig: If True, populate ``evals`` and ``evecs`` on the returned result.

    Returns:
        ``NcmagScfResult`` containing total energy, Fermi level, moments, and convergence info.
    """
    lib = require_lib_gdft()
    h0 = _as_c128(h0_k, "h0_k")
    if h0.ndim != 3 or h0.shape[1] != h0.shape[2] or h0.shape[0] < 1 or h0.shape[1] < 1:
        raise GDFTValidationError("h0_k must have shape (nk, n_orb, n_orb)", code=ffi.GDFT_ERR_PARAM, field="h0_k")
    nk, n_orb, _ = h0.shape
    ns = 2 * n_orb
    wk_a = _norm_wk(wk, nk)
    i_a = _as_f64(i_stoner, "i_stoner")
    m0_a = _as_f64(m_init, "m_init")
    if i_a.shape != (n_orb,):
        raise GDFTValidationError(f"i_stoner must have shape ({n_orb},)", code=ffi.GDFT_ERR_PARAM, field="i_stoner")
    if m0_a.shape != (n_orb, 3):
        raise GDFTValidationError(f"m_init must have shape ({n_orb}, 3)", code=ffi.GDFT_ERR_PARAM, field="m_init")

    hsoc_a = _as_c128(h_soc_k, "h_soc_k") if h_soc_k is not None else None
    if hsoc_a is not None and hsoc_a.shape != (nk, ns, ns):
        raise GDFTValidationError(
            f"h_soc_k must have shape ({nk}, {ns}, {ns})", code=ffi.GDFT_ERR_PARAM, field="h_soc_k"
        )
    sk_a = _as_c128(s_k, "s_k") if s_k is not None else None
    if sk_a is not None and sk_a.shape != (nk, n_orb, n_orb):
        raise GDFTValidationError(f"s_k must have shape ({nk}, {n_orb}, {n_orb})", code=ffi.GDFT_ERR_PARAM, field="s_k")
    u_a = _as_f64(u_hub, "u_hub") if u_hub is not None else None
    if u_a is not None and u_a.shape != (n_orb,):
        raise GDFTValidationError(f"u_hub must have shape ({n_orb},)", code=ffi.GDFT_ERR_PARAM, field="u_hub")
    bext_a = _as_f64(b_ext, "b_ext") if b_ext is not None else None
    if bext_a is not None and bext_a.shape != (n_orb, 3):
        raise GDFTValidationError(f"b_ext must have shape ({n_orb}, 3)", code=ffi.GDFT_ERR_PARAM, field="b_ext")

    c_cfg = (cfg or NcmagConfig()).c_struct()
    n_out = np.empty(n_orb, dtype=np.float64)
    m_out = np.empty((n_orb, 3), dtype=np.float64)
    evals = np.empty((nk, ns), dtype=np.float64) if return_eig else None
    evecs = np.empty((nk, ns, ns), dtype=np.complex128) if return_eig else None
    c_res = ffi.gdft_ncmag_scf_res()

    rc = lib.gdft_ncmag_scf(
        _blas_ptr(),
        ctypes.byref(c_cfg),
        nk,
        n_orb,
        float(n_elec),
        _f64_ptr(wk_a),
        _c128_ptr(h0),
        _c128_ptr(hsoc_a) if hsoc_a is not None else None,
        _c128_ptr(sk_a) if sk_a is not None else None,
        _f64_ptr(u_a) if u_a is not None else None,
        _f64_ptr(i_a),
        _f64_ptr(bext_a) if bext_a is not None else None,
        _f64_ptr(m0_a),
        _f64_ptr(n_out),
        _f64_ptr(m_out),
        _f64_ptr(evals) if evals is not None else None,
        _c128_ptr(evecs) if evecs is not None else None,
        ctypes.byref(c_res),
    )
    check_rc(rc, "gdft_ncmag_scf")
    return NcmagScfResult(
        e_tot=float(c_res.e_tot),
        e_band=float(c_res.e_band),
        e_dc=float(c_res.e_dc),
        e_ent=float(c_res.e_ent),
        mu=float(c_res.mu),
        m_tot=np.array([c_res.m_tot[0], c_res.m_tot[1], c_res.m_tot[2]], dtype=np.float64),
        n_orb_dens=n_out,
        m_orb=m_out,
        residual=float(c_res.residual),
        n_iter=int(c_res.n_iter),
        converged=bool(c_res.converged),
        evals=evals,
        evecs=evecs,
    )


def spin_spiral(
    h0_r: Any,
    r_vec: Any,
    kpts: Any,
    q_vec: Sequence[float],
    i_stoner: Any,
    m_mag: Any,
    *,
    wk: Any | None = None,
    n_elec: float = 0.0,
    mu: float = 0.0,
    theta: float = 0.5 * np.pi,
    phi_orb: Any | None = None,
    u_hub: Any | None = None,
    mode: int = SPIRAL_SCF,
    cfg: NcmagConfig | None = None,
) -> SpiralResult:
    r"""Evaluate Generalized Bloch Theorem spin-spiral energy :math:`E(\mathbf{q}, \theta)` without supercells.

    Args:
        h0_r: Real-space lattice Hamiltonians ``(n_r, n_orb, n_orb)`` in Hartree.
        r_vec: Integer lattice vectors ``(n_r, 3)``.
        kpts: Fractional k-point coordinates ``(nk, 3)``.
        q_vec: Spin-spiral wavevector ``(3,)`` in fractional reciprocal coordinates.
        i_stoner: Per-orbital Stoner exchange parameters ``(n_orb,)`` in Hartree.
        m_mag: Initial (SCF) or fixed (force theorem) moment magnitudes ``(n_orb,)``.
        wk: Optional k-point weights ``(nk,)`` summing to 1 (default uniform).
        n_elec: Target electron count per unit cell (used in ``SPIRAL_SCF`` and ``SPIRAL_FORCE_N``).
        mu: Chemical potential in Hartree (input in ``SPIRAL_FORCE_MU`` mode).
        theta: Spiral cone angle in radians (default ``pi/2`` for flat spiral).
        phi_orb: Optional per-orbital azimuthal phase offsets ``(n_orb,)`` in radians.
        u_hub: Optional per-orbital Hartree parameters ``(n_orb,)`` in Hartree.
        mode: Evaluation mode (``SPIRAL_SCF``, ``SPIRAL_FORCE_N``, or ``SPIRAL_FORCE_MU``).
        cfg: Optional ``NcmagConfig`` solver configuration.

    Returns:
        ``SpiralResult`` with total energy or grand potential, band energy, chemical potential,
        and per-orbital moment magnitudes.
    """
    lib = require_lib_gdft()
    hr = _as_c128(h0_r, "h0_r")
    rv = np.ascontiguousarray(r_vec, dtype=np.int32)
    kp = _as_f64(kpts, "kpts")
    qv = _as_f64(q_vec, "q_vec")
    if hr.ndim != 3 or hr.shape[1] != hr.shape[2] or hr.shape[0] < 1 or hr.shape[1] < 1:
        raise GDFTValidationError("h0_r must have shape (n_r, n_orb, n_orb)", code=ffi.GDFT_ERR_PARAM, field="h0_r")
    n_r, n_orb, _ = hr.shape
    if rv.shape != (n_r, 3):
        raise GDFTValidationError(f"r_vec must have shape ({n_r}, 3)", code=ffi.GDFT_ERR_PARAM, field="r_vec")
    if kp.ndim != 2 or kp.shape[1] != 3 or kp.shape[0] < 1:
        raise GDFTValidationError("kpts must have shape (nk, 3)", code=ffi.GDFT_ERR_PARAM, field="kpts")
    if qv.shape != (3,):
        raise GDFTValidationError("q_vec must have shape (3,)", code=ffi.GDFT_ERR_PARAM, field="q_vec")
    nk = kp.shape[0]
    wk_a = _norm_wk(wk, nk)
    i_a = _as_f64(i_stoner, "i_stoner")
    m_a = _as_f64(m_mag, "m_mag")
    if i_a.shape != (n_orb,) or m_a.shape != (n_orb,):
        raise GDFTValidationError(
            f"i_stoner and m_mag must have shape ({n_orb},)", code=ffi.GDFT_ERR_PARAM, field="m_mag"
        )
    phi_a = _as_f64(phi_orb, "phi_orb") if phi_orb is not None else None
    if phi_a is not None and phi_a.shape != (n_orb,):
        raise GDFTValidationError(f"phi_orb must have shape ({n_orb},)", code=ffi.GDFT_ERR_PARAM, field="phi_orb")
    u_a = _as_f64(u_hub, "u_hub") if u_hub is not None else None
    if u_a is not None and u_a.shape != (n_orb,):
        raise GDFTValidationError(f"u_hub must have shape ({n_orb},)", code=ffi.GDFT_ERR_PARAM, field="u_hub")

    c_cfg = (cfg or NcmagConfig()).c_struct()
    c_q = (ctypes.c_double * 3)(float(qv[0]), float(qv[1]), float(qv[2]))
    c_mu = ctypes.c_double(float(mu))
    c_etot = ctypes.c_double(0.0)
    c_eband = ctypes.c_double(0.0)
    m_out = np.empty(n_orb, dtype=np.float64)

    rc = lib.gdft_ncmag_spiral(
        _blas_ptr(),
        ctypes.byref(c_cfg),
        int(mode),
        nk,
        n_r,
        n_orb,
        float(n_elec),
        _f64_ptr(kp),
        _f64_ptr(wk_a),
        _i32_ptr(rv),
        _c128_ptr(hr),
        c_q,
        float(theta),
        _f64_ptr(phi_a) if phi_a is not None else None,
        _f64_ptr(u_a) if u_a is not None else None,
        _f64_ptr(i_a),
        _f64_ptr(m_a),
        ctypes.byref(c_mu),
        ctypes.byref(c_etot),
        ctypes.byref(c_eband),
        _f64_ptr(m_out),
    )
    check_rc(rc, "gdft_ncmag_spiral")
    return SpiralResult(
        e_tot=float(c_etot.value),
        e_band=float(c_eband.value),
        mu=float(c_mu.value),
        m_mag=m_out,
    )


def mae(
    h0_k: Any,
    n_elec: float,
    b_mag: Any,
    dir1: Sequence[float],
    dir2: Sequence[float],
    *,
    wk: Any | None = None,
    h_soc_k: Any | None = None,
    s_k: Any | None = None,
    v_n: Any | None = None,
    cfg: NcmagConfig | None = None,
) -> MaeResult:
    """Compute Magnetocrystalline Anisotropy Energy ``E(dir1) - E(dir2)`` via Force Theorem.

    Args:
        h0_k: Spin-independent Bloch Hamiltonians ``(nk, n_orb, n_orb)`` in Hartree.
        n_elec: Target electron count per unit cell in ``(0, 2*n_orb)``.
        b_mag: Per-orbital signed exchange field ``B_a = -0.5*I_a*|m_a|`` ``(n_orb,)`` in Hartree.
        dir1: First magnetization direction vector ``(3,)`` (automatically normalized).
        dir2: Second magnetization direction vector ``(3,)`` (automatically normalized).
        wk: Optional k-point weights ``(nk,)`` summing to 1 (default uniform).
        h_soc_k: Optional spinor SOC Hamiltonians ``(nk, 2*n_orb, 2*n_orb)`` in Hartree.
        s_k: Optional spatial overlap matrices ``(nk, n_orb, n_orb)``.
        v_n: Optional per-orbital scalar potential ``(n_orb,)`` in Hartree.
        cfg: Optional ``NcmagConfig`` solver configuration.

    Returns:
        ``MaeResult`` containing ``mae = e1 - e2``, ``e1``, and ``e2`` in Hartree.
    """
    lib = require_lib_gdft()
    h0 = _as_c128(h0_k, "h0_k")
    if h0.ndim != 3 or h0.shape[1] != h0.shape[2] or h0.shape[0] < 1 or h0.shape[1] < 1:
        raise GDFTValidationError("h0_k must have shape (nk, n_orb, n_orb)", code=ffi.GDFT_ERR_PARAM, field="h0_k")
    nk, n_orb, _ = h0.shape
    ns = 2 * n_orb
    wk_a = _norm_wk(wk, nk)
    bm_a = _as_f64(b_mag, "b_mag")
    d1 = _as_f64(dir1, "dir1")
    d2 = _as_f64(dir2, "dir2")
    if bm_a.shape != (n_orb,):
        raise GDFTValidationError(f"b_mag must have shape ({n_orb},)", code=ffi.GDFT_ERR_PARAM, field="b_mag")
    if d1.shape != (3,) or d2.shape != (3,):
        raise GDFTValidationError("dir1 and dir2 must have shape (3,)", code=ffi.GDFT_ERR_PARAM, field="dir1")
    hsoc_a = _as_c128(h_soc_k, "h_soc_k") if h_soc_k is not None else None
    if hsoc_a is not None and hsoc_a.shape != (nk, ns, ns):
        raise GDFTValidationError(
            f"h_soc_k must have shape ({nk}, {ns}, {ns})", code=ffi.GDFT_ERR_PARAM, field="h_soc_k"
        )
    sk_a = _as_c128(s_k, "s_k") if s_k is not None else None
    if sk_a is not None and sk_a.shape != (nk, n_orb, n_orb):
        raise GDFTValidationError(f"s_k must have shape ({nk}, {n_orb}, {n_orb})", code=ffi.GDFT_ERR_PARAM, field="s_k")
    vn_a = _as_f64(v_n, "v_n") if v_n is not None else None
    if vn_a is not None and vn_a.shape != (n_orb,):
        raise GDFTValidationError(f"v_n must have shape ({n_orb},)", code=ffi.GDFT_ERR_PARAM, field="v_n")

    c_cfg = (cfg or NcmagConfig()).c_struct()
    c_d1 = (ctypes.c_double * 3)(float(d1[0]), float(d1[1]), float(d1[2]))
    c_d2 = (ctypes.c_double * 3)(float(d2[0]), float(d2[1]), float(d2[2]))
    c_e1 = ctypes.c_double(0.0)
    c_e2 = ctypes.c_double(0.0)
    c_mae = ctypes.c_double(0.0)

    rc = lib.gdft_ncmag_mae(
        _blas_ptr(),
        ctypes.byref(c_cfg),
        nk,
        n_orb,
        float(n_elec),
        _f64_ptr(wk_a),
        _c128_ptr(h0),
        _c128_ptr(hsoc_a) if hsoc_a is not None else None,
        _c128_ptr(sk_a) if sk_a is not None else None,
        _f64_ptr(vn_a) if vn_a is not None else None,
        _f64_ptr(bm_a),
        c_d1,
        c_d2,
        ctypes.byref(c_e1),
        ctypes.byref(c_e2),
        ctypes.byref(c_mae),
    )
    check_rc(rc, "gdft_ncmag_mae")
    return MaeResult(mae=float(c_mae.value), e1=float(c_e1.value), e2=float(c_e2.value))


def lkag(
    h_spinor_k: Any,
    kpts: Any,
    mu: float,
    delta_orb: Any,
    pairs: Sequence[tuple[int, int, Sequence[int]]],
    *,
    wk: Any | None = None,
    site_offs: Sequence[int] | None = None,
    cfg: NcmagConfig | None = None,
) -> list[LkagResult]:
    """Extract relativistic LKAG exchange tensors and DMI vectors via contour integration.

    Args:
        h_spinor_k: Hermitian spinor Hamiltonians ``(nk, 2*n_orb, 2*n_orb)`` in Hartree.
        kpts: Fractional k-point coordinates ``(nk, 3)``.
        mu: Chemical potential (Fermi level) in Hartree.
        delta_orb: Per-orbital exchange splitting ``Delta_a = I_a*|m_a|`` ``(n_orb,)`` in Hartree.
        pairs: Sequence of ``(site_i, site_j, r_ij)`` tuples where ``r_ij`` is a 3-int lattice vector.
        wk: Optional k-point weights ``(nk,)`` summing to 1 (default uniform).
        site_offs: Optional orbital offset table ``(n_sites + 1,)`` partitioning orbitals into sites.
        cfg: Optional ``NcmagConfig`` solver configuration.

    Returns:
        List of ``LkagResult`` objects matching the order of ``pairs``.
    """
    lib = require_lib_gdft()
    hk = _as_c128(h_spinor_k, "h_spinor_k")
    kp = _as_f64(kpts, "kpts")
    if hk.ndim != 3 or hk.shape[1] != hk.shape[2] or hk.shape[1] < 2 or hk.shape[1] % 2 != 0:
        raise GDFTValidationError(
            "h_spinor_k must have shape (nk, 2*n_orb, 2*n_orb)", code=ffi.GDFT_ERR_PARAM, field="h_spinor_k"
        )
    nk = hk.shape[0]
    n_orb = hk.shape[1] // 2
    if kp.shape != (nk, 3):
        raise GDFTValidationError(f"kpts must have shape ({nk}, 3)", code=ffi.GDFT_ERR_PARAM, field="kpts")
    wk_a = _norm_wk(wk, nk)
    d_a = _as_f64(delta_orb, "delta_orb")
    if d_a.shape != (n_orb,):
        raise GDFTValidationError(f"delta_orb must have shape ({n_orb},)", code=ffi.GDFT_ERR_PARAM, field="delta_orb")
    n_pairs = len(pairs)
    if n_pairs < 1:
        raise GDFTValidationError("pairs must be non-empty", code=ffi.GDFT_ERR_PARAM, field="pairs")

    si_arr = np.array([int(p[0]) for p in pairs], dtype=np.int32)
    sj_arr = np.array([int(p[1]) for p in pairs], dtype=np.int32)
    rij_arr = np.ascontiguousarray([[int(x) for x in p[2]] for p in pairs], dtype=np.int32)
    if rij_arr.shape != (n_pairs, 3):
        raise GDFTValidationError("each pair r_ij must have length 3", code=ffi.GDFT_ERR_PARAM, field="pairs")

    offs_a = np.ascontiguousarray(site_offs, dtype=np.int32) if site_offs is not None else None
    n_sites = (len(offs_a) - 1) if offs_a is not None else 0

    c_cfg = (cfg or NcmagConfig()).c_struct()
    c_res = (ffi.gdft_ncmag_lkag_res * n_pairs)()

    rc = lib.gdft_ncmag_lkag(
        _blas_ptr(),
        ctypes.byref(c_cfg),
        nk,
        n_orb,
        _f64_ptr(kp),
        _f64_ptr(wk_a),
        _c128_ptr(hk),
        float(mu),
        _f64_ptr(d_a),
        n_sites,
        _i32_ptr(offs_a) if offs_a is not None else None,
        n_pairs,
        _i32_ptr(si_arr),
        _i32_ptr(sj_arr),
        _i32_ptr(rij_arr),
        c_res,
    )
    check_rc(rc, "gdft_ncmag_lkag")

    out: list[LkagResult] = []
    for ip in range(n_pairs):
        r = c_res[ip]
        out.append(
            LkagResult(
                j_iso=float(r.j_iso),
                j_tensor=np.array(list(r.j_tensor), dtype=np.float64).reshape(3, 3),
                j_sym=np.array(list(r.j_sym), dtype=np.float64).reshape(3, 3),
                dmi=np.array([r.dmi[0], r.dmi[1], r.dmi[2]], dtype=np.float64),
            )
        )
    return out


__all__ = [
    "SPIRAL_FORCE_MU",
    "SPIRAL_FORCE_N",
    "SPIRAL_SCF",
    "LkagResult",
    "MaeResult",
    "NcmagConfig",
    "NcmagScfResult",
    "SpiralResult",
    "lkag",
    "mae",
    "ncmag_scf",
    "pauli_decomp",
    "soc_ls",
    "spin_spiral",
    "vxc_grid",
]
