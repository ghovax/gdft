r"""Native C11 DFT+U/DFT+U+V, linear-response U, periodic DMET, and DMFT ED impurity solver.

All DFT+U/DFT+U+V energies, linear-response :math:`U` parameters, DMET energies, and DMFT self-energies/Green's functions are returned in atomic units (Hartree, :math:`\mathrm{Hartree}^{-1}`).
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
from ..errors import GDFTError, GDFTValidationError
from ..gto import Mole
from ..scf import _resolve_nthreads

SCF_TOL: float = 1e-10
MAX_ITER: int = 128
MIX: float = 0.5
MU_TOL: float = 1e-8
BETA: float = 32.0
N_MATSUBARA: int = 128
N_BATH: int = 4
BATH_TOL: float = 1e-8
LR_ALPHA: float = 1e-2
DIIS_SPACE: int = 8
DIIS_REG: float = 1e-12
EIG_CUT: float = 1e-12
BOLTZ_CUT: float = 1e-18
EXP_CUT: float = 42.0
LR_NEUTRAL_TOL: float = 1e-6
BATH_LM_INIT: float = 1e-3
BATH_LM_MAX_TRIES: int = 16
BATH_LM_SHRINK: float = 0.5
BATH_LM_GROW: float = 4.0
BATH_LM_SING_GROW: float = 10.0
BATH_LM_TOL: float = 1e-12

_BLAS_CACHE: Any = None


def _blas_ptr() -> ctypes.POINTER(ffi.gdft_blas):
    global _BLAS_CACHE
    if _BLAS_CACHE is None:
        _BLAS_CACHE = get_blas_ptr(Mole(atom="H 0 0 0", basis="sto-3g", spin=1).build())
    return ctypes.cast(_BLAS_CACHE, ctypes.POINTER(ffi.gdft_blas))


def _f64_ptr(arr: np.ndarray) -> ctypes.POINTER(ctypes.c_double):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


@dataclass
class CorrSolidConfig:
    r"""Configuration parameters for DFT+U, linear-response U, DMET, and DMFT solvers.

    Attributes:
        scf_tol: Self-consistency convergence tolerance in Hartree (default ``1e-10``).
        max_iter: Maximum self-consistency iterations (default ``128``).
        mix: Mixing factor in ``(0, 1]`` (default ``0.5``).
        mu_tol: Chemical-potential electron-count matching tolerance (default ``1e-8``).
        beta: Inverse temperature ``1 / (k_B T)`` in :math:`\mathrm{Hartree}^{-1}` (default ``32.0``).
        n_matsubara: Number of positive fermionic Matsubara frequencies (default ``128``).
        n_bath: Number of Anderson bath orbitals for DMFT ED (default ``4``).
        bath_tol: Bath-discretization residual tolerance (default ``1e-8``).
        lr_alpha: Finite-difference perturbation step in Hartree (default ``1e-2``).
        diis_space: DIIS/Anderson extrapolation history depth (default ``8``).
        diis_reg: DIIS Pulay matrix diagonal regularization (default ``1e-12``).
        eig_cut: Eigenvalue cutoff for bath construction and pseudoinversion (default ``1e-12``).
        nthreads: OpenMP thread count (default ``1``).
        boltz_cut: Boltzmann weight cutoff for Lehmann Green's function (default ``1e-18``).
        exp_cut: Exponential argument cutoff ``beta * (E - E_min)`` for thermal weights (default ``42.0``).
        lr_neutral_tol: Neutrality null-space tolerance for linear-response ``U`` inversion (default ``1e-6``).
        bath_lm_init: Initial Levenberg-Marquardt damping for bath fitting (default ``1e-3``).
        bath_lm_max_tries: Maximum LM trial steps per bath-fit iteration (default ``16``).
        bath_lm_shrink: LM damping shrink factor on accepted steps (default ``0.5``).
        bath_lm_grow: LM damping growth factor on rejected steps (default ``4.0``).
        bath_lm_sing_grow: LM damping growth factor on singular linear systems (default ``10.0``).
        bath_lm_tol: LM relative cost, diagonal-floor, and min-damping tolerance (default ``1e-12``).
    """

    scf_tol: float = SCF_TOL
    max_iter: int = MAX_ITER
    mix: float = MIX
    mu_tol: float = MU_TOL
    beta: float = BETA
    n_matsubara: int = N_MATSUBARA
    n_bath: int = N_BATH
    bath_tol: float = BATH_TOL
    lr_alpha: float = LR_ALPHA
    diis_space: int = DIIS_SPACE
    diis_reg: float = DIIS_REG
    eig_cut: float = EIG_CUT
    nthreads: int = 0
    boltz_cut: float = BOLTZ_CUT
    exp_cut: float = EXP_CUT
    lr_neutral_tol: float = LR_NEUTRAL_TOL
    bath_lm_init: float = BATH_LM_INIT
    bath_lm_max_tries: int = BATH_LM_MAX_TRIES
    bath_lm_shrink: float = BATH_LM_SHRINK
    bath_lm_grow: float = BATH_LM_GROW
    bath_lm_sing_grow: float = BATH_LM_SING_GROW
    bath_lm_tol: float = BATH_LM_TOL

    def to_c(self) -> ffi.gdft_corr_solid_cfg:
        """Convert this Python configuration into a populated ``gdft_corr_solid_cfg`` struct.

        Returns:
            Initialized C configuration struct.
        """
        lib = require_lib_gdft()
        c_cfg = ffi.gdft_corr_solid_cfg()
        lib.gdft_corr_solid_cfg_init(ctypes.byref(c_cfg))
        c_cfg.scf_tol = float(self.scf_tol)
        c_cfg.max_iter = int(self.max_iter)
        c_cfg.mix = float(self.mix)
        c_cfg.mu_tol = float(self.mu_tol)
        c_cfg.beta = float(self.beta)
        c_cfg.n_matsubara = int(self.n_matsubara)
        c_cfg.n_bath = int(self.n_bath)
        c_cfg.bath_tol = float(self.bath_tol)
        c_cfg.lr_alpha = float(self.lr_alpha)
        c_cfg.diis_space = int(self.diis_space)
        c_cfg.diis_reg = float(self.diis_reg)
        c_cfg.eig_cut = float(self.eig_cut)
        c_cfg.nthreads = _resolve_nthreads(self.nthreads)
        c_cfg.boltz_cut = float(self.boltz_cut)
        c_cfg.exp_cut = float(self.exp_cut)
        c_cfg.lr_neutral_tol = float(self.lr_neutral_tol)
        c_cfg.bath_lm_init = float(self.bath_lm_init)
        c_cfg.bath_lm_max_tries = int(self.bath_lm_max_tries)
        c_cfg.bath_lm_shrink = float(self.bath_lm_shrink)
        c_cfg.bath_lm_grow = float(self.bath_lm_grow)
        c_cfg.bath_lm_sing_grow = float(self.bath_lm_sing_grow)
        c_cfg.bath_lm_tol = float(self.bath_lm_tol)
        return c_cfg


@dataclass
class DMETResult:
    """Result container for a single-shot DMET calculation.

    Attributes:
        e_site: DMET energy per impurity site in Hartree.
        e_frag: Total DMET fragment energy in Hartree.
        mu: Converged impurity chemical potential in Hartree.
        n_imp_elec: Total electron count on the impurity sites.
        n_bath: Number of entangled Schmidt bath orbitals.
        n_emb: Total embedding space dimension (``n_imp + n_bath``).
        mu_iters: Number of chemical-potential iterations performed.
        converged: Whether electron-count matching converged within ``mu_tol``.
        rdm1_emb: Spin-summed embedding 1-RDM of shape ``(n_emb, n_emb)``.
    """

    e_site: float
    e_frag: float
    mu: float
    n_imp_elec: float
    n_bath: int
    n_emb: int
    mu_iters: int
    converged: bool
    rdm1_emb: np.ndarray


@dataclass
class DMFTResult:
    r"""Result container for a single-site DMFT calculation.

    Attributes:
        z_qp: Quasiparticle renormalization factor ``Z = [1 - Im Sigma(i w_0) / w_0]^-1``.
        n_imp: Total impurity occupation ``<n_up + n_dn>``.
        double_occ: Impurity double occupancy ``<n_up n_dn>``.
        e_imp: Impurity thermal expectation energy in Hartree.
        bath_err: Final Anderson bath discretization RMS residual.
        sigma_err: Final self-energy max-norm residual in Hartree.
        iters: Self-consistency iterations performed.
        converged: Whether self-energy converged within ``scf_tol``.
        omega: Positive fermionic Matsubara frequencies in Hartree.
        sigma: Complex self-energy ``Sigma(i w_n)`` in Hartree.
        gloc: Complex local lattice Green's function ``G_loc(i w_n)`` in :math:`\mathrm{Hartree}^{-1}`.
    """

    z_qp: float
    n_imp: float
    double_occ: float
    e_imp: float
    bath_err: float
    sigma_err: float
    iters: int
    converged: bool
    omega: np.ndarray
    sigma: np.ndarray
    gloc: np.ndarray


def _resolve_cfg(cfg: CorrSolidConfig | None) -> CorrSolidConfig:
    return cfg if cfg is not None else CorrSolidConfig()


def dftu_dudarev(occ: np.ndarray, u_eff: float) -> tuple[float, np.ndarray]:
    r"""Evaluate Dudarev rotationally invariant DFT+U energy and orbital potential.

    Args:
        occ: Occupation matrix of shape ``(m, m)`` (restricted single-spin) or ``(2, m, m)`` (unrestricted).
        u_eff: Effective Hubbard parameter :math:`U_{\mathrm{eff}}` = U - J`` in Hartree.

    Returns:
        Tuple ``(e_u, v_u)`` where ``e_u`` is the Hubbard energy in Hartree and ``v_u`` has
        the same shape as ``occ`` in Hartree.
    """
    arr = np.ascontiguousarray(occ, dtype=np.float64)
    if arr.ndim == 2:
        n_spin = 1
        n_orb = int(arr.shape[0])
        if arr.shape[1] != n_orb:
            raise GDFTValidationError("occ must be square", code=ffi.GDFT_ERR_PARAM, field="occ")
    elif arr.ndim == 3 and arr.shape[0] in (1, 2):
        n_spin = int(arr.shape[0])
        n_orb = int(arr.shape[1])
        if arr.shape[2] != n_orb:
            raise GDFTValidationError("occ spin blocks must be square", code=ffi.GDFT_ERR_PARAM, field="occ")
    else:
        raise GDFTValidationError("occ must have shape (m, m) or (n_spin, m, m)", code=ffi.GDFT_ERR_PARAM, field="occ")

    lib = require_lib_gdft()
    e_u = ctypes.c_double(0.0)
    v_u = np.empty_like(arr)
    rc = lib.gdft_dftu_dudarev(n_orb, n_spin, float(u_eff), _f64_ptr(arr), ctypes.byref(e_u), _f64_ptr(v_u))
    if rc != 0:
        raise GDFTError(f"gdft_dftu_dudarev failed with status {rc}", code=ffi.GDFT_ERR_RUNTIME)
    return float(e_u.value), v_u


def dftu_liechtenstein(
    occ: np.ndarray,
    u: float,
    j: float,
    *,
    dc: str = "fll",
    u_ijkl: np.ndarray | None = None,
) -> tuple[float, float, np.ndarray]:
    """Evaluate Liechtenstein full ``(U, J)`` rotationally invariant DFT+U energy and potential.

    Args:
        occ: Occupation matrix of shape ``(m, m)`` (restricted) or ``(2, m, m)`` (unrestricted).
        u: On-site Coulomb parameter ``U`` in Hartree.
        j: On-site Hund exchange parameter ``J`` in Hartree.
        dc: Double-counting scheme, ``"fll"`` or ``"amf"`` (default ``"fll"``).
        u_ijkl: Optional 4-index Coulomb tensor of shape ``(m, m, m, m)`` in chemist's notation.

    Returns:
        Tuple ``(e_u, e_dc, v_u)`` in Hartree, where ``e_u = E_ee - E_dc`` and ``v_u`` matches ``occ.shape``.
    """
    arr = np.ascontiguousarray(occ, dtype=np.float64)
    if arr.ndim == 2:
        n_spin, n_orb = 1, int(arr.shape[0])
        if arr.shape[1] != n_orb:
            raise GDFTValidationError("occ must be square", code=ffi.GDFT_ERR_PARAM, field="occ")
    elif arr.ndim == 3 and arr.shape[0] in (1, 2):
        n_spin, n_orb = int(arr.shape[0]), int(arr.shape[1])
        if arr.shape[2] != n_orb:
            raise GDFTValidationError("occ spin blocks must be square", code=ffi.GDFT_ERR_PARAM, field="occ")
    else:
        raise GDFTValidationError("occ must have shape (m, m) or (n_spin, m, m)", code=ffi.GDFT_ERR_PARAM, field="occ")

    dc_low = str(dc).strip().lower()
    if dc_low == "fll":
        dc_code = int(ffi.GDFT_DFTU_DC_FLL)
    elif dc_low == "amf":
        dc_code = int(ffi.GDFT_DFTU_DC_AMF)
    else:
        raise GDFTValidationError(f"unknown double-counting scheme '{dc}'", code=ffi.GDFT_ERR_PARAM, field="dc")

    u4_ptr = ctypes.POINTER(ctypes.c_double)()
    if u_ijkl is not None:
        u4 = np.ascontiguousarray(u_ijkl, dtype=np.float64)
        if u4.shape != (n_orb, n_orb, n_orb, n_orb):
            raise GDFTValidationError("u_ijkl must have shape (m, m, m, m)", code=ffi.GDFT_ERR_PARAM, field="u_ijkl")
        u4_ptr = _f64_ptr(u4)

    lib = require_lib_gdft()
    e_u = ctypes.c_double(0.0)
    e_dc = ctypes.c_double(0.0)
    v_u = np.empty_like(arr)
    rc = lib.gdft_dftu_liechtenstein(
        n_orb,
        n_spin,
        float(u),
        float(j),
        dc_code,
        u4_ptr,
        _f64_ptr(arr),
        ctypes.byref(e_u),
        ctypes.byref(e_dc),
        _f64_ptr(v_u),
    )
    if rc != 0:
        raise GDFTError(f"gdft_dftu_liechtenstein failed with status {rc}", code=ffi.GDFT_ERR_RUNTIME)
    return float(e_u.value), float(e_dc.value), v_u


def dftuv_intersite(occ_ij: np.ndarray, v_ij: float) -> tuple[float, np.ndarray]:
    """Evaluate inter-site DFT+U+V energy and orbital potential for a correlated pair ``(I, J)``.

    Args:
        occ_ij: Inter-site occupation matrix of shape ``(m_i, m_j)`` or ``(2, m_i, m_j)``.
        v_ij: Inter-site Hubbard interaction ``V_IJ`` in Hartree.

    Returns:
        Tuple ``(e_v, v_mat)`` where ``e_v`` is the inter-site energy in Hartree and ``v_mat``
        matches ``occ_ij.shape`` in Hartree.
    """
    arr = np.ascontiguousarray(occ_ij, dtype=np.float64)
    if arr.ndim == 2:
        n_spin, m_i, m_j = 1, int(arr.shape[0]), int(arr.shape[1])
    elif arr.ndim == 3 and arr.shape[0] in (1, 2):
        n_spin, m_i, m_j = int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2])
    else:
        raise GDFTValidationError(
            "occ_ij must have shape (m_i, m_j) or (n_spin, m_i, m_j)", code=ffi.GDFT_ERR_PARAM, field="occ_ij"
        )
    lib = require_lib_gdft()
    e_v = ctypes.c_double(0.0)
    v_out = np.empty_like(arr)
    rc = lib.gdft_dftuv_intersite(m_i, m_j, n_spin, float(v_ij), _f64_ptr(arr), ctypes.byref(e_v), _f64_ptr(v_out))
    if rc != 0:
        raise GDFTError(f"gdft_dftuv_intersite failed with status {rc}", code=ffi.GDFT_ERR_RUNTIME)
    return float(e_v.value), v_out


def dftu_project(proj: np.ndarray, dm: np.ndarray) -> np.ndarray:
    """Project an AO-basis density matrix onto a local correlated subspace via ``P^T D P``.

    Args:
        proj: Projector matrix of shape ``(nao, n_orb)``.
        dm: AO-basis density matrix of shape ``(nao, nao)``.

    Returns:
        Projected occupation matrix of shape ``(n_orb, n_orb)``.
    """
    p_arr = np.ascontiguousarray(proj, dtype=np.float64)
    d_arr = np.ascontiguousarray(dm, dtype=np.float64)
    if p_arr.ndim != 2 or d_arr.ndim != 2 or d_arr.shape[0] != d_arr.shape[1] or p_arr.shape[0] != d_arr.shape[0]:
        raise GDFTValidationError("proj/dm shape mismatch", code=ffi.GDFT_ERR_PARAM, field="proj")
    nao, n_orb = int(p_arr.shape[0]), int(p_arr.shape[1])
    occ = np.empty((n_orb, n_orb), dtype=np.float64)
    lib = require_lib_gdft()
    rc = lib.gdft_dftu_project(_blas_ptr(), nao, n_orb, _f64_ptr(p_arr), _f64_ptr(d_arr), _f64_ptr(occ))
    if rc != 0:
        raise GDFTError(f"gdft_dftu_project failed with status {rc}", code=ffi.GDFT_ERR_RUNTIME)
    return occ


def dftu_unproject(proj: np.ndarray, v_u: np.ndarray, v_ao: np.ndarray | None = None) -> np.ndarray:
    """Accumulate an on-site local Hubbard potential into an AO-basis matrix via ``P V_U P^T``.

    Args:
        proj: Projector matrix of shape ``(nao, n_orb)``.
        v_u: Local Hubbard potential of shape ``(n_orb, n_orb)`` in Hartree.
        v_ao: Optional target AO matrix ``(nao, nao)`` to accumulate into; allocates zeros if omitted.

    Returns:
        Updated AO-basis potential matrix of shape ``(nao, nao)`` in Hartree.
    """
    p_arr = np.ascontiguousarray(proj, dtype=np.float64)
    v_arr = np.ascontiguousarray(v_u, dtype=np.float64)
    nao, n_orb = int(p_arr.shape[0]), int(p_arr.shape[1])
    out = np.zeros((nao, nao), dtype=np.float64) if v_ao is None else np.ascontiguousarray(v_ao, dtype=np.float64)
    lib = require_lib_gdft()
    rc = lib.gdft_dftu_unproject(_blas_ptr(), nao, n_orb, _f64_ptr(p_arr), _f64_ptr(v_arr), _f64_ptr(out))
    if rc != 0:
        raise GDFTError(f"gdft_dftu_unproject failed with status {rc}", code=ffi.GDFT_ERR_RUNTIME)
    return out


def dftuv_unproject(
    proj_i: np.ndarray, proj_j: np.ndarray, v_ij: np.ndarray, v_ao: np.ndarray | None = None
) -> np.ndarray:
    """Accumulate an inter-site Hubbard V potential into a symmetric AO-basis matrix.

    Args:
        proj_i: Site I projector of shape ``(nao, m_i)``.
        proj_j: Site J projector of shape ``(nao, m_j)``.
        v_ij: Inter-site potential of shape ``(m_i, m_j)`` in Hartree.
        v_ao: Optional target AO matrix ``(nao, nao)`` to accumulate into; allocates zeros if omitted.

    Returns:
        Updated symmetric AO-basis potential matrix of shape ``(nao, nao)`` in Hartree.
    """
    pi = np.ascontiguousarray(proj_i, dtype=np.float64)
    pj = np.ascontiguousarray(proj_j, dtype=np.float64)
    vij = np.ascontiguousarray(v_ij, dtype=np.float64)
    nao, m_i, m_j = int(pi.shape[0]), int(pi.shape[1]), int(pj.shape[1])
    out = np.zeros((nao, nao), dtype=np.float64) if v_ao is None else np.ascontiguousarray(v_ao, dtype=np.float64)
    lib = require_lib_gdft()
    rc = lib.gdft_dftuv_unproject(_blas_ptr(), nao, m_i, m_j, _f64_ptr(pi), _f64_ptr(pj), _f64_ptr(vij), _f64_ptr(out))
    if rc != 0:
        raise GDFTError(f"gdft_dftuv_unproject failed with status {rc}", code=ffi.GDFT_ERR_RUNTIME)
    return out


def lr_invert(
    chi0: np.ndarray, chi: np.ndarray, *, cfg: CorrSolidConfig | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Invert bare and self-consistent response matrices for linear-response Hubbard U.

    Args:
        chi0: Bare occupation response matrix ``(n_site, n_site)``.
        chi: Self-consistent occupation response matrix ``(n_site, n_site)``.
        cfg: Optional ``CorrSolidConfig`` instance.

    Returns:
        Tuple ``(u_mat, u_site)`` in Hartree, where ``u_mat = chi0^+ - chi^+`` and ``u_site``
        holds the effective per-site Hubbard ``U`` values.
    """
    c0 = np.ascontiguousarray(chi0, dtype=np.float64)
    c1 = np.ascontiguousarray(chi, dtype=np.float64)
    if c0.ndim != 2 or c0.shape != c1.shape or c0.shape[0] != c0.shape[1]:
        raise GDFTValidationError(
            "chi0 and chi must be matching square matrices", code=ffi.GDFT_ERR_PARAM, field="chi0"
        )
    n_site = int(c0.shape[0])
    u_mat = np.empty((n_site, n_site), dtype=np.float64)
    u_site = np.empty(n_site, dtype=np.float64)
    c_cfg = _resolve_cfg(cfg).to_c()
    lib = require_lib_gdft()
    rc = lib.gdft_dftu_lr_invert(
        _blas_ptr(), n_site, _f64_ptr(c0), _f64_ptr(c1), ctypes.byref(c_cfg), _f64_ptr(u_mat), _f64_ptr(u_site)
    )
    if rc != 0:
        raise GDFTError(f"gdft_dftu_lr_invert failed with status {rc}", code=ffi.GDFT_ERR_RUNTIME)
    return u_mat, u_site


def lr_hubbard(
    h0: np.ndarray, u_in: np.ndarray | float, n_occ: int, *, cfg: CorrSolidConfig | None = None
) -> dict[str, np.ndarray]:
    r"""Compute linear-response Hubbard U directly on a mean-field lattice Hamiltonian.

    Args:
        h0: One-body lattice Hamiltonian of shape ``(n_site, n_site)`` in Hartree.
        u_in: Known on-site interaction parameter per site (scalar or length ``n_site``) in Hartree.
        n_occ: Number of occupied orbitals per spin channel.
        cfg: Optional ``CorrSolidConfig`` instance.

    Returns:
        Dictionary with keys ``chi0``, :math:`\chi`, ``u_mat``, and ``u_site`` (Hartree).
    """
    h_arr = np.ascontiguousarray(h0, dtype=np.float64)
    if h_arr.ndim != 2 or h_arr.shape[0] != h_arr.shape[1]:
        raise GDFTValidationError("h0 must be a square 2D array", code=ffi.GDFT_ERR_PARAM, field="h0")
    n_site = int(h_arr.shape[0])
    u_arr = (
        np.full(n_site, float(u_in), dtype=np.float64)
        if np.ndim(u_in) == 0
        else np.ascontiguousarray(u_in, dtype=np.float64)
    )
    if u_arr.shape != (n_site,):
        raise GDFTValidationError("u_in must be scalar or length n_site", code=ffi.GDFT_ERR_PARAM, field="u_in")

    chi0 = np.empty((n_site, n_site), dtype=np.float64)
    chi = np.empty((n_site, n_site), dtype=np.float64)
    u_mat = np.empty((n_site, n_site), dtype=np.float64)
    u_site = np.empty(n_site, dtype=np.float64)
    c_cfg = _resolve_cfg(cfg).to_c()
    lib = require_lib_gdft()
    rc = lib.gdft_dftu_lr_hubbard(
        _blas_ptr(),
        n_site,
        _f64_ptr(h_arr),
        _f64_ptr(u_arr),
        int(n_occ),
        ctypes.byref(c_cfg),
        _f64_ptr(chi0),
        _f64_ptr(chi),
        _f64_ptr(u_mat),
        _f64_ptr(u_site),
    )
    if rc != 0:
        raise GDFTError(f"gdft_dftu_lr_hubbard failed with status {rc}", code=ffi.GDFT_ERR_RUNTIME)
    return {"chi0": chi0, "chi": chi, "u_mat": u_mat, "u_site": u_site}


def lowdin_projectors(ovlp: np.ndarray, ao_slices: Sequence[tuple[int, int]]) -> list[np.ndarray]:
    """Construct symmetric Lowdin :math:`S^{1/2}` projectors for a list of correlated AO slices.

    Args:
        ovlp: Symmetric AO overlap matrix of shape ``(nao, nao)``.
        ao_slices: Sequence of ``(ao_start, ao_stop)`` index pairs defining each site's subspace.

    Returns:
        List of projector arrays ``P_I`` of shape ``(nao, ao_stop - ao_start)``.
    """
    s_mat = np.ascontiguousarray(ovlp, dtype=np.float64)
    nao = int(s_mat.shape[0])
    s_half = np.empty((nao, nao), dtype=np.float64)
    dbl_p = ctypes.POINTER(ctypes.c_double)
    rc = int(
        require_lib_gdft().gdft_ovlp_sqrt(
            None,
            nao,
            s_mat.ctypes.data_as(dbl_p),
            s_half.ctypes.data_as(dbl_p),
        )
    )
    if rc != 0:
        raise GDFTError(f"gdft_ovlp_sqrt failed (rc={rc})", code=ffi.GDFT_ERR_RUNTIME)
    return [np.ascontiguousarray(s_half[:, int(a) : int(b)], dtype=np.float64) for a, b in ao_slices]


_LR_JOB_FN: Any = None


def _get_lr_job_fn() -> Any:
    global _LR_JOB_FN
    if _LR_JOB_FN is None:
        lib = require_lib_gdft()
        fn = lib.gdft_dftu_lr_job
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.POINTER(ffi.gdft_job),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ffi.gdft_corr_solid_cfg),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        _LR_JOB_FN = fn
    return _LR_JOB_FN


def _lr_c_job(mf: Any, nthreads: int = 0) -> tuple[ffi.gdft_job, Any, Any, Any]:
    """Build a C11 gdft_job for linear-response U, preserving Cartesian shells and spin polarization."""
    lib = require_lib_gdft()
    mol = getattr(mf, "cell", getattr(mf, "mol", None))
    mol._ensure_built()
    spec, keep_m = mol._c_spec()
    cfg, keep_s = mf._c_cfg()
    if "U" in type(mf).__name__ or int(getattr(mol, "spin", 0)) != 0:
        if cfg.method == ffi.GDFT_METHOD_RHF:
            cfg.method = ffi.GDFT_METHOD_UHF
        elif cfg.method == ffi.GDFT_METHOD_RKS:
            cfg.method = ffi.GDFT_METHOD_UKS
    xc_name = (getattr(mf, "xc", None) or "hf") if cfg.method >= ffi.GDFT_METHOD_RKS else "hf"
    func = lib.gdft_func_open_name(str(xc_name).encode("utf-8"))
    if not func:
        raise GDFTValidationError(f"failed to open XC/HF functional '{xc_name}'", field="xc")
    ncore = np.zeros(max(1, mol.natm), dtype=np.int32)
    job = ffi.gdft_job()
    err = ctypes.create_string_buffer(256)
    rc = lib.gdft_job_setup(
        ctypes.byref(job),
        ctypes.byref(spec),
        ctypes.byref(cfg),
        func,
        _resolve_nthreads(nthreads),
        ncore.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        err,
        256,
    )
    if rc != 0:
        lib.gdft_func_close(func)
        raise GDFTValidationError(f"gdft_job_setup failed: {err.value.decode()}", field="mf")
    return job, (spec, cfg), func, (keep_m, keep_s, ncore)


def lr_dft(
    mf: Any, sites: Sequence[int] | Sequence[tuple[int, int]], *, cfg: CorrSolidConfig | None = None
) -> dict[str, np.ndarray]:
    r"""Compute Cococcioni-de Gironcoli linear-response Hubbard U on a ``gdft.dft`` or ``gdft.pbc.dft`` object.

    Executes the unified compiled C11 ``gdft_dftu_lr_job`` driver (analytic CPKS/CPHF linear
    response on the exact molecular or periodic supercell Hamiltonian, preserving lattice vectors,
    spin polarization, and Cartesian/spherical basis conventions) and inverts ``(chi0, chi)`` via
    ``gdft_dftu_lr_invert``.

    Args:
        mf: Converged or unrun ``gdft.dft`` / ``gdft.scf`` / ``gdft.pbc.dft`` / ``gdft.pbc.scf`` object.
        sites: Sequence of atom indices or explicit ``(ao_start, ao_stop)`` AO index slices.
        cfg: Optional ``CorrSolidConfig`` instance (uses ``scf_tol``, ``eig_cut``, and ``nthreads``).

    Returns:
        Dictionary with keys ``chi0``, :math:`\chi`, ``u_mat``, and ``u_site`` (Hartree).
    """
    c = _resolve_cfg(cfg)
    mol = getattr(mf, "cell", getattr(mf, "mol", None))
    if mol is None:
        raise GDFTValidationError("mf must carry a mol or cell attribute", code=ffi.GDFT_ERR_PARAM, field="mf")
    mol._ensure_built()

    starts_list: list[int] = []
    stops_list: list[int] = []
    ao_by_atom = mol.aoslice_by_atom()
    for s in sites:
        if isinstance(s, (int, np.integer)):
            row = ao_by_atom[int(s)]
            starts_list.append(int(row[2]))
            stops_list.append(int(row[3]))
        else:
            starts_list.append(int(s[0]))
            stops_list.append(int(s[1]))
    n_site = len(starts_list)
    if n_site <= 0:
        raise GDFTValidationError("sites must be non-empty", code=ffi.GDFT_ERR_PARAM, field="sites")

    ao_starts = np.ascontiguousarray(starts_list, dtype=np.int64)
    ao_stops = np.ascontiguousarray(stops_list, dtype=np.int64)
    chi0 = np.empty((n_site, n_site), dtype=np.float64)
    chi = np.empty((n_site, n_site), dtype=np.float64)
    u_mat = np.empty((n_site, n_site), dtype=np.float64)
    u_site = np.empty(n_site, dtype=np.float64)
    c_cfg = c.to_c()

    lib = require_lib_gdft()
    job, _inp, func, _buf = _lr_c_job(mf, nthreads=max(1, int(c.nthreads)))
    try:
        if hasattr(mol, "lattice_vectors"):
            a_bohr = np.asarray(mol.lattice_vectors(), dtype=np.float64)
            job.n_tv = int(a_bohr.shape[0])
            for d in range(job.n_tv):
                for k in range(3):
                    job.tv[3 * d + k] = float(a_bohr[d, k])
            job.pbc_nk = int(getattr(mol, "pbc_nk", 1))
        fn = _get_lr_job_fn()
        rc = fn(
            ctypes.byref(job),
            ctypes.c_int64(n_site),
            ao_starts.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            ao_stops.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            ctypes.byref(c_cfg),
            chi0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            chi.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            u_mat.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            u_site.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        if rc != 0:
            raise GDFTError(f"gdft_dftu_lr_job failed with status {rc}", code=ffi.GDFT_ERR_RUNTIME)
    finally:
        lib.gdft_func_close(func)

    return {"chi0": chi0, "chi": chi, "u_mat": u_mat, "u_site": u_site}


def dmet_bath(rdm1: np.ndarray, n_imp: int, *, cfg: CorrSolidConfig | None = None) -> tuple[int, np.ndarray]:
    """Construct the exact Schmidt bath and orthonormal embedding basis ``T = [I_imp, B_bath]``.

    Args:
        rdm1: Mean-field single-spin 1-RDM of shape ``(n_orb, n_orb)``.
        n_imp: Number of impurity orbitals (indexed ``0 .. n_imp - 1``).
        cfg: Optional ``CorrSolidConfig`` instance.

    Returns:
        Tuple ``(n_bath, emb_basis)`` where ``emb_basis`` has shape ``(n_orb, n_imp + n_bath)``.
    """
    d_arr = np.ascontiguousarray(rdm1, dtype=np.float64)
    if d_arr.ndim != 2 or d_arr.shape[0] != d_arr.shape[1]:
        raise GDFTValidationError("rdm1 must be a square 2D array", code=ffi.GDFT_ERR_PARAM, field="rdm1")
    n_orb = int(d_arr.shape[0])
    ni = int(n_imp)
    c_cfg = _resolve_cfg(cfg).to_c()
    buf = np.empty(n_orb * (2 * ni), dtype=np.float64)
    n_bath = ctypes.c_int64(0)
    lib = require_lib_gdft()
    rc = lib.gdft_dmet_bath(
        _blas_ptr(), n_orb, ni, _f64_ptr(d_arr), ctypes.byref(c_cfg), ctypes.byref(n_bath), _f64_ptr(buf)
    )
    if rc != 0:
        raise GDFTError(f"gdft_dmet_bath failed with status {rc}", code=ffi.GDFT_ERR_RUNTIME)
    nb = int(n_bath.value)
    n_emb = ni + nb
    return nb, buf[: n_orb * n_emb].reshape(n_orb, n_emb).copy()


def dmet_kspace_rdm1(hk: np.ndarray, kpts_frac: np.ndarray, rvecs: np.ndarray, n_occ_tot: int) -> np.ndarray:
    """Build a real-space mean-field 1-RDM from k-space Bloch Hamiltonians via C11 ``gdft_zheev``.

    Args:
        hk: Complex Hermitian Bloch Hamiltonians of shape ``(nk, n_cell, n_cell)`` in Hartree.
        kpts_frac: Fractional k-point coordinates of shape ``(nk, 3)``.
        rvecs: Integer real-space lattice translation vectors of shape ``(n_r, 3)``.
        n_occ_tot: Total number of occupied single-spin states across all k-points.

    Returns:
        Real-space 1-RDM of shape ``(n_r * n_cell, n_r * n_cell)``.
    """
    hk_c = np.ascontiguousarray(hk, dtype=np.complex128)
    if hk_c.ndim != 3 or hk_c.shape[1] != hk_c.shape[2]:
        raise GDFTValidationError("hk must have shape (nk, n_cell, n_cell)", code=ffi.GDFT_ERR_PARAM, field="hk")
    nk, n_cell = int(hk_c.shape[0]), int(hk_c.shape[1])
    kp = np.ascontiguousarray(kpts_frac, dtype=np.float64)
    rv = np.ascontiguousarray(rvecs, dtype=np.float64)
    n_r = int(rv.shape[0])
    hk_re = np.ascontiguousarray(hk_c.real, dtype=np.float64)
    hk_im = np.ascontiguousarray(hk_c.imag, dtype=np.float64)
    n_orb = n_r * n_cell
    out = np.empty((n_orb, n_orb), dtype=np.float64)
    lib = require_lib_gdft()
    rc = lib.gdft_dmet_kspace_rdm1(
        _blas_ptr(),
        nk,
        n_cell,
        int(n_occ_tot),
        _f64_ptr(hk_re),
        _f64_ptr(hk_im),
        _f64_ptr(kp),
        _f64_ptr(rv),
        n_r,
        _f64_ptr(out),
    )
    if rc != 0:
        raise GDFTError(f"gdft_dmet_kspace_rdm1 failed with status {rc}", code=ffi.GDFT_ERR_RUNTIME)
    return out


def dmet_hubbard(
    h1: np.ndarray,
    n_imp: int,
    n_occ_spin: int,
    u: float,
    *,
    target_n_imp: float | None = None,
    cfg: CorrSolidConfig | None = None,
) -> DMETResult:
    """Solve a periodic or finite Hubbard lattice via single-shot DMET with C11 FCI impurity solver.

    Args:
        h1: One-body lattice Hamiltonian of shape ``(n_site, n_site)`` in Hartree.
        n_imp: Number of impurity sites (indexed ``0 .. n_imp - 1``).
        n_occ_spin: Number of occupied electrons per spin channel in the full lattice.
        u: On-site Hubbard interaction ``U`` in Hartree.
        target_n_imp: Target total electrons (both spins) on the impurity fragment; defaults to
            ``2 * n_occ_spin * n_imp / n_site``.
        cfg: Optional ``CorrSolidConfig`` instance.

    Returns:
        ``DMETResult`` containing ``e_site``, ``e_frag``, ``mu``, ``n_imp_elec``, and ``rdm1_emb``.
    """
    h_arr = np.ascontiguousarray(h1, dtype=np.float64)
    if h_arr.ndim != 2 or h_arr.shape[0] != h_arr.shape[1]:
        raise GDFTValidationError("h1 must be a square 2D array", code=ffi.GDFT_ERR_PARAM, field="h1")
    n_site = int(h_arr.shape[0])
    ni = int(n_imp)
    target = float(2.0 * n_occ_spin * ni / n_site) if target_n_imp is None else float(target_n_imp)
    c_cfg = _resolve_cfg(cfg).to_c()
    res = ffi.gdft_dmet_res()
    rdm_buf = np.empty((2 * ni) * (2 * ni), dtype=np.float64)
    lib = require_lib_gdft()
    rc = lib.gdft_dmet_hubbard(
        _blas_ptr(),
        n_site,
        ni,
        int(n_occ_spin),
        _f64_ptr(h_arr),
        float(u),
        target,
        ctypes.byref(c_cfg),
        ctypes.byref(res),
        _f64_ptr(rdm_buf),
    )
    if rc != 0:
        raise GDFTError(f"gdft_dmet_hubbard failed with status {rc}", code=ffi.GDFT_ERR_RUNTIME)
    n_emb = int(res.n_emb)
    return DMETResult(
        e_site=float(res.e_site),
        e_frag=float(res.e_frag),
        mu=float(res.mu),
        n_imp_elec=float(res.n_imp_elec),
        n_bath=int(res.n_bath),
        n_emb=n_emb,
        mu_iters=int(res.mu_iters),
        converged=bool(res.converged),
        rdm1_emb=rdm_buf[: n_emb * n_emb].reshape(n_emb, n_emb).copy(),
    )


class DMET:
    """Single-shot periodic/fragment DMET solver backed by C11 FCI impurity diagonalization."""

    def __init__(
        self,
        h1: np.ndarray,
        n_imp: int,
        n_occ_spin: int,
        u: float,
        *,
        target_n_imp: float | None = None,
        cfg: CorrSolidConfig | None = None,
    ) -> None:
        """Configure a DMET calculation on a lattice Hamiltonian.

        Args:
            h1: One-body lattice Hamiltonian of shape ``(n_site, n_site)`` in Hartree.
            n_imp: Number of impurity sites.
            n_occ_spin: Number of occupied electrons per spin channel.
            u: On-site Hubbard interaction ``U`` in Hartree.
            target_n_imp: Optional target impurity electron count.
            cfg: Optional ``CorrSolidConfig`` instance.
        """
        self.h1 = np.ascontiguousarray(h1, dtype=np.float64)
        self.n_imp = int(n_imp)
        self.n_occ_spin = int(n_occ_spin)
        self.u = float(u)
        self.target_n_imp = target_n_imp
        self.cfg = _resolve_cfg(cfg)
        self.result: DMETResult | None = None

    def kernel(self) -> DMETResult:
        """Execute the C11 DMET solver and return the ``DMETResult``."""
        self.result = dmet_hubbard(
            self.h1,
            self.n_imp,
            self.n_occ_spin,
            self.u,
            target_n_imp=self.target_n_imp,
            cfg=self.cfg,
        )
        return self.result


def dmft_matsubara_grid(beta: float = BETA, n_matsubara: int = N_MATSUBARA) -> np.ndarray:
    r"""Generate positive fermionic Matsubara frequencies ``(2n + 1) * pi / beta``.

    Args:
        beta: Inverse temperature in :math:`\mathrm{Hartree}^{-1}` (default ``32.0``).
        n_matsubara: Number of frequencies (default ``128``).

    Returns:
        1D array of Matsubara frequencies in Hartree.
    """
    omega = np.empty(int(n_matsubara), dtype=np.float64)
    lib = require_lib_gdft()
    rc = lib.gdft_dmft_matsubara_grid(float(beta), int(n_matsubara), _f64_ptr(omega))
    if rc != 0:
        raise GDFTError(f"gdft_dmft_matsubara_grid failed with status {rc}", code=ffi.GDFT_ERR_RUNTIME)
    return omega


def dmft_gloc(eps_k: np.ndarray, weights: np.ndarray, mu: float, omega: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    r"""Compute the local lattice Matsubara Green's function ``G_loc(i w_n)``.

    Args:
        eps_k: Band dispersion energies of shape ``(nk,)`` in Hartree.
        weights: Normalized k-point weights of shape ``(nk,)``.
        mu: Chemical potential in Hartree.
        omega: Matsubara frequencies of shape ``(n_matsubara,)`` in Hartree.
        sigma: Complex self-energy of shape ``(n_matsubara,)`` in Hartree.

    Returns:
        Complex local Green's function of shape ``(n_matsubara,)`` in :math:`\mathrm{Hartree}^{-1}`.
    """
    ek = np.ascontiguousarray(eps_k, dtype=np.float64)
    wk = np.ascontiguousarray(weights, dtype=np.float64)
    om = np.ascontiguousarray(omega, dtype=np.float64)
    sig = np.ascontiguousarray(sigma, dtype=np.complex128)
    sr = np.ascontiguousarray(sig.real, dtype=np.float64)
    si = np.ascontiguousarray(sig.imag, dtype=np.float64)
    nw = int(om.size)
    gr = np.empty(nw, dtype=np.float64)
    gi = np.empty(nw, dtype=np.float64)
    lib = require_lib_gdft()
    rc = lib.gdft_dmft_gloc(
        int(ek.size),
        _f64_ptr(ek),
        _f64_ptr(wk),
        float(mu),
        nw,
        _f64_ptr(om),
        _f64_ptr(sr),
        _f64_ptr(si),
        _f64_ptr(gr),
        _f64_ptr(gi),
    )
    if rc != 0:
        raise GDFTError(f"gdft_dmft_gloc failed with status {rc}", code=ffi.GDFT_ERR_RUNTIME)
    return gr + 1j * gi


def dmft_aim_ed(
    eps_imp: float,
    mu: float,
    u: float,
    eps_bath: np.ndarray,
    v_bath: np.ndarray,
    beta: float,
    omega: np.ndarray,
    *,
    cfg: CorrSolidConfig | None = None,
) -> dict[str, Any]:
    r"""Solve the Anderson Impurity Model via C11 exact diagonalization and Lehmann Green's function.

    Args:
        eps_imp: Impurity orbital energy in Hartree.
        mu: Chemical potential in Hartree.
        u: On-site Hubbard interaction ``U`` in Hartree.
        eps_bath: Bath energies of shape ``(n_bath,)`` in Hartree.
        v_bath: Impurity-bath hybridization hoppings of shape ``(n_bath,)`` in Hartree.
        beta: Inverse temperature in :math:`\mathrm{Hartree}^{-1}`.
        omega: Positive Matsubara frequencies of shape ``(n_matsubara,)`` in Hartree.
        cfg: Optional ``CorrSolidConfig`` tolerances.

    Returns:
        Dictionary with keys ``g_iw`` (complex array), ``n_imp``, ``double_occ``, and ``e_imp``.
    """
    eb = np.ascontiguousarray(eps_bath, dtype=np.float64)
    vb = np.ascontiguousarray(v_bath, dtype=np.float64)
    om = np.ascontiguousarray(omega, dtype=np.float64)
    nb = int(eb.size)
    nw = int(om.size)
    gr = np.empty(nw, dtype=np.float64)
    gi = np.empty(nw, dtype=np.float64)
    n_imp = ctypes.c_double(0.0)
    docc = ctypes.c_double(0.0)
    e_imp = ctypes.c_double(0.0)
    eb_ptr = _f64_ptr(eb) if nb > 0 else ctypes.POINTER(ctypes.c_double)()
    vb_ptr = _f64_ptr(vb) if nb > 0 else ctypes.POINTER(ctypes.c_double)()
    c_cfg = _resolve_cfg(cfg).to_c()
    lib = require_lib_gdft()
    rc = lib.gdft_dmft_aim_ed(
        _blas_ptr(),
        float(eps_imp),
        float(mu),
        float(u),
        nb,
        eb_ptr,
        vb_ptr,
        float(beta),
        nw,
        _f64_ptr(om),
        ctypes.byref(c_cfg),
        _f64_ptr(gr),
        _f64_ptr(gi),
        ctypes.byref(n_imp),
        ctypes.byref(docc),
        ctypes.byref(e_imp),
    )
    if rc != 0:
        raise GDFTError(f"gdft_dmft_aim_ed failed with status {rc}", code=ffi.GDFT_ERR_RUNTIME)
    return {
        "g_iw": gr + 1j * gi,
        "n_imp": float(n_imp.value),
        "double_occ": float(docc.value),
        "e_imp": float(e_imp.value),
    }


def dmft_fit_bath(
    omega: np.ndarray,
    hyb: np.ndarray,
    n_bath: int = N_BATH,
    *,
    cfg: CorrSolidConfig | None = None,
    eps_bath: np.ndarray | None = None,
    v_bath: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit an Anderson bath discretization to a Matsubara hybridization function.

    Args:
        omega: Positive Matsubara frequencies of shape ``(n_matsubara,)`` in Hartree.
        hyb: Complex hybridization function ``Delta(i w_n)`` of shape ``(n_matsubara,)`` in Hartree.
        n_bath: Number of bath orbitals (default ``4``).
        cfg: Optional ``CorrSolidConfig`` instance.
        eps_bath: Optional initial bath energies of shape ``(n_bath,)``.
        v_bath: Optional initial bath hoppings of shape ``(n_bath,)``.

    Returns:
        Tuple ``(eps_bath, v_bath, err)`` where ``err`` is the final RMS fitting residual.
    """
    om = np.ascontiguousarray(omega, dtype=np.float64)
    hc = np.ascontiguousarray(hyb, dtype=np.complex128)
    hr = np.ascontiguousarray(hc.real, dtype=np.float64)
    hi = np.ascontiguousarray(hc.imag, dtype=np.float64)
    nb = int(n_bath)
    eb = np.zeros(nb, dtype=np.float64) if eps_bath is None else np.ascontiguousarray(eps_bath, dtype=np.float64).copy()
    vb = np.zeros(nb, dtype=np.float64) if v_bath is None else np.ascontiguousarray(v_bath, dtype=np.float64).copy()
    err = ctypes.c_double(0.0)
    c_cfg = _resolve_cfg(cfg).to_c()
    lib = require_lib_gdft()
    rc = lib.gdft_dmft_fit_bath(
        _blas_ptr(),
        int(om.size),
        _f64_ptr(om),
        _f64_ptr(hr),
        _f64_ptr(hi),
        nb,
        ctypes.byref(c_cfg),
        _f64_ptr(eb) if nb > 0 else ctypes.POINTER(ctypes.c_double)(),
        _f64_ptr(vb) if nb > 0 else ctypes.POINTER(ctypes.c_double)(),
        ctypes.byref(err),
    )
    if rc != 0:
        raise GDFTError(f"gdft_dmft_fit_bath failed with status {rc}", code=ffi.GDFT_ERR_RUNTIME)
    return eb, vb, float(err.value)


def dmft_solve(
    eps_k: np.ndarray,
    weights: np.ndarray,
    mu: float,
    u: float,
    *,
    cfg: CorrSolidConfig | None = None,
) -> DMFTResult:
    """Run single-site DMFT self-consistency with C11 ED impurity solver and DIIS mixing.

    Args:
        eps_k: Band dispersion energies of shape ``(nk,)`` in Hartree.
        weights: Normalized k-point weights of shape ``(nk,)``.
        mu: Chemical potential in Hartree.
        u: On-site Hubbard interaction ``U`` in Hartree.
        cfg: Optional ``CorrSolidConfig`` instance.

    Returns:
        ``DMFTResult`` containing ``z_qp``, ``n_imp``, ``double_occ``, ``omega``, ``sigma``, and ``gloc``.
    """
    ek = np.ascontiguousarray(eps_k, dtype=np.float64)
    wk = np.ascontiguousarray(weights, dtype=np.float64)
    c = _resolve_cfg(cfg)
    c_cfg = c.to_c()
    nw = int(c.n_matsubara)
    res = ffi.gdft_dmft_res()
    om = np.empty(nw, dtype=np.float64)
    sr = np.empty(nw, dtype=np.float64)
    si = np.empty(nw, dtype=np.float64)
    gr = np.empty(nw, dtype=np.float64)
    gi = np.empty(nw, dtype=np.float64)
    lib = require_lib_gdft()
    rc = lib.gdft_dmft_solve(
        _blas_ptr(),
        int(ek.size),
        _f64_ptr(ek),
        _f64_ptr(wk),
        float(mu),
        float(u),
        ctypes.byref(c_cfg),
        ctypes.byref(res),
        _f64_ptr(om),
        _f64_ptr(sr),
        _f64_ptr(si),
        _f64_ptr(gr),
        _f64_ptr(gi),
    )
    if rc != 0:
        raise GDFTError(f"gdft_dmft_solve failed with status {rc}", code=ffi.GDFT_ERR_RUNTIME)
    return DMFTResult(
        z_qp=float(res.z_qp),
        n_imp=float(res.n_imp),
        double_occ=float(res.double_occ),
        e_imp=float(res.e_imp),
        bath_err=float(res.bath_err),
        sigma_err=float(res.sigma_err),
        iters=int(res.iters),
        converged=bool(res.converged),
        omega=om,
        sigma=sr + 1j * si,
        gloc=gr + 1j * gi,
    )


def bethe_dispersion(t: float = 1.0, nk: int = 64) -> tuple[np.ndarray, np.ndarray]:
    r"""Build Gauss-Chebyshev quadrature nodes and weights for the Bethe lattice semicircular DOS.

    Args:
        t: Hopping amplitude ``t`` (half-bandwidth ``D = 2t``) in Hartree (default ``1.0``).
        nk: Number of quadrature nodes (default ``64``).

    Returns:
        Tuple ``(eps_k, weights)`` representing the semicircular DOS :math:`\rho(\varepsilon) = \frac{2}{\pi D^2}\sqrt{D^2 - \varepsilon^2}`.
    """
    n = int(nk)
    idx = np.arange(1, n + 1, dtype=np.float64)
    theta = idx * np.pi / (n + 1.0)
    eps_k = (2.0 * float(t)) * np.cos(theta)
    weights = (2.0 / (n + 1.0)) * (np.sin(theta) ** 2)
    weights /= np.sum(weights)
    return eps_k, weights


def chain_dispersion(t: float = 1.0, nk: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Build uniform k-point dispersion ``eps_k = -2 t cos(2 pi k / nk)`` for a 1D Hubbard chain.

    Args:
        t: Nearest-neighbor hopping amplitude in Hartree (default ``1.0``).
        nk: Number of k-points (default ``64``).

    Returns:
        Tuple ``(eps_k, weights)`` with uniform weights ``1 / nk``.
    """
    n = int(nk)
    k = 2.0 * np.pi * np.arange(n, dtype=np.float64) / n
    eps_k = -2.0 * float(t) * np.cos(k)
    weights = np.full(n, 1.0 / n, dtype=np.float64)
    return eps_k, weights


class DMFT:
    """Single-site DMFT solver backed by C11 ED impurity diagonalization and DIIS mixing."""

    def __init__(
        self,
        eps_k: np.ndarray,
        weights: np.ndarray,
        mu: float,
        u: float,
        *,
        cfg: CorrSolidConfig | None = None,
    ) -> None:
        """Configure a single-site DMFT calculation.

        Args:
            eps_k: Band dispersion energies of shape ``(nk,)`` in Hartree.
            weights: Normalized k-point weights of shape ``(nk,)``.
            mu: Chemical potential in Hartree.
            u: On-site Hubbard interaction ``U`` in Hartree.
            cfg: Optional ``CorrSolidConfig`` instance.
        """
        self.eps_k = np.ascontiguousarray(eps_k, dtype=np.float64)
        self.weights = np.ascontiguousarray(weights, dtype=np.float64)
        self.mu = float(mu)
        self.u = float(u)
        self.cfg = _resolve_cfg(cfg)
        self.result: DMFTResult | None = None

    def kernel(self) -> DMFTResult:
        """Execute the C11 DMFT self-consistency loop and return the ``DMFTResult``."""
        self.result = dmft_solve(self.eps_k, self.weights, self.mu, self.u, cfg=self.cfg)
        return self.result


__all__ = [
    "BATH_TOL",
    "BETA",
    "DIIS_REG",
    "DIIS_SPACE",
    "DMET",
    "DMFT",
    "EIG_CUT",
    "LR_ALPHA",
    "MAX_ITER",
    "MIX",
    "MU_TOL",
    "N_BATH",
    "N_MATSUBARA",
    "SCF_TOL",
    "CorrSolidConfig",
    "DMETResult",
    "DMFTResult",
    "bethe_dispersion",
    "chain_dispersion",
    "dftu_dudarev",
    "dftu_liechtenstein",
    "dftu_project",
    "dftu_unproject",
    "dftuv_intersite",
    "dftuv_unproject",
    "dmet_bath",
    "dmet_hubbard",
    "dmet_kspace_rdm1",
    "dmft_aim_ed",
    "dmft_fit_bath",
    "dmft_gloc",
    "dmft_matsubara_grid",
    "dmft_solve",
    "lowdin_projectors",
    "lr_dft",
    "lr_hubbard",
    "lr_invert",
]
