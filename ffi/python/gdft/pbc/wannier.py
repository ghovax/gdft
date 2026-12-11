r"""Native C11 float64 Maximally Localized Wannier Functions (MLWFs), Berry-phase
polarization, Born effective charges, piezoelectric tensors, Berry curvature,
anomalous Hall conductivity, and Chern / :math:`\mathbb{Z}_2` topological invariants.

All Wannier spreads, Berry polarizations, Berry curvatures, piezoelectric tensors, and anomalous Hall conductivities are returned in atomic units (bohr, :math:`\mathrm{bohr}^2`, :math:`e/\mathrm{bohr}^2`, :math:`e^2/(\hbar\,\mathrm{bohr})`), with 2D Hall conductance additionally reported in :math:`e^2/h`.
"""

from __future__ import annotations

import ctypes
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .. import _ffi as ffi
from .. import _units
from .._bridge import require_lib_gdft
from ..errors import GDFTError, GDFTValidationError, check_rc
from ..scf import _resolve_nthreads
from .gto import Cell
from .mp import _init_pbc_c_job

GAUGE_PERIODIC: int = int(ffi.GDFT_WANN_GAUGE_PERIODIC)
GAUGE_LATTICE: int = int(ffi.GDFT_WANN_GAUGE_LATTICE)
MAX_NB: int = int(ffi.GDFT_WANN_MAX_NB)


def _f64_ptr(arr: np.ndarray) -> ctypes.POINTER(ctypes.c_double):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _i32_ptr(arr: np.ndarray) -> ctypes.POINTER(ctypes.c_int):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int))


def _as_c128(arr: Any, name: str) -> np.ndarray:
    out = np.ascontiguousarray(arr, dtype=np.complex128)
    if not np.all(np.isfinite(out)):
        raise GDFTValidationError(f"{name} contains non-finite values", code=ffi.GDFT_ERR_PARAM, field=name)
    return out


def _c128_ptr(arr: np.ndarray) -> ctypes.POINTER(ctypes.c_double):
    return arr.view(np.float64).ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _as_lat3(a_lat: Any) -> np.ndarray:
    arr = np.ascontiguousarray(a_lat, dtype=np.float64)
    if arr.shape != (3, 3):
        raise GDFTValidationError("a_lat must have shape (3, 3)", code=ffi.GDFT_ERR_PARAM, field="a_lat")
    return arr


def _as_nk3(nk: Sequence[int]) -> np.ndarray:
    vals = [int(x) for x in nk]
    if len(vals) != 3 or any(v < 1 for v in vals):
        raise GDFTValidationError(
            "nk must be a length-3 sequence of positive integers", code=ffi.GDFT_ERR_PARAM, field="nk"
        )
    return np.ascontiguousarray(vals, dtype=np.int32)


def _as_lat_c9(arr: np.ndarray) -> Any:
    return (ctypes.c_double * 9)(*arr.ravel())


def _as_nk_c3(arr: np.ndarray) -> Any:
    return (ctypes.c_int * 3)(*arr.ravel())


def _blas_ptr() -> Any:
    lib = require_lib_gdft()
    if hasattr(ffi.LIB_GDFT, "gdft_default_blas"):
        return None
    del lib
    return None


@dataclass
class WannierConfig:
    r"""Configurable tolerances and limits mirroring C11 ``gdft_wann_cfg``.

    Attributes:
        conv_tol: Spread convergence tolerance :math:`|\Delta\Omega|` in :math:`\mathrm{bohr}^2` (default ``1e-10``).
        dis_tol: SMV disentanglement tolerance :math:`|\Delta\Omega_I|` in :math:`\mathrm{bohr}^2` (default ``1e-10``).
        max_iter: Maximum Marzari-Vanderbilt localization iterations (default ``256``).
        dis_max_iter: Maximum SMV disentanglement iterations (default ``128``).
        step: Initial unitary steepest-descent / CG step factor (default ``0.25``).
        mix: SMV subspace linear mixing parameter in ``(0, 1]`` (default ``0.5``).
        smear: Lorentzian broadening width in Hartree for Kubo AHC (default ``1e-4``).
        fd_disp: Finite-difference atomic displacement in bohr for Born charges (default ``1e-3``).
        fd_strain: Finite-difference homogeneous strain step for piezoelectricity (default ``1e-3``).
        use_cg: Use Polak-Ribiere CG when ``True`` or steepest descent when ``False``.
        nthreads: OpenMP thread count (default ``1``).
        dis_win_min: Outer disentanglement energy window minimum in Hartree.
        dis_win_max: Outer disentanglement energy window maximum in Hartree.
        dis_froz_min: Inner frozen window minimum in Hartree (disabled when ``min > max``).
        dis_froz_max: Inner frozen window maximum in Hartree (disabled when ``min > max``).
        eps: Numerical zero and singularity epsilon (default ``1e-14``).
        deg_tol: Degeneracy grouping tolerance for eigenphases and shell weights (default ``1e-10``).
        shell_tol: Relative ``|b|^2`` shell grouping tolerance for B1 stencil (default ``1e-9``).
        zero_tol: Zero-pivot and CG quadratic-step denominator threshold (default ``1e-18``).
        shell_sv_tol: Relative eigenvalue cutoff in B1 shell solver (default ``1e-12``).
        shell_res_tol: B1 completeness residual tolerance (default ``1e-8``).
        grad_tol: Spread-minimization gradient-norm convergence tolerance in :math:`\mathrm{bohr}^2` (default ``1e-13``).
    """

    conv_tol: float = 1e-10
    dis_tol: float = 1e-10
    max_iter: int = 256
    dis_max_iter: int = 128
    step: float = 0.25
    mix: float = 0.5
    smear: float = 1e-4
    fd_disp: float = 1e-3
    fd_strain: float = 1e-3
    use_cg: bool = True
    nthreads: int = 0
    dis_win_min: float = -1e30
    dis_win_max: float = 1e30
    dis_froz_min: float = 1e30
    dis_froz_max: float = -1e30
    eps: float = 1e-14
    deg_tol: float = 1e-10
    shell_tol: float = 1e-9
    zero_tol: float = 1e-18
    shell_sv_tol: float = 1e-12
    shell_res_tol: float = 1e-8
    grad_tol: float = 1e-13

    def as_c(self) -> ffi.gdft_wann_cfg:
        """Convert this configuration into a C11 ``gdft_wann_cfg`` struct.

        Returns:
            Populated ``gdft_wann_cfg`` ctypes structure.
        """
        lib = require_lib_gdft()
        c_cfg = ffi.gdft_wann_cfg()
        lib.gdft_wann_cfg_init(ctypes.byref(c_cfg))
        c_cfg.conv_tol = float(self.conv_tol)
        c_cfg.dis_tol = float(self.dis_tol)
        c_cfg.max_iter = int(self.max_iter)
        c_cfg.dis_max_iter = int(self.dis_max_iter)
        c_cfg.step = float(self.step)
        c_cfg.mix = float(self.mix)
        c_cfg.smear = float(self.smear)
        c_cfg.fd_disp = float(self.fd_disp)
        c_cfg.fd_strain = float(self.fd_strain)
        c_cfg.use_cg = 1 if self.use_cg else 0
        c_cfg.nthreads = _resolve_nthreads(self.nthreads)
        c_cfg.dis_win_min = float(self.dis_win_min)
        c_cfg.dis_win_max = float(self.dis_win_max)
        c_cfg.dis_froz_min = float(self.dis_froz_min)
        c_cfg.dis_froz_max = float(self.dis_froz_max)
        c_cfg.eps = float(self.eps)
        c_cfg.deg_tol = float(self.deg_tol)
        c_cfg.shell_tol = float(self.shell_tol)
        c_cfg.zero_tol = float(self.zero_tol)
        c_cfg.shell_sv_tol = float(self.shell_sv_tol)
        c_cfg.shell_res_tol = float(self.shell_res_tol)
        c_cfg.grad_tol = float(self.grad_tol)
        return c_cfg


@dataclass
class ShellResult:
    r"""Marzari-Vanderbilt B1 finite-difference neighbor shell data.

    Attributes:
        b_lat: Row-major reciprocal lattice vectors in :math:`\mathrm{bohr}^{-1}`, shape ``(3, 3)``.
        nb: Number of neighbor vectors in the shell.
        b_cart: Cartesian neighbor vectors in :math:`\mathrm{bohr}^{-1}`, shape ``(nb, 3)``.
        wb: Shell weights in :math:`\mathrm{bohr}^2`, shape ``(nb,)``.
        nn_k: Wrapped neighbor k-point indices, shape ``(nk_tot, nb)``.
        nn_g: Integer reciprocal-lattice shift vectors, shape ``(nk_tot, nb, 3)``.
    """

    b_lat: np.ndarray
    nb: int
    b_cart: np.ndarray
    wb: np.ndarray
    nn_k: np.ndarray
    nn_g: np.ndarray


@dataclass
class DisentangleResult:
    r"""Output of SMV subspace disentanglement.

    Attributes:
        u_dis: Orthonormal subspace matrices ``U_dis(k)``, shape ``(nk_tot, n_bands, n_wann)``.
        m_sub: Disentangled overlap matrices, shape ``(nk_tot, nb, n_wann, n_wann)``.
        omega_i: Final gauge-invariant spread in :math:`\mathrm{bohr}^2`.
        iters: Number of SMV iterations executed.
        converged: Whether ``|dOmega_I| < dis_tol`` was reached.
    """

    u_dis: np.ndarray
    m_sub: np.ndarray
    omega_i: float
    iters: int
    converged: bool


@dataclass
class WannierResult:
    r"""Output of Marzari-Vanderbilt MLWF gauge optimization.

    Attributes:
        u: Unitary gauge matrices :math:`U(\mathbf{k})`, shape ``(nk_tot, n_wann, n_wann)``.
        centers: Wannier function centers in bohr, shape ``(n_wann, 3)``.
        spreads: Individual Wannier spreads in :math:`\mathrm{bohr}^2`, shape ``(n_wann,)``.
        omega_total: Total spread :math:`\Omega_I + \Omega_D + \Omega_{\mathrm{OD}}` in :math:`\mathrm{bohr}^2`.
        omega_i: Gauge-invariant spread in :math:`\mathrm{bohr}^2`.
        omega_d: Diagonal spread in :math:`\mathrm{bohr}^2`.
        omega_od: Off-diagonal spread in :math:`\mathrm{bohr}^2`.
        grad_norm: Final gradient Frobenius norm.
        iters: Number of localization iterations executed.
        converged: Whether ``|dOmega| < conv_tol`` was reached.
    """

    u: np.ndarray
    centers: np.ndarray
    spreads: np.ndarray
    omega_total: float
    omega_i: float
    omega_d: float
    omega_od: float
    grad_norm: float
    iters: int
    converged: bool


@dataclass
class WannierHam:
    """Real-space Wannier tight-binding Hamiltonian ``H(R)``.

    Attributes:
        r_int: Integer lattice vectors ``R``, shape ``(nr, 3)``.
        r_cart: Cartesian lattice vectors ``R`` in bohr, shape ``(nr, 3)``.
        ham_r: Complex Hermitian matrices ``H(R)`` in Hartree, shape ``(nr, n_wann, n_wann)``.
    """

    r_int: np.ndarray
    r_cart: np.ndarray
    ham_r: np.ndarray

    def interp(
        self,
        kpts_frac: Any,
        *,
        return_vecs: bool = False,
        nthreads: int = 0,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Interpolate Wannier bands at fractional k-points ``kpts_frac``.

        Args:
            kpts_frac: Fractional k-points, shape ``(nk_q, 3)``.
            return_vecs: If ``True``, also return eigenvectors of shape ``(nk_q, n_wann, n_wann)``.
            nthreads: OpenMP thread count.

        Returns:
            Eigenvalues in Hartree of shape ``(nk_q, n_wann)``, or ``(eigvals, vecs)`` when ``return_vecs=True``.
        """
        return interp(self, kpts_frac, return_vecs=return_vecs, nthreads=nthreads)

    def ahc(
        self,
        a_lat: Any,
        nk_interp: Sequence[int],
        e_fermi: float,
        *,
        temp_ha: float = 0.0,
        cfg: WannierConfig | None = None,
    ) -> AHCResult:
        """Evaluate Kubo Anomalous Hall Conductivity on a dense k-mesh.

        Args:
            a_lat: Row-major direct lattice vectors in bohr, shape ``(3, 3)``.
            nk_interp: Dense interpolation k-mesh ``(nk1, nk2, nk3)``.
            e_fermi: Fermi energy in Hartree.
            temp_ha: Electronic temperature in Hartree (``0.0`` uses step occupation).
            cfg: Optional ``WannierConfig`` controlling broadening ``smear`` and threads.

        Returns:
            ``AHCResult`` containing conductivity tensors in atomic units and :math:`e^2/h`.
        """
        return ahc(a_lat, self, nk_interp, e_fermi, temp_ha=temp_ha, cfg=cfg)


@dataclass
class BerryPolResult:
    r"""King-Smith-Vanderbilt Berry-phase electric polarization result.

    Attributes:
        berry_phase: String-averaged Berry phase per lattice axis in ``(-pi, pi]``, shape ``(3,)``.
        pol_el: Electronic polarization in atomic units (:math:`e / \mathrm{bohr}^2`), shape ``(3,)``.
        pol_ion: Ionic polarization in atomic units (:math:`e / \mathrm{bohr}^2`), shape ``(3,)``.
        pol_tot: Total polarization wrapped modulo polarization quantum, shape ``(3,)``.
        pol_quant: Polarization quantum vectors, shape ``(3, 3)``.
        volume: Unit-cell volume in :math:`\mathrm{bohr}^3`.
    """

    berry_phase: np.ndarray
    pol_el: np.ndarray
    pol_ion: np.ndarray
    pol_tot: np.ndarray
    pol_quant: np.ndarray
    volume: float


@dataclass
class ChernResult:
    r"""Fukui-Hatsugai-Suzuki (FHS) discrete Berry curvature and Chern number result.

    Attributes:
        chern: Exact floating-point Chern number ``(1/2pi) sum F_12``.
        chern_int: Nearest integer Chern number.
        max_plaq: Maximum absolute plaquette flux ``|F_12|`` in radians.
        area_bz: 2D Brillouin-zone slice area in :math:`\mathrm{bohr}^{-2}`.
        curv: Optional discrete Berry curvature grid in :math:`\mathrm{bohr}^2`, shape ``(nk[ax1], nk[ax2])``.
    """

    chern: float
    chern_int: int
    max_plaq: float
    area_bz: float
    curv: np.ndarray | None


@dataclass
class WilsonZ2Result:
    r"""Wilson-loop hybrid Wannier Charge Centers (WCCs) and :math:`\mathbb{Z}_2` topological invariant result.

    Attributes:
        z2: :math:`\mathbb{Z}_2` topological invariant (``0`` trivial, ``1`` topological).
        winding: Full-BZ Wilson-loop phase winding number.
        max_gap: Minimum over ``k_perp`` of the largest circular WCC gap in radians.
        wcc: Optional sorted WCC phases in ``[-pi, pi)``, shape ``(nk[ax2], n_occ)``.
    """

    z2: int
    winding: float
    max_gap: float
    wcc: np.ndarray | None


@dataclass
class AHCResult:
    r"""Kubo Anomalous Hall Conductivity result.

    Attributes:
        sigma: 3x3 conductivity tensor in atomic units (:math:`e^2/(\hbar\,\mathrm{bohr})` in 3D, :math:`e^2/\hbar` in 2D).
        sigma_e2h: 3x3 2D Hall conductance in units of :math:`e^2/h`.
        omega_int: 3x3 BZ-averaged Berry curvature tensor in :math:`\mathrm{bohr}^2`.
    """

    sigma: np.ndarray
    sigma_e2h: np.ndarray
    omega_int: np.ndarray


@dataclass
class PBCBlochResult:
    r"""Periodic Bloch states, overlaps, and Berry polarization extracted from a ``gdft.pbc.gto.Cell``.

    Attributes:
        nao: Number of unit-cell atomic orbitals.
        nocc: Number of occupied bands per k-point.
        eigvals: Bloch eigenvalues in Hartree, shape ``(nk_tot, nao)``.
        u: Bloch eigenvectors :math:`C(\mathbf{k})`, shape ``(nk_tot, nao, nao)``.
        m_kb: Optional occupied overlap matrices ``M(k,b)``, shape ``(nk_tot, nb, nocc, nocc)``.
        pol: Optional equilibrium ``BerryPolResult``.
        shells: ``ShellResult`` for the k-mesh.
    """

    nao: int
    nocc: int
    eigvals: np.ndarray
    u: np.ndarray
    m_kb: np.ndarray | None
    pol: BerryPolResult | None
    shells: ShellResult


def shells(a_lat: Any, nk: Sequence[int], *, cfg: WannierConfig | None = None) -> ShellResult:
    r"""Construct Marzari-Vanderbilt B1 finite-difference neighbor shells for a uniform k-mesh.

    Args:
        a_lat: Row-major direct lattice vectors in bohr, shape ``(3, 3)``.
        nk: Uniform k-mesh dimensions ``(nk1, nk2, nk3)``.
        cfg: Optional ``WannierConfig`` tolerances.

    Returns:
        ``ShellResult`` satisfying :math:`\sum_s w_s b_{s,a} b_{s,b} = \delta_{ab}` on active axes.
    """
    lib = require_lib_gdft()
    lat = _as_lat3(a_lat)
    nk_arr = _as_nk3(nk)
    nk_tot = int(nk_arr[0] * nk_arr[1] * nk_arr[2])
    c_cfg = (cfg or WannierConfig()).as_c()

    b_lat = (ctypes.c_double * 9)()
    nb_c = ctypes.c_int(0)
    b_cart = np.zeros((MAX_NB, 3), dtype=np.float64)
    wb = np.zeros((MAX_NB,), dtype=np.float64)
    nn_k = np.zeros((nk_tot, MAX_NB), dtype=np.int32)
    nn_g = np.zeros((nk_tot, MAX_NB, 3), dtype=np.int32)

    rc = lib.gdft_wann_shells(
        ctypes.byref(c_cfg),
        _as_lat_c9(lat),
        _as_nk_c3(nk_arr),
        b_lat,
        ctypes.byref(nb_c),
        _f64_ptr(b_cart),
        _f64_ptr(wb),
        _i32_ptr(nn_k),
        _i32_ptr(nn_g),
    )
    check_rc(rc, "gdft_wann_shells")
    nb = int(nb_c.value)
    return ShellResult(
        b_lat=np.array(list(b_lat), dtype=np.float64).reshape(3, 3),
        nb=nb,
        b_cart=b_cart[:nb].copy(),
        wb=wb[:nb].copy(),
        nn_k=nn_k.ravel()[: nk_tot * nb].reshape(nk_tot, nb).copy(),
        nn_g=nn_g.ravel()[: nk_tot * nb * 3].reshape(nk_tot, nb, 3).copy(),
    )


def overlaps(
    u: Any,
    b_cart: Any,
    b_lat: Any,
    nn_k: Any,
    *,
    s_kb: Any = None,
    nn_g: Any = None,
    orb_pos: Any = None,
    gauge: int = GAUGE_PERIODIC,
    nthreads: int = 0,
    cfg: WannierConfig | None = None,
) -> np.ndarray:
    r"""Compute Bloch overlap matrices :math:`M^{(\mathbf{k},\mathbf{b})}_{mn} = \langle u_{m\mathbf{k}} | u_{n,\mathbf{k}+\mathbf{b}} \rangle`.

    Args:
        u: Complex Bloch eigenvectors, shape ``(nk_tot, n_orb, n_bands)``.
        b_cart: Cartesian neighbor vectors in :math:`\mathrm{bohr}^{-1}`, shape ``(nb, 3)``.
        b_lat: Reciprocal lattice vectors in :math:`\mathrm{bohr}^{-1}`, shape ``(3, 3)``.
        nn_k: Neighbor k-point indices, shape ``(nk_tot, nb)``.
        s_kb: Optional complex AO overlap metric, shape ``(nk_tot, nb, n_orb, n_orb)``.
        nn_g: Optional integer reciprocal-lattice shift vectors, shape ``(nk_tot, nb, 3)``.
        orb_pos: Optional Cartesian orbital positions in bohr, shape ``(n_orb, 3)``.
        gauge: Phase convention (``GAUGE_PERIODIC`` or ``GAUGE_LATTICE``).
        nthreads: OpenMP thread count.
        cfg: Optional ``WannierConfig`` tolerances.

    Returns:
        Complex overlap array ``m_kb`` of shape ``(nk_tot, nb, n_bands, n_bands)``.
    """
    lib = require_lib_gdft()
    c_cfg = (cfg or WannierConfig()).as_c()
    u_arr = _as_c128(u, "u")
    if u_arr.ndim != 3:
        raise GDFTValidationError("u must have shape (nk_tot, n_orb, n_bands)", code=ffi.GDFT_ERR_PARAM, field="u")
    nk_tot, n_orb, n_bands = u_arr.shape
    bc_arr = np.ascontiguousarray(b_cart, dtype=np.float64)
    nb = int(bc_arr.shape[0])
    bl_arr = _as_lat3(b_lat)
    nnk_arr = np.ascontiguousarray(nn_k, dtype=np.int32)
    s_arr = None if s_kb is None else _as_c128(s_kb, "s_kb")
    nng_arr = None if nn_g is None else np.ascontiguousarray(nn_g, dtype=np.int32)
    pos_arr = None if orb_pos is None else np.ascontiguousarray(orb_pos, dtype=np.float64)

    m_kb = np.zeros((nk_tot, nb, n_bands, n_bands), dtype=np.complex128)
    rc = lib.gdft_wann_overlaps(
        _blas_ptr(),
        ctypes.byref(c_cfg),
        int(nk_tot),
        int(nb),
        int(n_orb),
        int(n_bands),
        _c128_ptr(u_arr),
        None if s_arr is None else _c128_ptr(s_arr),
        _f64_ptr(bc_arr),
        _as_lat_c9(bl_arr),
        _i32_ptr(nnk_arr),
        None if nng_arr is None else _i32_ptr(nng_arr),
        None if pos_arr is None else _f64_ptr(pos_arr),
        int(gauge),
        _resolve_nthreads(nthreads),
        _c128_ptr(m_kb),
    )
    check_rc(rc, "gdft_wann_overlaps")
    return m_kb


def disentangle(
    m_kb: Any,
    wb: Any,
    nn_k: Any,
    n_wann: int,
    *,
    eigvals: Any = None,
    proj: Any = None,
    cfg: WannierConfig | None = None,
) -> DisentangleResult:
    r"""Run Souza-Marzari-Vanderbilt (SMV) disentanglement for entangled bands.

    Args:
        m_kb: Complex overlap matrices, shape ``(nk_tot, nb, n_bands, n_bands)``.
        wb: Shell weights in :math:`\mathrm{bohr}^2`, shape ``(nb,)``.
        nn_k: Neighbor k-point indices, shape ``(nk_tot, nb)``.
        n_wann: Target number of Wannier functions (``<= n_bands``).
        eigvals: Optional Bloch eigenvalues in Hartree, shape ``(nk_tot, n_bands)``.
        proj: Optional initial projection matrices, shape ``(nk_tot, n_bands, n_wann)``.
        cfg: Optional ``WannierConfig``.

    Returns:
        ``DisentangleResult`` containing optimal subspace ``u_dis`` and overlaps ``m_sub``.
    """
    lib = require_lib_gdft()
    m_arr = _as_c128(m_kb, "m_kb")
    if m_arr.ndim != 4 or m_arr.shape[2] != m_arr.shape[3]:
        raise GDFTValidationError(
            "m_kb must have shape (nk_tot, nb, n_bands, n_bands)", code=ffi.GDFT_ERR_PARAM, field="m_kb"
        )
    nk_tot, nb, n_bands, _ = m_arr.shape
    nw = int(n_wann)
    if nw < 1 or nw > n_bands:
        raise GDFTValidationError("n_wann must satisfy 1 <= n_wann <= n_bands", code=ffi.GDFT_ERR_PARAM, field="n_wann")
    wb_arr = np.ascontiguousarray(wb, dtype=np.float64)
    nnk_arr = np.ascontiguousarray(nn_k, dtype=np.int32)
    eig_arr = None if eigvals is None else np.ascontiguousarray(eigvals, dtype=np.float64)
    proj_arr = None if proj is None else _as_c128(proj, "proj")

    c_cfg = (cfg or WannierConfig()).as_c()
    u_dis = np.zeros((nk_tot, n_bands, nw), dtype=np.complex128)
    m_sub = np.zeros((nk_tot, nb, nw, nw), dtype=np.complex128)
    out = ffi.gdft_wann_dis_res()

    rc = lib.gdft_wann_disentangle(
        _blas_ptr(),
        ctypes.byref(c_cfg),
        int(nk_tot),
        int(nb),
        int(n_bands),
        nw,
        _f64_ptr(wb_arr),
        _i32_ptr(nnk_arr),
        _c128_ptr(m_arr),
        None if eig_arr is None else _f64_ptr(eig_arr),
        None if proj_arr is None else _c128_ptr(proj_arr),
        _c128_ptr(u_dis),
        _c128_ptr(m_sub),
        ctypes.byref(out),
    )
    check_rc(rc, "gdft_wann_disentangle")
    return DisentangleResult(
        u_dis=u_dis,
        m_sub=m_sub,
        omega_i=float(out.omega_i),
        iters=int(out.iters),
        converged=bool(out.converged),
    )


def localize(
    m_kb: Any,
    b_cart: Any,
    wb: Any,
    nn_k: Any,
    *,
    u_init: Any = None,
    cfg: WannierConfig | None = None,
) -> WannierResult:
    r"""Run Marzari-Vanderbilt MLWF gauge optimization minimizing total spread ``Omega``.

    Args:
        m_kb: Complex overlap matrices, shape ``(nk_tot, nb, n_wann, n_wann)``.
        b_cart: Neighbor vectors in :math:`\mathrm{bohr}^{-1}`, shape ``(nb, 3)``.
        wb: Shell weights in :math:`\mathrm{bohr}^2`, shape ``(nb,)``.
        nn_k: Neighbor k-point indices, shape ``(nk_tot, nb)``.
        u_init: Optional initial unitary gauge matrices, shape ``(nk_tot, n_wann, n_wann)``.
        cfg: Optional ``WannierConfig``.

    Returns:
        ``WannierResult`` containing optimal unitary gauges, Wannier centers, and spreads.
    """
    lib = require_lib_gdft()
    m_arr = _as_c128(m_kb, "m_kb")
    if m_arr.ndim != 4 or m_arr.shape[2] != m_arr.shape[3]:
        raise GDFTValidationError(
            "m_kb must have shape (nk_tot, nb, n_wann, n_wann)", code=ffi.GDFT_ERR_PARAM, field="m_kb"
        )
    nk_tot, nb, nw, _ = m_arr.shape
    bc_arr = np.ascontiguousarray(b_cart, dtype=np.float64)
    wb_arr = np.ascontiguousarray(wb, dtype=np.float64)
    nnk_arr = np.ascontiguousarray(nn_k, dtype=np.int32)

    if u_init is None:
        u_arr = np.zeros((nk_tot, nw, nw), dtype=np.complex128)
        id_init = 1
    else:
        u_arr = _as_c128(u_init, "u_init").copy()
        id_init = 0

    c_cfg = (cfg or WannierConfig()).as_c()
    centers = np.zeros((nw, 3), dtype=np.float64)
    spreads = np.zeros((nw,), dtype=np.float64)
    out = ffi.gdft_wann_res()

    rc = lib.gdft_wann_localize(
        _blas_ptr(),
        ctypes.byref(c_cfg),
        int(nk_tot),
        int(nb),
        int(nw),
        _f64_ptr(bc_arr),
        _f64_ptr(wb_arr),
        _i32_ptr(nnk_arr),
        _c128_ptr(m_arr),
        _c128_ptr(u_arr),
        id_init,
        _f64_ptr(centers),
        _f64_ptr(spreads),
        ctypes.byref(out),
    )
    check_rc(rc, "gdft_wann_localize")
    return WannierResult(
        u=u_arr,
        centers=centers,
        spreads=spreads,
        omega_total=float(out.omega_total),
        omega_i=float(out.omega_i),
        omega_d=float(out.omega_d),
        omega_od=float(out.omega_od),
        grad_norm=float(out.grad_norm),
        iters=int(out.iters),
        converged=bool(out.converged),
    )


def ham_r(a_lat: Any, nk: Sequence[int], eigvals: Any, u_tot: Any) -> WannierHam:
    r"""Construct the real-space Wannier Hamiltonian ``H(R)``.

    Args:
        a_lat: Row-major direct lattice vectors in bohr, shape ``(3, 3)``.
        nk: Uniform k-mesh dimensions ``(nk1, nk2, nk3)``.
        eigvals: Bloch eigenvalues in Hartree, shape ``(nk_tot, n_bands)``.
        u_tot: Combined gauge matrices :math:`U_{\mathrm{dis}}(\mathbf{k})\,U(\mathbf{k})`, shape ``(nk_tot, n_bands, n_wann)``.

    Returns:
        ``WannierHam`` holding real-space lattice vectors and ``H(R)`` in Hartree.
    """
    lib = require_lib_gdft()
    lat = _as_lat3(a_lat)
    nk_arr = _as_nk3(nk)
    nk_tot = int(nk_arr[0] * nk_arr[1] * nk_arr[2])
    eig_arr = np.ascontiguousarray(eigvals, dtype=np.float64)
    u_arr = _as_c128(u_tot, "u_tot")
    if u_arr.ndim != 3 or u_arr.shape[0] != nk_tot:
        raise GDFTValidationError(
            "u_tot must have shape (nk_tot, n_bands, n_wann)", code=ffi.GDFT_ERR_PARAM, field="u_tot"
        )
    n_bands, nw = int(u_arr.shape[1]), int(u_arr.shape[2])

    r_int = np.zeros((nk_tot, 3), dtype=np.int32)
    r_cart = np.zeros((nk_tot, 3), dtype=np.float64)
    hr = np.zeros((nk_tot, nw, nw), dtype=np.complex128)

    rc = lib.gdft_wann_ham_r(
        _as_lat_c9(lat),
        _as_nk_c3(nk_arr),
        n_bands,
        nw,
        _f64_ptr(eig_arr),
        _c128_ptr(u_arr),
        _i32_ptr(r_int),
        _f64_ptr(r_cart),
        _c128_ptr(hr),
    )
    check_rc(rc, "gdft_wann_ham_r")
    return WannierHam(r_int=r_int, r_cart=r_cart, ham_r=hr)


def interp(
    ham: WannierHam,
    kpts_frac: Any,
    *,
    return_vecs: bool = False,
    nthreads: int = 0,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Interpolate Wannier band eigenvalues (and optionally eigenvectors) at arbitrary k-points.

    Args:
        ham: Real-space ``WannierHam`` object.
        kpts_frac: Fractional k-points, shape ``(nk_q, 3)``.
        return_vecs: If ``True``, also return eigenvectors of shape ``(nk_q, n_wann, n_wann)``.
        nthreads: OpenMP thread count.

    Returns:
        Eigenvalues in Hartree of shape ``(nk_q, n_wann)``, or ``(eigvals, vecs)``.
    """
    lib = require_lib_gdft()
    k_arr = np.ascontiguousarray(kpts_frac, dtype=np.float64).reshape(-1, 3)
    nk_q = int(k_arr.shape[0])
    nr = int(ham.r_int.shape[0])
    nw = int(ham.ham_r.shape[1])
    r_int = np.ascontiguousarray(ham.r_int, dtype=np.int32)
    hr = _as_c128(ham.ham_r, "ham_r")

    eig_out = np.zeros((nk_q, nw), dtype=np.float64)
    vec_out = np.zeros((nk_q, nw, nw), dtype=np.complex128) if return_vecs else None

    rc = lib.gdft_wann_interp(
        _blas_ptr(),
        nr,
        nw,
        _i32_ptr(r_int),
        _c128_ptr(hr),
        nk_q,
        _f64_ptr(k_arr),
        _resolve_nthreads(nthreads),
        _f64_ptr(eig_out),
        None if vec_out is None else _c128_ptr(vec_out),
    )
    check_rc(rc, "gdft_wann_interp")
    return (eig_out, vec_out) if vec_out is not None else eig_out


def berry_pol(
    a_lat: Any,
    nk: Sequence[int],
    u: Any,
    *,
    s_step: Any = None,
    orb_pos: Any = None,
    gauge: int = GAUGE_PERIODIC,
    spin_deg: float = 2.0,
    z_ion: Any = None,
    xyz: Any = None,
    cfg: WannierConfig | None = None,
) -> BerryPolResult:
    """Compute King-Smith-Vanderbilt Berry-phase electric polarization.

    Args:
        a_lat: Row-major direct lattice vectors in bohr, shape ``(3, 3)``.
        nk: Uniform k-mesh dimensions ``(nk1, nk2, nk3)``.
        u: Occupied Bloch eigenvectors, shape ``(nk_tot, n_orb, n_occ)``.
        s_step: Optional AO overlap metric along ``+b_0, +b_1, +b_2``, shape ``(3, nk_tot, n_orb, n_orb)``.
        orb_pos: Optional Cartesian orbital positions in bohr, shape ``(n_orb, 3)``.
        gauge: Phase convention (``GAUGE_PERIODIC`` or ``GAUGE_LATTICE``).
        spin_deg: Spin degeneracy factor (``2.0`` restricted, ``1.0`` spin-polarized).
        z_ion: Optional ionic valence charges, shape ``(natm,)``.
        xyz: Optional Cartesian atomic coordinates in bohr, shape ``(natm, 3)``.
        cfg: Optional ``WannierConfig`` tolerances.

    Returns:
        ``BerryPolResult`` with Berry phases and polarization vectors in atomic units.
    """
    lib = require_lib_gdft()
    c_cfg = (cfg or WannierConfig()).as_c()
    lat = _as_lat3(a_lat)
    nk_arr = _as_nk3(nk)
    u_arr = _as_c128(u, "u")
    if u_arr.ndim != 3:
        raise GDFTValidationError("u must have shape (nk_tot, n_orb, n_occ)", code=ffi.GDFT_ERR_PARAM, field="u")
    _, n_orb, n_occ = u_arr.shape
    s_arr = None if s_step is None else _as_c128(s_step, "s_step")
    pos_arr = None if orb_pos is None else np.ascontiguousarray(orb_pos, dtype=np.float64)

    natm = 0
    z_arr = None
    xyz_arr = None
    if z_ion is not None and xyz is not None:
        z_arr = np.ascontiguousarray(z_ion, dtype=np.float64).ravel()
        xyz_arr = np.ascontiguousarray(xyz, dtype=np.float64).reshape(-1, 3)
        natm = int(z_arr.shape[0])

    out = ffi.gdft_wann_pol_res()
    rc = lib.gdft_wann_berry_pol(
        ctypes.byref(c_cfg),
        _as_lat_c9(lat),
        _as_nk_c3(nk_arr),
        int(n_orb),
        int(n_occ),
        _c128_ptr(u_arr),
        None if s_arr is None else _c128_ptr(s_arr),
        None if pos_arr is None else _f64_ptr(pos_arr),
        int(gauge),
        float(spin_deg),
        natm,
        None if z_arr is None else _f64_ptr(z_arr),
        None if xyz_arr is None else _f64_ptr(xyz_arr),
        ctypes.byref(out),
    )
    check_rc(rc, "gdft_wann_berry_pol")
    return _unpack_pol(out)


def _unpack_pol(out: ffi.gdft_wann_pol_res) -> BerryPolResult:
    return BerryPolResult(
        berry_phase=np.array(list(out.berry_phase), dtype=np.float64),
        pol_el=np.array(list(out.pol_el), dtype=np.float64),
        pol_ion=np.array(list(out.pol_ion), dtype=np.float64),
        pol_tot=np.array(list(out.pol_tot), dtype=np.float64),
        pol_quant=np.array(list(out.pol_quant), dtype=np.float64).reshape(3, 3),
        volume=float(out.volume),
    )


def chern(
    a_lat: Any,
    nk: Sequence[int],
    u: Any,
    *,
    ax1: int = 0,
    ax2: int = 1,
    slice_idx: int = 0,
    orb_pos: Any = None,
    gauge: int = GAUGE_PERIODIC,
    return_curv: bool = True,
    cfg: WannierConfig | None = None,
) -> ChernResult:
    """Compute Fukui-Hatsugai-Suzuki (FHS) discrete Berry curvature and integer Chern number.

    Args:
        a_lat: Row-major direct lattice vectors in bohr, shape ``(3, 3)``.
        nk: Uniform k-mesh dimensions ``(nk1, nk2, nk3)``.
        u: Occupied Bloch eigenvectors, shape ``(nk_tot, n_orb, n_occ)``.
        ax1: First periodic plane axis in ``{0, 1, 2}``.
        ax2: Second periodic plane axis in ``{0, 1, 2}``.
        slice_idx: Fixed k-index along the third axis.
        orb_pos: Optional Cartesian orbital positions in bohr, shape ``(n_orb, 3)``.
        gauge: Phase convention (``GAUGE_PERIODIC`` or ``GAUGE_LATTICE``).
        return_curv: If ``True``, populate ``curv`` array of shape ``(nk[ax1], nk[ax2])``.
        cfg: Optional ``WannierConfig`` tolerances.

    Returns:
        ``ChernResult`` with exact integer Chern number and Berry curvature grid.
    """
    lib = require_lib_gdft()
    c_cfg = (cfg or WannierConfig()).as_c()
    lat = _as_lat3(a_lat)
    nk_arr = _as_nk3(nk)
    u_arr = _as_c128(u, "u")
    if u_arr.ndim != 3:
        raise GDFTValidationError("u must have shape (nk_tot, n_orb, n_occ)", code=ffi.GDFT_ERR_PARAM, field="u")
    _, n_orb, n_occ = u_arr.shape
    pos_arr = None if orb_pos is None else np.ascontiguousarray(orb_pos, dtype=np.float64)
    curv = np.zeros((int(nk_arr[ax1]), int(nk_arr[ax2])), dtype=np.float64) if return_curv else None
    out = ffi.gdft_wann_chern_res()

    rc = lib.gdft_wann_chern(
        ctypes.byref(c_cfg),
        _as_lat_c9(lat),
        _as_nk_c3(nk_arr),
        int(ax1),
        int(ax2),
        int(slice_idx),
        int(n_orb),
        int(n_occ),
        _c128_ptr(u_arr),
        None if pos_arr is None else _f64_ptr(pos_arr),
        int(gauge),
        None if curv is None else _f64_ptr(curv),
        ctypes.byref(out),
    )
    check_rc(rc, "gdft_wann_chern")
    return ChernResult(
        chern=float(out.chern),
        chern_int=int(out.chern_int),
        max_plaq=float(out.max_plaq),
        area_bz=float(out.area_bz),
        curv=curv,
    )


def wilson_z2(
    a_lat: Any,
    nk: Sequence[int],
    u: Any,
    *,
    ax1: int = 0,
    ax2: int = 1,
    slice_idx: int = 0,
    orb_pos: Any = None,
    gauge: int = GAUGE_PERIODIC,
    return_wcc: bool = True,
    cfg: WannierConfig | None = None,
) -> WilsonZ2Result:
    r"""Compute Wilson-loop hybrid Wannier Charge Centers (WCCs) and :math:`\mathbb{Z}_2` topological invariant.

    Args:
        a_lat: Row-major direct lattice vectors in bohr, shape ``(3, 3)``.
        nk: Uniform k-mesh dimensions ``(nk1, nk2, nk3)`` (``nk[ax2]`` even for :math:`\mathbb{Z}_2`).
        u: Occupied Bloch eigenvectors, shape ``(nk_tot, n_orb, n_occ)``.
        ax1: Wilson-loop integration axis in ``{0, 1, 2}``.
        ax2: Parameter axis ``k_perp`` in ``{0, 1, 2}``.
        slice_idx: Fixed k-index along the third axis.
        orb_pos: Optional Cartesian orbital positions in bohr, shape ``(n_orb, 3)``.
        gauge: Phase convention (``GAUGE_PERIODIC`` or ``GAUGE_LATTICE``).
        return_wcc: If ``True``, populate ``wcc`` array of shape ``(nk[ax2], n_occ)``.
        cfg: Optional ``WannierConfig`` tolerances.

    Returns:
        ``WilsonZ2Result`` with :math:`\mathbb{Z}_2` invariant (0 or 1), winding number, and WCCs.
    """
    lib = require_lib_gdft()
    c_cfg = (cfg or WannierConfig()).as_c()
    lat = _as_lat3(a_lat)
    nk_arr = _as_nk3(nk)
    u_arr = _as_c128(u, "u")
    if u_arr.ndim != 3:
        raise GDFTValidationError("u must have shape (nk_tot, n_orb, n_occ)", code=ffi.GDFT_ERR_PARAM, field="u")
    _, n_orb, n_occ = u_arr.shape
    pos_arr = None if orb_pos is None else np.ascontiguousarray(orb_pos, dtype=np.float64)
    wcc = np.zeros((int(nk_arr[ax2]), int(n_occ)), dtype=np.float64) if return_wcc else None
    out = ffi.gdft_wann_z2_res()

    rc = lib.gdft_wann_wilson_z2(
        _blas_ptr(),
        ctypes.byref(c_cfg),
        _as_lat_c9(lat),
        _as_nk_c3(nk_arr),
        int(ax1),
        int(ax2),
        int(slice_idx),
        int(n_orb),
        int(n_occ),
        _c128_ptr(u_arr),
        None if pos_arr is None else _f64_ptr(pos_arr),
        int(gauge),
        None if wcc is None else _f64_ptr(wcc),
        ctypes.byref(out),
    )
    check_rc(rc, "gdft_wann_wilson_z2")
    return WilsonZ2Result(
        z2=int(out.z2),
        winding=float(out.winding),
        max_gap=float(out.max_gap),
        wcc=wcc,
    )


def ahc(
    a_lat: Any,
    ham: WannierHam,
    nk_interp: Sequence[int],
    e_fermi: float,
    *,
    temp_ha: float = 0.0,
    cfg: WannierConfig | None = None,
) -> AHCResult:
    """Compute Kubo Anomalous Hall Conductivity (AHC) from a real-space ``WannierHam``.

    Args:
        a_lat: Row-major direct lattice vectors in bohr, shape ``(3, 3)``.
        ham: Real-space ``WannierHam`` object.
        nk_interp: Dense interpolation k-mesh ``(nk1, nk2, nk3)``.
        e_fermi: Fermi energy in Hartree.
        temp_ha: Electronic temperature in Hartree (``0.0`` uses step occupation).
        cfg: Optional ``WannierConfig`` controlling ``smear`` and ``nthreads``.

    Returns:
        ``AHCResult`` containing conductivity tensors in atomic units and :math:`e^2/h`.
    """
    lib = require_lib_gdft()
    lat = _as_lat3(a_lat)
    nk_arr = _as_nk3(nk_interp)
    nr = int(ham.r_int.shape[0])
    nw = int(ham.ham_r.shape[1])
    r_int = np.ascontiguousarray(ham.r_int, dtype=np.int32)
    r_cart = np.ascontiguousarray(ham.r_cart, dtype=np.float64)
    hr = _as_c128(ham.ham_r, "ham_r")
    c_cfg = (cfg or WannierConfig()).as_c()
    out = ffi.gdft_wann_ahc_res()

    rc = lib.gdft_wann_ahc(
        _blas_ptr(),
        ctypes.byref(c_cfg),
        _as_lat_c9(lat),
        nr,
        nw,
        _i32_ptr(r_int),
        _f64_ptr(r_cart),
        _c128_ptr(hr),
        _as_nk_c3(nk_arr),
        float(e_fermi),
        float(temp_ha),
        ctypes.byref(out),
    )
    check_rc(rc, "gdft_wann_ahc")
    return AHCResult(
        sigma=np.array(list(out.sigma), dtype=np.float64).reshape(3, 3),
        sigma_e2h=np.array(list(out.sigma_e2h), dtype=np.float64).reshape(3, 3),
        omega_int=np.array(list(out.omega_int), dtype=np.float64).reshape(3, 3),
    )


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
        v2 = np.cross(u, v1)
        a_lat[1] = v1
        a_lat[2] = v2
    elif n_tv == 2:
        v2 = np.cross(a_lat[0], a_lat[1])
        a_lat[2] = 10.0 * v2 / np.linalg.norm(v2)
    return a_lat


def pbc_bloch(
    cell: Cell,
    nk: Sequence[int],
    *,
    need_overlaps: bool = True,
    need_pol: bool = True,
    nthreads: int = 0,
    cfg: WannierConfig | None = None,
) -> PBCBlochResult:
    """Extract periodic Bloch eigenstates, overlaps, and Berry polarization from a ``Cell``.

    Args:
        cell: Built ``gdft.pbc.gto.Cell`` object.
        nk: Uniform k-mesh dimensions ``(nk1, nk2, nk3)``.
        need_overlaps: If ``True``, compute occupied overlap matrices ``M(k,b)``.
        need_pol: If ``True``, compute equilibrium Berry-phase polarization.
        nthreads: OpenMP thread count.
        cfg: Optional ``WannierConfig`` tolerances.

    Returns:
        ``PBCBlochResult`` ready for ``localize()`` or ``ham_r()``.
    """
    lib = require_lib_gdft()
    nk_arr = _as_nk3(nk)
    nk_tot = int(nk_arr[0] * nk_arr[1] * nk_arr[2])
    a_lat = _cell_lat3(cell)
    wcfg = cfg or WannierConfig()
    c_cfg = wcfg.as_c()
    sh = shells(a_lat, nk, cfg=wcfg)
    job, _in_job, _fn_handle = _init_pbc_c_job(cell, nthreads=_resolve_nthreads(nthreads))

    nao = int(cell.nao)
    nocc = int(cell.nelectron // 2)
    nao_c = ctypes.c_int(0)
    nocc_c = ctypes.c_int(0)
    eig = np.zeros((nk_tot, nao), dtype=np.float64)
    u = np.zeros((nk_tot, nao, nao), dtype=np.complex128)
    m_kb = np.zeros((nk_tot, sh.nb, nocc, nocc), dtype=np.complex128) if need_overlaps else None
    pol_c = ffi.gdft_wann_pol_res() if need_pol else None

    rc = lib.gdft_wann_pbc_bloch(
        ctypes.byref(job),
        ctypes.byref(c_cfg),
        _as_nk_c3(nk_arr),
        sh.nb if need_overlaps else 0,
        _f64_ptr(sh.b_cart) if need_overlaps else None,
        _i32_ptr(sh.nn_k) if need_overlaps else None,
        ctypes.byref(nao_c),
        ctypes.byref(nocc_c),
        _f64_ptr(eig),
        _c128_ptr(u),
        None if m_kb is None else _c128_ptr(m_kb),
        None if pol_c is None else ctypes.byref(pol_c),
    )
    check_rc(rc, "gdft_wann_pbc_bloch")
    return PBCBlochResult(
        nao=int(nao_c.value),
        nocc=int(nocc_c.value),
        eigvals=eig,
        u=u,
        m_kb=m_kb,
        pol=_unpack_pol(pol_c) if pol_c is not None else None,
        shells=sh,
    )


def born_charges(
    cell: Cell,
    nk: Sequence[int],
    *,
    cfg: WannierConfig | None = None,
) -> np.ndarray:
    """Compute Born effective charge tensors ``Z*_{k,ab}`` for a periodic ``Cell``.

    Args:
        cell: Built ``gdft.pbc.gto.Cell`` object.
        nk: Uniform k-mesh dimensions ``(nk1, nk2, nk3)``.
        cfg: Optional ``WannierConfig`` controlling ``fd_disp`` and ``nthreads``.

    Returns:
        Born effective charge array in elementary charge units, shape ``(natm, 3, 3)``.
    """
    lib = require_lib_gdft()
    nk_arr = _as_nk3(nk)
    wcfg = cfg or WannierConfig()
    c_cfg = wcfg.as_c()
    job, _in_job, _fn_handle = _init_pbc_c_job(cell, nthreads=wcfg.nthreads)
    z_born = np.zeros((int(cell.natm), 3, 3), dtype=np.float64)

    rc = lib.gdft_wann_pbc_born(
        ctypes.byref(job),
        ctypes.byref(c_cfg),
        _as_nk_c3(nk_arr),
        _f64_ptr(z_born),
    )
    check_rc(rc, "gdft_wann_pbc_born")
    return z_born


def piezo_tensor(
    cell: Cell,
    nk: Sequence[int],
    *,
    cfg: WannierConfig | None = None,
) -> np.ndarray:
    r"""Compute clamped-ion piezoelectric tensor :math:`e_{a,v}` for a periodic ``Cell``.

    Args:
        cell: Built ``gdft.pbc.gto.Cell`` object.
        nk: Uniform k-mesh dimensions ``(nk1, nk2, nk3)``.
        cfg: Optional ``WannierConfig`` controlling ``fd_strain`` and ``nthreads``.

    Returns:
        Piezoelectric tensor in atomic units (:math:`e / \mathrm{bohr}^2`), shape ``(3, 6)`` in Voigt order
        ``(xx, yy, zz, yz, xz, xy)``.
    """
    lib = require_lib_gdft()
    nk_arr = _as_nk3(nk)
    wcfg = cfg or WannierConfig()
    c_cfg = wcfg.as_c()
    job, _in_job, _fn_handle = _init_pbc_c_job(cell, nthreads=wcfg.nthreads)
    piezo = np.zeros((3, 6), dtype=np.float64)

    rc = lib.gdft_wann_pbc_piezo(
        ctypes.byref(job),
        ctypes.byref(c_cfg),
        _as_nk_c3(nk_arr),
        _f64_ptr(piezo),
    )
    check_rc(rc, "gdft_wann_pbc_piezo")
    return piezo


class Wannier:
    """High-level Maximally Localized Wannier Function driver for Bloch states or PBC cells."""

    def __init__(
        self,
        a_lat: Any,
        nk: Sequence[int],
        *,
        cfg: WannierConfig | None = None,
    ) -> None:
        """Initialize a Wannier driver on direct lattice ``a_lat`` and k-mesh ``nk``.

        Args:
            a_lat: Row-major direct lattice vectors in bohr, shape ``(3, 3)``.
            nk: Uniform k-mesh dimensions ``(nk1, nk2, nk3)``.
            cfg: Optional ``WannierConfig``.
        """
        self.a_lat = _as_lat3(a_lat)
        self.nk = tuple(int(x) for x in _as_nk3(nk))
        self.cfg = cfg or WannierConfig()
        self.shells_data: ShellResult = shells(self.a_lat, self.nk, cfg=self.cfg)
        self.dis_res: DisentangleResult | None = None
        self.loc_res: WannierResult | None = None
        self.ham: WannierHam | None = None

    def kernel(
        self,
        u: Any,
        *,
        eigvals: Any = None,
        n_wann: int | None = None,
        proj: Any = None,
        orb_pos: Any = None,
        gauge: int = GAUGE_PERIODIC,
    ) -> WannierResult:
        """Compute overlaps, optional SMV disentanglement, MLWF localization, and ``H(R)``.

        Args:
            u: Complex Bloch eigenvectors, shape ``(nk_tot, n_orb, n_bands)``.
            eigvals: Optional Bloch eigenvalues in Hartree, shape ``(nk_tot, n_bands)``.
            n_wann: Target number of Wannier functions (defaults to ``n_bands``).
            proj: Optional initial projection matrices for SMV disentanglement.
            orb_pos: Optional Cartesian orbital positions in bohr, shape ``(n_orb, 3)``.
            gauge: Phase convention (``GAUGE_PERIODIC`` or ``GAUGE_LATTICE``).

        Returns:
            ``WannierResult`` containing optimal gauge matrices, centers, and spreads.
        """
        u_arr = _as_c128(u, "u")
        n_bands = int(u_arr.shape[2])
        nw = n_bands if n_wann is None else int(n_wann)
        sh = self.shells_data

        m_kb = overlaps(
            u_arr,
            sh.b_cart,
            sh.b_lat,
            sh.nn_k,
            nn_g=sh.nn_g,
            orb_pos=orb_pos,
            gauge=gauge,
            nthreads=self.cfg.nthreads,
            cfg=self.cfg,
        )
        if nw < n_bands:
            self.dis_res = disentangle(m_kb, sh.wb, sh.nn_k, nw, eigvals=eigvals, proj=proj, cfg=self.cfg)
            m_loc = self.dis_res.m_sub
            u_dis = self.dis_res.u_dis
        else:
            self.dis_res = None
            m_loc = m_kb
            u_dis = None

        self.loc_res = localize(m_loc, sh.b_cart, sh.wb, sh.nn_k, cfg=self.cfg)
        if eigvals is not None:
            if u_dis is None:
                u_tot = self.loc_res.u
            else:
                u_a = np.ascontiguousarray(u_dis, dtype=np.complex128)
                u_b = np.ascontiguousarray(self.loc_res.u, dtype=np.complex128)
                nk_b, m_dim, k_dim = int(u_a.shape[0]), int(u_a.shape[1]), int(u_a.shape[2])
                n_dim = int(u_b.shape[2])
                u_tot = np.empty((nk_b, m_dim, n_dim), dtype=np.complex128)
                dbl_p = ctypes.POINTER(ctypes.c_double)
                rc = int(
                    require_lib_gdft().gdft_zgemm_batch(
                        None,
                        nk_b,
                        m_dim,
                        n_dim,
                        k_dim,
                        u_a.ctypes.data_as(dbl_p),
                        u_b.ctypes.data_as(dbl_p),
                        u_tot.ctypes.data_as(dbl_p),
                    )
                )
                if rc != 0:
                    raise GDFTError(f"gdft_zgemm_batch failed (rc={rc})", code=ffi.GDFT_ERR_RUNTIME)
            self.ham = ham_r(self.a_lat, self.nk, eigvals, u_tot)
        return self.loc_res

    @classmethod
    def pbc_run(
        cls,
        cell: Cell,
        nk: Sequence[int],
        *,
        cfg: WannierConfig | None = None,
    ) -> tuple[Wannier, PBCBlochResult]:
        """Run periodic Bloch extraction, MLWF localization, and ``H(R)`` construction on a ``Cell``.

        Args:
            cell: Built ``gdft.pbc.gto.Cell`` object.
            nk: Uniform k-mesh dimensions ``(nk1, nk2, nk3)``.
            cfg: Optional ``WannierConfig``.

        Returns:
            Tuple ``(wannier_driver, bloch_result)`` with populated ``loc_res`` and ``ham``.
        """
        wcfg = cfg or WannierConfig()
        bloch = pbc_bloch(cell, nk, need_overlaps=True, need_pol=True, nthreads=wcfg.nthreads, cfg=wcfg)
        drv = cls(_cell_lat3(cell), nk, cfg=wcfg)
        assert bloch.m_kb is not None
        drv.loc_res = localize(bloch.m_kb, bloch.shells.b_cart, bloch.shells.wb, bloch.shells.nn_k, cfg=wcfg)
        drv.ham = ham_r(drv.a_lat, drv.nk, bloch.eigvals[:, : bloch.nocc], drv.loc_res.u)
        return drv, bloch


def _wb_as_f64(arr: Any, name: str, *, shape: tuple[int, ...] | None = None) -> np.ndarray:
    out = np.ascontiguousarray(arr, dtype=np.float64)
    if shape is not None and out.shape != shape:
        raise GDFTValidationError(
            f"{name} must have shape {shape}, got {out.shape}", code=ffi.GDFT_ERR_PARAM, field=name
        )
    return out


def _wb_as_i32(arr: Any, name: str, *, shape: tuple[int, ...] | None = None) -> np.ndarray:
    out = np.ascontiguousarray(arr, dtype=np.int32)
    if shape is not None and out.shape != shape:
        raise GDFTValidationError(
            f"{name} must have shape {shape}, got {out.shape}", code=ffi.GDFT_ERR_PARAM, field=name
        )
    return out


class WannierBridge:
    """In-memory Wannier90 ``_hr.dat`` and TREXIO real-space Hamiltonian ``H(R)`` bridge."""

    def dump_hr(
        self,
        ham_r: Any,
        r_int: Any,
        *,
        degeneracies: Any = None,
        header: str = "gdft Wannier90 H(R)",
        unit: str = "eV",
    ) -> str:
        """Serialize a real-space Wannier Hamiltonian ``H(R)`` to a Wannier90 ``_hr.dat`` string.

        Args:
            ham_r: Complex Hermitian array of shape ``(nrpts, num_wann, num_wann)`` in Hartree.
            r_int: Integer lattice translation vectors ``R`` of shape ``(nrpts, 3)``.
            degeneracies: Optional integer Wigner-Seitz degeneracies of shape ``(nrpts,)`` (default all 1s).
            header: First-line comment header for the ``_hr.dat`` file.
            unit: Output energy unit: ``"eV"`` (Wannier90 standard) or ``"au"`` (Hartree).

        Returns:
            In-memory Wannier90 ``_hr.dat`` text string with full float64 precision.
        """
        hr = np.ascontiguousarray(ham_r, dtype=np.complex128)
        if hr.ndim != 3 or hr.shape[1] != hr.shape[2]:
            raise GDFTValidationError(
                "ham_r must have shape (nrpts, num_wann, num_wann)", code=ffi.GDFT_ERR_PARAM, field="ham_r"
            )
        nrpts, nw, _ = hr.shape
        rv = _wb_as_i32(r_int, "r_int", shape=(nrpts, 3))
        if degeneracies is None:
            deg = np.ones(nrpts, dtype=np.int32)
        else:
            deg = _wb_as_i32(degeneracies, "degeneracies", shape=(nrpts,))
        try:
            scaled = np.asarray(_units.from_hartree(hr, unit), dtype=np.complex128)
        except ValueError as exc:
            raise GDFTValidationError(f"unknown energy unit '{unit}'", code=ffi.GDFT_ERR_PARAM, field="unit") from exc
        lines: list[str] = [str(header).splitlines()[0], f"{nw:12d}", f"{nrpts:12d}"]
        for start in range(0, nrpts, 15):
            lines.append("".join(f"{int(d):5d}" for d in deg[start : start + 15]))
        for ir in range(nrpts):
            rx, ry, rz = int(rv[ir, 0]), int(rv[ir, 1]), int(rv[ir, 2])
            blk = scaled[ir]
            for n in range(nw):
                for m in range(nw):
                    val = blk[m, n]
                    lines.append(f"{rx:5d}{ry:5d}{rz:5d}{m + 1:5d}{n + 1:5d} {val.real:24.16e} {val.imag:24.16e}")
        return "\n".join(lines) + "\n"

    def load_hr(self, text: str, *, unit: str = "eV") -> dict[str, Any]:
        """Parse an in-memory Wannier90 ``_hr.dat`` string into atomic-unit NumPy arrays.

        Args:
            text: Wannier90 ``_hr.dat`` file contents.
            unit: Energy unit stored in ``text``: ``"eV"`` (default) or ``"au"``.

        Returns:
            Dictionary with keys ``header``, ``num_wann``, ``nrpts``, ``r_int`` (``(nrpts, 3)`` int32),
            ``degeneracies`` (``(nrpts,)`` int32), and ``ham_r`` (``(nrpts, num_wann, num_wann)``
            complex128 in Hartree).
        """
        raw_lines = [ln for ln in text.splitlines() if ln.strip()]
        if len(raw_lines) < 4:
            raise GDFTValidationError("malformed Wannier90 _hr.dat text", code=ffi.GDFT_ERR_PARAM, field="text")
        header = raw_lines[0]
        nw = int(raw_lines[1].strip())
        nrpts = int(raw_lines[2].strip())
        deg_vals: list[int] = []
        idx = 3
        while len(deg_vals) < nrpts and idx < len(raw_lines):
            deg_vals.extend(int(tok) for tok in raw_lines[idx].split())
            idx += 1
        if len(deg_vals) != nrpts:
            raise GDFTValidationError("incomplete degeneracy table in _hr.dat", code=ffi.GDFT_ERR_PARAM, field="text")
        expected = nrpts * nw * nw
        data_lines = raw_lines[idx : idx + expected]
        if len(data_lines) != expected:
            raise GDFTValidationError("truncated Hamiltonian entries in _hr.dat", code=ffi.GDFT_ERR_PARAM, field="text")
        try:
            inv_scale = _units.hartree_scale(unit)
        except ValueError as exc:
            raise GDFTValidationError(f"unknown energy unit '{unit}'", code=ffi.GDFT_ERR_PARAM, field="unit") from exc
        r_int = np.empty((nrpts, 3), dtype=np.int32)
        ham_r = np.zeros((nrpts, nw, nw), dtype=np.complex128)
        cursor = 0
        for ir in range(nrpts):
            for _ in range(nw * nw):
                parts = data_lines[cursor].split()
                cursor += 1
                rx, ry, rz = int(parts[0]), int(parts[1]), int(parts[2])
                m = int(parts[3]) - 1
                n = int(parts[4]) - 1
                r_int[ir, 0] = rx
                r_int[ir, 1] = ry
                r_int[ir, 2] = rz
                ham_r[ir, m, n] = complex(float(parts[5]), float(parts[6])) * inv_scale
        return {
            "header": header,
            "num_wann": nw,
            "nrpts": nrpts,
            "r_int": r_int,
            "degeneracies": np.asarray(deg_vals, dtype=np.int32),
            "ham_r": ham_r,
        }

    def dump_trexio(
        self,
        ham_r: Any,
        r_int: Any,
        *,
        r_cart: Any = None,
        degeneracies: Any = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Export a real-space Wannier Hamiltonian ``H(R)`` into a TREXIO-compatible dictionary.

        Args:
            ham_r: Complex array of shape ``(nrpts, num_wann, num_wann)`` in Hartree.
            r_int: Integer lattice translation vectors of shape ``(nrpts, 3)``.
            r_cart: Optional Cartesian lattice vectors in bohr of shape ``(nrpts, 3)``.
            degeneracies: Optional Wigner-Seitz degeneracies of shape ``(nrpts,)``.
            metadata: Optional metadata dictionary attached under ``metadata``.

        Returns:
            TREXIO-structured dictionary suitable for in-memory interchange or serialization.
        """
        hr = np.ascontiguousarray(ham_r, dtype=np.complex128)
        if hr.ndim != 3 or hr.shape[1] != hr.shape[2]:
            raise GDFTValidationError(
                "ham_r must have shape (nrpts, num_wann, num_wann)", code=ffi.GDFT_ERR_PARAM, field="ham_r"
            )
        nrpts, nw, _ = hr.shape
        rv = _wb_as_i32(r_int, "r_int", shape=(nrpts, 3))
        deg = (
            np.ones(nrpts, dtype=np.int32)
            if degeneracies is None
            else _wb_as_i32(degeneracies, "degeneracies", shape=(nrpts,))
        )
        rc_arr = _wb_as_f64(r_cart, "r_cart", shape=(nrpts, 3)) if r_cart is not None else None
        payload: dict[str, Any] = {
            "metadata": dict(metadata or {"code": "gdft", "format": "trexio-wannier"}),
            "wannier": {
                "num_wann": nw,
                "nrpts": nrpts,
                "units": "Hartree",
                "r_int": rv.copy(),
                "degeneracies": deg.copy(),
                "ham_r_real": np.ascontiguousarray(hr.real, dtype=np.float64),
                "ham_r_imag": np.ascontiguousarray(hr.imag, dtype=np.float64),
            },
        }
        if rc_arr is not None:
            payload["wannier"]["r_cart"] = rc_arr.copy()
        return payload

    def load_trexio(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Reconstruct a real-space Wannier Hamiltonian ``H(R)`` from a TREXIO dictionary.

        Args:
            payload: Dictionary produced by ``dump_trexio()``.

        Returns:
            Dictionary with keys ``num_wann``, ``nrpts``, ``r_int``, ``degeneracies``, ``ham_r``,
            and optionally ``r_cart``.
        """
        if "wannier" not in payload:
            raise GDFTValidationError(
                "missing 'wannier' group in TREXIO payload", code=ffi.GDFT_ERR_PARAM, field="payload"
            )
        wg = payload["wannier"]
        hr_re = _wb_as_f64(wg["ham_r_real"], "ham_r_real")
        hr_im = _wb_as_f64(wg["ham_r_imag"], "ham_r_imag", shape=hr_re.shape)
        ham_r = np.ascontiguousarray(hr_re + 1j * hr_im, dtype=np.complex128)
        nrpts, nw, _ = ham_r.shape
        out: dict[str, Any] = {
            "num_wann": int(nw),
            "nrpts": int(nrpts),
            "r_int": _wb_as_i32(wg["r_int"], "r_int", shape=(nrpts, 3)),
            "degeneracies": _wb_as_i32(wg["degeneracies"], "degeneracies", shape=(nrpts,)),
            "ham_r": ham_r,
        }
        if "r_cart" in wg:
            out["r_cart"] = _wb_as_f64(wg["r_cart"], "r_cart", shape=(nrpts, 3))
        return out


__all__ = [
    "GAUGE_LATTICE",
    "GAUGE_PERIODIC",
    "MAX_NB",
    "AHCResult",
    "BerryPolResult",
    "ChernResult",
    "DisentangleResult",
    "PBCBlochResult",
    "ShellResult",
    "Wannier",
    "WannierBridge",
    "WannierConfig",
    "WannierHam",
    "WannierResult",
    "WilsonZ2Result",
    "ahc",
    "berry_pol",
    "born_charges",
    "chern",
    "disentangle",
    "ham_r",
    "interp",
    "localize",
    "overlaps",
    "pbc_bloch",
    "piezo_tensor",
    "shells",
    "wilson_z2",
]
