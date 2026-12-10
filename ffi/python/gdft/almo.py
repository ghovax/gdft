"""Native C11 ALMO-EDA (Khaliullin-Head-Gordon) and ETS-NOCV energy decomposition.

All ALMO-EDA and ETS-NOCV energy decomposition components are returned in atomic units (Hartree).
"""

from __future__ import annotations

import ctypes
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import _ffi as ffi
from ._bridge import require_lib_gdft
from ._intor import get_blas_ptr
from .ad import _c_job_mf
from .errors import GDFTValidationError, check_rc
from .gto import Mole
from .scf import _resolve_nthreads, _SCFBase

_BLAS_CACHE: Any = None


def _blas_ptr() -> ctypes.POINTER(ffi.gdft_blas):
    global _BLAS_CACHE
    if _BLAS_CACHE is None:
        _BLAS_CACHE = get_blas_ptr(Mole(atom="H 0 0 0", basis="sto-3g", spin=1).build())
    return ctypes.cast(_BLAS_CACHE, ctypes.POINTER(ffi.gdft_blas))


def _as_f64_ptr(arr: np.ndarray) -> ctypes.POINTER(ctypes.c_double):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _parse_frags(natm: int, frags: Sequence[Any]) -> tuple[int, np.ndarray]:
    if not frags:
        raise GDFTValidationError("frags must be non-empty", code=ffi.GDFT_ERR_PARAM, field="frags")
    if isinstance(frags[0], (int, np.integer)):
        frag_id = np.asarray(frags, dtype=np.int32)
        if frag_id.ndim != 1 or frag_id.size != natm:
            raise GDFTValidationError(
                f"per-atom frag_id must have length {natm}", code=ffi.GDFT_ERR_PARAM, field="frags"
            )
        nfrag = int(frag_id.max()) + 1
        if nfrag < 2 or int(frag_id.min()) < 0:
            raise GDFTValidationError(
                "frag_id must span at least 2 non-negative fragments", code=ffi.GDFT_ERR_PARAM, field="frags"
            )
        return nfrag, np.ascontiguousarray(frag_id, dtype=np.int32)

    nfrag = len(frags)
    if nfrag < 2:
        raise GDFTValidationError("ALMO-EDA requires at least 2 fragments", code=ffi.GDFT_ERR_PARAM, field="frags")
    frag_id = np.full(natm, -1, dtype=np.int32)
    for fidx, atoms in enumerate(frags):
        if len(atoms) == 0:
            raise GDFTValidationError(f"fragment {fidx} has no atoms", code=ffi.GDFT_ERR_PARAM, field="frags")
        for a in atoms:
            ai = int(a)
            if ai < 0 or ai >= natm:
                raise GDFTValidationError(f"atom index {ai} out of range", code=ffi.GDFT_ERR_PARAM, field="frags")
            if frag_id[ai] >= 0:
                raise GDFTValidationError(
                    f"atom {ai} assigned to multiple fragments", code=ffi.GDFT_ERR_PARAM, field="frags"
                )
            frag_id[ai] = fidx
    if np.any(frag_id < 0):
        raise GDFTValidationError("every atom must belong to a fragment", code=ffi.GDFT_ERR_PARAM, field="frags")
    return nfrag, np.ascontiguousarray(frag_id, dtype=np.int32)


@dataclass
class ALMOEDAResult:
    r"""Energy decomposition, COV directional CT, and ETS-NOCV results in atomic units.

    Attributes:
        e_iso: Sum of isolated fragment SCF energies in Hartree.
        e_frz_tot: Total energy of the antisymmetrized frozen-orbital state in Hartree.
        e_mi_tot: Total energy of the converged MI-SCF polarized state in Hartree.
        e_full: Total energy of the full supersystem SCF state in Hartree.
        e_int: Total interaction energy ``e_full - e_iso`` in Hartree.
        e_frz: Frozen-orbital interaction energy ``e_frz_tot - e_iso`` in Hartree.
        e_pol: Polarization energy ``e_mi_tot - e_frz_tot`` in Hartree.
        e_ct: Total charge-transfer energy ``e_full - e_mi_tot`` in Hartree.
        e_ct_ho: Higher-order charge-transfer residual :math:`E_{\mathrm{CT}} - \sum_{x \neq y} E^{\mathrm{CT}}_{xy}` in Hartree.
        e_orb: ETS-NOCV orbital interaction energy ``e_full - e_frz_tot`` in Hartree.
        e_orb_sum: Sum of all ETS-NOCV pair interaction energies in Hartree.
        nocv_trace: Trace sum ``sum_k nu_k`` of all NOCV eigenvalues in electrons.
        nfrag: Number of molecular fragments.
        nao: Total number of supersystem atomic orbitals.
        nocc: Total number of supersystem doubly occupied orbitals.
        mi_iter: Number of MI-SCF iterations executed.
        mi_converged: Whether MI-SCF converged within ``scf_tol``.
        mi_grad: Final MI-SCF projected orbital gradient norm in Hartree.
        n_nocv_pairs: Number of complementary NOCV pairs with ``nu >= nocv_thresh``.
        frag_e: Isolated fragment SCF energies of shape ``(nfrag,)`` in Hartree.
        ct_mat: Directional COV CT energy matrix of shape ``(nfrag, nfrag)`` in Hartree.
        ct_q: Directional COV CT electron transfer matrix of shape ``(nfrag, nfrag)`` in electrons.
        nocv_eig: Ascending NOCV eigenvalues of shape ``(nao,)`` in electrons.
        nocv_vec: Column-wise NOCV AO eigenvectors of shape ``(nao, nao)``.
        nocv_pair_nu: Descending positive NOCV pair eigenvalues of shape ``(nao // 2,)``.
        nocv_pair_de: ETS-NOCV pair energies of shape ``(nao // 2,)`` in Hartree.
        dm_frz: Spin-summed frozen AO density matrix of shape ``(nao, nao)``.
        dm_mi: Spin-summed MI-SCF AO density matrix of shape ``(nao, nao)``.
        dm_full: Spin-summed full SCF AO density matrix of shape ``(nao, nao)``.
    """

    e_iso: float
    e_frz_tot: float
    e_mi_tot: float
    e_full: float
    e_int: float
    e_frz: float
    e_pol: float
    e_ct: float
    e_ct_ho: float
    e_orb: float
    e_orb_sum: float
    nocv_trace: float
    nfrag: int
    nao: int
    nocc: int
    mi_iter: int
    mi_converged: bool
    mi_grad: float
    n_nocv_pairs: int
    frag_e: np.ndarray
    ct_mat: np.ndarray
    ct_q: np.ndarray
    nocv_eig: np.ndarray
    nocv_vec: np.ndarray
    nocv_pair_nu: np.ndarray
    nocv_pair_de: np.ndarray
    dm_frz: np.ndarray
    dm_mi: np.ndarray
    dm_full: np.ndarray

    def to_dict(self) -> dict[str, Any]:
        """Return scalar summary metrics as a plain dictionary.

        Returns:
            Dictionary of scalar ALMO-EDA and ETS-NOCV energies and convergence flags.
        """
        return {
            "e_iso": self.e_iso,
            "e_frz_tot": self.e_frz_tot,
            "e_mi_tot": self.e_mi_tot,
            "e_full": self.e_full,
            "e_int": self.e_int,
            "e_frz": self.e_frz,
            "e_pol": self.e_pol,
            "e_ct": self.e_ct,
            "e_ct_ho": self.e_ct_ho,
            "e_orb": self.e_orb,
            "e_orb_sum": self.e_orb_sum,
            "nocv_trace": self.nocv_trace,
            "nfrag": self.nfrag,
            "nao": self.nao,
            "nocc": self.nocc,
            "mi_iter": self.mi_iter,
            "mi_converged": self.mi_converged,
            "mi_grad": self.mi_grad,
            "n_nocv_pairs": self.n_nocv_pairs,
        }


@dataclass
class ETSNOCVResult:
    """ETS-NOCV eigenpairs and orbital interaction energy decomposition in atomic units.

    Attributes:
        e_orb_sum: Sum of all complementary NOCV pair energies in Hartree.
        nocv_trace: Trace sum ``sum_k nu_k`` of all NOCV eigenvalues in electrons.
        n_pairs: Number of complementary NOCV pairs with ``nu >= nocv_thresh``.
        nocv_eig: Ascending NOCV eigenvalues of shape ``(nao,)`` in electrons.
        nocv_vec: Column-wise NOCV AO eigenvectors of shape ``(nao, nao)``.
        pair_nu: Descending positive NOCV pair eigenvalues of shape ``(nao // 2,)``.
        pair_de: ETS-NOCV pair energies of shape ``(nao // 2,)`` in Hartree.
    """

    e_orb_sum: float
    nocv_trace: float
    n_pairs: int
    nocv_eig: np.ndarray
    nocv_vec: np.ndarray
    pair_nu: np.ndarray
    pair_de: np.ndarray

    def to_dict(self) -> dict[str, Any]:
        """Return scalar ETS-NOCV summary metrics as a plain dictionary.

        Returns:
            Dictionary containing ``e_orb_sum``, ``nocv_trace``, and ``n_pairs``.
        """
        return {
            "e_orb_sum": self.e_orb_sum,
            "nocv_trace": self.nocv_trace,
            "n_pairs": self.n_pairs,
        }


class ALMOEDA:
    """Closed-shell ALMO-EDA (Khaliullin-Head-Gordon), COV CT, and ETS-NOCV driver.

    Delegates all fragment SCF, Stoll/Gianinetti locally projected MI-SCF, COV pair SVD,
    and Gauss-Legendre ETS-NOCV computations to compiled C11 float64 kernels in ``libgdft``.
    """

    def __init__(
        self,
        mf: _SCFBase,
        frags: Sequence[Any],
        *,
        frag_charges: Sequence[int] | None = None,
        scf_tol: float = 1e-10,
        max_iter: int = 128,
        diis_space: int = 8,
        level_shift: float = 0.0,
        nocv_thresh: float = 1e-4,
        ts_quad_pts: int = 4,
        df_chunk: int = 128,
        eig_cut: float = 1e-12,
        virt_cut: float = 1e-10,
        gap_min: float = 1e-6,
        diis_reg: float = 1e-12,
        shift_step: float = 0.25,
        shift_max: float = 2.0,
        damp_init: float = 0.25,
        damp_step: float = 0.125,
        damp_max: float = 0.75,
        osc_de_tol: float = 1e-10,
        shift_relax_grad: float = 1e-3,
        damp_relax_grad: float = 1e-4,
        xc_dens_cut: float = 1e-12,
        nthreads: int = 0,
    ) -> None:
        """Initialize an ALMO-EDA calculation from a closed-shell RHF or RKS mean-field object.

        Args:
            mf: Closed-shell ``gdft.scf.RHF`` or ``gdft.dft.RKS`` mean-field object.
            frags: Either a sequence of atom-index sequences per fragment (e.g. ``[[0, 1, 2], [3, 4, 5]]``)
                or a length-``natm`` integer fragment-ID sequence.
            frag_charges: Optional sequence of net integer charges per fragment (defaults to all zero).
            scf_tol: MI-SCF and fragment SCF gradient convergence tolerance in Hartree (default ``1e-10``).
            max_iter: Maximum MI-SCF iterations (default ``128``).
            diis_space: Pulay DIIS subspace depth for MI-SCF (default ``8``).
            level_shift: Virtual-orbital level shift for MI-SCF in Hartree (default ``0.0``).
            nocv_thresh: Minimum positive NOCV eigenvalue threshold for reported pairs (default ``1e-4``).
            ts_quad_pts: Gauss-Legendre quadrature points on ``[0, 1]`` for ETS-NOCV (default ``4``).
            df_chunk: Density-fitting exchange chunk size for ALMO Fock builds (default ``128``).
            eig_cut: Metric eigenvalue cutoff for symmetric orthogonalization and inversions (default ``1e-12``).
            virt_cut: Overlap eigenvalue cutoff for projected virtual-orbital canonicalization (default ``1e-10``).
            gap_min: Minimum occupied-virtual orbital gap for COV CT pairs in Hartree (default ``1e-6``).
            diis_reg: Tikhonov regularization for MI-SCF Pulay DIIS extrapolation (default ``1e-12``).
            shift_step: Adaptive level-shift increment on MI-SCF energy rises in Hartree (default ``0.25``).
            shift_max: Maximum adaptive level shift for MI-SCF in Hartree (default ``2.0``).
            damp_init: Initial Fock damping fraction on MI-SCF oscillation (default ``0.25``).
            damp_step: Incremental Fock damping step on consecutive energy rises (default ``0.125``).
            damp_max: Maximum Fock damping fraction for MI-SCF anti-oscillation (default ``0.75``).
            osc_de_tol: Energy-rise tolerance triggering MI-SCF anti-oscillation in Hartree (default ``1e-10``).
            shift_relax_grad: MI-SCF gradient norm below which adaptive level shift relaxes in Hartree (default ``1e-3``).
            damp_relax_grad: MI-SCF gradient norm below which Fock damping is cleared in Hartree (default ``1e-4``).
            xc_dens_cut: XC density screening cutoff fallback when ``job.xc_dens_cut`` is unset (default ``1e-12``).
            nthreads: OpenMP thread count (``0`` resolves from ``OMP_NUM_THREADS`` or runtime default).
        """
        if not isinstance(mf, _SCFBase):
            raise GDFTValidationError(
                "mf must be a gdft RHF/RKS mean-field instance", code=ffi.GDFT_ERR_NULL, field="mf"
            )
        self.mf = mf
        self.nfrag, self.frag_id = _parse_frags(mf.mol.natm, frags)
        if frag_charges is None:
            self.frag_charges = np.zeros(self.nfrag, dtype=np.int32)
        else:
            arr = np.asarray(frag_charges, dtype=np.int32)
            if arr.ndim != 1 or arr.size != self.nfrag:
                raise GDFTValidationError(
                    f"frag_charges must have length {self.nfrag}", code=ffi.GDFT_ERR_PARAM, field="frag_charges"
                )
            self.frag_charges = np.ascontiguousarray(arr, dtype=np.int32)
        self.scf_tol = float(scf_tol)
        self.max_iter = int(max_iter)
        self.diis_space = int(diis_space)
        self.level_shift = float(level_shift)
        self.nocv_thresh = float(nocv_thresh)
        self.ts_quad_pts = int(ts_quad_pts)
        self.df_chunk = int(df_chunk)
        self.eig_cut = float(eig_cut)
        self.virt_cut = float(virt_cut)
        self.gap_min = float(gap_min)
        self.diis_reg = float(diis_reg)
        self.shift_step = float(shift_step)
        self.shift_max = float(shift_max)
        self.damp_init = float(damp_init)
        self.damp_step = float(damp_step)
        self.damp_max = float(damp_max)
        self.osc_de_tol = float(osc_de_tol)
        self.shift_relax_grad = float(shift_relax_grad)
        self.damp_relax_grad = float(damp_relax_grad)
        self.xc_dens_cut = float(xc_dens_cut)
        self.nthreads = int(nthreads)
        self.result: ALMOEDAResult | None = None
        self.e_int: float = 0.0
        self.e_frz: float = 0.0
        self.e_pol: float = 0.0
        self.e_ct: float = 0.0
        self.e_orb: float = 0.0

    def kernel(self) -> ALMOEDAResult:
        """Execute native C11 ALMO-EDA, COV directional CT, and ETS-NOCV analysis.

        Returns:
            ``ALMOEDAResult`` containing all energy components (Hartree), COV matrices,
            ETS-NOCV eigenpairs, and AO density matrices.
        """
        lib = require_lib_gdft()
        nth = _resolve_nthreads(self.nthreads)
        job, _inp, func, _buf = _c_job_mf(self.mf, nthreads=nth)
        try:
            if getattr(self.mf, "grid_level", 0):
                job.grid_lvl = int(self.mf.grid_level)
            nao = int(self.mf.mol.nao)
            npairs = nao // 2

            cfg = ffi.gdft_almo_cfg()
            lib.gdft_almo_cfg_init(ctypes.byref(cfg))
            cfg.scf_tol = self.scf_tol
            cfg.max_iter = self.max_iter
            cfg.diis_space = self.diis_space
            cfg.level_shift = self.level_shift
            cfg.nocv_thresh = self.nocv_thresh
            cfg.ts_quad_pts = self.ts_quad_pts
            cfg.df_chunk = self.df_chunk
            cfg.eig_cut = self.eig_cut
            cfg.virt_cut = self.virt_cut
            cfg.gap_min = self.gap_min
            cfg.diis_reg = self.diis_reg
            cfg.shift_step = self.shift_step
            cfg.shift_max = self.shift_max
            cfg.damp_init = self.damp_init
            cfg.damp_step = self.damp_step
            cfg.damp_max = self.damp_max
            cfg.osc_de_tol = self.osc_de_tol
            cfg.shift_relax_grad = self.shift_relax_grad
            cfg.damp_relax_grad = self.damp_relax_grad
            cfg.xc_dens_cut = self.xc_dens_cut
            cfg.nthreads = nth

            frag_e = np.empty(self.nfrag, dtype=np.float64)
            ct_mat = np.empty((self.nfrag, self.nfrag), dtype=np.float64)
            ct_q = np.empty((self.nfrag, self.nfrag), dtype=np.float64)
            nocv_eig = np.empty(nao, dtype=np.float64)
            nocv_vec = np.empty((nao, nao), dtype=np.float64)
            pair_nu = np.empty(npairs, dtype=np.float64)
            pair_de = np.empty(npairs, dtype=np.float64)
            dm_frz = np.empty((nao, nao), dtype=np.float64)
            dm_mi = np.empty((nao, nao), dtype=np.float64)
            dm_full = np.empty((nao, nao), dtype=np.float64)

            c_res = ffi.gdft_almo_res()
            c_res.frag_e = _as_f64_ptr(frag_e)
            c_res.ct_mat = _as_f64_ptr(ct_mat)
            c_res.ct_q = _as_f64_ptr(ct_q)
            c_res.nocv_eig = _as_f64_ptr(nocv_eig)
            c_res.nocv_vec = _as_f64_ptr(nocv_vec)
            c_res.nocv_pair_nu = _as_f64_ptr(pair_nu)
            c_res.nocv_pair_de = _as_f64_ptr(pair_de)
            c_res.dm_frz = _as_f64_ptr(dm_frz)
            c_res.dm_mi = _as_f64_ptr(dm_mi)
            c_res.dm_full = _as_f64_ptr(dm_full)

            rc = lib.gdft_almo_run(
                ctypes.byref(job),
                ctypes.c_int(self.nfrag),
                self.frag_id.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                self.frag_charges.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                ctypes.byref(cfg),
                ctypes.byref(c_res),
            )
            check_rc(rc)

            res = ALMOEDAResult(
                e_iso=float(c_res.e_iso),
                e_frz_tot=float(c_res.e_frz_tot),
                e_mi_tot=float(c_res.e_mi_tot),
                e_full=float(c_res.e_full),
                e_int=float(c_res.e_int),
                e_frz=float(c_res.e_frz),
                e_pol=float(c_res.e_pol),
                e_ct=float(c_res.e_ct),
                e_ct_ho=float(c_res.e_ct_ho),
                e_orb=float(c_res.e_orb),
                e_orb_sum=float(c_res.e_orb_sum),
                nocv_trace=float(c_res.nocv_trace),
                nfrag=int(c_res.nfrag),
                nao=int(c_res.nao),
                nocc=int(c_res.nocc),
                mi_iter=int(c_res.mi_iter),
                mi_converged=bool(c_res.mi_converged),
                mi_grad=float(c_res.mi_grad),
                n_nocv_pairs=int(c_res.n_nocv_pairs),
                frag_e=frag_e,
                ct_mat=ct_mat,
                ct_q=ct_q,
                nocv_eig=nocv_eig,
                nocv_vec=nocv_vec,
                nocv_pair_nu=pair_nu,
                nocv_pair_de=pair_de,
                dm_frz=dm_frz,
                dm_mi=dm_mi,
                dm_full=dm_full,
            )
            self.result = res
            self.e_int = res.e_int
            self.e_frz = res.e_frz
            self.e_pol = res.e_pol
            self.e_ct = res.e_ct
            self.e_orb = res.e_orb
            return res
        finally:
            lib.gdft_func_close(func)


class ETSNOCV:
    """Extended Transition State - Natural Orbitals for Chemical Valence (ETS-NOCV) driver.

    Supports both full supersystem evaluation via ``kernel()`` and direct matrix-level
    decomposition via ``decompose()`` backed by C11 ``gdft_ets_nocv``.
    """

    def __init__(
        self,
        mf: _SCFBase,
        frags: Sequence[Any],
        *,
        frag_charges: Sequence[int] | None = None,
        scf_tol: float = 1e-10,
        max_iter: int = 128,
        diis_space: int = 8,
        level_shift: float = 0.0,
        nocv_thresh: float = 1e-4,
        ts_quad_pts: int = 4,
        df_chunk: int = 128,
        eig_cut: float = 1e-12,
        virt_cut: float = 1e-10,
        gap_min: float = 1e-6,
        diis_reg: float = 1e-12,
        shift_step: float = 0.25,
        shift_max: float = 2.0,
        damp_init: float = 0.25,
        damp_step: float = 0.125,
        damp_max: float = 0.75,
        osc_de_tol: float = 1e-10,
        shift_relax_grad: float = 1e-3,
        damp_relax_grad: float = 1e-4,
        xc_dens_cut: float = 1e-12,
        nthreads: int = 0,
    ) -> None:
        """Initialize an ETS-NOCV calculation over a closed-shell RHF or RKS mean-field object.

        Args:
            mf: Closed-shell ``gdft.scf.RHF`` or ``gdft.dft.RKS`` mean-field object.
            frags: Fragment partition as atom-index sequences or a length-``natm`` fragment-ID array.
            frag_charges: Optional net integer charges per fragment (defaults to all zero).
            scf_tol: Fragment and supersystem SCF tolerance in Hartree (default ``1e-10``).
            max_iter: Maximum SCF iterations (default ``128``).
            diis_space: Pulay DIIS subspace depth (default ``8``).
            level_shift: Virtual-orbital level shift in Hartree (default ``0.0``).
            nocv_thresh: Minimum positive NOCV eigenvalue threshold for reported pairs (default ``1e-4``).
            ts_quad_pts: Gauss-Legendre quadrature order on ``[0, 1]`` (default ``4``).
            df_chunk: Density-fitting exchange chunk size for ALMO Fock builds (default ``128``).
            eig_cut: Metric eigenvalue cutoff for symmetric orthogonalization and inversions (default ``1e-12``).
            virt_cut: Overlap eigenvalue cutoff for projected virtual-orbital canonicalization (default ``1e-10``).
            gap_min: Minimum occupied-virtual orbital gap for COV CT pairs in Hartree (default ``1e-6``).
            diis_reg: Tikhonov regularization for MI-SCF Pulay DIIS extrapolation (default ``1e-12``).
            shift_step: Adaptive level-shift increment on MI-SCF energy rises in Hartree (default ``0.25``).
            shift_max: Maximum adaptive level shift for MI-SCF in Hartree (default ``2.0``).
            damp_init: Initial Fock damping fraction on MI-SCF oscillation (default ``0.25``).
            damp_step: Incremental Fock damping step on consecutive energy rises (default ``0.125``).
            damp_max: Maximum Fock damping fraction for MI-SCF anti-oscillation (default ``0.75``).
            osc_de_tol: Energy-rise tolerance triggering MI-SCF anti-oscillation in Hartree (default ``1e-10``).
            shift_relax_grad: MI-SCF gradient norm below which adaptive level shift relaxes in Hartree (default ``1e-3``).
            damp_relax_grad: MI-SCF gradient norm below which Fock damping is cleared in Hartree (default ``1e-4``).
            xc_dens_cut: XC density screening cutoff fallback when ``job.xc_dens_cut`` is unset (default ``1e-12``).
            nthreads: OpenMP thread count (``0`` resolves from ``OMP_NUM_THREADS`` or runtime default).
        """
        self._almo = ALMOEDA(
            mf,
            frags,
            frag_charges=frag_charges,
            scf_tol=scf_tol,
            max_iter=max_iter,
            diis_space=diis_space,
            level_shift=level_shift,
            nocv_thresh=nocv_thresh,
            ts_quad_pts=ts_quad_pts,
            df_chunk=df_chunk,
            eig_cut=eig_cut,
            virt_cut=virt_cut,
            gap_min=gap_min,
            diis_reg=diis_reg,
            shift_step=shift_step,
            shift_max=shift_max,
            damp_init=damp_init,
            damp_step=damp_step,
            damp_max=damp_max,
            osc_de_tol=osc_de_tol,
            shift_relax_grad=shift_relax_grad,
            damp_relax_grad=damp_relax_grad,
            xc_dens_cut=xc_dens_cut,
            nthreads=nthreads,
        )
        self.result: ETSNOCVResult | None = None

    def kernel(self) -> ETSNOCVResult:
        """Run full ETS-NOCV analysis and return the decomposed NOCV pairs and energies.

        Returns:
            ``ETSNOCVResult`` containing NOCV eigenvalues, AO eigenvectors, pair energies
            in Hartree, and trace diagnostics.
        """
        almo_res = self._almo.kernel()
        res = ETSNOCVResult(
            e_orb_sum=almo_res.e_orb_sum,
            nocv_trace=almo_res.nocv_trace,
            n_pairs=almo_res.n_nocv_pairs,
            nocv_eig=almo_res.nocv_eig,
            nocv_vec=almo_res.nocv_vec,
            pair_nu=almo_res.nocv_pair_nu,
            pair_de=almo_res.nocv_pair_de,
        )
        self.result = res
        return res

    @staticmethod
    def decompose(
        ovlp: np.ndarray,
        dm_frz: np.ndarray,
        dm_full: np.ndarray,
        fock_ts: np.ndarray,
        *,
        nocv_thresh: float = 1e-4,
    ) -> ETSNOCVResult:
        """Solve the standalone ETS-NOCV generalized eigenproblem from AO matrices in C11.

        Args:
            ovlp: AO overlap matrix of shape ``(nao, nao)``.
            dm_frz: Spin-summed frozen AO density matrix of shape ``(nao, nao)``.
            dm_full: Spin-summed full SCF AO density matrix of shape ``(nao, nao)``.
            fock_ts: Transition-state AO Fock matrix of shape ``(nao, nao)`` in Hartree.
            nocv_thresh: Minimum positive NOCV eigenvalue threshold for reported pairs (default ``1e-4``).

        Returns:
            ``ETSNOCVResult`` containing NOCV eigenvalues, AO eigenvectors, and pair energies in Hartree.
        """
        s = np.ascontiguousarray(ovlp, dtype=np.float64)
        p0 = np.ascontiguousarray(dm_frz, dtype=np.float64)
        p1 = np.ascontiguousarray(dm_full, dtype=np.float64)
        fts = np.ascontiguousarray(fock_ts, dtype=np.float64)
        if s.ndim != 2 or s.shape[0] != s.shape[1]:
            raise GDFTValidationError("ovlp must be a square 2D matrix", code=ffi.GDFT_ERR_PARAM, field="ovlp")
        nao = int(s.shape[0])
        if p0.shape != (nao, nao) or p1.shape != (nao, nao) or fts.shape != (nao, nao):
            raise GDFTValidationError(
                "dm_frz, dm_full, and fock_ts must match ovlp shape", code=ffi.GDFT_ERR_PARAM, field="dm_frz"
            )

        lib = require_lib_gdft()
        blas_ptr = _blas_ptr()
        npairs = nao // 2
        nocv_eig = np.empty(nao, dtype=np.float64)
        nocv_vec = np.empty((nao, nao), dtype=np.float64)
        pair_nu = np.empty(npairs, dtype=np.float64)
        pair_de = np.empty(npairs, dtype=np.float64)
        n_pairs = ctypes.c_int(0)
        e_orb_sum = ctypes.c_double(0.0)
        trace = ctypes.c_double(0.0)

        rc = lib.gdft_ets_nocv(
            blas_ptr,
            ctypes.c_int64(nao),
            _as_f64_ptr(s),
            _as_f64_ptr(p0),
            _as_f64_ptr(p1),
            _as_f64_ptr(fts),
            ctypes.c_double(float(nocv_thresh)),
            _as_f64_ptr(nocv_eig),
            _as_f64_ptr(nocv_vec),
            _as_f64_ptr(pair_nu),
            _as_f64_ptr(pair_de),
            ctypes.byref(n_pairs),
            ctypes.byref(e_orb_sum),
            ctypes.byref(trace),
        )
        check_rc(rc)
        return ETSNOCVResult(
            e_orb_sum=float(e_orb_sum.value),
            nocv_trace=float(trace.value),
            n_pairs=int(n_pairs.value),
            nocv_eig=nocv_eig,
            nocv_vec=nocv_vec,
            pair_nu=pair_nu,
            pair_de=pair_de,
        )


__all__ = [
    "ALMOEDA",
    "ETSNOCV",
    "ALMOEDAResult",
    "ETSNOCVResult",
]
