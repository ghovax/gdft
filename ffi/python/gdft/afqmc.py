r"""Phaseless Auxiliary-Field Quantum Monte Carlo (AFQMC) backed by compiled C11 kernels.

All AFQMC total energies, statistical errors, and imaginary-time steps are in atomic units (Hartree, :math:`\mathrm{Hartree}^{-1}`).
"""

from __future__ import annotations

import ctypes
from typing import Any

import numpy as np

from . import _ffi as ffi
from ._bridge import ptr_double, require_lib_gdft
from ._intor import build_df_factors, get_blas_ptr
from .errors import GDFTError, GDFTValidationError


def _ptr_i64(arr: np.ndarray | None) -> Any:
    """Return a ctypes pointer to contiguous int64 array data, or None if arr is None."""
    if arr is None:
        return None
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))


def _as_f64_2d(arr: Any, rows: int, cols: int, name: str) -> np.ndarray:
    """Validate and return a C-contiguous float64 2D array of shape ``(rows, cols)``."""
    out = np.ascontiguousarray(arr, dtype=np.float64)
    if out.shape != (rows, cols):
        raise GDFTValidationError(
            f"{name} must have shape ({rows}, {cols}), got {out.shape}",
            code=ffi.GDFT_ERR_PARAM,
            field=name,
        )
    return out


class AFQMC:
    r"""Phaseless Auxiliary-Field Quantum Monte Carlo solver mirroring PySCF correlation drivers.

    Supports closed-shell RHF, open-shell UHF, and multi-determinant CI/CASSCF trial
    wavefunctions over 3-index density-fitting or Cholesky integrals in compiled C11 float64.

    Parameters
    ----------
    mf : Any
        Converged mean-field object (``gdft.scf.RHF``, ``gdft.scf.UHF``, or compatible object
        providing ``mol``, ``mo_coeff``, ``mo_occ``, ``get_hcore``, and ``get_ovlp``).
    auxbasis : str | None, optional
        Auxiliary density-fitting basis name. If ``None``, uses ``gdft``'s default AutoAux/DF basis.
    chol_re : np.ndarray | None, optional
        Explicit real 3-index Cholesky tensor ``(nchol, nmo, nmo)`` in the MO basis. If provided,
        bypasses AO-to-MO DF integral construction.
    chol_im : np.ndarray | None, optional
        Optional imaginary part ``(nchol, nmo, nmo)`` of complex 3-index Cholesky vectors.
    h1 : np.ndarray | None, optional
        Optional MO-basis one-body Hamiltonian ``(nmo, nmo)`` in Ha (required only if ``mf`` is None).
    enuc : float | None, optional
        Optional nuclear repulsion plus frozen-core constant energy in Ha.
    n_walkers : int, optional
        Number of Monte Carlo walkers (default ``128``).
    n_blocks : int, optional
        Number of measurement blocks (default ``64``).
    n_steps_block : int, optional
        Imaginary-time steps per block (default ``16``).
    n_equil_blocks : int, optional
        Number of equilibration blocks discarded before measurement (default ``16``).
    dt : float, optional
        Imaginary-time step in :math:`\mathrm{Ha}^{-1}` (default ``0.0078125``).
    reorth_steps : int, optional
        Steps between walker MGS/QR re-orthogonalizations (default ``4``).
    pop_ctrl_steps : int, optional
        Steps between stochastic comb population control (default ``8``).
    seed : int, optional
        Deterministic splitmix64/xoshiro256** PRNG seed (default ``42``).
    use_gpu : bool, optional
        Enable ``gdft_gpu_ops`` batched GEMM dispatch when a GPU device is active (default ``False``).
    taylor_order : int, optional
        Taylor expansion order for ``exp(V(x))`` propagator (default ``8``).
    energy_cap : float, optional
        Outlier cap multiplier on ``sqrt(2 / dt)`` local-energy guard (default ``1.0``).
    fb_cap : float, optional
        Maximum magnitude per auxiliary-field force-bias component (default ``1.0``).
    ovlp_cut : float, optional
        Singularity cutoff for overlap determinants and LU pivots (default ``1e-12``).
    w_min : float, optional
        Lower walker weight clamp (default ``0.0009765625``).
    w_max : float, optional
        Upper walker weight clamp (default ``16.0``).
    orth_cut : float, optional
        Orthogonality norm cutoff in complex SVD completion (default ``1e-6``).
    lu_pivot_cut : float, optional
        LU pivot cutoff for determinant phase in complex SVD (default ``1e-15``).
    nthreads : int, optional
        OpenMP thread count; ``0`` uses runtime default (default ``0``).
    det_a : np.ndarray | None, optional
        Multi-determinant alpha occupied MO indices of shape ``(n_det, na)``.
    det_b : np.ndarray | None, optional
        Multi-determinant beta occupied MO indices of shape ``(n_det, nb)``.
    det_c : np.ndarray | None, optional
        Multi-determinant CI expansion coefficients of shape ``(n_det,)``.
    """

    def __init__(
        self,
        mf: Any,
        *,
        auxbasis: str | None = None,
        chol_re: np.ndarray | None = None,
        chol_im: np.ndarray | None = None,
        h1: np.ndarray | None = None,
        enuc: float | None = None,
        n_walkers: int = 128,
        n_blocks: int = 64,
        n_steps_block: int = 16,
        n_equil_blocks: int = 16,
        dt: float = 0.0078125,
        reorth_steps: int = 4,
        pop_ctrl_steps: int = 8,
        seed: int = 42,
        use_gpu: bool = False,
        taylor_order: int = 8,
        energy_cap: float = 1.0,
        fb_cap: float = 1.0,
        ovlp_cut: float = 1e-12,
        w_min: float = 0.0009765625,
        w_max: float = 16.0,
        orth_cut: float = 1e-6,
        lu_pivot_cut: float = 1e-15,
        nthreads: int = 0,
        det_a: np.ndarray | None = None,
        det_b: np.ndarray | None = None,
        det_c: np.ndarray | None = None,
    ) -> None:
        self._scf = mf
        self.mol = mf.mol
        self.auxbasis = auxbasis
        self.n_walkers = int(n_walkers)
        self.n_blocks = int(n_blocks)
        self.n_steps_block = int(n_steps_block)
        self.n_equil_blocks = int(n_equil_blocks)
        self.dt = float(dt)
        self.reorth_steps = int(reorth_steps)
        self.pop_ctrl_steps = int(pop_ctrl_steps)
        self.seed = int(seed)
        self.use_gpu = bool(use_gpu)
        self.taylor_order = int(taylor_order)
        self.energy_cap = float(energy_cap)
        self.fb_cap = float(fb_cap)
        self.ovlp_cut = float(ovlp_cut)
        self.w_min = float(w_min)
        self.w_max = float(w_max)
        self.orth_cut = float(orth_cut)
        self.lu_pivot_cut = float(lu_pivot_cut)
        self.nthreads = int(nthreads)

        self._h1_override = None if h1 is None else np.ascontiguousarray(h1, dtype=np.float64)
        self._chol_re_override = None if chol_re is None else np.ascontiguousarray(chol_re, dtype=np.float64)
        self._chol_im_override = None if chol_im is None else np.ascontiguousarray(chol_im, dtype=np.float64)
        self._enuc_override = None if enuc is None else float(enuc)
        self.det_a = None if det_a is None else np.ascontiguousarray(det_a, dtype=np.int64)
        self.det_b = None if det_b is None else np.ascontiguousarray(det_b, dtype=np.int64)
        self.det_c = None if det_c is None else np.ascontiguousarray(det_c, dtype=np.float64)

        self.e_tot: float = 0.0
        self.e_err: float = 0.0
        self.e_trial: float = 0.0
        self.e_corr: float = 0.0
        self.e_imag: float = 0.0
        self.avg_weight: float = 0.0
        self.n_killed: int = 0
        self.e_blocks: np.ndarray | None = None
        self._mo_cache: dict[str, Any] | None = None

    def _build_integrals(self) -> dict[str, Any]:
        """Construct MO-basis h1, 3-index Cholesky vectors, and trial orbital matrices."""
        if self._mo_cache is not None:
            return self._mo_cache

        mf = self._scf
        if mf.mo_coeff is None:
            mf.kernel()

        mo_c = mf.mo_coeff
        is_uhf = isinstance(mo_c, (tuple, list)) or (isinstance(mo_c, np.ndarray) and mo_c.ndim == 3)
        if is_uhf:
            c_a = np.asarray(mo_c[0], dtype=np.float64)
            c_b = np.asarray(mo_c[1], dtype=np.float64)
            occ_a = np.asarray(mf.mo_occ[0], dtype=np.float64)
            occ_b = np.asarray(mf.mo_occ[1], dtype=np.float64)
            na = int(np.count_nonzero(occ_a > 0.5))
            nb = int(np.count_nonzero(occ_b > 0.5))
            c_ref = c_a
            s_ao = np.asarray(mf.get_ovlp(), dtype=np.float64)
            nmo = int(c_ref.shape[1])
            psi_a = np.zeros((nmo, na), dtype=np.float64)
            for i in range(na):
                psi_a[i, i] = 1.0
            psi_b = np.ascontiguousarray(c_ref.T @ s_ao @ c_b[:, :nb], dtype=np.float64)
        else:
            c_ref = np.asarray(mo_c, dtype=np.float64)
            occ = np.asarray(mf.mo_occ, dtype=np.float64)
            na = int(np.count_nonzero(occ > 0.5))
            nb = int(np.count_nonzero(occ > 1.5))
            nmo = int(c_ref.shape[1])
            psi_a = np.zeros((nmo, na), dtype=np.float64)
            for i in range(na):
                psi_a[i, i] = 1.0
            psi_b = None if na == nb else psi_a[:, :nb].copy()

        enuc = float(self.mol.energy_nuc()) if self._enuc_override is None else self._enuc_override
        if self._h1_override is not None:
            h1_mo = self._h1_override
        else:
            hcore = np.asarray(mf.get_hcore(), dtype=np.float64)
            h1_mo = np.ascontiguousarray(c_ref.T @ hcore @ c_ref, dtype=np.float64)

        if self._chol_re_override is not None:
            chol_re = self._chol_re_override
        else:
            df_b = build_df_factors(self.mol, auxbasis=self.auxbasis)
            # Vectorized BLAS-3 AO -> MO transformation: L^g = C^T B^g C
            tmp = np.matmul(df_b, c_ref)
            chol_re = np.ascontiguousarray(np.matmul(c_ref.T[None, :, :], tmp), dtype=np.float64)

        chol_im = self._chol_im_override
        self._mo_cache = {
            "nmo": nmo,
            "nchol": int(chol_re.shape[0]),
            "na": na,
            "nb": nb,
            "enuc": enuc,
            "h1": h1_mo,
            "chol_re": chol_re,
            "chol_im": chol_im,
            "psi_a": np.ascontiguousarray(psi_a, dtype=np.float64),
            "psi_b": None if psi_b is None else np.ascontiguousarray(psi_b, dtype=np.float64),
        }
        return self._mo_cache

    def _make_c_in(self, cache: dict[str, Any]) -> tuple[ffi.gdft_afqmc_in, list[Any]]:
        """Populate ``gdft_afqmc_in`` and return keep-alive references for C pointers."""
        cin = ffi.gdft_afqmc_in()
        keep: list[Any] = [cache["h1"], cache["chol_re"]]
        cin.nmo = cache["nmo"]
        cin.nchol = cache["nchol"]
        cin.na = cache["na"]
        cin.nb = cache["nb"]
        cin.enuc = cache["enuc"]
        cin.h1 = ptr_double(cache["h1"])
        cin.chol_re = ptr_double(cache["chol_re"])
        if cache["chol_im"] is not None:
            keep.append(cache["chol_im"])
            cin.chol_im = ptr_double(cache["chol_im"])
        else:
            cin.chol_im = None

        if self.det_c is not None:
            nd = int(self.det_c.shape[0])
            cin.n_det = nd
            cin.psi_a = None
            cin.psi_b = None
            keep.extend([self.det_a, self.det_b, self.det_c])
            cin.det_a = _ptr_i64(self.det_a)
            cin.det_b = _ptr_i64(self.det_b)
            cin.det_c = ptr_double(self.det_c)
        else:
            cin.n_det = 1
            keep.append(cache["psi_a"])
            cin.psi_a = ptr_double(cache["psi_a"])
            if cache["psi_b"] is not None:
                keep.append(cache["psi_b"])
                cin.psi_b = ptr_double(cache["psi_b"])
            else:
                cin.psi_b = None
            cin.det_a = None
            cin.det_b = None
            cin.det_c = None
        return cin, keep

    def _make_c_cfg(self, lib: Any) -> ffi.gdft_afqmc_cfg:
        """Build ``gdft_afqmc_cfg`` initialized via ``gdft_afqmc_cfg_init``."""
        cfg = ffi.gdft_afqmc_cfg()
        lib.gdft_afqmc_cfg_init(ctypes.byref(cfg))
        cfg.n_walkers = self.n_walkers
        cfg.n_blocks = self.n_blocks
        cfg.n_steps_block = self.n_steps_block
        cfg.n_equil_blocks = self.n_equil_blocks
        cfg.dt = self.dt
        cfg.reorth_steps = self.reorth_steps
        cfg.pop_ctrl_steps = self.pop_ctrl_steps
        cfg.seed = self.seed
        cfg.use_gpu = 1 if self.use_gpu else 0
        cfg.taylor_order = self.taylor_order
        cfg.energy_cap = self.energy_cap
        cfg.fb_cap = self.fb_cap
        cfg.ovlp_cut = self.ovlp_cut
        cfg.w_min = self.w_min
        cfg.w_max = self.w_max
        cfg.orth_cut = self.orth_cut
        cfg.lu_pivot_cut = self.lu_pivot_cut
        cfg.nthreads = self.nthreads
        return cfg

    def local_energy(
        self,
        phi_a: np.ndarray | None = None,
        phi_b: np.ndarray | None = None,
    ) -> tuple[complex, complex]:
        """Evaluate exact mixed local energy and overlap for a single walker determinant.

        Parameters
        ----------
        phi_a : np.ndarray | None, optional
            Walker alpha orbital matrix ``(nmo, na)`` (real or complex). Defaults to the leading
            trial determinant if ``None``.
        phi_b : np.ndarray | None, optional
            Walker beta orbital matrix ``(nmo, nb)`` (real or complex). Defaults to ``phi_a`` for
            restricted trials or the trial beta orbitals for UHF/multi-det trials.

        Returns
        -------
        tuple[complex, complex]
            Pair ``(e_local, overlap)`` where ``e_local`` is in Hartree.
        """
        lib = require_lib_gdft()
        cache = self._build_integrals()
        cin, keep = self._make_c_in(cache)
        nmo, na, nb = cache["nmo"], cache["na"], cache["nb"]

        if phi_a is None:
            if self.det_c is not None:
                d0 = int(np.argmax(np.abs(self.det_c)))
                pa = np.zeros((nmo, na), dtype=np.float64)
                for i in range(na):
                    pa[int(self.det_a[d0, i]), i] = 1.0
            else:
                pa = cache["psi_a"]
        else:
            pa = np.asarray(phi_a)

        if phi_b is None:
            if self.det_c is not None:
                d0 = int(np.argmax(np.abs(self.det_c)))
                pb = np.zeros((nmo, nb), dtype=np.float64)
                for i in range(nb):
                    pb[int(self.det_b[d0, i]), i] = 1.0
            elif cache["psi_b"] is not None:
                pb = cache["psi_b"]
            else:
                pb = pa
        else:
            pb = np.asarray(phi_b)

        pa_re = _as_f64_2d(np.real(pa), nmo, na, "phi_a") if na > 0 else None
        pa_im = _as_f64_2d(np.imag(pa), nmo, na, "phi_a") if (na > 0 and np.iscomplexobj(pa)) else None
        pb_re = _as_f64_2d(np.real(pb), nmo, nb, "phi_b") if nb > 0 else None
        pb_im = _as_f64_2d(np.imag(pb), nmo, nb, "phi_b") if (nb > 0 and np.iscomplexobj(pb)) else None
        keep.extend([pa_re, pa_im, pb_re, pb_im])

        e_re, e_im = ctypes.c_double(0.0), ctypes.c_double(0.0)
        ov_re, ov_im = ctypes.c_double(0.0), ctypes.c_double(0.0)
        blas_ptr = get_blas_ptr(self.mol)
        rc = lib.gdft_afqmc_local_energy(
            blas_ptr,
            ctypes.byref(cin),
            ptr_double(pa_re),
            ptr_double(pa_im),
            ptr_double(pb_re),
            ptr_double(pb_im),
            ctypes.byref(e_re),
            ctypes.byref(e_im),
            ctypes.byref(ov_re),
            ctypes.byref(ov_im),
        )
        if rc != ffi.GDFT_OK:
            raise GDFTError(f"gdft_afqmc_local_energy failed with code {rc}", code=int(rc))
        return complex(e_re.value, e_im.value), complex(ov_re.value, ov_im.value)

    def kernel(self) -> tuple[float, float]:
        """Run phaseless AFQMC propagation and block averaging in compiled C11.

        Returns
        -------
        tuple[float, float]
            Pair ``(e_tot, e_err)`` giving the block-averaged total energy and standard error in Ha.
        """
        lib = require_lib_gdft()
        cache = self._build_integrals()
        cin, keep = self._make_c_in(cache)
        cfg = self._make_c_cfg(lib)

        blocks = np.zeros(self.n_blocks, dtype=np.float64)
        keep.append(blocks)
        res = ffi.gdft_afqmc_res()
        res.e_blocks = ptr_double(blocks)

        blas_ptr = get_blas_ptr(self.mol)
        rc = lib.gdft_afqmc_run(blas_ptr, ctypes.byref(cin), ctypes.byref(cfg), ctypes.byref(res))
        if rc != ffi.GDFT_OK:
            raise GDFTError(f"gdft_afqmc_run failed with code {rc}", code=int(rc))

        self.e_tot = float(res.e_tot)
        self.e_err = float(res.e_err)
        self.e_trial = float(res.e_trial)
        self.e_corr = float(res.e_corr)
        self.e_imag = float(res.e_imag)
        self.avg_weight = float(res.avg_weight)
        self.n_killed = int(res.n_killed)
        self.e_blocks = blocks
        return self.e_tot, self.e_err

    def run(self, **kwargs: Any) -> AFQMC:
        """Update optional attributes, run :meth:`kernel`, and return ``self``.

        Parameters
        ----------
        **kwargs : Any
            Optional attributes to override before running ``kernel()``.

        Returns
        -------
        AFQMC
            This instance with populated energy and statistical error attributes.
        """
        for k, v in kwargs.items():
            if not hasattr(self, k):
                raise GDFTValidationError(f"Unknown AFQMC parameter {k!r}", code=ffi.GDFT_ERR_PARAM, field=k)
            setattr(self, k, v)
        self.kernel()
        return self

    def __repr__(self) -> str:
        """Return compact summary of AFQMC configuration and latest energy."""
        return (
            f"<gdft.afqmc.AFQMC nw={self.n_walkers} nb={self.n_blocks} "
            f"dt={self.dt} e_tot={self.e_tot:.8f} +/- {self.e_err:.6f}>"
        )
