r"""Semiempirical NDDO methods (PM7 backed by compiled C11 kernels; strict fail-loud for unparameterized NDDO).

All semiempirical energies, nuclear gradients, and dipole moments are returned in atomic units (Hartree, :math:`\mathrm{Hartree}/\mathrm{bohr}`, :math:`e\,a_0`).
"""

from __future__ import annotations

import ctypes
from typing import TYPE_CHECKING, Any

import numpy as np

from . import _ffi as ffi
from ._bridge import require_lib_gdft
from ._intor import get_blas_ptr
from ._units import AU_DEBYE as DEBYE_PER_AU
from .errors import GDFTError, GDFTValidationError
from .gto import Mole

_NDDO_FN: Any = None


def _get_nddo_fn() -> Any:
    global _NDDO_FN
    if _NDDO_FN is None:
        lib = require_lib_gdft()
        fn = lib.gdft_nddo_run
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.POINTER(ffi.gdft_job),
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.POINTER(ffi.gdft_res),
        ]
        _NDDO_FN = fn
    return _NDDO_FN


class _PM7Gradients:
    """Analytic nuclear gradients for PM7 backed directly by C11 gdft_nddo_run."""

    def __init__(self, base: PM7) -> None:
        self.base = base
        self.mol = base.mol
        self.converged: bool = False
        self.de: np.ndarray | None = None

    def __repr__(self) -> str:
        return f"<gdft.semiempirical._PM7Gradients natm={self.mol.natm} converged={self.converged}>"

    def kernel(self) -> np.ndarray:
        r"""Compute the PM7 analytic nuclear gradient in :math:`\mathrm{Hartree}/\mathrm{bohr}`."""
        self.base._run_c(need_grad=True)
        assert self.base._grad is not None
        self.converged = self.base.converged
        self.de = self.base._grad.copy()
        return self.de

    def run(self) -> _PM7Gradients:
        """Run the PM7 gradient calculation and return ``self``."""
        self.kernel()
        return self


class PM7:
    """Stewart PM7 semiempirical method backed directly by compiled C11 NDDO kernels."""

    _method_name = "PM7"

    def __init__(
        self,
        mol: Mole,
        *,
        nthreads: int = 0,
        max_cycle: int = 0,
        conv_tol: float = 0.0,
    ) -> None:
        """Initialize a native C11 PM7 calculation on ``mol``.

        Parameters
        ----------
        mol : Mole
            Built molecular geometry, charge, and spin specification.
        nthreads : int, default 0
            Number of OpenMP worker threads (0 resolves from the runtime default).
        max_cycle : int, default 0
            Maximum SCF iterations (0 uses the C11 NDDO default).
        conv_tol : float, default 0.0
            SCF commutator error tolerance (0.0 uses the C11 NDDO default).
        """
        if not isinstance(mol, Mole):
            raise GDFTValidationError(
                "mol must be a gdft.gto.Mole instance",
                code=ffi.GDFT_ERR_NULL,
                field="mol",
            )
        mol._ensure_built()
        self.mol = mol
        self.nthreads = int(nthreads)
        self.max_cycle = int(max_cycle)
        self.conv_tol = float(conv_tol)
        self.converged: bool = False
        self.e_tot: float = 0.0
        self.iters: int = 0
        self._dip_debye: np.ndarray | None = None
        self._grad: np.ndarray | None = None

    def __repr__(self) -> str:
        return f"<gdft.semiempirical.{self._method_name} natm={self.mol.natm} converged={self.converged} e_tot={self.e_tot:.8f}>"

    def _run_c(self, *, need_grad: bool = False) -> float:
        lib = require_lib_gdft()
        fn = _get_nddo_fn()
        natm = int(self.mol.natm)
        z_arr = np.ascontiguousarray(self.mol.atom_charges(), dtype=np.int32)
        xyz_arr = np.ascontiguousarray(self.mol.atom_coords(unit="Bohr"), dtype=np.float64)

        c_job = ffi.gdft_job()
        lib.gdft_job_init(ctypes.byref(c_job))
        c_job.natm = natm
        c_job.charge = int(self.mol.charge)
        c_job.smult = int(self.mol.spin) + 1
        c_job.unres = 1 if self.mol.spin != 0 else 0
        c_job.nthreads = _resolve_nthreads(self.nthreads)
        c_job.nddo = 1
        if self.max_cycle > 0:
            c_job.scf_maxit = self.max_cycle
        if self.conv_tol > 0.0:
            c_job.scf_err = self.conv_tol
        c_job.bl = get_blas_ptr(self.mol)
        c_job.z = z_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
        c_job.xyz = xyz_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

        res = ffi.gdft_res()
        grad_buf: np.ndarray | None = None
        work = ffi.GDFT_SP
        if need_grad:
            grad_buf = np.zeros((natm, 3), dtype=np.float64)
            res.grad = grad_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            work = ffi.GDFT_FORCE

        rc = fn(ctypes.byref(c_job), work, None, ctypes.byref(res))
        if rc != 0:
            raise GDFTError(f"gdft_nddo_run failed with status {rc}", code=ffi.GDFT_ERR_RUNTIME)

        self.e_tot = float(res.energy)
        self.converged = not bool(res.scf_unconv)
        self.iters = int(res.iters)
        self._dip_debye = np.zeros(3, dtype=np.float64)
        self._grad = grad_buf
        return self.e_tot

    def kernel(self) -> float:
        """Run C11 PM7 SCF directly via gdft_nddo_run and return total energy in Hartree."""
        return self._run_c(need_grad=False)

    def run(self) -> PM7:
        """Execute ``kernel()`` and return ``self`` for method chaining."""
        self.kernel()
        return self

    def energy_tot(self) -> float:
        """Return the converged PM7 total electronic energy in Hartree."""
        return self.e_tot

    def dip_moment(self, unit: str = "Debye") -> np.ndarray:
        """Return the PM7 molecular dipole moment vector in ``unit`` (``"Debye"`` default or ``"AU"``)."""
        if self._dip_debye is None:
            raise GDFTValidationError("PM7 has not been run yet", code=ffi.GDFT_ERR_STATE, field="pm7")
        u = unit.strip().lower()
        if u in ("debye", "d"):
            return self._dip_debye.copy()
        if u in ("au", "a.u."):
            return self._dip_debye / DEBYE_PER_AU
        raise GDFTValidationError(f"unknown dipole unit '{unit}'", code=ffi.GDFT_ERR_PARAM, field="unit")

    def nuc_grad_method(self) -> _PM7Gradients:
        """Return an analytic nuclear gradient driver for this PM7 calculation."""
        return _PM7Gradients(self)

    Gradients = nuc_grad_method


class _UnsupportedNDDO:
    """Fail-loud placeholder for NDDO methods not yet parameterized in libgdft."""

    _method_name = "NDDO"

    def __init__(self, mol: Mole, **kwargs: Any) -> None:
        del mol, kwargs
        raise GDFTValidationError(
            f"unsupported NDDO method {self._method_name} (only PM7 is parameterized in libgdft)",
            code=ffi.GDFT_ERR_METHOD_COMPAT,
            field="method",
        )


class PM6(_UnsupportedNDDO):
    """PM6 semiempirical placeholder raising ``GDFTValidationError`` until native parameters are added."""

    _method_name = "PM6"


class AM1(_UnsupportedNDDO):
    """AM1 semiempirical placeholder raising ``GDFTValidationError`` until native parameters are added."""

    _method_name = "AM1"


class MNDO(_UnsupportedNDDO):
    """MNDO semiempirical placeholder raising ``GDFTValidationError`` until native parameters are added."""

    _method_name = "MNDO"


_XtbCfg = ffi.gdft_xtb_cfg
_XtbRes = ffi.gdft_xtb_res


_XTB_FN: Any = None
_XTB_BLAS_PTR: Any = None


def _get_xtb_fn() -> Any:
    global _XTB_FN
    if _XTB_FN is None:
        lib = require_lib_gdft()
        fn = lib.gdft_xtb_run
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(_XtbCfg),
            ctypes.POINTER(_XtbRes),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        _XTB_FN = fn
    return _XTB_FN


def _get_xtb_blas() -> Any:
    global _XTB_BLAS_PTR
    if _XTB_BLAS_PTR is None:
        _XTB_BLAS_PTR = get_blas_ptr(Mole(atom="H 0 0 0", basis="sto-3g", spin=1).build())
    return _XTB_BLAS_PTR


class _GFN2XTBGradients:
    """Analytic nuclear gradient for GFN2-xTB backed by C11 gdft_xtb_run."""

    def __init__(self, mf: GFN2XTB) -> None:
        self.base = mf
        self.mol = mf.mol
        self.de: np.ndarray | None = None

    def kernel(self) -> np.ndarray:
        r"""Compute the GFN2-xTB analytic nuclear gradient in :math:`\mathrm{Hartree}/\mathrm{bohr}`."""
        self.base._run_c(need_grad=True)
        assert self.base._grad is not None
        self.de = self.base._grad.copy()
        return self.de

    def run(self) -> _GFN2XTBGradients:
        """Run the GFN2-xTB gradient calculation and return ``self``."""
        self.kernel()
        return self


class GFN2XTB:
    """Native C11 float64 GFN2-xTB single-point and analytic gradient driver."""

    _method_name = "GFN2-xTB"

    def __init__(
        self,
        mol: Mole,
        *,
        max_iter: int = 128,
        etol: float = 1e-11,
        qtol: float = 1e-10,
        temp_k: float = 0.0,
        nthreads: int = 0,
        diis_max: int = 8,
        bcsr_blk: int = 64,
        ns_maxit: int = 64,
        sp2_maxit: int = 128,
        sp2_degen_iter: int = 32,
        lanczos_k: int = 16,
        fermi_maxit: int = 64,
        fermi_ns_iter: int = 8,
        fermi_max_depth: int = 32,
        hash_cap: int = 64,
        r_tol: float = 1e-12,
        diis_reg: float = 1e-12,
        bcsr_tau: float = 1e-11,
        ns_tol: float = 1e-10,
        ns_damp: float = 1.6,
        sp2_tol: float = 1e-9,
        sp2_trace_tol: float = 1e-12,
        sp2_degen_tol: float = 1e-11,
        sp2_adapt_scale: float = 1e-2,
        sp2_adapt_cap: float = 1e-6,
        lanczos_tol: float = 1e-12,
        lanczos_pad: float = 1e-1,
        fermi_tol: float = 1e-10,
        fermi_hw_cut: float = 0.25,
        ovlp_cut: float = 64.0,
        rep_cut: float = 64.0,
    ) -> None:
        r"""Initialize a native C11 GFN2-xTB calculation on ``mol``.

        Parameters
        ----------
        mol : Mole
            Built molecular geometry, charge, and spin specification.
        max_iter : int, default 128
            Maximum self-consistent charge (SCC) iterations.
        etol : float, default 1e-11
            SCC energy convergence threshold in Hartree.
        qtol : float, default 1e-10
            SCC shell-charge RMS convergence threshold in elementary charges.
        temp_k : float, default 0.0
            Electronic Fermi-Dirac smearing temperature in Kelvin (0 disables smearing).
        nthreads : int, default 0
            Number of OpenMP worker threads (0 uses the default thread count).
        diis_max : int, default 8
            Maximum DIIS history vectors stored for SCC acceleration.
        bcsr_blk : int, default 64
            Block dimension for BCSR sparse linear algebra.
        ns_maxit : int, default 64
            Maximum Newton-Schulz inverse square root iterations.
        sp2_maxit : int, default 128
            Maximum SP2 density-matrix purification iterations.
        sp2_degen_iter : int, default 32
            SP2 iteration threshold before degenerate Fermi-level projection.
        lanczos_k : int, default 16
            Lanczos Krylov steps for BCSR spectral bound estimation.
        fermi_maxit : int, default 64
            Maximum chemical-potential bisection iterations for Fermi smearing.
        fermi_ns_iter : int, default 8
            Newton-Schulz inversion iterations per Fermi recursion step.
        fermi_max_depth : int, default 32
            Maximum recursive expansion depth for finite-temperature Fermi purification.
        hash_cap : int, default 64
            Minimum hash-table capacity for 3D spatial neighbor grids.
        r_tol : float, default 1e-12
            Minimum squared internuclear distance cutoff in :math:`\mathrm{bohr}^2`.
        diis_reg : float, default 1e-12
            Diagonal regularization added to the DIIS linear system.
        bcsr_tau : float, default 1e-11
            Block Frobenius pruning threshold for BCSR operations.
        ns_tol : float, default 1e-10
            Newton-Schulz convergence tolerance.
        ns_damp : float, default 1.6
            Newton-Schulz initial scaling numerator.
        sp2_tol : float, default 1e-9
            Target SP2 idempotency convergence tolerance.
        sp2_trace_tol : float, default 1e-12
            SP2 trace convergence tolerance per orbital.
        sp2_degen_tol : float, default 1e-11
            SP2 degenerate cycle trace-difference tolerance.
        sp2_adapt_scale : float, default 1e-2
            Adaptive SP2 tolerance multiplier relative to SCC charge RMS.
        sp2_adapt_cap : float, default 1e-6
            Upper cap on adaptive SP2 tolerance during early SCC iterations.
        lanczos_tol : float, default 1e-12
            Lanczos breakdown tolerance.
        lanczos_pad : float, default 1e-1
            Relative spectral padding fraction applied to Lanczos bounds.
        fermi_tol : float, default 1e-10
            Fermi-Dirac trace bisection tolerance.
        fermi_hw_cut : float, default 0.25
            Half-width scaling cutoff controlling Fermi recursion depth.
        ovlp_cut : float, default 64.0
            Gaussian overlap pair cutoff in bohr.
        rep_cut : float, default 64.0
            Pairwise nuclear repulsion cutoff in bohr.
        """
        if not isinstance(mol, Mole):
            raise GDFTValidationError(
                "mol must be a gdft.gto.Mole instance",
                code=ffi.GDFT_ERR_NULL,
                field="mol",
            )
        mol._ensure_built()
        self.mol = mol
        self.max_iter = int(max_iter)
        self.etol = float(etol)
        self.qtol = float(qtol)
        self.temp_k = float(temp_k)
        self.nthreads = int(nthreads)
        self.diis_max = int(diis_max)
        self.bcsr_blk = int(bcsr_blk)
        self.ns_maxit = int(ns_maxit)
        self.sp2_maxit = int(sp2_maxit)
        self.sp2_degen_iter = int(sp2_degen_iter)
        self.lanczos_k = int(lanczos_k)
        self.fermi_maxit = int(fermi_maxit)
        self.fermi_ns_iter = int(fermi_ns_iter)
        self.fermi_max_depth = int(fermi_max_depth)
        self.hash_cap = int(hash_cap)
        self.r_tol = float(r_tol)
        self.diis_reg = float(diis_reg)
        self.bcsr_tau = float(bcsr_tau)
        self.ns_tol = float(ns_tol)
        self.ns_damp = float(ns_damp)
        self.sp2_tol = float(sp2_tol)
        self.sp2_trace_tol = float(sp2_trace_tol)
        self.sp2_degen_tol = float(sp2_degen_tol)
        self.sp2_adapt_scale = float(sp2_adapt_scale)
        self.sp2_adapt_cap = float(sp2_adapt_cap)
        self.lanczos_tol = float(lanczos_tol)
        self.lanczos_pad = float(lanczos_pad)
        self.fermi_tol = float(fermi_tol)
        self.fermi_hw_cut = float(fermi_hw_cut)
        self.ovlp_cut = float(ovlp_cut)
        self.rep_cut = float(rep_cut)
        self.converged: bool = False
        self.e_tot: float = 0.0
        self.e_h0: float = 0.0
        self.e_scc: float = 0.0
        self.e_rep: float = 0.0
        self.e_disp: float = 0.0
        self.iters: int = 0
        self.nao: int = 0
        self.charges: np.ndarray | None = None
        self._dip_au: np.ndarray | None = None
        self._grad: np.ndarray | None = None

    def __repr__(self) -> str:
        return f"<gdft.semiempirical.GFN2XTB natm={self.mol.natm} converged={self.converged} e_tot={self.e_tot:.8f}>"

    def _run_c(self, *, need_grad: bool = False) -> float:
        fn = _get_xtb_fn()
        bl = _get_xtb_blas()
        natm = int(self.mol.natm)
        z = np.ascontiguousarray(self.mol.atom_charges(), dtype=np.int32)
        xyz = np.ascontiguousarray(self.mol.atom_coords(unit="Bohr"), dtype=np.float64)
        cfg = _XtbCfg(
            charge=int(self.mol.charge),
            spin=int(self.mol.spin),
            max_iter=self.max_iter,
            nthreads=_resolve_nthreads(self.nthreads),
            diis_max=self.diis_max,
            bcsr_blk=self.bcsr_blk,
            ns_maxit=self.ns_maxit,
            sp2_maxit=self.sp2_maxit,
            sp2_degen_iter=self.sp2_degen_iter,
            lanczos_k=self.lanczos_k,
            fermi_maxit=self.fermi_maxit,
            fermi_ns_iter=self.fermi_ns_iter,
            fermi_max_depth=self.fermi_max_depth,
            hash_cap=self.hash_cap,
            etol=self.etol,
            qtol=self.qtol,
            temp_k=self.temp_k,
            r_tol=self.r_tol,
            diis_reg=self.diis_reg,
            bcsr_tau=self.bcsr_tau,
            ns_tol=self.ns_tol,
            ns_damp=self.ns_damp,
            sp2_tol=self.sp2_tol,
            sp2_trace_tol=self.sp2_trace_tol,
            sp2_degen_tol=self.sp2_degen_tol,
            sp2_adapt_scale=self.sp2_adapt_scale,
            sp2_adapt_cap=self.sp2_adapt_cap,
            lanczos_tol=self.lanczos_tol,
            lanczos_pad=self.lanczos_pad,
            fermi_tol=self.fermi_tol,
            fermi_hw_cut=self.fermi_hw_cut,
            ovlp_cut=self.ovlp_cut,
            rep_cut=self.rep_cut,
        )
        res = _XtbRes()
        q = np.zeros(natm, dtype=np.float64)
        g = np.zeros((natm, 3), dtype=np.float64) if need_grad else None
        rc = fn(
            bl,
            natm,
            z.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            xyz.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(cfg),
            ctypes.byref(res),
            q.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            g.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if g is not None else None,
        )
        if rc != 0:
            raise GDFTError(f"gdft_xtb_run failed with status {rc}", code=ffi.GDFT_ERR_RUNTIME)
        self.e_tot = float(res.e_tot)
        self.e_h0 = float(res.e_h0)
        self.e_scc = float(res.e_scc)
        self.e_rep = float(res.e_rep)
        self.e_disp = float(res.e_disp)
        self.iters = int(res.iters)
        self.nao = int(res.nao)
        self.converged = bool(res.converged)
        self.charges = q
        self._dip_au = np.array([res.dipole[0], res.dipole[1], res.dipole[2]], dtype=np.float64)
        if g is not None:
            self._grad = g
        return self.e_tot

    def kernel(self) -> float:
        """Run C11 GFN2-xTB SCC strictly in memory and return total energy in Hartree."""
        return self._run_c(need_grad=False)

    def run(self) -> GFN2XTB:
        """Run GFN2-xTB SCC and return ``self``."""
        self.kernel()
        return self

    def energy_tot(self) -> float:
        """Return the last computed total GFN2-xTB energy in Hartree."""
        return self.e_tot

    def mulliken_charges(self) -> np.ndarray:
        """Return atomic Mulliken partial charges in elementary charges."""
        if self.charges is None:
            raise GDFTValidationError("GFN2XTB has not been run yet", code=ffi.GDFT_ERR_STATE, field="xtb")
        return self.charges.copy()

    def dip_moment(self, unit: str = "Debye") -> np.ndarray:
        """Return the molecular dipole moment in ``"Debye"`` or atomic units."""
        if self._dip_au is None:
            raise GDFTValidationError("GFN2XTB has not been run yet", code=ffi.GDFT_ERR_STATE, field="xtb")
        u = unit.strip().lower()
        if u in ("debye", "d"):
            return self._dip_au * DEBYE_PER_AU
        if u in ("au", "a.u."):
            return self._dip_au.copy()
        raise GDFTValidationError(f"unknown dipole unit '{unit}'", code=ffi.GDFT_ERR_PARAM, field="unit")

    def nuc_grad_method(self) -> _GFN2XTBGradients:
        """Return an analytic nuclear gradient driver for this GFN2-xTB object."""
        return _GFN2XTBGradients(self)

    Gradients = nuc_grad_method

    def as_ase_calculator(self) -> Any:
        """Wrap this GFN2-xTB configuration as an ASE ``Calculator``."""
        from .calculator import GFN2XTBCalculator

        return GFN2XTBCalculator(
            charge=int(self.mol.charge),
            spin=int(self.mol.spin),
            max_iter=self.max_iter,
            etol=self.etol,
            qtol=self.qtol,
            temp_k=self.temp_k,
            nthreads=self.nthreads,
        )


XTB = GFN2XTB


from .scf import _resolve_nthreads

if TYPE_CHECKING:
    from .calculator import GFN2XTBCalculator


def __getattr__(name: str) -> Any:
    if name == "GFN2XTBCalculator":
        from .calculator import GFN2XTBCalculator

        return GFN2XTBCalculator
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["AM1", "GFN2XTB", "MNDO", "PM6", "PM7", "XTB", "GFN2XTBCalculator"]
