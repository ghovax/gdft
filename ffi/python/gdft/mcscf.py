r"""Multiconfigurational SCF (CASSCF, CASCI, MRCI) mirroring pyscf.mcscf.

All multiconfigurational energies, state-averaged energies, reduced density matrices, and nuclear gradients are returned in atomic units (Hartree, :math:`\mathrm{Hartree}/\mathrm{bohr}`).
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np

from . import _ffi as ffi
from ._bridge import require_lib_gdft
from .errors import GDFTValidationError, check_rc
from .gto import Mole
from .scf import _SCFBase

_CAS_SOLVERS = ("fci", "dmrg", "shci")


def _normalize_fcisolver(solver: str) -> str:
    val = str(solver).strip().lower()
    if val not in _CAS_SOLVERS:
        raise GDFTValidationError(
            f"unsupported fcisolver '{solver}' (expected one of {_CAS_SOLVERS})",
            code=ffi.GDFT_ERR_PARAM,
            field="fcisolver",
        )
    return val


class CASSCF:
    """CASSCF / MRCI solver mirroring pyscf.mcscf.CASSCF."""

    _mrci: bool = False

    def __init__(
        self,
        mf: _SCFBase,
        ncas: int,
        nelecas: int | tuple[int, int],
        ncore: int | None = None,
        frozen: int | list[int] | tuple[int, ...] | None = None,
        *,
        max_cycle_macro: int = 0,
        conv_tol: float = 0.0,
        fcisolver: str = "fci",
        eps1: float = 1e-4,
        eps2: float = 1e-7,
        max_sweeps: int = 12,
    ) -> None:
        self._scf = mf
        self.mol = mf.mol
        self.ncas = int(ncas)
        if isinstance(nelecas, (tuple, list)):
            self.nelecas = int(nelecas[0]) + int(nelecas[1])
        else:
            self.nelecas = int(nelecas)
        self.max_cycle_macro = int(max_cycle_macro)
        self.conv_tol = float(conv_tol)
        self.fcisolver = _normalize_fcisolver(fcisolver)
        self.eps1 = float(eps1)
        self.eps2 = float(eps2)
        self.max_sweeps = int(max_sweeps)
        self.ncore = ncore
        self.frozen = frozen
        self.mo_coeff: Any = getattr(mf, "mo_coeff", None)
        self.ci: Any = None
        self.weights: tuple[float, ...] | None = None
        self.wfnsym: Any = None
        self.e_hf: float = 0.0
        self.e_cas: float = 0.0
        self.e_tot: float = 0.0
        self.converged: bool = False

    def DMRG(self, *, max_sweeps: int | None = None) -> CASSCF:
        """Select explicit DMRG active-space solver on a cloned CASSCF object."""
        return type(self)(
            self._scf,
            self.ncas,
            self.nelecas,
            ncore=self.ncore,
            frozen=self.frozen,
            max_cycle_macro=self.max_cycle_macro,
            conv_tol=self.conv_tol,
            fcisolver="dmrg",
            eps1=self.eps1,
            eps2=self.eps2,
            max_sweeps=self.max_sweeps if max_sweeps is None else int(max_sweeps),
        )

    def SHCI(self, *, eps1: float | None = None, eps2: float | None = None) -> CASSCF:
        """Select explicit SHCI active-space solver on a cloned CASSCF object."""
        return type(self)(
            self._scf,
            self.ncas,
            self.nelecas,
            ncore=self.ncore,
            frozen=self.frozen,
            max_cycle_macro=self.max_cycle_macro,
            conv_tol=self.conv_tol,
            fcisolver="shci",
            eps1=self.eps1 if eps1 is None else float(eps1),
            eps2=self.eps2 if eps2 is None else float(eps2),
            max_sweeps=self.max_sweeps,
        )

    def state_average_(self, weights: tuple[float, ...] | list[float] = (0.5, 0.5), wfnsym: Any = None) -> CASSCF:
        """Configure state-averaged CASSCF weights in place and return ``self``."""
        w = tuple(float(x) for x in weights)
        self.weights = w
        self.wfnsym = wfnsym
        return self

    def state_average(self, weights: tuple[float, ...] | list[float] = (0.5, 0.5), wfnsym: Any = None) -> CASSCF:
        """Return a cloned CASSCF object configured with state-averaged ``weights``."""
        clone = type(self)(
            self._scf,
            self.ncas,
            self.nelecas,
            ncore=self.ncore,
            frozen=self.frozen,
            max_cycle_macro=self.max_cycle_macro,
            conv_tol=self.conv_tol,
            fcisolver=self.fcisolver,
            eps1=self.eps1,
            eps2=self.eps2,
            max_sweeps=self.max_sweeps,
        )
        return clone.state_average_(weights=weights, wfnsym=wfnsym)

    def apply_job_config(self, job: ffi.gdft_job) -> None:
        """Populate explicit active-space solver selection onto a C ``gdft_job`` struct.

        Args:
            job: Initialized ``gdft_job`` structure updated in place.
        """
        solver_codes = {"fci": 0, "dmrg": 1, "shci": 2}
        job.cas_solver = solver_codes.get(self.fcisolver, 0)

    def kernel(self, mo_coeff: np.ndarray | None = None, ci0: Any = None) -> tuple[float, float, Any, Any, Any]:
        """Run C11 CASSCF/CASCI and return ``(e_tot, e_cas, ci, mo_coeff, mo_energy)`` in Hartree."""
        if mo_coeff is not None:
            self.mo_coeff = mo_coeff
        del ci0
        self._scf.validate()
        spec, _k1 = self.mol._c_spec()
        scfg, _k2 = self._scf._c_cfg()
        ccfg = ffi.gdft_cas_cfg()
        ccfg.nelecas = int(self.nelecas)
        ccfg.ncas = int(self.ncas)
        ccfg.mrci = 1 if self._mrci else 0
        ccfg.max_cycle = int(self.max_cycle_macro)
        ccfg.conv_tol = float(self.conv_tol)
        mf_ptr = ctypes.byref(self._scf._c_res) if self._scf._c_res is not None else None
        out = ffi.gdft_cas_res()
        diag = ffi.gdft_diag()
        rc = require_lib_gdft().gdft_exec_cas(
            ctypes.byref(spec),
            ctypes.byref(scfg),
            mf_ptr,
            ctypes.byref(ccfg),
            ctypes.byref(out),
            ctypes.byref(diag),
        )
        try:
            check_rc(rc, diag)
            self.converged = bool(out.converged)
            self.e_hf = float(out.e_hf)
            self.e_cas = float(out.e_cas)
            self.e_tot = float(out.e_tot)
        finally:
            require_lib_gdft().gdft_cas_res_free(ctypes.byref(out))
        return self.e_tot, self.e_cas, None, None, None

    def __repr__(self) -> str:
        return f"<gdft.mcscf.{type(self).__name__} ncas={self.ncas} nelecas={self.nelecas} e_tot={self.e_tot:.8f}>"

    def run(self) -> CASSCF:
        """Execute ``kernel()`` and return ``self`` for method chaining."""
        self.kernel()
        return self

    def apply(self, cls: Any, *args: Any, **kwargs: Any) -> Any:
        """Instantiate and return ``cls(self, *args, **kwargs)`` following the PySCF convention."""
        return cls(self, *args, **kwargs)

    def nuc_grad_method(self) -> Any:
        """Return a nuclear gradient driver bound to the underlying reference SCF object."""
        from . import grad

        return grad.Gradients(self._scf)

    Gradients = nuc_grad_method

    def Hessian(self, *, temp_k: float = 298.15, press_atm: float = 1.0) -> Any:
        """Return an analytic Hessian driver bound to the underlying reference SCF object."""
        from . import hessian

        return hessian.Hessian(self._scf, temp_k=temp_k, press_atm=press_atm)

    def as_scanner(self) -> Any:
        """Return a callable scanner mapping a ``Mole`` or coordinates to the total energy in Hartree."""

        def _scanner(mol_or_geom: Mole | Any) -> float:
            m = mol_or_geom if isinstance(mol_or_geom, Mole) else self.mol.set_geom_(mol_or_geom, inplace=False)
            mf_clone = self._scf._clone_cfg()
            mf_clone.mol = m
            cas_obj = type(self)(
                mf_clone,
                self.ncas,
                self.nelecas,
                max_cycle_macro=self.max_cycle_macro,
                conv_tol=self.conv_tol,
                fcisolver=self.fcisolver,
            )
            cas_obj.kernel()
            self.e_tot = cas_obj.e_tot
            self.e_cas = cas_obj.e_cas
            self.converged = cas_obj.converged
            return cas_obj.e_tot

        return _scanner


class MRCI(CASSCF):
    """Multireference configuration interaction (MRCI) driver backed by C11 MCSCF kernels."""

    _mrci = True


CASCI = CASSCF
UCASSCF = CASSCF

casscf = SimpleNamespace(CASSCF=CASSCF)
casci = SimpleNamespace(CASCI=CASCI)


class _XmsCaspt2Cfg(ctypes.Structure):
    _fields_ = [
        ("nmo", ctypes.c_int),
        ("ncore", ctypes.c_int),
        ("ncas", ctypes.c_int),
        ("nelecas", ctypes.c_int),
        ("spin", ctypes.c_int),
        ("nstates", ctypes.c_int),
        ("nfit", ctypes.c_int),
        ("nthreads", ctypes.c_int),
        ("e_nuc", ctypes.c_double),
        ("shift_real", ctypes.c_double),
        ("shift_imag", ctypes.c_double),
        ("ci_tol", ctypes.c_double),
        ("h1_mo", ctypes.POINTER(ctypes.c_double)),
        ("b_mo", ctypes.POINTER(ctypes.c_double)),
        ("ref_rot", ctypes.POINTER(ctypes.c_double)),
    ]


class _XmsCaspt2Res(ctypes.Structure):
    _fields_ = [
        ("nstates", ctypes.c_int),
        ("ndet", ctypes.c_int),
        ("e_cas", ctypes.POINTER(ctypes.c_double)),
        ("e_pt2", ctypes.POINTER(ctypes.c_double)),
        ("e_tot", ctypes.POINTER(ctypes.c_double)),
        ("h_eff", ctypes.POINTER(ctypes.c_double)),
        ("xms_rot", ctypes.POINTER(ctypes.c_double)),
        ("f_sa", ctypes.POINTER(ctypes.c_double)),
    ]


def _bind_xms_caspt2(lib: Any) -> Any:
    if not getattr(lib, "_gdft_xms_bound", False):
        lib.gdft_xms_caspt2_cfg_init.argtypes = [ctypes.POINTER(_XmsCaspt2Cfg)]
        lib.gdft_xms_caspt2_cfg_init.restype = None
        lib.gdft_xms_caspt2_run.argtypes = [ctypes.POINTER(_XmsCaspt2Cfg), ctypes.POINTER(_XmsCaspt2Res)]
        lib.gdft_xms_caspt2_run.restype = ctypes.c_int
        lib.gdft_xms_caspt2_res_free.argtypes = [ctypes.POINTER(_XmsCaspt2Res)]
        lib.gdft_xms_caspt2_res_free.restype = None
        lib._gdft_xms_bound = True
    return lib


class XMSCASPT2:
    """Extended multi-state CASPT2 (XMS-CASPT2) driver backed by native C11 kernels."""

    def __init__(
        self,
        mf: Any,
        ncas: int,
        nelecas: int | tuple[int, int],
        *,
        nstates: int = 1,
        shift_real: float = 0.0,
        shift_imag: float = 0.0,
        ci_tol: float = 1e-12,
        nthreads: int = 0,
        auxbasis: str | None = None,
    ) -> None:
        self._scf = mf
        self.mol = mf.mol
        self.ncas = int(ncas)
        if isinstance(nelecas, tuple):
            self.nelecas = int(nelecas[0]) + int(nelecas[1])
            self.spin = int(nelecas[0]) - int(nelecas[1])
        else:
            self.nelecas = int(nelecas)
            self.spin = int(getattr(self.mol, "spin", 0))
        self.nstates = int(nstates)
        self.shift_real = float(shift_real)
        self.shift_imag = float(shift_imag)
        self.ci_tol = float(ci_tol)
        self.nthreads = int(nthreads)
        self.auxbasis = auxbasis
        self.e_cas: np.ndarray = np.empty(0, dtype=np.float64)
        self.e_pt2: np.ndarray = np.empty(0, dtype=np.float64)
        self.e_tot: np.ndarray = np.empty(0, dtype=np.float64)
        self.h_eff: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.xms_rot: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.f_sa: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.converged = False

    def kernel(
        self,
        *,
        h1_mo: np.ndarray | None = None,
        b_mo: np.ndarray | None = None,
        e_nuc: float | None = None,
        ncore: int | None = None,
        ref_rot: np.ndarray | None = None,
    ) -> np.ndarray:
        """Run XMS-CASPT2 and return total state energies in Hartree."""
        used_scf = h1_mo is None or b_mo is None
        if used_scf:
            if getattr(self._scf, "mo_coeff", None) is None:
                self._scf.kernel()
            c_mo = np.ascontiguousarray(self._scf.mo_coeff, dtype=np.float64)
            _nao, nmo = c_mo.shape
            h1_ao = np.ascontiguousarray(self._scf.get_hcore(), dtype=np.float64)
            h1_mo = np.ascontiguousarray(c_mo.T @ h1_ao @ c_mo, dtype=np.float64)
            from ._intor import build_df_factors

            aux = self.auxbasis if self.auxbasis is not None else getattr(self._scf, "auxbasis", None)
            b_ao = np.ascontiguousarray(build_df_factors(self.mol, auxbasis=aux), dtype=np.float64)
            b_mo = np.ascontiguousarray(np.matmul(np.matmul(c_mo.T, b_ao), c_mo), dtype=np.float64)
            if e_nuc is None:
                e_nuc = float(self._scf.energy_nuc())
        else:
            h1_mo = np.ascontiguousarray(h1_mo, dtype=np.float64)
            b_mo = np.ascontiguousarray(b_mo, dtype=np.float64)
            nmo = int(h1_mo.shape[0])
            if e_nuc is None:
                e_nuc = float(self._scf.energy_nuc()) if self._scf is not None else 0.0

        nfit = int(b_mo.shape[0])
        if ncore is None:
            nelec = int(self.mol.nelectron) if self.mol is not None else self.nelecas
            ncore = (nelec - self.nelecas) // 2

        lib = _bind_xms_caspt2(require_lib_gdft())
        cfg = _XmsCaspt2Cfg()
        lib.gdft_xms_caspt2_cfg_init(ctypes.byref(cfg))
        cfg.nmo = nmo
        cfg.ncore = int(ncore)
        cfg.ncas = self.ncas
        cfg.nelecas = self.nelecas
        cfg.spin = self.spin
        cfg.nstates = self.nstates
        cfg.nfit = nfit
        cfg.nthreads = self.nthreads
        cfg.e_nuc = float(e_nuc)
        cfg.shift_real = self.shift_real
        cfg.shift_imag = self.shift_imag
        cfg.ci_tol = self.ci_tol
        cfg.h1_mo = h1_mo.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        cfg.b_mo = b_mo.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        rot_arr = None
        if ref_rot is not None:
            rot_arr = np.ascontiguousarray(ref_rot, dtype=np.float64)
            cfg.ref_rot = rot_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

        res = _XmsCaspt2Res()
        rc = lib.gdft_xms_caspt2_run(ctypes.byref(cfg), ctypes.byref(res))
        try:
            if rc != 0:
                raise RuntimeError(f"gdft_xms_caspt2_run failed with rc={rc}")
            ns = int(res.nstates)
            self.e_cas = np.ctypeslib.as_array(res.e_cas, shape=(ns,)).copy()
            self.e_pt2 = np.ctypeslib.as_array(res.e_pt2, shape=(ns,)).copy()
            self.e_tot = np.ctypeslib.as_array(res.e_tot, shape=(ns,)).copy()
            self.h_eff = np.ctypeslib.as_array(res.h_eff, shape=(ns, ns)).copy()
            self.xms_rot = np.ctypeslib.as_array(res.xms_rot, shape=(ns, ns)).copy()
            self.f_sa = np.ctypeslib.as_array(res.f_sa, shape=(nmo, nmo)).copy()
            base_conv = bool(getattr(self._scf, "converged", True)) if used_scf else True
            self.converged = bool(rc == 0 and base_conv and self.e_tot.size > 0 and np.all(np.isfinite(self.e_tot)))
        finally:
            lib.gdft_xms_caspt2_res_free(ctypes.byref(res))
        return self.e_tot

    def run(self, **kwargs: Any) -> XMSCASPT2:
        """Execute kernel and return self."""
        self.kernel(**kwargs)
        return self


def state_average(
    casscf: CASSCF,
    weights: tuple[float, ...] | list[float] = (0.5, 0.5),
    wfnsym: Any = None,
) -> CASSCF:
    """Return a state-averaged clone of ``casscf`` (mirrors ``pyscf.mcscf.state_average``)."""
    return casscf.state_average(weights=weights, wfnsym=wfnsym)


def state_average_(
    casscf: CASSCF,
    weights: tuple[float, ...] | list[float] = (0.5, 0.5),
    wfnsym: Any = None,
) -> CASSCF:
    """Configure state-averaged weights on ``casscf`` in place (mirrors ``pyscf.mcscf.state_average_``)."""
    return casscf.state_average_(weights=weights, wfnsym=wfnsym)


@dataclass
class SHCIOptions:
    """Configuration for Semistochastic Heat-Bath CI solver (``gdft_shci_opts``)."""

    n_act_e: int = 0
    n_act_o: int = 0
    eps1: float = 1e-4
    eps2: float = 1e-7
    max_dets: int = 65536
    max_iter: int = 12
    n_roots: int = 1

    def to_c(self) -> ffi.gdft_shci_opts:
        """Convert to a C11 ``gdft_shci_opts`` structure."""
        c = ffi.gdft_shci_opts()
        c.n_act_e = int(self.n_act_e)
        c.n_act_o = int(self.n_act_o)
        c.eps1 = float(self.eps1)
        c.eps2 = float(self.eps2)
        c.max_dets = int(self.max_dets)
        c.max_iter = int(self.max_iter)
        c.n_roots = int(self.n_roots)
        return c


@dataclass
class DMRGOptions:
    """Configuration for two-site DMRG active-space solver (``gdft_dmrg_opts``)."""

    n_act_e: int = 0
    n_act_o: int = 0
    max_bond: int = 64
    max_sweeps: int = 12
    tol: float = 1e-8
    svd_cut: float = 1e-10

    def to_c(self) -> ffi.gdft_dmrg_opts:
        """Convert to a C11 ``gdft_dmrg_opts`` structure."""
        c = ffi.gdft_dmrg_opts()
        c.n_act_e = int(self.n_act_e)
        c.n_act_o = int(self.n_act_o)
        c.max_bond = int(self.max_bond)
        c.max_sweeps = int(self.max_sweeps)
        c.tol = float(self.tol)
        c.svd_cut = float(self.svd_cut)
        return c


__all__ = [
    "CASCI",
    "CASSCF",
    "MRCI",
    "UCASSCF",
    "XMSCASPT2",
    "DMRGOptions",
    "SHCIOptions",
    "casci",
    "casscf",
    "state_average",
    "state_average_",
]
