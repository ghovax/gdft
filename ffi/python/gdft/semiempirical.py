"""Semiempirical NDDO methods (PM7 backed by compiled C11 kernels; strict fail-loud for unparameterized NDDO)."""

from __future__ import annotations

import ctypes
import re
from typing import Any, ClassVar

import numpy as np

from . import _ffi as ffi
from ._bridge import ANG_PER_BOHR, DEBYE_PER_AU, HARTREE_TO_EV, require_lib_gdft
from ._intor import get_blas_ptr
from .errors import GDFTError, GDFTValidationError
from .g16 import eval_mem
from .gto import Mole

_RE_SCF = re.compile(r"SCF Done:\s+E\([^)]+\)\s*=\s*([+-]?\d+\.\d+(?:[Ee][+-]?\d+)?)")
_RE_DIP = re.compile(r"X=\s*([+-]?\d+\.\d+)\s+Y=\s*([+-]?\d+\.\d+)\s+Z=\s*([+-]?\d+\.\d+)\s+Tot=")
_RE_FRC_HDR = "Forces (Hartrees/Bohr)"


class _PM7Gradients:
    """Analytic nuclear gradients for PM7 via in-memory C11 libgdft_g16."""

    def __init__(self, base: PM7) -> None:
        self.base = base
        self.mol = base.mol
        self.de: np.ndarray | None = None

    def __repr__(self) -> str:
        return f"<gdft.semiempirical._PM7Gradients natm={self.mol.natm}>"

    def kernel(self) -> np.ndarray:
        log = eval_mem(self.base._build_gjf("Force"))
        idx = log.find(_RE_FRC_HDR)
        if idx < 0:
            raise GDFTError("PM7 gradient block missing from C11 output", code=ffi.GDFT_ERR_RUNTIME)
        lines = log[idx:].splitlines()
        forces = np.zeros((self.mol.natm, 3), dtype=np.float64)
        found = 0
        for line in lines[3:]:
            parts = line.split()
            if len(parts) == 5 and parts[0].isdigit() and parts[1].isdigit():
                atom_idx = int(parts[0]) - 1
                if 0 <= atom_idx < self.mol.natm:
                    # Gaussian prints Force = -dE/dR; gradient dE/dR = -Force
                    forces[atom_idx, 0] = -float(parts[2])
                    forces[atom_idx, 1] = -float(parts[3])
                    forces[atom_idx, 2] = -float(parts[4])
                    found += 1
            elif found >= self.mol.natm:
                break
        if found != self.mol.natm:
            raise GDFTError(f"parsed {found}/{self.mol.natm} PM7 gradient rows", code=ffi.GDFT_ERR_RUNTIME)
        self.de = forces
        return self.de

    def run(self) -> _PM7Gradients:
        self.kernel()
        return self


class PM7:
    """Stewart PM7 semiempirical method backed by compiled C11 NDDO kernels (strictly in-memory)."""

    _method_name = "PM7"

    def __init__(self, mol: Mole, *, nthreads: int = 0) -> None:
        if not isinstance(mol, Mole):
            raise GDFTValidationError("mol must be a gdft.gto.Mole instance", code=ffi.GDFT_ERR_NULL, field="mol")
        mol._ensure_built()
        self.mol = mol
        self.nthreads = int(nthreads)
        self.converged: bool = False
        self.e_tot: float = 0.0
        self._dip_debye: np.ndarray | None = None
        self.log: str = ""

    def __repr__(self) -> str:
        return f"<gdft.semiempirical.{self._method_name} natm={self.mol.natm} converged={self.converged} e_tot={self.e_tot:.8f}>"

    def _build_gjf(self, job_kw: str = "SP") -> str:
        prefix = "U" if self.mol.spin != 0 else ""
        coords = self.mol.atom_coords(unit="Angstrom")
        geom_lines = [
            f"{self.mol.atom_symbol(i)} {coords[i, 0]:.10f} {coords[i, 1]:.10f} {coords[i, 2]:.10f}"
            for i in range(self.mol.natm)
        ]
        head = f"%nprocshared={self.nthreads}\n" if self.nthreads > 0 else ""
        return (
            f"{head}#P {prefix}{self._method_name} {job_kw} NoSymm\n\n"
            f"gdft {self._method_name}\n\n"
            f"{self.mol.charge} {self.mol.spin + 1}\n" + "\n".join(geom_lines) + "\n\n"
        )

    def kernel(self) -> float:
        """Run C11 PM7 SCF strictly in memory and return total energy in Hartree."""
        log = eval_mem(self._build_gjf("SP"))
        self.log = log
        m_e = _RE_SCF.search(log)
        if not m_e:
            raise GDFTError("PM7 SCF energy not found in C11 output", code=ffi.GDFT_ERR_RUNTIME)
        self.e_tot = float(m_e.group(1))
        self.converged = True
        m_d = _RE_DIP.search(log)
        if m_d:
            self._dip_debye = np.array(
                [float(m_d.group(1)), float(m_d.group(2)), float(m_d.group(3))], dtype=np.float64
            )
        else:
            unwrapped = log.replace("\n ", "")
            m_arc = re.search(r"Dipole=([+-]?\d[^,\\\s]*),([+-]?\d[^,\\\s]*),([+-]?\d[^,\\\s]*)", unwrapped)
            if m_arc:
                self._dip_debye = (
                    np.array([float(m_arc.group(1)), float(m_arc.group(2)), float(m_arc.group(3))], dtype=np.float64)
                    * DEBYE_PER_AU
                )
            else:
                self._dip_debye = np.zeros(3, dtype=np.float64)
        return self.e_tot

    def run(self) -> PM7:
        self.kernel()
        return self

    def energy_tot(self) -> float:
        return self.e_tot

    def dip_moment(self, unit: str = "Debye") -> np.ndarray:
        if self._dip_debye is None:
            raise GDFTValidationError("PM7 has not been run yet", code=ffi.GDFT_ERR_STATE, field="pm7")
        u = unit.strip().lower()
        if u in ("debye", "d"):
            return self._dip_debye.copy()
        if u in ("au", "a.u."):
            return self._dip_debye / DEBYE_PER_AU
        raise GDFTValidationError(f"unknown dipole unit '{unit}'", code=ffi.GDFT_ERR_PARAM, field="unit")

    def nuc_grad_method(self) -> _PM7Gradients:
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
    _method_name = "PM6"


class AM1(_UnsupportedNDDO):
    _method_name = "AM1"


class MNDO(_UnsupportedNDDO):
    _method_name = "MNDO"


class _XtbCfg(ctypes.Structure):
    _fields_ = [
        ("charge", ctypes.c_int),
        ("spin", ctypes.c_int),
        ("max_iter", ctypes.c_int),
        ("nthreads", ctypes.c_int),
        ("etol", ctypes.c_double),
        ("qtol", ctypes.c_double),
        ("temp_k", ctypes.c_double),
    ]


class _XtbRes(ctypes.Structure):
    _fields_ = [
        ("e_tot", ctypes.c_double),
        ("e_h0", ctypes.c_double),
        ("e_scc", ctypes.c_double),
        ("e_rep", ctypes.c_double),
        ("e_disp", ctypes.c_double),
        ("dipole", ctypes.c_double * 3),
        ("iters", ctypes.c_int),
        ("converged", ctypes.c_int),
        ("nao", ctypes.c_int),
    ]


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
        self.base._run_c(need_grad=True)
        assert self.base._grad is not None
        self.de = self.base._grad.copy()
        return self.de

    def run(self) -> _GFN2XTBGradients:
        self.kernel()
        return self


class GFN2XTB:
    """Native C11 float64 GFN2-xTB single-point and analytic gradient driver."""

    _method_name = "GFN2-xTB"

    def __init__(
        self,
        mol: Mole,
        *,
        max_iter: int = 120,
        etol: float = 1e-11,
        qtol: float = 1e-10,
        temp_k: float = 0.0,
        nthreads: int = 1,
    ) -> None:
        if not isinstance(mol, Mole):
            raise GDFTValidationError("mol must be a gdft.gto.Mole instance", code=ffi.GDFT_ERR_NULL, field="mol")
        mol._ensure_built()
        self.mol = mol
        self.max_iter = int(max_iter)
        self.etol = float(etol)
        self.qtol = float(qtol)
        self.temp_k = float(temp_k)
        self.nthreads = int(nthreads)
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
            nthreads=self.nthreads,
            etol=self.etol,
            qtol=self.qtol,
            temp_k=self.temp_k,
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

    def as_ase_calculator(self) -> GFN2XTBCalculator:
        """Wrap this GFN2-xTB configuration as an ASE ``Calculator``."""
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


try:
    from ase.calculators.calculator import Calculator as _ASECalculator
    from ase.calculators.calculator import all_changes as _ase_all_changes
except ImportError:  # pragma: no cover

    class _ASECalculator:  # type: ignore[no-redef]
        implemented_properties: ClassVar[list[str]] = []

        def __init__(self, **kwargs: Any) -> None:
            self.results: dict[str, Any] = {}
            self.parameters: dict[str, Any] = kwargs

        def calculate(self, atoms: Any = None, properties: list[str] | None = None, system_changes: Any = None) -> None:
            self.atoms = atoms

    _ase_all_changes = ["positions", "numbers", "cell", "pbc", "initial_charges", "initial_magmoms"]


class GFN2XTBCalculator(_ASECalculator):
    """ASE Calculator for native C11 GFN2-xTB (energy in eV, forces in eV/Angstrom)."""

    implemented_properties: ClassVar[list[str]] = ["energy", "forces", "dipole", "charges"]

    def __init__(
        self,
        *,
        charge: int = 0,
        spin: int = 0,
        max_iter: int = 120,
        etol: float = 1e-11,
        qtol: float = 1e-10,
        temp_k: float = 0.0,
        nthreads: int = 1,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            charge=charge,
            spin=spin,
            max_iter=max_iter,
            etol=etol,
            qtol=qtol,
            temp_k=temp_k,
            nthreads=nthreads,
            **kwargs,
        )

    def calculate(
        self,
        atoms: Any = None,
        properties: list[str] | None = None,
        system_changes: Any = _ase_all_changes,
    ) -> None:
        """Evaluate GFN2-xTB energy (eV), forces (eV/Ang), dipole (e*Ang), and charges for ASE ``atoms``."""
        super().calculate(atoms, properties or ["energy"], system_changes)
        props = set(properties or ["energy"])
        syms = atoms.get_chemical_symbols()
        pos = atoms.get_positions()
        p = self.parameters
        mol = Mole(
            atom=[(s, tuple(r)) for s, r in zip(syms, pos, strict=True)],
            basis="sto-3g",
            charge=int(p["charge"]),
            spin=int(p["spin"]),
            unit="Angstrom",
        ).build()
        xtb = GFN2XTB(
            mol,
            max_iter=int(p["max_iter"]),
            etol=float(p["etol"]),
            qtol=float(p["qtol"]),
            temp_k=float(p["temp_k"]),
            nthreads=int(p["nthreads"]),
        )
        need_forces = "forces" in props
        xtb._run_c(need_grad=need_forces)
        self.results["energy"] = float(xtb.e_tot) * HARTREE_TO_EV
        self.results["charges"] = xtb.mulliken_charges()
        self.results["dipole"] = xtb.dip_moment(unit="AU") * ANG_PER_BOHR
        if need_forces and xtb._grad is not None:
            self.results["forces"] = -xtb._grad * (HARTREE_TO_EV / ANG_PER_BOHR)


__all__ = ["AM1", "GFN2XTB", "MNDO", "PM6", "PM7", "XTB", "GFN2XTBCalculator"]
