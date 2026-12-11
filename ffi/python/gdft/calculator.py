r"""ASE Calculator interface backed by libgdft C11 kernels.

Internal ``libgdft`` calculations run in atomic units and are converted at the ASE boundary to eV, :math:`\mathrm{eV}/\text{\AA}`, :math:`\mathrm{eV}/\text{\AA}^3`, and :math:`e\,\text{\AA}`.
"""

from __future__ import annotations

import contextlib
import ctypes
from typing import Any, ClassVar

import numpy as np
from ase.calculators.calculator import Calculator, all_changes

from . import _ffi as ffi
from ._bridge import require_lib_gdft
from ._units import AU_DEBYE as DEBYE_PER_AU
from ._units import BOHR as ANG_PER_BOHR
from ._units import HARTREE_EV as HARTREE_TO_EV
from .dft import RKS, UKS
from .errors import GDFTError
from .gto import Mole
from .scf import RHF, UHF, _resolve_nthreads, _SCFBase

_STRESS_AU_TO_EV_ANG3 = HARTREE_TO_EV / (ANG_PER_BOHR**3)

_LIBC_FREE = ctypes.CDLL(None).free
_LIBC_FREE.argtypes = [ctypes.c_void_p]
_LIBC_FREE.restype = None


class GDFTCalculator(Calculator):
    r"""ASE Calculator for libgdft molecular and periodic plane-wave DFT (energy in eV, forces in :math:`\mathrm{eV}/\text{\AA}`, stress in :math:`\mathrm{eV}/\text{\AA}^3`, dipole in :math:`e\,\text{\AA}`)."""

    implemented_properties: ClassVar[list[str]] = ["energy", "forces", "stress", "dipole", "charges"]

    def __init__(
        self,
        *,
        xc: str | None = "b3lyp",
        basis: str = "def2-svp",
        charge: int = 0,
        spin: int = 0,
        nthreads: int = 4,
        solvent: str | None = None,
        solv_model: str = "IEFPCM",
        dispersion: str | None = None,
        ecut: float = 10.0,
        kpts: tuple[int, int, int] = (1, 1, 1),
        smear: str = "fd",
        sigma: float = 1.0e-3,
        upf: Any = None,
        z_val: Any = None,
        r_loc: Any = None,
        c_loc: Any = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            xc=xc,
            basis=basis,
            charge=charge,
            spin=spin,
            nthreads=nthreads,
            solvent=solvent,
            solv_model=solv_model,
            dispersion=dispersion,
            ecut=ecut,
            kpts=kpts,
            smear=smear,
            sigma=sigma,
            upf=upf,
            z_val=z_val,
            r_loc=r_loc,
            c_loc=c_loc,
            **kwargs,
        )
        self._scf_state: ffi.gdft_scf_state | None = None
        self._scf_state_key: tuple[Any, ...] | None = None

    def _scf_state_clear(self) -> None:
        st = getattr(self, "_scf_state", None)
        if st is not None and st.dm:
            _LIBC_FREE(ctypes.cast(st.dm, ctypes.c_void_p))
            st.dm = None
            st.size = 0
            st.mode = 0
        self._scf_state = None
        self._scf_state_key = None

    def __del__(self) -> None:
        with contextlib.suppress(AttributeError, TypeError):
            self._scf_state_clear()

    def _build_mf(self, atoms: Any) -> _SCFBase:
        syms = atoms.get_chemical_symbols()
        pos = atoms.get_positions()
        atom_spec = [(s, tuple(p)) for s, p in zip(syms, pos, strict=True)]
        p = self.parameters
        mol = Mole(
            atom=atom_spec,
            basis=p["basis"],
            charge=int(p["charge"]),
            spin=int(p["spin"]),
            unit="Angstrom",
        ).build()
        xc = p.get("xc")
        if xc is None or str(xc).strip().lower() == "hf":
            mf: _SCFBase = (
                RHF(mol, nthreads=int(p["nthreads"])) if mol.spin == 0 else UHF(mol, nthreads=int(p["nthreads"]))
            )
        else:
            mf = (
                RKS(mol, xc=str(xc), nthreads=int(p["nthreads"]))
                if mol.spin == 0
                else UKS(mol, xc=str(xc), nthreads=int(p["nthreads"]))
            )
        if p.get("solvent"):
            mf = mf.PCM(solvent=str(p["solvent"]), method=str(p.get("solv_model", "iefpcm")))
        if p.get("dispersion"):
            mf = mf.dispersion(str(p["dispersion"]))
        return mf

    def _calculate_periodic(self, atoms: Any, props: set[str]) -> None:
        from .pbc.pw import PWDFT

        p = self.parameters
        cell_bohr = np.asarray(atoms.cell.array, dtype=np.float64) / ANG_PER_BOHR
        pos_bohr = np.asarray(atoms.get_positions(), dtype=np.float64) / ANG_PER_BOHR
        syms = atoms.get_chemical_symbols()
        pw_atoms = [(s, (float(xyz[0]), float(xyz[1]), float(xyz[2]))) for s, xyz in zip(syms, pos_bohr, strict=True)]
        xc_str = str(p.get("xc") or "lda").strip().lower()
        kpts_raw = p.get("kpts", (1, 1, 1))
        nk = (int(kpts_raw[0]), int(kpts_raw[1]), int(kpts_raw[2]))
        need_forces = "forces" in props
        need_stress = "stress" in props
        pw = PWDFT(
            cell_bohr,
            pw_atoms,
            ecut=float(p.get("ecut", 10.0)),
            xc=xc_str,
            smear=str(p.get("smear", "fd")),
            sigma=float(p.get("sigma", 1.0e-3)),
            nk=nk,
            z_val=p.get("z_val"),
            r_loc=p.get("r_loc"),
            c_loc=p.get("c_loc"),
            upf=p.get("upf"),
            calc_force=need_forces,
            calc_stress=need_stress,
            nthreads=_resolve_nthreads(int(p.get("nthreads", 4))),
        )
        pw.kernel(calc_force=need_forces, calc_stress=need_stress)
        self.results["energy"] = float(pw.e_free) * HARTREE_TO_EV
        if need_forces and pw.forces is not None:
            self.results["forces"] = pw.forces * (HARTREE_TO_EV / ANG_PER_BOHR)
        if need_stress and pw.stress_tensor is not None:
            s = pw.stress_tensor * _STRESS_AU_TO_EV_ANG3
            self.results["stress"] = np.array(
                [s[0, 0], s[1, 1], s[2, 2], s[1, 2], s[0, 2], s[0, 1]],
                dtype=np.float64,
            )

    def calculate(
        self, atoms: Any = None, properties: list[str] | None = None, system_changes: Any = all_changes
    ) -> None:
        r"""Evaluate energy (eV), forces (:math:`\mathrm{eV}/\text{\AA}`), stress (:math:`\mathrm{eV}/\text{\AA}^3`), dipole (:math:`e\,\text{\AA}`), and charges for ASE ``atoms``."""
        super().calculate(atoms, properties or ["energy"], system_changes)
        props = set(properties or ["energy"])
        if hasattr(self.atoms, "pbc") and bool(np.any(self.atoms.pbc)):
            self._calculate_periodic(self.atoms, props)
            return
        from .ad import _c_job_mf

        mf = self._build_mf(self.atoms)
        p = self.parameters
        scf_state_key = (
            tuple(self.atoms.get_chemical_symbols()),
            str(p["basis"]),
            str(p.get("xc")),
            int(p["charge"]),
            int(p["spin"]),
            str(p.get("solvent")),
            str(p.get("solv_model", "iefpcm")),
            str(p.get("dispersion")),
        )
        if self._scf_state is None or self._scf_state_key != scf_state_key:
            self._scf_state_clear()
            self._scf_state = ffi.gdft_scf_state()
            self._scf_state_key = scf_state_key

        mf.validate()
        lib = require_lib_gdft()
        nth = max(_resolve_nthreads(int(p["nthreads"])), 1)
        job, _inp, func, _buf = _c_job_mf(mf, nthreads=nth)
        try:
            natm = mf.mol.natm
            ncap = max(4096, int(mf.mol.nao_nr()))
            eps = np.zeros(ncap, dtype=np.float64)
            irr = np.zeros(ncap, dtype=np.int32)
            cond = np.zeros((natm, natm), dtype=np.float64)
            eps_b = np.zeros(ncap, dtype=np.float64)
            irr_b = np.zeros(ncap, dtype=np.int32)
            spin = np.zeros((natm, natm), dtype=np.float64)
            prop = ffi.gdft_prop()
            prop.cap = ncap
            prop.eps = eps.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            prop.irr = irr.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
            prop.cond = cond.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            prop.eps_b = eps_b.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            prop.irr_b = irr_b.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
            prop.spin = spin.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

            res = ffi.gdft_res()
            res.prop = ctypes.pointer(prop)
            need_forces = "forces" in props
            grad_au = np.zeros((natm, 3), dtype=np.float64) if need_forces else None
            if grad_au is not None:
                res.grad = grad_au.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            work = ffi.GDFT_FORCE if need_forces else ffi.GDFT_SP
            rc = lib.gdft_job_run(
                ctypes.byref(job), ctypes.c_int(work), ctypes.byref(self._scf_state), ctypes.byref(res)
            )
            if rc != 0:
                raise GDFTError(f"GDFTCalculator single-pass evaluation failed (rc={rc})")

            self.results["energy"] = float(res.energy) * HARTREE_TO_EV
            self.results["dipole"] = np.array([prop.mom[0], prop.mom[1], prop.mom[2]], dtype=np.float64) * ANG_PER_BOHR
            z_eff = np.array(
                [0.0 if gh else float(zi) for zi, gh in zip(mf.mol.atom_charges(), mf.mol._ghost, strict=True)],
                dtype=np.float64,
            )
            self.results["charges"] = z_eff - cond.sum(axis=1)
            if grad_au is not None:
                # Force = -dE/dR; convert Hartree/bohr to eV/Angstrom
                self.results["forces"] = -grad_au * (HARTREE_TO_EV / ANG_PER_BOHR)
        finally:
            lib.gdft_func_close(func)


class GFN2XTBCalculator(Calculator):
    r"""ASE Calculator backed by native C11 GFN2-xTB (energy in eV, forces in :math:`\mathrm{eV}/\text{\AA}`, dipole in :math:`e\,\text{\AA}`)."""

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
        nthreads: int = 0,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            charge=charge,
            spin=spin,
            max_iter=max_iter,
            etol=etol,
            qtol=qtol,
            temp_k=temp_k,
            nthreads=_resolve_nthreads(nthreads),
            **kwargs,
        )

    def calculate(
        self,
        atoms: Any = None,
        properties: list[str] | None = None,
        system_changes: Any = all_changes,
    ) -> None:
        r"""Evaluate GFN2-xTB energy (eV), forces (:math:`\mathrm{eV}/\text{\AA}`), dipole (:math:`e\,\text{\AA}`), and charges for ASE ``atoms``."""
        from .semiempirical import GFN2XTB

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
            nthreads=_resolve_nthreads(int(p["nthreads"])),
        )
        need_forces = "forces" in props
        xtb._run_c(need_grad=need_forces)
        self.results["energy"] = float(xtb.e_tot) * HARTREE_TO_EV
        self.results["charges"] = xtb.mulliken_charges()
        self.results["dipole"] = xtb.dip_moment(unit="AU") * ANG_PER_BOHR
        if need_forces and xtb._grad is not None:
            self.results["forces"] = -xtb._grad * (HARTREE_TO_EV / ANG_PER_BOHR)


__all__ = ["DEBYE_PER_AU", "GDFTCalculator", "GFN2XTBCalculator"]
