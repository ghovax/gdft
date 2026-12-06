"""ASE Calculator interface backed by libgdft C11 kernels."""

from __future__ import annotations

from typing import Any, ClassVar

from ._bridge import ANG_PER_BOHR, DEBYE_PER_AU, HARTREE_TO_EV
from .dft import RKS, UKS
from .gto import Mole
from .scf import RHF, UHF, _SCFBase

try:
    from ase.calculators.calculator import Calculator, all_changes
except ImportError:  # pragma: no cover - optional dependency

    class Calculator:  # type: ignore[no-redef]
        implemented_properties: ClassVar[list[str]] = []

        def __init__(self, **kwargs: Any) -> None:
            self.results: dict[str, Any] = {}
            self.parameters: dict[str, Any] = kwargs

        def calculate(self, atoms: Any = None, properties: list[str] | None = None, system_changes: Any = None) -> None:
            self.atoms = atoms

    all_changes = ["positions", "numbers", "cell", "pbc", "initial_charges", "initial_magmoms"]


class GDFTCalculator(Calculator):
    """ASE Calculator for libgdft (energy in eV, forces in eV/Angstrom, dipole in e*Angstrom)."""

    implemented_properties: ClassVar[list[str]] = ["energy", "forces", "dipole", "charges"]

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
            **kwargs,
        )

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
            mf = mf.PCM(solvent=str(p["solvent"]), method=str(p.get("solv_model", "IEFPCM")))
        if p.get("dispersion"):
            mf = mf.dispersion(str(p["dispersion"]))
        return mf

    def calculate(
        self, atoms: Any = None, properties: list[str] | None = None, system_changes: Any = all_changes
    ) -> None:
        super().calculate(atoms, properties or ["energy"], system_changes)
        props = set(properties or ["energy"])
        mf = self._build_mf(atoms)
        mf.kernel()
        self.results["energy"] = float(mf.e_tot) * HARTREE_TO_EV
        self.results["dipole"] = mf.dip_moment(unit="AU") * ANG_PER_BOHR
        _, chg = mf.mulliken_pop()
        self.results["charges"] = chg
        if "forces" in props:
            grad_au = mf.nuc_grad_method().kernel()
            # Force = -dE/dR; convert Hartree/bohr -> eV/Angstrom
            self.results["forces"] = -grad_au * (HARTREE_TO_EV / ANG_PER_BOHR)


__all__ = ["DEBYE_PER_AU", "GDFTCalculator"]

GdftCalculator = GDFTCalculator
