"""Biomolecular linear-scaling GFN2-xTB and subtractive QM/MM on a solvated peptide."""

from __future__ import annotations

import gdft
import numpy as np
import pint
from ase import Atoms
from gdft import dft, semiempirical, solvent

_UREG = pint.UnitRegistry()
_UREG.enable_contexts("energy", "spectroscopy", "boltzmann")

_PEPTIDE_CORE = [
    ("C", (0.00, 0.42, 0.00)),
    ("O", (0.00, 1.64, 0.00)),
    ("N", (1.15, -0.31, 0.00)),
    ("H", (-0.96, -0.13, 0.00)),
    ("H", (2.02, 0.19, 0.00)),
    ("H", (1.14, -1.32, 0.00)),
]

_SOLVENT_WATERS = [
    (0.00, 4.45, 0.00),
    (3.95, 0.85, 0.00),
    (2.35, -3.55, 0.00),
    (-3.25, 0.65, 0.00),
    (0.00, 0.50, 3.80),
    (0.00, 0.50, -3.80),
    (2.90, 2.95, 1.95),
    (-2.65, -2.55, 1.85),
]


def _build_cluster() -> list[tuple[str, tuple[float, float, float]]]:
    """Assemble the formamide peptide-bond core with an 8-water explicit solvent shell."""
    atoms = list(_PEPTIDE_CORE)
    for ox, oy, oz in _SOLVENT_WATERS:
        atoms.append(("O", (ox, oy, oz)))
        atoms.append(("H", (ox + 0.76, oy + 0.59, oz)))
        atoms.append(("H", (ox - 0.76, oy + 0.59, oz)))
    return atoms


def main() -> None:
    """Run GFN2-xTB on a 30-atom solvated peptide and evaluate subtractive QM/MM energy."""
    mol_full = gdft.M(atom=_build_cluster(), basis="sto-3g", unit="Angstrom")
    mol_qm = gdft.M(atom=_PEPTIDE_CORE, basis="dgdzvp2", unit="Angstrom")

    xtb_full = semiempirical.GFN2XTB(mol_full).run()
    xtb_core = semiempirical.GFN2XTB(mol_qm).run()
    assert xtb_full.converged and xtb_core.converged

    g_xtb = xtb_full.nuc_grad_method().kernel()
    charges = xtb_full.mulliken_charges()
    assert np.all(np.isfinite(g_xtb)) and np.all(np.isfinite(charges))

    qm_core = solvent.CPCM(dft.RKS(mol_qm, xc="pbe"), solvent="water").run()
    assert qm_core.converged

    e_qmmm = float(qm_core.e_tot) + float(xtb_full.e_tot) - float(xtb_core.e_tot)
    e_env_kcal = (
        ((float(xtb_full.e_tot - xtb_core.e_tot)) * _UREG.hartree)
        .to("kcal/mol")
        .magnitude
    )

    atoms_ase = Atoms(
        symbols=[mol_full.atom_symbol(i) for i in range(mol_full.natm)],
        positions=mol_full.atom_coords(unit="Angstrom"),
    )
    atoms_ase.calc = gdft.GFN2XTBCalculator()
    e_ase_ev = float(atoms_ase.get_potential_energy())
    assert np.isclose(
        e_ase_ev, ((xtb_full.e_tot) * _UREG.hartree).to("eV").magnitude, atol=1e-4
    )

    print(f"Biomolecular GFN2-xTB ({mol_full.natm} atoms)")
    print(f"  E(GFN2-xTB)   : {xtb_full.e_tot:.8f} Ha")
    print(f"  max |grad|    : {float(np.max(np.abs(g_xtb))):.6f} Ha/bohr")
    print(
        f"  charge range  : [{float(np.min(charges)):+.3f}, {float(np.max(charges)):+.3f}] e"
    )
    print("Subtractive QM/MM (CPCM pbe/def2-svp core + GFN2-xTB shell)")
    print(f"  E(QM core)    : {qm_core.e_tot:.8f} Ha")
    print(f"  E(QM/MM)      : {e_qmmm:.8f} Ha (env shift = {e_env_kcal:+.2f} kcal/mol)")
    print(f"  ASE GFN2-xTB  : {e_ase_ev:.6f} eV")


if __name__ == "__main__":
    main()
