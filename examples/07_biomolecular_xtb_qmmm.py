"""Linear-scaling GFN2-xTB and multiscale QM/MM on a solvated peptide-bond cluster."""

from __future__ import annotations

import gdft
import numpy as np
from gdft import dft, semiempirical, solvent, units

# Formamide peptide-bond model (6 atoms) surrounded by 8 explicit water molecules (30 atoms total)
_PEPTIDE_CORE = [
    ("C", (0.00, 0.42, 0.00)),
    ("O", (0.00, 1.64, 0.00)),
    ("H", (0.96, -0.10, 0.00)),
    ("N", (-1.14, -0.31, 0.00)),
    ("H", (-1.12, -1.32, 0.00)),
    ("H", (-2.02, 0.18, 0.00)),
]

_WATERS = [
    ("O", (0.25, 4.45, 0.15)),
    ("H", (0.12, 3.49, 0.08)),
    ("H", (1.18, 4.62, 0.30)),
    ("O", (-1.20, -4.15, 0.12)),
    ("H", (-1.75, -4.72, 0.65)),
    ("H", (-1.62, -4.35, -0.68)),
    ("O", (-4.45, 0.85, 0.25)),
    ("H", (-5.02, 0.12, -0.04)),
    ("H", (-4.92, 1.55, 0.68)),
    ("O", (0.20, 0.35, 3.45)),
    ("H", (0.85, 0.92, 3.88)),
    ("H", (-0.58, 0.88, 3.26)),
    ("O", (0.45, 0.25, -3.50)),
    ("H", (1.22, 0.72, -3.85)),
    ("H", (-0.25, 0.86, -3.24)),
    ("O", (3.65, -0.65, 0.10)),
    ("H", (4.25, -1.05, 0.69)),
    ("H", (4.05, -0.78, -0.78)),
    ("O", (-3.15, 3.55, -0.45)),
    ("H", (-2.42, 3.12, -0.92)),
    ("H", (-3.88, 3.10, -0.88)),
    ("O", (2.85, 2.95, -0.35)),
    ("H", (3.42, 3.45, 0.24)),
    ("H", (2.15, 3.52, -0.65)),
]


def main() -> None:
    """Run GFN2-xTB on a solvated peptide cluster, CPCM solvation, and QM/MM embedding."""
    full_atoms = _PEPTIDE_CORE + _WATERS
    mol_full = gdft.M(atom=full_atoms, basis="sto-3g", unit="Angstrom")
    mol_qm = gdft.M(atom=_PEPTIDE_CORE, basis="def2-svp", unit="Angstrom")

    # 1. Linear-scaling native C11 GFN2-xTB energy, charges, dipole, and analytic gradient
    xtb_full = semiempirical.GFN2XTB(mol_full).run()
    g_xtb = xtb_full.nuc_grad_method().kernel()
    q_mull = xtb_full.mulliken_charges()
    dip_xtb = xtb_full.dip_moment(unit="Debye")
    assert (
        xtb_full.converged
        and np.isfinite(xtb_full.e_tot)
        and np.all(np.isfinite(g_xtb))
    )

    print(f"=== GFN2-xTB Solvated Peptide Cluster ({mol_full.natm} atoms) ===")
    print(f"Total energy   : {xtb_full.e_tot:.8f} Ha")
    print(f"RMS gradient   : {float(np.sqrt(np.mean(g_xtb**2))):.6f} Ha/bohr")
    print(f"Dipole moment  : {float(np.linalg.norm(dip_xtb)):.4f} Debye")
    print(f"Net charge sum : {float(np.sum(q_mull)):+.6f} e")

    # 2. Subtractive ONIOM-style QM/MM: pbe/def2-svp QM core in GFN2-xTB solvent shell
    xtb_qm = semiempirical.GFN2XTB(mol_qm).run()
    mf_qm = dft.RKS(mol_qm, xc="pbe").run()
    assert xtb_qm.converged and mf_qm.converged
    e_qmmm_sub = float(xtb_full.e_tot) + float(mf_qm.e_tot) - float(xtb_qm.e_tot)

    # 3. Electrostatic QM/MM embedding using TIP3P water point charges around the QM core
    mm_coords_ang = np.array([xyz for _, xyz in _WATERS], dtype=np.float64)
    mm_coords_bohr = units.to_au(mm_coords_ang, "Angstrom")
    mm_charges = np.array(
        [-0.834 if sym == "O" else 0.417 for sym, _ in _WATERS], dtype=np.float64
    )
    mol_qm_emb = gdft.M(
        atom=_PEPTIDE_CORE,
        basis="def2-svp",
        unit="Angstrom",
        point_charges=(mm_coords_bohr, mm_charges),
    )
    mf_qm_emb = dft.RKS(mol_qm_emb, xc="pbe").run()
    mf_qm_cpcm = solvent.CPCM(dft.RKS(mol_qm, xc="pbe"), solvent="water").run()
    assert mf_qm_emb.converged and mf_qm_cpcm.converged

    de_emb_kcal = units.from_au(mf_qm_emb.e_tot - mf_qm.e_tot, "kcal/mol")
    de_cpcm_kcal = units.from_au(mf_qm_cpcm.e_tot - mf_qm.e_tot, "kcal/mol")

    print("\n=== Multiscale QM/MM & Implicit Solvation (pbe/def2-svp QM core) ===")
    print(f"Subtractive QM/MM (PBE:GFN2-xTB) : {e_qmmm_sub:.8f} Ha")
    print(
        f"Electrostatic QM/MM (TIP3P)      : {mf_qm_emb.e_tot:.8f} Ha (shift: {de_emb_kcal:+.2f} kcal/mol)"
    )
    print(
        f"Implicit CPCM(water) on QM core  : {mf_qm_cpcm.e_tot:.8f} Ha (shift: {de_cpcm_kcal:+.2f} kcal/mol)"
    )


if __name__ == "__main__":
    main()
