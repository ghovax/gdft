"""Solvated enzyme active-site subtractive QM/MM gradient and relaxation step."""

from __future__ import annotations

import gdft
import numpy as np
from gdft import dft, semiempirical, solvent

_BOHR_TO_ANG = 0.529177210903

_ACTIVE_SITE = [
    ("O", (0.00, 0.00, 0.00)),
    ("H", (0.98, 0.00, 0.00)),
    ("H", (-0.25, 0.94, 0.00)),
]

_POCKET_SHELL = [
    (2.90, 0.00, 0.00),
    (-2.85, 0.45, 0.00),
    (0.10, -2.95, 0.15),
    (0.00, 0.20, 3.10),
    (0.00, 0.20, -3.10),
]


def _pocket_atoms() -> list[tuple[str, tuple[float, float, float]]]:
    """Build an 18-atom solvated active-site cluster with 5 explicit pocket waters."""
    atoms = list(_ACTIVE_SITE)
    for ox, oy, oz in _POCKET_SHELL:
        atoms.append(("O", (ox, oy, oz)))
        atoms.append(("H", (ox + 0.76, oy + 0.59, oz)))
        atoms.append(("H", (ox - 0.76, oy + 0.59, oz)))
    return atoms


def main() -> None:
    """Compute subtractive QM/MM energy and gradient and perform one steepest-descent step."""
    atoms_full = _pocket_atoms()
    mol_full = gdft.M(atom=atoms_full, basis="sto-3g", unit="Angstrom")
    mol_qm = gdft.M(atom=_ACTIVE_SITE, basis="6-31g**", unit="Angstrom")

    xtb_full = semiempirical.GFN2XTB(mol_full).run()
    xtb_qm = semiempirical.GFN2XTB(mol_qm).run()
    qm_high = solvent.CPCM(dft.RKS(mol_qm, xc="pbe"), solvent="water").run()
    assert xtb_full.converged and xtb_qm.converged and qm_high.converged

    g_full = xtb_full.nuc_grad_method().kernel()
    g_low = xtb_qm.nuc_grad_method().kernel()
    g_high = qm_high.nuc_grad_method().kernel()

    g_qmmm = g_full.copy()
    g_qmmm[:3] += g_high - g_low
    e_qmmm = float(qm_high.e_tot + xtb_full.e_tot - xtb_qm.e_tot)
    assert np.all(np.isfinite(g_qmmm)) and np.isfinite(e_qmmm)

    coords_bohr = mol_full.atom_coords(unit="Bohr")
    step_bohr = np.clip(-0.15 * g_qmmm, -0.05, 0.05)
    coords_next = coords_bohr + step_bohr
    max_disp_ang = float(np.max(np.abs(step_bohr)) * _BOHR_TO_ANG)

    print(
        f"Subtractive QM/MM gradient ({mol_full.natm} total atoms, {mol_qm.natm} QM atoms)"
    )
    print(f"  E(QM/MM)      : {e_qmmm:.8f} Ha")
    print(f"  QM max|g|     : {float(np.max(np.abs(g_qmmm[:3]))):.6f} Ha/bohr")
    print(f"  MM max|g|     : {float(np.max(np.abs(g_qmmm[3:]))):.6f} Ha/bohr")
    print(
        f"  step max disp : {max_disp_ang:.4f} Angstrom (next shape={coords_next.shape})"
    )


if __name__ == "__main__":
    main()
