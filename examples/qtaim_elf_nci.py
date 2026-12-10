"""Real-space electron-density topology (QTAIM, ELF, NCI) for hydrogen bonding."""

from __future__ import annotations

import gdft
import numpy as np
from gdft import dft, topology

_WATER_DIMER = """
    O   0.000000   0.000000   0.000000
    H   0.957000   0.000000   0.000000
    H  -0.240000   0.927000   0.000000
    O   2.900000   0.000000   0.000000
    H   3.250000   0.760000   0.520000
    H   3.250000  -0.760000   0.520000
"""


def main() -> None:
    """Analyze QTAIM critical points, ELF, and NCI descriptors on the water dimer."""
    mol = gdft.M(atom=_WATER_DIMER, basis="def2-tzvpd", unit="Angstrom")
    mf = dft.RKS(mol, xc="pbe").run()
    assert mf.converged

    cps = topology.find_cps(mf)
    n_nuc, n_bcp, n_rcp, n_ccp, ph_val = topology.poincare_hopf(cps)
    assert n_nuc == mol.natm and n_bcp >= 4

    coords_bohr = mol.atom_coords(unit="Bohr")
    mid_cov = 0.5 * (coords_bohr[0] + coords_bohr[1])
    mid_hb = 0.5 * (coords_bohr[1] + coords_bohr[3])
    pts_bohr = np.vstack([mid_cov, mid_hb])

    elf_vals = topology.eval_elf(mf, pts_bohr)
    nci_res = topology.eval_nci(mf, pts_bohr)
    assert np.all(np.isfinite(elf_vals)) and np.all(np.isfinite(nci_res.rdg))

    print("QTAIM topology on water dimer (pbe / def2-svp)")
    print(
        f"  critical points : NCP={n_nuc}, BCP={n_bcp}, RCP={n_rcp}, CCP={n_ccp} "
        f"(Poincare-Hopf = {ph_val})"
    )
    print("Real-space ELF and NCI descriptors at bond midpoints")
    print(
        f"  covalent O-H    : ELF = {float(elf_vals[0]):.4f}, "
        f"sign(l2)rho = {float(nci_res.sign_l2_rho[0]):+.4f}, "
        f"RDG = {float(nci_res.rdg[0]):.4f}"
    )
    print(
        f"  H-bond   H...O  : ELF = {float(elf_vals[1]):.4f}, "
        f"sign(l2)rho = {float(nci_res.sign_l2_rho[1]):+.4f}, "
        f"RDG = {float(nci_res.rdg[1]):.4f}"
    )


if __name__ == "__main__":
    main()
