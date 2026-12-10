"""Periodic plane-wave DFT with forces and stress plus periodic k-point G0W0 and BSE."""

from __future__ import annotations

import numpy as np
from gdft import units
from gdft.pbc.gto import Cell
from gdft.pbc.gw import KGW
from gdft.pbc.pw import PWDFT


def main() -> None:
    """Run periodic plane-wave DFT (forces + stress) and periodic k-point G0W0/BSE."""
    # 1. Plane-wave PBE on a 2-atom distorted simple-cubic H2 crystal (lattice in bohr)
    a_cell = 5.5
    lattice = np.eye(3, dtype=np.float64) * a_cell
    atoms_h2 = [
        ("H", (0.0, 0.0, 0.0)),
        ("H", (0.0, 0.0, 1.45)),
    ]
    pw = PWDFT(
        lattice=lattice,
        atoms=atoms_h2,
        ecut=6.0,
        xc="pbe",
        nk=(2, 2, 2),
        calc_force=True,
        calc_stress=True,
    ).run()
    assert pw.converged and np.isfinite(pw.e_tot)

    forces = pw.grad()
    stress_au = pw.stress()
    stress_gpa = stress_au * units.AU_GPA
    pressure_gpa = -float(np.trace(stress_gpa) / 3.0)

    print("=== Periodic Plane-Wave DFT (H2 simple-cubic crystal, pbe) ===")
    print(f"Converged     : {pw.converged}")
    print(f"Total energy  : {pw.e_tot:.8f} Ha")
    print(f"Max |force|   : {float(np.max(np.abs(forces))):.6f} Ha/bohr")
    print(f"Pressure      : {pressure_gpa:+.3f} GPa")
    print(f"Stress diag   : {np.round(np.diag(stress_gpa), 3).tolist()} GPa")

    # 2. Periodic k-point G0W0 quasiparticle gap and BSE optical excitation on 3D cubic He
    cell_he = Cell(
        atom=[("He", (0.0, 0.0, 0.0))],
        a=np.eye(3, dtype=np.float64) * 7.5,
        basis="6-31g",
        unit="Bohr",
        pbc_nk=2,
    ).build()
    gw = KGW(cell_he, nk=(2, 2, 2), n_omega=8, do_rpa=True, do_gw=True).run()
    gw_gap_ha = float(gw.gw_gap)
    bse_e1_ha = float(gw.bse_e1)
    assert np.isfinite(gw_gap_ha) and np.isfinite(bse_e1_ha)

    print("\n=== Periodic k-Point G0W0 & BSE (3D Cubic He, 6-31g, 2x2x2 k-mesh) ===")
    print(
        f"G0W0 QP gap   : {gw_gap_ha:.6f} Ha ({units.from_au(gw_gap_ha, 'eV'):.3f} eV)"
    )
    print(
        f"BSE E1 (opt.) : {bse_e1_ha:.6f} Ha ({units.from_au(bse_e1_ha, 'eV'):.3f} eV)"
    )


if __name__ == "__main__":
    main()
