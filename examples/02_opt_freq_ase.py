"""Geometry optimization, analytic Hessian/frequencies, thermochemistry, and ASE interop."""

from __future__ import annotations

import gdft
import numpy as np
from gdft import ase as gdft_ase
from gdft import dft, geomopt, interop, units


def main() -> None:
    """Optimize H2O, compute analytic harmonic frequencies and thermo, and run ASE calculator."""
    # Start from a slightly stretched and bent water geometry
    mol_init = gdft.M(
        atom="""
            O  0.0000  0.0000  0.0000
            H  0.0000  0.8200  0.6200
            H  0.0000 -0.8200  0.6200
        """,
        basis="def2-svp",
        unit="Angstrom",
    )

    # 1. Geometry optimization in internal coordinates
    mf_init = dft.RKS(mol_init, xc="pbe")
    mol_opt = geomopt.optimize(mf_init, maxsteps=40)

    coords_ang = mol_opt.atom_coords(unit="Angstrom")
    r_oh = float(np.linalg.norm(coords_ang[1] - coords_ang[0]))
    v1 = coords_ang[1] - coords_ang[0]
    v2 = coords_ang[2] - coords_ang[0]
    angle_deg = float(
        np.degrees(
            np.arccos(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))
        )
    )

    # 2. Analytic nuclear Hessian, harmonic frequencies, and thermochemistry at 298.15 K
    mf_opt = dft.RKS(mol_opt, xc="pbe").run()
    assert mf_opt.converged and np.isfinite(mf_opt.e_tot)
    hess = mf_opt.Hessian(temp_k=298.15, press_atm=1.0).run()
    assert hess.converged and hess.freq_cm is not None and hess.nimag == 0

    print("=== Geometry Optimization (H2O, pbe/def2-svp) ===")
    print(f"Converged energy : {mf_opt.e_tot:.8f} Ha")
    print(f"Optimized O-H    : {r_oh:.4f} Angstrom")
    print(f"Optimized H-O-H  : {angle_deg:.2f} deg")

    print("\n=== Analytic Harmonic Frequencies & Thermochemistry (298.15 K) ===")
    print(f"Imaginary modes  : {hess.nimag}")
    for i, freq in enumerate(hess.freq_cm):
        ir = (
            float(hess.ir_int[i])
            if hess.ir_int is not None and i < len(hess.ir_int)
            else 0.0
        )
        print(f"  Mode {i + 1}: {float(freq):8.2f} cm^-1   IR = {ir:7.2f} km/mol")
    print(
        f"Zero-point energy: {hess.zpe:.6f} Ha ({units.from_au(hess.zpe, 'kcal/mol'):.2f} kcal/mol)"
    )
    print(f"Thermal enthalpy : {hess.h_thermal:.6f} Ha")
    print(f"Thermal Gibbs G  : {hess.g_thermal:.6f} Ha")

    # 3. ASE calculator integration strictly in memory
    atoms = interop.to_ase(mol_opt)
    atoms.calc = gdft_ase.GDFTCalculator(xc="pbe", basis="def2-svp")
    e_ase_ev = float(atoms.get_potential_energy())
    forces_ev_ang = atoms.get_forces()
    max_force = float(np.max(np.abs(forces_ev_ang)))

    mol_roundtrip = interop.from_ase(atoms, basis="def2-svp")
    assert mol_roundtrip.natm == mol_opt.natm

    print("\n=== ASE Calculator Integration ===")
    print(
        f"ASE energy       : {e_ase_ev:.6f} eV ({units.to_au(e_ase_ev, 'eV'):.8f} Ha)"
    )
    print(f"Max |force|      : {max_force:.6f} eV/Angstrom")
    print(f"Round-trip atoms : {mol_roundtrip.natm}")


if __name__ == "__main__":
    main()
