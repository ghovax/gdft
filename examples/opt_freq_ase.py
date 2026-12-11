"""Geometry optimization, analytic Hessian frequencies, thermochemistry, and ASE."""

from __future__ import annotations

import gdft
import numpy as np
import pint
from ase import Atoms
from gdft import dft, geomopt

_UREG = pint.UnitRegistry()
_UREG.enable_contexts("energy", "spectroscopy", "boltzmann")


def main() -> None:
    """Optimize water, evaluate harmonic frequencies, and query ASE GDFTCalculator."""
    mol_init = gdft.M(
        atom="""
            O  0.000000  0.000000  0.140000
            H  0.000000  0.840000 -0.490000
            H  0.000000 -0.840000 -0.490000
        """,
        basis="6-311++g**",
        unit=_UREG.angstrom,
    )

    mf_init = dft.RKS(mol_init, xc="pbe")
    opt_res = geomopt.Optimizer(mf_init, max_steps=30).run()
    assert opt_res.converged and np.isfinite(opt_res.e_tot)

    mol_opt = opt_res.mol
    coords_ang = mol_opt.atom_coords(unit="Angstrom")
    r_oh = float(np.linalg.norm(coords_ang[1] - coords_ang[0]))
    v1 = coords_ang[1] - coords_ang[0]
    v2 = coords_ang[2] - coords_ang[0]
    angle_deg = float(
        np.degrees(
            np.arccos(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))
        )
    )

    mf_opt = dft.RKS(mol_opt, xc="pbe").run()
    hess = mf_opt.Hessian(
        temp_k=298.15 * _UREG.kelvin,
        press_atm=1.0 * _UREG.atm,
    ).run()
    freqs = np.asarray(hess.freq_cm, dtype=np.float64)
    vib_freqs = np.sort(freqs[freqs > 50.0])
    assert len(vib_freqs) == 3

    atoms = Atoms(
        symbols=[mol_opt.atom_symbol(i) for i in range(mol_opt.natm)],
        positions=mol_opt.atom_coords(unit="Angstrom"),
    )
    atoms.calc = gdft.GDFTCalculator(xc="pbe", basis="6-311++g**")
    e_ase_ev = float(atoms.get_potential_energy())
    forces_ev_ang = np.asarray(atoms.get_forces(), dtype=np.float64)
    fmax_ev_ang = float(np.max(np.abs(forces_ev_ang)))
    assert np.isclose(
        e_ase_ev, ((mf_opt.e_tot) * _UREG.hartree).to("eV").magnitude, atol=1e-4
    )

    print("Geometry optimization (pbe / def2-svp)")
    print(f"  converged : {opt_res.converged} ({opt_res.nsteps} steps)")
    print(f"  E_opt     : {opt_res.e_tot:.8f} Ha")
    print(f"  r(O-H)    : {r_oh:.4f} Angstrom, angle(H-O-H) = {angle_deg:.2f} deg")
    print("Harmonic frequencies and thermochemistry (298.15 K)")
    print(f"  modes     : {np.round(vib_freqs, 1).tolist()} cm^-1")
    print(
        f"  ZPE       : {((hess.zpe) * _UREG.hartree).to('kcal/mol').magnitude:.3f} kcal/mol"
    )
    print(f"  G(298 K)  : {hess.e_tot + hess.g_thermal:.8f} Ha")
    print("ASE GDFTCalculator verification")
    print(f"  E(ASE)    : {e_ase_ev:.6f} eV, max|F| = {fmax_ev_ang:.2e} eV/Ang")


if __name__ == "__main__":
    main()
