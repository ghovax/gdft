"""In-memory VASP front end (POSCAR/INCAR/KPOINTS) and periodic ASE relaxation via C11 PWDFT."""

from __future__ import annotations

import gdft
import numpy as np
from ase import Atoms
from gdft import vasp

_POSCAR = """Diamond silicon (perturbed primitive cell)
5.43
  0.000000  0.500000  0.500000
  0.500000  0.000000  0.500000
  0.500000  0.500000  0.000000
Si
2
Direct
  0.000000  0.000000  0.000000
  0.260000  0.250000  0.250000
"""

_INCAR = """SYSTEM = Diamond Si ionic relaxation
ENCUT  = 160
GGA    = PE
ISMEAR = 0
SIGMA  = 0.05
IBRION = 2
ISIF   = 2
NSW    = 4
EDIFF  = 1E-6
EDIFFG = -0.05
"""

_KPOINTS = """Gamma-centered 1x1x1 mesh
0
Gamma
1 1 1
0 0 0
"""


def main() -> None:
    """Run an in-memory VASP ionic relaxation on Si and cross-check periodic ASE GDFTCalculator."""
    res = vasp.run_vasp(poscar=_POSCAR, incar=_INCAR, kpoints=_KPOINTS, nthreads=2)
    assert res.converged and np.isfinite(res.e_free)

    outcar = vasp.format_outcar(res)
    contcar = vasp.format_contcar(res)
    vasprun = vasp.format_vasprun_xml(res)
    assert "TOTEN" in outcar and "Si" in contcar and "<modeling>" in vasprun

    poscar_final = res.final_poscar
    atoms = Atoms(
        symbols=poscar_final.atom_symbols,
        scaled_positions=poscar_final.frac_positions,
        cell=poscar_final.lattice,
        pbc=True,
    )
    atoms.calc = gdft.GDFTCalculator(
        xc="pbe",
        ecut=160.0 / 27.211386245988,
        kpts=(1, 1, 1),
        smear="gauss",
        sigma=0.05 / 27.211386245988,
        nthreads=2,
    )
    e_ase_ev = float(atoms.get_potential_energy())
    forces_ev_ang = np.asarray(atoms.get_forces(), dtype=np.float64)
    stress_ev_ang3 = np.asarray(atoms.get_stress(), dtype=np.float64)
    assert np.isclose(e_ase_ev, res.energy_free_ev, atol=1e-4)
    assert forces_ev_ang.shape == (2, 3) and stress_ev_ang3.shape == (6,)

    print("VASP plane-wave ionic relaxation (diamond Si, PBE)")
    print(f"  ionic steps : {len(res.steps)}, converged = {res.converged}")
    print(f"  E_free      : {res.energy_free_ev:.6f} eV ({res.e_free:.6f} Ha)")
    print(f"  max |F|     : {float(np.max(np.abs(res.forces_ev_ang))):.4f} eV/Ang")
    print(f"  OUTCAR/XML  : {len(outcar)} / {len(vasprun)} chars")
    print(
        f"  ASE PBC E   : {e_ase_ev:.6f} eV, stress[0] = {stress_ev_ang3[0]:.4f} eV/Ang^3"
    )


if __name__ == "__main__":
    main()
