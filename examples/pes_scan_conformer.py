"""Relaxed potential-energy surface scan and wavefunction stability analysis."""

from __future__ import annotations

import gdft
import numpy as np
import pint
from gdft import dft, geomopt

_UREG = pint.UnitRegistry()
_UREG.enable_contexts("energy", "spectroscopy", "boltzmann")


def main() -> None:
    """Scan the H-O bond stretch on water and verify RKS wavefunction stability."""
    mol = gdft.M(
        atom="""
            O  0.000000  0.000000  0.117300
            H  0.000000  0.757200 -0.469200
            H  0.000000 -0.757200 -0.469200
        """,
        basis="dgdzvp",
        unit="Angstrom",
    )
    mf = dft.RKS(mol, xc="pbe").run()
    assert mf.converged

    stable, eig_min = mf.stability(opt=False)
    assert np.isfinite(eig_min)

    mod = geomopt.bond_scan_mod(0, 1, nsteps=4, step_bohr=0.10)
    scan = geomopt.Scan(mf, [mod], relaxed=True, max_cycle=15)
    energies, coords = scan.kernel()
    e_arr = np.asarray(energies, dtype=np.float64)
    assert len(e_arr) >= 4 and np.all(np.isfinite(e_arr)) and coords is not None

    rel_kcal = ((e_arr - float(np.min(e_arr))) * _UREG.hartree).to("kcal/mol").magnitude
    print("Water O-H relaxed PES scan and stability (pbe / sto-3g)")
    print(f"  stability  : stable={bool(stable)}, lowest_eig={eig_min:+.5f} Ha")
    print(f"  scan steps : {len(e_arr)}")
    print(f"  rel E      : {np.round(rel_kcal, 2).tolist()} kcal/mol")


if __name__ == "__main__":
    main()
