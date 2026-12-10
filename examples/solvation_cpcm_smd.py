"""Continuum solvation (CPCM and SMD) hydration free energies of an organic solute."""

from __future__ import annotations

import gdft
import numpy as np
import pint
from gdft import dft, solvent

_UREG = pint.UnitRegistry()
_UREG.enable_contexts("energy", "spectroscopy", "boltzmann")

_ETHANOL = """
    C  -0.750000  -0.210000   0.000000
    C   0.690000   0.260000   0.000000
    O   1.540000  -0.880000   0.000000
    H  -1.420000   0.650000   0.000000
    H  -0.960000  -0.820000   0.890000
    H  -0.960000  -0.820000  -0.890000
    H   0.920000   0.880000   0.890000
    H   0.920000   0.880000  -0.890000
    H   2.450000  -0.560000   0.000000
"""


def main() -> None:
    """Compute CPCM and SMD solvation free energies of ethanol in water and ethanol."""
    mol = gdft.M(atom=_ETHANOL, basis="def2-svp", unit="Angstrom")
    mf_gas = dft.RKS(mol, xc="b3lyp").run()
    mf_cpcm = solvent.CPCM(dft.RKS(mol, xc="b3lyp"), solvent="water").run()
    mf_smd_w = solvent.SMD(dft.RKS(mol, xc="b3lyp"), solvent="water").run()
    mf_smd_e = solvent.SMD(dft.RKS(mol, xc="b3lyp"), solvent="ethanol").run()

    for mf in (mf_gas, mf_cpcm, mf_smd_w, mf_smd_e):
        assert mf.converged and np.isfinite(mf.e_tot)

    dg_cpcm = ((mf_cpcm.e_tot - mf_gas.e_tot) * _UREG.hartree).to("kcal/mol").magnitude
    dg_smd_w = (
        ((mf_smd_w.e_tot - mf_gas.e_tot) * _UREG.hartree).to("kcal/mol").magnitude
    )
    dg_smd_e = (
        ((mf_smd_e.e_tot - mf_gas.e_tot) * _UREG.hartree).to("kcal/mol").magnitude
    )
    dg_smd_kj = ((mf_smd_w.e_tot - mf_gas.e_tot) * _UREG.hartree).to("kJ/mol").magnitude

    print("Ethanol continuum solvation (b3lyp / def2-svp)")
    print(f"  gas phase     : {mf_gas.e_tot:.8f} Ha")
    print(f"  CPCM(water)   : dG_solv = {dg_cpcm:+.3f} kcal/mol")
    print(
        f"  SMD(water)    : dG_solv = {dg_smd_w:+.3f} kcal/mol ({dg_smd_kj:+.2f} kJ/mol)"
    )
    print(f"  SMD(ethanol)  : dG_solv = {dg_smd_e:+.3f} kcal/mol")


if __name__ == "__main__":
    main()
