"""Restricted and unrestricted DFT single points with empirical dispersion."""

from __future__ import annotations

import gdft
import numpy as np
import pint
from gdft import dft

_UREG = pint.UnitRegistry()
_UREG.enable_contexts("energy", "spectroscopy", "boltzmann")

_FORMAMIDE = """
    C   0.000000   0.421000   0.000000
    O   0.000000   1.638000   0.000000
    N   1.148000  -0.312000   0.000000
    H  -0.955000  -0.132000   0.000000
    H   2.025000   0.184000   0.000000
    H   1.142000  -1.320000   0.000000
"""

_OH_RADICAL = """
    O   0.000000   0.000000   0.000000
    H   0.000000   0.000000   0.970000
"""


def main() -> None:
    """Run RKS functional comparisons with D3BJ dispersion and UKS radical SCF."""
    mol_amide = gdft.M(atom=_FORMAMIDE, basis="def2-tzvp", unit="Angstrom")

    mf_pbe = dft.RKS(mol_amide, xc="pbe").run()
    mf_b3lyp = dft.RKS(mol_amide, xc="b3lyp").run()
    mf_disp = dft.RKS(mol_amide, xc="b3lyp").dispersion("d3bj").run()
    mf_wb97xd = dft.RKS(mol_amide, xc="wb97x-d").run()

    for mf in (mf_pbe, mf_b3lyp, mf_disp, mf_wb97xd):
        assert mf.converged and np.isfinite(mf.e_tot)

    e_disp_kcal = ((mf_disp.e_disp) * _UREG.hartree).to("kcal/mol").magnitude
    dip_debye = float(np.linalg.norm(mf_disp.dip_moment(unit="Debye")))

    mol_rad = gdft.M(atom=_OH_RADICAL, basis="def2-svpd", spin=1, unit="Angstrom")
    mf_uks = dft.UKS(mol_rad, xc="b3lyp").run()
    assert mf_uks.converged and np.isfinite(mf_uks.e_tot)

    print("Formamide RKS single points (def2-svp)")
    print(f"  pbe         : {mf_pbe.e_tot:.8f} Ha")
    print(f"  b3lyp       : {mf_b3lyp.e_tot:.8f} Ha")
    print(
        f"  b3lyp-d3bj  : {mf_disp.e_tot:.8f} Ha (E_disp = {e_disp_kcal:+.3f} kcal/mol)"
    )
    print(f"  wb97x-d     : {mf_wb97xd.e_tot:.8f} Ha")
    print(f"  dipole norm : {dip_debye:.4f} Debye")
    print("Hydroxyl radical UKS single point (def2-svp, spin=1)")
    print(f"  b3lyp       : {mf_uks.e_tot:.8f} Ha")


if __name__ == "__main__":
    main()
