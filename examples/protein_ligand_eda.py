"""Solvated protein-ligand active-site binding decomposition via CPCM DFT and ALMO-EDA."""

from __future__ import annotations

import gdft
import numpy as np
import pint
from gdft import almo, dft, semiempirical, solvent

_UREG = pint.UnitRegistry()
_UREG.enable_contexts("energy", "spectroscopy", "boltzmann")

_AMIDE_HOST = """
    C   0.000000   0.421000   0.000000
    O   0.000000   1.638000   0.000000
    N   1.148000  -0.312000   0.000000
    H  -0.955000  -0.132000   0.000000
    H   2.025000   0.184000   0.000000
    H   1.142000  -1.320000   0.000000
"""

_WATER_LIGAND = """
    O   0.000000   4.480000   0.000000
    H   0.000000   3.510000   0.000000
    H   0.780000   4.860000   0.000000
"""


def main() -> None:
    """Analyze peptide-carbonyl ligand binding with GFN2-xTB, CPCM DFT, and ALMO-EDA."""
    mol_cplx = gdft.M(
        atom=f"{_AMIDE_HOST}\n{_WATER_LIGAND}", basis="def2-svp", unit="Angstrom"
    )
    mol_host = gdft.M(atom=_AMIDE_HOST, basis="def2-svp", unit="Angstrom")
    mol_lig = gdft.M(atom=_WATER_LIGAND, basis="def2-svp", unit="Angstrom")

    xtb_c = semiempirical.GFN2XTB(mol_cplx).run()
    xtb_h = semiempirical.GFN2XTB(mol_host).run()
    xtb_l = semiempirical.GFN2XTB(mol_lig).run()
    de_xtb = (
        ((float(xtb_c.e_tot - xtb_h.e_tot - xtb_l.e_tot)) * _UREG.hartree)
        .to("kcal/mol")
        .magnitude
    )

    mf_gas = dft.RKS(mol_cplx, xc="pbe").run()
    mf_aq = solvent.CPCM(dft.RKS(mol_cplx, xc="pbe"), solvent="water").run()
    assert mf_gas.converged and mf_aq.converged

    eda = almo.ALMOEDA(mf_gas, [[0, 1, 2, 3, 4, 5], [6, 7, 8]]).kernel()
    dg_solv = (
        ((float(mf_aq.e_tot - mf_gas.e_tot)) * _UREG.hartree).to("kcal/mol").magnitude
    )
    assert np.isfinite(eda.e_int) and np.isfinite(de_xtb)

    print("Peptide-ligand carbonyl H-bond complex (pbe / def2-svp)")
    print(f"  GFN2-xTB E_int  : {de_xtb:+.3f} kcal/mol")
    print(
        f"  ALMO E_frz      : {((eda.e_frz) * _UREG.hartree).to('kcal/mol').magnitude:+.3f} kcal/mol"
    )
    print(
        f"  ALMO E_pol      : {((eda.e_pol) * _UREG.hartree).to('kcal/mol').magnitude:+.3f} kcal/mol"
    )
    print(
        f"  ALMO E_ct       : {((eda.e_ct) * _UREG.hartree).to('kcal/mol').magnitude:+.3f} kcal/mol"
    )
    print(
        f"  ALMO E_int      : {((eda.e_int) * _UREG.hartree).to('kcal/mol').magnitude:+.3f} kcal/mol"
    )
    print(f"  CPCM dG_solv    : {dg_solv:+.3f} kcal/mol")


if __name__ == "__main__":
    main()
