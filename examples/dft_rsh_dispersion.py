"""Range-separated hybrid and meta-GGA DFT with D3BJ dispersion and spin-state gaps."""

from __future__ import annotations

import gdft
import numpy as np
import pint
from gdft import dft

_UREG = pint.UnitRegistry()
_UREG.enable_contexts("energy", "spectroscopy", "boltzmann")

_CH2 = """
    C   0.000000   0.000000   0.000000
    H   0.000000   0.996000   0.464000
    H   0.000000  -0.996000   0.464000
"""


def main() -> None:
    """Evaluate singlet-triplet spin-state gaps on methylene with r2scan, pbe0-d3bj, and wb97x-d."""
    mol_s = gdft.M(atom=_CH2, basis="6-311g**", spin=0, unit="Angstrom")
    mol_t = gdft.M(atom=_CH2, basis="6-311g**", spin=2, unit="Angstrom")

    specs = [
        ("r2scan-d3bj", "r2scan", True),
        ("pbe0-d3bj", "pbe0", True),
        ("wb97x-d", "wb97x-d", False),
    ]
    print("Methylene singlet-triplet gap (def2-svp)")
    for label, xc_name, use_disp in specs:
        mf_s = dft.RKS(mol_s, xc=xc_name)
        mf_t = dft.UKS(mol_t, xc=xc_name)
        if use_disp:
            mf_s = mf_s.dispersion("d3bj")
            mf_t = mf_t.dispersion("d3bj")
        mf_s.run()
        mf_t.run()
        assert mf_s.converged and mf_t.converged
        gap_kcal = (
            ((float(mf_s.e_tot - mf_t.e_tot)) * _UREG.hartree).to("kcal/mol").magnitude
        )
        assert np.isfinite(gap_kcal)
        print(
            f"  {label:<12s}: E(S)={mf_s.e_tot:.6f} Ha, "
            f"E(T)={mf_t.e_tot:.6f} Ha, dE(S-T)={gap_kcal:+.2f} kcal/mol"
        )


if __name__ == "__main__":
    main()
