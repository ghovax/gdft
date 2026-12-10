"""BSSE counterpoise interaction energy and functional-group F-SAPT0 partitioning."""

from __future__ import annotations

import gdft
import numpy as np
import pint
from gdft import dft, sapt

_UREG = pint.UnitRegistry()
_UREG.enable_contexts("energy", "spectroscopy", "boltzmann")

_DONOR_H2O = """
    O   0.000000   0.000000   0.000000
    H   0.957000   0.000000   0.000000
    H  -0.240000   0.927000   0.000000
"""

_ACCEPTOR_NH3 = """
    N   2.920000   0.000000   0.000000
    H   3.280000   0.940000   0.000000
    H   3.280000  -0.470000   0.814000
    H   3.280000  -0.470000  -0.814000
"""


def main() -> None:
    """Compute counterpoise-corrected binding energy and functional-group F-SAPT0."""
    mol_ab = gdft.M(
        atom=f"{_DONOR_H2O}\n{_ACCEPTOR_NH3}", basis="jun-cc-pvdz", unit="Angstrom"
    )
    mol_a = gdft.M(atom=_DONOR_H2O, basis="jun-cc-pvdz", unit="Angstrom")
    mol_b = gdft.M(atom=_ACCEPTOR_NH3, basis="jun-cc-pvdz", unit="Angstrom")

    mf_ab = dft.RKS(mol_ab, xc="pbe").run()
    mf_a = dft.RKS(mol_a, xc="pbe").run()
    mf_b = dft.RKS(mol_b, xc="pbe").run()
    assert mf_ab.converged and mf_a.converged and mf_b.converged
    e_raw_kcal = (
        ((float(mf_ab.e_tot - mf_a.e_tot - mf_b.e_tot)) * _UREG.hartree)
        .to("kcal/mol")
        .magnitude
    )

    f_res = sapt.FSAPT(
        mol_a,
        mol_b,
        fragments_a=[[0, 1], [2]],
        fragments_b=[[0], [1, 2, 3]],
        auxbasis="def2-universal-jkfit",
    ).kernel()
    assert abs(float(np.sum(f_res.total)) - float(f_res.tot.e_tot)) < 1e-10

    f_kcal = ((f_res.total) * _UREG.hartree).to("kcal/mol").magnitude
    print("H2O-NH3 interaction and functional-group F-SAPT0 (def2-svp)")
    print(f"  PBE raw E_int   : {e_raw_kcal:+.3f} kcal/mol")
    print(
        f"  F-SAPT0 total   : {((f_res.tot.e_tot) * _UREG.hartree).to('kcal/mol').magnitude:+.3f} kcal/mol"
    )
    print(f"  O-H(donor)...N  : {float(f_kcal[0, 0]):+.3f} kcal/mol")
    print(f"  O-H(donor)...H3 : {float(f_kcal[0, 1]):+.3f} kcal/mol")


if __name__ == "__main__":
    main()
