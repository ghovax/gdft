"""Non-covalent interaction decomposition via ALMO-EDA, ETS-NOCV, and DF-SAPT0."""

from __future__ import annotations

import gdft
import numpy as np
import pint
from gdft import almo, dft, sapt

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
    """Decompose the H2O-NH3 hydrogen bond with ALMO-EDA, ETS-NOCV, and DF-SAPT0."""
    mol_dimer = gdft.M(
        atom=f"{_DONOR_H2O}\n{_ACCEPTOR_NH3}", basis="aug-cc-pvdz", unit="Angstrom"
    )
    mf = dft.RKS(mol_dimer, xc="pbe").run()
    assert mf.converged

    frags = [[0, 1, 2], [3, 4, 5, 6]]
    eda = almo.ALMOEDA(mf, frags).kernel()
    nocv = almo.ETSNOCV(mf, frags).kernel()

    mol_a = gdft.M(atom=_DONOR_H2O, basis="aug-cc-pvdz", unit="Angstrom")
    mol_b = gdft.M(atom=_ACCEPTOR_NH3, basis="aug-cc-pvdz", unit="Angstrom")
    sapt_res = sapt.SAPT(mol_a, mol_b, basis_type="dcbs", level="sapt0").kernel()

    assert np.isfinite(eda.e_int) and np.isfinite(sapt_res.e_tot)

    print("ALMO-EDA on H2O-NH3 complex (pbe / def2-svp, kcal/mol)")
    print(
        f"  frozen (frz)    : {((eda.e_frz) * _UREG.hartree).to('kcal/mol').magnitude:+8.3f}"
    )
    print(
        f"  polarization    : {((eda.e_pol) * _UREG.hartree).to('kcal/mol').magnitude:+8.3f}"
    )
    print(
        f"  charge transfer : {((eda.e_ct) * _UREG.hartree).to('kcal/mol').magnitude:+8.3f}"
    )
    print(
        f"  total E_int     : {((eda.e_int) * _UREG.hartree).to('kcal/mol').magnitude:+8.3f}"
    )
    print(
        f"  ETS-NOCV E_orb  : {((nocv.e_orb_sum) * _UREG.hartree).to('kcal/mol').magnitude:+8.3f}"
    )
    print("DF-SAPT0 on H2O-NH3 complex (def2-svp, kcal/mol)")
    print(
        f"  electrostatics  : {((sapt_res.e_elst) * _UREG.hartree).to('kcal/mol').magnitude:+8.3f}"
    )
    print(
        f"  exchange        : {((sapt_res.e_exch) * _UREG.hartree).to('kcal/mol').magnitude:+8.3f}"
    )
    print(
        f"  induction       : {((sapt_res.e_ind) * _UREG.hartree).to('kcal/mol').magnitude:+8.3f}"
    )
    print(
        f"  dispersion      : {((sapt_res.e_disp) * _UREG.hartree).to('kcal/mol').magnitude:+8.3f}"
    )
    print(
        f"  total SAPT0     : {((sapt_res.e_tot) * _UREG.hartree).to('kcal/mol').magnitude:+8.3f}"
    )


if __name__ == "__main__":
    main()
