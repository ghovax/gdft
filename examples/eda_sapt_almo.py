"""Non-covalent interaction decomposition via ALMO-EDA, ETS-NOCV, and DF-SAPT0."""

from __future__ import annotations

import gdft
import numpy as np
from gdft import almo, dft, sapt, units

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
        atom=f"{_DONOR_H2O}\n{_ACCEPTOR_NH3}", basis="def2-svp", unit="Angstrom"
    )
    mf = dft.RKS(mol_dimer, xc="pbe").run()
    assert mf.converged

    frags = [[0, 1, 2], [3, 4, 5, 6]]
    eda = almo.ALMOEDA(mf, frags).kernel()
    nocv = almo.ETSNOCV(mf, frags).kernel()

    mol_a = gdft.M(atom=_DONOR_H2O, basis="def2-svp", unit="Angstrom")
    mol_b = gdft.M(atom=_ACCEPTOR_NH3, basis="def2-svp", unit="Angstrom")
    sapt_res = sapt.SAPT(mol_a, mol_b, basis_type="dcbs", level="sapt0").kernel()

    assert np.isfinite(eda.e_int) and np.isfinite(sapt_res.e_tot)

    print("ALMO-EDA on H2O-NH3 complex (pbe / def2-svp, kcal/mol)")
    print(f"  frozen (frz)    : {units.from_au(eda.e_frz, 'kcal/mol'):+8.3f}")
    print(f"  polarization    : {units.from_au(eda.e_pol, 'kcal/mol'):+8.3f}")
    print(f"  charge transfer : {units.from_au(eda.e_ct, 'kcal/mol'):+8.3f}")
    print(f"  total E_int     : {units.from_au(eda.e_int, 'kcal/mol'):+8.3f}")
    print(f"  ETS-NOCV E_orb  : {units.from_au(nocv.e_orb_sum, 'kcal/mol'):+8.3f}")
    print("DF-SAPT0 on H2O-NH3 complex (def2-svp, kcal/mol)")
    print(f"  electrostatics  : {units.from_au(sapt_res.e_elst, 'kcal/mol'):+8.3f}")
    print(f"  exchange        : {units.from_au(sapt_res.e_exch, 'kcal/mol'):+8.3f}")
    print(f"  induction       : {units.from_au(sapt_res.e_ind, 'kcal/mol'):+8.3f}")
    print(f"  dispersion      : {units.from_au(sapt_res.e_disp, 'kcal/mol'):+8.3f}")
    print(f"  total SAPT0     : {units.from_au(sapt_res.e_tot, 'kcal/mol'):+8.3f}")


if __name__ == "__main__":
    main()
