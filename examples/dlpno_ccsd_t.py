"""Linear-scaling local correlation DLPNO-MP2 and DLPNO-CCSD(T) on a drug fragment."""

from __future__ import annotations

import gdft
import numpy as np
import pint
from gdft import cc, mp, scf

_UREG = pint.UnitRegistry()
_UREG.enable_contexts("energy", "spectroscopy", "boltzmann")

_GLYCOLAMIDE = """
    C  -0.610000   0.210000   0.000000
    O  -1.150000   1.310000   0.000000
    N  -1.360000  -0.910000   0.000000
    C   0.900000   0.040000   0.000000
    O   1.520000   1.310000   0.000000
    H  -2.360000  -0.840000   0.000000
    H  -0.910000  -1.810000   0.000000
    H   1.220000  -0.520000   0.890000
    H   1.220000  -0.520000  -0.890000
    H   2.470000   1.190000   0.000000
"""


def main() -> None:
    """Compute local correlation DLPNO-MP2 and DLPNO-CCSD(T) on glycolamide."""
    mol = gdft.M(atom=_GLYCOLAMIDE, basis="def2-svp", unit="Angstrom")
    mf = scf.RHF(mol).run()
    assert mf.converged

    df_mp2 = mp.MP2(mf, frozen=5).density_fit().run()
    dlpno_mp2 = mp.MP2(mf, frozen=5).DLPNO().run()
    dlpno_ccsdt = cc.DLPNOCCSDT(mf, frozen=5, preset="normal").run()

    for val in (df_mp2.e_tot, dlpno_mp2.e_tot, dlpno_ccsdt.e_tot):
        assert np.isfinite(val)

    diff_mp2_mha = (dlpno_mp2.e_tot - df_mp2.e_tot) * 1.0e3
    print("Glycolamide local correlation (def2-svp, frozen core)")
    print(f"  RHF            : {mf.e_tot:.8f} Ha")
    print(f"  DF-MP2         : {df_mp2.e_tot:.8f} Ha")
    print(
        f"  DLPNO-MP2      : {dlpno_mp2.e_tot:.8f} Ha (diff = {diff_mp2_mha:+.3f} mHa)"
    )
    print(
        f"  DLPNO-CCSD(T)  : {dlpno_ccsdt.e_tot:.8f} Ha "
        f"(E_corr = {((dlpno_ccsdt.e_tot - mf.e_tot) * _UREG.hartree).to('kcal/mol').magnitude:+.2f} kcal/mol)"
    )


if __name__ == "__main__":
    main()
