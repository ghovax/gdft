"""Wavefunction correlation hierarchy: RHF, DF-MP2, CCSD, and CCSD(T)."""

from __future__ import annotations

import gdft
import numpy as np
import pint
from gdft import cc, mp, scf

_UREG = pint.UnitRegistry()
_UREG.enable_contexts("energy", "spectroscopy", "boltzmann")


def main() -> None:
    """Evaluate RHF, DF-MP2, CCSD, and CCSD(T) correlation energies on water."""
    mol = gdft.M(
        atom="""
            O  0.000000  0.000000  0.117300
            H  0.000000  0.757200 -0.469200
            H  0.000000 -0.757200 -0.469200
        """,
        basis="cc-pvdz",
        unit="Angstrom",
    )

    mf = scf.RHF(mol).run()
    assert mf.converged

    my_mp2 = mp.MP2(mf, frozen=1).density_fit().run()
    my_cc = cc.CCSD(mf, frozen=1).run()
    e_t = float(my_cc.ccsd_t())
    e_ccsdt = float(my_cc.e_tot) + e_t

    for val in (mf.e_tot, my_mp2.e_tot, my_cc.e_tot, e_ccsdt):
        assert np.isfinite(val)

    print("Wavefunction hierarchy on H2O (cc-pvdz, frozen=1)")
    print(f"  RHF     : {mf.e_tot:.8f} Ha")
    print(
        f"  DF-MP2  : {my_mp2.e_tot:.8f} Ha "
        f"(E_corr = {((my_mp2.e_corr) * _UREG.hartree).to('kcal/mol').magnitude:+.3f} kcal/mol)"
    )
    print(
        f"  CCSD    : {my_cc.e_tot:.8f} Ha "
        f"(E_corr = {((my_cc.e_corr) * _UREG.hartree).to('kcal/mol').magnitude:+.3f} kcal/mol)"
    )
    print(
        f"  CCSD(T) : {e_ccsdt:.8f} Ha "
        f"((T) = {((e_t) * _UREG.hartree).to('kcal/mol').magnitude:+.3f} kcal/mol)"
    )


if __name__ == "__main__":
    main()
