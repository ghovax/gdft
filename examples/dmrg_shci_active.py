"""DMRG-CASSCF and SHCI-CASSCF active-space correlation for N2 bond breaking."""

from __future__ import annotations

import gdft
import numpy as np
import pint
from gdft import mcscf, scf

_UREG = pint.UnitRegistry()
_UREG.enable_contexts("energy", "spectroscopy", "boltzmann")


def main() -> None:
    """Compare RHF, CASSCF, DMRG, and SHCI active-space energies on stretched N2."""
    mol = gdft.M(atom="N 0 0 0; N 0 0 1.80", basis="sto-3g", unit="Angstrom")
    mf = scf.RHF(mol).run()
    assert mf.converged

    mc_cas = mcscf.CASSCF(mf, ncas=6, nelecas=6).run()
    mc_dmrg = mcscf.CASSCF(mf, ncas=6, nelecas=6).DMRG().run()
    mc_shci = mcscf.CASSCF(mf, ncas=6, nelecas=6).SHCI().run()
    for val in (mc_cas.e_tot, mc_dmrg.e_tot, mc_shci.e_tot):
        assert np.isfinite(val)

    e_static_kcal = (
        ((float(mc_cas.e_tot - mf.e_tot)) * _UREG.hartree).to("kcal/mol").magnitude
    )
    print("Stretched N2 triple-bond dissociation (r = 1.80 Angstrom, sto-3g, CAS(6,6))")
    print(f"  RHF         : {mf.e_tot:.8f} Ha")
    print(
        f"  CASSCF(6,6) : {mc_cas.e_tot:.8f} Ha (static corr = {e_static_kcal:+.2f} kcal/mol)"
    )
    print(f"  DMRG(6,6)   : {mc_dmrg.e_tot:.8f} Ha")
    print(f"  SHCI(6,6)   : {mc_shci.e_tot:.8f} Ha")


if __name__ == "__main__":
    main()
