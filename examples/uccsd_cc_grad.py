"""Open-shell UCCSD radical correlation and closed-shell CCSD analytic gradients."""

from __future__ import annotations

import gdft
import numpy as np
import pint
from gdft import cc, scf

_UREG = pint.UnitRegistry()
_UREG.enable_contexts("energy", "spectroscopy", "boltzmann")


def main() -> None:
    """Run UCCSD on the hydroxyl radical and CCSD analytic nuclear gradients on water."""
    mol_oh = gdft.M(
        atom="O 0 0 0; H 0 0 0.97", basis="aug-cc-pvdz", spin=1, unit="Angstrom"
    )
    mf_uhf = scf.UHF(mol_oh).run()
    ucc = cc.CCSD(mf_uhf, frozen=1).run()
    assert mf_uhf.converged and np.isfinite(ucc.e_tot)

    mol_h2o = gdft.M(
        atom="""
            O  0.000000  0.000000  0.140000
            H  0.000000  0.800000 -0.470000
            H  0.000000 -0.800000 -0.470000
        """,
        basis="cc-pvdz",
        unit="Angstrom",
    )
    mf_rhf = scf.RHF(mol_h2o).run()
    rcc = cc.CCSD(mf_rhf).run()
    g_cc = rcc.nuc_grad_method().kernel()
    assert mf_rhf.converged and np.all(np.isfinite(g_cc))

    print("Open-shell UCCSD on hydroxyl radical (def2-svp, frozen=1)")
    print(f"  UHF     : {mf_uhf.e_tot:.8f} Ha")
    print(
        f"  UCCSD   : {ucc.e_tot:.8f} Ha "
        f"(E_corr = {((ucc.e_corr) * _UREG.hartree).to('kcal/mol').magnitude:+.2f} kcal/mol)"
    )
    print("Closed-shell CCSD analytic nuclear gradient on H2O (sto-3g)")
    print(f"  CCSD    : {rcc.e_tot:.8f} Ha")
    print(f"  max|g|  : {float(np.max(np.abs(g_cc))):.6f} Ha/bohr")


if __name__ == "__main__":
    main()
