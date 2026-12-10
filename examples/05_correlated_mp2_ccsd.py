"""Wavefunction correlation hierarchy: DF-MP2, CCSD(T), DLPNO-CCSD(T), and EOM-CCSD."""

from __future__ import annotations

import gdft
import numpy as np
from gdft import cc, mp, scf, units


def main() -> None:
    """Compare RHF, DF-MP2, CCSD, CCSD(T), DLPNO-CCSD(T), and EOM-CCSD on water."""
    mol = gdft.M(
        atom="""
            O  0.000000  0.000000  0.117300
            H  0.000000  0.757200 -0.469200
            H  0.000000 -0.757200 -0.469200
        """,
        basis="cc-pvdz",
        unit="Angstrom",
    )

    # 1. RHF reference
    mf = scf.RHF(mol).run()
    assert mf.converged and np.isfinite(mf.e_tot)

    # 2. Density-fitted MP2 (frozen core = 1 oxygen 1s orbital)
    mp2 = mp.DFMP2(mf, frozen=1).run()
    assert np.isfinite(mp2.e_tot)

    # 3. Canonical CCSD and perturbative triples CCSD(T)
    mycc = cc.CCSD(mf, frozen=1).run()
    assert mycc.converged and np.isfinite(mycc.e_tot)
    e_t = float(mycc.ccsd_t())
    e_ccsdt = float(mycc.e_tot) + e_t

    # 4. Local-correlation DLPNO-CCSD(T)
    dlpno = cc.DLPNOCCSDT(mf, frozen=1, preset="tight").run()
    assert dlpno.converged and np.isfinite(dlpno.e_tot)
    dlpno_err_mha = (float(dlpno.e_tot) - e_ccsdt) * 1000.0

    # 5. Equation-of-Motion CCSD (EOM-EE-CCSD) singlet excitation energies
    e_eom, _ = mycc.eomee_ccsd_singlet(nroots=2)
    assert np.all(np.isfinite(e_eom))

    print("=== Correlated Wavefunction Hierarchy (H2O, cc-pvdz, frozen=1) ===")
    print(f"RHF             : {mf.e_tot:14.8f} Ha")
    print(f"DF-MP2          : {mp2.e_tot:14.8f} Ha   (E_corr = {mp2.e_corr:+.8f} Ha)")
    print(f"CCSD            : {mycc.e_tot:14.8f} Ha   (E_corr = {mycc.e_corr:+.8f} Ha)")
    print(f"CCSD(T)         : {e_ccsdt:14.8f} Ha   (E_(T)  = {e_t:+.8f} Ha)")
    print(
        f"DLPNO-CCSD(T)   : {dlpno.e_tot:14.8f} Ha   (diff vs canonical: {dlpno_err_mha:+.3f} mHa)"
    )

    print("\n=== EOM-EE-CCSD Singlet Excitations ===")
    for i, e_exc in enumerate(e_eom, start=1):
        print(
            f"  S{i}: {float(e_exc):.6f} Ha ({units.from_au(float(e_exc), 'eV'):.3f} eV)"
        )


if __name__ == "__main__":
    main()
