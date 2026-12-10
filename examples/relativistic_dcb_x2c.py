"""Four-component Dirac-Coulomb-Breit (4c-DCB) and spin-free X2C relativity."""

from __future__ import annotations

import gdft
import numpy as np
import pint
from gdft import scf, x2c

_UREG = pint.UnitRegistry()
_UREG.enable_contexts("energy", "spectroscopy", "boltzmann")


def main() -> None:
    """Compare non-relativistic RHF, spin-free X2C, DLU-X2C, and 4c-DCB on HF and HBr."""
    mol_hf = gdft.M(atom="H 0 0 0; F 0 0 0.917", basis="sto-3g", unit="Angstrom")
    mf_nr = scf.RHF(mol_hf).run()
    mf_x2c = x2c.sfx2c1e(scf.RHF(mol_hf)).run()
    mf_dc = x2c.DHF(mol_hf).run()
    mf_gaunt = x2c.DHF(mol_hf, with_gaunt=True).run()
    mf_breit = x2c.DHF(mol_hf, with_breit=True).run()

    for mf in (mf_nr, mf_x2c, mf_dc, mf_gaunt, mf_breit):
        assert mf.converged and np.isfinite(mf.e_tot)

    mol_hbr = gdft.M(atom="H 0 0 0; Br 0 0 1.414", basis="def2-svp", unit="Angstrom")
    mf_hbr_nr = scf.RHF(mol_hbr).run()
    mf_hbr_x2c = x2c.sfx2c1e(scf.RHF(mol_hbr)).run()
    mf_hbr_dlu = x2c.dlu_sfx2c1e(scf.RHF(mol_hbr)).run()
    assert mf_hbr_nr.converged and mf_hbr_x2c.converged and mf_hbr_dlu.converged

    rel_shift_hbr = float(mf_hbr_x2c.e_tot - mf_hbr_nr.e_tot)
    dlu_err_mha = (mf_hbr_dlu.e_tot - mf_hbr_x2c.e_tot) * 1.0e3

    print("Four-component Dirac-Coulomb-Breit on HF (sto-3g)")
    print(f"  NR-RHF      : {mf_nr.e_tot:.8f} Ha")
    print(f"  SF-X2C-1e   : {mf_x2c.e_tot:.8f} Ha")
    print(f"  4c-DC       : {mf_dc.e_tot:.8f} Ha")
    print(f"  4c-DC+Gaunt : {mf_gaunt.e_tot:.8f} Ha")
    print(f"  4c-DC+Breit : {mf_breit.e_tot:.8f} Ha")
    print("Heavy-element scalar relativity on HBr (def2-svp)")
    print(
        f"  X2C shift   : {rel_shift_hbr:+.6f} Ha "
        f"({((rel_shift_hbr) * _UREG.hartree).to('eV').magnitude:+.2f} eV)"
    )
    print(f"  DLU-X2C err : {dlu_err_mha:+.4f} mHa")


if __name__ == "__main__":
    main()
