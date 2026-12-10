"""Multireference CASSCF, DMRG, SHCI, and XMS-CASPT2 for bond dissociation."""

from __future__ import annotations

import gdft
import numpy as np
import pint
from gdft import mcscf, scf

_UREG = pint.UnitRegistry()
_UREG.enable_contexts("energy", "spectroscopy", "boltzmann")


def main() -> None:
    """Treat stretched H2 and LiF ionic/covalent avoided crossings with multireference methods."""
    mol_h2 = gdft.M(atom="H 0 0 0; H 0 0 2.0", basis="cc-pvdz", unit="Angstrom")
    mf_h2 = scf.RHF(mol_h2).run()
    assert mf_h2.converged

    mc_cas = mcscf.CASSCF(mf_h2, ncas=2, nelecas=2).run()
    mc_dmrg = mcscf.CASSCF(mf_h2, ncas=2, nelecas=2).DMRG().run()
    mc_shci = mcscf.CASSCF(mf_h2, ncas=2, nelecas=2).SHCI().run()
    assert np.isclose(mc_cas.e_tot, mc_dmrg.e_tot, atol=1e-5)
    assert np.isclose(mc_cas.e_tot, mc_shci.e_tot, atol=1e-5)

    mol_lif = gdft.M(atom="Li 0 0 0; F 0 0 2.2", basis="sto-3g", unit="Angstrom")
    mf_lif = scf.RHF(mol_lif).run()
    assert mf_lif.converged
    xms = mcscf.XMSCASPT2(mf_lif, ncas=2, nelecas=2, nstates=2, shift_imag=0.15).run()
    e_states = np.asarray(xms.e_tot, dtype=np.float64)
    assert len(e_states) == 2 and np.all(np.isfinite(e_states))
    gap_ev = ((float(e_states[1] - e_states[0])) * _UREG.hartree).to("eV").magnitude

    print("Stretched H2 multireference (r = 2.0 Angstrom, cc-pvdz)")
    print(f"  RHF         : {mf_h2.e_tot:.8f} Ha")
    print(f"  CASSCF(2,2) : {mc_cas.e_tot:.8f} Ha")
    print(f"  DMRG(2,2)   : {mc_dmrg.e_tot:.8f} Ha")
    print(f"  SHCI(2,2)   : {mc_shci.e_tot:.8f} Ha")
    print("Stretched LiF XMS-CASPT2 (r = 2.2 Angstrom, sto-3g, 2 states)")
    print(
        f"  S0, S1      : {np.round(e_states, 6).tolist()} Ha (gap = {gap_ev:.3f} eV)"
    )


if __name__ == "__main__":
    main()
