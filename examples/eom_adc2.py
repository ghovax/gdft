"""Correlated excited states via EOM-EE-CCSD, IP/EA-EOM-CCSD, and DF-ADC(2)."""

from __future__ import annotations

import gdft
import numpy as np
import pint
from gdft import cc, scf, tdscf

_UREG = pint.UnitRegistry()
_UREG.enable_contexts("energy", "spectroscopy", "boltzmann")


def main() -> None:
    """Compute correlated vertical excitation, ionization, and electron affinity spectra."""
    mol = gdft.M(
        atom="""
            O  0.000000  0.000000  0.117300
            H  0.000000  0.757200 -0.469200
            H  0.000000 -0.757200 -0.469200
        """,
        basis="def2-svpd",
        unit="Angstrom",
    )
    mf = scf.RHF(mol).run()
    assert mf.converged

    my_cc = cc.CCSD(mf, frozen=1).run()
    e_ee, _ = my_cc.eomee_ccsd_singlet(nroots=3)
    e_ip, _ = my_cc.eomip_ccsd(nroots=1)
    e_ea, _ = my_cc.eomea_ccsd(nroots=1)

    adc_s = tdscf.ADC2(mf, nstates=3, singlet=True, frozen=1).run()
    adc_t = tdscf.ADC2(mf, nstates=2, singlet=False, triplet=True, frozen=1).run()
    osc_s = adc_s.oscillator_strength()

    assert len(e_ee) == 3 and np.all(np.isfinite(e_ee))
    assert np.all(np.isfinite(adc_s.e)) and np.all(np.isfinite(adc_t.e))

    print("Correlated excited states on H2O (def2-svp, frozen=1)")
    print(
        f"  EOM-EE-CCSD S1-S3 : {np.round(((e_ee) * _UREG.hartree).to('eV').magnitude, 4).tolist()} eV"
    )
    print(
        f"  IP-EOM-CCSD       : {float(((e_ip[0]) * _UREG.hartree).to('eV').magnitude):.4f} eV"
    )
    print(
        f"  EA-EOM-CCSD       : {float(((e_ea[0]) * _UREG.hartree).to('eV').magnitude):.4f} eV"
    )
    print(
        f"  DF-ADC(2) S1-S3   : {np.round(((adc_s.e) * _UREG.hartree).to('eV').magnitude, 4).tolist()} eV"
    )
    print(f"  DF-ADC(2) f_osc   : {np.round(osc_s[:3], 4).tolist()}")
    print(
        f"  DF-ADC(2) T1-T2   : {np.round(((adc_t.e) * _UREG.hartree).to('eV').magnitude, 4).tolist()} eV"
    )


if __name__ == "__main__":
    main()
