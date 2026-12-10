"""TDA and TD-DFT singlet/triplet excitations, CPCM solvatochromism, and gradients."""

from __future__ import annotations

import gdft
import numpy as np
import pint
from gdft import dft, grad, solvent, tdscf

_UREG = pint.UnitRegistry()
_UREG.enable_contexts("energy", "spectroscopy", "boltzmann")

_FORMALDEHYDE = """
    C   0.000000   0.000000  -0.528800
    O   0.000000   0.000000   0.675600
    H   0.000000   0.937700  -1.116000
    H   0.000000  -0.937700  -1.116000
"""


def main() -> None:
    """Compute formaldehyde singlet/triplet vertical spectra, CPCM shift, and S1 forces."""
    mol = gdft.M(atom=_FORMALDEHYDE, basis="jul-cc-pvdz", unit="Angstrom")
    mf_gas = dft.RKS(mol, xc="pbe0").run()
    assert mf_gas.converged

    tda_s = tdscf.TDA(mf_gas, nstates=3).run()
    td_s = tdscf.TDDFT(mf_gas, nstates=3).run()
    td_t = tdscf.TDA(mf_gas, nstates=2)
    td_t.singlet = False
    td_t.run()

    mf_aq = solvent.CPCM(dft.RKS(mol, xc="pbe0"), solvent="water").run()
    assert mf_aq.converged
    td_aq = tdscf.TDDFT(mf_aq, nstates=3).run()

    g_s1 = grad.Gradients(mf_gas, root=1, root_tda=True).kernel()
    assert np.all(np.isfinite(g_s1))

    e_s1_gas = ((float(td_s.e[0])) * _UREG.hartree).to("eV").magnitude
    e_s1_aq = ((float(td_aq.e[0])) * _UREG.hartree).to("eV").magnitude
    e_t1_gas = ((float(td_t.e[0])) * _UREG.hartree).to("eV").magnitude
    shift_ev = e_s1_aq - e_s1_gas

    print("Formaldehyde excited states (pbe0 / def2-svp)")
    print(
        f"  TDA S1-S3 (eV)  : {np.round(((tda_s.e) * _UREG.hartree).to('eV').magnitude, 4).tolist()}"
    )
    print(
        f"  TD  S1-S3 (eV)  : {np.round(((td_s.e) * _UREG.hartree).to('eV').magnitude, 4).tolist()}"
    )
    print(f"  TDA T1    (eV)  : {e_t1_gas:.4f} eV")
    print(f"  CPCM S1   (eV)  : {e_s1_aq:.4f} eV (shift = {shift_ev:+.4f} eV)")
    print(f"  S1 grad max|g|  : {float(np.max(np.abs(g_s1))):.6f} Ha/bohr")


if __name__ == "__main__":
    main()
