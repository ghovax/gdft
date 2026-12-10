"""Breit-Pauli spin-orbit coupling (SOC) and heavy-element ECP relativistic DFT."""

from __future__ import annotations

import gdft
import numpy as np
import pint
from gdft import dft, scf, tdscf

_UREG = pint.UnitRegistry()
_UREG.enable_contexts("energy", "spectroscopy", "boltzmann")

_FORMALDEHYDE = """
    C   0.000000   0.000000  -0.528800
    O   0.000000   0.000000   0.675600
    H   0.000000   0.937700  -1.116000
    H   0.000000  -0.937700  -1.116000
"""


def main() -> None:
    """Evaluate El-Sayed singlet-triplet SOC couplings and 5d-metal ECP single point."""
    mol_ch2o = gdft.M(atom=_FORMALDEHYDE, basis="def2-svp", unit="Angstrom")
    mf_ch2o = scf.RHF(mol_ch2o).run()
    assert mf_ch2o.converged

    _, rms_somf = tdscf.soc_matrix(mf_ch2o, mode="somf", nstates=3, tda=True)
    _, rms_bp1e = tdscf.soc_matrix(mf_ch2o, mode="bp1e", nstates=3, tda=True)
    assert np.all(np.isfinite(rms_somf)) and float(rms_somf[1, 1]) > 30.0

    mol_auh = gdft.M(
        atom="Au 0 0 0; H 0 0 1.524",
        basis={"Au": "def2-svp", "H": "def2-svp"},
        ecp={"Au": "def2-svp"},
        unit="Angstrom",
    )
    mf_auh = dft.RKS(mol_auh, xc="pbe0").run()
    assert mf_auh.converged and np.isfinite(mf_auh.e_tot)
    dip_auh = float(np.linalg.norm(mf_auh.dip_moment(unit="Debye")))

    print("Spin-orbit coupling on formaldehyde (El-Sayed rule, cm^-1)")
    print(f"  SOMF <S1|H_SO|T1> : {float(rms_somf[1, 0]):.3f} cm^-1")
    print(f"  SOMF <S1|H_SO|T2> : {float(rms_somf[1, 1]):.3f} cm^-1")
    print(f"  BP1E <S1|H_SO|T2> : {float(rms_bp1e[1, 1]):.3f} cm^-1")
    print("5d heavy-element ECP complex AuH (pbe0 / def2-svp + def2-ecp)")
    print(
        f"  E(AuH)            : {mf_auh.e_tot:.8f} Ha ({((mf_auh.e_tot) * _UREG.hartree).to('eV').magnitude:.2f} eV)"
    )
    print(f"  dipole norm       : {dip_auh:.4f} Debye")


if __name__ == "__main__":
    main()
