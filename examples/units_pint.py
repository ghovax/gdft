"""Standard Pint UnitRegistry conversions and native Pint Quantity boundaries."""

from __future__ import annotations

import gdft
import numpy as np
import pint
from gdft import dft


def main() -> None:
    """Compute HCN isomerization energetics and convert across chemical unit systems."""
    ureg = pint.UnitRegistry()
    ureg.enable_contexts("energy", "spectroscopy", "boltzmann")

    mol_hcn = gdft.M(
        atom=[
            ("H", np.array([0.0, 0.0, -1.066]) * ureg.angstrom),
            ("C", np.array([0.0, 0.0, 0.0]) * ureg.angstrom),
            ("N", np.array([0.0, 0.0, 1.153]) * ureg.angstrom),
        ],
        basis="def2-svp",
    )
    mol_hnc = gdft.M(
        atom="H 0 0 2.165; C 0 0 0.0; N 0 0 1.170",
        basis="def2-svp",
        unit=ureg.angstrom,
    )
    mf_hcn = dft.RKS(mol_hcn, xc="pbe").run()
    mf_hnc = dft.RKS(mol_hnc, xc="pbe").run()
    assert mf_hcn.converged and mf_hnc.converged

    de = float(mf_hnc.e_tot - mf_hcn.e_tot) * ureg.hartree
    de_ev = de.to("eV")
    de_kcal = de.to("kcal/mol")
    de_kj = de.to("kJ/mol")
    de_cm = de.to("cm^-1")

    r_cn = 1.153 * ureg.angstrom
    r_cn_bohr = r_cn.to("bohr")
    dip = (
        float(np.linalg.norm(mf_hcn.dip_moment(unit="au")))
        * ureg.elementary_charge
        * ureg.bohr
    )
    dip_debye = dip.to("debye")
    kt_ha = (298.15 * ureg.kelvin).to("hartree")

    assert np.isfinite(de.magnitude) and de.magnitude > 0.0
    assert np.isclose(r_cn_bohr.magnitude, 1.153 / 0.529177210903, rtol=1e-8)

    print("HCN/HNC isomerization energetics (pbe / def2-svp)")
    print(f"  dE (Ha)       : {de.magnitude:+.8f} Ha")
    print(f"  dE (eV)       : {de_ev.magnitude:+.6f} eV")
    print(f"  dE (kcal/mol) : {de_kcal.magnitude:+.4f} kcal/mol")
    print(f"  dE (kJ/mol)   : {de_kj.magnitude:+.4f} kJ/mol")
    print(f"  dE (cm^-1)    : {de_cm.magnitude:+.2f} cm^-1")
    print("Dimensional conversions")
    print(f"  r(C-N)        : {r_cn:.4f} = {r_cn_bohr:.6f}")
    print(f"  HCN dipole    : {dip.magnitude:.4f} e*bohr = {dip_debye:.4f}")
    print(f"  kT (298.15 K) : {kt_ha.magnitude:.6e} Ha")
    print(f"  Quantity dE   : {de_ev:.6f} ({de_kcal.to('kJ/mol'):.4f})")


if __name__ == "__main__":
    main()
