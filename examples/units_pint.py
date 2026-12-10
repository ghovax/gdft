"""CODATA atomic-unit conversions and Pint dimensional analysis."""

from __future__ import annotations

import gdft
import numpy as np
from gdft import dft, units


def main() -> None:
    """Compute HCN isomerization energetics and convert across chemical unit systems."""
    mol_hcn = gdft.M(
        atom="H 0 0 -1.066; C 0 0 0.0; N 0 0 1.153",
        basis="def2-svp",
        unit="Angstrom",
    )
    mol_hnc = gdft.M(
        atom="H 0 0 2.165; C 0 0 0.0; N 0 0 1.170",
        basis="def2-svp",
        unit="Angstrom",
    )
    mf_hcn = dft.RKS(mol_hcn, xc="pbe").run()
    mf_hnc = dft.RKS(mol_hnc, xc="pbe").run()
    assert mf_hcn.converged and mf_hnc.converged

    de_ha = float(mf_hnc.e_tot - mf_hcn.e_tot)
    de_ev = units.from_au(de_ha, "eV")
    de_kcal = units.from_au(de_ha, "kcal/mol")
    de_kj = units.from_au(de_ha, "kJ/mol")
    de_cm = units.from_au(de_ha, "cm^-1")

    r_cn_ang = 1.153
    r_cn_bohr = units.to_au(r_cn_ang, "Angstrom")
    dip_au = float(np.linalg.norm(mf_hcn.dip_moment(unit="au")))
    dip_debye = units.from_au(dip_au, "Debye")
    kt_ha = units.to_au(298.15, "K")

    q_de = units.quantity(de_ha, "hartree")
    q_r = units.quantity(r_cn_ang, "angstrom")
    assert np.isfinite(de_ha) and de_ha > 0.0
    assert np.isclose(r_cn_bohr, r_cn_ang * units.BOHR_PER_ANG, rtol=1e-12)

    print("HCN/HNC isomerization energetics (pbe / def2-svp)")
    print(f"  dE (Ha)       : {de_ha:+.8f} Ha")
    print(f"  dE (eV)       : {de_ev:+.6f} eV")
    print(f"  dE (kcal/mol) : {de_kcal:+.4f} kcal/mol")
    print(f"  dE (kJ/mol)   : {de_kj:+.4f} kJ/mol")
    print(f"  dE (cm^-1)    : {de_cm:+.2f} cm^-1")
    print("Dimensional conversions")
    print(f"  r(C-N)        : {r_cn_ang:.4f} Angstrom = {r_cn_bohr:.6f} bohr")
    print(f"  HCN dipole    : {dip_au:.4f} a.u. = {dip_debye:.4f} Debye")
    print(f"  kT (298.15 K) : {kt_ha:.6e} Ha")
    print(f"  Pint active   : {units.has_pint()}")
    print(
        f"  Quantity dE   : {q_de.to('eV')} ({units.quantity(de_kcal, 'kcal/mol').to('kJ/mol')})"
    )
    print(f"  Quantity r    : {q_r.to('bohr')}")


if __name__ == "__main__":
    main()
