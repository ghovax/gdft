"""External Pint UnitRegistry interoperability and duck-typed Quantity inputs."""

from __future__ import annotations

import gdft
import numpy as np
import pint
from gdft import dft, hessian


def main() -> None:
    """Pass pint.Quantity inputs into gdft and convert atomic-unit outputs."""
    ureg = pint.UnitRegistry()
    ureg.enable_contexts("energy", "spectroscopy", "boltzmann")

    # 1. Duck-typed coordinate quantities (angstrom tuples, nm arrays, and pint.Unit)
    mol_hcn = gdft.M(
        atom=[
            ("H", (0.0, 0.0, -1.066) * ureg.angstrom),
            ("C", (0.0, 0.0, 0.0) * ureg.angstrom),
            ("N", (0.0, 0.0, 1.153) * ureg.angstrom),
        ],
        basis="def2-svp",
    )
    mol_hcn_nm = gdft.M(
        atom=[
            ("H", np.array([0.0, 0.0, -0.1066]) * ureg.nm),
            ("C", np.array([0.0, 0.0, 0.0]) * ureg.nm),
            ("N", np.array([0.0, 0.0, 0.1153]) * ureg.nm),
        ],
        basis="def2-svp",
    )
    mol_hnc = gdft.M(
        atom="H 0 0 2.165; C 0 0 0.0; N 0 0 1.170",
        basis="def2-svp",
        unit=ureg.angstrom,
    )

    mf_hcn = dft.RKS(mol_hcn, xc="pbe").run()
    mf_hcn_nm = dft.RKS(mol_hcn_nm, xc="pbe").run()
    mf_hnc = dft.RKS(mol_hnc, xc="pbe").run()
    assert mf_hcn.converged and mf_hcn_nm.converged and mf_hnc.converged
    assert abs(mf_hcn.e_tot - mf_hcn_nm.e_tot) < 1e-12

    # 2. Duck-typed set_geom_ update in nanometers
    coords_shifted_nm = mol_hcn.atom_coords(unit=ureg.nm) + np.array(
        [[0.0, 0.0, -0.002], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    )
    mol_stretched = mol_hcn.set_geom_(coords_shifted_nm * ureg.nm, inplace=False)
    assert np.allclose(
        mol_stretched.atom_coords(unit=ureg.nm), coords_shifted_nm, atol=1e-12
    )

    # 3. Duck-typed temperature and pressure quantities in Hessian and RRHO thermo
    hess_pint = mf_hcn.Hessian(
        temp_k=ureg.Quantity(25.0, "degC"),
        press_atm=1.01325 * ureg.bar,
    ).run()
    hess_raw = mf_hcn.Hessian(temp_k=298.15, press_atm=1.0).run()
    assert abs(hess_pint.g_thermal - hess_raw.g_thermal) < 1e-12

    harm = hessian.thermo.harmonic_analysis(mol_hcn, hess_pint.de)
    thermo_pint = hessian.thermo.thermo(
        mf_hcn,
        harm["freq_au"],
        temperature=ureg.Quantity(25.0, "degC"),
        pressure=1.0 * ureg.atm,
    )
    thermo_raw = hessian.thermo.thermo(
        mf_hcn, harm["freq_au"], temperature=298.15, pressure=101325.0
    )
    assert abs(thermo_pint["G_tot"][0] - thermo_raw["G_tot"][0]) < 1e-12

    # 4. External Pint conversions on atomic-unit outputs
    de = float(mf_hnc.e_tot - mf_hcn.e_tot) * ureg.hartree
    de_ev = de.to("eV")
    de_kcal = de.to("kcal/mol")
    de_kj = de.to("kJ/mol")
    de_cm = de.to("cm^-1")
    zpe_kcal = (hess_pint.zpe * ureg.hartree).to("kcal/mol")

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
    print("Duck-typed Hessian and RRHO thermochemistry (25 degC, 1.01325 bar)")
    print(f"  ZPE           : {zpe_kcal.magnitude:.4f} kcal/mol")
    print(f"  G_tot (298 K) : {thermo_pint['G_tot'][0]:.8f} Ha")
    print("Dimensional conversions")
    print(f"  r(C-N)        : {r_cn:.4f} = {r_cn_bohr:.6f}")
    print(f"  HCN dipole    : {dip.magnitude:.4f} e*bohr = {dip_debye:.4f}")
    print(f"  kT (298.15 K) : {kt_ha.magnitude:.6e} Ha")


if __name__ == "__main__":
    main()
