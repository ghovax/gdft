"""Continuum solvation (CPCM/SMD), GIAO NMR, polarizability, ALMO-EDA, and DF-SAPT0."""

from __future__ import annotations

import gdft
import numpy as np
from gdft import almo, dft, prop, sapt, solvent, units


def main() -> None:
    """Demonstrate solvation, NMR, polarizability, ALMO-EDA, and SAPT0 workflows."""
    mol_h2o = gdft.M(
        atom="""
            O  0.000000  0.000000  0.117300
            H  0.000000  0.757200 -0.469200
            H  0.000000 -0.757200 -0.469200
        """,
        basis="def2-svp",
        unit="Angstrom",
    )

    # 1. Continuum solvation comparison: gas phase vs CPCM vs SMD
    mf_gas = dft.RKS(mol_h2o, xc="b3lyp").run()
    mf_cpcm = solvent.CPCM(dft.RKS(mol_h2o, xc="b3lyp"), solvent="water").run()
    mf_smd = solvent.SMD(dft.RKS(mol_h2o, xc="b3lyp"), solvent="water").run()
    assert mf_gas.converged and mf_cpcm.converged and mf_smd.converged

    dg_cpcm = units.from_au(mf_cpcm.e_tot - mf_gas.e_tot, "kcal/mol")
    dg_smd = units.from_au(mf_smd.e_tot - mf_gas.e_tot, "kcal/mol")

    print("=== Continuum Solvation (H2O, b3lyp/def2-svp) ===")
    print(f"Gas phase     : {mf_gas.e_tot:.8f} Ha")
    print(
        f"CPCM (water)  : {mf_cpcm.e_tot:.8f} Ha   (dG_solv = {dg_cpcm:+.2f} kcal/mol)"
    )
    print(f"SMD  (water)  : {mf_smd.e_tot:.8f} Ha   (dG_solv = {dg_smd:+.2f} kcal/mol)")

    # 2. Dipole moment, static dipole polarizability, and GIAO NMR shieldings
    dip = mf_gas.dip_moment(unit="Debye")
    polar = prop.polarizability.Polarizability(mf_gas).polarizability()
    iso_polar = float(np.trace(polar) / 3.0)
    nmr_iso = prop.nmr.NMR(mf_gas).kernel()
    assert np.all(np.isfinite(polar)) and np.all(np.isfinite(nmr_iso))

    print("\n=== Molecular Properties (H2O, b3lyp/def2-svp) ===")
    print(f"Dipole norm          : {float(np.linalg.norm(dip)):.4f} Debye")
    print(f"Isotropic polariz.   : {iso_polar:.4f} a.u.")
    for sym, sigma in zip(["O", "H", "H"], nmr_iso, strict=True):
        print(f"GIAO NMR shielding {sym} : {float(sigma):7.2f} ppm")

    # 3. Water dimer interaction analysis: ALMO-EDA and DF-SAPT0
    atom_a = """
        O -1.4500  0.0000  0.0000
        H -0.4900  0.0000  0.0000
        H -1.7500  0.9000  0.0000
    """
    atom_b = """
        O  1.4500  0.0000  0.0000
        H  1.8000 -0.4500  0.7600
        H  1.8000 -0.4500 -0.7600
    """
    mol_dimer = gdft.M(atom=atom_a + atom_b, basis="def2-svp", unit="Angstrom")
    mf_dimer = dft.RKS(mol_dimer, xc="b3lyp").run()
    eda = almo.ALMOEDA(mf_dimer, frags=[[0, 1, 2], [3, 4, 5]]).kernel()

    print("\n=== ALMO-EDA (Water Dimer, b3lyp/def2-svp, kcal/mol) ===")
    print(f"Frozen (E_frz)       : {units.from_au(eda.e_frz, 'kcal/mol'):+7.2f}")
    print(f"Polarization (E_pol) : {units.from_au(eda.e_pol, 'kcal/mol'):+7.2f}")
    print(f"Charge transfer      : {units.from_au(eda.e_ct, 'kcal/mol'):+7.2f}")
    print(f"Total interaction    : {units.from_au(eda.e_int, 'kcal/mol'):+7.2f}")

    mol_a = gdft.M(atom=atom_a, basis="def2-svp", unit="Angstrom")
    mol_b = gdft.M(atom=atom_b, basis="def2-svp", unit="Angstrom")
    sapt_res = sapt.SAPT(mol_a, mol_b, level="sapt0").kernel()

    print("\n=== DF-SAPT0 (Water Dimer, def2-svp, kcal/mol) ===")
    print(
        f"Electrostatics       : {units.from_au(sapt_res.e10_elst, 'kcal/mol'):+7.2f}"
    )
    print(
        f"Exchange             : {units.from_au(sapt_res.e10_exch, 'kcal/mol'):+7.2f}"
    )
    print(
        f"Induction            : {units.from_au(sapt_res.e20_ind_r + sapt_res.e20_exch_ind_r + sapt_res.delta_hf, 'kcal/mol'):+7.2f}"
    )
    print(
        f"Dispersion           : {units.from_au(sapt_res.e20_disp + sapt_res.e20_exch_disp, 'kcal/mol'):+7.2f}"
    )
    print(f"Total SAPT0          : {units.from_au(sapt_res.e_tot, 'kcal/mol'):+7.2f}")


if __name__ == "__main__":
    main()
