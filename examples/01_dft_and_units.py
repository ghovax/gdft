"""RKS and UKS DFT single points with gdft.units and pint.Quantity conversions."""

from __future__ import annotations

import gdft
import numpy as np
from gdft import dft, units


def main() -> None:
    """Run closed-shell RKS and open-shell UKS single points and showcase unit conversions."""
    # 1. Closed-shell RKS single point on water (b3lyp / def2-svp)
    mol_h2o = gdft.M(
        atom="""
            O  0.000000  0.000000  0.117300
            H  0.000000  0.757200 -0.469200
            H  0.000000 -0.757200 -0.469200
        """,
        basis="def2-svp",
        charge=0,
        spin=0,
        unit="Angstrom",
    )
    mf_rks = dft.RKS(mol_h2o, xc="b3lyp").run()
    assert mf_rks.converged and np.isfinite(mf_rks.e_tot)

    nocc = int(np.sum(mf_rks.mo_occ > 0.5))
    homo_ha = float(mf_rks.mo_energy[nocc - 1])
    lumo_ha = float(mf_rks.mo_energy[nocc])
    gap_ha = lumo_ha - homo_ha
    dip_debye = mf_rks.dip_moment(unit="Debye")
    dip_au = units.to_au(dip_debye, "Debye")
    dip_norm_d = float(np.linalg.norm(dip_debye))

    print("=== Closed-Shell RKS (H2O, b3lyp/def2-svp) ===")
    print(f"Converged     : {mf_rks.converged}")
    print(f"Total energy  : {mf_rks.e_tot:.8f} Ha")
    print(f"HOMO-LUMO gap : {gap_ha:.6f} Ha ({units.from_au(gap_ha, 'eV'):.4f} eV)")
    print(
        f"Dipole moment : {dip_norm_d:.4f} Debye ({float(np.linalg.norm(dip_au)):.4f} e*a0)"
    )

    # 2. Open-shell UKS single point on hydroxyl radical (pbe / def2-svp)
    mol_oh = gdft.M(
        atom="O 0.0 0.0 0.0; H 0.0 0.0 0.970",
        basis="def2-svp",
        charge=0,
        spin=1,
        unit="Angstrom",
    )
    mf_uks = dft.UKS(mol_oh, xc="pbe").run()
    assert mf_uks.converged and np.isfinite(mf_uks.e_tot)

    print("\n=== Open-Shell UKS (OH radical, pbe/def2-svp) ===")
    print(f"Converged     : {mf_uks.converged}")
    print(f"Total energy  : {mf_uks.e_tot:.8f} Ha")

    # 3. Full showcase of gdft.units and pint.Quantity conversions
    print(f"\n=== Unit Conversions (pint active: {units.has_pint()}) ===")
    q_gap_ev = units.from_au(gap_ha, "eV", as_quantity=True)
    q_gap_kcal = units.from_au(gap_ha, "kcal/mol", as_quantity=True)
    q_gap_kj = units.from_au(gap_ha, "kJ/mol", as_quantity=True)
    print(f"Gap in eV       : {q_gap_ev:.4f}")
    print(f"Gap in kcal/mol : {q_gap_kcal:.2f}")
    print(f"Gap in kJ/mol   : {q_gap_kj:.2f}")

    # Round-trip length conversion: angstrom -> bohr -> angstrom
    r_oh_ang = units.quantity(0.9584, "Angstrom")
    r_oh_bohr = units.to_au(r_oh_ang)
    r_oh_back = units.from_au(r_oh_bohr, "Angstrom", as_quantity=True)
    print(f"O-H bond length : {r_oh_ang:.4f} = {r_oh_bohr:.6f} bohr = {r_oh_back:.4f}")

    # Thermal energy k_B * T at 298.15 K
    t_room = units.quantity(298.15, "K")
    kt_ha = units.to_au(t_room)
    kt_kcal = units.from_au(kt_ha, "kcal/mol")
    t_back_k = units.from_au(kt_ha, "K")
    print(
        f"k_B * T (298.15 K): {kt_ha:.8f} Ha ({kt_kcal:.4f} kcal/mol, round-trip {t_back_k:.2f} K)"
    )

    # Dipole round-trip
    q_dip = units.from_au(float(np.linalg.norm(dip_au)), "Debye", as_quantity=True)
    print(f"Dipole quantity : {q_dip:.4f}")


if __name__ == "__main__":
    main()
