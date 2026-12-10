"""Picture-change-free X2C hyperfine couplings, zero-field splitting (ZFS), and DKH2."""

from __future__ import annotations

import gdft
import numpy as np
from gdft import scf, x2c


def main() -> None:
    """Compare DKH2/X2C energies, X2C hyperfine couplings on OH, and ZFS on triplet O2."""
    mol_oh = gdft.M(
        atom="O 0 0 0; H 0 0 0.97", basis="def2-svp", spin=1, unit="Angstrom"
    )
    mf_nr = scf.UHF(mol_oh).run()
    mf_dkh = x2c.dkh2(scf.UHF(mol_oh)).run()
    mf_x2c = x2c.sfx2c1e(scf.UHF(mol_oh)).run()
    assert mf_nr.converged and mf_dkh.converged and mf_x2c.converged

    hfc_nr = x2c.epr_hyperfine(mol_oh, x2c=False)
    hfc_x2c = x2c.epr_hyperfine(mol_oh, x2c=True)
    assert np.all(np.isfinite(hfc_x2c["a_iso_mhz"]))

    mol_o2 = gdft.M(
        atom="O 0 0 0; O 0 0 1.208", basis="def2-svp", spin=2, unit="Angstrom"
    )
    zfs = x2c.epr_zfs(mol_o2, use_cp_neese=True)
    assert np.isfinite(zfs["D_cm"]) and abs(zfs["D_cm"]) > 0.1

    print("Relativistic DKH2 and X2C hyperfine on OH radical (def2-svp)")
    print(f"  NR-UHF / DKH2 : {mf_nr.e_tot:.8f} Ha / {mf_dkh.e_tot:.8f} Ha")
    print(f"  SF-X2C-1e     : {mf_x2c.e_tot:.8f} Ha")
    print(f"  A_iso NR      : {np.round(hfc_nr['a_iso_mhz'], 2).tolist()} MHz")
    print(f"  A_iso X2C     : {np.round(hfc_x2c['a_iso_mhz'], 2).tolist()} MHz")
    print("Triplet O2 zero-field splitting (def2-svp, spin=2)")
    print(
        f"  D, E          : D = {float(zfs['D_cm']):+.4f} cm^-1, E = {float(zfs['E_cm']):+.4f} cm^-1"
    )


if __name__ == "__main__":
    main()
