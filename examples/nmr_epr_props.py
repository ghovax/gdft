"""GIAO NMR chemical shieldings, EPR hyperfine/g-tensors, dipole, and polarizability."""

from __future__ import annotations

import gdft
import numpy as np
from gdft import dft, prop, x2c

_METHANOL = """
    C  -0.660000   0.000000   0.000000
    O   0.760000   0.000000   0.000000
    H  -1.050000   1.020000   0.000000
    H  -1.050000  -0.510000   0.890000
    H  -1.050000  -0.510000  -0.890000
    H   1.120000   0.890000   0.000000
"""


def main() -> None:
    """Compute GIAO NMR shieldings, dipole, polarizability, and radical EPR tensors."""
    mol_meoh = gdft.M(atom=_METHANOL, basis="def2-svp", unit="Angstrom")
    mf_meoh = dft.RKS(mol_meoh, xc="pbe").run()
    assert mf_meoh.converged

    nmr_res = prop.NMR(mf_meoh).run()
    pol_res = prop.Polarizability(mf_meoh).run()
    iso_pol = float(np.trace(pol_res.polarizability()) / 3.0)
    dip_debye = float(np.linalg.norm(mf_meoh.dip_moment(unit="Debye")))
    assert np.all(np.isfinite(nmr_res.nmr_iso)) and np.isfinite(iso_pol)

    mol_rad = gdft.M(
        atom="O 0 0 0; H 0 0 0.97", basis="def2-svp", spin=1, unit="Angstrom"
    )
    g_res = x2c.epr_gtensor(mol_rad)
    hfc_res = x2c.epr_hyperfine(mol_rad)

    print("Methanol NMR, dipole, and polarizability (pbe / def2-svp)")
    for idx, sym in enumerate(mol_meoh.elements):
        print(
            f"  {sym}{idx:<2d} shielding : iso = {float(nmr_res.nmr_iso[idx]):+8.2f} ppm, "
            f"aniso = {float(nmr_res.nmr_aniso[idx]):+8.2f} ppm"
        )
    print(f"  dipole norm     : {dip_debye:.4f} Debye")
    print(f"  iso polar       : {iso_pol:.4f} a.u.")
    print("Hydroxyl radical EPR tensors (def2-svp, spin=1)")
    g_vals = np.asarray(g_res["g_princ"], dtype=np.float64)
    a_iso = np.asarray(hfc_res["a_iso_mhz"], dtype=np.float64)
    assert np.all(np.isfinite(g_vals)) and np.all(np.isfinite(a_iso))
    print(f"  g principal     : {np.round(g_vals, 6).tolist()}")
    print(f"  A_iso (MHz)     : {np.round(a_iso, 2).tolist()}")


if __name__ == "__main__":
    main()
