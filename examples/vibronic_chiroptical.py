"""Chiroptical spectroscopy: optical rotation (ORD), ECD, TPA, and MCD response."""

from __future__ import annotations

import gdft
import numpy as np
import pint
from gdft import dft, nlr

_UREG = pint.UnitRegistry()
_UREG.enable_contexts("energy", "spectroscopy", "boltzmann")

_H2O2_CHIRAL = """
    O   0.000000   0.716000  -0.056000
    O   0.000000  -0.716000  -0.056000
    H   0.816000   0.922000   0.448000
    H  -0.816000  -0.922000   0.448000
"""


def main() -> None:
    """Compute optical rotation dispersion, ECD rotatory strengths, TPA, and MCD B-terms."""
    mol = gdft.M(atom=_H2O2_CHIRAL, basis="def2-svp", unit="Angstrom")
    mf = dft.RKS(mol, xc="pbe").run()
    assert mf.converged

    drv = nlr.NLR(mf)
    ord_len = drv.ord(0.07732, gauge="length")
    ord_vel = drv.ord(0.07732, gauge="velocity")
    spec = drv.tpa_cd(n_states=4)

    assert np.isfinite(ord_len.specific_rotation) and np.isfinite(
        ord_vel.specific_rotation
    )
    assert np.all(np.isfinite(spec.exc_e)) and np.all(np.isfinite(spec.rot_len))

    exc_ev = ((spec.exc_e) * _UREG.hartree).to("eV").magnitude
    print("Chiroptical response on chiral H2O2 (pbe / def2-svp)")
    print(
        f"  ORD [alpha]_D  : length={ord_len.specific_rotation:+.2f}, "
        f"velocity={ord_vel.specific_rotation:+.2f} deg/(dm g/cm^3)"
    )
    print(f"  S1-S4 (eV)     : {np.round(exc_ev[:4], 3).tolist()}")
    print(f"  ECD R_len      : {np.round(spec.rot_len[:4], 4).tolist()} a.u.")
    print(f"  TPA sigma_lin  : {np.round(spec.tpa_lin[:4], 4).tolist()} a.u.")
    print(f"  MCD B-terms    : {np.round(spec.mcd_b[:4], 4).tolist()} a.u.")


if __name__ == "__main__":
    main()
