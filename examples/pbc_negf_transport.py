"""Periodic quantum transport (NEGF T(E) and I(V)) and DFT+U correlated solids."""

from __future__ import annotations

import gdft
import numpy as np
import pint
from gdft import dft

_UREG = pint.UnitRegistry()
_UREG.enable_contexts("energy", "spectroscopy", "boltzmann")
from gdft.pbc import corr_solid, negf


def main() -> None:
    """Evaluate ballistic NEGF transmission and I(V) plus Dudarev DFT+U and linear-response U."""
    t_hop = -0.10
    h0 = np.array([[0.0]], dtype=np.complex128)
    h1 = np.array([[t_hop]], dtype=np.complex128)
    h_dev = np.array([[0.02]], dtype=np.complex128)
    v_coup = np.array([[0.8 * t_hop]], dtype=np.complex128)

    calc = negf.NEGF(
        h_d=h_dev, hl0=h0, hl1=h1, v_dl=v_coup, hr0=h0, hr1=h1, v_dr=v_coup
    )
    energies = np.linspace(-0.18, 0.18, 19)
    spec = calc.spectrum(energies, return_channels=True)
    g_ef = calc.conductance(0.0)
    biases = np.array([0.0, 0.02, 0.05, 0.10])
    iv_cur = calc.iv(0.0, biases)
    assert np.all(np.isfinite(spec.trans)) and np.all(np.isfinite(iv_cur))

    occ = np.diag([0.85, 0.85, 0.15, 0.15, 0.10])
    e_u, v_u = corr_solid.dftu_dudarev(occ, u_eff=0.18)

    mol_h2 = gdft.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", unit="Angstrom")
    mf_pbe = dft.RKS(mol_h2, xc="pbe").run()
    lr_res = corr_solid.lr_dft(mf_pbe, sites=[0])
    assert np.isfinite(e_u) and np.all(np.isfinite(v_u))

    print("NEGF quantum transport (1D resonant-level junction)")
    print(f"  T(E_F)       : {float(spec.trans[len(energies) // 2]):.4f}")
    print(f"  G(E_F)       : {float(g_ef):.4f} G0")
    print(f"  I(V) current : {np.round(iv_cur, 6).tolist()} a.u.")
    print("Correlated solids DFT+U (Dudarev and linear-response U)")
    print(
        f"  E(DFT+U)     : {e_u:+.6f} Ha "
        f"({((e_u) * _UREG.hartree).to('eV').magnitude:+.3f} eV, max|V_U| = {float(np.max(np.abs(v_u))):.4f} Ha)"
    )
    print(f"  LR-U value   : {float(np.asarray(lr_res['u_site']).ravel()[0]):.4f} Ha")


if __name__ == "__main__":
    main()
