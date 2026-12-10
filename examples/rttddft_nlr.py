"""Real-time TD-DFT dipole propagation and quadratic/cubic nonlinear optical response."""

from __future__ import annotations

import gdft
import numpy as np
import pint
from gdft import dft, nlr, rttddft

_UREG = pint.UnitRegistry()
_UREG.enable_contexts("energy", "spectroscopy", "boltzmann")

_H2O2_CHIRAL = """
    O   0.000000   0.716000  -0.056000
    O   0.000000  -0.716000  -0.056000
    H   0.816000   0.922000   0.448000
    H  -0.816000  -0.922000   0.448000
"""


def main() -> None:
    """Run RT-TDDFT delta-kick propagation and nonlinear optical beta/gamma/ECD response."""
    mol = gdft.M(atom=_H2O2_CHIRAL, basis="6-31+g*", unit="Angstrom")
    mf = dft.RKS(mol, xc="pbe").run()
    assert mf.converged

    rt_res = rttddft.RTTDDFT(
        mf,
        dt=0.08,
        n_steps=120,
        field_type=rttddft.FIELD_DELTA,
        field_amp=1.0e-3,
        field_pol=(0.0, 0.0, 1.0),
        damp_gamma=0.01,
    ).run()
    assert np.all(np.isfinite(rt_res.dipole))
    peaks_ha = rt_res.peak_energies(n_peaks=3, min_freq=0.1)
    peaks_ev = (
        ((peaks_ha) * _UREG.hartree).to("eV").magnitude
        if len(peaks_ha)
        else np.empty(0)
    )

    drv = nlr.NLR(mf)
    beta_static = drv.beta(0.0, 0.0)
    beta_shg = drv.shg(0.04282)
    gamma_res = drv.gamma()
    tpa_res = drv.tpa_cd(n_states=3)

    assert np.all(np.isfinite(beta_static.beta))
    assert np.all(np.isfinite(gamma_res.gamma))

    print("Real-time TD-DFT propagation (pbe / sto-3g, H2O2)")
    print(f"  steps           : {rt_res.dipole.shape[0]} (dt = 0.08 a.u.)")
    print(f"  peak energies   : {np.round(peaks_ev, 3).tolist()} eV")
    print("Nonlinear optical response (beta, SHG, gamma, TPA/ECD)")
    print(f"  beta_vec static : {float(beta_static.beta_tot):.4f} a.u.")
    print(f"  beta_vec SHG    : {float(beta_shg.beta_tot):.4f} a.u.")
    print(f"  gamma_iso       : {float(gamma_res.gamma_iso):.4f} a.u.")
    print(f"  ECD rotatory R  : {np.round(tpa_res.rot_len[:3], 4).tolist()} a.u.")


if __name__ == "__main__":
    main()
