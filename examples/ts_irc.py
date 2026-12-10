"""Transition-state optimization, imaginary-mode verification, and IRC following."""

from __future__ import annotations

import gdft
import numpy as np
import pint
from gdft import dft, geomopt

_UREG = pint.UnitRegistry()
_UREG.enable_contexts("energy", "spectroscopy", "boltzmann")


def main() -> None:
    """Locate the HCN/HNC isomerization saddle point and follow the bidirectional IRC."""
    mol_guess = gdft.M(
        atom="""
            C  -0.580000   0.000000   0.000000
            N   0.580000   0.000000   0.000000
            H   0.050000   1.120000   0.000000
        """,
        basis="6-31g**",
        unit="Angstrom",
    )

    mf_guess = dft.RKS(mol_guess, xc="pbe")
    ts_res = geomopt.Optimizer(mf_guess, ts=True, max_steps=40, calcfc=True).run()
    assert ts_res.converged and np.isfinite(ts_res.e_tot)

    mf_ts = dft.RKS(ts_res.mol, xc="pbe").run()
    hess = mf_ts.Hessian().run()
    freqs = np.sort(np.asarray(hess.freq_cm, dtype=np.float64))
    imag_modes = freqs[freqs < -50.0]
    assert len(imag_modes) == 1

    _s_pts, e_pts, _xyz_pts = geomopt.IRC(
        mf_ts, direction=0, max_points=6, step_size=0.15, has_ts_or_hess=True
    ).kernel()
    energies = np.asarray(e_pts, dtype=np.float64)
    assert len(energies) >= 3 and np.all(np.isfinite(energies))
    drop_kcal = (
        ((float(ts_res.e_tot - np.min(energies))) * _UREG.hartree)
        .to("kcal/mol")
        .magnitude
    )

    print("HCN/HNC transition state (pbe / sto-3g)")
    print(f"  TS converged : {ts_res.converged} ({ts_res.nsteps} steps)")
    print(f"  E(TS)        : {ts_res.e_tot:.8f} Ha")
    print(f"  imag mode    : {imag_modes[0]:.1f} cm^-1")
    print("Intrinsic reaction coordinate")
    print(f"  IRC points   : {len(energies)}")
    print(f"  E_min(IRC)   : {float(np.min(energies)):.8f} Ha")
    print(f"  barrier drop : {drop_kcal:.3f} kcal/mol")


if __name__ == "__main__":
    main()
