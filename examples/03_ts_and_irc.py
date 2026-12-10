"""Transition-state optimization, Hessian verification, and IRC path following."""

from __future__ import annotations

import gdft
import numpy as np
from gdft import dft, geomopt, units


def main() -> None:
    """Locate the HCN/HNC isomerization TS, verify 1 imaginary mode, and follow the IRC."""
    # Near-saddle triangular guess for HCN / HNC isomerization
    mol_guess = gdft.M(
        atom="""
            C  0.0000  0.0000 -0.5850
            N  0.0000  0.0000  0.6050
            H  1.1500  0.0000  0.0500
        """,
        basis="sto-3g",
        unit="Angstrom",
    )

    # 1. Transition-state search with initial analytic Hessian (calcfc=1)
    mf_guess = dft.RKS(mol_guess, xc="pbe")
    opt = geomopt.Optimizer(mf_guess, ts=True, calcfc=1, max_steps=40)
    mol_ts = opt.kernel()
    assert opt.converged

    # 2. Analytic Hessian verification at the located saddle point
    mf_ts = dft.RKS(mol_ts, xc="pbe").run()
    assert mf_ts.converged and np.isfinite(mf_ts.e_tot)
    hess = mf_ts.Hessian().run()
    assert hess.converged and hess.freq_cm is not None
    assert hess.nimag == 1 and float(hess.freq_cm[0]) < 0.0

    print("=== Transition State Search (HCN/HNC, pbe/sto-3g) ===")
    print(f"TS converged     : {opt.converged}")
    print(f"TS energy        : {mf_ts.e_tot:.8f} Ha")
    print(f"Imaginary modes  : {hess.nimag}")
    print(f"Harmonic modes   : {[round(float(f), 1) for f in hess.freq_cm]} cm^-1")

    # 3. Intrinsic Reaction Coordinate (IRC) path following from the TS
    irc = geomopt.IRC(mf_ts, max_points=5, step_size=0.1, has_ts_or_hess=True)
    s_pts, e_pts, _geoms = irc.kernel()
    assert len(s_pts) > 0 and np.all(np.isfinite(e_pts))

    e_ref = float(mf_ts.e_tot)
    print("\n=== IRC Reaction Path ===")
    print(f"IRC points       : {len(s_pts)} (converged: {irc.converged})")
    for s_val, e_val in zip(s_pts, e_pts, strict=True):
        de_kcal = units.from_au(float(e_val) - e_ref, "kcal/mol")
        print(
            f"  s = {float(s_val):+6.3f} bohr*amu^(1/2)   "
            f"E = {float(e_val):.8f} Ha   dE = {de_kcal:+7.2f} kcal/mol"
        )


if __name__ == "__main__":
    main()
