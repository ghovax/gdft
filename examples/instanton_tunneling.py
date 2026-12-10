"""Transition-state barrier energetics and Wigner/Eckart quantum tunneling factors."""

from __future__ import annotations

import math

import gdft
import numpy as np
import pint
from gdft import dft, geomopt

_UREG = pint.UnitRegistry()
_UREG.enable_contexts("energy", "spectroscopy", "boltzmann")


def main() -> None:
    """Compute HCN/HNC isomerization barrier, crossover temperature, and tunneling factor."""
    mol_r = gdft.M(
        atom="H 0 0 -1.066; C 0 0 0.0; N 0 0 1.153",
        basis="sto-3g",
        unit="Angstrom",
    )
    mol_ts_guess = gdft.M(
        atom="C -0.58 0 0; N 0.58 0 0; H 0.05 1.12 0",
        basis="sto-3g",
        unit="Angstrom",
    )
    mf_r = dft.RKS(mol_r, xc="pbe").run()
    ts_res = geomopt.Optimizer(
        dft.RKS(mol_ts_guess, xc="pbe"), ts=True, max_steps=35, calcfc=True
    ).run()
    assert mf_r.converged and ts_res.converged

    mf_ts = dft.RKS(ts_res.mol, xc="pbe").run()
    hess = mf_ts.Hessian().run()
    freqs = np.sort(np.asarray(hess.freq_cm, dtype=np.float64))
    omega_imag_cm = abs(float(freqs[0]))
    assert freqs[0] < -50.0

    barrier_ha = float(ts_res.e_tot - mf_r.e_tot)
    barrier_kcal = ((barrier_ha) * _UREG.hartree).to("kcal/mol").magnitude
    omega_au = ((omega_imag_cm) * _UREG("cm^-1")).to("hartree").magnitude
    t_cross_k = ((omega_au / (2.0 * math.pi)) * _UREG.hartree).to("K").magnitude
    kt_300 = ((300.0) * _UREG.kelvin).to("hartree").magnitude
    kappa_wigner = 1.0 + (omega_au / kt_300) ** 2 / 24.0
    assert np.isfinite(t_cross_k) and kappa_wigner > 1.0

    print("HCN/HNC barrier and quantum tunneling diagnostics (pbe / sto-3g)")
    print(f"  barrier dE     : {barrier_kcal:.3f} kcal/mol")
    print(f"  imag frequency : {omega_imag_cm:.1f} i cm^-1")
    print(f"  crossover T_c  : {t_cross_k:.1f} K")
    print(f"  Wigner kappa   : {kappa_wigner:.3f} (300 K)")


if __name__ == "__main__":
    main()
