"""Periodic G0W0 quasiparticle band gaps and Bethe-Salpeter (BSE) optical excitons."""

from __future__ import annotations

import numpy as np
import pint

_UREG = pint.UnitRegistry()
_UREG.enable_contexts("energy", "spectroscopy", "boltzmann")
from gdft.pbc.gto import Cell
from gdft.pbc.gw import KGW


def main() -> None:
    """Evaluate periodic k-point G0W0 band gap, BSE exciton, and RPA on crystalline LiH."""
    a_ang = 4.08
    cell = Cell(
        atom=[("Li", (0.0, 0.0, 0.0)), ("H", (0.5 * a_ang, 0.5 * a_ang, 0.5 * a_ang))],
        a=np.diag([a_ang, a_ang, a_ang]),
        basis="sto-3g",
        unit="Angstrom",
    ).build()

    gw = KGW(cell, nk=(2, 1, 1), n_omega=8, do_mp2=True, do_rpa=True, do_gw=True).run()
    assert gw.converged and np.isfinite(gw.e_krpa)

    gap_gw_ev = ((float(gw.gw_gap)) * _UREG.hartree).to("eV").magnitude
    bse_e1_ev = ((float(gw.bse_e1)) * _UREG.hartree).to("eV").magnitude
    ebind_ev = ((float(gw.exciton_binding)) * _UREG.hartree).to("eV").magnitude

    print("Periodic k-point G0W0 and BSE on LiH crystal (sto-3g, 2x1x1)")
    print(f"  E(HF)           : {gw.e_hf:.8f} Ha")
    print(f"  E_corr(kMP2)    : {gw.e_kmp2:.8f} Ha")
    print(f"  E_corr(kRPA)    : {gw.e_krpa:.8f} Ha")
    print(f"  G0W0 band gap   : {gap_gw_ev:.3f} eV")
    print(f"  BSE E1 exciton  : {bse_e1_ev:.3f} eV (E_bind = {ebind_ev:.3f} eV)")


if __name__ == "__main__":
    main()
