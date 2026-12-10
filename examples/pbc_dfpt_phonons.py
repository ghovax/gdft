"""Periodic DFPT phonon frequencies and anharmonic Allen-Dynes superconducting Tc."""

from __future__ import annotations

import numpy as np
from gdft.pbc import anharm
from gdft.pbc.dfpt import DFPT
from gdft.pbc.gto import Cell


def main() -> None:
    """Evaluate periodic Gamma-point DFPT dynamical matrix and Allen-Dynes Tc."""
    cell = Cell(
        atom=[("He", (0.0, 0.0, 0.0))],
        a=np.diag([3.5, 3.5, 3.5]),
        basis="sto-3g",
        unit="Angstrom",
    ).build()

    qpts = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    masses = np.array([4.0026], dtype=np.float64)
    dfpt = DFPT(cell, disp_bohr=0.02, loto_dir=(1.0, 0.0, 0.0)).run(qpts, masses)
    assert dfpt.freqs_cm is not None and np.all(np.isfinite(dfpt.freqs_cm))
    assert np.allclose(dfpt.dyn[0], dfpt.dyn[0].conj().T, atol=1e-12)

    w_grid = np.linspace(1.0e-4, 4.0e-3, 256, dtype=np.float64)
    a2f = 0.65 * np.exp(-0.5 * ((w_grid - 1.5e-3) / 2.5e-4) ** 2)
    tc_res = anharm.tc_allen_dynes(w_grid, a2f)
    assert np.isfinite(tc_res.tc_ad_k) and tc_res.tc_ad_k > 0.0

    print("Periodic DFPT Gamma-point acoustic modes on cubic He (sto-3g)")
    print(f"  Gamma modes : {np.round(dfpt.freqs_cm[0], 2).tolist()} cm^-1")
    print("Electron-phonon Allen-Dynes superconducting Tc")
    print(
        f"  lambda={tc_res.lam:.3f}, T_c(McMillan)={tc_res.tc_mcmillan_k:.2f} K, "
        f"T_c(Allen-Dynes)={tc_res.tc_ad_k:.2f} K"
    )


if __name__ == "__main__":
    main()
