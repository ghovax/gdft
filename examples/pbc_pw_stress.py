"""Periodic plane-wave DFT (pbe), atomic forces, and cell stress tensor in GPa."""

from __future__ import annotations

import numpy as np
import pint

_UREG = pint.UnitRegistry()
_UREG.enable_contexts("energy", "spectroscopy", "boltzmann")
from gdft.pbc.pw import PWDFT


def main() -> None:
    """Compute PW-PBE total energy, atomic forces, and stress tensor on strained silicon."""
    a_bohr = 10.26
    lattice = (
        0.5
        * a_bohr
        * np.array(
            [[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]], dtype=np.float64
        )
    )
    atoms = [
        ("Si", np.array([0.0, 0.0, 0.0], dtype=np.float64)),
        ("Si", np.array([0.26, 0.25, 0.25], dtype=np.float64)),
    ]

    pw = PWDFT(
        lattice=lattice,
        atoms=atoms,
        ecut=12.0,
        xc="pbe",
        nk=(2, 2, 2),
        calc_force=True,
        calc_stress=True,
    ).run()
    assert pw.converged and np.isfinite(pw.e_tot)

    forces = np.asarray(pw.grad(), dtype=np.float64)
    stress_au = np.asarray(pw.stress(), dtype=np.float64)
    stress_gpa = (stress_au * _UREG.hartree / _UREG.bohr**3).to("GPa").magnitude
    pressure_gpa = float(-np.trace(stress_gpa) / 3.0)
    assert np.all(np.isfinite(forces)) and np.all(np.isfinite(stress_gpa))

    print("Periodic plane-wave DFT on diamond Si (pbe, ecut=12 Ha, 2x2x2 k-mesh)")
    print(f"  E_tot        : {pw.e_tot:.8f} Ha")
    print(f"  max |force|  : {float(np.max(np.abs(forces))):.6f} Ha/bohr")
    print(f"  stress diag  : {np.round(np.diag(stress_gpa), 3).tolist()} GPa")
    print(f"  pressure     : {pressure_gpa:+.3f} GPa")


if __name__ == "__main__":
    main()
