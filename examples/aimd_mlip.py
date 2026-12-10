"""Ab initio molecular dynamics (AIMD) and O(N) ACE machine-learning potentials."""

from __future__ import annotations

import gdft
import numpy as np
import pint
from gdft import mlip

_UREG = pint.UnitRegistry()
_UREG.enable_contexts("energy", "spectroscopy", "boltzmann")


def main() -> None:
    """Run active-learning AIMD with an O(N) ACE delta-ML model over GFN2-xTB and PBE."""
    mol = gdft.M(
        atom="""
            O  0.000000  0.000000  0.117300
            H  0.000000  0.757200 -0.469200
            H  0.000000 -0.757200 -0.469200
        """,
        basis="sto-3g",
        unit="Angstrom",
    )

    cfg = mlip.MLIPConfig.c_defaults()
    model = mlip.ACEModel(cfg, species_z=(1, 8))
    oracle = mlip.make_dft_oracle(mol, xc="pbe")
    baseline = mlip.make_xtb_baseline(mol)

    species = np.array([8, 1, 1], dtype=np.int32)
    xyz0 = mol.atom_coords(unit="Bohr")
    masses_amu = np.array([15.999, 1.008, 1.008], dtype=np.float64)

    driver = mlip.ActiveLearningMD(model, oracle, baseline=baseline, mol_blas=mol)
    res = driver.run(species, xyz0, masses_amu, n_steps=10, temp_k=300.0, init_frames=1)

    energies = np.asarray(res.energies_pot, dtype=np.float64)
    assert len(energies) >= 10 and np.all(np.isfinite(energies))
    e_ace, f_ace, _ = model.eval(species, xyz0, want_forces=True)
    assert np.isfinite(e_ace) and np.all(np.isfinite(f_ace))

    print("Active-learning AIMD with O(N) ACE MLIP (H2O, pbe/sto-3g + GFN2-xTB)")
    print(f"  MD steps      : {len(energies)} (300 K)")
    print(f"  oracle / MLIP : {res.dft_calls} DFT, {res.mlip_calls} MLIP")
    print(f"  ACE basis dim : {model.dim}")
    print(f"  E_0, E_end  : {energies[0]:.6f} Ha, {energies[-1]:.6f} Ha")
    print(f"  ACE |F|_max   : {float(np.max(np.abs(f_ace))):.6f} Ha/bohr")
    print(
        f"  E spread      : {((float(np.ptp(energies))) * _UREG.hartree).to('kcal/mol').magnitude:.3f} kcal/mol"
    )


if __name__ == "__main__":
    main()
