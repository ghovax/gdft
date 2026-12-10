"""Phaseless auxiliary-field QMC (AFQMC) and Slater-Jastrow VMC/DMC."""

from __future__ import annotations

import gdft
import numpy as np
from gdft import afqmc, qmc, scf


def main() -> None:
    """Compute ground-state correlation energies on H2 with AFQMC, VMC, and DMC."""
    mol = gdft.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", unit="Angstrom")
    mf = scf.RHF(mol).run()
    assert mf.converged

    af_res = afqmc.AFQMC(
        mf,
        n_walkers=24,
        n_blocks=12,
        n_steps_block=8,
        n_equil_blocks=4,
        dt=0.05,
        seed=42,
    ).run()
    assert np.isfinite(af_res.e_tot) and np.isfinite(af_res.e_err)

    vmc_drv = qmc.VMC(
        mf,
        n_walkers=24,
        n_blocks=10,
        n_steps_block=20,
        n_equil_blocks=4,
        use_jastrow=True,
        seed=42,
    )
    vmc_res = vmc_drv.fit_jastrow()
    dmc_drv = qmc.DMC(
        mf,
        cfg=vmc_drv.cfg,
        n_walkers=24,
        n_blocks=10,
        n_steps_block=20,
        n_equil_blocks=4,
        seed=42,
    )
    dmc_drv.kernel()
    dmc_res = dmc_drv.result
    assert np.isfinite(vmc_res.energy) and np.isfinite(dmc_res.energy)

    print("Quantum Monte Carlo on H2 (sto-3g)")
    print(f"  RHF   : {mf.e_tot:.6f} Ha")
    print(f"  AFQMC : {af_res.e_tot:.6f} +/- {af_res.e_err:.6f} Ha")
    print(f"  VMC   : {vmc_res.energy:.6f} +/- {vmc_res.stderr:.6f} Ha")
    print(f"  DMC   : {dmc_res.energy:.6f} +/- {dmc_res.stderr:.6f} Ha")


if __name__ == "__main__":
    main()
