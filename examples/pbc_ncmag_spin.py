"""Non-collinear 2c magnetism, magnetic anisotropy energy (MAE), and spin spirals."""

from __future__ import annotations

import numpy as np
import pint

_UREG = pint.UnitRegistry()
_UREG.enable_contexts("energy", "spectroscopy", "boltzmann")
from gdft.pbc import ncmag


def main() -> None:
    """Solve 2c non-collinear Stoner-Hubbard SCF and evaluate MAE with spin-orbit coupling."""
    nk = 8
    ks = np.linspace(0.0, 1.0, nk, endpoint=False)
    h0_k = np.zeros((nk, 2, 2), dtype=np.complex128)
    for ik, k in enumerate(ks):
        t_k = -0.25 * np.cos(2.0 * np.pi * k)
        h0_k[ik] = np.array(
            [
                [t_k, 0.08 * np.exp(1.0j * np.pi * k)],
                [0.08 * np.exp(-1.0j * np.pi * k), t_k + 0.05],
            ]
        )

    i_stoner = np.array([1.2, 1.2], dtype=np.float64)
    m_init = np.array([[0.0, 0.0, 0.8], [0.0, 0.0, 0.8]], dtype=np.float64)
    cfg = ncmag.NcmagConfig()

    scf_res = ncmag.ncmag_scf(h0_k, 1.8, i_stoner, m_init, cfg=cfg)
    assert scf_res.converged and np.linalg.norm(scf_res.m_tot) > 0.2

    b_mag = np.array([0.12, 0.12], dtype=np.float64)
    h_soc = np.zeros((nk, 4, 4), dtype=np.complex128)
    xi = 0.02
    h_soc[:, 0, 1] = -1.0j * xi
    h_soc[:, 1, 0] = 1.0j * xi
    h_soc[:, 2, 3] = 1.0j * xi
    h_soc[:, 3, 2] = -1.0j * xi
    mae_res = ncmag.mae(
        h0_k, 1.8, b_mag, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], h_soc_k=h_soc, cfg=cfg
    )
    assert np.isfinite(mae_res.mae)

    print("Two-component non-collinear magnetism (1D 2-orbital Stoner model)")
    print(f"  converged : {scf_res.converged}, E_tot = {scf_res.e_tot:.6f} Ha")
    print(f"  m_tot     : {np.round(scf_res.m_tot, 4).tolist()} mu_B")
    print(
        f"  MAE(z-x)  : {mae_res.mae:+.6e} Ha "
        f"({((mae_res.mae) * _UREG.hartree).to('eV').magnitude * 1e3:+.4f} meV)"
    )


if __name__ == "__main__":
    main()
