"""Quantum embedding via Density Matrix Embedding Theory (DMET) and DMFT."""

from __future__ import annotations

import numpy as np
from gdft.pbc import corr_solid


def _hubbard_ring(n_site: int, hopping: float = 1.0) -> np.ndarray:
    """Build a 1D antiperiodic Hubbard tight-binding Hamiltonian."""
    h1 = np.zeros((n_site, n_site), dtype=np.float64)
    for i in range(n_site - 1):
        h1[i, i + 1] = -hopping
        h1[i + 1, i] = -hopping
    h1[0, n_site - 1] = hopping
    h1[n_site - 1, 0] = hopping
    return h1


def main() -> None:
    """Solve 1D Hubbard lattice with 2-site DMET and Bethe lattice with ED-DMFT."""
    n_site = 16
    h1 = _hubbard_ring(n_site, hopping=1.0)
    dmet_u0 = corr_solid.DMET(h1, n_imp=2, n_occ_spin=n_site // 2, u=0.0).kernel()
    dmet_u4 = corr_solid.dmet_hubbard(h1, n_imp=2, n_occ_spin=n_site // 2, u=4.0)
    assert dmet_u0.converged and dmet_u4.converged

    ek, wk = corr_solid.bethe_dispersion(t=1.0, nk=64)
    cfg = corr_solid.CorrSolidConfig()
    dmft_u2 = corr_solid.DMFT(ek, wk, mu=1.0, u=2.0, cfg=cfg).kernel()
    assert dmft_u2.converged and np.isfinite(dmft_u2.z_qp)

    print("Density Matrix Embedding Theory (16-site 1D Hubbard ring, 2-site impurity)")
    print(
        f"  U = 0.0 : E/site = {dmet_u0.e_site:+.6f}, n_imp = {dmet_u0.n_imp_elec:.4f}"
    )
    print(
        f"  U = 4.0 : E/site = {dmet_u4.e_site:+.6f}, n_imp = {dmet_u4.n_imp_elec:.4f}"
    )
    print("Dynamical Mean-Field Theory (Bethe lattice, U = 2.0, beta = 20)")
    print(f"  Z_qp    : {dmft_u2.z_qp:.4f}, n_imp = {dmft_u2.n_imp:.4f}")


if __name__ == "__main__":
    main()
