"""Periodic Wannier localization, Chern invariants, and solid-state GIPAW NMR/EFG."""

from __future__ import annotations

import numpy as np
from gdft.pbc import gipaw, wannier
from gdft.pbc.gto import Cell


def _qwz_bloch(nk: tuple[int, int, int], mass: float) -> tuple[np.ndarray, np.ndarray]:
    """Build Bloch eigenvalues and occupied eigenvectors for a 2-band QWZ Chern insulator."""
    nx, ny, nz = nk
    nk_tot = nx * ny * nz
    evals = np.zeros((nk_tot, 1), dtype=np.float64)
    evecs = np.zeros((nk_tot, 2, 1), dtype=np.complex128)
    idx = 0
    for ix in range(nx):
        kx = 2.0 * np.pi * ix / nx
        for iy in range(ny):
            ky = 2.0 * np.pi * iy / ny
            dx = np.sin(kx)
            dy = np.sin(ky)
            dz = mass + np.cos(kx) + np.cos(ky)
            ham = np.array(
                [[dz, dx - 1j * dy], [dx + 1j * dy, -dz]], dtype=np.complex128
            )
            w, v = np.linalg.eigh(ham)
            evals[idx, 0] = w[0]
            evecs[idx, :, 0] = v[:, 0]
            idx += 1
    return evals, evecs


def main() -> None:
    """Compute Wannier spreads, topological Chern number, and periodic GIPAW NMR/EFG."""
    a_2d = np.diag([4.0, 4.0, 10.0])
    nk_2d = (8, 8, 1)
    _evals, evecs = _qwz_bloch(nk_2d, mass=-1.0)
    sh = wannier.shells(a_2d, nk_2d)
    m_kb = wannier.overlaps(evecs, sh.b_cart, sh.b_lat, sh.nn_k, nn_g=sh.nn_g)
    mlwf = wannier.localize(m_kb, sh.b_cart, sh.wb, sh.nn_k)
    chern_res = wannier.chern(a_2d, nk_2d, evecs)
    assert mlwf.converged and abs(abs(chern_res.chern) - 1.0) < 1e-2

    a_ang = 4.08
    cell = Cell(
        atom=[("Li", (0.0, 0.0, 0.0)), ("H", (0.5 * a_ang, 0.5 * a_ang, 0.5 * a_ang))],
        a=np.diag([a_ang, a_ang, a_ang]),
        basis="sto-3g",
        unit="Angstrom",
    ).build()
    nmr_res = gipaw.nmr_pbc(cell, nk=(2, 2, 2))
    efg_res = gipaw.efg(
        cell.lattice_vectors(),
        cell.atom_coords(unit="Bohr"),
        np.array([3.0, 1.0], dtype=np.float64),
    )
    assert np.all(np.isfinite(nmr_res.sigma)) and np.all(np.isfinite(efg_res.v_zz))

    print("Wannier localization and Chern topology (2D QWZ model, 8x8)")
    print(f"  omega_total : {mlwf.omega_total:.6f} bohr^2 (converged={mlwf.converged})")
    print(f"  Chern C     : {chern_res.chern:+.4f}")
    print("Solid-state GIPAW NMR and EFG on cubic LiH (sto-3g, 2x2x2)")
    for i, sym in enumerate(("Li", "H")):
        iso = float(np.trace(nmr_res.sigma[i]) / 3.0)
        print(
            f"  {sym:<2s} sigma_iso : {iso:+8.2f} ppm, Vzz = {float(efg_res.v_zz[i]):+.4e} a.u."
        )


if __name__ == "__main__":
    main()
