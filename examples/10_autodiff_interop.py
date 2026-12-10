"""Differentiable quantum chemistry (gdft.ad) and in-memory NumPy/ASE interoperability."""

from __future__ import annotations

import gdft
import numpy as np
from gdft import ad, dft, interop


def main() -> None:
    """Demonstrate gdft.ad derivatives and in-memory ecosystem interoperability."""
    mol = gdft.M(
        atom="""
            O  0.000000  0.000000  0.117300
            H  0.000000  0.757200 -0.469200
            H  0.000000 -0.757200 -0.469200
        """,
        basis="sto-3g",
        unit="Angstrom",
    )
    coords_bohr = mol.atom_coords(unit="Bohr")

    # 1. Analytic coordinate gradient via gdft.ad.grad, checked against finite differences
    e_rhf, g_analytic = ad.grad(mol, coords_bohr, method="rhf", conv_tol=1e-12)
    step = 1.0e-4
    xp = coords_bohr.copy()
    xm = coords_bohr.copy()
    xp[0, 2] += step
    xm[0, 2] -= step
    e_p, _ = ad.grad(mol, xp, method="rhf", conv_tol=1e-12)
    e_m, _ = ad.grad(mol, xm, method="rhf", conv_tol=1e-12)
    g_fd_oz = (e_p - e_m) / (2.0 * step)
    err_oz = abs(float(g_analytic[0, 2]) - g_fd_oz)
    assert err_oz < 1.0e-8

    # 2. Reverse-mode VJP (gdft.ad.vjp) and electric-field differentiation (gdft.ad.field_grad)
    e_vjp, vjp_fn = ad.vjp(mol, coords_bohr, method="rhf", conv_tol=1e-12)
    g_pullback = vjp_fn(1.0)
    assert np.allclose(g_pullback, g_analytic, atol=1.0e-10)

    _e_ef, _de_df, dip_ef, polar_ef = ad.field_grad(
        mol, field=(0.0, 0.0, 0.001), method="rhf", polarizability=True
    )

    # 3. Implicit loss differentiation with respect to an applied electric field
    def _loss(energy: float, _dm: np.ndarray, dipole: np.ndarray) -> float:
        return float(energy + 0.5 * np.dot(dipole, dipole))

    loss_val, dloss_dfield = ad.loss_grad(
        mol,
        loss_fn=_loss,
        wrt="efield",
        method="rhf",
        field=(0.0, 0.0, 0.001),
    )

    print("=== Differentiable Quantum Chemistry (gdft.ad, H2O sto-3g) ===")
    print(f"Energy (ad.grad)    : {e_rhf:.8f} Ha")
    print(
        f"dE/dZ(O) analytic   : {float(g_analytic[0, 2]):+.8f} Ha/bohr (FD err: {err_oz:.2e})"
    )
    print(
        f"VJP pullback match  : {bool(np.allclose(g_pullback, g_analytic, atol=1e-10))} "
        f"(E={e_vjp:.8f} Ha)"
    )
    print(
        f"Field dipole z      : {float(dip_ef[2]):+.6f} a.u. "
        f"(iso polar = {float(np.trace(polar_ef) / 3.0):.4f} a.u.)"
    )
    print(
        f"dLoss/dField        : {np.round(dloss_dfield, 6).tolist()} (Loss={loss_val:.6f})"
    )

    # 4. In-memory ecosystem interoperability (ASE, XYZ, NPZ bytes, Molden, DLPack)
    mf = dft.RKS(mol, xc="pbe").run()
    assert mf.converged

    atoms = interop.to_ase(mol)
    mol_ase = interop.from_ase(atoms, basis="sto-3g")
    xyz_text = interop.to_xyz(mol)
    mol_xyz = interop.from_xyz(xyz_text, basis="sto-3g")
    npz_bytes = interop.to_npz_bytes(mf)
    npz_data = interop.from_npz_bytes(npz_bytes)
    molden_text = interop.to_molden(mf)
    dl_mo = interop.as_dlpack(np.ascontiguousarray(mf.mo_coeff))
    mo_zero_copy = np.from_dlpack(dl_mo)
    assert np.allclose(mo_zero_copy, mf.mo_coeff)

    print("\n=== In-Memory Ecosystem Interoperability (gdft.interop) ===")
    print(f"ASE round-trip      : {mol_ase.natm} atoms")
    print(f"XYZ round-trip      : {mol_xyz.natm} atoms ({len(xyz_text)} chars)")
    print(
        f"NPZ archive bytes   : {len(npz_bytes)} bytes, keys={sorted(npz_data.keys())[:4]}"
    )
    print(f"Molden text length  : {len(molden_text)} chars")
    print(
        f"DLPack zero-copy    : shape={mo_zero_copy.shape}, "
        f"exact_match={bool(np.allclose(mo_zero_copy, mf.mo_coeff))}"
    )


if __name__ == "__main__":
    main()
