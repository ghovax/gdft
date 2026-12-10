"""Differentiable quantum chemistry (gdft.ad) and in-memory ecosystem interop."""

from __future__ import annotations

import io

import gdft
import numpy as np
from ase import Atoms
from gdft import ad, dft, tools


def main() -> None:
    """Verify gdft.ad derivatives against finite differences and run in-memory interop."""
    mol = gdft.M(
        atom="""
            O  0.000000  0.000000  0.117300
            H  0.000000  0.757200 -0.469200
            H  0.000000 -0.757200 -0.469200
        """,
        basis="6-31g",
        unit="Angstrom",
    )
    coords_bohr = mol.atom_coords(unit="Bohr")

    e_rhf, g_an = ad.grad(mol, coords_bohr, method="rhf", conv_tol=1e-12)
    step = 1.0e-4
    xp, xm = coords_bohr.copy(), coords_bohr.copy()
    xp[0, 2] += step
    xm[0, 2] -= step
    e_p, _ = ad.grad(mol, xp, method="rhf", conv_tol=1e-12)
    e_m, _ = ad.grad(mol, xm, method="rhf", conv_tol=1e-12)
    g_fd = (e_p - e_m) / (2.0 * step)
    err_oz = abs(float(g_an[0, 2]) - g_fd)
    assert err_oz < 1.0e-8

    e_vjp, vjp_fn = ad.vjp(mol, coords_bohr, method="rhf", conv_tol=1e-12)
    g_pull = vjp_fn(1.0)
    assert np.allclose(g_pull, g_an, atol=1.0e-10)

    _e_ef, _de_df, dip_ef, polar_ef = ad.field_grad(
        mol, field=(0.0, 0.0, 0.001), method="rhf", polarizability=True
    )

    def _loss(energy: float, _dm: np.ndarray, dipole: np.ndarray) -> float:
        return float(energy + 0.5 * np.dot(dipole, dipole))

    loss_val, dloss_df = ad.loss_grad(
        mol, loss_fn=_loss, wrt="efield", method="rhf", field=(0.0, 0.0, 0.001)
    )

    mf = dft.RKS(mol, xc="pbe").run()
    assert mf.converged
    atoms = Atoms(
        symbols=[mol.atom_symbol(i) for i in range(mol.natm)],
        positions=mol.atom_coords(unit="Angstrom"),
    )
    mol_ase = gdft.M(
        atom=list(
            zip(atoms.get_chemical_symbols(), atoms.get_positions(), strict=True)
        ),
        basis="6-31g",
        unit="Angstrom",
    )
    xyz_text = tools.xyz_string(mol)
    mol_xyz = tools.from_xyz(xyz_text, basis="6-31g")
    assert mol_xyz.natm == mol.natm
    npz_buf = io.BytesIO()
    np.savez(
        npz_buf,
        e_tot=np.asarray(mf.e_tot),
        mo_coeff=mf.mo_coeff,
        mo_energy=mf.mo_energy,
    )
    npz_bytes = npz_buf.getvalue()
    with np.load(io.BytesIO(npz_bytes)) as npz_arc:
        npz_data = {k: npz_arc[k] for k in npz_arc.files}
    molden_text = tools.to_molden(mf)
    fchk_text = tools.fchk_string(mf)
    dl_mo = ad.GDFTDLPackTensor.from_array(np.ascontiguousarray(mf.mo_coeff))
    mo_zc = np.from_dlpack(dl_mo)
    assert np.allclose(mo_zc, mf.mo_coeff)

    print("Differentiable quantum chemistry (gdft.ad, H2O sto-3g)")
    print(
        f"  E(ad.grad)    : {e_rhf:.8f} Ha (VJP match={bool(np.isclose(e_vjp, e_rhf))})"
    )
    print(f"  dE/dZ(O)      : {float(g_an[0, 2]):+.8f} Ha/bohr (FD err = {err_oz:.2e})")
    print(
        f"  field dipole  : {float(dip_ef[2]):+.6f} a.u. "
        f"(iso polar = {float(np.trace(polar_ef) / 3.0):.4f} a.u.)"
    )
    print(f"  dLoss/dField  : {np.round(dloss_df, 6).tolist()} (loss = {loss_val:.6f})")
    print("In-memory interoperability (ASE, XYZ, NPZ, Molden, FCHK, DLPack)")
    print(f"  ASE / XYZ     : {mol_ase.natm} atoms, {len(xyz_text)} XYZ chars")
    print(
        f"  NPZ archive   : {len(npz_bytes)} bytes, keys={sorted(npz_data.keys())[:4]}"
    )
    print(f"  Molden / FCHK : {len(molden_text)} / {len(fchk_text)} chars")
    print(f"  DLPack MO     : shape={mo_zc.shape}, zero-copy match=True")


if __name__ == "__main__":
    main()
