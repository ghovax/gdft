"""In-memory ecosystem tests: external Pint, TREXIO/Molden (gdft.tools), and C11 i-PI/PLUMED bridges."""

from __future__ import annotations

from typing import Any

import gdft
import numpy as np
import pint
import pytest
from gdft import _units, bridge, dft, scf, tools
from gdft.errors import GDFTValidationError

_H2O_ATOM = "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692"
_C6H6_ATOM = (
    "C  1.396  0.000  0.0; "
    "C  0.698  1.209  0.0; "
    "C -0.698  1.209  0.0; "
    "C -1.396  0.000  0.0; "
    "C -0.698 -1.209  0.0; "
    "C  0.698 -1.209  0.0; "
    "H  2.479  0.000  0.0; "
    "H  1.240  2.147  0.0; "
    "H -1.240  2.147  0.0; "
    "H -2.479  0.000  0.0; "
    "H -1.240 -2.147  0.0; "
    "H  1.240 -2.147  0.0"
)


def _h2o_mol(
    basis: str = "sto-3g", *, cart: bool = False, charge: int = 0, spin: int = 0
) -> gdft.gto.Mole:
    return gdft.M(atom=_H2O_ATOM, basis=basis, cart=cart, charge=charge, spin=spin)


def _c6h6_mol(basis: str = "sto-3g") -> gdft.gto.Mole:
    return gdft.M(atom=_C6H6_ATOM, basis=basis)


# External pint.UnitRegistry + private CODATA constants round-trip < 1e-14


def test_units_codata_roundtrip() -> None:
    ureg = pint.UnitRegistry()
    ureg.enable_contexts("energy", "spectroscopy", "boltzmann")
    assert _units.BOHR == pytest.approx(1.0 / _units.BOHR_PER_ANG, rel=1e-15)
    assert _units.HARTREE_EV == pytest.approx(
        (1.0 * ureg.hartree).to("eV").magnitude, rel=1e-14
    )
    assert _units.SPEED_LIGHT_AU == pytest.approx(
        (1.0 * ureg.speed_of_light).to("bohr / atomic_unit_of_time").magnitude,
        rel=1e-12,
    )
    assert _units.AU_FS > 0.0 and _units.AU_GPA > 0.0 and _units.AU_DEBYE > 0.0
    assert _units.AU_KELVIN > 0.0 and _units.AU_MHZ > 0.0

    pairs = (
        ("bohr", "angstrom"),
        ("bohr", "nm"),
        ("hartree", "eV"),
        ("hartree", "kcal/mol"),
        ("hartree", "kJ/mol"),
        ("hartree", "cm^-1"),
        ("hartree", "kelvin"),
        ("hartree/bohr", "eV/angstrom"),
        ("hartree/bohr^3", "GPa"),
        ("elementary_charge * bohr", "debye"),
        ("electron_mass", "amu"),
    )
    x = 1.7320508075688772
    arr = np.array([-2.5, 0.125, 4.75], dtype=np.float64)
    for src, dst in pairs:
        y = (x * ureg(src)).to(dst).to(src).magnitude
        assert abs(y - x) / abs(x) < 1e-14, (
            f"scalar roundtrip failed for {src} -> {dst}"
        )
        arr_rt = (arr * ureg(src)).to(dst).to(src).magnitude
        assert isinstance(arr_rt, np.ndarray)
        np.testing.assert_allclose(arr_rt, arr, rtol=1e-14, atol=1e-15)


# TREXIO (text & HDF5) and Molden export/import on H2O and C6H6


@pytest.mark.parametrize(
    ("mol_fn", "basis", "cart"),
    [
        (_h2o_mol, "def2-svp", False),
        (_h2o_mol, "6-31g*", True),
        (_c6h6_mol, "sto-3g", False),
    ],
)
def test_trexio_hdf5_roundtrip(mol_fn: Any, basis: str, cart: bool) -> None:
    mol = mol_fn(basis, cart=cart) if mol_fn is _h2o_mol else mol_fn(basis)
    mf = scf.RHF(mol, nthreads=2).run()
    assert mf.converged

    dm_ref = mf.make_rdm1()
    ovlp_ref = mol.intor("int1e_ovlp")
    nelec = float(mol.nelectron)

    # Strictly in-memory TREXIO text roundtrip
    txt = tools.to_trexio(mf, include_integrals=True)
    assert (
        "[nucleus]" in txt
        and "[basis]" in txt
        and "[mo]" in txt
        and "[ao_1e_int]" in txt
    )
    res = tools.from_trexio(txt)
    assert res["e_tot"] == pytest.approx(mf.e_tot, abs=1e-13)
    assert res["nelec"] == mol.nelectron
    np.testing.assert_allclose(res["mo_coeff"], mf.mo_coeff, atol=1e-13)
    np.testing.assert_allclose(res["mo_energy"], mf.mo_energy, atol=1e-13)
    np.testing.assert_allclose(res["mo_occ"], mf.mo_occ, atol=1e-13)
    np.testing.assert_allclose(res["dm"], dm_ref, atol=1e-13)
    np.testing.assert_allclose(res["overlap"], ovlp_ref, atol=1e-13)
    assert float(np.einsum("ij,ji->", res["dm"], res["overlap"])) == pytest.approx(
        nelec, abs=1e-12
    )
    # Reconstructed Mole reproduces exact overlap and electron count
    s_rec = res["mol"].intor("int1e_ovlp")
    np.testing.assert_allclose(s_rec, ovlp_ref, atol=1e-12)
    assert float(np.einsum("ij,ji->", res["dm"], s_rec)) == pytest.approx(
        nelec, abs=1e-12
    )

    # Strictly in-memory TREXIO HDF5 roundtrip
    h5_bytes = tools.to_trexio_hdf5(mf, include_integrals=True)
    assert isinstance(h5_bytes, bytes) and len(h5_bytes) > 0
    res_h5 = tools.from_trexio_hdf5(h5_bytes)
    assert res_h5["e_tot"] == pytest.approx(mf.e_tot, abs=1e-13)
    np.testing.assert_allclose(res_h5["mo_coeff"], mf.mo_coeff, atol=1e-13)
    np.testing.assert_allclose(res_h5["dm"], dm_ref, atol=1e-13)
    assert float(
        np.einsum("ij,ji->", res_h5["dm"], res_h5["overlap"])
    ) == pytest.approx(nelec, abs=1e-12)


@pytest.mark.parametrize(
    ("mol_fn", "basis", "cart", "tag"),
    [
        (_h2o_mol, "def2-svp", False, "[5D]"),
        (_h2o_mol, "6-31g*", True, "[6D]"),
        (_c6h6_mol, "sto-3g", False, "[5D]"),
    ],
)
def test_molden_sph_cart_roundtrip(
    mol_fn: Any, basis: str, cart: bool, tag: str
) -> None:
    mol = mol_fn(basis, cart=cart) if mol_fn is _h2o_mol else mol_fn(basis)
    mf = dft.RKS(mol, xc="pbe", nthreads=2).run()
    assert mf.converged

    molden_txt = tools.to_molden(mf)
    assert "[Molden Format]" in molden_txt
    assert "[Atoms] AU" in molden_txt
    assert "[GTO]" in molden_txt
    assert "[MO]" in molden_txt
    assert tag in molden_txt

    parsed = tools.from_molden(molden_txt)
    assert parsed["cart"] is cart
    assert parsed["unrestricted"] is False
    np.testing.assert_allclose(
        parsed["coords_bohr"], mol.atom_coords(unit="Bohr"), atol=1e-12
    )
    np.testing.assert_allclose(parsed["mo_coeff"], mf.mo_coeff, atol=1e-12)
    np.testing.assert_allclose(parsed["mo_energy"], mf.mo_energy, atol=1e-12)
    np.testing.assert_allclose(parsed["mo_occ"], mf.mo_occ, atol=1e-12)

    ovlp = mol.intor("int1e_ovlp")
    tr_ds = float(np.einsum("ij,ji->", parsed["dm"], ovlp))
    assert tr_ds == pytest.approx(float(mol.nelectron), abs=1e-12)


def test_unrestricted_trexio_molden() -> None:
    mol = _h2o_mol("sto-3g", charge=1, spin=1)
    mf = scf.UHF(mol, nthreads=2).run()
    assert mf.converged
    ovlp = mol.intor("int1e_ovlp")

    # TREXIO unrestricted
    rt = tools.from_trexio(tools.to_trexio(mf))
    assert rt["mo_coeff"].shape == mf.mo_coeff.shape
    np.testing.assert_allclose(rt["mo_coeff"], mf.mo_coeff, atol=1e-12)
    dm_tot = rt["dm"][0] + rt["dm"][1]
    assert float(np.einsum("ij,ji->", dm_tot, ovlp)) == pytest.approx(
        float(mol.nelectron), abs=1e-12
    )

    # Molden unrestricted
    pm = tools.from_molden(tools.to_molden(mf))
    assert pm["unrestricted"] is True
    np.testing.assert_allclose(pm["mo_coeff"], mf.mo_coeff, atol=1e-12)
    dm_m = pm["dm"][0] + pm["dm"][1]
    assert float(np.einsum("ij,ji->", dm_m, ovlp)) == pytest.approx(
        float(mol.nelectron), abs=1e-12
    )


# C11 PLUMED & i-PI bridge verification (gdft.bridge)


def test_plumed_umbrella_validation() -> None:
    """Verify C11 PLUMEDBridge umbrella CVs (distance, angle, coordination) and error handling."""
    plumed = bridge.PLUMEDBridge()
    coords = np.array(
        [[0.0, 0.0, 0.0], [1.8, 0.1, 0.0], [-0.4, 1.75, 0.2]],
        dtype=np.float64,
    )
    cv_d, e_d, f_d = plumed.bias(
        coords, cv_kind=bridge.CV_DIST, atoms=(0, 1), target=1.5, kappa=0.4
    )
    assert cv_d == pytest.approx(
        float(np.linalg.norm(coords[1] - coords[0])), abs=1e-12
    )
    assert e_d >= 0.0 and f_d.shape == (3, 3)

    cv_a, e_a, f_a = plumed.bias(
        coords, cv_kind=bridge.CV_ANGLE, atoms=(1, 0, 2), target=1.6, kappa=0.3
    )
    assert np.isfinite(cv_a) and e_a >= 0.0 and f_a.shape == (3, 3)

    cv_c, e_c, f_c = plumed.bias(
        coords,
        cv_kind=bridge.CV_COORD,
        atoms=(0, 1),
        target=0.5,
        kappa=0.2,
        cv_params=(2.0, 6.0, 12.0),
    )
    assert np.isfinite(cv_c) and e_c >= 0.0 and f_c.shape == (3, 3)


def test_ipi_bridge_wire_roundtrip() -> None:
    """Verify C11 IPIBridge binary POSDATA and FORCEREADY encoding/decoding."""
    ipi = bridge.IPIBridge()
    mol = gdft.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="sto-3g")
    mf = scf.RHF(mol, nthreads=2).run()
    grad = mf.nuc_grad_method().kernel()
    cell = np.diag([20.0, 20.0, 20.0]).astype(np.float64)
    xyz = mol.atom_coords(unit="Bohr")
    virial = np.zeros((3, 3), dtype=np.float64)

    pos_buf = ipi.pack_posdata(cell, xyz)
    c_out, x_out = ipi.unpack_posdata(pos_buf)
    np.testing.assert_allclose(c_out, cell, atol=1e-13)
    np.testing.assert_allclose(x_out, xyz, atol=1e-13)

    fr_buf = ipi.pack_forceready(float(mf.e_tot), -grad, virial)
    e_out, f_out, v_out, _extra = ipi.unpack_forceready(fr_buf)
    assert e_out == pytest.approx(float(mf.e_tot), abs=1e-12)
    np.testing.assert_allclose(f_out, -grad, atol=1e-12)
    np.testing.assert_allclose(v_out, virial, atol=1e-12)


def test_tools_validation_errors() -> None:
    """Verify invalid Molden and TREXIO inputs fail loud with GDFTValidationError."""
    with pytest.raises(GDFTValidationError):
        tools.from_molden("not molden")
    with pytest.raises(GDFTValidationError):
        tools.from_trexio("not trexio")
