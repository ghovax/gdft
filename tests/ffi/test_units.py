"""In-memory tests for external Pint UnitRegistry interoperability with gdft."""

from __future__ import annotations

import gdft
import numpy as np
import pint
import pytest
from gdft import _units


def test_no_public_gdft_units_module() -> None:
    """Verify gdft does not expose a public gdft.units wrapper or UnitRegistry."""
    assert not hasattr(gdft, "units")
    assert "units" not in gdft.__all__
    for removed in ("from_au", "to_au", "quantity", "has_pint", "ureg", "get_ureg"):
        assert not hasattr(_units, removed)


def test_codata_pint_parity() -> None:
    """Verify private C-boundary CODATA constants agree with an external Pint registry."""
    ureg = pint.UnitRegistry()
    ureg.enable_contexts("energy", "spectroscopy", "boltzmann")
    assert _units.BOHR == pytest.approx(
        (1.0 * ureg.bohr).to("angstrom").magnitude, rel=1e-8
    )
    assert _units.BOHR_PER_ANG == pytest.approx(1.0 / _units.BOHR, rel=1e-15)
    assert _units.HARTREE_EV == pytest.approx(
        (1.0 * ureg.hartree).to("eV").magnitude, rel=1e-8
    )
    assert _units.HARTREE_KCAL == pytest.approx(
        (1.0 * ureg.hartree).to("kcal/mol").magnitude, rel=1e-8
    )
    assert _units.HARTREE_KJ == pytest.approx(
        (1.0 * ureg.hartree).to("kJ/mol").magnitude, rel=1e-8
    )
    assert _units.HARTREE_CM == pytest.approx(
        (1.0 * ureg.hartree).to("cm^-1").magnitude, rel=1e-8
    )
    assert _units.AU_DEBYE == pytest.approx(
        (1.0 * ureg.elementary_charge * ureg.bohr).to("debye").magnitude, rel=1e-7
    )
    assert _units.AU_KELVIN == pytest.approx(
        (1.0 * ureg.hartree).to("kelvin").magnitude, rel=1e-8
    )
    assert _units.AU_GPA == pytest.approx(
        (1.0 * ureg.hartree / ureg.bohr**3).to("GPa").magnitude, rel=1e-7
    )
    assert _units.SPEED_LIGHT_AU == pytest.approx(
        (1.0 * ureg.speed_of_light).to("bohr / atomic_unit_of_time").magnitude,
        rel=1e-12,
    )


@pytest.mark.parametrize(
    ("src_unit", "dst_unit"),
    [
        ("bohr", "angstrom"),
        ("bohr", "nm"),
        ("bohr", "pm"),
        ("hartree", "eV"),
        ("hartree", "kcal/mol"),
        ("hartree", "kJ/mol"),
        ("hartree", "cm^-1"),
        ("hartree", "kelvin"),
        ("hartree", "J"),
        ("hartree/bohr", "eV/angstrom"),
        ("hartree/bohr", "N"),
        ("hartree/bohr^3", "GPa"),
        ("hartree/bohr^3", "bar"),
        ("elementary_charge * bohr", "debye"),
        ("electron_mass", "amu"),
    ],
)
def test_pint_scalar_array_roundtrip(src_unit: str, dst_unit: str) -> None:
    """Verify external Pint scalar and ndarray round-trips across physical dimensions."""
    ureg = pint.UnitRegistry()
    ureg.enable_contexts("energy", "spectroscopy", "boltzmann")
    x = 1.7320508075688772
    q = x * ureg(src_unit)
    back = q.to(dst_unit).to(src_unit).magnitude
    assert abs(back - x) / abs(x) < 1e-14

    arr = np.array([-2.5, 0.125, 4.75], dtype=np.float64)
    q_arr = arr * ureg(src_unit)
    back_arr = q_arr.to(dst_unit).to(src_unit).magnitude
    np.testing.assert_allclose(back_arr, arr, rtol=1e-14, atol=1e-15)


def test_mole_user_pint_registry() -> None:
    """Verify gdft.M and Mole.set_geom_ accept quantities from independent user registries."""
    ureg_a = pint.UnitRegistry()
    ureg_b = pint.UnitRegistry()
    coords_ang = np.array(
        [[0.0, 0.0, 0.1173], [0.0, 0.7572, -0.4692], [0.0, -0.7572, -0.4692]],
        dtype=np.float64,
    )
    mol_ref = gdft.M(
        atom="O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692",
        basis="sto-3g",
        unit="Angstrom",
    )
    mol_vec = gdft.M(
        atom=[
            ("O", coords_ang[0] * ureg_a.angstrom),
            ("H", coords_ang[1] * ureg_b.angstrom),
            ("H", coords_ang[2] * ureg_a.angstrom),
        ],
        basis="sto-3g",
    )
    mol_scalar = gdft.M(
        atom=[
            ("O", 0.0 * ureg_a.bohr, 0.0 * ureg_b.bohr, 0.1173 * ureg_a.angstrom),
            (
                "H",
                0.0 * ureg_a.bohr,
                0.7572 * ureg_b.angstrom,
                -0.4692 * ureg_a.angstrom,
            ),
            (
                "H",
                0.0 * ureg_b.bohr,
                -0.7572 * ureg_a.angstrom,
                -0.4692 * ureg_b.angstrom,
            ),
        ],
        basis="sto-3g",
    )
    mol_unit = gdft.M(
        atom="O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692",
        basis="sto-3g",
        unit=ureg_b.angstrom,
    )
    np.testing.assert_allclose(
        mol_vec.atom_coords(), mol_ref.atom_coords(), rtol=1e-7, atol=1e-12
    )
    np.testing.assert_allclose(
        mol_scalar.atom_coords(), mol_ref.atom_coords(), rtol=1e-7, atol=1e-12
    )
    np.testing.assert_allclose(
        mol_unit.atom_coords(), mol_ref.atom_coords(), rtol=1e-7, atol=1e-12
    )

    shifted = (coords_ang + np.array([0.05, 0.0, 0.0])) * ureg_b.angstrom
    mol_upd = mol_ref.set_geom_(shifted, inplace=False)
    np.testing.assert_allclose(
        mol_upd.atom_coords(), shifted.to("bohr").magnitude, rtol=1e-14, atol=1e-15
    )

    # Verify duck-typed energy and temperature boundary helpers work with external registries
    ureg_c = pint.UnitRegistry()
    ureg_c.enable_contexts("energy", "spectroscopy", "boltzmann")
    assert _units.hartree_value(1.0 * ureg_c.eV) == pytest.approx(
        1.0 / _units.HARTREE_EV, rel=1e-8
    )
    assert _units.kelvin_value(298.15 * ureg_c.kelvin) == pytest.approx(
        298.15, rel=1e-14
    )
