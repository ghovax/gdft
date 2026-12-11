"""Strictly in-memory tests for duck-typed pint.Quantity input boundaries."""

from __future__ import annotations

import ast
import pathlib

import gdft
import numpy as np
import pint
import pytest
from gdft import hessian


def test_no_internal_unit_registry_in_package() -> None:
    """Verify ffi/python/gdft/ never imports pint or calls UnitRegistry."""
    pkg_dir = pathlib.Path(gdft.__file__).resolve().parent
    for py_file in sorted(pkg_dir.rglob("*.py")):
        src = py_file.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "pint", f"forbidden pint import in {py_file}"
            elif isinstance(node, ast.ImportFrom):
                assert node.module != "pint", f"forbidden pint import in {py_file}"
            elif isinstance(node, ast.Call):
                fn = node.func
                fname = (
                    fn.id
                    if isinstance(fn, ast.Name)
                    else fn.attr
                    if isinstance(fn, ast.Attribute)
                    else ""
                )
                assert fname != "UnitRegistry", (
                    f"forbidden UnitRegistry() call in {py_file}"
                )
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                assert node.name not in ("from_au", "to_au"), (
                    f"forbidden {node.name} in {py_file}"
                )
    assert not hasattr(gdft, "units")


def test_mole_coordinates_bohr_angstrom_nm_match_raw_floats() -> None:
    """Verify duck-typed pint coordinate inputs produce identical SCF energies to raw floats."""
    ureg = pint.UnitRegistry()
    coords_bohr = np.array(
        [
            [0.0, 0.0, 0.22166487],
            [0.0, 1.43090062, -0.88665948],
            [0.0, -1.43090062, -0.88665948],
        ],
        dtype=np.float64,
    )
    coords_ang = (coords_bohr * ureg.bohr).to("angstrom").magnitude
    coords_nm = (coords_bohr * ureg.bohr).to("nm").magnitude

    mol_raw = gdft.M(
        atom=[
            ("O", tuple(coords_bohr[0])),
            ("H", tuple(coords_bohr[1])),
            ("H", tuple(coords_bohr[2])),
        ],
        basis="sto-3g",
        unit="Bohr",
    )
    e_raw = mol_raw.RHF().run().e_tot

    # Tuple * unit in bohr, angstrom, and nm
    mol_bohr_q = gdft.M(
        atom=[
            ("O", tuple(coords_bohr[0]) * ureg.bohr),
            ("H", tuple(coords_bohr[1]) * ureg.bohr),
            ("H", tuple(coords_bohr[2]) * ureg.bohr),
        ],
        basis="sto-3g",
    )
    mol_ang_q = gdft.M(
        atom=[
            ("O", tuple(coords_ang[0]) * ureg.angstrom),
            ("H", tuple(coords_ang[1]) * ureg.angstrom),
            ("H", tuple(coords_ang[2]) * ureg.angstrom),
        ],
        basis="sto-3g",
    )
    mol_nm_q = gdft.M(
        atom=[
            ("O", coords_nm[0] * ureg.nm),
            ("H", coords_nm[1] * ureg.nm),
            ("H", coords_nm[2] * ureg.nm),
        ],
        basis="sto-3g",
    )
    # Mixed scalar components across bohr, angstrom, and nm
    mol_mixed = gdft.M(
        atom=[
            (
                "O",
                coords_bohr[0, 0] * ureg.bohr,
                coords_ang[0, 1] * ureg.angstrom,
                coords_nm[0, 2] * ureg.nm,
            ),
            (
                "H",
                coords_nm[1, 0] * ureg.nm,
                coords_bohr[1, 1] * ureg.bohr,
                coords_ang[1, 2] * ureg.angstrom,
            ),
            (
                "H",
                coords_ang[2, 0] * ureg.angstrom,
                coords_nm[2, 1] * ureg.nm,
                coords_bohr[2, 2] * ureg.bohr,
            ),
        ],
        basis="sto-3g",
    )
    # String geometry with pint.Unit in nm
    atom_nm_str = f"""
        O {coords_nm[0, 0]:.16f} {coords_nm[0, 1]:.16f} {coords_nm[0, 2]:.16f}
        H {coords_nm[1, 0]:.16f} {coords_nm[1, 1]:.16f} {coords_nm[1, 2]:.16f}
        H {coords_nm[2, 0]:.16f} {coords_nm[2, 1]:.16f} {coords_nm[2, 2]:.16f}
    """
    mol_unit_nm = gdft.M(atom=atom_nm_str, basis="sto-3g", unit=ureg.nm)

    for mol_q in (mol_bohr_q, mol_ang_q, mol_nm_q, mol_mixed, mol_unit_nm):
        np.testing.assert_allclose(
            mol_q.atom_coords(), coords_bohr, rtol=1e-12, atol=1e-12
        )
        assert abs(mol_q.RHF().run().e_tot - e_raw) < 1e-12

    # atom_coords(unit=pint.Unit) and set_geom_(pint.Quantity)
    np.testing.assert_allclose(
        mol_raw.atom_coords(unit=ureg.nm), coords_nm, rtol=1e-12, atol=1e-12
    )
    shifted_nm = coords_nm + np.array(
        [[0.0, 0.0, 0.005], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    )
    mol_shifted_q = mol_raw.set_geom_(shifted_nm * ureg.nm, inplace=False)
    shifted_bohr = (shifted_nm * ureg.nm).to("bohr").magnitude
    mol_shifted_raw = mol_raw.set_geom_(shifted_bohr, unit="Bohr", inplace=False)
    assert (
        abs(mol_shifted_q.RHF().run().e_tot - mol_shifted_raw.RHF().run().e_tot) < 1e-12
    )


def test_mole_point_charges_and_energy_nuc_pint_quantities() -> None:
    """Verify point_charges and energy_nuc accept duck-typed pint.Quantity coordinates."""
    ureg = pint.UnitRegistry()
    chg_bohr = np.array([[0.0, 0.0, 4.0], [0.0, 0.0, -4.0]], dtype=np.float64)
    chg_ang = (chg_bohr * ureg.bohr).to("angstrom").magnitude
    chg_q = np.array([0.25, -0.25], dtype=np.float64)

    geom = """
        H 0.0 0.0 0.0
        H 0.0 0.0 1.4
    """
    mol_raw = gdft.M(
        atom=geom, basis="sto-3g", unit="Bohr", point_charges=(chg_bohr, chg_q)
    )
    mol_pint = gdft.M(
        atom=geom,
        basis="sto-3g",
        unit="Bohr",
        point_charges=(chg_ang * ureg.angstrom, chg_q),
    )
    assert abs(mol_pint.RHF().run().e_tot - mol_raw.RHF().run().e_tot) < 1e-12

    coords_ang = (mol_raw.atom_coords() * ureg.bohr).to("angstrom")
    assert abs(mol_raw.energy_nuc(coords=coords_ang) - mol_raw.energy_nuc()) < 1e-12


@pytest.mark.parametrize(
    ("temp_spec", "press_spec"),
    [
        ("298.15 kelvin", "1.0 atm"),
        ("25.0 degC", "1.0 atm"),
        ("25.0 degC", "1.01325 bar"),
        ("298.15 kelvin", "101325.0 Pa"),
    ],
)
def test_hessian_and_thermo_pint_temperature_pressure(
    temp_spec: str, press_spec: str
) -> None:
    """Verify Hessian and RRHO thermo accept duck-typed temperature and pressure quantities."""
    ureg = pint.UnitRegistry()
    t_val, t_unit = temp_spec.split()
    p_val, p_unit = press_spec.split()
    t_q = ureg.Quantity(float(t_val), t_unit)
    p_q = ureg.Quantity(float(p_val), p_unit)

    mol = gdft.M(
        atom="""
            O 0.000000 0.000000 0.117300
            H 0.000000 0.757200 -0.469200
            H 0.000000 -0.757200 -0.469200
        """,
        basis="sto-3g",
        unit="Angstrom",
    )
    mf = mol.RHF().run()

    hess_raw = mf.Hessian(temp_k=298.15, press_atm=1.0).run()
    hess_q = mf.Hessian(temp_k=t_q, press_atm=p_q).run()

    assert abs(hess_q.temp_k - 298.15) < 1e-12
    assert abs(hess_q.press_atm - 1.0) < 1e-12
    assert abs(hess_q.e_tot - hess_raw.e_tot) < 1e-12
    assert abs(hess_q.zpe - hess_raw.zpe) < 1e-12
    assert abs(hess_q.e_thermal - hess_raw.e_thermal) < 1e-12
    assert abs(hess_q.h_thermal - hess_raw.h_thermal) < 1e-12
    assert abs(hess_q.g_thermal - hess_raw.g_thermal) < 1e-12
    assert abs(hess_q.s_tot - hess_raw.s_tot) < 1e-12
    np.testing.assert_allclose(hess_q.de, hess_raw.de, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(hess_q.freq_cm, hess_raw.freq_cm, rtol=1e-12, atol=1e-12)

    harm = hessian.thermo.harmonic_analysis(mol, hess_raw.de)
    th_raw = hessian.thermo.thermo(
        mf, harm["freq_au"], temperature=298.15, pressure=101325.0
    )
    th_q = hessian.thermo.thermo(mf, harm["freq_au"], temperature=t_q, pressure=p_q)
    for key in ("temperature", "pressure", "ZPE", "E_tot", "H_tot", "S_tot", "G_tot"):
        assert abs(th_q[key][0] - th_raw[key][0]) < 1e-12

    rot_raw = hessian.thermo.rotation_const(
        mol.atom_mass_list(), mol.atom_coords(unit="Bohr")
    )
    rot_q = hessian.thermo.rotation_const(
        mol.atom_mass_list(),
        (mol.atom_coords(unit="Bohr") * ureg.bohr).to("angstrom"),
    )
    np.testing.assert_allclose(rot_q, rot_raw, rtol=1e-12, atol=1e-12)


def test_independent_user_registries_interoperate() -> None:
    """Verify distinct caller-owned UnitRegistry instances work simultaneously."""
    ureg_geom = pint.UnitRegistry()
    ureg_thermo = pint.UnitRegistry()

    mol = gdft.M(
        atom=[
            ("H", (0.0, 0.0, 0.0) * ureg_geom.bohr),
            ("H", (0.0, 0.0, 1.4) * ureg_geom.bohr),
        ],
        basis="sto-3g",
    )
    mf = mol.RHF().run()
    hess_q = mf.Hessian(
        temp_k=ureg_thermo.Quantity(25.0, "degC"),
        press_atm=101325.0 * ureg_thermo.Pa,
    ).run()
    hess_raw = mf.Hessian(temp_k=298.15, press_atm=1.0).run()
    assert abs(hess_q.g_thermal - hess_raw.g_thermal) < 1e-12
