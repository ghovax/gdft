"""Strictly in-memory tests for duck-typed pint.Quantity input boundaries."""

from __future__ import annotations

import ast
import pathlib

import gdft
import numpy as np
import pint
import pytest
from gdft import _units, hessian, symm
from gdft.errors import GDFTValidationError
from gdft.pbc import gto as pbc_gto


def test_single_private_unit_registry() -> None:
    """Verify pint and UnitRegistry live solely in private gdft._units (never exposed publicly)."""
    pkg_dir = pathlib.Path(gdft.__file__).resolve().parent
    for py_file in sorted(pkg_dir.rglob("*.py")):
        src = py_file.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py_file))
        is_units_mod = py_file.name == "_units.py"
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if not is_units_mod:
                        assert alias.name != "pint", (
                            f"forbidden pint import in {py_file}"
                        )
            elif isinstance(node, ast.ImportFrom):
                if not is_units_mod:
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
                if not is_units_mod:
                    assert fname != "UnitRegistry", (
                        f"forbidden UnitRegistry() call in {py_file}"
                    )
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                assert node.name not in ("from_au", "to_au"), (
                    f"forbidden {node.name} in {py_file}"
                )
    assert not hasattr(gdft, "units")


def test_mole_coords_pint_units() -> None:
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


def test_mole_point_charges_pint() -> None:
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
def test_hessian_thermo_pint_tp(temp_spec: str, press_spec: str) -> None:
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


def test_independent_pint_registries() -> None:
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


def test_pint_unit_conv() -> None:
    """Verify _units pint-backed length, energy, dipole, quadrupole, temperature, and pressure conversions."""
    ureg = pint.UnitRegistry()
    ureg.enable_contexts("energy", "spectroscopy", "boltzmann", "chemistry")

    # Length conversions across PySCF aliases and SI strings
    val_bohr = 2.5
    for u_str, u_pint in [
        ("Bohr", "bohr"),
        ("B", "bohr"),
        ("AU", "bohr"),
        ("Angstrom", "angstrom"),
        ("A", "angstrom"),
        ("nm", "nm"),
        ("pm", "pm"),
    ]:
        expected = float(ureg.Quantity(val_bohr, "bohr").to(u_pint).magnitude)
        got = float(_units.from_bohr(val_bohr, u_str))
        assert abs(got - expected) < 1e-12
        assert abs(float(_units.to_bohr(got, u_str)) - val_bohr) < 1e-12

    # Energy conversions including kcal/mol, kJ/mol, eV, cm^-1, and complex arrays
    e_ha = 0.75
    for u_str, u_pint in [
        ("Hartree", "hartree"),
        ("Ha", "hartree"),
        ("AU", "hartree"),
        ("eV", "eV"),
        ("ev", "eV"),
        ("kcal/mol", "kcal/mol"),
        ("kJ/mol", "kJ/mol"),
        ("cm^-1", "cm^-1"),
        ("cm-1", "cm^-1"),
    ]:
        expected = float(ureg.Quantity(e_ha, "hartree").to(u_pint).magnitude)
        got = float(_units.from_hartree(e_ha, u_str))
        assert abs(got - expected) / abs(expected) < 1e-12
        assert abs(float(_units.to_hartree(got, u_str)) - e_ha) < 1e-12

    # Complex array preservation (Wannier90 H(R))
    z_ha = np.array([0.25 + 0.5j, -0.1 + 0.2j], dtype=np.complex128)
    z_ev = _units.from_hartree(z_ha, "eV")
    assert np.iscomplexobj(z_ev)
    np.testing.assert_allclose(
        _units.to_hartree(z_ev, "eV"), z_ha, rtol=1e-12, atol=1e-12
    )

    # User pint.Quantity with default registry (no contexts enabled) for kcal/mol and cm^-1
    plain_ureg = pint.UnitRegistry()
    q_ev = 27.211386245981 * plain_ureg.eV
    assert abs(float(_units.to_hartree(q_ev)) - 1.0) < 1e-12
    q_kcal = plain_ureg.Quantity(_units.HARTREE_KCAL, "kcal/mol")
    assert abs(float(_units.to_hartree(q_kcal)) - 1.0) < 1e-12

    # Dipole and quadrupole
    d_au = 1.25
    assert (
        abs(float(_units.from_au_dipole(d_au, "Debye")) - d_au * _units.AU_DEBYE)
        < 1e-12
    )
    assert abs(float(_units.from_au_dipole(d_au, "AU")) - d_au) < 1e-12
    assert abs(float(_units.from_au_dipole(d_au, "e*bohr")) - d_au) < 1e-12
    d_cm_expected = float(
        ureg.Quantity(d_au, "elementary_charge * bohr").to("C * m").magnitude
    )
    assert abs(float(_units.from_au_dipole(d_au, "C*m")) - d_cm_expected) < 1e-35
    assert (
        abs(
            float(_units.from_au_quadrupole(1.0, "DebyeAngstrom"))
            - (_units.AU_DEBYE * _units.BOHR)
        )
        < 1e-12
    )

    # Temperature and pressure
    assert abs(_units.to_kelvin(25.0, "degC") - 298.15) < 1e-12
    assert abs(_units.to_kelvin(298.15, "K") - 298.15) < 1e-12
    assert abs(_units.to_atm(1.01325, "bar") - 1.0) < 1e-12
    assert abs(_units.to_atm(101325.0, "Pa") - 1.0) < 1e-12
    assert abs(_units.to_pascal(1.0, "atm") - 101325.0) < 1e-12

    # Invalid/incompatible units fail cleanly
    with pytest.raises(ValueError):
        _units.to_bohr(1.0, "not_a_unit")
    with pytest.raises(ValueError):
        _units.to_bohr(1.0, "eV")
    with pytest.raises(ValueError):
        _units.from_au_dipole(1.0, "nm")


def test_public_apis_string_units() -> None:
    """Verify Mole, SCF dipole/quadrupole, Hessian rotation_const, symm, and Cell accept pint string units."""
    ureg = pint.UnitRegistry()
    mol_ang = gdft.M(
        atom="""
            O 0.000000 0.000000 0.117300
            H 0.000000 0.757200 -0.469200
            H 0.000000 -0.757200 -0.469200
        """,
        basis="sto-3g",
        unit="Angstrom",
    )
    coords_pm = mol_ang.atom_coords(unit="pm")
    coords_nm = mol_ang.atom_coords(unit="nm")
    np.testing.assert_allclose(
        coords_pm, mol_ang.atom_coords(unit="Angstrom") * 100.0, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        coords_nm, mol_ang.atom_coords(unit="Angstrom") * 0.1, rtol=1e-12, atol=1e-12
    )

    mol_pm = gdft.M(
        atom=[
            ("O", tuple(coords_pm[0])),
            ("H", tuple(coords_pm[1])),
            ("H", tuple(coords_pm[2])),
        ],
        basis="sto-3g",
        unit="pm",
    )
    np.testing.assert_allclose(
        mol_pm.atom_coords(unit="Bohr"),
        mol_ang.atom_coords(unit="Bohr"),
        rtol=1e-12,
        atol=1e-12,
    )

    # Symmetry detection with nm string unit
    pg_ang, _, _ = symm.detect_symm(mol_ang)
    pg_nm, _, _ = symm.detect_symm(
        [
            ("O", tuple(coords_nm[0])),
            ("H", tuple(coords_nm[1])),
            ("H", tuple(coords_nm[2])),
        ],
        unit="nm",
    )
    assert pg_nm == pg_ang == "C2v"

    # SCF dipole and quadrupole across string and pint.Unit targets
    mf = mol_ang.RHF().run()
    dip_au = mf.dip_moment(unit="AU")
    dip_d = mf.dip_moment(unit="Debye")
    dip_cm = mf.dip_moment(unit="C*m")
    np.testing.assert_allclose(dip_d, dip_au * _units.AU_DEBYE, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        dip_cm,
        (dip_au * ureg.elementary_charge * ureg.bohr).to("C * m").magnitude,
        rtol=1e-12,
        atol=1e-35,
    )
    quad_au = mf.quad_moment(unit="AU")
    quad_da = mf.quad_moment(unit="DebyeAngstrom")
    np.testing.assert_allclose(
        quad_da, quad_au * (_units.AU_DEBYE * _units.BOHR), rtol=1e-12, atol=1e-12
    )

    # Rotational constants across GHz, MHz, cm^-1, AU
    rot_au = hessian.thermo.rotation_const(
        mol_ang.atom_mass_list(), mol_ang.atom_coords(unit="Bohr"), unit="AU"
    )
    rot_ghz = hessian.thermo.rotation_const(
        mol_ang.atom_mass_list(), mol_ang.atom_coords(unit="Bohr"), unit="GHz"
    )
    rot_cm = hessian.thermo.rotation_const(
        mol_ang.atom_mass_list(), mol_ang.atom_coords(unit="Bohr"), unit="cm^-1"
    )
    np.testing.assert_allclose(
        rot_ghz, _units.from_hartree(rot_au, "GHz"), rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        rot_cm, _units.from_hartree(rot_au, "cm^-1"), rtol=1e-12, atol=1e-12
    )

    # PBC Cell lattice parsing with nm string and pint.Quantity
    lat_ang = np.eye(3) * 4.0
    lat_bohr_ang = pbc_gto._parse_lattice(lat_ang, "Angstrom")
    lat_bohr_nm = pbc_gto._parse_lattice(lat_ang * 0.1, "nm")
    lat_bohr_q = pbc_gto._parse_lattice((lat_ang * 0.1) * ureg.nm, "Bohr")
    np.testing.assert_allclose(lat_bohr_nm, lat_bohr_ang, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(lat_bohr_q, lat_bohr_ang, rtol=1e-12, atol=1e-12)

    # Public API invalid unit raises GDFTValidationError
    with pytest.raises(GDFTValidationError):
        mol_ang.atom_coords(unit="invalid_unit")
    with pytest.raises(GDFTValidationError):
        mf.dip_moment(unit="invalid_unit")
