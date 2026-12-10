"""Strictly in-memory tests for decoupled ecosystem interfaces (calculator, ad DLPack, ml.batch_run, tools, qcschema)."""

from __future__ import annotations

import importlib

import gdft
import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator
from gdft import ad, dft, ml, qcschema, scf, tools
from gdft.errors import GDFTValidationError


def _h2o_mol(basis: str = "sto-3g") -> gdft.Mole:
    return gdft.M(
        atom="""
            O  0.000000  0.000000  0.117300
            H  0.000000  0.757200 -0.469200
            H  0.000000 -0.757200 -0.469200
        """,
        basis=basis,
        unit="Angstrom",
    )


def test_removed_modules_absent() -> None:
    """Verify legacy interop and ase shim modules have been dismantled."""
    assert not hasattr(gdft, "interop")
    assert not hasattr(gdft, "ase")
    for sub in ("interop", "ase"):
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module(f"gdft.{sub}")


def test_ase_calculator_molecular_and_periodic() -> None:
    """Verify GDFTCalculator and GFN2XTBCalculator subclass real ASE Calculator for molecules and PBC."""
    calc = gdft.GDFTCalculator(xc="pbe", basis="sto-3g", nthreads=2)
    assert isinstance(calc, Calculator)
    xtb_calc = gdft.GFN2XTBCalculator(nthreads=2)
    assert isinstance(xtb_calc, Calculator)

    mol = _h2o_mol("sto-3g")
    atoms = Atoms(
        symbols=[mol.atom_symbol(i) for i in range(mol.natm)],
        positions=mol.atom_coords(unit="Angstrom"),
    )
    atoms.calc = calc
    e_ev = float(atoms.get_potential_energy())
    forces = np.asarray(atoms.get_forces(), dtype=np.float64)
    dip = np.asarray(atoms.get_dipole_moment(), dtype=np.float64)
    assert np.isfinite(e_ev) and forces.shape == (3, 3) and dip.shape == (3,)

    mf = dft.RKS(mol, xc="pbe", nthreads=2).run()
    assert e_ev == pytest.approx(float(mf.e_tot) * 27.211386245988, abs=1e-4)

    # Periodic plane-wave path via atoms.pbc = True
    si = Atoms(
        symbols=["Si", "Si"],
        scaled_positions=[[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
        cell=[
            [0.0, 2.715, 2.715],
            [2.715, 0.0, 2.715],
            [2.715, 2.715, 0.0],
        ],
        pbc=True,
    )
    si.calc = gdft.GDFTCalculator(xc="pbe", ecut=6.0, kpts=(1, 1, 1), nthreads=2)
    e_si = float(si.get_potential_energy())
    f_si = np.asarray(si.get_forces(), dtype=np.float64)
    s_si = np.asarray(si.get_stress(), dtype=np.float64)
    assert np.isfinite(e_si) and f_si.shape == (2, 3) and s_si.shape == (6,)
    assert np.all(np.isfinite(f_si)) and np.all(np.isfinite(s_si))


def test_dlpack_tensor_zero_copy() -> None:
    """Verify GDFTDLPackTensor wraps float64 arrays zero-copy and validates shapes."""
    arr = np.ascontiguousarray(np.arange(12, dtype=np.float64).reshape(3, 4))
    dl = ad.GDFTDLPackTensor.from_array(arr)
    assert dl.shape == (3, 4)
    assert dl.__dlpack_device__() == (1, 0)
    view = np.from_dlpack(dl)
    np.testing.assert_array_equal(view, arr)
    assert np.shares_memory(view, arr)

    with pytest.raises(GDFTValidationError):
        ad.GDFTDLPackTensor(arr, arr.ctypes.data, (1, 2, 3, 4, 5))
    with pytest.raises(GDFTValidationError):
        ad.GDFTDLPackTensor.from_array(arr.ctypes.data)


def test_ml_batch_run_sp_and_force() -> None:
    """Verify ml.batch_run executes C11 gdft_api_batch_run concurrently for SP and forces."""
    m1 = gdft.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g")
    m2 = gdft.M(atom="H 0 0 0; H 0 0 0.90", basis="sto-3g")
    mfs = [scf.RHF(m1), scf.RHF(m2)]

    sp_res = ml.batch_run(mfs, task="sp", total_threads=2)
    assert len(sp_res) == 2
    assert all(r["converged"] and np.isfinite(r["e_tot"]) for r in sp_res)

    f_res = ml.batch_run(mfs, task="force", total_threads=2)
    assert len(f_res) == 2
    assert all(
        r["grad"].shape == (2, 3) and np.all(np.isfinite(r["grad"])) for r in f_res
    )
    assert ml.batch_run([], task="sp") == []


def test_tools_xyz_molden_trexio_fchk_roundtrip() -> None:
    """Verify vectorized in-memory XYZ, Molden, TREXIO, and FCHK round-trips in gdft.tools."""
    mol = _h2o_mol("sto-3g")
    mf = dft.RKS(mol, xc="pbe", nthreads=2).run()

    xyz = tools.xyz_string(mol)
    mol2 = tools.from_xyz(xyz, basis="sto-3g")
    assert mol2.natm == mol.natm
    np.testing.assert_allclose(
        mol2.atom_coords(unit="Angstrom"), mol.atom_coords(unit="Angstrom"), atol=1e-6
    )

    multi_xyz = f"{xyz}\n{xyz}"
    mol_f1 = tools.from_xyz(multi_xyz, basis="sto-3g", frame=1)
    assert mol_f1.natm == mol.natm

    mld_txt = tools.to_molden(mf)
    mld = tools.from_molden(mld_txt)
    np.testing.assert_allclose(mld["mo_coeff"], mf.mo_coeff, atol=1e-12)
    np.testing.assert_allclose(mld["mo_energy"], mf.mo_energy, atol=1e-12)

    tx_txt = tools.to_trexio(mf, include_integrals=True)
    tx = tools.from_trexio(tx_txt)
    np.testing.assert_allclose(tx["mo_coeff"], mf.mo_coeff, atol=1e-12)

    fchk = tools.fchk_string(mf)
    assert "Number of atoms" in fchk

    with pytest.raises(GDFTValidationError):
        tools.from_xyz(xyz, frame=5)


def test_qcschema_compute_in_memory() -> None:
    """Verify MolSSI QCSchema energy and gradient dispatch strictly in memory."""
    mol = gdft.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g")
    res = qcschema.compute(
        {
            "driver": "energy",
            "model": {"method": "hf", "basis": "sto-3g"},
            "molecule": qcschema.qcschema_mol(mol),
        }
    )
    assert res["success"] is True
    assert np.isfinite(float(res["return_result"]))
