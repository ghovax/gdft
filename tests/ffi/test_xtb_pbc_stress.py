"""In-memory verification for native C11 GFN2-xTB and periodic variable-cell stress tensor."""

from __future__ import annotations

import ctypes
import time

import numpy as np
import pytest
from gdft import _ffi as ffi
from gdft._bridge import ANG_PER_BOHR, HARTREE_TO_EV, require_lib_g16, require_lib_gdft
from gdft.gto import Mole
from gdft.interop import _init_c_job_from_mf
from gdft.pbc.gto import Cell
from gdft.pbc.scf import RHF as PBCRHF
from gdft.pbc.scf import RKS as PBCRKS
from gdft.pbc.scf import pbc_stress, relax_cell
from gdft.semiempirical import GFN2XTB, GFN2XTBCalculator

_XTB_MOLECULES: dict[
    str, tuple[list[tuple[str, tuple[float, float, float]]], int, int]
] = {
    "h2o": (
        [
            ("O", (0.0, 0.0, 0.0)),
            ("H", (0.757, 0.586, 0.0)),
            ("H", (-0.757, 0.586, 0.0)),
        ],
        0,
        0,
    ),
    "ch4": (
        [
            ("C", (0.0, 0.0, 0.0)),
            ("H", (0.629, 0.629, 0.629)),
            ("H", (-0.629, -0.629, 0.629)),
            ("H", (-0.629, 0.629, -0.629)),
            ("H", (0.629, -0.629, -0.629)),
        ],
        0,
        0,
    ),
    "c2h4": (
        [
            ("C", (0.0, 0.0, 0.665)),
            ("C", (0.0, 0.0, -0.665)),
            ("H", (0.0, 0.923, 1.233)),
            ("H", (0.0, -0.923, 1.233)),
            ("H", (0.0, 0.923, -1.233)),
            ("H", (0.0, -0.923, -1.233)),
        ],
        0,
        0,
    ),
    "c6h6": (
        [
            ("C", (1.39 * np.cos(k * np.pi / 3.0), 1.39 * np.sin(k * np.pi / 3.0), 0.0))
            for k in range(6)
        ]
        + [
            ("H", (2.47 * np.cos(k * np.pi / 3.0), 2.47 * np.sin(k * np.pi / 3.0), 0.0))
            for k in range(6)
        ],
        0,
        0,
    ),
    "oh_radical": ([("O", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 0.97))], 0, 1),
    "aspirin": (
        [
            ("C", (1.240, -0.922, 0.002)),
            ("C", (2.570, -0.517, 0.008)),
            ("C", (2.866, 0.844, 0.002)),
            ("C", (1.833, 1.777, -0.011)),
            ("C", (0.503, 1.372, -0.017)),
            ("C", (0.207, 0.011, -0.011)),
            ("C", (-0.858, 2.382, -0.025)),
            ("O", (-0.649, 3.575, -0.044)),
            ("O", (-2.022, 1.745, -0.011)),
            ("O", (-1.095, -0.377, -0.024)),
            ("C", (-2.035, 0.068, -0.926)),
            ("O", (-1.841, 0.903, -1.778)),
            ("C", (-3.377, -0.583, -0.742)),
            ("H", (1.008, -1.982, 0.007)),
            ("H", (3.375, -1.245, 0.018)),
            ("H", (3.902, 1.161, 0.007)),
            ("H", (2.065, 2.838, -0.016)),
            ("H", (-2.750, 2.385, -0.020)),
            ("H", (-3.857, -0.259, 0.181)),
            ("H", (-4.020, -0.320, -1.580)),
            ("H", (-3.259, -1.665, -0.695)),
        ],
        0,
        0,
    ),
}


@pytest.mark.parametrize(
    "name", ["h2o", "ch4", "c2h4", "c6h6", "oh_radical", "aspirin"]
)
def test_xtb_analytic_grad_vs_fd(name: str) -> None:
    """Verify GFN2-xTB analytic nuclear gradient matches central finite differences to < 1e-6 Ha/bohr."""
    atoms, charge, spin = _XTB_MOLECULES[name]
    mol = Mole(
        atom=atoms, basis="sto-3g", charge=charge, spin=spin, unit="Angstrom"
    ).build()
    xtb = GFN2XTB(mol, etol=1e-12, qtol=1e-11)
    grad = xtb.nuc_grad_method().kernel()
    assert xtb.converged
    assert np.isfinite(xtb.e_tot)
    assert abs(float(np.sum(xtb.mulliken_charges())) - charge) < 1e-10
    assert float(np.max(np.abs(np.sum(grad, axis=0)))) < 1e-10

    coords_bohr = mol.atom_coords(unit="Bohr")
    syms = [mol.atom_symbol(i) for i in range(mol.natm)]
    step = 1e-5
    check_atoms = range(mol.natm) if name != "aspirin" else [0, 6, 9, 12, 17]
    for a in check_atoms:
        for c in range(3):
            xp = coords_bohr.copy()
            xp[a, c] += step
            xm = coords_bohr.copy()
            xm[a, c] -= step
            mp = Mole(
                atom=[(s, tuple(r)) for s, r in zip(syms, xp, strict=True)],
                basis="sto-3g",
                charge=charge,
                spin=spin,
                unit="Bohr",
            ).build()
            mm = Mole(
                atom=[(s, tuple(r)) for s, r in zip(syms, xm, strict=True)],
                basis="sto-3g",
                charge=charge,
                spin=spin,
                unit="Bohr",
            ).build()
            ep = GFN2XTB(mp, etol=1e-12, qtol=1e-11).kernel()
            em = GFN2XTB(mm, etol=1e-12, qtol=1e-11).kernel()
            fd = (ep - em) / (2.0 * step)
            assert abs(grad[a, c] - fd) < 1e-6, (
                f"{name} atom {a} comp {c}: ana={grad[a, c]} fd={fd}"
            )


def test_xtb_aspirin_speed() -> None:
    """Verify native C11 GFN2-xTB energy + analytic gradient on 21-atom aspirin runs in < 5 ms."""
    atoms, charge, spin = _XTB_MOLECULES["aspirin"]
    mol = Mole(
        atom=atoms, basis="sto-3g", charge=charge, spin=spin, unit="Angstrom"
    ).build()
    xtb = GFN2XTB(mol)
    xtb.nuc_grad_method().kernel()
    times_ms = []
    for _ in range(10):
        t0 = time.perf_counter()
        xtb._run_c(need_grad=True)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    assert min(times_ms) < 5.0, (
        f"aspirin GFN2-xTB E+grad too slow: min={min(times_ms):.3f}ms"
    )


def test_xtb_ase_calculator() -> None:
    """Verify GFN2XTBCalculator interoperates cleanly with ASE Atoms in memory."""
    ase = pytest.importorskip("ase")
    atoms = ase.Atoms(
        "OH2", positions=[(0.0, 0.0, 0.0), (0.757, 0.586, 0.0), (-0.757, 0.586, 0.0)]
    )
    atoms.calc = GFN2XTBCalculator()
    e_ev = atoms.get_potential_energy()
    forces_ev_ang = atoms.get_forces()
    dip = atoms.get_dipole_moment()

    mol = Mole(
        atom=[
            ("O", (0.0, 0.0, 0.0)),
            ("H", (0.757, 0.586, 0.0)),
            ("H", (-0.757, 0.586, 0.0)),
        ],
        basis="sto-3g",
        unit="Angstrom",
    ).build()
    xtb = GFN2XTB(mol)
    g_au = xtb.nuc_grad_method().kernel()
    assert abs(e_ev - xtb.e_tot * HARTREE_TO_EV) < 1e-10
    assert np.allclose(
        forces_ev_ang, -g_au * (HARTREE_TO_EV / ANG_PER_BOHR), atol=1e-10
    )
    assert np.allclose(dip, xtb.dip_moment(unit="AU") * ANG_PER_BOHR, atol=1e-10)


def _eval_pbc_energy(cell: Cell, xc: str | None) -> float:
    mf = PBCRHF(cell, nthreads=2) if xc is None else PBCRKS(cell, xc=xc, nthreads=2)
    lib = require_lib_gdft()
    lib_g16 = require_lib_g16()
    job, _inp, func, _buf = _init_c_job_from_mf(mf, nthreads=2)
    try:
        a_bohr = np.asarray(cell.lattice_vectors(), dtype=np.float64)
        job.n_tv = int(a_bohr.shape[0])
        for d in range(job.n_tv):
            for c in range(3):
                job.tv[3 * d + c] = float(a_bohr[d, c])
        job.pbc_nk = int(cell.pbc_nk)
        cres = ffi.gdft_res()
        rc = lib.gdft_pbc_run(ctypes.byref(job), 0, ctypes.byref(cres))
        assert rc == 0
        return float(cres.energy)
    finally:
        lib_g16.g16_func_close(func)


@pytest.mark.parametrize(
    ("name", "atoms", "lattice", "xc"),
    [
        (
            "1d_h2_rhf",
            [("H", (0.0, 0.0, 0.0)), ("H", (1.4, 0.0, 0.0))],
            [[3.2, 0.0, 0.0]],
            None,
        ),
        (
            "1d_h2_pbe",
            [("H", (0.0, 0.0, 0.0)), ("H", (1.4, 0.0, 0.0))],
            [[3.2, 0.0, 0.0]],
            "pbe",
        ),
        (
            "3d_he_triclinic_rhf",
            [("He", (0.0, 0.0, 0.0))],
            [[4.0, 0.3, 0.1], [0.2, 4.2, 0.15], [0.1, 0.2, 4.1]],
            None,
        ),
        (
            "3d_he_cubic_pbe",
            [("He", (0.0, 0.0, 0.0))],
            [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
            "pbe",
        ),
    ],
)
def test_pbc_stress_vs_fd(
    name: str,
    atoms: list[tuple[str, tuple[float, float, float]]],
    lattice: list[list[float]],
    xc: str | None,
) -> None:
    """Verify all 6 independent components of periodic stress tensor match central FD to < 1e-6 Ha/bohr^3."""
    cell = Cell(atom=atoms, a=lattice, basis="sto-3g", unit="Bohr", pbc_nk=1).build()
    mf = PBCRHF(cell, nthreads=2) if xc is None else PBCRKS(cell, xc=xc, nthreads=2)
    info = pbc_stress(mf, nthreads=2)
    sig = info["stress"]
    vol = info["volume"]
    assert info["converged"]
    assert np.allclose(sig, sig.T, atol=1e-14)
    assert np.allclose(sig, info["stress_nuc"] + info["stress_elec"], atol=1e-13)

    h_fd = 3e-4
    coords0 = cell.atom_coords(unit="Bohr")
    a0 = np.asarray(cell.lattice_vectors(), dtype=np.float64)
    fd = np.zeros((3, 3), dtype=np.float64)
    for al, be in [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]:
        e_mat = np.zeros((3, 3), dtype=np.float64)
        if al == be:
            e_mat[al, al] = 1.0
        else:
            e_mat[al, be] = e_mat[be, al] = 0.5
        dp = np.eye(3) + h_fd * e_mat
        dm = np.eye(3) - h_fd * e_mat
        cp = Cell(
            atom=[
                (s, tuple(p)) for (s, _), p in zip(atoms, coords0 @ dp.T, strict=True)
            ],
            a=a0 @ dp.T,
            basis="sto-3g",
            unit="Bohr",
            pbc_nk=1,
        ).build()
        cm = Cell(
            atom=[
                (s, tuple(p)) for (s, _), p in zip(atoms, coords0 @ dm.T, strict=True)
            ],
            a=a0 @ dm.T,
            basis="sto-3g",
            unit="Bohr",
            pbc_nk=1,
        ).build()
        ep = _eval_pbc_energy(cp, xc)
        em = _eval_pbc_energy(cm, xc)
        fd[al, be] = fd[be, al] = (ep - em) / (2.0 * vol * h_fd)
    max_err = float(np.max(np.abs(sig - fd)))
    assert max_err < 1e-6, f"{name}: max|sig - fd| = {max_err:.3e}"
    if name == "3d_he_cubic_pbe":
        assert abs(sig[0, 0] - sig[1, 1]) < 1e-7
        assert abs(sig[1, 1] - sig[2, 2]) < 1e-7
        assert abs(sig[0, 1]) < 1e-7


def test_pbc_equilibrium_cell_relaxation() -> None:
    """Verify variable-cell relaxation driven by C11 stress tensor converges to zero-stress minimum."""
    cell = Cell(
        atom=[("H", (0.0, 0.0, 0.0)), ("H", (1.35, 0.0, 0.0))],
        a=[[2.7, 0.0, 0.0]],
        basis="sto-3g",
        unit="Bohr",
        pbc_nk=1,
    ).build()
    relaxed, hist = relax_cell(
        cell, xc=None, max_steps=15, stress_tol=1e-4, step_size=0.4, nthreads=2
    )
    assert len(hist) >= 2
    assert hist[-1]["energy"] < hist[0]["energy"]
    assert hist[-1]["max_stress"] < 1e-4
    # Verify relaxed lattice constant is a true energy minimum
    e_opt = hist[-1]["energy"]
    a_opt = np.asarray(relaxed.lattice_vectors(), dtype=np.float64)
    x_opt = relaxed.atom_coords(unit="Bohr")
    for s in (0.98, 1.02):
        c_pert = Cell(
            atom=[("H", tuple(x_opt[0] * s)), ("H", tuple(x_opt[1] * s))],
            a=a_opt * s,
            basis="sto-3g",
            unit="Bohr",
            pbc_nk=1,
        ).build()
        assert _eval_pbc_energy(c_pert, None) > e_opt
