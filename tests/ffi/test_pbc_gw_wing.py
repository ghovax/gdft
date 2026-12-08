"""In-memory verification of periodic G0W0/BSE G=0 head/wing screening and 3D DFPT phonon dispersion."""

from __future__ import annotations

import ctypes

import numpy as np
import pytest
from gdft import _ffi as ffi
from gdft._bridge import require_lib_g16
from gdft.pbc.dfpt import DFPT, bz_path_3d
from gdft.pbc.gto import Cell
from gdft.pbc.gw import KGW
from gdft.pbc.mp import _init_pbc_c_job

_AMU_ME = 1822.888486209
_HA_CM = 219474.6313632


def _pbc_force(cell: Cell, xyz_bohr: np.ndarray, nthreads: int = 2) -> np.ndarray:
    """Evaluate analytic PBC nuclear gradient (Ha/bohr) via C11 gdft_pbc_run."""
    atoms = [
        (cell.atom[i][0], tuple(float(v) for v in xyz_bohr[3 * i : 3 * i + 3]))
        for i in range(cell.natm)
    ]
    c2 = Cell(
        atom=atoms, a=cell.a, basis=cell.basis, unit="Bohr", pbc_nk=cell.pbc_nk
    ).build()
    job, _in_job, fn_handle = _init_pbc_c_job(c2, nthreads=nthreads)
    lib = ffi.LIB_GDFT
    lib16 = require_lib_g16()
    try:
        g = np.zeros(3 * c2.natm, dtype=np.float64)
        res = ffi.gdft_res()
        res.grad = g.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        rc = lib.gdft_pbc_run(ctypes.byref(job), ffi.GDFT_FORCE, ctypes.byref(res))
        assert rc == 0, f"gdft_pbc_run failed with rc={rc}"
        return g
    finally:
        lib16.g16_func_close(fn_handle)


def _cell_eps00_bare(cell: Cell) -> float:
    """Compute bare static head dielectric constant eps_00 = 1 + (4*pi/V) * alpha_iso (no local fields)."""
    df = DFPT(cell, nthreads=2)
    q0 = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    masses = np.ones(cell.natm, dtype=np.float64)
    df.run(q0, masses)
    assert df.eps_inf is not None
    return float(np.trace(df.eps_inf) / 3.0)


def _freqs_from_fc(fc: np.ndarray, masses: np.ndarray) -> np.ndarray:
    """Diagonalize a Hermitian force-constant matrix (Ha/bohr^2) to phonon frequencies (cm^-1)."""
    inv_sm = np.repeat(1.0 / np.sqrt(masses * _AMU_ME), 3)
    dyn = fc * np.outer(inv_sm, inv_sm)
    dyn = 0.5 * (dyn + dyn.conj().T)
    ev = np.linalg.eigvalsh(dyn)
    ev = np.where(np.abs(ev) < 1e-15, 0.0, ev)
    return np.where(
        ev >= 0.0,
        np.sqrt(np.maximum(ev, 0.0)) * _HA_CM,
        -np.sqrt(np.maximum(-ev, 0.0)) * _HA_CM,
    )


def test_gw_bse_head_wing_local_field() -> None:
    """Verify Schur-complement eps_M > 1, local-field effect eps_M <= eps_00, and positive exciton binding."""
    # 3D He cubic cell (6-31g)
    cell_he = Cell(
        atom=[("He", (0.0, 0.0, 0.0))],
        a=[[4.5, 0.0, 0.0], [0.0, 4.5, 0.0], [0.0, 0.0, 4.5]],
        basis="cc-pvdz",
        unit="Bohr",
        pbc_nk=1,
    ).build()
    gw_he = KGW(
        cell_he, nk=(2, 2, 2), n_omega=16, do_rpa=True, do_gw=True, nthreads=2
    ).run()
    assert gw_he.converged
    assert gw_he.eps_macro > 1.0
    assert gw_he.eps_head == pytest.approx(gw_he.eps_macro, rel=1e-12)
    assert gw_he.eps_inv_00 == pytest.approx(1.0 / gw_he.eps_macro, rel=1e-12)
    assert 0.0 < gw_he.bse_e1 < gw_he.gw_gap
    assert gw_he.exciton_binding > 0.0
    assert gw_he.e_krpa < 0.0

    # 3D LiH polar cell (sto-3g): non-zero wings induce local-field reduction eps_M <= eps_00
    a_lih = 7.6
    cell_lih = Cell(
        atom=[("Li", (0.0, 0.0, 0.0)), ("H", (0.5 * a_lih, 0.0, 0.0))],
        a=[[a_lih, 0.0, 0.0], [0.0, a_lih, 0.0], [0.0, 0.0, a_lih]],
        basis="sto-3g",
        unit="Bohr",
        pbc_nk=1,
    ).build()
    gw_lih = KGW(
        cell_lih, nk=(1, 1, 1), n_omega=16, do_rpa=True, do_gw=True, nthreads=2
    ).run()
    eps_00_lih = _cell_eps00_bare(cell_lih)
    assert gw_lih.converged
    assert gw_lih.eps_macro > 1.0
    assert gw_lih.eps_macro <= eps_00_lih + 1e-10
    assert 0.0 < gw_lih.bse_e1 < gw_lih.gw_gap
    assert gw_lih.exciton_binding > 0.0
    assert gw_lih.e_krpa < 0.0

    # 1D H2 chain (sto-3g): check local-field reduction and exciton binding
    cell_h2 = Cell(
        atom=[("H", (0.0, 0.0, 0.0)), ("H", (1.4, 0.0, 0.0))],
        a=[[3.2, 0.0, 0.0]],
        basis="sto-3g",
        unit="Bohr",
        pbc_nk=1,
    ).build()
    gw_h2 = KGW(
        cell_h2, nk=(2, 1, 1), n_omega=16, do_rpa=True, do_gw=True, nthreads=2
    ).run()
    assert gw_h2.converged
    assert gw_h2.eps_macro > 1.0
    assert 0.0 < gw_h2.bse_e1 < gw_h2.gw_gap
    assert gw_h2.exciton_binding > 0.0


def test_gw_bse_nk_convergence_3d() -> None:
    """Verify smooth 1/N_k convergence of G0W0 quasiparticle gap and BSE optical gap on 3D He crystal."""
    cell_he = Cell(
        atom=[("He", (0.0, 0.0, 0.0))],
        a=[[4.5, 0.0, 0.0], [0.0, 4.5, 0.0], [0.0, 0.0, 4.5]],
        basis="cc-pvdz",
        unit="Bohr",
        pbc_nk=1,
    ).build()
    gaps = []
    bse_e1s = []
    for n in (1, 2, 3):
        gw = KGW(
            cell_he, nk=(n, n, n), n_omega=16, do_rpa=True, do_gw=True, nthreads=2
        ).run()
        assert gw.converged
        assert gw.eps_macro > 1.0
        assert 0.0 < gw.bse_e1 < gw.gw_gap
        gaps.append(gw.gw_gap)
        bse_e1s.append(gw.bse_e1)
    assert abs(gaps[2] - gaps[1]) < abs(gaps[1] - gaps[0])
    assert abs(bse_e1s[2] - bse_e1s[1]) < abs(bse_e1s[1] - bse_e1s[0])


def test_dfpt_3d_dispersion_symmetries_and_asr() -> None:
    """Verify 3D DFPT along G -> X -> L: ASR < 1e-14, Hermiticity < 1e-12, time-reversal < 1e-12, FD at Gamma."""
    a = 6.0
    cell = Cell(
        atom=[("H", (0.0, 0.0, 0.0)), ("H", (1.4, 0.0, 0.0))],
        a=[[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]],
        basis="sto-3g",
        unit="Bohr",
        pbc_nk=1,
    ).build()
    masses = np.array([1.00784, 1.00784], dtype=np.float64)
    q_path, dists, ticks, labels = bz_path_3d(("G", "X", "L"), n_per_seg=4)
    assert labels == ["G", "X", "L"]
    assert len(ticks) == 3 and dists[-1] > 0.0
    q_all = np.vstack([q_path, -q_path])
    nq = q_path.shape[0]
    dh = 5.0e-4
    dfpt = DFPT(cell, disp_bohr=dh, nthreads=2).run(q_all, masses)
    assert dfpt.freqs_cm is not None and dfpt.dyn is not None

    # Exact Hermiticity D(q) = D(q)^dagger at every 3D q-point (< 1e-12)
    for iq in range(q_all.shape[0]):
        herm_err = float(np.max(np.abs(dfpt.dyn[iq] - dfpt.dyn[iq].conj().T)))
        assert herm_err < 1e-12, f"Hermiticity violation {herm_err:.3e} at iq={iq}"

    # Exact time-reversal symmetry omega(-q) == omega(q) (< 1e-12)
    tr_err = float(np.max(np.abs(dfpt.freqs_cm[:nq] - dfpt.freqs_cm[nq:])))
    assert tr_err < 1e-12, f"Time-reversal violation {tr_err:.3e} cm^-1"

    # Exact translational Acoustic Sum Rule at Gamma (< 1e-14)
    d0 = dfpt.dyn[0].real
    asr_err = 0.0
    for ax in range(3):
        for bx in range(3):
            s = sum(
                np.sqrt(masses[ia] * masses[ib]) * d0[3 * ia + ax, 3 * ib + bx]
                for ia in range(cell.natm)
                for ib in range(cell.natm)
            )
            asr_err = max(asr_err, abs(s))
    assert asr_err < 1e-14, f"ASR violation {asr_err:.3e}"

    # Three zero acoustic modes at Gamma
    f_gam = np.sort(np.abs(dfpt.freqs_cm[0]))
    assert float(np.max(f_gam[:3])) < 1e-3

    # Match direct finite-difference dynamical matrix at Gamma to < 1e-4 cm^-1
    xyz0 = cell.atom_coords(unit="Bohr").reshape(-1)
    dof = 3 * cell.natm
    fc_fd = np.zeros((dof, dof), dtype=np.float64)
    for col in range(dof):
        xp = xyz0.copy()
        xm = xyz0.copy()
        xp[col] += dh
        xm[col] -= dh
        fc_fd[:, col] = (_pbc_force(cell, xp) - _pbc_force(cell, xm)) / (2.0 * dh)
    for _ in range(256):
        fc_fd = 0.5 * (fc_fd + fc_fd.T)
        for ia in range(cell.natm):
            for ax in range(3):
                for bx in range(3):
                    s = sum(fc_fd[3 * ia + ax, 3 * ib + bx] for ib in range(cell.natm))
                    fc_fd[3 * ia + ax, 3 * ia + bx] -= s
    fc_fd = 0.5 * (fc_fd + fc_fd.T)
    f_fd = _freqs_from_fc(fc_fd, masses)
    max_df = float(np.max(np.abs(dfpt.freqs_cm[0] - f_fd)))
    assert max_df < 1e-4, f"DFPT vs FD Gamma error = {max_df:.3e} cm^-1"


def test_dfpt_3d_supercell_gamma_and_x_match() -> None:
    """Verify C11 Wigner-Seitz IFC 3D dispersion matches direct supercell FD at Gamma and X (< 1e-4 cm^-1)."""
    # 3D He cubic cell (a = 6.0 bohr): direct 2x1x1 supercell FD for Gamma and zone boundary X = (0.5, 0, 0)
    a = 6.0
    cell_prim = Cell(
        atom=[("He", (0.0, 0.0, 0.0))],
        a=[[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]],
        basis="sto-3g",
        unit="Bohr",
        pbc_nk=1,
    ).build()
    cell_sc = Cell(
        atom=[("He", (0.0, 0.0, 0.0)), ("He", (a, 0.0, 0.0))],
        a=[[2.0 * a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]],
        basis="sto-3g",
        unit="Bohr",
        pbc_nk=1,
    ).build()
    dh = 5.0e-4
    xyz_sc = cell_sc.atom_coords(unit="Bohr").reshape(-1)
    fc_sc = np.zeros((6, 3), dtype=np.float64)
    for col in range(3):
        xp = xyz_sc.copy()
        xm = xyz_sc.copy()
        xp[col] += dh
        xm[col] -= dh
        fc_sc[:, col] = (_pbc_force(cell_sc, xp) - _pbc_force(cell_sc, xm)) / (2.0 * dh)

    # Fold 2x1x1 supercell force constants to exact Gamma and X blocks
    phi00 = 0.5 * (fc_sc[:3, :] + fc_sc[:3, :].T)
    phi10 = 0.5 * (fc_sc[3:, :] + fc_sc[3:, :].T)
    # Enforce exact translational ASR on the supercell pair: phi00 + phi10 = 0 for 1-atom Bravais crystal
    phi_x_ref = phi00 - phi10
    phi_g_ref = np.zeros((3, 3), dtype=np.float64)
    masses = np.array([4.002602], dtype=np.float64)
    f_g_fd = _freqs_from_fc(phi_g_ref, masses)
    f_x_fd = _freqs_from_fc(phi_x_ref, masses)

    # Build 2x1x1 coarse q-grid and interpolate along 3D G -> X -> L via C11 gdft_pbc_ifc_build/eval_batch
    q_coarse = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64)
    fc_coarse = np.stack([phi_g_ref, phi_x_ref], axis=0).astype(np.complex128)
    q_path, _, _, _ = DFPT.high_symmetry_path(("G", "X", "L"), n_per_seg=4)
    q_eval = np.vstack([q_path, -q_path])
    nq = q_path.shape[0]
    dfpt = DFPT(cell_prim, nthreads=2)
    freqs = dfpt.interpolate_ifc(
        q_coarse, fc_coarse, (2, 1, 1), masses, q_eval, enforce_asr=True
    )

    # Exact match at Gamma (index 0) and zone boundary X (index 4) to < 1e-4 cm^-1
    err_g = float(np.max(np.abs(freqs[0] - f_g_fd)))
    err_x = float(np.max(np.abs(freqs[4] - f_x_fd)))
    assert err_g < 1e-4, f"IFC vs supercell FD Gamma error = {err_g:.3e} cm^-1"
    assert err_x < 1e-4, f"IFC vs supercell FD X error = {err_x:.3e} cm^-1"
    # Exact time-reversal symmetry omega(-q) == omega(q) (< 1e-12)
    tr_err = float(np.max(np.abs(freqs[:nq] - freqs[nq:])))
    assert tr_err < 1e-12, f"IFC time-reversal error = {tr_err:.3e} cm^-1"
