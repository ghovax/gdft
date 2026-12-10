"""In-memory verification for native C11 plane-wave DFT, DFPT phonons, and periodic G0W0/BSE."""

from __future__ import annotations

import ctypes

import numpy as np
import pytest
from gdft import _ffi as ffi
from gdft._bridge import require_lib_gdft
from gdft._units import AMU_ME, HARTREE_CM
from gdft.pbc.dfpt import DFPT
from gdft.pbc.gto import Cell
from gdft.pbc.gw import KGW
from gdft.pbc.mp import _init_pbc_c_job
from gdft.pbc.pw import PWDFT


@pytest.mark.parametrize("nfft", [(0, 0, 0), (12, 12, 12)])
def test_pw_free_electron_dispersion(nfft: tuple[int, int, int]) -> None:
    """Verify exact free-electron dispersion E(k+G) = 0.5|k+G|^2 to < 1e-12 Ha (pow2 & Bluestein FFT)."""
    lat = np.diag([6.0, 5.5, 5.0])
    b = 2.0 * np.pi * np.linalg.inv(lat).T
    kpts = [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.5, 0.5, 0.0], [0.25, 0.125, 0.375]]
    pw = PWDFT(
        lat,
        atoms=[],
        ecut=5.0,
        xc="none",
        kpts_frac=kpts,
        nfft=nfft,
        nbands=8,
        nelec=0.0,
        nthreads=2,
    ).run()
    assert pw.converged
    assert pw.eigvals is not None
    for ik, kf in enumerate(kpts):
        kc = np.asarray(kf, dtype=np.float64) @ b
        ek = []
        for m0 in range(-6, 7):
            for m1 in range(-6, 7):
                for m2 in range(-6, 7):
                    kpg = kc + np.array([m0, m1, m2], dtype=np.float64) @ b
                    ek.append(0.5 * float(np.dot(kpg, kpg)))
        ref = np.sort(ek)[:8]
        err = float(np.max(np.abs(pw.eigvals[ik] - ref)))
        assert err < 1e-12, f"k={kf} nfft={nfft}: max|E - 0.5|k+G|^2| = {err:.3e}"


@pytest.mark.parametrize("smear", ["fd", "gauss", "mp1"])
def test_pw_metallic_smearing(smear: str) -> None:
    """Verify metallic smearing entropy and electron-count conservation (< 1e-12) on Al-model cell."""
    lat = np.eye(3, dtype=np.float64) * 7.6
    pw = PWDFT(
        lat,
        atoms=[("Al", (0.0, 0.0, 0.0))],
        ecut=4.0,
        xc="lda",
        smear=smear,
        sigma=0.02,
        nk=(2, 2, 2),
        nbands=6,
        nelec=3.0,
        tol_e=1e-11,
        tol_rho=1e-9,
        nthreads=2,
    ).run()
    assert pw.converged
    assert abs(pw.nelec_calc - 3.0) < 1e-12
    assert abs(pw.e_ent) > 1e-5
    assert np.isclose(pw.e_free, pw.e_tot + pw.e_ent, atol=1e-14)
    assert pw.occ is not None
    # Verify fractional metallic occupations exist near the Fermi level
    frac = pw.occ[(pw.occ > 1e-3) & (pw.occ < 2.0 - 1e-3)]
    assert frac.size > 0


@pytest.mark.parametrize("xc", ["lda", "pbe"])
def test_pw_forces_fd(xc: str) -> None:
    """Verify analytic Hellmann-Feynman forces match central FD to < 1e-6 Ha/bohr on periodic H2."""
    lat = np.diag([6.0, 5.0, 5.0])
    xyz0 = np.array([[0.1, 0.0, 0.0], [1.65, 0.2, 0.1]], dtype=np.float64)
    pw0 = PWDFT(
        lat,
        atoms=[("H", tuple(xyz0[0])), ("H", tuple(xyz0[1]))],
        ecut=5.0,
        nfft=(16, 12, 12),
        xc=xc,
        smear="fd",
        sigma=0.005,
        nbands=4,
        tol_e=1e-12,
        tol_rho=1e-10,
        nthreads=2,
    ).run(calc_force=True)
    assert pw0.converged
    assert pw0.forces is not None

    h = 1e-4
    fd = np.zeros((2, 3), dtype=np.float64)
    for a in range(2):
        for d in range(3):
            xp = xyz0.copy()
            xm = xyz0.copy()
            xp[a, d] += h
            xm[a, d] -= h
            ep = PWDFT(
                lat,
                atoms=[("H", tuple(xp[0])), ("H", tuple(xp[1]))],
                ecut=5.0,
                nfft=(16, 12, 12),
                xc=xc,
                smear="fd",
                sigma=0.005,
                nbands=4,
                tol_e=1e-12,
                tol_rho=1e-10,
                nthreads=2,
            ).kernel()
            em = PWDFT(
                lat,
                atoms=[("H", tuple(xm[0])), ("H", tuple(xm[1]))],
                ecut=5.0,
                nfft=(16, 12, 12),
                xc=xc,
                smear="fd",
                sigma=0.005,
                nbands=4,
                tol_e=1e-12,
                tol_rho=1e-10,
                nthreads=2,
            ).kernel()
            fd[a, d] = -(ep - em) / (2.0 * h)
    max_err = float(np.max(np.abs(pw0.forces - fd)))
    assert max_err < 1e-6, f"PW {xc} forces max|F - FD| = {max_err:.3e}"


@pytest.mark.parametrize("xc", ["lda", "pbe"])
def test_pw_stress_fd(xc: str) -> None:
    """Verify analytic 3x3 triclinic cell stress tensor matches central FD to < 1e-6 Ha/bohr^3."""
    lat = np.array(
        [[5.2, 0.2, 0.0], [0.1, 5.0, 0.15], [0.0, 0.1, 5.1]], dtype=np.float64
    )
    xyz = np.array([[0.3, 0.4, 0.2]], dtype=np.float64)
    pw0 = PWDFT(
        lat,
        atoms=[("He", tuple(xyz[0]))],
        ecut=5.25,
        nfft=(16, 16, 16),
        xc=xc,
        smear="fd",
        sigma=0.005,
        nbands=4,
        tol_e=1e-12,
        tol_rho=1e-10,
        nthreads=2,
    ).run(calc_stress=True)
    assert pw0.converged
    sig = pw0.stress()
    assert np.allclose(sig, sig.T, atol=1e-14)

    h = 1e-4
    sfd = np.zeros((3, 3), dtype=np.float64)
    for al, be in [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]:
        em = np.zeros((3, 3), dtype=np.float64)
        if al == be:
            em[al, al] = 1.0
        else:
            em[al, be] = em[be, al] = 0.5
        dp = np.eye(3) + h * em
        dm = np.eye(3) - h * em
        ep = PWDFT(
            lat @ dp.T,
            atoms=[("He", tuple((xyz @ dp.T)[0]))],
            ecut=5.25,
            nfft=(16, 16, 16),
            xc=xc,
            smear="fd",
            sigma=0.005,
            nbands=4,
            tol_e=1e-12,
            tol_rho=1e-10,
            nthreads=2,
        ).kernel()
        emv = PWDFT(
            lat @ dm.T,
            atoms=[("He", tuple((xyz @ dm.T)[0]))],
            ecut=5.25,
            nfft=(16, 16, 16),
            xc=xc,
            smear="fd",
            sigma=0.005,
            nbands=4,
            tol_e=1e-12,
            tol_rho=1e-10,
            nthreads=2,
        ).kernel()
        sfd[al, be] = sfd[be, al] = (ep - emv) / (2.0 * pw0.volume * h)
    max_err = float(np.max(np.abs(sig - sfd)))
    assert max_err < 1e-6, f"PW {xc} stress max|S - FD| = {max_err:.3e}"


def _pbc_force(cell: Cell, xyz_bohr: np.ndarray) -> np.ndarray:
    """Evaluate C11 periodic analytic force gradient on displaced coordinates."""
    job, _in_job, fn_handle = _init_pbc_c_job(cell, nthreads=2)
    lib = ffi.LIB_GDFT
    lib = require_lib_gdft()
    assert lib is not None
    try:
        xyz_c = np.ascontiguousarray(xyz_bohr, dtype=np.float64).reshape(-1)
        job.xyz = xyz_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        grad = np.zeros(xyz_c.size, dtype=np.float64)
        res = ffi.gdft_res()
        res.grad = grad.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        rc = lib.gdft_pbc_run(ctypes.byref(job), ffi.GDFT_FORCE, ctypes.byref(res))
        assert rc == 0
        return grad
    finally:
        lib.gdft_func_close(fn_handle)


def test_dfpt_phonons_h2_chain() -> None:
    """Verify DFPT acoustic sum rule (< 1e-6), Hermiticity, and Gamma phonons vs FD (< 1e-4 cm^-1)."""
    cell = Cell(
        atom=[("H", (0.0, 0.0, 0.0)), ("H", (1.4, 0.0, 0.0))],
        a=[[3.2, 0.0, 0.0]],
        basis="sto-3g",
        unit="Bohr",
        pbc_nk=1,
    ).build()
    masses = np.array([1.00784, 1.00784], dtype=np.float64)
    qpts = np.array(
        [[0.0, 0.0, 0.0], [0.25, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64
    )
    dh = 5.0e-4
    dfpt = DFPT(cell, disp_bohr=dh, loto_dir=(1.0, 0.0, 0.0), nthreads=2).run(
        qpts, masses
    )
    assert dfpt.freqs_cm is not None and dfpt.dyn is not None

    # Exact Hermiticity at every q-point
    for iq in range(len(qpts)):
        assert np.allclose(dfpt.dyn[iq], dfpt.dyn[iq].conj().T, atol=1e-12)

    # Exact Acoustic Sum Rule at Gamma: sum_B sqrt(m_A m_B) D_{Aa, Bb}(0) = 0
    d0 = dfpt.dyn[0].real
    asr_err = 0.0
    for ax in range(3):
        for bx in range(3):
            s = sum(
                np.sqrt(masses[a] * masses[b]) * d0[3 * a + ax, 3 * b + bx]
                for a in range(2)
                for b in range(2)
            )
            asr_err = max(asr_err, abs(s))
    assert asr_err < 1e-6, f"ASR violation {asr_err:.3e}"
    # Three acoustic zero modes at Gamma
    assert np.max(np.abs(dfpt.freqs_cm[0, :3])) < 1e-3

    # Direct FD dynamical matrix at Gamma must match DFPT to < 1e-4 cm^-1
    xyz0 = cell.atom_coords(unit="Bohr")
    fc_fd = np.zeros((6, 6), dtype=np.float64)
    for col in range(6):
        xp = xyz0.reshape(-1).copy()
        xm = xyz0.reshape(-1).copy()
        xp[col] += dh
        xm[col] -= dh
        fc_fd[:, col] = (_pbc_force(cell, xp) - _pbc_force(cell, xm)) / (2.0 * dh)
    for _ in range(32):
        fc_fd = 0.5 * (fc_fd + fc_fd.T)
        for a in range(2):
            for ax in range(3):
                for bx in range(3):
                    fc_fd[3 * a + ax, 3 * a + bx] -= (
                        fc_fd[3 * a + ax, bx] + fc_fd[3 * a + ax, 3 + bx]
                    )
    fc_fd = 0.5 * (fc_fd + fc_fd.T)
    amu_me = AMU_ME
    ha_cm = HARTREE_CM
    inv_sm = np.repeat(1.0 / np.sqrt(masses * amu_me), 3)
    d_fd = fc_fd * np.outer(inv_sm, inv_sm)
    ev = np.linalg.eigvalsh(d_fd)
    f_fd = np.where(
        ev >= 0.0,
        np.sqrt(np.maximum(ev, 0.0)) * ha_cm,
        -np.sqrt(np.maximum(-ev, 0.0)) * ha_cm,
    )
    max_df = float(np.max(np.abs(dfpt.freqs_cm[0] - f_fd)))
    assert max_df < 1e-4, f"DFPT vs FD Gamma freq error = {max_df:.3e} cm^-1"
    assert dfpt.eps_inf is not None and dfpt.eps_inf[0, 0] >= 1.0


def test_pbc_gw_bse_kconv() -> None:
    """Verify periodic G0W0 band gap, BSE optical gap, RPA screening, and smooth k-point convergence."""
    cell_h2 = Cell(
        atom=[("H", (0.0, 0.0, 0.0)), ("H", (1.4, 0.0, 0.0))],
        a=[[3.2, 0.0, 0.0]],
        basis="sto-3g",
        unit="Bohr",
        pbc_nk=1,
    ).build()
    gaps = []
    bse_e1s = []
    rpas = []
    for nk1 in (1, 2, 3, 4):
        gw = KGW(
            cell_h2,
            nk=(nk1, 1, 1),
            n_omega=16,
            do_mp2=True,
            do_rpa=True,
            do_gw=True,
            nthreads=2,
        ).run()
        assert gw.converged
        assert gw.gw_gap > 0.0
        assert gw.bse_e1 > 0.0
        assert gw.bse_e1 <= gw.gw_gap
        assert gw.e_krpa < 0.0
        assert gw.eps_head >= 1.0
        gaps.append(gw.gw_gap)
        bse_e1s.append(gw.bse_e1)
        rpas.append(gw.e_krpa)
    # Smooth k-point convergence: |val(nk=4) - val(nk=3)| < |val(nk=2) - val(nk=1)|
    assert abs(gaps[3] - gaps[2]) < abs(gaps[1] - gaps[0])
    assert abs(bse_e1s[3] - bse_e1s[2]) < abs(bse_e1s[1] - bse_e1s[0])
    assert abs(rpas[3] - rpas[2]) < abs(rpas[1] - rpas[0])

    # 3D He cubic cell with G=0 Madelung head correction
    cell_he = Cell(
        atom=[("He", (0.0, 0.0, 0.0))],
        a=[[4.5, 0.0, 0.0], [0.0, 4.5, 0.0], [0.0, 0.0, 4.5]],
        basis="6-31g",
        unit="Bohr",
        pbc_nk=1,
    ).build()
    gw1 = KGW(
        cell_he, nk=(1, 1, 1), n_omega=16, do_rpa=True, do_gw=True, nthreads=2
    ).run()
    gw2 = KGW(
        cell_he, nk=(2, 2, 2), n_omega=16, do_rpa=True, do_gw=True, nthreads=2
    ).run()
    assert gw1.gw_gap > 0.0 and gw1.bse_e1 > 0.0 and gw1.bse_e1 <= gw1.gw_gap
    assert gw2.gw_gap > 0.0 and gw2.bse_e1 > 0.0 and gw2.bse_e1 <= gw2.gw_gap
    assert gw1.e_krpa < 0.0 and gw2.e_krpa < 0.0
