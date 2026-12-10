"""In-memory verification of C11 tabulated POTCAR/PAW kernels and vectorized parsers."""

from __future__ import annotations

import time

import numpy as np
import pytest
from gdft import _units
from gdft.g16 import logparse as g16_logparse
from gdft.g16 import parser as g16_parser
from gdft.pbc.pw import PWDFT, TabulatedPP
from gdft.vasp import __main__ as vasp_main
from gdft.vasp.parser import parse_poscar, parse_potcar
from gdft.vasp.runner import run_vasp


def _make_smooth_tab_pp(
    *,
    z_valence: float = 4.0,
    with_nl: bool = True,
    with_nlcc: bool = True,
) -> TabulatedPP:
    """Build a smooth analytic-derived tabulated pseudopotential in Hartree a.u."""
    nq_loc = 256
    qmax_loc = 12.0
    dq_loc = qmax_loc / (nq_loc - 1)
    q_loc = np.linspace(0.0, qmax_loc, nq_loc)
    # Smooth short-range local potential decaying to 0 at qmax_loc
    rc = 0.45
    v_loc_q = 4.0 * np.pi * z_valence * (
        1.0 - np.exp(-0.25 * (q_loc * rc) ** 2)
    ) / np.maximum(q_loc**2, 1.0e-12) - 2.2 * np.exp(-0.35 * q_loc**2)
    v_loc_q[0] = np.pi * z_valence * rc**2 - 2.2
    # Smooth window to ensure exact zero at boundary
    win_loc = np.where(q_loc < qmax_loc, np.exp(-((q_loc / qmax_loc) ** 8) * 18.0), 0.0)
    v_loc_q = v_loc_q * win_loc
    v_loc_q[-1] = 0.0

    proj_l = None
    dij0 = None
    beta_q = None
    dq_nl = 0.0
    if with_nl:
        nq_nl = 200
        qmax_nl = 10.0
        dq_nl = qmax_nl / (nq_nl - 1)
        q_nl = np.linspace(0.0, qmax_nl, nq_nl)
        win_nl = np.where(q_nl < qmax_nl, np.exp(-((q_nl / qmax_nl) ** 8) * 18.0), 0.0)
        b_s = 1.4 * np.exp(-0.45 * q_nl**2) * win_nl
        b_p = 0.9 * q_nl * np.exp(-0.50 * q_nl**2) * win_nl
        b_s[-1] = 0.0
        b_p[0] = 0.0
        b_p[-1] = 0.0
        proj_l = np.array([0, 1], dtype=np.int32)
        dij0 = np.array([[0.35, 0.0], [0.0, -0.20]], dtype=np.float64)
        beta_q = np.vstack([b_s, b_p])

    rho_core_q = None
    dq_core = 0.0
    if with_nlcc:
        nq_core = 200
        qmax_core = 10.0
        dq_core = qmax_core / (nq_core - 1)
        q_core = np.linspace(0.0, qmax_core, nq_core)
        win_c = np.where(
            q_core < qmax_core, np.exp(-((q_core / qmax_core) ** 8) * 18.0), 0.0
        )
        rho_core_q = 0.15 * np.exp(-0.60 * q_core**2) * win_c
        rho_core_q[-1] = 0.0

    return TabulatedPP(
        z_valence=z_valence,
        v_loc_q=v_loc_q,
        dq_loc=dq_loc,
        r_loc_lr=0.0,
        proj_l=proj_l,
        dij0=dij0,
        beta_q=beta_q,
        dq_nl=dq_nl,
        rho_core_q=rho_core_q,
        dq_core=dq_core,
    )


def _format_potcar_species(
    symbol: str,
    zval: float,
    pomass: float,
    enmax: float,
    v_loc_q: np.ndarray,
    v_loc_qmax: float,
    core_q: np.ndarray,
    beta_s: np.ndarray,
    beta_p: np.ndarray,
    n_paw_pts: int = 100,
) -> str:
    """Format one synthetic VASP PAW POTCAR species dataset as an in-memory string."""

    def _fmt_arr(arr: np.ndarray) -> str:
        lines = []
        for k in range(0, arr.size, 5):
            chunk = arr[k : k + 5]
            lines.append(" " + " ".join(f"{v:15.8E}" for v in chunk))
        return "\n".join(lines)

    paw_grid = np.linspace(0.01, 2.5, n_paw_pts)
    paw_vals = np.exp(-paw_grid)
    return f"""PAW_PBE {symbol} 01Jan2026
   {zval:.12f}
 parameters from PSCTR are:
   VRHFIN ={symbol}: s2p2
   LEXCH  = PE
   EATOM  =   100.0000 eV
   TITEL  = PAW_PBE {symbol} 01Jan2026
   LULTRA =        F    use ultrasoft PP ?
   POMASS =  {pomass:.3f}; ZVAL   =    {zval:.3f}    mass and valenz
   ENMAX  =  {enmax:.3f}; ENMIN  =  {0.75 * enmax:.3f} eV
   EAUG   =  {1.5 * enmax:.3f}
   RCLOC  =    1.500    cutoff for local pot
   LPAW   =        T    paw PP
 END of PSCTR-controll parameters
 Description
   l       E           TYP  RCUT    TYP  RCUT
   0   -10.0000000     23  1.900
   1    -4.0000000     23  1.900
 local part
  {v_loc_qmax:.10f}
{_fmt_arr(v_loc_q)}
 gradient corrections used for XC
    1
 core charge-density (partial)
{_fmt_arr(core_q)}
 Non local Part
    0   1    1.90000000
    5.00000000000E+00
 Reciprocal Space Part
{_fmt_arr(beta_s)}
 Real Space Part
{_fmt_arr(beta_s[:50])}
 Non local Part
    1   1    1.90000000
   -3.00000000000E+00
 Reciprocal Space Part
{_fmt_arr(beta_p)}
 Real Space Part
{_fmt_arr(beta_p[:50])}
 PAW radial sets
  {n_paw_pts}  2.50000000  0.02500000
 grid
{_fmt_arr(paw_grid)}
 aepotential
{_fmt_arr(paw_vals)}
 core charge-density (pseudized)
{_fmt_arr(paw_vals)}
 pseudo wavefunction
{_fmt_arr(paw_vals)}
 ae wavefunction
{_fmt_arr(paw_vals)}
 End of Dataset
"""


@pytest.mark.parametrize("xc", ["lda", "pbe"])
def test_tab_pp_forces_match_fd(xc: str) -> None:
    """Verify C11 analytic forces match central finite differences to < 1e-6 Ha/bohr."""
    lat = np.diag([8.0, 8.2, 8.4])
    r0 = np.array([[0.15, 0.20, 0.10], [3.85, 4.10, 4.30]], dtype=np.float64)
    tpp = _make_smooth_tab_pp(z_valence=4.0, with_nl=True, with_nlcc=True)

    pw = PWDFT(
        lat,
        [("Si", r0[0]), ("Si", r0[1])],
        ecut=4.5,
        nfft=(16, 16, 16),
        xc=xc,
        smear="fd",
        sigma=0.01,
        nbands=8,
        tab_pp={"Si": tpp},
        tol_e=1.0e-12,
        tol_rho=1.0e-11,
        max_iter=120,
        calc_force=True,
    )
    pw.kernel()
    assert pw.converged
    assert pw.forces is not None

    eps = 1.0e-4
    fd_force = np.zeros_like(r0)
    for ia in range(2):
        for d in range(3):
            rp = r0.copy()
            rm = r0.copy()
            rp[ia, d] += eps
            rm[ia, d] -= eps
            ep = PWDFT(
                lat,
                [("Si", rp[0]), ("Si", rp[1])],
                ecut=4.5,
                nfft=(16, 16, 16),
                xc=xc,
                smear="fd",
                sigma=0.01,
                nbands=8,
                tab_pp={"Si": tpp},
                tol_e=1.0e-12,
                tol_rho=1.0e-11,
                max_iter=120,
            ).kernel()
            em = PWDFT(
                lat,
                [("Si", rm[0]), ("Si", rm[1])],
                ecut=4.5,
                nfft=(16, 16, 16),
                xc=xc,
                smear="fd",
                sigma=0.01,
                nbands=8,
                tab_pp={"Si": tpp},
                tol_e=1.0e-12,
                tol_rho=1.0e-11,
                max_iter=120,
            ).kernel()
            fd_force[ia, d] = -(ep - em) / (2.0 * eps)

    max_err = float(np.max(np.abs(pw.forces - fd_force)))
    assert max_err < 1.0e-6, f"{xc} force max_err={max_err:.3e}"


@pytest.mark.parametrize("xc", ["lda", "pbe"])
def test_tab_pp_stress_match_fd(xc: str) -> None:
    """Verify C11 analytic stress matches central finite differences to < 1e-6 Ha/bohr^3."""
    lat0 = np.array(
        [[8.2, 0.3, 0.0], [0.0, 8.0, 0.2], [0.1, 0.0, 8.4]], dtype=np.float64
    )
    frac = np.array([[0.05, 0.08, 0.04], [0.52, 0.49, 0.55]], dtype=np.float64)
    tpp = _make_smooth_tab_pp(z_valence=4.0, with_nl=True, with_nlcc=True)

    pw0 = PWDFT(
        lat0,
        [("Si", frac[0] @ lat0), ("Si", frac[1] @ lat0)],
        ecut=4.5,
        nfft=(16, 16, 16),
        xc=xc,
        smear="fd",
        sigma=0.01,
        nbands=8,
        tab_pp={"Si": tpp},
        tol_e=1.0e-12,
        tol_rho=1.0e-11,
        max_iter=120,
        calc_stress=True,
    )
    pw0.kernel()
    assert pw0.converged
    assert pw0.stress_tensor is not None
    vol0 = abs(float(np.linalg.det(lat0)))

    eps = 1.0e-4
    fd_stress = np.zeros((3, 3), dtype=np.float64)
    for al in range(3):
        for be in range(al, 3):
            strain = np.zeros((3, 3), dtype=np.float64)
            if al == be:
                strain[al, al] = eps
            else:
                strain[al, be] = 0.5 * eps
                strain[be, al] = 0.5 * eps
            lat_p = lat0 @ (np.eye(3) + strain)
            lat_m = lat0 @ (np.eye(3) - strain)
            ep = PWDFT(
                lat_p,
                [("Si", frac[0] @ lat_p), ("Si", frac[1] @ lat_p)],
                ecut=4.5,
                nfft=(16, 16, 16),
                xc=xc,
                smear="fd",
                sigma=0.01,
                nbands=8,
                tab_pp={"Si": tpp},
                tol_e=1.0e-12,
                tol_rho=1.0e-11,
                max_iter=120,
            ).kernel()
            em = PWDFT(
                lat_m,
                [("Si", frac[0] @ lat_m), ("Si", frac[1] @ lat_m)],
                ecut=4.5,
                nfft=(16, 16, 16),
                xc=xc,
                smear="fd",
                sigma=0.01,
                nbands=8,
                tab_pp={"Si": tpp},
                tol_e=1.0e-12,
                tol_rho=1.0e-11,
                max_iter=120,
            ).kernel()
            val = (ep - em) / (2.0 * eps * vol0)
            fd_stress[al, be] = val
            fd_stress[be, al] = val

    max_err = float(np.max(np.abs(pw0.stress_tensor - fd_stress)))
    assert max_err < 1.0e-6, f"{xc} stress max_err={max_err:.3e}"


def test_vasp_runner_uses_tabulated_potcar_and_falls_back_to_gth() -> None:
    """Verify gdft.vasp runs user POTCAR natively in C11 and falls back to GTH when potcar=None."""
    incar = """SYSTEM = Si tabulated POTCAR
ENCUT = 120.0
EDIFF = 1E-8
ISMEAR = 0
SIGMA = 0.1
GGA = PE
ISYM = 0
"""
    poscar = """Si cubic cell
1.0
  4.200000 0.000000 0.000000
  0.000000 4.200000 0.000000
  0.000000 0.000000 4.200000
Si
2
Direct
  0.000000 0.000000 0.000000
  0.260000 0.240000 0.250000
"""
    kpoints = """Gamma
0
Gamma
1 1 1
0 0 0
"""
    qmax_ang = 15.0
    q = np.linspace(0.0, qmax_ang, 128)
    v_loc_ev_ang3 = 18.0 * np.exp(-0.25 * q**2)
    v_loc_ev_ang3[-1] = 0.0
    core_q = 0.10 * np.exp(-0.4 * q**2)
    core_q[-1] = 0.0
    beta_s = 12.0 * np.exp(-0.3 * q**2)
    beta_s[-1] = 0.0
    beta_p = 8.0 * q * np.exp(-0.35 * q**2)
    beta_p[0] = 0.0
    beta_p[-1] = 0.0
    potcar = _format_potcar_species(
        "Si",
        4.0,
        28.085,
        245.345,
        v_loc_ev_ang3,
        qmax_ang,
        core_q,
        beta_s,
        beta_p,
        n_paw_pts=40,
    )

    res_pot = run_vasp(
        incar=incar, poscar=poscar, kpoints=kpoints, potcar=potcar, nfft=(16, 16, 16)
    )
    res_gth = run_vasp(
        incar=incar, poscar=poscar, kpoints=kpoints, potcar=None, nfft=(16, 16, 16)
    )

    assert res_pot.converged
    assert res_gth.converged
    assert np.isfinite(res_pot.energy_ev)
    assert np.isfinite(res_pot.forces_au).all()
    assert res_pot.stress_kbar is not None and np.isfinite(res_pot.stress_kbar).all()
    # Tabulated POTCAR must actually drive the C11 Hamiltonian (distinct from built-in GTH)
    assert abs(res_pot.energy_ev - res_gth.energy_ev) > 1.0e-2
    assert callable(vasp_main.main)


def test_vectorized_potcar_1mb_speed_and_accuracy() -> None:
    """Prove 1 MB+ 5-species POTCAR parses cleanly in < 50 ms (target < 10 ms)."""
    qmax = 20.0
    q_loc = np.linspace(0.0, qmax, 1000)
    v_loc = 15.0 * np.exp(-0.2 * q_loc**2)
    core_q = 0.2 * np.exp(-0.3 * q_loc**2)
    beta_s = 10.0 * np.exp(-0.25 * q_loc**2)
    beta_p = 6.0 * q_loc * np.exp(-0.30 * q_loc**2)

    species_defs = [
        ("Ba", 10.0, 137.327, 237.2),
        ("Ti", 12.0, 47.867, 274.6),
        ("O", 6.0, 15.999, 400.0),
        ("Si", 4.0, 28.085, 245.3),
        ("Fe", 8.0, 55.845, 267.9),
    ]
    blocks = [
        _format_potcar_species(
            sym, zv, mass, emax, v_loc, qmax, core_q, beta_s, beta_p, n_paw_pts=1700
        )
        for sym, zv, mass, emax in species_defs
    ]
    big_potcar = "".join(blocks)
    assert len(big_potcar) > 1_000_000, (
        f"expected >1 MB POTCAR, got {len(big_potcar)} bytes"
    )

    # Warm-up then time
    parsed = parse_potcar(big_potcar)
    t0 = time.perf_counter()
    parsed = parse_potcar(big_potcar)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert len(parsed) == 5
    assert [sp.element for sp in parsed] == ["Ba", "Ti", "O", "Si", "Fe"]
    for sp, (_, zv, _, _) in zip(parsed, species_defs, strict=True):
        assert sp.zval == pytest.approx(zv)
        assert sp.v_loc_q.size == 1000
        assert sp.core_charge_q.size == 1000
        assert len(sp.nonlocal_parts) == 2
        assert sp.paw_radial is not None
        assert sp.paw_radial.rgrid.size == 1700
    assert elapsed_ms < 50.0, (
        f"1 MB POTCAR parse took {elapsed_ms:.2f} ms (limit 50 ms)"
    )


def test_vectorized_poscar_fchk_log_and_gjf_parsers() -> None:
    """Verify vectorized np.fromstring paths in POSCAR, .fchk, .log, and .gjf parsers."""
    # 1. POSCAR with 500 atoms
    natm = 500
    rng = np.random.default_rng(42)
    frac = rng.random((natm, 3))
    coord_lines = "\n".join(f"  {r[0]:.10f}  {r[1]:.10f}  {r[2]:.10f}" for r in frac)
    poscar_text = f"""Large supercell
1.0
  10.0 0.0 0.0
  0.0 10.0 0.0
  0.0 0.0 10.0
Si
{natm}
Direct
{coord_lines}
"""
    pos = parse_poscar(poscar_text)
    assert pos.natm == natm
    np.testing.assert_allclose(pos.frac_positions, frac, atol=1.0e-10)

    # 2. .fchk with large R and I arrays
    r_vals = np.linspace(-5.0, 5.0, 10000)
    i_vals = np.arange(2000, dtype=np.int64)
    r_lines = "\n".join(
        " ".join(f"{v:16.8E}" for v in r_vals[k : k + 5])
        for k in range(0, r_vals.size, 5)
    )
    i_lines = "\n".join(
        " ".join(f"{v:12d}" for v in i_vals[k : k + 6])
        for k in range(0, i_vals.size, 6)
    )
    fchk_text = f"""Synthetic FCHK
SP        RHF                                                         STO-3G
Number of atoms                            I               2
Total Energy                               R    -7.500000000000000E+01
Alpha MO coefficients                      R   N=      10000
{r_lines}
Shell types                                I   N=       2000
{i_lines}
"""
    fchk = g16_logparse.parse_fchk(fchk_text)
    assert fchk["Number of atoms"] == 2
    assert len(fchk["Alpha MO coefficients"]) == 10000
    assert len(fchk["Shell types"]) == 2000
    np.testing.assert_allclose(
        fchk["Alpha MO coefficients"], r_vals, rtol=1.0e-7, atol=1.0e-7
    )
    assert fchk["Shell types"] == i_vals.tolist()

    # 3. .log Forces & Frequencies
    log_text = """ Entering Gaussian System
 Frequencies --    1595.1234              3657.5678              3755.9012
 Center     Atomic                   Forces (Hartrees/Bohr)
 Number     Number              X              Y              Z
 -------------------------------------------------------------------
      1        8           0.001000000   -0.002000000    0.003000000
      2        1          -0.000500000    0.001000000   -0.001500000
 -------------------------------------------------------------------
 Normal termination of Gaussian 16
"""
    parsed_log = g16_logparse.parse_log(log_text)
    job0 = parsed_log["jobs"][0]
    assert job0["normal_termination"] is True
    np.testing.assert_allclose(
        job0["frequencies"], [1595.1234, 3657.5678, 3755.9012], atol=1.0e-4
    )
    np.testing.assert_allclose(
        job0["forces"][0]["vectors"],
        [[0.001, -0.002, 0.003], [-0.0005, 0.001, -0.0015]],
        atol=1.0e-9,
    )

    # 4. .gjf Cartesian parsing
    gjf_text = """#p HF/STO-3G

Water

0 1
O  0.000000  0.000000  0.117300
H  0.000000  0.757200 -0.469200
H  0.000000 -0.757200 -0.469200
"""
    job = g16_parser.parse(gjf_text)
    assert job.natm == 3
    np.testing.assert_allclose(
        job.xyz_bohr / _units.BOHR_PER_ANG,
        [[0.0, 0.0, 0.1173], [0.0, 0.7572, -0.4692], [0.0, -0.7572, -0.4692]],
        atol=1.0e-8,
    )
