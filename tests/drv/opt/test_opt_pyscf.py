"""Geometry optimization (Opt/TS/IRC) oracle tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_COMMON = Path(__file__).resolve().parents[2] / "common"
if str(_COMMON) not in sys.path:
    sys.path.insert(0, str(_COMMON))

from pyscf_oracle import GEOM, parse_scf, run_g16


def test_h2o_opt_hf_sto3g(g16_bin: str) -> None:
    rc, log = run_g16(g16_bin, "#p opt hf/sto-3g", GEOM["h2o_dist"])
    e_g = parse_scf(log)
    assert rc == 0 and "Optimization completed" in log and e_g is not None
    assert abs(e_g - (-74.9659)) < 5e-4, f"E_opt={e_g:.6f} vs -74.965900"


def test_h2_xl_bomd_hf_631gs(g16_bin: str) -> None:
    rc, log = run_g16(
        g16_bin, "#p hf/6-31g* bomd=(maxpoints=5,stepsize=2000)", "H 0 0 0\nH 0 0 0.78"
    )
    assert rc == 0 and "Normal termination" in log


def test_water_dimer_tric_opt(g16_bin: str) -> None:
    geom = (
        "O  0.000  0.000  0.000\n"
        "H  0.757  0.586  0.000\n"
        "H -0.757  0.586  0.000\n"
        "O  0.000  0.000  3.200\n"
        "H  0.000  0.757  3.786\n"
        "H  0.000 -0.757  3.786"
    )
    rc, log = run_g16(g16_bin, "#p opt b3lyp/sto-3g", geom)
    e_g = parse_scf(log)
    assert rc == 0 and "Optimization completed" in log and e_g is not None
    assert e_g < -150.65


def test_hcn_ts_hpc_irc(g16_bin: str) -> None:
    geom = "C 0.0 0.0 0.0\nN 0.0 0.0 1.18\nH 1.05 0.0 0.50"
    rc, log = run_g16(g16_bin, "#p irc=(calcfc,maxpoints=4) hf/sto-3g", geom)
    assert rc == 0 and "Normal termination" in log


def test_h2_g4_cbsqb3_composite(g16_bin: str) -> None:
    for route in ("#p g4", "#p cbs-qb3"):
        rc, log = run_g16(g16_bin, route, "H 0 0 0\nH 0 0 0.74")
        e_g = parse_scf(log)
        assert rc == 0 and "Normal termination" in log and e_g is not None
        assert e_g < -1.10


def test_tric_linear_angle_co2_hcn_opt() -> None:
    """TRIC geometry optimization on linear CO2 and HCN converges without B-matrix singularity."""
    import gdft

    for gjf in [
        "# HF/sto-3g Opt\n\nco2\n\n0 1\nC 0 0 0\nO 0 0 1.25\nO 0 0 -1.25\n",
        "# HF/sto-3g Opt\n\nhcn\n\n0 1\nH 0 0 -1.15\nC 0 0 0\nN 0 0 1.22\n",
    ]:
        res = gdft.g16.run(gjf)
        assert res.converged
        assert "Stationary point found" in res.log


def test_tric_disconnected_dimer_he2_opt() -> None:
    """TRIC geometry optimization on disconnected He...He dimer converges without NaN."""
    import gdft

    gjf = "# B3LYP/def2-svp EmpiricalDispersion=GD3BJ Opt\n\nhe2\n\n0 1\nHe 0 0 0\nHe 0 0 3.2\n"
    res = gdft.g16.run(gjf)
    assert res.converged
    assert "NaN" not in res.log and "nan" not in res.log.lower()


def test_dispersion_d3bj_grad_vs_fd() -> None:
    """EmpiricalDispersion=GD3BJ analytic gradient on He2 matches finite difference."""
    import re

    import gdft

    r0 = 2.8
    h = 1e-3
    bohr_per_ang = 1.0 / 0.529177210903
    ep = gdft.g16.run(
        f"# B3LYP/def2-svp EmpiricalDispersion=GD3BJ\n\nhe2\n\n0 1\nHe 0 0 0\nHe 0 0 {r0 + h}\n"
    ).e_tot
    em = gdft.g16.run(
        f"# B3LYP/def2-svp EmpiricalDispersion=GD3BJ\n\nhe2\n\n0 1\nHe 0 0 0\nHe 0 0 {r0 - h}\n"
    ).e_tot
    fd_fz = (ep - em) / (2.0 * h * bohr_per_ang)
    rf = gdft.g16.run(
        f"# B3LYP/def2-svp EmpiricalDispersion=GD3BJ Force\n\nhe2\n\n0 1\nHe 0 0 0\nHe 0 0 {r0}\n"
    )
    assert rf.converged
    fidx = rf.log.find("Forces (Hartrees/Bohr)")
    assert fidx != -1
    m = re.search(
        r"^\s*2\s+2\s+[-0-9.]+\s+[-0-9.]+\s+([-0-9.]+)", rf.log[fidx:], re.MULTILINE
    )
    assert m is not None
    an_fz = -float(m.group(1))
    assert abs(an_fz - fd_fz) < 5e-4


def test_boys_pm_localization_degenerate_ch4_pgroup() -> None:
    """Boys/PipekMezey localization on degenerate CH4 preserves unitarity; pgroup symmetry tolerances."""
    import gdft
    import numpy as np
    from gdft import lo as glo
    from gdft import scf as gscf
    from gdft import symm as gsym

    ch4 = (
        "C 0 0 0; H 0.629 0.629 0.629; H -0.629 -0.629 0.629; "
        "H -0.629 0.629 -0.629; H 0.629 -0.629 -0.629"
    )
    gm = gdft.M(atom=ch4, basis="def2-svp")
    mf = gscf.RHF(gm).run()
    occ = mf.mo_coeff[:, :5]
    ovlp = gm.intor("int1e_ovlp")

    for loc_cls in (glo.Boys, glo.PipekMezey):
        c_loc = loc_cls(gm, occ).kernel()
        gram = c_loc.T @ ovlp @ c_loc
        assert float(np.max(np.abs(gram - np.eye(5)))) < 1e-8

    # Exact Td vs slightly perturbed C1 near-symmetry tolerance
    pg_exact = gsym.detect_symm(gm)[0]
    assert pg_exact.lower() in ("td", "d2d", "c2v")
    ch4_pert = (
        "C 0 0 0; H 0.629 0.629 0.629; H -0.629 -0.629 0.629; "
        "H -0.629 0.629 -0.629; H 0.629 -0.629 -0.619"
    )
    pg_pert = gsym.detect_symm(gdft.M(atom=ch4_pert, basis="sto-3g"))[0]
    assert pg_pert.lower() != "td"


@pytest.mark.parametrize("bj", [True, False], ids=["d3bj", "d3zero"])
def test_d3_openmp_multi_atom_grad_fd(
    monkeypatch: pytest.MonkeyPatch, bj: bool
) -> None:
    """OpenMP D3(BJ) and D3-zero (natm >= 16) analytic gradients match central FD and are thread-deterministic."""
    import gdft
    import numpy as np
    from gdft import scf as gscf

    # Pentane (17 atoms >= 16) triggers OpenMP loop in disp.c
    base = [
        ("C", -2.54, 0.25, 0.0),
        ("C", -1.27, -0.58, 0.0),
        ("C", 0.00, 0.25, 0.0),
        ("C", 1.27, -0.58, 0.0),
        ("C", 2.54, 0.25, 0.0),
        ("H", -3.44, -0.37, 0.0),
        ("H", -2.57, 0.89, 0.88),
        ("H", -2.57, 0.89, -0.88),
        ("H", -1.27, -1.23, 0.88),
        ("H", -1.27, -1.23, -0.88),
        ("H", 0.00, 0.90, 0.88),
        ("H", 0.00, 0.90, -0.88),
        ("H", 1.27, -1.23, 0.88),
        ("H", 1.27, -1.23, -0.88),
        ("H", 3.44, -0.37, 0.0),
        ("H", 2.57, 0.89, 0.88),
        ("H", 2.57, 0.89, -0.88),
    ]

    def _fmt(coords):
        return "; ".join(f"{s} {x:.8f} {y:.8f} {z:.8f}" for s, x, y, z in coords)

    gm = gdft.M(atom=_fmt(base), basis="sto-3g")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    m1 = gscf.RHF(gm).D3(bj=bj).run()
    g1 = np.asarray(m1.nuc_grad_method().kernel(), dtype=float)

    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    m4 = gscf.RHF(gm).D3(bj=bj).run()
    g4 = np.asarray(m4.nuc_grad_method().kernel(), dtype=float)

    assert abs(float(m1.e_tot) - float(m4.e_tot)) < 1e-11
    assert float(np.max(np.abs(g1 - g4))) < 1e-10

    h = 1e-3
    bohr_per_ang = 1.0 / 0.529177210903
    cp = [(s, x + (h if i == 0 else 0.0), y, z) for i, (s, x, y, z) in enumerate(base)]
    cm = [(s, x - (h if i == 0 else 0.0), y, z) for i, (s, x, y, z) in enumerate(base)]
    ep = float(gscf.RHF(gdft.M(atom=_fmt(cp), basis="sto-3g")).D3(bj=bj).run().e_tot)
    em = float(gscf.RHF(gdft.M(atom=_fmt(cm), basis="sto-3g")).D3(bj=bj).run().e_tot)
    g_fd = (ep - em) / (2.0 * h * bohr_per_ang)
    assert abs(float(g4[0, 0]) - g_fd) < 1e-5, (
        f"D3(bj={bj}) an={g4[0, 0]:.6f} vs fd={g_fd:.6f}"
    )


def test_boys_openmp_large_orbital_orthonormality(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OpenMP round-robin Boys localization (norb >= 32) preserves orthonormality and determinism."""
    import gdft
    import numpy as np
    from gdft import lo as glo
    from gdft import scf as gscf

    c6h6 = (
        "C 1.396 0.0 0.0; C 0.698 1.209 0.0; C -0.698 1.209 0.0; "
        "C -1.396 0.0 0.0; C -0.698 -1.209 0.0; C 0.698 -1.209 0.0; "
        "H 2.481 0.0 0.0; H 1.2405 2.1486 0.0; H -1.2405 2.1486 0.0; "
        "H -2.481 0.0 0.0; H -1.2405 -2.1486 0.0; H 1.2405 -2.1486 0.0"
    )
    gm = gdft.M(atom=c6h6, basis="def2-svp")
    mf = gscf.RHF(gm).run()
    # Use 36 MOs (>= 32) to trigger parallel round-robin Jacobi branch in boys.c
    orb = mf.mo_coeff[:, :36]
    ovlp = gm.intor("int1e_ovlp")

    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    c1 = glo.Boys(gm, orb).kernel()
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    c4 = glo.Boys(gm, orb).kernel()

    gram = c4.T @ ovlp @ c4
    assert float(np.max(np.abs(gram - np.eye(36)))) < 1e-8
    assert float(np.max(np.abs(np.abs(c1) - np.abs(c4)))) < 1e-6
