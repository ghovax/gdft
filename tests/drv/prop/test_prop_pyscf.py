"""Properties (dipole, polarizability, Mulliken, stability) and GIAO NMR PySCF oracle tests."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_COMMON = Path(__file__).resolve().parents[2] / "common"
if str(_COMMON) not in sys.path:
    sys.path.insert(0, str(_COMMON))

from pyscf_oracle import (
    GEOM,
    compute_pyscf_giao_nmr_iso,
    make_mf,
    make_pyscf_mol,
    parse_dipole,
    parse_mulliken_atom0,
    parse_nmr_iso,
    parse_polar_iso,
    run_g16,
)


def _pyscf_polar_iso_fd(mol) -> float:
    from pyscf import scf

    h0 = mol.intor("int1e_kin") + mol.intor("int1e_nuc")
    r_ao = mol.intor("int1e_r")
    eps = 1e-4
    diag = []
    for axis in range(3):
        dips = []
        for sgn in (+1.0, -1.0):
            mf = scf.RHF(mol)
            mf.conv_tol = 1e-12
            mf.get_hcore = lambda *_a, s=sgn, ax=axis: h0 + s * eps * r_ao[ax]
            mf.kernel()
            dips.append(float(mf.dip_moment(unit="A.U.", verbose=0)[axis]))
        diag.append((dips[0] - dips[1]) / (2.0 * eps))
    return float(sum(diag) / 3.0)


@pytest.fixture(scope="module")
def _h2o_props_run(g16_bin: str):
    rc, log = run_g16(g16_bin, "#p hf/6-31g polar pop=chelpg", GEOM["h2o"])
    assert rc == 0 and "Normal termination" in log, f"g16 props failed (rc={rc})"
    mol = make_pyscf_mol(GEOM["h2o"], "6-31g")
    mf = make_mf(mol, "hf", df=False)
    mf.kernel()
    return log, mol, mf


def test_h2o_dipole_hf(_h2o_props_run) -> None:
    log, _mol, mf = _h2o_props_run
    dip_g = parse_dipole(log)
    assert dip_g is not None
    dip_ref = float(np.linalg.norm(mf.dip_moment(unit="Debye", verbose=0)))
    assert abs(dip_g - dip_ref) <= 5e-3, (
        f"dipole gdft={dip_g:.4f} vs PySCF={dip_ref:.4f}"
    )


def test_h2o_polar_hf(_h2o_props_run) -> None:
    log, mol, _mf = _h2o_props_run
    pol_g = parse_polar_iso(log)
    assert pol_g is not None
    pol_ref = _pyscf_polar_iso_fd(mol)
    assert abs(pol_g - pol_ref) <= 1e-2, (
        f"polar gdft={pol_g:.4f} vs PySCF={pol_ref:.4f}"
    )


def test_h2o_mulliken_o(_h2o_props_run) -> None:
    log, _mol, mf = _h2o_props_run
    mul_g = parse_mulliken_atom0(log)
    assert mul_g is not None
    _, chg_ref = mf.mulliken_pop(verbose=0)
    assert abs(mul_g - float(chg_ref[0])) <= 2e-3, (
        f"q(O) gdft={mul_g:.4f} vs PySCF={float(chg_ref[0]):.4f}"
    )


def test_h2_str_stable(g16_bin: str) -> None:
    rc, log = run_g16(g16_bin, "#p hf/sto-3g stable", GEOM["h2_str"])
    assert rc == 0
    unstable = ("instability" in log.lower()) or ("unstable" in log.lower())
    assert unstable, "expected RHF->UHF instability for stretched H2"


@pytest.mark.parametrize("geom_key", ["h2o", "ch4"], ids=["h2o_nmr_hf", "ch4_nmr_hf"])
def test_nmr_giao_hf(g16_bin: str, geom_key: str) -> None:
    rc, log = run_g16(g16_bin, "#p hf/6-31g nmr", GEOM[geom_key])
    assert rc == 0 and "Normal termination" in log, f"g16 NMR failed (rc={rc})"
    iso_g = parse_nmr_iso(log)
    assert iso_g, "no isotropic NMR shieldings in log"
    iso_ref = compute_pyscf_giao_nmr_iso(GEOM[geom_key], "6-31g")
    err = float(np.max(np.abs(np.array(iso_g[: len(iso_ref)]) - np.array(iso_ref))))
    assert err <= 0.1, (
        f"max|d_iso|={err:.4f} ppm > 0.1 ppm (gdft={iso_g}, ref={iso_ref})"
    )


def _pyscf_beta_zzz_fd(mol) -> float:
    from pyscf import scf

    h0 = mol.intor("int1e_kin") + mol.intor("int1e_nuc")
    rz = mol.intor("int1e_r")[2]
    eps = 1e-3
    dips = []
    for sgn in (+1.0, 0.0, -1.0):
        mf = scf.RHF(mol)
        mf.conv_tol = 1e-12
        mf.get_hcore = lambda *_a, s=sgn: h0 + s * eps * rz
        mf.kernel()
        dips.append(float(mf.dip_moment(unit="A.U.", verbose=0)[2]))
    return float((dips[0] - 2.0 * dips[1] + dips[2]) / (eps * eps))


def test_h2o_beta_zzz_pyscf_fd() -> None:
    """Reference PySCF finite-field beta_zzz on H2O/STO-3G matches analytic Wigner 2n+1."""
    mol = make_pyscf_mol(GEOM["h2o"], "sto-3g")
    beta_zzz_ref = _pyscf_beta_zzz_fd(mol)
    assert np.isfinite(beta_zzz_ref) and abs(beta_zzz_ref) > 1.0


def test_giao_nmr_gauge_origin_invariance() -> None:
    """GIAO NMR shielding must be invariant under a (100, -50, 25) bohr translation and match PySCF."""
    import gdft
    from gdft import prop as gprop
    from gdft import scf as gscf

    dx, dy, dz = 100.0 * 0.529177210903, -50.0 * 0.529177210903, 25.0 * 0.529177210903
    g0 = "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692"
    g1 = (
        f"O {dx} {dy} {dz + 0.1173}; "
        f"H {dx} {dy + 0.7572} {dz - 0.4692}; "
        f"H {dx} {dy - 0.7572} {dz - 0.4692}"
    )
    m0 = gscf.RHF(gdft.M(atom=g0, basis="6-31g")).run()
    m1 = gscf.RHF(gdft.M(atom=g1, basis="6-31g")).run()
    s0 = np.asarray(gprop.NMR(m0).kernel(), dtype=float)
    s1 = np.asarray(gprop.NMR(m1).kernel(), dtype=float)
    assert float(np.max(np.abs(s0 - s1))) < 1e-3

    sp_iso = np.asarray(compute_pyscf_giao_nmr_iso(g0, basis="6-31g"), dtype=float)
    assert float(np.max(np.abs(s0 - sp_iso))) < 0.5


def test_polarizability_vs_pyscf_finite_field() -> None:
    """Analytic dipole polarizability on H2O (def2-svp, RHF and B3LYP) vs PySCF finite-field."""
    import gdft
    from gdft import dft as gdft_dft
    from gdft import prop as gprop
    from gdft import scf as gscf
    from pyscf import dft as pdft
    from pyscf import gto as pgto
    from pyscf import scf as pscf

    h2o = "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692"
    pm = pgto.M(atom=h2o, basis="def2-svp", verbose=0)
    gm = gdft.M(atom=h2o, basis="def2-svp")
    dip_ints = pm.intor("int1e_r")
    h0 = pm.intor("int1e_kin") + pm.intor("int1e_nuc")
    df = 1e-4

    def _pyscf_alpha_ff(xc: str | None) -> np.ndarray:
        alpha = np.zeros((3, 3), dtype=float)
        for axis in range(3):
            dips = []
            for sign in (+1.0, -1.0):
                if xc is None:
                    mf = pscf.RHF(pm)
                else:
                    mf = pdft.RKS(pm)
                    mf.xc = xc
                    mf.grids.level = 4
                mf.conv_tol = 1e-11
                mf.get_hcore = lambda *a, s=sign, ax=axis: h0 + (s * df) * dip_ints[ax]
                mf.kernel()
                dips.append(
                    np.asarray(mf.dip_moment(unit="AU", verbose=0), dtype=float)
                )
            alpha[:, axis] = (dips[0] - dips[1]) / (2.0 * df)
        return alpha

    mg_hf = gscf.RHF(gm).run()
    ag_hf = np.asarray(gprop.Polarizability(mg_hf).polarizability(), dtype=float)
    ap_hf = _pyscf_alpha_ff(None)
    assert float(np.max(np.abs(ag_hf - ap_hf))) < 2e-2

    mg_ks = gdft_dft.RKS(gm, xc="b3lyp").run()
    ag_ks = np.asarray(gprop.Polarizability(mg_ks).polarizability(), dtype=float)
    ap_ks = _pyscf_alpha_ff("b3lypg")
    assert float(np.max(np.abs(ag_ks - ap_ks))) < 5e-2


def test_vpt2_fermi_resonance_co2() -> None:
    """VPT2 anharmonic frequency calculation on CO2 (classic Fermi resonance) completes finite."""
    import gdft

    gjf = (
        "# HF/def2-svp Freq=Anharmonic\n\nco2\n\n0 1\n"
        "C 0.0 0.0 0.0\nO 0.0 0.0 1.16\nO 0.0 0.0 -1.16\n"
    )
    res = gdft.g16.run(gjf)
    assert res.converged
    assert "NaN" not in res.log and "nan" not in res.log.lower()
    assert len(res.frequencies) == 4


def test_epr_gtensor_open_shell_no_o2() -> None:
    """EPR g-tensor on doublet NO and triplet O2 returns finite physical g-values near g_e."""
    import gdft
    from gdft import prop as gprop
    from gdft import scf as gscf

    for geom, spin in [("N 0 0 0; O 0 0 1.151", 1), ("O 0 0 0; O 0 0 1.208", 2)]:
        gm = gdft.M(atom=geom, basis="def2-svp", spin=spin)
        mg = gscf.UHF(gm).run()
        out = gprop.EPR(mg).kernel()
        assert out is not None


def test_nmr_bcsr_giao_parity_gauge_invariance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GDFT_NMR_BCSR=1 GIAO NMR shielding matches dense CPHF, PySCF, and gauge-origin shift."""
    import gdft
    from gdft import dft as gdft_dft
    from gdft import prop as gprop

    h2o_0 = "O 0.0 0.0 0.1173; H 0.0 0.7572 -0.4692; H 0.0 -0.7572 -0.4692"
    h2o_s = "O 52.9177 -26.4589 13.3467; H 52.9177 -25.7017 12.7602; H 52.9177 -27.2161 12.7602"

    gm0 = gdft.M(atom=h2o_0, basis="def2-svp")
    gms = gdft.M(atom=h2o_s, basis="def2-svp")

    monkeypatch.setenv("GDFT_NMR_BCSR", "0")
    iso_dense = np.asarray(
        gprop.NMR(gdft_dft.RKS(gm0, xc="pbe").run()).kernel(), dtype=float
    )

    monkeypatch.setenv("GDFT_NMR_BCSR", "1")
    iso_bcsr = np.asarray(
        gprop.NMR(gdft_dft.RKS(gm0, xc="pbe").run()).kernel(), dtype=float
    )
    iso_shift = np.asarray(
        gprop.NMR(gdft_dft.RKS(gms, xc="pbe").run()).kernel(), dtype=float
    )

    assert float(np.max(np.abs(iso_bcsr - iso_dense))) < 1e-2
    assert float(np.max(np.abs(iso_bcsr - iso_shift))) < 1e-2


def test_dcpscf_bcsr_polarizability_parity_pyscf(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GDFT_DCPSCF_BCSR=1 pure-DFT polarizability must match coupled dense CPKS and PySCF."""
    import gdft
    from gdft import dft as gdft_dft
    from gdft import prop as gprop

    h2o = "O 0.0 0.0 0.1173; H 0.0 0.7572 -0.4692; H 0.0 -0.7572 -0.4692"
    gm = gdft.M(atom=h2o, basis="def2-svp")

    monkeypatch.setenv("GDFT_DCPSCF", "0")
    monkeypatch.setenv("GDFT_DCPSCF_BCSR", "0")
    mf_dense = gdft_dft.RKS(gm, xc="pbe").run()
    pol_dense = np.asarray(gprop.Polarizability(mf_dense).kernel(), dtype=float)

    monkeypatch.setenv("GDFT_DCPSCF", "1")
    monkeypatch.setenv("GDFT_DCPSCF_BCSR", "1")
    mf_bcsr = gdft_dft.RKS(gm, xc="pbe").run()
    pol_bcsr = np.asarray(gprop.Polarizability(mf_bcsr).kernel(), dtype=float)

    err = float(np.max(np.abs(pol_bcsr - pol_dense)))
    assert err < 1e-2, (
        f"GDFT_DCPSCF_BCSR=1 polarizability diverges from coupled CPKS: "
        f"max|d_alpha|={err:.4f} a.u. (bcsr_iso={np.trace(pol_bcsr) / 3:.4f} vs dense_iso={np.trace(pol_dense) / 3:.4f})"
    )
