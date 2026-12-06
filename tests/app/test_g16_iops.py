"""PySCF oracle verification of Gaussian 16 IOp(ov/op=val) support across Overlays 1-11 and 99."""

import re
import subprocess

import pytest

pyscf = pytest.importorskip("pyscf")
from pyscf import dft, gto, mp

H2O_GJF = "0 1\nO 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692\n"
H2O_PYSCF = "O 0.0 0.0 0.1173; H 0.0 0.7572 -0.4692; H 0.0 -0.7572 -0.4692"


def _run_g16(g16_bin, gjf):
    res = subprocess.run(
        [str(g16_bin)], input=gjf, capture_output=True, text=True, check=False
    )
    assert res.returncode == 0, (
        f"g16 failed (rc={res.returncode}):\n{res.stdout[-1000:]}\n{res.stderr[-500:]}"
    )
    return res.stdout


def _scf_energy(log):
    m = re.search(r"SCF Done:\s+E\([^)]+\)\s*=\s*([0-9.-]+)", log)
    assert m, f"missing SCF Done in log:\n{log[-800:]}"
    return float(m.group(1))


def test_iop_custom_b3lyp_vs_pyscf(g16_bin):
    """Custom B3LYP built purely via BLYP IOp(3/76,3/77,3/78) matches PySCF B3LYPG to <1e-4 Ha."""
    gjf = f"#P BLYP/def2-SVP IOp(3/76=1000002000,3/77=0720008000,3/78=0810010000) SP\n\nh2o\n\n{H2O_GJF}\n"
    e_gdft = _scf_energy(_run_g16(g16_bin, gjf))

    mol = gto.M(atom=H2O_PYSCF, basis="def2-svp", verbose=0)
    mf = dft.RKS(mol)
    mf.xc = "b3lypg"
    e_pyscf = float(mf.kernel())
    assert abs(e_gdft - e_pyscf) < 1e-4, (
        f"custom B3LYP {e_gdft:.8f} vs PySCF {e_pyscf:.8f}"
    )


def test_iop_custom_pbe0_vs_pyscf(g16_bin):
    """Custom PBE0 built purely via PBEPBE IOp(3/76=0750002500) matches PySCF PBE0 to <1e-4 Ha."""
    gjf = f"#P PBEPBE/def2-SVP IOp(3/76=0750002500) SP\n\nh2o\n\n{H2O_GJF}\n"
    e_gdft = _scf_energy(_run_g16(g16_bin, gjf))

    mol = gto.M(atom=H2O_PYSCF, basis="def2-svp", verbose=0)
    mf = dft.RKS(mol)
    mf.xc = "pbe0"
    e_pyscf = float(mf.kernel())
    assert abs(e_gdft - e_pyscf) < 1e-4, (
        f"custom PBE0 {e_gdft:.8f} vs PySCF {e_pyscf:.8f}"
    )


def test_iop_custom_b2plyp_vs_pyscf(g16_bin):
    """Custom B2PLYP via BLYP IOp(3/76,3/78,3/131) matches built-in B2PLYP and PySCF to <2e-4 Ha."""
    gjf_iop = f"#P BLYP/def2-SVP IOp(3/76=0470005300,3/78=0730007300,3/131=2700) SP\n\nh2o\n\n{H2O_GJF}\n"
    gjf_ref = f"#P B2PLYP/def2-SVP SP\n\nh2o\n\n{H2O_GJF}\n"
    out_iop = _run_g16(g16_bin, gjf_iop)
    out_ref = _run_g16(g16_bin, gjf_ref)

    def _dh_energy(log):
        m = re.search(r"E\(B2PLYP\)\s*=\s*([0-9.-]+)", log)
        if m:
            return float(m.group(1))
        m2 = re.search(r"E2\s*=\s*[0-9.D+-]+\s+EUMP2\s*=\s*([0-9.D+-]+)", log)
        if m2:
            return float(m2.group(1).replace("D", "E"))
        return _scf_energy(log)

    e_iop = _dh_energy(out_iop)
    e_ref = _dh_energy(out_ref)
    assert abs(e_iop - e_ref) < 2e-5, (
        f"custom B2PLYP {e_iop:.8f} vs built-in {e_ref:.8f}"
    )

    mol = gto.M(atom=H2O_PYSCF, basis="def2-svp", verbose=0)
    mf = dft.RKS(mol)
    mf.xc = "0.53*HF + 0.47*B88, 0.73*LYP"
    e_scf = float(mf.kernel())
    pt = mp.MP2(mf, frozen=0)
    pt.kernel()
    e_pyscf = e_scf + 0.27 * float(pt.e_corr)
    assert abs(e_iop - e_pyscf) < 2e-4, (
        f"custom B2PLYP {e_iop:.8f} vs PySCF {e_pyscf:.8f}"
    )


def test_iop_td_print_cut_controls(g16_bin):
    """Verify IOp(9/40=4) prints sub-0.1 TD orbital coefficients, IOp(5/14) shifts SCF, IOp(6/7=1) & IOp(99/5=0)."""
    gjf_def = f"#P HF/def2-SVP TD(NStates=3)\n\nh2o\n\n{H2O_GJF}\n"
    gjf_iop = f"#P HF/def2-SVP TD(NStates=3) IOp(5/14=150,6/7=1,9/40=4,9/42=6,99/5=0)\n\nh2o\n\n{H2O_GJF}\n"
    out_def = _run_g16(g16_bin, gjf_def)
    out_iop = _run_g16(g16_bin, gjf_iop)

    assert abs(_scf_energy(out_def) - _scf_energy(out_iop)) < 1e-5
    pairs_def = re.findall(r"\d+\s+(?:->|<-)\s*\d+\s+[0-9.-]+", out_def)
    pairs_iop = re.findall(r"\d+\s+(?:->|<-)\s*\d+\s+[0-9.-]+", out_iop)
    assert len(pairs_iop) > len(pairs_def), (
        f"expected more pairs with IOp(9/40=4): {len(pairs_iop)} vs {len(pairs_def)}"
    )
    assert "Population analysis using the SCF Density." not in out_iop
    assert "1\\1\\" not in out_iop


def test_iop_dispersion_d3bj(g16_bin):
    """Verify IOp(3/124=4) enables GD3BJ matching EmpiricalDispersion=GD3BJ, and IOp(3/175) scales s8."""
    gjf_kw = f"#P B3LYP/def2-SVP EmpiricalDispersion=GD3BJ SP\n\nh2o\n\n{H2O_GJF}\n"
    gjf_iop = f"#P B3LYP/def2-SVP IOp(3/124=4) SP\n\nh2o\n\n{H2O_GJF}\n"
    gjf_s8 = f"#P B3LYP/def2-SVP IOp(3/124=4,3/175=0) SP\n\nh2o\n\n{H2O_GJF}\n"
    e_kw = _scf_energy(_run_g16(g16_bin, gjf_kw))
    e_iop = _scf_energy(_run_g16(g16_bin, gjf_iop))
    e_s8 = _scf_energy(_run_g16(g16_bin, gjf_s8))
    assert abs(e_kw - e_iop) < 1e-6, f"IOp(3/124=4) {e_iop:.8f} vs GD3BJ {e_kw:.8f}"
    assert abs(e_s8 - e_iop) > 1e-5, (
        f"IOp(3/175=0) should change D3BJ energy: {e_s8:.8f} vs {e_iop:.8f}"
    )


def test_iop_range_separated_sr_lr_hfx(g16_bin):
    """Verify IOp(3/107,3/119) applies both SR and LR HF weights (hyb_lr = lr - sr) and differs from SR-only."""
    gjf_both = f"#P BLYP/def2-SVP IOp(3/107=0330000000,3/119=0650001900) SP\n\nh2o\n\n{H2O_GJF}\n"
    gjf_sr = f"#P BLYP/def2-SVP IOp(3/107=0330000000,3/119=0000001900) SP\n\nh2o\n\n{H2O_GJF}\n"
    e_both = _scf_energy(_run_g16(g16_bin, gjf_both))
    e_sr = _scf_energy(_run_g16(g16_bin, gjf_sr))
    assert abs(e_both - e_sr) > 1e-3, (
        f"expected LR HF weight to shift energy: {e_both:.8f} vs {e_sr:.8f}"
    )


def test_g16_zmatrix_collinear_dummy_signed() -> None:
    """G16 Z-matrix with dummy atom X, collinear CO2, negative dihedral, and Variables matches Cartesian."""
    import gdft

    gjf_cart = "# HF/def2-svp\n\nco2\n\n0 1\nC 0 0 0\nO 0 0 1.16\nO 0 0 -1.16\n"
    gjf_zmat = (
        "# HF/def2-svp\n\nco2 zmat\n\n0 1\n"
        "C\n"
        "X 1 1.0\n"
        "O 1 rco 2 90.0\n"
        "O 1 rco 2 90.0 3 -180.0\n\n"
        "rco=1.16\n"
    )
    e_cart = gdft.g16.run(gjf_cart).e_tot
    res_z = gdft.g16.run(gjf_zmat)
    assert res_z.converged
    assert abs(res_z.e_tot - e_cart) < 1e-7


def test_g16_counterpoise_bsse_vs_pyscf() -> None:
    """G16 Counterpoise=2 on He2 dimer matches PySCF BSSE-corrected interaction energy."""
    import gdft
    from pyscf import scf as pscf

    gjf = (
        "# HF/def2-svp Counterpoise=2\n\nhe2 cp\n\n0 1\n"
        "He(Fragment=1) 0.0 0.0 0.0\n"
        "He(Fragment=2) 0.0 0.0 2.5\n"
    )
    res = gdft.g16.run(gjf)
    assert res.converged
    m_ab = (
        pscf.RHF(gto.M(atom="He 0 0 0; He 0 0 2.5", basis="def2-svp", verbose=0))
        .density_fit()
        .run()
    )
    m_a = (
        pscf.RHF(gto.M(atom="He 0 0 0; ghost:He 0 0 2.5", basis="def2-svp", verbose=0))
        .density_fit()
        .run()
    )
    e_cp_ref = float(m_ab.e_tot) - 2.0 * float(m_a.e_tot)
    m_cp = re.search(r"Counterpoise corrected energy\s*=\s*([-0-9.]+)", res.log)
    assert m_cp is not None
    # Check total counterpoise-corrected energy vs PySCF
    m_mono = (
        pscf.RHF(gto.M(atom="He 0 0 0", basis="def2-svp", verbose=0))
        .density_fit()
        .run()
    )
    e_tot_cp_ref = 2.0 * float(m_mono.e_tot) + e_cp_ref
    assert abs(float(m_cp.group(1)) - e_tot_cp_ref) < 2e-4


def test_g16_smd_gd3bj_no_silent_drop() -> None:
    """G16 route modifiers SMD and EmpiricalDispersion=GD3BJ must not be silently dropped."""
    import gdft

    base = gdft.g16.run(f"# B3LYP/def2-svp\n\nh2o\n\n{H2O_GJF}")
    smd = gdft.g16.run(f"# B3LYP/def2-svp SCRF=(SMD,Solvent=Water)\n\nh2o\n\n{H2O_GJF}")
    disp = gdft.g16.run(
        f"# B3LYP/def2-svp EmpiricalDispersion=GD3BJ\n\nh2o\n\n{H2O_GJF}"
    )
    assert base.converged and smd.converged and disp.converged
    assert smd.e_tot < base.e_tot - 1e-3
    assert disp.e_tot < base.e_tot - 1e-4
