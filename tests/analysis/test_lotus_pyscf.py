"""PySCF oracle tests for lotus-derived capabilities in libgdft / g16."""

import math
import re
import subprocess

import numpy as np
import pytest
from pyscf import dft, gto, lo, scf

H2O_XYZ = """0 1
O  0.000000  0.000000  0.117300
H  0.000000  0.757200 -0.469200
H  0.000000 -0.757200 -0.469200
"""


def _run_g16(g16_bin: str, gjf: str) -> str:
    res = subprocess.run(
        [g16_bin],
        input=gjf,
        text=True,
        capture_output=True,
        timeout=60,
        check=False,
    )
    assert res.returncode == 0, (
        f"g16 failed (rc={res.returncode}):\n{res.stderr}\n{res.stdout[-800:]}"
    )
    assert "Normal termination" in res.stdout
    return res.stdout


def test_dielectric_pop_vs_pyscf(g16_bin):
    """Verify g16 Pop=Dielectric (volume, RPA eps_inf, SOS eps_inf, atom sum) against PySCF."""
    gjf = f"#p HF/6-31G* Pop=Dielectric\n\nH2O dielectric\n\n{H2O_XYZ}\n"
    out = _run_g16(g16_bin, gjf)
    m_vol = re.search(r"Molecular volume\s*=\s*([0-9.]+)", out)
    m_rpa = re.search(r"Dielectric constant \(RPA\)\s*=\s*([0-9.]+)", out)
    m_sos = re.search(r"Dielectric constant \(SOS, q=0\)\s*=\s*([0-9.]+)", out)
    m_blk = re.search(
        r"Atomic Dielectric Contributions:\n((?:\s+\d+\s+[A-Za-z]+\s+[0-9.-]+\n)+)", out
    )
    atm_vals = (
        [
            float(x)
            for x in re.findall(
                r"^\s+\d+\s+[A-Za-z]+\s+([0-9.-]+)$", m_blk.group(1), re.MULTILINE
            )
        ]
        if m_blk
        else []
    )
    assert m_vol and m_rpa and m_sos and len(atm_vals) == 3

    vol = float(m_vol.group(1))
    eps_rpa = float(m_rpa.group(1))
    eps_sos = float(m_sos.group(1))

    # Atom-sum identity: mean(eps_a) == eps_rpa
    assert abs(sum(atm_vals) / len(atm_vals) - eps_rpa) < 1e-4
    # Small-q RPA (q = 0.001) agrees tightly with exact q -> 0 SOS dipole limit
    assert abs(eps_rpa - eps_sos) < 1e-3

    # Independent PySCF oracle for SOS polarizability and eps_inf
    mol = gto.M(
        atom="O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692",
        basis="6-31g*",
        cart=True,
        unit="Angstrom",
        verbose=0,
    )
    mf = scf.RHF(mol).run()
    nocc = mol.nelectron // 2
    mo_c = mf.mo_coeff
    mo_e = mf.mo_energy
    dip_ao = mol.intor("int1e_r")
    alpha_iso = 0.0
    for ax in range(3):
        d_vo = mo_c[:, nocc:].T @ dip_ao[ax] @ mo_c[:, :nocc]
        de = mo_e[nocc:, None] - mo_e[None, :nocc]
        alpha_iso += 4.0 * float(np.sum((d_vo * d_vo) / de)) / 3.0
    eps_pyscf = 1.0 + (4.0 * math.pi / vol) * alpha_iso
    assert abs(eps_sos - eps_pyscf) < 5e-3
    assert abs(eps_rpa - eps_pyscf) < 5e-3


def test_boys_pop_vs_pyscf(g16_bin):
    """Verify g16 Pop=Boys localization spread and O-H / lone-pair assignments against PySCF."""
    gjf = f"#p HF/6-31G* NoSymm Pop=Boys\n\nH2O boys\n\n{H2O_XYZ}\n"
    out = _run_g16(g16_bin, gjf)
    m_nocc = re.search(r"Occupied orbitals\s*=\s*(\d+)", out)
    m_swp = re.search(r"Jacobi sweeps\s*=\s*(\d+)", out)
    m_spr = re.search(r"Localization spread\s*=\s*([0-9.]+)\s+Bohr\*\*2", out)
    assert m_nocc and m_swp and m_spr, f"Missing Boys block in output:\n{out[-800:]}"
    nocc = int(m_nocc.group(1))
    l_gdft = float(m_spr.group(1))
    assert nocc == 5

    # Two O-H bonds should be detected
    oh_bonds = re.findall(r"LMO\s+\d+: BD \(\s*O1 -\s*H[23]\)", out)
    assert len(oh_bonds) == 2

    # Compare L = sum_i |<i|r|i>|^2 against PySCF Boys localization
    mol = gto.M(
        atom="O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692",
        basis="6-31g*",
        cart=True,
        unit="Angstrom",
        verbose=0,
    )
    mf = scf.RHF(mol).run()
    rng = np.random.default_rng(42)
    u0, _ = np.linalg.qr(rng.standard_normal((nocc, nocc)))
    b = lo.Boys(mol, mf.mo_coeff[:, :nocc] @ u0)
    b.init_guess = None
    loc = b.kernel()
    dip_ao = mol.intor("int1e_r")
    l_pyscf = 0.0
    for ax in range(3):
        diag = np.einsum("mi,mn,ni->i", loc, dip_ao[ax], loc)
        l_pyscf += float(np.sum(diag * diag))
    assert abs(l_gdft - l_pyscf) < 5e-3


@pytest.mark.parametrize(
    "method", ["DD-SVWN", "DD-BLYP", "DS-SVWN", "DS-EX-VWN", "DS-EX-LYP", "DDFT-VWN"]
)
def test_ddh_self_consistent_vs_pyscf(g16_bin, method):
    """Verify Shimazaki self-consistent DDH functionals converge and match PySCF at converged weights."""
    gjf = f"#p {method}/STO-3G\n\nH2O {method}\n\n{H2O_XYZ}\n"
    out = _run_g16(g16_bin, gjf)
    m_out = re.search(r"Outer iterations\s*=\s*(\d+)\s*\(Converged:\s*(Yes|No)\)", out)
    m_eps = re.search(r"Dielectric constant \(RPA\)\s*=\s*([0-9.]+)", out)
    m_omg = re.search(r"Range-separation omega\s*=\s*([0-9.]+)\s+Bohr\*\*-1", out)
    m_hx = re.search(r"Short-range HF exchange\s*=\s*([0-9.-]+)", out)
    m_hl = re.search(r"Long-range HF exchange\s*=\s*([0-9.-]+)", out)
    m_e = re.search(r"SCF Done:\s+E\([^)]+\)\s*=\s*([0-9.-]+)", out)
    assert m_out and m_eps and m_omg and m_hx and m_hl and m_e, out[-800:]
    assert m_out.group(2) == "Yes"
    eps_inf = float(m_eps.group(1))
    omega = float(m_omg.group(1))
    hyb_x = float(m_hx.group(1))
    hyb_lr = float(m_hl.group(1))
    e_gdft = float(m_e.group(1))
    assert eps_inf > 1.0

    # Cross-check global DDH hybrids (DD-SVWN, DD-BLYP) directly against PySCF custom XC at converged eps_inf
    if method in ("DD-SVWN", "DD-BLYP"):
        mol = gto.M(
            atom="O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692",
            basis="sto-3g",
            unit="Angstrom",
            verbose=0,
        )
        inv_e = 1.0 / eps_inf
        one_m = 1.0 - inv_e
        sq_m = math.sqrt(one_m)
        mf = dft.RKS(mol)
        if method == "DD-SVWN":
            mf.xc = f"{inv_e:.10f}*HF + {one_m:.10f}*LDA_X, {sq_m:.10f}*LDA_C_VWN"
        else:
            mf.xc = f"{inv_e:.10f}*HF + {one_m:.10f}*B88, {sq_m:.10f}*LYP"
        e_pyscf = mf.kernel()
        assert abs(e_gdft - e_pyscf) < 2e-3
    else:
        assert hyb_x > 0.0
        if method in ("DS-EX-VWN", "DS-EX-LYP", "DDFT-VWN"):
            assert omega > 0.0 and hyb_lr < 0.0


def test_lotus2gaussian_iop_svwn(g16_bin):
    """Verify lotus examples_lotus2gaussian IOp(3/76,3/78,3/107,3/119,3/130) SVWN syntax runs cleanly."""
    gjf = (
        "#p svwn/sto-3g IOP(3/76=0097010000) IOP(3/78=0000007345) "
        "IOP(3/107=0000009076) IOP(3/119=0000004425) IOP(3/130=04605)\n\n"
        f"lotus2gaussian H2O\n\n{H2O_XYZ}\n"
    )
    out = _run_g16(g16_bin, gjf)
    m_e = re.search(r"SCF Done:\s+E\([^)]+\)\s*=\s*([0-9.-]+)", out)
    assert m_e and abs(float(m_e.group(1)) - (-73.691952)) < 1e-3
