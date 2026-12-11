"""In-memory verification of native C11 quadratic and cubic optical response (gdft.nlr)."""

from __future__ import annotations

import numpy as np
import pytest
from gdft import dft, gto, nlr, scf
from gdft.errors import GDFTValidationError

pyscf = pytest.importorskip("pyscf")
from pyscf import dft as pdft
from pyscf import gto as pgto
from pyscf import scf as pscf
from scipy.sparse.linalg import LinearOperator, cg

HF_ATOM = "H 0.0 0.0 0.0; F 0.0 0.0 0.917"
H2O_ATOM = "O 0.0 0.0 0.0; H 0.0 0.757 0.587; H 0.0 -0.757 0.587"
H2_ATOM = "H 0.0 0.0 -0.37; H 0.0 0.0 0.37"
H2O2_R_ATOM = "O -0.7 0.0 0.0; O 0.7 0.0 0.0; H -1.0 0.9 0.1; H 1.0 -0.2 0.9"
H2O2_S_ATOM = "O -0.7 0.0 0.0; O 0.7 0.0 0.0; H -1.0 0.9 -0.1; H 1.0 -0.2 -0.9"
H2O2_R_SHIFT = "O 4.3 -3.0 2.0; O 5.7 -3.0 2.0; H 4.0 -2.1 2.1; H 6.0 -3.2 2.9"


def _pyscf_cphf_alpha(
    atom: str, basis: str, xc: str, evec: tuple[float, float, float]
) -> np.ndarray:
    """Evaluate exact density-fitted PySCF static polarizability tensor alpha(E) via CG CPHF."""
    mol = pgto.M(atom=atom, basis=basis, verbose=0)
    if xc == "hf":
        mf = pscf.RHF(mol).density_fit(auxbasis="def2-universal-jkfit")
    else:
        mf = pdft.RKS(mol, xc=xc).density_fit(auxbasis="def2-universal-jkfit")
        mf.grids.level = 5
    mf.conv_tol = 1e-14
    mf.conv_tol_grad = 1e-12
    mf.max_cycle = 200
    h0 = mf.get_hcore()
    with mol.with_common_orig([0.0, 0.0, 0.0]):
        r_ao = mol.intor("int1e_r")
    h_e = h0 + np.einsum("x,xij->ij", np.asarray(evec, dtype=np.float64), r_ao)
    mf.get_hcore = lambda *args, **kwargs: h_e
    mf.kernel()
    occidx = mf.mo_occ > 0
    orbo = mf.mo_coeff[:, occidx]
    orbv = mf.mo_coeff[:, ~occidx]
    eo = mf.mo_energy[occidx]
    ev = mf.mo_energy[~occidx]
    gaps = (ev[:, None] - eo[None, :]).reshape(-1)
    vresp = mf.gen_response(hermi=1)
    nv, no = orbv.shape[1], orbo.shape[1]
    dim = nv * no

    def matvec(vec: np.ndarray) -> np.ndarray:
        u = vec.reshape(nv, no)
        dm1 = 2.0 * (orbv @ u @ orbo.T)
        dm1 = dm1 + dm1.T
        v1 = vresp(dm1)
        return (gaps * vec) + (orbv.T @ v1 @ orbo).reshape(-1)

    aop = LinearOperator((dim, dim), matvec=matvec, dtype=np.float64)
    mop = LinearOperator((dim, dim), matvec=lambda v: v / gaps, dtype=np.float64)
    h1 = np.einsum("xuv,ua,vi->xai", r_ao, orbv, orbo).reshape(3, dim)
    mo1 = np.zeros((3, dim), dtype=np.float64)
    for k in range(3):
        sol, info = cg(aop, -h1[k], M=mop, rtol=1e-13, atol=0.0, maxiter=200)
        assert info == 0
        mo1[k] = sol
    return -4.0 * (h1 @ mo1.T)


def _ff_alpha_derivs(
    atom: str, basis: str, xc: str, axis: int, step: float = 2.0e-3
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute alpha, beta[:, :, axis], and gamma[:, :, axis, axis] via 5-point FF of alpha(E)."""
    pts: dict[int, np.ndarray] = {}
    for k in (-2, -1, 0, 1, 2):
        ev = [0.0, 0.0, 0.0]
        ev[axis] = k * step
        pts[k] = _pyscf_cphf_alpha(atom, basis, xc, (ev[0], ev[1], ev[2]))
    beta_slice = (-pts[2] + 8.0 * pts[1] - 8.0 * pts[-1] + pts[-2]) / (12.0 * step)
    gamma_slice = (
        -pts[2] + 16.0 * pts[1] - 30.0 * pts[0] + 16.0 * pts[-1] - pts[-2]
    ) / (12.0 * step**2)
    return pts[0], beta_slice, gamma_slice


def test_nlr_cfg_defaults() -> None:
    """Verify Python NLRConfig defaults match C gdft_nlr_cfg_init values."""
    cfg = nlr.default_config()
    assert cfg.resp_tol == pytest.approx(1e-10)
    assert cfg.resp_max_iter == 64
    assert cfg.resp_subspace == 32
    assert cfg.n_states == 8
    assert cfg.damping == 0.0
    assert cfg.gauge == "modvel"
    assert cfg.res_slop == pytest.approx(10.0)
    assert cfg.diag_flr == pytest.approx(1e-12)
    assert cfg.dir_flr == pytest.approx(1e-12)
    assert cfg.rank_flr == pytest.approx(1e-12)
    assert cfg.xc_fd_step == pytest.approx(1e-5)
    assert cfg.mcd_deg_cut == pytest.approx(1e-6)
    assert cfg.op_cap == 16
    assert cfg.tk_blk == 64
    assert cfg.xc_blk == 64
    assert cfg.freq_cut == pytest.approx(1e-12)
    assert cfg.freq_eq == pytest.approx(1e-14)
    assert cfg.origin is None


@pytest.mark.parametrize(
    ("atom", "axis"),
    [
        (HF_ATOM, 2),
        (H2O_ATOM, 2),
        (H2O2_R_ATOM, 0),
    ],
)
def test_nlr_beta_gamma_rhf_oracle(atom: str, axis: int) -> None:
    """Verify static RHF alpha, beta, and gamma against PySCF finite-field differentiation."""
    mf = scf.RHF(gto.M(atom=atom, basis="def2-svp"))
    mf.conv_tol = 1e-12
    res_g = nlr.hyperpolar_gamma(mf)
    res_b = nlr.hyperpolar_beta(mf, 0.0, 0.0)

    assert np.max(np.abs(res_g.alpha - res_b.alpha_w1)) < 1e-12
    assert np.max(np.abs(res_g.beta - res_b.beta)) < 1e-11
    assert np.max(np.abs(res_g.beta - np.swapaxes(res_g.beta, 0, 1))) < 1e-10
    assert np.max(np.abs(res_g.beta - np.swapaxes(res_g.beta, 1, 2))) < 1e-10
    assert np.max(np.abs(res_g.gamma - np.swapaxes(res_g.gamma, 0, 1))) < 1e-8
    assert np.max(np.abs(res_g.gamma - np.swapaxes(res_g.gamma, 2, 3))) < 1e-8

    a_ff, b_ff, g_ff = _ff_alpha_derivs(atom, "def2-svp", "hf", axis)
    assert np.max(np.abs(res_g.alpha - a_ff)) < 1e-6
    assert np.max(np.abs(res_g.beta[:, :, axis] - b_ff)) < 1e-5
    assert np.max(np.abs(res_g.gamma[:, :, axis, axis] - g_ff)) < 1e-5


@pytest.mark.parametrize("xc", ["pbe", "b3lyp"])
def test_nlr_beta_gamma_dft_oracle(xc: str) -> None:
    """Verify static pure-DFT and hybrid-DFT alpha, beta, and gamma against PySCF finite-field."""
    mf = dft.RKS(gto.M(atom=HF_ATOM, basis="def2-svp"), xc=xc)
    mf.grid_level = 5
    mf.conv_tol = 1e-12
    res_g = nlr.hyperpolar_gamma(mf)
    a_ff, b_ff, g_ff = _ff_alpha_derivs(HF_ATOM, "def2-svp", xc, 2)

    assert np.max(np.abs(res_g.alpha - a_ff)) < 1e-5
    assert np.max(np.abs(res_g.beta[:, :, 2] - b_ff)) < 5e-4
    assert np.max(np.abs(res_g.gamma[:, :, 2, 2] - g_ff)) < 5e-3
    assert np.isfinite(res_g.gamma_iso)


@pytest.mark.parametrize("xc", ["hf", "b3lyp"])
def test_nlr_shg_eope_dispersion(xc: str) -> None:
    """Verify SHG and EOPE static limits, index symmetry, and physical frequency dispersion."""
    mol = gto.M(atom=H2O_ATOM, basis="def2-svp")
    mf = scf.RHF(mol) if xc == "hf" else dft.RKS(mol, xc=xc)
    drv = nlr.NLR(mf)
    b0 = drv.beta(0.0, 0.0)
    b_shg_tiny = drv.shg(1e-5)
    b_eope_tiny = drv.eope(1e-5)
    b_shg = drv.shg(0.05)
    b_eope = drv.eope(0.05)

    assert np.max(np.abs(b_shg_tiny.beta - b0.beta)) < 1e-6
    assert np.max(np.abs(b_eope_tiny.beta - b0.beta)) < 1e-6
    assert np.max(np.abs(b_shg.beta - np.swapaxes(b_shg.beta, 1, 2))) < 1e-12
    assert np.max(np.abs(b0.beta - np.swapaxes(b0.beta, 0, 1))) < 1e-8
    assert np.max(np.abs(b_shg.beta - b0.beta)) > 1e-2
    assert np.max(np.abs(b_eope.beta - b0.beta)) > 1e-3
    assert b_shg.beta_tot > 0.0


@pytest.mark.parametrize(
    ("atom", "basis", "xc", "perm_tol"),
    [
        (HF_ATOM, "sto-3g", "hf", 1e-10),
        (HF_ATOM, "sto-3g", "pbe", 1e-10),
        (H2O_ATOM, "def2-svp", "hf", 1e-10),
        (H2O_ATOM, "def2-svp", "pbe", 1e-8),
    ],
)
def test_nlr_beta_mixed_sign_sym(
    atom: str, basis: str, xc: str, perm_tol: float
) -> None:
    """Verify optical rectification and DFG mixed-sign frequency permutation symmetries."""
    mol = gto.M(atom=atom, basis=basis)
    mf = scf.RHF(mol) if xc == "hf" else dft.RKS(mol, xc=xc)
    mf.conv_tol = 1e-12
    drv = nlr.NLR(mf)
    w = 0.05
    b_or = drv.beta(w, -w).beta
    b_eope = drv.eope(w).beta
    assert np.max(np.abs(b_or - np.swapaxes(b_eope, 0, 2))) < perm_tol

    b_dfg = drv.beta(0.04, -0.02).beta
    b_neg = drv.beta(-0.04, 0.02).beta
    b_sw12 = drv.beta(-0.02, 0.04).beta
    b_sw01 = drv.beta(-0.02, -0.02).beta
    assert np.max(np.abs(b_dfg - b_neg)) < perm_tol
    assert np.max(np.abs(b_dfg - np.swapaxes(b_sw12, 1, 2))) < perm_tol
    assert np.max(np.abs(b_dfg - np.swapaxes(b_sw01, 0, 1))) < perm_tol


@pytest.mark.parametrize(
    ("xc", "alpha_tol", "beta_tol", "gamma_tol"),
    [
        ("tpss", 1e-5, 1e-4, 1e-3),
        ("r2scan", 1e-3, 2e-3, 5e-1),
    ],
)
def test_nlr_beta_gamma_mgga_oracle(
    xc: str, alpha_tol: float, beta_tol: float, gamma_tol: float
) -> None:
    """Verify static meta-GGA alpha, beta, and gamma against PySCF finite-field."""
    mf = dft.RKS(gto.M(atom=HF_ATOM, basis="sto-3g"), xc=xc)
    mf.grid_level = 5
    mf.conv_tol = 1e-12
    res_g = nlr.hyperpolar_gamma(mf)
    res_b = nlr.hyperpolar_beta(mf, 0.0, 0.0)
    a_ff, b_ff, g_ff = _ff_alpha_derivs(HF_ATOM, "sto-3g", xc, 2)

    assert np.max(np.abs(res_g.beta - res_b.beta)) < 1e-9
    assert np.max(np.abs(res_g.alpha - a_ff)) < alpha_tol
    assert np.max(np.abs(res_g.beta[:, :, 2] - b_ff)) < beta_tol
    assert np.max(np.abs(res_g.gamma[:, :, 2, 2] - g_ff)) < gamma_tol
    assert np.isfinite(res_g.gamma_iso)


def test_nlr_ord_achiral_chiral_gauge() -> None:
    """Verify ORD achiral vanishing, enantiomer sign flip, and MVG gauge-origin invariance."""
    ord_h2 = nlr.optical_rotation(scf.RHF(gto.M(atom=H2_ATOM, basis="def2-svp")), 0.05)
    assert np.max(np.abs(ord_h2.g_prime)) < 1e-10
    assert abs(ord_h2.beta_opt) < 1e-10

    ord_h2o = nlr.optical_rotation(
        scf.RHF(gto.M(atom=H2O_ATOM, basis="def2-svp")), 0.05
    )
    assert abs(ord_h2o.beta_opt) < 1e-10
    assert abs(ord_h2o.specific_rotation) < 1e-10

    for xc in ("hf", "pbe"):
        mol_r = gto.M(atom=H2O2_R_ATOM, basis="def2-svp")
        mol_s = gto.M(atom=H2O2_S_ATOM, basis="def2-svp")
        mf_r = scf.RHF(mol_r) if xc == "hf" else dft.RKS(mol_r, xc=xc)
        mf_s = scf.RHF(mol_s) if xc == "hf" else dft.RKS(mol_s, xc=xc)
        ord_r = nlr.optical_rotation(mf_r, 0.05)
        ord_s = nlr.optical_rotation(mf_s, 0.05)

        assert abs(ord_r.beta_opt) > 1e-4
        assert abs(ord_r.beta_opt + ord_s.beta_opt) < 1e-9
        assert abs(ord_r.specific_rotation + ord_s.specific_rotation) < 1e-6

    mf_r = scf.RHF(gto.M(atom=H2O2_R_ATOM, basis="def2-svp"))
    ord_ref = nlr.optical_rotation(mf_r, 0.05, gauge="modvel")
    cfg_orig = nlr.NLRConfig(origin=(10.0, -7.5, 4.2), gauge="modvel")
    ord_orig = nlr.optical_rotation(mf_r, 0.05, cfg=cfg_orig)
    assert abs(ord_ref.beta_opt - ord_orig.beta_opt) < 1e-8

    mf_shift = scf.RHF(gto.M(atom=H2O2_R_SHIFT, basis="def2-svp"))
    ord_trans = nlr.optical_rotation(mf_shift, 0.05, gauge="modvel")
    assert np.max(np.abs(ord_ref.g_prime - ord_trans.g_prime)) < 1e-8
    assert abs(ord_ref.beta_opt - ord_trans.beta_opt) < 1e-8

    ord_len = nlr.optical_rotation(mf_r, 0.05, gauge="len")
    ord_vel = nlr.optical_rotation(mf_r, 0.05, gauge="vel")
    ord_damp = nlr.optical_rotation(
        mf_r, 0.05, cfg=nlr.NLRConfig(damping=0.01, gauge="modvel")
    )
    assert np.all(np.isfinite(ord_len.g_prime))
    assert np.all(np.isfinite(ord_vel.g_prime))
    assert np.all(np.isfinite(ord_damp.g_prime))


@pytest.mark.parametrize("xc", ["hf", "b3lyp"])
def test_nlr_ecd_tpa_mcd(xc: str) -> None:
    """Verify ECD enantiomer sign flip, TPA symmetry and cross-sections, and MCD Faraday B-terms."""
    mol_r = gto.M(atom=H2O2_R_ATOM, basis="def2-svp")
    mol_s = gto.M(atom=H2O2_S_ATOM, basis="def2-svp")
    mf_r = scf.RHF(mol_r) if xc == "hf" else dft.RKS(mol_r, xc=xc)
    mf_s = scf.RHF(mol_s) if xc == "hf" else dft.RKS(mol_s, xc=xc)

    sp_r = nlr.tpa_cd(mf_r, n_states=4)
    sp_s = nlr.tpa_cd(mf_s, n_states=4)

    assert sp_r.n_states == 4
    assert np.all(sp_r.exc_e > 0.0)
    assert np.max(np.abs(sp_r.exc_e - sp_s.exc_e)) < 1e-8
    assert np.max(np.abs(sp_r.rot_len + sp_s.rot_len)) < 1e-9
    assert np.max(np.abs(sp_r.rot_vel + sp_s.rot_vel)) < 1e-9
    assert np.max(np.abs(sp_r.rot_len)) > 1e-4

    assert np.max(np.abs(sp_r.tpa_tensor - np.swapaxes(sp_r.tpa_tensor, 1, 2))) < 1e-12
    assert np.all(sp_r.tpa_lin > 0.0)
    assert np.all(sp_r.tpa_circ > 0.0)
    for idx in range(sp_r.n_states):
        smat = sp_r.tpa_tensor[idx]
        tr_s = float(np.trace(smat))
        s2 = float(np.sum(smat * smat))
        assert sp_r.tpa_lin[idx] == pytest.approx(
            (tr_s * tr_s + 2.0 * s2) / 15.0, abs=1e-12
        )
        assert sp_r.tpa_circ[idx] == pytest.approx(
            (3.0 * s2 - tr_s * tr_s) / 15.0, abs=1e-12
        )

    assert np.all(np.isfinite(sp_r.mcd_b))
    assert np.max(np.abs(sp_r.mcd_b)) > 1e-3
    assert np.max(np.abs(sp_r.mcd_b - sp_s.mcd_b)) < (1e-8 if xc == "hf" else 1e-6)


def test_nlr_ecd_sum_rule() -> None:
    """Verify full-manifold ECD rotatory strength sum-rule consistency on chiral H2O2/sto-3g."""
    mf = scf.RHF(gto.M(atom=H2O2_R_ATOM, basis="sto-3g"))
    sp = nlr.tpa_cd(mf, n_states=30)
    assert sp.n_states == 27
    assert abs(float(np.sum(sp.rot_len))) < 5e-3 * float(np.sum(np.abs(sp.rot_len)))


def test_nlr_validation() -> None:
    """Verify clean validation errors for invalid frequency, gauge, and open-shell inputs."""
    mf = scf.RHF(gto.M(atom=HF_ATOM, basis="sto-3g"))
    with pytest.raises(GDFTValidationError):
        nlr.optical_rotation(mf, 0.0)
    with pytest.raises(GDFTValidationError):
        nlr.optical_rotation(mf, 0.05, gauge="invalid")
    mf_open = scf.UHF(gto.M(atom="H 0 0 0", basis="sto-3g", spin=1))
    with pytest.raises(GDFTValidationError):
        nlr.hyperpolar_beta(mf_open)


@pytest.mark.parametrize("xc", ["hf", "pbe"])
def test_nlr_seq_calls(xc: str) -> None:
    """Verify sequential beta, gamma, shg, and fresh SCF calls share clean process state."""
    mol = gto.M(atom=H2O2_R_ATOM, basis="6-31g")
    mf = scf.RHF(mol) if xc == "hf" else dft.RKS(mol, xc=xc)
    e_before = mf.kernel()
    drv = nlr.NLR(mf)
    b0 = drv.beta(0.0, 0.0)
    g = drv.gamma()
    s = drv.shg(0.04282)
    mol_after = gto.M(atom=H2O2_R_ATOM, basis="6-31g")
    e_after = (scf.RHF(mol_after) if xc == "hf" else dft.RKS(mol_after, xc=xc)).kernel()

    assert np.all(np.isfinite(b0.beta))
    assert np.all(np.isfinite(g.gamma))
    assert np.all(np.isfinite(s.beta))
    assert np.max(np.abs(g.beta - b0.beta)) < 1e-8
    assert abs(e_after - e_before) < 1e-10
    assert b0.beta_tot > 0.0
    assert s.beta_tot > 0.0
    assert g.gamma_iso > 0.0


def test_nlr_alaninol_pbe() -> None:
    """Verify PBE gamma and SHG execute cleanly on 14-atom chiral S-alaninol."""
    alaninol = (
        "C  0.000  0.000  0.000; "
        "C  1.520  0.000  0.000; "
        "C -0.510  1.430  0.000; "
        "N -0.520 -0.710  1.170; "
        "O  2.010  1.330  0.140; "
        "H -0.360 -0.510 -0.890; "
        "H  1.890 -0.580  0.840; "
        "H  1.880 -0.450 -0.920; "
        "H -0.180  1.950 -0.900; "
        "H -1.600  1.430  0.030; "
        "H -0.150  1.980  0.870; "
        "H -0.200 -1.670  1.150; "
        "H -1.530 -0.710  1.160; "
        "H  2.970  1.300  0.120"
    )
    mol = gto.M(atom=alaninol, basis="sto-3g")
    drv = nlr.NLR(dft.RKS(mol, xc="pbe"))
    g = drv.gamma()
    s = drv.shg(0.04282)

    assert np.all(np.isfinite(g.gamma))
    assert np.all(np.isfinite(s.beta))
    assert g.gamma_iso > 0.0
    assert s.beta_tot > 0.0
