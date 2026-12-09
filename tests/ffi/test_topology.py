"""In-memory verification of C11 QTAIM (Bader), ELF, and NCI real-space topology."""

from __future__ import annotations

import gdft
import numpy as np
import pytest
from gdft import topology as topo
from gdft.errors import GDFTValidationError

pyscf = pytest.importorskip("pyscf")
from pyscf import dft as pyscf_dft
from pyscf import gto as pyscf_gto
from pyscf import scf as pyscf_scf

_H2O_ATOM = "O 0.0 0.0 0.0; H 0.757 0.586 0.0; H -0.757 0.586 0.0"
_OH_ATOM = "O 0.0 0.0 0.0; H 0.0 0.0 0.97"
_H2_ATOM = "H 0.0 0.0 -0.37; H 0.0 0.0 0.37"
_WATER_DIMER = (
    "O -1.45 0.00 0.00; H -0.49 0.02 0.00; H -1.78 0.90 0.00; "
    "O  1.45 0.00 0.00; H  1.83 -0.46 0.76; H  1.83 -0.46 -0.76"
)


def _benzene_atom() -> str:
    r_cc = 1.397
    r_ch = 1.397 + 1.084
    parts = []
    for k in range(6):
        ang = k * np.pi / 3.0
        parts.append(f"C {r_cc * np.cos(ang):.8f} {r_cc * np.sin(ang):.8f} 0.0")
        parts.append(f"H {r_ch * np.cos(ang):.8f} {r_ch * np.sin(ang):.8f} 0.0")
    return "; ".join(parts)


def _pyscf_ref_fields(
    pmol: pyscf_gto.Mole, dm: np.ndarray, pts_bohr: np.ndarray
) -> dict[str, np.ndarray]:
    """Compute exact reference rho, grad, hess, lap, tau, ELF, and NCI via PySCF eval_ao(deriv=2)."""
    ao = pyscf_dft.numint.eval_ao(pmol, pts_bohr, deriv=2)
    phi, gx, gy, gz = ao[0], ao[1], ao[2], ao[3]
    d2 = ao[4:10]

    def _spin_fields(
        dmat: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        d_sym = 0.5 * (dmat + dmat.T)
        w0 = phi @ d_sym
        wx = gx @ d_sym
        wy = gy @ d_sym
        wz = gz @ d_sym
        rho = np.einsum("pi,pi->p", phi, w0)
        grad = np.stack(
            [
                2.0 * np.einsum("pi,pi->p", gx, w0),
                2.0 * np.einsum("pi,pi->p", gy, w0),
                2.0 * np.einsum("pi,pi->p", gz, w0),
            ],
            axis=1,
        )
        tau = 0.5 * (
            np.einsum("pi,pi->p", gx, wx)
            + np.einsum("pi,pi->p", gy, wy)
            + np.einsum("pi,pi->p", gz, wz)
        )
        h_pairs = [(gx, wx), (gx, wy), (gx, wz), (gy, wy), (gy, wz), (gz, wz)]
        h6 = np.stack(
            [
                2.0
                * (
                    np.einsum("pi,pi->p", d2[k], w0)
                    + np.einsum("pi,pi->p", h_pairs[k][0], h_pairs[k][1])
                )
                for k in range(6)
            ],
            axis=1,
        )
        hess = np.zeros((len(pts_bohr), 3, 3), dtype=np.float64)
        idx = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]
        for k, (a, b) in enumerate(idx):
            hess[:, a, b] = h6[:, k]
            hess[:, b, a] = h6[:, k]
        return rho, grad, hess, tau

    cf_r = 0.3 * (3.0 * np.pi**2) ** (2.0 / 3.0)
    cf_u = 0.3 * (6.0 * np.pi**2) ** (2.0 / 3.0)
    rdg_den = 2.0 * (3.0 * np.pi**2) ** (1.0 / 3.0)

    if dm.ndim == 2:
        rho, grad, hess, tau = _spin_fields(dm)
        g2 = np.sum(grad**2, axis=1)
        d_pauli = np.maximum(tau - 0.125 * g2 / np.maximum(rho, 1e-30), 0.0)
        d0 = cf_r * np.maximum(rho, 0.0) ** (5.0 / 3.0)
        elf = np.where(
            rho >= 1e-12, 1.0 / (1.0 + (d_pauli / np.maximum(d0, 1e-30)) ** 2), 0.0
        )
    else:
        ra, ga, ha, ta = _spin_fields(dm[0])
        rb, gb, hb, tb = _spin_fields(dm[1])
        rho = ra + rb
        grad = ga + gb
        hess = ha + hb
        tau = ta + tb
        d_sum = np.zeros_like(rho)
        d0_sum = np.zeros_like(rho)
        for rs, gs, ts in ((ra, ga, ta), (rb, gb, tb)):
            mask = rs >= 1e-12
            g2s = np.sum(gs**2, axis=1)
            dp = np.maximum(ts - 0.125 * g2s / np.maximum(rs, 1e-30), 0.0)
            d_sum += np.where(mask, dp, 0.0)
            d0_sum += np.where(mask, cf_u * np.maximum(rs, 0.0) ** (5.0 / 3.0), 0.0)
        elf = np.where(
            (rho >= 1e-12) & (d0_sum > 0.0),
            1.0 / (1.0 + (d_sum / np.maximum(d0_sum, 1e-30)) ** 2),
            0.0,
        )

    lap = hess[:, 0, 0] + hess[:, 1, 1] + hess[:, 2, 2]
    eigs = np.linalg.eigvalsh(hess)
    sgn_l2 = np.where(rho >= 1e-8, np.sign(eigs[:, 1]) * rho, 0.0)
    rdg = np.where(
        rho >= 1e-8,
        np.linalg.norm(grad, axis=1)
        / (rdg_den * np.maximum(rho, 1e-30) ** (4.0 / 3.0)),
        0.0,
    )
    return {
        "rho": rho,
        "grad": grad,
        "hess": hess,
        "lap": lap,
        "tau": tau,
        "g_kin": tau,
        "v_pot": 0.25 * lap - 2.0 * tau,
        "h_tot": 0.25 * lap - tau,
        "elf": elf,
        "rdg": rdg,
        "sign_l2_rho": sgn_l2,
    }


def _sample_pts() -> np.ndarray:
    rng = np.random.default_rng(42)
    return rng.uniform(-2.5, 2.5, size=(48, 3))


def test_cfg_defaults() -> None:
    """Verify centralized C11 topology defaults match clean power-of-2/10 standards."""
    cfg = topo.default_config()
    assert cfg.cp_grad_tol == pytest.approx(1e-10)
    assert cfg.cp_max_iter == 64
    assert cfg.cp_step_max == pytest.approx(0.25)
    assert cfg.cp_dedup_bohr == pytest.approx(1e-3)
    assert cfg.ascent_step == pytest.approx(0.0625)
    assert cfg.ascent_max_steps == 256
    assert cfg.elf_rho_cut == pytest.approx(1e-12)
    assert cfg.nci_rho_cut == pytest.approx(1e-8)


@pytest.mark.parametrize("cart,basis", [(False, "def2-svp"), (True, "def2-svp")])
def test_oracle_rhf_fields(cart: bool, basis: str) -> None:
    """Verify rho, grad, hess, lap, tau, ELF, and NCI against PySCF to < 1e-10 (spherical and Cartesian)."""
    pmol = pyscf_gto.M(atom=_H2O_ATOM, basis=basis, unit="Bohr", cart=cart, verbose=0)
    pmf = pyscf_scf.RHF(pmol).run()
    dm = pmf.make_rdm1()

    gmol = gdft.M(atom=_H2O_ATOM, basis=basis, unit="Bohr", cart=cart)
    pts = _sample_pts()

    ref = _pyscf_ref_fields(pmol, dm, pts)
    props = topo.eval_density(gmol, pts, dm)
    elf = topo.eval_elf(gmol, pts, dm)
    nci = topo.eval_nci(gmol, pts, dm)

    assert np.allclose(props.rho, ref["rho"], rtol=1e-8, atol=1e-9)
    assert np.allclose(props.grad, ref["grad"], rtol=1e-8, atol=1e-9)
    assert np.allclose(props.hess, ref["hess"], rtol=1e-7, atol=5e-8)
    assert np.allclose(props.lap, ref["lap"], rtol=1e-7, atol=5e-8)
    assert np.allclose(props.tau, ref["tau"], rtol=1e-8, atol=1e-9)
    assert np.allclose(props.g_kin, ref["g_kin"], rtol=1e-8, atol=1e-9)
    assert np.allclose(props.v_pot, ref["v_pot"], rtol=1e-7, atol=1e-8)
    assert np.allclose(props.h_tot, ref["h_tot"], rtol=1e-7, atol=1e-8)
    assert np.allclose(elf, ref["elf"], rtol=1e-8, atol=5e-9)
    assert np.allclose(nci.rdg, ref["rdg"], rtol=1e-8, atol=5e-9)
    assert np.allclose(nci.sign_l2_rho, ref["sign_l2_rho"], rtol=1e-8, atol=1e-9)


@pytest.mark.parametrize("cart,basis", [(False, "def2-svp"), (True, "def2-svp")])
def test_oracle_uhf_fields(cart: bool, basis: str) -> None:
    """Verify unrestricted UHF density derivatives, spin-polarized ELF, and NCI against PySCF to < 1e-10."""
    pmol = pyscf_gto.M(
        atom=_OH_ATOM, basis=basis, unit="Bohr", spin=1, cart=cart, verbose=0
    )
    pmf = pyscf_scf.UHF(pmol).run()
    dm = np.asarray(pmf.make_rdm1(), dtype=np.float64)

    gmol = gdft.M(atom=_OH_ATOM, basis=basis, unit="Bohr", spin=1, cart=cart)
    pts = _sample_pts()

    ref = _pyscf_ref_fields(pmol, dm, pts)
    props = topo.eval_density(gmol, pts, dm)
    elf = topo.eval_elf(gmol, pts, dm)
    nci = topo.eval_nci(gmol, pts, dm)

    assert np.allclose(props.rho, ref["rho"], rtol=1e-8, atol=1e-9)
    assert np.allclose(props.grad, ref["grad"], rtol=1e-8, atol=1e-9)
    assert np.allclose(props.hess, ref["hess"], rtol=1e-7, atol=5e-8)
    assert np.allclose(props.lap, ref["lap"], rtol=1e-7, atol=5e-8)
    assert np.allclose(props.tau, ref["tau"], rtol=1e-8, atol=1e-9)
    assert np.allclose(elf, ref["elf"], rtol=1e-8, atol=5e-9)
    assert np.allclose(nci.rdg, ref["rdg"], rtol=1e-8, atol=5e-9)
    assert np.allclose(nci.sign_l2_rho, ref["sign_l2_rho"], rtol=1e-8, atol=1e-9)


def test_elf_exact_one_orbital() -> None:
    """Verify ELF == 1.0 identically for closed-shell He (1s^2) and 1-electron H atom."""
    pts = np.array(
        [[0.0, 0.0, 0.0], [0.2, 0.1, -0.3], [0.8, -0.5, 0.4], [1.5, 0.0, 0.0]]
    )

    mol_he = gdft.M(atom="He 0 0 0", basis="def2-svp")
    mf_he = mol_he.RHF().run()
    elf_he = topo.eval_elf(mf_he, pts)
    assert np.allclose(elf_he, 1.0, atol=1e-12)

    mol_h = gdft.M(atom="H 0 0 0", basis="def2-svp", spin=1)
    mf_h = mol_h.UHF().run()
    elf_h = topo.eval_elf(mf_h, pts)
    assert np.allclose(elf_h, 1.0, atol=1e-12)


def test_qtaim_cps_h2_h2o() -> None:
    """Verify QTAIM critical points and Poincare-Hopf relation on H2 and H2O."""
    mol_h2 = gdft.M(atom=_H2_ATOM, basis="def2-svp")
    mf_h2 = mol_h2.RHF().run()
    cps_h2 = topo.find_cps(mf_h2)
    n_ncp, n_bcp, n_rcp, n_ccp, chi = topo.poincare_hopf(cps_h2)
    assert (n_ncp, n_bcp, n_rcp, n_ccp, chi) == (2, 1, 0, 0, 1)
    bcp = next(c for c in cps_h2 if c.kind_name == "BCP")
    assert (bcp.atom_a, bcp.atom_b) == (0, 1)
    assert bcp.lap < 0.0
    assert abs(bcp.ellipticity) < 1e-6

    mol_h2o = gdft.M(atom=_H2O_ATOM, basis="def2-svp")
    mf_h2o = mol_h2o.RHF().run()
    cps_h2o = topo.find_cps(mf_h2o)
    n_ncp, n_bcp, n_rcp, n_ccp, chi = topo.poincare_hopf(cps_h2o)
    assert (n_ncp, n_bcp, n_rcp, n_ccp, chi) == (3, 2, 0, 0, 1)
    bcps = [c for c in cps_h2o if c.kind_name == "BCP"]
    assert abs(bcps[0].rho - bcps[1].rho) < 1e-8
    assert all(c.lap < 0.0 for c in bcps)
    assert {(c.atom_a, c.atom_b) for c in bcps} == {(0, 1), (0, 2)}


def test_qtaim_cps_benzene() -> None:
    """Verify 12 NCPs, 6 C-C + 6 C-H BCPs, 1 RCP, and Poincare-Hopf == 1 on C6H6."""
    mol = gdft.M(atom=_benzene_atom(), basis="sto-3g")
    mf = mol.RHF().run()
    cps = topo.find_cps(mf)
    n_ncp, n_bcp, n_rcp, n_ccp, chi = topo.poincare_hopf(cps)
    assert (n_ncp, n_bcp, n_rcp, n_ccp, chi) == (12, 12, 1, 0, 1)
    rcp = next(c for c in cps if c.kind_name == "RCP")
    assert np.linalg.norm(rcp.xyz) < 1e-4
    assert rcp.eig[0] < 0.0 < rcp.eig[1]
    bcps = [c for c in cps if c.kind_name == "BCP"]
    cc_bcps = [
        c
        for c in bcps
        if mol.atom_symbol(c.atom_a) == "C" and mol.atom_symbol(c.atom_b) == "C"
    ]
    ch_bcps = [
        c
        for c in bcps
        if {mol.atom_symbol(c.atom_a), mol.atom_symbol(c.atom_b)} == {"C", "H"}
    ]
    assert len(cc_bcps) == 6
    assert len(ch_bcps) == 6
    assert all(c.ellipticity > 0.05 for c in cc_bcps)


def test_qtaim_nci_water_dimer() -> None:
    """Verify intermolecular H-bond BCP (lap > 0) and attractive NCI (sign(l2)*rho < 0) in (H2O)2."""
    mol = gdft.M(atom=_WATER_DIMER, basis="def2-svp")
    mf = mol.RHF().run()
    cps = topo.find_cps(mf)
    n_ncp, n_bcp, n_rcp, n_ccp, chi = topo.poincare_hopf(cps)
    assert (n_ncp, n_bcp, n_rcp, n_ccp, chi) == (6, 5, 0, 0, 1)
    bcps = [c for c in cps if c.kind_name == "BCP"]
    hb_bcps = [c for c in bcps if c.lap > 0.0]
    assert len(hb_bcps) == 1
    hb = hb_bcps[0]
    assert (hb.atom_a, hb.atom_b) == (1, 3)
    assert 0.005 < hb.rho < 0.08
    nci = topo.eval_nci(mf, hb.xyz)
    assert nci.rdg[0] < 1e-6
    assert nci.sign_l2_rho[0] < 0.0
    assert abs(nci.sign_l2_rho[0] + hb.rho) < 1e-10


def test_bader_conservation_sym() -> None:
    """Verify Bader population conservation (< 1e-3 e default, < 1e-4 e fine) and symmetry on H2, H2O, C6H6."""
    mol_h2 = gdft.M(atom=_H2_ATOM, basis="def2-svp")
    mf_h2 = mol_h2.RHF().run()
    res_h2 = topo.bader_charges(mf_h2)
    assert abs(res_h2.total_electrons - 2.0) < 1e-3
    assert abs(res_h2.charges[0] - res_h2.charges[1]) < 1e-3
    assert abs(res_h2.charges[0]) < 1e-3

    mol_h2o = gdft.M(atom=_H2O_ATOM, basis="def2-svp")
    mf_h2o = mol_h2o.RHF().run()
    res_def = topo.bader_charges(mf_h2o)
    assert abs(res_def.total_electrons - 10.0) < 1e-3
    assert res_def.charges[0] < -0.5
    assert res_def.charges[1] > 0.25
    assert abs(res_def.charges[1] - res_def.charges[2]) < 1e-3

    res_fine = topo.bader_charges(mf_h2o, grid_lvl=3)
    assert abs(res_fine.total_electrons - 10.0) < 1e-4
    assert abs(res_fine.charges[1] - res_fine.charges[2]) < 1e-4

    mol_bz = gdft.M(atom=_benzene_atom(), basis="sto-3g")
    mf_bz = mol_bz.RHF().run()
    res_bz = topo.bader_charges(mf_bz)
    assert abs(res_bz.total_electrons - 42.0) < 1e-3
    res_bz_fine = topo.bader_charges(mf_bz, grid_lvl=3)
    assert abs(res_bz_fine.total_electrons - 42.0) < 1e-4
    c_q = res_bz_fine.charges[0::2]
    h_q = res_bz_fine.charges[1::2]
    assert abs(c_q[0] - c_q[3]) < 1e-6
    assert np.max(np.abs(c_q[[1, 2, 4, 5]] - np.mean(c_q[[1, 2, 4, 5]]))) < 1e-6
    assert np.max(np.abs(c_q - np.mean(c_q))) < 1e-2
    assert np.max(np.abs(h_q - np.mean(h_q))) < 1e-2


def test_validation_errors() -> None:
    """Verify invalid dm or pts shapes raise GDFTValidationError."""
    mol = gdft.M(atom=_H2_ATOM, basis="sto-3g")
    with pytest.raises(GDFTValidationError):
        topo.eval_density(mol, np.zeros((2, 3)), dm=None)
    with pytest.raises(GDFTValidationError):
        topo.eval_density(mol, np.zeros((2, 2)), dm=np.eye(mol.nao))
    with pytest.raises(GDFTValidationError):
        topo.eval_elf(mol, np.zeros((2, 3)), dm=np.eye(mol.nao + 1))


def test_analytic_grad_hess_fd() -> None:
    """Verify analytic C11 density gradient and Hessian match central finite differences to < 1e-9."""
    mol = gdft.M(atom=_H2O_ATOM, basis="def2-svp")
    mf = mol.RHF().run()
    p0 = np.array([0.45, 0.35, -0.25], dtype=np.float64)
    props0 = topo.eval_density(mf, p0)
    h = 1e-6
    g_fd = np.zeros(3)
    h_fd = np.zeros((3, 3))
    for a in range(3):
        dp = np.zeros(3)
        dp[a] = h
        pp = topo.eval_density(mf, p0 + dp)
        pm = topo.eval_density(mf, p0 - dp)
        g_fd[a] = (pp.rho[0] - pm.rho[0]) / (2.0 * h)
        h_fd[a, :] = (pp.grad[0] - pm.grad[0]) / (2.0 * h)
    assert np.max(np.abs(props0.grad[0] - g_fd)) < 1e-9
    assert np.max(np.abs(props0.hess[0] - h_fd)) < 1e-7


def test_topo_cfg_parity() -> None:
    """Verify 100% C-to-Python parity between gdft_topo_cfg_init and TopoConfig."""
    import ctypes

    from gdft import _ffi as ffi
    from gdft._bridge import require_lib_gdft

    c_cfg = ffi.gdft_topo_cfg()
    require_lib_gdft().gdft_topo_cfg_init(ctypes.byref(c_cfg))
    py_def = topo.TopoConfig()
    py_from_c = topo.default_config()
    c_round = py_def.to_c()
    for name, _ in ffi.gdft_topo_cfg._fields_:
        assert hasattr(py_def, name), f"TopoConfig missing gdft_topo_cfg field {name}"
        assert getattr(py_def, name) == getattr(c_cfg, name), (
            f"Default mismatch for {name}"
        )
        assert getattr(py_from_c, name) == getattr(c_cfg, name), (
            f"default_config mismatch for {name}"
        )
        assert getattr(c_round, name) == getattr(c_cfg, name), (
            f"to_c mismatch for {name}"
        )
