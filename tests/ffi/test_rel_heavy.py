"""Heavy-element 4c-DCB spin-orbit splitting and picture-change-error-free X2C property tests."""

from __future__ import annotations

import gdft
import numpy as np
import pytest
import scipy.linalg as la
from gdft._intor import eval_intor
from gdft._units import HARTREE_EV, SPEED_LIGHT_AU
from gdft.x2c import (
    _eval_spinor_1e,
    dcb_scf,
    dcb_scf_cint,
    epr_hyperfine,
    x2c_decouple,
    x2c_pce_transform,
    x2c_spinor_decouple,
    x2c_spinor_pce_transform,
)
from pyscf import gto, scf

HA_TO_EV = HARTREE_EV
C_LIGHT = SPEED_LIGHT_AU


def test_dcb_hbr_so() -> None:
    """Verify 4c-DCB (DC, DCG, DCB) energy parity (< 1e-6 Ha) and Br 2p/3p/3d spin-orbit splittings vs PySCF."""
    atom = "H 0 0 0; Br 0 0 1.414"
    pm = gto.M(atom=atom, basis="sto-3g", verbose=0)
    gm = gdft.M(atom=atom, basis="sto-3g")

    for with_gaunt, with_breit in ((False, False), (True, False), (False, True)):
        pmf = scf.DHF(pm)
        pmf.with_gaunt = with_gaunt
        pmf.with_breit = with_breit
        pmf.conv_tol = 1e-10
        pmf.max_cycle = 80
        pmf.kernel()

        res = dcb_scf(
            gm,
            with_gaunt=with_gaunt,
            with_breit=with_breit,
            conv_tol=1e-10,
            max_cycle=80,
        )
        assert res["converged"]
        assert abs(res["e_tot"] - pmf.e_tot) < 1e-6

        n2c = res["n2c"]
        occ_g = res["mo_energy"][n2c : n2c + pm.nelectron]
        occ_p = pmf.mo_energy[n2c : n2c + pm.nelectron]
        assert np.max(np.abs(occ_g - occ_p)) < 1e-5
        # Kramers time-reversal degeneracy: every occupied doublet pair (2k, 2k+1) is degenerate.
        assert np.max(np.abs(occ_g[0::2] - occ_g[1::2])) < 1e-8

        if not with_gaunt and not with_breit:
            # Br core spin-orbit splittings: 2p1/2 vs 2p3/2, 3p1/2 vs 3p3/2, 3d3/2 vs 3d5/2.
            so_2p_g = (occ_g[6] - occ_g[4]) * HA_TO_EV
            so_2p_p = (occ_p[6] - occ_p[4]) * HA_TO_EV
            so_3p_g = (occ_g[14] - occ_g[12]) * HA_TO_EV
            so_3p_p = (occ_p[14] - occ_p[12]) * HA_TO_EV
            so_3d_g = (occ_g[22] - occ_g[18]) * HA_TO_EV
            so_3d_p = (occ_p[22] - occ_p[18]) * HA_TO_EV
            assert abs(so_2p_g - so_2p_p) < 1e-5
            assert abs(so_3p_g - so_3p_p) < 1e-5
            assert abs(so_3d_g - so_3d_p) < 1e-5
            assert so_2p_g > 30.0 and so_3p_g > 3.5 and so_3d_g > 0.5


def test_dcb_h2se_hi_agh() -> None:
    """Verify 4c-DCB parity (< 1e-6 Ha) and spin-orbit splittings on H2Se (DC/DCG) and all-electron HI/AgH (DC)."""
    # H2Se DC and DCG via gdft.Mole
    atom_se = "Se 0 0 0; H 0 1.04 1.04; H 0 -1.04 1.04"
    pm_se = gto.M(atom=atom_se, basis="sto-3g", verbose=0)
    gm_se = gdft.M(atom=atom_se, basis="sto-3g")
    for with_gaunt in (False, True):
        pmf = scf.DHF(pm_se)
        pmf.with_gaunt = with_gaunt
        pmf.conv_tol = 1e-10
        pmf.max_cycle = 80
        pmf.kernel()
        res = dcb_scf(gm_se, with_gaunt=with_gaunt, conv_tol=1e-10, max_cycle=80)
        assert res["converged"]
        assert abs(res["e_tot"] - pmf.e_tot) < 1e-6

    # All-electron HI (Z=53) and AgH (Z=47) DC via dcb_scf_cint
    for atom, min_2p_ev, min_3d_ev in (
        ("H 0 0 0; I 0 0 1.609", 180.0, 7.0),
        ("Ag 0 0 0; H 0 0 1.618", 110.0, 3.5),
    ):
        pm = gto.M(atom=atom, basis="sto-3g", verbose=0)
        pmf = scf.DHF(pm)
        pmf.conv_tol = 1e-10
        pmf.max_cycle = 80
        pmf.kernel()

        from pyscf.data import nist as _pyscf_nist

        res = dcb_scf_cint(
            pm._atm,
            pm._bas,
            pm._env,
            pm.nelectron,
            pm.energy_nuc(),
            light_speed=float(_pyscf_nist.LIGHT_SPEED),
            conv_tol=1e-10,
            max_cycle=80,
        )
        assert res["converged"]
        assert abs(res["e_tot"] - pmf.e_tot) < 1e-6
        n2c = res["n2c"]
        occ_g = res["mo_energy"][n2c : n2c + pm.nelectron]
        occ_p = pmf.mo_energy[n2c : n2c + pm.nelectron]
        so_2p_g = (occ_g[6] - occ_g[4]) * HA_TO_EV
        so_2p_p = (occ_p[6] - occ_p[4]) * HA_TO_EV
        so_3d_g = (occ_g[22] - occ_g[18]) * HA_TO_EV
        so_3d_p = (occ_p[22] - occ_p[18]) * HA_TO_EV
        assert abs(so_2p_g - so_2p_p) < 1e-4
        assert abs(so_3d_g - so_3d_p) < 1e-4
        assert so_2p_g > min_2p_ev and so_3d_g > min_3d_ev


@pytest.mark.parametrize(
    ("atom", "basis", "heavy_idx"),
    [
        ("H 0 0 0; F 0 0 0.92", "sto-3g", 1),
        ("H 0 0 0; Br 0 0 1.414", "sto-3g", 1),
        ("H 0 0 0; I 0 0 1.609", "def2-svp", 1),
    ],
)
def test_x2c_spinor_pce_4c(atom: str, basis: str, heavy_idx: int) -> None:
    """Verify PCE-free 2c spinor X2C operators match exact 4c Dirac expectation values (< 1e-6) on HF, HBr, HI."""
    gm = gdft.M(atom=atom, basis=basis)
    dec = x2c_spinor_decouple(gm, light_speed=C_LIGHT)
    x_mat, r_mat, hx, s_m = dec["X"], dec["R"], dec["hcore"], dec["ovlp"]
    n2c = s_m.shape[0]
    ne = gm.nelectron

    # Build reference 4c 1-electron Dirac Hamiltonian and metric.
    t_m = 0.5 * _eval_spinor_1e(gm, "int1e_spsp_spinor")
    v_m = _eval_spinor_1e(gm, "int1e_nuc_spinor")
    w_m = _eval_spinor_1e(gm, "int1e_spnucsp_spinor")
    h4 = np.zeros((2 * n2c, 2 * n2c), dtype=np.complex128)
    s4 = np.zeros((2 * n2c, 2 * n2c), dtype=np.complex128)
    h4[:n2c, :n2c] = v_m
    h4[:n2c, n2c:] = t_m
    h4[n2c:, :n2c] = t_m
    h4[n2c:, n2c:] = w_m / (4.0 * C_LIGHT**2) - t_m
    s4[:n2c, :n2c] = s_m
    s4[n2c:, n2c:] = t_m / (2.0 * C_LIGHT**2)

    ev4, c4 = la.eigh(h4, s4)
    evx, cx = la.eigh(hx, s_m)
    assert np.max(np.abs(evx - ev4[n2c:])) < 1e-8

    dm4 = c4[:, n2c : n2c + ne] @ c4[:, n2c : n2c + ne].conj().T
    dmx = cx[:, :ne] @ cx[:, :ne].conj().T

    # Even electric dipole z operator.
    r_ll = _eval_spinor_1e(gm, "int1e_r_spinor", comp=3)[2]
    r_ss = _eval_spinor_1e(gm, "int1e_sprsp_spinor", comp=3)[2] / (4.0 * C_LIGHT**2)
    o4_dip = np.zeros((2 * n2c, 2 * n2c), dtype=np.complex128)
    o4_dip[:n2c, :n2c] = r_ll
    o4_dip[n2c:, n2c:] = r_ss
    ox_dip = x2c_spinor_pce_transform(
        gm, o_ll=r_ll, o_ss=r_ss, x_mat=x_mat, r_mat=r_mat
    )
    assert abs(np.trace(dm4 @ o4_dip).real - np.trace(dmx @ ox_dip).real) < 1e-6

    # Singular nuclear electrostatic potential 1/r_A at heavy nucleus.
    orig = np.array(gm.atom_coords()[heavy_idx], dtype=np.float64)
    v_ll = _eval_spinor_1e(gm, "int1e_rinv_spinor", rinv_origin=orig)
    v_ss = _eval_spinor_1e(gm, "int1e_sprinvsp_spinor", rinv_origin=orig) / (
        4.0 * C_LIGHT**2
    )
    o4_rinv = np.zeros((2 * n2c, 2 * n2c), dtype=np.complex128)
    o4_rinv[:n2c, :n2c] = v_ll
    o4_rinv[n2c:, n2c:] = v_ss
    ox_rinv = x2c_spinor_pce_transform(
        gm, o_ll=v_ll, o_ss=v_ss, x_mat=x_mat, r_mat=r_mat
    )
    e4_rinv = float(np.trace(dm4 @ o4_rinv).real)
    ex_rinv = float(np.trace(dmx @ ox_rinv).real)
    e_raw_rinv = float(np.trace(dmx @ v_ll).real)
    assert abs(e4_rinv - ex_rinv) < 1e-6
    # Verify picture-change transformation eliminates a genuine > 1e-3 picture-change error.
    assert abs(e4_rinv - e_raw_rinv) > 1e-3

    # Odd magnetic hyperfine operator (sa01sp / (2c)) in LS/SL blocks over lowest Kramers doublet.
    sa_z = _eval_spinor_1e(gm, "int1e_sa01sp_spinor", comp=3, rinv_origin=orig)[2]
    hfc_ls = sa_z / (2.0 * C_LIGHT)
    hfc_sl = hfc_ls.conj().T
    o4_hfc = np.zeros((2 * n2c, 2 * n2c), dtype=np.complex128)
    o4_hfc[:n2c, n2c:] = hfc_ls
    o4_hfc[n2c:, :n2c] = hfc_sl
    ox_hfc = x2c_spinor_pce_transform(
        gm, o_ls=hfc_ls, o_sl=hfc_sl, x_mat=x_mat, r_mat=r_mat
    )
    p4_1s = c4[:, n2c : n2c + 2] @ c4[:, n2c : n2c + 2].conj().T
    px_1s = cx[:, :2] @ cx[:, :2].conj().T
    e4_hfc2 = float(np.real(np.trace(p4_1s @ o4_hfc @ p4_1s @ o4_hfc)))
    ex_hfc2 = float(np.real(np.trace(px_1s @ ox_hfc @ px_1s @ ox_hfc)))
    assert abs(e4_hfc2 - ex_hfc2) < 1e-6


def test_x2c_scalar_pce_hfc() -> None:
    """Verify spin-free X2C PCE transform vs 4c modified Dirac and PCE-free X2C EPR hyperfine on HBr+."""
    gm = gdft.M(atom="H 0 0 0; Br 0 0 1.414", basis="sto-3g")
    dec = x2c_decouple(gm)
    x_mat, r_mat, hx = dec["X"], dec["R"], dec["hcore"]
    ovlp = eval_intor(gm, "int1e_ovlp")
    kin = eval_intor(gm, "int1e_kin")
    nuc = eval_intor(gm, "int1e_nuc")
    pnucp = eval_intor(gm, "int1e_pnucp")
    n = ovlp.shape[0]
    c = SPEED_LIGHT_AU

    # Reference spin-free modified Dirac eigenstates.
    hd = np.zeros((2 * n, 2 * n), dtype=np.float64)
    md = np.zeros((2 * n, 2 * n), dtype=np.float64)
    hd[:n, :n] = nuc
    hd[:n, n:] = kin
    hd[n:, :n] = kin
    hd[n:, n:] = pnucp / (4.0 * c**2) - kin
    md[:n, :n] = ovlp
    md[n:, n:] = kin / (2.0 * c**2)
    ev4, c4 = la.eigh(hd, md)
    evx, cx = la.eigh(hx, ovlp)
    assert np.max(np.abs(evx - ev4[n:])) < 1e-8

    nocc = gm.nelectron // 2
    dm4 = 2.0 * c4[:, n : n + nocc] @ c4[:, n : n + nocc].T
    dmx = 2.0 * cx[:, :nocc] @ cx[:, :nocc].T
    o4_v = np.zeros((2 * n, 2 * n), dtype=np.float64)
    o4_v[:n, :n] = nuc
    o4_v[n:, n:] = pnucp / (4.0 * c**2)
    ox_v = x2c_pce_transform(
        gm, o_ll=nuc, o_ss=pnucp / (4.0 * c**2), x_mat=x_mat, r_mat=r_mat
    )
    assert abs(np.trace(dm4 @ o4_v) - np.trace(dmx @ ox_v)) < 1e-8

    # PCE-free X2C EPR hyperfine on open-shell HBr+ radical cation (rotational invariance + relativistic shift).
    hbr1 = gdft.M(atom="H 0 0 0; Br 0 0 1.414", basis="def2-svp", charge=1, spin=1)
    hbr2 = gdft.M(atom="H 0 0 0; Br 0 1.414 0", basis="def2-svp", charge=1, spin=1)
    h_nr = epr_hyperfine(hbr1, x2c=False)
    h_x1 = epr_hyperfine(hbr1, x2c=True)
    h_x2 = epr_hyperfine(hbr2, x2c=True)
    assert np.max(np.abs(h_x1["a_iso_mhz"] - h_x2["a_iso_mhz"])) < 1e-6
    assert np.max(np.abs(h_x1["a_princ_mhz"] - h_x2["a_princ_mhz"])) < 1e-6
    for ia in range(2):
        assert abs(np.trace(h_x1["a_dip_mhz"][ia])) < 1e-10
    # Heavy Br nucleus exhibits a substantial relativistic picture-change shift in A_iso.
    assert abs(h_x1["a_iso_mhz"][1] - h_nr["a_iso_mhz"][1]) > 100.0
