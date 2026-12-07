"""PySCF Python API parity tests covering prop submodules, chaining, pbc.dft/mp, lo.IBO, and COSX."""

from __future__ import annotations

import os

import gdft
import gdft.pbc.dft as pbc_dft
import gdft.pbc.mp as pbc_mp
import gdft.prop.epr as prop_epr
import gdft.prop.magnetizability as prop_mag
import gdft.prop.nmr as prop_nmr
import gdft.prop.polarizability as prop_polar
import gdft.prop.roa as prop_roa
import gdft.prop.vcd as prop_vcd
import numpy as np
from gdft import (
    cc,
    dft,
    geomopt,
    grad,
    hessian,
    lo,
    mcscf,
    mp,
    pbc,
    prop,
    scf,
    solvent,
    tdscf,
    x2c,
)

_H2O_ATOM = "O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587"
_H2_ATOM = "H 0 0 0; H 0 0 0.74"


def _h2o(basis: str = "sto-3g") -> gdft.Mole:
    return gdft.M(atom=_H2O_ATOM, basis=basis)


def _h2(basis: str = "sto-3g") -> gdft.Mole:
    return gdft.M(atom=_H2_ATOM, basis=basis)


def test_prop_submodules_parity() -> None:
    mol = _h2o()
    mf = scf.RHF(mol).run()

    # Submodule imports match top-level classes
    assert prop.nmr is prop_nmr
    assert prop.polarizability is prop_polar
    assert prop.epr is prop_epr
    assert prop.vcd is prop_vcd
    assert prop.roa is prop_roa
    assert prop.magnetizability is prop_mag

    assert prop.nmr.NMR is prop.NMR
    assert prop.nmr.RHF is prop.NMR
    assert prop.nmr.RKS is prop.NMR
    assert prop.nmr.rhf.NMR is prop.NMR
    assert prop.polarizability.Polarizability is prop.Polarizability
    assert prop.polarizability.RHF is prop.Polarizability
    assert prop.epr.EPR is prop.EPR
    assert prop.vcd.VCD is prop.VCD
    assert prop.roa.ROA is prop.ROA
    assert prop.magnetizability.Magnetizability is prop.Magnetizability

    # Real C11 execution via PySCF-style submodule paths
    nmr_obj = prop.nmr.RHF(mf).run()
    assert nmr_obj.nmr_iso is not None
    assert nmr_obj.nmr_iso.shape == (3,)
    assert np.all(np.isfinite(nmr_obj.nmr_iso))

    polar_mat = prop.polarizability.RHF(mf).kernel()
    assert polar_mat.shape == (3, 3)
    assert np.allclose(polar_mat, polar_mat.T, atol=1e-6)

    mag_mat = prop.magnetizability.RHF(mf).kernel()
    assert mag_mat.shape == (3, 3)
    assert np.all(np.isfinite(mag_mat))


def test_method_chaining_mp2_cc_tdscf_mcscf() -> None:
    mol = _h2()
    mf = scf.RHF(mol).run()

    # MP2: positional & list frozen, nuc_grad_method (exact DF-MP2 Z-vector), Hessian, as_scanner, apply
    mp_obj = mf.apply(mp.MP2, 0).run()
    assert mp_obj.converged and mp_obj.e_corr < 0.0
    mp_list = mp.MP2(_h2o().RHF().run(), frozen=[0]).run()
    assert mp_list.frozen == 1 and mp_list.converged

    g_mp = mp_obj.nuc_grad_method()
    de_mp = g_mp.kernel()
    assert de_mp.shape == (2, 3)
    assert np.allclose(de_mp[0] + de_mp[1], 0.0, atol=1e-8)

    # Verify MP2 gradient against finite differences of MP2.as_scanner()
    mp_scan = mp_obj.as_scanner()
    r0 = mol.atom_coords(unit="Bohr")
    dh = 1e-4
    rp, rm = r0.copy(), r0.copy()
    rp[1, 2] += dh
    rm[1, 2] -= dh
    fd_mp = (
        mp_scan(mol.set_geom_(rp, unit="Bohr", inplace=False))
        - mp_scan(mol.set_geom_(rm, unit="Bohr", inplace=False))
    ) / (2.0 * dh)
    assert abs(de_mp[1, 2] - fd_mp) < 1e-5

    assert isinstance(mp_obj.Hessian(), hessian.Hessian)
    assert isinstance(grad.mp2.Gradients(mp_obj), grad.MP2Gradients)

    # CCSD: positional & list frozen, nuc_grad_method, Hessian, as_scanner, apply
    cc_obj = mf.apply(cc.CCSD, 0).run()
    assert cc_obj.converged and cc_obj.e_corr < 0.0
    cc_list = cc.CCSD(_h2o().RHF().run(), frozen=[0])
    assert cc_list.frozen == 1
    assert cc_obj.nuc_grad_method().kernel().shape == (2, 3)
    assert isinstance(cc_obj.Hessian(), hessian.Hessian)
    cc_scan = cc_obj.as_scanner()
    assert abs(cc_scan(mol) - cc_obj.e_tot) < 1e-10

    # TDSCF: TDA / TDDFT / TDHF / CIS chaining + as_scanner + apply + Hessian
    mf_ks = dft.RKS(_h2("6-31g"), xc="pbe").run()
    td_obj = mf_ks.apply(tdscf.TDDFT, nstates=2).run()
    assert td_obj.converged and len(td_obj.e) == 2
    assert td_obj.nuc_grad_method(state=1).kernel().shape == (2, 3)
    assert isinstance(td_obj.Hessian(), hessian.Hessian)
    td_scan = td_obj.as_scanner()
    e_td_scan = td_scan(mf_ks.mol)
    assert np.allclose(e_td_scan, td_obj.e_tot, atol=1e-8)
    assert tdscf.rks.TDDFT is tdscf.TDDFT
    assert tdscf.rhf.TDA is tdscf.TDA

    # MCSCF: CASSCF chaining + as_scanner + apply + Hessian
    cas_obj = mf.apply(mcscf.CASSCF, 2, 2).run()
    assert cas_obj.converged and np.isfinite(cas_obj.e_tot)
    assert cas_obj.nuc_grad_method().kernel().shape == (2, 3)
    assert isinstance(cas_obj.Hessian(), hessian.Hessian)
    cas_scan = cas_obj.as_scanner()
    assert abs(cas_scan(mol) - cas_obj.e_tot) < 1e-8

    # Gradients & Hessian apply / as_scanner
    h_scan = mf.Hessian().as_scanner()
    h_mat = h_scan(mol)
    assert h_mat.shape == (2, 2, 3, 3)


def test_pbc_dft_mp_submodules() -> None:
    cell = pbc.gto.M(atom=_H2_ATOM, a=np.eye(3) * 6.0, basis="sto-3g")
    assert pbc.dft is pbc_dft
    assert pbc.mp is pbc_mp

    # pbc.dft: RKS, UKS, KRKS, KUKS, KS, KKS, Grids
    assert pbc.dft.Grids is dft.Grids
    mf_ks = pbc.dft.KS(cell, xc="pbe").run()
    assert isinstance(mf_ks, pbc.dft.RKS) and mf_ks.converged

    kpts = cell.make_kpts([2, 1, 1])
    kmf_ks = pbc.dft.KKS(cell, xc="pbe", kpts=kpts).run()
    assert isinstance(kmf_ks, pbc.dft.KRKS) and kmf_ks.converged

    # pbc.mp: MP2 and KMP2 wired to C11 gdft_pbc_posthf_run
    mf_hf = pbc.scf.RHF(cell).run()
    mp_gamma = pbc.mp.MP2(mf_hf).run()
    assert mp_gamma.converged and mp_gamma.nk == 1
    assert np.isfinite(mp_gamma.e_hf) and mp_gamma.e_corr < 0.0

    kmf_hf = pbc.scf.KRHF(cell, kpts=kpts)
    kmp = pbc.mp.KMP2(kmf_hf).run()
    assert kmp.converged and kmp.nk == 2
    assert np.isfinite(kmp.e_hf) and kmp.e_corr < 0.0

    # as_scanner on pbc.mp.MP2
    e_scan = mp_gamma.as_scanner()(cell)
    assert abs(e_scan - mp_gamma.e_tot) < 1e-10


def test_lo_ibo_localization_unitarity() -> None:
    mol = _h2o()
    mf = scf.RHF(mol).run()
    occ = mf.mo_coeff[:, mf.mo_occ > 0]
    ovlp = mol.intor("int1e_ovlp")

    ibo_obj = lo.IBO(mol, occ)
    lmo = ibo_obj.kernel()
    assert lmo.shape == occ.shape
    assert ibo_obj.u is not None and ibo_obj.u.shape == (occ.shape[1], occ.shape[1])

    # Unitarity of rotation U and S-orthonormality of localized MOs
    eye = np.eye(occ.shape[1])
    assert np.allclose(ibo_obj.u.T @ ibo_obj.u, eye, atol=1e-10)
    assert np.allclose(lmo.T @ ovlp @ lmo, eye, atol=1e-10)
    # Occupied subspace density invariance
    assert np.allclose(lmo @ lmo.T, occ @ occ.T, atol=1e-10)

    # Localization functional sum_i sum_A (Q_ii^A)^2 increases over canonical MOs
    slices = mol.aoslice_by_atom()

    def _pm_obj(c: np.ndarray) -> float:
        sc = ovlp @ c
        total = 0.0
        for a in range(mol.natm):
            a0, a1 = int(slices[a, 2]), int(slices[a, 3])
            q_diag = np.sum(c[a0:a1] * sc[a0:a1], axis=0)
            total += float(np.sum(q_diag * q_diag))
        return total

    assert _pm_obj(lmo) >= _pm_obj(occ) - 1e-10

    # Functional pyscf.lo.ibo.ibo interface matches lo.IBO
    lmo_fn = lo.ibo.ibo(mol, occ)
    assert np.allclose(lmo_fn, lmo, atol=1e-12)


def test_cosx_fluent_method() -> None:
    mol = _h2o("6-31g")
    prev_env = os.environ.get("GDFT_COSX")

    mf_base = dft.RKS(mol, xc="b3lyp")
    mf_cosx = mf_base.COSX()
    mf_cosx_lower = mf_base.cosx()
    mf_no_cosx = mf_base.COSX(False)

    assert not mf_base.with_cosx
    assert mf_cosx.with_cosx
    assert mf_cosx_lower.with_cosx
    assert not mf_no_cosx.with_cosx

    e_df = mf_no_cosx.kernel()
    e_cosx = mf_cosx.kernel()
    assert mf_cosx.converged and mf_no_cosx.converged
    assert abs(e_cosx - e_df) < 1e-3
    # Env var restored cleanly after kernel()
    assert os.environ.get("GDFT_COSX") == prev_env


def test_dlpno_mp2_fluent_method() -> None:
    mol = _h2o("6-31g")
    mf = scf.RHF(mol).run()
    mp_can = mp.MP2(mf)
    mp_dlp = mp_can.DLPNO()
    mp_dlp_off = mp_dlp.DLPNO(False)
    mp_dlp_factory = mp.DLPNOMP2(mf)

    assert not mp_can.dlpno
    assert mp_dlp.dlpno
    assert not mp_dlp_off.dlpno
    assert mp_dlp_factory.dlpno

    e_can, _ = mp_can.kernel()
    e_dlp, _ = mp_dlp.kernel()
    e_fac, _ = mp_dlp_factory.kernel()
    assert mp_can.converged and mp_dlp.converged and mp_dlp_factory.converged
    assert abs(e_dlp - e_can) < 1e-3
    assert abs(e_fac - e_dlp) < 1e-10

    g_can = mp_can.Gradients().kernel()
    g_dlp = mp_dlp.Gradients().kernel()
    assert g_can.shape == (mol.natm, 3) and g_dlp.shape == (mol.natm, 3)
    assert np.all(np.isfinite(g_dlp))
    assert float(np.max(np.abs(g_dlp - g_can))) < 5e-3


def test_explicit_method_switches() -> None:
    mol = _h2o()
    mf = scf.RHF(mol).run()

    mycc = cc.CCSD(mf)
    mycc_dlp = mycc.DLPNO(preset="tight")
    mycc_norm = mycc.DLPNO(preset="normal", steom=True)
    mycc_fac = cc.DLPNOCCSD(mf, preset="verytight")
    assert not mycc.with_dlpno
    assert mycc_dlp.with_dlpno and mycc_dlp.pno_preset == "tight"
    assert mycc_norm.with_dlpno and mycc_norm.pno_preset == "normal" and mycc_norm.steom
    assert mycc_fac.with_dlpno and mycc_fac.pno_preset == "verytight"

    x2c_h = x2c.X2C(mol)
    x2c_dlu = x2c_h.DLU()
    mf_dlu = x2c.dlu_sfx2c1e(mf)
    assert not x2c_h.with_dlu and x2c_dlu.with_dlu and mf_dlu.with_dlu

    td = tdscf.TDA(mf, nstates=2)
    td_ris = td.RIS()
    assert not td.with_ris and td_ris.with_ris and not td_ris.RIS(False).with_ris

    cas = mcscf.CASSCF(mf, 2, 2)
    cas_dmrg = cas.DMRG()
    cas_shci = cas.SHCI()
    assert cas.fcisolver == "fci"
    assert cas_dmrg.fcisolver == "dmrg"
    assert cas_shci.fcisolver == "shci"


def test_pyscf_mole_scf_contrasts() -> None:
    mol = _h2o()
    assert mol.nelectron == 10
    assert mol.nelec == (5, 5)
    assert mol.atom_charge(0) == 8
    assert mol.atom_charge(1) == 1
    assert mol.elements == ["O", "H", "H"]
    assert np.allclose(mol.atom_coord(0), mol.atom_coords()[0])
    assert mol.energy_nuc() > 8.0
    assert mol.intor("int1e_ovlp").shape == (mol.nao, mol.nao)

    mf = dft.rks.RKS(mol, xc="pbe").run()
    dip = mf.dip_moment(unit="Debye")
    assert dip.shape == (3,) and np.all(np.isfinite(dip))
    pop, chg = mf.mulliken_pop()
    assert pop.shape == (mol.nao,) and chg.shape == (mol.natm,)
    pop_a, dip_a = mf.analyze()
    assert len(pop_a) == 2 and dip_a.shape == (3,)

    mf_solv = solvent.ddCOSMO(scf.RHF(mol)).run()
    assert mf_solv.converged and mf_solv.e_tot < scf.RHF(mol).run().e_tot

    opt_mol = geomopt.optimize(scf.RHF(_h2()), maxsteps=15)
    assert opt_mol.natm == 2
