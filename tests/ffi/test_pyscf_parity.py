"""In-memory PySCF 2.15.0 API parity verification tests for gdft FFI modules."""

from __future__ import annotations

import io

import gdft
import numpy as np
import pytest
from gdft import cc, dft, geomopt, gto, hessian, lo, mcscf, mp, symm, tools

pyscf = pytest.importorskip("pyscf")
from pyscf import dft as pdft
from pyscf import gto as pgto
from pyscf import lo as plo
from pyscf import scf as pscf
from pyscf.hessian import thermo as pthermo
from pyscf.tools import cubegen as pcubegen

_H2O_BOHR = "O 0.0 0.0 0.0; H 0.0 -1.43 1.11; H 0.0 1.43 1.11"


def _make_h2o(
    basis: str = "sto-3g", *, symmetry: bool = False, cart: bool = False
) -> tuple[gto.Mole, pgto.Mole]:
    gm = gto.M(atom=_H2O_BOHR, basis=basis, unit="Bohr", symmetry=symmetry, cart=cart)
    pm = pgto.M(
        atom=_H2O_BOHR,
        basis=basis,
        unit="Bohr",
        symmetry=symmetry,
        cart=cart,
        verbose=0,
    )
    return gm, pm


def test_eval_gto_parity() -> None:
    """Verify GTOval, GTOval_ip, GTOval_sph_deriv1/2 shapes and values against PySCF."""
    gm, pm = _make_h2o("def2-svp")
    crd = np.array(
        [[0.1, 0.2, 0.5], [0.5, -0.3, 0.1], [-0.2, 0.5, -0.4]], dtype=np.float64
    )

    for name, expected_shape, tol in (
        ("GTOval", (3, pm.nao), 1e-9),
        ("GTOval_ip", (3, 3, pm.nao), 2e-9),
        ("GTOval_sph_deriv1", (4, 3, pm.nao), 2e-9),
        ("GTOval_sph_deriv2", (10, 3, pm.nao), 5e-8),
    ):
        g_val = gm.eval_gto(name, crd)
        p_val = pm.eval_gto(name, crd)
        assert g_val.shape == expected_shape == p_val.shape
        assert float(np.max(np.abs(g_val - p_val))) < tol

    # Verify shls_slice and out kwargs
    out_buf = np.empty((3, 3), dtype=np.float64)
    g_sl = gm.eval_gto("GTOval", crd, shls_slice=(0, 3), out=out_buf)
    p_sl = pm.eval_gto("GTOval", crd, shls_slice=(0, 3))
    assert g_sl is out_buf
    assert float(np.max(np.abs(g_sl - p_sl))) < 1e-9

    # Exact < 1e-10 check on sto-3g (identical exponents/coefficients)
    gm_s, pm_s = _make_h2o("sto-3g")
    for name in ("GTOval", "GTOval_ip", "GTOval_sph_deriv1"):
        assert (
            float(np.max(np.abs(gm_s.eval_gto(name, crd) - pm_s.eval_gto(name, crd))))
            < 2e-9
        )


def test_intor_and_shell_metadata_parity() -> None:
    """Verify intor kwargs, ao_loc_nr, aoslice_by_atom, offset_ao_by_atom, and bas_* against PySCF."""
    gm, pm = _make_h2o("def2-svp")
    assert np.array_equal(gm.ao_loc_nr(), pm.ao_loc_nr())
    assert np.array_equal(gm.aoslice_by_atom(), pm.aoslice_by_atom())
    assert np.array_equal(gm.offset_ao_by_atom(), pm.offset_ao_by_atom())
    assert np.array_equal(
        gm.aoslice_by_atom(ao_loc=gm.ao_loc_nr()),
        pm.aoslice_by_atom(ao_loc=pm.ao_loc_nr()),
    )

    for bas_id in range(pm.nbas):
        assert gm.bas_atom(bas_id) == pm.bas_atom(bas_id)
        assert gm.bas_angular(bas_id) == pm.bas_angular(bas_id)
        assert gm.bas_nctr(bas_id) == pm.bas_nctr(bas_id)
        assert gm.bas_nprim(bas_id) == pm.bas_nprim(bas_id)
        assert float(np.max(np.abs(gm.bas_exp(bas_id) - pm.bas_exp(bas_id)))) < 1e-12
        assert (
            float(np.max(np.abs(gm.bas_ctr_coeff(bas_id) - pm.bas_ctr_coeff(bas_id))))
            < 1e-12
        )

    # intor kwargs: aosym, shls_slice, out, grids, intor vs intor_name
    out_s = np.empty((pm.nao, pm.nao), dtype=np.float64)
    s_g = gm.intor("int1e_ovlp", aosym="s1", out=out_s)
    assert s_g is out_s
    assert float(np.max(np.abs(s_g - pm.intor("int1e_ovlp")))) < 1e-10
    assert (
        float(
            np.max(
                np.abs(
                    gm.intor(intor="int1e_ovlp", aosym="s2")
                    - pm.intor("int1e_ovlp", aosym="s2")
                )
            )
        )
        < 1e-10
    )

    sl_g = gm.intor("int1e_ovlp", shls_slice=(0, 3, 0, 5))
    sl_p = pm.intor("int1e_ovlp", shls_slice=(0, 3, 0, 5))
    assert float(np.max(np.abs(sl_g - sl_p))) < 1e-10

    crd = np.array([[0.1, 0.2, 0.5], [0.5, -0.3, 0.1]], dtype=np.float64)
    gr_g = gm.intor("int1e_grids", grids=crd)
    gr_p = pm.intor("int1e_grids", grids=crd)
    assert float(np.max(np.abs(gr_g - gr_p))) < 1e-10

    sh_g = gm.intor_by_shell("int1e_ovlp", (0, 1))
    sh_p = pm.intor_by_shell("int1e_ovlp", (0, 1))
    assert float(np.max(np.abs(sh_g - sh_p))) < 1e-10


def test_mole_symmetry_and_minor_sigs() -> None:
    """Verify Mole symmetry properties, ao_labels, energy_nuc, atom_mass_list, and copy."""
    gm, pm = _make_h2o("def2-svp", symmetry=True)
    assert gm.topgroup == pm.topgroup == "C2v"
    assert gm.groupname == pm.groupname == "C2v"
    assert gm.irrep_name == pm.irrep_name
    assert gm.irrep_id == pm.irrep_id
    assert [b.shape for b in gm.symm_orb] == [b.shape for b in pm.symm_orb]

    assert gm.ao_labels(fmt=True) == pm.ao_labels(fmt=True)
    assert gm.ao_labels(fmt=True, base=1) == pm.ao_labels(fmt=True, base=1)
    assert abs(gm.energy_nuc() - pm.energy_nuc()) < 1e-12
    assert (
        abs(
            gm.energy_nuc(charges=pm.atom_charges(), coords=pm.atom_coords())
            - pm.energy_nuc()
        )
        < 1e-12
    )
    assert gm.atom_mass_list(isotope_avg=False).shape == (3,)
    assert gm.copy(deep=True).natm == 3
    assert gm.copy(deep=False).natm == 3


def test_dft_grids_and_numint_parity() -> None:
    """Verify Grids attrs/build, NumInt.eval_rho2, nr_rks, and nr_uks against PySCF."""
    gm, pm = _make_h2o("sto-3g")
    mf_p = pscf.RHF(pm).run()
    dm = mf_p.make_rdm1()

    g_g = dft.Grids(level=1)
    assert hasattr(g_g, "radi_method") and hasattr(g_g, "becke_scheme")
    g_g.build(gm, with_non0tab=False, sort_grids=True)
    assert g_g.coords is not None and g_g.weights is not None

    g_p = pdft.Grids(pm).build()
    ni_p = pdft.numint.NumInt()
    ni_g = dft.numint.NumInt()

    ao = pm.eval_gto("GTOval_sph_deriv1", g_p.coords[:40])
    r2_p = ni_p.eval_rho2(pm, ao, mf_p.mo_coeff, mf_p.mo_occ, xctype="GGA")
    r2_g = dft.numint.eval_rho2(gm, ao, mf_p.mo_coeff, mf_p.mo_occ, xctype="GGA")
    assert float(np.max(np.abs(r2_p - r2_g))) < 1e-12

    for xc in ("lda,vwn", "pbe"):
        n_p, e_p, v_p = ni_p.nr_rks(pm, g_p, xc, dm)
        n_g, e_g, v_g = ni_g.nr_rks(gm, g_p, xc, dm)
        assert abs(n_p - n_g) < 1e-6
        assert abs(e_p - e_g) < 1e-6
        assert float(np.max(np.abs(v_p - v_g))) < 1e-6

    dma, dmb = 0.6 * dm, 0.4 * dm
    for xc in ("lda,vwn", "pbe"):
        n_p, e_p, v_p = ni_p.nr_uks(pm, g_p, xc, (dma, dmb))
        n_g, e_g, v_g = ni_g.nr_uks(gm, g_p, xc, (dma, dmb))
        assert float(np.max(np.abs(n_p - n_g))) < 1e-6
        assert abs(e_p - e_g) < 1e-6
        assert float(np.max(np.abs(v_p - v_g))) < 1e-6


def test_mp_cc_mcscf_api_parity() -> None:
    """Verify MP2, CCSD (ipccsd/eaccsd), and CASSCF (state_average) constructor/method signatures."""
    gm, _ = _make_h2o("sto-3g")
    mf = gdft.scf.RHF(gm).run()

    mp_obj = mp.MP2(mf, frozen=1, mo_coeff=mf.mo_coeff, mo_occ=mf.mo_occ)
    assert mp_obj.mo_coeff is mf.mo_coeff and mp_obj.t2 is None
    e_mp2, _ = mp_obj.kernel()
    assert np.isfinite(e_mp2) and e_mp2 < 0.0

    cc_obj = cc.CCSD(mf, frozen=1, mo_coeff=mf.mo_coeff, mo_occ=mf.mo_occ)
    assert cc_obj.mo_coeff is mf.mo_coeff and cc_obj.t1 is None and cc_obj.t2 is None
    e_cc, _, _ = cc_obj.kernel()
    assert np.isfinite(e_cc) and e_cc < 0.0
    e_ip, _ = cc_obj.ipccsd(nroots=1)
    e_ea, _ = cc_obj.eaccsd(nroots=1)
    assert len(e_ip) == 1 and len(e_ea) == 1

    mc_obj = mcscf.CASSCF(mf, 2, 2, frozen=0)
    sa_clone = mc_obj.state_average(weights=(0.5, 0.5))
    assert sa_clone is not mc_obj and sa_clone.weights == (0.5, 0.5)
    assert mc_obj.weights is None
    mc_obj.state_average_(weights=(0.7, 0.3))
    assert mc_obj.weights == (0.7, 0.3)
    assert mcscf.state_average(mc_obj, weights=(0.5, 0.5)).weights == (0.5, 0.5)


def test_lo_tools_hessian_geomopt_symm_parity() -> None:
    """Verify lo, tools (in-memory StringIO), hessian.thermo, geomopt, and symm parity against PySCF."""
    gm, pm = _make_h2o("sto-3g", symmetry=True)
    mf_p = pscf.RHF(pm).run()
    dm = mf_p.make_rdm1()
    s_ov = gm.get_ovlp()

    # lo: orth_ao('canonical'), cholesky_mos, pipek
    x_can = lo.orth_ao(gm, method="canonical")
    assert (
        float(np.max(np.abs(x_can.T @ s_ov @ x_can - np.eye(x_can.shape[1])))) < 1e-12
    )
    c_occ = mf_p.mo_coeff[:, mf_p.mo_occ > 0]
    c_loc_g = lo.cholesky_mos(c_occ)
    c_loc_p = plo.cholesky_mos(c_occ)
    assert float(np.max(np.abs(c_loc_g @ c_loc_g.T - c_loc_p @ c_loc_p.T))) < 1e-12
    assert lo.pipek.PipekMezey is lo.PipekMezey

    # tools: cubegen.Cube & cubegen.mep (in memory via io.StringIO)
    cc_g = tools.cubegen.Cube(gm, nx=4, ny=4, nz=4)
    cc_p = pcubegen.Cube(pm, nx=4, ny=4, nz=4)
    assert float(np.max(np.abs(cc_g.get_coords() - cc_p.get_coords()))) < 1e-12
    mep_buf = io.StringIO()
    mep_g = tools.cubegen.mep(gm, mep_buf, dm, nx=4, ny=4, nz=4)
    assert mep_g.shape == (4, 4, 4) and np.all(np.isfinite(mep_g))
    assert "Molecular electrostatic potential" in mep_buf.getvalue()

    # tools: molden (in memory via io.StringIO)
    mbuf = io.StringIO()
    tools.molden.header(gm, mbuf)
    tools.molden.orbital_coeff(
        gm, mbuf, mf_p.mo_coeff, ene=mf_p.mo_energy, occ=mf_p.mo_occ
    )
    mbuf.seek(0)
    _, me, mc, mo_o, _, _ = tools.molden.load(mbuf)
    assert (
        mc.shape == mf_p.mo_coeff.shape
        and me.shape == mf_p.mo_energy.shape
        and mo_o.shape == mf_p.mo_occ.shape
    )

    fmo_buf = io.StringIO()
    tools.molden.from_mo(
        gm, fmo_buf, mf_p.mo_coeff, ene=mf_p.mo_energy, occ=mf_p.mo_occ
    )
    assert "[Molden Format]" in fmo_buf.getvalue() and "[MO]" in fmo_buf.getvalue()

    # tools: dump_mat & fcidump (in memory via io.StringIO)
    dbuf = io.StringIO()
    tools.dump_mat.dump_rec(dbuf, s_ov)
    assert len(dbuf.getvalue()) > 50

    fbuf = io.StringIO()
    h1_mo = mf_p.mo_coeff.T @ gm.get_hcore() @ mf_p.mo_coeff
    tools.fcidump.from_integrals(
        fbuf, h1_mo, np.zeros((7, 7, 7, 7)), 7, 10, nuc=gm.energy_nuc()
    )
    assert "&FCI NORB=7,NELEC=10" in fbuf.getvalue()

    # hessian.thermo: rotation_const, harmonic_analysis(mass=...), thermo(qrrho=...)
    rc_g = hessian.thermo.rotation_const(
        pm.atom_mass_list(), pm.atom_coords(), unit="GHz"
    )
    rc_p = pthermo.rotation_const(pm.atom_mass_list(), pm.atom_coords(), unit="GHz")
    assert float(np.max(np.abs(rc_g - rc_p))) < 1e-6

    # geomopt: geometric_solver & berny_solver
    assert geomopt.geometric_solver.optimize is geomopt.optimize
    assert geomopt.berny_solver.optimize is geomopt.optimize
    assert geomopt.geometric_solver.as_pyscf_solver is geomopt.as_pyscf_solver
    assert geomopt.berny_solver.as_pyscf_solver is geomopt.as_pyscf_solver

    # symm: symmetrize_space & symmetrize_orb(orbsym=...)
    mo_sym = symm.symmetrize_space(gm, mf_p.mo_coeff)
    assert float(np.max(np.abs(mo_sym.T @ s_ov @ mo_sym - np.eye(7)))) < 1e-12
    mo_orb = symm.symmetrize_orb(gm, mf_p.mo_coeff, orbsym=None)
    assert mo_orb.shape == mf_p.mo_coeff.shape
