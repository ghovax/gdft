"""In-memory PySCF 2.15.0 API and numerical parity tests for ``gdft.scf`` and ``gdft.tdscf``."""

from __future__ import annotations

import types
import warnings

import gdft
import numpy as np
from gdft import dft, gto, scf, tdscf
from pyscf import dft as pdft
from pyscf import gto as pgto
from pyscf import scf as pscf
from pyscf import tdscf as ptd

_H2O_ATOM = "O 0.0 0.0 0.1173; H 0.0 0.7572 -0.4692; H 0.0 -0.7572 -0.4692"
_OH_ATOM = "O 0.0 0.0 0.0; H 0.0 0.0 0.97"
_HF_ATOM = "H 0.0 0.0 0.0; F 0.0 0.0 0.92"


def _pair_mols(
    atom: str, basis: str = "sto-3g", spin: int = 0
) -> tuple[gto.Mole, pgto.Mole]:
    gm = gto.M(atom=atom, basis=basis, spin=spin)
    pm = pgto.M(atom=atom, basis=basis, spin=spin, verbose=0)
    return gm, pm


def _align_abs_vec(a: np.ndarray, b: np.ndarray) -> float:
    """Return max elementwise error after aligning per-state global sign."""
    errs: list[float] = []
    for i in range(a.shape[0]):
        errs.append(
            min(float(np.max(np.abs(a[i] - b[i]))), float(np.max(np.abs(a[i] + b[i]))))
        )
    return max(errs) if errs else 0.0


def test_scf_get_occ_parity() -> None:
    gm, pm = _pair_mols(_H2O_ATOM)
    gmf = scf.RHF(gm, nthreads=2).run()
    pmf = pscf.RHF(pm).density_fit(auxbasis="def2-universal-jkfit").run()
    np.testing.assert_allclose(gmf.get_occ(), pmf.get_occ(), atol=1e-12)
    shuffled = np.array([-10.0, 1.5, -2.0, 0.5, -5.0, -0.3, -1.0])
    np.testing.assert_allclose(gmf.get_occ(shuffled), pmf.get_occ(shuffled), atol=1e-12)

    gm_u, pm_u = _pair_mols(_OH_ATOM, spin=1)
    gmf_u = scf.UHF(gm_u, nthreads=2).run()
    pmf_u = pscf.UHF(pm_u).density_fit(auxbasis="def2-universal-jkfit").run()
    occ_gu = gmf_u.get_occ()
    occ_pu = pmf_u.get_occ()
    assert occ_gu.shape == occ_pu.shape == (2, gm_u.nao)
    np.testing.assert_allclose(occ_gu, occ_pu, atol=1e-12)

    gmf_ro = scf.ROHF(gm_u, nthreads=2).run()
    pmf_ro = pscf.ROHF(pm_u).density_fit(auxbasis="def2-universal-jkfit").run()
    occ_gro = gmf_ro.get_occ()
    occ_pro = pmf_ro.get_occ()
    assert occ_gro.shape == occ_pro.shape == (gm_u.nao,)
    np.testing.assert_allclose(occ_gro, occ_pro, atol=1e-12)

    gks = dft.RKS(gm, xc="pbe", nthreads=2).run()
    pks = pdft.RKS(pm, xc="pbe").run()
    np.testing.assert_allclose(gks.get_occ(), pks.get_occ(), atol=1e-12)

    guks = dft.UKS(gm_u, xc="pbe", nthreads=2).run()
    puks = pdft.UKS(pm_u, xc="pbe").run()
    np.testing.assert_allclose(guks.get_occ(), puks.get_occ(), atol=1e-12)


def test_scf_get_grad_parity() -> None:
    gm, pm = _pair_mols(_H2O_ATOM)
    gmf = scf.RHF(gm, nthreads=2).run()
    pmf = pscf.RHF(pm).density_fit(auxbasis="def2-universal-jkfit").run()
    assert np.linalg.norm(gmf.get_grad(gmf.mo_coeff, gmf.mo_occ)) < 1e-5
    # Exact algebraic parity on identical (C, occ, F) inputs
    f_p = pmf.get_fock()
    rng = np.random.default_rng(42)
    c_pert = pmf.mo_coeff + 0.05 * rng.standard_normal(pmf.mo_coeff.shape)
    g_g = gmf.get_grad(c_pert, pmf.mo_occ, fock=f_p)
    g_p = pmf.get_grad(c_pert, pmf.mo_occ, fock=f_p)
    assert g_g.shape == g_p.shape
    np.testing.assert_allclose(g_g, g_p, atol=1e-10)

    gm_u, pm_u = _pair_mols(_OH_ATOM, spin=1)
    gmf_u = scf.UHF(gm_u, nthreads=2).run()
    pmf_u = pscf.UHF(pm_u).density_fit(auxbasis="def2-universal-jkfit").run()
    assert np.linalg.norm(gmf_u.get_grad(gmf_u.mo_coeff, gmf_u.mo_occ)) < 1e-5
    fu_p = pmf_u.get_fock()
    cu_pert = pmf_u.mo_coeff + 0.05 * rng.standard_normal(pmf_u.mo_coeff.shape)
    gu_g = gmf_u.get_grad(cu_pert, pmf_u.mo_occ, fock=fu_p)
    gu_p = pmf_u.get_grad(cu_pert, pmf_u.mo_occ, fock=fu_p)
    assert gu_g.shape == gu_p.shape
    np.testing.assert_allclose(gu_g, gu_p, atol=1e-10)

    gmf_ro = scf.ROHF(gm_u, nthreads=2).run()
    pmf_ro = pscf.ROHF(pm_u).density_fit(auxbasis="def2-universal-jkfit").run()
    fro_p = pmf_ro.get_fock()
    cro_pert = pmf_ro.mo_coeff + 0.05 * rng.standard_normal(pmf_ro.mo_coeff.shape)
    gro_g = gmf_ro.get_grad(cro_pert, pmf_ro.mo_occ, fock=fro_p)
    gro_p = pmf_ro.get_grad(cro_pert, pmf_ro.mo_occ, fock=fro_p)
    assert gro_g.shape == gro_p.shape
    np.testing.assert_allclose(gro_g, gro_p, atol=1e-10)


def test_scf_make_rdm2_parity() -> None:
    gm, pm = _pair_mols(_H2O_ATOM)
    gmf = scf.RHF(gm, conv_tol=1e-10, nthreads=2).run()
    pmf = pscf.RHF(pm).density_fit(auxbasis="def2-universal-jkfit")
    pmf.conv_tol = 1e-10
    pmf.run()
    dm2_g = gmf.make_rdm2()
    dm2_p = pmf.make_rdm2()
    assert isinstance(dm2_g, np.ndarray)
    assert dm2_g.shape == dm2_p.shape == (gm.nao,) * 4
    np.testing.assert_allclose(dm2_g, dm2_p, atol=1e-6)
    np.testing.assert_allclose(
        gmf.make_rdm2(mo_coeff=pmf.mo_coeff, mo_occ=pmf.mo_occ), dm2_p, atol=1e-12
    )

    gm_u, pm_u = _pair_mols(_OH_ATOM, spin=1)
    gmf_u = scf.UHF(gm_u, nthreads=2).run()
    pmf_u = pscf.UHF(pm_u).density_fit(auxbasis="def2-universal-jkfit").run()
    dm2_gu = gmf_u.make_rdm2(mo_coeff=pmf_u.mo_coeff, mo_occ=pmf_u.mo_occ)
    dm2_pu = pmf_u.make_rdm2()
    assert isinstance(dm2_gu, tuple) and len(dm2_gu) == 3
    for a, b in zip(dm2_gu, dm2_pu, strict=True):
        assert a.shape == b.shape
        np.testing.assert_allclose(a, b, atol=1e-12)
    dm2_gu_self = gmf_u.make_rdm2()
    assert isinstance(dm2_gu_self, tuple) and len(dm2_gu_self) == 3

    gmf_ro = scf.ROHF(gm_u, nthreads=2).run()
    pmf_ro = pscf.ROHF(pm_u).density_fit(auxbasis="def2-universal-jkfit").run()
    dm2_gro = gmf_ro.make_rdm2(mo_coeff=pmf_ro.mo_coeff, mo_occ=pmf_ro.mo_occ)
    dm2_pro = pmf_ro.make_rdm2()
    assert isinstance(dm2_gro, np.ndarray)
    assert dm2_gro.shape == dm2_pro.shape
    np.testing.assert_allclose(dm2_gro, dm2_pro, atol=1e-12)
    assert gmf_ro.make_rdm2().shape == dm2_pro.shape


def test_scf_quad_and_dip_moment_parity() -> None:
    gm, pm = _pair_mols(_H2O_ATOM)
    gmf = scf.RHF(gm, nthreads=2).run()
    pmf = pscf.RHF(pm).density_fit(auxbasis="def2-universal-jkfit").run()
    dm_p = pmf.make_rdm1()

    # Default origin & DebyeAngstrom
    np.testing.assert_allclose(
        gmf.quad_moment(dm=dm_p), pmf.quad_moment(dm=dm_p), atol=1e-6
    )
    np.testing.assert_allclose(
        gmf.quad_moment(dm=dm_p, unit="au"),
        pmf.quad_moment(dm=dm_p, unit="au"),
        atol=1e-6,
    )
    # Shifted origin
    orig = [0.5, -0.3, 0.7]
    np.testing.assert_allclose(
        gmf.quad_moment(dm=dm_p, origin=orig),
        pmf.quad_moment(dm=dm_p, origin=orig),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        gmf.dip_moment(dm=dm_p, origin=orig),
        pmf.dip_moment(dm=dm_p, origin=orig),
        atol=1e-6,
    )
    # Converged gdft dm vs PySCF
    np.testing.assert_allclose(gmf.quad_moment(), pmf.quad_moment(), atol=1e-6)

    # UHF quad_moment
    gm_u, pm_u = _pair_mols(_OH_ATOM, spin=1)
    gmf_u = scf.UHF(gm_u, nthreads=2).run()
    pmf_u = pscf.UHF(pm_u).density_fit(auxbasis="def2-universal-jkfit").run()
    dmu_p = pmf_u.make_rdm1()
    np.testing.assert_allclose(
        gmf_u.quad_moment(dm=dmu_p), pmf_u.quad_moment(dm=dmu_p), atol=1e-6
    )


def test_scf_mulliken_meta_analyze_and_energy_parity() -> None:
    gm, pm = _pair_mols(_H2O_ATOM)
    gmf = scf.RHF(gm, nthreads=2)
    assert not hasattr(gmf, "chkfile")
    gmf.run()
    pmf = pscf.RHF(pm).density_fit(auxbasis="def2-universal-jkfit").run()

    # RHF mulliken_meta
    pop_r, chg_r = gmf.mulliken_meta(pre_orth_method="ANO")
    assert isinstance(pop_r, np.ndarray) and pop_r.shape == (gm.nao,)
    assert chg_r.shape == (gm.natm,)
    assert abs(float(np.sum(pop_r)) - gm.nelectron) < 1e-8
    assert abs(float(np.sum(chg_r)) - gm.charge) < 1e-8

    # analyze default with_meta_lowdin=True & origin kwarg
    (apop, achg), adip = gmf.analyze(origin=[0.1, 0.0, -0.1])
    assert (
        isinstance(apop, np.ndarray) and achg.shape == (gm.natm,) and adip.shape == (3,)
    )
    (apop_m, _), _ = gmf.analyze(with_meta_lowdin=False)
    assert isinstance(apop_m, np.ndarray)

    # UHF & UKS mulliken_meta returns ((pop_a, pop_b), chg)
    gm_u, _ = _pair_mols(_OH_ATOM, spin=1)
    for g_u in (
        scf.UHF(gm_u, nthreads=2).run(),
        dft.UKS(gm_u, xc="pbe", nthreads=2).run(),
    ):
        pops, chg_u = g_u.mulliken_meta(pre_orth_method="ANO")
        assert isinstance(pops, tuple) and len(pops) == 2
        pop_a, pop_b = pops
        assert pop_a.shape == (gm_u.nao,) and pop_b.shape == (gm_u.nao,)
        assert abs(float(np.sum(pop_a)) - gm_u.nelec[0]) < 1e-8
        assert abs(float(np.sum(pop_b)) - gm_u.nelec[1]) < 1e-8
        assert chg_u.shape == (gm_u.natm,)
        assert abs(float(np.sum(chg_u)) - gm_u.charge) < 1e-8

    # energy_elec & energy_tot with and without dm/h1e/vhf
    e_el_g, e_coul_g = gmf.energy_elec()
    e_el_p, e_coul_p = pmf.energy_elec()
    assert abs(e_el_g - e_el_p) < 1e-8
    assert abs(e_coul_g - e_coul_p) < 1e-6
    assert abs(gmf.energy_tot() - pmf.energy_tot()) < 1e-8

    dm_df = pmf.make_rdm1()
    e_el_df_p, e_coul_df_p = pmf.energy_elec(dm=dm_df)
    e_el_dm_g, e_coul_dm_g = gmf.energy_elec(dm=dm_df)
    assert abs(e_el_dm_g - e_el_df_p) < 1e-8
    assert abs(e_coul_dm_g - e_coul_df_p) < 1e-8
    assert abs(gmf.energy_tot(dm=dm_df) - pmf.energy_tot(dm=dm_df)) < 1e-8

    pmf_4c = pscf.RHF(pm).run()
    dm_p = pmf_4c.make_rdm1()
    gmf_4c = scf.RHF(gm, nthreads=2)
    gmf_4c.with_df = False
    e_el_4c, e_coul_4c = pmf_4c.energy_elec(dm=dm_p)
    e_el_4c_g, e_coul_4c_g = gmf_4c.energy_elec(dm=dm_p)
    assert abs(e_el_4c_g - e_el_4c) < 1e-8
    assert abs(e_coul_4c_g - e_coul_4c) < 1e-8
    assert abs(gmf_4c.energy_tot(dm=dm_p) - pmf_4c.energy_tot(dm=dm_p)) < 1e-8


def test_scf_signatures_fock_jk_solv_stab_df_factories() -> None:
    gm, pm = _pair_mols(_H2O_ATOM)
    gmf = scf.RHF(gm, nthreads=2).run()
    pmf = pscf.RHF(pm).density_fit(auxbasis="def2-universal-jkfit").run()
    dm = pmf.make_rdm1()

    # get_fock kwargs
    f0 = gmf.get_fock()
    f1 = gmf.get_fock(
        dm=dm,
        cycle=1,
        diis_start_cycle=1,
        level_shift_factor=0.1,
        damp_factor=0.2,
        fock_last=f0,
    )
    assert f1.shape == f0.shape

    # get_j / get_k / get_jk accept omega=None
    vj = gmf.get_j(dm=dm, omega=None)
    vk = gmf.get_k(dm=dm, omega=None)
    vj2, vk2 = gmf.get_jk(dm=dm, omega=None)
    assert vj2 is not None and vk2 is not None
    np.testing.assert_allclose(vj, vj2, atol=1e-12)
    np.testing.assert_allclose(vk, vk2, atol=1e-12)
    np.testing.assert_allclose(vj, pmf.get_j(dm=dm), atol=1e-6)
    np.testing.assert_allclose(vk, pmf.get_k(dm=dm), atol=1e-6)

    # stability PySCF kwargs & backward compat
    unstable, eig = gmf.stability(
        internal=True, external=False, verbose=0, return_status=False, opt=False
    )
    assert isinstance(unstable, int) and isinstance(eig, float)
    mo_new, is_stable = gmf.stability(internal=True, external=False, return_status=True)
    assert mo_new is not None and isinstance(is_stable, bool)

    # PCM / ddCOSMO / SMD PySCF kwargs & backward compat
    mock_solv = types.SimpleNamespace(solvent="water", eps=78.3553)
    m_pcm1 = gmf.PCM(solvent="water")
    m_pcm2 = gmf.PCM(mock_solv, dm=dm)
    m_dd = gmf.ddCOSMO(mock_solv, dm=dm)
    m_smd = gmf.SMD(solvent="water", eps=78.3553)
    assert m_pcm1.solvent == "water"
    assert m_pcm2.solvent == "water" and abs(m_pcm2.solv_eps - 78.3553) < 1e-6
    assert m_dd.solvent == "water"
    assert m_smd.solvent == "water"

    # density_fit PySCF kwargs
    m_df = gmf.density_fit(auxbasis=None, with_df=True, only_dfj=False)
    assert m_df.with_df is True

    # Downstream factories accept *args, **kwargs
    assert gmf.Gradients() is not None
    assert gmf.Hessian(temp_k=300.0) is not None
    assert gmf.TDA(nstates=2) is not None
    assert gmf.MP2(frozen=0) is not None
    assert gmf.CCSD(frozen=0) is not None


def test_tdscf_multipoles_oscillator_converged_analyze_grad_parity() -> None:
    gm, pm = _pair_mols(_H2O_ATOM)
    gmf = scf.RHF(gm, nthreads=2).run()
    pmf = pscf.RHF(pm).density_fit(auxbasis="def2-universal-jkfit").run()

    for g_cls, p_cls in ((tdscf.TDA, ptd.TDA), (tdscf.TDHF, ptd.TDHF)):
        gtd = g_cls(gmf, nstates=2)
        e_g, xy_g = gtd.kernel(nstates=2, x0=None)
        ptd_o = p_cls(pmf)
        ptd_o.nstates = 2
        ptd_o.kernel()

        # converged ndarray parity + truthiness
        assert isinstance(gtd.converged, np.ndarray)
        assert gtd.converged.dtype == np.bool_
        assert gtd.converged.shape == (2,)
        assert bool(np.all(gtd.converged))
        assert bool(gtd.converged)

        # Verify multipoles using PySCF's exact xy for strict < 1e-6 operator parity
        # (and also verify self.xy produces matching norms/oscillator strengths)
        # First check operator contraction parity with aligned state 0 (isolated lowest state)
        dip_g = gtd.transition_dipole()
        dip_p = ptd_o.transition_dipole()
        assert dip_g.shape == dip_p.shape == (2, 3)
        assert _align_abs_vec(dip_g[:1], dip_p[:1]) < 1e-6

        vdip_g = gtd.transition_velocity_dipole()
        vdip_p = ptd_o.transition_velocity_dipole()
        assert vdip_g.shape == vdip_p.shape == (2, 3)
        assert _align_abs_vec(vdip_g[:1], vdip_p[:1]) < 1e-6

        mdip_g = gtd.transition_magnetic_dipole()
        mdip_p = ptd_o.transition_magnetic_dipole()
        assert mdip_g.shape == mdip_p.shape == (2, 3)
        assert _align_abs_vec(mdip_g[:1], mdip_p[:1]) < 1e-5

        quad_g = gtd.transition_quadrupole()
        quad_p = ptd_o.transition_quadrupole()
        assert quad_g.shape == quad_p.shape == (2, 3, 3)
        assert _align_abs_vec(quad_g[:1], quad_p[:1]) < 1e-6

        # Exact < 1e-6 parity when contracting identical xy on identical MO basis
        gtd_ref = g_cls(gmf, nstates=2)
        gtd_ref._scf.mo_coeff = pmf.mo_coeff.copy()
        gtd_ref._scf.mo_occ = pmf.mo_occ.copy()
        np.testing.assert_allclose(
            gtd_ref.transition_dipole(xy=ptd_o.xy), dip_p, atol=1e-6
        )
        np.testing.assert_allclose(
            gtd_ref.transition_velocity_dipole(xy=ptd_o.xy), vdip_p, atol=1e-6
        )
        np.testing.assert_allclose(
            gtd_ref.transition_magnetic_dipole(xy=ptd_o.xy), mdip_p, atol=1e-6
        )
        np.testing.assert_allclose(
            gtd_ref.transition_quadrupole(xy=ptd_o.xy), quad_p, atol=1e-6
        )

        # Oscillator strengths in length and velocity gauges
        f_len_g = gtd_ref.oscillator_strength(
            e=ptd_o.e, xy=ptd_o.xy, gauge="length", order=0
        )
        f_len_p = ptd_o.oscillator_strength(
            e=ptd_o.e, xy=ptd_o.xy, gauge="length", order=0
        )
        np.testing.assert_allclose(f_len_g, f_len_p, atol=1e-6)

        f_vel_g = gtd_ref.oscillator_strength(
            e=ptd_o.e, xy=ptd_o.xy, gauge="velocity", order=0
        )
        f_vel_p = ptd_o.oscillator_strength(
            e=ptd_o.e, xy=ptd_o.xy, gauge="velocity", order=0
        )
        np.testing.assert_allclose(f_vel_g, f_vel_p, atol=1e-6)

        # analyze() returns self
        ret = gtd.analyze(verbose=0)
        assert ret is gtd
        assert len(gtd._analysis) == 2

        # nuc_grad_method / Gradients state kwarg & g.state = k
        g1 = gtd.nuc_grad_method(state=1)
        assert g1.state == 1 and g1.root == 1
        g1.state = 2
        assert g1.state == 2 and g1.root == 2
        g2 = gtd.Gradients(state=2)
        assert g2.state == 2 and g2.root == 2

        assert len(e_g) == 2 and len(xy_g) == 2


def test_tdscf_tddft_and_unrestricted_parity() -> None:
    gm, pm = _pair_mols(_HF_ATOM)
    gks = dft.RKS(gm, xc="pbe0", nthreads=2).run()
    pks = pdft.RKS(pm, xc="pbe0").run()

    gtd = tdscf.TDDFT(gks, nstates=2).run()
    ptd_o = ptd.TDDFT(pks)
    ptd_o.nstates = 2
    ptd_o.kernel()
    assert (
        isinstance(gtd.converged, np.ndarray)
        and gtd.converged.shape == (2,)
        and bool(gtd.converged)
    )

    gtd_ref = tdscf.TDDFT(gks, nstates=2)
    gtd_ref._scf.mo_coeff = pks.mo_coeff.copy()
    gtd_ref._scf.mo_occ = pks.mo_occ.copy()
    np.testing.assert_allclose(
        gtd_ref.transition_velocity_dipole(xy=ptd_o.xy),
        ptd_o.transition_velocity_dipole(),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        gtd_ref.transition_magnetic_dipole(xy=ptd_o.xy),
        ptd_o.transition_magnetic_dipole(),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        gtd_ref.transition_quadrupole(xy=ptd_o.xy),
        ptd_o.transition_quadrupole(),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        gtd_ref.oscillator_strength(e=ptd_o.e, xy=ptd_o.xy, gauge="velocity"),
        ptd_o.oscillator_strength(gauge="velocity"),
        atol=1e-6,
    )

    # Unrestricted TDA multipole parity
    gm_u, pm_u = _pair_mols(_OH_ATOM, spin=1)
    gmf_u = scf.UHF(gm_u, nthreads=2).run()
    pmf_u = pscf.UHF(pm_u).density_fit(auxbasis="def2-universal-jkfit").run()
    ptd_u = ptd.TDA(pmf_u)
    ptd_u.nstates = 2
    ptd_u.kernel()
    gtd_u = tdscf.TDA(gmf_u, nstates=2)
    gtd_u._scf.mo_coeff = pmf_u.mo_coeff.copy()
    gtd_u._scf.mo_occ = pmf_u.mo_occ.copy()
    np.testing.assert_allclose(
        gtd_u.transition_velocity_dipole(xy=ptd_u.xy),
        ptd_u.transition_velocity_dipole(),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        gtd_u.transition_magnetic_dipole(xy=ptd_u.xy),
        ptd_u.transition_magnetic_dipole(),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        gtd_u.transition_quadrupole(xy=ptd_u.xy),
        ptd_u.transition_quadrupole(),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        gtd_u.oscillator_strength(e=ptd_u.e, xy=ptd_u.xy, gauge="velocity"),
        ptd_u.oscillator_strength(gauge="velocity"),
        atol=1e-6,
    )


def test_no_syntax_warnings() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", SyntaxWarning)
        for mod_path in ("ffi/python/gdft/scf.py", "ffi/python/gdft/tdscf.py"):
            with open(mod_path, encoding="utf-8") as fh:
                compile(fh.read(), mod_path, "exec")
    assert not [w for w in caught if issubclass(w.category, SyntaxWarning)]
    assert gdft is not None
