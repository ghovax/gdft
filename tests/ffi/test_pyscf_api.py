"""PySCF API parity oracle tests for gdft's PySCF-mirrored Python interface (strictly in-memory)."""

from __future__ import annotations

import pathlib as P
import sys

import numpy as np
import pytest

sys.path.insert(0, str(P.Path(__file__).resolve().parents[2] / "ffi" / "python"))

import gdft
from gdft import ase as gase
from gdft import dft, geomopt, gto, scf
from pyscf import cc as pcc
from pyscf import dft as pdft
from pyscf import gto as pgto
from pyscf import mp as pmp
from pyscf import scf as pscf
from pyscf import tdscf as ptd

H2O_ATOM = "O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587"
OH_ATOM = "O 0 0 0; H 0 0 0.97"
H2_ATOM = "H 0 0 0; H 0 0 0.85"


def test_mole_parity() -> None:
    mol = gto.M(atom=H2O_ATOM, basis="sto-3g")
    pmol = pgto.M(atom=H2O_ATOM, basis="sto-3g", verbose=0)
    assert mol.natm == pmol.natm == 3
    assert mol.nelectron == pmol.nelectron == 10
    assert mol.nelec == pmol.nelec == (5, 5)
    assert np.allclose(mol.atom_coords(), pmol.atom_coords(), atol=1e-7)
    assert np.allclose(mol.atom_charges(), pmol.atom_charges())
    assert abs(mol.energy_nuc() - pmol.energy_nuc()) < 1e-8


def test_rhf_uhf_parity() -> None:
    mol = gto.M(atom=H2O_ATOM, basis="def2-svp")
    pmol = pgto.M(atom=H2O_ATOM, basis="def2-svp", verbose=0)
    mf = scf.RHF(mol).density_fit()
    pmf = pscf.RHF(pmol).density_fit(auxbasis="def2-universal-jkfit")
    assert abs(mf.kernel() - pmf.kernel()) < 1e-4
    assert mf.converged
    assert mf.mo_energy is not None and mf.mo_coeff is not None
    assert mf.make_rdm1().shape == (mf.nao, mf.nao)
    assert np.allclose(mf.dip_moment(), pmf.dip_moment(verbose=0), atol=5e-2)

    omol = gto.M(atom=OH_ATOM, basis="sto-3g", spin=1)
    pomol = pgto.M(atom=OH_ATOM, basis="sto-3g", spin=1, verbose=0)
    umf = scf.UHF(omol).density_fit()
    pumf = pscf.UHF(pomol).density_fit()
    assert abs(umf.kernel() - pumf.kernel()) < 1e-4
    assert umf.make_rdm1().shape == (2, umf.nao, umf.nao)


@pytest.mark.parametrize("xc", ["b3lyp", "pbe", "pbe0"])
def test_rks_dft_parity(xc: str) -> None:
    mol = gto.M(atom=H2O_ATOM, basis="sto-3g")
    pmol = pgto.M(atom=H2O_ATOM, basis="sto-3g", verbose=0)
    ks = dft.RKS(mol, xc=xc).density_fit()
    pks = pdft.RKS(pmol, xc=xc).density_fit()
    assert abs(ks.kernel() - pks.kernel()) < 1e-4
    assert ks.converged


def test_grad_and_hessian_parity() -> None:
    mol = gto.M(atom=H2O_ATOM, basis="sto-3g")
    pmol = pgto.M(atom=H2O_ATOM, basis="sto-3g", verbose=0)
    mf = scf.RHF(mol).density_fit().run()
    pmf = pscf.RHF(pmol).density_fit().run()

    g_g = mf.nuc_grad_method().kernel()
    g_p = pmf.nuc_grad_method().kernel()
    assert g_g.shape == (3, 3)
    assert np.max(np.abs(g_g - g_p)) < 1e-4

    h = mf.Hessian().run()
    h_p = pmf.Hessian().kernel()
    assert h.de is not None and h.de.shape == (3, 3, 3, 3)
    assert np.max(np.abs(h.de - h_p)) < 1e-4
    ha = gdft.hessian.thermo.harmonic_analysis(h)
    th = gdft.hessian.thermo.thermo(h)
    assert len(ha["freq_wavenumber"]) == 3
    assert th["ZPE"][0] > 0.01
    assert th["G_tot"][0] < th["H_tot"][0]


def test_posthf_and_td_parity() -> None:
    mol = gto.M(atom=H2O_ATOM, basis="sto-3g")
    pmol = pgto.M(atom=H2O_ATOM, basis="sto-3g", verbose=0)
    mf = scf.RHF(mol).density_fit().run()
    pmf = pscf.RHF(pmol).density_fit().run()

    m2 = mf.MP2().run()
    pm2 = pmp.MP2(pmf).run()
    assert abs(m2.e_corr - pm2.e_corr) < 1e-4

    mycc = mf.CCSD().run()
    pmycc = pcc.CCSD(pmf).run()
    assert abs(mycc.e_corr - pmycc.e_corr) < 1e-4
    assert abs(mycc.ccsd_t() - pmycc.ccsd_t()) < 1e-4

    td = mf.TDA(nstates=1).run()
    ptd_res = ptd.TDA(pmf).run(nstates=1)
    assert abs(td.e[0] - ptd_res.e[0]) < 1e-4
    assert td.oscillator_strength().shape == (1,)

    cas = mf.CASSCF(2, 2).run()
    assert cas.converged and cas.e_tot <= mf.e_tot + 1e-6


def test_modifiers_solvation_dispersion_x2c_and_ase() -> None:
    mol = gto.M(atom=H2O_ATOM, basis="sto-3g")
    e_gas = dft.RKS(mol, xc="b3lyp").kernel()
    e_pcm = dft.RKS(mol, xc="b3lyp").PCM(solvent="water").kernel()
    e_d3 = dft.RKS(mol, xc="b3lyp").dispersion("d3bj").kernel()
    e_x2c = scf.RHF(mol).x2c().kernel()
    assert e_pcm < e_gas
    assert e_d3 <= e_gas
    assert e_x2c < scf.RHF(mol).kernel()

    mol_eq = geomopt.optimize(scf.RHF(gto.M(atom=H2_ATOM, basis="sto-3g")))
    r_eq = float(np.linalg.norm(mol_eq.atom_coords()[1] - mol_eq.atom_coords()[0]))
    assert 1.30 < r_eq < 1.45

    ase_pkg = pytest.importorskip("ase")
    atoms = ase_pkg.Atoms(
        "OH2", positions=[[0, 0, 0], [0, 0.757, 0.587], [0, -0.757, 0.587]]
    )
    atoms.calc = gase.GDFTCalculator(xc="hf", basis="sto-3g", nthreads=2)
    e_ev = atoms.get_potential_energy()
    f_ev = atoms.get_forces()
    assert np.isfinite(e_ev) and e_ev < -2000.0
    assert f_ev.shape == (3, 3) and np.linalg.norm(f_ev) > 0.1
