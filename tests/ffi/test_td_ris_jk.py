"""In-memory tests for TDDFT-ris speedup, td.xy/NTO, and C11-backed mf.get_jk."""

from __future__ import annotations

import time

import numpy as np
import pytest
from gdft import dft, gto, scf, tdscf
from gdft.errors import GDFTValidationError

try:
    from pyscf import gto as pgto
    from pyscf import scf as pscf
    from pyscf import tdscf as ptdscf

    _HAS_PYSCF = True
except ImportError:
    _HAS_PYSCF = False

_H2O = "O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587"
_H2CO = "C 0 0 0; O 0 0 1.205; H 0 0.94 -0.54; H 0 -0.94 -0.54"
_OH = "O 0 0 0; H 0 0 0.97"
_C6H6 = (
    "C 1.395 0.000 0.0; C 0.6975 1.2081 0.0; C -0.6975 1.2081 0.0; "
    "C -1.395 0.000 0.0; C -0.6975 -1.2081 0.0; C 0.6975 -1.2081 0.0; "
    "H 2.480 0.000 0.0; H 1.240 2.1477 0.0; H -1.240 2.1477 0.0; "
    "H -2.480 0.000 0.0; H -1.240 -2.1477 0.0; H 1.240 -2.1477 0.0"
)


@pytest.mark.parametrize("basis", ["def2-svp", "6-31g*"])
def test_get_jk_exact_parity_single_and_batched(basis: str) -> None:
    """Verify compiled C11 mf.get_jk/get_j/get_k matches PySCF to < 1e-8 for hermi=1 and hermi=0."""
    gmol = gto.M(atom=_H2O, basis=basis)
    gmf = scf.RHF(gmol, nthreads=2)
    gmf.with_df = False
    nao = gmol.nao
    rng = np.random.default_rng(77)
    d_asym = rng.normal(size=(nao, nao))
    d_sym = 0.5 * (d_asym + d_asym.T)
    d_batch = np.stack([d_sym, d_asym, rng.normal(size=(nao, nao))], axis=0)

    vj1, vk1 = gmf.get_jk(gmol, d_sym, hermi=1)
    assert vj1 is not None and vk1 is not None
    assert vj1.shape == (nao, nao) and vk1.shape == (nao, nao)
    np.testing.assert_allclose(vj1, vj1.T, atol=1e-12)
    np.testing.assert_allclose(vk1, vk1.T, atol=1e-12)
    np.testing.assert_allclose(gmf.get_j(gmol, d_sym, hermi=1), vj1, atol=1e-12)
    np.testing.assert_allclose(gmf.get_k(gmol, d_sym, hermi=1), vk1, atol=1e-12)

    vj0, vk0 = gmf.get_jk(gmol, d_asym, hermi=0)
    assert vj0 is not None and vk0 is not None
    np.testing.assert_allclose(vj0, vj0.T, atol=1e-12)
    assert np.max(np.abs(vk0 - vk0.T)) > 1e-2

    vjb, vkb = gmf.get_jk(gmol, d_batch, hermi=0)
    assert vjb is not None and vkb is not None
    assert vjb.shape == (3, nao, nao) and vkb.shape == (3, nao, nao)
    np.testing.assert_allclose(vjb[0], vj1, atol=1e-12)
    np.testing.assert_allclose(vkb[0], vk1, atol=1e-12)
    np.testing.assert_allclose(vjb[1], vj0, atol=1e-12)
    np.testing.assert_allclose(vkb[1], vk0, atol=1e-12)

    if _HAS_PYSCF:
        pmol = pgto.M(atom=_H2O, basis=basis, verbose=0)
        pmf = pscf.RHF(pmol)
        pj1, pk1 = pmf.get_jk(pmol, d_sym, hermi=1)
        pj0, pk0 = pmf.get_jk(pmol, d_asym, hermi=0)
        pjb, pkb = pmf.get_jk(pmol, d_batch, hermi=0)
        assert np.max(np.abs(vj1 - pj1)) < 1e-8
        assert np.max(np.abs(vk1 - pk1)) < 1e-8
        assert np.max(np.abs(vj0 - pj0)) < 1e-8
        assert np.max(np.abs(vk0 - pk0)) < 1e-8
        assert np.max(np.abs(vjb - pjb)) < 1e-8
        assert np.max(np.abs(vkb - pkb)) < 1e-8


def test_get_jk_density_fit_and_validation() -> None:
    """Verify explicit density_fit().get_jk() path and input shape validation."""
    gmol = gto.M(atom=_H2O, basis="def2-svp")
    gdf = scf.RHF(gmol, nthreads=2).density_fit()
    nao = gmol.nao
    rng = np.random.default_rng(19)
    d_asym = rng.normal(size=(nao, nao))
    vj, vk = gdf.get_jk(gmol, d_asym, hermi=0)
    assert vj is not None and vk is not None
    assert vj.shape == (nao, nao) and vk.shape == (nao, nao)
    np.testing.assert_allclose(vj, vj.T, atol=1e-12)
    gdef = scf.RHF(gmol, nthreads=2)
    vj_def, vk_def = gdef.get_jk(gmol, d_asym, hermi=0)
    assert vj_def is not None and vk_def is not None
    np.testing.assert_allclose(vj_def, vj, atol=1e-12)
    np.testing.assert_allclose(vk_def, vk, atol=1e-12)
    assert gdf.get_jk(gmol, d_asym, with_j=False, with_k=False) == (None, None)
    with pytest.raises(GDFTValidationError):
        gdf.get_jk(gmol, np.zeros((2, 2)))


def test_td_xy_and_nto_rks_and_uks() -> None:
    """Verify td.xy PySCF normalization and td.get_nto() for RHF/TDA, TDHF, and UKS/TDA."""
    gmol = gto.M(atom=_H2CO, basis="def2-svp")
    gmf = scf.RHF(gmol, nthreads=2).run()
    ovlp = gmf.get_ovlp()

    tda = tdscf.TDA(gmf, nstates=3).run()
    assert tda.converged and len(tda.xy) == 3
    for x_mat, y_mat in tda.xy:
        assert x_mat.shape == (8, gmol.nao - 8)
        assert y_mat.shape == x_mat.shape
        assert abs(float(np.sum(x_mat * x_mat)) - 0.5) < 1e-10
        assert float(np.max(np.abs(y_mat))) == 0.0

    weights, nto_coeff = tda.get_nto(state=1)
    assert abs(float(np.sum(weights)) - 1.0) < 1e-10
    assert np.all(weights[:-1] >= weights[1:] - 1e-12)
    assert nto_coeff.shape == (gmol.nao, gmol.nao)
    np.testing.assert_allclose(
        nto_coeff.T @ ovlp @ nto_coeff, np.eye(gmol.nao), atol=1e-6
    )

    if _HAS_PYSCF:
        pmol = pgto.M(atom=_H2CO, basis="def2-svp", verbose=0)
        pmf = pscf.RHF(pmol).run()
        ptda = ptdscf.TDA(pmf).run(nstates=3)
        pw, _ = ptda.get_nto(state=1)
        assert np.max(np.abs(weights - pw)) < 1e-4

    tdhf = tdscf.TDHF(gmf, nstates=3).run()
    assert tdhf.converged and len(tdhf.xy) == 3
    for x_mat, y_mat in tdhf.xy:
        norm = float(np.sum(x_mat * x_mat - y_mat * y_mat))
        assert abs(norm - 0.5) < 1e-8
        assert float(np.sum(y_mat * y_mat)) > 0.0

    umol = gto.M(atom=_OH, basis="def2-svp", spin=1)
    umf = dft.UKS(umol, xc="pbe", nthreads=2).run()
    utda = tdscf.TDA(umf, nstates=2).run()
    assert utda.converged and len(utda.xy) == 2
    for (xa, xb), (ya, yb) in utda.xy:
        assert abs(float(np.sum(xa * xa) + np.sum(xb * xb)) - 1.0) < 1e-10
        assert float(np.max(np.abs(ya))) == 0.0 and float(np.max(np.abs(yb))) == 0.0
    (wa, wb), (ca, cb) = utda.get_nto(state=1)
    assert abs(float(np.sum(wa) + np.sum(wb)) - 1.0) < 1e-10
    assert ca.shape == (umol.nao, umol.nao) and cb.shape == (umol.nao, umol.nao)

    with pytest.raises(GDFTValidationError):
        tda.get_nto(state=99)


def test_td_ris_singlet_triplet_and_speedup() -> None:
    """Verify TDA/TDDFT with ris=True reuses converged SCF orbitals, populates xy/NTO, and accelerates over full TDA."""
    mol = gto.M(atom=_C6H6, basis="6-31g*")
    mf = dft.RKS(mol, xc="b3lyp", nthreads=2).run()
    assert mf.converged

    t0 = time.perf_counter()
    td_full = mf.TDA(nstates=3, singlet=True).run()
    t_full = time.perf_counter() - t0

    t0 = time.perf_counter()
    td_ris_s = mf.TDA(nstates=3, singlet=True, ris=True).run()
    t_ris_s = time.perf_counter() - t0

    td_ris_t = tdscf.TDA(mf, nstates=3, singlet=False, ris=True).run()
    tdd_ris_s = mf.TDDFT(nstates=3, singlet=True, ris=True).run()

    assert (
        td_full.converged
        and td_ris_s.converged
        and td_ris_t.converged
        and tdd_ris_s.converged
    )
    assert t_ris_s < t_full
    assert len(td_ris_s.xy) == 3 and len(td_ris_t.xy) == 3 and len(tdd_ris_s.xy) == 3
    assert np.all(td_ris_t.mult == 3)
    assert np.all(td_ris_s.mult == 1)
    assert abs(float(np.sum(td_ris_s.xy[0][0] ** 2)) - 0.5) < 1e-10
    assert (
        abs(float(np.sum(tdd_ris_s.xy[0][0] ** 2 - tdd_ris_s.xy[0][1] ** 2)) - 0.5)
        < 1e-8
    )
    w_ris, c_ris = td_ris_s.get_nto(state=1)
    assert abs(float(np.sum(w_ris)) - 1.0) < 1e-10 and c_ris.shape == (mol.nao, mol.nao)
