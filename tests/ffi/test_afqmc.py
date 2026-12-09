"""In-memory verification tests for C11 float64 phaseless AFQMC."""

from __future__ import annotations

import numpy as np
import pytest
from gdft import gto, scf
from gdft._intor import build_df_factors
from gdft.afqmc import AFQMC
from gdft.errors import GDFTError


def _pyscf_fci_cc(atom: str, basis: str, spin: int = 0) -> tuple[float, float, float]:
    """Return (e_hf, e_fci, e_ccsdt) from PySCF oracle in memory."""
    from pyscf import cc, fci
    from pyscf import gto as pgto
    from pyscf import scf as pscf

    pmol = pgto.M(atom=atom, basis=basis, spin=spin, verbose=0)
    pmf = pscf.RHF(pmol) if spin == 0 else pscf.UHF(pmol)
    pmf.conv_tol = 1e-12
    e_hf = float(pmf.kernel())

    e_fci = float(fci.FCI(pmf).kernel()[0]) if spin == 0 else e_hf
    if spin == 0 and pmol.nelectron >= 2:
        mycc = cc.CCSD(pmf)
        mycc.conv_tol = 1e-10
        mycc.kernel()
        et = float(mycc.ccsd_t()) if pmol.nelectron > 2 else 0.0
        e_ccsdt = float(mycc.e_tot) + et
    else:
        e_ccsdt = e_fci
    return e_hf, e_fci, e_ccsdt


def _exact_mo_chol(mf_gdft) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Build exact 3-index Cholesky vectors in MO basis via eigendecomposition of MO ERI."""
    from pyscf import ao2mo
    from pyscf import gto as pgto
    from pyscf import scf as pscf

    mol = mf_gdft.mol
    coords = mol.atom_coords(unit="Angstrom")
    atoms = [
        (mol.atom_pure_symbol(i), tuple(float(x) for x in coords[i]))
        for i in range(mol.natm)
    ]
    pmol = pgto.M(
        atom=atoms, basis=mol.basis, charge=mol.charge, spin=mol.spin, verbose=0
    )
    pmf = pscf.RHF(pmol)
    pmf.conv_tol = 1e-12
    pmf.kernel()
    c = np.asarray(pmf.mo_coeff, dtype=np.float64)
    nmo = c.shape[1]
    h1 = np.ascontiguousarray(c.T @ pmf.get_hcore() @ c, dtype=np.float64)
    eri = ao2mo.restore(1, ao2mo.full(pmol, c), nmo).reshape(nmo * nmo, nmo * nmo)
    w, v = np.linalg.eigh(eri)
    mask = w > 1e-13
    chol = (v[:, mask] * np.sqrt(w[mask])[None, :]).T.reshape(-1, nmo, nmo)
    return (
        h1,
        np.ascontiguousarray(chol, dtype=np.float64),
        float(pmol.energy_nuc()),
        float(pmf.e_tot),
    )


def _df_hf_energy(mf) -> float:
    """Compute exact HF energy evaluated with gdft's 3-center DF integrals."""
    mol = mf.mol
    df_b = build_df_factors(mol)
    hcore = np.asarray(mf.get_hcore(), dtype=np.float64)
    dm = mf.make_rdm1()
    if isinstance(dm, np.ndarray) and dm.ndim == 2:
        vj = np.einsum("gij,kl,gkl->ij", df_b, dm, df_b)
        vk = np.einsum("gik,kl,glj->ij", df_b, dm, df_b)
        return float(
            mol.energy_nuc()
            + np.einsum("ij,ji->", hcore, dm)
            + 0.5 * np.einsum("ij,ji->", vj - 0.5 * vk, dm)
        )
    dma, dmb = np.asarray(dm[0], dtype=np.float64), np.asarray(dm[1], dtype=np.float64)
    dmt = dma + dmb
    vj = np.einsum("gij,kl,gkl->ij", df_b, dmt, df_b)
    vka = np.einsum("gik,kl,glj->ij", df_b, dma, df_b)
    vkb = np.einsum("gik,kl,glj->ij", df_b, dmb, df_b)
    e2 = 0.5 * (
        np.einsum("ij,ji->", vj, dmt)
        - np.einsum("ij,ji->", vka, dma)
        - np.einsum("ij,ji->", vkb, dmb)
    )
    return float(mol.energy_nuc() + np.einsum("ij,ji->", hcore, dmt) + e2)


def test_local_energy_rhf_exact() -> None:
    """Verify single-walker local energy at |Phi> = |Psi_T> matches exact RHF to < 1e-11 Ha."""
    mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="cc-pvdz")
    mf = scf.RHF(mol).run()
    h1, chol, enuc, e_hf_exact = _exact_mo_chol(mf)

    af = AFQMC(mf, h1=h1, chol_re=chol, enuc=enuc)
    el, ov = af.local_energy()
    assert abs(ov - 1.0) < 1e-13
    assert abs(el.imag) < 1e-13
    assert abs(el.real - e_hf_exact) < 1e-11


def test_local_energy_df_rhf_exact() -> None:
    """Verify DF-backed single-walker local energy matches exact DF-RHF to < 1e-11 Ha."""
    mol = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="sto-3g")
    mf = scf.RHF(mol).run()
    e_df_hf = _df_hf_energy(mf)
    af = AFQMC(mf)
    el, ov = af.local_energy()
    assert abs(ov - 1.0) < 1e-13
    assert abs(el.imag) < 1e-13
    assert abs(el.real - e_df_hf) < 1e-11


def test_local_energy_multidet_h2_exact() -> None:
    """Verify 2-determinant stretched H2 local energy matches exact CAS(2,2) CI to < 1e-11 Ha."""
    mol = gto.M(atom="H 0 0 0; H 0 0 2.0", basis="cc-pvdz")
    mf = scf.RHF(mol).run()
    h1, chol, enuc, _ = _exact_mo_chol(mf)

    eri = np.einsum("gpq,grs->pqrs", chol, chol)
    h00 = enuc + 2.0 * h1[0, 0] + eri[0, 0, 0, 0]
    h11 = enuc + 2.0 * h1[1, 1] + eri[1, 1, 1, 1]
    h01 = eri[0, 1, 0, 1]
    evals, evecs = np.linalg.eigh(np.array([[h00, h01], [h01, h11]]))
    e_cas_exact = float(evals[0])
    det_c = evecs[:, 0]
    det_a = np.array([[0], [1]], dtype=np.int64)
    det_b = np.array([[0], [1]], dtype=np.int64)

    af = AFQMC(
        mf, h1=h1, chol_re=chol, enuc=enuc, det_a=det_a, det_b=det_b, det_c=det_c
    )
    el, ov = af.local_energy()
    assert abs(ov.real - det_c[0]) < 1e-13
    assert abs(el.imag) < 1e-13
    assert abs(el.real - e_cas_exact) < 1e-11


def test_local_energy_uhf_exact() -> None:
    """Verify open-shell UHF trial local energy matches exact DF-UHF energy to < 1e-11 Ha."""
    mol = gto.M(atom="Li 0 0 0", basis="sto-3g", spin=1)
    mf = scf.UHF(mol).run()
    e_df_uhf = _df_hf_energy(mf)
    af = AFQMC(mf)
    el, ov = af.local_energy()
    assert abs(ov - 1.0) < 1e-13
    assert abs(el.imag) < 1e-13
    assert abs(el.real - e_df_uhf) < 1e-11


def test_deterministic_seed_threads() -> None:
    """Verify bit-exact reproducibility for identical seed across thread counts."""
    mol = gto.M(atom="He 0 0 0", basis="cc-pvdz")
    mf = scf.RHF(mol).run()
    a1 = AFQMC(
        mf,
        n_walkers=32,
        n_blocks=16,
        n_steps_block=8,
        n_equil_blocks=4,
        seed=12345,
        nthreads=1,
    ).run()
    a2 = AFQMC(
        mf,
        n_walkers=32,
        n_blocks=16,
        n_steps_block=8,
        n_equil_blocks=4,
        seed=12345,
        nthreads=4,
    ).run()
    assert a1.e_tot == a2.e_tot
    assert a1.e_err == a2.e_err
    assert np.array_equal(a1.e_blocks, a2.e_blocks)


@pytest.mark.parametrize(
    ("name", "atom", "basis", "n_walkers", "n_blocks", "n_equil"),
    [
        ("he_dz", "He 0 0 0", "cc-pvdz", 128, 64, 16),
        ("h2_eq_dz", "H 0 0 0; H 0 0 0.74", "cc-pvdz", 128, 64, 32),
        ("lih_sto3g", "Li 0 0 0; H 0 0 1.595", "sto-3g", 128, 64, 32),
        (
            "h2o_sto3g",
            "O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587",
            "sto-3g",
            128,
            64,
            16,
        ),
    ],
)
def test_afqmc_fci_oracle(
    name: str,
    atom: str,
    basis: str,
    n_walkers: int,
    n_blocks: int,
    n_equil: int,
) -> None:
    """Verify phaseless AFQMC energy matches PySCF FCI within 3*stderr and < 2 mHa."""
    _, e_fci, _ = _pyscf_fci_cc(atom, basis)
    mol = gto.M(atom=atom, basis=basis)
    mf = scf.RHF(mol).run()
    af = AFQMC(
        mf,
        n_walkers=n_walkers,
        n_blocks=n_blocks,
        n_steps_block=16,
        n_equil_blocks=n_equil,
        seed=42,
    ).run()
    err = abs(af.e_tot - e_fci)
    assert err < max(3.0 * af.e_err, 5e-4), (
        f"{name}: afqmc={af.e_tot:.6f} +/- {af.e_err:.6f} vs fci={e_fci:.6f}"
    )
    assert err < 2e-3, f"{name}: |dE|={err:.6f} Ha >= 2 mHa"


def test_stretched_h2_multidet_variance() -> None:
    """Verify stretched H2 (R=2.0 A) matches FCI and multi-det trial lowers statistical variance."""
    atom = "H 0 0 0; H 0 0 2.0"
    basis = "cc-pvdz"
    _, e_fci, _ = _pyscf_fci_cc(atom, basis)

    mol = gto.M(atom=atom, basis=basis)
    mf = scf.RHF(mol).run()
    h1, chol, enuc, _ = _exact_mo_chol(mf)

    af_rhf = AFQMC(
        mf,
        h1=h1,
        chol_re=chol,
        enuc=enuc,
        n_walkers=128,
        n_blocks=64,
        n_steps_block=16,
        n_equil_blocks=16,
        seed=42,
    ).run()

    eri = np.einsum("gpq,grs->pqrs", chol, chol)
    h00 = enuc + 2.0 * h1[0, 0] + eri[0, 0, 0, 0]
    h11 = enuc + 2.0 * h1[1, 1] + eri[1, 1, 1, 1]
    h01 = eri[0, 1, 0, 1]
    _, evecs = np.linalg.eigh(np.array([[h00, h01], [h01, h11]]))
    det_a = np.array([[0], [1]], dtype=np.int64)
    det_b = np.array([[0], [1]], dtype=np.int64)
    det_c = evecs[:, 0]

    af_md = AFQMC(
        mf,
        h1=h1,
        chol_re=chol,
        enuc=enuc,
        det_a=det_a,
        det_b=det_b,
        det_c=det_c,
        n_walkers=128,
        n_blocks=64,
        n_steps_block=16,
        n_equil_blocks=16,
        seed=42,
    ).run()

    err_md = abs(af_md.e_tot - e_fci)
    assert err_md < max(3.0 * af_md.e_err, 5e-4)
    assert err_md < 2e-3
    assert af_md.e_err < af_rhf.e_err


def test_afqmc_validation_errors() -> None:
    """Verify invalid AFQMC configuration parameters fail cleanly with GDFTError."""
    mol = gto.M(atom="He 0 0 0", basis="sto-3g")
    mf = scf.RHF(mol).run()
    with pytest.raises(GDFTError):
        AFQMC(mf, n_walkers=0).run()
    with pytest.raises(GDFTError):
        AFQMC(mf, dt=-0.01).run()
    with pytest.raises(GDFTError):
        AFQMC(mf, orth_cut=0.0).run()
    with pytest.raises(GDFTError):
        AFQMC(mf, lu_pivot_cut=-1e-15).run()
    af = AFQMC(mf)
    assert af.taylor_order == 8
    assert af.orth_cut == 1e-6
    assert af.lu_pivot_cut == 1e-15
