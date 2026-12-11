"""In-memory PySCF oracle verification and stress tests for C11 ALMO-EDA and ETS-NOCV."""

from __future__ import annotations

import gdft
import numpy as np
import pytest
from gdft.almo import ALMOEDA, ETSNOCV
from gdft.errors import GDFTValidationError
from pyscf import dft as pyscf_dft
from pyscf import gto as pyscf_gto
from pyscf import lib as pyscf_lib
from pyscf import scf as pyscf_scf

WATER_DIMER = [
    ("O", (0.000000, 0.000000, 0.000000)),
    ("H", (0.757000, 0.586000, 0.000000)),
    ("H", (-0.757000, 0.586000, 0.000000)),
    ("O", (0.000000, 0.000000, 2.910000)),
    ("H", (0.000000, 0.757000, 3.496000)),
    ("H", (0.000000, -0.757000, 3.496000)),
]

NH3_BH3 = [
    ("N", (0.000000, 0.000000, 0.000000)),
    ("H", (0.942000, 0.000000, -0.376000)),
    ("H", (-0.471000, 0.815796, -0.376000)),
    ("H", (-0.471000, -0.815796, -0.376000)),
    ("B", (0.000000, 0.000000, 1.660000)),
    ("H", (-1.168000, 0.000000, 1.985000)),
    ("H", (0.584000, 1.011518, 1.985000)),
    ("H", (0.584000, -1.011518, 1.985000)),
]

NH3_BH3_TIGHT = [
    ("N", (0.000000, 0.000000, 0.000000)),
    ("H", (0.942000, 0.000000, -0.376000)),
    ("H", (-0.471000, 0.815796, -0.376000)),
    ("H", (-0.471000, -0.815796, -0.376000)),
    ("B", (0.000000, 0.000000, 1.350000)),
    ("H", (-1.168000, 0.000000, 1.675000)),
    ("H", (0.584000, 1.011518, 1.675000)),
    ("H", (0.584000, -1.011518, 1.675000)),
]

ASYM_H2O_NH3 = [
    ("O", (0.000000, 0.000000, 0.000000)),
    ("H", (0.958000, 0.042000, 0.115000)),
    ("H", (-0.231000, 0.918000, -0.145000)),
    ("N", (2.870000, 0.210000, 0.340000)),
    ("H", (3.290000, -0.680000, 0.560000)),
    ("H", (3.120000, 0.840000, 1.090000)),
    ("H", (3.240000, 0.570000, -0.530000)),
]

WATER_TRIMER = [
    ("O", (0.000000, 0.000000, 0.000000)),
    ("H", (0.760000, 0.580000, 0.050000)),
    ("H", (-0.740000, 0.590000, -0.060000)),
    ("O", (2.820000, 0.150000, 0.120000)),
    ("H", (2.510000, 1.050000, 0.290000)),
    ("H", (3.760000, 0.140000, 0.320000)),
    ("O", (1.350000, 2.550000, 0.380000)),
    ("H", (0.720000, 1.840000, 0.210000)),
    ("H", (1.420000, 2.790000, 1.310000)),
]


def _sym_inv_sqrt(
    mat: np.ndarray, cut: float = 1e-12
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    w, v = np.linalg.eigh(0.5 * (mat + mat.T))
    inv = (v * np.where(w > cut, 1.0 / w, 0.0)) @ v.T
    isq = (v * np.where(w > cut, 1.0 / np.sqrt(np.maximum(w, cut)), 0.0)) @ v.T
    sq = (v * np.sqrt(np.maximum(w, 0.0))) @ v.T
    return inv, isq, sq


def _pyscf_almo_oracle(
    atoms: list[tuple[str, tuple[float, float, float]]],
    frags: list[list[int]],
    basis: str = "def2-svp",
    xc: str | None = None,
    auxbasis: str = "def2-universal-jkfit",
    ts_quad_pts: int = 4,
) -> dict[str, object]:
    """Independent PySCF reference for ALMO-EDA (MI-SCF) and ETS-NOCV."""
    mol = pyscf_gto.M(atom=atoms, basis=basis, symmetry=False, verbose=0)
    if xc is None:
        mf = pyscf_scf.RHF(mol).density_fit(auxbasis=auxbasis)
    else:
        mf = pyscf_dft.RKS(mol).density_fit(auxbasis=auxbasis)
        mf.xc = xc
        mf.grids.level = 5
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-10
    mf.max_cycle = 128
    e_full = float(mf.kernel())
    assert mf.converged
    dm_full = np.asarray(mf.make_rdm1(), dtype=np.float64)
    s_ovlp = np.asarray(mol.intor("int1e_ovlp"), dtype=np.float64)
    h_core = np.asarray(mf.get_hcore(), dtype=np.float64)
    enuc = float(mol.energy_nuc())
    nao = mol.nao
    nocc = mol.nelectron // 2

    ao_slices = mol.aoslice_by_atom()
    frag_aos: list[np.ndarray] = []
    frag_noccs: list[int] = []
    frag_e: list[float] = []
    t_frz = np.zeros((nao, nocc), dtype=np.float64)
    occ_off = 0
    for fatms in frags:
        f_atoms = [atoms[a] for a in fatms]
        fmol = pyscf_gto.M(atom=f_atoms, basis=basis, symmetry=False, verbose=0)
        if xc is None:
            fmf = pyscf_scf.RHF(fmol).density_fit(auxbasis=auxbasis)
        else:
            fmf = pyscf_dft.RKS(fmol).density_fit(auxbasis=auxbasis)
            fmf.xc = xc
            fmf.grids.level = 5
        fmf.conv_tol = 1e-12
        fmf.conv_tol_grad = 1e-10
        fmf.max_cycle = 128
        ef = float(fmf.kernel())
        assert fmf.converged
        frag_e.append(ef)
        aos = np.concatenate(
            [np.arange(ao_slices[a, 2], ao_slices[a, 3]) for a in fatms]
        )
        frag_aos.append(aos)
        nox = fmol.nelectron // 2
        frag_noccs.append(nox)
        t_frz[np.ix_(aos, np.arange(occ_off, occ_off + nox))] = fmf.mo_coeff[:, :nox]
        occ_off += nox

    e_iso = float(sum(frag_e))

    def eval_dm(t_mat: np.ndarray) -> np.ndarray:
        sig = t_mat.T @ s_ovlp @ t_mat
        sig_inv, _, _ = _sym_inv_sqrt(sig)
        return 2.0 * (t_mat @ sig_inv @ t_mat.T)

    dm_frz = eval_dm(t_frz)
    vhf_frz = mf.get_veff(mol, dm_frz)
    e_frz_tot = float(mf.energy_tot(dm_frz, h_core, vhf_frz))

    t_cur = t_frz.copy()
    e_mi_tot = e_frz_tot
    diis = pyscf_lib.diis.DIIS()
    diis.space = 8
    for _ in range(128):
        dm_cur = eval_dm(t_cur)
        vhf = mf.get_veff(mol, dm_cur)
        f_cur = h_core + np.asarray(vhf, dtype=np.float64)
        e_mi_tot = float(mf.energy_tot(dm_cur, h_core, vhf))
        errs = []
        o0 = 0
        for x, aos in enumerate(frag_aos):
            nox = frag_noccs[x]
            cols_bar = [c for c in range(nocc) if c < o0 or c >= o0 + nox]
            t_bar = t_cur[:, cols_bar]
            st_bar = s_ovlp @ t_bar
            sig_bar_inv, _, _ = _sym_inv_sqrt(t_bar.T @ st_bar)
            q_bar = np.eye(nao) - st_bar @ sig_bar_inv @ t_bar.T
            q_x = q_bar[aos, :]
            s_proj = q_x @ s_ovlp @ q_x.T
            f_proj = q_x @ f_cur @ q_x.T
            f_proj = 0.5 * (f_proj + f_proj.T)
            _, x_mat, _ = _sym_inv_sqrt(s_proj)
            c_raw = t_cur[np.ix_(aos, np.arange(o0, o0 + nox))]
            _, m_isq, _ = _sym_inv_sqrt(c_raw.T @ s_proj @ c_raw)
            c_norm = c_raw @ m_isq
            d_x = c_norm @ c_norm.T
            err = x_mat.T @ (f_proj @ d_x @ s_proj - s_proj @ d_x @ f_proj) @ x_mat
            errs.append(err.ravel())
            o0 += nox
        err_vec = np.concatenate(errs)
        max_g = float(np.max(np.abs(err_vec)))
        if max_g < 1e-10:
            break
        f_use = diis.update(f_cur, xerr=err_vec)
        t_next = np.zeros_like(t_cur)
        o0 = 0
        for x, aos in enumerate(frag_aos):
            nox = frag_noccs[x]
            cols_bar = [c for c in range(nocc) if c < o0 or c >= o0 + nox]
            t_bar = t_cur[:, cols_bar]
            st_bar = s_ovlp @ t_bar
            sig_bar_inv, _, _ = _sym_inv_sqrt(t_bar.T @ st_bar)
            q_bar = np.eye(nao) - st_bar @ sig_bar_inv @ t_bar.T
            q_x = q_bar[aos, :]
            s_proj = q_x @ s_ovlp @ q_x.T
            f_proj = q_x @ f_use @ q_x.T
            f_proj = 0.5 * (f_proj + f_proj.T)
            _, x_mat, _ = _sym_inv_sqrt(s_proj)
            _, u = np.linalg.eigh(x_mat.T @ f_proj @ x_mat)
            c_new = x_mat @ u[:, :nox]
            t_next[np.ix_(aos, np.arange(o0, o0 + nox))] = c_new
            o0 += nox
        t_cur = t_next

    dm_mi = eval_dm(t_cur)
    e_mi_tot = float(mf.energy_tot(dm_mi, h_core, mf.get_veff(mol, dm_mi)))

    nodes_m11, wts_m11 = np.polynomial.legendre.leggauss(ts_quad_pts)
    nodes = 0.5 * (nodes_m11 + 1.0)
    wts = 0.5 * wts_m11
    f_ts = np.zeros_like(h_core)
    for lam, wq in zip(nodes, wts):
        dm_l = (1.0 - lam) * dm_frz + lam * dm_full
        f_ts += wq * (h_core + np.asarray(mf.get_veff(mol, dm_l), dtype=np.float64))

    _, s_isq, s_sq = _sym_inv_sqrt(s_ovlp)
    dp = dm_full - dm_frz
    m_mat = s_sq @ dp @ s_sq
    m_mat = 0.5 * (m_mat + m_mat.T)
    w_nocv, v_nocv = np.linalg.eigh(m_mat)
    psi = s_isq @ v_nocv
    f_diag = np.einsum("mi,mn,ni->i", psi, f_ts, psi)
    npairs = nao // 2
    pair_nu = np.array([0.5 * (w_nocv[nao - 1 - p] - w_nocv[p]) for p in range(npairs)])
    pair_de = np.array(
        [
            w_nocv[nao - 1 - p] * f_diag[nao - 1 - p] + w_nocv[p] * f_diag[p]
            for p in range(npairs)
        ]
    )

    return {
        "e_iso": e_iso,
        "e_frz_tot": e_frz_tot,
        "e_mi_tot": e_mi_tot,
        "e_full": e_full,
        "e_int": e_full - e_iso,
        "e_frz": e_frz_tot - e_iso,
        "e_pol": e_mi_tot - e_frz_tot,
        "e_ct": e_full - e_mi_tot,
        "e_orb": e_full - e_frz_tot,
        "pair_nu": pair_nu,
        "pair_de": pair_de,
        "enuc": enuc,
        "ovlp": s_ovlp,
        "dm_frz": dm_frz,
        "dm_full": dm_full,
        "fock_ts": f_ts,
    }


def _gdft_mf(
    atoms: list[tuple[str, tuple[float, float, float]]], basis: str, xc: str | None
):
    mol = gdft.gto.M(atom=atoms, basis=basis, unit="Angstrom")
    if xc is None:
        return gdft.scf.RHF(mol)
    mf = gdft.dft.RKS(mol, xc=xc)
    mf.grid_level = 5
    return mf


def _assert_sum_rules(res) -> None:
    assert res.mi_converged
    assert res.mi_grad < 1e-9
    assert abs((res.e_frz + res.e_pol + res.e_ct) - res.e_int) < 1e-10
    assert abs(res.nocv_trace) < 1e-12
    assert abs(res.e_orb_sum - res.e_orb) < 1e-8
    assert res.e_pol <= 1e-10
    assert res.e_ct <= 1e-10
    assert abs(float(np.sum(res.ct_mat)) + res.e_ct_ho - res.e_ct) < 1e-12
    assert np.all(np.diag(res.ct_mat) == 0.0)


@pytest.mark.parametrize("xc", [None, "pbe", "b3lyp"])
def test_water_dimer_oracle(xc: str | None) -> None:
    """Verify ALMO-EDA and ETS-NOCV on (H2O)2 (RHF, PBE, B3LYP) against PySCF."""
    frags = [[0, 1, 2], [3, 4, 5]]
    mf = _gdft_mf(WATER_DIMER, "def2-svp", xc)
    res = ALMOEDA(mf, frags).kernel()
    ref = _pyscf_almo_oracle(WATER_DIMER, frags, basis="def2-svp", xc=xc)

    _assert_sum_rules(res)
    tol = 1e-6
    assert abs(res.e_int - ref["e_int"]) < tol
    assert abs(res.e_frz - ref["e_frz"]) < tol
    assert abs(res.e_pol - ref["e_pol"]) < tol
    assert abs(res.e_ct - ref["e_ct"]) < tol
    assert abs(res.e_orb - ref["e_orb"]) < tol
    assert np.max(np.abs(res.nocv_pair_nu[:4] - ref["pair_nu"][:4])) < 1e-5
    assert np.max(np.abs(res.nocv_pair_de[:4] - ref["pair_de"][:4])) < tol

    ets = ETSNOCV.decompose(ref["ovlp"], ref["dm_frz"], ref["dm_full"], ref["fock_ts"])
    assert abs(ets.e_orb_sum - float(np.sum(ref["pair_de"]))) < 1e-10
    assert np.max(np.abs(ets.pair_nu - ref["pair_nu"])) < 1e-12
    assert np.max(np.abs(ets.pair_de - ref["pair_de"])) < 1e-10


@pytest.mark.parametrize("xc", [None, "pbe"])
def test_nh3_bh3_donor_acceptor(xc: str | None) -> None:
    """Verify strong donor-acceptor CT, COV directionality, and dominant NOCV pair on NH3...BH3."""
    frags = [[0, 1, 2, 3], [4, 5, 6, 7]]
    mf = _gdft_mf(NH3_BH3, "def2-svp", xc)
    res = ALMOEDA(mf, frags).kernel()
    ref = _pyscf_almo_oracle(NH3_BH3, frags, basis="def2-svp", xc=xc)

    _assert_sum_rules(res)
    tol_grid = 1e-6 if xc is None else 5e-6
    assert abs(res.e_int - ref["e_int"]) < tol_grid
    assert abs(res.e_frz - ref["e_frz"]) < tol_grid
    assert abs(res.e_pol - ref["e_pol"]) < 1e-6
    assert abs(res.e_ct - ref["e_ct"]) < 1e-6
    assert res.ct_mat[0, 1] < res.ct_mat[1, 0]
    assert res.ct_q[0, 1] > res.ct_q[1, 0]
    assert res.nocv_pair_nu[0] > 0.3
    assert res.nocv_pair_de[0] < -0.05
    assert abs(res.nocv_pair_nu[0] - ref["pair_nu"][0]) < 1e-5
    assert abs(res.nocv_pair_de[0] - ref["pair_de"][0]) < 2e-6


@pytest.mark.parametrize("xc", [None, "pbe"])
def test_asym_c1_h2o_nh3(xc: str | None) -> None:
    """Verify ALMO-EDA and ETS-NOCV on a strictly asymmetric C1 H2O...NH3 dimer."""
    frags = [[0, 1, 2], [3, 4, 5, 6]]
    mf = _gdft_mf(ASYM_H2O_NH3, "def2-svp", xc)
    res = ALMOEDA(mf, frags).kernel()
    ref = _pyscf_almo_oracle(ASYM_H2O_NH3, frags, basis="def2-svp", xc=xc)

    _assert_sum_rules(res)
    assert abs(res.e_int - ref["e_int"]) < 1e-6
    assert abs(res.e_frz - ref["e_frz"]) < 1e-6
    assert abs(res.e_pol - ref["e_pol"]) < 1e-6
    assert abs(res.e_ct - ref["e_ct"]) < 1e-6
    assert np.max(np.abs(res.nocv_pair_de[:4] - ref["pair_de"][:4])) < 1e-6


@pytest.mark.parametrize("xc", [None, "pbe"])
def test_water_trimer_multifrag(xc: str | None) -> None:
    """Verify 3-fragment (H2O)3 ALMO-EDA, COV matrix, and ETS-NOCV against PySCF."""
    frags = [[0, 1, 2], [3, 4, 5], [6, 7, 8]]
    mf = _gdft_mf(WATER_TRIMER, "def2-svp", xc)
    res = ALMOEDA(mf, frags).kernel()
    ref = _pyscf_almo_oracle(WATER_TRIMER, frags, basis="def2-svp", xc=xc)

    _assert_sum_rules(res)
    assert res.nfrag == 3
    assert res.frag_e.shape == (3,)
    assert res.ct_mat.shape == (3, 3)
    assert abs(res.e_int - ref["e_int"]) < 1e-6
    assert abs(res.e_frz - ref["e_frz"]) < 1e-6
    assert abs(res.e_pol - ref["e_pol"]) < 1e-6
    assert abs(res.e_ct - ref["e_ct"]) < 1e-6


def test_tight_nh3_bh3_stress() -> None:
    """Stress-test MI-SCF convergence and anti-oscillation on compressed NH3...BH3 (R_NB = 1.35 A)."""
    frag_ids = [0, 0, 0, 0, 1, 1, 1, 1]
    mf = _gdft_mf(NH3_BH3_TIGHT, "def2-svp", "pbe")
    res = ALMOEDA(mf, frag_ids).kernel()
    ref = _pyscf_almo_oracle(
        NH3_BH3_TIGHT, [[0, 1, 2, 3], [4, 5, 6, 7]], basis="def2-svp", xc="pbe"
    )

    _assert_sum_rules(res)
    assert abs(res.e_int - ref["e_int"]) < 5e-6
    assert abs(res.e_frz - ref["e_frz"]) < 5e-6
    assert abs(res.e_pol - ref["e_pol"]) < 2e-6
    assert abs(res.e_ct - ref["e_ct"]) < 1e-6

    ets_res = ETSNOCV(mf, frag_ids).kernel()
    assert abs(ets_res.e_orb_sum - res.e_orb_sum) < 1e-11
    assert abs(ets_res.nocv_trace) < 1e-12


def test_almo_validation() -> None:
    """Verify strict input validation for malformed fragment specifications."""
    mf = _gdft_mf(WATER_DIMER, "sto-3g", None)
    with pytest.raises(GDFTValidationError):
        ALMOEDA(mf, [[0, 1, 2, 3, 4, 5]])
    with pytest.raises(GDFTValidationError):
        ALMOEDA(mf, [[0, 1, 2], [2, 3, 4, 5]])
    with pytest.raises(GDFTValidationError):
        ALMOEDA(mf, [[0, 1, 2], [3, 4]])
    with pytest.raises(GDFTValidationError):
        ALMOEDA(mf, [[0, 1, 2], [3, 4, 5]], frag_charges=[0])


def test_almo_cfg_parity() -> None:
    """Verify 100% C-to-Python parity between gdft_almo_cfg_init and ALMOEDA defaults."""
    import ctypes

    from gdft import _ffi as ffi
    from gdft._bridge import require_lib_gdft

    c_cfg = ffi.gdft_almo_cfg()
    require_lib_gdft().gdft_almo_cfg_init(ctypes.byref(c_cfg))
    mf = _gdft_mf(WATER_DIMER, "sto-3g", None)
    almo = ALMOEDA(mf, [[0, 1, 2], [3, 4, 5]])
    for name, _ in ffi.gdft_almo_cfg._fields_:
        assert hasattr(almo, name), f"ALMOEDA missing gdft_almo_cfg field {name}"
        assert getattr(almo, name) == getattr(c_cfg, name), (
            f"Default mismatch for {name}"
        )
