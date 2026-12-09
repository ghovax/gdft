"""In-memory PySCF oracle verification for C11 SAPT0, SAPT2+(3), and F-SAPT0."""

from __future__ import annotations

import gdft
import numpy as np
import pytest
from gdft.errors import GDFTValidationError
from gdft.sapt import FSAPT, SAPT
from pyscf import cc
from pyscf import gto as pyscf_gto
from pyscf import mp as pyscf_mp
from pyscf import scf as pyscf_scf


def _ghost_str(atom_str: str) -> str:
    lines = []
    for raw in atom_str.strip().splitlines():
        parts = raw.split()
        if parts:
            lines.append(f"X-{parts[0]} " + " ".join(parts[1:]))
    return "\n".join(lines)


def _core_count(mol: pyscf_gto.Mole) -> int:
    tot = 0
    for z in mol.atom_charges():
        zi = round(float(z))
        if zi <= 2:
            tot += 0
        elif zi <= 10:
            tot += 1
        elif zi <= 18:
            tot += 5
        else:
            tot += 9
    return tot


def _pyscf_sapt0_oracle(
    atom_a: str,
    atom_b: str,
    basis: str = "cc-pvdz",
    freeze_core: bool = True,
    df_b_override: np.ndarray | None = None,
) -> tuple[dict[str, float], dict[str, object]]:
    m_ab = pyscf_gto.M(atom=atom_a + "\n" + atom_b, basis=basis, unit="Bohr", verbose=0)
    m_a = pyscf_gto.M(
        atom=atom_a + "\n" + _ghost_str(atom_b), basis=basis, unit="Bohr", verbose=0
    )
    m_b = pyscf_gto.M(
        atom=_ghost_str(atom_a) + "\n" + atom_b, basis=basis, unit="Bohr", verbose=0
    )

    mf_ab = pyscf_scf.RHF(m_ab).run(conv_tol=1e-12)
    mf_a = pyscf_scf.RHF(m_a).run(conv_tol=1e-12)
    mf_b = pyscf_scf.RHF(m_b).run(conv_tol=1e-12)

    s_ao = m_ab.intor("int1e_ovlp")
    t_ao = m_ab.intor("int1e_kin")
    va_ao = m_a.intor("int1e_nuc")
    vb_ao = m_b.intor("int1e_nuc")

    nao = m_ab.nao
    if df_b_override is not None:
        df_b = np.ascontiguousarray(df_b_override, dtype=np.float64)
    else:
        eri_4c = m_ab.intor("int2e").reshape(nao * nao, nao * nao)
        evals, evecs = np.linalg.eigh(eri_4c)
        keep = evals > 1e-14
        df_b = np.ascontiguousarray(
            (evecs[:, keep] * np.sqrt(evals[keep])).T.reshape(-1, nao, nao),
            dtype=np.float64,
        )

    oa = int(np.sum(mf_a.mo_occ > 0.5))
    ob = int(np.sum(mf_b.mo_occ > 0.5))
    ca_o, ca_v = mf_a.mo_coeff[:, :oa], mf_a.mo_coeff[:, oa:]
    cb_o, cb_v = mf_b.mo_coeff[:, :ob], mf_b.mo_coeff[:, ob:]
    ea_o, ea_v = mf_a.mo_energy[:oa], mf_a.mo_energy[oa:]
    eb_o, eb_v = mf_b.mo_energy[:ob], mf_b.mo_energy[ob:]

    pa = ca_o @ ca_o.T
    pb = cb_o @ cb_o.T

    def get_j(p_mat: np.ndarray) -> np.ndarray:
        return np.einsum("qmn,q->mn", df_b, np.einsum("qmn,mn->q", df_b, p_mat))

    def get_k(p_mat: np.ndarray) -> np.ndarray:
        return np.einsum("qmr,rs,qns->mn", df_b, p_mat, df_b, optimize=True)

    ja, ka = get_j(pa), get_k(pa)
    jb, kb = get_j(pb), get_k(pb)
    wa = va_ao + 2.0 * ja
    wb = vb_ao + 2.0 * jb
    enuc_ab = m_ab.energy_nuc() - m_a.energy_nuc() - m_b.energy_nuc()

    e10_elst = float(
        enuc_ab
        + 2.0 * np.sum(pa * vb_ao)
        + 2.0 * np.sum(pb * va_ao)
        + 4.0 * np.sum(pa * jb)
    )

    c_occ = np.hstack([ca_o, cb_o])
    p_hl = c_occ @ np.linalg.inv(c_occ.T @ s_ao @ c_occ) @ c_occ.T
    h_ab = t_ao + va_ao + vb_ao
    e_hl = (
        m_ab.energy_nuc()
        + 2.0 * np.sum(p_hl * h_ab)
        + np.sum(p_hl * (2.0 * get_j(p_hl) - get_k(p_hl)))
    )
    e10_exch = float(e_hl - mf_a.e_tot - mf_b.e_tot - e10_elst)

    sab = ca_o.T @ s_ao @ cb_o
    ta2 = ca_o @ (sab @ sab.T) @ ca_o.T - cb_o @ sab.T @ ca_o.T
    tb2 = cb_o @ (sab.T @ sab) @ cb_o.T - ca_o @ sab @ cb_o.T
    dp1 = -ca_o @ sab @ cb_o.T - cb_o @ sab.T @ ca_o.T
    e10_exch_s2 = float(
        -2.0 * np.sum(pa * kb)
        + 2.0 * np.sum(ta2 * (wb - kb))
        + 2.0 * np.sum(tb2 * (wa - ka))
        + np.sum(dp1 * (2.0 * get_j(dp1) - get_k(dp1)))
    )

    def solve_cphf(
        co: np.ndarray,
        cv: np.ndarray,
        eo: np.ndarray,
        ev: np.ndarray,
        w_ext: np.ndarray,
    ) -> tuple[np.ndarray, float]:
        o_n, v_n = co.shape[1], cv.shape[1]
        w_ov = co.T @ w_ext @ cv
        b_ov = np.einsum("qmn,ma,nr->qar", df_b, co, cv)
        b_oo = np.einsum("qmn,ma,nb->qab", df_b, co, co)
        b_vv = np.einsum("qmn,mr,ns->qrs", df_b, cv, cv)
        amat = np.diag((ev[None, :] - eo[:, None]).ravel())
        amat += 4.0 * np.einsum("qar,qbs->arbs", b_ov, b_ov).reshape(
            o_n * v_n, o_n * v_n
        )
        amat -= np.einsum("qab,qrs->arbs", b_oo, b_vv).reshape(o_n * v_n, o_n * v_n)
        amat -= np.einsum("qas,qbr->arbs", b_ov, b_ov).reshape(o_n * v_n, o_n * v_n)
        c_sol = np.linalg.solve(amat, -w_ov.ravel()).reshape(o_n, v_n)
        return c_sol, float(2.0 * np.sum(w_ov * c_sol))

    ca_r, e_ind_a = solve_cphf(ca_o, ca_v, ea_o, ea_v, wb)
    cb_r, e_ind_b = solve_cphf(cb_o, cb_v, eb_o, eb_v, wa)
    e20_ind_r = e_ind_a + e_ind_b

    def hl_exch(ca_cur: np.ndarray, cb_cur: np.ndarray) -> float:
        pa_ = ca_cur @ ca_cur.T
        pb_ = cb_cur @ cb_cur.T
        ja_, ka_ = get_j(pa_), get_k(pa_)
        jb_, kb_ = get_j(pb_), get_k(pb_)
        ea_ = (
            m_a.energy_nuc()
            + 2.0 * np.sum(pa_ * (t_ao + va_ao))
            + np.sum(pa_ * (2.0 * ja_ - ka_))
        )
        eb_ = (
            m_b.energy_nuc()
            + 2.0 * np.sum(pb_ * (t_ao + vb_ao))
            + np.sum(pb_ * (2.0 * jb_ - kb_))
        )
        el_ = (
            enuc_ab
            + 2.0 * np.sum(pa_ * vb_ao)
            + 2.0 * np.sum(pb_ * va_ao)
            + 4.0 * np.sum(pa_ * jb_)
        )
        cc_ = np.hstack([ca_cur, cb_cur])
        phl_ = cc_ @ np.linalg.inv(cc_.T @ s_ao @ cc_) @ cc_.T
        ehl_ = (
            m_ab.energy_nuc()
            + 2.0 * np.sum(phl_ * h_ab)
            + np.sum(phl_ * (2.0 * get_j(phl_) - get_k(phl_)))
        )
        return float(ehl_ - ea_ - eb_ - el_)

    eps = 1e-6
    e20_exch_ind_r = float(
        0.5
        * (
            hl_exch(ca_o + eps * (ca_v @ ca_r.T), cb_o)
            - hl_exch(ca_o - eps * (ca_v @ ca_r.T), cb_o)
        )
        / (2.0 * eps)
        + 0.5
        * (
            hl_exch(ca_o, cb_o + eps * (cb_v @ cb_r.T))
            - hl_exch(ca_o, cb_o - eps * (cb_v @ cb_r.T))
        )
        / (2.0 * eps)
    )

    e_hf_int = float(mf_ab.e_tot - mf_a.e_tot - mf_b.e_tot)
    delta_hf = e_hf_int - (e10_elst + e10_exch + e20_ind_r + e20_exch_ind_r)

    fa = _core_count(m_a) if freeze_core else 0
    fb = _core_count(m_b) if freeze_core else 0
    ca_act, cb_act = ca_o[:, fa:], cb_o[:, fb:]
    ea_act, eb_act = ea_o[fa:], eb_o[fb:]

    b_ar = np.einsum("qmn,ma,nr->qar", df_b, ca_act, ca_v)
    b_bs = np.einsum("qmn,mb,ns->qbs", df_b, cb_act, cb_v)
    v_arbs = np.einsum("qar,qbs->arbs", b_ar, b_bs)
    denom = (
        ea_act[:, None, None, None]
        + eb_act[None, None, :, None]
        - ea_v[None, :, None, None]
        - eb_v[None, None, None, :]
    )
    t_disp = v_arbs / denom
    e20_disp = float(4.0 * np.sum(v_arbs * t_disp))

    srb = ca_v.T @ s_ao @ cb_o
    sas = ca_o.T @ s_ao @ cb_v
    b_as = np.einsum("qmn,ma,ns->qas", df_b, ca_act, cb_v)
    b_br = np.einsum("qmn,mb,nr->qbr", df_b, cb_act, ca_v)
    b_aa = np.einsum("qmn,ma,nc->qac", df_b, ca_act, ca_o)
    b_bb = np.einsum("qmn,mb,nd->qbd", df_b, cb_act, cb_o)
    b_ab_a = np.einsum("qmn,ma,nb->qab", df_b, ca_act, cb_o)
    b_ab_b = np.einsum("qmn,ma,nb->qab", df_b, ca_o, cb_act)

    v_ex = (
        np.einsum("qas,qbr->arbs", b_as, b_br)
        + np.einsum("as,rb->arbs", ca_act.T @ wb @ cb_v, srb[:, fb:])
        + np.einsum("br,as->arbs", cb_act.T @ wa @ ca_v, sas[fa:, :])
        - np.einsum("qas,qbd,rd->arbs", b_as, b_bb, srb, optimize=True)
        - np.einsum("qac,qbr,cs->arbs", b_aa, b_br, sas, optimize=True)
        - np.einsum(
            "ac,cs,rb->arbs", ca_act.T @ wb @ ca_o, sas, srb[:, fb:], optimize=True
        )
        - np.einsum(
            "bd,rd,as->arbs", cb_act.T @ wa @ cb_o, srb, sas[fa:, :], optimize=True
        )
        + np.einsum("qac,qbd,cs,rd->arbs", b_aa, b_bb, sas, srb, optimize=True)
        + np.einsum("qad,qbs,rd->arbs", b_ab_a, b_bs, srb, optimize=True)
        + np.einsum("qar,qcb,cs->arbs", b_ar, b_ab_b, sas, optimize=True)
        + np.einsum(
            "bs,ad,rd->arbs", cb_act.T @ wa @ cb_v, sab[fa:, :], srb, optimize=True
        )
        + np.einsum(
            "ar,cb,cs->arbs", ca_act.T @ wb @ ca_v, sab[:, fb:], sas, optimize=True
        )
        - np.einsum("qac,qbs,cd,rd->arbs", b_aa, b_bs, sab, srb, optimize=True)
        - np.einsum("qar,qbd,cd,cs->arbs", b_ar, b_bb, sab, sas, optimize=True)
        - v_arbs
        * (
            2.0 * np.sum(sab[fa:, :] ** 2, axis=1)[:, None, None, None]
            + 2.0 * np.sum(sab[:, fb:] ** 2, axis=0)[None, None, :, None]
            - sab[fa:, fb:][:, None, :, None] ** 2
        )
    )
    e20_exch_disp = float(-2.0 * np.sum(t_disp * v_ex))
    e_tot = (
        e10_elst
        + e10_exch
        + e20_ind_r
        + e20_exch_ind_r
        + delta_hf
        + e20_disp
        + e20_exch_disp
    )
    e_a_df = float(
        m_a.energy_nuc()
        + 2.0 * np.sum(pa * (t_ao + va_ao))
        + np.sum(pa * (2.0 * ja - ka))
    )
    e_b_df = float(
        m_b.energy_nuc()
        + 2.0 * np.sum(pb * (t_ao + vb_ao))
        + np.sum(pb * (2.0 * jb - kb))
    )
    if df_b_override is not None:
        oab = int(np.sum(mf_ab.mo_occ > 0.5))
        cab = mf_ab.mo_coeff[:, :oab]
        pab = cab @ cab.T
        e_ab_df = float(
            m_ab.energy_nuc()
            + 2.0 * np.sum(pab * h_ab)
            + np.sum(pab * (2.0 * get_j(pab) - get_k(pab)))
        )
        e_hf_int = e_ab_df - e_a_df - e_b_df
    e10_exch = float(e_hl - e_a_df - e_b_df - e10_elst)
    delta_hf = e_hf_int - (e10_elst + e10_exch + e20_ind_r + e20_exch_ind_r)
    e_tot = (
        e10_elst
        + e10_exch
        + e20_ind_r
        + e20_exch_ind_r
        + delta_hf
        + e20_disp
        + e20_exch_disp
    )
    res_map = {
        "e10_elst": e10_elst,
        "e10_exch": e10_exch,
        "e10_exch_s2": e10_exch_s2,
        "e20_ind_r": e20_ind_r,
        "e20_exch_ind_r": e20_exch_ind_r,
        "delta_hf": delta_hf,
        "e20_disp": e20_disp,
        "e20_exch_disp": e20_exch_disp,
        "e_tot": e_tot,
    }
    raw_in = {
        "nao": nao,
        "nfit": int(df_b.shape[0]),
        "oa": oa,
        "va": int(ca_v.shape[1]),
        "ncore_a": fa,
        "ob": ob,
        "vb": int(cb_v.shape[1]),
        "ncore_b": fb,
        "ca_o": np.ascontiguousarray(ca_o, dtype=np.float64),
        "ca_v": np.ascontiguousarray(ca_v, dtype=np.float64),
        "ea_o": np.ascontiguousarray(ea_o, dtype=np.float64),
        "ea_v": np.ascontiguousarray(ea_v, dtype=np.float64),
        "cb_o": np.ascontiguousarray(cb_o, dtype=np.float64),
        "cb_v": np.ascontiguousarray(cb_v, dtype=np.float64),
        "eb_o": np.ascontiguousarray(eb_o, dtype=np.float64),
        "eb_v": np.ascontiguousarray(eb_v, dtype=np.float64),
        "ovlp": np.ascontiguousarray(s_ao, dtype=np.float64),
        "va_nuc": np.ascontiguousarray(va_ao, dtype=np.float64),
        "vb_nuc": np.ascontiguousarray(vb_ao, dtype=np.float64),
        "df_b": df_b,
        "enuc_ab": float(enuc_ab),
        "e_hf_int": e_hf_int,
    }
    return res_map, raw_in


_DIMERS = [
    ("he2", "He 0.0 0.0 0.0", "He 0.0 0.0 5.6"),
    (
        "h2o_dimer",
        "O 0.0 0.0 0.0\nH 1.43 1.11 0.0\nH -1.43 1.11 0.0",
        "O 0.0 0.0 5.5\nH 1.43 0.0 6.61\nH -1.43 0.0 6.61",
    ),
    (
        "hf_h2o",
        "F 0.0 0.0 0.0\nH 0.0 0.0 1.74",
        "O 0.0 0.0 5.2\nH 1.43 0.0 6.31\nH -1.43 0.0 6.31",
    ),
    (
        "h2o_nh3_c1",
        "O 0.10 -0.20 0.05\nH 1.52 0.89 0.31\nH -1.18 0.94 -0.42",
        "N 0.35 0.45 5.40\nH 1.88 0.12 6.25\nH -0.82 1.75 6.18\nH 0.15 -0.85 6.55",
    ),
]


@pytest.mark.parametrize(("label", "atom_a", "atom_b"), _DIMERS)
def test_sapt0_oracle(label: str, atom_a: str, atom_b: str) -> None:
    """Verify every SAPT0 component against independent PySCF exact and matched-DF oracles within 1e-6 Ha."""
    import ctypes

    from gdft._intor import get_blas_ptr
    from gdft.sapt import _make_sapt_res, _sapt_c_types

    mol_a = gdft.M(atom=atom_a, basis="cc-pvdz", unit="Bohr")
    mol_b = gdft.M(atom=atom_b, basis="cc-pvdz", unit="Bohr")
    sapt = SAPT(mol_a, mol_b, basis_type="dcbs", level="sapt0")
    mol_ab, data = sapt._prepare()
    res = sapt.kernel()

    ref_df, _ = _pyscf_sapt0_oracle(
        atom_a, atom_b, basis="cc-pvdz", freeze_core=True, df_b_override=data["df_b"]
    )
    ref_ex, raw_ex = _pyscf_sapt0_oracle(
        atom_a, atom_b, basis="cc-pvdz", freeze_core=True, df_b_override=None
    )

    lib, cfg_t, in_t, res_t, _, _ = _sapt_c_types()
    cfg = sapt._build_c_cfg(lib, cfg_t)
    cin = sapt._build_c_in(in_t, raw_ex)
    cres = res_t()
    fn = lib.gdft_sapt_run
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(in_t),
        ctypes.POINTER(cfg_t),
        ctypes.POINTER(res_t),
    ]
    fn.restype = ctypes.c_int
    assert (
        fn(
            get_blas_ptr(mol_ab),
            ctypes.byref(cin),
            ctypes.byref(cfg),
            ctypes.byref(cres),
        )
        == 0
    )
    res_ex = _make_sapt_res(cres)

    keys = (
        "e10_elst",
        "e10_exch",
        "e10_exch_s2",
        "e20_ind_r",
        "e20_exch_ind_r",
        "delta_hf",
        "e20_disp",
        "e20_exch_disp",
        "e_tot",
    )
    for key in keys:
        err_ex = abs(getattr(res_ex, key) - ref_ex[key])
        assert err_ex < 1e-7, (
            f"{label} exact {key}: gdft={getattr(res_ex, key):.10f}, ref={ref_ex[key]:.10f}, err={err_ex:.3e}"
        )
        err_df = abs(getattr(res, key) - ref_df[key])
        assert err_df < 1e-6, (
            f"{label} df {key}: gdft={getattr(res, key):.10f}, ref={ref_df[key]:.10f}, err={err_df:.3e}"
        )


def test_sapt2p3_he2_h2o() -> None:
    """Verify SAPT2+(3) produces finite, physically accurate interaction energies on He2 and (H2O)2."""
    he_a = gdft.M(atom="He 0.0 0.0 0.0", basis="aug-cc-pvdz", unit="Bohr")
    he_b = gdft.M(atom="He 0.0 0.0 5.6", basis="aug-cc-pvdz", unit="Bohr")
    res_he = SAPT(
        he_a,
        he_b,
        level="sapt2+(3)",
        auxbasis="def2-universal-jkfit",
        freeze_core=False,
    ).kernel()

    m_ab = pyscf_gto.M(
        atom="He 0 0 0; He 0 0 5.6", basis="aug-cc-pvdz", unit="Bohr", verbose=0
    )
    m_a = pyscf_gto.M(
        atom="He 0 0 0; X-He 0 0 5.6", basis="aug-cc-pvdz", unit="Bohr", verbose=0
    )
    m_b = pyscf_gto.M(
        atom="X-He 0 0 0; He 0 0 5.6", basis="aug-cc-pvdz", unit="Bohr", verbose=0
    )
    mf_ab = (
        pyscf_scf.RHF(m_ab)
        .density_fit(auxbasis="def2-universal-jkfit")
        .run(conv_tol=1e-12)
    )
    mf_a = (
        pyscf_scf.RHF(m_a)
        .density_fit(auxbasis="def2-universal-jkfit")
        .run(conv_tol=1e-12)
    )
    mf_b = (
        pyscf_scf.RHF(m_b)
        .density_fit(auxbasis="def2-universal-jkfit")
        .run(conv_tol=1e-12)
    )
    cc_ab = cc.CCSD(mf_ab).run()
    cc_a = cc.CCSD(mf_a).run()
    cc_b = cc.CCSD(mf_b).run()
    e_ccsdt = (
        (cc_ab.e_tot + cc_ab.ccsd_t())
        - (cc_a.e_tot + cc_a.ccsd_t())
        - (cc_b.e_tot + cc_b.ccsd_t())
    )

    for v in res_he.to_dict().values():
        assert np.isfinite(float(v))
    assert res_he.e_tot < 0.0
    assert abs(res_he.e_tot - e_ccsdt) < 2e-5

    w_a = gdft.M(
        atom="O 0 0 0; H 1.43 1.11 0; H -1.43 1.11 0", basis="cc-pvdz", unit="Bohr"
    )
    w_b = gdft.M(
        atom="O 0 0 5.5; H 1.43 0 6.61; H -1.43 0 6.61", basis="cc-pvdz", unit="Bohr"
    )
    res_w = SAPT(
        w_a, w_b, level="sapt2+(3)", auxbasis="def2-universal-jkfit", freeze_core=True
    ).kernel()

    mw_ab = pyscf_gto.M(
        atom="O 0 0 0; H 1.43 1.11 0; H -1.43 1.11 0; O 0 0 5.5; H 1.43 0 6.61; H -1.43 0 6.61",
        basis="cc-pvdz",
        unit="Bohr",
        verbose=0,
    )
    mw_a = pyscf_gto.M(
        atom="O 0 0 0; H 1.43 1.11 0; H -1.43 1.11 0; X-O 0 0 5.5; X-H 1.43 0 6.61; X-H -1.43 0 6.61",
        basis="cc-pvdz",
        unit="Bohr",
        verbose=0,
    )
    mw_b = pyscf_gto.M(
        atom="X-O 0 0 0; X-H 1.43 1.11 0; X-H -1.43 1.11 0; O 0 0 5.5; H 1.43 0 6.61; H -1.43 0 6.61",
        basis="cc-pvdz",
        unit="Bohr",
        verbose=0,
    )
    mfw_ab = (
        pyscf_scf.RHF(mw_ab)
        .density_fit(auxbasis="def2-universal-jkfit")
        .run(conv_tol=1e-12)
    )
    mfw_a = (
        pyscf_scf.RHF(mw_a)
        .density_fit(auxbasis="def2-universal-jkfit")
        .run(conv_tol=1e-12)
    )
    mfw_b = (
        pyscf_scf.RHF(mw_b)
        .density_fit(auxbasis="def2-universal-jkfit")
        .run(conv_tol=1e-12)
    )
    e_mp2_w = (
        pyscf_mp.MP2(mfw_ab, frozen=2).run().e_tot
        - pyscf_mp.MP2(mfw_a, frozen=1).run().e_tot
        - pyscf_mp.MP2(mfw_b, frozen=1).run().e_tot
    )
    for v in res_w.to_dict().values():
        assert np.isfinite(float(v))
    assert abs(res_w.e_tot - e_mp2_w) < 2e-3


def test_fsapt_sum_rule() -> None:
    """Verify F-SAPT0 pairwise matrices sum to total SAPT0 components within 1e-12 Ha."""
    atom_a = "O 0.10 -0.20 0.05\nH 1.52 0.89 0.31\nH -1.18 0.94 -0.42"
    atom_b = "N 0.35 0.45 5.40\nH 1.88 0.12 6.25\nH -0.82 1.75 6.18\nH 0.15 -0.85 6.55"
    mol_a = gdft.M(atom=atom_a, basis="cc-pvdz", unit="Bohr")
    mol_b = gdft.M(atom=atom_b, basis="cc-pvdz", unit="Bohr")

    f_atom = FSAPT(mol_a, mol_b, auxbasis="def2-universal-jkfit").kernel()
    assert f_atom.elst.shape == (3, 4)
    assert abs(np.sum(f_atom.elst) - f_atom.tot.e_elst) < 1e-12
    assert abs(np.sum(f_atom.exch) - f_atom.tot.e_exch) < 1e-12
    assert abs(np.sum(f_atom.ind) - f_atom.tot.e_ind) < 1e-12
    assert abs(np.sum(f_atom.disp) - f_atom.tot.e_disp) < 1e-12
    assert abs(np.sum(f_atom.total) - f_atom.tot.e_tot) < 1e-12

    f_grp = FSAPT(
        mol_a,
        mol_b,
        fragments_a=[[0, 1], [2]],
        fragments_b=[[0, 1], [2, 3]],
        auxbasis="def2-universal-jkfit",
    ).kernel()
    assert f_grp.total.shape == (2, 2)
    assert abs(np.sum(f_grp.elst) - f_grp.tot.e_elst) < 1e-12
    assert abs(np.sum(f_grp.exch) - f_grp.tot.e_exch) < 1e-12
    assert abs(np.sum(f_grp.ind) - f_grp.tot.e_ind) < 1e-12
    assert abs(np.sum(f_grp.disp) - f_grp.tot.e_disp) < 1e-12
    assert abs(np.sum(f_grp.total) - f_grp.tot.e_tot) < 1e-12


def test_ab_symmetry() -> None:
    """Verify A <-> B monomer swap invariance to 1e-10 Ha for SAPT0, SAPT2+(3), and F-SAPT0."""
    atom_a = "O 0.10 -0.20 0.05\nH 1.52 0.89 0.31\nH -1.18 0.94 -0.42"
    atom_b = "N 0.35 0.45 5.40\nH 1.88 0.12 6.25\nH -0.82 1.75 6.18\nH 0.15 -0.85 6.55"
    mol_a = gdft.M(atom=atom_a, basis="cc-pvdz", unit="Bohr")
    mol_b = gdft.M(atom=atom_b, basis="cc-pvdz", unit="Bohr")

    r_ab = SAPT(
        mol_a, mol_b, level="sapt2+(3)", auxbasis="def2-universal-jkfit"
    ).kernel()
    r_ba = SAPT(
        mol_b, mol_a, level="sapt2+(3)", auxbasis="def2-universal-jkfit"
    ).kernel()
    for key in (
        "e10_elst",
        "e10_exch",
        "e10_exch_s2",
        "e20_ind_r",
        "e20_exch_ind_r",
        "delta_hf",
        "e20_disp",
        "e20_exch_disp",
        "e12_elst_r",
        "e11_exch",
        "e12_exch",
        "e22_ind",
        "e22_exch_ind",
        "e21_disp",
        "e22_disp",
        "e30_disp",
        "e_tot",
    ):
        assert abs(getattr(r_ab, key) - getattr(r_ba, key)) < 1e-10, (
            f"A<->B asymmetry in {key}"
        )

    f_ab = FSAPT(mol_a, mol_b, auxbasis="def2-universal-jkfit").kernel()
    f_ba = FSAPT(mol_b, mol_a, auxbasis="def2-universal-jkfit").kernel()
    assert np.max(np.abs(f_ab.elst - f_ba.elst.T)) < 1e-10
    assert np.max(np.abs(f_ab.exch - f_ba.exch.T)) < 1e-10
    assert np.max(np.abs(f_ab.ind - f_ba.ind.T)) < 1e-10
    assert np.max(np.abs(f_ab.disp - f_ba.disp.T)) < 1e-10
    assert np.max(np.abs(f_ab.total - f_ba.total.T)) < 1e-10


def test_mcbs_modes_validation() -> None:
    """Verify MCBS mode, exch_s2 toggle, frozen-core toggle, and input validation errors."""
    mol_a = gdft.M(atom="He 0 0 0", basis="cc-pvdz", unit="Bohr")
    mol_b = gdft.M(atom="He 0 0 5.6", basis="cc-pvdz", unit="Bohr")
    res_mcbs = SAPT(
        mol_a, mol_b, basis_type="mcbs", auxbasis="def2-universal-jkfit"
    ).run()
    assert np.isfinite(res_mcbs.e_tot)
    res_s2 = SAPT(
        mol_a, mol_b, exch_s2=True, use_delta_hf=False, auxbasis="def2-universal-jkfit"
    ).kernel()
    assert abs(res_s2.e_exch - res_s2.e10_exch_s2) < 1e-14
    assert abs(res_s2.e_ind - (res_s2.e20_ind_r + res_s2.e20_exch_ind_r)) < 1e-14

    with pytest.raises(GDFTValidationError):
        SAPT(mol_a, mol_b, basis_type="invalid")
    with pytest.raises(GDFTValidationError):
        SAPT(mol_a, mol_b, level="sapt99")
    with pytest.raises(GDFTValidationError):
        FSAPT(mol_a, mol_b, fragments_a=[[0, 0]])
