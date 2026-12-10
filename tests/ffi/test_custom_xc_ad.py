"""In-memory tests for custom ML-XC callbacks, zero-copy views, DLPack/Array-API, and AD hooks."""

from __future__ import annotations

import gdft
import numpy as np
import pytest

_H2O_ATOM = "O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587"


def _eval_lda_slater_pw92(
    xc_code: str, rho: np.ndarray, spin: int = 0, **kwargs: object
) -> tuple:
    """Pure-Python Slater exchange + PW92 correlation (spin-unpolarized LDA)."""
    del xc_code, kwargs
    assert spin == 0
    r_raw = np.asarray(rho, dtype=np.float64)
    r = np.maximum(r_raw, 1e-30)
    cx = -0.75 * (3.0 / np.pi) ** (1.0 / 3.0)
    r13 = np.cbrt(r)
    ex = cx * r13
    vr_x = (4.0 / 3.0) * ex

    rs = (3.0 / (4.0 * np.pi * r)) ** (1.0 / 3.0)
    rs12 = np.sqrt(rs)
    a_c, a1, b1, b2, b3, b4 = 0.0310907, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294
    q0 = -2.0 * a_c * (1.0 + a1 * rs)
    q1 = 2.0 * a_c * (b1 * rs12 + b2 * rs + b3 * rs * rs12 + b4 * rs * rs)
    q1p = a_c * (b1 / rs12 + 2.0 * b2 + 3.0 * b3 * rs12 + 4.0 * b4 * rs)
    ec = q0 * np.log(1.0 + 1.0 / q1)
    dec_drs = -2.0 * a_c * a1 * np.log(1.0 + 1.0 / q1) - q0 * q1p / (q1 * q1 + q1)
    vr_c = ec + r * dec_drs * (-rs / (3.0 * r))

    mask = r_raw > 1e-15
    exc = np.where(mask, ex + ec, 0.0)
    vr = np.where(mask, vr_x + vr_c, 0.0)
    return exc, (vr, None, None, None), None, None


def _eval_pbe_pure_python(
    xc_code: str, rho: np.ndarray, spin: int = 0, **kwargs: object
) -> tuple:
    """Pure-Python PBE GGA (Slater+PBE exchange + PW92+PBE correlation, spin-unpolarized)."""
    del xc_code, kwargs
    assert spin == 0
    r_raw = np.asarray(rho[0], dtype=np.float64)
    r = np.maximum(r_raw, 1e-30)
    gx, gy, gz = rho[1], rho[2], rho[3]
    sig = np.maximum(gx * gx + gy * gy + gz * gz, 0.0)

    cx = -0.75 * (3.0 / np.pi) ** (1.0 / 3.0)
    r13 = np.cbrt(r)
    ex_lda = cx * r13
    kf = (3.0 * np.pi * np.pi * r) ** (1.0 / 3.0)
    s2 = sig / (4.0 * kf * kf * r * r)
    kappa = 0.804
    mu = 0.2195149727645171
    denom = 1.0 + mu * s2 / kappa
    fx = 1.0 + kappa - kappa / denom
    dfx_ds2 = mu / (denom * denom)
    ex = ex_lda * fx
    vr_x = (4.0 / 3.0) * ex_lda * fx + r * ex_lda * dfx_ds2 * (-(8.0 / 3.0) * s2 / r)
    vs_x = r * ex_lda * dfx_ds2 / (4.0 * kf * kf * r * r)

    rs = (3.0 / (4.0 * np.pi * r)) ** (1.0 / 3.0)
    rs12 = np.sqrt(rs)
    a_c, a1, b1, b2, b3, b4 = 0.0310907, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294
    q0 = -2.0 * a_c * (1.0 + a1 * rs)
    q1 = 2.0 * a_c * (b1 * rs12 + b2 * rs + b3 * rs * rs12 + b4 * rs * rs)
    q1p = a_c * (b1 / rs12 + 2.0 * b2 + 3.0 * b3 * rs12 + 4.0 * b4 * rs)
    ec_lda = q0 * np.log(1.0 + 1.0 / q1)
    dec_drs = -2.0 * a_c * a1 * np.log(1.0 + 1.0 / q1) - q0 * q1p / (q1 * q1 + q1)

    gamma = (1.0 - np.log(2.0)) / (np.pi * np.pi)
    beta = 0.06672455060314922
    ks = np.sqrt(4.0 * kf / np.pi)
    t2 = sig / (4.0 * ks * ks * r * r)
    exp_arg = np.clip(-ec_lda / gamma, -500.0, 500.0)
    expm1_val = np.expm1(exp_arg)
    safe_expm1 = np.where(np.abs(expm1_val) > 1e-30, expm1_val, 1.0)
    a_pbe = np.where(np.abs(expm1_val) > 1e-30, (beta / gamma) / safe_expm1, 0.0)
    at2 = a_pbe * t2
    num = 1.0 + at2
    den = 1.0 + at2 + at2 * at2
    f_val = num / den
    arg = 1.0 + (beta / gamma) * t2 * f_val
    h_val = gamma * np.log(arg)
    ec = ec_lda + h_val

    df_dat2 = -(at2 * (2.0 + at2)) / (den * den)
    darg_dt2 = (beta / gamma) * (f_val + at2 * df_dat2)
    darg_da = (beta / gamma) * t2 * t2 * df_dat2
    dh_dt2 = gamma * darg_dt2 / arg
    dh_da = gamma * darg_da / arg
    da_dec = np.where(
        np.abs(expm1_val) > 1e-30, (a_pbe * a_pbe / beta) * np.exp(exp_arg), 0.0
    )
    dec_dr = dec_drs * (-rs / (3.0 * r))
    dh_dr = dh_da * da_dec * dec_dr + dh_dt2 * (-(7.0 / 3.0) * t2 / r)
    vr_c = ec + r * (dec_dr + dh_dr)
    vs_c = r * dh_dt2 / (4.0 * ks * ks * r * r)

    mask = r_raw > 1e-15
    exc = np.where(mask, ex + ec, 0.0)
    vr = np.where(mask, vr_x + vr_c, 0.0)
    vs = np.where(mask, vs_x + vs_c, 0.0)
    return exc, (vr, vs, None, None), None, None


def t_custom_xc_pbe_rks_grad() -> None:
    """Pure-Python PBE callback inside C11 RKS SCF & gradients matches built-in PBE to < 1e-8 Ha."""
    mol = gdft.M(atom=_H2O_ATOM, basis="def2-svp")
    mf_ref = gdft.dft.RKS(mol, xc="pbe").run()
    g_ref = mf_ref.nuc_grad_method().kernel()

    mf_cust = gdft.dft.RKS(mol).define_xc_(_eval_pbe_pure_python, xctype="GGA")
    e_cust = mf_cust.kernel()
    g_cust = mf_cust.nuc_grad_method().kernel()

    assert mf_cust.converged
    assert abs(e_cust - mf_ref.e_tot) < 1e-8
    assert np.max(np.abs(g_cust - g_ref)) < 1e-6
    assert mf_cust.mo_coeff is not None and mf_cust.mo_coeff.shape == (mol.nao, mol.nao)
    assert mf_cust.dm.shape == (mol.nao, mol.nao)


def t_custom_xc_lda_raw_sigma() -> None:
    """Pure-Python LDA and zero-copy raw_sigma callback run cleanly inside C11 SCF."""
    mol = gdft.M(atom=_H2O_ATOM, basis="sto-3g")
    mf_pyscf_sig = gdft.define_xc_(
        gdft.dft.RKS(mol), _eval_lda_slater_pw92, xctype="LDA"
    )
    e1 = mf_pyscf_sig.kernel()

    def _raw_lda(
        rho: np.ndarray, sigma: np.ndarray | None, tau: np.ndarray | None, spin: int
    ) -> tuple:
        del sigma, tau
        exc, vxc, _, _ = _eval_lda_slater_pw92("LDA", rho, spin=spin)
        return exc, vxc[0]

    mf_raw = gdft.dft.RKS(mol).define_xc_(_raw_lda, xctype="LDA", raw_sigma=True)
    e2 = mf_raw.kernel()
    assert mf_pyscf_sig.converged and mf_raw.converged
    assert abs(e1 - e2) < 1e-12


def t_custom_xc_uks_err_prop() -> None:
    """Custom XC works for open-shell UKS and propagates Python callback errors cleanly."""
    from pyscf import dft as pdft

    mol_oh = gdft.M(atom="O 0 0 0; H 0 0 0.97", basis="sto-3g", spin=1)
    mf_ref = gdft.dft.UKS(mol_oh, xc="pbe").run()

    def _eval_upbe(xc_code: str, rho: tuple, spin: int = 1, **kw: object) -> tuple:
        del xc_code, kw
        return pdft.libxc.eval_xc("pbe", rho, spin=spin, deriv=1)

    mf_u = gdft.dft.UKS(mol_oh).define_xc_(_eval_upbe, xctype="GGA")
    e_u = mf_u.kernel()
    assert mf_u.converged
    assert abs(e_u - mf_ref.e_tot) < 1e-7
    assert mf_u.dm.shape == (2, mol_oh.nao, mol_oh.nao)

    def _bad_xc(xc_code: str, rho: np.ndarray, spin: int = 0, **kw: object) -> tuple:
        del xc_code, rho, spin, kw
        raise RuntimeError("boom-custom-xc")

    mf_bad = gdft.dft.RKS(
        gdft.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g")
    ).define_xc_(_bad_xc, xctype="LDA")
    with pytest.raises(RuntimeError, match="boom-custom-xc"):
        mf_bad.kernel()


def t_zero_copy_views_dlpack_ad() -> None:
    """Zero-copy tensor/grid views, DLPack/Array-API exports, VJP/CPHF, and ASE hooks work seamlessly."""
    mol = gdft.M(atom=_H2O_ATOM, basis="sto-3g")
    mf = gdft.dft.RKS(mol, xc="pbe").run()

    # On-demand C11 matrices/AO values (no Python matrix caches) and zero-copy state views
    for obj, attr in (
        (mol, "_cache_hcore"),
        (mol, "_cache_ovlp"),
        (mf, "_cache_hcore"),
        (mf, "_cache_ovlp"),
        (mf, "_cache_ao"),
    ):
        assert not hasattr(obj, attr)
    assert np.allclose(mol.H_core, mol.get_hcore())
    assert np.allclose(mol.S, mol.get_ovlp())
    assert np.allclose(mf.H_core, mol.H_core)
    assert np.allclose(mf.S, mol.S)
    assert np.allclose(mf.ao_values(), mol.ao_values(mf.grid_coords))
    assert np.shares_memory(mf.dm, mf._dm)
    assert np.shares_memory(mf.grid_coords, mf.grids.coords)

    # Electron count integrated on C11 Becke grid
    ao = mf.ao_values()
    rho_g = np.einsum("pi,ij,pj->p", ao, mf.dm, ao, optimize=True)
    nelec_int = float(np.dot(mf.grid_weights, rho_g))
    assert abs(nelec_int - float(mol.nelectron)) < 5e-4

    # export_tensors in NumPy, DLPack, and Array-API modes
    t_np = mf.export_tensors()
    assert set(t_np) == {
        "H_core",
        "S",
        "dm",
        "mo_coeff",
        "mo_energy",
        "grid_coords",
        "grid_weights",
        "ao_values",
    }
    t_dl = mf.export_tensors("H_core", "dm", dlpack=True)
    assert np.allclose(np.from_dlpack(t_dl["H_core"]), mf.H_core)
    assert np.allclose(np.from_dlpack(t_dl["dm"]), mf.dm)
    t_xp = mf.export_tensors("S", "mo_energy", xp=np)
    assert np.allclose(t_xp["S"], mf.S)
    assert np.shares_memory(t_xp["mo_energy"], mf.mo_energy)

    # Implicit-differentiation / Hellmann-Feynman / CPHF response hooks
    g_grad = mf.nuc_grad_method().kernel()
    g_vjp = mf.vjp(dL_dE=1.0)
    assert np.max(np.abs(g_vjp - g_grad)) < 5e-5
    g_cphf = mf.cphf_response(np.eye(mol.nao, dtype=np.float64) * 0.01)
    assert g_cphf.shape == (mol.natm, 3) and np.all(np.isfinite(g_cphf))

    # ASE calculator interop
    calc = mf.as_ase_calculator()
    assert calc.parameters["xc"] == "pbe"
    assert calc.parameters["basis"] == "sto-3g"


# Pytest aliases
test_custom_xc_pbe_rks_grad = t_custom_xc_pbe_rks_grad
test_custom_xc_lda_raw_sigma = t_custom_xc_lda_raw_sigma
test_custom_xc_uks_err_prop = t_custom_xc_uks_err_prop
test_zero_copy_views_dlpack_ad = t_zero_copy_views_dlpack_ad
