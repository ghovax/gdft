"""In-memory oracle and analytic tests for native C11 XMS-CASPT2 and vibronic spectroscopy / ISC / IC rates."""

from __future__ import annotations

import ctypes
import math
import time

import numpy as np
import pytest
from gdft import gto, mcscf, scf
from gdft._bridge import require_lib_gdft
from pyscf import fci as pfci
from pyscf import gto as pgto
from pyscf import mcscf as pmcscf
from pyscf import mp as pmp
from pyscf import mrpt as pmrpt
from pyscf import scf as pscf

_AU_TO_S_INV = 4.134137333518211e16
_AU_TO_CM = 219474.6313705
_AMU_TO_ME = 1822.888486209

_H2O = "O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587"
_H2O_STRETCH = "O 0 0 0; H 0 1.25 0.97; H 0 -1.25 0.97"
_C2H4_TWIST = (
    "C 0 0 0.72; C 0 0 -0.72; "
    "H 0.0 0.92 1.28; H 0.0 -0.92 1.28; "
    "H 0.65 0.65 -1.28; H -0.65 -0.65 -1.28"
)


class _VibSpecCfg(ctypes.Structure):
    _fields_ = [
        ("nmode", ctypes.c_int),
        ("max_quanta", ctypes.c_int),
        ("max_exc", ctypes.c_int),
        ("emission", ctypes.c_int),
        ("lineshape", ctypes.c_int),
        ("ngrid", ctypes.c_int),
        ("de_00", ctypes.c_double),
        ("broaden", ctypes.c_double),
        ("fc_cutoff", ctypes.c_double),
        ("w_init", ctypes.POINTER(ctypes.c_double)),
        ("w_final", ctypes.POINTER(ctypes.c_double)),
        ("j_dusch", ctypes.POINTER(ctypes.c_double)),
        ("k_shift", ctypes.POINTER(ctypes.c_double)),
        ("mu_0", ctypes.POINTER(ctypes.c_double)),
        ("mu_deriv", ctypes.POINTER(ctypes.c_double)),
        ("omega_grid", ctypes.POINTER(ctypes.c_double)),
    ]


class _VibSpecRes(ctypes.Structure):
    _fields_ = [
        ("nstates", ctypes.c_int),
        ("ngrid", ctypes.c_int),
        ("fc_00", ctypes.c_double),
        ("fc_sum", ctypes.c_double),
        ("stick_e", ctypes.POINTER(ctypes.c_double)),
        ("stick_fc", ctypes.POINTER(ctypes.c_double)),
        ("stick_int", ctypes.POINTER(ctypes.c_double)),
        ("spec", ctypes.POINTER(ctypes.c_double)),
    ]


def _vib_lib() -> ctypes.CDLL:
    lib = require_lib_gdft()
    if not getattr(lib, "_gdft_vib_spec_bound", False):
        lib.gdft_vib_spec_cfg_init.argtypes = [ctypes.POINTER(_VibSpecCfg)]
        lib.gdft_vib_spec_cfg_init.restype = None
        lib.gdft_vib_duschinsky.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.gdft_vib_duschinsky.restype = ctypes.c_int
        lib.gdft_vib_spec_run.argtypes = [
            ctypes.POINTER(_VibSpecCfg),
            ctypes.POINTER(_VibSpecRes),
        ]
        lib.gdft_vib_spec_run.restype = ctypes.c_int
        lib.gdft_vib_isc_rate.argtypes = [
            ctypes.POINTER(_VibSpecCfg),
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.gdft_vib_isc_rate.restype = ctypes.c_int
        lib.gdft_vib_ic_rate.argtypes = [
            ctypes.POINTER(_VibSpecCfg),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.gdft_vib_ic_rate.restype = ctypes.c_int
        lib.gdft_vib_spec_res_free.argtypes = [ctypes.POINTER(_VibSpecRes)]
        lib.gdft_vib_spec_res_free.restype = None
        lib._gdft_vib_spec_bound = True
    return lib


def _pyscf_mo_ints(
    atom: str, basis: str
) -> tuple[object, np.ndarray, np.ndarray, float]:
    pmol = pgto.M(atom=atom, basis=basis, verbose=0)
    pmf = pscf.RHF(pmol).set(conv_tol=1e-12).run()
    c_mo = np.ascontiguousarray(pmf.mo_coeff, dtype=np.float64)
    nao = pmol.nao
    h1_mo = np.ascontiguousarray(c_mo.T @ pmf.get_hcore() @ c_mo, dtype=np.float64)
    eri_ao = pmol.intor("int2e").reshape(nao * nao, nao * nao)
    w_eig, v_eig = np.linalg.eigh(eri_ao)
    keep = w_eig > 1e-14
    b_ao = (v_eig[:, keep] * np.sqrt(w_eig[keep])).T.reshape(-1, nao, nao)
    b_mo = np.ascontiguousarray(
        np.einsum("Puv,up,vq->Ppq", b_ao, c_mo, c_mo, optimize=True), dtype=np.float64
    )
    return pmf, h1_mo, b_mo, float(pmol.energy_nuc())


@pytest.mark.parametrize("basis", ["sto-3g", "6-31g"])
def test_xms_caspt2_mp2_limit(basis: str) -> None:
    """Single-state 0-active-orbital XMS-CASPT2 must reproduce PySCF RMP2 to < 1e-10 Ha."""
    pmf, h1_mo, b_mo, e_nuc = _pyscf_mo_ints(_H2O, basis)
    e_mp2_ref = float(pmp.MP2(pmf).run().e_tot)

    mol = gto.M(atom=_H2O, basis=basis)
    mf = scf.RHF(mol).run()
    xms = mcscf.XMSCASPT2(mf, ncas=0, nelecas=0, nstates=1)
    e_tot = xms.kernel(h1_mo=h1_mo, b_mo=b_mo, e_nuc=e_nuc)

    assert xms.converged
    assert abs(float(e_tot[0]) - e_mp2_ref) < 1e-10


def test_xms_caspt2_closed_shell_active_limits() -> None:
    """Closed-shell active spaces (ncas=1,nelecas=2 and ncas=1,nelecas=0) must also recover exact RMP2."""
    pmf, h1_mo, b_mo, e_nuc = _pyscf_mo_ints(_H2O, "sto-3g")
    e_mp2_ref = float(pmp.MP2(pmf).run().e_tot)

    mol = gto.M(atom=_H2O, basis="sto-3g")
    mf = scf.RHF(mol)

    # Occupied orbital placed in active space: exercises H, G, E, D, B, C classes.
    xms_occ = mcscf.XMSCASPT2(mf, ncas=1, nelecas=2, nstates=1)
    e_occ = xms_occ.kernel(h1_mo=h1_mo, b_mo=b_mo, e_nuc=e_nuc)
    assert abs(float(e_occ[0]) - e_mp2_ref) < 1e-10

    # Virtual orbital placed in active space: exercises H, F, A, D, B, C classes.
    xms_vir = mcscf.XMSCASPT2(mf, ncas=1, nelecas=0, nstates=1)
    e_vir = xms_vir.kernel(h1_mo=h1_mo, b_mo=b_mo, e_nuc=e_nuc)
    assert abs(float(e_vir[0]) - e_mp2_ref) < 1e-10


def test_xms_caspt2_native_gdft_scf_end_to_end() -> None:
    """End-to-end XMSCASPT2(gdft.scf.RHF(mol).run()) matches PySCF MP2 within DF-SCF tolerance."""
    pmol = pgto.M(atom=_H2O, basis="sto-3g", verbose=0)
    pmf = pscf.RHF(pmol).set(conv_tol=1e-12).run()
    e_mp2_ref = float(pmp.MP2(pmf).run().e_tot)

    mol = gto.M(atom=_H2O, basis="sto-3g")
    mf = scf.RHF(mol).run()
    xms = mcscf.XMSCASPT2(mf, ncas=0, nelecas=0, nstates=1).run()
    assert xms.converged
    assert abs(float(xms.e_tot[0]) - e_mp2_ref) < 1e-3
    assert float(xms.e_tot[0]) < float(xms.e_cas[0])


def test_xms_caspt2_state_rotation_invariance() -> None:
    """Multi-state XMS-CASPT2 energies must be invariant to arbitrary orthogonal reference rotations."""
    _pmf, h1_mo, b_mo, e_nuc = _pyscf_mo_ints(_H2O_STRETCH, "sto-3g")
    mol = gto.M(atom=_H2O_STRETCH, basis="sto-3g")
    mf = scf.RHF(mol)

    rng = np.random.default_rng(42)
    q_rot, _ = np.linalg.qr(rng.normal(size=(3, 3)))

    xms_id = mcscf.XMSCASPT2(mf, ncas=4, nelecas=4, nstates=3, shift_imag=0.1)
    e_id = xms_id.kernel(h1_mo=h1_mo, b_mo=b_mo, e_nuc=e_nuc)

    xms_rot = mcscf.XMSCASPT2(mf, ncas=4, nelecas=4, nstates=3, shift_imag=0.1)
    e_rot = xms_rot.kernel(h1_mo=h1_mo, b_mo=b_mo, e_nuc=e_nuc, ref_rot=q_rot)

    assert np.max(np.abs(e_id - e_rot)) < 1e-10
    assert np.max(np.abs(xms_id.h_eff - xms_id.h_eff.T)) < 1e-13
    assert np.allclose(xms_id.xms_rot.T @ xms_id.xms_rot, np.eye(3), atol=1e-12)


def test_xms_caspt2_lif_avoided_crossing_and_shifts() -> None:
    """XMS-CASPT2 produces smooth potential curves across the LiF ionic-covalent crossing."""
    radii = [2.0, 2.5, 3.0, 3.5, 4.0, 5.0]
    e0_list, e1_list = [], []
    for r_ang in radii:
        atom = f"Li 0 0 0; F 0 0 {r_ang:.3f}"
        _pmf, h1_mo, b_mo, e_nuc = _pyscf_mo_ints(atom, "sto-3g")
        mol = gto.M(atom=atom, basis="sto-3g")
        mf = scf.RHF(mol)
        xms = mcscf.XMSCASPT2(mf, ncas=2, nelecas=2, nstates=2, shift_imag=0.15)
        et = xms.kernel(h1_mo=h1_mo, b_mo=b_mo, e_nuc=e_nuc)
        assert np.all(np.isfinite(et))
        assert et[1] > et[0]
        assert et[0] < xms.e_cas[0]
        e0_list.append(float(et[0]))
        e1_list.append(float(et[1]))

    # Smoothness: no intruder-state spikes across the scan.
    diffs0 = np.diff(e0_list)
    diffs1 = np.diff(e1_list)
    assert np.all(np.abs(diffs0) < 0.25)
    assert np.all(np.abs(diffs1) < 0.35)

    # Real level shift also runs cleanly and shifts correlation smoothly.
    atom = "Li 0 0 0; F 0 0 3.0"
    _pmf, h1_mo, b_mo, e_nuc = _pyscf_mo_ints(atom, "sto-3g")
    mol = gto.M(atom=atom, basis="sto-3g")
    mf = scf.RHF(mol)
    e_rs = mcscf.XMSCASPT2(mf, ncas=2, nelecas=2, nstates=2, shift_real=0.2).kernel(
        h1_mo=h1_mo, b_mo=b_mo, e_nuc=e_nuc
    )
    assert np.all(np.isfinite(e_rs))
    assert e_rs[0] < e_rs[1]


def test_xms_caspt2_vs_pyscf_nevpt2_fci() -> None:
    """XMS-CASPT2 tracks PySCF NEVPT2 and recovers FCI correlation trends on LiH and twisted C2H4."""
    atom_lih = "Li 0 0 0; H 0 0 2.2"
    pmol = pgto.M(atom=atom_lih, basis="sto-3g", verbose=0)
    pmf = pscf.RHF(pmol).set(conv_tol=1e-12).run()
    e_fci = float(pfci.FCI(pmf).kernel()[0])
    mc_ref = pmcscf.CASSCF(pmf, 2, 2).run()
    e_nevpt2 = float(mc_ref.e_tot + pmrpt.NEVPT(mc_ref).kernel())
    c_cas = np.ascontiguousarray(mc_ref.mo_coeff, dtype=np.float64)
    nao = pmol.nao
    h1_mo = np.ascontiguousarray(c_cas.T @ pmf.get_hcore() @ c_cas, dtype=np.float64)
    eri_ao = pmol.intor("int2e").reshape(nao * nao, nao * nao)
    w_eig, v_eig = np.linalg.eigh(eri_ao)
    keep = w_eig > 1e-14
    b_ao = (v_eig[:, keep] * np.sqrt(w_eig[keep])).T.reshape(-1, nao, nao)
    b_mo = np.ascontiguousarray(
        np.einsum("Puv,up,vq->Ppq", b_ao, c_cas, c_cas, optimize=True), dtype=np.float64
    )
    e_nuc = float(pmol.energy_nuc())

    mol = gto.M(atom=atom_lih, basis="sto-3g")
    mf = scf.RHF(mol)
    xms = mcscf.XMSCASPT2(mf, ncas=2, nelecas=2, nstates=1)
    e_pt2 = float(xms.kernel(h1_mo=h1_mo, b_mo=b_mo, e_nuc=e_nuc)[0])

    assert abs(float(xms.e_cas[0]) - float(mc_ref.e_tot)) < 1e-10
    assert abs(e_pt2 - e_nevpt2) < 1e-3
    assert abs(e_pt2 - e_fci) < 1e-3

    # Twisted C2H4 diradicaloid: 2-state XMS-CASPT2(2,2) lowers both CASCI states smoothly.
    _pmf2, h1_2, b_2, en_2 = _pyscf_mo_ints(_C2H4_TWIST, "sto-3g")
    mol2 = gto.M(atom=_C2H4_TWIST, basis="sto-3g")
    mf2 = scf.RHF(mol2)
    t0 = time.perf_counter()
    xms2 = mcscf.XMSCASPT2(mf2, ncas=2, nelecas=2, nstates=2, shift_imag=0.1)
    et2 = xms2.kernel(h1_mo=h1_2, b_mo=b_2, e_nuc=en_2)
    assert time.perf_counter() - t0 < 5.0
    assert et2[0] < xms2.e_cas[0]
    assert et2[1] < xms2.e_cas[1]


@pytest.mark.parametrize("huang_rhys", [0.5, 1.5, 3.0])
def test_vibronic_huang_rhys_analytic(huang_rhys: float) -> None:
    """1D displaced harmonic oscillator must match |<0|n>|^2 = exp(-S) S^n / n! to < 1e-12."""
    lib = _vib_lib()
    omega = 0.005  # ~1097 cm^-1
    k_val = math.sqrt(2.0 * huang_rhys / omega)
    w_arr = np.array([omega], dtype=np.float64)
    j_arr = np.array([[1.0]], dtype=np.float64)
    k_arr = np.array([k_val], dtype=np.float64)

    cfg = _VibSpecCfg()
    lib.gdft_vib_spec_cfg_init(ctypes.byref(cfg))
    cfg.nmode = 1
    cfg.max_quanta = 28
    cfg.fc_cutoff = 0.0
    cfg.de_00 = 0.1
    cfg.w_init = w_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    cfg.w_final = w_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    cfg.j_dusch = j_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    cfg.k_shift = k_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

    res = _VibSpecRes()
    rc = lib.gdft_vib_spec_run(ctypes.byref(cfg), ctypes.byref(res))
    try:
        assert rc == 0
        assert res.nstates == 29
        fc = np.ctypeslib.as_array(res.stick_fc, shape=(res.nstates,)).copy()
        for n in range(21):
            exact = math.exp(-huang_rhys) * (huang_rhys**n) / math.factorial(n)
            assert abs(fc[n] - exact) < 1e-12
        assert abs(res.fc_sum - 1.0) < 1e-11
    finally:
        lib.gdft_vib_spec_res_free(ctypes.byref(res))


def test_vibronic_distorted_and_multimode_completeness() -> None:
    """Distorted 1D and Duschinsky-rotated 3D harmonic oscillators obey exact completeness sum rule (< 1e-10)."""
    lib = _vib_lib()

    # 1D frequency-distorted (K = 0, w_i != w_f)
    wi = np.array([0.005], dtype=np.float64)
    wf = np.array([0.008], dtype=np.float64)
    j1 = np.array([[1.0]], dtype=np.float64)
    k1 = np.array([0.0], dtype=np.float64)
    cfg = _VibSpecCfg()
    lib.gdft_vib_spec_cfg_init(ctypes.byref(cfg))
    cfg.nmode = 1
    cfg.max_quanta = 40
    cfg.fc_cutoff = 0.0
    cfg.w_init = wi.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    cfg.w_final = wf.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    cfg.j_dusch = j1.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    cfg.k_shift = k1.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    res = _VibSpecRes()
    rc = lib.gdft_vib_spec_run(ctypes.byref(cfg), ctypes.byref(res))
    try:
        assert rc == 0
        fc00_exact = 2.0 * math.sqrt(wi[0] * wf[0]) / (wi[0] + wf[0])
        assert abs(res.fc_00 - fc00_exact) < 1e-14
        fc = np.ctypeslib.as_array(res.stick_fc, shape=(res.nstates,)).copy()
        for n in range(1, 20, 2):
            assert abs(fc[n]) < 1e-15
        assert abs(res.fc_sum - 1.0) < 1e-12
    finally:
        lib.gdft_vib_spec_res_free(ctypes.byref(res))

    # 3D Duschinsky-rotated + displaced + distorted via gdft_vib_duschinsky
    natm, nmode = 3, 3
    masses = np.array([15.999, 1.008, 1.008], dtype=np.float64)
    xyz_i = np.array(
        [0.0, 0.0, 0.0, 0.0, 1.43, 1.11, 0.0, -1.43, 1.11], dtype=np.float64
    )
    xyz_f = xyz_i + np.array(
        [0.0, 0.0, 0.01, 0.0, 0.03, -0.02, 0.0, -0.03, -0.02], dtype=np.float64
    )
    rng = np.random.default_rng(7)
    q_basis, _ = np.linalg.qr(rng.normal(size=(9, 3)))
    rot3, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    modes_i = np.ascontiguousarray(q_basis.T, dtype=np.float64)
    modes_f = np.ascontiguousarray((q_basis @ rot3).T, dtype=np.float64)
    j_out = np.zeros((3, 3), dtype=np.float64)
    k_out = np.zeros(3, dtype=np.float64)

    rc_d = lib.gdft_vib_duschinsky(
        natm,
        nmode,
        masses.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        xyz_i.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        xyz_f.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        modes_i.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        modes_f.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        j_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        k_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    assert rc_d == 0
    assert np.allclose(j_out.T @ j_out, np.eye(3), atol=1e-13)

    wi3 = np.array([0.004, 0.007, 0.011], dtype=np.float64)
    wf3 = np.array([0.0045, 0.0065, 0.0102], dtype=np.float64)
    cfg3 = _VibSpecCfg()
    lib.gdft_vib_spec_cfg_init(ctypes.byref(cfg3))
    cfg3.nmode = 3
    cfg3.max_quanta = 24
    cfg3.fc_cutoff = 0.0
    cfg3.w_init = wi3.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    cfg3.w_final = wf3.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    cfg3.j_dusch = j_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    cfg3.k_shift = k_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    res3 = _VibSpecRes()
    rc3 = lib.gdft_vib_spec_run(ctypes.byref(cfg3), ctypes.byref(res3))
    try:
        assert rc3 == 0
        assert abs(res3.fc_sum - 1.0) < 1e-10
    finally:
        lib.gdft_vib_spec_res_free(ctypes.byref(res3))


def test_vibronic_ht_spectra_and_isc_ic_rates() -> None:
    """Verify Herzberg-Teller analytic intensity, abs/emi mirror symmetry, and exact Fermi Golden Rule ISC/IC rates."""
    lib = _vib_lib()
    omega = 0.005
    w_arr = np.array([omega], dtype=np.float64)
    j_arr = np.array([[1.0]], dtype=np.float64)

    # Pure HT (mu_0 = 0, K = 0): |<1|Q|0>|^2 = 1 / (2 * omega)
    k_zero = np.array([0.0], dtype=np.float64)
    mu0 = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    dmu = np.array([[0.3, 0.4, 0.0]], dtype=np.float64)  # |dmu| = 0.5
    cfg = _VibSpecCfg()
    lib.gdft_vib_spec_cfg_init(ctypes.byref(cfg))
    cfg.nmode = 1
    cfg.max_quanta = 6
    cfg.fc_cutoff = 0.0
    cfg.de_00 = 0.1
    cfg.w_init = w_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    cfg.w_final = w_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    cfg.j_dusch = j_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    cfg.k_shift = k_zero.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    cfg.mu_0 = mu0.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    cfg.mu_deriv = dmu.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    res = _VibSpecRes()
    assert lib.gdft_vib_spec_run(ctypes.byref(cfg), ctypes.byref(res)) == 0
    try:
        sint = np.ctypeslib.as_array(res.stick_int, shape=(res.nstates,)).copy()
        assert abs(sint[0]) < 1e-15
        assert abs(sint[1] - 0.25 / (2.0 * omega)) < 1e-12
    finally:
        lib.gdft_vib_spec_res_free(ctypes.byref(res))

    # Broadened absorption vs emission mirror symmetry & integral normalization
    s_hr = 1.2
    k_hr = np.array([math.sqrt(2.0 * s_hr / omega)], dtype=np.float64)
    grid_abs = np.linspace(0.08, 0.16, 401, dtype=np.float64)
    grid_emi = 0.20 - grid_abs  # mirror around de_00 = 0.10
    specs = []
    for emi, grd in [(0, grid_abs), (1, grid_emi)]:
        c = _VibSpecCfg()
        lib.gdft_vib_spec_cfg_init(ctypes.byref(c))
        c.nmode = 1
        c.max_quanta = 24
        c.emission = emi
        c.lineshape = 0
        c.ngrid = len(grd)
        c.de_00 = 0.10
        c.broaden = 0.0015
        c.w_init = w_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        c.w_final = w_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        c.j_dusch = j_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        c.k_shift = k_hr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        c.omega_grid = grd.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        r = _VibSpecRes()
        assert lib.gdft_vib_spec_run(ctypes.byref(c), ctypes.byref(r)) == 0
        specs.append(np.ctypeslib.as_array(r.spec, shape=(r.ngrid,)).copy())
        lib.gdft_vib_spec_res_free(ctypes.byref(r))
    assert np.max(np.abs(specs[0] - specs[1])) < 1e-12
    area = float(np.trapezoid(specs[0], grid_abs))
    assert abs(area - 1.0) < 1e-4

    # Exact Fermi Golden Rule ISC and IC rates against closed-form 1D formulas
    de_00 = 0.025  # 5 * omega
    sigma = 0.002
    h_so = 10.0 / _AU_TO_CM  # 10 cm^-1 SOC
    c_rate = _VibSpecCfg()
    lib.gdft_vib_spec_cfg_init(ctypes.byref(c_rate))
    c_rate.nmode = 1
    c_rate.max_quanta = 30
    c_rate.lineshape = 0
    c_rate.de_00 = de_00
    c_rate.broaden = sigma
    c_rate.w_init = w_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    c_rate.w_final = w_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    c_rate.j_dusch = j_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    c_rate.k_shift = k_hr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

    k_isc = ctypes.c_double(0.0)
    assert lib.gdft_vib_isc_rate(ctypes.byref(c_rate), h_so, ctypes.byref(k_isc)) == 0
    # Analytic 1D ISC
    dos_exact = sum(
        math.exp(-s_hr)
        * (s_hr**n)
        / math.factorial(n)
        * math.exp(-0.5 * ((de_00 - n * omega) / sigma) ** 2)
        / (math.sqrt(2.0 * math.pi) * sigma)
        for n in range(31)
    )
    k_isc_exact = _AU_TO_S_INV * 2.0 * math.pi * (h_so**2) * dos_exact
    assert abs(k_isc.value - k_isc_exact) / k_isc_exact < 1e-12
    assert k_isc.value > 1e6

    # Exact 1D IC rate
    nac_val = 0.15
    nac_arr = np.array([nac_val], dtype=np.float64)
    k_ic = ctypes.c_double(0.0)
    assert (
        lib.gdft_vib_ic_rate(
            ctypes.byref(c_rate),
            nac_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(k_ic),
        )
        == 0
    )
    ov = [
        math.exp(-0.5 * s_hr) * (math.sqrt(s_hr) ** n) / math.sqrt(math.factorial(n))
        for n in range(32)
    ]
    ic_sum_exact = 0.0
    for n in range(31):
        d_ov = math.sqrt(n + 1) * ov[n + 1] - (
            math.sqrt(n) * ov[n - 1] if n > 0 else 0.0
        )
        v_ic = -nac_val * math.sqrt(0.5 * omega) * d_ov
        rho = math.exp(-0.5 * ((de_00 - n * omega) / sigma) ** 2) / (
            math.sqrt(2.0 * math.pi) * sigma
        )
        ic_sum_exact += (v_ic**2) * rho
    k_ic_exact = _AU_TO_S_INV * 2.0 * math.pi * ic_sum_exact
    assert abs(k_ic.value - k_ic_exact) / k_ic_exact < 1e-12
    assert k_ic.value > 1e9
