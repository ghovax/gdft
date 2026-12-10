"""In-memory validation tests for native C11 DF-ADC(2) and Breit-Pauli/SOMF SOC."""

from __future__ import annotations

import ctypes
import math

import gdft
import numpy as np
import pytest
from gdft._ffi import gdft_adc2_cfg as _Adc2Cfg
from gdft._intor import _init_c_job
from gdft._units import HARTREE_CM as HA2CM
from gdft._units import HARTREE_EV as HA2EV
from gdft._units import SPEED_LIGHT_AU
from gdft.tdscf import _C_DBL_P, ADC2, _bind_adc_soc, soc_ao_ints, soc_matrix

ALPHA = 1.0 / SPEED_LIGHT_AU

H2O_XYZ = [
    ("O", (0.0, 0.0, 0.0)),
    ("H", (0.0, 0.757, 0.587)),
    ("H", (0.0, -0.757, 0.587)),
]
CH2O_XYZ = [
    ("C", (0.0, 0.0, 0.0)),
    ("O", (0.0, 0.0, 1.205)),
    ("H", (0.0, 0.942, -0.587)),
    ("H", (0.0, -0.942, -0.587)),
]
C2H4_XYZ = [
    ("C", (0.0, 0.0, 0.6695)),
    ("C", (0.0, 0.0, -0.6695)),
    ("H", (0.0, 0.9289, 1.2321)),
    ("H", (0.0, -0.9289, 1.2321)),
    ("H", (0.0, 0.9289, -1.2321)),
    ("H", (0.0, -0.9289, -1.2321)),
]
H2S_XYZ = [
    ("S", (0.0, 0.0, 0.0)),
    ("H", (0.0, 0.961, 0.927)),
    ("H", (0.0, -0.961, 0.927)),
]


def _xyz_str(atoms: list[tuple[str, tuple[float, float, float]]]) -> str:
    return "; ".join(f"{sym} {x:.12f} {y:.12f} {z:.12f}" for sym, (x, y, z) in atoms)


def _rot_matrix(a: float, b: float, g: float) -> np.ndarray:
    ca, sa = math.cos(a), math.sin(a)
    cb, sb = math.cos(b), math.sin(b)
    cg, sg = math.cos(g), math.sin(g)
    rz1 = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])
    ry = np.array([[cb, 0.0, sb], [0.0, 1.0, 0.0], [-sb, 0.0, cb]])
    rz2 = np.array([[cg, -sg, 0.0], [sg, cg, 0.0], [0.0, 0.0, 1.0]])
    return rz1 @ ry @ rz2


def _rotate_atoms(
    atoms: list[tuple[str, tuple[float, float, float]]], rmat: np.ndarray
) -> str:
    rot = []
    for sym, xyz in atoms:
        v = rmat @ np.asarray(xyz, dtype=np.float64)
        rot.append((sym, (float(v[0]), float(v[1]), float(v[2]))))
    return _xyz_str(rot)


def _run_c_adc2_pyscf(pmf: object, *, nstates: int, triplet: bool) -> np.ndarray:
    from pyscf import lib as plib

    b_ao = np.ascontiguousarray(
        np.concatenate([plib.unpack_tril(e) for e in pmf.with_df.loop()], axis=0),
        dtype=np.float64,
    )
    c_mo = np.ascontiguousarray(pmf.mo_coeff, dtype=np.float64)
    eps = np.ascontiguousarray(pmf.mo_energy, dtype=np.float64)
    naux, nao, _ = b_ao.shape
    nocc = pmf.mol.nelectron // 2
    nvirt = nao - nocc
    co = np.ascontiguousarray(c_mo[:, :nocc], dtype=np.float64)
    cv = np.ascontiguousarray(c_mo[:, nocc:], dtype=np.float64)
    eo = np.ascontiguousarray(eps[:nocc], dtype=np.float64)
    ev = np.ascontiguousarray(eps[nocc:], dtype=np.float64)

    gm = gdft.gto.M(atom=pmf.mol.atom, basis="def2-svp")
    job, _kj, _kb, _ka = _init_c_job(gm)
    clib = _bind_adc_soc()
    cfg = _Adc2Cfg(
        nstates=nstates,
        triplet=1 if triplet else 0,
        frozen=0,
        max_cycle=80,
        max_macro=12,
        conv_tol=1e-6,
    )
    exc = np.zeros(nstates, dtype=np.float64)
    amps = np.zeros((nstates, nocc * nvirt), dtype=np.float64)
    conv = ctypes.c_int(0)
    rc = clib.gdft_adc2_df(
        ctypes.cast(job.bl, ctypes.c_void_p),
        naux,
        nao,
        nocc,
        nvirt,
        int(job.nthreads) if job.nthreads > 0 else 1,
        b_ao.ctypes.data_as(_C_DBL_P),
        co.ctypes.data_as(_C_DBL_P),
        cv.ctypes.data_as(_C_DBL_P),
        eo.ctypes.data_as(_C_DBL_P),
        ev.ctypes.data_as(_C_DBL_P),
        ctypes.cast(0, _C_DBL_P),
        ctypes.byref(cfg),
        exc.ctypes.data_as(_C_DBL_P),
        amps.ctypes.data_as(_C_DBL_P),
        ctypes.cast(0, _C_DBL_P),
        ctypes.cast(0, _C_DBL_P),
        ctypes.cast(0, _C_DBL_P),
        ctypes.byref(conv),
    )
    assert rc == 0
    assert conv.value == 1
    return exc


@pytest.mark.parametrize(
    ("name", "atoms", "nroots"),
    [
        ("h2o", H2O_XYZ, 4),
        ("ch2o", CH2O_XYZ, 5),
        ("c2h4", C2H4_XYZ, 4),
    ],
)
def test_adc2_singlet_pyscf_oracle(
    name: str, atoms: list[tuple[str, tuple[float, float, float]]], nroots: int
) -> None:
    pyscf = pytest.importorskip("pyscf")
    from pyscf import adc as pyscf_adc

    xyz = _xyz_str(atoms)
    pm = pyscf.gto.M(atom=xyz, basis="def2-svp", verbose=0)
    pmf = pyscf.scf.RHF(pm).density_fit(auxbasis="def2-svp-ri").run()
    padc = pyscf_adc.ADC(pmf)
    padc.method = "adc(2)"
    padc.method_type = "ee"
    pe, _, _, _ = padc.kernel(nroots=nroots)

    ge = _run_c_adc2_pyscf(pmf, nstates=nroots, triplet=False)
    err_ev = float(np.max(np.abs(ge - pe))) * HA2EV
    assert err_ev < 1e-4, f"{name} ADC(2) singlet max error {err_ev:.2e} eV >= 1e-4 eV"


def test_adc2_triplet_pyscf_oracle() -> None:
    pyscf = pytest.importorskip("pyscf")
    from pyscf import adc as pyscf_adc

    xyz = _xyz_str(H2O_XYZ)
    pm = pyscf.gto.M(atom=xyz, basis="def2-svp", verbose=0)
    pmf_r = pyscf.scf.RHF(pm).density_fit(auxbasis="def2-svp-ri").run()
    pr = pyscf_adc.ADC(pmf_r)
    pr.method = "adc(2)"
    pr.method_type = "ee"
    es, _, _, _ = pr.kernel(nroots=4)

    pmf_u = pyscf.scf.UHF(pm).density_fit(auxbasis="def2-svp-ri").run()
    pu = pyscf_adc.ADC(pmf_u)
    pu.method = "adc(2)"
    pu.method_type = "ee"
    eu, _, _, _ = pu.kernel(nroots=8)
    et_ref = np.array(
        [x for x in eu if np.min(np.abs(x - es)) > 1e-5][:4], dtype=np.float64
    )

    ge = _run_c_adc2_pyscf(pmf_r, nstates=4, triplet=True)
    err_ev = float(np.max(np.abs(ge - et_ref))) * HA2EV
    assert err_ev < 1e-4, f"h2o ADC(2) triplet max error {err_ev:.2e} eV >= 1e-4 eV"


def test_adc2_frozen_core() -> None:
    gm = gdft.gto.M(atom=_xyz_str(H2O_XYZ), basis="def2-svp")
    gmf = gdft.scf.RHF(gm).run()

    s_adc = ADC2(gmf, nstates=3, singlet=True).run()
    t_adc = ADC2(gmf, nstates=3, singlet=False, triplet=True).run()
    assert s_adc.converged and t_adc.converged
    assert s_adc.e is not None and t_adc.e is not None
    assert s_adc.xy is not None and t_adc.xy is not None
    assert float(t_adc.e[0]) < float(s_adc.e[0])
    assert np.all(s_adc.osc >= 0.0) and float(np.max(s_adc.osc)) > 1e-3
    assert np.allclose(t_adc.osc, 0.0, atol=1e-14)
    assert np.all((s_adc.r2_norm > 0.0) & (s_adc.r2_norm < 0.5))
    for k in range(3):
        assert abs(float(np.linalg.norm(s_adc.xy[k])) - 1.0) < 1e-10

    f_adc = ADC2(gmf, nstates=2, singlet=True, frozen=1).run()
    assert f_adc.converged and f_adc.e is not None and f_adc.xy is not None
    assert f_adc.xy.shape == (
        2,
        gm.nelectron // 2 - 1,
        gmf.mo_coeff.shape[1] - gm.nelectron // 2,
    )
    assert float(np.max(np.abs(f_adc.e - s_adc.e[:2]))) < 5e-3


@pytest.mark.parametrize("atoms", [H2O_XYZ, CH2O_XYZ, H2S_XYZ])
def test_soc_bp1e_ao_ints_vs_pyscf(
    atoms: list[tuple[str, tuple[float, float, float]]],
) -> None:
    pyscf = pytest.importorskip("pyscf")
    xyz = _xyz_str(atoms)
    pm = pyscf.gto.M(atom=xyz, basis="def2-svp", verbose=0)
    w_py = 0.5 * (ALPHA**2) * pm.intor("int1e_pnucxp_sph")

    gm = gdft.gto.M(atom=xyz, basis="def2-svp")
    gmf = gdft.scf.RHF(gm).run()
    w_gd = soc_ao_ints(gmf, mode="bp1e")

    assert w_gd.shape == w_py.shape
    assert float(np.max(np.abs(w_gd - w_py))) < 1e-12
    assert float(np.max(np.abs(w_gd + w_gd.transpose(0, 2, 1)))) < 1e-15


def test_soc_el_sayed_heavy() -> None:
    gm_h2o = gdft.gto.M(atom=_xyz_str(H2O_XYZ), basis="def2-svp")
    gmf_h2o = gdft.scf.RHF(gm_h2o).run()
    _, rms_h2o_bp = soc_matrix(gmf_h2o, mode="bp1e", nstates=3, tda=True)
    _, rms_h2o_sf = soc_matrix(gmf_h2o, mode="somf", nstates=3, tda=True)
    _, rms_h2o_zf = soc_matrix(gmf_h2o, mode="zeff", nstates=3, tda=True)
    assert float(np.max(rms_h2o_sf)) < float(np.max(rms_h2o_bp))
    assert float(np.max(rms_h2o_zf)) < float(np.max(rms_h2o_bp))

    gm_ch2o = gdft.gto.M(atom=_xyz_str(CH2O_XYZ), basis="def2-svp")
    gmf_ch2o = gdft.scf.RHF(gm_ch2o).run()
    _, rms_ch2o_bp = soc_matrix(gmf_ch2o, mode="bp1e", nstates=3, tda=True)
    _, rms_ch2o_sf = soc_matrix(gmf_ch2o, mode="somf", nstates=3, tda=True)
    # El-Sayed's rule: S1(n->pi*) <-> T1(n->pi*) is forbidden (~0), S1 <-> T2(pi->pi*) is large (~45-70 cm^-1).
    assert float(rms_ch2o_sf[1, 0]) < 1e-6
    assert 30.0 < float(rms_ch2o_sf[1, 1]) < float(rms_ch2o_bp[1, 1]) < 80.0

    gm_h2s = gdft.gto.M(atom=_xyz_str(H2S_XYZ), basis="def2-svp")
    gmf_h2s = gdft.scf.RHF(gm_h2s).run()
    _, rms_h2s_sf = soc_matrix(gmf_h2s, mode="somf", nstates=3, tda=True)
    assert float(np.max(rms_h2s_sf)) > 2.0 * float(np.max(rms_h2o_sf))


@pytest.mark.parametrize("mode", ["bp1e", "somf"])
@pytest.mark.parametrize("atoms", [H2O_XYZ, CH2O_XYZ, H2S_XYZ])
def test_soc_hermitian_rot3d(
    mode: str, atoms: list[tuple[str, tuple[float, float, float]]]
) -> None:
    rmat = _rot_matrix(0.73, 1.19, -0.42)
    gm0 = gdft.gto.M(atom=_xyz_str(atoms), basis="def2-svp")
    gmf0 = gdft.scf.RHF(gm0).run()
    sc0, rms0 = soc_matrix(gmf0, mode=mode, nstates=3, tda=True)

    # Hermitian and spherical-tensor relations: m_s = (-1, 0, +1).
    assert float(np.max(np.abs(sc0[:, :, 1].real))) < 1e-14
    assert float(np.max(np.abs(sc0[:, :, 2] - np.conj(sc0[:, :, 0])))) < 1e-14
    rms_check = np.sqrt(np.sum(np.abs(sc0) ** 2, axis=-1)) * HA2CM
    assert float(np.max(np.abs(rms_check - rms0))) < 1e-11

    gm1 = gdft.gto.M(atom=_rotate_atoms(atoms, rmat), basis="def2-svp")
    gmf1 = gdft.scf.RHF(gm1).run()
    _, rms1 = soc_matrix(gmf1, mode=mode, nstates=3, tda=True)
    assert float(np.max(np.abs(rms0 - rms1))) < 1e-10


def test_soc_adc2_rpa() -> None:
    gm = gdft.gto.M(atom=_xyz_str(CH2O_XYZ), basis="def2-svp")
    gmf = gdft.scf.RHF(gm).run()
    s_adc = ADC2(gmf, nstates=2, singlet=True).run()
    t_adc = ADC2(gmf, nstates=2, singlet=False, triplet=True).run()
    sc_adc, rms_adc = soc_matrix(gmf, s_adc, t_adc, mode="somf", include_s0=True)
    assert sc_adc.shape == (3, 2, 3)
    assert rms_adc.shape == (3, 2)
    assert float(rms_adc[1, 0]) < 1e-6
    assert float(rms_adc[1, 1]) > 25.0

    sc_rpa, rms_rpa = soc_matrix(
        gmf, mode="somf", nstates=2, tda=False, include_s0=True
    )
    assert sc_rpa.shape == (3, 2, 3)
    assert min(float(rms_rpa[1, 0]), float(rms_rpa[1, 1])) < 1e-6
    assert max(float(rms_rpa[1, 0]), float(rms_rpa[1, 1])) > 25.0
