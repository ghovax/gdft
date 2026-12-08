"""In-memory verification of exact analytic CCSD gradients and CVS-EOM-CCSD RIXS."""

from __future__ import annotations

import ctypes
import time

import gdft._ffi as ffi
import numpy as np
import pytest
from gdft import ad, gto, scf
from gdft._bridge import require_lib_g16, require_lib_gdft
from gdft.interop import _init_c_job_from_mf
from gdft.x2c import cvs_eom_ccsd


def _call_rixs(
    mol: gto.Mole,
    *,
    cvs_ncore: int,
    n_core: int,
    n_val: int,
    omega_in: np.ndarray,
    omega_loss: np.ndarray,
    gamma_core: float = 0.005,
    gamma_final: float = 0.005,
    conv_tol: float = 1e-12,
    nthreads: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Invoke compiled C11 ``gdft_cvs_eomcc_rixs`` in memory."""
    mf = scf.RHF(mol, nthreads=nthreads).density_fit()
    mf.conv_tol = conv_tol
    mf.validate()
    lib = require_lib_gdft()
    lib_g16 = require_lib_g16()
    fn = lib.gdft_cvs_eomcc_rixs
    fn.argtypes = [
        ctypes.POINTER(ffi.gdft_job),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    fn.restype = ctypes.c_int
    job, _inp, func, _buf = _init_c_job_from_mf(mf, nthreads=nthreads)
    try:
        job.scf_err = conv_tol
        job.cc_tol = conv_tol
        job.eom_conv = 1e-10
        win = np.ascontiguousarray(omega_in, dtype=np.float64)
        wloss = np.ascontiguousarray(omega_loss, dtype=np.float64)
        core_exc = np.zeros(n_core, dtype=np.float64)
        core_osc = np.zeros(n_core, dtype=np.float64)
        val_exc = np.zeros(max(n_val, 1), dtype=np.float64)
        f_re = np.zeros((len(win), n_val + 1, 3, 3), dtype=np.float64)
        f_im = np.zeros((len(win), n_val + 1, 3, 3), dtype=np.float64)
        sigma = np.zeros((len(win), len(wloss)), dtype=np.float64)
        rc = fn(
            ctypes.byref(job),
            ctypes.c_int(cvs_ncore),
            ctypes.c_int(n_core),
            ctypes.c_int(n_val),
            ctypes.c_int(len(win)),
            win.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int(len(wloss)),
            wloss.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_double(gamma_core),
            ctypes.c_double(gamma_final),
            core_exc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            core_osc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            val_exc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            f_re.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            f_im.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            sigma.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        assert rc == 0, f"gdft_cvs_eomcc_rixs failed with rc={rc}"
        return core_exc, core_osc, val_exc[:n_val], f_re, f_im, sigma
    finally:
        lib_g16.g16_func_close(func)


@pytest.mark.parametrize(
    ("atom", "basis", "frozen"),
    [
        ("H 0 0 0; H 0 0 0.74", "def2-svp", 0),
        ("Li 0 0 0; H 0 0 1.6", "def2-svp", 0),
        ("Li 0 0 0; H 0 0 1.6", "def2-svp", 1),
        ("O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", "def2-svp", 0),
        (
            "N 0 0 0.11; H 0 0.94 -0.26; H 0.81 -0.47 -0.26; H -0.81 -0.47 -0.26",
            "def2-svp",
            0,
        ),
    ],
)
def t_ccsd_grad_fd(atom: str, basis: str, frozen: int) -> None:
    """Verify exact analytic C11 CCSD gradient matches central FD to < 1e-6 Ha/bohr."""
    mol = gto.M(atom=atom, basis=basis)
    x0 = mol.atom_coords(unit="Bohr")
    _, g_an = ad.grad(mol, x0, method="ccsd", frozen=frozen, conv_tol=1e-12, nthreads=2)

    h = 1e-4
    g_fd = np.zeros_like(x0)
    mf0 = scf.RHF(mol, nthreads=2).density_fit()
    mf0.conv_tol = 1e-12
    for a in range(mol.natm):
        for c in range(3):
            xp = x0.copy()
            xp[a, c] += h
            xm = x0.copy()
            xm[a, c] -= h
            mfp = mf0._clone_cfg()
            mfp.mol = mol.set_geom_(xp, unit="Bohr", inplace=False)
            mfm = mf0._clone_cfg()
            mfm.mol = mol.set_geom_(xm, unit="Bohr", inplace=False)
            ep = ad._cc_energy(
                mfp, method="ccsd", frozen=frozen, conv_tol=1e-12, nthreads=2
            )
            em = ad._cc_energy(
                mfm, method="ccsd", frozen=frozen, conv_tol=1e-12, nthreads=2
            )
            g_fd[a, c] = (ep - em) / (2.0 * h)

    assert np.max(np.abs(g_an - g_fd)) < 1e-6


def t_ccsd_grad_speedup() -> None:
    """Verify analytic CCSD gradient is significantly faster than 4th-order Richardson FD."""
    mol = gto.M(
        atom="N 0 0 0.11; H 0 0.94 -0.26; H 0.81 -0.47 -0.26; H -0.81 -0.47 -0.26",
        basis="def2-svp",
    )
    x0 = mol.atom_coords(unit="Bohr")
    mf = scf.RHF(mol, nthreads=1).density_fit()
    mf.conv_tol = 1e-11
    ad.grad(mol, x0, method="ccsd", density_fit=True, conv_tol=1e-11, nthreads=1)

    t0 = time.perf_counter()
    for _ in range(3):
        ad._cc_energy(mf, method="ccsd", conv_tol=1e-11, nthreads=1)
    t_sp = (time.perf_counter() - t0) / 3.0

    t0 = time.perf_counter()
    ad.grad(mol, x0, method="ccsd", density_fit=True, conv_tol=1e-11, nthreads=1)
    t_an = time.perf_counter() - t0

    est_richardson = 4.0 * 3.0 * mol.natm * t_sp
    assert est_richardson / t_an > 3.0


def t_rixs_optical_theorem_rayleigh() -> None:
    """Verify elastic Rayleigh peak at O 1s K-edge satisfies the Optical Theorem and matches XAS."""
    h2o = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="def2-svp")
    exc_xas, osc_xas = cvs_eom_ccsd(h2o, cvs_ncore=1, nroots=4)
    gamma_c = 0.005
    gamma_f = 0.005
    win = np.concatenate([exc_xas, [exc_xas[0] - 0.5]])
    wloss = np.array([0.0], dtype=np.float64)
    ce, co, ve, _f_re, f_im, sig = _call_rixs(
        h2o,
        cvs_ncore=1,
        n_core=4,
        n_val=3,
        omega_in=win,
        omega_loss=wloss,
        gamma_core=gamma_c,
        gamma_final=gamma_f,
    )
    assert np.max(np.abs(ce - exc_xas)) < 1e-6
    assert np.max(np.abs(co - osc_xas)) < 1e-6
    assert np.all(ve > 0.1)

    for iw, w0 in enumerate(win):
        im_tr = float(np.trace(f_im[iw, 0]))
        xas_lor = float(
            np.sum((1.5 * co / ce) * (gamma_c / ((ce - w0) ** 2 + gamma_c**2)))
        )
        assert abs(im_tr - xas_lor) < 1e-12

    bright = int(np.argmax(co))
    assert sig[bright, 0] > 100.0 * sig[-1, 0]


def t_rixs_rotational_invariance() -> None:
    """Verify isotropic RIXS cross-section and tensor invariants are SO(3)-invariant to < 1e-12."""
    h2o = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="def2-svp")
    ce0, _, ve0, _, _, _ = _call_rixs(
        h2o,
        cvs_ncore=1,
        n_core=4,
        n_val=3,
        omega_in=np.array([19.8]),
        omega_loss=np.array([0.0]),
    )
    win = ce0[:2]
    wloss = np.concatenate([[0.0], ve0])
    _, _, _, fr1, fi1, sig1 = _call_rixs(
        h2o, cvs_ncore=1, n_core=4, n_val=3, omega_in=win, omega_loss=wloss
    )

    a, b = 0.73, 0.41
    rz = np.array(
        [[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]]
    )
    rx = np.array(
        [[1.0, 0.0, 0.0], [0.0, np.cos(b), -np.sin(b)], [0.0, np.sin(b), np.cos(b)]]
    )
    rot = rz @ rx
    h2o_rot = h2o.set_geom_(
        h2o.atom_coords(unit="Bohr") @ rot.T, unit="Bohr", inplace=False
    )
    _, _, _, fr2, fi2, sig2 = _call_rixs(
        h2o_rot, cvs_ncore=1, n_core=4, n_val=3, omega_in=win, omega_loss=wloss
    )

    rel_err = float(np.max(np.abs(sig1 - sig2)) / max(float(np.max(sig1)), 1e-15))
    assert rel_err < 1e-11
    f1 = fr1 + 1j * fi1
    f2 = fr2 + 1j * fi2
    i1_1 = np.abs(np.trace(f1, axis1=-2, axis2=-1)) ** 2
    i1_2 = np.abs(np.trace(f2, axis1=-2, axis2=-1)) ** 2
    assert float(np.max(np.abs(i1_1 - i1_2)) / max(float(np.max(i1_1)), 1e-15)) < 1e-11


def t_rixs_inelastic_h2o_co() -> None:
    """Verify non-zero inelastic valence energy-loss RIXS peaks on H2O (O 1s) and CO (C 1s / O 1s)."""
    for atom, cvs_ncore in [
        ("O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", 1),
        ("C 0 0 0; O 0 0 1.128", 2),
    ]:
        mol = gto.M(atom=atom, basis="def2-svp")
        ce, _co, ve, _, _, _ = _call_rixs(
            mol,
            cvs_ncore=cvs_ncore,
            n_core=4,
            n_val=4,
            omega_in=np.array([10.5]),
            omega_loss=np.array([0.0]),
        )
        assert np.all(ce > 8.0)
        assert np.all(ve > 0.1)
        win = ce.copy()
        wloss = np.concatenate([[0.0], ve])
        _, _, _, fr, fi, sig = _call_rixs(
            mol, cvs_ncore=cvs_ncore, n_core=4, n_val=4, omega_in=win, omega_loss=wloss
        )
        inelastic_strength = (
            np.sum(fr[:, 1:] ** 2 + fi[:, 1:] ** 2, axis=(-2, -1)) / 9.0
        )
        assert float(np.max(inelastic_strength)) > 1e-4
        assert float(np.max(sig[:, 1:])) > 1e-3


test_ccsd_grad_fd = t_ccsd_grad_fd
test_ccsd_grad_speedup = t_ccsd_grad_speedup
test_rixs_optical_theorem_rayleigh = t_rixs_optical_theorem_rayleigh
test_rixs_rotational_invariance = t_rixs_rotational_invariance
test_rixs_inelastic_h2o_co = t_rixs_inelastic_h2o_co
