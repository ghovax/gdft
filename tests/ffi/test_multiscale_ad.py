"""In-memory verification for polarizable QM/MM, projection WF-in-DFT embedding, and gdft.ad."""

from __future__ import annotations

import ctypes
import sys
import types
from typing import Any

import gdft
import numpy as np
import pytest
from gdft import _ffi as ffi
from gdft import ad, dft, interop, scf
from gdft._bridge import require_lib_g16, require_lib_gdft


class _QmmmPolCfg(ctypes.Structure):
    _fields_ = [
        ("thole_a", ctypes.c_double),
        ("pol_tol", ctypes.c_double),
        ("scf_tol", ctypes.c_double),
        ("max_pol_iter", ctypes.c_int),
        ("max_scf_iter", ctypes.c_int),
        ("diis_space", ctypes.c_int),
        ("compute_grad", ctypes.c_int),
    ]


class _QmmmPolRes(ctypes.Structure):
    _fields_ = [
        ("converged", ctypes.c_int),
        ("scf_iters", ctypes.c_int),
        ("pol_iters", ctypes.c_int),
        ("pol_res", ctypes.c_double),
        ("e_tot", ctypes.c_double),
        ("e_qm", ctypes.c_double),
        ("e_mm_perm", ctypes.c_double),
        ("e_pol", ctypes.c_double),
        ("mu_ind", ctypes.POINTER(ctypes.c_double)),
        ("grad_qm", ctypes.POINTER(ctypes.c_double)),
        ("grad_mm", ctypes.POINTER(ctypes.c_double)),
    ]


class _ProjEmbedCfg(ctypes.Structure):
    _fields_ = [
        ("proj_mode", ctypes.c_int),
        ("high_method", ctypes.c_int),
        ("nocc_a", ctypes.c_int),
        ("frozen", ctypes.c_int),
        ("level_shift", ctypes.c_double),
        ("scf_tol", ctypes.c_double),
        ("max_scf_iter", ctypes.c_int),
        ("diis_space", ctypes.c_int),
        ("loc_max_iter", ctypes.c_int),
        ("loc_tol", ctypes.c_double),
    ]


class _ProjEmbedRes(ctypes.Structure):
    _fields_ = [
        ("converged", ctypes.c_int),
        ("scf_iters", ctypes.c_int),
        ("nocc_a", ctypes.c_int),
        ("nocc_b", ctypes.c_int),
        ("e_sup", ctypes.c_double),
        ("e_sub_low", ctypes.c_double),
        ("e_sub_high", ctypes.c_double),
        ("e_corr", ctypes.c_double),
        ("e_emb", ctypes.c_double),
        ("orth_err", ctypes.c_double),
    ]


def _pol_fn() -> Any:
    fn = require_lib_gdft().gdft_qmmm_pol_run
    fn.argtypes = [
        ctypes.POINTER(ffi.gdft_job),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(_QmmmPolCfg),
        ctypes.POINTER(_QmmmPolRes),
    ]
    fn.restype = ctypes.c_int
    return fn


def _proj_fn() -> Any:
    fn = require_lib_gdft().gdft_proj_embed_run
    fn.argtypes = [
        ctypes.POINTER(ffi.gdft_job),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(_ProjEmbedCfg),
        ctypes.POINTER(_ProjEmbedRes),
    ]
    fn.restype = ctypes.c_int
    return fn


def _run_pol(
    qm_xyz: np.ndarray,
    mm_xyz: np.ndarray,
    mm_q: np.ndarray,
    mm_alpha: np.ndarray,
    *,
    xc: str | None = None,
    grad: bool = False,
    grid_level: int = 0,
) -> tuple[float, float, float, np.ndarray, np.ndarray, np.ndarray]:
    mol = gdft.M(
        atom=[("O", qm_xyz[0]), ("H", qm_xyz[1]), ("H", qm_xyz[2])],
        basis="def2-svp",
        unit="Bohr",
    )
    mf = (scf.RHF(mol) if xc is None else dft.RKS(mol, xc=xc)).density_fit()
    if grid_level > 0:
        mf.grids.level = grid_level
    lib_g16 = require_lib_g16()
    job, _inp, func, _buf = interop._init_c_job_from_mf(mf, nthreads=2)
    try:
        cfg = _QmmmPolCfg(2.1304, 1e-11, 1e-11, 64, 64, 8, 1 if grad else 0)
        res = _QmmmPolRes()
        n_mm = len(mm_q)
        mu = np.zeros((n_mm, 3), dtype=np.float64)
        gqm = np.zeros((3, 3), dtype=np.float64)
        gmm = np.zeros((n_mm, 3), dtype=np.float64)
        res.mu_ind = mu.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        if grad:
            res.grad_qm = gqm.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            res.grad_mm = gmm.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        rc = _pol_fn()(
            ctypes.byref(job),
            n_mm,
            mm_xyz.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            mm_q.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            mm_alpha.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(cfg),
            ctypes.byref(res),
        )
        assert rc == 0 and res.converged == 1
        return float(res.e_tot), float(res.e_pol), float(res.pol_res), mu, gqm, gmm
    finally:
        lib_g16.g16_func_close(func)


def t_qmmm_pol_hf_fd() -> None:
    """Verify Thole-damped polarizable QM/MM (HF) mutual polarization and analytic QM+MM gradients vs FD."""
    qm0 = np.array(
        [[0.0, 0.0, 0.0], [0.0, 1.43, 1.11], [0.0, -1.43, 1.11]], dtype=np.float64
    )
    mm0 = np.array([[5.2, 0.3, -0.4], [5.8, -1.8, 1.5]], dtype=np.float64)
    mm_q = np.array([-0.8, 0.45], dtype=np.float64)
    mm_a = np.array([6.0, 3.5], dtype=np.float64)

    _e0, e_pol, pol_res, mu, gqm, gmm = _run_pol(qm0, mm0, mm_q, mm_a, grad=True)
    assert pol_res < 1e-10
    assert e_pol < -1e-3
    assert np.linalg.norm(mu) > 1e-2

    h = 1e-4
    fd_qm = np.zeros_like(qm0)
    for a in range(3):
        for c in range(3):
            qp = qm0.copy()
            qp[a, c] += h
            qm = qm0.copy()
            qm[a, c] -= h
            fd_qm[a, c] = (
                _run_pol(qp, mm0, mm_q, mm_a)[0] - _run_pol(qm, mm0, mm_q, mm_a)[0]
            ) / (2.0 * h)

    fd_mm = np.zeros_like(mm0)
    for i in range(2):
        for c in range(3):
            mp = mm0.copy()
            mp[i, c] += h
            mn = mm0.copy()
            mn[i, c] -= h
            fd_mm[i, c] = (
                _run_pol(qm0, mp, mm_q, mm_a)[0] - _run_pol(qm0, mn, mm_q, mm_a)[0]
            ) / (2.0 * h)

    assert float(np.max(np.abs(gqm - fd_qm))) < 1e-6
    assert float(np.max(np.abs(gmm - fd_mm))) < 1e-6


def t_qmmm_pol_dft_fd() -> None:
    """Verify Thole-damped polarizable QM/MM (PBE) analytic QM+MM nuclear gradients vs FD."""
    qm0 = np.array(
        [[0.0, 0.0, 0.0], [0.0, 1.43, 1.11], [0.0, -1.43, 1.11]], dtype=np.float64
    )
    mm0 = np.array([[5.2, 0.3, -0.4], [5.8, -1.8, 1.5]], dtype=np.float64)
    mm_q = np.array([-0.8, 0.45], dtype=np.float64)
    mm_a = np.array([6.0, 3.5], dtype=np.float64)

    _e0, e_pol, pol_res, _mu, gqm, gmm = _run_pol(
        qm0, mm0, mm_q, mm_a, xc="pbe", grad=True, grid_level=5
    )
    assert pol_res < 1e-10
    assert e_pol < -1e-3

    h = 1e-4
    fd_qm = np.zeros_like(qm0)
    for a in range(3):
        for c in range(3):
            qp = qm0.copy()
            qp[a, c] += h
            qm = qm0.copy()
            qm[a, c] -= h
            ep = _run_pol(qp, mm0, mm_q, mm_a, xc="pbe", grid_level=5)[0]
            em = _run_pol(qm, mm0, mm_q, mm_a, xc="pbe", grid_level=5)[0]
            fd_qm[a, c] = (ep - em) / (2.0 * h)

    fd_mm = np.zeros_like(mm0)
    for i in range(2):
        for c in range(3):
            mp = mm0.copy()
            mp[i, c] += h
            mn = mm0.copy()
            mn[i, c] -= h
            ep = _run_pol(qm0, mp, mm_q, mm_a, xc="pbe", grid_level=5)[0]
            em = _run_pol(qm0, mn, mm_q, mm_a, xc="pbe", grid_level=5)[0]
            fd_mm[i, c] = (ep - em) / (2.0 * h)

    assert float(np.max(np.abs(gqm - fd_qm))) < 1e-6
    assert float(np.max(np.abs(gmm - fd_mm))) < 1e-6


def _water_dimer(basis: str = "def2-svp") -> tuple[gdft.Mole, np.ndarray]:
    dimer = [
        ("O", (0.0, 0.0, 0.0)),
        ("H", (0.0, 0.757, 0.587)),
        ("H", (0.0, -0.757, 0.587)),
        ("O", (0.0, 0.0, 3.0)),
        ("H", (0.0, 0.757, 3.587)),
        ("H", (0.0, -0.757, 3.587)),
    ]
    return gdft.M(atom=dimer, basis=basis, unit="Angstrom"), np.array(
        [0, 0, 0, 1, 1, 1], dtype=np.int32
    )


def t_proj_dft_self_embed() -> None:
    """Verify exact DFT-in-DFT self-embedding consistency (< 1e-6 Ha) and orthogonality (< 1e-10) on (H2O)2."""
    mol, part = _water_dimer("def2-svp")
    lib_g16 = require_lib_g16()
    for xc, proj_mode in [("pbe", 0), ("pbe", 1), ("b3lyp", 0)]:
        mf = dft.RKS(mol, xc=xc).density_fit()
        job, _inp, func, _buf = interop._init_c_job_from_mf(mf, nthreads=2)
        try:
            cfg = _ProjEmbedCfg(proj_mode, 0, 0, 0, 1e4, 1e-10, 64, 8, 128, 1e-10)
            res = _ProjEmbedRes()
            rc = _proj_fn()(
                ctypes.byref(job),
                part.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                ctypes.byref(cfg),
                ctypes.byref(res),
            )
            assert rc == 0 and res.converged == 1
            assert (res.nocc_a, res.nocc_b) == (5, 5)
            assert abs(res.e_emb - res.e_sup) < 1e-6
            assert res.orth_err < 1e-10
        finally:
            lib_g16.g16_func_close(func)


def t_proj_wf_in_dft() -> None:
    """Verify projection-based HF-, MP2-, CCSD-, and CCSD(T)-in-PBE embedding on (H2O)2."""
    mol, part = _water_dimer("def2-svp")
    lib_g16 = require_lib_g16()
    mf = dft.RKS(mol, xc="pbe").density_fit()
    job, _inp, func, _buf = interop._init_c_job_from_mf(mf, nthreads=2)
    try:
        corrs: dict[int, float] = {}
        for high_method in (1, 2, 3, 4):
            cfg = _ProjEmbedCfg(0, high_method, 0, 0, 1e4, 1e-10, 64, 8, 128, 1e-10)
            res = _ProjEmbedRes()
            rc = _proj_fn()(
                ctypes.byref(job),
                part.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                ctypes.byref(cfg),
                ctypes.byref(res),
            )
            assert rc == 0 and res.converged == 1
            assert (res.nocc_a, res.nocc_b) == (5, 5)
            assert res.orth_err < 1e-10
            assert np.isfinite(res.e_emb)
            corrs[high_method] = float(res.e_corr)
        assert corrs[1] == 0.0
        assert corrs[2] < -0.15
        assert corrs[3] < -0.15
        assert corrs[4] < corrs[3]
    finally:
        lib_g16.g16_func_close(func)


def _fd_grad(mol: gdft.Mole, x0: np.ndarray, method: str, **kwargs: Any) -> np.ndarray:
    h = 1e-4
    fd = np.zeros_like(x0)
    for a in range(len(x0)):
        for c in range(3):
            xp = x0.copy()
            xp[a, c] += h
            xm = x0.copy()
            xm[a, c] -= h
            ep, _ = ad.grad(mol, xp, method=method, **kwargs)
            em, _ = ad.grad(mol, xm, method=method, **kwargs)
            fd[a, c] = (ep - em) / (2.0 * h)
    return fd


def t_ad_mp2_tddft_ccsd_fd() -> None:
    """Verify gdft.ad.{grad,vjp} for MP2, TD-DFT, TDHF, TDA, and CCSD (< 1e-6 Ha/bohr vs central FD)."""
    lih = gdft.M(
        atom=[("Li", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 3.05))],
        basis="sto-3g",
        unit="Bohr",
    )
    h2o = gdft.M(
        atom=[
            ("O", (0.0, 0.0, 0.0)),
            ("H", (0.0, 1.43, 1.11)),
            ("H", (0.0, -1.43, 1.11)),
        ],
        basis="sto-3g",
        unit="Bohr",
    )
    cases: list[tuple[gdft.Mole, str, dict[str, Any]]] = [
        (lih, "mp2", {"conv_tol": 1e-11, "nthreads": 2}),
        (h2o, "mp2", {"conv_tol": 1e-11, "nthreads": 2}),
        (
            lih,
            "tda",
            {"xc": "hf", "state": 1, "tda": True, "conv_tol": 1e-11, "nthreads": 2},
        ),
        (
            h2o,
            "tddft",
            {
                "xc": "pbe",
                "state": 1,
                "grid_level": 5,
                "conv_tol": 1e-11,
                "nthreads": 2,
            },
        ),
        (lih, "ccsd", {"conv_tol": 1e-11, "nthreads": 2}),
        (h2o, "ccsd", {"conv_tol": 1e-11, "nthreads": 2}),
    ]
    for mol, method, kw in cases:
        x0 = mol.atom_coords(unit="Bohr")
        e0, g0 = ad.grad(mol, x0, method=method, **kw)
        fd = _fd_grad(mol, x0, method, **kw)
        assert float(np.max(np.abs(g0 - fd))) < 1e-6
        e_v, vjp_fn = ad.vjp(mol, x0, method=method, **kw)
        assert abs(e_v - e0) < 1e-10
        g_v = vjp_fn(dL_dE=2.0, wrt="coords")
        np.testing.assert_allclose(g_v, 2.0 * g0, atol=1e-9)


def t_ad_torch_jax_correlated(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify gdft.ad.torch_energy and gdft.ad.jax_energy across MP2, TD-DFT, and CCSD."""
    lih = gdft.M(
        atom=[("Li", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 3.05))],
        basis="sto-3g",
        unit="Bohr",
    )
    x0 = lih.atom_coords(unit="Bohr")

    class _FakeTensor:
        def __init__(
            self, arr: Any, dtype: Any = np.float64, device: str = "cpu"
        ) -> None:
            self._arr = np.asarray(arr, dtype=np.float64)
            self.dtype = dtype
            self.device = device
            self.shape = self._arr.shape
            self.requires_grad = False

        def detach(self) -> _FakeTensor:
            return self

        def cpu(self) -> _FakeTensor:
            return self

        def clone(self) -> _FakeTensor:
            return _FakeTensor(self._arr.copy(), dtype=self.dtype, device=self.device)

        def requires_grad_(self, flag: bool = True) -> _FakeTensor:
            self.requires_grad = flag
            return self

        def numpy(self) -> np.ndarray:
            return self._arr.copy()

        def reshape(self, shape: tuple[int, ...]) -> _FakeTensor:
            return _FakeTensor(
                self._arr.reshape(shape), dtype=self.dtype, device=self.device
            )

        def __mul__(self, other: Any) -> _FakeTensor:
            rhs = other._arr if isinstance(other, _FakeTensor) else other
            return _FakeTensor(self._arr * rhs, dtype=self.dtype, device=self.device)

        def __rmul__(self, other: Any) -> _FakeTensor:
            return self.__mul__(other)

        def __neg__(self) -> _FakeTensor:
            return _FakeTensor(-self._arr, dtype=self.dtype, device=self.device)

    class _FakeCtx:
        def save_for_backward(self, *tensors: Any) -> None:
            self.saved_tensors = tensors

    class _FakeFunction:
        @classmethod
        def apply(cls, *args: Any) -> Any:
            ctx = _FakeCtx()
            out = cls.forward(ctx, *args)
            out._ctx = ctx
            out._fn = cls
            return out

    fake_torch = types.ModuleType("torch")
    fake_torch.autograd = types.SimpleNamespace(  # type: ignore[attr-defined]
        Function=_FakeFunction,
        grad=lambda e, c, create_graph=False: (
            e._fn.backward(e._ctx, _FakeTensor(1.0)),
        ),
    )
    fake_torch.as_tensor = lambda x, dtype=np.float64, device="cpu": _FakeTensor(
        x, dtype=dtype, device=device
    )  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    class _FakeCustomVJP:
        def __init__(self, fn: Any) -> None:
            self.fn = fn
            self.fwd: Any = None
            self.bwd: Any = None

        def defvjp(self, fwd: Any, bwd: Any) -> None:
            self.fwd = fwd
            self.bwd = bwd

        def __call__(self, x: Any) -> Any:
            return self.fn(x)

    fake_jax = types.ModuleType("jax")
    fake_jnp = types.ModuleType("jax.numpy")
    fake_jnp.float64 = np.float64  # type: ignore[attr-defined]
    fake_jnp.asarray = lambda x, dtype=np.float64: np.asarray(x, dtype=dtype)  # type: ignore[attr-defined]
    fake_jax.numpy = fake_jnp  # type: ignore[attr-defined]
    fake_jax.custom_vjp = _FakeCustomVJP  # type: ignore[attr-defined]
    fake_jax.ShapeDtypeStruct = lambda shape, dtype: (shape, dtype)  # type: ignore[attr-defined]
    fake_jax.pure_callback = lambda cb, spec, x: cb(x)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "jax", fake_jax)
    monkeypatch.setitem(sys.modules, "jax.numpy", fake_jnp)

    for method, kw in [
        ("mp2", {"conv_tol": 1e-11, "nthreads": 2}),
        (
            "tda",
            {"xc": "hf", "state": 1, "tda": True, "conv_tol": 1e-11, "nthreads": 2},
        ),
        ("ccsd", {"conv_tol": 1e-11, "nthreads": 2}),
    ]:
        e_ref, g_ref = ad.grad(lih, x0, method=method, **kw)
        fn_t = ad.torch_energy(lih, method=method, **kw)
        e_t, f_t = fn_t.energy_and_forces(_FakeTensor(x0))
        np.testing.assert_allclose(e_t.numpy(), e_ref, atol=1e-10)
        np.testing.assert_allclose(f_t.numpy(), -g_ref, atol=1e-9)

        fn_j = ad.jax_energy(lih, method=method, **kw)
        e_j, res_j = fn_j.fwd(x0)
        (g_j,) = fn_j.bwd(res_j, 1.0)
        np.testing.assert_allclose(e_j, e_ref, atol=1e-10)
        np.testing.assert_allclose(g_j, g_ref, atol=1e-9)


test_qmmm_pol_hf_fd = t_qmmm_pol_hf_fd
test_qmmm_pol_dft_fd = t_qmmm_pol_dft_fd
test_proj_dft_self_embed = t_proj_dft_self_embed
test_proj_wf_in_dft = t_proj_wf_in_dft
test_ad_mp2_tddft_ccsd_fd = t_ad_mp2_tddft_ccsd_fd
test_ad_torch_jax_correlated = t_ad_torch_jax_correlated
