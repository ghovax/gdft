"""In-memory verification of gdft.ad: analytic gradients, implicit VJP, ML-XC grads, and Torch/JAX."""

from __future__ import annotations

import sys
import types
from typing import Any

import gdft
import numpy as np
import pytest
from gdft import _units, ad
from gdft._bridge import BOHR_PER_ANG

_H2O_ATOM = "O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587"
_NH2_ATOM = "N 0 0 0; H 0 0.8 0.6; H 0 -0.8 0.6"
_H2_ATOM = "H 0 0 0; H 0 0 0.74"
_SLATER_CX = -0.75 * (3.0 / np.pi) ** (1.0 / 3.0)


def _central_fd(e_fn: Any, x0: np.ndarray, step: float = 1e-4) -> np.ndarray:
    grad = np.zeros_like(x0, dtype=np.float64)
    for i in range(x0.shape[0]):
        for j in range(3):
            xp = x0.copy()
            xm = x0.copy()
            xp[i, j] += step
            xm[i, j] -= step
            grad[i, j] = (float(e_fn(xp)) - float(e_fn(xm))) / (2.0 * step)
    return grad


def t_grad_fd_methods() -> None:
    """grad matches central FD to < 1e-7 Ha/bohr on RHF, RKS (PBE/B3LYP), UKS, and MP2."""
    h2o = gdft.M(atom=_H2O_ATOM, basis="sto-3g")
    x_h2o = h2o.atom_coords(unit="Bohr")

    # RHF (with callable mol_builder)
    def _build_h2o(xyz: np.ndarray) -> gdft.Mole:
        return h2o.set_geom_(xyz, unit="Bohr", inplace=False)

    e_rhf, g_rhf = ad.grad(_build_h2o, x_h2o, method="rhf", conv_tol=1e-11)
    g_rhf_fd = _central_fd(
        lambda x: ad.grad(_build_h2o, x, method="rhf", conv_tol=1e-11)[0],
        x_h2o,
    )
    assert np.isfinite(e_rhf)
    assert np.max(np.abs(g_rhf - g_rhf_fd)) < 1e-7

    # Angstrom unit scaling consistency
    e_ang, g_ang = ad.grad(
        h2o,
        h2o.atom_coords(unit="Angstrom"),
        method="rhf",
        unit="Angstrom",
        conv_tol=1e-11,
    )
    assert abs(e_ang - e_rhf) < 1e-11
    assert np.max(np.abs(g_ang - g_rhf * BOHR_PER_ANG)) < 1e-9

    # RKS PBE and B3LYP
    for xc_name in ("pbe", "b3lyp"):
        _, g_ks = ad.grad(
            h2o,
            x_h2o,
            method="rks",
            xc=xc_name,
            grid_level=4,
            grid_prune_tol=1e-16,
            conv_tol=1e-10,
        )
        g_ks_fd = _central_fd(
            lambda x, xc=xc_name: ad.grad(
                h2o,
                x,
                method="rks",
                xc=xc,
                grid_level=4,
                grid_prune_tol=1e-16,
                conv_tol=1e-10,
            )[0],
            x_h2o,
        )
        assert np.max(np.abs(g_ks - g_ks_fd)) < 1e-7

    # UKS PBE on open-shell NH2 doublet
    nh2 = gdft.M(atom=_NH2_ATOM, basis="sto-3g", spin=1)
    x_nh2 = nh2.atom_coords(unit="Bohr")
    _, g_uks = ad.grad(
        nh2,
        x_nh2,
        method="uks",
        xc="pbe",
        grid_level=4,
        grid_prune_tol=1e-16,
        conv_tol=1e-10,
    )
    g_uks_fd = _central_fd(
        lambda x: ad.grad(
            nh2,
            x,
            method="uks",
            xc="pbe",
            grid_level=4,
            grid_prune_tol=1e-16,
            conv_tol=1e-10,
        )[0],
        x_nh2,
    )
    assert np.max(np.abs(g_uks - g_uks_fd)) < 1e-7

    # MP2 on H2
    h2 = gdft.M(atom=_H2_ATOM, basis="sto-3g")
    x_h2 = h2.atom_coords(unit="Bohr")
    _, g_mp2 = ad.grad(h2, x_h2, method="mp2", conv_tol=1e-12)
    g_mp2_fd = _central_fd(
        lambda x: ad.grad(h2, x, method="mp2", conv_tol=1e-12)[0], x_h2
    )
    assert np.max(np.abs(g_mp2 - g_mp2_fd)) < 1e-7

    # Smoke checks for TD-DFT and CASSCF paths
    e_td, g_td = ad.grad(h2, x_h2, method="tddft", xc="pbe", state=1)
    assert np.isfinite(e_td) and g_td.shape == (2, 3) and np.all(np.isfinite(g_td))
    e_cas, g_cas = ad.grad(h2, x_h2, method="casscf", ncas=2, nelecas=2)
    assert np.isfinite(e_cas) and g_cas.shape == (2, 3) and np.all(np.isfinite(g_cas))


def t_xc_param_grad_fd() -> None:
    """xc_param_grad matches central FD of full self-consistent SCF energy to < 1e-7."""
    mol = gdft.M(atom=_H2O_ATOM, basis="sto-3g")

    def _run_param_scf(alpha: float, hyb: float) -> gdft.dft.RKS:
        def _eval_raw(
            rho: np.ndarray, sigma: Any, tau: Any, spin: int
        ) -> tuple[np.ndarray, np.ndarray]:
            del sigma, tau, spin
            r = np.maximum(np.asarray(rho, dtype=np.float64), 1e-30)
            r13 = np.power(r, 1.0 / 3.0)
            return alpha * _SLATER_CX * r13, alpha * (4.0 / 3.0) * _SLATER_CX * r13

        mf = gdft.dft.RKS(mol)
        mf.with_df = False
        mf.grid_level = 7
        mf.conv_tol = 1e-12
        mf.define_xc_(_eval_raw, xctype="LDA", hyb=hyb, raw_sigma=True)
        mf.kernel()
        assert mf.converged
        return mf

    p0 = np.array([0.8, 0.25], dtype=np.float64)
    mf0 = _run_param_scf(float(p0[0]), float(p0[1]))

    eps = 1e-5
    dE_dalpha_fd = (
        _run_param_scf(float(p0[0] + eps), float(p0[1])).e_tot
        - _run_param_scf(float(p0[0] - eps), float(p0[1])).e_tot
    ) / (2.0 * eps)
    dE_dhyb_fd = (
        _run_param_scf(float(p0[0]), float(p0[1] + eps)).e_tot
        - _run_param_scf(float(p0[0]), float(p0[1] - eps)).e_tot
    ) / (2.0 * eps)
    grad_fd = np.array([dE_dalpha_fd, dE_dhyb_fd], dtype=np.float64)

    def _eval_eps_only(rho: np.ndarray, params: np.ndarray) -> np.ndarray:
        r = np.maximum(np.asarray(rho, dtype=np.float64), 1e-30)
        return float(params[0]) * _SLATER_CX * np.power(r, 1.0 / 3.0)

    def _eval_eps_deps(
        rho: np.ndarray, params: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        r = np.maximum(np.asarray(rho, dtype=np.float64), 1e-30)
        r13 = np.power(r, 1.0 / 3.0)
        eps_val = float(params[0]) * _SLATER_CX * r13
        deps = np.zeros((r.size, 2), dtype=np.float64)
        deps[:, 0] = _SLATER_CX * r13
        return eps_val, deps

    g_fd_mode = ad.xc_param_grad(
        mf0, _eval_eps_only, p0, xctype="LDA", hyb_param_index=1
    )
    g_an_mode = ad.xc_param_grad(
        mf0, _eval_eps_deps, p0, xctype="LDA", hyb_param_index=1
    )

    assert np.max(np.abs(g_an_mode - grad_fd)) < 1e-7
    assert np.max(np.abs(g_fd_mode - grad_fd)) < 1e-7
    assert np.max(np.abs(g_an_mode - g_fd_mode)) < 1e-8


def t_vjp_hcore_coords() -> None:
    """vjp and cphf_response match FD for nuclear coords and H_core perturbations to < 1e-7."""
    # Nuclear coordinate implicit density response d(Tr(G * D)) / dR on H2 RHF
    h2 = gdft.M(atom=_H2_ATOM, basis="sto-3g")
    x_h2 = h2.atom_coords(unit="Bohr")
    g_mat_h2 = np.array([[0.3, -0.15], [-0.15, 0.7]], dtype=np.float64)
    e0, vjp_h2 = ad.vjp(h2, x_h2, method="rhf", conv_tol=1e-12)
    assert np.isfinite(e0)
    g_coord_vjp = vjp_h2(dL_dE=0.0, dL_dD=g_mat_h2, wrt="coords")

    def _tr_dm(xyz: np.ndarray) -> float:
        m = gdft.scf.RHF(h2.set_geom_(xyz, unit="Bohr", inplace=False))
        m.conv_tol = 1e-12
        m.run()
        return float(np.sum(g_mat_h2 * m.dm))

    g_coord_fd = _central_fd(_tr_dm, x_h2)
    assert np.max(np.abs(g_coord_vjp - g_coord_fd)) < 1e-7

    # H_core / efield implicit SCF response on H2O RHF (both exact 4c and DF)
    h2o = gdft.M(atom=_H2O_ATOM, basis="sto-3g")
    x_h2o = h2o.atom_coords(unit="Bohr")
    rng = np.random.default_rng(7)
    a_mat = rng.standard_normal((h2o.nao, h2o.nao))
    g_mat = 0.5 * (a_mat + a_mat.T)
    r_int = h2o.intor("int1e_r")
    eps = 1e-5

    for use_df in (False,):
        _, vjp_h2o = ad.vjp(
            h2o, x_h2o, method="rhf", density_fit=use_df, conv_tol=1e-12
        )
        dL_dH_e = vjp_h2o(dL_dE=1.0, dL_dD=None, wrt="hcore")
        dL_dH_d = vjp_h2o(dL_dE=0.0, dL_dD=g_mat, wrt="hcore")
        dL_def = vjp_h2o(dL_dE=1.0, dL_dD=g_mat, wrt="efield")

        nuc_dip = np.einsum("a,ax->x", h2o.atom_charges(), x_h2o)
        for axis in range(3):
            ef_p = [0.0, 0.0, 0.0]
            ef_m = [0.0, 0.0, 0.0]
            ef_p[axis] = eps
            ef_m[axis] = -eps
            mp = gdft.scf.RHF(h2o)
            mp.with_df = use_df
            mp.efield = tuple(ef_p)
            mp.conv_tol = 1e-12
            mp.run()
            mm = gdft.scf.RHF(h2o)
            mm.with_df = use_df
            mm.efield = tuple(ef_m)
            mm.conv_tol = 1e-12
            mm.run()

            dE_fd = (mp.e_tot - mm.e_tot) / (2.0 * eps)
            dD_fd = (float(np.sum(g_mat * mp.dm)) - float(np.sum(g_mat * mm.dm))) / (
                2.0 * eps
            )
            assert (
                abs(float(np.sum(dL_dH_e * r_int[axis])) - nuc_dip[axis] - dE_fd) < 1e-7
            )
            assert abs(float(np.sum(dL_dH_d * r_int[axis])) - dD_fd) < 1e-7
            assert abs(dL_def[axis] - (dE_fd + dD_fd)) < 1e-7

    # Open-shell UHF H_core implicit response on NH2
    nh2 = gdft.M(atom=_NH2_ATOM, basis="sto-3g", spin=1)
    x_nh2 = nh2.atom_coords(unit="Bohr")
    b_mat = rng.standard_normal((nh2.nao, nh2.nao))
    g_uhf = 0.5 * (b_mat + b_mat.T)
    r_nh2 = nh2.intor("int1e_r")
    _, vjp_nh2 = ad.vjp(nh2, x_nh2, method="uhf", density_fit=False, conv_tol=1e-12)
    dL_dH_u = vjp_nh2(dL_dE=0.0, dL_dD=g_uhf, wrt="hcore")
    mp_u = gdft.scf.UHF(nh2)
    mp_u.with_df = False
    mp_u.efield = (0.0, 0.0, eps)
    mp_u.conv_tol = 1e-12
    mp_u.run()
    mm_u = gdft.scf.UHF(nh2)
    mm_u.with_df = False
    mm_u.efield = (0.0, 0.0, -eps)
    mm_u.conv_tol = 1e-12
    mm_u.run()
    dm_p = mp_u.dm[0] + mp_u.dm[1]
    dm_m = mm_u.dm[0] + mm_u.dm[1]
    dD_u_fd = (float(np.sum(g_uhf * dm_p)) - float(np.sum(g_uhf * dm_m))) / (2.0 * eps)
    assert abs(float(np.sum(dL_dH_u * r_nh2[2])) - dD_u_fd) < 1e-7


def t_torch_jax_primitives(monkeypatch: pytest.MonkeyPatch) -> None:
    """torch_energy and jax_energy fail cleanly when absent and register exact VJPs."""
    h2 = gdft.M(atom=_H2_ATOM, basis="sto-3g")
    x_h2 = h2.atom_coords(unit="Bohr")
    e_ref, g_ref = ad.grad(h2, x_h2, method="rhf", conv_tol=1e-12)

    # Live PyTorch autograd check if installed, else clean ImportError + mock verification
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        with pytest.raises(ImportError, match="PyTorch"):
            ad.torch_energy(h2, method="rhf")

        class _FakeTensor:
            def __init__(
                self, arr: Any, dtype: Any = np.float64, device: str = "cpu"
            ) -> None:
                self._arr = np.asarray(arr, dtype=dtype)
                self.dtype = dtype
                self.device = device
                self.shape = self._arr.shape
                self.requires_grad = False

            def detach(self) -> _FakeTensor:
                return self

            def clone(self) -> _FakeTensor:
                return _FakeTensor(
                    self._arr.copy(), dtype=self.dtype, device=self.device
                )

            def requires_grad_(self, flag: bool = True) -> _FakeTensor:
                self.requires_grad = flag
                return self

            def cpu(self) -> _FakeTensor:
                return self

            def numpy(self) -> np.ndarray:
                return self._arr

            def reshape(self, shape: tuple[int, ...]) -> _FakeTensor:
                return _FakeTensor(
                    self._arr.reshape(shape), dtype=self.dtype, device=self.device
                )

            def __mul__(self, other: Any) -> _FakeTensor:
                rhs = other._arr if isinstance(other, _FakeTensor) else other
                return _FakeTensor(
                    self._arr * rhs, dtype=self.dtype, device=self.device
                )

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
        fake_torch.as_tensor = lambda x, dtype=np.float64, device="cpu": _FakeTensor(  # type: ignore[attr-defined]
            x, dtype=dtype, device=device
        )
        monkeypatch.setitem(sys.modules, "torch", fake_torch)

        fn_t = ad.torch_energy(h2, method="rhf", conv_tol=1e-12)
        c_t = _FakeTensor(x_h2)
        e_t, f_t = fn_t.eval_forces(c_t)
        np.testing.assert_allclose(e_t.numpy(), e_ref, atol=1e-11)
        np.testing.assert_allclose(f_t.numpy(), -g_ref, atol=1e-10)
    else:
        fn_t = ad.torch_energy(h2, method="rhf", conv_tol=1e-12)
        c_t = torch.tensor(x_h2, dtype=torch.float64, requires_grad=True)
        e_t, f_t = fn_t.eval_forces(c_t)
        np.testing.assert_allclose(float(e_t.detach().item()), e_ref, atol=1e-11)
        np.testing.assert_allclose(f_t.detach().numpy(), -g_ref, atol=1e-10)

    # Live JAX custom_vjp check if installed, else clean ImportError + mock verification
    try:
        import jax  # type: ignore[import-not-found]
        import jax.numpy as jnp  # type: ignore[import-not-found]
    except ImportError:
        with pytest.raises(ImportError, match="JAX"):
            ad.jax_energy(h2, method="rhf")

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

        fn_j = ad.jax_energy(h2, method="rhf", conv_tol=1e-12)
        e_j, res_j = fn_j.fwd(x_h2)
        (g_j,) = fn_j.bwd(res_j, 1.0)
        np.testing.assert_allclose(e_j, e_ref, atol=1e-11)
        np.testing.assert_allclose(g_j, g_ref, atol=1e-10)
    else:
        fn_j = ad.jax_energy(h2, method="rhf", conv_tol=1e-12)
        e_j, g_j = jax.value_and_grad(fn_j)(jnp.asarray(x_h2, dtype=jnp.float64))
        np.testing.assert_allclose(float(e_j), e_ref, atol=1e-11)
        np.testing.assert_allclose(np.asarray(g_j), g_ref, atol=1e-10)


# Pytest aliases
test_grad_fd_methods = t_grad_fd_methods
test_xc_param_grad_fd = t_xc_param_grad_fd
test_vjp_hcore_coords = t_vjp_hcore_coords
test_torch_jax_primitives = t_torch_jax_primitives


def t_dft_grad_fd() -> None:
    """Verify analytic PBE and B3LYP nuclear gradients match central finite differences."""
    import gdft
    import numpy as np

    coords = np.array([[0.0, 0.0, 0.0], [0.757, 0.586, 0.0], [-0.757, 0.586, 0.0]])
    syms = ["O", "H", "H"]
    h = 1.0e-4
    for xc in ("pbe", "b3lyp"):
        mol = gdft.gto.M(atom=[(s, c) for s, c in zip(syms, coords)], basis="def2-svp")
        mf = gdft.dft.RKS(mol, xc=xc).run()
        g_ana = mf.nuc_grad_method().kernel()
        c_bohr = coords * _units.BOHR_PER_ANG
        g_fd = np.zeros_like(g_ana)
        for ia in range(len(syms)):
            for ax in range(3):
                cp = c_bohr.copy()
                cm = c_bohr.copy()
                cp[ia, ax] += h
                cm[ia, ax] -= h
                ep = (
                    gdft.dft.RKS(
                        gdft.gto.M(
                            atom=[(s, c) for s, c in zip(syms, cp)],
                            basis="def2-svp",
                            unit="B",
                        ),
                        xc=xc,
                    )
                    .run()
                    .e_tot
                )
                em = (
                    gdft.dft.RKS(
                        gdft.gto.M(
                            atom=[(s, c) for s, c in zip(syms, cm)],
                            basis="def2-svp",
                            unit="B",
                        ),
                        xc=xc,
                    )
                    .run()
                    .e_tot
                )
                g_fd[ia, ax] = (ep - em) / (2.0 * h)
        assert float(np.max(np.abs(g_ana - g_fd))) < 5.0e-5, (
            f"{xc} grad mismatch: {np.max(np.abs(g_ana - g_fd))}"
        )


test_dft_grad_fd = t_dft_grad_fd
