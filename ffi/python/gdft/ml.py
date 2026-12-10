r"""On-the-fly :math:`\Delta`-ML / equivariant MLIP active learning driver backed by C11 gdft_api_batch_run + DLPack.

All internal training energies, nuclear forces, and XC densities use atomic units (Hartree, :math:`\mathrm{Hartree}/\mathrm{bohr}`, :math:`\mathrm{bohr}^{-3}`).
"""

from __future__ import annotations

import ctypes
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import _ffi as ffi
from ._bridge import require_lib_gdft
from ._units import BOHR as _BOHR_TO_ANG
from ._units import HARTREE_EV as _HA_TO_EV
from .ad import GDFTDLPackTensor, _c_job_mf
from .errors import GDFTValidationError
from .scf import _resolve_nthreads, _SCFBase

_HA_BOHR_TO_MEV_ANG = (_HA_TO_EV * 1000.0) / _BOHR_TO_ANG


def _pair_features_jac(coords: np.ndarray, r_centers: np.ndarray, width: float) -> tuple[np.ndarray, np.ndarray]:
    r"""Rotationally/translationally invariant radial pair-basis features :math:`\phi(\mathbf{R})` and exact :math:`\mathrm{d}\phi/\mathrm{d}\mathbf{R}`."""
    natm = coords.shape[0]
    n_rbf = r_centers.shape[0]
    i_idx, j_idx = np.triu_indices(natm, k=1)
    n_pairs = int(i_idx.shape[0])
    n_feat = n_pairs * n_rbf + 1
    phi = np.zeros(n_feat, dtype=np.float64)
    dphi = np.zeros((n_feat, natm, 3), dtype=np.float64)
    phi[-1] = 1.0
    if n_pairs == 0:
        return phi, dphi
    inv_w2 = 1.0 / (width * width)
    vec = coords[i_idx] - coords[j_idx]
    r = np.linalg.norm(vec, axis=1)
    valid = r >= 1.0e-12
    if not np.any(valid):
        return phi, dphi
    u = np.zeros_like(vec)
    u[valid] = vec[valid] / r[valid, None]
    diff = r[:, None] - r_centers[None, :]
    vals = np.where(valid[:, None], np.exp(-0.5 * inv_w2 * diff * diff), 0.0)
    dvals = -inv_w2 * diff * vals
    phi[: n_pairs * n_rbf] = vals.reshape(-1)
    grad = dvals[:, :, None] * u[:, None, :]
    dphi_view = dphi[: n_pairs * n_rbf].reshape(n_pairs, n_rbf, natm, 3)
    pair_rows = np.arange(n_pairs)
    dphi_view[pair_rows, :, i_idx, :] += grad
    dphi_view[pair_rows, :, j_idx, :] -= grad
    return phi, dphi


@dataclass
class ActiveLearningStats:
    r"""Summary metrics from an on-the-fly :math:`\Delta`-ML active-learning trajectory."""

    n_steps: int = 0
    n_qm_calls: int = 0
    n_surrogate_hits: int = 0
    max_uncertainty_mev_ang: float = 0.0
    force_rmse_mev_ang: float = 0.0
    energies_ha: list[float] = field(default_factory=list)
    uncertainties_mev_ang: list[float] = field(default_factory=list)

    @property
    def surrogate_hit_rate(self) -> float:
        """Return the fraction of active-learning steps served by the ML surrogate without QM fallback."""
        return (self.n_surrogate_hits / self.n_steps) if self.n_steps > 0 else 0.0


class DeltaMLCommittee:
    r"""Bootstrapped committee of invariant radial-basis force-trained :math:`\Delta`-ML surrogates."""

    def __init__(
        self,
        n_members: int = 4,
        n_rbf: int = 12,
        r_min: float = 1.0,
        r_max: float = 6.0,
        reg: float = 1.0e-9,
        seed: int = 42,
    ) -> None:
        self.n_members = max(2, int(n_members))
        self.r_centers = np.linspace(r_min, r_max, int(n_rbf), dtype=np.float64)
        self.width = float(self.r_centers[1] - self.r_centers[0]) * 1.15 if n_rbf > 1 else 1.0
        self.reg = float(reg)
        self._rng = np.random.default_rng(seed)
        self._xs: list[np.ndarray] = []
        self._es: list[float] = []
        self._fs: list[np.ndarray] = []
        self._weights: list[np.ndarray] = []

    def add_training_data(self, coords_list: list[np.ndarray], energies: list[float], grads: list[np.ndarray]) -> None:
        """Append new C11 QM energies and analytic gradients and refit the committee."""
        for c, e, g in zip(coords_list, energies, grads, strict=True):
            self._xs.append(np.ascontiguousarray(c, dtype=np.float64).copy())
            self._es.append(float(e))
            self._fs.append(np.ascontiguousarray(g, dtype=np.float64).copy())
        self._fit()

    def _fit(self) -> None:
        n_data = len(self._xs)
        if n_data == 0:
            self._weights = []
            return
        rows_list: list[np.ndarray] = []
        y_list: list[float] = []
        for c, e, g in zip(self._xs, self._es, self._fs, strict=True):
            phi, dphi = _pair_features_jac(c, self.r_centers, self.width)
            rows_list.append(phi)
            y_list.append(e)
            dof = c.size
            rows_list.extend(list(dphi.reshape(phi.size, dof).T))
            y_list.extend(list(g.reshape(-1)))
        a_full = np.asarray(rows_list, dtype=np.float64)
        y_full = np.asarray(y_list, dtype=np.float64)
        n_feat = a_full.shape[1]
        n_rows = a_full.shape[0]
        self._weights = []
        for m in range(self.n_members):
            if m > 0:
                wt = np.sqrt(self._rng.uniform(0.7, 1.3, size=n_rows))
                a_m = a_full * wt[:, None]
                y_m = y_full * wt
            else:
                a_m = a_full
                y_m = y_full
            reg_m = self.reg * (1.0 + 0.5 * m)
            ata = a_m.T @ a_m + reg_m * np.eye(n_feat, dtype=np.float64)
            aty = a_m.T @ y_m
            self._weights.append(np.linalg.solve(ata, aty))

    def predict(self, coords: np.ndarray) -> tuple[float, np.ndarray, float, GDFTDLPackTensor]:
        """Predict (mean_energy_ha, mean_grad_ha_bohr, max_force_std_mev_ang, dlpack_grad)."""
        if not self._weights:
            g0 = np.zeros_like(coords, dtype=np.float64)
            return 0.0, g0, float("inf"), GDFTDLPackTensor.from_array(g0)
        phi, dphi = _pair_features_jac(coords, self.r_centers, self.width)
        es = np.array([float(phi @ w) for w in self._weights], dtype=np.float64)
        gs = np.array([np.tensordot(w, dphi, axes=(0, 0)) for w in self._weights], dtype=np.float64)
        e_mean = float(np.mean(es))
        g_mean = np.ascontiguousarray(np.mean(gs, axis=0), dtype=np.float64)
        g_std = np.sqrt(np.mean(np.sum((gs - g_mean[None, :, :]) ** 2, axis=2), axis=0))
        sigma_mev_ang = float(np.max(g_std) * _HA_BOHR_TO_MEV_ANG)
        return e_mean, g_mean, sigma_mev_ang, GDFTDLPackTensor.from_array(g_mean)


class ActiveLearningDriver:
    """Uncertainty-guided active-learning driver backed 100% by C11 gdft_api_batch_run + DLPack."""

    def __init__(
        self,
        mf_builder: Callable[[np.ndarray], Any],
        *,
        sigma_thresh_mev_ang: float = 50.0,
        n_members: int = 4,
        total_threads: int = 4,
    ) -> None:
        self.mf_builder = mf_builder
        self.sigma_thresh = float(sigma_thresh_mev_ang)
        self.total_threads = int(total_threads)
        self.committee = DeltaMLCommittee(n_members=n_members)

    def _eval_qm_batch(self, coords_list: list[np.ndarray]) -> tuple[list[float], list[np.ndarray]]:
        mfs = [self.mf_builder(c) for c in coords_list]
        res = batch_run(mfs, task="force", total_threads=self.total_threads)
        return [r["e_tot"] for r in res], [r["grad"] for r in res]

    def run_sampling(
        self,
        seed_geoms: list[np.ndarray],
        trajectory_geoms: list[np.ndarray],
        *,
        validate_every: int = 0,
    ) -> ActiveLearningStats:
        """Seed committee with C11 QM batch, then step through trajectory triggering C11 QM on high uncertainty."""
        stats = ActiveLearningStats()
        if seed_geoms:
            es, gs = self._eval_qm_batch(seed_geoms)
            self.committee.add_training_data(seed_geoms, es, gs)
            stats.n_qm_calls += len(seed_geoms)

        val_errs: list[float] = []
        for step, coords in enumerate(trajectory_geoms):
            e_pred, g_pred, unc, _dl = self.committee.predict(coords)
            stats.n_steps += 1
            stats.uncertainties_mev_ang.append(unc)
            stats.max_uncertainty_mev_ang = max(stats.max_uncertainty_mev_ang, unc)
            if unc > self.sigma_thresh:
                es, gs = self._eval_qm_batch([coords])
                self.committee.add_training_data([coords], es, gs)
                stats.n_qm_calls += 1
                stats.energies_ha.append(es[0])
            else:
                stats.n_surrogate_hits += 1
                stats.energies_ha.append(e_pred)
                if validate_every > 0 and (step % validate_every == 0):
                    _es, gs_ref = self._eval_qm_batch([coords])
                    err = float(np.sqrt(np.mean((g_pred - gs_ref[0]) ** 2)) * _HA_BOHR_TO_MEV_ANG)
                    val_errs.append(err)

        if val_errs:
            stats.force_rmse_mev_ang = float(np.sqrt(np.mean(np.square(val_errs))))
        return stats


class GapGatedDeltaMLDriver:
    r"""Gap-gated + uncertainty-gated :math:`\Delta`-ML driver for non-adiabatic MASH/AIMS/WT-MetaD.

    Triggers exact C11 QM/NACV evaluation whenever either the committee force uncertainty exceeds
    sigma_thresh_mev_ang OR the adiabatic energy gap drops below gap_thresh_ev (conical intersection gate).
    """

    def __init__(
        self,
        committee: DeltaMLCommittee,
        *,
        sigma_thresh_mev_ang: float = 25.0,
        gap_thresh_ev: float = 0.15,
    ) -> None:
        self.committee = committee
        self.sigma_thresh_mev_ang = float(sigma_thresh_mev_ang)
        self.gap_thresh_ev = float(gap_thresh_ev)
        self.n_exact_qm = 0
        self.n_surrogate = 0
        self.n_gap_triggers = 0

    def should_call_exact_qm(self, coords: np.ndarray, state_gap_ev: float) -> tuple[bool, float]:
        """Return (trigger_exact_qm, uncertainty_mev_ang)."""
        _e, _g, unc, _dl = self.committee.predict(coords)
        if state_gap_ev < self.gap_thresh_ev:
            self.n_exact_qm += 1
            self.n_gap_triggers += 1
            return True, float(unc)
        if unc > self.sigma_thresh_mev_ang:
            self.n_exact_qm += 1
            return True, float(unc)
        self.n_surrogate += 1
        return False, float(unc)


_MLXC_CB_TYPE = None


def _get_mlxc_cb_type() -> Any:
    import ctypes

    global _MLXC_CB_TYPE
    if _MLXC_CB_TYPE is None:
        dp = ctypes.POINTER(ctypes.c_double)
        _MLXC_CB_TYPE = ctypes.CFUNCTYPE(
            None,
            ctypes.c_int64,
            ctypes.c_int64,
            dp,
            dp,
            dp,
            dp,
            dp,
            dp,
            dp,
            dp,
            dp,
            ctypes.c_void_p,
        )
    return _MLXC_CB_TYPE


def _bind_xc_mlxc() -> tuple[Any, Any]:
    import ctypes

    from ._bridge import require_lib_gdft

    lib = require_lib_gdft()
    ip = ctypes.POINTER(ctypes.c_int)
    i64p = ctypes.POINTER(ctypes.c_int64)
    dp = ctypes.POINTER(ctypes.c_double)
    vp = ctypes.c_void_p

    fn_ex = lib.gdft_xc_ex_hf
    fn_ex.argtypes = [
        vp,
        ctypes.c_int64,
        ip,
        ctypes.c_int,
        ip,
        ctypes.c_int,
        dp,
        ctypes.c_int64,
        i64p,
        ctypes.c_int64,
        dp,
        dp,
        dp,
        dp,
        dp,
        ctypes.c_int64,
        ctypes.c_int,
        dp,
        dp,
    ]
    fn_ex.restype = ctypes.c_int

    fn_ml = lib.gdft_xc_mlxc_eval
    fn_ml.argtypes = [
        vp,
        ctypes.c_int64,
        ip,
        ctypes.c_int,
        ip,
        ctypes.c_int,
        dp,
        ctypes.c_int64,
        i64p,
        ctypes.c_int64,
        ctypes.c_int,
        dp,
        dp,
        dp,
        dp,
        ctypes.c_int64,
        ctypes.c_int64,
        _get_mlxc_cb_type(),
        vp,
        ctypes.c_int,
        dp,
        dp,
        dp,
    ]
    fn_ml.restype = ctypes.c_int
    return fn_ex, fn_ml


def _cint_rinv_ctx(mol: Any) -> tuple[Any, int, Any]:
    import ctypes

    from ._intor import _build_cint_tables, _init_c_job, get_blas_ptr

    tbl = _build_cint_tables(mol)
    job, _inp, _func, keep = _init_c_job(mol)
    rinv_fn = int(job.ci.contents.rinv)
    blas_ptr = get_blas_ptr(mol)
    return tbl, rinv_fn, (job, _inp, _func, keep, blas_ptr, ctypes.cast(blas_ptr, ctypes.c_void_p))


def eval_ex_hf(
    mf: Any,
    coords: np.ndarray | None = None,
    weights: np.ndarray | None = None,
    *,
    dm: np.ndarray | None = None,
    vex_hf: np.ndarray | None = None,
    nthreads: int = 0,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Evaluate exact-exchange energy density e_x^HF(r) on grid points via C11 gdft_xc_ex_hf.

    When ``vex_hf`` is provided alongside ``weights``, also returns the local-hybrid exact-exchange
    AO potential matrix ``vpot`` such that ``d(int w vex_hf e_x^HF)/dD = vpot``.
    """
    import ctypes

    mol = mf.mol
    if coords is None:
        coords, grid_wts = mol.build_grid(level=int(getattr(mf, "grid_level", 3) or 3))
        if weights is None:
            weights = grid_wts
    pts = np.ascontiguousarray(coords, dtype=np.float64).reshape(-1, 3)
    npt = int(pts.shape[0])
    dm_arr = np.asarray(mf.dm if dm is None else dm, dtype=np.float64)
    if dm_arr.ndim == 2:
        nspin = 1
        dm_c = np.ascontiguousarray(dm_arr[None, :, :], dtype=np.float64)
    elif dm_arr.ndim == 3 and dm_arr.shape[0] == 2:
        nspin = 2
        dm_c = np.ascontiguousarray(dm_arr, dtype=np.float64)
    else:
        raise ValueError(f"unsupported density matrix shape {dm_arr.shape}")

    ao = np.ascontiguousarray(mol.ao_values(pts, deriv=0), dtype=np.float64)
    tbl, rinv_fn, ctx = _cint_rinv_ctx(mol)
    blas_vp = ctx[-1]
    fn_ex, _ = _bind_xc_mlxc()

    atm = np.ascontiguousarray(tbl.atm, dtype=np.int32)
    bas = np.ascontiguousarray(tbl.bas, dtype=np.int32)
    env = np.ascontiguousarray(tbl.env, dtype=np.float64)
    ao_offs = np.ascontiguousarray(tbl.ao_offs, dtype=np.int64)
    nao = int(ao_offs[-1])

    ex_out = np.zeros((nspin, npt), dtype=np.float64)
    dp = ctypes.POINTER(ctypes.c_double)
    ip = ctypes.POINTER(ctypes.c_int)
    i64p = ctypes.POINTER(ctypes.c_int64)

    wts_c = None
    vex_c = None
    vpot_out = None
    if vex_hf is not None:
        if weights is None:
            raise ValueError("weights must be provided when vex_hf is specified")
        wts_c = np.ascontiguousarray(weights, dtype=np.float64).reshape(npt)
        vex_arr = np.asarray(vex_hf, dtype=np.float64)
        vex_c = np.ascontiguousarray(vex_arr.reshape(nspin, npt), dtype=np.float64)
        vpot_out = np.zeros((nspin, nao, nao), dtype=np.float64)

    rc = fn_ex(
        blas_vp,
        ctypes.c_int64(rinv_fn),
        atm.ctypes.data_as(ip),
        ctypes.c_int(int(tbl.natm)),
        bas.ctypes.data_as(ip),
        ctypes.c_int(int(tbl.nbas)),
        env.ctypes.data_as(dp),
        ctypes.c_int64(int(env.size)),
        ao_offs.ctypes.data_as(i64p),
        ctypes.c_int64(nspin),
        dm_c.ctypes.data_as(dp),
        ao.ctypes.data_as(dp),
        pts.ctypes.data_as(dp),
        wts_c.ctypes.data_as(dp) if wts_c is not None else None,
        vex_c.ctypes.data_as(dp) if vex_c is not None else None,
        ctypes.c_int64(npt),
        ctypes.c_int(_resolve_nthreads(nthreads if int(nthreads) > 0 else getattr(mf, "nthreads", 0))),
        ex_out.ctypes.data_as(dp),
        vpot_out.ctypes.data_as(dp) if vpot_out is not None else None,
    )
    if rc != 0:
        raise RuntimeError(f"gdft_xc_ex_hf failed (rc={rc})")

    ex_res = ex_out[0] if nspin == 1 else ex_out
    if vpot_out is not None:
        return ex_res, (vpot_out[0] if nspin == 1 else vpot_out)
    return ex_res


def mlxc_eval(
    mf: Any,
    model: Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], tuple[Any, ...]],
    coords: np.ndarray | None = None,
    weights: np.ndarray | None = None,
    *,
    dm: np.ndarray | None = None,
    xctype: str = "MGGA",
    use_ex_hf: bool = True,
    batch_size: int = 1024,
    nthreads: int = 0,
) -> tuple[float, np.ndarray, np.ndarray | None]:
    """Evaluate a batched local-hybrid ML-XC model via C11 gdft_xc_mlxc_eval.

    ``model(rho, sigma, tau, ex_hf)`` receives contiguous float64 chunks of size ``<= batch_size``
    and returns ``(exc, vrho, vsigma, vtau, vex_hf)`` (entries unused for the chosen ``xctype``
    may be ``None``). Returns ``(e_xc, v_xc, ex_hf)``.
    """
    import ctypes

    key = xctype.strip().upper()
    lvl_map = {"LDA": 0, "GGA": 1, "MGGA": 2}
    if key not in lvl_map:
        raise ValueError(f"unsupported xctype '{xctype}'")
    level = lvl_map[key]

    mol = mf.mol
    if coords is None or weights is None:
        g_coords, g_wts = mol.build_grid(level=int(getattr(mf, "grid_level", 3) or 3))
        if coords is None:
            coords = g_coords
        if weights is None:
            weights = g_wts
    pts = np.ascontiguousarray(coords, dtype=np.float64).reshape(-1, 3)
    wts_c = np.ascontiguousarray(weights, dtype=np.float64).reshape(-1)
    npt = int(pts.shape[0])

    dm_arr = np.asarray(mf.dm if dm is None else dm, dtype=np.float64)
    if dm_arr.ndim == 2:
        nspin = 1
        dm_c = np.ascontiguousarray(dm_arr[None, :, :], dtype=np.float64)
    elif dm_arr.ndim == 3 and dm_arr.shape[0] == 2:
        nspin = 2
        dm_c = np.ascontiguousarray(dm_arr, dtype=np.float64)
    else:
        raise ValueError(f"unsupported density matrix shape {dm_arr.shape}")

    deriv = 1 if level >= 1 else 0
    ao_raw = np.asarray(mol.ao_values(pts, deriv=deriv), dtype=np.float64)
    if deriv == 0:
        ao_c = np.ascontiguousarray(ao_raw[None, :, :], dtype=np.float64)
    else:
        ao_c = np.ascontiguousarray(ao_raw, dtype=np.float64)

    tbl, rinv_fn, ctx = _cint_rinv_ctx(mol)
    blas_vp = ctx[-1]
    _, fn_ml = _bind_xc_mlxc()

    atm = np.ascontiguousarray(tbl.atm, dtype=np.int32)
    bas = np.ascontiguousarray(tbl.bas, dtype=np.int32)
    env = np.ascontiguousarray(tbl.env, dtype=np.float64)
    ao_offs = np.ascontiguousarray(tbl.ao_offs, dtype=np.int64)
    nao = int(ao_offs[-1])

    err_box: list[BaseException | None] = [None]

    def _as_np(val: Any) -> np.ndarray | None:
        if val is None:
            return None
        if hasattr(val, "detach"):
            val = val.detach().cpu().numpy()
        return np.asarray(val, dtype=np.float64)

    def _cb(
        np_b: int,
        ns_b: int,
        rho_p: Any,
        sig_p: Any,
        tau_p: Any,
        ex_p: Any,
        exc_p: Any,
        vr_p: Any,
        vs_p: Any,
        vt_p: Any,
        vex_p: Any,
        _ctx: Any,
    ) -> None:
        if err_box[0] is not None:
            return
        try:
            n_b = int(np_b)
            s_b = int(ns_b)
            nsig_b = 1 if s_b == 1 else 3
            rho_v = np.ctypeslib.as_array(rho_p, shape=(s_b, n_b))
            sig_v = np.ctypeslib.as_array(sig_p, shape=(nsig_b, n_b))
            tau_v = np.ctypeslib.as_array(tau_p, shape=(s_b, n_b))
            ex_v = np.ctypeslib.as_array(ex_p, shape=(s_b, n_b))
            if s_b == 1:
                out = model(rho_v[0], sig_v[0], tau_v[0], ex_v[0])
            else:
                out = model(rho_v, sig_v, tau_v, ex_v)
            exc_a = _as_np(out[0])
            vr_a = _as_np(out[1]) if len(out) > 1 else None
            vs_a = _as_np(out[2]) if len(out) > 2 else None
            vt_a = _as_np(out[3]) if len(out) > 3 else None
            vex_a = _as_np(out[4]) if len(out) > 4 else None

            if exc_a is not None:
                np.ctypeslib.as_array(exc_p, shape=(n_b,))[:] = exc_a.reshape(n_b)
            if vr_a is not None:
                np.ctypeslib.as_array(vr_p, shape=(s_b, n_b))[:] = vr_a.reshape(s_b, n_b)
            if vs_a is not None:
                np.ctypeslib.as_array(vs_p, shape=(nsig_b, n_b))[:] = vs_a.reshape(nsig_b, n_b)
            if vt_a is not None:
                np.ctypeslib.as_array(vt_p, shape=(s_b, n_b))[:] = vt_a.reshape(s_b, n_b)
            if vex_a is not None:
                np.ctypeslib.as_array(vex_p, shape=(s_b, n_b))[:] = vex_a.reshape(s_b, n_b)
        except Exception as exc:  # noqa: BLE001  # pragma: no cover
            err_box[0] = exc

    c_cb = _get_mlxc_cb_type()(_cb)
    exc_tot = ctypes.c_double(0.0)
    vxc_out = np.zeros((nspin, nao, nao), dtype=np.float64)
    ex_out = np.zeros((nspin, npt), dtype=np.float64) if use_ex_hf else None

    dp = ctypes.POINTER(ctypes.c_double)
    ip = ctypes.POINTER(ctypes.c_int)
    i64p = ctypes.POINTER(ctypes.c_int64)

    rc = fn_ml(
        blas_vp,
        ctypes.c_int64(rinv_fn if use_ex_hf else 0),
        atm.ctypes.data_as(ip),
        ctypes.c_int(int(tbl.natm)),
        bas.ctypes.data_as(ip),
        ctypes.c_int(int(tbl.nbas)),
        env.ctypes.data_as(dp),
        ctypes.c_int64(int(env.size)),
        ao_offs.ctypes.data_as(i64p),
        ctypes.c_int64(nspin),
        ctypes.c_int(level),
        dm_c.ctypes.data_as(dp),
        ao_c.ctypes.data_as(dp),
        pts.ctypes.data_as(dp),
        wts_c.ctypes.data_as(dp),
        ctypes.c_int64(npt),
        ctypes.c_int64(max(1, int(batch_size))),
        c_cb,
        None,
        ctypes.c_int(_resolve_nthreads(nthreads if int(nthreads) > 0 else getattr(mf, "nthreads", 0))),
        ctypes.byref(exc_tot),
        vxc_out.ctypes.data_as(dp),
        ex_out.ctypes.data_as(dp) if ex_out is not None else None,
    )
    if err_box[0] is not None:
        raise err_box[0]
    if rc != 0:
        raise RuntimeError(f"gdft_xc_mlxc_eval failed (rc={rc})")

    v_res = vxc_out[0] if nspin == 1 else vxc_out
    ex_res = None if ex_out is None else (ex_out[0] if nspin == 1 else ex_out)
    return float(exc_tot.value), v_res, ex_res


class LocalHybridMLXC:
    """Self-consistent local-hybrid ML-XC solver backed by C11 gdft_xc_mlxc_eval."""

    def __init__(
        self,
        mol: Any,
        model: Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], tuple[Any, ...]],
        *,
        xctype: str = "MGGA",
        use_ex_hf: bool = True,
        hyb: float = 0.0,
        grid_level: int = 3,
        batch_size: int = 1024,
        conv_tol: float = 1e-9,
        max_cycle: int = 64,
        nthreads: int = 0,
    ) -> None:
        self.mol = mol
        self.model = model
        self.xctype = xctype
        self.use_ex_hf = bool(use_ex_hf)
        self.hyb = float(hyb)
        self.grid_level = int(grid_level)
        self.batch_size = int(batch_size)
        self.conv_tol = float(conv_tol)
        self.max_cycle = int(max_cycle)
        self.nthreads = _resolve_nthreads(nthreads)
        self.converged = False
        self.e_tot = 0.0
        self.e_xc = 0.0
        self.dm: np.ndarray | None = None
        self.mo_coeff: np.ndarray | None = None
        self.mo_energy: np.ndarray | None = None

    def run(self) -> float:
        """Run restricted local-hybrid ML-XC SCF delegating J/K and grid/EX_HF evaluation to C11 kernels."""
        from scipy.linalg import eigh

        from . import scf as _scf

        mf0 = _scf.RHF(self.mol)
        mf0.with_df = False
        mf0.conv_tol = 1e-8
        mf0.run()
        s_mat = np.asarray(self.mol.get_ovlp(), dtype=np.float64)
        h_core = np.asarray(self.mol.get_hcore(), dtype=np.float64)
        e_nuc = float(self.mol.energy_nuc())
        coords, weights = self.mol.build_grid(level=self.grid_level)
        na, nb = self.mol.nelec
        if na != nb:
            raise ValueError("LocalHybridMLXC.run currently expects closed-shell molecules")
        nocc = int(na)
        dm = np.asarray(mf0.dm, dtype=np.float64).copy()

        fock_hist: list[np.ndarray] = []
        err_hist: list[np.ndarray] = []
        diis_max = 8
        e_prev = 0.0
        self.converged = False
        for it in range(self.max_cycle):
            vj, vk = mf0.get_jk(dm=dm)
            e_xc, v_xc, _ex = mlxc_eval(
                mf0,
                self.model,
                coords,
                weights,
                dm=dm,
                xctype=self.xctype,
                use_ex_hf=self.use_ex_hf,
                batch_size=self.batch_size,
                nthreads=self.nthreads,
            )
            fock = h_core + vj - 0.5 * self.hyb * vk + v_xc
            e_tot = float(np.sum(dm * h_core) + 0.5 * np.sum(dm * (vj - 0.5 * self.hyb * vk)) + e_xc + e_nuc)
            err = fock @ dm @ s_mat - s_mat @ dm @ fock
            err_norm = float(np.max(np.abs(err)))
            if it > 0 and abs(e_tot - e_prev) < self.conv_tol and err_norm < max(10.0 * self.conv_tol, 1e-11):
                self.converged = True
                self.e_tot = e_tot
                self.e_xc = e_xc
                self.dm = dm
                break
            e_prev = e_tot
            fock_hist.append(fock.copy())
            err_hist.append(err.reshape(-1).copy())
            if len(fock_hist) > diis_max:
                fock_hist.pop(0)
                err_hist.pop(0)
            m = len(fock_hist)
            if m >= 2:
                bmat = np.empty((m + 1, m + 1), dtype=np.float64)
                err_mat = np.asarray(err_hist, dtype=np.float64)
                bmat[:m, :m] = err_mat @ err_mat.T
                bmat[m, :m] = -1.0
                bmat[:m, m] = -1.0
                bmat[m, m] = 0.0
                rhs = np.zeros(m + 1, dtype=np.float64)
                rhs[m] = -1.0
                try:
                    w = np.linalg.solve(bmat, rhs)[:m]
                    fock_eff = sum(w[i] * fock_hist[i] for i in range(m))
                except np.linalg.LinAlgError:
                    fock_eff = fock
            else:
                fock_eff = fock
            eps, coeff = eigh(fock_eff, s_mat)
            self.mo_energy = eps
            self.mo_coeff = coeff
            dm = 2.0 * (coeff[:, :nocc] @ coeff[:, :nocc].T)
        else:
            self.e_tot = e_prev
            self.dm = dm
        return self.e_tot


def batch_run(
    mfs: list[_SCFBase],
    *,
    task: str = "sp",
    total_threads: int = 4,
) -> list[dict[str, Any]]:
    """Run a batch of SCF/DFT jobs concurrently via C11 gdft_api_batch_run OpenMP teams."""
    if not mfs:
        return []
    task_code = 0 if task == "sp" else 1
    lib = require_lib_gdft()
    n = len(mfs)
    jobs = (ffi.gdft_job * n)()
    results = (ffi.gdft_res * n)()
    grads = [np.zeros((m.mol.natm, 3), dtype=np.float64) for m in mfs]
    keepers: list[tuple[Any, Any, Any]] = []
    try:
        for i, mf in enumerate(mfs):
            mf.validate()
            j, inp, func, buf = _c_job_mf(mf, nthreads=1)
            jobs[i] = j
            if task_code == 1:
                results[i].grad = grads[i].ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            keepers.append((inp, func, buf))
        rc = lib.gdft_api_batch_run(jobs, n, int(task_code), int(total_threads), results)
        if rc != 0:
            raise GDFTValidationError(f"gdft_api_batch_run failed (rc={rc})", field="batch_run")
        out: list[dict[str, Any]] = []
        for i in range(n):
            item: dict[str, Any] = {
                "e_tot": float(results[i].energy),
                "iters": int(results[i].iters),
                "converged": not bool(results[i].scf_unconv),
            }
            if task_code == 1:
                item["grad"] = grads[i].copy()
            out.append(item)
        return out
    finally:
        for _inp, func, _buf in keepers:
            lib.gdft_func_close(func)


__all__ = [
    "ActiveLearningDriver",
    "ActiveLearningStats",
    "DeltaMLCommittee",
    "GapGatedDeltaMLDriver",
    "LocalHybridMLXC",
    "batch_run",
    "eval_ex_hf",
    "mlxc_eval",
]
