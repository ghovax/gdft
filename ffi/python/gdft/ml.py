"""On-the-fly Delta-ML / equivariant MLIP active learning driver backed by C11 gdft_api_batch_run + DLPack."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .interop import GDFTDLPackTensor, as_dlpack, batch_run

_BOHR_TO_ANG = 0.529177210903
_HA_TO_EV = 27.211386245988
_HA_BOHR_TO_MEV_ANG = (_HA_TO_EV * 1000.0) / _BOHR_TO_ANG


def _pair_features_and_jac(coords: np.ndarray, r_centers: np.ndarray, width: float) -> tuple[np.ndarray, np.ndarray]:
    """Rotationally/translationally invariant radial pair-basis features phi(R) and exact dphi/dR."""
    natm = coords.shape[0]
    n_rbf = r_centers.shape[0]
    pairs = [(i, j) for i in range(natm) for j in range(i + 1, natm)]
    n_feat = len(pairs) * n_rbf + 1
    phi = np.zeros(n_feat, dtype=np.float64)
    dphi = np.zeros((n_feat, natm, 3), dtype=np.float64)
    phi[-1] = 1.0
    inv_w2 = 1.0 / (width * width)
    for idx, (i, j) in enumerate(pairs):
        vec = coords[i] - coords[j]
        r = float(np.linalg.norm(vec))
        if r < 1.0e-12:
            continue
        u = vec / r
        diff = r - r_centers
        vals = np.exp(-0.5 * inv_w2 * diff * diff)
        dvals = -inv_w2 * diff * vals
        s0 = idx * n_rbf
        phi[s0 : s0 + n_rbf] = vals
        dphi[s0 : s0 + n_rbf, i, :] += dvals[:, None] * u[None, :]
        dphi[s0 : s0 + n_rbf, j, :] -= dvals[:, None] * u[None, :]
    return phi, dphi


@dataclass
class ActiveLearningStats:
    """Summary metrics from an on-the-fly Delta-ML active-learning trajectory."""

    n_steps: int = 0
    n_qm_calls: int = 0
    n_surrogate_hits: int = 0
    max_uncertainty_mev_ang: float = 0.0
    force_rmse_mev_ang: float = 0.0
    energies_ha: list[float] = field(default_factory=list)
    uncertainties_mev_ang: list[float] = field(default_factory=list)

    @property
    def surrogate_hit_rate(self) -> float:
        return (self.n_surrogate_hits / self.n_steps) if self.n_steps > 0 else 0.0


class DeltaMLCommittee:
    """Bootstrapped committee of invariant radial-basis force-trained Delta-ML surrogates."""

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
            phi, dphi = _pair_features_and_jac(c, self.r_centers, self.width)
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
            return 0.0, g0, float("inf"), as_dlpack(g0)
        phi, dphi = _pair_features_and_jac(coords, self.r_centers, self.width)
        es = np.array([float(phi @ w) for w in self._weights], dtype=np.float64)
        gs = np.array([np.tensordot(w, dphi, axes=(0, 0)) for w in self._weights], dtype=np.float64)
        e_mean = float(np.mean(es))
        g_mean = np.ascontiguousarray(np.mean(gs, axis=0), dtype=np.float64)
        g_std = np.sqrt(np.mean(np.sum((gs - g_mean[None, :, :]) ** 2, axis=2), axis=0))
        sigma_mev_ang = float(np.max(g_std) * _HA_BOHR_TO_MEV_ANG)
        return e_mean, g_mean, sigma_mev_ang, as_dlpack(g_mean)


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
    """Gap-gated + uncertainty-gated Delta-ML driver for non-adiabatic MASH/AIMS/WT-MetaD.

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


__all__ = [
    "ActiveLearningDriver",
    "ActiveLearningStats",
    "DeltaMLCommittee",
    "GapGatedDeltaMLDriver",
]
