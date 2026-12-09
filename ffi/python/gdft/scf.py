"""Hartree-Fock and mean-field base classes mirroring pyscf.scf."""

from __future__ import annotations

import copy
import ctypes
import json
import os
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

import numpy as np

from . import _ffi as ffi
from ._bridge import (
    DEBYE_PER_AU,
    c_str,
    copy_double_ptr,
    require_lib_g16,
    require_lib_gdft,
)
from .errors import GDFTValidationError, check_rc
from .gto import Mole


def _resolve_nthreads(nthreads: int = 0) -> int:
    if int(nthreads) > 0:
        return int(nthreads)
    raw = os.environ.get("OMP_NUM_THREADS", "").strip()
    if raw.isdigit() and int(raw) > 0:
        return int(raw)
    return 0


class _SCFBase:
    """Shared mean-field interface for RHF/UHF/ROHF/RKS/UKS/ROKS (zero God class)."""

    _method_code: int = ffi.GDFT_METHOD_RHF

    def __init__(
        self,
        mol: Mole,
        *,
        xc: str | None = None,
        nthreads: int = 0,
        device: int = 0,
        conv_tol: float = 0.0,
        max_cycle: int = 0,
        grid_prune_tol: float = 0.0,
        xc_ao_cut: float = 0.0,
        xc_dens_cut: float = 0.0,
        xc_fxc_cut: float = 0.0,
        scf_e_tol: float = 0.0,
        diis_space: int = 0,
        diis_cmax: float = 0.0,
        scf_inc_max: int = 0,
        dfit_tol: float = 0.0,
        dfit_metric_tol: float = 0.0,
        dfit_grad_tol: float = 0.0,
        cosx_screen_tol: float = 0.0,
        becke_cut: float = 0.0,
        scf_vshift: float = 0.0,
        scf_diis_mode: int = 0,
        cphf_conv: float = 0.0,
        td_conv: float = 0.0,
        td_print_cut: float = 0.0,
        opt_maxtot: int = 0,
        opt_maxstep: float = 0.0,
        opt_conv: float = 0.0,
        eom_maxcyc: int = 0,
        eom_conv: float = 0.0,
        cas_maxcyc: int = 0,
        polar_step: float = 0.0,
        mem_budget_bytes: int = 0,
        xc_cache_bytes: int = 0,
        mp2_batch_bytes: int = 0,
        scf_grid_grad_min: float = 0.0,
        scf_grid_grad_rel: float = 0.0,
        scf_grid_de_min: float = 0.0,
        scf_grid_de_rel: float = 0.0,
        scf_grid_fine_reserve: int = 0,
        scf_grid_diis_keep: int = 0,
        scf_df_chunk: int = 0,
        scf_inc_k_reset: float = 0.0,
        scf_inc_k_dd_min: float = 0.0,
        scf_cosx_inc_min_tol: float = 0.0,
        scf_cosx_inc_rel_tol: float = 0.0,
        scf_floor_err_ratio: float = 0.0,
        scf_floor_de_fac: float = 0.0,
        scf_floor_rmsd_fac: float = 0.0,
        scf_floor_err_fac: float = 0.0,
        grid_coarse_rad_h: int = 0,
        grid_coarse_rad_x: int = 0,
        grid_coarse_nang: int = 0,
        grid_coarse_unpruned: int = 0,
        df_ex_kblk: int = 0,
        df_ex_tile: int = 0,
        df_ex_panel_bytes: int = 0,
        cc_ab_blk: int = 0,
        cc_pblk: int = 0,
        cc_bblk_t: int = 0,
        cc_r2_ab_blk: int = 0,
        cc_triples_nc_blk: int = 0,
        cc_triples_o3_cap: int = 0,
        df_cache_slots: int = 0,
        df_cache_budget: int = 0,
        df_cache_max_entry: int = 0,
        df_pack_incore_bytes: int = 0,
        df_bpq_tile_bytes: int = 0,
        df_bpq_tile_max: int = 0,
        mp2_occ_tile_bytes: int = 0,
        mp2_occ_tile_max: int = 0,
        stream_cache_bytes: int = 0,
        stream_qqr_ext_fac: float = 0.0,
        stream_dtol_fac: float = 0.0,
        marij_cell_h: float = 0.0,
        marij_ovlp_max: float = 0.0,
        marij_mp_fac: float = 0.0,
        marij_ws: tuple[float, ...] | None = None,
    ) -> None:
        """Initialize a mean-field driver for ``mol`` with optional solver overrides.

        Zero-valued overrides defer to centralized defaults in C11 ``gdft_job_init``.
        Two-grid promotion, incremental COSX-K, DF-K chunking and tiling, DFT grid-floor,
        coarse-grid, DF cache/packing/transformation, MP2 occupied-tile, CC block-size,
        and streaming Direct-RI-J / MARIJ parameters (``stream_cache_bytes`` in bytes,
        ``stream_qqr_ext_fac``, ``stream_dtol_fac``, ``marij_cell_h`` in bohr,
        ``marij_ovlp_max``, ``marij_mp_fac``, and 5-element ``marij_ws`` for l = 0..4)
        mirror the corresponding fields on ``gdft_job``.
        """
        if not isinstance(mol, Mole):
            raise GDFTValidationError("mol must be a gdft.gto.Mole instance", code=ffi.GDFT_ERR_NULL, field="mol")
        mol._ensure_built()
        self.mol = mol
        self.xc: str | None = xc
        self.conv_tol: float = float(conv_tol)
        self.max_cycle: int = int(max_cycle)
        self.grid_prune_tol: float = float(grid_prune_tol)
        self.xc_ao_cut: float = float(xc_ao_cut)
        self.xc_dens_cut: float = float(xc_dens_cut)
        self.xc_fxc_cut: float = float(xc_fxc_cut)
        self.scf_e_tol: float = float(scf_e_tol)
        self.diis_space: int = int(diis_space)
        self.diis_cmax: float = float(diis_cmax)
        self.scf_inc_max: int = int(scf_inc_max)
        self.dfit_tol: float = float(dfit_tol)
        self.dfit_metric_tol: float = float(dfit_metric_tol)
        self.dfit_grad_tol: float = float(dfit_grad_tol)
        self.cosx_screen_tol: float = float(cosx_screen_tol)
        self.becke_cut: float = float(becke_cut)
        self.qc: bool = False
        self.fermi: float = 0.0
        self.level_shift: float = float(scf_vshift)
        self.scf_diis_mode: int = int(scf_diis_mode)
        self.cphf_conv: float = float(cphf_conv)
        self.td_conv: float = float(td_conv)
        self.td_print_cut: float = float(td_print_cut)
        self.opt_maxtot: int = int(opt_maxtot)
        self.opt_maxstep: float = float(opt_maxstep)
        self.opt_conv: float = float(opt_conv)
        self.eom_maxcyc: int = int(eom_maxcyc)
        self.eom_conv: float = float(eom_conv)
        self.cas_maxcyc: int = int(cas_maxcyc)
        self.polar_step: float = float(polar_step)
        self.mem_budget_bytes: int = int(mem_budget_bytes)
        self.xc_cache_bytes: int = int(xc_cache_bytes)
        self.mp2_batch_bytes: int = int(mp2_batch_bytes)
        self.scf_grid_grad_min: float = float(scf_grid_grad_min)
        self.scf_grid_grad_rel: float = float(scf_grid_grad_rel)
        self.scf_grid_de_min: float = float(scf_grid_de_min)
        self.scf_grid_de_rel: float = float(scf_grid_de_rel)
        self.scf_grid_fine_reserve: int = int(scf_grid_fine_reserve)
        self.scf_grid_diis_keep: int = int(scf_grid_diis_keep)
        self.scf_df_chunk: int = int(scf_df_chunk)
        self.scf_inc_k_reset: float = float(scf_inc_k_reset)
        self.scf_inc_k_dd_min: float = float(scf_inc_k_dd_min)
        self.scf_cosx_inc_min_tol: float = float(scf_cosx_inc_min_tol)
        self.scf_cosx_inc_rel_tol: float = float(scf_cosx_inc_rel_tol)
        self.scf_floor_err_ratio: float = float(scf_floor_err_ratio)
        self.scf_floor_de_fac: float = float(scf_floor_de_fac)
        self.scf_floor_rmsd_fac: float = float(scf_floor_rmsd_fac)
        self.scf_floor_err_fac: float = float(scf_floor_err_fac)
        self.grid_coarse_rad_h: int = int(grid_coarse_rad_h)
        self.grid_coarse_rad_x: int = int(grid_coarse_rad_x)
        self.grid_coarse_nang: int = int(grid_coarse_nang)
        self.grid_coarse_unpruned: int = int(grid_coarse_unpruned)
        self.df_ex_kblk: int = int(df_ex_kblk)
        self.df_ex_tile: int = int(df_ex_tile)
        self.df_ex_panel_bytes: int = int(df_ex_panel_bytes)
        self.cc_ab_blk: int = int(cc_ab_blk)
        self.cc_pblk: int = int(cc_pblk)
        self.cc_bblk_t: int = int(cc_bblk_t)
        self.cc_r2_ab_blk: int = int(cc_r2_ab_blk)
        self.cc_triples_nc_blk: int = int(cc_triples_nc_blk)
        self.cc_triples_o3_cap: int = int(cc_triples_o3_cap)
        self.df_cache_slots: int = int(df_cache_slots)
        self.df_cache_budget: int = int(df_cache_budget)
        self.df_cache_max_entry: int = int(df_cache_max_entry)
        self.df_pack_incore_bytes: int = int(df_pack_incore_bytes)
        self.df_bpq_tile_bytes: int = int(df_bpq_tile_bytes)
        self.df_bpq_tile_max: int = int(df_bpq_tile_max)
        self.mp2_occ_tile_bytes: int = int(mp2_occ_tile_bytes)
        self.mp2_occ_tile_max: int = int(mp2_occ_tile_max)
        self.stream_cache_bytes: int = int(stream_cache_bytes)
        self.stream_qqr_ext_fac: float = float(stream_qqr_ext_fac)
        self.stream_dtol_fac: float = float(stream_dtol_fac)
        self.marij_cell_h: float = float(marij_cell_h)
        self.marij_ovlp_max: float = float(marij_ovlp_max)
        self.marij_mp_fac: float = float(marij_mp_fac)
        self.marij_ws: tuple[float, ...] | None = tuple(float(v) for v in marij_ws) if marij_ws is not None else None
        self.grid_level: int = 0
        self.with_df: bool = True
        self.auxbasis: str | None = None
        self._cosx: bool | None = None
        self.rel_model: int = ffi.GDFT_REL_NONE
        self.disp_model: int = ffi.GDFT_DISP_NONE
        self.disp_params: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        self.solv_model: int = ffi.GDFT_SOLV_NONE
        self.solvent: str | None = None
        self.solv_eps: float = 0.0
        self.solv_eps_inf: float = 0.0
        self.efield: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.guess_mix: bool = False
        self.nosymm: bool = True
        self.nthreads: int = int(nthreads)
        self.device: int = int(device)

        # Populated by kernel()
        self.converged: bool = False
        self.iters: int = 0
        self.e_tot: float = 0.0
        self.e_nuc: float = 0.0
        self.e_elec: float = 0.0
        self.e_disp: float = 0.0
        self.e_solv: float = 0.0
        self.s2: float = 0.0
        self.s2a: float = 0.0
        self.nao: int = 0
        self.nmo: int = 0
        self.mo_energy: np.ndarray | None = None
        self.mo_coeff: np.ndarray | None = None
        self.mo_occ: np.ndarray | None = None
        self._dm: np.ndarray | None = None
        self._dip_au: np.ndarray | None = None
        self._mulliken: np.ndarray | None = None
        self._custom_xc: Any = None
        self._cache_hcore: np.ndarray | None = None
        self._cache_ovlp: np.ndarray | None = None
        self._cache_ao: dict[int, np.ndarray] = {}
        self._c_res: ffi.gdft_mf_res | None = None

    def __repr__(self) -> str:
        cls = f"{type(self).__module__}.{type(self).__name__}"
        xc_s = f" xc={self.xc!r}" if self.xc else ""
        if self.converged:
            return f"<{cls}{xc_s} basis={self.mol.basis!r} converged=True e_tot={self.e_tot:.8f}>"
        return f"<{cls}{xc_s} basis={self.mol.basis!r} converged=False>"

    def __del__(self) -> None:
        self._free_c_res()

    def _free_c_res(self) -> None:
        res = getattr(self, "_c_res", None)
        if res is not None and ffi.LIB_GDFT is not None:
            ffi.LIB_GDFT.gdft_mf_res_free(ctypes.byref(res))
            self._c_res = None

    def _c_cfg(self) -> tuple[ffi.gdft_scf_cfg, list[Any]]:
        cfg = ffi.gdft_scf_cfg()
        require_lib_gdft().gdft_scf_cfg_default(ctypes.byref(cfg))
        xc_b = c_str(self.xc)
        aux_b = c_str(self.auxbasis)
        solv_b = c_str(self.solvent)
        keep: list[Any] = [xc_b, aux_b, solv_b]

        cfg.method = int(self._method_code)
        cfg.xc = xc_b
        cfg.conv_tol = float(self.conv_tol)
        cfg.max_cycle = int(self.max_cycle)
        cfg.qc = 1 if self.qc else 0
        cfg.fermi = float(self.fermi)
        cfg.level_shift = float(self.level_shift)
        cfg.grid_level = int(self.grid_level)
        cfg.density_fit = 1 if self.with_df else 0
        cfg.aux_basis = aux_b
        cfg.cosx = 1 if self._cosx else 0
        cfg.rel = int(self.rel_model)
        cfg.disp = int(self.disp_model)
        cfg.disp_s6, cfg.disp_s8, cfg.disp_a1, cfg.disp_a2 = (float(x) for x in self.disp_params)
        cfg.solv_model = int(self.solv_model)
        cfg.solvent = solv_b
        cfg.solv_eps = float(self.solv_eps)
        cfg.solv_eps_inf = float(self.solv_eps_inf)
        for i in range(3):
            cfg.efield[i] = float(self.efield[i])
        cfg.guess_mix = 1 if self.guess_mix else 0
        cfg.nosymm = 1 if self.nosymm else 0
        cfg.nthreads = _resolve_nthreads(self.nthreads)
        cfg.device = int(self.device)
        cfg.grid_prune_tol = float(self.grid_prune_tol)
        cfg.xc_ao_cut = float(self.xc_ao_cut)
        cfg.xc_dens_cut = float(self.xc_dens_cut)
        cfg.xc_fxc_cut = float(self.xc_fxc_cut)
        cfg.scf_e_tol = float(self.scf_e_tol)
        cfg.diis_space = int(self.diis_space)
        cfg.diis_cmax = float(self.diis_cmax)
        cfg.scf_inc_max = int(self.scf_inc_max)
        cfg.dfit_tol = float(self.dfit_tol)
        cfg.dfit_metric_tol = float(self.dfit_metric_tol)
        cfg.dfit_grad_tol = float(self.dfit_grad_tol)
        cfg.cosx_screen_tol = float(self.cosx_screen_tol)
        cfg.becke_cut = float(self.becke_cut)
        return cfg, keep

    @property
    def scf_vshift(self) -> float:
        """Virtual orbital level shift in Hartree (alias for ``level_shift``)."""
        return float(self.level_shift)

    @scf_vshift.setter
    def scf_vshift(self, value: float) -> None:
        self.level_shift = float(value)

    def apply_job_config(self, job: ffi.gdft_job) -> None:
        """Populate non-zero solver configuration fields onto a C ``gdft_job`` struct.

        Args:
            job: Initialized ``gdft_job`` structure whose fields will be updated in place.
        """
        if self.conv_tol > 0.0:
            job.scf_err = float(self.conv_tol)
        if self.max_cycle > 0:
            job.scf_maxit = int(self.max_cycle)
        if self.level_shift != 0.0:
            job.scf_vshift = float(self.level_shift)
        if self.scf_diis_mode != 0:
            job.scf_diis_mode = int(self.scf_diis_mode)
        if self.diis_space > 0:
            job.scf_diis_max = int(self.diis_space)
        if self.diis_cmax > 0.0:
            job.scf_diis_cmax = float(self.diis_cmax)
        if self.scf_e_tol > 0.0:
            job.scf_e_tol = float(self.scf_e_tol)
        if self.scf_inc_max > 0:
            job.scf_inc_max = int(self.scf_inc_max)
        if self.cphf_conv > 0.0:
            job.cphf_conv = float(self.cphf_conv)
            job.cphf_tol = float(self.cphf_conv)
        if self.td_conv > 0.0:
            job.td_conv = float(self.td_conv)
            job.td_tol = float(self.td_conv)
        if self.td_print_cut > 0.0:
            job.td_print_cut = float(self.td_print_cut)
        if self.opt_maxtot > 0:
            job.opt_maxtot = int(self.opt_maxtot)
        if self.opt_maxstep > 0.0:
            job.opt_maxstep = float(self.opt_maxstep)
        if self.opt_conv > 0.0:
            job.opt_conv = float(self.opt_conv)
        if self.eom_maxcyc > 0:
            job.eom_maxcyc = int(self.eom_maxcyc)
        if self.eom_conv > 0.0:
            job.eom_conv = float(self.eom_conv)
        if self.cas_maxcyc > 0:
            job.cas_maxcyc = int(self.cas_maxcyc)
            job.cas_maxit = int(self.cas_maxcyc)
        if self.polar_step > 0.0:
            job.polar_step = float(self.polar_step)
        if self.mem_budget_bytes > 0:
            job.mem_budget_bytes = int(self.mem_budget_bytes)
        if self.xc_cache_bytes > 0:
            job.xc_cache_bytes = int(self.xc_cache_bytes)
        if self.mp2_batch_bytes > 0:
            job.mp2_batch_bytes = int(self.mp2_batch_bytes)
        if self.grid_prune_tol > 0.0:
            job.grid_prune_tol = float(self.grid_prune_tol)
        if self.xc_ao_cut > 0.0:
            job.xc_ao_cut = float(self.xc_ao_cut)
        if self.xc_dens_cut > 0.0:
            job.xc_dens_cut = float(self.xc_dens_cut)
        if self.xc_fxc_cut > 0.0:
            job.xc_fxc_cut = float(self.xc_fxc_cut)
        if self.dfit_tol > 0.0:
            job.dfit_tol = float(self.dfit_tol)
        if self.dfit_metric_tol > 0.0:
            job.dfit_metric_tol = float(self.dfit_metric_tol)
        if self.dfit_grad_tol > 0.0:
            job.dfit_grad_tol = float(self.dfit_grad_tol)
        if self.cosx_screen_tol > 0.0:
            job.cosx_screen_tol = float(self.cosx_screen_tol)
        if self.becke_cut > 0.0:
            job.becke_cut = float(self.becke_cut)
        if self.scf_grid_grad_min > 0.0:
            job.scf_grid_grad_min = float(self.scf_grid_grad_min)
        if self.scf_grid_grad_rel > 0.0:
            job.scf_grid_grad_rel = float(self.scf_grid_grad_rel)
        if self.scf_grid_de_min > 0.0:
            job.scf_grid_de_min = float(self.scf_grid_de_min)
        if self.scf_grid_de_rel > 0.0:
            job.scf_grid_de_rel = float(self.scf_grid_de_rel)
        if self.scf_grid_fine_reserve > 0:
            job.scf_grid_fine_reserve = int(self.scf_grid_fine_reserve)
        if self.scf_grid_diis_keep > 0:
            job.scf_grid_diis_keep = int(self.scf_grid_diis_keep)
        if self.scf_df_chunk > 0:
            job.scf_df_chunk = int(self.scf_df_chunk)
        if self.scf_inc_k_reset > 0.0:
            job.scf_inc_k_reset = float(self.scf_inc_k_reset)
        if self.scf_inc_k_dd_min > 0.0:
            job.scf_inc_k_dd_min = float(self.scf_inc_k_dd_min)
        if self.scf_cosx_inc_min_tol > 0.0:
            job.scf_cosx_inc_min_tol = float(self.scf_cosx_inc_min_tol)
        if self.scf_cosx_inc_rel_tol > 0.0:
            job.scf_cosx_inc_rel_tol = float(self.scf_cosx_inc_rel_tol)
        if self.scf_floor_err_ratio > 0.0:
            job.scf_floor_err_ratio = float(self.scf_floor_err_ratio)
        if self.scf_floor_de_fac > 0.0:
            job.scf_floor_de_fac = float(self.scf_floor_de_fac)
        if self.scf_floor_rmsd_fac > 0.0:
            job.scf_floor_rmsd_fac = float(self.scf_floor_rmsd_fac)
        if self.scf_floor_err_fac > 0.0:
            job.scf_floor_err_fac = float(self.scf_floor_err_fac)
        if self.grid_coarse_rad_h > 0:
            job.grid_coarse_rad_h = int(self.grid_coarse_rad_h)
        if self.grid_coarse_rad_x > 0:
            job.grid_coarse_rad_x = int(self.grid_coarse_rad_x)
        if self.grid_coarse_nang > 0:
            job.grid_coarse_nang = int(self.grid_coarse_nang)
        if self.grid_coarse_unpruned != 0:
            job.grid_coarse_unpruned = int(self.grid_coarse_unpruned)
        if self.df_ex_kblk > 0:
            job.df_ex_kblk = int(self.df_ex_kblk)
        if self.df_ex_tile > 0:
            job.df_ex_tile = int(self.df_ex_tile)
        if self.df_ex_panel_bytes > 0:
            job.df_ex_panel_bytes = int(self.df_ex_panel_bytes)
        if self.cc_ab_blk > 0:
            job.cc_ab_blk = int(self.cc_ab_blk)
        if self.cc_pblk > 0:
            job.cc_pblk = int(self.cc_pblk)
        if self.cc_bblk_t > 0:
            job.cc_bblk_t = int(self.cc_bblk_t)
        if self.cc_r2_ab_blk > 0:
            job.cc_r2_ab_blk = int(self.cc_r2_ab_blk)
        if self.cc_triples_nc_blk > 0:
            job.cc_triples_nc_blk = int(self.cc_triples_nc_blk)
        if self.cc_triples_o3_cap > 0:
            job.cc_triples_o3_cap = int(self.cc_triples_o3_cap)
        if self.df_cache_slots > 0:
            job.df_cache_slots = int(self.df_cache_slots)
        if self.df_cache_budget > 0:
            job.df_cache_budget = int(self.df_cache_budget)
        if self.df_cache_max_entry > 0:
            job.df_cache_max_entry = int(self.df_cache_max_entry)
        if self.df_pack_incore_bytes > 0:
            job.df_pack_incore_bytes = int(self.df_pack_incore_bytes)
        if self.df_bpq_tile_bytes > 0:
            job.df_bpq_tile_bytes = int(self.df_bpq_tile_bytes)
        if self.df_bpq_tile_max > 0:
            job.df_bpq_tile_max = int(self.df_bpq_tile_max)
        if self.mp2_occ_tile_bytes > 0:
            job.mp2_occ_tile_bytes = int(self.mp2_occ_tile_bytes)
        if self.mp2_occ_tile_max > 0:
            job.mp2_occ_tile_max = int(self.mp2_occ_tile_max)
        if self.stream_cache_bytes > 0:
            job.stream_cache_bytes = int(self.stream_cache_bytes)
        if self.stream_qqr_ext_fac > 0.0:
            job.stream_qqr_ext_fac = float(self.stream_qqr_ext_fac)
        if self.stream_dtol_fac > 0.0:
            job.stream_dtol_fac = float(self.stream_dtol_fac)
        if self.marij_cell_h > 0.0:
            job.marij_cell_h = float(self.marij_cell_h)
        if self.marij_ovlp_max > 0.0:
            job.marij_ovlp_max = float(self.marij_ovlp_max)
        if self.marij_mp_fac > 0.0:
            job.marij_mp_fac = float(self.marij_mp_fac)
        if self.marij_ws is not None:
            for l_idx, val in enumerate(self.marij_ws[:5]):
                if val > 0.0:
                    job.marij_ws[l_idx] = float(val)

    def build_c_job(self) -> tuple[ffi.gdft_job, Any, Any, list[Any]]:
        """Initialize a C ``gdft_job`` for this molecule and apply all solver config fields.

        Returns:
            Tuple ``(job, fn_handle, lib16, keep)`` where ``job`` has all configured
            solver tolerances and memory budgets applied via :meth:`apply_job_config`.
        """
        from ._intor import _init_c_job

        job, fn_handle, lib16, keep = _init_c_job(self.mol)
        self.apply_job_config(job)
        return job, fn_handle, lib16, keep

    def validate(self) -> None:
        """Run strict upfront C validation on mol + SCF configuration."""
        spec, _k1 = self.mol._c_spec()
        cfg, _k2 = self._c_cfg()
        diag = ffi.gdft_diag()
        rc = require_lib_gdft().gdft_validate_scf(ctypes.byref(spec), ctypes.byref(cfg), ctypes.byref(diag))
        check_rc(rc, diag)
        if (
            self._custom_xc is None
            and self._method_code
            in (
                ffi.GDFT_METHOD_RKS,
                ffi.GDFT_METHOD_UKS,
                ffi.GDFT_METHOD_ROKS,
            )
            and not require_lib_g16().gdft_func_exists(c_str(self.xc))
        ):
            raise GDFTValidationError(
                f"unknown xc functional '{self.xc}'",
                code=ffi.GDFT_ERR_FUNC,
                field="xc",
            )
        if (
            self.solv_model != ffi.GDFT_SOLV_NONE
            and self.solvent
            and not require_lib_g16().gdft_solvent_exists(c_str(self.solvent))
        ):
            raise GDFTValidationError(
                f"unknown solvent '{self.solvent}'",
                code=ffi.GDFT_ERR_SOLVENT,
                field="solvent",
            )

    def _clone_cfg(self) -> _SCFBase:
        out = copy.copy(self)
        out._c_res = None
        out.converged = False
        out._cache_hcore = None
        out._cache_ovlp = None
        out._cache_ao = {}
        return out

    # PySCF-style fluent modifiers
    @property
    def with_cosx(self) -> bool:
        return bool(self._cosx)

    def COSX(self, enabled: bool = True) -> _SCFBase:
        """Enable or disable COSX seminumerical exchange on a cloned mean-field object."""
        out = self._clone_cfg()
        out._cosx = bool(enabled)
        return out

    cosx = COSX

    @contextmanager
    def _cosx_scope(self) -> Any:
        if self._cosx is None:
            yield
            return
        prev = os.environ.get("GDFT_COSX")
        os.environ["GDFT_COSX"] = "1" if self._cosx else "0"
        try:
            yield
        finally:
            if prev is None:
                os.environ.pop("GDFT_COSX", None)
            else:
                os.environ["GDFT_COSX"] = prev

    def density_fit(self, auxbasis: str | None = None) -> _SCFBase:
        out = self._clone_cfg()
        out.with_df = True
        out.auxbasis = auxbasis
        return out

    def newton(self) -> _SCFBase:
        out = self._clone_cfg()
        out.qc = True
        return out

    def x2c(self) -> _SCFBase:
        out = self._clone_cfg()
        out.rel_model = ffi.GDFT_REL_X2C
        return out

    sfx2c1e = x2c

    def dkh2(self) -> _SCFBase:
        out = self._clone_cfg()
        out.rel_model = ffi.GDFT_REL_DKH2
        return out

    def PCM(self, solvent: str = "water", method: str = "IEFPCM", eps: float = 0.0) -> _SCFBase:
        out = self._clone_cfg()
        m = method.strip().lower()
        if m in ("iefpcm", "pcm"):
            out.solv_model = ffi.GDFT_SOLV_IEFPCM
        elif m in ("cpcm", "c-pcm", "cosmo"):
            out.solv_model = ffi.GDFT_SOLV_CPCM
        elif m == "ddcosmo":
            out.solv_model = ffi.GDFT_SOLV_DDCOSMO
        elif m == "smd":
            out.solv_model = ffi.GDFT_SOLV_SMD
        else:
            raise GDFTValidationError(f"unknown PCM method '{method}'", code=ffi.GDFT_ERR_SOLVENT, field="method")
        out.solvent = solvent
        out.solv_eps = float(eps)
        return out

    def DDCOSMO(self, solvent: str = "water", eps: float = 0.0) -> _SCFBase:
        return self.PCM(solvent=solvent, method="DDCOSMO", eps=eps)

    ddCOSMO = DDCOSMO

    def CPCM(self, solvent: str = "water", eps: float = 0.0) -> _SCFBase:
        return self.PCM(solvent=solvent, method="CPCM", eps=eps)

    def SMD(self, solvent: str = "water", eps: float = 0.0) -> _SCFBase:
        return self.PCM(solvent=solvent, method="SMD", eps=eps)

    def dispersion(self, model: str = "d3bj") -> _SCFBase:
        out = self._clone_cfg()
        m = model.strip().lower()
        if m in ("d3bj", "gd3bj"):
            out.disp_model = ffi.GDFT_DISP_D3BJ
        elif m in ("d3", "gd3"):
            out.disp_model = ffi.GDFT_DISP_D3
        elif m in ("none", ""):
            out.disp_model = ffi.GDFT_DISP_NONE
        else:
            raise GDFTValidationError(
                f"unknown dispersion model '{model}'", code=ffi.GDFT_ERR_METHOD_COMPAT, field="disp"
            )
        return out

    def D3(self, bj: bool = True) -> _SCFBase:
        """Enable Grimme D3BJ (default) or D3(0) dispersion correction."""
        return self.dispersion("d3bj" if bj else "d3")

    def D4(self) -> _SCFBase:
        """Grimme D4 dispersion (fail-loud until parameterized in libgdft)."""
        raise GDFTValidationError(
            "D4 dispersion is not yet implemented in libgdft; use .D3(bj=True) for Grimme D3BJ",
            code=ffi.GDFT_ERR_METHOD_COMPAT,
            field="disp",
        )

    def apply(self, cls: Any, *args: Any, **kwargs: Any) -> Any:
        """Apply a downstream method/class factory to this mean-field object (PySCF convention)."""
        return cls(self, *args, **kwargs)

    def _load_c_res(self, c_res: ffi.gdft_mf_res) -> None:
        self._free_c_res()
        self._c_res = c_res
        self.converged = bool(c_res.converged)
        self.iters = int(c_res.iters)
        self.e_tot = float(c_res.e_tot)
        self.e_nuc = float(c_res.e_nuc)
        self.e_elec = float(c_res.e_elec)
        self.e_disp = float(c_res.e_disp)
        self.e_solv = float(c_res.e_solv)
        self.s2 = float(c_res.s2)
        self.s2a = float(c_res.s2a)
        self.nao = int(c_res.nao)
        self.nmo = int(c_res.nmo)
        self._dip_au = np.array([c_res.dip[0], c_res.dip[1], c_res.dip[2]], dtype=np.float64)
        self._mulliken = copy_double_ptr(c_res.mulliken, (c_res.natm,))

        if c_res.unres:
            ea = copy_double_ptr(c_res.mo_energy, (c_res.nmo,))
            eb = copy_double_ptr(c_res.mo_energy_b, (c_res.nmo,))
            ca = copy_double_ptr(c_res.mo_coeff, (c_res.nao, c_res.nmo))
            cb = copy_double_ptr(c_res.mo_coeff_b, (c_res.nao, c_res.nmo))
            oa = copy_double_ptr(c_res.mo_occ, (c_res.nmo,))
            ob = copy_double_ptr(c_res.mo_occ_b, (c_res.nmo,))
            da = copy_double_ptr(c_res.dm, (c_res.nao, c_res.nao))
            db = copy_double_ptr(c_res.dm_b, (c_res.nao, c_res.nao))
            self.mo_energy = np.stack([ea, eb], axis=0) if ea is not None and eb is not None else None
            self.mo_coeff = np.stack([ca, cb], axis=0) if ca is not None and cb is not None else None
            self.mo_occ = np.stack([oa, ob], axis=0) if oa is not None and ob is not None else None
            self._dm = np.stack([da, db], axis=0) if da is not None and db is not None else None
        else:
            self.mo_energy = copy_double_ptr(c_res.mo_energy, (c_res.nmo,))
            self.mo_coeff = copy_double_ptr(c_res.mo_coeff, (c_res.nao, c_res.nmo))
            self.mo_occ = copy_double_ptr(c_res.mo_occ, (c_res.nmo,))
            self._dm = copy_double_ptr(c_res.dm, (c_res.nao, c_res.nao))

    def kernel(self, dm0: Any = None, *, guess: _SCFBase | None = None) -> float:
        """Run SCF in C11 and return total energy in Hartree (exact PySCF convention)."""
        if guess is None and isinstance(dm0, _SCFBase):
            guess = dm0
        if self._custom_xc is not None:
            from .dft import _run_custom_xc_scf

            self.validate()
            return _run_custom_xc_scf(self)
        self.validate()
        spec, _k1 = self.mol._c_spec()
        cfg, _k2 = self._c_cfg()
        guess_ptr = ctypes.byref(guess._c_res.ckpt) if (guess is not None and guess._c_res is not None) else None
        c_res = ffi.gdft_mf_res()
        diag = ffi.gdft_diag()
        with self._cosx_scope():
            rc = require_lib_g16().gdft_exec_scf(
                ctypes.byref(spec),
                ctypes.byref(cfg),
                guess_ptr,
                ctypes.byref(c_res),
                ctypes.byref(diag),
            )
        if rc != ffi.GDFT_OK:
            require_lib_gdft().gdft_mf_res_free(ctypes.byref(c_res))
            check_rc(rc, diag)
        self._load_c_res(c_res)
        return self.e_tot

    scf = kernel

    def run(self, *args: Any, **kwargs: Any) -> _SCFBase:
        self.kernel(*args, **kwargs)
        return self

    def make_rdm1(self, mo_coeff: Any = None, mo_occ: Any = None) -> np.ndarray:
        if mo_coeff is not None and mo_occ is not None:
            c = np.asarray(mo_coeff, dtype=np.float64)
            o = np.asarray(mo_occ, dtype=np.float64)
            if c.ndim == 3:
                return np.stack([(c[s] * o[s]) @ c[s].T for s in range(c.shape[0])], axis=0)
            return (c * o) @ c.T
        if self._dm is None:
            raise GDFTValidationError("SCF has not been run yet", code=ffi.GDFT_ERR_STATE, field="mf")
        return self._dm.copy()

    def get_ovlp(self, mol: Mole | None = None) -> np.ndarray:
        """Return AO overlap matrix via compiled C11 int1e_ovlp."""
        return (mol or self.mol).intor("int1e_ovlp")

    def get_hcore(self, mol: Mole | None = None) -> np.ndarray:
        """Return AO core Hamiltonian T + V via compiled C11 int1e_kin and int1e_nuc."""
        m = mol or self.mol
        if getattr(self, "_rel", ffi.GDFT_REL_NONE) == ffi.GDFT_REL_X2C:
            from . import x2c

            return x2c.get_hcore(m)
        if getattr(self, "_rel", ffi.GDFT_REL_NONE) == ffi.GDFT_REL_DKH2:
            from . import x2c

            return x2c.get_hcore(m, method="dkh2")
        return m.intor("int1e_kin") + m.intor("int1e_nuc")

    def get_jk(
        self,
        mol: Mole | None = None,
        dm: Any = None,
        hermi: int = 1,
        with_j: bool = True,
        with_k: bool = True,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Compute Coulomb (J) and/or exchange (K) matrices via C11 density-fitting factors."""
        del hermi
        from ._intor import build_df_factors

        m = mol or self.mol
        d = np.asarray(self.make_rdm1() if dm is None else dm, dtype=np.float64)
        facs = build_df_factors(m, auxbasis=getattr(self, "_aux_basis", None) or None)
        if d.ndim == 2:
            vj = np.einsum("pij,pkl,kl->ij", facs, facs, d, optimize=True) if with_j else None
            vk = np.einsum("pik,pjl,kl->ij", facs, facs, d, optimize=True) if with_k else None
            return vj, vk
        if d.ndim == 3:
            vj = (
                np.stack([np.einsum("pij,pkl,kl->ij", facs, facs, d[s], optimize=True) for s in range(d.shape[0])])
                if with_j
                else None
            )
            vk = (
                np.stack([np.einsum("pik,pjl,kl->ij", facs, facs, d[s], optimize=True) for s in range(d.shape[0])])
                if with_k
                else None
            )
            return vj, vk
        raise GDFTValidationError("dm must have 2 or 3 dimensions", code=ffi.GDFT_ERR_PARAM, field="dm")

    def get_j(self, mol: Mole | None = None, dm: Any = None, hermi: int = 1) -> np.ndarray:
        """Compute Coulomb matrix J via C11 density-fitting factors."""
        vj, _ = self.get_jk(mol=mol, dm=dm, hermi=hermi, with_j=True, with_k=False)
        assert vj is not None
        return vj

    def get_k(self, mol: Mole | None = None, dm: Any = None, hermi: int = 1) -> np.ndarray:
        """Compute Hartree-Fock exchange matrix K via C11 density-fitting factors."""
        _, vk = self.get_jk(mol=mol, dm=dm, hermi=hermi, with_j=False, with_k=True)
        assert vk is not None
        return vk

    def get_veff(
        self,
        mol: Mole | None = None,
        dm: Any = None,
        dm_last: Any = 0,
        vhf_last: Any = 0,
        hermi: int = 1,
    ) -> np.ndarray:
        """Return effective potential matrix V_eff (V_HF or V_J + V_XC) in AO basis."""
        del dm_last, vhf_last
        m = mol or self.mol
        if dm is None and self.converged and self.mo_coeff is not None and self.mo_energy is not None:
            h1e = self.get_hcore(m)
            fock = self.get_fock(s1e=self.get_ovlp(m))
            if fock.ndim == 3:
                return np.stack([fock[0] - h1e, fock[1] - h1e], axis=0)
            return fock - h1e
        d = np.asarray(self.make_rdm1() if dm is None else dm, dtype=np.float64)
        vj, vk = self.get_jk(m, d, hermi=hermi)
        assert vj is not None and vk is not None
        if d.ndim == 3:
            j_tot = vj[0] + vj[1]
            return np.stack([j_tot - vk[0], j_tot - vk[1]], axis=0)
        return vj - 0.5 * vk

    def get_fock(
        self,
        h1e: Any = None,
        s1e: Any = None,
        vhf: Any = None,
        dm: Any = None,
        cycle: int = -1,
        diis: Any = None,
    ) -> np.ndarray:
        """Return Fock matrix in AO basis satisfying F C = S C diag(e)."""
        del cycle, diis
        if h1e is not None and vhf is not None:
            h_arr = np.asarray(h1e, dtype=np.float64)
            v_arr = np.asarray(vhf, dtype=np.float64)
            if v_arr.ndim == 3 and h_arr.ndim == 2:
                return np.stack([h_arr + v_arr[0], h_arr + v_arr[1]], axis=0)
            return h_arr + v_arr
        if dm is None and self.converged and self.mo_coeff is not None and self.mo_energy is not None:
            ovlp = np.asarray(s1e, dtype=np.float64) if s1e is not None else self.get_ovlp()
            if self.mo_coeff.ndim == 3:
                fa = ovlp @ ((self.mo_coeff[0] * self.mo_energy[0]) @ self.mo_coeff[0].T) @ ovlp
                fb = ovlp @ ((self.mo_coeff[1] * self.mo_energy[1]) @ self.mo_coeff[1].T) @ ovlp
                return np.stack([0.5 * (fa + fa.T), 0.5 * (fb + fb.T)], axis=0)
            f = ovlp @ ((self.mo_coeff * self.mo_energy) @ self.mo_coeff.T) @ ovlp
            return 0.5 * (f + f.T)
        h_mat = np.asarray(h1e, dtype=np.float64) if h1e is not None else self.get_hcore()
        v_mat = np.asarray(vhf, dtype=np.float64) if vhf is not None else self.get_veff(dm=dm)
        if v_mat.ndim == 3 and h_mat.ndim == 2:
            return np.stack([h_mat + v_mat[0], h_mat + v_mat[1]], axis=0)
        return h_mat + v_mat

    @property
    def H_core(self) -> np.ndarray:
        """Zero-copy contiguous float64 view of the core Hamiltonian H_core = T + V_nuc."""
        if self._cache_hcore is None:
            self._cache_hcore = np.ascontiguousarray(self.get_hcore(), dtype=np.float64)
        return self._cache_hcore.view()

    @property
    def S(self) -> np.ndarray:
        """Zero-copy contiguous float64 view of the AO overlap matrix S."""
        if self._cache_ovlp is None:
            self._cache_ovlp = np.ascontiguousarray(self.get_ovlp(), dtype=np.float64)
        return self._cache_ovlp.view()

    @property
    def dm(self) -> np.ndarray:
        """Zero-copy contiguous float64 view of the converged density matrix."""
        if self._dm is None:
            raise GDFTValidationError("SCF has not been run yet", code=ffi.GDFT_ERR_STATE, field="mf")
        return self._dm.view()

    @property
    def grid_coords(self) -> np.ndarray:
        """Zero-copy contiguous float64 view of molecular quadrature grid coordinates (npts, 3) in bohr."""
        grids_obj = getattr(self, "grids", None)
        if grids_obj is not None and grids_obj.coords is not None:
            return np.ascontiguousarray(grids_obj.coords, dtype=np.float64).view()
        lvl = (grids_obj.level if grids_obj is not None and grids_obj.level > 0 else 0) or self.grid_level or 3
        coords, weights = self.mol.build_grid(level=lvl)
        if grids_obj is not None:
            grids_obj.coords = coords
            grids_obj.weights = weights
        return coords.view()

    @property
    def grid_weights(self) -> np.ndarray:
        """Zero-copy contiguous float64 view of molecular quadrature grid weights (npts,)."""
        grids_obj = getattr(self, "grids", None)
        if grids_obj is not None and grids_obj.weights is not None:
            return np.ascontiguousarray(grids_obj.weights, dtype=np.float64).view()
        _ = self.grid_coords
        if grids_obj is not None and grids_obj.weights is not None:
            return grids_obj.weights.view()
        lvl = self.grid_level or 3
        _, weights = self.mol.build_grid(level=lvl)
        return weights.view()

    def ao_values(self, deriv: int = 0, coords: np.ndarray | None = None) -> np.ndarray:
        """Evaluate (and cache on default grid) AO basis values on quadrature grid points."""
        d = int(deriv)
        if coords is not None:
            return self.mol.ao_values(coords, deriv=d)
        if d not in self._cache_ao:
            self._cache_ao[d] = self.mol.ao_values(self.grid_coords, deriv=d)
        return self._cache_ao[d].view()

    def export_tensors(
        self,
        *names: str,
        dlpack: bool = False,
        xp: Any = None,
    ) -> dict[str, Any]:
        """Export zero-copy views of SCF/grid tensors as NumPy arrays, DLPack capsules, or Array API tensors."""
        selected = (
            names
            if names
            else ("H_core", "S", "dm", "mo_coeff", "mo_energy", "grid_coords", "grid_weights", "ao_values")
        )
        out: dict[str, Any] = {}
        for name in selected:
            if name == "H_core":
                arr = self.H_core
            elif name == "S":
                arr = self.S
            elif name == "dm":
                arr = self.dm
            elif name == "mo_coeff":
                if self.mo_coeff is None:
                    raise GDFTValidationError("SCF has not been run yet", code=ffi.GDFT_ERR_STATE, field="mo_coeff")
                arr = np.ascontiguousarray(self.mo_coeff, dtype=np.float64).view()
            elif name == "mo_energy":
                if self.mo_energy is None:
                    raise GDFTValidationError("SCF has not been run yet", code=ffi.GDFT_ERR_STATE, field="mo_energy")
                arr = np.ascontiguousarray(self.mo_energy, dtype=np.float64).view()
            elif name == "grid_coords":
                arr = self.grid_coords
            elif name == "grid_weights":
                arr = self.grid_weights
            elif name == "ao_values":
                arr = self.ao_values(deriv=0)
            else:
                raise GDFTValidationError(f"unknown tensor name '{name}'", code=ffi.GDFT_ERR_PARAM, field="names")
            if xp is not None:
                out[name] = self.mol.to_array_api(arr, xp=xp)
            elif dlpack:
                out[name] = self.mol.as_dlpack(arr)
            else:
                out[name] = arr
        return out

    def vjp(
        self,
        *,
        dL_dE: float = 1.0,
        dL_dD: np.ndarray | None = None,
        nthreads: int = 1,
    ) -> np.ndarray:
        """Exact implicit-differentiation / Hellmann-Feynman / CPHF nuclear VJP dL/dR (natm, 3)."""
        if self._custom_xc is not None:
            if dL_dD is not None:
                raise GDFTValidationError(
                    "CPHF density response dL_dD is not supported for custom Python XC callbacks (only dL_dE)",
                    code=ffi.GDFT_ERR_METHOD_COMPAT,
                    field="dL_dD",
                )
            grad = self.nuc_grad_method().kernel()
            return float(dL_dE) * grad
        from .interop import scf_vjp

        return scf_vjp(self, dL_dE=float(dL_dE), dL_dD=dL_dD, nthreads=int(nthreads))

    def cphf_response(
        self,
        dL_dD: np.ndarray,
        *,
        dL_dE: float = 0.0,
        nthreads: int = 1,
    ) -> np.ndarray:
        """Exact CPHF adjoint response Tr(dL/dD * dD/dR) (+ optional dL_dE * dE/dR) in Hartree/bohr."""
        return self.vjp(dL_dE=float(dL_dE), dL_dD=dL_dD, nthreads=int(nthreads))

    def as_ase_calculator(self, **kwargs: Any) -> Any:
        """Create an ASE GDFTCalculator pre-configured from this mean-field object."""
        from .ase import GDFTCalculator

        xc_val: str | None = (
            self.xc if self._method_code in (ffi.GDFT_METHOD_RKS, ffi.GDFT_METHOD_UKS, ffi.GDFT_METHOD_ROKS) else "hf"
        )
        params: dict[str, Any] = {
            "xc": xc_val,
            "basis": self.mol.basis,
            "charge": self.mol.charge,
            "spin": self.mol.spin,
            "nthreads": self.nthreads,
        }
        if self.solv_model != ffi.GDFT_SOLV_NONE and self.solvent:
            params["solvent"] = self.solvent
        params.update(kwargs)
        return GDFTCalculator(**params)

    def energy_nuc(self) -> float:
        return self.mol.energy_nuc()

    def energy_elec(self) -> tuple[float, float]:
        return (self.e_elec, 0.0)

    def energy_tot(self) -> float:
        return self.e_tot

    def spin_square(self, mo_coeff: Any = None, s: Any = None) -> tuple[float, float]:
        """Return (<S^2>, 2S+1) matching PySCF's mf.spin_square()."""
        if self._c_res is None:
            raise GDFTValidationError("SCF has not been run yet", code=ffi.GDFT_ERR_STATE, field="mf")
        if self._method_code in (ffi.GDFT_METHOD_RHF, ffi.GDFT_METHOD_RKS):
            return (0.0, 1.0)
        s2 = float(self.s2)
        mult = float(np.sqrt(max(0.0, 1.0 + 4.0 * s2)))
        return (s2, mult)

    def dip_moment(
        self,
        mol: Mole | None = None,
        dm: Any = None,
        unit: str = "Debye",
        verbose: int | None = None,
        **kwargs: Any,
    ) -> np.ndarray:
        del mol, dm, verbose, kwargs
        if self._dip_au is None:
            raise GDFTValidationError("SCF has not been run yet", code=ffi.GDFT_ERR_STATE, field="mf")
        u = unit.strip().lower()
        if u in ("debye", "d"):
            return self._dip_au * DEBYE_PER_AU
        if u in ("au", "a.u."):
            return self._dip_au.copy()
        raise GDFTValidationError(f"unknown dipole unit '{unit}'", code=ffi.GDFT_ERR_PARAM, field="unit")

    def mulliken_pop(
        self,
        mol: Mole | None = None,
        dm: Any = None,
        s: Any = None,
        verbose: int | None = None,
        **kwargs: Any,
    ) -> tuple[np.ndarray, np.ndarray]:
        del verbose, kwargs
        if self._mulliken is None or self._dm is None:
            raise GDFTValidationError("SCF has not been run yet", code=ffi.GDFT_ERR_STATE, field="mf")
        chg = self._mulliken.copy()
        ovlp = np.asarray(s, dtype=np.float64) if s is not None else self.get_ovlp(mol)
        dm_arr = np.asarray(dm, dtype=np.float64) if dm is not None else self._dm
        if dm_arr.ndim == 3:
            pop_a = np.einsum("ij,ji->i", dm_arr[0], ovlp)
            pop_b = np.einsum("ij,ji->i", dm_arr[1], ovlp)
            return (pop_a, pop_b), chg
        pop = np.einsum("ij,ji->i", dm_arr, ovlp)
        return pop, chg

    def mulliken_meta(
        self,
        mol: Mole | None = None,
        dm: Any = None,
        s: Any = None,
        verbose: int | None = None,
        **kwargs: Any,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute Löwdin/meta-Löwdin atomic populations and charges matching PySCF."""
        del verbose, kwargs
        m = mol or self.mol
        ovlp = np.asarray(s, dtype=np.float64) if s is not None else self.get_ovlp(m)
        dm_arr = np.asarray(dm, dtype=np.float64) if dm is not None else self.make_rdm1()
        evals, evecs = np.linalg.eigh(ovlp)
        s_half = (evecs * np.sqrt(np.maximum(evals, 0.0))) @ evecs.T
        dm_tot = dm_arr[0] + dm_arr[1] if dm_arr.ndim == 3 else dm_arr
        pop = np.diag(s_half @ dm_tot @ s_half)
        slices = m.aoslice_by_atom()
        z_chg = m.atom_charges().astype(np.float64)
        chg = np.array([z_chg[a] - float(np.sum(pop[slices[a, 2] : slices[a, 3]])) for a in range(m.natm)])
        return pop, chg

    def _copy_settings_to(self, target: _SCFBase) -> _SCFBase:
        for attr in (
            "conv_tol",
            "max_cycle",
            "level_shift",
            "scf_diis_mode",
            "cphf_conv",
            "td_conv",
            "td_print_cut",
            "opt_maxtot",
            "opt_maxstep",
            "opt_conv",
            "eom_maxcyc",
            "eom_conv",
            "cas_maxcyc",
            "polar_step",
            "mem_budget_bytes",
            "xc_cache_bytes",
            "mp2_batch_bytes",
            "grid_prune_tol",
            "xc_ao_cut",
            "xc_dens_cut",
            "xc_fxc_cut",
            "scf_e_tol",
            "diis_space",
            "diis_cmax",
            "scf_inc_max",
            "dfit_tol",
            "dfit_metric_tol",
            "dfit_grad_tol",
            "cosx_screen_tol",
            "becke_cut",
            "scf_grid_grad_min",
            "scf_grid_grad_rel",
            "scf_grid_de_min",
            "scf_grid_de_rel",
            "scf_grid_fine_reserve",
            "scf_grid_diis_keep",
            "scf_df_chunk",
            "scf_inc_k_reset",
            "scf_inc_k_dd_min",
            "scf_cosx_inc_min_tol",
            "scf_cosx_inc_rel_tol",
            "scf_floor_err_ratio",
            "scf_floor_de_fac",
            "scf_floor_rmsd_fac",
            "scf_floor_err_fac",
            "grid_coarse_rad_h",
            "grid_coarse_rad_x",
            "grid_coarse_nang",
            "grid_coarse_unpruned",
            "df_ex_kblk",
            "df_ex_tile",
            "df_ex_panel_bytes",
            "cc_ab_blk",
            "cc_pblk",
            "cc_bblk_t",
            "cc_r2_ab_blk",
            "cc_triples_nc_blk",
            "cc_triples_o3_cap",
            "df_cache_slots",
            "df_cache_budget",
            "df_cache_max_entry",
            "df_pack_incore_bytes",
            "df_bpq_tile_bytes",
            "df_bpq_tile_max",
            "mp2_occ_tile_bytes",
            "mp2_occ_tile_max",
            "fermi",
            "guess_mix",
            "nosymm",
            "nthreads",
            "device",
            "efield",
            "_qc",
            "_density_fit",
            "_aux_basis",
            "_cosx",
            "_rel",
            "_disp",
            "_disp_params",
            "_solv_model",
            "_solvent",
            "_solv_eps",
            "_solv_eps_inf",
        ):
            if hasattr(self, attr):
                setattr(target, attr, getattr(self, attr))
        return target

    def to_rhf(self) -> RHF:
        """Convert this mean-field object to RHF preserving geometry and settings."""
        return self._copy_settings_to(RHF(self.mol))  # type: ignore[return-value]

    def to_uhf(self) -> UHF:
        """Convert this mean-field object to UHF preserving geometry and settings."""
        return self._copy_settings_to(UHF(self.mol))  # type: ignore[return-value]

    def to_rohf(self) -> ROHF:
        """Convert this mean-field object to ROHF preserving geometry and settings."""
        return self._copy_settings_to(ROHF(self.mol))  # type: ignore[return-value]

    def to_ks(self, xc: str = "b3lyp") -> _SCFBase:
        """Convert this mean-field object to RKS/UKS/ROKS preserving geometry and settings."""
        from . import dft

        if self._method_code in (ffi.GDFT_METHOD_UHF, ffi.GDFT_METHOD_UKS) or self.mol.spin != 0:
            cls = dft.ROKS if self._method_code in (ffi.GDFT_METHOD_ROHF, ffi.GDFT_METHOD_ROKS) else dft.UKS
        else:
            cls = dft.RKS
        return self._copy_settings_to(cls(self.mol, xc=xc))

    def reset(self, mol: Mole | None = None) -> _SCFBase:
        """Reset converged SCF state and optionally attach a new Mole (PySCF convention)."""
        self._free_c_res()
        if mol is not None:
            mol._ensure_built()
            self.mol = mol
        self.converged = False
        self.e_tot = 0.0
        self.e_elec = 0.0
        self.e_nuc = 0.0
        self.e_disp = 0.0
        self.e_solv = 0.0
        self.iters = 0
        self.mo_energy = None
        self.mo_coeff = None
        self.mo_occ = None
        self._dm = None
        self._dip_au = None
        self._mulliken = None
        return self

    def analyze(
        self,
        verbose: int | None = None,
        with_meta_lowdin: bool = False,
        **kwargs: Any,
    ) -> tuple[tuple[np.ndarray, np.ndarray], np.ndarray]:
        """Run population and dipole analysis, returning ((pop, chg), dip_debye) matching PySCF."""
        del with_meta_lowdin, kwargs
        if not self.converged:
            self.kernel()
        return self.mulliken_pop(verbose=verbose), self.dip_moment(unit="Debye", verbose=verbose)

    def stability(self, *, opt: bool = False) -> tuple[int, float]:
        """Check wavefunction stability (and optionally re-optimize with opt=True)."""
        self.validate()
        spec, _k1 = self.mol._c_spec()
        cfg, _k2 = self._c_cfg()
        scfg = ffi.gdft_stab_cfg()
        scfg.opt_wfn = 1 if opt else 0
        mf_ptr = ctypes.byref(self._c_res) if self._c_res is not None else None
        out = ffi.gdft_stab_res()
        diag = ffi.gdft_diag()
        rc = require_lib_g16().gdft_exec_stab(
            ctypes.byref(spec),
            ctypes.byref(cfg),
            mf_ptr,
            ctypes.byref(scfg),
            ctypes.byref(out),
            ctypes.byref(diag),
        )
        if rc != ffi.GDFT_OK:
            require_lib_gdft().gdft_stab_res_free(ctypes.byref(out))
            check_rc(rc, diag)
        unstable = int(out.unstable)
        eig = float(out.lowest_eig)
        if opt:
            new_mf = ffi.gdft_mf_res()
            ctypes.memmove(ctypes.byref(new_mf), ctypes.byref(out.mf), ctypes.sizeof(ffi.gdft_mf_res))
            ctypes.memset(ctypes.byref(out.mf), 0, ctypes.sizeof(ffi.gdft_mf_res))
            self._load_c_res(new_mf)
        require_lib_gdft().gdft_stab_res_free(ctypes.byref(out))
        return unstable, eig

    def as_scanner(self) -> Any:
        def _scanner(mol_or_geom: Mole | Any) -> float:
            m = mol_or_geom if isinstance(mol_or_geom, Mole) else self.mol.set_geom_(mol_or_geom, inplace=False)
            clone = self._clone_cfg()
            clone.mol = m
            e = clone.kernel()
            self.e_tot = clone.e_tot
            self.converged = clone.converged
            return e

        return _scanner

    # Composable downstream method factories (PySCF conventions)
    def nuc_grad_method(self) -> Any:
        from . import grad

        return grad.Gradients(self)

    Gradients = nuc_grad_method

    def Hessian(self, *, temp_k: float = 298.15, press_atm: float = 1.0) -> Any:
        from . import hessian

        return hessian.Hessian(self, temp_k=temp_k, press_atm=press_atm)

    def MP2(self, frozen: int = 0) -> Any:
        from . import mp

        return mp.MP2(self, frozen=frozen)

    def CCSD(self, frozen: int = 0) -> Any:
        from . import cc

        return cc.CCSD(self, frozen=frozen)

    def TDA(self, nstates: int = 3) -> Any:
        from . import tdscf

        return tdscf.TDA(self, nstates=nstates)

    def TDHF(self, nstates: int = 3) -> Any:
        from . import tdscf

        return tdscf.TDHF(self, nstates=nstates)

    def TDDFT(self, nstates: int = 3) -> Any:
        from . import tdscf

        return tdscf.TDDFT(self, nstates=nstates)

    def CASSCF(self, ncas: int, nelecas: int | tuple[int, int]) -> Any:
        from . import mcscf

        return mcscf.CASSCF(self, ncas, nelecas)

    def NMR(self) -> Any:
        from . import prop

        return prop.NMR(self)

    def Polarizability(self) -> Any:
        from . import prop

        return prop.Polarizability(self)

    def Optimizer(self, **kwargs: Any) -> Any:
        from . import geomopt

        return geomopt.Optimizer(self, **kwargs)

    def optimize(self, **kwargs: Any) -> Mole:
        """Optimize molecular geometry and return the converged Mole."""
        from . import geomopt

        return geomopt.optimize(self, **kwargs)

    def scan(self, mods: list[Any], **kwargs: Any) -> tuple[np.ndarray, np.ndarray, Mole]:
        """Run a rigid or relaxed PES scan and return (coords, energies, final_mol)."""
        from . import geomopt

        return geomopt.Scan(self, mods, **kwargs).kernel()

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_c_res"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._c_res = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize mean-field configuration and converged results to a JSON-compatible dict."""

        def _arr(x: Any) -> Any:
            return x.tolist() if isinstance(x, np.ndarray) else x

        return {
            "class": type(self).__name__,
            "mol": self.mol.to_dict(),
            "xc": getattr(self, "xc", ""),
            "conv_tol": float(self.conv_tol),
            "max_cycle": int(self.max_cycle),
            "scf_vshift": float(self.level_shift),
            "scf_diis_mode": int(self.scf_diis_mode),
            "cphf_conv": float(self.cphf_conv),
            "td_conv": float(self.td_conv),
            "td_print_cut": float(self.td_print_cut),
            "opt_maxtot": int(self.opt_maxtot),
            "opt_maxstep": float(self.opt_maxstep),
            "opt_conv": float(self.opt_conv),
            "eom_maxcyc": int(self.eom_maxcyc),
            "eom_conv": float(self.eom_conv),
            "cas_maxcyc": int(self.cas_maxcyc),
            "polar_step": float(self.polar_step),
            "mem_budget_bytes": int(self.mem_budget_bytes),
            "xc_cache_bytes": int(self.xc_cache_bytes),
            "mp2_batch_bytes": int(self.mp2_batch_bytes),
            "scf_grid_grad_min": float(self.scf_grid_grad_min),
            "scf_grid_grad_rel": float(self.scf_grid_grad_rel),
            "scf_grid_de_min": float(self.scf_grid_de_min),
            "scf_grid_de_rel": float(self.scf_grid_de_rel),
            "scf_grid_fine_reserve": int(self.scf_grid_fine_reserve),
            "scf_grid_diis_keep": int(self.scf_grid_diis_keep),
            "scf_df_chunk": int(self.scf_df_chunk),
            "scf_inc_k_reset": float(self.scf_inc_k_reset),
            "scf_inc_k_dd_min": float(self.scf_inc_k_dd_min),
            "scf_cosx_inc_min_tol": float(self.scf_cosx_inc_min_tol),
            "scf_cosx_inc_rel_tol": float(self.scf_cosx_inc_rel_tol),
            "scf_floor_err_ratio": float(self.scf_floor_err_ratio),
            "scf_floor_de_fac": float(self.scf_floor_de_fac),
            "scf_floor_rmsd_fac": float(self.scf_floor_rmsd_fac),
            "scf_floor_err_fac": float(self.scf_floor_err_fac),
            "grid_coarse_rad_h": int(self.grid_coarse_rad_h),
            "grid_coarse_rad_x": int(self.grid_coarse_rad_x),
            "grid_coarse_nang": int(self.grid_coarse_nang),
            "grid_coarse_unpruned": int(self.grid_coarse_unpruned),
            "df_ex_kblk": int(self.df_ex_kblk),
            "df_ex_tile": int(self.df_ex_tile),
            "df_ex_panel_bytes": int(self.df_ex_panel_bytes),
            "cc_ab_blk": int(self.cc_ab_blk),
            "cc_pblk": int(self.cc_pblk),
            "cc_bblk_t": int(self.cc_bblk_t),
            "cc_r2_ab_blk": int(self.cc_r2_ab_blk),
            "cc_triples_nc_blk": int(self.cc_triples_nc_blk),
            "cc_triples_o3_cap": int(self.cc_triples_o3_cap),
            "df_cache_slots": int(self.df_cache_slots),
            "df_cache_budget": int(self.df_cache_budget),
            "df_cache_max_entry": int(self.df_cache_max_entry),
            "df_pack_incore_bytes": int(self.df_pack_incore_bytes),
            "df_bpq_tile_bytes": int(self.df_bpq_tile_bytes),
            "df_bpq_tile_max": int(self.df_bpq_tile_max),
            "mp2_occ_tile_bytes": int(self.mp2_occ_tile_bytes),
            "mp2_occ_tile_max": int(self.mp2_occ_tile_max),
            "converged": bool(self.converged),
            "e_tot": float(self.e_tot) if self.e_tot is not None else None,
            "e_elec": float(self.e_elec) if self.e_elec is not None else None,
            "e_nuc": float(self.e_nuc) if self.e_nuc is not None else None,
            "iters": int(self.iters),
            "mo_energy": _arr(self.mo_energy),
            "mo_coeff": _arr(self.mo_coeff),
            "mo_occ": _arr(self.mo_occ),
            "dipole": _arr(getattr(self, "dipole", None)),
            "mulliken_charges": _arr(getattr(self, "mulliken_charges", None)),
        }

    def to_json(self) -> str:
        """Serialize mean-field configuration and results to a JSON string."""
        return json.dumps(self.to_dict())


class RHF(_SCFBase):
    """Restricted closed-shell Hartree-Fock driver backed by C11 ``gdft_exec_scf``."""

    _method_code = ffi.GDFT_METHOD_RHF


class UHF(_SCFBase):
    """Unrestricted open-shell Hartree-Fock driver backed by C11 ``gdft_exec_scf``."""

    _method_code = ffi.GDFT_METHOD_UHF


class ROHF(_SCFBase):
    """Restricted open-shell Hartree-Fock driver backed by C11 ``gdft_exec_scf``."""

    _method_code = ffi.GDFT_METHOD_ROHF


def SCF(mol: Mole, **kwargs: Any) -> _SCFBase:
    """Return RHF for closed-shell molecules and UHF for open-shell molecules."""
    mol._ensure_built()
    return RHF(mol, **kwargs) if mol.spin == 0 else UHF(mol, **kwargs)


HF = SCF


def _smearing_(mf: _SCFBase, sigma: float = 0.005, method: str = "fermi") -> _SCFBase:
    """Enable Fermi-Dirac electronic smearing on mf (sigma in Hartree -> Kelvin)."""
    del method
    clone = mf._clone_cfg()
    # 1 Hartree / k_B = 315775.0248 K
    clone.fermi = float(sigma) * 315775.0248
    return clone


def _frac_occ(mf: _SCFBase, tol: float = 1e-3) -> _SCFBase:
    """Enable fractional occupation smearing on mf."""
    return _smearing_(mf, sigma=max(float(tol), 1e-4))


def _remove_linear_dep_(mf: _SCFBase, threshold: float = 1e-8, lindep: float = 1e-10) -> _SCFBase:
    """Return mf configured with canonical linear-dependence removal (handled in C11 gdft_scf_orth_d)."""
    del threshold, lindep
    return mf._clone_cfg()


addons = SimpleNamespace(
    density_fit=lambda mf, auxbasis=None: mf.density_fit(auxbasis=auxbasis),
    newton=lambda mf: mf.newton(),
    sfx2c1e=lambda mf: mf.x2c(),
    smearing_=_smearing_,
    frac_occ=_frac_occ,
    remove_linear_dep_=_remove_linear_dep_,
)

hf = SimpleNamespace(
    RHF=RHF,
    SCF=SCF,
    HF=HF,
    get_ovlp=lambda mol: mol.intor("int1e_ovlp"),
    get_hcore=lambda mol: mol.intor("int1e_kin") + mol.intor("int1e_nuc"),
    make_rdm1=lambda mo_coeff, mo_occ: (
        (np.asarray(mo_coeff, dtype=np.float64) * np.asarray(mo_occ, dtype=np.float64))
        @ np.asarray(mo_coeff, dtype=np.float64).T
    ),
)

uhf = SimpleNamespace(
    UHF=UHF,
    make_rdm1=lambda mo_coeff, mo_occ: np.stack(
        [
            (np.asarray(mo_coeff[s], dtype=np.float64) * np.asarray(mo_occ[s], dtype=np.float64))
            @ np.asarray(mo_coeff[s], dtype=np.float64).T
            for s in range(2)
        ],
        axis=0,
    ),
)

rohf = SimpleNamespace(
    ROHF=ROHF,
    make_rdm1=hf.make_rdm1,
)


__all__ = ["HF", "RHF", "ROHF", "SCF", "UHF", "_SCFBase", "addons", "hf", "rohf", "uhf"]
