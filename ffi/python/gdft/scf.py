"""Hartree-Fock and mean-field base classes mirroring pyscf.scf."""

from __future__ import annotations

import copy
import ctypes
import json
import os
import weakref
from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any

import numpy as np

from . import _ffi as ffi
from ._bridge import (
    ANG_PER_BOHR,
    DEBYE_PER_AU,
    c_str,
    copy_double_ptr,
    require_lib_gdft,
)
from .errors import GDFTValidationError, check_rc
from .gto import Mole


def _resolve_nthreads(nthreads: int = 0, env: Mapping[str, str] | None = None) -> int:
    """Resolve thread count: explicit positive value, else OMP_NUM_THREADS, else os.cpu_count()."""
    if int(nthreads) > 0:
        return int(nthreads)
    src = os.environ if env is None else env
    raw = src.get("OMP_NUM_THREADS", "").strip()
    if raw.isdigit() and int(raw) > 0:
        return int(raw)
    return max(int(os.cpu_count() or 1), 1)


def _after_fork_child() -> None:
    """Reset C runtime pinning and BLAS clamp state in child processes after fork()."""
    lib = getattr(ffi, "_LIB_GDFT", None)
    if lib is not None and hasattr(lib, "gdft_runtime_after_fork"):
        lib.gdft_runtime_after_fork()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_child)


class _TaggedArray(np.ndarray):
    """NumPy array subclass carrying attached energy and component metadata (PySCF ``tag_array`` compatible)."""

    def __array_finalize__(self, obj: Any) -> None:
        if obj is None:
            return
        for attr in ("ecoul", "exc", "vj", "vk", "vxc", "nelec", "focka", "fockb"):
            if hasattr(obj, attr):
                setattr(self, attr, getattr(obj, attr))


def _tag_array(arr: np.ndarray, **tags: Any) -> _TaggedArray:
    """Return a view of ``arr`` carrying attached attributes (PySCF ``lib.tag_array`` compatible)."""
    out = np.asarray(arr, dtype=np.float64).view(_TaggedArray)
    for key, val in tags.items():
        setattr(out, key, val)
    return out


def _fock_op_free(lib: Any, op_ptr: Any) -> None:
    """Release an opaque C11 ``gdft_fock_op`` handle."""
    if op_ptr and lib is not None:
        lib.gdft_fock_op_free(op_ptr)


class _SCFBase:
    """Shared mean-field interface for RHF, UHF, ROHF, RKS, UKS, and ROKS."""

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
        scf_grid_grad_min: float = 0.0,
        scf_grid_grad_rel: float = 0.0,
        scf_grid_de_min: float = 0.0,
        scf_grid_de_rel: float = 0.0,
        scf_grid_fine_reserve: int = 0,
        scf_grid_diis_keep: int = 0,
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
        stream_qqr_ext_fac: float = 0.0,
        stream_dtol_fac: float = 0.0,
        marij_cell_h: float = 0.0,
        marij_ovlp_max: float = 0.0,
        marij_mp_fac: float = 0.0,
        marij_ws: tuple[float, ...] | None = None,
        lin_dep_tol: float = 0.0,
        orth_tol: float = 0.0,
    ) -> None:
        """Initialize a mean-field driver for ``mol`` with optional solver overrides.

        Zero-valued overrides defer to centralized defaults in C11 ``gdft_job_init``.
        Two-grid promotion, incremental COSX-K, DF-K chunking and tiling, DFT grid-floor,
        coarse-grid, DF cache/packing/transformation, MP2 occupied-tile, CC block-size,
        and streaming Direct-RI-J / MARIJ parameters (``stream_qqr_ext_fac``, ``stream_dtol_fac``, ``marij_cell_h`` in bohr,
        ``marij_ovlp_max``, ``marij_mp_fac``, and 5-element ``marij_ws`` for l = 0..4)
        mirror the corresponding fields on ``gdft_job``.
        """
        if not isinstance(mol, Mole):
            raise GDFTValidationError(
                "mol must be a gdft.gto.Mole instance",
                code=ffi.GDFT_ERR_NULL,
                field="mol",
            )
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
        self.lin_dep_tol: float = float(lin_dep_tol)
        self.orth_tol: float = float(orth_tol)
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
        self.scf_grid_grad_min: float = float(scf_grid_grad_min)
        self.scf_grid_grad_rel: float = float(scf_grid_grad_rel)
        self.scf_grid_de_min: float = float(scf_grid_de_min)
        self.scf_grid_de_rel: float = float(scf_grid_de_rel)
        self.scf_grid_fine_reserve: int = int(scf_grid_fine_reserve)
        self.scf_grid_diis_keep: int = int(scf_grid_diis_keep)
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
        self.stream_qqr_ext_fac: float = float(stream_qqr_ext_fac)
        self.stream_dtol_fac: float = float(stream_dtol_fac)
        self.marij_cell_h: float = float(marij_cell_h)
        self.marij_ovlp_max: float = float(marij_ovlp_max)
        self.marij_mp_fac: float = float(marij_mp_fac)
        self.marij_ws: tuple[float, ...] | None = tuple(float(v) for v in marij_ws) if marij_ws is not None else None
        self.grid_level: int = 0
        self.with_df: bool = True
        self._c_scf_ran: bool = False
        self._fock_op_ptr: Any = None
        self._fock_op_ref: weakref.finalize | None = None
        self._fock_op_key: tuple[Any, ...] | None = None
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
        self._xc_cb: Any = None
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

    def _free_fock_op(self) -> None:
        ref = getattr(self, "_fock_op_ref", None)
        if ref is not None:
            ref()
            self._fock_op_ref = None
        self._fock_op_ptr = None
        self._fock_op_key = None

    def _ensure_fock_op(self, mol: Mole, *, df_mode: int | None = None) -> Any:
        """Return the persistent compiled C11 ``gdft_fock_op`` handle for ``mol`` and current config."""
        mol._ensure_built()
        eff_df = (1 if self.with_df else 0) if df_mode is None else int(df_mode)
        eff_grid = int(self.grids.level) if hasattr(self, "grids") and self.grids.level > 0 else int(self.grid_level)
        key = (
            mol.basis,
            mol.ecp,
            int(mol.charge),
            int(mol.spin),
            bool(mol.cart),
            mol.atom_charges().tobytes(),
            mol.atom_coords(unit="Bohr").tobytes(),
            int(self._method_code),
            self.xc,
            eff_grid,
            eff_df,
            self.auxbasis,
            self._cosx,
            _resolve_nthreads(self.nthreads),
            float(self.dfit_tol),
            float(self.dfit_metric_tol),
            float(self.cosx_screen_tol),
            float(self.xc_ao_cut),
            float(self.xc_dens_cut),
            float(self.grid_prune_tol),
            float(self.becke_cut),
        )
        if self._fock_op_ptr is not None and self._fock_op_key == key:
            return self._fock_op_ptr
        self._free_fock_op()
        spec, _k1 = mol._c_spec()
        scfg, _k2 = self._c_cfg()
        scfg.density_fit = eff_df
        lib = require_lib_gdft()
        op_ptr = ctypes.POINTER(ffi.gdft_fock_op)()
        rc = lib.gdft_fock_op_new(ctypes.byref(spec), ctypes.byref(scfg), ctypes.byref(op_ptr))
        if rc != ffi.GDFT_OK:
            check_rc(rc)
        self._fock_op_ptr = op_ptr
        self._fock_op_key = key
        self._fock_op_ref = weakref.finalize(self, _fock_op_free, lib, op_ptr)
        return op_ptr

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
        cfg.cosx = 0 if self._cosx is None else (1 if self._cosx else -1)
        cfg.rel = int(self.rel_model)
        cfg.disp = int(self.disp_model)
        cfg.disp_s6, cfg.disp_s8, cfg.disp_a1, cfg.disp_a2 = (float(x) for x in self.disp_params)
        cfg.solv_model = int(self.solv_model)
        cfg.solvent = solv_b
        if self.solv_model != ffi.GDFT_SOLV_NONE:
            from .g16 import solvents as _solvents

            sp = _solvents.find_solvent(self.solvent) if self.solvent else None
            if sp is None and self.solv_eps <= 0.0:
                sp = _solvents.find_solvent("water")
            cfg.solv_eps = float(self.solv_eps) if self.solv_eps >= 1.0 else (sp.eps if sp is not None else 0.0)
            cfg.solv_eps_inf = (
                float(self.solv_eps_inf)
                if self.solv_eps_inf >= 1.0
                else (sp.eps_inf if sp is not None else cfg.solv_eps)
            )
            if sp is not None:
                cfg.smd_aq = 1 if sp.is_water else 0
                cfg.smd_a = sp.alpha
                cfg.smd_b = sp.beta
                cfg.smd_g = sp.gamma
                cfg.smd_phi = sp.phi
                cfg.smd_psi = sp.psi
        else:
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
        if self.lin_dep_tol > 0.0 and hasattr(cfg, "lin_dep_tol"):
            cfg.lin_dep_tol = float(self.lin_dep_tol)
        if self.orth_tol > 0.0 and hasattr(cfg, "orth_tol"):
            cfg.orth_tol = float(self.orth_tol)
        return cfg, keep

    @property
    def scf_vshift(self) -> float:
        """Virtual orbital level shift in Hartree (alias for ``level_shift``)."""
        return float(self.level_shift)

    @scf_vshift.setter
    def scf_vshift(self, value: float) -> None:
        """Set the SCF level shift in Hartree."""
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
        if self._cosx is not None:
            job.cosx = 1 if self._cosx else -1
        if self.cosx_screen_tol > 0.0:
            job.cosx_screen_tol = float(self.cosx_screen_tol)
        if self.becke_cut > 0.0:
            job.becke_cut = float(self.becke_cut)
        if self.lin_dep_tol > 0.0 and hasattr(job, "lin_dep_tol"):
            job.lin_dep_tol = float(self.lin_dep_tol)
        if self.orth_tol > 0.0 and hasattr(job, "orth_tol"):
            job.orth_tol = float(self.orth_tol)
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
            self._xc_cb is None
            and self._method_code
            in (
                ffi.GDFT_METHOD_RKS,
                ffi.GDFT_METHOD_UKS,
                ffi.GDFT_METHOD_ROKS,
            )
            and not require_lib_gdft().gdft_func_exists(c_str(self.xc))
        ):
            raise GDFTValidationError(
                f"unknown xc functional '{self.xc}'",
                code=ffi.GDFT_ERR_FUNC,
                field="xc",
            )
        from .g16 import solvents as _solvents

        if self.solv_model != ffi.GDFT_SOLV_NONE and self.solvent and not _solvents.solvent_exists(self.solvent):
            raise GDFTValidationError(
                f"unknown solvent '{self.solvent}'",
                code=ffi.GDFT_ERR_SOLVENT,
                field="solvent",
            )

    def _clone_cfg(self) -> _SCFBase:
        out = copy.copy(self)
        out._c_res = None
        out._fock_op_ptr = None
        out._fock_op_ref = None
        out._fock_op_key = None
        out.converged = False
        return out

    # PySCF-style fluent modifiers
    @property
    def with_cosx(self) -> bool:
        """Return whether RIJCOSX semi-numerical exact exchange is enabled."""
        return bool(self._cosx)

    def COSX(self, enabled: bool = True) -> _SCFBase:
        """Enable or disable COSX seminumerical exchange on a cloned mean-field object."""
        out = self._clone_cfg()
        out._cosx = bool(enabled)
        return out

    cosx = COSX

    def density_fit(
        self,
        auxbasis: str | None = None,
        with_df: Any = None,
        only_dfj: bool = False,
    ) -> _SCFBase:
        """Enable density fitting (RI) with an optional auxiliary basis set."""
        out = self._clone_cfg()
        out.with_df = True if with_df is None else bool(with_df)
        out.auxbasis = auxbasis
        out._only_dfj = bool(only_dfj)
        return out

    def newton(self) -> _SCFBase:
        """Enable second-order (Newton-Raphson) SCF orbital optimization."""
        out = self._clone_cfg()
        out.qc = True
        return out

    def x2c(self) -> _SCFBase:
        """Enable spin-free one-component X2C scalar relativistic Hamiltonian."""
        out = self._clone_cfg()
        out.rel_model = ffi.GDFT_REL_X2C
        return out

    sfx2c1e = x2c

    def dkh2(self) -> _SCFBase:
        """Enable second-order Douglas-Kroll-Hess scalar relativistic Hamiltonian."""
        out = self._clone_cfg()
        out.rel_model = ffi.GDFT_REL_DKH2
        return out

    def PCM(
        self,
        solvent_obj: Any = None,
        dm: Any = None,
        solvent: str = "water",
        method: str = "iefpcm",
        eps: float = 0.0,
        **kwargs: Any,
    ) -> _SCFBase:
        """Attach a polarizable continuum solvation model (IEFPCM, CPCM, SMD, or ddCOSMO)."""
        del dm, kwargs
        if isinstance(solvent_obj, str):
            solvent = solvent_obj
            solvent_obj = None
        if solvent_obj is not None:
            if hasattr(solvent_obj, "solvent") and solvent_obj.solvent is not None:
                solvent = str(solvent_obj.solvent)
            if hasattr(solvent_obj, "eps") and eps == 0.0:
                eps = float(solvent_obj.eps)
            if hasattr(solvent_obj, "method") and solvent_obj.method:
                method = str(solvent_obj.method)
        out = self._clone_cfg()
        m = method.strip().lower()
        if m in ("iefpcm", "pcm", "ief-pcm"):
            out.solv_model = ffi.GDFT_SOLV_IEFPCM
        elif m in ("cpcm", "c-pcm", "cosmo"):
            out.solv_model = ffi.GDFT_SOLV_CPCM
        elif m == "ddcosmo":
            out.solv_model = ffi.GDFT_SOLV_DDCOSMO
        elif m == "smd":
            out.solv_model = ffi.GDFT_SOLV_SMD
        else:
            raise GDFTValidationError(
                f"unknown PCM method '{method}'",
                code=ffi.GDFT_ERR_SOLVENT,
                field="method",
            )
        out.solvent = solvent
        out.solv_eps = float(eps)
        return out

    def DDCOSMO(
        self,
        solvent_obj: Any = None,
        dm: Any = None,
        solvent: str = "water",
        eps: float = 0.0,
        **kwargs: Any,
    ) -> _SCFBase:
        """Attach a domain-decomposition COSMO (ddCOSMO) continuum solvation model."""
        return self.PCM(solvent_obj=solvent_obj, dm=dm, solvent=solvent, method="ddcosmo", eps=eps, **kwargs)

    ddCOSMO = DDCOSMO

    def CPCM(
        self,
        solvent_obj: Any = None,
        dm: Any = None,
        solvent: str = "water",
        eps: float = 0.0,
        **kwargs: Any,
    ) -> _SCFBase:
        """Attach a conductor-like polarizable continuum model (CPCM)."""
        return self.PCM(solvent_obj=solvent_obj, dm=dm, solvent=solvent, method="cpcm", eps=eps, **kwargs)

    def SMD(
        self,
        solvent_obj: Any = None,
        dm: Any = None,
        solvent: str = "water",
        eps: float = 0.0,
        **kwargs: Any,
    ) -> _SCFBase:
        """Attach the universal SMD continuum solvent model."""
        return self.PCM(solvent_obj=solvent_obj, dm=dm, solvent=solvent, method="smd", eps=eps, **kwargs)

    def dispersion(self, model: str = "d3bj") -> _SCFBase:
        """Enable empirical dispersion correction (e.g. ``"d3bj"``, ``"d3"``, ``"d4"``)."""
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
                f"unknown dispersion model '{model}'",
                code=ffi.GDFT_ERR_METHOD_COMPAT,
                field="disp",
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
        if self._xc_cb is not None:
            from .dft import _run_xc_cb_scf

            self.validate()
            e_tot = _run_xc_cb_scf(self)
            self._c_scf_ran = True
            return e_tot
        self.validate()
        spec, _k1 = self.mol._c_spec()
        cfg, _k2 = self._c_cfg()
        guess_ckpt: ffi.gdft_ckpt | None = None
        _dm0_keep: list[np.ndarray] = []
        if guess is not None and guess._c_res is not None:
            guess_ptr: Any = ctypes.byref(guess._c_res.ckpt)
        elif dm0 is not None and not isinstance(dm0, _SCFBase):
            d0 = np.asarray(dm0, dtype=np.float64)
            nao = int(self.mol.nao)
            guess_ckpt = ffi.gdft_ckpt()
            guess_ckpt.nao = nao
            if d0.ndim == 3 and d0.shape == (2, nao, nao):
                dtot = np.ascontiguousarray(d0[0] + d0[1], dtype=np.float64)
                dspin = np.ascontiguousarray(d0[0] - d0[1], dtype=np.float64)
                _dm0_keep.extend([dtot, dspin])
                guess_ckpt.dens = dtot.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
                guess_ckpt.spin_dens = dspin.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            elif d0.ndim == 2 and d0.shape == (nao, nao):
                dtot = np.ascontiguousarray(d0, dtype=np.float64)
                _dm0_keep.append(dtot)
                guess_ckpt.dens = dtot.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            else:
                raise GDFTValidationError(
                    f"dm0 shape {d0.shape} does not match ({nao}, {nao}) or (2, {nao}, {nao})",
                    code=ffi.GDFT_ERR_PARAM,
                    field="dm0",
                )
            guess_ptr = ctypes.byref(guess_ckpt)
        else:
            guess_ptr = None
        c_res = ffi.gdft_mf_res()
        diag = ffi.gdft_diag()
        rc = require_lib_gdft().gdft_exec_scf(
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
        self._c_scf_ran = True
        return self.e_tot

    scf = kernel

    def run(self, *args: Any, **kwargs: Any) -> _SCFBase:
        """Execute the SCF kernel and return ``self``."""
        self.kernel(*args, **kwargs)
        return self

    def get_occ(self, mo_energy: Any = None, mo_coeff: Any = None) -> np.ndarray:
        """Assign orbital occupation numbers matching PySCF conventions.

        Returns a 1D array of ``2.0``/``0.0`` for restricted calculations, a 2D array
        ``(2, nmo)`` of ``1.0``/``0.0`` for unrestricted calculations, and a 1D array of
        ``2.0``/``1.0``/``0.0`` for restricted open-shell (ROHF/ROKS) calculations.
        """
        del mo_coeff
        if mo_energy is None:
            if self.mo_energy is None:
                raise GDFTValidationError("SCF has not been run yet", code=ffi.GDFT_ERR_STATE, field="mf")
            mo_energy = self.mo_energy
        e = np.asarray(mo_energy, dtype=np.float64)
        if self._method_code in (ffi.GDFT_METHOD_UHF, ffi.GDFT_METHOD_UKS) or (
            e.ndim == 2 and self._method_code not in (ffi.GDFT_METHOD_ROHF, ffi.GDFT_METHOD_ROKS)
        ):
            n_a, n_b = self.mol.nelec
            nmo = int(e.shape[1])
            if n_a > nmo or n_b > nmo:
                raise GDFTValidationError(
                    f"nelec ({n_a}, {n_b}) exceeds nmo ({nmo})", code=ffi.GDFT_ERR_PARAM, field="mo_energy"
                )
            occ = np.zeros_like(e, dtype=np.float64)
            idx_a = np.argsort(np.round(e[0], 9), kind="stable")
            idx_b = np.argsort(np.round(e[1], 9), kind="stable")
            occ[0, idx_a[:n_a]] = 1.0
            occ[1, idx_b[:n_b]] = 1.0
            return occ
        if self._method_code in (ffi.GDFT_METHOD_ROHF, ffi.GDFT_METHOD_ROKS):
            if getattr(mo_energy, "mo_ea", None) is not None and getattr(mo_energy, "mo_eb", None) is not None:
                e_a = np.asarray(mo_energy.mo_ea, dtype=np.float64)
                e_b = np.asarray(mo_energy.mo_eb, dtype=np.float64)
            elif e.ndim == 2:
                e_a, e_b = e[0], e[1]
            else:
                e_a = e_b = e
            n_a, n_b = self.mol.nelec
            ncore = min(n_a, n_b)
            nopen = abs(n_a - n_b)
            nmo = int(e_a.size)
            if ncore + nopen > nmo:
                raise GDFTValidationError(
                    f"nelec ({n_a}, {n_b}) exceeds nmo ({nmo})", code=ffi.GDFT_ERR_PARAM, field="mo_energy"
                )
            occ = np.zeros(nmo, dtype=np.float64)
            e_core_src = e_b if n_a >= n_b else e_a
            e_open_src = e_a if n_a >= n_b else e_b
            idx_core = np.argsort(np.round(e_core_src, 9), kind="stable")
            core_idx = idx_core[:ncore]
            occ[core_idx] = 2.0
            rem = np.ones(nmo, dtype=np.bool_)
            rem[core_idx] = False
            rem_pos = np.flatnonzero(rem)
            idx_open = rem_pos[np.argsort(np.round(e_open_src[rem_pos], 9), kind="stable")]
            occ[idx_open[:nopen]] = 1.0
            return occ
        nocc = self.mol.nelectron // 2
        nmo = int(e.size)
        if nocc > nmo:
            raise GDFTValidationError(f"nocc ({nocc}) exceeds nmo ({nmo})", code=ffi.GDFT_ERR_PARAM, field="mo_energy")
        occ = np.zeros(nmo, dtype=np.float64)
        idx = np.argsort(np.round(e, 9), kind="stable")
        occ[idx[:nocc]] = 2.0
        return occ

    def get_grad(self, mo_coeff: Any, mo_occ: Any, fock: Any = None) -> np.ndarray:
        r"""Compute electronic orbital gradient in the MO basis matching PySCF ``get_grad``.

        Evaluates :math:`2 C_{\mathrm{vir}}^{\mathsf{T}} F C_{\mathrm{occ}}` (flattened) for
        restricted methods, stacked :math:`(\alpha, \beta)` virtual-occupied Fock blocks for
        unrestricted methods, and the unique ``[co + cv + ov]`` Fock elements for ROHF/ROKS.
        """
        f_ao = np.asarray(
            self.get_fock(dm=self.make_rdm1(mo_coeff, mo_occ)) if fock is None else fock, dtype=np.float64
        )
        c = np.asarray(mo_coeff, dtype=np.float64)
        o = np.asarray(mo_occ, dtype=np.float64)
        from ._intor import get_blas_ptr

        lib = require_lib_gdft()
        bl_ptr = ctypes.cast(get_blas_ptr(self.mol), ctypes.POINTER(ffi.gdft_blas))
        dbl_p = ctypes.POINTER(ctypes.c_double)

        def _orb_grad_c11(
            c_occ: np.ndarray, c_virt: np.ndarray, f_mat: np.ndarray, *, half: bool = False
        ) -> np.ndarray:
            co = np.ascontiguousarray(c_occ, dtype=np.float64)
            cv = np.ascontiguousarray(c_virt, dtype=np.float64)
            fm = np.ascontiguousarray(f_mat, dtype=np.float64)
            nao_i = int(fm.shape[0])
            nocc_i = int(co.shape[1])
            nvirt_i = int(cv.shape[1])
            out = np.empty((nvirt_i, nocc_i), dtype=np.float64)
            if nocc_i == 0 or nvirt_i == 0:
                return out
            rc = lib.gdft_scf_orb_grad(
                nao_i,
                nocc_i,
                nvirt_i,
                co.ctypes.data_as(dbl_p),
                cv.ctypes.data_as(dbl_p),
                fm.ctypes.data_as(dbl_p),
                bl_ptr,
                out.ctypes.data_as(dbl_p),
            )
            if rc != 0:
                check_rc(rc)
            if half:
                out *= 0.5
            return out

        if self._method_code in (ffi.GDFT_METHOD_ROHF, ffi.GDFT_METHOD_ROKS):
            c_mat = c[0] if c.ndim == 3 else c
            o_vec = o[0] + o[1] if o.ndim == 2 else o
            occ_a = o_vec > 0
            occ_b = o_vec == 2
            vir_a = ~occ_a
            vir_b = ~occ_b
            uniq_a = vir_a[:, None] & occ_a[None, :]
            uniq_b = vir_b[:, None] & occ_b[None, :]
            if getattr(fock, "focka", None) is not None and getattr(fock, "fockb", None) is not None:
                fa = np.asarray(fock.focka, dtype=np.float64)
                fb = np.asarray(fock.fockb, dtype=np.float64)
            elif f_ao.ndim == 3:
                fa, fb = f_ao[0], f_ao[1]
            else:
                fa = fb = f_ao
            fa_mo = _orb_grad_c11(c_mat, c_mat, fa, half=True)
            fb_mo = _orb_grad_c11(c_mat, c_mat, fb, half=True)
            g = np.zeros_like(fa_mo)
            g[uniq_a] = fa_mo[uniq_a]
            g[uniq_b] += fb_mo[uniq_b]
            return g[uniq_a | uniq_b]
        if c.ndim == 3 or self._method_code in (ffi.GDFT_METHOD_UHF, ffi.GDFT_METHOD_UKS):
            occ_a = o[0] > 0
            occ_b = o[1] > 0
            vir_a = ~occ_a
            vir_b = ~occ_b
            fa = f_ao[0] if f_ao.ndim == 3 else f_ao
            fb = f_ao[1] if f_ao.ndim == 3 else f_ao
            ga = _orb_grad_c11(c[0][:, occ_a], c[0][:, vir_a], fa, half=True)
            gb = _orb_grad_c11(c[1][:, occ_b], c[1][:, vir_b], fb, half=True)
            return np.hstack((ga.ravel(), gb.ravel()))
        occ_idx = o > 0
        vir_idx = ~occ_idx
        g = _orb_grad_c11(c[:, occ_idx], c[:, vir_idx], f_ao, half=False)
        return g.ravel()

    def make_rdm1(self, mo_coeff: Any = None, mo_occ: Any = None) -> np.ndarray:
        """Build the one-particle AO density matrix from MO coefficients and occupations."""
        if mo_coeff is not None or mo_occ is not None:
            c_src = self.mo_coeff if mo_coeff is None else mo_coeff
            o_src = self.mo_occ if mo_occ is None else mo_occ
            if c_src is None or o_src is None:
                raise GDFTValidationError("SCF has not been run yet", code=ffi.GDFT_ERR_STATE, field="mf")
            c = np.asarray(c_src, dtype=np.float64)
            o = np.asarray(o_src, dtype=np.float64)
            lib = require_lib_gdft()
            bl = lib.gdft_default_blas()
            dbl_p = ctypes.POINTER(ctypes.c_double)
            i64_p = ctypes.POINTER(ctypes.c_int64)

            def _dens_c11(c_mat: np.ndarray, occ_vec: np.ndarray) -> np.ndarray:
                c_c = np.ascontiguousarray(c_mat, dtype=np.float64)
                nao_i, nmo_i = int(c_c.shape[0]), int(c_c.shape[1])
                dens = np.zeros((nao_i, nao_i), dtype=np.float64)
                pos_idx = np.flatnonzero(occ_vec > 0.0).astype(np.int64)
                if pos_idx.size > 0:
                    wts = np.ascontiguousarray(np.sqrt(occ_vec[pos_idx]), dtype=np.float64)
                    fac = np.empty((nao_i, int(pos_idx.size)), dtype=np.float64)
                    lib.gdft_scf_dens_d(
                        bl,
                        nao_i,
                        nmo_i,
                        int(pos_idx.size),
                        c_c.ctypes.data_as(dbl_p),
                        pos_idx.ctypes.data_as(i64_p),
                        wts.ctypes.data_as(dbl_p),
                        fac.ctypes.data_as(dbl_p),
                        dens.ctypes.data_as(dbl_p),
                    )
                neg_idx = np.flatnonzero(occ_vec < 0.0).astype(np.int64)
                if neg_idx.size > 0:
                    wts_n = np.ascontiguousarray(np.sqrt(-occ_vec[neg_idx]), dtype=np.float64)
                    fac_n = np.empty((nao_i, int(neg_idx.size)), dtype=np.float64)
                    dens_n = np.zeros((nao_i, nao_i), dtype=np.float64)
                    lib.gdft_scf_dens_d(
                        bl,
                        nao_i,
                        nmo_i,
                        int(neg_idx.size),
                        c_c.ctypes.data_as(dbl_p),
                        neg_idx.ctypes.data_as(i64_p),
                        wts_n.ctypes.data_as(dbl_p),
                        fac_n.ctypes.data_as(dbl_p),
                        dens_n.ctypes.data_as(dbl_p),
                    )
                    dens -= dens_n
                return dens

            if c.ndim == 3:
                return np.stack([_dens_c11(c[s], o[s]) for s in range(c.shape[0])], axis=0)
            return _dens_c11(c, o)
        if self._dm is None:
            raise GDFTValidationError("SCF has not been run yet", code=ffi.GDFT_ERR_STATE, field="mf")
        return self._dm.copy()

    def make_rdm2(
        self,
        mo_coeff: Any = None,
        mo_occ: Any = None,
        **kwargs: Any,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray, np.ndarray]:
        r"""Build the Hartree-Fock two-particle AO density matrix matching PySCF ``make_rdm2``.

        For restricted (and ROHF) wavefunctions returns :math:`\Gamma_{ijkl} = D_{ij} D_{kl} - \frac{1}{2} D_{il} D_{kj}`
        as a 4D array of shape ``(nao, nao, nao, nao)``. For unrestricted wavefunctions returns
        the tuple ``(dm2aa, dm2ab, dm2bb)``.
        """
        del kwargs
        dm1 = self.make_rdm1(mo_coeff=mo_coeff, mo_occ=mo_occ)
        lib = require_lib_gdft()
        dbl_p = ctypes.POINTER(ctypes.c_double)
        nthreads = _resolve_nthreads(self.nthreads)
        if dm1.ndim == 3 and self._method_code in (ffi.GDFT_METHOD_UHF, ffi.GDFT_METHOD_UKS):
            dm1a = np.ascontiguousarray(dm1[0], dtype=np.float64)
            dm1b = np.ascontiguousarray(dm1[1], dtype=np.float64)
            nao = int(dm1a.shape[0])
            dm2aa = np.empty((nao, nao, nao, nao), dtype=np.float64)
            dm2ab = np.empty((nao, nao, nao, nao), dtype=np.float64)
            dm2bb = np.empty((nao, nao, nao, nao), dtype=np.float64)
            rc = lib.gdft_scf_rdm2_uhf(
                nao,
                dm1a.ctypes.data_as(dbl_p),
                dm1b.ctypes.data_as(dbl_p),
                dm2aa.ctypes.data_as(dbl_p),
                dm2ab.ctypes.data_as(dbl_p),
                dm2bb.ctypes.data_as(dbl_p),
                nthreads,
            )
            if rc != 0:
                check_rc(rc)
            return dm2aa, dm2ab, dm2bb
        if dm1.ndim == 3:
            dm1 = dm1[0] + dm1[1]
        dm1_c = np.ascontiguousarray(dm1, dtype=np.float64)
        nao = int(dm1_c.shape[0])
        dm2 = np.empty((nao, nao, nao, nao), dtype=np.float64)
        rc = lib.gdft_scf_rdm2_rhf(
            nao,
            dm1_c.ctypes.data_as(dbl_p),
            dm2.ctypes.data_as(dbl_p),
            nthreads,
        )
        if rc != 0:
            check_rc(rc)
        return dm2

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
        omega: float | None = None,
        _df_mode: int | None = None,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        r"""Compute AO-basis Coulomb (:math:`J`) and/or Hartree-Fock exchange (:math:`K`) matrices via persistent C11 ``gdft_fock_op``.

        Matches the density-fitting / RIJCOSX / 4-center ERI configuration of :meth:`run`, supporting
        both symmetric (``hermi=1``) and general non-symmetric (``hermi=0``) single ``(nao, nao)`` or
        batched ``(ndm, nao, nao)`` density matrices and optional range-separation ``omega`` (in inverse bohr).

        Args:
            mol: Optional :class:`Mole` instance; defaults to ``self.mol``.
            dm: Density matrix of shape ``(nao, nao)`` or ``(ndm, nao, nao)``; defaults to ``self.make_rdm1()``.
            hermi: ``1`` for symmetric density matrices, ``0`` for general non-symmetric densities.
            with_j: Compute Coulomb matrix :math:`J` when ``True``.
            with_k: Compute exchange matrix :math:`K` when ``True``.
            omega: Optional range-separation parameter :math:`\omega` in inverse bohr (``None`` or ``0.0`` for full :math:`1/r_{12}`).

        Returns:
            Tuple ``(vj, vk)`` in Hartree with the same shape as ``dm`` (or ``None`` for omitted terms).
        """
        del hermi
        m = mol or self.mol
        d = np.ascontiguousarray(self.make_rdm1() if dm is None else dm, dtype=np.float64)
        nao = int(m.nao)
        if d.ndim == 2:
            if d.shape != (nao, nao):
                raise GDFTValidationError(
                    f"dm shape {d.shape} does not match ({nao}, {nao})", code=ffi.GDFT_ERR_PARAM, field="dm"
                )
            ndm = 1
            d_batch = d.reshape(1, nao, nao)
        elif d.ndim == 3:
            if d.shape[1:] != (nao, nao) or d.shape[0] <= 0:
                raise GDFTValidationError(
                    f"dm shape {d.shape} does not match (ndm, {nao}, {nao})", code=ffi.GDFT_ERR_PARAM, field="dm"
                )
            ndm = int(d.shape[0])
            d_batch = d
        else:
            raise GDFTValidationError("dm must have 2 or 3 dimensions", code=ffi.GDFT_ERR_PARAM, field="dm")

        if not with_j and not with_k:
            return None, None
        flags = (ffi.GDFT_JK_J if with_j else 0) | (ffi.GDFT_JK_K if with_k else 0)
        vj_buf = np.zeros((ndm, nao, nao), dtype=np.float64) if with_j else None
        vk_buf = np.zeros((ndm, nao, nao), dtype=np.float64) if with_k else None
        op_ptr = self._ensure_fock_op(m, df_mode=_df_mode)
        lib = require_lib_gdft()
        dbl_p = ctypes.POINTER(ctypes.c_double)
        vj_ptr = vj_buf.ctypes.data_as(dbl_p) if vj_buf is not None else None
        vk_ptr = vk_buf.ctypes.data_as(dbl_p) if vk_buf is not None else None
        w_val = 0.0 if omega is None else float(omega)
        if w_val != 0.0:
            rc = lib.gdft_fock_op_jk_omega(op_ptr, d_batch.ctypes.data_as(dbl_p), ndm, flags, w_val, vj_ptr, vk_ptr)
        else:
            rc = lib.gdft_fock_op_jk(op_ptr, d_batch.ctypes.data_as(dbl_p), ndm, flags, vj_ptr, vk_ptr)
        if rc != ffi.GDFT_OK:
            check_rc(rc)
        if d.ndim == 2:
            return (vj_buf[0] if vj_buf is not None else None), (vk_buf[0] if vk_buf is not None else None)
        return vj_buf, vk_buf

    def get_j(
        self,
        mol: Mole | None = None,
        dm: Any = None,
        hermi: int = 1,
        omega: float | None = None,
    ) -> np.ndarray:
        r"""Compute AO-basis Coulomb matrix :math:`J` in Hartree via compiled C11 ``gdft_exec_jk``."""
        vj, _ = self.get_jk(mol=mol, dm=dm, hermi=hermi, with_j=True, with_k=False, omega=omega)
        assert vj is not None
        return vj

    def get_k(
        self,
        mol: Mole | None = None,
        dm: Any = None,
        hermi: int = 1,
        omega: float | None = None,
    ) -> np.ndarray:
        r"""Compute AO-basis Hartree-Fock exchange matrix :math:`K` in Hartree via compiled C11 ``gdft_exec_jk``."""
        _, vk = self.get_jk(mol=mol, dm=dm, hermi=hermi, with_j=False, with_k=True, omega=omega)
        assert vk is not None
        return vk

    def get_veff(
        self,
        mol: Mole | None = None,
        dm: Any = None,
        dm_last: Any = 0,
        vhf_last: Any = 0,
        hermi: int = 1,
    ) -> _TaggedArray:
        r"""Compute effective potential matrix :math:`V_{\mathrm{eff}}` in AO basis via compiled C11 ``gdft_fock_op_veff``.

        Returns a PySCF-compatible tagged ``ndarray`` carrying ``.ecoul``, ``.exc``, ``.vj``,
        ``.vk``, and ``.nelec`` attributes in atomic units (Hartree).
        """
        del dm_last, vhf_last, hermi
        m = mol or self.mol
        d = np.ascontiguousarray(self.make_rdm1() if dm is None else dm, dtype=np.float64)
        nao = int(m.nao)
        if d.ndim == 2:
            if d.shape != (nao, nao):
                raise GDFTValidationError(
                    f"dm shape {d.shape} does not match ({nao}, {nao})", code=ffi.GDFT_ERR_PARAM, field="dm"
                )
            ndm = 1
            d_batch = d.reshape(1, nao, nao)
        elif d.ndim == 3 and d.shape == (2, nao, nao):
            ndm = 2
            d_batch = d
        else:
            raise GDFTValidationError(
                f"dm shape {d.shape} does not match ({nao}, {nao}) or (2, {nao}, {nao})",
                code=ffi.GDFT_ERR_PARAM,
                field="dm",
            )
        op_ptr = self._ensure_fock_op(m)
        lib = require_lib_gdft()
        dbl_p = ctypes.POINTER(ctypes.c_double)
        veff_buf = np.zeros((ndm, nao, nao), dtype=np.float64)
        vj_buf = np.zeros((ndm, nao, nao), dtype=np.float64)
        vk_buf = np.zeros((ndm, nao, nao), dtype=np.float64)
        ecoul_c = ctypes.c_double(0.0)
        exc_c = ctypes.c_double(0.0)
        nelec_c = ctypes.c_double(0.0)
        rc = lib.gdft_fock_op_veff(
            op_ptr,
            d_batch.ctypes.data_as(dbl_p),
            ndm,
            veff_buf.ctypes.data_as(dbl_p),
            vj_buf.ctypes.data_as(dbl_p),
            vk_buf.ctypes.data_as(dbl_p),
            None,
            ctypes.byref(ecoul_c),
            ctypes.byref(exc_c),
            ctypes.byref(nelec_c),
        )
        if rc != ffi.GDFT_OK:
            check_rc(rc)
        veff_out = veff_buf[0] if d.ndim == 2 else veff_buf
        vj_out = vj_buf[0] if d.ndim == 2 else vj_buf
        vk_out = vk_buf[0] if d.ndim == 2 else vk_buf
        return _tag_array(
            veff_out,
            ecoul=float(ecoul_c.value),
            exc=float(exc_c.value),
            vj=vj_out,
            vk=vk_out,
            nelec=float(nelec_c.value),
        )

    def get_fock(
        self,
        h1e: Any = None,
        s1e: Any = None,
        vhf: Any = None,
        dm: Any = None,
        cycle: int = -1,
        diis: Any = None,
        diis_start_cycle: int | None = None,
        level_shift_factor: float | None = None,
        damp_factor: float | None = None,
        fock_last: Any = None,
    ) -> np.ndarray:
        r"""Return Fock matrix in AO basis satisfying :math:`F C = S C \operatorname{diag}(\varepsilon)`."""
        del diis, diis_start_cycle
        if h1e is not None and vhf is not None:
            h_arr = np.asarray(h1e, dtype=np.float64)
            v_arr = np.asarray(vhf, dtype=np.float64)
            fock = (
                np.stack([h_arr + v_arr[0], h_arr + v_arr[1]], axis=0)
                if v_arr.ndim == 3 and h_arr.ndim == 2
                else h_arr + v_arr
            )
        elif (
            h1e is None
            and vhf is None
            and dm is None
            and self.converged
            and self.mo_coeff is not None
            and self.mo_energy is not None
        ):
            ovlp = np.asarray(s1e, dtype=np.float64) if s1e is not None else self.get_ovlp()
            if self.mo_coeff.ndim == 3:
                fa = ovlp @ ((self.mo_coeff[0] * self.mo_energy[0]) @ self.mo_coeff[0].T) @ ovlp
                fb = ovlp @ ((self.mo_coeff[1] * self.mo_energy[1]) @ self.mo_coeff[1].T) @ ovlp
                fock = np.stack([0.5 * (fa + fa.T), 0.5 * (fb + fb.T)], axis=0)
            else:
                f = ovlp @ ((self.mo_coeff * self.mo_energy) @ self.mo_coeff.T) @ ovlp
                fock = 0.5 * (f + f.T)
        else:
            h_mat = np.asarray(h1e, dtype=np.float64) if h1e is not None else self.get_hcore()
            v_mat = np.asarray(vhf, dtype=np.float64) if vhf is not None else self.get_veff(dm=dm)
            fock = (
                np.stack([h_mat + v_mat[0], h_mat + v_mat[1]], axis=0)
                if v_mat.ndim == 3 and h_mat.ndim == 2
                else h_mat + v_mat
            )
        if damp_factor is not None and fock_last is not None and cycle >= 0:
            d_fac = float(damp_factor)
            fock = (1.0 - d_fac) * fock + d_fac * np.asarray(fock_last, dtype=np.float64)
        if level_shift_factor is not None and float(level_shift_factor) != 0.0 and dm is not None:
            ovlp = np.asarray(s1e, dtype=np.float64) if s1e is not None else self.get_ovlp()
            dm_arr = np.asarray(dm, dtype=np.float64)
            shift = float(level_shift_factor)
            if fock.ndim == 3 and dm_arr.ndim == 3:
                fock = np.stack(
                    [fock[s] + shift * (ovlp - ovlp @ dm_arr[s] @ ovlp) for s in range(fock.shape[0])],
                    axis=0,
                )
            else:
                fock = fock + shift * (ovlp - 0.5 * ovlp @ dm_arr @ ovlp)
        return fock

    @property
    def H_core(self) -> np.ndarray:
        r"""Zero-copy contiguous float64 view of the core Hamiltonian :math:`H_{\mathrm{core}} = T + V_{\mathrm{nuc}}`."""
        return np.ascontiguousarray(self.get_hcore(), dtype=np.float64)

    @property
    def S(self) -> np.ndarray:
        """Zero-copy contiguous float64 view of the AO overlap matrix S."""
        return np.ascontiguousarray(self.get_ovlp(), dtype=np.float64)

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
        return self.mol.ao_values(self.grid_coords, deriv=d)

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
            else (
                "H_core",
                "S",
                "dm",
                "mo_coeff",
                "mo_energy",
                "grid_coords",
                "grid_weights",
                "ao_values",
            )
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
                    raise GDFTValidationError(
                        "SCF has not been run yet",
                        code=ffi.GDFT_ERR_STATE,
                        field="mo_coeff",
                    )
                arr = np.ascontiguousarray(self.mo_coeff, dtype=np.float64).view()
            elif name == "mo_energy":
                if self.mo_energy is None:
                    raise GDFTValidationError(
                        "SCF has not been run yet",
                        code=ffi.GDFT_ERR_STATE,
                        field="mo_energy",
                    )
                arr = np.ascontiguousarray(self.mo_energy, dtype=np.float64).view()
            elif name == "grid_coords":
                arr = self.grid_coords
            elif name == "grid_weights":
                arr = self.grid_weights
            elif name == "ao_values":
                arr = self.ao_values(deriv=0)
            else:
                raise GDFTValidationError(
                    f"unknown tensor name '{name}'",
                    code=ffi.GDFT_ERR_PARAM,
                    field="names",
                )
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
        nthreads: int = 0,
    ) -> np.ndarray:
        """Exact implicit-differentiation / Hellmann-Feynman / CPHF nuclear VJP dL/dR (natm, 3)."""
        if self._xc_cb is not None:
            if dL_dD is not None:
                raise GDFTValidationError(
                    "CPHF density response dL_dD is not supported for Python XC callbacks (only dL_dE)",
                    code=ffi.GDFT_ERR_METHOD_COMPAT,
                    field="dL_dD",
                )
            grad = self.nuc_grad_method().kernel()
            return float(dL_dE) * grad
        from .ad import scf_vjp

        nth = _resolve_nthreads(nthreads if int(nthreads) > 0 else self.nthreads)
        return scf_vjp(self, dL_dE=float(dL_dE), dL_dD=dL_dD, nthreads=nth)

    def cphf_response(
        self,
        dL_dD: np.ndarray,
        *,
        dL_dE: float = 0.0,
        nthreads: int = 0,
    ) -> np.ndarray:
        r"""Exact CPHF adjoint response :math:`\mathrm{Tr}(\partial L / \partial D \cdot \mathrm{d}D / \mathrm{d}\mathbf{R})` (+ optional :math:`(\partial L / \partial E)\,(\mathrm{d}E / \mathrm{d}\mathbf{R})`) in :math:`\mathrm{Hartree}/\mathrm{bohr}`."""
        return self.vjp(dL_dE=float(dL_dE), dL_dD=dL_dD, nthreads=int(nthreads))

    def as_ase_calculator(self, **kwargs: Any) -> Any:
        """Create an ASE GDFTCalculator pre-configured from this mean-field object."""
        from .calculator import GDFTCalculator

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
        """Return the nuclear repulsion energy in Hartree."""
        return self.mol.energy_nuc()

    def energy_elec(self, dm: Any = None, h1e: Any = None, vhf: Any = None) -> tuple[float, float]:
        """Return ``(e_elec, e_coul)`` in Hartree matching PySCF ``energy_elec``."""
        lib = require_lib_gdft()
        dbl_p = ctypes.POINTER(ctypes.c_double)
        null_p = ctypes.cast(0, dbl_p)
        e1_c = ctypes.c_double(0.0)
        e2_c = ctypes.c_double(0.0)
        if dm is None and h1e is None and vhf is None and self.converged and self._dm is not None:
            h_mat = np.ascontiguousarray(self.get_hcore(), dtype=np.float64)
            d_arr = self._dm
            nao = int(h_mat.shape[0])
            if d_arr.ndim == 3:
                da = np.ascontiguousarray(d_arr[0], dtype=np.float64)
                db = np.ascontiguousarray(d_arr[1], dtype=np.float64)
                rc = lib.gdft_scf_energy_elec(
                    nao,
                    1,
                    da.ctypes.data_as(dbl_p),
                    db.ctypes.data_as(dbl_p),
                    h_mat.ctypes.data_as(dbl_p),
                    null_p,
                    null_p,
                    ctypes.byref(e1_c),
                    ctypes.byref(e2_c),
                )
            else:
                da = np.ascontiguousarray(d_arr, dtype=np.float64)
                rc = lib.gdft_scf_energy_elec(
                    nao,
                    0,
                    da.ctypes.data_as(dbl_p),
                    null_p,
                    h_mat.ctypes.data_as(dbl_p),
                    null_p,
                    null_p,
                    ctypes.byref(e1_c),
                    ctypes.byref(e2_c),
                )
            if rc != 0:
                check_rc(rc)
            e_elec = float(self.e_elec)
            return (e_elec, float(e_elec - e1_c.value))
        d_mat = np.asarray(self.make_rdm1() if dm is None else dm, dtype=np.float64)
        h_mat = np.ascontiguousarray(self.get_hcore() if h1e is None else h1e, dtype=np.float64)
        v_obj = self.get_veff(self.mol, d_mat) if vhf is None else vhf
        has_tags = hasattr(v_obj, "ecoul") and hasattr(v_obj, "exc")
        v_mat = np.asarray(v_obj, dtype=np.float64)
        nao = int(h_mat.shape[0])
        if d_mat.ndim == 3:
            da = np.ascontiguousarray(d_mat[0], dtype=np.float64)
            db = np.ascontiguousarray(d_mat[1], dtype=np.float64)
            va = np.ascontiguousarray(v_mat[0], dtype=np.float64)
            vb = np.ascontiguousarray(v_mat[1], dtype=np.float64)
            rc = lib.gdft_scf_energy_elec(
                nao,
                1,
                da.ctypes.data_as(dbl_p),
                db.ctypes.data_as(dbl_p),
                h_mat.ctypes.data_as(dbl_p),
                null_p if has_tags else va.ctypes.data_as(dbl_p),
                null_p if has_tags else vb.ctypes.data_as(dbl_p),
                ctypes.byref(e1_c),
                ctypes.byref(e2_c),
            )
        else:
            da = np.ascontiguousarray(d_mat, dtype=np.float64)
            va = np.ascontiguousarray(v_mat, dtype=np.float64)
            rc = lib.gdft_scf_energy_elec(
                nao,
                0,
                da.ctypes.data_as(dbl_p),
                null_p,
                h_mat.ctypes.data_as(dbl_p),
                null_p if has_tags else va.ctypes.data_as(dbl_p),
                null_p,
                ctypes.byref(e1_c),
                ctypes.byref(e2_c),
            )
        if rc != 0:
            check_rc(rc)
        if has_tags:
            e_coul = float(v_obj.ecoul) + float(v_obj.exc)
            return (float(e1_c.value + e_coul), e_coul)
        return (float(e1_c.value + e2_c.value), float(e2_c.value))

    def energy_tot(self, dm: Any = None, h1e: Any = None, vhf: Any = None) -> float:
        """Return the total SCF energy in Hartree matching PySCF ``energy_tot``."""
        if dm is None and h1e is None and vhf is None and self.converged:
            return float(self.e_tot)
        e_elec, _ = self.energy_elec(dm=dm, h1e=h1e, vhf=vhf)
        return float(e_elec + self.energy_nuc())

    def spin_square(self, mo_coeff: Any = None, s: Any = None) -> tuple[float, float]:
        r"""Return (:math:`\langle S^2 \rangle`, :math:`2S+1`) matching PySCF's mf.spin_square()."""
        if mo_coeff is None and s is None:
            if self._c_res is None:
                raise GDFTValidationError("SCF has not been run yet", code=ffi.GDFT_ERR_STATE, field="mf")
            if self._method_code in (ffi.GDFT_METHOD_RHF, ffi.GDFT_METHOD_RKS):
                return (0.0, 1.0)
            s2 = float(self.s2)
            return (s2, float(np.sqrt(max(0.0, 1.0 + 4.0 * s2))))
        if self._method_code in (ffi.GDFT_METHOD_RHF, ffi.GDFT_METHOD_RKS):
            return (0.0, 1.0)
        c_src = self.mo_coeff if mo_coeff is None else mo_coeff
        if c_src is None:
            raise GDFTValidationError("SCF has not been run yet", code=ffi.GDFT_ERR_STATE, field="mf")
        ovlp = np.asarray(self.get_ovlp() if s is None else s, dtype=np.float64)
        if isinstance(c_src, (tuple, list)) or np.asarray(c_src).ndim == 3:
            mo_a = np.asarray(c_src[0], dtype=np.float64)
            mo_b = np.asarray(c_src[1], dtype=np.float64)
            if self.mo_occ is not None and np.asarray(self.mo_occ).ndim == 2:
                mo_a = mo_a[:, np.asarray(self.mo_occ[0]) > 0]
                mo_b = mo_b[:, np.asarray(self.mo_occ[1]) > 0]
            else:
                na, nb = self.mol.nelec
                mo_a = mo_a[:, :na]
                mo_b = mo_b[:, :nb]
            mo_a_c = np.ascontiguousarray(mo_a, dtype=np.float64)
            mo_b_c = np.ascontiguousarray(mo_b, dtype=np.float64)
            ovlp_c = np.ascontiguousarray(ovlp, dtype=np.float64)
            nao_i, na_i, nb_i = int(mo_a_c.shape[0]), int(mo_a_c.shape[1]), int(mo_b_c.shape[1])
            s2_out = ctypes.c_double(0.0)
            mult_out = ctypes.c_double(0.0)
            dbl_p = ctypes.POINTER(ctypes.c_double)
            rc = int(
                require_lib_gdft().gdft_scf_sspin_d(
                    None,
                    nao_i,
                    na_i,
                    nb_i,
                    mo_a_c.ctypes.data_as(dbl_p) if na_i > 0 else None,
                    mo_b_c.ctypes.data_as(dbl_p) if nb_i > 0 else None,
                    ovlp_c.ctypes.data_as(dbl_p),
                    ctypes.byref(s2_out),
                    ctypes.byref(mult_out),
                )
            )
            if rc != 0:
                check_rc(rc)
            return (float(s2_out.value), float(mult_out.value))
        return (0.0, 1.0)

    def dip_moment(
        self,
        mol: Mole | None = None,
        dm: Any = None,
        unit: str = "Debye",
        origin: Any = None,
        verbose: int | None = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """Compute the electric dipole moment vector in Debye or atomic units."""
        del verbose, kwargs
        if mol is None and dm is None and origin is None:
            if self._dip_au is None:
                raise GDFTValidationError("SCF has not been run yet", code=ffi.GDFT_ERR_STATE, field="mf")
            dip_au = self._dip_au.copy()
        else:
            m = mol or self.mol
            dm_arr = np.asarray(self.make_rdm1() if dm is None else dm, dtype=np.float64)
            dm_tot = np.ascontiguousarray(dm_arr[0] + dm_arr[1] if dm_arr.ndim == 3 else dm_arr, dtype=np.float64)
            orig = np.zeros(3, dtype=np.float64) if origin is None else np.ascontiguousarray(origin, dtype=np.float64)
            if orig.shape != (3,):
                raise GDFTValidationError("origin must have shape (3,)", code=ffi.GDFT_ERR_PARAM, field="origin")
            r_int = m.intor("int1e_r")
            if np.any(orig != 0.0):
                s_int = m.intor("int1e_ovlp")
                r_int = r_int - orig[:, None, None] * s_int[None, :, :]
            r_int = np.ascontiguousarray(r_int, dtype=np.float64)
            charges = np.ascontiguousarray(m.atom_charges(), dtype=np.int32)
            coords = np.ascontiguousarray(m.atom_coords(), dtype=np.float64)
            dip_au = np.empty(3, dtype=np.float64)
            dbl_p = ctypes.POINTER(ctypes.c_double)
            int_p = ctypes.POINTER(ctypes.c_int)
            rc = require_lib_gdft().gdft_dip_origin(
                int(m.natm),
                int(m.nao),
                charges.ctypes.data_as(int_p),
                coords.ctypes.data_as(dbl_p),
                orig.ctypes.data_as(dbl_p),
                r_int.ctypes.data_as(dbl_p),
                dm_tot.ctypes.data_as(dbl_p),
                dip_au.ctypes.data_as(dbl_p),
            )
            if rc != 0:
                check_rc(rc)
        u = unit.strip().lower()
        if u in ("debye", "d"):
            return dip_au * DEBYE_PER_AU
        if u in ("au", "a.u."):
            return dip_au
        raise GDFTValidationError(f"unknown dipole unit '{unit}'", code=ffi.GDFT_ERR_PARAM, field="unit")

    def quad_moment(
        self,
        mol: Mole | None = None,
        dm: Any = None,
        unit: str = "DebyeAngstrom",
        origin: Any = None,
        verbose: int = 3,
        **kwargs: Any,
    ) -> np.ndarray:
        r"""Compute the traceless electric quadrupole moment tensor :math:`Q_{ij}` matching PySCF.

        Evaluates :math:`Q_{ij} = \frac{3}{2}(Q^{\mathrm{nuc}}_{ij} - Q^{\mathrm{el}}_{ij}) - \frac{1}{2}\delta_{ij}\operatorname{Tr}(Q^{\mathrm{nuc}} - Q^{\mathrm{el}})`
        backed by compiled C11 ``int1e_rr`` integrals.
        """
        del verbose
        if "unit_symbol" in kwargs:
            unit = str(kwargs["unit_symbol"])
        m = mol or self.mol
        dm_arr = np.asarray(self.make_rdm1() if dm is None else dm, dtype=np.float64)
        dm_tot = np.ascontiguousarray(dm_arr[0] + dm_arr[1] if dm_arr.ndim == 3 else dm_arr, dtype=np.float64)
        orig = np.zeros(3, dtype=np.float64) if origin is None else np.ascontiguousarray(origin, dtype=np.float64)
        if orig.shape != (3,):
            raise GDFTValidationError("origin must have shape (3,)", code=ffi.GDFT_ERR_PARAM, field="origin")
        nao = int(m.nao)
        rr = np.ascontiguousarray(m.intor("int1e_rr"), dtype=np.float64)
        has_shift = bool(np.any(orig != 0.0))
        r_int = np.ascontiguousarray(m.intor("int1e_r"), dtype=np.float64) if has_shift else None
        s_int = np.ascontiguousarray(m.intor("int1e_ovlp"), dtype=np.float64) if has_shift else None
        charges = np.ascontiguousarray(m.atom_charges(), dtype=np.int32)
        coords = np.ascontiguousarray(m.atom_coords(), dtype=np.float64)
        quad_raw = np.empty(9, dtype=np.float64)
        dbl_p = ctypes.POINTER(ctypes.c_double)
        int_p = ctypes.POINTER(ctypes.c_int)
        rc = require_lib_gdft().gdft_quad_moment_shift(
            int(m.natm),
            nao,
            charges.ctypes.data_as(int_p),
            coords.ctypes.data_as(dbl_p),
            orig.ctypes.data_as(dbl_p),
            rr.ctypes.data_as(dbl_p),
            r_int.ctypes.data_as(dbl_p) if r_int is not None else None,
            s_int.ctypes.data_as(dbl_p) if s_int is not None else None,
            dm_tot.ctypes.data_as(dbl_p),
            quad_raw.ctypes.data_as(dbl_p),
        )
        if rc != 0:
            check_rc(rc)
        tot_q = 0.5 * quad_raw.reshape(3, 3)
        tot_q_traceless = 3.0 * tot_q - np.eye(3) * float(np.trace(tot_q))
        u = unit.strip().upper()
        if u in ("DEBYEANGSTROM", "DEBYEANG", "DEBYEA", "DEBYE*A"):
            return tot_q_traceless * (DEBYE_PER_AU * ANG_PER_BOHR)
        if u in ("AU", "A.U."):
            return tot_q_traceless
        raise GDFTValidationError(f"unknown quadrupole unit '{unit}'", code=ffi.GDFT_ERR_PARAM, field="unit")

    def mulliken_pop(
        self,
        mol: Mole | None = None,
        dm: Any = None,
        s: Any = None,
        verbose: int | None = None,
        **kwargs: Any,
    ) -> tuple[Any, np.ndarray]:
        """Compute Mulliken atomic orbital populations and partial atomic charges."""
        del verbose, kwargs
        m = mol or self.mol
        if mol is None and dm is None and s is None:
            if self._mulliken is None or self._dm is None:
                raise GDFTValidationError("SCF has not been run yet", code=ffi.GDFT_ERR_STATE, field="mf")
            ovlp = self.get_ovlp(m)
            dm_arr = self._dm
            chg = self._mulliken.copy()
            if dm_arr.ndim == 3:
                return (np.sum(dm_arr[0] * ovlp.T, axis=1), np.sum(dm_arr[1] * ovlp.T, axis=1)), chg
            return np.sum(dm_arr * ovlp.T, axis=1), chg
        ovlp = np.asarray(s, dtype=np.float64) if s is not None else self.get_ovlp(m)
        dm_arr = np.asarray(dm if dm is not None else self.make_rdm1(), dtype=np.float64)
        if dm_arr.ndim == 3:
            pop_a = np.sum(dm_arr[0] * ovlp.T, axis=1)
            pop_b = np.sum(dm_arr[1] * ovlp.T, axis=1)
            pop_tot = pop_a + pop_b
            pop_ret: Any = (pop_a, pop_b)
        else:
            pop_tot = np.sum(dm_arr * ovlp.T, axis=1)
            pop_ret = pop_tot
        chg = np.array(m.atom_charges(), dtype=np.float64)
        for atm_idx, (_, _, p0, p1) in enumerate(m.aoslice_by_atom()):
            chg[atm_idx] -= float(np.sum(pop_tot[p0:p1]))
        return pop_ret, chg

    def mulliken_meta(
        self,
        mol: Mole | None = None,
        dm: Any = None,
        verbose: int | None = None,
        pre_orth_method: str = "ANO",
        s: Any = None,
        **kwargs: Any,
    ) -> tuple[Any, np.ndarray]:
        """Compute Löwdin/meta-Löwdin atomic populations and charges matching PySCF."""
        del verbose, pre_orth_method, kwargs
        m = mol or self.mol
        ovlp = np.ascontiguousarray(s if s is not None else self.get_ovlp(m), dtype=np.float64)
        dm_arr = np.ascontiguousarray(dm if dm is not None else self.make_rdm1(), dtype=np.float64)
        nao = int(ovlp.shape[0])
        natm = int(m.natm)
        slices = m.aoslice_by_atom()
        ao_atm = np.full(nao, -1, dtype=np.int64)
        for a in range(natm):
            ao_atm[int(slices[a, 2]) : int(slices[a, 3])] = a
        z_chg = np.ascontiguousarray(m.atom_charges(), dtype=np.float64)
        nspin = int(dm_arr.shape[0]) if dm_arr.ndim == 3 else 1
        orb_pop = np.empty((nspin, nao), dtype=np.float64)
        chg = np.empty(natm, dtype=np.float64)
        dbl_p = ctypes.POINTER(ctypes.c_double)
        rc = int(
            require_lib_gdft().gdft_lowdin_pop(
                None,
                nspin,
                natm,
                nao,
                ao_atm.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                z_chg.ctypes.data_as(dbl_p),
                dm_arr.ctypes.data_as(dbl_p),
                ovlp.ctypes.data_as(dbl_p),
                orb_pop.ctypes.data_as(dbl_p),
                chg.ctypes.data_as(dbl_p),
            )
        )
        if rc != 0:
            check_rc(rc)
        if nspin == 2:
            return (orb_pop[0], orb_pop[1]), chg
        return orb_pop[0], chg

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
        with_meta_lowdin: bool = True,
        origin: Any = None,
        **kwargs: Any,
    ) -> tuple[tuple[Any, np.ndarray], np.ndarray]:
        """Run population and dipole analysis, returning ``((pop, chg), dip_debye)`` matching PySCF."""
        del kwargs
        if not self.converged:
            self.kernel()
        pop_res = self.mulliken_meta(verbose=verbose) if with_meta_lowdin else self.mulliken_pop(verbose=verbose)
        return pop_res, self.dip_moment(unit="Debye", origin=origin, verbose=verbose)

    def stability(
        self,
        internal: bool = True,
        external: bool = False,
        verbose: int | None = None,
        return_status: bool = False,
        opt: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Check wavefunction stability (and optionally re-optimize with ``opt=True``)."""
        del internal, external, verbose, kwargs
        self.validate()
        spec, _k1 = self.mol._c_spec()
        cfg, _k2 = self._c_cfg()
        scfg = ffi.gdft_stab_cfg()
        scfg.opt_wfn = 1 if opt else 0
        mf_ptr = ctypes.byref(self._c_res) if self._c_res is not None else None
        out = ffi.gdft_stab_res()
        diag = ffi.gdft_diag()
        rc = require_lib_gdft().gdft_exec_stab(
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
            ctypes.memmove(
                ctypes.byref(new_mf),
                ctypes.byref(out.mf),
                ctypes.sizeof(ffi.gdft_mf_res),
            )
            ctypes.memset(ctypes.byref(out.mf), 0, ctypes.sizeof(ffi.gdft_mf_res))
            self._load_c_res(new_mf)
        require_lib_gdft().gdft_stab_res_free(ctypes.byref(out))
        if return_status:
            return self.mo_coeff, bool(unstable == 0)
        return unstable, eig

    def as_scanner(self) -> Any:
        """Return a callable geometry scanner that evaluates the SCF energy for new coordinates."""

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
    def nuc_grad_method(self, *args: Any, **kwargs: Any) -> Any:
        """Return the analytic nuclear gradient driver bound to this SCF object."""
        from . import grad

        return grad.Gradients(self, *args, **kwargs)

    Gradients = nuc_grad_method

    def Hessian(self, *args: Any, temp_k: float = 298.15, press_atm: float = 1.0, **kwargs: Any) -> Any:
        """Return the analytic Hessian and harmonic frequency driver bound to this SCF object."""
        from . import hessian

        return hessian.Hessian(self, *args, temp_k=temp_k, press_atm=press_atm, **kwargs)

    def MP2(self, *args: Any, frozen: int = 0, **kwargs: Any) -> Any:
        """Return a DF-MP2 correlation driver bound to this SCF object."""
        from . import mp

        return mp.MP2(self, *args, frozen=frozen, **kwargs)

    def CCSD(self, *args: Any, frozen: int = 0, **kwargs: Any) -> Any:
        """Return a DF-CCSD/CCSD(T) correlation driver bound to this SCF object."""
        from . import cc

        return cc.CCSD(self, *args, frozen=frozen, **kwargs)

    def TDA(self, *args: Any, nstates: int = 3, **kwargs: Any) -> Any:
        """Return a Tamm-Dancoff approximation (TDA) excited-state driver."""
        from . import tdscf

        return tdscf.TDA(self, *args, nstates=nstates, **kwargs)

    def TDHF(self, *args: Any, nstates: int = 3, **kwargs: Any) -> Any:
        """Return a time-dependent Hartree-Fock (TDHF) excited-state driver."""
        from . import tdscf

        return tdscf.TDHF(self, *args, nstates=nstates, **kwargs)

    def TDDFT(self, *args: Any, nstates: int = 3, **kwargs: Any) -> Any:
        """Return a linear-response TD-DFT excited-state driver."""
        from . import tdscf

        return tdscf.TDDFT(self, *args, nstates=nstates, **kwargs)

    def CASSCF(self, ncas: int, nelecas: int | tuple[int, int]) -> Any:
        """Return a CASSCF multireference driver for the given active space."""
        from . import mcscf

        return mcscf.CASSCF(self, ncas, nelecas)

    def NMR(self) -> Any:
        """Return a GIAO NMR chemical shielding driver bound to this SCF object."""
        from . import prop

        return prop.NMR(self)

    def Polarizability(self) -> Any:
        """Return a static dipole polarizability driver bound to this SCF object."""
        from . import prop

        return prop.Polarizability(self)

    def Optimizer(self, **kwargs: Any) -> Any:
        """Return a geometry optimization driver bound to this SCF object."""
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
            "scf_grid_grad_min": float(self.scf_grid_grad_min),
            "scf_grid_grad_rel": float(self.scf_grid_grad_rel),
            "scf_grid_de_min": float(self.scf_grid_de_min),
            "scf_grid_de_rel": float(self.scf_grid_de_rel),
            "scf_grid_fine_reserve": int(self.scf_grid_fine_reserve),
            "scf_grid_diis_keep": int(self.scf_grid_diis_keep),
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
    """Enable Fermi-Dirac electronic smearing on mf (sigma in Hartree)."""
    del method
    clone = mf._clone_cfg()
    clone.fermi = float(sigma)
    return clone


def _frac_occ(mf: _SCFBase, tol: float = 1e-3) -> _SCFBase:
    """Enable fractional occupation smearing on mf."""
    return _smearing_(mf, sigma=max(float(tol), 1e-4))


def _remove_linear_dep_(mf: _SCFBase, threshold: float = 1e-8, lindep: float = 1e-10) -> _SCFBase:
    """Return mf configured with canonical linear-dependence removal cutoffs."""
    orth_tol = float(threshold)
    lin_dep_tol = float(lindep)
    if orth_tol <= 0.0:
        raise GDFTValidationError("threshold must be positive", code=ffi.GDFT_ERR_PARAM, field="threshold")
    if lin_dep_tol <= 0.0:
        raise GDFTValidationError("lindep must be positive", code=ffi.GDFT_ERR_PARAM, field="lindep")
    clone = mf._clone_cfg()
    clone.orth_tol = orth_tol
    clone.lin_dep_tol = lin_dep_tol
    return clone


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
