r"""Native C11 Slater-Jastrow Variational and Fixed-Node Diffusion Monte Carlo.

All VMC/DMC energies, variances, drift velocities, Laplacian ratios, and Jastrow parameters are returned in atomic units (Hartree, :math:`\mathrm{Hartree}^2`, :math:`\mathrm{bohr}^{-1}`, :math:`\mathrm{bohr}^{-2}`).
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import _ffi as ffi
from ._bridge import ptr_double, require_lib_gdft
from ._intor import _init_c_job
from .errors import GDFTError, GDFTValidationError


@dataclass
class QMCConfig:
    r"""Configurable parameters and tolerances for Slater-Jastrow VMC and Fixed-Node DMC.

    All lengths are in bohr, energies in Hartree, and time steps in inverse Hartree.

    Attributes:
        n_walkers: Number of Monte Carlo walkers in the ensemble (default 128).
        n_blocks: Number of production statistical blocks (default 64).
        n_steps_block: Number of Monte Carlo sweeps per block (default 16).
        n_equil_blocks: Number of equilibration blocks before production (default 16).
        vmc_step: VMC drift-diffusion proposal time step in :math:`\mathrm{Ha}^{-1}` (default 0.5).
        dmc_dt: DMC imaginary-time step in :math:`\mathrm{Ha}^{-1}` (default 0.015625).
        seed: Deterministic PRNG seed (default 42).
        use_jastrow: Enable Pade Kato-cusp Jastrow factor when True; pure Slater when False.
        jastrow_b_ud: Opposite-spin e-e Pade denominator parameter b_ud in :math:`\mathrm{bohr}^{-1}` (default 1.0).
        jastrow_b_uu: Same-spin e-e Pade denominator parameter b_uu in :math:`\mathrm{bohr}^{-1}` (default 1.0).
        jastrow_c_en: Electron-nucleus Pade numerator parameter c_en in :math:`\mathrm{bohr}^{-1}` (default 0.0).
        jastrow_d_en: Electron-nucleus Pade denominator parameter d_en in :math:`\mathrm{bohr}^{-1}` (default 1.0).
        jastrow_sr_step: Maximum Stochastic Reconfiguration parameter step (default 0.25).
        jastrow_sr_reg: Diagonal Tikhonov regularization for SR overlap matrix (default 1e-2).
        jastrow_sr_iter: Number of Stochastic Reconfiguration iterations (default 8).
        dmc_et_damp: Population-control damping factor for DMC trial energy E_T (default 0.125).
        ao_exp_cut: Gaussian exponent screening cutoff in AO evaluation (default 64.0).
        r_min: Interparticle distance floor in bohr for Coulomb and Jastrow terms (default 1e-12).
        det_min: Minimum determinant and LU pivot magnitude cutoff (default 1e-300).
        init_retries: Maximum walker initialization retry attempts (default 64).
        jastrow_b_min: Lower bound on optimized e-e Jastrow parameters :math:`b_{ud}/b_{uu}` in :math:`\mathrm{bohr}^{-1}` (default 0.125).
        jastrow_b_max: Upper bound on optimized e-e Jastrow parameters :math:`b_{ud}/b_{uu}` in :math:`\mathrm{bohr}^{-1}` (default 16.0).
        jastrow_c_max: Symmetric bound on optimized e-n Jastrow parameter :math:`|c_{en}|` in :math:`\mathrm{bohr}^{-1}` (default 2.0).
        sr_pivot_cut: Pivot singularity cutoff for the 3x3 SR linear solve (default 1e-18).
        sr_ess_min: Minimum effective sample size fraction for SR correlated sampling (default 0.25).
        sr_diag_shift: Additive diagonal shift factor multiplying jastrow_sr_reg in SR (default 1e-6).
        sr_bt_steps: Number of backtracking line-search trial steps in SR (default 8).
        sr_bt_scale: Geometric backtracking step scale factor in SR (default 0.5).
        dmc_ecut_min: Minimum local-energy cutoff floor in Hartree for DMC branching (default 2.0).
        dmc_ecut_scale: Coefficient multiplying 1/sqrt(dmc_dt) for DMC local-energy cutoff (default 2.0).
        dmc_exp_clamp: Symmetric clamp on the DMC branching weight exponent (default 10.0).
    """

    n_walkers: int = 128
    n_blocks: int = 64
    n_steps_block: int = 16
    n_equil_blocks: int = 16
    vmc_step: float = 0.5
    dmc_dt: float = 0.015625
    seed: int = 42
    use_jastrow: bool = True
    jastrow_b_ud: float = 1.0
    jastrow_b_uu: float = 1.0
    jastrow_c_en: float = 0.0
    jastrow_d_en: float = 1.0
    jastrow_sr_step: float = 0.25
    jastrow_sr_reg: float = 1e-2
    jastrow_sr_iter: int = 8
    dmc_et_damp: float = 0.125
    ao_exp_cut: float = 64.0
    r_min: float = 1e-12
    det_min: float = 1e-300
    init_retries: int = 64
    jastrow_b_min: float = 0.125
    jastrow_b_max: float = 16.0
    jastrow_c_max: float = 2.0
    sr_pivot_cut: float = 1e-18
    sr_ess_min: float = 0.25
    sr_diag_shift: float = 1e-6
    sr_bt_steps: int = 8
    sr_bt_scale: float = 0.5
    dmc_ecut_min: float = 2.0
    dmc_ecut_scale: float = 2.0
    dmc_exp_clamp: float = 10.0

    def to_c(self) -> ffi.gdft_qmc_cfg:
        """Convert this configuration into a C ``gdft_qmc_cfg`` struct.

        Returns:
            Populated ``gdft_qmc_cfg`` ctypes structure.
        """
        c = ffi.gdft_qmc_cfg()
        require_lib_gdft().gdft_qmc_cfg_init(ctypes.byref(c))
        c.n_walkers = int(self.n_walkers)
        c.n_blocks = int(self.n_blocks)
        c.n_steps_block = int(self.n_steps_block)
        c.n_equil_blocks = int(self.n_equil_blocks)
        c.vmc_step = float(self.vmc_step)
        c.dmc_dt = float(self.dmc_dt)
        c.seed = int(self.seed)
        c.use_jastrow = 1 if self.use_jastrow else 0
        c.jastrow_b_ud = float(self.jastrow_b_ud)
        c.jastrow_b_uu = float(self.jastrow_b_uu)
        c.jastrow_c_en = float(self.jastrow_c_en)
        c.jastrow_d_en = float(self.jastrow_d_en)
        c.jastrow_sr_step = float(self.jastrow_sr_step)
        c.jastrow_sr_reg = float(self.jastrow_sr_reg)
        c.jastrow_sr_iter = int(self.jastrow_sr_iter)
        c.dmc_et_damp = float(self.dmc_et_damp)
        c.ao_exp_cut = float(self.ao_exp_cut)
        c.r_min = float(self.r_min)
        c.det_min = float(self.det_min)
        c.init_retries = int(self.init_retries)
        c.jastrow_b_min = float(self.jastrow_b_min)
        c.jastrow_b_max = float(self.jastrow_b_max)
        c.jastrow_c_max = float(self.jastrow_c_max)
        c.sr_pivot_cut = float(self.sr_pivot_cut)
        c.sr_ess_min = float(self.sr_ess_min)
        c.sr_diag_shift = float(self.sr_diag_shift)
        c.sr_bt_steps = int(self.sr_bt_steps)
        c.sr_bt_scale = float(self.sr_bt_scale)
        c.dmc_ecut_min = float(self.dmc_ecut_min)
        c.dmc_ecut_scale = float(self.dmc_ecut_scale)
        c.dmc_exp_clamp = float(self.dmc_exp_clamp)
        return c


@dataclass
class WfnEval:
    r"""Slater-Jastrow trial wavefunction values and derivatives at one electron configuration.

    Attributes:
        log_psi: Natural logarithm of ``|Psi_T(R)|``.
        sign_psi: Sign of ``Psi_T(R)`` (+1 or -1).
        grad: Drift velocity :math:`\nabla_i \ln|\Psi_T|` in :math:`\mathrm{bohr}^{-1}`, shape ``(n_elec, 3)``.
        lap: Laplacian ratio :math:`\nabla_i^2 \Psi_T / \Psi_T` in :math:`\mathrm{bohr}^{-2}`, shape ``(n_elec,)``.
        e_loc: Local energy ``E_L(R)`` in Hartree.
    """

    log_psi: float
    sign_psi: int
    grad: np.ndarray
    lap: np.ndarray
    e_loc: float


@dataclass
class QMCResult:
    r"""Summary statistics from a VMC, Jastrow fit, or Fixed-Node DMC calculation.

    Attributes:
        energy: Block-averaged total energy in Hartree.
        stderr: Standard error of the block mean in Hartree.
        var_e: Local energy variance :math:`\sigma_E^2` in :math:`\mathrm{Hartree}^2`.
        accept_rate: Metropolis single-electron acceptance ratio in ``[0, 1]``.
        e_trial: Final DMC trial energy ``E_T`` (or VMC energy) in Hartree.
        jastrow_b_ud: Final opposite-spin Pade parameter :math:`b_{ud}` in :math:`\mathrm{bohr}^{-1}`.
        jastrow_b_uu: Final same-spin Pade parameter :math:`b_{uu}` in :math:`\mathrm{bohr}^{-1}`.
        jastrow_c_en: Final electron-nucleus Pade parameter :math:`c_{en}` in :math:`\mathrm{bohr}^{-1}`.
        n_samples: Total production walker-step samples accumulated.
    """

    energy: float
    stderr: float
    var_e: float
    accept_rate: float
    e_trial: float
    jastrow_b_ud: float
    jastrow_b_uu: float
    jastrow_c_en: float
    n_samples: int


def default_config() -> QMCConfig:
    """Return a ``QMCConfig`` populated from C11 ``gdft_qmc_cfg_init`` defaults.

    Returns:
        Default QMC configuration instance.
    """
    c = ffi.gdft_qmc_cfg()
    require_lib_gdft().gdft_qmc_cfg_init(ctypes.byref(c))
    return QMCConfig(
        n_walkers=int(c.n_walkers),
        n_blocks=int(c.n_blocks),
        n_steps_block=int(c.n_steps_block),
        n_equil_blocks=int(c.n_equil_blocks),
        vmc_step=float(c.vmc_step),
        dmc_dt=float(c.dmc_dt),
        seed=int(c.seed),
        use_jastrow=bool(c.use_jastrow),
        jastrow_b_ud=float(c.jastrow_b_ud),
        jastrow_b_uu=float(c.jastrow_b_uu),
        jastrow_c_en=float(c.jastrow_c_en),
        jastrow_d_en=float(c.jastrow_d_en),
        jastrow_sr_step=float(c.jastrow_sr_step),
        jastrow_sr_reg=float(c.jastrow_sr_reg),
        jastrow_sr_iter=int(c.jastrow_sr_iter),
        dmc_et_damp=float(c.dmc_et_damp),
        ao_exp_cut=float(c.ao_exp_cut),
        r_min=float(c.r_min),
        det_min=float(c.det_min),
        init_retries=int(c.init_retries),
        jastrow_b_min=float(c.jastrow_b_min),
        jastrow_b_max=float(c.jastrow_b_max),
        jastrow_c_max=float(c.jastrow_c_max),
        sr_pivot_cut=float(c.sr_pivot_cut),
        sr_ess_min=float(c.sr_ess_min),
        sr_diag_shift=float(c.sr_diag_shift),
        sr_bt_steps=int(c.sr_bt_steps),
        sr_bt_scale=float(c.sr_bt_scale),
        dmc_ecut_min=float(c.dmc_ecut_min),
        dmc_ecut_scale=float(c.dmc_ecut_scale),
        dmc_exp_clamp=float(c.dmc_exp_clamp),
    )


def _extract_occ_mo(mf: Any) -> tuple[Any, int, int, np.ndarray, np.ndarray | None]:
    """Extract molecule, electron counts, and contiguous occupied MO matrices from ``mf``."""
    if not hasattr(mf, "mol") or not hasattr(mf, "mo_coeff") or not hasattr(mf, "mo_occ"):
        raise GDFTValidationError(
            "expected a converged SCF solver with mol, mo_coeff, and mo_occ",
            code=ffi.GDFT_ERR_NULL,
            field="mf",
        )
    mol = mf.mol
    mol._ensure_built()
    mo_coeff = mf.mo_coeff
    mo_occ = mf.mo_occ
    if mo_coeff is None or mo_occ is None:
        raise GDFTValidationError("mf must be converged before running QMC", code=ffi.GDFT_ERR_PARAM, field="mf")

    nao = int(mol.nao)
    is_uhf = (isinstance(mo_coeff, (tuple, list)) and len(mo_coeff) == 2) or (
        isinstance(mo_coeff, np.ndarray) and mo_coeff.ndim == 3 and mo_coeff.shape[0] == 2
    )
    if is_uhf:
        ca = np.asarray(mo_coeff[0], dtype=np.float64)
        cb = np.asarray(mo_coeff[1], dtype=np.float64)
        oa = np.asarray(mo_occ[0], dtype=np.float64)
        ob = np.asarray(mo_occ[1], dtype=np.float64)
        idx_a = np.where(oa > 0.5)[0]
        idx_b = np.where(ob > 0.5)[0]
        c_up = np.ascontiguousarray(ca[:, idx_a], dtype=np.float64)
        c_dn = np.ascontiguousarray(cb[:, idx_b], dtype=np.float64) if len(idx_b) > 0 else None
        n_up = len(idx_a)
        n_dn = len(idx_b)
    else:
        cm = np.asarray(mo_coeff, dtype=np.float64)
        om = np.asarray(mo_occ, dtype=np.float64)
        idx_a = np.where(om > 0.5)[0]
        idx_b = np.where(om > 1.5)[0]
        c_up = np.ascontiguousarray(cm[:, idx_a], dtype=np.float64)
        c_dn = np.ascontiguousarray(cm[:, idx_b], dtype=np.float64) if len(idx_b) > 0 else None
        n_up = len(idx_a)
        n_dn = len(idx_b)

    if n_up < 1 or c_up.shape != (nao, n_up):
        raise GDFTValidationError("invalid spin-up occupied MO matrix", code=ffi.GDFT_ERR_PARAM, field="mo_coeff")
    if n_dn > 0 and (c_dn is None or c_dn.shape != (nao, n_dn)):
        raise GDFTValidationError("invalid spin-down occupied MO matrix", code=ffi.GDFT_ERR_PARAM, field="mo_coeff")
    return mol, n_up, n_dn, c_up, c_dn


def _res_py(c_res: ffi.gdft_qmc_res) -> QMCResult:
    """Convert a C ``gdft_qmc_res`` struct into a Python ``QMCResult`` dataclass."""
    return QMCResult(
        energy=float(c_res.energy),
        stderr=float(c_res.stderr_e),
        var_e=float(c_res.var_e),
        accept_rate=float(c_res.accept_rate),
        e_trial=float(c_res.e_trial),
        jastrow_b_ud=float(c_res.jastrow_b_ud),
        jastrow_b_uu=float(c_res.jastrow_b_uu),
        jastrow_c_en=float(c_res.jastrow_c_en),
        n_samples=int(c_res.n_samples),
    )


def eval_wfn(
    mf: Any,
    pos: Any,
    *,
    cfg: QMCConfig | None = None,
    nthreads: int = 0,
) -> WfnEval:
    """Evaluate Slater-Jastrow log wavefunction, sign, drift, Laplacian ratio, and local energy.

    Args:
        mf: Converged SCF object (RHF, UHF, RKS, or UKS) providing trial orbitals.
        pos: Electron Cartesian coordinates in bohr, shape ``(n_elec, 3)``.
        cfg: Optional ``QMCConfig`` controlling Jastrow parameters and screening cutoff.
        nthreads: OpenMP thread count (0 uses library default).

    Returns:
        ``WfnEval`` containing ``log_psi``, ``sign_psi``, ``grad``, ``lap``, and ``e_loc``.
    """
    mol, n_up, n_dn, c_up, c_dn = _extract_occ_mo(mf)
    n_elec = n_up + n_dn
    pos_arr = np.ascontiguousarray(np.asarray(pos, dtype=np.float64))
    if pos_arr.shape != (n_elec, 3):
        raise GDFTValidationError(
            f"pos must have shape ({n_elec}, 3), got {pos_arr.shape}",
            code=ffi.GDFT_ERR_PARAM,
            field="pos",
        )
    c_cfg = (cfg if cfg is not None else default_config()).to_c()
    log_psi = ctypes.c_double(0.0)
    sign_psi = ctypes.c_int(0)
    e_loc = ctypes.c_double(0.0)
    grad = np.empty((n_elec, 3), dtype=np.float64)
    lap = np.empty(n_elec, dtype=np.float64)

    job, fh, lib, _keep = _init_c_job(mol)
    if nthreads > 0:
        job.nthreads = int(nthreads)
    try:
        rc = require_lib_gdft().gdft_qmc_eval_wfn(
            ctypes.byref(job),
            ctypes.byref(c_cfg),
            int(n_up),
            int(n_dn),
            ptr_double(c_up),
            ptr_double(c_dn) if c_dn is not None else None,
            ptr_double(pos_arr),
            ctypes.byref(log_psi),
            ctypes.byref(sign_psi),
            ptr_double(grad),
            ptr_double(lap),
            ctypes.byref(e_loc),
        )
        if rc != 0:
            raise GDFTError(f"gdft_qmc_eval_wfn failed (rc={rc})", code=ffi.GDFT_ERR_RUNTIME)
    finally:
        lib.gdft_func_close(fh)
    return WfnEval(
        log_psi=float(log_psi.value),
        sign_psi=int(sign_psi.value),
        grad=grad,
        lap=lap,
        e_loc=float(e_loc.value),
    )


class _QMCBase:
    """Shared base class for Slater-Jastrow VMC and Fixed-Node DMC drivers."""

    def __init__(self, mf: Any, *, cfg: QMCConfig | None = None, nthreads: int = 0, **kwargs: Any) -> None:
        self._scf = mf
        self.mol = mf.mol
        self.cfg = default_config() if cfg is None else QMCConfig(**cfg.__dict__)
        for key, val in kwargs.items():
            if not hasattr(self.cfg, key):
                raise TypeError(f"unexpected QMC parameter: {key}")
            setattr(self.cfg, key, val)
        self.nthreads = int(nthreads)
        self.e_hf: float = float(getattr(mf, "e_tot", 0.0))
        self.e_tot: float = 0.0
        self.e_corr: float = 0.0
        self.stderr: float = 0.0
        self.var_e: float = 0.0
        self.accept_rate: float = 0.0
        self.e_trial: float = 0.0
        self.result: QMCResult | None = None

    def _store_res(self, res: QMCResult) -> float:
        self.result = res
        self.e_tot = res.energy
        self.e_corr = res.energy - self.e_hf
        self.stderr = res.stderr
        self.var_e = res.var_e
        self.accept_rate = res.accept_rate
        self.e_trial = res.e_trial
        self.cfg.jastrow_b_ud = res.jastrow_b_ud
        self.cfg.jastrow_b_uu = res.jastrow_b_uu
        self.cfg.jastrow_c_en = res.jastrow_c_en
        return self.e_tot

    def eval_wfn(self, pos: Any) -> WfnEval:
        """Evaluate the trial wavefunction and local energy at electron coordinates ``pos``.

        Args:
            pos: Electron coordinates in bohr, shape ``(n_elec, 3)``.

        Returns:
            ``WfnEval`` with log amplitude, sign, drift, Laplacian ratio, and local energy.
        """
        return eval_wfn(self._scf, pos, cfg=self.cfg, nthreads=self.nthreads)


class VMC(_QMCBase):
    """Slater-Jastrow Variational Monte Carlo (VMC) driver with drift-diffusion Metropolis sampling.

    Args:
        mf: Converged SCF solver (RHF, UHF, RKS, or UKS) supplying trial orbitals.
        cfg: Optional ``QMCConfig``; defaults are loaded from C11 ``gdft_qmc_cfg_init``.
        nthreads: OpenMP thread count (0 uses library default).
        **kwargs: Individual ``QMCConfig`` field overrides (e.g. ``n_walkers``, ``n_blocks``,
            ``vmc_step``, ``seed``, ``use_jastrow``, ``jastrow_b_ud``).
    """

    def fit_jastrow(self) -> QMCResult:
        """Optimize Pade Jastrow parameters via Stochastic Reconfiguration and line search.

        Updates ``self.cfg.jastrow_b_ud``, ``self.cfg.jastrow_b_uu``, and
        ``self.cfg.jastrow_c_en`` in place and stores final VMC statistics.

        Returns:
            ``QMCResult`` evaluated at the optimized Jastrow parameters.
        """
        mol, n_up, n_dn, c_up, c_dn = _extract_occ_mo(self._scf)
        c_cfg = self.cfg.to_c()
        c_res = ffi.gdft_qmc_res()
        job, fh, lib, _keep = _init_c_job(mol)
        if self.nthreads > 0:
            job.nthreads = self.nthreads
        try:
            rc = require_lib_gdft().gdft_qmc_jastrow_fit(
                ctypes.byref(job),
                ctypes.byref(c_cfg),
                int(n_up),
                int(n_dn),
                ptr_double(c_up),
                ptr_double(c_dn) if c_dn is not None else None,
                ctypes.byref(c_res),
            )
            if rc != 0:
                raise GDFTError(f"gdft_qmc_jastrow_fit failed (rc={rc})", code=ffi.GDFT_ERR_RUNTIME)
        finally:
            lib.gdft_func_close(fh)
        self.cfg.use_jastrow = True
        res = _res_py(c_res)
        self._store_res(res)
        return res

    def kernel(self) -> float:
        """Run drift-diffusion Metropolis-Hastings VMC and return the total energy in Hartree.

        Returns:
            Block-averaged VMC total energy in Hartree.
        """
        mol, n_up, n_dn, c_up, c_dn = _extract_occ_mo(self._scf)
        c_cfg = self.cfg.to_c()
        c_res = ffi.gdft_qmc_res()
        job, fh, lib, _keep = _init_c_job(mol)
        if self.nthreads > 0:
            job.nthreads = self.nthreads
        try:
            rc = require_lib_gdft().gdft_qmc_vmc(
                ctypes.byref(job),
                ctypes.byref(c_cfg),
                int(n_up),
                int(n_dn),
                ptr_double(c_up),
                ptr_double(c_dn) if c_dn is not None else None,
                ctypes.byref(c_res),
            )
            if rc != 0:
                raise GDFTError(f"gdft_qmc_vmc failed (rc={rc})", code=ffi.GDFT_ERR_RUNTIME)
        finally:
            lib.gdft_func_close(fh)
        return self._store_res(_res_py(c_res))


class DMC(_QMCBase):
    """Importance-sampled Fixed-Node Diffusion Monte Carlo (DMC) driver.

    Args:
        mf: Converged SCF solver (RHF, UHF, RKS, or UKS) supplying trial orbitals.
        cfg: Optional ``QMCConfig``; defaults are loaded from C11 ``gdft_qmc_cfg_init``.
        nthreads: OpenMP thread count (0 uses library default).
        **kwargs: Individual ``QMCConfig`` field overrides (e.g. ``n_walkers``, ``n_blocks``,
            ``dmc_dt``, ``seed``, ``use_jastrow``, ``jastrow_b_ud``).
    """

    def kernel(self) -> float:
        """Run Fixed-Node DMC with comb population control and return the total energy in Hartree.

        Returns:
            Block-averaged Fixed-Node DMC total energy in Hartree.
        """
        mol, n_up, n_dn, c_up, c_dn = _extract_occ_mo(self._scf)
        c_cfg = self.cfg.to_c()
        c_res = ffi.gdft_qmc_res()
        job, fh, lib, _keep = _init_c_job(mol)
        if self.nthreads > 0:
            job.nthreads = self.nthreads
        try:
            rc = require_lib_gdft().gdft_qmc_dmc(
                ctypes.byref(job),
                ctypes.byref(c_cfg),
                int(n_up),
                int(n_dn),
                ptr_double(c_up),
                ptr_double(c_dn) if c_dn is not None else None,
                ctypes.byref(c_res),
            )
            if rc != 0:
                raise GDFTError(f"gdft_qmc_dmc failed (rc={rc})", code=ffi.GDFT_ERR_RUNTIME)
        finally:
            lib.gdft_func_close(fh)
        return self._store_res(_res_py(c_res))


__all__ = [
    "DMC",
    "VMC",
    "QMCConfig",
    "QMCResult",
    "WfnEval",
    "default_config",
    "eval_wfn",
]
