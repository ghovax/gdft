r"""Native C11 Real-Time TDDFT (RT-TDDFT) and Velocity-Verlet Ehrenfest dynamics.

All real-time TDDFT energies, dipole trajectories, fields, cross-sections, and strength functions are returned in atomic units (Hartree, :math:`\hbar / E_h`, :math:`e\,a_0`, :math:`\mathrm{Hartree}^{-1}`).
"""

from __future__ import annotations

import ctypes
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import _ffi as ffi
from ._bridge import require_lib_gdft
from .ad import _c_job_mf
from .errors import GDFTValidationError, check_rc
from .scf import _resolve_nthreads, _SCFBase

MAGNUS2: int = int(ffi.GDFT_RT_MAGNUS2)
ETRS: int = int(ffi.GDFT_RT_ETRS)

FIELD_DELTA: int = int(ffi.GDFT_FIELD_DELTA)
FIELD_GAUSS: int = int(ffi.GDFT_FIELD_GAUSS)
FIELD_CW: int = int(ffi.GDFT_FIELD_CW)

_PROP_MAP: dict[str, int] = {
    "magnus2": MAGNUS2,
    "magnus": MAGNUS2,
    "etrs": ETRS,
}

_FIELD_MAP: dict[str, int] = {
    "delta": FIELD_DELTA,
    "kick": FIELD_DELTA,
    "gauss": FIELD_GAUSS,
    "gaussian": FIELD_GAUSS,
    "cw": FIELD_CW,
}


def _as_f64_ptr(arr: np.ndarray) -> ctypes.POINTER(ctypes.c_double):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _resolve_prop(prop: str | int) -> int:
    if isinstance(prop, str):
        key = prop.strip().lower()
        if key not in _PROP_MAP:
            raise GDFTValidationError(
                f"unknown propagator {prop!r}; expected 'magnus2' or 'etrs'",
                code=ffi.GDFT_ERR_PARAM,
                field="propagator",
            )
        return _PROP_MAP[key]
    val = int(prop)
    if val not in (MAGNUS2, ETRS):
        raise GDFTValidationError(f"invalid propagator code {val}", code=ffi.GDFT_ERR_PARAM, field="propagator")
    return val


def _resolve_field(field_type: str | int) -> int:
    if isinstance(field_type, str):
        key = field_type.strip().lower()
        if key not in _FIELD_MAP:
            raise GDFTValidationError(
                f"unknown field_type {field_type!r}; expected 'delta', 'gauss', or 'cw'",
                code=ffi.GDFT_ERR_PARAM,
                field="field_type",
            )
        return _FIELD_MAP[key]
    val = int(field_type)
    if val not in (FIELD_DELTA, FIELD_GAUSS, FIELD_CW):
        raise GDFTValidationError(f"invalid field_type code {val}", code=ffi.GDFT_ERR_PARAM, field="field_type")
    return val


def _as_pol3(pol: Sequence[float] | np.ndarray) -> tuple[float, float, float]:
    arr = np.asarray(pol, dtype=np.float64).ravel()
    if arr.size != 3:
        raise GDFTValidationError("field_pol must have 3 components", code=ffi.GDFT_ERR_PARAM, field="field_pol")
    return (float(arr[0]), float(arr[1]), float(arr[2]))


@dataclass
class RTTDDFTResult:
    r"""Real-Time TDDFT and Ehrenfest propagation results in atomic units.

    Attributes:
        nao: Number of atomic orbitals.
        nocc: Number of doubly occupied spatial orbitals.
        n_steps: Number of completed propagation steps.
        n_freq: Number of non-negative frequency bins ``(n_steps + 1) // 2 + 1``.
        e_init: Initial total energy at ``t = 0`` in Hartree.
        e_final: Final total energy at ``t = n_steps * dt`` in Hartree.
        max_energy_drift: Maximum :math:`|E_{\mathrm{tot}}(t) - E_{\mathrm{tot}}(0)|` across trajectory in Hartree.
        max_trace_err: Maximum :math:`|\mathrm{Tr}(P(t) S) - N_e|` across trajectory in electrons.
        max_herm_err: Maximum ``||P'(t) - P'(t)^dagger||_F`` across trajectory.
        max_idemp_err: Maximum ``||(P'(t)/2)^2 - P'(t)/2||_F`` across trajectory.
        pc_unconv_steps: Number of steps where predictor-corrector reached ``pc_max_iter``.
        time: Time grid of shape ``(n_steps + 1,)`` in atomic units of time.
        dipole: Total dipole moment trajectory of shape ``(n_steps + 1, 3)`` in atomic units.
        energy: Electronic total energy trajectory of shape ``(n_steps + 1,)`` in Hartree.
        kin_energy: Nuclear kinetic energy trajectory of shape ``(n_steps + 1,)`` in Hartree.
        field: Applied external electric field of shape ``(n_steps + 1, 3)`` in atomic units.
        freq: Angular frequency grid of shape ``(n_freq,)`` in Hartree.
        sigma: Absorption cross-section :math:`\sigma(\omega)` of shape ``(n_freq,)`` in atomic units.
        strength: Dipole strength function :math:`S(\omega)` of shape ``(n_freq,)`` in :math:`\mathrm{Hartree}^{-1}`.
        hhg: HHG dipole acceleration power spectrum of shape ``(n_freq,)`` in atomic units.
        dm_re: Final real AO density matrix of shape ``(nao, nao)``.
        dm_im: Final imaginary AO density matrix of shape ``(nao, nao)``.
        xyz_traj: Optional Ehrenfest nuclear coordinates of shape ``(n_steps + 1, natm, 3)`` in bohr.
        vel_traj: Optional Ehrenfest nuclear velocities of shape ``(n_steps + 1, natm, 3)`` in atomic units.
    """

    nao: int
    nocc: int
    n_steps: int
    n_freq: int
    e_init: float
    e_final: float
    max_energy_drift: float
    max_trace_err: float
    max_herm_err: float
    max_idemp_err: float
    pc_unconv_steps: int
    time: np.ndarray
    dipole: np.ndarray
    energy: np.ndarray
    kin_energy: np.ndarray
    field: np.ndarray
    freq: np.ndarray
    sigma: np.ndarray
    strength: np.ndarray
    hhg: np.ndarray
    dm_re: np.ndarray
    dm_im: np.ndarray
    xyz_traj: np.ndarray | None = None
    vel_traj: np.ndarray | None = None

    def peak_energies(self, n_peaks: int = 5, min_freq: float = 0.05) -> np.ndarray:
        r"""Return the strongest absorption peak frequencies in Hartree.

        Identifies local maxima of the dipole strength function :math:`S(\omega)` above
        ``min_freq`` and returns up to ``n_peaks`` peak positions sorted by ascending
        energy.

        Args:
            n_peaks: Maximum number of peaks to return.
            min_freq: Lower angular frequency cutoff in Hartree.

        Returns:
            One-dimensional array of peak angular frequencies in Hartree.
        """
        s = self.strength
        w = self.freq
        if s.size < 3 or n_peaks <= 0:
            return np.empty(0, dtype=np.float64)
        mask = (w[1:-1] >= min_freq) & (s[1:-1] > s[:-2]) & (s[1:-1] >= s[2:]) & (s[1:-1] > 0.0)
        idx = np.flatnonzero(mask) + 1
        if idx.size == 0:
            return np.empty(0, dtype=np.float64)
        order = idx[np.argsort(s[idx])[::-1][:n_peaks]]
        return np.sort(w[order])


def field_eval(
    t: float,
    *,
    field_type: str | int = "gauss",
    field_amp: float = 1e-4,
    field_pol: Sequence[float] | np.ndarray = (1.0, 0.0, 0.0),
    field_omega: float = 0.0,
    field_t0: float = 0.0,
    field_sigma: float = 1.0,
    field_chirp: float = 0.0,
    field_phase: float = 0.0,
    norm_cut: float = 1e-15,
) -> np.ndarray:
    r"""Evaluate the external electric field vector :math:`\mathbf{E}(t)` via C11 ``gdft_rt_field_eval``.

    Args:
        t: Evaluation time in atomic units.
        field_type: Envelope type (``'delta'``, ``'gauss'``, or ``'cw'``).
        field_amp: Field amplitude in atomic units.
        field_pol: Polarization direction vector (normalized internally).
        field_omega: Carrier angular frequency in Hartree.
        field_t0: Gaussian pulse center time in atomic units.
        field_sigma: Gaussian pulse width in atomic units.
        field_chirp: Linear chirp rate in atomic units :math:`\mathrm{time}^{-2}`.
        field_phase: Carrier-envelope phase in radians.
        norm_cut: Polarization vector norm floor (default ``1e-15``).

    Returns:
        Three-component electric field vector in atomic units.
    """
    lib = require_lib_gdft()
    cfg = ffi.gdft_rt_cfg()
    lib.gdft_rt_cfg_init(ctypes.byref(cfg))
    cfg.field_type = _resolve_field(field_type)
    cfg.field_amp = float(field_amp)
    pol = _as_pol3(field_pol)
    cfg.field_pol[0], cfg.field_pol[1], cfg.field_pol[2] = pol
    cfg.field_omega = float(field_omega)
    cfg.field_t0 = float(field_t0)
    cfg.field_sigma = float(field_sigma)
    cfg.field_chirp = float(field_chirp)
    cfg.field_phase = float(field_phase)
    cfg.norm_cut = float(norm_cut)
    out = np.zeros(3, dtype=np.float64)
    lib.gdft_rt_field_eval(ctypes.byref(cfg), float(t), _as_f64_ptr(out))
    return out


def spectrum(
    dipole: np.ndarray,
    dt: float,
    *,
    pol: Sequence[float] | np.ndarray = (1.0, 0.0, 0.0),
    field_amp: float = 1e-4,
    damp_gamma: float = 0.0,
) -> dict[str, np.ndarray]:
    r"""Compute broadband absorption and HHG spectra from a dipole trajectory via ``gdft_fft1d``.

    Args:
        dipole: Dipole moment trajectory of shape ``(n_pts, 3)`` in atomic units.
        dt: Uniform time step in atomic units.
        pol: Polarization direction vector (normalized internally).
        field_amp: :math:`\delta`-kick amplitude in atomic units.
        damp_gamma: Exponential damping rate in atomic units.

    Returns:
        Dictionary with keys ``'freq'``, ``'sigma'``, ``'strength'``, and ``'hhg'``.
    """
    dip = np.ascontiguousarray(dipole, dtype=np.float64)
    if dip.ndim != 2 or dip.shape[1] != 3 or dip.shape[0] < 4:
        raise GDFTValidationError(
            "dipole must have shape (n_pts, 3) with n_pts >= 4",
            code=ffi.GDFT_ERR_PARAM,
            field="dipole",
        )
    n_pts = int(dip.shape[0])
    n_freq = n_pts // 2 + 1
    pol_arr = np.ascontiguousarray(_as_pol3(pol), dtype=np.float64)
    freq = np.zeros(n_freq, dtype=np.float64)
    sigma = np.zeros(n_freq, dtype=np.float64)
    strength = np.zeros(n_freq, dtype=np.float64)
    hhg = np.zeros(n_freq, dtype=np.float64)
    lib = require_lib_gdft()
    rc = lib.gdft_rt_spectrum(
        n_pts,
        float(dt),
        _as_f64_ptr(dip),
        _as_f64_ptr(pol_arr),
        float(field_amp),
        float(damp_gamma),
        _as_f64_ptr(freq),
        _as_f64_ptr(sigma),
        _as_f64_ptr(strength),
        _as_f64_ptr(hhg),
    )
    check_rc(rc, "gdft_rt_spectrum")
    return {"freq": freq, "sigma": sigma, "strength": strength, "hhg": hhg}


class RTTDDFT:
    r"""Real-Time TDDFT and Ehrenfest dynamics driver over a closed-shell SCF object.

    Args:
        mf: Closed-shell ``RHF`` or ``RKS`` mean-field driver object.
        dt: Electronic time step in atomic units (default ``0.0625``).
        n_steps: Number of propagation steps (default ``256``).
        pc_tol: Predictor-corrector Frobenius norm tolerance (default ``1e-10``).
        pc_max_iter: Maximum predictor-corrector iterations per step (default ``8``).
        propagator: Unitary propagator (``'magnus2'`` or ``'etrs'``, default ``'magnus2'``).
        field_type: External electric field envelope (``'delta'``, ``'gauss'``, or ``'cw'``).
        field_amp: Electric field amplitude or :math:`\delta`-kick strength in atomic units (default ``1e-4``).
        field_pol: Three-component polarization direction vector (default ``(1, 0, 0)``).
        field_omega: Carrier angular frequency in Hartree for Gaussian or CW fields.
        field_t0: Pulse center time in atomic units for Gaussian fields.
        field_sigma: Gaussian envelope width in atomic units.
        field_chirp: Linear chirp rate in atomic units :math:`\mathrm{time}^{-2}` for Gaussian fields.
        field_phase: Carrier-envelope phase in radians for Gaussian or CW fields.
        damp_gamma: Exponential damping rate in atomic units for FFT spectrum (default ``0.0``).
        ehrenfest: Enable Velocity-Verlet Ehrenfest nuclear dynamics (default ``False``).
        nuc_stride: Nuclear update stride in electronic steps (default ``1``).
        scf_tol: Ground-state SCF gradient convergence tolerance in Hartree (default ``1e-10``).
        df_chunk: Auxiliary fitting batch size for complex DF exchange (default ``64``).
        eig_cut: Overlap and natural-orbital eigenvalue floor (default ``1e-12``).
        norm_cut: Polarization vector and field amplitude norm floor (default ``1e-15``).
        im_cut: Imaginary density Frobenius norm skip threshold for complex exchange (default ``1e-18``).
        xc_dens_cut: XC quadrature density screening cutoff (default ``1e-12``).
        vel_init: Optional initial nuclear velocities of shape ``(natm, 3)`` in atomic units.
        nthreads: OpenMP thread count (``None`` inherits ``mf.mol`` / environment default).
    """

    def __init__(
        self,
        mf: _SCFBase,
        *,
        dt: float = 0.0625,
        n_steps: int = 256,
        pc_tol: float = 1e-10,
        pc_max_iter: int = 8,
        propagator: str | int = "magnus2",
        field_type: str | int = "delta",
        field_amp: float = 1e-4,
        field_pol: Sequence[float] | np.ndarray = (1.0, 0.0, 0.0),
        field_omega: float = 0.0,
        field_t0: float = 0.0,
        field_sigma: float = 1.0,
        field_chirp: float = 0.0,
        field_phase: float = 0.0,
        damp_gamma: float = 0.0,
        ehrenfest: bool = False,
        nuc_stride: int = 1,
        scf_tol: float = 1e-10,
        df_chunk: int = 64,
        eig_cut: float = 1e-12,
        norm_cut: float = 1e-15,
        im_cut: float = 1e-18,
        xc_dens_cut: float = 1e-12,
        vel_init: np.ndarray | None = None,
        nthreads: int | None = None,
    ) -> None:
        if mf.mol.spin != 0:
            raise GDFTValidationError(
                "RTTDDFT requires a closed-shell (spin=0) molecule",
                code=ffi.GDFT_ERR_PARAM,
                field="spin",
            )
        self.mf = mf
        self.mol = mf.mol
        self.dt = float(dt)
        self.n_steps = int(n_steps)
        self.pc_tol = float(pc_tol)
        self.pc_max_iter = int(pc_max_iter)
        self.propagator = _resolve_prop(propagator)
        self.field_type = _resolve_field(field_type)
        self.field_amp = float(field_amp)
        self.field_pol = _as_pol3(field_pol)
        self.field_omega = float(field_omega)
        self.field_t0 = float(field_t0)
        self.field_sigma = float(field_sigma)
        self.field_chirp = float(field_chirp)
        self.field_phase = float(field_phase)
        self.damp_gamma = float(damp_gamma)
        self.ehrenfest = bool(ehrenfest)
        self.nuc_stride = int(nuc_stride)
        self.scf_tol = float(scf_tol)
        self.df_chunk = int(df_chunk)
        self.eig_cut = float(eig_cut)
        self.norm_cut = float(norm_cut)
        self.im_cut = float(im_cut)
        self.xc_dens_cut = float(xc_dens_cut)
        self.vel_init = None if vel_init is None else np.ascontiguousarray(vel_init, dtype=np.float64)
        self.nthreads = nthreads

    def kernel(self) -> RTTDDFTResult:
        """Execute RT-TDDFT or Ehrenfest propagation in compiled C11 and return results.

        Returns:
            An :class:`RTTDDFTResult` holding trajectories, spectra, and conservation diagnostics.
        """
        lib = require_lib_gdft()
        mol = self.mol
        natm = int(mol.natm)
        nao = int(mol.nao)
        n_steps = int(self.n_steps)
        n_pts = n_steps + 1
        n_freq = n_pts // 2 + 1
        nthreads = _resolve_nthreads(0 if self.nthreads is None else int(self.nthreads))

        if self.vel_init is not None and self.vel_init.shape != (natm, 3):
            raise GDFTValidationError(
                f"vel_init must have shape ({natm}, 3)",
                code=ffi.GDFT_ERR_PARAM,
                field="vel_init",
            )

        job, _inp, func, _buf = _c_job_mf(self.mf, nthreads=nthreads)
        if getattr(self.mf, "grid_level", 0):
            job.grid_lvl = int(self.mf.grid_level)
        cfg = ffi.gdft_rt_cfg()
        lib.gdft_rt_cfg_init(ctypes.byref(cfg))
        cfg.dt = self.dt
        cfg.n_steps = n_steps
        cfg.pc_tol = self.pc_tol
        cfg.pc_max_iter = self.pc_max_iter
        cfg.propagator = self.propagator
        cfg.field_type = self.field_type
        cfg.field_amp = self.field_amp
        cfg.field_pol[0], cfg.field_pol[1], cfg.field_pol[2] = self.field_pol
        cfg.field_omega = self.field_omega
        cfg.field_t0 = self.field_t0
        cfg.field_sigma = self.field_sigma
        cfg.field_chirp = self.field_chirp
        cfg.field_phase = self.field_phase
        cfg.damp_gamma = self.damp_gamma
        cfg.ehrenfest = 1 if self.ehrenfest else 0
        cfg.nuc_stride = self.nuc_stride
        cfg.scf_tol = self.scf_tol
        cfg.df_chunk = self.df_chunk
        cfg.eig_cut = self.eig_cut
        cfg.norm_cut = self.norm_cut
        cfg.im_cut = self.im_cut
        cfg.xc_dens_cut = self.xc_dens_cut
        cfg.nthreads = nthreads
        if self.vel_init is not None:
            cfg.vel_init = _as_f64_ptr(self.vel_init)

        time_arr = np.zeros(n_pts, dtype=np.float64)
        dip_arr = np.zeros((n_pts, 3), dtype=np.float64)
        ene_arr = np.zeros(n_pts, dtype=np.float64)
        kin_arr = np.zeros(n_pts, dtype=np.float64)
        fld_arr = np.zeros((n_pts, 3), dtype=np.float64)
        freq_arr = np.zeros(n_freq, dtype=np.float64)
        sig_arr = np.zeros(n_freq, dtype=np.float64)
        str_arr = np.zeros(n_freq, dtype=np.float64)
        hhg_arr = np.zeros(n_freq, dtype=np.float64)
        dm_re = np.zeros((nao, nao), dtype=np.float64)
        dm_im = np.zeros((nao, nao), dtype=np.float64)
        xyz_traj = np.zeros((n_pts, natm, 3), dtype=np.float64) if self.ehrenfest else None
        vel_traj = np.zeros((n_pts, natm, 3), dtype=np.float64) if self.ehrenfest else None

        res = ffi.gdft_rt_res()
        res.time = _as_f64_ptr(time_arr)
        res.dipole = _as_f64_ptr(dip_arr)
        res.energy = _as_f64_ptr(ene_arr)
        res.kin_energy = _as_f64_ptr(kin_arr)
        res.field = _as_f64_ptr(fld_arr)
        res.freq = _as_f64_ptr(freq_arr)
        res.sigma = _as_f64_ptr(sig_arr)
        res.strength = _as_f64_ptr(str_arr)
        res.hhg = _as_f64_ptr(hhg_arr)
        res.dm_re = _as_f64_ptr(dm_re)
        res.dm_im = _as_f64_ptr(dm_im)
        if xyz_traj is not None and vel_traj is not None:
            res.xyz_traj = _as_f64_ptr(xyz_traj)
            res.vel_traj = _as_f64_ptr(vel_traj)

        try:
            rc = lib.gdft_rt_run(ctypes.byref(job), ctypes.byref(cfg), ctypes.byref(res))
        finally:
            if func is not None:
                require_lib_gdft().gdft_func_close(func)
            del _inp, _buf
        check_rc(rc, "gdft_rt_run")

        return RTTDDFTResult(
            nao=int(res.nao),
            nocc=int(res.nocc),
            n_steps=int(res.n_steps),
            n_freq=int(res.n_freq),
            e_init=float(res.e_init),
            e_final=float(res.e_final),
            max_energy_drift=float(res.max_energy_drift),
            max_trace_err=float(res.max_trace_err),
            max_herm_err=float(res.max_herm_err),
            max_idemp_err=float(res.max_idemp_err),
            pc_unconv_steps=int(res.pc_unconv_steps),
            time=time_arr,
            dipole=dip_arr,
            energy=ene_arr,
            kin_energy=kin_arr,
            field=fld_arr,
            freq=freq_arr,
            sigma=sig_arr,
            strength=str_arr,
            hhg=hhg_arr,
            dm_re=dm_re,
            dm_im=dm_im,
            xyz_traj=xyz_traj,
            vel_traj=vel_traj,
        )

    def run(self) -> RTTDDFTResult:
        """Alias for :meth:`kernel` matching PySCF driver conventions.

        Returns:
            An :class:`RTTDDFTResult` holding trajectories, spectra, and conservation diagnostics.
        """
        return self.kernel()


def isotropic_spectrum(
    mf: _SCFBase,
    *,
    dt: float = 0.0625,
    n_steps: int = 256,
    field_amp: float = 1e-4,
    damp_gamma: float = 0.0,
    propagator: str | int = "magnus2",
    **kwargs: Any,
) -> dict[str, np.ndarray]:
    r"""Compute the orientation-averaged absorption spectrum from three orthogonal delta kicks.

    Propagates independent delta kicks along the ``x``, ``y``, and ``z`` axes and
    returns the isotropic average :math:`\tfrac{1}{3}(S_x + S_y + S_z)` and cross-section
    ``(1/3)(sigma_x + sigma_y + sigma_z)``.

    Args:
        mf: Closed-shell ``RHF`` or ``RKS`` mean-field driver object.
        dt: Electronic time step in atomic units.
        n_steps: Number of propagation steps.
        field_amp: :math:`\delta`-kick amplitude in atomic units.
        damp_gamma: Exponential damping rate in atomic units.
        propagator: Unitary propagator (``'magnus2'`` or ``'etrs'``).
        **kwargs: Additional keyword arguments forwarded to :class:`RTTDDFT`.

    Returns:
        Dictionary with keys ``'freq'``, ``'sigma'``, and ``'strength'``.
    """
    axes = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    sigma_sum: np.ndarray | None = None
    strength_sum: np.ndarray | None = None
    freq_out: np.ndarray | None = None
    for pol in axes:
        res = RTTDDFT(
            mf,
            dt=dt,
            n_steps=n_steps,
            field_type="delta",
            field_amp=field_amp,
            field_pol=pol,
            damp_gamma=damp_gamma,
            propagator=propagator,
            **kwargs,
        ).kernel()
        freq_out = res.freq
        sigma_sum = res.sigma.copy() if sigma_sum is None else sigma_sum + res.sigma
        strength_sum = res.strength.copy() if strength_sum is None else strength_sum + res.strength
    assert freq_out is not None and sigma_sum is not None and strength_sum is not None
    return {
        "freq": freq_out,
        "sigma": sigma_sum / 3.0,
        "strength": strength_sum / 3.0,
    }


__all__ = [
    "ETRS",
    "FIELD_CW",
    "FIELD_DELTA",
    "FIELD_GAUSS",
    "MAGNUS2",
    "RTTDDFT",
    "RTTDDFTResult",
    "field_eval",
    "isotropic_spectrum",
    "spectrum",
]
