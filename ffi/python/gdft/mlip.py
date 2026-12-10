r"""Linear-scaling :math:`O(N)` spatial-hash ACE MLIP and online :math:`O(d^2)` Bayesian active-learning AIMD.

Wraps the compiled C11 float64 kernels in ``src/drv/opt/mlip.c`` (``gdft_mlip_*``) for
smooth :math:`C^2` radial+angular Atomic Cluster Expansion (ACE) descriptors, exact analytical
forces and periodic Cauchy virial stress, online Sherman-Morrison Bayesian linear
regression, predictive force uncertainties, and on-the-fly active-learning BO-AIMD or
:math:`\Delta`-ML molecular dynamics. All internal quantities use atomic units (bohr, Hartree,
:math:`\mathrm{Hartree}/\mathrm{bohr}`, :math:`\mathrm{Hartree}/\mathrm{bohr}^3`, :math:`m_e`, :math:`\hbar/E_h`).
"""

from __future__ import annotations

import ctypes
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import _ffi as ffi
from ._bridge import require_lib_gdft
from ._intor import get_blas_ptr
from ._units import AMU_ME, AU_KELVIN
from .dft import RKS
from .errors import GDFTValidationError, check_rc
from .gto import Mole
from .semiempirical import GFN2XTB

_F64_PTR = ctypes.POINTER(ctypes.c_double)
_I32_PTR = ctypes.POINTER(ctypes.c_int)
_BLAS_CACHE: Any = None


def _default_blas_ptr() -> Any:
    global _BLAS_CACHE
    if _BLAS_CACHE is None:
        _BLAS_CACHE = get_blas_ptr(Mole(atom="H 0 0 0", basis="sto-3g", spin=1).build())
    return _BLAS_CACHE


def _as_f64_arr(arr: Any, name: str, shape: tuple[int, ...] | None = None) -> np.ndarray:
    out = np.ascontiguousarray(arr, dtype=np.float64)
    if shape is not None and out.shape != shape:
        raise GDFTValidationError(
            f"{name} must have shape {shape}, got {out.shape}",
            code=ffi.GDFT_ERR_PARAM,
            field=name,
        )
    if not np.all(np.isfinite(out)):
        raise GDFTValidationError(f"{name} contains non-finite values", code=ffi.GDFT_ERR_PARAM, field=name)
    return out


def _as_i32_vec(arr: Any, name: str, length: int | None = None) -> np.ndarray:
    out = np.ascontiguousarray(arr, dtype=np.int32).ravel()
    if length is not None and out.size != length:
        raise GDFTValidationError(
            f"{name} must have length {length}, got {out.size}",
            code=ffi.GDFT_ERR_PARAM,
            field=name,
        )
    return out


def _f64_ptr(arr: np.ndarray | None) -> Any:
    if arr is None:
        return None
    return arr.ctypes.data_as(_F64_PTR)


def _i32_ptr(arr: np.ndarray | None) -> Any:
    if arr is None:
        return None
    return arr.ctypes.data_as(_I32_PTR)


@dataclass
class MLIPConfig:
    r"""Configuration parameters mirroring C11 ``gdft_mlip_cfg``.

    Attributes:
        r_cut: Radial cutoff radius in bohr (default ``8.0``).
        n_rad: Number of Chebyshev radial basis functions (default ``8``).
        l_max: Maximum angular momentum order in ``[0, 3]`` (default ``2``).
        n_species: Number of distinct chemical species indexed ``0..n_species-1`` (default ``1``).
        prior_alpha: Bayesian ridge prior precision :math:`\alpha` (default ``1e-4``).
        noise_beta: Observation noise precision :math:`\beta` (default ``1e4``).
        force_weight: Relative precision weight for force observations (default ``1.0``).
        unc_thresh: Per-atom force uncertainty trigger in :math:`\mathrm{Ha}/\mathrm{bohr}` (default ``1e-2``).
        dt_au: Molecular dynamics timestep in atomic units (default ``16.0``).
        diag_jitter: Diagonal stabilization floor for Cholesky/variance (default ``1e-12``).
        friction_au: Langevin friction in inverse atomic time units (``0.0`` for NVE).
        temp_k: Target temperature in Kelvin for Langevin dynamics (default ``300.0``).
        nthreads: OpenMP thread count (``<= 0`` uses runtime default).
        rng_seed: Deterministic PRNG seed for Langevin thermostat (default ``1``).
        det_tol: Minimum :math:`|\det(\mathbf{h})|` threshold in :math:`\mathrm{bohr}^3` (default ``1e-12``).
        hash_cap: Maximum spatial-hash table capacity, ``>= 64`` (default ``1 << 24``).
    """

    r_cut: float = 8.0
    n_rad: int = 8
    l_max: int = 2
    n_species: int = 1
    prior_alpha: float = 1e-4
    noise_beta: float = 1e4
    force_weight: float = 1.0
    unc_thresh: float = 1e-2
    dt_au: float = 16.0
    diag_jitter: float = 1e-12
    friction_au: float = 0.0
    temp_k: float = 300.0
    nthreads: int = 0
    rng_seed: int = 1
    det_tol: float = 1e-12
    hash_cap: int = 1 << 24

    @classmethod
    def c_defaults(cls) -> MLIPConfig:
        """Return an ``MLIPConfig`` populated from C11 ``gdft_mlip_cfg_init``.

        Returns:
            Configuration instance matching the centralized C11 defaults.
        """
        lib = require_lib_gdft()
        raw = ffi.gdft_mlip_cfg()
        lib.gdft_mlip_cfg_init(ctypes.byref(raw))
        return cls(
            r_cut=float(raw.r_cut),
            n_rad=int(raw.n_rad),
            l_max=int(raw.l_max),
            n_species=int(raw.n_species),
            prior_alpha=float(raw.prior_alpha),
            noise_beta=float(raw.noise_beta),
            force_weight=float(raw.force_weight),
            unc_thresh=float(raw.unc_thresh),
            dt_au=float(raw.dt_au),
            diag_jitter=float(raw.diag_jitter),
            friction_au=float(raw.friction_au),
            temp_k=float(raw.temp_k),
            nthreads=int(raw.nthreads),
            rng_seed=int(raw.rng_seed),
            det_tol=float(raw.det_tol),
            hash_cap=int(raw.hash_cap),
        )

    def c_struct(self) -> Any:
        """Convert this configuration to a C11 ``gdft_mlip_cfg`` ctypes struct.

        Returns:
            Populated ``ffi.gdft_mlip_cfg`` instance.
        """
        raw = ffi.gdft_mlip_cfg()
        raw.r_cut = float(self.r_cut)
        raw.n_rad = int(self.n_rad)
        raw.l_max = int(self.l_max)
        raw.n_species = int(self.n_species)
        raw.prior_alpha = float(self.prior_alpha)
        raw.noise_beta = float(self.noise_beta)
        raw.force_weight = float(self.force_weight)
        raw.unc_thresh = float(self.unc_thresh)
        raw.dt_au = float(self.dt_au)
        raw.diag_jitter = float(self.diag_jitter)
        raw.friction_au = float(self.friction_au)
        raw.temp_k = float(self.temp_k)
        raw.nthreads = int(self.nthreads)
        raw.rng_seed = int(self.rng_seed)
        raw.det_tol = float(self.det_tol)
        raw.hash_cap = int(self.hash_cap)
        return raw


class ACEModel:
    """Linear-scaling :math:`O(N)` ACE interatomic potential with online :math:`O(d^2)` Bayesian learning.

    Attributes:
        cfg: Active ``MLIPConfig`` controlling basis, cutoff, and Bayesian hyperparameters.
        species_map: Optional mapping from atomic number Z to compact species index.
        weights: Posterior mean linear weights of shape ``(dim,)``.
        cov: Posterior covariance matrix of shape ``(dim, dim)``.
        n_frames: Number of atomic frames incorporated via ``update_frame``.
    """

    def __init__(
        self,
        cfg: MLIPConfig | None = None,
        species_z: Sequence[int] | None = None,
    ) -> None:
        """Initialize an ACE Bayesian linear potential.

        Args:
            cfg: Optional ``MLIPConfig`` (defaults to ``MLIPConfig.c_defaults()``).
            species_z: Optional ordered sequence of unique atomic numbers (e.g. ``(1, 8)``);
                when provided, ``cfg.n_species`` is set to ``len(species_z)``.
        """
        self.cfg: MLIPConfig = cfg if cfg is not None else MLIPConfig.c_defaults()
        self.species_map: dict[int, int] | None = None
        if species_z is not None:
            uniq = tuple(dict.fromkeys(int(z) for z in species_z))
            if not uniq:
                raise GDFTValidationError("species_z must be non-empty", code=ffi.GDFT_ERR_PARAM, field="species_z")
            self.species_map = {z: i for i, z in enumerate(uniq)}
            self.cfg.n_species = len(uniq)
        d = self.dim
        self.weights: np.ndarray = np.zeros(d, dtype=np.float64)
        self.cov: np.ndarray = np.zeros((d, d), dtype=np.float64)
        self.n_frames: int = 0
        self.reset()

    @property
    def dim(self) -> int:
        """Total ACE linear feature dimension ``d`` across all species.

        Returns:
            Positive feature count computed by C11 ``gdft_mlip_dim``.
        """
        lib = require_lib_gdft()
        raw = self.cfg.c_struct()
        d = int(lib.gdft_mlip_dim(ctypes.byref(raw)))
        if d <= 0:
            raise GDFTValidationError("invalid MLIPConfig parameters", code=ffi.GDFT_ERR_PARAM, field="cfg")
        return d

    def species_indices(self, species: Sequence[int] | np.ndarray) -> np.ndarray:
        """Convert atomic numbers or species indices to contiguous ``int32`` indices.

        Args:
            species: Sequence of atomic numbers (when ``species_map`` is set) or species indices.

        Returns:
            Contiguous ``int32`` array of species indices in ``[0, cfg.n_species)``.
        """
        arr = _as_i32_vec(species, "species")
        if self.species_map is None:
            return arr
        try:
            mapped = [self.species_map[int(z)] for z in arr]
        except KeyError as exc:
            raise GDFTValidationError(
                f"unregistered atomic number {exc.args[0]}", code=ffi.GDFT_ERR_PARAM, field="species"
            ) from exc
        return np.asarray(mapped, dtype=np.int32)

    def reset(self) -> None:
        """Reset posterior mean to zero and covariance to ``(1 / prior_alpha) * I_d``."""
        lib = require_lib_gdft()
        raw = self.cfg.c_struct()
        d = self.dim
        if self.weights.shape != (d,):
            self.weights = np.zeros(d, dtype=np.float64)
        if self.cov.shape != (d, d):
            self.cov = np.zeros((d, d), dtype=np.float64)
        rc = lib.gdft_mlip_bayes_init(ctypes.byref(raw), _f64_ptr(self.weights), _f64_ptr(self.cov))
        check_rc(rc)
        self.n_frames = 0

    def descriptors(
        self,
        species: Sequence[int] | np.ndarray,
        xyz: np.ndarray,
        cell: np.ndarray | None = None,
        *,
        want_atom: bool = False,
        want_phi_e: bool = True,
        want_phi_f: bool = False,
    ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        """Compute :math:`O(N)` spatial-hash ACE descriptors and optional force design matrix.

        Args:
            species: Per-atom species indices or atomic numbers, length ``natm``.
            xyz: Atomic Cartesian coordinates in bohr, shape ``(natm, 3)``.
            cell: Optional 3x3 row-major lattice matrix in bohr (``None`` for open BC).
            want_atom: Whether to return per-atom descriptors of shape ``(natm, d / n_species)``.
            want_phi_e: Whether to return total energy feature vector of shape ``(d,)``.
            want_phi_f: Whether to return force design matrix of shape ``(3 * natm, d)``.

        Returns:
            Tuple ``(desc_atom, phi_e, phi_f)`` where disabled outputs are ``None``.
        """
        lib = require_lib_gdft()
        xyz_c = _as_f64_arr(xyz, "xyz")
        if xyz_c.ndim != 2 or xyz_c.shape[1] != 3 or xyz_c.shape[0] < 1:
            raise GDFTValidationError("xyz must have shape (natm, 3)", code=ffi.GDFT_ERR_PARAM, field="xyz")
        natm = int(xyz_c.shape[0])
        sp_c = self.species_indices(species)
        if sp_c.size != natm:
            raise GDFTValidationError("species length must match natm", code=ffi.GDFT_ERR_PARAM, field="species")
        cell_c = _as_f64_arr(cell, "cell", shape=(3, 3)) if cell is not None else None

        d = self.dim
        d_sp = d // self.cfg.n_species
        desc_atom = np.empty((natm, d_sp), dtype=np.float64) if want_atom else None
        phi_e = np.empty(d, dtype=np.float64) if want_phi_e else None
        phi_f = np.empty((3 * natm, d), dtype=np.float64) if want_phi_f else None
        raw = self.cfg.c_struct()

        rc = lib.gdft_mlip_desc(
            ctypes.byref(raw),
            natm,
            _i32_ptr(sp_c),
            _f64_ptr(xyz_c),
            _f64_ptr(cell_c),
            _f64_ptr(desc_atom),
            _f64_ptr(phi_e),
            _f64_ptr(phi_f),
        )
        check_rc(rc)
        return desc_atom, phi_e, phi_f

    def eval(
        self,
        species: Sequence[int] | np.ndarray,
        xyz: np.ndarray,
        cell: np.ndarray | None = None,
        *,
        want_forces: bool = True,
        want_stress: bool = False,
    ) -> tuple[float, np.ndarray | None, np.ndarray | None]:
        r"""Evaluate :math:`O(N)` ACE energy, analytical forces, and optional virial stress.

        Args:
            species: Per-atom species indices or atomic numbers, length ``natm``.
            xyz: Atomic Cartesian coordinates in bohr, shape ``(natm, 3)``.
            cell: Optional 3x3 row-major lattice matrix in bohr (``None`` for open BC).
            want_forces: Whether to compute analytical forces :math:`-\mathrm{d}E/\mathrm{d}\mathbf{R}` in :math:`\mathrm{Ha}/\mathrm{bohr}`.
            want_stress: Whether to compute Cauchy virial stress in :math:`\mathrm{Ha}/\mathrm{bohr}^3` (periodic)
                or raw virial tensor (open BC).

        Returns:
            Tuple ``(energy, forces, stress)`` in atomic units.
        """
        lib = require_lib_gdft()
        xyz_c = _as_f64_arr(xyz, "xyz")
        if xyz_c.ndim != 2 or xyz_c.shape[1] != 3 or xyz_c.shape[0] < 1:
            raise GDFTValidationError("xyz must have shape (natm, 3)", code=ffi.GDFT_ERR_PARAM, field="xyz")
        natm = int(xyz_c.shape[0])
        sp_c = self.species_indices(species)
        if sp_c.size != natm:
            raise GDFTValidationError("species length must match natm", code=ffi.GDFT_ERR_PARAM, field="species")
        cell_c = _as_f64_arr(cell, "cell", shape=(3, 3)) if cell is not None else None
        w_c = _as_f64_arr(self.weights, "weights", shape=(self.dim,))

        e_out = ctypes.c_double(0.0)
        f_out = np.empty((natm, 3), dtype=np.float64) if want_forces else None
        s_out = np.empty((3, 3), dtype=np.float64) if want_stress else None
        raw = self.cfg.c_struct()

        rc = lib.gdft_mlip_eval(
            ctypes.byref(raw),
            natm,
            _i32_ptr(sp_c),
            _f64_ptr(xyz_c),
            _f64_ptr(cell_c),
            _f64_ptr(w_c),
            ctypes.byref(e_out),
            _f64_ptr(f_out),
            _f64_ptr(s_out),
        )
        check_rc(rc)
        return float(e_out.value), f_out, s_out

    def update(
        self,
        phi_rows: np.ndarray,
        targets: np.ndarray,
        precisions: np.ndarray | None = None,
        *,
        blas_ptr: Any = None,
    ) -> None:
        r"""Apply online :math:`O(n_{\text{obs}}\,d^2)` Sherman-Morrison Bayesian ridge updates in place.

        Args:
            phi_rows: Observation feature matrix of shape ``(n_obs, d)``.
            targets: Target scalar observations of shape ``(n_obs,)``.
            precisions: Optional per-observation noise precisions of shape ``(n_obs,)``.
            blas_ptr: Optional C ``gdft_blas *`` dispatch pointer.
        """
        lib = require_lib_gdft()
        d = self.dim
        phi_c = _as_f64_arr(phi_rows, "phi_rows")
        if phi_c.ndim != 2 or phi_c.shape[1] != d:
            raise GDFTValidationError(
                f"phi_rows must have shape (n_obs, {d})", code=ffi.GDFT_ERR_PARAM, field="phi_rows"
            )
        n_obs = int(phi_c.shape[0])
        tgt_c = _as_f64_arr(targets, "targets", shape=(n_obs,))
        prec_c = _as_f64_arr(precisions, "precisions", shape=(n_obs,)) if precisions is not None else None
        raw = self.cfg.c_struct()

        bp = blas_ptr if blas_ptr is not None else _default_blas_ptr()
        rc = lib.gdft_mlip_bayes_update(
            bp,
            ctypes.byref(raw),
            n_obs,
            _f64_ptr(phi_c),
            _f64_ptr(tgt_c),
            _f64_ptr(prec_c),
            _f64_ptr(self.weights),
            _f64_ptr(self.cov),
        )
        check_rc(rc)

    def update_frame(
        self,
        species: Sequence[int] | np.ndarray,
        xyz: np.ndarray,
        energy: float,
        forces: np.ndarray | None = None,
        cell: np.ndarray | None = None,
        *,
        blas_ptr: Any = None,
    ) -> None:
        r"""Incorporate one atomic frame (energy and optional forces) via :math:`O(d^2)` online update.

        Args:
            species: Per-atom species indices or atomic numbers, length ``natm``.
            xyz: Atomic Cartesian coordinates in bohr, shape ``(natm, 3)``.
            energy: Reference total energy (or :math:`\Delta`-ML energy) in Hartree.
            forces: Optional reference atomic forces in :math:`\mathrm{Ha}/\mathrm{bohr}`, shape ``(natm, 3)``.
            cell: Optional 3x3 row-major lattice matrix in bohr (``None`` for open BC).
            blas_ptr: Optional C ``gdft_blas *`` dispatch pointer.
        """
        lib = require_lib_gdft()
        xyz_c = _as_f64_arr(xyz, "xyz")
        if xyz_c.ndim != 2 or xyz_c.shape[1] != 3 or xyz_c.shape[0] < 1:
            raise GDFTValidationError("xyz must have shape (natm, 3)", code=ffi.GDFT_ERR_PARAM, field="xyz")
        natm = int(xyz_c.shape[0])
        sp_c = self.species_indices(species)
        if sp_c.size != natm:
            raise GDFTValidationError("species length must match natm", code=ffi.GDFT_ERR_PARAM, field="species")
        cell_c = _as_f64_arr(cell, "cell", shape=(3, 3)) if cell is not None else None
        f_c = _as_f64_arr(forces, "forces", shape=(natm, 3)) if forces is not None else None
        raw = self.cfg.c_struct()

        bp = blas_ptr if blas_ptr is not None else _default_blas_ptr()
        rc = lib.gdft_mlip_bayes_frame(
            bp,
            ctypes.byref(raw),
            natm,
            _i32_ptr(sp_c),
            _f64_ptr(xyz_c),
            _f64_ptr(cell_c),
            float(energy),
            _f64_ptr(f_c),
            _f64_ptr(self.weights),
            _f64_ptr(self.cov),
        )
        check_rc(rc)
        self.n_frames += 1

    def solve_batch(
        self,
        phi_rows: np.ndarray,
        targets: np.ndarray,
        precisions: np.ndarray | None = None,
        *,
        blas_ptr: Any = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Solve batch Bayesian ridge regression via C11 Cholesky factorization.

        Args:
            phi_rows: Observation feature matrix of shape ``(n_obs, d)``.
            targets: Target scalar observations of shape ``(n_obs,)``.
            precisions: Optional per-observation noise precisions of shape ``(n_obs,)``.
            blas_ptr: Optional C ``gdft_blas *`` dispatch pointer.

        Returns:
            Tuple ``(weights, cov)`` with shapes ``(d,)`` and ``(d, d)``.
        """
        lib = require_lib_gdft()
        d = self.dim
        phi_c = _as_f64_arr(phi_rows, "phi_rows")
        if phi_c.ndim != 2 or phi_c.shape[1] != d:
            raise GDFTValidationError(
                f"phi_rows must have shape (n_obs, {d})", code=ffi.GDFT_ERR_PARAM, field="phi_rows"
            )
        n_obs = int(phi_c.shape[0])
        tgt_c = _as_f64_arr(targets, "targets", shape=(n_obs,))
        prec_c = _as_f64_arr(precisions, "precisions", shape=(n_obs,)) if precisions is not None else None
        w_out = np.empty(d, dtype=np.float64)
        cov_out = np.empty((d, d), dtype=np.float64)
        raw = self.cfg.c_struct()

        bp = blas_ptr if blas_ptr is not None else _default_blas_ptr()
        rc = lib.gdft_mlip_bayes_solve(
            bp,
            ctypes.byref(raw),
            n_obs,
            _f64_ptr(phi_c),
            _f64_ptr(tgt_c),
            _f64_ptr(prec_c),
            _f64_ptr(w_out),
            _f64_ptr(cov_out),
        )
        check_rc(rc)
        self.weights = w_out
        self.cov = cov_out
        return w_out, cov_out

    def uncertainty(
        self,
        species: Sequence[int] | np.ndarray,
        xyz: np.ndarray,
        cell: np.ndarray | None = None,
        *,
        want_energy_var: bool = True,
        want_force_unc: bool = True,
        blas_ptr: Any = None,
    ) -> tuple[float | None, np.ndarray | None]:
        r"""Compute Bayesian predictive energy variance and per-atom force uncertainty.

        Args:
            species: Per-atom species indices or atomic numbers, length ``natm``.
            xyz: Atomic Cartesian coordinates in bohr, shape ``(natm, 3)``.
            cell: Optional 3x3 row-major lattice matrix in bohr (``None`` for open BC).
            want_energy_var: Whether to return predictive energy variance in :math:`\mathrm{Ha}^2`.
            want_force_unc: Whether to return per-atom force std dev in :math:`\mathrm{Ha}/\mathrm{bohr}`.
            blas_ptr: Optional C ``gdft_blas *`` dispatch pointer.

        Returns:
            Tuple ``(energy_var, force_unc)`` where disabled outputs are ``None``.
        """
        lib = require_lib_gdft()
        xyz_c = _as_f64_arr(xyz, "xyz")
        if xyz_c.ndim != 2 or xyz_c.shape[1] != 3 or xyz_c.shape[0] < 1:
            raise GDFTValidationError("xyz must have shape (natm, 3)", code=ffi.GDFT_ERR_PARAM, field="xyz")
        natm = int(xyz_c.shape[0])
        sp_c = self.species_indices(species)
        if sp_c.size != natm:
            raise GDFTValidationError("species length must match natm", code=ffi.GDFT_ERR_PARAM, field="species")
        cell_c = _as_f64_arr(cell, "cell", shape=(3, 3)) if cell is not None else None
        cov_c = _as_f64_arr(self.cov, "cov", shape=(self.dim, self.dim))

        evar = ctypes.c_double(0.0)
        func = np.empty(natm, dtype=np.float64) if want_force_unc else None
        raw = self.cfg.c_struct()

        bp = blas_ptr if blas_ptr is not None else _default_blas_ptr()
        rc = lib.gdft_mlip_bayes_unc(
            bp,
            ctypes.byref(raw),
            natm,
            _i32_ptr(sp_c),
            _f64_ptr(xyz_c),
            _f64_ptr(cell_c),
            _f64_ptr(cov_c),
            ctypes.byref(evar) if want_energy_var else None,
            _f64_ptr(func),
        )
        check_rc(rc)
        return (float(evar.value) if want_energy_var else None), func


@dataclass
class ActiveMDResult:
    r"""In-memory trajectory output from ``ActiveLearningMD.run``.

    Attributes:
        positions: Atomic coordinates in bohr, shape ``(n_steps + 1, natm, 3)``.
        velocities: Atomic velocities in bohr/au, shape ``(n_steps + 1, natm, 3)``.
        energies_pot: Potential energies in Hartree, shape ``(n_steps + 1,)``.
        energies_kin: Kinetic energies in Hartree, shape ``(n_steps + 1,)``.
        energies_tot: Total energies ``e_pot + e_kin`` in Hartree, shape ``(n_steps + 1,)``.
        max_unc: Maximum per-atom force uncertainty in :math:`\mathrm{Ha}/\mathrm{bohr}`, shape ``(n_steps + 1,)``.
        dft_mask: Boolean mask indicating steps where the exact oracle was invoked.
        dft_calls: Total number of exact oracle evaluations.
        mlip_calls: Total number of pure MLIP steps (without oracle evaluation).
    """

    positions: np.ndarray
    velocities: np.ndarray
    energies_pot: np.ndarray
    energies_kin: np.ndarray
    energies_tot: np.ndarray
    max_unc: np.ndarray
    dft_mask: np.ndarray
    dft_calls: int
    mlip_calls: int


def make_dft_oracle(
    mol: Mole,
    xc: str = "pbe",
    *,
    nthreads: int = 0,
) -> Callable[[np.ndarray], tuple[float, np.ndarray]]:
    """Build an exact ``libgdft`` RKS DFT energy and force oracle callable.

    Args:
        mol: Reference ``gdft.gto.Mole`` defining atoms, basis, charge, and spin.
        xc: Exchange-correlation functional name (default ``"pbe"``).
        nthreads: OpenMP thread count (``0`` uses runtime default).

    Returns:
        Callable mapping coordinates ``xyz`` (bohr, shape ``(natm, 3)``) to
        ``(energy_ha, forces_ha_bohr)``.
    """
    symbols = [mol.atom_symbol(i) for i in range(mol.natm)]

    def _oracle(xyz_bohr: np.ndarray) -> tuple[float, np.ndarray]:
        geom = [(symbols[i], tuple(float(c) for c in xyz_bohr[i])) for i in range(mol.natm)]
        m = Mole()
        m.atom = geom
        m.basis = mol.basis
        m.charge = mol.charge
        m.spin = mol.spin
        m.unit = "Bohr"
        m.ecp = mol.ecp
        m.cart = mol.cart
        m.build()
        mf = RKS(m, xc=xc)
        if nthreads > 0:
            mf.nthreads = nthreads
        e_tot = float(mf.kernel())
        grad = np.asarray(mf.nuc_grad_method().kernel(), dtype=np.float64)
        return e_tot, -grad

    return _oracle


def make_xtb_baseline(
    mol: Mole,
    *,
    nthreads: int = 0,
) -> Callable[[np.ndarray], tuple[float, np.ndarray]]:
    r"""Build a fast GFN2-xTB baseline energy and force callable for :math:`\Delta`-ML AIMD.

    Args:
        mol: Reference ``gdft.gto.Mole`` defining atoms, charge, and spin.
        nthreads: OpenMP thread count (``0`` uses runtime default).

    Returns:
        Callable mapping coordinates ``xyz`` (bohr, shape ``(natm, 3)``) to
        ``(energy_ha, forces_ha_bohr)``.
    """
    symbols = [mol.atom_symbol(i) for i in range(mol.natm)]

    def _baseline(xyz_bohr: np.ndarray) -> tuple[float, np.ndarray]:
        geom = [(symbols[i], tuple(float(c) for c in xyz_bohr[i])) for i in range(mol.natm)]
        m = Mole()
        m.atom = geom
        m.charge = mol.charge
        m.spin = mol.spin
        m.unit = "Bohr"
        m.build()
        xtb = GFN2XTB(m)
        if nthreads > 0:
            xtb.nthreads = nthreads
        e_tot = float(xtb.kernel())
        grad = np.asarray(xtb.nuc_grad_method().kernel(), dtype=np.float64)
        return e_tot, -grad

    return _baseline


class ActiveLearningMD:
    r"""On-the-fly active-learning BO-AIMD and :math:`\Delta`-ML molecular dynamics driver.

    Steps atomic coordinates on the fast C11 :math:`O(N)` ACE MLIP (or :math:`\Delta`-ML = baseline + ACE)
    using C11 Velocity-Verlet / BAOAB Langevin integration, invoking the exact quantum
    oracle and updating the Bayesian posterior online only when ``max(sigma_F) > unc_thresh``.
    """

    def __init__(
        self,
        model: ACEModel,
        oracle: Callable[[np.ndarray], tuple[float, np.ndarray]],
        *,
        baseline: Callable[[np.ndarray], tuple[float, np.ndarray]] | None = None,
        cell: np.ndarray | None = None,
        mol_blas: Mole | None = None,
    ) -> None:
        r"""Initialize an active-learning MD driver.

        Args:
            model: ``ACEModel`` instance used for fast prediction and uncertainty estimation.
            oracle: Exact reference callable returning ``(energy_ha, forces_ha_bohr)``.
            baseline: Optional fast baseline callable (e.g. GFN2-xTB) for :math:`\Delta`-ML mode.
            cell: Optional 3x3 lattice matrix in bohr (``None`` for open molecular BC).
            mol_blas: Optional ``Mole`` used to acquire a BLAS dispatch pointer.
        """
        self.model = model
        self.oracle = oracle
        self.baseline = baseline
        self.cell = _as_f64_arr(cell, "cell", shape=(3, 3)) if cell is not None else None
        self.blas_ptr = get_blas_ptr(mol_blas) if mol_blas is not None else _default_blas_ptr()

    def _eval_step(
        self,
        sp_c: np.ndarray,
        xyz: np.ndarray,
        init_frames: int,
    ) -> tuple[float, np.ndarray, float, bool]:
        _, f_unc = self.model.uncertainty(
            sp_c, xyz, self.cell, want_energy_var=False, want_force_unc=True, blas_ptr=self.blas_ptr
        )
        max_u = float(np.max(f_unc)) if f_unc is not None and f_unc.size > 0 else 0.0
        need_oracle = (self.model.n_frames < init_frames) or (max_u > self.model.cfg.unc_thresh)

        e_base = 0.0
        f_base = np.zeros_like(xyz)
        if self.baseline is not None:
            e_base, f_b = self.baseline(xyz)
            f_base = _as_f64_arr(f_b, "baseline_forces", shape=xyz.shape)

        if need_oracle:
            e_ref, f_r = self.oracle(xyz)
            f_ref = _as_f64_arr(f_r, "oracle_forces", shape=xyz.shape)
            self.model.update_frame(
                sp_c,
                xyz,
                float(e_ref) - float(e_base),
                f_ref - f_base,
                self.cell,
                blas_ptr=self.blas_ptr,
            )
            return float(e_ref), f_ref, max_u, True

        e_ml, f_ml, _ = self.model.eval(sp_c, xyz, self.cell, want_forces=True, want_stress=False)
        assert f_ml is not None
        return float(e_base + e_ml), f_base + f_ml, max_u, False

    def run(
        self,
        species: Sequence[int] | np.ndarray,
        xyz0: np.ndarray,
        masses_amu: Sequence[float] | np.ndarray,
        n_steps: int,
        *,
        vel0: np.ndarray | None = None,
        temp_k: float | None = None,
        init_frames: int = 1,
    ) -> ActiveMDResult:
        r"""Execute an in-memory active-learning BO-AIMD or :math:`\Delta`-ML trajectory.

        Args:
            species: Per-atom species indices or atomic numbers, length ``natm``.
            xyz0: Initial atomic coordinates in bohr, shape ``(natm, 3)``.
            masses_amu: Atomic masses in unified atomic mass units (amu), length ``natm``.
            n_steps: Number of MD steps to integrate (``n_steps >= 0``).
            vel0: Optional initial velocities in bohr/au, shape ``(natm, 3)``.
            temp_k: Optional initial Maxwell-Boltzmann temperature in Kelvin (used if ``vel0`` is ``None``).
            init_frames: Minimum initial oracle frames before pure MLIP stepping (default ``1``).

        Returns:
            ``ActiveMDResult`` containing full in-memory trajectory and call statistics.
        """
        lib = require_lib_gdft()
        xyz = _as_f64_arr(xyz0, "xyz0").copy()
        if xyz.ndim != 2 or xyz.shape[1] != 3 or xyz.shape[0] < 1:
            raise GDFTValidationError("xyz0 must have shape (natm, 3)", code=ffi.GDFT_ERR_PARAM, field="xyz0")
        natm = int(xyz.shape[0])
        if n_steps < 0:
            raise GDFTValidationError("n_steps must be non-negative", code=ffi.GDFT_ERR_PARAM, field="n_steps")
        sp_c = self.model.species_indices(species)
        if sp_c.size != natm:
            raise GDFTValidationError("species length must match natm", code=ffi.GDFT_ERR_PARAM, field="species")
        m_amu = _as_f64_arr(masses_amu, "masses_amu", shape=(natm,))
        masses_au = np.ascontiguousarray(m_amu * AMU_ME, dtype=np.float64)

        if vel0 is not None:
            vel = _as_f64_arr(vel0, "vel0", shape=(natm, 3)).copy()
        elif temp_k is not None and temp_k > 0.0:
            rng = np.random.default_rng(int(self.model.cfg.rng_seed))
            sig = np.sqrt((float(temp_k) / AU_KELVIN) / masses_au)[:, None]
            vel = np.ascontiguousarray(rng.standard_normal((natm, 3)) * sig, dtype=np.float64)
            p_cm = np.sum(masses_au[:, None] * vel, axis=0) / float(np.sum(masses_au))
            vel -= p_cm[None, :]
        else:
            vel = np.zeros((natm, 3), dtype=np.float64)

        positions = np.empty((n_steps + 1, natm, 3), dtype=np.float64)
        velocities = np.empty((n_steps + 1, natm, 3), dtype=np.float64)
        energies_pot = np.empty(n_steps + 1, dtype=np.float64)
        energies_kin = np.empty(n_steps + 1, dtype=np.float64)
        energies_tot = np.empty(n_steps + 1, dtype=np.float64)
        max_unc = np.empty(n_steps + 1, dtype=np.float64)
        dft_mask = np.zeros(n_steps + 1, dtype=bool)

        raw = self.model.cfg.c_struct()
        rng_state = ctypes.c_uint64(int(self.model.cfg.rng_seed) or 1)
        ekin_c = ctypes.c_double(0.0)

        e_pot, forces, u_max, used_dft = self._eval_step(species, xyz, init_frames)
        e_kin = float(0.5 * np.sum(masses_au[:, None] * vel * vel))
        positions[0] = xyz
        velocities[0] = vel
        energies_pot[0] = e_pot
        energies_kin[0] = e_kin
        energies_tot[0] = e_pot + e_kin
        max_unc[0] = u_max
        dft_mask[0] = used_dft

        for step in range(1, n_steps + 1):
            rc0 = lib.gdft_mlip_md_step(
                ctypes.byref(raw),
                natm,
                _f64_ptr(masses_au),
                _f64_ptr(forces),
                0,
                _f64_ptr(xyz),
                _f64_ptr(vel),
                ctypes.byref(rng_state),
                None,
            )
            check_rc(rc0)

            e_pot, forces, u_max, used_dft = self._eval_step(species, xyz, init_frames)

            rc1 = lib.gdft_mlip_md_step(
                ctypes.byref(raw),
                natm,
                _f64_ptr(masses_au),
                _f64_ptr(forces),
                1,
                _f64_ptr(xyz),
                _f64_ptr(vel),
                ctypes.byref(rng_state),
                ctypes.byref(ekin_c),
            )
            check_rc(rc1)
            e_kin = float(ekin_c.value)

            positions[step] = xyz
            velocities[step] = vel
            energies_pot[step] = e_pot
            energies_kin[step] = e_kin
            energies_tot[step] = e_pot + e_kin
            max_unc[step] = u_max
            dft_mask[step] = used_dft

        n_dft = int(np.sum(dft_mask))
        return ActiveMDResult(
            positions=positions,
            velocities=velocities,
            energies_pot=energies_pot,
            energies_kin=energies_kin,
            energies_tot=energies_tot,
            max_unc=max_unc,
            dft_mask=dft_mask,
            dft_calls=n_dft,
            mlip_calls=(n_steps + 1) - n_dft,
        )
