r"""Non-adiabatic and enhanced-sampling molecular dynamics configurations (FSSH, MASH, AIMS, WTMetaD).

All coordinates, velocities, masses, energies, and time steps follow the atomic-unit conventions
of the underlying C11 ``gdft_*_cfg`` structures.
"""

from __future__ import annotations

import ctypes
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import _ffi as ffi

_C_DBL_P = ctypes.POINTER(ctypes.c_double)


@dataclass
class FSSHConfig:
    """Configuration for Tully Fewest-Switches Surface Hopping (``gdft_fssh_cfg``)."""

    nstates: int = 2
    init_state: int = 1
    nsteps: int = 100
    elec_substeps: int = 20
    dt_fs: float = 0.25
    edc_c: float = 0.1
    rng_seed: int = 0

    def to_c(self) -> ffi.gdft_fssh_cfg:
        """Convert to a C11 ``gdft_fssh_cfg`` structure."""
        c = ffi.gdft_fssh_cfg()
        c.nstates = int(self.nstates)
        c.init_state = int(self.init_state)
        c.nsteps = int(self.nsteps)
        c.elec_substeps = int(self.elec_substeps)
        c.dt_fs = float(self.dt_fs)
        c.edc_c = float(self.edc_c)
        c.rng_seed = int(self.rng_seed)
        return c


@dataclass
class MASHConfig:
    """Configuration for Mapping Approach to Surface Hopping (``gdft_mash_cfg``)."""

    dof: int = 1
    nstates: int = 2
    init_state: int = 1
    nsteps: int = 100
    elec_substeps: int = 20
    n_traj: int = 1
    nthreads: int = 0
    seed: int = 0
    dt: float = 10.0

    def to_c(
        self,
        *,
        mass: Any = None,
        x0: Any = None,
        v0: Any = None,
    ) -> tuple[ffi.gdft_mash_cfg, list[np.ndarray]]:
        """Convert to a C11 ``gdft_mash_cfg`` structure and keep-alive buffer list."""
        keep: list[np.ndarray] = []
        c = ffi.gdft_mash_cfg()
        c.dof = int(self.dof)
        c.nstates = int(self.nstates)
        c.init_state = int(self.init_state)
        c.nsteps = int(self.nsteps)
        c.elec_substeps = int(self.elec_substeps)
        c.n_traj = int(self.n_traj)
        c.nthreads = int(self.nthreads)
        c.seed = int(self.seed)
        c.dt = float(self.dt)
        for name, val in (("mass", mass), ("x0", x0), ("v0", v0)):
            if val is not None:
                arr = np.ascontiguousarray(val, dtype=np.float64)
                keep.append(arr)
                setattr(c, name, arr.ctypes.data_as(_C_DBL_P))
        return c, keep


@dataclass
class AIMSConfig:
    """Configuration for Ab Initio Multiple Spawning (``gdft_aims_cfg``)."""

    dof: int = 1
    nstates: int = 2
    init_state: int = 1
    nsteps: int = 100
    max_tbf: int = 32
    nthreads: int = 0
    dt: float = 10.0
    spawn_thresh: float = 0.02
    min_overlap: float = 0.6

    def to_c(
        self,
        *,
        mass: Any = None,
        alpha: Any = None,
        x0: Any = None,
        p0: Any = None,
    ) -> tuple[ffi.gdft_aims_cfg, list[np.ndarray]]:
        """Convert to a C11 ``gdft_aims_cfg`` structure and keep-alive buffer list."""
        keep: list[np.ndarray] = []
        c = ffi.gdft_aims_cfg()
        c.dof = int(self.dof)
        c.nstates = int(self.nstates)
        c.init_state = int(self.init_state)
        c.nsteps = int(self.nsteps)
        c.max_tbf = int(self.max_tbf)
        c.nthreads = int(self.nthreads)
        c.dt = float(self.dt)
        c.spawn_thresh = float(self.spawn_thresh)
        c.min_overlap = float(self.min_overlap)
        for name, val in (("mass", mass), ("alpha", alpha), ("x0", x0), ("p0", p0)):
            if val is not None:
                arr = np.ascontiguousarray(val, dtype=np.float64)
                keep.append(arr)
                setattr(c, name, arr.ctypes.data_as(_C_DBL_P))
        return c, keep


@dataclass
class WTMetaDConfig:
    """Configuration for Well-Tempered Metadynamics (``gdft_wtmetad_cfg``)."""

    dof: int = 1
    n_cv: int = 1
    nsteps: int = 1000
    deposit_stride: int = 20
    nthreads: int = 0
    dt: float = 20.0
    temp_k: float = 300.0
    delta_t_k: float = 1500.0
    hill_h0: float = 1e-3
    hill_sigma: Sequence[float] | np.ndarray | None = None
    gamma_langevin: float = 0.01
    seed: int = 0

    def to_c(
        self,
        *,
        mass: Any = None,
        x0: Any = None,
        v0: Any = None,
    ) -> tuple[ffi.gdft_wtmetad_cfg, list[np.ndarray]]:
        """Convert to a C11 ``gdft_wtmetad_cfg`` structure and keep-alive buffer list."""
        keep: list[np.ndarray] = []
        c = ffi.gdft_wtmetad_cfg()
        c.dof = int(self.dof)
        c.n_cv = int(self.n_cv)
        c.nsteps = int(self.nsteps)
        c.deposit_stride = int(self.deposit_stride)
        c.nthreads = int(self.nthreads)
        c.dt = float(self.dt)
        c.temp_k = float(self.temp_k)
        c.delta_t_k = float(self.delta_t_k)
        c.hill_h0 = float(self.hill_h0)
        c.gamma_langevin = float(self.gamma_langevin)
        c.seed = int(self.seed)
        if self.hill_sigma is not None:
            sig = np.ascontiguousarray(self.hill_sigma, dtype=np.float64)
            keep.append(sig)
            c.hill_sigma = sig.ctypes.data_as(_C_DBL_P)
        for name, val in (("mass", mass), ("x0", x0), ("v0", v0)):
            if val is not None:
                arr = np.ascontiguousarray(val, dtype=np.float64)
                keep.append(arr)
                setattr(c, name, arr.ctypes.data_as(_C_DBL_P))
        return c, keep


__all__ = ["AIMSConfig", "FSSHConfig", "MASHConfig", "WTMetaDConfig"]
