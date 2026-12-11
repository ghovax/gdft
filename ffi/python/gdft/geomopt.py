r"""Geometry optimization, transition states, IRC, and PES scans mirroring pyscf.geomopt + Gaussian extensions.

All internal coordinates, energies, gradients, and reaction-path steps are returned in atomic units (bohr, Hartree, :math:`\mathrm{Hartree}/\mathrm{bohr}`).
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np

from . import _ffi as ffi
from ._bridge import ANG_PER_BOHR, copy_double_ptr, require_lib_gdft
from .errors import GDFTError, check_rc
from .gto import Mole
from .scf import _SCFBase


class Optimizer:
    """Internal-coordinate geometry and transition-state optimizer backed by C11 gdft_opt_run."""

    def __init__(
        self,
        mf: _SCFBase,
        *,
        ts: bool = False,
        conical: bool = False,
        max_steps: int = 100,
        max_step: float = 0.0,
        fmax: float = 0.0,
        frms: float = 0.0,
        calcfc: int = 0,
        root: int = 0,
        root_tda: bool = False,
        mods: list[ffi.gdft_mod] | None = None,
        use_gpr: bool = False,
        mlip_fn: Any = None,
        mlip_prerelax: int = 0,
    ) -> None:
        self.mf = mf
        self.mol = mf.mol
        self.ts = bool(ts)
        self.conical = bool(conical)
        self.max_steps = int(max_steps)
        self.max_step = float(max_step)
        self.fmax = float(fmax)
        self.frms = float(frms)
        self.calcfc = int(calcfc)
        self.root = int(root)
        self.root_tda = bool(root_tda)
        self.mods = mods or []
        self.use_gpr = bool(use_gpr)
        self.mlip_fn = mlip_fn
        self.mlip_prerelax = int(mlip_prerelax)

        self.converged: bool = False
        self.nsteps: int = 0
        self.e_tot: float = 0.0
        self.grad_max: float = 0.0
        self.xyz_bohr: np.ndarray | None = None
        self.grad: np.ndarray | None = None
        self.mol_eq: Mole | None = None

    def kernel(self, guess: _SCFBase | None = None) -> Mole:
        """Run geometry or transition-state optimization and return the converged ``Mole``."""
        self.mf.validate()
        if self.use_gpr or self.mlip_fn is not None:
            from .ad import _c_job_mf

            lib = require_lib_gdft()
            lib = require_lib_gdft()
            job, _inp, func, _buf = _c_job_mf(self.mf, nthreads=max(1, int(self.mf.nthreads or 1)))
            try:
                natm = self.mol.natm
                xyz_out = np.zeros((natm, 3), dtype=np.float64)
                grad_out = np.zeros((natm, 3), dtype=np.float64)
                res = ffi.gdft_res()
                res.grad = grad_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
                if self.mlip_fn is not None:
                    cb_type = ctypes.CFUNCTYPE(
                        ctypes.c_int,
                        ctypes.c_int,
                        ctypes.POINTER(ctypes.c_int),
                        ctypes.POINTER(ctypes.c_double),
                        ctypes.POINTER(ctypes.c_double),
                        ctypes.POINTER(ctypes.c_double),
                        ctypes.c_void_p,
                    )

                    def _wrap_mlip(n_a: int, z_p: Any, x_p: Any, e_p: Any, g_p: Any, _ctx: Any) -> int:
                        del z_p
                        coords = np.ctypeslib.as_array(x_p, shape=(n_a, 3)).copy()
                        e_val, g_val = self.mlip_fn(coords)
                        e_p[0] = float(e_val)
                        g_arr = np.ascontiguousarray(g_val, dtype=np.float64).reshape(n_a * 3)
                        ctypes.memmove(g_p, g_arr.ctypes.data, n_a * 3 * 8)
                        return 0

                    c_cb = cb_type(_wrap_mlip)
                    mcfg = ffi.gdft_mlip_opt_cfg()
                    mcfg.max_steps = self.max_steps
                    mcfg.fmax_tol = self.fmax if self.fmax > 0.0 else 4.5e-4
                    mcfg.mlip = ctypes.cast(c_cb, ctypes.c_void_p)
                    mcfg.mlip_prerelax = self.mlip_prerelax if self.mlip_prerelax > 0 else 5
                    mcfg.use_gpr = 1 if self.use_gpr else 0
                    rc = lib.gdft_opt_mlip_run(
                        ctypes.byref(job),
                        ctypes.byref(mcfg),
                        xyz_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        ctypes.byref(res),
                    )
                else:
                    gcfg = ffi.gdft_opt_gpr_cfg()
                    gcfg.max_steps = self.max_steps
                    gcfg.ts = 1 if self.ts else 0
                    gcfg.fmax_tol = self.fmax if self.fmax > 0.0 else 4.5e-4
                    gcfg.trust_rad = self.max_step if self.max_step > 0.0 else 0.3
                    rc = lib.gdft_opt_gpr_run(
                        ctypes.byref(job),
                        ctypes.byref(gcfg),
                        xyz_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        ctypes.byref(res),
                    )
                if rc != 0:
                    raise GDFTError(f"GPR/MLIP geometry optimization failed (rc={rc})")
                self.converged = bool(res.converged)
                self.nsteps = int(res.steps)
                self.e_tot = float(res.energy)
                self.grad_max = float(np.max(np.abs(grad_out)))
                self.xyz_bohr = xyz_out
                self.grad = grad_out
                self.mol_eq = self.mol.set_geom_(self.xyz_bohr * ANG_PER_BOHR, unit="Angstrom", inplace=False)
                return self.mol_eq
            finally:
                lib.gdft_func_close(func)
        spec, _k1 = self.mol._c_spec()
        scfg, _k2 = self.mf._c_cfg()
        ocfg = ffi.gdft_opt_cfg()
        require_lib_gdft().gdft_opt_cfg_default(ctypes.byref(ocfg))
        ocfg.ts = 1 if self.ts else 0
        ocfg.conical = 1 if self.conical else 0
        ocfg.max_steps = self.max_steps
        ocfg.max_step = self.max_step
        if self.fmax > 0.0:
            ocfg.fmax = self.fmax
        if self.frms > 0.0:
            ocfg.frms = self.frms
        ocfg.calcfc = self.calcfc
        ocfg.root = self.root
        ocfg.root_tda = 1 if self.root_tda else 0
        mods_arr = None
        if self.mods:
            mods_arr = (ffi.gdft_mod * len(self.mods))(*self.mods)
            ocfg.mods = mods_arr
            ocfg.nmods = len(self.mods)

        out = ffi.gdft_opt_res()
        diag = ffi.gdft_diag()
        guess_ptr = ctypes.byref(guess._c_res.ckpt) if (guess is not None and guess._c_res is not None) else None
        rc = require_lib_gdft().gdft_exec_opt(
            ctypes.byref(spec),
            ctypes.byref(scfg),
            guess_ptr,
            ctypes.byref(ocfg),
            ctypes.byref(out),
            ctypes.byref(diag),
        )
        try:
            check_rc(rc, diag)
            self.converged = bool(out.converged)
            self.nsteps = int(out.nsteps)
            self.e_tot = float(out.e_tot)
            self.grad_max = float(out.grad_max)
            self.xyz_bohr = copy_double_ptr(out.xyz_out, (out.natm, 3))
            self.grad = copy_double_ptr(out.grad_out, (out.natm, 3))
            assert self.xyz_bohr is not None
            self.mol_eq = self.mol.set_geom_(self.xyz_bohr * ANG_PER_BOHR, unit="Angstrom", inplace=False)
        finally:
            require_lib_gdft().gdft_opt_res_free(ctypes.byref(out))
        assert self.mol_eq is not None
        return self.mol_eq

    def __repr__(self) -> str:
        return f"<gdft.geomopt.Optimizer ts={self.ts} converged={self.converged} nsteps={self.nsteps}>"

    def run(self) -> Optimizer:
        """Execute ``kernel()`` and return ``self`` for method chaining."""
        self.kernel()
        return self


def optimize(mf: _SCFBase, maxsteps: int = 100, **kwargs: Any) -> Mole:
    """Optimize geometry and return the relaxed Mole (exact mirror of pyscf.geomopt.optimize)."""
    steps = int(kwargs.pop("max_steps", maxsteps))
    opt = Optimizer(mf, max_steps=steps, **kwargs)
    return opt.kernel()


class IRC:
    """Mass-weighted intrinsic reaction coordinate follower backed by C11 gdft_irc_run."""

    def __init__(
        self,
        mf: _SCFBase,
        *,
        direction: int = 0,
        max_points: int = 10,
        step_size: float = 0.1,
        has_ts_or_hess: bool = False,
    ) -> None:
        self.mf = mf
        self.mol = mf.mol
        self.direction = int(direction)
        self.max_points = int(max_points)
        self.step_size = float(step_size)
        self.has_ts_or_hess = bool(has_ts_or_hess)
        self.s_pts: np.ndarray = np.empty(0, dtype=np.float64)
        self.e_pts: np.ndarray = np.empty(0, dtype=np.float64)
        self.xyz_pts: np.ndarray = np.empty((0, 0, 3), dtype=np.float64)
        self.converged: bool = False

    def kernel(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Trace the intrinsic reaction coordinate path and return ``(energies_ha, coords_bohr, arc_lengths)``."""
        self.mf.validate()
        spec, _k1 = self.mol._c_spec()
        scfg, _k2 = self.mf._c_cfg()
        icfg = ffi.gdft_irc_cfg()
        icfg.dir = self.direction
        icfg.max_points = self.max_points
        icfg.step_size = self.step_size
        out = ffi.gdft_irc_res()
        diag = ffi.gdft_diag()
        rc = require_lib_gdft().gdft_exec_irc(
            ctypes.byref(spec),
            ctypes.byref(scfg),
            ctypes.byref(icfg),
            1 if self.has_ts_or_hess else 0,
            ctypes.byref(out),
            ctypes.byref(diag),
        )
        try:
            check_rc(rc, diag)
            self.converged = bool(out.converged)
            n = int(out.npts)
            self.s_pts = copy_double_ptr(out.s_pts, (n,)) if n > 0 else np.empty(0)
            self.e_pts = copy_double_ptr(out.e_pts, (n,)) if n > 0 else np.empty(0)
            self.xyz_pts = copy_double_ptr(out.xyz_pts, (n, out.natm, 3)) if n > 0 else np.empty((0, out.natm, 3))
        finally:
            require_lib_gdft().gdft_irc_res_free(ctypes.byref(out))
        assert self.s_pts is not None and self.e_pts is not None and self.xyz_pts is not None
        return self.s_pts, self.e_pts, self.xyz_pts


class Scan:
    """Rigid or relaxed internal-coordinate PES scan backed by C11 gdft_scan_run."""

    def __init__(
        self,
        mf: _SCFBase,
        mods: list[ffi.gdft_mod],
        *,
        relaxed: bool = False,
        max_cycle: int = 0,
        gtol: float = 0.0,
    ) -> None:
        self.mf = mf
        self.mol = mf.mol
        self.mods = mods
        self.relaxed = bool(relaxed)
        self.max_cycle = int(max_cycle)
        self.gtol = float(gtol)
        self.coords: np.ndarray = np.empty(0, dtype=np.float64)
        self.energies: np.ndarray = np.empty(0, dtype=np.float64)
        self.xyz_pts: np.ndarray = np.empty((0, 0, 3), dtype=np.float64)

    def kernel(self) -> tuple[np.ndarray, np.ndarray]:
        """Run the relaxed or rigid potential-energy surface scan and return ``(energies_ha, coords_bohr)``."""
        self.mf.validate()
        spec, _k1 = self.mol._c_spec()
        scfg, _k2 = self.mf._c_cfg()
        sc = ffi.gdft_scan_cfg()
        sc.relaxed = 1 if self.relaxed else 0
        mods_arr = (ffi.gdft_mod * len(self.mods))(*self.mods) if self.mods else None
        sc.mods = mods_arr
        sc.nmods = len(self.mods)
        sc.max_cycle = int(self.max_cycle)
        sc.gtol = float(self.gtol)
        out = ffi.gdft_scan_res()
        diag = ffi.gdft_diag()
        rc = require_lib_gdft().gdft_exec_scan(
            ctypes.byref(spec),
            ctypes.byref(scfg),
            ctypes.byref(sc),
            ctypes.byref(out),
            ctypes.byref(diag),
        )
        try:
            check_rc(rc, diag)
            n = int(out.npts)
            self.coords = copy_double_ptr(out.coords, (n,)) if n > 0 else np.empty(0)
            self.energies = copy_double_ptr(out.energies, (n,)) if n > 0 else np.empty(0)
            self.xyz_pts = copy_double_ptr(out.xyz_pts, (n, out.natm, 3)) if n > 0 else np.empty((0, out.natm, 3))
        finally:
            require_lib_gdft().gdft_scan_res_free(ctypes.byref(out))
        assert self.coords is not None and self.energies is not None
        return self.coords, self.energies


def bond_scan_mod(atom_i: int, atom_j: int, nsteps: int, step_bohr: float) -> ffi.gdft_mod:
    """Create a gdft_mod descriptor for a bond-length scan (0-based atom indices)."""
    m = ffi.gdft_mod()
    m.kind = ord("B")
    m.atm[0] = int(atom_i)
    m.atm[1] = int(atom_j)
    m.nsteps = int(nsteps)
    m.step = float(step_bohr)
    return m


def angle_scan_mod(atom_i: int, atom_j: int, atom_k: int, nsteps: int, step_rad: float) -> ffi.gdft_mod:
    """Create a gdft_mod descriptor for a bond-angle scan (0-based atom indices, step in radians)."""
    m = ffi.gdft_mod()
    m.kind = ord("A")
    m.atm[0] = int(atom_i)
    m.atm[1] = int(atom_j)
    m.atm[2] = int(atom_k)
    m.nsteps = int(nsteps)
    m.step = float(step_rad)
    return m


def dihedral_scan_mod(
    atom_i: int,
    atom_j: int,
    atom_k: int,
    atom_l: int,
    nsteps: int,
    step_rad: float,
) -> ffi.gdft_mod:
    """Create a gdft_mod descriptor for a dihedral scan (0-based atom indices, step in radians)."""
    m = ffi.gdft_mod()
    m.kind = ord("D")
    m.atm[0] = int(atom_i)
    m.atm[1] = int(atom_j)
    m.atm[2] = int(atom_k)
    m.atm[3] = int(atom_l)
    m.nsteps = int(nsteps)
    m.step = float(step_rad)
    return m


def as_pyscf_solver(mf: _SCFBase) -> Any:
    """Return a PySCF-compatible geometry-optimization solver wrapping mf.nuc_grad_method().as_scanner()."""
    g_scanner = mf.nuc_grad_method().as_scanner()

    def _solver(mol_or_geom: Any) -> tuple[float, np.ndarray]:
        return g_scanner(mol_or_geom)

    _solver.mol = mf.mol  # type: ignore[attr-defined]
    _solver.base = mf  # type: ignore[attr-defined]
    return _solver


geometric_solver = SimpleNamespace(
    optimize=optimize,
    as_pyscf_solver=as_pyscf_solver,
)
berny_solver = SimpleNamespace(
    optimize=optimize,
    as_pyscf_solver=as_pyscf_solver,
)


@dataclass
class MECIConfig:
    """Configuration for Minimum-Energy Conical Intersection optimization (``gdft_meci_cfg``)."""

    state_i: int = 0
    state_j: int = 1
    nstates: int = 2
    max_steps: int = 80
    gap_tol: float = 1e-4
    gmax_tol: float = 1e-3
    max_step: float = 0.15

    def to_c(self) -> ffi.gdft_meci_cfg:
        """Convert to a C11 ``gdft_meci_cfg`` structure."""
        c = ffi.gdft_meci_cfg()
        c.state_i = int(self.state_i)
        c.state_j = int(self.state_j)
        c.nstates = int(self.nstates)
        c.max_steps = int(self.max_steps)
        c.gap_tol = float(self.gap_tol)
        c.gmax_tol = float(self.gmax_tol)
        c.max_step = float(self.max_step)
        return c


@dataclass
class SellaConfig:
    """Configuration for Sella geodesic transition-state optimization (``gdft_sella_cfg``)."""

    dof: int = 0
    max_iter: int = 100
    diag_iter: int = 12
    nthreads: int = 0
    tol_gmax: float = 1e-6
    tol_grms: float = 3e-7
    trust_r: float = 0.15
    fd_step: float = 1e-4

    def to_c(self) -> ffi.gdft_sella_cfg:
        """Convert to a C11 ``gdft_sella_cfg`` structure."""
        c = ffi.gdft_sella_cfg()
        c.dof = int(self.dof)
        c.max_iter = int(self.max_iter)
        c.diag_iter = int(self.diag_iter)
        c.nthreads = int(self.nthreads)
        c.tol_gmax = float(self.tol_gmax)
        c.tol_grms = float(self.tol_grms)
        c.trust_r = float(self.trust_r)
        c.fd_step = float(self.fd_step)
        return c


__all__ = [
    "IRC",
    "MECIConfig",
    "Optimizer",
    "Scan",
    "SellaConfig",
    "angle_scan_mod",
    "as_pyscf_solver",
    "berny_solver",
    "bond_scan_mod",
    "dihedral_scan_mod",
    "geometric_solver",
    "optimize",
]
