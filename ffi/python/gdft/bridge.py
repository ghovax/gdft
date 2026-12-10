r"""Tier-2 zero-copy :math:`O(N)` C-ABI and ecosystem bridges for libgdft.

Exposes compiled C11 float64 electronic-structure primitives (energies, forces,
stresses, virials, partial charges, force constants, and Wannier Hamiltonians) to
OpenMM, LAMMPS, Phono3py/ShengBTE, i-PI, PLUMED, ASE, and Wannier90/TREXIO without
reimplementing external force fields or post-processors.

Internal ``libgdft`` arrays use atomic units (bohr, Hartree, :math:`\mathrm{Hartree}/\mathrm{bohr}`, :math:`\mathrm{Hartree}/\mathrm{bohr}^3`); bridge methods explicitly document any external physical units.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import _ffi as ffi
from . import _units as units
from ._bridge import require_lib_gdft
from .errors import GDFTValidationError, check_rc
from .scf import _resolve_nthreads

ABI_VERSION: int = 1
UNIT_AU: int = int(ffi.GDFT_BRIDGE_UNIT_AU)
UNIT_LAMMPS: int = int(ffi.GDFT_BRIDGE_UNIT_LAMMPS)
UNIT_OPENMM: int = int(ffi.GDFT_BRIDGE_UNIT_OPENMM)
UNIT_PHONO3PY: int = int(ffi.GDFT_BRIDGE_UNIT_PHONO3PY)
UNIT_IPI: int = int(ffi.GDFT_BRIDGE_UNIT_IPI)
UNIT_PLUMED: int = int(ffi.GDFT_BRIDGE_UNIT_PLUMED)

IPI_POSDATA: int = int(ffi.GDFT_BRIDGE_IPI_POSDATA)
IPI_FORCEREADY: int = int(ffi.GDFT_BRIDGE_IPI_FORCEREADY)

CV_DIST: int = int(ffi.GDFT_BRIDGE_CV_DIST)
CV_ANGLE: int = int(ffi.GDFT_BRIDGE_CV_ANGLE)
CV_COORD: int = int(ffi.GDFT_BRIDGE_CV_COORD)

_CV_NAME_MAP: dict[str, int] = {
    "dist": CV_DIST,
    "distance": CV_DIST,
    "angle": CV_ANGLE,
    "coord": CV_COORD,
    "coordination": CV_COORD,
}


def _f64_ptr(arr: np.ndarray | None) -> Any:
    """Return a ctypes double pointer to a contiguous float64 NumPy array, or None."""
    if arr is None:
        return None
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _i32_ptr(arr: np.ndarray | None) -> Any:
    """Return a ctypes int32 pointer to a contiguous int32 NumPy array, or None."""
    if arr is None:
        return None
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))


def _as_f64(arr: Any, name: str, shape: tuple[int, ...] | None = None) -> np.ndarray:
    """Validate and return a contiguous float64 array without copying when already contiguous."""
    out = np.asarray(arr, dtype=np.float64)
    if not out.flags.c_contiguous:
        out = np.ascontiguousarray(out, dtype=np.float64)
    if shape is not None and out.shape != shape:
        raise GDFTValidationError(
            f"{name} must have shape {shape}, got {out.shape}", code=ffi.GDFT_ERR_PARAM, field=name
        )
    if not np.all(np.isfinite(out)):
        raise GDFTValidationError(f"{name} contains non-finite values", code=ffi.GDFT_ERR_PARAM, field=name)
    return out


def _as_i32(arr: Any, name: str, shape: tuple[int, ...] | None = None) -> np.ndarray:
    """Validate and return a contiguous int32 array without copying when already contiguous."""
    out = np.asarray(arr, dtype=np.int32)
    if not out.flags.c_contiguous:
        out = np.ascontiguousarray(out, dtype=np.int32)
    if shape is not None and out.shape != shape:
        raise GDFTValidationError(
            f"{name} must have shape {shape}, got {out.shape}", code=ffi.GDFT_ERR_PARAM, field=name
        )
    return out


@dataclass
class BridgeConfig:
    r"""Configurable tolerances and threading limits mirroring C11 ``gdft_bridge_cfg``.

    Attributes:
        vol_tol: Minimum :math:`|\det(\mathbf{h})|` threshold for virial/stress conversion (default ``1e-12``).
        dist_tol: Minimum interatomic distance threshold for CV gradients (default ``1e-12``).
        asr_tol: Acoustic sum rule convergence tolerance (default ``1e-12``).
        asr_max_iter: Maximum alternating-projection iterations for ``fc2``/``fc3`` ASR (default ``64``).
        nthreads: OpenMP thread count (default ``0``, resolved to available cores).
        angle_floor: Minimum :math:`\sin^2(\theta)` floor in angle CV gradients (default ``1e-30``).
        rat_cut: ``|x - 1|`` Taylor cutoff in coordination switching CV (default ``1e-5``).
    """

    vol_tol: float = 1e-12
    dist_tol: float = 1e-12
    asr_tol: float = 1e-12
    asr_max_iter: int = 64
    nthreads: int = 0
    angle_floor: float = 1e-30
    rat_cut: float = 1e-5

    def as_c(self) -> ffi.gdft_bridge_cfg:
        """Convert this configuration into a C ``gdft_bridge_cfg`` struct.

        Returns:
            Initialized ``gdft_bridge_cfg`` instance populated with this object's fields.
        """
        lib = require_lib_gdft()
        c_cfg = ffi.gdft_bridge_cfg()
        lib.gdft_bridge_cfg_init(ctypes.byref(c_cfg))
        c_cfg.vol_tol = float(self.vol_tol)
        c_cfg.dist_tol = float(self.dist_tol)
        c_cfg.asr_tol = float(self.asr_tol)
        c_cfg.asr_max_iter = int(self.asr_max_iter)
        c_cfg.nthreads = _resolve_nthreads(self.nthreads)
        c_cfg.angle_floor = float(self.angle_floor)
        c_cfg.rat_cut = float(self.rat_cut)
        return c_cfg


def _cfg_ptr(cfg: BridgeConfig | None) -> tuple[Any, Any]:
    """Build an optional ``(c_cfg, byref_or_none)`` pair for C kernel calls."""
    if cfg is None:
        return None, None
    c_cfg = cfg.as_c()
    return c_cfg, ctypes.byref(c_cfg)


def abi_version() -> int:
    """Return the compiled C-ABI layout version reported by ``libgdft``.

    Returns:
        Integer ABI version matching ``ABI_VERSION``.
    """
    lib = require_lib_gdft()
    return int(lib.gdft_bridge_abi_version())


def unit_factors(unit_sys: int) -> tuple[float, float, float, float]:
    """Query exact CODATA 2018 scale factors mapping atomic units into ``unit_sys``.

    Args:
        unit_sys: Target unit system enum (e.g. ``UNIT_AU``, ``UNIT_LAMMPS``, ``UNIT_OPENMM``).

    Returns:
        Tuple ``(energy_scale, length_scale, force_scale, stress_scale)`` such that
        ``value_in_unit = value_in_au * scale``.
    """
    lib = require_lib_gdft()
    es = ctypes.c_double(0.0)
    ls = ctypes.c_double(0.0)
    fs = ctypes.c_double(0.0)
    ss = ctypes.c_double(0.0)
    rc = lib.gdft_bridge_unit_factors(
        int(unit_sys),
        ctypes.byref(es),
        ctypes.byref(ls),
        ctypes.byref(fs),
        ctypes.byref(ss),
    )
    check_rc(rc)
    return float(es.value), float(ls.value), float(fs.value), float(ss.value)


def virial_stress(
    cell: Any,
    tensor: Any,
    *,
    invert: bool = False,
    cfg: BridgeConfig | None = None,
) -> np.ndarray:
    r"""Convert between 3x3 virial tensor ``W`` and Cauchy stress tensor ``sigma``.

    Computes :math:`\sigma = -W / \Omega` when ``invert=False`` or :math:`W = -\Omega \sigma` when
    ``invert=True``, where :math:`\Omega = |\det(\mathbf{h})|`.

    Args:
        cell: Row-major 3x3 lattice matrix.
        tensor: Input 3x3 virial (``invert=False``) or stress (``invert=True``) tensor.
        invert: When ``True``, convert stress to virial; otherwise convert virial to stress.
        cfg: Optional ``BridgeConfig`` controlling ``vol_tol``.

    Returns:
        Contiguous ``(3, 3)`` float64 output tensor.
    """
    lib = require_lib_gdft()
    cell_arr = _as_f64(cell, "cell", shape=(3, 3))
    in_arr = _as_f64(tensor, "tensor", shape=(3, 3))
    out_arr = np.empty((3, 3), dtype=np.float64)
    _keep, c_cfg_p = _cfg_ptr(cfg)
    rc = lib.gdft_bridge_virial_stress(
        _f64_ptr(cell_arr),
        _f64_ptr(in_arr),
        _f64_ptr(out_arr),
        1 if invert else 0,
        c_cfg_p,
    )
    check_rc(rc)
    return out_arr


def scale_forces(
    forces: Any,
    scale: float,
    *,
    zero_net: bool = False,
    in_place: bool = False,
    cfg: BridgeConfig | None = None,
) -> np.ndarray:
    """Scale an ``(natm, 3)`` force or coordinate array in compiled C11 :math:`O(N)` code.

    Args:
        forces: Array of shape ``(natm, 3)``.
        scale: Multiplicative scalar factor.
        zero_net: When ``True``, subtract the mean vector so ``sum(out, axis=0) == 0``.
        in_place: When ``True`` and ``forces`` is already contiguous float64, modify in place.
        cfg: Optional ``BridgeConfig`` controlling ``nthreads``.

    Returns:
        Scaled contiguous ``(natm, 3)`` float64 array.
    """
    lib = require_lib_gdft()
    in_arr = _as_f64(forces, "forces")
    if in_arr.ndim != 2 or in_arr.shape[1] != 3:
        raise GDFTValidationError("forces must have shape (natm, 3)", code=ffi.GDFT_ERR_PARAM, field="forces")
    out_arr = in_arr if in_place else np.empty_like(in_arr)
    _keep, c_cfg_p = _cfg_ptr(cfg)
    rc = lib.gdft_bridge_scale_forces(
        _f64_ptr(in_arr),
        _f64_ptr(out_arr),
        int(in_arr.shape[0]),
        float(scale),
        1 if zero_net else 0,
        c_cfg_p,
    )
    check_rc(rc)
    return out_arr


class BridgeFrame:
    """Zero-copy C-ABI frame view over contiguous NumPy electronic-structure arrays.

    Holds references to caller-provided NumPy buffers and exposes a populated
    ``ffi.gdft_bridge_frame`` whose pointer fields match the underlying NumPy data
    addresses directly (zero-copy).
    """

    def __init__(
        self,
        natm: int,
        *,
        unit_sys: int = UNIT_AU,
        periodic: bool = False,
        energy: float = 0.0,
        coords: np.ndarray | None = None,
        cell: np.ndarray | None = None,
        forces: np.ndarray | None = None,
        stress: np.ndarray | None = None,
        virial: np.ndarray | None = None,
        charges: np.ndarray | None = None,
        z_nums: np.ndarray | None = None,
    ) -> None:
        """Create a zero-copy ``BridgeFrame`` backed by contiguous NumPy arrays.

        Args:
            natm: Number of atoms in the frame.
            unit_sys: Active unit system enum (default ``UNIT_AU``).
            periodic: Whether ``cell`` defines a 3D periodic lattice.
            energy: Total potential energy in ``unit_sys`` energy units.
            coords: Optional contiguous ``(natm, 3)`` float64 coordinates.
            cell: Optional contiguous ``(3, 3)`` float64 row-major lattice matrix.
            forces: Optional contiguous ``(natm, 3)`` float64 atomic forces.
            stress: Optional contiguous ``(3, 3)`` float64 Cauchy stress tensor.
            virial: Optional contiguous ``(3, 3)`` float64 virial tensor.
            charges: Optional contiguous ``(natm,)`` float64 partial charges.
            z_nums: Optional contiguous ``(natm,)`` int32 atomic numbers.
        """
        n = int(natm)
        if n < 0:
            raise GDFTValidationError("natm must be non-negative", code=ffi.GDFT_ERR_PARAM, field="natm")
        self.natm: int = n
        self.unit_sys: int = int(unit_sys)
        self.periodic: bool = bool(periodic)
        self.energy: float = float(energy)
        self.coords: np.ndarray | None = _as_f64(coords, "coords", shape=(n, 3)) if coords is not None else None
        self.cell: np.ndarray | None = _as_f64(cell, "cell", shape=(3, 3)) if cell is not None else None
        self.forces: np.ndarray | None = _as_f64(forces, "forces", shape=(n, 3)) if forces is not None else None
        self.stress: np.ndarray | None = _as_f64(stress, "stress", shape=(3, 3)) if stress is not None else None
        self.virial: np.ndarray | None = _as_f64(virial, "virial", shape=(3, 3)) if virial is not None else None
        self.charges: np.ndarray | None = _as_f64(charges, "charges", shape=(n,)) if charges is not None else None
        self.z_nums: np.ndarray | None = _as_i32(z_nums, "z_nums", shape=(n,)) if z_nums is not None else None
        self._c_frame = self._build_c_frame()

    def _build_c_frame(self) -> ffi.gdft_bridge_frame:
        """Populate a zero-copy ``ffi.gdft_bridge_frame`` pointing directly to NumPy buffers."""
        lib = require_lib_gdft()
        cf = ffi.gdft_bridge_frame()
        lib.gdft_bridge_frame_init(ctypes.byref(cf), int(self.natm), int(self.unit_sys))
        cf.periodic = 1 if self.periodic else 0
        cf.energy = float(self.energy)
        cf.coords = _f64_ptr(self.coords)
        cf.cell = _f64_ptr(self.cell)
        cf.forces = _f64_ptr(self.forces)
        cf.stress = _f64_ptr(self.stress)
        cf.virial = _f64_ptr(self.virial)
        cf.charges = _f64_ptr(self.charges)
        cf.z_nums = _i32_ptr(self.z_nums)
        return cf

    @property
    def abi_version(self) -> int:
        """ABI version recorded in the underlying C struct."""
        return int(self._c_frame.abi_version)

    @property
    def c_frame(self) -> ffi.gdft_bridge_frame:
        """Return the synchronized zero-copy ``ffi.gdft_bridge_frame`` struct."""
        self._c_frame.energy = float(self.energy)
        self._c_frame.unit_sys = int(self.unit_sys)
        self._c_frame.periodic = 1 if self.periodic else 0
        return self._c_frame

    def convert(
        self,
        target_unit: int,
        *,
        zero_net: bool = False,
        in_place: bool = False,
        cfg: BridgeConfig | None = None,
    ) -> BridgeFrame:
        """Convert this frame into ``target_unit`` using the C11 :math:`O(N)` conversion kernel.

        Args:
            target_unit: Destination unit system enum (e.g. ``UNIT_LAMMPS``, ``UNIT_OPENMM``).
            zero_net: When ``True``, project out net translational force on converted forces.
            in_place: When ``True``, scale arrays in place and return ``self``.
            cfg: Optional ``BridgeConfig`` controlling ``nthreads``.

        Returns:
            Converted ``BridgeFrame`` (``self`` when ``in_place=True``, else a new frame).
        """
        lib = require_lib_gdft()
        _keep, c_cfg_p = _cfg_ptr(cfg)
        src_c = self.c_frame
        if in_place:
            dst_c = ffi.gdft_bridge_frame()
            lib.gdft_bridge_frame_init(ctypes.byref(dst_c), int(self.natm), int(target_unit))
            dst_c.periodic = src_c.periodic
            dst_c.coords = src_c.coords
            dst_c.cell = src_c.cell
            dst_c.forces = src_c.forces
            dst_c.stress = src_c.stress
            dst_c.virial = src_c.virial
            dst_c.charges = src_c.charges
            dst_c.z_nums = src_c.z_nums
            rc = lib.gdft_bridge_frame_convert(ctypes.byref(src_c), ctypes.byref(dst_c), 1 if zero_net else 0, c_cfg_p)
            check_rc(rc)
            self.unit_sys = int(target_unit)
            self.energy = float(dst_c.energy)
            self._c_frame = dst_c
            return self
        dst = BridgeFrame(
            self.natm,
            unit_sys=int(target_unit),
            periodic=self.periodic,
            energy=0.0,
            coords=np.empty_like(self.coords) if self.coords is not None else None,
            cell=np.empty_like(self.cell) if self.cell is not None else None,
            forces=np.empty_like(self.forces) if self.forces is not None else None,
            stress=np.empty_like(self.stress) if self.stress is not None else None,
            virial=np.empty_like(self.virial) if self.virial is not None else None,
            charges=np.empty_like(self.charges) if self.charges is not None else None,
            z_nums=np.empty_like(self.z_nums) if self.z_nums is not None else None,
        )
        dst_c = dst.c_frame
        rc = lib.gdft_bridge_frame_convert(ctypes.byref(src_c), ctypes.byref(dst_c), 1 if zero_net else 0, c_cfg_p)
        check_rc(rc)
        dst.energy = float(dst_c.energy)
        return dst


class Phono3pyBridge:
    r"""Phono3py and ShengBTE force-set and anharmonic force-constant bridge.

    Converts atomic-unit supercell forces, 2nd-order ``fc2`` tensors, and sparse 3rd-order
    ``fc3`` tensors into :math:`\mathrm{eV}/\text{\AA}^n` using exact CODATA 2018 factors and compiled C11
    acoustic sum rule (ASR) projection kernels.
    """

    def __init__(self, *, cfg: BridgeConfig | None = None) -> None:
        """Initialize a Phono3py/ShengBTE bridge.

        Args:
            cfg: Optional ``BridgeConfig`` controlling ASR tolerances and thread counts.
        """
        self.cfg = cfg or BridgeConfig()
        self._f1_scale: float = units.HARTREE_EV / units.BOHR
        self._f2_scale: float = units.HARTREE_EV / (units.BOHR**2)
        self._f3_scale: float = units.HARTREE_EV / (units.BOHR**3)

    def export_forces(self, forces_au: Any, *, zero_net: bool = True) -> np.ndarray:
        r"""Convert atomic-unit supercell forces (:math:`\mathrm{Hartree}/\mathrm{bohr}`) to :math:`\mathrm{eV}/\text{\AA}`.

        Args:
            forces_au: Forces of shape ``(natm, 3)`` or ``(n_disp, natm, 3)`` in :math:`\mathrm{Hartree}/\mathrm{bohr}`.
            zero_net: Enforce zero translational net force on each displacement when ``True``.

        Returns:
            Contiguous float64 array in :math:`\mathrm{eV}/\text{\AA}` with the same shape as ``forces_au``.
        """
        arr = _as_f64(forces_au, "forces_au")
        if arr.ndim == 2 and arr.shape[1] == 3:
            return scale_forces(arr, self._f1_scale, zero_net=zero_net, cfg=self.cfg)
        if arr.ndim == 3 and arr.shape[2] == 3:
            out = np.empty_like(arr)
            for idx in range(arr.shape[0]):
                out[idx] = scale_forces(arr[idx], self._f1_scale, zero_net=zero_net, cfg=self.cfg)
            return out
        raise GDFTValidationError(
            "forces_au must have shape (natm, 3) or (n_disp, natm, 3)",
            code=ffi.GDFT_ERR_PARAM,
            field="forces_au",
        )

    def export_fc2(self, fc2_au: Any, *, enforce_asr: bool = True) -> tuple[np.ndarray, float]:
        r"""Convert a 2nd-order force-constant tensor from :math:`\mathrm{Hartree}/\mathrm{bohr}^2` to :math:`\mathrm{eV}/\text{\AA}^2`.

        Args:
            fc2_au: Force-constant array of shape ``(natm, natm, 3, 3)`` in atomic units.
            enforce_asr: Enforce translational ASR and transpose symmetry via C11 ``gdft_bridge_fc2_asr``.

        Returns:
            Tuple ``(fc2_ev_a2, asr_residual)`` where ``fc2_ev_a2`` has shape ``(natm, natm, 3, 3)``
            in :math:`\mathrm{eV}/\text{\AA}^2` and ``asr_residual`` is the maximum residual in :math:`\mathrm{eV}/\text{\AA}^2`.
        """
        arr = _as_f64(fc2_au, "fc2_au")
        if arr.ndim != 4 or arr.shape[0] != arr.shape[1] or arr.shape[2:] != (3, 3):
            raise GDFTValidationError(
                "fc2_au must have shape (natm, natm, 3, 3)", code=ffi.GDFT_ERR_PARAM, field="fc2_au"
            )
        natm = int(arr.shape[0])
        out = np.ascontiguousarray(arr * self._f2_scale, dtype=np.float64)
        res = ctypes.c_double(0.0)
        if enforce_asr:
            lib = require_lib_gdft()
            _keep, c_cfg_p = _cfg_ptr(self.cfg)
            rc = lib.gdft_bridge_fc2_asr(_f64_ptr(out), natm, ctypes.byref(res), c_cfg_p)
            check_rc(rc)
        else:
            res.value = float(np.max(np.abs(np.sum(out, axis=1)))) if natm > 0 else 0.0
        return out, float(res.value)

    def import_fc2(self, fc2_ev_a2: Any) -> np.ndarray:
        r"""Convert a 2nd-order force-constant tensor from :math:`\mathrm{eV}/\text{\AA}^2` back to atomic units.

        Args:
            fc2_ev_a2: Force-constant array of shape ``(natm, natm, 3, 3)`` in :math:`\mathrm{eV}/\text{\AA}^2`.

        Returns:
            Contiguous float64 array of shape ``(natm, natm, 3, 3)`` in :math:`\mathrm{Hartree}/\mathrm{bohr}^2`.
        """
        arr = _as_f64(fc2_ev_a2, "fc2_ev_a2")
        if arr.ndim != 4 or arr.shape[0] != arr.shape[1] or arr.shape[2:] != (3, 3):
            raise GDFTValidationError(
                "fc2_ev_a2 must have shape (natm, natm, 3, 3)", code=ffi.GDFT_ERR_PARAM, field="fc2_ev_a2"
            )
        return np.ascontiguousarray(arr / self._f2_scale, dtype=np.float64)

    def export_fc3(
        self,
        fc3_au: Any,
        triplets: Any,
        natm: int,
        *,
        enforce_asr: bool = True,
    ) -> dict[str, Any]:
        r"""Convert sparse 3rd-order force-constant triplets from :math:`\mathrm{Hartree}/\mathrm{bohr}^3` to :math:`\mathrm{eV}/\text{\AA}^3`.

        Args:
            fc3_au: Sparse 3rd-order force constants of shape ``(n_triplets, 3, 3, 3)`` in atomic units.
            triplets: Integer atom triplets ``(i, j, k)`` of shape ``(n_triplets, 3)``.
            natm: Total number of atoms in the supercell.
            enforce_asr: Enforce :math:`O(n_{\text{triplets}})` translational ASR via C11 ``gdft_bridge_fc3_asr``.

        Returns:
            Dictionary containing ``fc3`` (``(n_triplets, 3, 3, 3)`` in :math:`\mathrm{eV}/\text{\AA}^3`),
            ``triplets`` (``(n_triplets, 3)`` int32), ``natm``, ``units``, and ``asr_residual``.
        """
        arr = _as_f64(fc3_au, "fc3_au")
        if arr.ndim != 4 or arr.shape[1:] != (3, 3, 3):
            raise GDFTValidationError(
                "fc3_au must have shape (n_triplets, 3, 3, 3)", code=ffi.GDFT_ERR_PARAM, field="fc3_au"
            )
        ntrip = int(arr.shape[0])
        trip = _as_i32(triplets, "triplets", shape=(ntrip, 3))
        out = np.ascontiguousarray(arr * self._f3_scale, dtype=np.float64)
        res = ctypes.c_double(0.0)
        if enforce_asr:
            lib = require_lib_gdft()
            _keep, c_cfg_p = _cfg_ptr(self.cfg)
            rc = lib.gdft_bridge_fc3_asr(
                _f64_ptr(out),
                _i32_ptr(trip),
                ntrip,
                int(natm),
                ctypes.byref(res),
                c_cfg_p,
            )
            check_rc(rc)
        return {
            "fc3": out,
            "triplets": trip,
            "natm": int(natm),
            "units": "eV/Angstrom^3",
            "asr_residual": float(res.value),
        }

    def import_fc3(self, fc3_ev_a3: Any) -> np.ndarray:
        r"""Convert sparse 3rd-order force constants from :math:`\mathrm{eV}/\text{\AA}^3` back to atomic units.

        Args:
            fc3_ev_a3: Sparse 3rd-order array of shape ``(n_triplets, 3, 3, 3)`` in :math:`\mathrm{eV}/\text{\AA}^3`.

        Returns:
            Contiguous float64 array of shape ``(n_triplets, 3, 3, 3)`` in :math:`\mathrm{Hartree}/\mathrm{bohr}^3`.
        """
        arr = _as_f64(fc3_ev_a3, "fc3_ev_a3")
        if arr.ndim != 4 or arr.shape[1:] != (3, 3, 3):
            raise GDFTValidationError(
                "fc3_ev_a3 must have shape (n_triplets, 3, 3, 3)", code=ffi.GDFT_ERR_PARAM, field="fc3_ev_a3"
            )
        return np.ascontiguousarray(arr / self._f3_scale, dtype=np.float64)


class IPIBridge:
    """In-memory i-PI binary wire-protocol codec backed by compiled C11 ``gdft_bridge_ipi_*``."""

    def __init__(self, *, cfg: BridgeConfig | None = None) -> None:
        """Initialize an i-PI binary protocol bridge.

        Args:
            cfg: Optional ``BridgeConfig`` controlling singular-cell ``vol_tol``.
        """
        self.cfg = cfg or BridgeConfig()

    def pack_posdata(self, cell_bohr: Any, coords_bohr: Any) -> bytes:
        """Serialize a row-major cell and atomic coordinates into an i-PI ``POSDATA`` wire frame.

        Args:
            cell_bohr: Row-major 3x3 lattice matrix in bohr.
            coords_bohr: Row-major ``(natm, 3)`` atomic coordinates in bohr.

        Returns:
            Exact IEEE-754 little-endian wire bytes starting with ``b"POSDATA     "``.
        """
        lib = require_lib_gdft()
        cell = _as_f64(cell_bohr, "cell_bohr", shape=(3, 3))
        coords = _as_f64(coords_bohr, "coords_bohr")
        if coords.ndim != 2 or coords.shape[1] != 3:
            raise GDFTValidationError(
                "coords_bohr must have shape (natm, 3)", code=ffi.GDFT_ERR_PARAM, field="coords_bohr"
            )
        natm = int(coords.shape[0])
        nbytes = int(lib.gdft_bridge_ipi_bytes(IPI_POSDATA, natm, 0))
        buf = (ctypes.c_uint8 * nbytes)()
        out_len = ctypes.c_size_t(0)
        _keep, c_cfg_p = _cfg_ptr(self.cfg)
        rc = lib.gdft_bridge_ipi_pack(
            IPI_POSDATA,
            natm,
            _f64_ptr(cell),
            _f64_ptr(coords),
            0.0,
            None,
            None,
            None,
            0,
            buf,
            nbytes,
            ctypes.byref(out_len),
            c_cfg_p,
        )
        check_rc(rc)
        return bytes(buf[: int(out_len.value)])

    def unpack_posdata(self, payload: bytes | bytearray | memoryview) -> tuple[np.ndarray, np.ndarray]:
        """Deserialize an i-PI ``POSDATA`` binary frame into row-major cell and coordinates.

        Args:
            payload: Wire bytes starting with ``b"POSDATA     "``.

        Returns:
            Tuple ``(cell_bohr, coords_bohr)`` with shapes ``(3, 3)`` and ``(natm, 3)``.
        """
        lib = require_lib_gdft()
        raw = bytes(payload)
        arr = np.frombuffer(raw, dtype=np.uint8)
        u8_p = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        kind = ctypes.c_int(-1)
        natm_c = ctypes.c_int32(0)
        _keep, c_cfg_p = _cfg_ptr(self.cfg)
        rc = lib.gdft_bridge_ipi_unpack(
            u8_p,
            len(raw),
            ctypes.byref(kind),
            ctypes.byref(natm_c),
            None,
            None,
            None,
            None,
            None,
            None,
            0,
            None,
            c_cfg_p,
        )
        check_rc(rc)
        if int(kind.value) != IPI_POSDATA:
            raise GDFTValidationError("expected POSDATA frame", code=ffi.GDFT_ERR_PARAM, field="payload")
        natm = int(natm_c.value)
        cell = np.empty((3, 3), dtype=np.float64)
        coords = np.empty((natm, 3), dtype=np.float64)
        rc = lib.gdft_bridge_ipi_unpack(
            u8_p,
            len(raw),
            ctypes.byref(kind),
            ctypes.byref(natm_c),
            _f64_ptr(cell),
            _f64_ptr(coords),
            None,
            None,
            None,
            None,
            0,
            None,
            c_cfg_p,
        )
        check_rc(rc)
        return cell, coords

    def pack_forceready(
        self,
        energy_ha: float,
        forces_au: Any,
        virial_au: Any,
        extra: bytes = b"",
    ) -> bytes:
        r"""Serialize energy, forces, virial, and extra metadata into an i-PI ``FORCEREADY`` frame.

        Args:
            energy_ha: Total energy in Hartree.
            forces_au: Row-major ``(natm, 3)`` forces in :math:`\mathrm{Hartree}/\mathrm{bohr}`.
            virial_au: Row-major 3x3 virial tensor in Hartree.
            extra: Optional extra metadata bytes.

        Returns:
            Exact IEEE-754 little-endian wire bytes starting with ``b"FORCEREADY  "``.
        """
        lib = require_lib_gdft()
        forces = _as_f64(forces_au, "forces_au")
        if forces.ndim != 2 or forces.shape[1] != 3:
            raise GDFTValidationError("forces_au must have shape (natm, 3)", code=ffi.GDFT_ERR_PARAM, field="forces_au")
        virial = _as_f64(virial_au, "virial_au", shape=(3, 3))
        extra_b = bytes(extra)
        natm = int(forces.shape[0])
        elen = len(extra_b)
        nbytes = int(lib.gdft_bridge_ipi_bytes(IPI_FORCEREADY, natm, elen))
        buf = (ctypes.c_uint8 * nbytes)()
        out_len = ctypes.c_size_t(0)
        extra_arr = np.frombuffer(extra_b, dtype=np.uint8) if elen > 0 else None
        extra_p = extra_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if extra_arr is not None else None
        _keep, c_cfg_p = _cfg_ptr(self.cfg)
        rc = lib.gdft_bridge_ipi_pack(
            IPI_FORCEREADY,
            natm,
            None,
            None,
            float(energy_ha),
            _f64_ptr(forces),
            _f64_ptr(virial),
            extra_p,
            elen,
            buf,
            nbytes,
            ctypes.byref(out_len),
            c_cfg_p,
        )
        check_rc(rc)
        return bytes(buf[: int(out_len.value)])

    def unpack_forceready(
        self,
        payload: bytes | bytearray | memoryview,
    ) -> tuple[float, np.ndarray, np.ndarray, bytes]:
        """Deserialize an i-PI ``FORCEREADY`` binary frame into energy, forces, virial, and extra bytes.

        Args:
            payload: Wire bytes starting with ``b"FORCEREADY  "``.

        Returns:
            Tuple ``(energy_ha, forces_au, virial_au, extra_bytes)``.
        """
        lib = require_lib_gdft()
        raw = bytes(payload)
        arr = np.frombuffer(raw, dtype=np.uint8)
        u8_p = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        kind = ctypes.c_int(-1)
        natm_c = ctypes.c_int32(0)
        elen_c = ctypes.c_int32(0)
        _keep, c_cfg_p = _cfg_ptr(self.cfg)
        rc = lib.gdft_bridge_ipi_unpack(
            u8_p,
            len(raw),
            ctypes.byref(kind),
            ctypes.byref(natm_c),
            None,
            None,
            None,
            None,
            None,
            None,
            0,
            ctypes.byref(elen_c),
            c_cfg_p,
        )
        check_rc(rc)
        if int(kind.value) != IPI_FORCEREADY:
            raise GDFTValidationError("expected FORCEREADY frame", code=ffi.GDFT_ERR_PARAM, field="payload")
        natm = int(natm_c.value)
        elen = int(elen_c.value)
        energy = ctypes.c_double(0.0)
        forces = np.empty((natm, 3), dtype=np.float64)
        virial = np.empty((3, 3), dtype=np.float64)
        extra_buf = (ctypes.c_uint8 * elen)() if elen > 0 else None
        rc = lib.gdft_bridge_ipi_unpack(
            u8_p,
            len(raw),
            ctypes.byref(kind),
            ctypes.byref(natm_c),
            None,
            None,
            ctypes.byref(energy),
            _f64_ptr(forces),
            _f64_ptr(virial),
            extra_buf,
            elen,
            ctypes.byref(elen_c),
            c_cfg_p,
        )
        check_rc(rc)
        extra_out = bytes(extra_buf[:elen]) if extra_buf is not None else b""
        return float(energy.value), forces, virial, extra_out


class PLUMEDBridge:
    """PLUMED collective-variable umbrella bias bridge backed by C11 ``gdft_bridge_plumed_bias``."""

    def __init__(self, *, unit_sys: int = UNIT_AU, cfg: BridgeConfig | None = None) -> None:
        """Initialize a PLUMED collective-variable bias bridge.

        Args:
            unit_sys: Unit system for coordinates, targets, and force constants (``UNIT_AU`` or ``UNIT_PLUMED``).
            cfg: Optional ``BridgeConfig`` controlling ``dist_tol``.
        """
        self.unit_sys = int(unit_sys)
        self.cfg = cfg or BridgeConfig()

    def bias(
        self,
        coords: Any,
        *,
        cv_kind: int | str,
        atoms: tuple[int, ...] | list[int] | np.ndarray,
        target: float,
        kappa: float,
        cv_params: tuple[float, float, float] | list[float] | np.ndarray | None = None,
        forces: np.ndarray | None = None,
    ) -> tuple[float, float, np.ndarray]:
        """Evaluate a collective variable and accumulate harmonic umbrella bias energy and forces.

        Computes ``V_bias = 0.5 * kappa * (s(R) - target)^2`` and accumulates
        ``-kappa * (s(R) - target) * ds/dR`` into ``forces`` in compiled C11.

        Args:
            coords: Atomic Cartesian coordinates of shape ``(natm, 3)``.
            cv_kind: CV enum (``CV_DIST``, ``CV_ANGLE``, ``CV_COORD``) or name string.
            atoms: Atom index sequence (2 indices for distance/coordination, 3 for angle).
            target: Umbrella restraint center ``s0``.
            kappa: Harmonic force constant ``kappa``.
            cv_params: Optional ``(r0, nn, mm)`` parameters for ``CV_COORD``.
            forces: Optional contiguous ``(natm, 3)`` float64 array to accumulate bias forces into.

        Returns:
            Tuple ``(cv_val, bias_energy, forces_out)``.
        """
        lib = require_lib_gdft()
        kind_i = _CV_NAME_MAP[cv_kind.strip().lower()] if isinstance(cv_kind, str) else int(cv_kind)
        pos = _as_f64(coords, "coords")
        if pos.ndim != 2 or pos.shape[1] != 3:
            raise GDFTValidationError("coords must have shape (natm, 3)", code=ffi.GDFT_ERR_PARAM, field="coords")
        natm = int(pos.shape[0])
        need_atoms = 3 if kind_i == CV_ANGLE else 2
        atm_arr = _as_i32(atoms, "atoms", shape=(need_atoms,))
        prm_arr = _as_f64(cv_params, "cv_params", shape=(3,)) if cv_params is not None else None
        if forces is None:
            f_out = np.zeros((natm, 3), dtype=np.float64)
        else:
            f_out = _as_f64(forces, "forces", shape=(natm, 3))
        cv_c = ctypes.c_double(0.0)
        eb_c = ctypes.c_double(0.0)
        _keep, c_cfg_p = _cfg_ptr(self.cfg)
        rc = lib.gdft_bridge_plumed_bias(
            _f64_ptr(pos),
            natm,
            kind_i,
            _i32_ptr(atm_arr),
            _f64_ptr(prm_arr),
            float(target),
            float(kappa),
            ctypes.byref(cv_c),
            ctypes.byref(eb_c),
            _f64_ptr(f_out),
            c_cfg_p,
        )
        check_rc(rc)
        return float(cv_c.value), float(eb_c.value), f_out


__all__ = [
    "ABI_VERSION",
    "CV_ANGLE",
    "CV_COORD",
    "CV_DIST",
    "IPI_FORCEREADY",
    "IPI_POSDATA",
    "UNIT_AU",
    "UNIT_IPI",
    "UNIT_LAMMPS",
    "UNIT_OPENMM",
    "UNIT_PHONO3PY",
    "UNIT_PLUMED",
    "BridgeConfig",
    "BridgeFrame",
    "IPIBridge",
    "PLUMEDBridge",
    "Phono3pyBridge",
    "abi_version",
    "scale_forces",
    "unit_factors",
    "virial_stress",
]
