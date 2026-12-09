"""Native C11 real-space topology analysis: QTAIM (Bader), ELF, and NCI."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import _ffi as ffi
from ._bridge import ptr_double, require_lib_gdft
from ._intor import _init_c_job
from .errors import GDFTError, GDFTValidationError
from .gto import Mole

_CP_KIND_NAMES: dict[int, str] = {
    ffi.GDFT_CP_NCP: "NCP",
    ffi.GDFT_CP_BCP: "BCP",
    ffi.GDFT_CP_RCP: "RCP",
    ffi.GDFT_CP_CCP: "CCP",
}


@dataclass
class TopoConfig:
    """Configurable tolerances and limits for real-space topology kernels.

    All length tolerances are in bohr and density/gradient thresholds in atomic units.

    Attributes:
        cp_grad_tol: Newton-Raphson gradient norm tolerance in a.u.
        cp_max_iter: Maximum Newton-Raphson iterations per CP seed.
        cp_step_max: Trust-region maximum step length in bohr.
        cp_dedup_bohr: Euclidean deduplication radius in bohr.
        ascent_step: RK4 steepest-ascent step size in bohr.
        ascent_max_steps: Maximum RK4 steepest-ascent steps per trajectory.
        elf_rho_cut: Minimum density cutoff in a.u. for ELF evaluation.
        nci_rho_cut: Minimum density cutoff in a.u. for NCI evaluation.
        seed_bond_max: Maximum interatomic distance in bohr for CP seeding.
        basin_capture_bohr: Nuclear attractor capture radius in bohr.
        grid_lvl: Becke quadrature grid level for Bader integration (0=default, 3=ultrafine, 4=superfine).
    """

    cp_grad_tol: float = 1e-10
    cp_max_iter: int = 64
    cp_step_max: float = 0.25
    cp_dedup_bohr: float = 1e-3
    ascent_step: float = 0.0625
    ascent_max_steps: int = 256
    elf_rho_cut: float = 1e-12
    nci_rho_cut: float = 1e-8
    seed_bond_max: float = 8.0
    basin_capture_bohr: float = 0.25
    grid_lvl: int = 0

    def to_c(self) -> ffi.gdft_topo_cfg:
        """Convert this configuration into a C ``gdft_topo_cfg`` struct.

        Returns:
            Populated ``gdft_topo_cfg`` ctypes structure.
        """
        c = ffi.gdft_topo_cfg()
        require_lib_gdft().gdft_topo_cfg_init(ctypes.byref(c))
        c.cp_grad_tol = float(self.cp_grad_tol)
        c.cp_max_iter = int(self.cp_max_iter)
        c.cp_step_max = float(self.cp_step_max)
        c.cp_dedup_bohr = float(self.cp_dedup_bohr)
        c.ascent_step = float(self.ascent_step)
        c.ascent_max_steps = int(self.ascent_max_steps)
        c.elf_rho_cut = float(self.elf_rho_cut)
        c.nci_rho_cut = float(self.nci_rho_cut)
        c.seed_bond_max = float(self.seed_bond_max)
        c.basin_capture_bohr = float(self.basin_capture_bohr)
        c.grid_lvl = int(self.grid_lvl)
        return c


@dataclass
class DensityProps:
    """Real-space electron density and derivative fields in atomic units.

    Attributes:
        rho: Total electron density, shape ``(npt,)``.
        grad: Density gradient, shape ``(npt, 3)``.
        hess: Full symmetric 3x3 density Hessian, shape ``(npt, 3, 3)``.
        lap: Density Laplacian, shape ``(npt,)``.
        tau: Positive-definite kinetic energy density, shape ``(npt,)``.
        g_kin: Local kinetic energy density G(r) = tau(r), shape ``(npt,)``.
        v_pot: Local virial potential energy density V(r) = 0.25 lap - 2 G, shape ``(npt,)``.
        h_tot: Total local energy density H(r) = G(r) + V(r), shape ``(npt,)``.
    """

    rho: np.ndarray
    grad: np.ndarray
    hess: np.ndarray
    lap: np.ndarray
    tau: np.ndarray
    g_kin: np.ndarray
    v_pot: np.ndarray
    h_tot: np.ndarray


@dataclass
class NCIResult:
    """Non-Covalent Interaction (NCI) descriptors at 3D points in atomic units.

    Attributes:
        rdg: Reduced density gradient s(r), shape ``(npt,)``.
        sign_l2_rho: Signed second Hessian eigenvalue times density, shape ``(npt,)``.
    """

    rdg: np.ndarray
    sign_l2_rho: np.ndarray


@dataclass
class CriticalPoint:
    """QTAIM critical point record in atomic units.

    Attributes:
        xyz: Cartesian coordinates in bohr, shape ``(3,)``.
        rho: Electron density at the critical point in a.u.
        lap: Laplacian of the density in a.u.
        eig: Sorted Hessian eigenvalues ``(lambda_1 <= lambda_2 <= lambda_3)`` in a.u., shape ``(3,)``.
        ellipticity: Bond ellipticity ``lambda_1 / lambda_2 - 1`` (0 for non-BCPs).
        g_kin: Local kinetic energy density G(r) in Hartree / bohr^3.
        v_pot: Local potential energy density V(r) in Hartree / bohr^3.
        h_tot: Total local energy density H(r) = G(r) + V(r) in Hartree / bohr^3.
        rank: Hessian rank (number of nonzero eigenvalues).
        sig: Hessian signature (-3, -1, +1, or +3).
        kind: Integer CP classification constant (``GDFT_CP_*``).
        kind_name: Short CP label (``"NCP"``, ``"BCP"``, ``"RCP"``, or ``"CCP"``).
        atom_a: Primary 0-based atom index (or first bonded atom for BCPs).
        atom_b: Second bonded 0-based atom index for BCPs, or -1 otherwise.
    """

    xyz: np.ndarray
    rho: float
    lap: float
    eig: np.ndarray
    ellipticity: float
    g_kin: float
    v_pot: float
    h_tot: float
    rank: int
    sig: int
    kind: int
    kind_name: str
    atom_a: int
    atom_b: int


@dataclass
class BaderResult:
    """QTAIM atomic basin integration results in atomic units.

    Attributes:
        pop: Atomic electron populations N(Omega_A), shape ``(natm,)``.
        charges: Net Bader atomic charges q_A = Z_eff_A - N(Omega_A), shape ``(natm,)``.
        dipoles: Atomic electronic dipole moments in e*bohr, shape ``(natm, 3)``.
        total_electrons: Sum of atomic electron populations.
    """

    pop: np.ndarray
    charges: np.ndarray
    dipoles: np.ndarray
    total_electrons: float


def default_config() -> TopoConfig:
    """Return a ``TopoConfig`` populated from C11 ``gdft_topo_cfg_init`` defaults.

    Returns:
        Default topology configuration instance.
    """
    c = ffi.gdft_topo_cfg()
    require_lib_gdft().gdft_topo_cfg_init(ctypes.byref(c))
    return TopoConfig(
        cp_grad_tol=float(c.cp_grad_tol),
        cp_max_iter=int(c.cp_max_iter),
        cp_step_max=float(c.cp_step_max),
        cp_dedup_bohr=float(c.cp_dedup_bohr),
        ascent_step=float(c.ascent_step),
        ascent_max_steps=int(c.ascent_max_steps),
        elf_rho_cut=float(c.elf_rho_cut),
        nci_rho_cut=float(c.nci_rho_cut),
        seed_bond_max=float(c.seed_bond_max),
        basin_capture_bohr=float(c.basin_capture_bohr),
        grid_lvl=int(c.grid_lvl),
    )


def _resolve_mol_dm(mol_or_mf: Any, dm: np.ndarray | None) -> tuple[Mole, np.ndarray, int]:
    """Normalize ``(mol_or_mf, dm)`` into ``(mol, dm_f64, nspin)``."""
    if isinstance(mol_or_mf, Mole):
        mol = mol_or_mf
        if dm is None:
            raise GDFTValidationError("dm is required when passing a Mole", code=ffi.GDFT_ERR_NULL, field="dm")
        dm_arr = np.asarray(dm, dtype=np.float64)
    elif hasattr(mol_or_mf, "mol") and hasattr(mol_or_mf, "make_rdm1"):
        mol = mol_or_mf.mol
        dm_arr = np.asarray(mol_or_mf.make_rdm1() if dm is None else dm, dtype=np.float64)
    else:
        raise GDFTValidationError(
            "expected a gdft.gto.Mole or converged SCF solver", code=ffi.GDFT_ERR_NULL, field="mol"
        )
    mol._ensure_built()
    nao = int(mol.nao)
    if dm_arr.ndim == 2 and dm_arr.shape == (nao, nao):
        return mol, np.ascontiguousarray(dm_arr, dtype=np.float64), 1
    if dm_arr.ndim == 3 and dm_arr.shape == (2, nao, nao):
        return mol, np.ascontiguousarray(dm_arr, dtype=np.float64), 2
    raise GDFTValidationError(
        f"dm must have shape ({nao}, {nao}) or (2, {nao}, {nao}), got {dm_arr.shape}",
        code=ffi.GDFT_ERR_PARAM,
        field="dm",
    )


def _norm_pts(pts: Any) -> np.ndarray:
    """Validate and convert 3D coordinates in bohr to contiguous ``float64`` shape ``(npt, 3)``."""
    arr = np.asarray(pts, dtype=np.float64)
    if arr.ndim == 1 and arr.shape == (3,):
        arr = arr.reshape(1, 3)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise GDFTValidationError(
            f"pts must have shape (npt, 3), got {arr.shape}", code=ffi.GDFT_ERR_PARAM, field="pts"
        )
    return np.ascontiguousarray(arr, dtype=np.float64)


def _cfg_c(cfg: TopoConfig | None) -> ffi.gdft_topo_cfg:
    """Convert an optional ``TopoConfig`` to a C ``gdft_topo_cfg`` struct."""
    if cfg is not None:
        return cfg.to_c()
    c = ffi.gdft_topo_cfg()
    require_lib_gdft().gdft_topo_cfg_init(ctypes.byref(c))
    return c


def eval_density(
    mol_or_mf: Any,
    pts: Any,
    dm: np.ndarray | None = None,
    *,
    cfg: TopoConfig | None = None,
    nthreads: int = 0,
) -> DensityProps:
    """Evaluate real-space electron density, gradient, Hessian, Laplacian, tau, and local energy densities.

    Args:
        mol_or_mf: ``Mole`` instance or converged SCF object providing ``mol`` and ``make_rdm1()``.
        pts: Evaluation coordinates in bohr, shape ``(npt, 3)`` or ``(3,)``.
        dm: Optional AO density matrix of shape ``(nao, nao)`` or ``(2, nao, nao)``.
        cfg: Optional ``TopoConfig`` overriding default tolerances.
        nthreads: OpenMP thread count (0 uses library default).

    Returns:
        ``DensityProps`` containing ``rho``, ``grad``, ``hess``, ``lap``, ``tau``, ``g_kin``, ``v_pot``, ``h_tot``.
    """
    mol, dm_arr, nspin = _resolve_mol_dm(mol_or_mf, dm)
    pts_arr = _norm_pts(pts)
    npt = int(pts_arr.shape[0])
    rho = np.empty(npt, dtype=np.float64)
    grad = np.empty((npt, 3), dtype=np.float64)
    hess = np.empty((npt, 3, 3), dtype=np.float64)
    lap = np.empty(npt, dtype=np.float64)
    tau = np.empty(npt, dtype=np.float64)
    g_kin = np.empty(npt, dtype=np.float64)
    v_pot = np.empty(npt, dtype=np.float64)
    h_tot = np.empty(npt, dtype=np.float64)

    c_cfg = _cfg_c(cfg)
    job, fh, lib16, _keep = _init_c_job(mol)
    if nthreads > 0:
        job.nthreads = int(nthreads)
    try:
        rc = require_lib_gdft().gdft_topo_eval(
            ctypes.byref(job),
            ctypes.byref(c_cfg),
            int(nspin),
            ptr_double(dm_arr),
            ctypes.c_int64(npt),
            ptr_double(pts_arr),
            ptr_double(rho),
            ptr_double(grad),
            ptr_double(hess),
            ptr_double(lap),
            ptr_double(tau),
            ptr_double(g_kin),
            ptr_double(v_pot),
            ptr_double(h_tot),
        )
        if rc != 0:
            raise GDFTError(f"gdft_topo_eval failed (rc={rc})", code=ffi.GDFT_ERR_RUNTIME)
    finally:
        lib16.g16_func_close(fh)
    return DensityProps(rho=rho, grad=grad, hess=hess, lap=lap, tau=tau, g_kin=g_kin, v_pot=v_pot, h_tot=h_tot)


def eval_elf(
    mol_or_mf: Any,
    pts: Any,
    dm: np.ndarray | None = None,
    *,
    cfg: TopoConfig | None = None,
    nthreads: int = 0,
) -> np.ndarray:
    """Evaluate the Becke-Edgecombe Electron Localization Function ELF(r) in [0, 1].

    Args:
        mol_or_mf: ``Mole`` instance or converged SCF object.
        pts: Evaluation coordinates in bohr, shape ``(npt, 3)`` or ``(3,)``.
        dm: Optional AO density matrix of shape ``(nao, nao)`` or ``(2, nao, nao)``.
        cfg: Optional ``TopoConfig`` (uses ``elf_rho_cut``).
        nthreads: OpenMP thread count (0 uses library default).

    Returns:
        1D ``float64`` array of ELF values in ``[0, 1]``, shape ``(npt,)``.
    """
    mol, dm_arr, nspin = _resolve_mol_dm(mol_or_mf, dm)
    pts_arr = _norm_pts(pts)
    npt = int(pts_arr.shape[0])
    elf = np.empty(npt, dtype=np.float64)

    c_cfg = _cfg_c(cfg)
    job, fh, lib16, _keep = _init_c_job(mol)
    if nthreads > 0:
        job.nthreads = int(nthreads)
    try:
        rc = require_lib_gdft().gdft_topo_elf(
            ctypes.byref(job),
            ctypes.byref(c_cfg),
            int(nspin),
            ptr_double(dm_arr),
            ctypes.c_int64(npt),
            ptr_double(pts_arr),
            ptr_double(elf),
        )
        if rc != 0:
            raise GDFTError(f"gdft_topo_elf failed (rc={rc})", code=ffi.GDFT_ERR_RUNTIME)
    finally:
        lib16.g16_func_close(fh)
    return elf


def eval_nci(
    mol_or_mf: Any,
    pts: Any,
    dm: np.ndarray | None = None,
    *,
    cfg: TopoConfig | None = None,
    nthreads: int = 0,
) -> NCIResult:
    """Evaluate Non-Covalent Interaction (NCI) reduced density gradient and signed lambda_2 * rho.

    Args:
        mol_or_mf: ``Mole`` instance or converged SCF object.
        pts: Evaluation coordinates in bohr, shape ``(npt, 3)`` or ``(3,)``.
        dm: Optional AO density matrix of shape ``(nao, nao)`` or ``(2, nao, nao)``.
        cfg: Optional ``TopoConfig`` (uses ``nci_rho_cut``).
        nthreads: OpenMP thread count (0 uses library default).

    Returns:
        ``NCIResult`` containing ``rdg`` and ``sign_l2_rho``, each of shape ``(npt,)``.
    """
    mol, dm_arr, nspin = _resolve_mol_dm(mol_or_mf, dm)
    pts_arr = _norm_pts(pts)
    npt = int(pts_arr.shape[0])
    rdg = np.empty(npt, dtype=np.float64)
    sign_l2 = np.empty(npt, dtype=np.float64)

    c_cfg = _cfg_c(cfg)
    job, fh, lib16, _keep = _init_c_job(mol)
    if nthreads > 0:
        job.nthreads = int(nthreads)
    try:
        rc = require_lib_gdft().gdft_topo_nci(
            ctypes.byref(job),
            ctypes.byref(c_cfg),
            int(nspin),
            ptr_double(dm_arr),
            ctypes.c_int64(npt),
            ptr_double(pts_arr),
            ptr_double(rdg),
            ptr_double(sign_l2),
        )
        if rc != 0:
            raise GDFTError(f"gdft_topo_nci failed (rc={rc})", code=ffi.GDFT_ERR_RUNTIME)
    finally:
        lib16.g16_func_close(fh)
    return NCIResult(rdg=rdg, sign_l2_rho=sign_l2)


def find_cps(
    mol_or_mf: Any,
    dm: np.ndarray | None = None,
    *,
    cfg: TopoConfig | None = None,
    max_cp: int = 0,
    nthreads: int = 0,
) -> list[CriticalPoint]:
    """Locate and classify QTAIM critical points of the electron density.

    Args:
        mol_or_mf: ``Mole`` instance or converged SCF object.
        dm: Optional AO density matrix of shape ``(nao, nao)`` or ``(2, nao, nao)``.
        cfg: Optional ``TopoConfig`` overriding CP search tolerances.
        max_cp: Output buffer capacity; 0 selects ``max(64, 16 * natm)``.
        nthreads: OpenMP thread count (0 uses library default).

    Returns:
        List of ``CriticalPoint`` records sorted by CP type and descending density.
    """
    mol, dm_arr, nspin = _resolve_mol_dm(mol_or_mf, dm)
    cap = int(max_cp) if max_cp > 0 else max(64, 16 * int(mol.natm))
    buf = (ffi.gdft_topo_cp * cap)()
    ncp = ctypes.c_int(0)

    c_cfg = _cfg_c(cfg)
    job, fh, lib16, _keep = _init_c_job(mol)
    if nthreads > 0:
        job.nthreads = int(nthreads)
    try:
        rc = require_lib_gdft().gdft_topo_cp_find(
            ctypes.byref(job),
            ctypes.byref(c_cfg),
            int(nspin),
            ptr_double(dm_arr),
            int(cap),
            buf,
            ctypes.byref(ncp),
        )
        if rc != 0:
            raise GDFTError(f"gdft_topo_cp_find failed (rc={rc})", code=ffi.GDFT_ERR_RUNTIME)
    finally:
        lib16.g16_func_close(fh)
    out: list[CriticalPoint] = []
    for i in range(int(ncp.value)):
        c = buf[i]
        kind = int(c.kind)
        out.append(
            CriticalPoint(
                xyz=np.array([c.xyz[0], c.xyz[1], c.xyz[2]], dtype=np.float64),
                rho=float(c.rho),
                lap=float(c.lap),
                eig=np.array([c.eig[0], c.eig[1], c.eig[2]], dtype=np.float64),
                ellipticity=float(c.ellipticity),
                g_kin=float(c.g_kin),
                v_pot=float(c.v_pot),
                h_tot=float(c.h_tot),
                rank=int(c.rank),
                sig=int(c.sig),
                kind=kind,
                kind_name=_CP_KIND_NAMES.get(kind, "UNKNOWN"),
                atom_a=int(c.atom_a),
                atom_b=int(c.atom_b),
            )
        )
    return out


def poincare_hopf(cps: list[CriticalPoint]) -> tuple[int, int, int, int, int]:
    """Compute critical-point counts and the Poincare-Hopf Euler characteristic.

    Args:
        cps: Sequence of ``CriticalPoint`` records returned by :func:`find_cps`.

    Returns:
        Tuple ``(n_ncp, n_bcp, n_rcp, n_ccp, euler_chi)`` where
        ``euler_chi = n_ncp - n_bcp + n_rcp - n_ccp`` equals 1 for any finite molecule.
    """
    n_ncp = sum(1 for cp in cps if cp.kind == ffi.GDFT_CP_NCP)
    n_bcp = sum(1 for cp in cps if cp.kind == ffi.GDFT_CP_BCP)
    n_rcp = sum(1 for cp in cps if cp.kind == ffi.GDFT_CP_RCP)
    n_ccp = sum(1 for cp in cps if cp.kind == ffi.GDFT_CP_CCP)
    return n_ncp, n_bcp, n_rcp, n_ccp, n_ncp - n_bcp + n_rcp - n_ccp


def bader_charges(
    mol_or_mf: Any,
    dm: np.ndarray | None = None,
    *,
    cfg: TopoConfig | None = None,
    grid_lvl: int | None = None,
    nthreads: int = 0,
) -> BaderResult:
    """Integrate QTAIM atomic basins to compute Bader populations, net charges, and atomic dipoles.

    Args:
        mol_or_mf: ``Mole`` instance or converged SCF object.
        dm: Optional AO density matrix of shape ``(nao, nao)`` or ``(2, nao, nao)``.
        cfg: Optional ``TopoConfig`` overriding ascent step, capture radius, or grid level.
        grid_lvl: Optional Becke quadrature grid level override (0=default, 3=ultrafine, 4=superfine).
        nthreads: OpenMP thread count (0 uses library default).

    Returns:
        ``BaderResult`` containing ``pop``, ``charges``, ``dipoles`` (e*bohr), and ``total_electrons``.
    """
    mol, dm_arr, nspin = _resolve_mol_dm(mol_or_mf, dm)
    natm = int(mol.natm)
    pop = np.empty(natm, dtype=np.float64)
    charges = np.empty(natm, dtype=np.float64)
    dipoles = np.empty((natm, 3), dtype=np.float64)

    c_cfg = _cfg_c(cfg)
    if grid_lvl is not None:
        c_cfg.grid_lvl = int(grid_lvl)
    job, fh, lib16, _keep = _init_c_job(mol)
    if nthreads > 0:
        job.nthreads = int(nthreads)
    try:
        rc = require_lib_gdft().gdft_topo_bader(
            ctypes.byref(job),
            ctypes.byref(c_cfg),
            int(nspin),
            ptr_double(dm_arr),
            ptr_double(pop),
            ptr_double(charges),
            ptr_double(dipoles),
        )
        if rc != 0:
            raise GDFTError(f"gdft_topo_bader failed (rc={rc})", code=ffi.GDFT_ERR_RUNTIME)
    finally:
        lib16.g16_func_close(fh)
    return BaderResult(pop=pop, charges=charges, dipoles=dipoles, total_electrons=float(np.sum(pop)))


__all__ = [
    "BaderResult",
    "CriticalPoint",
    "DensityProps",
    "NCIResult",
    "TopoConfig",
    "bader_charges",
    "default_config",
    "eval_density",
    "eval_elf",
    "eval_nci",
    "find_cps",
    "poincare_hopf",
]
