"""Plane-wave / FFT Kohn-Sham DFT front end backed by C11 gdft_pw_run."""

from __future__ import annotations

import ctypes
from typing import Any

import numpy as np

from .. import _ffi as ffi
from ..errors import GDFTError, GDFTValidationError

_XC_MAP = {
    "none": 0,
    "hartree": 0,
    "free": 0,
    "lda": 1,
    "pw92": 1,
    "svwn": 1,
    "pbe": 2,
}

_SMEAR_MAP = {
    "fd": 0,
    "fermi": 0,
    "fermi-dirac": 0,
    "gauss": 1,
    "gaussian": 1,
    "mp1": 2,
    "methfessel-paxton": 2,
}

_SYM_Z = {
    "H": 1,
    "He": 2,
    "Li": 3,
    "Be": 4,
    "B": 5,
    "C": 6,
    "N": 7,
    "O": 8,
    "F": 9,
    "Ne": 10,
    "Na": 11,
    "Mg": 12,
    "Al": 13,
    "Si": 14,
    "P": 15,
    "S": 16,
    "Cl": 17,
    "Ar": 18,
}


class _PWConfig(ctypes.Structure):
    _fields_ = [
        ("lattice", ctypes.c_double * 9),
        ("natm", ctypes.c_int),
        ("z", ctypes.POINTER(ctypes.c_int)),
        ("xyz", ctypes.POINTER(ctypes.c_double)),
        ("z_val", ctypes.POINTER(ctypes.c_double)),
        ("r_loc", ctypes.POINTER(ctypes.c_double)),
        ("c_loc", ctypes.POINTER(ctypes.c_double)),
        ("ecut", ctypes.c_double),
        ("nfft", ctypes.c_int * 3),
        ("nk", ctypes.c_int * 3),
        ("kpts_frac", ctypes.POINTER(ctypes.c_double)),
        ("kpts_wgt", ctypes.POINTER(ctypes.c_double)),
        ("nk_explicit", ctypes.c_int),
        ("nbands", ctypes.c_int),
        ("nelec", ctypes.c_double),
        ("xc", ctypes.c_int),
        ("smear", ctypes.c_int),
        ("sigma", ctypes.c_double),
        ("max_iter", ctypes.c_int),
        ("tol_e", ctypes.c_double),
        ("tol_rho", ctypes.c_double),
        ("mix_beta", ctypes.c_double),
        ("kerker_q0", ctypes.c_double),
        ("diis_dim", ctypes.c_int),
        ("calc_force", ctypes.c_int),
        ("calc_stress", ctypes.c_int),
        ("nthreads", ctypes.c_int),
    ]


class _PWResult(ctypes.Structure):
    _fields_ = [
        ("converged", ctypes.c_int),
        ("iters", ctypes.c_int),
        ("nfft", ctypes.c_int * 3),
        ("nk", ctypes.c_int),
        ("nbands", ctypes.c_int),
        ("natm", ctypes.c_int),
        ("volume", ctypes.c_double),
        ("nelec_calc", ctypes.c_double),
        ("e_kin", ctypes.c_double),
        ("e_hartree", ctypes.c_double),
        ("e_xc", ctypes.c_double),
        ("e_loc", ctypes.c_double),
        ("e_ewald", ctypes.c_double),
        ("e_ent", ctypes.c_double),
        ("e_tot", ctypes.c_double),
        ("e_free", ctypes.c_double),
        ("e_fermi", ctypes.c_double),
        ("rho_res", ctypes.c_double),
        ("eigvals", ctypes.POINTER(ctypes.c_double)),
        ("occ", ctypes.POINTER(ctypes.c_double)),
        ("forces", ctypes.POINTER(ctypes.c_double)),
        ("stress", ctypes.c_double * 9),
    ]


def _pw_syms() -> tuple[Any, Any, Any]:
    """Bind C11 plane-wave symbols on LIB_GDFT."""
    lib = ffi.LIB_GDFT
    if lib is None or not hasattr(lib, "gdft_pw_run"):
        raise GDFTError("libgdft does not export gdft_pw_run", code=ffi.GDFT_ERR_RUNTIME)
    fn_init = lib.gdft_pw_cfg_init
    fn_init.argtypes = [ctypes.POINTER(_PWConfig)]
    fn_init.restype = None
    fn_run = lib.gdft_pw_run
    fn_run.argtypes = [ctypes.POINTER(_PWConfig), ctypes.POINTER(_PWResult)]
    fn_run.restype = ctypes.c_int
    fn_free = lib.gdft_pw_res_free
    fn_free.argtypes = [ctypes.POINTER(_PWResult)]
    fn_free.restype = None
    return fn_init, fn_run, fn_free


def _parse_atoms(atoms: Any) -> tuple[np.ndarray, np.ndarray]:
    """Convert atom list [(sym_or_Z, (x, y, z)), ...] into contiguous (z, xyz) arrays in Bohr."""
    if not atoms:
        return np.zeros(0, dtype=np.int32), np.zeros((0, 3), dtype=np.float64)
    zs: list[int] = []
    coords: list[list[float]] = []
    for entry in atoms:
        sym, pos = entry
        if isinstance(sym, (int, np.integer)):
            zs.append(int(sym))
        else:
            key = str(sym).strip().capitalize()
            if key not in _SYM_Z:
                raise GDFTValidationError(f"unsupported element '{sym}'", code=ffi.GDFT_ERR_PARAM, field="atoms")
            zs.append(_SYM_Z[key])
        coords.append([float(pos[0]), float(pos[1]), float(pos[2])])
    return np.ascontiguousarray(zs, dtype=np.int32), np.ascontiguousarray(coords, dtype=np.float64)


class PWDFT:
    """Plane-wave / FFT Kohn-Sham DFT solver backed by C11 gdft_pw_run."""

    def __init__(
        self,
        lattice: Any,
        atoms: Any = None,
        *,
        ecut: float = 10.0,
        xc: str = "lda",
        smear: str = "fd",
        sigma: float = 1.0e-3,
        nk: tuple[int, int, int] = (1, 1, 1),
        kpts_frac: Any = None,
        kpts_wgt: Any = None,
        nfft: tuple[int, int, int] = (0, 0, 0),
        nbands: int = 0,
        nelec: float = 0.0,
        z_val: Any = None,
        r_loc: Any = None,
        c_loc: Any = None,
        max_iter: int = 64,
        tol_e: float = 1.0e-10,
        tol_rho: float = 1.0e-8,
        mix_beta: float = 0.5,
        kerker_q0: float = 0.8,
        diis_dim: int = 8,
        nthreads: int = 1,
    ) -> None:
        """Configure a plane-wave DFT calculation on a 3D periodic lattice in Bohr."""
        self.lattice = np.ascontiguousarray(lattice, dtype=np.float64).reshape(3, 3)
        self.atoms = list(atoms) if atoms is not None else []
        self.ecut = float(ecut)
        self.xc = str(xc).strip().lower()
        self.smear = str(smear).strip().lower()
        self.sigma = float(sigma)
        self.nk = (int(nk[0]), int(nk[1]), int(nk[2]))
        self.kpts_frac = None if kpts_frac is None else np.ascontiguousarray(kpts_frac, dtype=np.float64).reshape(-1, 3)
        self.kpts_wgt = None if kpts_wgt is None else np.ascontiguousarray(kpts_wgt, dtype=np.float64).reshape(-1)
        self.nfft = (int(nfft[0]), int(nfft[1]), int(nfft[2]))
        self.nbands = int(nbands)
        self.nelec = float(nelec)
        self.z_val = None if z_val is None else np.ascontiguousarray(z_val, dtype=np.float64).reshape(-1)
        self.r_loc = None if r_loc is None else np.ascontiguousarray(r_loc, dtype=np.float64).reshape(-1)
        self.c_loc = None if c_loc is None else np.ascontiguousarray(c_loc, dtype=np.float64).reshape(-1, 4)
        self.max_iter = int(max_iter)
        self.tol_e = float(tol_e)
        self.tol_rho = float(tol_rho)
        self.mix_beta = float(mix_beta)
        self.kerker_q0 = float(kerker_q0)
        self.diis_dim = int(diis_dim)
        self.nthreads = int(nthreads)

        self.converged: bool = False
        self.iters: int = 0
        self.volume: float = 0.0
        self.nelec_calc: float = 0.0
        self.e_kin: float = 0.0
        self.e_hartree: float = 0.0
        self.e_xc: float = 0.0
        self.e_loc: float = 0.0
        self.e_ewald: float = 0.0
        self.e_ent: float = 0.0
        self.e_tot: float = 0.0
        self.e_free: float = 0.0
        self.e_fermi: float = 0.0
        self.rho_res: float = 0.0
        self.eigvals: np.ndarray | None = None
        self.occ: np.ndarray | None = None
        self.forces: np.ndarray | None = None
        self.stress_tensor: np.ndarray | None = None

    def kernel(self, *, calc_force: bool = False, calc_stress: bool = False) -> float:
        """Run C11 plane-wave SCF and return the variational free energy in Hartree."""
        if self.xc not in _XC_MAP:
            raise GDFTValidationError(f"unknown xc '{self.xc}'", code=ffi.GDFT_ERR_PARAM, field="xc")
        if self.smear not in _SMEAR_MAP:
            raise GDFTValidationError(f"unknown smear '{self.smear}'", code=ffi.GDFT_ERR_PARAM, field="smear")
        fn_init, fn_run, fn_free = _pw_syms()
        z_arr, xyz_arr = _parse_atoms(self.atoms)

        cfg = _PWConfig()
        fn_init(ctypes.byref(cfg))
        flat_lat = self.lattice.reshape(9)
        for i in range(9):
            cfg.lattice[i] = float(flat_lat[i])
        cfg.natm = len(z_arr)
        if cfg.natm > 0:
            cfg.z = z_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
            cfg.xyz = xyz_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        if self.z_val is not None:
            cfg.z_val = self.z_val.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        if self.r_loc is not None:
            cfg.r_loc = self.r_loc.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        if self.c_loc is not None:
            cfg.c_loc = self.c_loc.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        cfg.ecut = self.ecut
        cfg.nfft[0], cfg.nfft[1], cfg.nfft[2] = self.nfft
        cfg.nk[0], cfg.nk[1], cfg.nk[2] = self.nk
        if self.kpts_frac is not None:
            cfg.kpts_frac = self.kpts_frac.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            cfg.nk_explicit = int(self.kpts_frac.shape[0])
            if self.kpts_wgt is not None:
                cfg.kpts_wgt = self.kpts_wgt.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        cfg.nbands = self.nbands
        cfg.nelec = self.nelec
        cfg.xc = _XC_MAP[self.xc]
        cfg.smear = _SMEAR_MAP[self.smear]
        cfg.sigma = self.sigma
        cfg.max_iter = self.max_iter
        cfg.tol_e = self.tol_e
        cfg.tol_rho = self.tol_rho
        cfg.mix_beta = self.mix_beta
        cfg.kerker_q0 = self.kerker_q0
        cfg.diis_dim = self.diis_dim
        cfg.calc_force = 1 if calc_force else 0
        cfg.calc_stress = 1 if calc_stress else 0
        cfg.nthreads = self.nthreads

        res = _PWResult()
        rc = fn_run(ctypes.byref(cfg), ctypes.byref(res))
        if rc != 0:
            fn_free(ctypes.byref(res))
            raise GDFTError(f"gdft_pw_run failed with status {rc}", code=ffi.GDFT_ERR_RUNTIME)
        try:
            self.converged = bool(res.converged)
            self.iters = int(res.iters)
            self.nfft = (int(res.nfft[0]), int(res.nfft[1]), int(res.nfft[2]))
            self.volume = float(res.volume)
            self.nelec_calc = float(res.nelec_calc)
            self.e_kin = float(res.e_kin)
            self.e_hartree = float(res.e_hartree)
            self.e_xc = float(res.e_xc)
            self.e_loc = float(res.e_loc)
            self.e_ewald = float(res.e_ewald)
            self.e_ent = float(res.e_ent)
            self.e_tot = float(res.e_tot)
            self.e_free = float(res.e_free)
            self.e_fermi = float(res.e_fermi)
            self.rho_res = float(res.rho_res)
            self.eigvals = np.ctypeslib.as_array(res.eigvals, shape=(res.nk, res.nbands)).copy()
            self.occ = np.ctypeslib.as_array(res.occ, shape=(res.nk, res.nbands)).copy()
            if calc_force and res.natm > 0 and res.forces:
                self.forces = np.ctypeslib.as_array(res.forces, shape=(res.natm, 3)).copy()
            else:
                self.forces = None
            self.stress_tensor = np.array(list(res.stress), dtype=np.float64).reshape(3, 3) if calc_stress else None
        finally:
            fn_free(ctypes.byref(res))
        return self.e_free

    def run(self, *, calc_force: bool = False, calc_stress: bool = False) -> PWDFT:
        """Run plane-wave SCF and return self."""
        self.kernel(calc_force=calc_force, calc_stress=calc_stress)
        return self

    def grad(self) -> np.ndarray:
        """Return nuclear energy gradient dF/dR = -forces in Ha/bohr, shape (natm, 3)."""
        if self.forces is None:
            self.kernel(calc_force=True, calc_stress=False)
        assert self.forces is not None
        return -self.forces.copy()

    def stress(self) -> np.ndarray:
        """Return analytic 3x3 symmetric Cauchy stress tensor in Ha/bohr^3."""
        if self.stress_tensor is None:
            self.kernel(calc_force=False, calc_stress=True)
        assert self.stress_tensor is not None
        return self.stress_tensor.copy()


PWSCF = PWDFT

__all__ = ["PWDFT", "PWSCF"]
