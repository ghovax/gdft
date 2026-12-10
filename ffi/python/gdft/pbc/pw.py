r"""Plane-wave / FFT Kohn-Sham DFT front end backed by C11 gdft_pw_run.

All plane-wave energies, kinetic cutoffs, nuclear gradients, and Cauchy stress tensors are returned in atomic units (Hartree, :math:`\mathrm{Ha}/\mathrm{bohr}`, :math:`\mathrm{Ha}/\mathrm{bohr}^3`).
"""

from __future__ import annotations

import ctypes
from typing import Any

import numpy as np

from .. import _ffi as ffi
from ..errors import GDFTError, GDFTValidationError
from ..scf import _resolve_nthreads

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

_SYM_LIST = [
    "",
    "H",
    "He",
    "Li",
    "Be",
    "B",
    "C",
    "N",
    "O",
    "F",
    "Ne",
    "Na",
    "Mg",
    "Al",
    "Si",
    "P",
    "S",
    "Cl",
    "Ar",
    "K",
    "Ca",
    "Sc",
    "Ti",
    "V",
    "Cr",
    "Mn",
    "Fe",
    "Co",
    "Ni",
    "Cu",
    "Zn",
    "Ga",
    "Ge",
    "As",
    "Se",
    "Br",
    "Kr",
    "Rb",
    "Sr",
    "Y",
    "Zr",
    "Nb",
    "Mo",
    "Tc",
    "Ru",
    "Rh",
    "Pd",
    "Ag",
    "Cd",
    "In",
    "Sn",
    "Sb",
    "Te",
    "I",
    "Xe",
    "Cs",
    "Ba",
    "La",
    "Ce",
    "Pr",
    "Nd",
    "Pm",
    "Sm",
    "Eu",
    "Gd",
    "Tb",
    "Dy",
    "Ho",
    "Er",
    "Tm",
    "Yb",
    "Lu",
    "Hf",
    "Ta",
    "W",
    "Re",
    "Os",
    "Ir",
    "Pt",
    "Au",
    "Hg",
    "Tl",
    "Pb",
    "Bi",
    "Po",
    "At",
    "Rn",
]
_SYM_Z = {sym: idx for idx, sym in enumerate(_SYM_LIST) if sym}


class _UPFStruct(ctypes.Structure):
    _fields_ = [
        ("symbol", ctypes.c_char * 8),
        ("z", ctypes.c_int),
        ("z_valence", ctypes.c_double),
        ("l_max", ctypes.c_int),
        ("is_paw", ctypes.c_int),
        ("is_ultrasoft", ctypes.c_int),
        ("nmesh", ctypes.c_int),
        ("r", ctypes.POINTER(ctypes.c_double)),
        ("rab", ctypes.POINTER(ctypes.c_double)),
        ("v_loc", ctypes.POINTER(ctypes.c_double)),
        ("rho_atom", ctypes.POINTER(ctypes.c_double)),
        ("nproj", ctypes.c_int),
        ("proj_l", ctypes.POINTER(ctypes.c_int)),
        ("proj_rcut_idx", ctypes.POINTER(ctypes.c_int)),
        ("beta", ctypes.POINTER(ctypes.c_double)),
        ("dij", ctypes.POINTER(ctypes.c_double)),
    ]


class _TabPPStruct(ctypes.Structure):
    _fields_ = [
        ("z_valence", ctypes.c_double),
        ("nq_loc", ctypes.c_int),
        ("dq_loc", ctypes.c_double),
        ("v_loc_q", ctypes.POINTER(ctypes.c_double)),
        ("r_loc_lr", ctypes.c_double),
        ("nq_nl", ctypes.c_int),
        ("dq_nl", ctypes.c_double),
        ("nproj", ctypes.c_int),
        ("proj_l", ctypes.POINTER(ctypes.c_int)),
        ("dij0", ctypes.POINTER(ctypes.c_double)),
        ("beta_q", ctypes.POINTER(ctypes.c_double)),
        ("nq_core", ctypes.c_int),
        ("dq_core", ctypes.c_double),
        ("rho_core_q", ctypes.POINTER(ctypes.c_double)),
    ]


class TabulatedPP:
    """Tabulated reciprocal-space POTCAR/PAW potential in Hartree atomic units.

    Holds contiguous NumPy buffers backing a C11 ``gdft_pw_tab_pp`` struct so
    the plane-wave DFT engine evaluates user-supplied ``POTCAR`` potentials
    natively in C11.
    """

    def __init__(
        self,
        *,
        z_valence: float,
        v_loc_q: Any = None,
        dq_loc: float = 0.0,
        r_loc_lr: float = 0.0,
        proj_l: Any = None,
        dij0: Any = None,
        beta_q: Any = None,
        dq_nl: float = 0.0,
        rho_core_q: Any = None,
        dq_core: float = 0.0,
    ) -> None:
        """Create a C11-ready tabulated reciprocal-space pseudopotential."""
        self.z_valence = float(z_valence)
        self.r_loc_lr = float(r_loc_lr)
        self.dq_loc = float(dq_loc)
        self.dq_nl = float(dq_nl)
        self.dq_core = float(dq_core)

        self.v_loc_q = (
            np.ascontiguousarray(v_loc_q, dtype=np.float64).ravel()
            if v_loc_q is not None and np.asarray(v_loc_q).size > 0
            else np.zeros(0, dtype=np.float64)
        )
        self.proj_l = (
            np.ascontiguousarray(proj_l, dtype=np.int32).ravel()
            if proj_l is not None and np.asarray(proj_l).size > 0
            else np.zeros(0, dtype=np.int32)
        )
        nproj = int(self.proj_l.size)
        if nproj > 0 and dij0 is not None and beta_q is not None:
            self.dij0 = np.ascontiguousarray(dij0, dtype=np.float64).reshape(nproj, nproj)
            self.beta_q = np.ascontiguousarray(beta_q, dtype=np.float64).reshape(nproj, -1)
        else:
            nproj = 0
            self.proj_l = np.zeros(0, dtype=np.int32)
            self.dij0 = np.zeros((0, 0), dtype=np.float64)
            self.beta_q = np.zeros((0, 0), dtype=np.float64)
        self.rho_core_q = (
            np.ascontiguousarray(rho_core_q, dtype=np.float64).ravel()
            if rho_core_q is not None and np.asarray(rho_core_q).size > 0
            else np.zeros(0, dtype=np.float64)
        )

        st = _TabPPStruct()
        st.z_valence = self.z_valence
        st.r_loc_lr = self.r_loc_lr
        if self.v_loc_q.size >= 2 and self.dq_loc > 0.0:
            st.nq_loc = int(self.v_loc_q.size)
            st.dq_loc = self.dq_loc
            st.v_loc_q = self.v_loc_q.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        if nproj > 0 and self.beta_q.shape[1] >= 2 and self.dq_nl > 0.0:
            st.nq_nl = int(self.beta_q.shape[1])
            st.dq_nl = self.dq_nl
            st.nproj = nproj
            st.proj_l = self.proj_l.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
            st.dij0 = self.dij0.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            st.beta_q = self.beta_q.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        if self.rho_core_q.size >= 2 and self.dq_core > 0.0:
            st.nq_core = int(self.rho_core_q.size)
            st.dq_core = self.dq_core
            st.rho_core_q = self.rho_core_q.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        self._struct = st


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
        ("upf", ctypes.POINTER(ctypes.POINTER(_UPFStruct))),
        ("use_sym", ctypes.c_int),
        ("use_tetra", ctypes.c_int),
        ("n_dos", ctypes.c_int),
        ("dos_emin", ctypes.c_double),
        ("dos_emax", ctypes.c_double),
        ("tab_pp", ctypes.POINTER(ctypes.POINTER(_TabPPStruct))),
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
        ("e_nl", ctypes.c_double),
        ("nk_full", ctypes.c_int),
        ("nsym", ctypes.c_int),
        ("kpts_ibz", ctypes.POINTER(ctypes.c_double)),
        ("kpts_wgt", ctypes.POINTER(ctypes.c_double)),
        ("n_dos", ctypes.c_int),
        ("dos_e", ctypes.POINTER(ctypes.c_double)),
        ("dos", ctypes.POINTER(ctypes.c_double)),
    ]


def _pw_syms() -> tuple[Any, Any, Any]:
    """Bind C11 plane-wave driver symbols on LIB_GDFT."""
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


def _upf_syms() -> tuple[Any, Any]:
    """Bind C11 UPF v2 / PAW-XML parser symbols on LIB_GDFT."""
    lib = ffi.LIB_GDFT
    if lib is None or not hasattr(lib, "gdft_upf_parse_buf"):
        raise GDFTError("libgdft does not export gdft_upf_parse_buf", code=ffi.GDFT_ERR_RUNTIME)
    fn_parse = lib.gdft_upf_parse_buf
    fn_parse.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(_UPFStruct)]
    fn_parse.restype = ctypes.c_int
    fn_free = lib.gdft_upf_free
    fn_free.argtypes = [ctypes.POINTER(_UPFStruct)]
    fn_free.restype = None
    return fn_parse, fn_free


def _sym_tetra_syms() -> tuple[Any, Any]:
    """Bind C11 IBZ symmetry reduction and Bloechl tetrahedron DOS symbols on LIB_GDFT."""
    lib = ffi.LIB_GDFT
    if lib is None or not hasattr(lib, "gdft_pw_ibz_reduce"):
        raise GDFTError("libgdft does not export gdft_pw_ibz_reduce", code=ffi.GDFT_ERR_RUNTIME)
    fn_ibz = lib.gdft_pw_ibz_reduce
    fn_ibz.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int),
    ]
    fn_ibz.restype = ctypes.c_int
    fn_tet = lib.gdft_pw_tetra_dos
    fn_tet.argtypes = [
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    fn_tet.restype = ctypes.c_int
    return fn_ibz, fn_tet


class UPF:
    """In-memory UPF v2 or PAW-XML pseudopotential parsed by C11 gdft_upf_parse_buf."""

    def __init__(self, text: str | bytes) -> None:
        """Parse UPF v2 or PAW-XML text buffer into Hartree atomic units."""
        raw = text.encode("utf-8") if isinstance(text, str) else bytes(text)
        fn_parse, fn_free = _upf_syms()
        self._fn_free = fn_free
        self._struct = _UPFStruct()
        rc = fn_parse(raw, len(raw), ctypes.byref(self._struct))
        if rc != 0:
            raise GDFTValidationError("failed to parse UPF v2 / PAW-XML buffer", code=ffi.GDFT_ERR_PARAM, field="upf")

    @classmethod
    def from_string(cls, text: str | bytes) -> UPF:
        """Parse a UPF v2 or PAW-XML pseudopotential directly from an in-memory string."""
        return cls(text)

    @property
    def symbol(self) -> str:
        """Element symbol parsed from the pseudopotential header."""
        return self._struct.symbol.decode("utf-8", errors="ignore").strip()

    @property
    def z(self) -> int:
        """Atomic number of the element."""
        return int(self._struct.z)

    @property
    def z_valence(self) -> float:
        """Valence electron count."""
        return float(self._struct.z_valence)

    @property
    def l_max(self) -> int:
        """Maximum angular momentum channel."""
        return int(self._struct.l_max)

    @property
    def is_paw(self) -> bool:
        """True if parsed from PAW-XML or PAW UPF."""
        return bool(self._struct.is_paw)

    @property
    def nmesh(self) -> int:
        """Number of radial mesh points."""
        return int(self._struct.nmesh)

    @property
    def nproj(self) -> int:
        """Number of radial Kleinman-Bylander projectors."""
        return int(self._struct.nproj)

    def close(self) -> None:
        """Release native C memory owned by this parsed pseudopotential."""
        if getattr(self, "_struct", None) is not None and getattr(self, "_fn_free", None) is not None:
            self._fn_free(ctypes.byref(self._struct))
            self._fn_free = None

    def __del__(self) -> None:
        self.close()


def _parse_atoms(atoms: Any) -> tuple[np.ndarray, np.ndarray]:
    """Convert atom list [(sym_or_Z, (x, y, z)), ...] into contiguous (z, xyz) arrays in Bohr."""
    if not atoms:
        return np.zeros(0, dtype=np.int32), np.zeros((0, 3), dtype=np.float64)
    from ..gto import _parse_atoms as _gto_parse_atoms

    norm = [(str(s) if not isinstance(s, (int, np.integer)) else int(s), pos) for s, pos in atoms]
    try:
        zs, xyz, _ = _gto_parse_atoms(norm, "Bohr")
    except GDFTValidationError as exc:
        raise GDFTValidationError(str(exc), code=ffi.GDFT_ERR_PARAM, field="atoms") from exc
    return np.ascontiguousarray(zs, dtype=np.int32), np.ascontiguousarray(xyz, dtype=np.float64)


def ibz_reduce(
    lattice: Any,
    atoms: Any,
    nk: tuple[int, int, int],
    *,
    time_reversal: bool = True,
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """Reduce a uniform k-point mesh to the IBZ using crystal space-group + time-reversal symmetry.

    Returns (nsym, kpts_ibz_frac, kpts_wgt, k_map_full_to_ibz).
    """
    lat = np.ascontiguousarray(lattice, dtype=np.float64).reshape(3, 3)
    zs, xyz = _parse_atoms(atoms)
    nk_arr = np.ascontiguousarray([int(nk[0]), int(nk[1]), int(nk[2])], dtype=np.int32)
    nfull = int(nk_arr[0] * nk_arr[1] * nk_arr[2])
    kpts_buf = np.zeros((nfull, 3), dtype=np.float64)
    wgt_buf = np.zeros(nfull, dtype=np.float64)
    kmap_buf = np.zeros(nfull, dtype=np.int32)
    nsym_c = ctypes.c_int(0)
    nibz_c = ctypes.c_int(0)
    fn_ibz, _ = _sym_tetra_syms()
    rc = fn_ibz(
        lat.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        len(zs),
        zs.ctypes.data_as(ctypes.POINTER(ctypes.c_int)) if len(zs) > 0 else None,
        xyz.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if len(zs) > 0 else None,
        nk_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        1 if time_reversal else 0,
        ctypes.byref(nsym_c),
        ctypes.byref(nibz_c),
        kpts_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        wgt_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        kmap_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
    )
    if rc != 0:
        raise GDFTError(f"gdft_pw_ibz_reduce failed with rc={rc}", code=ffi.GDFT_ERR_RUNTIME)
    nibz = int(nibz_c.value)
    return int(nsym_c.value), kpts_buf[:nibz].copy(), wgt_buf[:nibz].copy(), kmap_buf


def tetra_dos(
    nk: tuple[int, int, int],
    eigvals: Any,
    e_grid: Any,
    k_map: Any = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate Bloechl linear tetrahedron DOS and integrated DOS on an energy grid in Hartree."""
    nk_arr = np.ascontiguousarray([int(nk[0]), int(nk[1]), int(nk[2])], dtype=np.int32)
    eigs = np.ascontiguousarray(eigvals, dtype=np.float64)
    grid = np.ascontiguousarray(e_grid, dtype=np.float64).ravel()
    kmap_arr = np.ascontiguousarray(k_map, dtype=np.int32).ravel() if k_map is not None else None
    dos_out = np.zeros(len(grid), dtype=np.float64)
    idos_out = np.zeros(len(grid), dtype=np.float64)
    _, fn_tet = _sym_tetra_syms()
    rc = fn_tet(
        nk_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        int(eigs.shape[1]),
        kmap_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)) if kmap_arr is not None else None,
        eigs.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        len(grid),
        grid.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        dos_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        idos_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    if rc != 0:
        raise GDFTError(f"gdft_pw_tetra_dos failed with rc={rc}", code=ffi.GDFT_ERR_RUNTIME)
    return dos_out, idos_out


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
        upf: Any = None,
        tab_pp: Any = None,
        use_sym: bool = False,
        use_tetra: bool = False,
        n_dos: int = 0,
        dos_emin: float = 0.0,
        dos_emax: float = 0.0,
        max_iter: int = 64,
        tol_e: float = 1.0e-10,
        tol_rho: float = 1.0e-8,
        mix_beta: float = 0.5,
        kerker_q0: float = 0.8,
        diis_dim: int = 8,
        calc_force: bool = False,
        calc_stress: bool = False,
        nthreads: int = 0,
    ) -> None:
        """Configure a plane-wave DFT calculation (all lengths in Bohr, energies in Hartree)."""
        lat = np.asarray(lattice, dtype=np.float64)
        if lat.shape != (3, 3):
            raise GDFTValidationError("lattice must have shape (3, 3)", code=ffi.GDFT_ERR_PARAM, field="lattice")
        self.lattice = np.ascontiguousarray(lat, dtype=np.float64)
        self.z, self.xyz = _parse_atoms(atoms)
        self.natm = len(self.z)
        self.ecut = float(ecut)
        xc_key = str(xc).strip().lower()
        if xc_key not in _XC_MAP:
            raise GDFTValidationError(f"unsupported xc '{xc}'", code=ffi.GDFT_ERR_PARAM, field="xc")
        self.xc = _XC_MAP[xc_key]
        sm_key = str(smear).strip().lower()
        if sm_key not in _SMEAR_MAP:
            raise GDFTValidationError(f"unsupported smear '{smear}'", code=ffi.GDFT_ERR_PARAM, field="smear")
        self.smear = _SMEAR_MAP[sm_key]
        self.sigma = float(sigma)
        self.nk = tuple(int(v) for v in nk)
        self.kpts_frac = None if kpts_frac is None else np.ascontiguousarray(kpts_frac, dtype=np.float64)
        self.kpts_wgt = None if kpts_wgt is None else np.ascontiguousarray(kpts_wgt, dtype=np.float64)
        self.nfft = tuple(int(v) for v in nfft)
        self.nbands = int(nbands)
        self.nelec = float(nelec)
        self.z_val = None if z_val is None else np.ascontiguousarray(z_val, dtype=np.float64)
        self.r_loc = None if r_loc is None else np.ascontiguousarray(r_loc, dtype=np.float64)
        self.c_loc = None if c_loc is None else np.ascontiguousarray(c_loc, dtype=np.float64)
        self.upf = upf
        self.tab_pp = tab_pp
        self.use_sym = bool(use_sym)
        self.use_tetra = bool(use_tetra)
        self.n_dos = int(n_dos)
        self.dos_emin = float(dos_emin)
        self.dos_emax = float(dos_emax)
        self.max_iter = int(max_iter)
        self.tol_e = float(tol_e)
        self.tol_rho = float(tol_rho)
        self.mix_beta = float(mix_beta)
        self.kerker_q0 = float(kerker_q0)
        self.diis_dim = int(diis_dim)
        self.calc_force = bool(calc_force)
        self.calc_stress = bool(calc_stress)
        self.nthreads = _resolve_nthreads(nthreads)

        self.converged: bool = False
        self.iters: int = 0
        self.volume: float = 0.0
        self.nelec_calc: float = 0.0
        self.e_kin: float = 0.0
        self.e_hartree: float = 0.0
        self.e_xc: float = 0.0
        self.e_loc: float = 0.0
        self.e_nl: float = 0.0
        self.e_ewald: float = 0.0
        self.e_ent: float = 0.0
        self.e_tot: float = 0.0
        self.e_free: float = 0.0
        self.e_fermi: float = 0.0
        self.rho_res: float = 0.0
        self.nk_full: int = 0
        self.nsym: int = 1
        self.eigvals: np.ndarray | None = None
        self.occ: np.ndarray | None = None
        self.kpts_ibz: np.ndarray | None = None
        self.kpts_wgt_out: np.ndarray | None = None
        self.dos_e: np.ndarray | None = None
        self.dos: np.ndarray | None = None
        self.forces: np.ndarray | None = None
        self.stress_tensor: np.ndarray | None = None

    def _resolve_upf(self) -> tuple[list[UPF], Any]:
        """Resolve per-species dict or per-atom list of UPF objects/strings to C pointer array."""
        if self.upf is None or self.natm == 0:
            return [], None
        owned: list[UPF] = []
        cache: dict[int, UPF] = {}
        ptr_arr = (ctypes.POINTER(_UPFStruct) * self.natm)()
        if isinstance(self.upf, dict):
            parsed: dict[int, UPF] = {}
            for k, v in self.upf.items():
                z_key = int(k) if isinstance(k, (int, np.integer)) else _SYM_Z[str(k).strip().capitalize()]
                if isinstance(v, UPF):
                    parsed[z_key] = v
                else:
                    obj = UPF.from_string(v)
                    owned.append(obj)
                    parsed[z_key] = obj
            for i in range(self.natm):
                zi = int(self.z[i])
                if zi in parsed:
                    ptr_arr[i] = ctypes.pointer(parsed[zi]._struct)
                else:
                    ptr_arr[i] = None
        else:
            if len(self.upf) != self.natm:
                raise GDFTValidationError("upf list length must equal natm", code=ffi.GDFT_ERR_PARAM, field="upf")
            for i, entry in enumerate(self.upf):
                if entry is None:
                    ptr_arr[i] = None
                elif isinstance(entry, UPF):
                    ptr_arr[i] = ctypes.pointer(entry._struct)
                else:
                    key = id(entry)
                    if key not in cache:
                        obj = UPF.from_string(entry)
                        owned.append(obj)
                        cache[key] = obj
                    ptr_arr[i] = ctypes.pointer(cache[key]._struct)
        return owned, ptr_arr

    def _resolve_tab_pp(self) -> tuple[list[TabulatedPP], Any]:
        """Resolve per-species dict or per-atom list of TabulatedPP objects to C pointer array."""
        if self.tab_pp is None or self.natm == 0:
            return [], None
        kept: list[TabulatedPP] = []
        ptr_arr = (ctypes.POINTER(_TabPPStruct) * self.natm)()
        if isinstance(self.tab_pp, dict):
            by_z: dict[int, TabulatedPP] = {}
            for k, v in self.tab_pp.items():
                if v is None:
                    continue
                z_key = int(k) if isinstance(k, (int, np.integer)) else _SYM_Z[str(k).strip().capitalize()]
                by_z[z_key] = v
                kept.append(v)
            for i in range(self.natm):
                zi = int(self.z[i])
                ptr_arr[i] = ctypes.pointer(by_z[zi]._struct) if zi in by_z else None
        else:
            if len(self.tab_pp) != self.natm:
                raise GDFTValidationError("tab_pp list length must equal natm", code=ffi.GDFT_ERR_PARAM, field="tab_pp")
            for i, entry in enumerate(self.tab_pp):
                if entry is None:
                    ptr_arr[i] = None
                else:
                    kept.append(entry)
                    ptr_arr[i] = ctypes.pointer(entry._struct)
        return kept, ptr_arr

    def kernel(self, *, calc_force: bool | None = None, calc_stress: bool | None = None) -> float:
        """Execute the C11 plane-wave Kohn-Sham SCF calculation and return variational free energy."""
        if calc_force is not None:
            self.calc_force = bool(calc_force)
        if calc_stress is not None:
            self.calc_stress = bool(calc_stress)
        fn_init, fn_run, fn_free = _pw_syms()
        cfg = _PWConfig()
        fn_init(ctypes.byref(cfg))
        for i in range(9):
            cfg.lattice[i] = float(self.lattice.ravel()[i])
        cfg.natm = self.natm
        if self.natm > 0:
            cfg.z = self.z.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
            cfg.xyz = self.xyz.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        if self.z_val is not None:
            cfg.z_val = self.z_val.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        if self.r_loc is not None:
            cfg.r_loc = self.r_loc.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        if self.c_loc is not None:
            cfg.c_loc = self.c_loc.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        owned_upfs, upf_ptrs = self._resolve_upf()
        if upf_ptrs is not None:
            cfg.upf = upf_ptrs
        _kept_tab, tab_ptrs = self._resolve_tab_pp()
        if tab_ptrs is not None:
            cfg.tab_pp = tab_ptrs
        cfg.ecut = self.ecut
        for d in range(3):
            cfg.nfft[d] = self.nfft[d]
            cfg.nk[d] = self.nk[d]
        if self.kpts_frac is not None:
            kpts = self.kpts_frac.reshape(-1, 3)
            cfg.nk_explicit = int(kpts.shape[0])
            cfg.kpts_frac = kpts.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            if self.kpts_wgt is not None:
                cfg.kpts_wgt = self.kpts_wgt.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        cfg.nbands = self.nbands
        cfg.nelec = self.nelec
        cfg.xc = self.xc
        cfg.smear = self.smear
        cfg.sigma = self.sigma
        cfg.max_iter = self.max_iter
        cfg.tol_e = self.tol_e
        cfg.tol_rho = self.tol_rho
        cfg.mix_beta = self.mix_beta
        cfg.kerker_q0 = self.kerker_q0
        cfg.diis_dim = self.diis_dim
        cfg.calc_force = 1 if self.calc_force else 0
        cfg.calc_stress = 1 if self.calc_stress else 0
        cfg.nthreads = self.nthreads
        cfg.use_sym = 1 if self.use_sym else 0
        cfg.use_tetra = 1 if self.use_tetra else 0
        cfg.n_dos = self.n_dos
        cfg.dos_emin = self.dos_emin
        cfg.dos_emax = self.dos_emax

        res = _PWResult()
        try:
            rc = fn_run(ctypes.byref(cfg), ctypes.byref(res))
            if rc != 0:
                raise GDFTError(f"gdft_pw_run failed with rc={rc}", code=ffi.GDFT_ERR_RUNTIME)
            self.converged = bool(res.converged)
            self.iters = int(res.iters)
            self.nfft = (int(res.nfft[0]), int(res.nfft[1]), int(res.nfft[2]))
            self.volume = float(res.volume)
            self.nelec_calc = float(res.nelec_calc)
            self.e_kin = float(res.e_kin)
            self.e_hartree = float(res.e_hartree)
            self.e_xc = float(res.e_xc)
            self.e_loc = float(res.e_loc)
            self.e_nl = float(res.e_nl)
            self.e_ewald = float(res.e_ewald)
            self.e_ent = float(res.e_ent)
            self.e_tot = float(res.e_tot)
            self.e_free = float(res.e_free)
            self.e_fermi = float(res.e_fermi)
            self.rho_res = float(res.rho_res)
            self.nk_full = int(res.nk_full)
            self.nsym = int(res.nsym)
            nk, nb = int(res.nk), int(res.nbands)
            self.eigvals = np.ctypeslib.as_array(res.eigvals, shape=(nk, nb)).copy()
            self.occ = np.ctypeslib.as_array(res.occ, shape=(nk, nb)).copy()
            if res.kpts_ibz:
                self.kpts_ibz = np.ctypeslib.as_array(res.kpts_ibz, shape=(nk, 3)).copy()
            if res.kpts_wgt:
                self.kpts_wgt_out = np.ctypeslib.as_array(res.kpts_wgt, shape=(nk,)).copy()
            if res.n_dos > 0 and res.dos_e and res.dos:
                self.dos_e = np.ctypeslib.as_array(res.dos_e, shape=(int(res.n_dos),)).copy()
                self.dos = np.ctypeslib.as_array(res.dos, shape=(int(res.n_dos),)).copy()
            if self.calc_force and self.natm > 0 and res.forces:
                self.forces = np.ctypeslib.as_array(res.forces, shape=(self.natm, 3)).copy()
            else:
                self.forces = np.zeros((self.natm, 3), dtype=np.float64) if self.calc_force else None
            if self.calc_stress:
                self.stress_tensor = np.array([res.stress[i] for i in range(9)], dtype=np.float64).reshape(3, 3)
            else:
                self.stress_tensor = None
        finally:
            fn_free(ctypes.byref(res))
            for obj in owned_upfs:
                obj.close()
        return self.e_free

    def run(self, *, calc_force: bool | None = None, calc_stress: bool | None = None) -> PWDFT:
        """Run plane-wave Kohn-Sham SCF and return self."""
        self.kernel(calc_force=calc_force, calc_stress=calc_stress)
        return self

    def grad(self) -> np.ndarray:
        r"""Return nuclear energy gradient :math:`\mathrm{d}E/\mathrm{d}\mathbf{R} = -\mathbf{F}` in :math:`\mathrm{Ha}/\mathrm{bohr}`, shape (natm, 3)."""
        if self.forces is None:
            self.kernel(calc_force=True, calc_stress=False)
        assert self.forces is not None
        return -self.forces.copy()

    def stress(self) -> np.ndarray:
        r"""Return analytic 3x3 symmetric Cauchy stress tensor in :math:`\mathrm{Ha}/\mathrm{bohr}^3`."""
        if self.stress_tensor is None:
            self.kernel(calc_force=False, calc_stress=True)
        assert self.stress_tensor is not None
        return self.stress_tensor.copy()


PWSCF = PWDFT

__all__ = ["PWDFT", "PWSCF", "UPF", "TabulatedPP", "ibz_reduce", "tetra_dos"]
