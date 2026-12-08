"""Scalar-relativistic X2C and DKH2 Hamiltonians mirroring pyscf.x2c (C11 gdft_x2c_ham / gdft_dkh2_ham)."""

from __future__ import annotations

import ctypes
import json
from typing import Any

import numpy as np

from . import _ffi as ffi
from ._bridge import require_lib_gdft
from ._intor import eval_intor, get_blas_ptr
from .errors import GDFTValidationError
from .gto import Mole

LIGHT_SPEED_AU = 137.035999084


def _bind_rel_fn(name: str) -> Any:
    lib = require_lib_gdft()
    fn = getattr(lib, name)
    fn.restype = None
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int64,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int64,
    ]
    return fn


def get_hcore(
    mol: Mole,
    *,
    method: str = "x2c",
    light_speed: float = LIGHT_SPEED_AU,
    tol: float = 1e-12,
) -> np.ndarray:
    """Build scalar-relativistic X2C or DKH2 1-electron core Hamiltonian via compiled C11 kernels."""
    if not isinstance(mol, Mole):
        raise GDFTValidationError("mol must be a gdft.gto.Mole instance", code=ffi.GDFT_ERR_NULL, field="mol")
    mol._ensure_built()
    ovlp = np.ascontiguousarray(eval_intor(mol, "int1e_ovlp"), dtype=np.float64)
    kin = np.ascontiguousarray(eval_intor(mol, "int1e_kin"), dtype=np.float64)
    nuc = np.ascontiguousarray(eval_intor(mol, "int1e_nuc"), dtype=np.float64)
    pnucp = np.ascontiguousarray(eval_intor(mol, "int1e_pnucp"), dtype=np.float64)
    nao = int(ovlp.shape[0])
    out = np.zeros((nao, nao), dtype=np.float64)
    bl = get_blas_ptr(mol)

    m = method.strip().lower()
    if m in ("x2c", "sfx2c", "sfx2c1e"):
        fn = _bind_rel_fn("gdft_x2c_ham")
    elif m == "dkh2":
        fn = _bind_rel_fn("gdft_dkh2_ham")
    else:
        raise GDFTValidationError(
            f"unsupported relativistic method '{method}'", code=ffi.GDFT_ERR_PARAM, field="method"
        )

    fn(
        bl,
        ovlp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        kin.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        nuc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        pnucp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        nao,
        float(light_speed),
        float(tol),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        0,
    )
    return out


class X2C:
    """Spin-free X2C1e Hamiltonian helper mirroring pyscf.x2c.x2c.X2C, with explicit DLU-X2C opt-in."""

    def __init__(self, mol: Mole, *, light_speed: float = LIGHT_SPEED_AU, dlu: bool = False) -> None:
        if not isinstance(mol, Mole):
            raise GDFTValidationError("mol must be a gdft.gto.Mole instance", code=ffi.GDFT_ERR_NULL, field="mol")
        mol._ensure_built()
        self.mol = mol
        self.light_speed = float(light_speed)
        self.with_dlu = bool(dlu)

    def DLU(self, enabled: bool = True) -> X2C:
        """Enable or disable explicit Diagonal Local Approximation to the Unitary decoupling (DLU-X2C)."""
        return X2C(self.mol, light_speed=self.light_speed, dlu=bool(enabled))

    dlu = DLU

    def __repr__(self) -> str:
        mode = "DLU-X2C" if self.with_dlu else "X2C"
        return f"<gdft.x2c.{mode} natm={self.mol.natm} basis='{self.mol.basis}'>"

    def get_hcore(self, mol: Mole | None = None) -> np.ndarray:
        return get_hcore(mol or self.mol, method="x2c", light_speed=self.light_speed)

    def to_dict(self) -> dict[str, Any]:
        return {"class": "X2C", "mol": self.mol.to_dict(), "light_speed": self.light_speed, "dlu": self.with_dlu}

    def to_json(self) -> str:
        return json.dumps(self.to_dict())


def sfx2c1e(mf: Any, *, dlu: bool = False) -> Any:
    """Enable spin-free one-electron X2C scalar relativity on a mean-field object (dlu=True selects DLU-X2C)."""
    if hasattr(mf, "x2c"):
        out = mf.x2c()
        out.with_dlu = bool(dlu)
        return out
    raise GDFTValidationError(
        f"object of type {type(mf).__name__} does not support sfx2c1e",
        code=ffi.GDFT_ERR_PARAM,
        field="mf",
    )


def dlu_sfx2c1e(mf: Any) -> Any:
    """Enable explicit Diagonal Local Approximation spin-free X2C1e (DLU-X2C) on a mean-field object."""
    return sfx2c1e(mf, dlu=True)


sfx2c = sfx2c1e


def dkh2(mf: Any) -> Any:
    """Enable spin-free DKH2 scalar relativity on a mean-field object."""
    if hasattr(mf, "dkh2"):
        return mf.dkh2()
    raise GDFTValidationError(
        f"object of type {type(mf).__name__} does not support dkh2",
        code=ffi.GDFT_ERR_PARAM,
        field="mf",
    )


class _X2CNamespace:
    """Submodule-compatible namespace mirroring pyscf.x2c.x2c."""

    X2C = X2C
    SpinFreeX2CHelper = X2C
    get_hcore = staticmethod(get_hcore)
    sfx2c1e = staticmethod(sfx2c1e)
    dlu_sfx2c1e = staticmethod(dlu_sfx2c1e)
    sfx2c = staticmethod(sfx2c)
    dkh2 = staticmethod(dkh2)


x2c = _X2CNamespace()


class _DCBCint(ctypes.Structure):
    """C11 gdft_dcb_cint table of libcint spinor integral addresses."""

    _fields_ = [
        ("cgto_spinor", ctypes.c_int64),
        ("ovlp_spinor", ctypes.c_int64),
        ("nuc_spinor", ctypes.c_int64),
        ("spsp_spinor", ctypes.c_int64),
        ("spnucsp_spinor", ctypes.c_int64),
        ("eri_llll", ctypes.c_int64),
        ("eri_ssll", ctypes.c_int64),
        ("eri_ssss", ctypes.c_int64),
        ("eri_gaunt_lsls", ctypes.c_int64),
        ("eri_gaunt_lssl", ctypes.c_int64),
        ("eri_breit_lsls", ctypes.c_int64),
        ("eri_breit_lssl", ctypes.c_int64),
    ]


class _DCBCfg(ctypes.Structure):
    """C11 gdft_dcb_cfg solver configuration."""

    _fields_ = [
        ("natm", ctypes.c_int),
        ("nbas", ctypes.c_int),
        ("nelec", ctypes.c_int),
        ("mode", ctypes.c_int),
        ("max_iter", ctypes.c_int),
        ("nthreads", ctypes.c_int),
        ("light_speed", ctypes.c_double),
        ("e_nuc", ctypes.c_double),
        ("conv_tol", ctypes.c_double),
        ("lin_dep_tol", ctypes.c_double),
    ]


class _DCBRes(ctypes.Structure):
    """C11 gdft_dcb_res converged energies and metadata."""

    _fields_ = [
        ("e_tot", ctypes.c_double),
        ("e_elec", ctypes.c_double),
        ("e_1e", ctypes.c_double),
        ("e_2e", ctypes.c_double),
        ("n2c", ctypes.c_int),
        ("n4c", ctypes.c_int),
        ("niter", ctypes.c_int),
        ("converged", ctypes.c_int),
    ]


class _EPRGTensorRes(ctypes.Structure):
    """C11 gdft_epr_gtensor_res relativistic g-tensor output."""

    _fields_ = [
        ("g_tot", ctypes.c_double * 9),
        ("g_rmc", ctypes.c_double * 9),
        ("g_gc", ctypes.c_double * 9),
        ("g_ozsoc", ctypes.c_double * 9),
        ("g_princ", ctypes.c_double * 3),
        ("dg_ppm", ctypes.c_double * 3),
        ("dg_iso_ppm", ctypes.c_double),
    ]


class _EPRZFSRes(ctypes.Structure):
    """C11 gdft_epr_zfs_res zero-field splitting D-tensor output."""

    _fields_ = [
        ("d_tot", ctypes.c_double * 9),
        ("d_soc", ctypes.c_double * 9),
        ("d_ss", ctypes.c_double * 9),
        ("d_princ", ctypes.c_double * 3),
        ("D_cm", ctypes.c_double),
        ("E_cm", ctypes.c_double),
        ("e_over_d", ctypes.c_double),
    ]


def _load_cint_spinor_table() -> _DCBCint:
    """Resolve libcint spinor integral addresses from the loaded libcint shared library."""
    from ._bridge import require_lib_g16

    lib16 = require_lib_g16()

    def _addr(sym: str) -> int:
        fn = getattr(lib16, sym, None)
        if fn is None:
            return 0
        return int(ctypes.cast(fn, ctypes.c_void_p).value or 0)

    return _DCBCint(
        cgto_spinor=_addr("CINTcgto_spinor"),
        ovlp_spinor=_addr("int1e_ovlp_spinor"),
        nuc_spinor=_addr("int1e_nuc_spinor"),
        spsp_spinor=_addr("int1e_spsp_spinor"),
        spnucsp_spinor=_addr("int1e_spnucsp_spinor"),
        eri_llll=_addr("int2e_spinor"),
        eri_ssll=_addr("int2e_spsp1_spinor"),
        eri_ssss=_addr("int2e_spsp1spsp2_spinor"),
        eri_gaunt_lsls=_addr("int2e_ssp1ssp2_spinor"),
        eri_gaunt_lssl=_addr("int2e_ssp1sps2_spinor"),
        eri_breit_lsls=_addr("int2e_breit_ssp1ssp2_spinor"),
        eri_breit_lssl=_addr("int2e_breit_ssp1sps2_spinor"),
    )


def dcb_scf(
    mol: Mole,
    *,
    with_gaunt: bool = False,
    with_breit: bool = False,
    light_speed: float = 137.03599967994,
    conv_tol: float = 1e-10,
    max_cycle: int = 80,
    lin_dep_tol: float = 1e-10,
) -> dict[str, Any]:
    """Run native C11 4-component Dirac-Coulomb(-Gaunt/-Breit) Hartree-Fock on a Mole.

    Args:
        mol: Built `gdft.gto.Mole` instance.
        with_gaunt: Include the magnetic Gaunt two-electron interaction.
        with_breit: Include the full Breit (Gaunt + gauge) two-electron interaction.
        light_speed: Speed of light in atomic units (default 137.03599967994).
        conv_tol: SCF energy convergence threshold in Hartree.
        max_cycle: Maximum DIIS SCF iterations.
        lin_dep_tol: Metric eigenvalue cutoff for orthogonalization.

    Returns:
        Dictionary containing `e_tot`, `e_elec`, `e_1e`, `e_2e`, `n2c`, `n4c`,
        `niter`, `converged`, `mo_energy`, and complex `dm`.
    """
    from ._intor import _build_cint_tables

    if not isinstance(mol, Mole):
        raise GDFTValidationError("mol must be a gdft.gto.Mole instance", code=ffi.GDFT_ERR_NULL, field="mol")
    mol._ensure_built()
    tbl = _build_cint_tables(mol, cart=False)
    ci = _load_cint_spinor_table()
    if ci.cgto_spinor == 0 or ci.ovlp_spinor == 0:
        raise GDFTValidationError("libcint spinor integrals unavailable", code=ffi.GDFT_ERR_RUNTIME, field="libcint")

    lib = require_lib_gdft()
    fn = lib.gdft_dcb_scf
    fn.restype = ctypes.c_int
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_DCBCint),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(_DCBCfg),
        ctypes.POINTER(_DCBRes),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]

    mode = 2 if with_breit else (1 if with_gaunt else 0)
    atm = np.ascontiguousarray(tbl.atm, dtype=np.int32)
    bas = np.ascontiguousarray(tbl.bas, dtype=np.int32)
    env = np.ascontiguousarray(tbl.env, dtype=np.float64)
    nelec = int(mol.nelectron)
    e_nuc = float(mol.energy_nuc())

    # Determine n2c from CINTcgto_spinor to size optional output buffers.
    from ._bridge import require_lib_g16

    lib16 = require_lib_g16()
    cgto_fn = lib16.CINTcgto_spinor
    cgto_fn.restype = ctypes.c_int
    cgto_fn.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
    bas_ptr = bas.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
    n2c = sum(int(cgto_fn(s, bas_ptr)) for s in range(int(tbl.nbas)))
    n4c = 2 * n2c

    mo_energy = np.zeros(n4c, dtype=np.float64)
    dm_re = np.zeros((n4c, n4c), dtype=np.float64)
    dm_im = np.zeros((n4c, n4c), dtype=np.float64)
    cfg = _DCBCfg(
        natm=int(tbl.natm),
        nbas=int(tbl.nbas),
        nelec=nelec,
        mode=mode,
        max_iter=int(max_cycle),
        nthreads=1,
        light_speed=float(light_speed),
        e_nuc=e_nuc,
        conv_tol=float(conv_tol),
        lin_dep_tol=float(lin_dep_tol),
    )
    res = _DCBRes()
    rc = fn(
        tbl.bl,
        ctypes.byref(ci),
        atm.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        bas_ptr,
        env.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.byref(cfg),
        ctypes.byref(res),
        mo_energy.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        dm_re.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        dm_im.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    if rc != 0:
        raise GDFTValidationError(f"gdft_dcb_scf failed (rc={rc})", code=ffi.GDFT_ERR_RUNTIME, field="dcb")

    return {
        "e_tot": float(res.e_tot),
        "e_elec": float(res.e_elec),
        "e_1e": float(res.e_1e),
        "e_2e": float(res.e_2e),
        "n2c": int(res.n2c),
        "n4c": int(res.n4c),
        "niter": int(res.niter),
        "converged": bool(res.converged),
        "mo_energy": mo_energy,
        "dm": dm_re + 1j * dm_im,
    }


class DHF:
    """4-component Dirac-Coulomb(-Gaunt/-Breit) Hartree-Fock solver mirroring `pyscf.scf.DHF`."""

    def __init__(
        self,
        mol: Mole,
        *,
        with_gaunt: bool = False,
        with_breit: bool = False,
        light_speed: float = 137.03599967994,
    ) -> None:
        """Initialize a 4-component Dirac-Hartree-Fock driver on `mol`."""
        self.mol = mol
        self.with_gaunt = bool(with_gaunt)
        self.with_breit = bool(with_breit)
        self.light_speed = float(light_speed)
        self.conv_tol: float = 1e-10
        self.max_cycle: int = 80
        self.e_tot: float = 0.0
        self.converged: bool = False
        self.mo_energy: np.ndarray | None = None
        self.dm: np.ndarray | None = None

    def kernel(self) -> float:
        """Run the 4-component DCB SCF and return the total relativistic energy in Hartree."""
        out = dcb_scf(
            self.mol,
            with_gaunt=self.with_gaunt,
            with_breit=self.with_breit,
            light_speed=self.light_speed,
            conv_tol=self.conv_tol,
            max_cycle=self.max_cycle,
        )
        self.e_tot = out["e_tot"]
        self.converged = out["converged"]
        self.mo_energy = out["mo_energy"]
        self.dm = out["dm"]
        return self.e_tot

    def run(self) -> DHF:
        """Run `kernel()` and return `self` for PySCF-style method chaining."""
        self.kernel()
        return self


def epr_gtensor(mol: Mole) -> dict[str, Any]:
    """Compute the relativistic EPR electronic g-tensor for an open-shell `Mole` via C11 `gdft_epr_gtensor_run`."""
    from ._intor import _init_c_job

    mol._ensure_built()
    job, fh, lib16, _keep = _init_c_job(mol)
    try:
        lib = require_lib_gdft()
        fn = lib.gdft_epr_gtensor_run
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(ffi.gdft_job), ctypes.POINTER(_EPRGTensorRes)]
        res = _EPRGTensorRes()
        rc = fn(ctypes.byref(job), ctypes.byref(res))
        if rc != 0:
            raise GDFTValidationError(f"gdft_epr_gtensor_run failed (rc={rc})", code=ffi.GDFT_ERR_RUNTIME, field="epr")
        return {
            "g_tot": np.array(res.g_tot, dtype=np.float64).reshape(3, 3),
            "g_rmc": np.array(res.g_rmc, dtype=np.float64).reshape(3, 3),
            "g_gc": np.array(res.g_gc, dtype=np.float64).reshape(3, 3),
            "g_ozsoc": np.array(res.g_ozsoc, dtype=np.float64).reshape(3, 3),
            "g_princ": np.array(res.g_princ, dtype=np.float64),
            "dg_ppm": np.array(res.dg_ppm, dtype=np.float64),
            "dg_iso_ppm": float(res.dg_iso_ppm),
        }
    finally:
        lib16.g16_func_close(fh)


def epr_zfs(mol: Mole, *, use_cp_neese: bool = False) -> dict[str, Any]:
    """Compute the zero-field splitting D-tensor (Pederson-Khanna or coupled-perturbed Neese) via C11 `gdft_epr_zfs_run`."""
    from ._intor import _init_c_job

    mol._ensure_built()
    job, fh, lib16, _keep = _init_c_job(mol)
    try:
        lib = require_lib_gdft()
        fn = lib.gdft_epr_zfs_run
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(ffi.gdft_job), ctypes.c_int, ctypes.POINTER(_EPRZFSRes)]
        res = _EPRZFSRes()
        rc = fn(ctypes.byref(job), int(bool(use_cp_neese)), ctypes.byref(res))
        if rc != 0:
            raise GDFTValidationError(f"gdft_epr_zfs_run failed (rc={rc})", code=ffi.GDFT_ERR_RUNTIME, field="zfs")
        return {
            "d_tot": np.array(res.d_tot, dtype=np.float64).reshape(3, 3),
            "d_soc": np.array(res.d_soc, dtype=np.float64).reshape(3, 3),
            "d_ss": np.array(res.d_ss, dtype=np.float64).reshape(3, 3),
            "d_princ": np.array(res.d_princ, dtype=np.float64),
            "D_cm": float(res.D_cm),
            "E_cm": float(res.E_cm),
            "e_over_d": float(res.e_over_d),
        }
    finally:
        lib16.g16_func_close(fh)


def epr_hyperfine(mol: Mole) -> dict[str, np.ndarray]:
    """Compute isotropic Fermi-contact and anisotropic spin-dipole hyperfine tensors in MHz via C11 `gdft_epr_hyperfine_run`."""
    from ._intor import _init_c_job

    mol._ensure_built()
    job, fh, lib16, _keep = _init_c_job(mol)
    try:
        lib = require_lib_gdft()
        fn = lib.gdft_epr_hyperfine_run
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.POINTER(ffi.gdft_job),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        natm = int(mol.natm)
        a_iso = np.zeros(natm, dtype=np.float64)
        a_dip = np.zeros((natm, 3, 3), dtype=np.float64)
        a_princ = np.zeros((natm, 3), dtype=np.float64)
        rc = fn(
            ctypes.byref(job),
            a_iso.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            a_dip.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            a_princ.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        if rc != 0:
            raise GDFTValidationError(
                f"gdft_epr_hyperfine_run failed (rc={rc})", code=ffi.GDFT_ERR_RUNTIME, field="hyperfine"
            )
        return {"a_iso_mhz": a_iso, "a_dip_mhz": a_dip, "a_princ_mhz": a_princ}
    finally:
        lib16.g16_func_close(fh)


def cvs_eom_ccsd(mol: Mole, *, cvs_ncore: int = 1, nroots: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Compute core-valence-separated CVS-EOM-CCSD XAS excitation energies (Hartree) and oscillator strengths.

    Args:
        mol: Built closed-shell `gdft.gto.Mole` instance.
        cvs_ncore: Number of lowest occupied core orbitals defining the CVS projector.
        nroots: Number of lowest core-excited states to converge.

    Returns:
        Tuple `(exc_ha, osc)` of excitation energies in Hartree and dimensionless oscillator strengths.
    """
    from ._intor import _init_c_job

    mol._ensure_built()
    job, fh, lib16, _keep = _init_c_job(mol)
    try:
        lib = require_lib_gdft()
        fn = lib.gdft_cvs_eomcc_run
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.POINTER(ffi.gdft_job),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        exc = np.zeros(int(nroots), dtype=np.float64)
        osc = np.zeros(int(nroots), dtype=np.float64)
        rc = fn(
            ctypes.byref(job),
            int(cvs_ncore),
            int(nroots),
            exc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            osc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        if rc != 0:
            raise GDFTValidationError(
                f"gdft_cvs_eomcc_run failed (rc={rc})", code=ffi.GDFT_ERR_RUNTIME, field="cvs_eom_ccsd"
            )
        return exc, osc
    finally:
        lib16.g16_func_close(fh)


__all__ = [
    "DHF",
    "LIGHT_SPEED_AU",
    "X2C",
    "cvs_eom_ccsd",
    "dcb_scf",
    "dkh2",
    "dlu_sfx2c1e",
    "epr_gtensor",
    "epr_hyperfine",
    "epr_zfs",
    "get_hcore",
    "sfx2c",
    "sfx2c1e",
    "x2c",
]
