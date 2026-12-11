r"""libgdft Python API: PySCF-compatible interface, Shimazaki dielectric/DDH and fragment kernels,
MolSSI QCSchema, G16, and ASE.

Units:
    All numerical outputs across ``gdft`` are returned in atomic units unless explicitly
    documented otherwise: energies in Hartree (:math:`E_h`), lengths in bohr (:math:`a_0`),
    nuclear gradients in :math:`\mathrm{Hartree}/\mathrm{bohr}`, Hessians in
    :math:`\mathrm{Hartree}/\mathrm{bohr}^2`, dipole moments in :math:`e\,a_0`, polarizabilities
    in :math:`e^2 a_0^2 / E_h`, stresses in :math:`\mathrm{Hartree}/\mathrm{bohr}^3`, and time
    in :math:`\hbar / E_h`. Explicit physical-unit exceptions are documented at the call site
    (for example, harmonic vibrational frequencies and SOC constants in :math:`\mathrm{cm}^{-1}`,
    NMR shielding constants in ppm, EPR hyperfine couplings in MHz, ORD specific rotation in
    :math:`\mathrm{deg}\,\mathrm{dm}^{-1}\,(\mathrm{g}/\mathrm{mL})^{-1}`, and ASE/ecosystem
    adapters).
"""

from __future__ import annotations

import ctypes as _ctypes
import importlib as _importlib

from . import _ffi as ffi
from . import (
    ad,
    afqmc,
    almo,
    bridge,
    cc,
    df,
    dft,
    diel,
    dynamics,
    errors,
    g16,
    geomopt,
    grad,
    gto,
    hessian,
    lo,
    mcscf,
    ml,
    mlip,
    mp,
    nlr,
    pbc,
    prop,
    qcschema,
    qmc,
    rttddft,
    sapt,
    scf,
    semiempirical,
    solvent,
    symm,
    tdscf,
    tools,
    topology,
    trace,
    vasp,
    x2c,
)
from ._bridge import require_lib_gdft as _require_lib_gdft
from .ad import (
    GDFTDLPackTensor,
    ad_dft_vjp,
    ad_implicit_vjp,
    ddcosmo_vjp,
    mp2_vjp,
    opt_vjp,
    revolve_schedule,
    scf_vjp,
    tddft_vjp,
)
from .dft import define_xc_
from .errors import GDFTConvergenceError, GDFTError, GDFTValidationError
from .gto import M, Mole
from .ml import batch_run


def __getattr__(name: str) -> object:
    if name == "calculator":
        return _importlib.import_module(".calculator", __name__)
    if name == "GDFTCalculator":
        return _importlib.import_module(".calculator", __name__).GDFTCalculator
    if name == "GFN2XTBCalculator":
        return _importlib.import_module(".calculator", __name__).GFN2XTBCalculator
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def defaults() -> dict[str, int | float]:
    """Return all centralized solver defaults initialized by C11 gdft_job_init."""
    j = ffi.gdft_job()
    _require_lib_gdft().gdft_job_init(_ctypes.byref(j))
    return {
        "grid_prune_tol": float(j.grid_prune_tol),
        "xc_ao_cut": float(j.xc_ao_cut),
        "xc_dens_cut": float(j.xc_dens_cut),
        "xc_fxc_cut": float(j.xc_fxc_cut),
        "scf_err": float(j.scf_err),
        "scf_e_tol": float(j.scf_e_tol),
        "scf_maxit": int(j.scf_maxit),
        "scf_diis_max": int(j.scf_diis_max),
        "scf_diis_cmax": float(j.scf_diis_cmax),
        "scf_inc_max": int(j.scf_inc_max),
        "dfit_tol": float(j.dfit_tol),
        "dfit_metric_tol": float(j.dfit_metric_tol),
        "dfit_grad_tol": float(j.dfit_grad_tol),
        "cosx_screen_tol": float(j.cosx_screen_tol),
        "becke_cut": float(j.becke_cut),
        "int_basistransform": float(j.int_basistransform),
        "cc_diis_max": int(j.cc_diis_max),
        "cc_schwarz_tol": float(j.cc_schwarz_tol),
        "cphf_maxit": int(j.cphf_maxit),
        "cphf_tol": float(j.cphf_tol),
        "td_tol": float(j.td_tol),
        "td_maxit": int(j.td_maxit),
        "nmr_tol": float(j.nmr_tol),
        "cas_maxit": int(j.cas_maxit),
        "scan_maxit": int(j.scan_maxit),
        "scan_gtol": float(j.scan_gtol),
    }


__all__ = [
    "GDFTCalculator",
    "GDFTConvergenceError",
    "GDFTDLPackTensor",
    "GDFTError",
    "GDFTValidationError",
    "GFN2XTBCalculator",
    "M",
    "Mole",
    "ad",
    "ad_dft_vjp",
    "ad_implicit_vjp",
    "afqmc",
    "almo",
    "batch_run",
    "bridge",
    "calculator",
    "cc",
    "ddcosmo_vjp",
    "defaults",
    "define_xc_",
    "df",
    "dft",
    "diel",
    "dynamics",
    "errors",
    "ffi",
    "g16",
    "geomopt",
    "grad",
    "gto",
    "hessian",
    "lo",
    "mcscf",
    "ml",
    "mlip",
    "mp",
    "mp2_vjp",
    "nlr",
    "opt_vjp",
    "pbc",
    "prop",
    "qcschema",
    "qmc",
    "revolve_schedule",
    "rttddft",
    "sapt",
    "scf",
    "scf_vjp",
    "semiempirical",
    "solvent",
    "symm",
    "tddft_vjp",
    "tdscf",
    "tools",
    "topology",
    "trace",
    "vasp",
    "x2c",
]
