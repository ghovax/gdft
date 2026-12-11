r"""Continuum solvation wrappers (PCM, ddCOSMO, CPCM, SMD) mirroring pyscf.solvent.

All continuum solvation energies, surface potentials, and gradients are returned in atomic units (Hartree, :math:`\mathrm{Hartree}/\mathrm{bohr}`).
"""

from __future__ import annotations

from dataclasses import dataclass

from . import _ffi as ffi
from .scf import _SCFBase


def PCM(mf: _SCFBase, *, solvent: str = "water", method: str = "iefpcm", eps: float = 0.0) -> _SCFBase:
    """Attach an IEFPCM/CPCM/ddCOSMO/SMD continuum solvent model to a mean-field object."""
    return mf.PCM(solvent=solvent, method=method, eps=eps)


def ddCOSMO(mf: _SCFBase, *, solvent: str = "water", eps: float = 0.0) -> _SCFBase:
    """Attach a ddCOSMO continuum solvent model to a mean-field object."""
    return mf.ddCOSMO(solvent=solvent, eps=eps)


DDCOSMO = ddCOSMO


def ddPCM(mf: _SCFBase, *, solvent: str = "water", eps: float = 0.0) -> _SCFBase:
    """Attach a ddPCM/IEFPCM continuum solvent model to a mean-field object."""
    return mf.PCM(solvent=solvent, method="iefpcm", eps=eps)


def CPCM(mf: _SCFBase, *, solvent: str = "water", eps: float = 0.0) -> _SCFBase:
    """Attach a C-PCM continuum solvent model to a mean-field object."""
    return mf.CPCM(solvent=solvent, eps=eps)


def SMD(mf: _SCFBase, *, solvent: str = "water", eps: float = 0.0) -> _SCFBase:
    """Attach an SMD continuum solvent model to a mean-field object."""
    return mf.SMD(solvent=solvent, eps=eps)


@dataclass
class GCDFTConfig:
    """Configuration for Grand-Canonical DFT electrochemistry solver (``gdft_gcdft_cfg``)."""

    mu_e_ha: float = -0.163167
    u_she_v: float = 0.0
    use_u_she: bool = False
    temp_k: float = 300.0
    smear_ha: float = 0.0
    eps_solv: float = 78.3553
    kappa_bohr: float = 0.055
    max_iter: int = 120
    tol: float = 1e-10

    def to_c(self) -> ffi.gdft_gcdft_cfg:
        """Convert to a C11 ``gdft_gcdft_cfg`` structure."""
        c = ffi.gdft_gcdft_cfg()
        c.mu_e_ha = float(self.mu_e_ha)
        c.u_she_v = float(self.u_she_v)
        c.use_u_she = int(bool(self.use_u_she))
        c.temp_k = float(self.temp_k)
        c.smear_ha = float(self.smear_ha)
        c.eps_solv = float(self.eps_solv)
        c.kappa_bohr = float(self.kappa_bohr)
        c.max_iter = int(self.max_iter)
        c.tol = float(self.tol)
        return c


__all__ = ["CPCM", "DDCOSMO", "PCM", "SMD", "GCDFTConfig", "ddCOSMO", "ddPCM"]
