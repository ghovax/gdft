r"""Continuum solvation wrappers (PCM, ddCOSMO, CPCM, SMD) mirroring pyscf.solvent.

All continuum solvation energies, surface potentials, and gradients are returned in atomic units (Hartree, :math:`\mathrm{Hartree}/\mathrm{bohr}`).
"""

from __future__ import annotations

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


__all__ = ["CPCM", "DDCOSMO", "PCM", "SMD", "ddCOSMO", "ddPCM"]
