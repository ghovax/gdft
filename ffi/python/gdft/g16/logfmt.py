"""Gaussian 16 style log formatters for geometries, forces, frequencies, and excited states."""

from __future__ import annotations

import numpy as np

from .. import _units
from ..gto import Mole


def _fmt_orientation(mol: Mole) -> list[str]:
    """Format a Gaussian Standard orientation table from a Mole."""
    coords_ang = np.asarray(mol.atom_coords(unit="Angstrom"), dtype=np.float64)
    z = np.asarray(mol.atom_charges(), dtype=np.int32)
    out = [
        "                         Standard orientation:                         ",
        " ---------------------------------------------------------------------",
        " Center     Atomic      Atomic             Coordinates (Angstroms)",
        " Number     Number       Type             X           Y           Z",
        " ---------------------------------------------------------------------",
    ]
    for i in range(mol.natm):
        out.append(
            f" {i + 1:6d} {int(z[i]):10d} {0:11d}    "
            f"{coords_ang[i, 0]:11.6f} {coords_ang[i, 1]:11.6f} {coords_ang[i, 2]:11.6f}"
        )
    out.append(" ---------------------------------------------------------------------")
    return out


def _fmt_forces(mol: Mole, grad_ha_bohr: np.ndarray) -> list[str]:
    r"""Format a Gaussian Forces (Hartrees/Bohr) table (:math:`\mathbf{F} = -\mathrm{d}E/\mathrm{d}\mathbf{R}`)."""
    z = np.asarray(mol.atom_charges(), dtype=np.int32)
    frc = -np.asarray(grad_ha_bohr, dtype=np.float64)
    out = [
        " -------------------------------------------------------------------",
        " Center     Atomic                   Forces (Hartrees/Bohr)",
        " Number     Number              X              Y              Z",
        " -------------------------------------------------------------------",
    ]
    for i in range(mol.natm):
        out.append(f" {i + 1:6d} {int(z[i]):8d}      {frc[i, 0]:14.9f} {frc[i, 1]:14.9f} {frc[i, 2]:14.9f}")
    out.append(" -------------------------------------------------------------------")
    fmax = float(np.max(np.abs(frc))) if frc.size else 0.0
    frms = float(np.sqrt(np.mean(frc * frc))) if frc.size else 0.0
    out.append(f" Cartesian Forces:  Max {fmax:11.9f} RMS {frms:11.9f}")
    return out


def _fmt_freqs(freqs_cm: np.ndarray, ir_int: np.ndarray | None, zpe: float) -> list[str]:
    """Format Gaussian Harmonic frequencies (cm**-1) blocks parsed by ``gdft.g16.logparse``."""
    out = [" Harmonic frequencies (cm**-1), IR intensities (KM/Mole):"]
    n = len(freqs_cm)
    ir = ir_int if ir_int is not None and len(ir_int) == n else np.zeros(n, dtype=np.float64)
    for start in range(0, n, 3):
        end = min(start + 3, n)
        idx_str = "".join(f"{k + 1:23d}" for k in range(start, end))
        sym_str = "".join(f"{'A':>23s}" for _ in range(start, end))
        f_str = "".join(f"{float(freqs_cm[k]):11.4f}" + " " * 12 for k in range(start, end))
        ir_str = "".join(f"{float(ir[k]):11.4f}" + " " * 12 for k in range(start, end))
        out.append(idx_str)
        out.append(sym_str)
        out.append(f" Frequencies --  {f_str.rstrip()}")
        out.append(f" IR Inten    --  {ir_str.rstrip()}")
    if zpe > 0.0:
        out.append(f" Zero-point correction=                           {zpe:12.6f} (Hartree/Particle)")
    return out


def _fmt_td(exc_ha: np.ndarray, osc: np.ndarray, label: str = "Singlet-A", offset: int = 0) -> list[str]:
    """Format Gaussian Excited State lines from excitation energies (Ha) and oscillator strengths."""
    out: list[str] = []
    for i in range(len(exc_ha)):
        e_ha = float(exc_ha[i])
        e_ev = e_ha * _units.HARTREE_EV
        nm = (1.0e7 / (e_ha * _units.HARTREE_CM)) if e_ha > 1e-12 else 0.0
        f_val = float(osc[i]) if i < len(osc) else 0.0
        out.append(
            f" Excited State {offset + i + 1:3d}:   {label:10s} {e_ev:8.4f} eV  {nm:7.2f} nm  f={f_val:6.4f}  <S**2>=0.000"
        )
    return out
