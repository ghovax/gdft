r"""Pure-Python VASP front end (``INCAR``, ``POSCAR``, ``KPOINTS``, ``POTCAR``, ``OUTCAR``, ``vasprun.xml``) over C11 ``gdft.pbc.pw``.

Supports user-supplied ``POTCAR`` files and directories without shipping proprietary pseudopotential
data, seamless fallback to built-in open GTH/HGH pseudopotentials, single-point SCF, ionic/cell
relaxation, AIMD, finite-difference phonons, and direct :class:`ase.Atoms` interoperability.
"""

from __future__ import annotations

from .outfmt import (
    format_contcar,
    format_eigenval,
    format_oszicar,
    format_outcar,
    format_vasprun_xml,
)
from .parser import (
    Kpoints,
    Poscar,
    PotcarChannel,
    PotcarNonlocalPart,
    PotcarPawRadial,
    PotcarSpecies,
    load_potcar_dir,
    parse_incar,
    parse_kpoints,
    parse_poscar,
    parse_potcar,
    write_poscar,
)
from .runner import VaspIonicStep, VaspJob, VaspResult, run_vasp

__all__ = [
    "Kpoints",
    "Poscar",
    "PotcarChannel",
    "PotcarNonlocalPart",
    "PotcarPawRadial",
    "PotcarSpecies",
    "VaspIonicStep",
    "VaspJob",
    "VaspResult",
    "format_contcar",
    "format_eigenval",
    "format_oszicar",
    "format_outcar",
    "format_vasprun_xml",
    "load_potcar_dir",
    "parse_incar",
    "parse_kpoints",
    "parse_poscar",
    "parse_potcar",
    "run_vasp",
    "write_poscar",
]
