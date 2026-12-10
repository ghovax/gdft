r"""VASP calculation driver (``VaspJob``, ``VaspResult``, ``run_vasp``) backed by C11 ``gdft.pbc.pw``.

Translates VASP ``INCAR``, ``POSCAR``, ``KPOINTS``, and optional user-supplied ``POTCAR``
inputs into atomic units (bohr, Hartree) and executes single-point SCF, ionic/cell relaxation
(``IBRION=1,2``, ``ISIF=2,3``), *ab initio* molecular dynamics (``IBRION=0`` NVE/NVT), and
finite-difference phonons (``IBRION=5,6``) directly through :class:`gdft.pbc.pw.PWDFT`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .. import _ffi as ffi
from .. import _units
from ..errors import GDFTValidationError
from ..pbc.pw import PWDFT, TabulatedPP
from ..scf import _resolve_nthreads
from .parser import (
    Kpoints,
    Poscar,
    PotcarSpecies,
    load_potcar_dir,
    parse_incar,
    parse_kpoints,
    parse_poscar,
    parse_potcar,
)

# Standard IUPAC atomic weights (amu) for AIMD and phonon mass weighting when POTCAR is absent.
_ATOMIC_MASSES: dict[str, float] = {
    "H": 1.00794,
    "He": 4.002602,
    "Li": 6.941,
    "Be": 9.012182,
    "B": 10.811,
    "C": 12.0107,
    "N": 14.0067,
    "O": 15.9994,
    "F": 18.9984032,
    "Ne": 20.1797,
    "Na": 22.98976928,
    "Mg": 24.3050,
    "Al": 26.9815386,
    "Si": 28.0855,
    "P": 30.973762,
    "S": 32.065,
    "Cl": 35.453,
    "Ar": 39.948,
    "K": 39.0983,
    "Ca": 40.078,
    "Sc": 44.955912,
    "Ti": 47.867,
    "V": 50.9415,
    "Cr": 51.9961,
    "Mn": 54.938045,
    "Fe": 55.845,
    "Co": 58.933195,
    "Ni": 58.6934,
    "Cu": 63.546,
    "Zn": 65.38,
    "Ga": 69.723,
    "Ge": 72.64,
    "As": 74.92160,
    "Se": 78.96,
    "Br": 79.904,
    "Kr": 83.798,
    "Rb": 85.4678,
    "Sr": 87.62,
    "Y": 88.90585,
    "Zr": 91.224,
    "Nb": 92.90638,
    "Mo": 95.96,
    "Tc": 98.0,
    "Ru": 101.07,
    "Rh": 102.90550,
    "Pd": 106.42,
    "Ag": 107.8682,
    "Cd": 112.411,
    "In": 114.818,
    "Sn": 118.710,
    "Sb": 121.760,
    "Te": 127.60,
    "I": 126.90447,
    "Xe": 131.293,
    "Cs": 132.9054519,
    "Ba": 137.327,
    "La": 138.90547,
    "Ce": 140.116,
    "Pr": 140.90765,
    "Nd": 144.242,
    "Sm": 150.36,
    "Eu": 151.964,
    "Gd": 157.25,
    "Tb": 158.92535,
    "Dy": 162.500,
    "Ho": 164.93032,
    "Er": 167.259,
    "Tm": 168.93421,
    "Yb": 173.054,
    "Lu": 174.9668,
    "Hf": 178.49,
    "Ta": 180.94788,
    "W": 183.84,
    "Re": 186.207,
    "Os": 190.23,
    "Ir": 192.217,
    "Pt": 195.084,
    "Au": 196.966569,
    "Hg": 200.59,
    "Tl": 204.3833,
    "Pb": 207.2,
    "Bi": 208.98040,
}

_GGA_TO_XC: dict[str, tuple[str, str]] = {
    "PE": ("pbe", "pbe"),
    "PBE": ("pbe", "pbe"),
    "PS": ("pbesol", "pbe"),
    "RP": ("rpbe", "pbe"),
    "91": ("pw91", "pbe"),
    "RE": ("revpbe", "pbe"),
    "CA": ("lda", "lda"),
    "PZ": ("lda", "lda"),
    "LDA": ("lda", "lda"),
    "HF": ("hf", "none"),
    "NONE": ("none", "none"),
}

_IVDW_MAP: dict[int, str] = {
    0: "none",
    10: "d2",
    11: "d3",
    12: "d3bj",
    13: "d4",
    20: "ts",
    21: "ts-hi",
}

_EV_ANG_PER_HA_BOHR = _units.HARTREE_EV / _units.BOHR
_KBAR_PER_AU = _units.AU_GPA * 10.0
_EV_ANG3_PER_AU = _units.HARTREE_EV / (_units.BOHR**3)


@dataclass
class VaspIonicStep:
    r"""Record of a single ionic, relaxation, or AIMD step in VASP units.

    Attributes
    ----------
    step : int
        1-based ionic step index.
    positions : np.ndarray
        Cartesian atomic coordinates in Angstrom, shape ``(natm, 3)``.
    lattice : np.ndarray
        Cell lattice vectors in Angstrom, shape ``(3, 3)``.
    energy_free : float
        Free energy :math:`F = E - TS` in eV.
    energy_tot : float
        Total energy :math:`E_0` in eV.
    energy_entropy : float
        Electronic entropy contribution :math:`TS` in eV.
    energy_kin_ion : float
        Ionic kinetic energy :math:`E_K` in eV (AIMD).
    temperature : float
        Instantaneous ionic temperature in Kelvin (AIMD).
    forces : np.ndarray
        Cartesian forces in :math:`\mathrm{eV}/\text{\AA}`, shape ``(natm, 3)``.
    stress_kbar : np.ndarray | None
        Symmetric :math:`3 \times 3` VASP stress tensor in kBar (when computed).
    scf_iters : int
        Number of electronic SCF iterations.
    converged : bool
        Electronic SCF convergence status.
    """

    step: int
    positions: np.ndarray
    lattice: np.ndarray
    energy_free: float
    energy_tot: float
    energy_entropy: float
    energy_kin_ion: float
    temperature: float
    forces: np.ndarray
    stress_kbar: np.ndarray | None
    scf_iters: int
    converged: bool


@dataclass
class VaspResult:
    r"""Complete result of a :func:`run_vasp` or :meth:`VaspJob.run` calculation.

    Carries both atomic-unit quantities (Hartree, bohr, :math:`\mathrm{Ha}/\mathrm{bohr}`,
    :math:`\mathrm{Ha}/\mathrm{bohr}^3`) and VASP-unit quantities (eV, Angstrom,
    :math:`\mathrm{eV}/\text{\AA}`, kBar), along with ionic trajectories, phonon data,
    and formatting helpers for ``OUTCAR``, ``OSZICAR``, ``CONTCAR``, ``vasprun.xml``,
    and ``EIGENVAL``.
    """

    job: VaspJob
    converged: bool
    scf_iters: int
    e_tot: float
    e_free: float
    e_fermi: float
    e_kin: float
    e_hartree: float
    e_xc: float
    e_loc: float
    e_nl: float
    e_ewald: float
    e_ent: float
    energy_ev: float
    energy_free_ev: float
    e_fermi_ev: float
    forces_au: np.ndarray
    forces_ev_ang: np.ndarray
    stress_au: np.ndarray | None
    stress_kbar: np.ndarray | None
    eigvals_au: np.ndarray
    eigvals_ev: np.ndarray
    occ: np.ndarray
    kpts_frac: np.ndarray
    kpts_wgt: np.ndarray
    final_poscar: Poscar
    steps: list[VaspIonicStep] = field(default_factory=list)
    phonon_freqs_cm1: np.ndarray | None = None
    phonon_modes: np.ndarray | None = None
    potcar_species: list[PotcarSpecies] | None = None
    xc: str = "pbe"
    xc_kernel: str = "pbe"
    smear: str = "gauss"
    sigma_au: float = 0.0
    ecut_au: float = 10.0
    nfft: tuple[int, int, int] = (0, 0, 0)
    volume_au: float = 0.0
    nelec: float = 0.0
    nsym: int = 1
    nk_full: int = 1
    extra_tags: dict[str, Any] = field(default_factory=dict)

    def to_ase(self) -> Any:
        r"""Convert the final structure and results to a real :class:`ase.Atoms` with ``SinglePointCalculator``.

        Raises :class:`ImportError` if ``ase`` is not installed.
        """
        from ase.calculators.singlepoint import SinglePointCalculator

        atoms = _poscar_to_ase(self.final_poscar)
        res_dict: dict[str, Any] = {
            "energy": float(self.energy_ev),
            "free_energy": float(self.energy_free_ev),
            "forces": np.asarray(self.forces_ev_ang, dtype=np.float64).copy(),
        }
        if self.stress_au is not None:
            s_ev = self.stress_au * _EV_ANG3_PER_AU
            res_dict["stress"] = np.array(
                [s_ev[0, 0], s_ev[1, 1], s_ev[2, 2], s_ev[1, 2], s_ev[0, 2], s_ev[0, 1]],
                dtype=np.float64,
            )
        atoms.calc = SinglePointCalculator(atoms, **res_dict)
        return atoms

    def outcar(self) -> str:
        """Render a VASP-compatible ``OUTCAR`` report string in memory."""
        from .outfmt import format_outcar

        return format_outcar(self)

    def oszicar(self) -> str:
        """Render a VASP-compatible ``OSZICAR`` summary string in memory."""
        from .outfmt import format_oszicar

        return format_oszicar(self)

    def contcar(self) -> str:
        """Render a VASP-compatible ``CONTCAR`` string in memory."""
        from .outfmt import format_contcar

        return format_contcar(self)

    def vasprun_xml(self) -> str:
        """Render a valid ``vasprun.xml`` document string in memory."""
        from .outfmt import format_vasprun_xml

        return format_vasprun_xml(self)

    def eigenval(self) -> str:
        """Render a VASP-compatible ``EIGENVAL`` string in memory."""
        from .outfmt import format_eigenval

        return format_eigenval(self)


def _poscar_to_ase(poscar: Poscar) -> Any:
    """Construct a real ``ase.Atoms`` instance from a :class:`Poscar` (fails loud if ``ase`` missing)."""
    from ase import Atoms
    from ase.constraints import FixAtoms, FixScaled

    atoms = Atoms(
        symbols=list(poscar.atom_symbols),
        positions=np.asarray(poscar.positions, dtype=np.float64),
        cell=np.asarray(poscar.lattice, dtype=np.float64),
        pbc=True,
    )
    if poscar.selective_dynamics is not None:
        sd = np.asarray(poscar.selective_dynamics, dtype=bool)
        fixed_all: list[int] = []
        constraints: list[Any] = []
        for i in range(len(sd)):
            if not np.any(sd[i]):
                fixed_all.append(i)
            elif not np.all(sd[i]):
                # FixScaled mask: True means fixed axis (opposite of VASP Selective dynamics True=free)
                constraints.append(FixScaled(i, mask=[not bool(sd[i, d]) for d in range(3)]))
        if fixed_all:
            constraints.insert(0, FixAtoms(indices=fixed_all))
        if constraints:
            atoms.set_constraint(constraints)
    return atoms


def _ase_to_poscar(atoms: Any, *, comment: str = "Converted from ASE Atoms") -> Poscar:
    """Convert a real ``ase.Atoms`` instance to a :class:`Poscar` (fails loud if ``ase`` missing)."""
    from ase import Atoms
    from ase.constraints import FixAtoms, FixScaled

    if not isinstance(atoms, Atoms):
        raise GDFTValidationError(
            f"expected ase.Atoms instance, got {type(atoms).__name__}",
            code=ffi.GDFT_ERR_PARAM,
            field="atoms",
        )
    lat = np.asarray(atoms.cell.array, dtype=np.float64)
    if abs(float(np.linalg.det(lat))) <= 1.0e-12:
        raise GDFTValidationError(
            "ase.Atoms must have a non-singular 3D unit cell for VASP plane-wave DFT",
            code=ffi.GDFT_ERR_PARAM,
            field="atoms",
        )
    atom_syms = list(atoms.get_chemical_symbols())
    pos_cart = np.asarray(atoms.get_positions(), dtype=np.float64)
    pos_frac = np.ascontiguousarray(pos_cart @ np.linalg.inv(lat), dtype=np.float64)

    # Group contiguous runs of identical symbols for POSCAR species/counts
    spec_syms: list[str] = []
    spec_cnts: list[int] = []
    for sym in atom_syms:
        if spec_syms and spec_syms[-1] == sym:
            spec_cnts[-1] += 1
        else:
            spec_syms.append(sym)
            spec_cnts.append(1)

    sd_mask: np.ndarray | None = None
    if atoms.constraints:
        mask = np.ones((len(atom_syms), 3), dtype=bool)
        any_fixed = False
        for c in atoms.constraints:
            if isinstance(c, FixAtoms):
                for idx in c.get_indices():
                    mask[int(idx), :] = False
                    any_fixed = True
            elif isinstance(c, FixScaled):
                # FixScaled.mask: True means fixed
                fmask = np.asarray(c.mask, dtype=bool)
                idx_attr = getattr(c, "a", None)
                indices = (
                    [int(idx_attr)] if isinstance(idx_attr, (int, np.integer)) else [int(x) for x in c.get_indices()]
                )
                for idx in indices:
                    for d in range(3):
                        if fmask[d]:
                            mask[idx, d] = False
                            any_fixed = True
        if any_fixed:
            sd_mask = mask

    return Poscar(
        comment=comment,
        scale=1.0,
        lattice=np.ascontiguousarray(lat, dtype=np.float64),
        symbols=spec_syms,
        counts=spec_cnts,
        atom_symbols=atom_syms,
        positions=np.ascontiguousarray(pos_cart, dtype=np.float64),
        frac_positions=pos_frac,
        direct=True,
        selective_dynamics=sd_mask,
    )


def _resolve_xc(incar: Mapping[str, Any], potcar: Sequence[PotcarSpecies] | None) -> tuple[str, str]:
    """Translate VASP ``GGA`` / ``METAGGA`` / ``LHFCALC`` / ``POTCAR.lexch`` to ``(canonical_xc, kernel_xc)``."""
    lhf = bool(incar.get("LHFCALC", False))
    hfscreen = float(incar.get("HFSCREEN", 0.0))
    metagga = str(incar.get("METAGGA", "")).strip().lower()
    gga = str(incar.get("GGA", "")).strip().upper()
    if not gga and potcar:
        gga = str(potcar[0].lexch).strip().upper()

    if lhf:
        if hfscreen > 0.0:
            return "hse06", "pbe"
        return "pbe0", "pbe"
    if metagga and metagga not in ("none", "f", "false"):
        return metagga, "pbe"
    if gga in _GGA_TO_XC:
        return _GGA_TO_XC[gga]
    return "pbe", "pbe"


def _resolve_smearing(incar: Mapping[str, Any]) -> tuple[str, float, bool]:
    """Translate VASP ``ISMEAR`` and ``SIGMA`` (eV) into ``(smear_mode, sigma_au, use_tetra)``."""
    ismear = int(incar.get("ISMEAR", 1))
    sigma_ev = float(incar.get("SIGMA", 0.2))
    sigma_au = max(sigma_ev / _units.HARTREE_EV, 1.0e-5)
    if ismear == -5:
        return "gauss", min(sigma_au, 2.0e-3), True
    if ismear == -1:
        return "fd", sigma_au, False
    if ismear == 0:
        return "gauss", sigma_au, False
    if ismear >= 1:
        return "mp1", sigma_au, False
    return "gauss", sigma_au, False


def _resolve_kpoints(
    kpoints: Kpoints | None,
    lattice_ang: np.ndarray,
) -> tuple[tuple[int, int, int], np.ndarray | None, np.ndarray | None, bool]:
    """Translate :class:`Kpoints` into ``(nk, kpts_frac, kpts_wgt, allow_sym)`` for :class:`PWDFT`."""
    if kpoints is None:
        return (1, 1, 1), None, None, True

    if kpoints.mode == "automatic":
        rk = float(kpoints.length or 20.0)
        recip = 2.0 * math.pi * np.linalg.inv(lattice_ang).T
        nk = tuple(max(1, math.floor(rk * float(np.linalg.norm(recip[i])) / (2.0 * math.pi) + 0.5)) for i in range(3))
        return (nk[0], nk[1], nk[2]), None, None, True

    if kpoints.mode in ("gamma", "monkhorst-pack") and kpoints.mesh is not None:
        n1, n2, n3 = kpoints.mesh
        s1, s2, s3 = kpoints.shift
        has_shift = abs(s1) > 1.0e-12 or abs(s2) > 1.0e-12 or abs(s3) > 1.0e-12
        if not has_shift and kpoints.mode == "gamma":
            return (n1, n2, n3), None, None, True
        if not has_shift and kpoints.mode == "monkhorst-pack":
            # Odd MP grids are Gamma-centered; even MP grids have a 0.5 shift
            if (n1 % 2 == 1) and (n2 % 2 == 1) and (n3 % 2 == 1):
                return (n1, n2, n3), None, None, True
            mp_shift = (0.5 if n1 % 2 == 0 else 0.0, 0.5 if n2 % 2 == 0 else 0.0, 0.5 if n3 % 2 == 0 else 0.0)
        else:
            mp_shift = (s1, s2, s3)
        grid = []
        for i in range(n1):
            for j in range(n2):
                for k in range(n3):
                    kx = (i + mp_shift[0]) / float(n1)
                    ky = (j + mp_shift[1]) / float(n2)
                    kz = (k + mp_shift[2]) / float(n3)
                    # Wrap to [-0.5, 0.5)
                    grid.append([(kx + 0.5) % 1.0 - 0.5, (ky + 0.5) % 1.0 - 0.5, (kz + 0.5) % 1.0 - 0.5])
        kpts_arr = np.asarray(grid, dtype=np.float64)
        wgt_arr = np.full(len(kpts_arr), 1.0 / len(kpts_arr), dtype=np.float64)
        return (n1, n2, n3), kpts_arr, wgt_arr, False

    if kpoints.kpts is not None:
        kpts = np.asarray(kpoints.kpts, dtype=np.float64).copy()
        if kpoints.cartesian:
            # VASP Cartesian k-points are in units of 2*pi / scale (here lattice_ang)
            kpts = kpts @ lattice_ang
        wgt = (
            np.asarray(kpoints.weights, dtype=np.float64).copy()
            if kpoints.weights is not None
            else np.ones(len(kpts), dtype=np.float64)
        )
        wsum = float(np.sum(wgt))
        if wsum > 0.0:
            wgt = wgt / wsum
        return (1, 1, 1), kpts, wgt, False

    return (1, 1, 1), None, None, True


def _potcar_to_tab_pp(sp: PotcarSpecies) -> TabulatedPP | None:
    """Convert a parsed :class:`PotcarSpecies` into a C11 :class:`TabulatedPP` in Hartree a.u."""
    has_loc = sp.v_loc_q.size >= 2 and sp.v_loc_qmax > 0.0
    nl_parts = [p for p in sp.nonlocal_parts if p.nproj > 0 and p.beta_q.ndim == 2 and p.beta_q.shape[1] >= 2]
    has_nl = len(nl_parts) > 0 and sp.v_loc_qmax > 0.0
    has_core = sp.core_charge_q.size >= 2 and sp.v_loc_qmax > 0.0
    if not (has_loc or has_nl or has_core):
        return None
    bohr_ang = float(_units.BOHR)
    ha_ev = float(_units.HARTREE_EV)
    qmax_au = float(sp.v_loc_qmax) * bohr_ang

    v_loc_au: np.ndarray | None = None
    dq_loc = 0.0
    if has_loc:
        dq_loc = qmax_au / float(sp.v_loc_q.size - 1)
        v_loc_au = np.ascontiguousarray(sp.v_loc_q / (ha_ev * (bohr_ang**3)), dtype=np.float64)

    proj_l: np.ndarray | None = None
    dij0: np.ndarray | None = None
    beta_q: np.ndarray | None = None
    dq_nl = 0.0
    if has_nl:
        total_p = sum(int(p.nproj) for p in nl_parts)
        nq_nl = max(int(p.beta_q.shape[1]) for p in nl_parts)
        proj_l = np.zeros(total_p, dtype=np.int32)
        dij0 = np.zeros((total_p, total_p), dtype=np.float64)
        beta_q = np.zeros((total_p, nq_nl), dtype=np.float64)
        beta_scale = 1.0 / (ha_ev * (bohr_ang**1.5))
        off = 0
        for p in nl_parts:
            np_i = int(p.nproj)
            proj_l[off : off + np_i] = int(p.l)
            dij0[off : off + np_i, off : off + np_i] = p.dij0[:np_i, :np_i] / ha_ev
            nq_i = int(p.beta_q.shape[1])
            beta_q[off : off + np_i, :nq_i] = p.beta_q[:np_i, :nq_i] * beta_scale
            off += np_i
        dq_nl = qmax_au / float(nq_nl - 1)

    rho_core_au: np.ndarray | None = None
    dq_core = 0.0
    if has_core:
        dq_core = (0.5 * qmax_au) / float(sp.core_charge_q.size - 1)
        rho_core_au = np.ascontiguousarray(sp.core_charge_q, dtype=np.float64)

    return TabulatedPP(
        z_valence=sp.zval,
        v_loc_q=v_loc_au,
        dq_loc=dq_loc,
        r_loc_lr=0.0,
        proj_l=proj_l,
        dij0=dij0,
        beta_q=beta_q,
        dq_nl=dq_nl,
        rho_core_q=rho_core_au,
        dq_core=dq_core,
    )


def _atom_masses_amu(poscar: Poscar, potcar: Sequence[PotcarSpecies] | None) -> np.ndarray:
    """Resolve per-atom masses in amu from ``POTCAR`` ``POMASS`` or standard IUPAC weights."""
    pot_mass: dict[str, float] = {}
    if potcar:
        for sp in potcar:
            if sp.pomass > 0.0 and sp.element:
                pot_mass[sp.element] = sp.pomass
    masses = np.zeros(poscar.natm, dtype=np.float64)
    for i, sym in enumerate(poscar.atom_symbols):
        if sym in pot_mass:
            masses[i] = pot_mass[sym]
        elif sym in _ATOMIC_MASSES:
            masses[i] = _ATOMIC_MASSES[sym]
        else:
            masses[i] = 12.0
    return masses


def _update_poscar(
    poscar: Poscar, lattice_ang: np.ndarray, positions_ang: np.ndarray, velocities: np.ndarray | None = None
) -> Poscar:
    """Return a new :class:`Poscar` with updated lattice and Cartesian coordinates."""
    lat = np.ascontiguousarray(lattice_ang, dtype=np.float64)
    pos = np.ascontiguousarray(positions_ang, dtype=np.float64)
    frac = np.ascontiguousarray(pos @ np.linalg.inv(lat), dtype=np.float64)
    return Poscar(
        comment=poscar.comment,
        scale=1.0,
        lattice=lat,
        symbols=list(poscar.symbols),
        counts=list(poscar.counts),
        atom_symbols=list(poscar.atom_symbols),
        positions=pos,
        frac_positions=frac,
        direct=poscar.direct,
        selective_dynamics=None if poscar.selective_dynamics is None else poscar.selective_dynamics.copy(),
        velocities=None if velocities is None else np.ascontiguousarray(velocities, dtype=np.float64),
        velocities_direct=False,
    )


class VaspJob:
    r"""Configured VASP job binding ``POSCAR``, ``INCAR``, ``KPOINTS``, and optional ``POTCAR`` to C11 ``PWDFT``.

    Parameters
    ----------
    poscar : Poscar | str
        Parsed :class:`Poscar` or raw ``POSCAR`` text.
    incar : Mapping[str, Any] | str | None, optional
        Parsed ``INCAR`` dictionary or raw ``INCAR`` text.
    kpoints : Kpoints | str | None, optional
        Parsed :class:`Kpoints` or raw ``KPOINTS`` text. Defaults to Gamma-only ``(1, 1, 1)``.
    potcar : Sequence[PotcarSpecies] | str | None, optional
        User-supplied parsed :class:`PotcarSpecies` list or raw ``POTCAR`` text.
    potcar_dir : str | Path | None, optional
        User-supplied local directory of VASP ``POTCAR`` files (loaded via :func:`load_potcar_dir`).
    potcar_variants : Mapping[str, str] | None, optional
        Optional element-to-variant mapping when loading from ``potcar_dir``.
    upf : dict[str, Any] | list[Any] | None, optional
        Optional UPF v2 / PAW-XML pseudopotential mapping forwarded directly to :class:`PWDFT`.
    nfft : tuple[int, int, int], default=(0, 0, 0)
        Optional explicit FFT grid override ``(N_x, N_y, N_z)`` (``0`` = automatic in C11).
    nthreads : int, default=0
        Thread count for C11 kernels (``0`` = auto).
    seed : int | None, optional
        Deterministic RNG seed for AIMD Maxwell-Boltzmann initial velocities.
    """

    def __init__(
        self,
        poscar: Poscar | str,
        incar: Mapping[str, Any] | str | None = None,
        kpoints: Kpoints | str | None = None,
        *,
        potcar: Sequence[PotcarSpecies] | str | None = None,
        potcar_dir: str | Path | None = None,
        potcar_variants: Mapping[str, str] | None = None,
        upf: dict[str, Any] | list[Any] | None = None,
        nfft: tuple[int, int, int] = (0, 0, 0),
        nthreads: int = 0,
        seed: int | None = None,
    ) -> None:
        self.poscar: Poscar = parse_poscar(poscar) if isinstance(poscar, str) else poscar
        if incar is None:
            self.incar: dict[str, Any] = {}
        elif isinstance(incar, str):
            self.incar = parse_incar(incar)
        else:
            self.incar = {str(k).strip().upper(): v for k, v in incar.items()}

        if kpoints is None:
            self.kpoints: Kpoints | None = None
        elif isinstance(kpoints, str):
            self.kpoints = parse_kpoints(kpoints)
        else:
            self.kpoints = kpoints

        self.potcar_species: list[PotcarSpecies] | None = None
        if potcar is not None:
            self.potcar_species = parse_potcar(potcar) if isinstance(potcar, str) else list(potcar)
        elif potcar_dir is not None:
            self.potcar_species = load_potcar_dir(self.poscar.symbols, potcar_dir=potcar_dir, variants=potcar_variants)

        self.upf = upf
        self.nfft = (int(nfft[0]), int(nfft[1]), int(nfft[2]))
        self.nthreads = _resolve_nthreads(nthreads)
        self.seed = seed

    @classmethod
    def from_ase(
        cls,
        atoms: Any,
        *,
        incar: Mapping[str, Any] | str | None = None,
        kpoints: Kpoints | str | None = None,
        potcar: Sequence[PotcarSpecies] | str | None = None,
        potcar_dir: str | Path | None = None,
        potcar_variants: Mapping[str, str] | None = None,
        upf: dict[str, Any] | list[Any] | None = None,
        nfft: tuple[int, int, int] = (0, 0, 0),
        nthreads: int = 0,
        seed: int | None = None,
    ) -> VaspJob:
        """Build a :class:`VaspJob` from a real :class:`ase.Atoms` object (fails loud if ``ase`` missing)."""
        poscar = _ase_to_poscar(atoms)
        return cls(
            poscar=poscar,
            incar=incar,
            kpoints=kpoints,
            potcar=potcar,
            potcar_dir=potcar_dir,
            potcar_variants=potcar_variants,
            upf=upf,
            nfft=nfft,
            nthreads=nthreads,
            seed=seed,
        )

    def to_ase(self) -> Any:
        """Convert this job's structure and constraints to a real :class:`ase.Atoms` object."""
        return _poscar_to_ase(self.poscar)

    def _build_pw(
        self,
        lattice_ang: np.ndarray,
        positions_ang: np.ndarray,
        *,
        calc_force: bool,
        calc_stress: bool,
    ) -> tuple[PWDFT, dict[str, Any]]:
        """Construct a configured C11 :class:`PWDFT` instance for the given geometry."""
        lat_bohr = np.ascontiguousarray(lattice_ang * _units.BOHR_PER_ANG, dtype=np.float64)
        pos_bohr = np.ascontiguousarray(positions_ang * _units.BOHR_PER_ANG, dtype=np.float64)
        atoms_list = [
            (sym, (float(pos_bohr[i, 0]), float(pos_bohr[i, 1]), float(pos_bohr[i, 2])))
            for i, sym in enumerate(self.poscar.atom_symbols)
        ]

        xc_canon, xc_kernel = _resolve_xc(self.incar, self.potcar_species)
        smear, sigma_au, use_tetra = _resolve_smearing(self.incar)

        if "ENCUT" in self.incar:
            ecut_au = float(self.incar["ENCUT"]) / _units.HARTREE_EV
        elif self.potcar_species and any(sp.enmax > 0.0 for sp in self.potcar_species):
            ecut_au = max(sp.enmax for sp in self.potcar_species) / _units.HARTREE_EV
        else:
            ecut_au = 10.0

        ediff_ev = float(self.incar.get("EDIFF", 1.0e-6))
        tol_e = max(ediff_ev / _units.HARTREE_EV, 1.0e-13)
        tol_rho = max(tol_e * 10.0, 1.0e-11)
        max_iter = int(self.incar.get("NELM", 60))
        nbands = int(self.incar.get("NBANDS", 0))
        nelec = float(self.incar.get("NELECT", 0.0))

        nk, kpts_frac, kpts_wgt, allow_sym = _resolve_kpoints(self.kpoints, lattice_ang)
        isym = int(self.incar.get("ISYM", 2))
        use_sym = bool(isym > 0 and allow_sym and kpts_frac is None and (nk[0] * nk[1] * nk[2] > 1))

        # Per-atom tabulated POTCAR potential (and z_val) if supplied and no explicit UPF override
        z_val_arr: np.ndarray | None = None
        tab_pp_map: dict[str, TabulatedPP] | None = None
        if self.potcar_species and self.upf is None:
            sp_map = {sp.element: sp for sp in self.potcar_species if sp.element}
            if all(sym in sp_map and sp_map[sym].zval > 0.0 for sym in self.poscar.atom_symbols):
                z_val_arr = np.array([sp_map[sym].zval for sym in self.poscar.atom_symbols], dtype=np.float64)
            built_tab: dict[str, TabulatedPP] = {}
            for sym, sp in sp_map.items():
                tpp = _potcar_to_tab_pp(sp)
                if tpp is not None:
                    built_tab[sym] = tpp
            if built_tab:
                tab_pp_map = built_tab

        pw = PWDFT(
            lat_bohr,
            atoms_list,
            ecut=ecut_au,
            xc=xc_kernel,
            smear=smear,
            sigma=sigma_au,
            nk=nk,
            kpts_frac=kpts_frac,
            kpts_wgt=kpts_wgt,
            nfft=self.nfft,
            nbands=nbands,
            nelec=nelec,
            z_val=z_val_arr,
            upf=self.upf,
            tab_pp=tab_pp_map,
            use_sym=use_sym,
            use_tetra=use_tetra,
            max_iter=max_iter,
            tol_e=tol_e,
            tol_rho=tol_rho,
            calc_force=calc_force,
            calc_stress=calc_stress,
            nthreads=self.nthreads,
        )
        meta = {
            "xc": xc_canon,
            "xc_kernel": xc_kernel,
            "smear": smear,
            "sigma_au": sigma_au,
            "ecut_au": ecut_au,
            "ivdw": _IVDW_MAP.get(int(self.incar.get("IVDW", 0)), "none"),
            "ispin": int(self.incar.get("ISPIN", 1)),
            "magmom": self.incar.get("MAGMOM"),
            "ldau": bool(self.incar.get("LDAU", False)),
            "ldaul": self.incar.get("LDAUL"),
            "ldauu": self.incar.get("LDAUU"),
            "ldauj": self.incar.get("LDAUJ"),
            "lhfcalc": bool(self.incar.get("LHFCALC", False)),
            "hfscreen": float(self.incar.get("HFSCREEN", 0.0)),
            "aexx": float(self.incar.get("AEXX", 0.25 if self.incar.get("LHFCALC", False) else 0.0)),
        }
        return pw, meta

    def _eval_point(
        self,
        lattice_ang: np.ndarray,
        positions_ang: np.ndarray,
        *,
        calc_force: bool,
        calc_stress: bool,
    ) -> tuple[PWDFT, dict[str, Any]]:
        """Run a single C11 PW-DFT evaluation at ``(lattice_ang, positions_ang)``."""
        pw, meta = self._build_pw(lattice_ang, positions_ang, calc_force=calc_force, calc_stress=calc_stress)
        pw.run(calc_force=calc_force, calc_stress=calc_stress)
        return pw, meta

    def _make_step(
        self,
        step_idx: int,
        pw: PWDFT,
        lattice_ang: np.ndarray,
        positions_ang: np.ndarray,
        *,
        ek_ev: float = 0.0,
        temp_k: float = 0.0,
    ) -> VaspIonicStep:
        """Build a :class:`VaspIonicStep` snapshot from a completed :class:`PWDFT` evaluation."""
        forces_au = pw.forces if pw.forces is not None else np.zeros((self.poscar.natm, 3), dtype=np.float64)
        forces_ev_ang = forces_au * _EV_ANG_PER_HA_BOHR
        stress_kbar = None if pw.stress_tensor is None else (-pw.stress_tensor * _KBAR_PER_AU)
        return VaspIonicStep(
            step=step_idx,
            positions=positions_ang.copy(),
            lattice=lattice_ang.copy(),
            energy_free=float(pw.e_free * _units.HARTREE_EV),
            energy_tot=float(pw.e_tot * _units.HARTREE_EV),
            energy_entropy=float(pw.e_ent * _units.HARTREE_EV),
            energy_kin_ion=float(ek_ev),
            temperature=float(temp_k),
            forces=forces_ev_ang.copy(),
            stress_kbar=None if stress_kbar is None else stress_kbar.copy(),
            scf_iters=int(pw.iters),
            converged=bool(pw.converged),
        )

    def _assemble_result(
        self,
        pw: PWDFT,
        meta: dict[str, Any],
        final_poscar: Poscar,
        steps: list[VaspIonicStep],
        *,
        phonon_freqs_cm1: np.ndarray | None = None,
        phonon_modes: np.ndarray | None = None,
    ) -> VaspResult:
        """Package final C11 :class:`PWDFT` data into a :class:`VaspResult`."""
        forces_au = pw.forces.copy() if pw.forces is not None else np.zeros((self.poscar.natm, 3), dtype=np.float64)
        forces_ev_ang = forces_au * _EV_ANG_PER_HA_BOHR
        stress_au = None if pw.stress_tensor is None else pw.stress_tensor.copy()
        stress_kbar = None if stress_au is None else (-stress_au * _KBAR_PER_AU)
        eigvals_au = pw.eigvals.copy() if pw.eigvals is not None else np.zeros((1, 0), dtype=np.float64)
        occ = pw.occ.copy() if pw.occ is not None else np.zeros_like(eigvals_au)
        kpts_frac = (
            pw.kpts_ibz.copy()
            if pw.kpts_ibz is not None
            else (
                pw.kpts_frac.copy()
                if pw.kpts_frac is not None
                else np.zeros((eigvals_au.shape[0], 3), dtype=np.float64)
            )
        )
        kpts_wgt = (
            pw.kpts_wgt_out.copy()
            if pw.kpts_wgt_out is not None
            else (
                pw.kpts_wgt.copy()
                if pw.kpts_wgt is not None
                else np.full(eigvals_au.shape[0], 1.0 / max(eigvals_au.shape[0], 1), dtype=np.float64)
            )
        )
        return VaspResult(
            job=self,
            converged=bool(pw.converged),
            scf_iters=int(pw.iters),
            e_tot=float(pw.e_tot),
            e_free=float(pw.e_free),
            e_fermi=float(pw.e_fermi),
            e_kin=float(pw.e_kin),
            e_hartree=float(pw.e_hartree),
            e_xc=float(pw.e_xc),
            e_loc=float(pw.e_loc),
            e_nl=float(pw.e_nl),
            e_ewald=float(pw.e_ewald),
            e_ent=float(pw.e_ent),
            energy_ev=float(pw.e_tot * _units.HARTREE_EV),
            energy_free_ev=float(pw.e_free * _units.HARTREE_EV),
            e_fermi_ev=float(pw.e_fermi * _units.HARTREE_EV),
            forces_au=forces_au,
            forces_ev_ang=forces_ev_ang,
            stress_au=stress_au,
            stress_kbar=stress_kbar,
            eigvals_au=eigvals_au,
            eigvals_ev=eigvals_au * _units.HARTREE_EV,
            occ=occ,
            kpts_frac=kpts_frac,
            kpts_wgt=kpts_wgt,
            final_poscar=final_poscar,
            steps=steps,
            phonon_freqs_cm1=phonon_freqs_cm1,
            phonon_modes=phonon_modes,
            potcar_species=self.potcar_species,
            xc=str(meta["xc"]),
            xc_kernel=str(meta["xc_kernel"]),
            smear=str(meta["smear"]),
            sigma_au=float(meta["sigma_au"]),
            ecut_au=float(meta["ecut_au"]),
            nfft=tuple(pw.nfft),
            volume_au=float(pw.volume),
            nelec=float(pw.nelec_calc),
            nsym=int(pw.nsym),
            nk_full=int(pw.nk_full),
            extra_tags=meta,
        )

    def _run_relax(self, nsw: int, isif: int) -> VaspResult:
        """Ionic (``ISIF=2``) or cell+ionic (``ISIF=3``) relaxation with trust-radius backtracking."""
        ediffg = float(self.incar.get("EDIFFG", -0.02))
        potim = float(self.incar.get("POTIM", 0.5))
        relax_cell = isif >= 3
        calc_stress = isif >= 2

        lat = self.poscar.lattice.copy()
        pos = self.poscar.positions.copy()
        sd_mask = (
            np.asarray(self.poscar.selective_dynamics, dtype=bool)
            if self.poscar.selective_dynamics is not None
            else np.ones_like(pos, dtype=bool)
        )

        pw, meta = self._eval_point(lat, pos, calc_force=True, calc_stress=calc_stress)
        steps: list[VaspIonicStep] = [self._make_step(1, pw, lat, pos)]

        step_scale = max(0.05, min(potim * 0.25, 0.5))
        max_disp = 0.25
        max_strain = 0.03
        prev_e = float(pw.e_free)

        for it in range(2, nsw + 1):
            forces_au = pw.forces if pw.forces is not None else np.zeros_like(pos)
            forces_ev = np.where(sd_mask, forces_au * _EV_ANG_PER_HA_BOHR, 0.0)
            max_f = float(np.max(np.abs(forces_ev))) if forces_ev.size else 0.0

            if ediffg < 0.0:
                f_ok = max_f < abs(ediffg)
                s_ok = (not relax_cell) or (
                    pw.stress_tensor is not None and float(np.max(np.abs(pw.stress_tensor * _KBAR_PER_AU))) < 0.5
                )
                if f_ok and s_ok:
                    break
            elif it > 2 and abs(steps[-1].energy_free - steps[-2].energy_free) < ediffg:
                break

            # Candidate step with trust-radius cap and backtracking line search
            disp_raw = forces_ev * step_scale
            disp_norm = float(np.max(np.abs(disp_raw))) if disp_raw.size else 0.0
            if disp_norm > max_disp:
                disp_raw *= max_disp / disp_norm
            disp_raw = np.where(sd_mask, disp_raw, 0.0)

            strain = np.zeros((3, 3), dtype=np.float64)
            if relax_cell and pw.stress_tensor is not None:
                # Minimize E: dE/d_eps = Omega * sigma, so step along -sigma
                strain_raw = -pw.stress_tensor * (step_scale * 2.0)
                s_norm = float(np.max(np.abs(strain_raw)))
                if s_norm > max_strain:
                    strain_raw *= max_strain / s_norm
                strain = 0.5 * (strain_raw + strain_raw.T)

            accepted = False
            alpha = 1.0
            for _ in range(5):
                cand_lat = lat @ (np.eye(3) + alpha * strain).T if relax_cell else lat
                if relax_cell:
                    frac_cur = pos @ np.linalg.inv(lat)
                    cand_pos = frac_cur @ cand_lat + alpha * disp_raw
                else:
                    cand_pos = pos + alpha * disp_raw
                pw_try, meta_try = self._eval_point(cand_lat, cand_pos, calc_force=True, calc_stress=calc_stress)
                if float(pw_try.e_free) <= prev_e + 1.0e-10:
                    lat, pos, pw, meta = cand_lat, cand_pos, pw_try, meta_try
                    prev_e = float(pw.e_free)
                    step_scale = min(step_scale * 1.2, 1.0)
                    accepted = True
                    break
                alpha *= 0.5

            if not accepted:
                # Accept smallest damped step or halt if at minimum
                step_scale = max(step_scale * 0.5, 1.0e-3)
                if alpha < 0.05:
                    break
                lat, pos, pw, meta = cand_lat, cand_pos, pw_try, meta_try
                prev_e = float(pw.e_free)

            steps.append(self._make_step(it, pw, lat, pos))

        final_poscar = _update_poscar(self.poscar, lat, pos)
        return self._assemble_result(pw, meta, final_poscar, steps)

    def _run_aimd(self, nsw: int) -> VaspResult:
        """Velocity-Verlet NVE / Nosé-Hoover NVT AIMD (``IBRION=0``) in atomic units."""
        potim_fs = float(self.incar.get("POTIM", 1.0))
        dt_au = potim_fs / _units.AU_FS
        tebeg = float(self.incar.get("TEBEG", 300.0))
        teend = float(self.incar.get("TEEND", tebeg))
        smass = float(self.incar.get("SMASS", -3.0))
        nblock = max(1, int(self.incar.get("NBLOCK", 1)))

        lat = self.poscar.lattice.copy()
        pos_bohr = self.poscar.positions.copy() * _units.BOHR_PER_ANG
        sd_mask = (
            np.asarray(self.poscar.selective_dynamics, dtype=bool)
            if self.poscar.selective_dynamics is not None
            else np.ones_like(pos_bohr, dtype=bool)
        )
        masses_amu = _atom_masses_amu(self.poscar, self.potcar_species)
        masses_au = masses_amu * _units.AMU_ME
        ndof = int(np.sum(sd_mask))
        # Subtract translational COM DOF only when all atoms are free and natm > 1
        ndof_eff = max(ndof - 3, 1) if (self.poscar.natm > 1 and ndof == 3 * self.poscar.natm) else max(ndof, 1)

        # Initialize velocities in bohr / au_time
        if self.poscar.velocities is not None:
            v_init = self.poscar.velocities.copy()
            if self.poscar.velocities_direct:
                v_init = v_init @ lat
            vel_au = v_init * (_units.BOHR_PER_ANG * _units.AU_FS)
        elif tebeg > 0.0 and ndof > 0:
            rng = np.random.default_rng(self.seed)
            vel_au = rng.normal(0.0, 1.0, size=pos_bohr.shape)
            vel_au = np.where(sd_mask, vel_au, 0.0)
            for i in range(self.poscar.natm):
                vel_au[i] /= math.sqrt(masses_au[i])
            if self.poscar.natm > 1 and ndof == 3 * self.poscar.natm:
                p_com = np.sum(masses_au[:, None] * vel_au, axis=0)
                vel_au -= p_com[None, :] / float(np.sum(masses_au))
            ke_cur = 0.5 * float(np.sum(masses_au[:, None] * (vel_au**2)))
            t_cur = 2.0 * ke_cur * _units.AU_KELVIN / ndof_eff
            if t_cur > 1.0e-12:
                vel_au *= math.sqrt(tebeg / t_cur)
        else:
            vel_au = np.zeros_like(pos_bohr)
        vel_au = np.where(sd_mask, vel_au, 0.0)

        pw, meta = self._eval_point(lat, pos_bohr * _units.BOHR, calc_force=True, calc_stress=False)
        forces_au = np.where(sd_mask, pw.forces if pw.forces is not None else np.zeros_like(pos_bohr), 0.0)
        acc_au = forces_au / masses_au[:, None]

        # Nosé-Hoover friction variable xi (for SMASS >= 0)
        xi = 0.0
        q_nh = max(smass, 0.5) * ndof_eff * max(tebeg, 1.0) / _units.AU_KELVIN * (dt_au * 20.0) ** 2

        steps: list[VaspIonicStep] = []
        ke_au = 0.5 * float(np.sum(masses_au[:, None] * (vel_au**2)))
        temp_k = 2.0 * ke_au * _units.AU_KELVIN / ndof_eff
        steps.append(
            self._make_step(1, pw, lat, pos_bohr * _units.BOHR, ek_ev=ke_au * _units.HARTREE_EV, temp_k=temp_k)
        )

        for it in range(2, nsw + 1):
            frac_t = (it - 1) / float(max(nsw - 1, 1))
            t_target = tebeg + frac_t * (teend - tebeg)

            # Velocity-Verlet half-step velocity + full-step position
            vel_half = vel_au + 0.5 * dt_au * (acc_au - xi * vel_au)
            vel_half = np.where(sd_mask, vel_half, 0.0)
            pos_bohr = pos_bohr + dt_au * vel_half

            pw, meta = self._eval_point(lat, pos_bohr * _units.BOHR, calc_force=True, calc_stress=False)
            forces_au = np.where(sd_mask, pw.forces if pw.forces is not None else np.zeros_like(pos_bohr), 0.0)
            acc_new = forces_au / masses_au[:, None]

            if smass >= 0.0 and t_target > 0.0 and q_nh > 0.0:
                ke_half = 0.5 * float(np.sum(masses_au[:, None] * (vel_half**2)))
                xi = xi + (dt_au / q_nh) * (2.0 * ke_half - ndof_eff * (t_target / _units.AU_KELVIN))
                vel_au = (vel_half + 0.5 * dt_au * acc_new) / (1.0 + 0.5 * dt_au * xi)
            else:
                vel_au = vel_half + 0.5 * dt_au * acc_new
            vel_au = np.where(sd_mask, vel_au, 0.0)

            ke_au = 0.5 * float(np.sum(masses_au[:, None] * (vel_au**2)))
            temp_k = 2.0 * ke_au * _units.AU_KELVIN / ndof_eff

            # Velocity rescaling thermostat for SMASS == -1
            if smass == -1.0 and t_target > 0.0 and (it % nblock == 0) and temp_k > 1.0e-12:
                vel_au *= math.sqrt(t_target / temp_k)
                ke_au = 0.5 * float(np.sum(masses_au[:, None] * (vel_au**2)))
                temp_k = 2.0 * ke_au * _units.AU_KELVIN / ndof_eff

            acc_au = acc_new
            steps.append(
                self._make_step(it, pw, lat, pos_bohr * _units.BOHR, ek_ev=ke_au * _units.HARTREE_EV, temp_k=temp_k)
            )

        vel_ang_fs = vel_au * (_units.BOHR / _units.AU_FS)
        final_poscar = _update_poscar(self.poscar, lat, pos_bohr * _units.BOHR, velocities=vel_ang_fs)
        return self._assemble_result(pw, meta, final_poscar, steps)

    def _run_phonons(self) -> VaspResult:
        """Finite-difference Gamma-point phonon frequencies and normal modes (``IBRION=5,6``)."""
        disp_ang = float(self.incar.get("POTIM", 0.015))
        disp_bohr = disp_ang * _units.BOHR_PER_ANG
        nfree = int(self.incar.get("NFREE", 2))

        lat = self.poscar.lattice.copy()
        pos0 = self.poscar.positions.copy()
        sd_mask = (
            np.asarray(self.poscar.selective_dynamics, dtype=bool)
            if self.poscar.selective_dynamics is not None
            else np.ones_like(pos0, dtype=bool)
        )
        masses_au = _atom_masses_amu(self.poscar, self.potcar_species) * _units.AMU_ME

        pw0, meta0 = self._eval_point(lat, pos0, calc_force=True, calc_stress=False)
        f0_au = pw0.forces if pw0.forces is not None else np.zeros_like(pos0)
        steps: list[VaspIonicStep] = [self._make_step(1, pw0, lat, pos0)]

        free_dofs = [(i, d) for i in range(self.poscar.natm) for d in range(3) if sd_mask[i, d]]
        ndof = len(free_dofs)
        hess_au = np.zeros((ndof, ndof), dtype=np.float64)
        mass_vec = np.array([masses_au[i] for i, _ in free_dofs], dtype=np.float64)

        step_no = 1
        for col, (atom_i, ax_d) in enumerate(free_dofs):
            pos_p = pos0.copy()
            pos_p[atom_i, ax_d] += disp_ang
            pw_p, _ = self._eval_point(lat, pos_p, calc_force=True, calc_stress=False)
            step_no += 1
            steps.append(self._make_step(step_no, pw_p, lat, pos_p))
            fp_au = pw_p.forces if pw_p.forces is not None else np.zeros_like(pos0)

            if nfree >= 2:
                pos_m = pos0.copy()
                pos_m[atom_i, ax_d] -= disp_ang
                pw_m, _ = self._eval_point(lat, pos_m, calc_force=True, calc_stress=False)
                step_no += 1
                steps.append(self._make_step(step_no, pw_m, lat, pos_m))
                fm_au = pw_m.forces if pw_m.forces is not None else np.zeros_like(pos0)
                df_au = -(fp_au - fm_au) / (2.0 * disp_bohr)
            else:
                df_au = -(fp_au - f0_au) / disp_bohr

            for row, (ai, ad) in enumerate(free_dofs):
                hess_au[row, col] = df_au[ai, ad]

        hess_au = 0.5 * (hess_au + hess_au.T)
        inv_sqrt_m = 1.0 / np.sqrt(mass_vec)
        dyn = hess_au * np.outer(inv_sqrt_m, inv_sqrt_m)
        eigvals, eigvecs = np.linalg.eigh(dyn)
        freqs_cm1 = np.sign(eigvals) * np.sqrt(np.abs(eigvals)) * _units.HARTREE_CM

        return self._assemble_result(
            pw0,
            meta0,
            self.poscar,
            steps,
            phonon_freqs_cm1=freqs_cm1,
            phonon_modes=eigvecs,
        )

    def run(self) -> VaspResult:
        """Execute the configured VASP job via C11 :class:`PWDFT` and return :class:`VaspResult`."""
        nsw = int(self.incar.get("NSW", 0))
        ibrion = int(self.incar.get("IBRION", -1 if nsw <= 0 else 2))
        isif = int(self.incar.get("ISIF", 2))

        if ibrion in (5, 6):
            return self._run_phonons()
        if ibrion == 0 and nsw > 0:
            return self._run_aimd(nsw)
        if ibrion in (1, 2) and nsw > 0:
            return self._run_relax(nsw, isif)

        # Single-point SCF (NSW=0 or IBRION=-1)
        calc_stress = isif >= 2
        pw, meta = self._eval_point(
            self.poscar.lattice,
            self.poscar.positions,
            calc_force=True,
            calc_stress=calc_stress,
        )
        steps = [self._make_step(1, pw, self.poscar.lattice, self.poscar.positions)]
        return self._assemble_result(pw, meta, self.poscar, steps)


def run_vasp(
    poscar: Poscar | str | None = None,
    incar: Mapping[str, Any] | str | None = None,
    kpoints: Kpoints | str | None = None,
    *,
    potcar: Sequence[PotcarSpecies] | str | None = None,
    potcar_dir: str | Path | None = None,
    potcar_variants: Mapping[str, str] | None = None,
    atoms: Any = None,
    upf: dict[str, Any] | list[Any] | None = None,
    nfft: tuple[int, int, int] = (0, 0, 0),
    nthreads: int = 0,
    seed: int | None = None,
) -> VaspResult:
    r"""Run a native VASP calculation backed by C11 ``gdft.pbc.pw``.

    Accepts either ``poscar`` (:class:`Poscar` or ``POSCAR`` text) or a real ``ase.Atoms``
    object via ``atoms``, plus ``incar``, ``kpoints``, and optional user-supplied ``potcar``
    or ``potcar_dir``. Falls back seamlessly to built-in open GTH/HGH pseudopotentials when
    no ``POTCAR`` is provided.

    Returns
    -------
    VaspResult
        Complete result object with atomic-unit and VASP-unit energies, forces, stress,
        band eigenvalues, trajectory steps, and ``OUTCAR``/``OSZICAR``/``CONTCAR``/``vasprun.xml`` formatters.
    """
    if atoms is not None:
        job = VaspJob.from_ase(
            atoms,
            incar=incar,
            kpoints=kpoints,
            potcar=potcar,
            potcar_dir=potcar_dir,
            potcar_variants=potcar_variants,
            upf=upf,
            nfft=nfft,
            nthreads=nthreads,
            seed=seed,
        )
    else:
        if poscar is None:
            raise GDFTValidationError(
                "either poscar or atoms must be provided to run_vasp",
                code=ffi.GDFT_ERR_PARAM,
                field="poscar",
            )
        job = VaspJob(
            poscar=poscar,
            incar=incar,
            kpoints=kpoints,
            potcar=potcar,
            potcar_dir=potcar_dir,
            potcar_variants=potcar_variants,
            upf=upf,
            nfft=nfft,
            nthreads=nthreads,
            seed=seed,
        )
    return job.run()


__all__ = [
    "VaspIonicStep",
    "VaspJob",
    "VaspResult",
    "run_vasp",
]
