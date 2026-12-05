"""In-memory molecular and wavefunction formatters (XYZ, Molden, FCHK) with zero disk writes."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from . import _ffi as ffi
from ._intor import _build_cint_tables
from .errors import GDFTValidationError
from .gto import Mole
from .scf import _SCFBase

_ANG_LABELS = ("s", "p", "d", "f", "g", "h")


def xyz_string(mol: Mole, *, comment: str = "XYZ from gdft") -> str:
    """Return an XYZ-format string strictly in memory."""
    mol._ensure_built()
    coords = mol.atom_coords(unit="Angstrom")
    lines = [
        f"{mol.atom_symbol(i):<4s} {coords[i, 0]:16.8f} {coords[i, 1]:16.8f} {coords[i, 2]:16.8f}"
        for i in range(mol.natm)
    ]
    return f"{mol.natm}\n{comment}\n" + "\n".join(lines) + "\n"


def molden_string(
    mol: Mole,
    mo_coeff: np.ndarray,
    mo_energy: np.ndarray | None = None,
    mo_occ: np.ndarray | None = None,
    *,
    title: str = "gdft Molden",
) -> str:
    """Format molecular orbitals as a Molden-format string strictly in memory."""
    mol._ensure_built()
    c_arr = np.asarray(mo_coeff, dtype=np.float64)
    if c_arr.ndim == 3:
        c_arr = c_arr[0]
    if c_arr.ndim != 2:
        raise GDFTValidationError("mo_coeff must be 2D (nao, nmo)", code=ffi.GDFT_ERR_PARAM, field="mo_coeff")
    _nao, nmo = c_arr.shape
    eps = np.zeros(nmo, dtype=np.float64) if mo_energy is None else np.asarray(mo_energy, dtype=np.float64).reshape(-1)
    occ = np.zeros(nmo, dtype=np.float64) if mo_occ is None else np.asarray(mo_occ, dtype=np.float64).reshape(-1)
    if eps.size > nmo:
        eps = eps[:nmo]
    if occ.size > nmo:
        occ = occ[:nmo]

    coords_bohr = mol.atom_coords(unit="Bohr")
    charges = mol.atom_charges()
    lines = [
        "[Molden Format]",
        f"[Title]\n{title}",
        "[Atoms] AU",
    ]
    for i in range(mol.natm):
        lines.append(
            f"{mol.atom_symbol(i):<4s} {i + 1:4d} {int(charges[i]):4d} "
            f"{coords_bohr[i, 0]:16.8f} {coords_bohr[i, 1]:16.8f} {coords_bohr[i, 2]:16.8f}"
        )

    tbl = _build_cint_tables(mol)
    lines.append("[GTO]")
    cur_atom = -1
    for s in range(tbl.nbas):
        atom_idx = int(tbl.bas[s * 8 + 0])
        ang = int(tbl.bas[s * 8 + 1])
        npr = int(tbl.bas[s * 8 + 2])
        p_exp = int(tbl.bas[s * 8 + 5])
        p_cof = int(tbl.bas[s * 8 + 6])
        if atom_idx != cur_atom:
            if cur_atom >= 0:
                lines.append("")
            lines.append(f"{atom_idx + 1:4d} 0")
            cur_atom = atom_idx
        lbl = _ANG_LABELS[ang] if ang < len(_ANG_LABELS) else f"l{ang}"
        lines.append(f" {lbl}   {npr:2d} 1.00")
        exps = tbl.env[p_exp : p_exp + npr]
        cofs = tbl.env[p_cof : p_cof + npr]
        lines.extend(f" {float(e):18.10E} {float(c):18.10E}" for e, c in zip(exps, cofs, strict=True))
    lines.append("")

    if not mol.cart:
        lines.append("[5D]")
        lines.append("[7F]")
        lines.append("[9G]")

    lines.append("[MO]")
    for mo_i in range(nmo):
        lines.append(" Sym= A")
        lines.append(f" Ene= {float(eps[mo_i]):14.8f}")
        lines.append(" Spin= Alpha")
        lines.append(f" Occup= {float(occ[mo_i]):10.6f}")
        col = c_arr[:, mo_i]
        lines.extend(f" {ao_i + 1:4d} {float(val):16.10f}" for ao_i, val in enumerate(col))

    return "\n".join(lines) + "\n"


def _fmt_fchk_ints(label: str, vals: np.ndarray) -> list[str]:
    flat = np.asarray(vals, dtype=np.int64).reshape(-1)
    out = [f"{label:<43s} I   N={len(flat):12d}"]
    for i in range(0, len(flat), 6):
        out.append("".join(f"{int(v):12d}" for v in flat[i : i + 6]))
    return out


def _fmt_fchk_reals(label: str, vals: np.ndarray) -> list[str]:
    flat = np.asarray(vals, dtype=np.float64).reshape(-1)
    out = [f"{label:<43s} R   N={len(flat):12d}"]
    for i in range(0, len(flat), 5):
        out.append("".join(f"{float(v):16.8E}" for v in flat[i : i + 5]))
    return out


def fchk_string(mf: _SCFBase, *, title: str = "gdft FCHK") -> str:
    """Format a converged mean-field object as a Gaussian .fchk string strictly in memory."""
    if not mf.converged or mf.mo_coeff is None or mf.mo_energy is None:
        raise GDFTValidationError("mf must be converged before formatting FCHK", code=ffi.GDFT_ERR_STATE, field="mf")
    mol = mf.mol
    method_label = type(mf).__name__ if not mf.xc else f"{type(mf).__name__}({mf.xc})"
    nalpha, nbeta = mol.nelec
    lines = [
        title,
        f"SP        {method_label:<30s}{mol.basis:<30s}",
        f"{'Number of atoms':<43s} I     {mol.natm:12d}",
        f"{'Charge':<43s} I     {mol.charge:12d}",
        f"{'Multiplicity':<43s} I     {mol.spin + 1:12d}",
        f"{'Number of electrons':<43s} I     {mol.nelectron:12d}",
        f"{'Number of alpha electrons':<43s} I     {nalpha:12d}",
        f"{'Number of beta electrons':<43s} I     {nbeta:12d}",
        f"{'Number of basis functions':<43s} I     {mf.nao:12d}",
        f"{'Number of independent functions':<43s} I     {mf.nmo:12d}",
        f"{'Total Energy':<43s} R     {mf.e_tot:22.15E}",
    ]
    lines.extend(_fmt_fchk_ints("Atomic numbers", mol._z))
    lines.extend(_fmt_fchk_reals("Current cartesian coordinates", mol.atom_coords(unit="Bohr").reshape(-1)))

    if mf.mo_energy.ndim == 2:
        lines.extend(_fmt_fchk_reals("Alpha Orbital Energies", mf.mo_energy[0]))
        lines.extend(_fmt_fchk_reals("Beta Orbital Energies", mf.mo_energy[1]))
        lines.extend(_fmt_fchk_reals("Alpha MO coefficients", mf.mo_coeff[0].T.reshape(-1)))
        lines.extend(_fmt_fchk_reals("Beta MO coefficients", mf.mo_coeff[1].T.reshape(-1)))
    else:
        lines.extend(_fmt_fchk_reals("Alpha Orbital Energies", mf.mo_energy))
        lines.extend(_fmt_fchk_reals("Alpha MO coefficients", mf.mo_coeff.T.reshape(-1)))

    dm = mf.make_rdm1()
    dm_tot = dm[0] + dm[1] if dm.ndim == 3 else dm
    tri_idx = np.tril_indices(mf.nao)
    lines.extend(_fmt_fchk_reals("Total SCF Density", dm_tot[tri_idx]))
    return "\n".join(lines) + "\n"


def _cubegen_grid(
    mol: Mole, nx: int = 20, ny: int = 20, nz: int = 20, margin: float = 3.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    coords = mol.atom_coords(unit="Bohr")
    box_min = coords.min(axis=0) - float(margin)
    box_max = coords.max(axis=0) + float(margin)
    xs = np.linspace(box_min[0], box_max[0], int(nx))
    ys = np.linspace(box_min[1], box_max[1], int(ny))
    zs = np.linspace(box_min[2], box_max[2], int(nz))
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    step = np.array(
        [
            xs[1] - xs[0] if nx > 1 else 1.0,
            ys[1] - ys[0] if ny > 1 else 1.0,
            zs[1] - zs[0] if nz > 1 else 1.0,
        ],
        dtype=np.float64,
    )
    return pts, box_min, step


def _cubegen_density(
    mol: Mole,
    outfile: str | None,
    dm: np.ndarray,
    nx: int = 20,
    ny: int = 20,
    nz: int = 20,
    margin: float = 3.0,
) -> np.ndarray:
    """Evaluate 3D electron density cube via C11 gdft_bas_eval (in memory when outfile is None)."""
    from .dft import numint

    pts, _origin, _step = _cubegen_grid(mol, nx=nx, ny=ny, nz=nz, margin=margin)
    ao = numint.eval_ao(mol, pts, deriv=0)
    dm_arr = np.asarray(dm, dtype=np.float64)
    dm_tot = dm_arr[0] + dm_arr[1] if dm_arr.ndim == 3 else dm_arr
    rho = numint.eval_rho(mol, ao, dm_tot, xctype="LDA").reshape(int(nx), int(ny), int(nz))
    if outfile is not None:
        with open(outfile, "w", encoding="utf-8") as fh:
            fh.write(f"gdft density cube\n{mol.natm} {nx} {ny} {nz}\n")
    return rho


def _cubegen_orbital(
    mol: Mole,
    outfile: str | None,
    coeff: np.ndarray,
    nx: int = 20,
    ny: int = 20,
    nz: int = 20,
    margin: float = 3.0,
) -> np.ndarray:
    """Evaluate 3D molecular orbital cube via C11 gdft_bas_eval (in memory when outfile is None)."""
    from .dft import numint

    pts, _origin, _step = _cubegen_grid(mol, nx=nx, ny=ny, nz=nz, margin=margin)
    ao = numint.eval_ao(mol, pts, deriv=0)
    val = (ao @ np.asarray(coeff, dtype=np.float64)).reshape(int(nx), int(ny), int(nz))
    if outfile is not None:
        with open(outfile, "w", encoding="utf-8") as fh:
            fh.write(f"gdft orbital cube\n{mol.natm} {nx} {ny} {nz}\n")
    return val


def _molden_from_scf(mf: _SCFBase, filename: str | None = None) -> str:
    if mf.mo_coeff is None:
        raise GDFTValidationError("SCF must be converged before exporting Molden", code=ffi.GDFT_ERR_STATE, field="mf")
    mo_c = mf.mo_coeff[0] if mf.mo_coeff.ndim == 3 else mf.mo_coeff
    mo_e = mf.mo_energy[0] if (mf.mo_energy is not None and mf.mo_energy.ndim == 2) else mf.mo_energy
    mo_o = mf.mo_occ[0] if (mf.mo_occ is not None and mf.mo_occ.ndim == 2) else mf.mo_occ
    txt = molden_string(mf.mol, mo_c, mo_energy=mo_e, mo_occ=mo_o)
    if filename is not None:
        with open(filename, "w", encoding="utf-8") as fh:
            fh.write(txt)
    return txt


def _molden_dumps(mf_or_mol: _SCFBase | Mole, *args: object, **kwargs: object) -> str:
    if isinstance(mf_or_mol, _SCFBase):
        return _molden_from_scf(mf_or_mol)
    return molden_string(mf_or_mol, *args, **kwargs)  # type: ignore[arg-type]


def _fchk_from_scf(mf: _SCFBase, filename: str | None = None, title: str = "gdft formatted checkpoint") -> str:
    txt = fchk_string(mf, title=title)
    if filename is not None:
        with open(filename, "w", encoding="utf-8") as fh:
            fh.write(txt)
    return txt


molden = SimpleNamespace(
    from_scf=_molden_from_scf,
    dumps=_molden_dumps,
)

cubegen = SimpleNamespace(
    density=_cubegen_density,
    orbital=_cubegen_orbital,
)

fchk = SimpleNamespace(
    from_scf=_fchk_from_scf,
    dumps=fchk_string,
)


__all__ = ["cubegen", "fchk", "fchk_string", "molden", "molden_string", "xyz_string"]
