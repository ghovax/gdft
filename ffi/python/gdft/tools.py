"""In-memory molecular and wavefunction formatters (XYZ, Molden, FCHK) with zero disk writes."""

from __future__ import annotations

import ctypes
import io
import json
from types import SimpleNamespace
from typing import Any

import numpy as np

from . import _ffi as ffi
from ._bridge import require_lib_gdft
from ._intor import _build_cint_tables
from .errors import GDFTError, GDFTValidationError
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


def _write_text_target(target: Any, text: str) -> None:
    """Write ``text`` to a file-like stream or filesystem path (no-op when ``target is None``)."""
    if target is None:
        return
    if hasattr(target, "write"):
        target.write(text)
    else:
        with open(target, "w", encoding="utf-8") as fh:
            fh.write(text)


class Cube:
    """3D volumetric grid descriptor and Gaussian Cube serializer mirroring ``pyscf.tools.cubegen.Cube``."""

    def __init__(
        self,
        mol: Mole,
        nx: int = 80,
        ny: int = 80,
        nz: int = 80,
        resolution: float | None = None,
        margin: float = 3.0,
        origin: np.ndarray | None = None,
        extent: np.ndarray | None = None,
    ) -> None:
        mol._ensure_built()
        self.mol = mol
        coord = mol.atom_coords(unit="Bohr")
        if origin is None:
            self.boxorig = coord.min(axis=0) - float(margin)
        else:
            self.boxorig = np.asarray(origin, dtype=np.float64).reshape(3)
        if extent is None:
            self.box = np.diag(coord.max(axis=0) - coord.min(axis=0) + 2.0 * float(margin))
        else:
            ext = np.asarray(extent, dtype=np.float64)
            self.box = np.diag(ext) if ext.ndim == 1 else ext.reshape(3, 3)
        if resolution is not None:
            res = float(resolution)
            nx = int(np.ceil(self.box[0, 0] / res))
            ny = int(np.ceil(self.box[1, 1] / res))
            nz = int(np.ceil(self.box[2, 2] / res))
        self.nx = max(1, int(nx))
        self.ny = max(1, int(ny))
        self.nz = max(1, int(nz))
        self.xs = np.linspace(0.0, 1.0, self.nx)
        self.ys = np.linspace(0.0, 1.0, self.ny)
        self.zs = np.linspace(0.0, 1.0, self.nz)

    def get_coords(self) -> np.ndarray:
        """Return ``(nx*ny*nz, 3)`` grid point coordinates in bohr."""
        gx, gy, gz = np.meshgrid(self.xs, self.ys, self.zs, indexing="ij")
        frac = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
        return np.ascontiguousarray(frac @ self.box + self.boxorig[None, :], dtype=np.float64)

    def get_ngrids(self) -> int:
        """Return total number of volumetric grid points."""
        return self.nx * self.ny * self.nz

    def get_volume_element(self) -> float:
        r"""Return voxel volume element in :math:`\mathrm{bohr}^3`."""
        return float(abs(np.linalg.det(self.box)) / max(self.get_ngrids(), 1))

    def write(self, field: np.ndarray, fname: Any, comment: str | None = None) -> str:
        """Format and write ``field`` as a Gaussian Cube file to ``fname`` (path, stream, or ``None``)."""
        arr = np.asarray(field, dtype=np.float64).reshape(self.nx, self.ny, self.nz)
        hdr = comment if comment is not None else "gdft volumetric cube"
        coords = self.mol.atom_coords(unit="Bohr")
        charges = self.mol.atom_charges()
        lines = [
            hdr,
            "Generated by gdft",
            f"{self.mol.natm:5d} {self.boxorig[0]:12.6f} {self.boxorig[1]:12.6f} {self.boxorig[2]:12.6f}",
        ]
        for n_i, vec in zip((self.nx, self.ny, self.nz), self.box, strict=True):
            step = vec / float(max(n_i - 1, 1))
            lines.append(f"{n_i:5d} {step[0]:12.6f} {step[1]:12.6f} {step[2]:12.6f}")
        for i in range(self.mol.natm):
            z = int(charges[i])
            lines.append(f"{z:5d} {float(z):12.6f} {coords[i, 0]:12.6f} {coords[i, 1]:12.6f} {coords[i, 2]:12.6f}")
        for ix in range(self.nx):
            for iy in range(self.ny):
                row = arr[ix, iy]
                for k in range(0, self.nz, 6):
                    lines.append(" ".join(f"{v:13.5E}" for v in row[k : k + 6]))
        text = "\n".join(lines) + "\n"
        _write_text_target(fname, text)
        return text


def _cubegen_density(
    mol: Mole,
    outfile: Any,
    dm: np.ndarray,
    nx: int = 80,
    ny: int = 80,
    nz: int = 80,
    resolution: float | None = None,
    margin: float = 3.0,
) -> np.ndarray:
    """Evaluate 3D electron density cube via C11 ``gdft_xc_bas_eval`` (in memory when ``outfile`` is ``None`` or stream)."""
    from .dft import numint

    cc = Cube(mol, nx=nx, ny=ny, nz=nz, resolution=resolution, margin=margin)
    pts = cc.get_coords()
    ao = numint.eval_ao(mol, pts, deriv=0)
    dm_arr = np.asarray(dm, dtype=np.float64)
    dm_tot = dm_arr[0] + dm_arr[1] if dm_arr.ndim == 3 else dm_arr
    rho = numint.eval_rho(mol, ao, dm_tot, xctype="LDA").reshape(cc.nx, cc.ny, cc.nz)
    if outfile is not None:
        cc.write(rho, outfile, comment="Electron density in real space (e/Bohr^3)")
    return rho


def _cubegen_orbital(
    mol: Mole,
    outfile: Any,
    coeff: np.ndarray,
    nx: int = 80,
    ny: int = 80,
    nz: int = 80,
    resolution: float | None = None,
    margin: float = 3.0,
) -> np.ndarray:
    """Evaluate 3D molecular orbital cube via C11 ``gdft_xc_bas_eval`` (in memory when ``outfile`` is ``None`` or stream)."""
    from .dft import numint

    cc = Cube(mol, nx=nx, ny=ny, nz=nz, resolution=resolution, margin=margin)
    pts = cc.get_coords()
    ao = np.ascontiguousarray(numint.eval_ao(mol, pts, deriv=0), dtype=np.float64)
    c_arr = np.ascontiguousarray(coeff, dtype=np.float64).reshape(-1)
    ngrid, nao = int(ao.shape[0]), int(ao.shape[1])
    out = np.zeros(ngrid, dtype=np.float64)
    rc = int(
        require_lib_gdft().gdft_cube_eval(
            ngrid,
            nao,
            ao.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            c_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            0,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
    )
    if rc != 0:
        raise GDFTError(f"gdft_cube_eval failed with status {rc}", code=ffi.GDFT_ERR_RUNTIME)
    val = out.reshape(cc.nx, cc.ny, cc.nz)
    if outfile is not None:
        cc.write(val, outfile, comment="Orbital value in real space (1/Bohr^3)")
    return val


def _cubegen_mep(
    mol: Mole,
    outfile: Any,
    dm: np.ndarray,
    nx: int = 80,
    ny: int = 80,
    nz: int = 80,
    resolution: float | None = None,
    margin: float = 3.0,
) -> np.ndarray:
    """Evaluate 3D molecular electrostatic potential (MEP) cube via C11 ``int1e_grids``."""
    cc = Cube(mol, nx=nx, ny=ny, nz=nz, resolution=resolution, margin=margin)
    pts = cc.get_coords()
    dm_arr = np.asarray(dm, dtype=np.float64)
    dm_tot = dm_arr[0] + dm_arr[1] if dm_arr.ndim == 3 else dm_arr
    pts_c = np.ascontiguousarray(pts, dtype=np.float64)
    coords = np.ascontiguousarray(mol.atom_coords(unit="Bohr"), dtype=np.float64)
    charges = np.ascontiguousarray(mol.atom_charges(), dtype=np.float64)
    dm_c = np.ascontiguousarray(dm_tot, dtype=np.float64)
    v_g = np.ascontiguousarray(mol.intor("int1e_grids", grids=pts_c), dtype=np.float64)
    ngrid = int(pts_c.shape[0])
    natm = int(coords.shape[0])
    nao = int(dm_c.shape[0])
    out = np.zeros(ngrid, dtype=np.float64)
    rc = int(
        require_lib_gdft().gdft_cube_mep(
            ngrid,
            natm,
            nao,
            pts_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            coords.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            charges.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            v_g.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            dm_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            0,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
    )
    if rc != 0:
        raise GDFTError(f"gdft_cube_mep failed with status {rc}", code=ffi.GDFT_ERR_RUNTIME)
    mep = out.reshape(cc.nx, cc.ny, cc.nz)
    if outfile is not None:
        cc.write(mep, outfile, comment="Molecular electrostatic potential in real space")
    return mep


def _molden_header(mol: Mole, fout: Any, ignore_h: bool = True) -> str:
    """Write Molden header (``[Molden Format]``, ``[Atoms]``, ``[GTO]``) to ``fout``."""
    del ignore_h
    full = molden_string(mol, np.eye(mol.nao, dtype=np.float64))
    hdr = full.split("[MO]", 1)[0]
    _write_text_target(fout, hdr)
    return hdr


def _molden_orbital_coeff(
    mol: Mole,
    fout: Any,
    mo_coeff: np.ndarray,
    spin: str = "Alpha",
    symm: list[str] | None = None,
    ene: np.ndarray | None = None,
    occ: np.ndarray | None = None,
    ignore_h: bool = True,
) -> str:
    """Write Molden ``[MO]`` section for ``mo_coeff`` to ``fout``."""
    del ignore_h
    c = np.asarray(mo_coeff, dtype=np.float64)
    nmo = c.shape[1]
    e_arr = np.zeros(nmo, dtype=np.float64) if ene is None else np.asarray(ene, dtype=np.float64)
    o_arr = np.zeros(nmo, dtype=np.float64) if occ is None else np.asarray(occ, dtype=np.float64)
    lines = ["[MO]"]
    for j in range(nmo):
        sym = symm[j] if (symm is not None and j < len(symm)) else "a"
        lines.append(f" Sym= {sym}")
        lines.append(f" Ene= {float(e_arr[j]):.10f}")
        lines.append(f" Spin= {spin}")
        lines.append(f" Occup= {float(o_arr[j]):.6f}")
        for i in range(c.shape[0]):
            lines.append(f" {i + 1:4d} {float(c[i, j]):16.10f}")
    txt = "\n".join(lines) + "\n"
    _write_text_target(fout, txt)
    return txt


def _molden_mo(
    mol: Mole,
    filename: Any,
    mo_coeff: np.ndarray,
    spin: str = "Alpha",
    symm: list[str] | None = None,
    ene: np.ndarray | None = None,
    occ: np.ndarray | None = None,
    ignore_h: bool = True,
) -> str:
    """Export ``mo_coeff`` to Molden format (accepts path, ``io.StringIO``, or ``None``)."""
    del ignore_h, symm
    txt = molden_string(mol, mo_coeff, mo_energy=ene, mo_occ=occ)
    if spin != "Alpha":
        txt = txt.replace("Spin= Alpha", f"Spin= {spin}")
    _write_text_target(filename, txt)
    return txt


def _scf_molden(mf: _SCFBase, filename: Any = None, ignore_h: bool = True) -> str:
    del ignore_h
    if mf.mo_coeff is None:
        raise GDFTValidationError("SCF must be converged before exporting Molden", code=ffi.GDFT_ERR_STATE, field="mf")
    mo_c = mf.mo_coeff[0] if mf.mo_coeff.ndim == 3 else mf.mo_coeff
    mo_e = mf.mo_energy[0] if (mf.mo_energy is not None and mf.mo_energy.ndim == 2) else mf.mo_energy
    mo_o = mf.mo_occ[0] if (mf.mo_occ is not None and mf.mo_occ.ndim == 2) else mf.mo_occ
    txt = molden_string(mf.mol, mo_c, mo_energy=mo_e, mo_occ=mo_o)
    _write_text_target(filename, txt)
    return txt


def _molden_load(
    moldenfile: Any, verbose: int = 0
) -> tuple[Any, np.ndarray, np.ndarray, np.ndarray, list[str], list[str]]:
    """Parse a Molden file, stream, or string into ``(mol, mo_energy, mo_coeff, mo_occ, irrep_labels, spins)``."""
    del verbose
    if hasattr(moldenfile, "read"):
        raw = moldenfile.read()
    elif isinstance(moldenfile, str) and "[Molden Format]" in moldenfile:
        raw = moldenfile
    else:
        with open(moldenfile, encoding="utf-8") as fh:
            raw = fh.read()
    parsed = from_molden(raw)
    mo_c = np.asarray(parsed["mo_coeff"], dtype=np.float64)
    mo_e = np.asarray(parsed["mo_energy"], dtype=np.float64)
    mo_o = np.asarray(parsed["mo_occ"], dtype=np.float64)
    nmo = mo_c.shape[1] if mo_c.ndim == 2 else 0
    return parsed.get("mol"), mo_e, mo_c, mo_o, ["a"] * nmo, ["Alpha"] * nmo


def _molden_dumps(mf_or_mol: _SCFBase | Mole, *args: object, **kwargs: object) -> str:
    if isinstance(mf_or_mol, _SCFBase):
        return _scf_molden(mf_or_mol)
    return molden_string(mf_or_mol, *args, **kwargs)  # type: ignore[arg-type]


def _dump_rec(
    stdout: Any,
    c: np.ndarray,
    label: list[str] | None = None,
    label2: list[str] | None = None,
    ncol: int = 5,
    digits: int = 5,
    start: int = 0,
) -> str:
    """Format a 2D matrix into columns mirroring ``pyscf.tools.dump_mat.dump_rec``."""
    arr = np.asarray(c, dtype=np.float64)
    nrow, ntot = arr.shape
    fmt = f"{{:{digits + 5}.{digits}f}}"
    lines: list[str] = []
    for c0 in range(0, ntot, int(ncol)):
        c1 = min(c0 + int(ncol), ntot)
        hdr = [
            f"#{j + int(start):<{digits + 4}d}" if label2 is None else f"{label2[j]:>{digits + 5}s}"
            for j in range(c0, c1)
        ]
        lines.append(" " * 12 + " ".join(hdr))
        for i in range(nrow):
            rlbl = f"{i + int(start):<10d}" if label is None else f"{label[i]:<10s}"
            vals = " ".join(fmt.format(float(arr[i, j])) for j in range(c0, c1))
            lines.append(f"{rlbl}  {vals}")
    text = "\n".join(lines) + "\n"
    _write_text_target(stdout, text)
    return text


def _dump_tri(
    stdout: Any,
    c: np.ndarray,
    label: list[str] | None = None,
    ncol: int = 5,
    digits: int = 5,
    start: int = 0,
) -> str:
    """Format a symmetric matrix mirroring ``pyscf.tools.dump_mat.dump_tri``."""
    return _dump_rec(stdout, c, label=label, label2=label, ncol=ncol, digits=digits, start=start)


def _dump_mo(
    mol: Mole,
    c: np.ndarray,
    label: list[str] | None = None,
    ncol: int = 5,
    digits: int = 5,
    start: int = 0,
    stdout: Any = None,
) -> str:
    """Format MO coefficients with AO labels mirroring ``pyscf.tools.dump_mat.dump_mo``."""
    lbl = mol.ao_labels(fmt=True) if label is None else label
    return _dump_rec(stdout, c, label=lbl, ncol=ncol, digits=digits, start=start)


def _fcidump_int(
    filename: Any,
    h1e: np.ndarray,
    h2e: np.ndarray,
    nmo: int,
    nelec: int | tuple[int, int],
    nuc: float = 0.0,
    ms: int = 0,
    orbsym: list[int] | None = None,
    tol: float = 1e-15,
    float_format: str = " %.16g",
) -> str:
    """Serialize 1e/2e MO integrals in Molpro FCIDUMP format (supports path, ``io.StringIO``, or ``None``)."""
    n = int(nmo)
    ne = int(nelec[0] + nelec[1]) if isinstance(nelec, (tuple, list)) else int(nelec)
    syms = [1] * n if orbsym is None else [int(x) for x in orbsym]
    lines = [
        f"&FCI NORB={n},NELEC={ne},MS2={int(ms)},",
        f" ORBSYM={','.join(str(x) for x in syms)},",
        " ISYM=1,",
        "&END",
    ]
    eri = np.asarray(h2e, dtype=np.float64)
    tol_f = float(tol)
    if eri.ndim == 4 and n > 0:
        tril_i, tril_j = np.tril_indices(n)
        p_idx, q_idx = np.tril_indices(len(tril_i))
        ii, jj = tril_i[p_idx], tril_j[p_idx]
        kk, ll = tril_i[q_idx], tril_j[q_idx]
        vals = eri[ii, jj, kk, ll]
        mask = np.abs(vals) > tol_f
        if np.any(mask):
            lines.extend(
                f"{float_format % float(v)} {int(i) + 1:4d} {int(j) + 1:4d} {int(k) + 1:4d} {int(l_) + 1:4d}"
                for v, i, j, k, l_ in zip(vals[mask], ii[mask], jj[mask], kk[mask], ll[mask], strict=True)
            )
    h1 = np.asarray(h1e, dtype=np.float64)
    if n > 0:
        hi, hj = np.tril_indices(n)
        hvals = h1[hi, hj]
        hmask = np.abs(hvals) > tol_f
        if np.any(hmask):
            lines.extend(
                f"{float_format % float(v)} {int(i) + 1:4d} {int(j) + 1:4d}    0    0"
                for v, i, j in zip(hvals[hmask], hi[hmask], hj[hmask], strict=True)
            )
    lines.append(f"{float_format % float(nuc)}    0    0    0    0")
    text = "\n".join(lines) + "\n"
    _write_text_target(filename, text)
    return text


def _eri_ao2mo_4q_c11(mol: Mole, eri_ao: np.ndarray, mo_c: np.ndarray) -> np.ndarray:
    """Transform a 4-index AO ERI tensor to the MO basis via compiled C11 BLAS-3 ``gdft_eri_ao2mo_4q``."""
    from ._intor import get_blas_ptr

    eri_c = np.ascontiguousarray(eri_ao, dtype=np.float64)
    c_arr = np.ascontiguousarray(mo_c, dtype=np.float64)
    nao, nmo = int(c_arr.shape[0]), int(c_arr.shape[1])
    eri_mo = np.empty((nmo, nmo, nmo, nmo), dtype=np.float64)
    lib = require_lib_gdft()
    fn = lib.gdft_eri_ao2mo_4q
    if not getattr(lib, "_gdft_eri_ao2mo_4q_bound", False):
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        fn.restype = ctypes.c_int
        lib._gdft_eri_ao2mo_4q_bound = True
    rc = int(
        fn(
            get_blas_ptr(mol),
            nao,
            nmo,
            eri_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            c_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            eri_mo.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
    )
    if rc != 0:
        raise GDFTError(f"gdft_eri_ao2mo_4q failed with status {rc}", code=ffi.GDFT_ERR_RUNTIME)
    return eri_mo


def _fcidump_scf(
    mf: _SCFBase,
    filename: Any,
    tol: float = 1e-15,
    float_format: str = " %.16g",
    molpro_orbsym: bool = False,
) -> str:
    """Transform converged SCF integrals to MO basis and write FCIDUMP (supports path, ``io.StringIO``, or ``None``)."""
    del molpro_orbsym
    if mf.mo_coeff is None:
        raise GDFTValidationError("SCF must be converged before FCIDUMP export", code=ffi.GDFT_ERR_STATE, field="mf")
    c = mf.mo_coeff[0] if mf.mo_coeff.ndim == 3 else mf.mo_coeff
    from ._intor import get_blas_ptr

    h1_ao = np.ascontiguousarray(mf.mol.get_hcore(), dtype=np.float64)
    c_c = np.ascontiguousarray(c, dtype=np.float64)
    nao, nmo = int(c_c.shape[0]), int(c_c.shape[1])
    h1_mo = np.zeros((nmo, nmo), dtype=np.float64)
    rc_h1 = int(
        require_lib_gdft().gdft_h1_ao2mo(
            get_blas_ptr(mf.mol),
            nao,
            nmo,
            h1_ao.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            c_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            h1_mo.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
    )
    if rc_h1 != 0:
        raise GDFTError(f"gdft_h1_ao2mo failed with status {rc_h1}", code=ffi.GDFT_ERR_RUNTIME)
    eri_ao = mf.mol.intor("int2e")
    eri_mo = _eri_ao2mo_4q_c11(mf.mol, eri_ao, c)
    return _fcidump_int(
        filename,
        h1_mo,
        eri_mo,
        c.shape[1],
        mf.mol.nelectron,
        nuc=mf.mol.energy_nuc(),
        ms=mf.mol.spin,
        tol=tol,
        float_format=float_format,
    )


def _scf_fchk(mf: _SCFBase, filename: Any = None, title: str = "gdft formatted checkpoint") -> str:
    txt = fchk_string(mf, title=title)
    _write_text_target(filename, txt)
    return txt


molden = SimpleNamespace(
    from_scf=_scf_molden,
    dump_scf=_scf_molden,
    from_mo=_molden_mo,
    header=_molden_header,
    orbital_coeff=_molden_orbital_coeff,
    load=_molden_load,
    dumps=_molden_dumps,
)

cubegen = SimpleNamespace(
    Cube=Cube,
    density=_cubegen_density,
    orbital=_cubegen_orbital,
    mep=_cubegen_mep,
)

dump_mat = SimpleNamespace(
    dump_rec=_dump_rec,
    dump_tri=_dump_tri,
    dump_mo=_dump_mo,
)

fcidump = SimpleNamespace(
    from_scf=_fcidump_scf,
    from_integrals=_fcidump_int,
)

fchk = SimpleNamespace(
    from_scf=_scf_fchk,
    dumps=fchk_string,
)


_MOLDEN_ANG_LABELS = ("s", "p", "d", "f", "g", "h", "i")
_MOLDEN_LABEL_TO_L = {"s": 0, "p": 1, "d": 2, "f": 3, "g": 4, "h": 5, "i": 6}


def from_xyz(
    xyz_text: str,
    *,
    basis: str = "def2-svp",
    charge: int = 0,
    spin: int = 0,
    frame: int = 0,
) -> Mole:
    """Parse single- or multi-frame XYZ text strictly in memory into a built ``gdft.gto.Mole``."""
    lines = xyz_text.splitlines()
    idx = 0
    frames: list[list[str]] = []
    nlines = len(lines)

    while idx < nlines:
        s = lines[idx].strip()
        if not s:
            idx += 1
            continue
        if s.isdigit():
            natm = int(s)
            if idx + 2 + natm > nlines:
                raise GDFTValidationError("truncated XYZ frame", field="xyz_text")
            frames.append([lines[idx + 2 + k].strip() for k in range(natm)])
            idx += 2 + natm
        else:
            bare = [ln.strip() for ln in lines[idx:] if ln.strip() and not ln.strip().startswith("#")]
            frames.append(bare)
            break

    if not frames or frame < -len(frames) or frame >= len(frames):
        raise GDFTValidationError(f"XYZ frame index {frame} out of range (found {len(frames)} frame(s))", field="frame")

    raw_rows = frames[frame]
    syms: list[str] = []
    coord_chunks: list[str] = []
    for row in raw_rows:
        parts = row.split(None, 1)
        if len(parts) != 2:
            raise GDFTValidationError(f"malformed XYZ atom line: {row!r}", field="xyz_text")
        syms.append(parts[0])
        coord_chunks.append(parts[1])
    coords = np.fromstring(" ".join(coord_chunks), sep=" ", dtype=np.float64)
    if coords.size != len(syms) * 3:
        raise GDFTValidationError("malformed XYZ coordinate block", field="xyz_text")
    coords = coords.reshape(len(syms), 3)
    atom_spec = [(s, (float(coords[k, 0]), float(coords[k, 1]), float(coords[k, 2]))) for k, s in enumerate(syms)]
    return Mole(
        atom=atom_spec,
        basis=basis,
        charge=int(charge),
        spin=int(spin),
        unit="Angstrom",
    ).build()


def to_molden(mf: _SCFBase, *, title: str = "gdft") -> str:
    """Format a converged mean-field object as a full-precision Molden string in memory.

    Supports both restricted (RHF/RKS) and unrestricted (UHF/UKS) wavefunctions,
    as well as spherical (``[5D]``/``[7F]``/``[9G]``) and Cartesian (``[6D]``/``[10F]``)
    basis conventions. Strictly in-memory with zero disk I/O.
    """
    if not mf.converged or mf.mo_coeff is None or mf.mo_energy is None or mf.mo_occ is None:
        raise GDFTValidationError("mean-field object must be converged before Molden export", field="mf")
    mol = mf.mol
    mol._ensure_built()
    coords_bohr = mol.atom_coords(unit="Bohr")
    charges = mol.atom_charges()

    buf = io.StringIO()
    buf.write("[Molden Format]\n")
    buf.write(f"[Title]\n{title}\n")
    buf.write("[Atoms] AU\n")
    for i in range(mol.natm):
        buf.write(
            f"{mol.atom_symbol(i):<4s} {i + 1:4d} {int(charges[i]):4d} "
            f"{coords_bohr[i, 0]:22.15f} {coords_bohr[i, 1]:22.15f} {coords_bohr[i, 2]:22.15f}\n"
        )

    tbl = _build_cint_tables(mol)
    buf.write("[GTO]\n")
    cur_atom = -1
    for s in range(tbl.nbas):
        atom_idx = int(tbl.bas[s * 8 + 0])
        ang = int(tbl.bas[s * 8 + 1])
        npr = int(tbl.bas[s * 8 + 2])
        p_exp = int(tbl.bas[s * 8 + 5])
        p_cof = int(tbl.bas[s * 8 + 6])
        if atom_idx != cur_atom:
            if cur_atom >= 0:
                buf.write("\n")
            buf.write(f"{atom_idx + 1:4d} 0\n")
            cur_atom = atom_idx
        lbl = _MOLDEN_ANG_LABELS[ang] if ang < len(_MOLDEN_ANG_LABELS) else f"l{ang}"
        buf.write(f" {lbl}   {npr:2d} 1.00\n")
        exps = tbl.env[p_exp : p_exp + npr]
        cofs = tbl.env[p_cof : p_cof + npr]
        for e_val, c_val in zip(exps, cofs, strict=True):
            buf.write(f" {float(e_val):24.16E} {float(c_val):24.16E}\n")
    buf.write("\n")

    if mol.cart:
        buf.write("[6D]\n[10F]\n[15G]\n")
    else:
        buf.write("[5D]\n[7F]\n[9G]\n")

    buf.write("[MO]\n")
    c_arr = np.asarray(mf.mo_coeff, dtype=np.float64)
    e_arr = np.asarray(mf.mo_energy, dtype=np.float64)
    o_arr = np.asarray(mf.mo_occ, dtype=np.float64)
    if c_arr.ndim == 3:
        spins = (("Alpha", c_arr[0], e_arr[0], o_arr[0]), ("Beta", c_arr[1], e_arr[1], o_arr[1]))
    else:
        spins = (("Alpha", c_arr, e_arr, o_arr),)

    for spin_lbl, c_mat, eps, occ in spins:
        _nao, nmo = c_mat.shape
        for mo_i in range(nmo):
            buf.write(" Sym= A\n")
            buf.write(f" Ene= {float(eps[mo_i]):24.16E}\n")
            buf.write(f" Spin= {spin_lbl}\n")
            buf.write(f" Occup= {float(occ[mo_i]):18.12f}\n")
            col = c_mat[:, mo_i]
            for ao_i, val in enumerate(col):
                buf.write(f" {ao_i + 1:4d} {float(val):24.16E}\n")

    return buf.getvalue()


def from_molden(text: str) -> dict[str, Any]:
    """Parse Molden text into geometry, basis shells, MOs, and AO density matrices in memory."""
    from ._bridge import BOHR_PER_ANG

    lines = text.splitlines()
    n = len(lines)
    i = 0
    section = ""
    atom_unit_ang = False
    has_5d = False
    has_6d = False
    symbols: list[str] = []
    charges: list[int] = []
    coords_list: list[np.ndarray] = []
    shells: list[dict[str, Any]] = []
    alpha_c: list[np.ndarray] = []
    alpha_e: list[float] = []
    alpha_o: list[float] = []
    beta_c: list[np.ndarray] = []
    beta_e: list[float] = []
    beta_o: list[float] = []

    while i < n:
        raw = lines[i].strip()
        i += 1
        if not raw:
            continue
        if raw.startswith("["):
            low = raw.lower()
            if low.startswith("[atoms]"):
                section = "atoms"
                atom_unit_ang = "angs" in low
            elif low.startswith("[gto]"):
                section = "gto"
            elif low.startswith("[mo]"):
                section = "mo"
            elif "[5d]" in low or "[7f]" in low or "[9g]" in low:
                has_5d = True
            elif "[6d]" in low or "[10f]" in low or "[15g]" in low:
                has_6d = True
            else:
                section = ""
            continue

        if section == "atoms":
            parts = raw.split()
            if len(parts) >= 6:
                symbols.append(parts[0])
                charges.append(int(parts[2]))
                xyz = np.fromstring(" ".join(parts[3:6]).replace("D", "E").replace("d", "e"), sep=" ", dtype=np.float64)
                if atom_unit_ang:
                    xyz = xyz * BOHR_PER_ANG
                coords_list.append(xyz)
        elif section == "gto":
            hdr = raw.split()
            if len(hdr) >= 1 and hdr[0].isdigit():
                cur_atom = int(hdr[0]) - 1
                while i < n:
                    s_line = lines[i].strip()
                    if not s_line:
                        i += 1
                        break
                    if s_line.startswith("["):
                        break
                    sp = s_line.split()
                    if len(sp) < 2:
                        i += 1
                        break
                    lbl = sp[0].lower()
                    ang = _MOLDEN_LABEL_TO_L[lbl] if lbl in _MOLDEN_LABEL_TO_L else int(lbl.lstrip("l"))
                    npr = int(sp[1])
                    i += 1
                    prim_block = " ".join(lines[i : i + npr]).replace("D", "E").replace("d", "e")
                    i += npr
                    prim_vals = np.fromstring(prim_block, sep=" ", dtype=np.float64).reshape(npr, 2)
                    shells.append(
                        {
                            "atom": cur_atom,
                            "ang": ang,
                            "exponents": np.ascontiguousarray(prim_vals[:, 0], dtype=np.float64),
                            "coefficients": np.ascontiguousarray(prim_vals[:, 1], dtype=np.float64),
                        }
                    )
        elif section == "mo":
            i -= 1
            while i < n:
                s_line = lines[i].strip()
                if not s_line:
                    i += 1
                    continue
                if s_line.startswith("["):
                    break
                ene = 0.0
                occ = 0.0
                spin = "alpha"
                coeff_lines: list[str] = []
                while i < n:
                    ml = lines[i].strip()
                    if not ml or ml.startswith("["):
                        break
                    if "=" in ml:
                        if coeff_lines:
                            break
                        k, v = ml.split("=", 1)
                        kl = k.strip().lower()
                        vs = v.strip()
                        if kl == "ene":
                            ene = float(vs.replace("D", "E").replace("d", "e"))
                        elif kl == "occup":
                            occ = float(vs.replace("D", "E").replace("d", "e"))
                        elif kl == "spin":
                            spin = vs.lower()
                        i += 1
                    else:
                        coeff_lines.append(ml)
                        i += 1
                if coeff_lines:
                    pairs = np.fromstring(
                        " ".join(coeff_lines).replace("D", "E").replace("d", "e"),
                        sep=" ",
                        dtype=np.float64,
                    ).reshape(-1, 2)
                    idxs = pairs[:, 0].astype(np.int64) - 1
                    nao = int(np.max(idxs)) + 1
                    vec = np.zeros(nao, dtype=np.float64)
                    vec[idxs] = pairs[:, 1]
                    if spin.startswith("b"):
                        beta_c.append(vec)
                        beta_e.append(ene)
                        beta_o.append(occ)
                    else:
                        alpha_c.append(vec)
                        alpha_e.append(ene)
                        alpha_o.append(occ)

    if not symbols:
        raise GDFTValidationError("Molden input contains no atoms", field="text")
    cart = bool(has_6d and not has_5d)
    coords_bohr = np.asarray(coords_list, dtype=np.float64)
    charges_arr = np.asarray(charges, dtype=np.int32)
    unrestricted = len(beta_c) > 0

    if unrestricted:
        ca = np.column_stack(alpha_c)
        cb = np.column_stack(beta_c)
        mo_coeff = np.stack([ca, cb], axis=0)
        mo_energy = np.stack([np.asarray(alpha_e, dtype=np.float64), np.asarray(beta_e, dtype=np.float64)], axis=0)
        mo_occ = np.stack([np.asarray(alpha_o, dtype=np.float64), np.asarray(beta_o, dtype=np.float64)], axis=0)
        dm_a = (ca * mo_occ[0][None, :]) @ ca.T
        dm_b = (cb * mo_occ[1][None, :]) @ cb.T
        dm = np.stack([dm_a, dm_b], axis=0)
    else:
        ca = np.column_stack(alpha_c)
        mo_coeff = ca
        mo_energy = np.asarray(alpha_e, dtype=np.float64)
        mo_occ = np.asarray(alpha_o, dtype=np.float64)
        dm = (ca * mo_occ[None, :]) @ ca.T

    return {
        "symbols": symbols,
        "charges": charges_arr,
        "coords_bohr": coords_bohr,
        "shells": shells,
        "cart": cart,
        "mo_coeff": mo_coeff,
        "mo_energy": mo_energy,
        "mo_occ": mo_occ,
        "dm": dm,
        "unrestricted": unrestricted,
    }


def _extract_trexio_payload(mf: _SCFBase, *, include_integrals: bool = True, title: str = "gdft") -> dict[str, Any]:
    """Assemble canonical TREXIO group dictionaries from a converged mean-field object."""
    if not mf.converged or mf.mo_coeff is None or mf.mo_energy is None or mf.mo_occ is None:
        raise GDFTValidationError("mean-field object must be converged before TREXIO export", field="mf")
    mol = mf.mol
    mol._ensure_built()
    tbl = _build_cint_tables(mol)

    nuc_idx = np.empty(tbl.nbas, dtype=np.int32)
    sh_l = np.empty(tbl.nbas, dtype=np.int32)
    sh_factor = np.ones(tbl.nbas, dtype=np.float64)
    r_power = np.zeros(tbl.nbas, dtype=np.int32)
    prim_sh_idx: list[int] = []
    exps_all: list[float] = []
    cofs_all: list[float] = []
    ao_shell: list[int] = []

    for s in range(tbl.nbas):
        nuc_idx[s] = int(tbl.bas[s * 8 + 0])
        ang = int(tbl.bas[s * 8 + 1])
        npr = int(tbl.bas[s * 8 + 2])
        p_exp = int(tbl.bas[s * 8 + 5])
        p_cof = int(tbl.bas[s * 8 + 6])
        sh_l[s] = ang
        for k in range(npr):
            prim_sh_idx.append(s)
            exps_all.append(float(tbl.env[p_exp + k]))
            cofs_all.append(float(tbl.env[p_cof + k]))
        n_comp = (ang + 1) * (ang + 2) // 2 if mol.cart else (2 * ang + 1)
        ao_shell.extend([s] * n_comp)

    c_arr = np.asarray(mf.mo_coeff, dtype=np.float64)
    e_arr = np.asarray(mf.mo_energy, dtype=np.float64)
    o_arr = np.asarray(mf.mo_occ, dtype=np.float64)
    unrestricted = c_arr.ndim == 3

    if unrestricted:
        nmo_a = c_arr.shape[2]
        nmo_b = c_arr.shape[2]
        mo_c_flat = np.concatenate([c_arr[0].T, c_arr[1].T], axis=0)
        mo_e_flat = np.concatenate([e_arr[0], e_arr[1]], axis=0)
        mo_o_flat = np.concatenate([o_arr[0], o_arr[1]], axis=0)
        mo_spin = np.concatenate([np.zeros(nmo_a, dtype=np.int32), np.ones(nmo_b, dtype=np.int32)], axis=0)
        dm_raw = np.asarray(mf.make_rdm1(), dtype=np.float64)
        dm_up = dm_raw[0]
        dm_dn = dm_raw[1]
        dm_tot = dm_up + dm_dn
    else:
        mo_c_flat = c_arr.T.copy()
        mo_e_flat = e_arr.copy()
        mo_o_flat = o_arr.copy()
        mo_spin = np.zeros(c_arr.shape[1], dtype=np.int32)
        dm_tot = np.asarray(mf.make_rdm1(), dtype=np.float64)
        dm_up = 0.5 * dm_tot
        dm_dn = 0.5 * dm_tot

    ao_1e: dict[str, np.ndarray] = {}
    if include_integrals:
        ovlp = np.asarray(mol.intor("int1e_ovlp"), dtype=np.float64)
        kin = np.asarray(mol.intor("int1e_kin"), dtype=np.float64)
        nuc = np.asarray(mol.intor("int1e_nuc"), dtype=np.float64)
        ao_1e = {
            "overlap": ovlp,
            "kinetic": kin,
            "potential_n_e": nuc,
            "core_hamiltonian": kin + nuc,
        }

    na, nb = mol.nelec
    basis_name = mol.basis if isinstance(mol.basis, str) else json.dumps(mol.basis)
    return {
        "metadata": {
            "code": "gdft",
            "title": str(title),
            "basis_name": basis_name,
            "unrestricted": int(unrestricted),
        },
        "nucleus": {
            "num": int(mol.natm),
            "charge": np.asarray(mol.atom_charges(), dtype=np.float64),
            "coord": np.asarray(mol.atom_coords(unit="Bohr"), dtype=np.float64),
            "label": [mol.atom_symbol(i) for i in range(mol.natm)],
            "repulsion": float(mf.energy_nuc()),
        },
        "electron": {
            "num": int(mol.nelectron),
            "up_num": int(na),
            "dn_num": int(nb),
        },
        "basis": {
            "type": "Gaussian",
            "shell_num": int(tbl.nbas),
            "prim_num": len(exps_all),
            "nucleus_index": nuc_idx,
            "shell_ang_mom": sh_l,
            "shell_factor": sh_factor,
            "r_power": r_power,
            "shell_index": np.asarray(prim_sh_idx, dtype=np.int32),
            "exponent": np.asarray(exps_all, dtype=np.float64),
            "coefficient": np.asarray(cofs_all, dtype=np.float64),
            "prim_factor": np.ones(len(exps_all), dtype=np.float64),
        },
        "ao": {
            "cartesian": int(bool(mol.cart)),
            "num": int(mol.nao),
            "shell": np.asarray(ao_shell, dtype=np.int32),
            "normalization": np.ones(mol.nao, dtype=np.float64),
        },
        "ao_1e_int": ao_1e,
        "mo": {
            "type": "Canonical",
            "num": int(mo_c_flat.shape[0]),
            "spin": mo_spin,
            "coefficient": mo_c_flat,
            "energy": mo_e_flat,
            "occupation": mo_o_flat,
        },
        "rdm": {
            "1e": dm_tot,
            "1e_up": dm_up,
            "1e_dn": dm_dn,
        },
        "state": {
            "energy": float(mf.e_tot),
            "charge": int(mol.charge),
            "spin": int(mol.spin),
        },
    }


def _reconstruct_trexio_result(data: dict[str, Any]) -> dict[str, Any]:
    """Reconstruct convenience Mole, MO arrays, density, and integrals from parsed TREXIO groups."""
    nuc = data["nucleus"]
    st = data["state"]
    ao = data["ao"]
    mo = data["mo"]
    meta = data["metadata"]
    rdm = data["rdm"]
    ao_1e = data.get("ao_1e_int", {})

    labels = nuc["label"]
    coords = np.asarray(nuc["coord"], dtype=np.float64)
    atoms = [(labels[i], tuple(float(x) for x in coords[i])) for i in range(len(labels))]
    basis_raw = meta.get("basis_name", "sto-3g")
    basis_spec: Any = basis_raw
    if isinstance(basis_raw, str) and basis_raw.startswith("{"):
        basis_spec = json.loads(basis_raw)
    mol = Mole(
        atom=atoms,
        basis=basis_spec,
        charge=int(st.get("charge", 0)),
        spin=int(st.get("spin", 0)),
        cart=bool(int(ao.get("cartesian", 0))),
        unit="Bohr",
    ).build()

    unrestricted = bool(int(meta.get("unrestricted", 0)))
    c_flat = np.asarray(mo["coefficient"], dtype=np.float64)
    e_flat = np.asarray(mo["energy"], dtype=np.float64)
    o_flat = np.asarray(mo["occupation"], dtype=np.float64)
    spin_arr = np.asarray(mo["spin"], dtype=np.int32)

    if unrestricted:
        idx_a = spin_arr == 0
        idx_b = spin_arr == 1
        mo_coeff = np.stack([c_flat[idx_a].T, c_flat[idx_b].T], axis=0)
        mo_energy = np.stack([e_flat[idx_a], e_flat[idx_b]], axis=0)
        mo_occ = np.stack([o_flat[idx_a], o_flat[idx_b]], axis=0)
        dm = np.stack([np.asarray(rdm["1e_up"], dtype=np.float64), np.asarray(rdm["1e_dn"], dtype=np.float64)], axis=0)
    else:
        mo_coeff = c_flat.T.copy()
        mo_energy = e_flat.copy()
        mo_occ = o_flat.copy()
        dm = np.asarray(rdm["1e"], dtype=np.float64)

    out = dict(data)
    out.update(
        {
            "mol": mol,
            "e_tot": float(st["energy"]),
            "nelec": int(data["electron"]["num"]),
            "mo_coeff": mo_coeff,
            "mo_energy": mo_energy,
            "mo_occ": mo_occ,
            "dm": dm,
            "overlap": ao_1e.get("overlap"),
            "core_hamiltonian": ao_1e.get("core_hamiltonian"),
        }
    )
    return out


def to_trexio(mf: _SCFBase, *, include_integrals: bool = True, title: str = "gdft") -> str:
    """Serialize a converged mean-field object to an in-memory TREXIO text-schema string."""
    payload = _extract_trexio_payload(mf, include_integrals=include_integrals, title=title)
    buf = io.StringIO()
    buf.write("# TREXIO text format v1 (gdft)\n")
    for grp, fields in payload.items():
        if not fields:
            continue
        buf.write(f"[{grp}]\n")
        for key, val in fields.items():
            if isinstance(val, np.ndarray):
                shape_str = ",".join(str(d) for d in val.shape)
                dtype_tag = "i" if np.issubdtype(val.dtype, np.integer) else "f"
                buf.write(f"{key} = array:{dtype_tag}:({shape_str})\n")
                flat = val.reshape(-1)
                if dtype_tag == "i":
                    for start in range(0, flat.size, 16):
                        buf.write(" " + " ".join(str(int(x)) for x in flat[start : start + 16]) + "\n")
                else:
                    for start in range(0, flat.size, 6):
                        buf.write(" " + " ".join(f"{float(x):.17e}" for x in flat[start : start + 6]) + "\n")
            elif isinstance(val, list):
                buf.write(f"{key} = list:{json.dumps(val)}\n")
            elif isinstance(val, int):
                buf.write(f"{key} = int:{val}\n")
            elif isinstance(val, float):
                buf.write(f"{key} = float:{val:.17e}\n")
            else:
                buf.write(f"{key} = str:{json.dumps(str(val))}\n")
        buf.write("\n")
    return buf.getvalue()


def from_trexio(text: str) -> dict[str, Any]:
    """Parse a TREXIO text stream strictly in memory and reconstruct Mole, MOs, and integrals."""
    lines = text.splitlines()
    if not lines or not lines[0].strip().startswith("# TREXIO"):
        raise GDFTValidationError("input is not a valid TREXIO text stream", field="text")
    data: dict[str, dict[str, Any]] = {}
    grp = ""
    i = 1
    n = len(lines)
    while i < n:
        s = lines[i].strip()
        i += 1
        if not s or s.startswith("#"):
            continue
        if s.startswith("[") and s.endswith("]"):
            grp = s[1:-1].strip()
            data.setdefault(grp, {})
            continue
        if "=" not in s:
            continue
        key, rhs = s.split("=", 1)
        key = key.strip()
        rhs = rhs.strip()
        if rhs.startswith("int:"):
            data[grp][key] = int(rhs[4:])
        elif rhs.startswith("float:"):
            data[grp][key] = float(rhs[6:])
        elif rhs.startswith("bool:"):
            data[grp][key] = rhs[5:].strip().lower() == "true"
        elif rhs.startswith("str:"):
            data[grp][key] = json.loads(rhs[4:])
        elif rhs.startswith("list:"):
            data[grp][key] = json.loads(rhs[5:])
        elif rhs.startswith("array:"):
            spec = rhs[6:].split(":")
            dtype_tag = spec[0]
            s_shape = spec[1].strip("() ")
            shape = tuple(int(x) for x in s_shape.split(",") if x.strip()) if s_shape else ()
            nvals = 1
            for d in shape:
                nvals *= d
            chunks: list[str] = []
            count = 0
            while count < nvals and i < n:
                row = lines[i].strip()
                if row:
                    chunks.append(row)
                    count += len(row.split())
                i += 1
            if count != nvals:
                raise GDFTValidationError(f"truncated TREXIO array {grp}.{key} (got {count} of {nvals})", field="text")
            arr = np.fromstring(
                " ".join(chunks),
                sep=" ",
                dtype=np.int32 if dtype_tag == "i" else np.float64,
            ).reshape(shape)
            data[grp][key] = arr
    return _reconstruct_trexio_result(data)


def to_trexio_hdf5(mf: _SCFBase, *, include_integrals: bool = True, title: str = "gdft") -> bytes:
    """Serialize a converged mean-field object to an in-memory TREXIO HDF5 byte buffer."""
    try:
        import h5py
    except ImportError as exc:
        raise GDFTValidationError("h5py is required for TREXIO HDF5 serialization", field="h5py") from exc
    payload = _extract_trexio_payload(mf, include_integrals=include_integrals, title=title)
    buf = io.BytesIO()
    with h5py.File(buf, "w") as f:
        for grp_name, fields in payload.items():
            if not fields:
                continue
            grp = f.create_group(grp_name)
            for key, val in fields.items():
                if isinstance(val, np.ndarray):
                    grp.create_dataset(key, data=val)
                elif isinstance(val, list):
                    grp.create_dataset(key, data=np.asarray([str(x).encode("utf-8") for x in val]))
                elif isinstance(val, (int, float)):
                    grp.attrs[key] = val
                else:
                    grp.attrs[key] = str(val)
    return buf.getvalue()


def from_trexio_hdf5(buf: bytes | bytearray | memoryview) -> dict[str, Any]:
    """Deserialize an in-memory TREXIO HDF5 byte buffer into groups, Mole, MOs, density, and 1e integrals."""
    try:
        import h5py
    except ImportError as exc:
        raise GDFTValidationError("h5py is required for TREXIO HDF5 deserialization", field="h5py") from exc
    data: dict[str, dict[str, Any]] = {}
    with h5py.File(io.BytesIO(bytes(buf)), "r") as f:
        for grp_name in f:
            grp = f[grp_name]
            d: dict[str, Any] = {}
            for k, v in grp.attrs.items():
                if isinstance(v, (np.integer,)):
                    d[k] = int(v)
                elif isinstance(v, (np.floating,)):
                    d[k] = float(v)
                elif isinstance(v, bytes):
                    d[k] = v.decode("utf-8")
                else:
                    d[k] = v
            for k in grp:
                arr = grp[k][()]
                if arr.dtype.kind in ("S", "O", "U"):
                    d[k] = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in arr.tolist()]
                else:
                    d[k] = np.asarray(arr)
            data[grp_name] = d
    return _reconstruct_trexio_result(data)


__all__ = [
    "Cube",
    "cubegen",
    "dump_mat",
    "fchk",
    "fchk_string",
    "fcidump",
    "from_molden",
    "from_trexio",
    "from_trexio_hdf5",
    "from_xyz",
    "molden",
    "molden_string",
    "to_molden",
    "to_trexio",
    "to_trexio_hdf5",
    "xyz_string",
]
