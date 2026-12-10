"""In-memory molecular and wavefunction formatters (XYZ, Molden, FCHK) with zero disk writes."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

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
    ao = numint.eval_ao(mol, pts, deriv=0)
    val = (ao @ np.asarray(coeff, dtype=np.float64)).reshape(cc.nx, cc.ny, cc.nz)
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
    coords = mol.atom_coords(unit="Bohr")
    charges = mol.atom_charges().astype(np.float64)
    # Nuclear potential sum_A Z_A / |r - R_A|
    dist = np.linalg.norm(pts[:, None, :] - coords[None, :, :], axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        vnuc = np.sum(np.where(dist > 1e-12, charges[None, :] / dist, 0.0), axis=1)
    # Electronic potential -Tr(P * <mu | 1/|r - R_g| | nu>) via C11 int1e_grids
    v_g = mol.intor("int1e_grids", grids=pts)
    velec = np.einsum("gij,ij->g", v_g, dm_tot, optimize=True)
    mep = (vnuc - velec).reshape(cc.nx, cc.ny, cc.nz)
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


def _molden_from_mo(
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
    from .interop import from_molden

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


def _fcidump_from_integrals(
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
    if eri.ndim == 4:
        for i in range(n):
            for j in range(i + 1):
                ij = i * (i + 1) // 2 + j
                for k in range(n):
                    for l_idx in range(k + 1):
                        kl = k * (k + 1) // 2 + l_idx
                        if ij >= kl:
                            v = float(eri[i, j, k, l_idx])
                            if abs(v) > float(tol):
                                lines.append(f"{float_format % v} {i + 1:4d} {j + 1:4d} {k + 1:4d} {l_idx + 1:4d}")
    h1 = np.asarray(h1e, dtype=np.float64)
    for i in range(n):
        for j in range(i + 1):
            v = float(h1[i, j])
            if abs(v) > float(tol):
                lines.append(f"{float_format % v} {i + 1:4d} {j + 1:4d}    0    0")
    lines.append(f"{float_format % float(nuc)}    0    0    0    0")
    text = "\n".join(lines) + "\n"
    _write_text_target(filename, text)
    return text


def _fcidump_from_scf(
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
    h1_ao = mf.mol.get_hcore()
    h1_mo = c.T @ h1_ao @ c
    eri_ao = mf.mol.intor("int2e")
    eri_mo = np.einsum("pi,qj,pqrs,rk,sl->ijkl", c, c, eri_ao, c, c, optimize=True)
    return _fcidump_from_integrals(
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
    from_mo=_molden_from_mo,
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
    from_scf=_fcidump_from_scf,
    from_integrals=_fcidump_from_integrals,
)

fchk = SimpleNamespace(
    from_scf=_scf_fchk,
    dumps=fchk_string,
)


__all__ = [
    "Cube",
    "cubegen",
    "dump_mat",
    "fchk",
    "fchk_string",
    "fcidump",
    "molden",
    "molden_string",
    "xyz_string",
]
