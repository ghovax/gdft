"""Point-group symmetry detection, Abelian subgroup reduction, and SOAO orbital symmetry.

All geometric symmetry searches, standard-orientation frames, Abelian subgroup reductions,
and symmetry-adapted atomic orbital (SOAO) bases are computed in compiled C11 ``gdft_pg_*``
kernels operating in atomic units (bohr).
"""

from __future__ import annotations

import ctypes
from types import SimpleNamespace
from typing import Any

import numpy as np

from . import _ffi as ffi
from ._bridge import require_lib_gdft
from ._intor import _build_cint_tables, eval_intor, get_blas_ptr
from .errors import GDFTError, GDFTValidationError
from .gto import Mole, _parse_atoms

param = SimpleNamespace(
    IRREP_ID_TABLE={
        "C1": {"A": 0},
        "Ci": {"Ag": 0, "Au": 1},
        "Cs": {"A'": 0, 'A"': 1},
        "C2": {"A": 0, "B": 1},
        "C2h": {"Ag": 0, "Bg": 1, "Au": 2, "Bu": 3},
        "C2v": {"A1": 0, "A2": 1, "B1": 2, "B2": 3},
        "D2": {"A": 0, "B1": 1, "B2": 2, "B3": 3},
        "D2h": {"Ag": 0, "B1g": 1, "B2g": 2, "B3g": 3, "Au": 4, "B1u": 5, "B2u": 6, "B3u": 7},
    },
    DOOH_IRREP_ID_TABLE={"A1g": 0, "A1u": 5, "E1gx": 2, "E1gy": 3, "E1ux": 6, "E1uy": 7},
    COOV_IRREP_ID_TABLE={"A1": 0, "A2": 1, "E1x": 2, "E1y": 3},
)


def _default_blas_ptr() -> Any:
    return require_lib_gdft().gdft_default_blas()


def _extract_z_xyz(atoms: Mole | Any, unit: str = "Angstrom") -> tuple[np.ndarray, np.ndarray, Any]:
    if isinstance(atoms, Mole):
        atoms._ensure_built()
        return (
            np.ascontiguousarray(atoms._z, dtype=np.int32),
            np.ascontiguousarray(atoms._xyz_bohr, dtype=np.float64),
            get_blas_ptr(atoms),
        )
    z_arr, xyz_bohr, _ = _parse_atoms(atoms, unit)
    return (
        np.ascontiguousarray(z_arr, dtype=np.int32),
        np.ascontiguousarray(xyz_bohr, dtype=np.float64),
        _default_blas_ptr(),
    )


def _pg_find_raw(atoms: Mole | Any, tol: float = 2e-4, unit: str = "Angstrom") -> ffi.gdft_pg:
    z_arr, xyz_arr, bl = _extract_z_xyz(atoms, unit=unit)
    lib = require_lib_gdft()
    pg = ffi.gdft_pg()
    rc = lib.gdft_pg_find(
        int(z_arr.shape[0]),
        z_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        xyz_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        bl,
        float(tol),
        ctypes.byref(pg),
    )
    if rc != 0:
        raise GDFTError(f"gdft_pg_find failed (rc={rc})", code=ffi.GDFT_ERR_RUNTIME)
    return pg


def detect_symm(
    atoms: Mole | Any,
    basis: Any = None,
    *,
    tol: float = 2e-4,
    unit: str = "Angstrom",
    verbose: int | None = None,
) -> tuple[str, np.ndarray, np.ndarray]:
    r"""Detect molecular point-group symmetry and standard orientation via C11 ``gdft_pg_find``.

    Parameters
    ----------
    atoms : Mole or sequence or str
        Built :class:`~gdft.gto.Mole` instance, sequence of ``(symbol, (x, y, z))`` pairs,
        or string atom specification.
    basis : Any, optional
        Unused compatibility parameter matching ``pyscf.symm.detect_symm``.
    tol : float, optional
        Atomic coincidence tolerance in bohr. Defaults to ``2e-4`` bohr.
    unit : str, optional
        Coordinate unit when ``atoms`` is not a :class:`~gdft.gto.Mole` (``"Angstrom"``
        or ``"Bohr"``). Defaults to ``"Angstrom"``.
    verbose : int, optional
        Unused compatibility parameter matching ``pyscf.symm.detect_symm``.

    Returns
    -------
    gpname : str
        Canonical Schoenflies point-group symbol (``"SO3"``, ``"Dooh"``, ``"Coov"``,
        ``"Ih"``, ``"Oh"``, ``"Td"``, ``"Th"``, ``"D6h"``, ``"C2v"``, ``"C1"``, etc.).
    orig : numpy.ndarray
        Charge-weighted origin :math:`\mathbf{c}` in bohr, shape ``(3,)``.
    axes : numpy.ndarray
        Right-handed standard-orientation rotation matrix :math:`\mathbf{Q} \in SO(3)`
        whose rows are the standard ``x, y, z`` unit vectors, shape ``(3, 3)``. Standard
        coordinates are :math:`\mathbf{r}_{\mathrm{std}} = \mathbf{Q}(\mathbf{r} - \mathbf{c})`.
    """
    del basis, verbose
    pg = _pg_find_raw(atoms, tol=tol, unit=unit)
    gpname = pg.name.decode("utf-8", errors="replace").strip() or "C1"
    orig = np.array([pg.ctr[0], pg.ctr[1], pg.ctr[2]], dtype=np.float64)
    axes = np.array([pg.rot[i] for i in range(9)], dtype=np.float64).reshape(3, 3)
    return gpname, orig, axes


def subgroup(gpname: str, axes: np.ndarray) -> tuple[str, np.ndarray]:
    """Map a molecular point group to its largest Abelian subgroup (:math:`D_{2h}` or subgroup).

    Parameters
    ----------
    gpname : str
        Full Schoenflies point-group symbol (e.g. ``"SO3"``, ``"Dooh"``, ``"Td"``, ``"C3v"``).
    axes : numpy.ndarray
        Standard-orientation axes matrix of shape ``(3, 3)``.

    Returns
    -------
    abel : str
        Largest Abelian subgroup symbol in ``{"D2h", "D2", "C2v", "C2h", "C2", "Cs", "Ci", "C1"}``.
    abel_axes : numpy.ndarray
        Orientation axes of shape ``(3, 3)`` for the Abelian subgroup.
    """
    ax = np.asarray(axes, dtype=np.float64).reshape(3, 3).copy()
    g = gpname.strip()
    if g in ("SO3", "Dooh", "Oh", "Ih", "Th", "D2h", "D4h", "D6h", "D8h"):
        return "D2h", ax
    if g in ("Coov", "C2v", "C4v", "C6v", "C8v", "Td", "D2d", "D4d", "D6d"):
        return "C2v", ax
    if g in ("O", "I", "T", "D2", "D4", "D6", "D8"):
        return "D2", ax
    if g in ("C2h", "C4h", "C6h", "C8h", "D3d", "D5d"):
        return "C2h", ax
    if g in ("D3h", "D5h", "D7h"):
        return "C2v", ax
    if g in ("C3v", "C5v", "C7v", "C3h", "C5h", "Cs"):
        return "Cs", ax
    if g in ("C2", "C4", "C6", "C8", "D3", "D5", "D7", "S4", "S8"):
        return "C2", ax
    if g in ("Ci", "S6", "S10"):
        return "Ci", ax
    return "C1", ax


def shift_atom(atoms: list[tuple[str, Any]], orig: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """Translate atomic coordinates by subtracting ``orig``.

    Parameters
    ----------
    atoms : list of tuple
        Sequence of ``(symbol, coord)`` tuples in consistent length units.
    orig : numpy.ndarray
        Origin vector of shape ``(3,)`` to subtract from each coordinate.

    Returns
    -------
    list of tuple
        Shifted ``(symbol, coord - orig)`` atom list.
    """
    o = np.asarray(orig, dtype=np.float64).reshape(3)
    return [(sym, np.asarray(xyz, dtype=np.float64).reshape(3) - o) for sym, xyz in atoms]


def rot_atom(atoms: list[tuple[str, Any]], axes: np.ndarray) -> list[tuple[str, np.ndarray]]:
    r"""Rotate atomic coordinates into the frame defined by rows of ``axes``.

    Parameters
    ----------
    atoms : list of tuple
        Sequence of ``(symbol, coord)`` tuples.
    axes : numpy.ndarray
        Rotation matrix :math:`\mathbf{Q}` of shape ``(3, 3)`` whose rows are the target axes.

    Returns
    -------
    list of tuple
        Rotated ``(symbol, Q @ coord)`` atom list.
    """
    q = np.asarray(axes, dtype=np.float64).reshape(3, 3)
    return [(sym, q @ np.asarray(xyz, dtype=np.float64).reshape(3)) for sym, xyz in atoms]


def same_mol(
    atoms1: Mole | Any,
    atoms2: Mole | Any,
    *,
    tol: float = 2e-4,
    unit: str = "Angstrom",
) -> bool:
    """Check whether two molecular geometries coincide up to atom permutation within ``tol`` bohr.

    Parameters
    ----------
    atoms1 : Mole or sequence or str
        First molecular geometry.
    atoms2 : Mole or sequence or str
        Second molecular geometry.
    tol : float, optional
        Coordinate coincidence threshold in bohr. Defaults to ``2e-4`` bohr.
    unit : str, optional
        Coordinate unit for raw atom specifications. Defaults to ``"Angstrom"``.

    Returns
    -------
    bool
        ``True`` if both geometries have identical atomic numbers and matching coordinates.
    """
    z1, c1, _ = _extract_z_xyz(atoms1, unit=unit)
    z2, c2, _ = _extract_z_xyz(atoms2, unit=unit)
    if z1.shape != z2.shape:
        return False
    used = np.zeros(z2.shape[0], dtype=bool)
    tol2 = float(tol) * float(tol)
    for i in range(z1.shape[0]):
        diff = c2 - c1[i]
        d2 = np.einsum("ij,ij->i", diff, diff)
        mask = (z2 == z1[i]) & (~used)
        if not np.any(mask):
            return False
        cand = np.where(mask)[0]
        best = cand[int(np.argmin(d2[cand]))]
        if float(d2[best]) > tol2:
            return False
        used[best] = True
    return True


def _build_soao_info(
    mol: Mole,
    s: np.ndarray | None = None,
    tol: float = 2e-4,
) -> tuple[str, list[str], list[np.ndarray]]:
    mol._ensure_built()
    tbl = _build_cint_tables(mol)
    ovlp = np.ascontiguousarray(s if s is not None else eval_intor(mol, "int1e_ovlp"), dtype=np.float64)
    lib = require_lib_gdft()
    z_arr = np.ascontiguousarray(mol._z, dtype=np.int32)
    xyz_arr = np.ascontiguousarray(mol._xyz_bohr, dtype=np.float64)
    pg = ffi.gdft_pg()
    lib.gdft_pg_find(
        int(mol.natm),
        z_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        xyz_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        tbl.bl,
        float(tol),
        ctypes.byref(pg),
    )
    abel_name = pg.abel.decode("utf-8", errors="replace").strip() or "C1"
    name_buf = ((ctypes.c_char * 4) * 8)()
    chi_buf = ((ctypes.c_int * 8) * 8)()
    nirr_pg = int(lib.gdft_pg_irreps(ctypes.byref(pg), name_buf, chi_buf))
    irrep_names = [bytes(name_buf[i]).split(b"\0", 1)[0].decode("utf-8", errors="replace") for i in range(nirr_pg)]

    so = ffi.gdft_soao()
    rc = lib.gdft_pg_soao_build(
        int(mol.natm),
        z_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        xyz_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        int(tbl.nbas),
        tbl.bas.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        tbl.ao_offs.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        int(tbl.nao),
        1 if tbl.use_cart else 0,
        ovlp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        tbl.bl,
        float(tol),
        ctypes.byref(so),
    )
    if rc != 0 or not so.U_so:
        return "C1", ["A"], [np.eye(tbl.nao, dtype=np.float64)]
    try:
        u_so = np.ctypeslib.as_array(so.U_so, shape=(tbl.nao, tbl.nao)).copy()
        nirr = int(so.nirr)
        blocks: list[np.ndarray] = []
        names: list[str] = []
        for ir in range(nirr):
            n_ir = int(so.blk_n[ir])
            off_ir = int(so.blk_off[ir])
            if n_ir > 0:
                blocks.append(u_so[:, off_ir : off_ir + n_ir])
                names.append(irrep_names[ir] if ir < len(irrep_names) else f"Irrep{ir}")
        return abel_name, names, blocks
    finally:
        lib.gdft_pg_soao_free(ctypes.byref(so))


def symm_orb(
    mol: Mole,
    *,
    s: np.ndarray | None = None,
    tol: float = 2e-4,
) -> tuple[list[np.ndarray], list[str]]:
    r"""Build symmetry-adapted atomic orbital (SALC/SOAO) blocks via C11 ``gdft_pg_soao_build``.

    Works in arbitrary 3D molecular orientations for both spherical and Cartesian basis sets.

    Parameters
    ----------
    mol : Mole
        Built molecular object.
    s : numpy.ndarray, optional
        AO overlap matrix :math:`\mathbf{S}` of shape ``(nao, nao)``. Computed if omitted.
    tol : float, optional
        Atomic coincidence tolerance in bohr. Defaults to ``2e-4`` bohr.

    Returns
    -------
    blocks : list of numpy.ndarray
        List of SOAO transformation matrices :math:`\mathbf{B}_r` of shape ``(nao, n_r)``,
        one per populated Abelian irrep.
    irrep_names : list of str
        Canonical Abelian irrep label for each block in ``blocks``.
    """
    _, names, blocks = _build_soao_info(mol, s=s, tol=tol)
    return blocks, names


def symm_adapted_basis(
    mol: Mole,
    gpname: str | None = None,
    orig: np.ndarray | None = None,
    coordinates: np.ndarray | None = None,
    *,
    s: np.ndarray | None = None,
    tol: float = 2e-4,
) -> tuple[list[np.ndarray], list[int]]:
    r"""Build symmetry-adapted AO basis blocks and XOR irrep IDs matching ``pyscf.symm.symm_adapted_basis``.

    Parameters
    ----------
    mol : Mole
        Built molecular object.
    gpname : str, optional
        Unused compatibility parameter (detected directly by C11 ``gdft_pg_find``).
    orig : numpy.ndarray, optional
        Unused compatibility parameter (charge center computed by C11 ``gdft_pg_find``).
    coordinates : numpy.ndarray, optional
        Unused compatibility parameter (standard axes computed by C11 ``gdft_pg_find``).
    s : numpy.ndarray, optional
        AO overlap matrix of shape ``(nao, nao)``. Computed if omitted.
    tol : float, optional
        Atomic coincidence tolerance in bohr. Defaults to ``2e-4`` bohr.

    Returns
    -------
    blocks : list of numpy.ndarray
        SOAO basis blocks :math:`\mathbf{B}_r` of shape ``(nao, n_r)``.
    irrep_ids : list of int
        Abelian XOR integer irrep IDs from ``param.IRREP_ID_TABLE``.
    """
    del gpname, orig, coordinates
    abel_name, names, blocks = _build_soao_info(mol, s=s, tol=tol)
    tbl = param.IRREP_ID_TABLE.get(abel_name, param.IRREP_ID_TABLE["C1"])
    irrep_ids = [int(tbl.get(nm, idx)) for idx, nm in enumerate(names)]
    return blocks, irrep_ids


def label_orb_symm(
    mol: Mole,
    irrep_name: list[str] | list[int] | None,
    symm_orb: list[np.ndarray] | None,
    mo: np.ndarray,
    s: np.ndarray | None = None,
    check: bool = True,
    tol: float = 1e-5,
) -> list[Any]:
    r"""Assign Abelian point-group irrep labels to molecular orbitals via exact :math:`\mathbf{S}`-metric projection.

    For each orbital :math:`\mathbf{c}` and irrep block :math:`\mathbf{B}_r`, the projection weight
    is :math:`w_r(\mathbf{c}) = (\mathbf{B}_r^T \mathbf{S} \mathbf{c})^T (\mathbf{B}_r^T \mathbf{S} \mathbf{B}_r)^{-1} (\mathbf{B}_r^T \mathbf{S} \mathbf{c})`.

    Parameters
    ----------
    mol : Mole
        Built molecular object.
    irrep_name : list of str or int, optional
        Irrep labels or IDs corresponding to ``symm_orb``. Built via C11 if omitted.
    symm_orb : list of numpy.ndarray, optional
        List of SOAO basis blocks of shape ``(nao, n_r)``. Built via C11 if omitted.
    mo : numpy.ndarray
        Molecular orbital coefficient matrix of shape ``(nao, nmo)``.
    s : numpy.ndarray, optional
        AO overlap matrix of shape ``(nao, nao)``. Computed if omitted.
    check : bool, optional
        If ``True``, verify that each orbital's dominant irrep fraction exceeds ``1 - tol``.
        Defaults to ``True``.
    tol : float, optional
        Maximum allowed irrep mixing tolerance when ``check=True``. Defaults to ``1e-5``.

    Returns
    -------
    list of str or int
        Assigned irrep label (or ID) for each column of ``mo``.
    """
    mo_arr = np.asarray(mo, dtype=np.float64)
    if mo_arr.ndim != 2:
        raise GDFTValidationError("mo must be a 2D array (nao, nmo)", code=ffi.GDFT_ERR_PARAM, field="mo")
    ovlp = np.asarray(s, dtype=np.float64) if s is not None else eval_intor(mol, "int1e_ovlp")
    if irrep_name is None or symm_orb is None:
        _, names, blocks = _build_soao_info(mol, s=ovlp)
    else:
        names = list(irrep_name)
        blocks = [np.asarray(b, dtype=np.float64) for b in symm_orb]
    nao, nmo = int(mo_arr.shape[0]), int(mo_arr.shape[1])
    if nmo == 0:
        return []
    nirr = len(blocks)
    blk_off = np.zeros(nirr + 1, dtype=np.int64)
    for r, blk in enumerate(blocks):
        blk_off[r + 1] = blk_off[r] + int(blk.shape[1])
    soao_blk = (
        np.ascontiguousarray(np.hstack(blocks), dtype=np.float64)
        if blk_off[-1] > 0
        else np.zeros((nao, 0), dtype=np.float64)
    )
    ovlp_c = np.ascontiguousarray(ovlp, dtype=np.float64)
    mo_c = np.ascontiguousarray(mo_arr, dtype=np.float64)
    best_idx = np.zeros(nmo, dtype=np.int32)
    fracs = np.zeros(nmo, dtype=np.float64)
    dbl_p = ctypes.POINTER(ctypes.c_double)
    rc = int(
        require_lib_gdft().gdft_pg_label_mo(
            _default_blas_ptr(),
            nao,
            nmo,
            nirr,
            blk_off.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            soao_blk.ctypes.data_as(dbl_p),
            ovlp_c.ctypes.data_as(dbl_p),
            mo_c.ctypes.data_as(dbl_p),
            best_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            fracs.ctypes.data_as(dbl_p),
        )
    )
    if rc != 0:
        raise GDFTError(f"gdft_pg_label_mo failed (rc={rc})", code=ffi.GDFT_ERR_RUNTIME)
    if check:
        min_frac = float(np.min(fracs)) if fracs.size else 1.0
        if 1.0 - min_frac > float(tol):
            raise GDFTValidationError(
                f"Orbital breaks Abelian symmetry (max irrep purity={min_frac:.6g}, tol={tol:.2e})",
                code=ffi.GDFT_ERR_PARAM,
                field="mo",
            )
    return [names[int(idx)] for idx in best_idx]


def symmetrize_orb(
    mol: Mole,
    mo: np.ndarray,
    orbsym: list[str] | None = None,
    s: np.ndarray | None = None,
    check: bool = False,
    *,
    orb_sym: list[str] | None = None,
    tol: float = 2e-4,
) -> np.ndarray:
    r"""Project molecular orbitals onto their dominant Abelian irrep subspaces via C11 ``gdft_pg_soao_build``.

    Parameters
    ----------
    mol : Mole
        Built molecular object.
    mo : numpy.ndarray
        Molecular orbital coefficient matrix of shape ``(nao, nmo)``.
    orb_sym : list of str, optional
        Target irrep label per orbital. Inferred from dominant weight if omitted.
    s : numpy.ndarray, optional
        AO overlap matrix of shape ``(nao, nao)``. Computed if omitted.
    check : bool, optional
        Unused compatibility parameter matching ``pyscf.symm.symmetrize_orb``.
    tol : float, optional
        Atomic coincidence tolerance in bohr. Defaults to ``2e-4`` bohr.

    Returns
    -------
    numpy.ndarray
        Symmetry-projected, :math:`\mathbf{S}`-normalized orbital matrix of shape ``(nao, nmo)``.
    """
    del check
    mo_arr = np.asarray(mo, dtype=np.float64)
    ovlp = np.asarray(s, dtype=np.float64) if s is not None else eval_intor(mol, "int1e_ovlp")
    _, names, blocks = _build_soao_info(mol, s=ovlp, tol=tol)
    target_sym = orbsym if orbsym is not None else orb_sym
    labels = target_sym if target_sym is not None else label_orb_symm(mol, names, blocks, mo_arr, s=ovlp, check=False)
    nao, nmo = int(mo_arr.shape[0]), int(mo_arr.shape[1])
    if nmo == 0:
        return mo_arr.copy()
    nirr = len(blocks)
    blk_off = np.zeros(nirr + 1, dtype=np.int64)
    for r, blk in enumerate(blocks):
        blk_off[r + 1] = blk_off[r] + int(blk.shape[1])
    soao_blk = (
        np.ascontiguousarray(np.hstack(blocks), dtype=np.float64)
        if blk_off[-1] > 0
        else np.zeros((nao, 0), dtype=np.float64)
    )
    name_to_idx = {name: i for i, name in enumerate(names)}
    irrep_idx = np.array([name_to_idx.get(lbl, -1) for lbl in labels], dtype=np.int32)
    ovlp_c = np.ascontiguousarray(ovlp, dtype=np.float64)
    mo_c = np.ascontiguousarray(mo_arr, dtype=np.float64)
    out = np.empty((nao, nmo), dtype=np.float64)
    dbl_p = ctypes.POINTER(ctypes.c_double)
    rc = int(
        require_lib_gdft().gdft_pg_symmetrize_mo(
            _default_blas_ptr(),
            nao,
            nmo,
            nirr,
            blk_off.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            soao_blk.ctypes.data_as(dbl_p),
            ovlp_c.ctypes.data_as(dbl_p),
            mo_c.ctypes.data_as(dbl_p),
            irrep_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            out.ctypes.data_as(dbl_p),
        )
    )
    if rc != 0:
        raise GDFTError(f"gdft_pg_symmetrize_mo failed (rc={rc})", code=ffi.GDFT_ERR_RUNTIME)
    return out


def symmetrize_space(
    mol: Mole,
    mo: np.ndarray,
    s: np.ndarray | None = None,
    check: bool = True,
    tol: float = 1e-9,
    clean: bool = False,
) -> np.ndarray:
    r"""Symmetrize an orbital space ``mo`` into symmetry-adapted irreps via C11 ``gdft_pg_soao_build``."""
    mo_arr = np.asarray(mo, dtype=np.float64)
    if mo_arr.ndim != 2:
        raise GDFTValidationError("mo must be a 2D array (nao, nmo)", code=ffi.GDFT_ERR_PARAM, field="mo")
    ovlp = np.ascontiguousarray(s if s is not None else eval_intor(mol, "int1e_ovlp"), dtype=np.float64)
    nao, nmo = int(mo_arr.shape[0]), int(mo_arr.shape[1])
    if nmo == 0:
        return mo_arr.copy()
    _, _, blocks = _build_soao_info(mol, s=ovlp)
    nirr = len(blocks)
    blk_off = np.zeros(nirr + 1, dtype=np.int64)
    for r, blk in enumerate(blocks):
        blk_off[r + 1] = blk_off[r] + int(blk.shape[1])
    soao_blk = (
        np.ascontiguousarray(np.hstack(blocks), dtype=np.float64)
        if blk_off[-1] > 0
        else np.zeros((nao, 0), dtype=np.float64)
    )
    mo_c = np.ascontiguousarray(mo_arr, dtype=np.float64)
    out = np.empty((nao, nmo), dtype=np.float64)
    nmo_out = ctypes.c_int64(0)
    dbl_p = ctypes.POINTER(ctypes.c_double)
    rc = int(
        require_lib_gdft().gdft_pg_symmetrize_space(
            _default_blas_ptr(),
            nao,
            nmo,
            nirr,
            blk_off.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            soao_blk.ctypes.data_as(dbl_p),
            ovlp.ctypes.data_as(dbl_p),
            mo_c.ctypes.data_as(dbl_p),
            int(bool(check)),
            float(tol),
            int(bool(clean)),
            out.ctypes.data_as(dbl_p),
            ctypes.byref(nmo_out),
        )
    )
    if rc == -2:
        raise GDFTError(
            f"symmetrize_space produced {int(nmo_out.value)} orbitals, expected {nmo}",
            code=ffi.GDFT_ERR_RUNTIME,
        )
    if rc != 0:
        raise GDFTError(f"gdft_pg_symmetrize_space failed (rc={rc})", code=ffi.GDFT_ERR_RUNTIME)
    return out


geom = SimpleNamespace(
    detect_symm=detect_symm,
    subgroup=subgroup,
    shift_atom=shift_atom,
    rot_atom=rot_atom,
    same_mol=same_mol,
)

__all__ = [
    "detect_symm",
    "geom",
    "label_orb_symm",
    "param",
    "rot_atom",
    "same_mol",
    "shift_atom",
    "subgroup",
    "symm_adapted_basis",
    "symm_orb",
    "symmetrize_orb",
    "symmetrize_space",
]
