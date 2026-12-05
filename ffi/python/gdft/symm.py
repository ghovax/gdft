"""Point-group symmetry detection and SOAO orbital symmetry mirroring pyscf.symm (C11 gdft_pg_*)."""

from __future__ import annotations

import ctypes
from types import SimpleNamespace
from typing import Any

import numpy as np

from . import _ffi as ffi
from ._bridge import require_lib_gdft
from ._intor import _build_cint_tables, eval_intor, get_blas_ptr
from .errors import GDFTError, GDFTValidationError
from .gto import Mole

param = SimpleNamespace(
    IRREP_ID_TABLE={
        "C1": {"A": 0},
        "Ci": {"Ag": 0, "Au": 1},
        "Cs": {"A'": 0, "A''": 1},
        "C2": {"A": 0, "B": 1},
        "C2h": {"Ag": 0, "Bg": 1, "Au": 2, "Bu": 3},
        "C2v": {"A1": 0, "A2": 1, "B1": 2, "B2": 3},
        "D2": {"A": 0, "B1": 1, "B2": 2, "B3": 3},
        "D2h": {"Ag": 0, "B1g": 1, "B2g": 2, "B3g": 3, "Au": 4, "B1u": 5, "B2u": 6, "B3u": 7},
    },
    DOOH_IRREP_ID_TABLE={"A1g": 0, "A1u": 5, "E1gx": 2, "E1gy": 3, "E1ux": 6, "E1uy": 7},
    COOV_IRREP_ID_TABLE={"A1": 0, "A2": 1, "E1x": 2, "E1y": 3},
)


def detect_symm(
    atoms: Mole | Any,
    basis: Any = None,
    *,
    tol: float = 2e-4,
    verbose: int | None = None,
) -> tuple[str, np.ndarray, np.ndarray]:
    """Detect molecular point group via compiled C11 gdft_pg_find, returning (gpname, orig, axes)."""
    del basis, verbose
    if isinstance(atoms, Mole):
        mol = atoms
        mol._ensure_built()
    else:
        mol = Mole(atom=atoms, basis="sto-3g").build()

    lib = require_lib_gdft()
    bl = get_blas_ptr(mol)
    z_arr = np.ascontiguousarray(mol._z, dtype=np.int32)
    xyz_arr = np.ascontiguousarray(mol._xyz_bohr, dtype=np.float64)
    pg = ffi.gdft_pg()
    rc = lib.gdft_pg_find(
        int(mol.natm),
        z_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        xyz_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        bl,
        float(tol),
        ctypes.byref(pg),
    )
    if rc != 0:
        raise GDFTError(f"gdft_pg_find failed (rc={rc})", code=ffi.GDFT_ERR_RUNTIME)
    gpname = pg.name.decode("utf-8", errors="replace").strip() or "C1"
    orig = np.array([pg.ctr[0], pg.ctr[1], pg.ctr[2]], dtype=np.float64)
    axes = np.array([pg.rot[i] for i in range(9)], dtype=np.float64).reshape(3, 3)
    return gpname, orig, axes


def _build_soao_info(mol: Mole, s: np.ndarray | None = None, tol: float = 2e-4) -> tuple[list[str], list[np.ndarray]]:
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
    name_buf = ((ctypes.c_char * 4) * 8)()
    chi_buf = ((ctypes.c_int * 8) * 8)()
    nirr_pg = int(lib.gdft_pg_irreps(ctypes.byref(pg), name_buf, chi_buf))
    irrep_names = [bytes(name_buf[i]).split(b"\x00", 1)[0].decode("utf-8", errors="replace") for i in range(nirr_pg)]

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
        return ["A"], [np.eye(tbl.nao, dtype=np.float64)]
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
        return names, blocks
    finally:
        lib.gdft_pg_soao_free(ctypes.byref(so))


def label_orb_symm(
    mol: Mole,
    irrep_name: list[str] | None,
    symm_orb: list[np.ndarray] | None,
    mo: np.ndarray,
    s: np.ndarray | None = None,
    check: bool = True,
    tol: float = 1e-5,
) -> list[str]:
    """Assign Abelian point-group irrep labels to molecular orbitals via C11 gdft_pg_soao_build."""
    del check, tol
    mo_arr = np.asarray(mo, dtype=np.float64)
    if mo_arr.ndim != 2:
        raise GDFTValidationError("mo must be a 2D array (nao, nmo)", code=ffi.GDFT_ERR_PARAM, field="mo")
    ovlp = np.asarray(s, dtype=np.float64) if s is not None else eval_intor(mol, "int1e_ovlp")
    if irrep_name is None or symm_orb is None:
        names, blocks = _build_soao_info(mol, s=ovlp)
    else:
        names, blocks = list(irrep_name), [np.asarray(b, dtype=np.float64) for b in symm_orb]
    s_mo = ovlp @ mo_arr
    # Compute overlap weights of each MO with each irrep block: (nirr, nmo)
    weights = np.stack([np.sum((blk.T @ s_mo) ** 2, axis=0) for blk in blocks], axis=0)
    best = np.argmax(weights, axis=0)
    return [names[int(i)] for i in best]


def symmetrize_orb(
    mol: Mole,
    mo: np.ndarray,
    orb_sym: list[str] | None = None,
    s: np.ndarray | None = None,
    check: bool = False,
) -> np.ndarray:
    """Project molecular orbitals onto their dominant Abelian irrep subspaces via C11 gdft_pg_soao_build."""
    del check
    mo_arr = np.asarray(mo, dtype=np.float64)
    ovlp = np.asarray(s, dtype=np.float64) if s is not None else eval_intor(mol, "int1e_ovlp")
    names, blocks = _build_soao_info(mol, s=ovlp)
    labels = orb_sym if orb_sym is not None else label_orb_symm(mol, names, blocks, mo_arr, s=ovlp)
    name_to_blk = dict(zip(names, blocks))
    out = np.zeros_like(mo_arr)
    for j, lbl in enumerate(labels):
        blk = name_to_blk.get(lbl)
        if blk is None:
            out[:, j] = mo_arr[:, j]
            continue
        # Metric-orthogonal projection onto span(blk)
        s_blk = blk.T @ ovlp @ blk
        coeff = np.linalg.solve(s_blk, blk.T @ ovlp @ mo_arr[:, j])
        v = blk @ coeff
        nrm = float(np.sqrt(max(v @ ovlp @ v, 1e-30)))
        out[:, j] = v / nrm
    return out


__all__ = ["detect_symm", "label_orb_symm", "param", "symmetrize_orb"]
