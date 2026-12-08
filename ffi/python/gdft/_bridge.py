"""Internal ctypes marshalling helpers between Python objects and libgdft C structs."""

from __future__ import annotations

import ctypes
from typing import Any

import numpy as np

from . import _ffi as ffi
from . import units as _units
from .errors import GDFTError

BOHR_PER_ANG = _units.BOHR_PER_ANG
ANG_PER_BOHR = _units.BOHR
HARTREE_TO_EV = _units.HARTREE_EV
DEBYE_PER_AU = _units.AU_DEBYE
CM_PER_HARTREE = _units.HARTREE_CM

ELEMENTS: tuple[str, ...] = (
    "",
    "H",
    "He",
    "Li",
    "Be",
    "B",
    "C",
    "N",
    "O",
    "F",
    "Ne",
    "Na",
    "Mg",
    "Al",
    "Si",
    "P",
    "S",
    "Cl",
    "Ar",
    "K",
    "Ca",
    "Sc",
    "Ti",
    "V",
    "Cr",
    "Mn",
    "Fe",
    "Co",
    "Ni",
    "Cu",
    "Zn",
    "Ga",
    "Ge",
    "As",
    "Se",
    "Br",
    "Kr",
    "Rb",
    "Sr",
    "Y",
    "Zr",
    "Nb",
    "Mo",
    "Tc",
    "Ru",
    "Rh",
    "Pd",
    "Ag",
    "Cd",
    "In",
    "Sn",
    "Sb",
    "Te",
    "I",
    "Xe",
    "Cs",
    "Ba",
    "La",
    "Ce",
    "Pr",
    "Nd",
    "Pm",
    "Sm",
    "Eu",
    "Gd",
    "Tb",
    "Dy",
    "Ho",
    "Er",
    "Tm",
    "Yb",
    "Lu",
    "Hf",
    "Ta",
    "W",
    "Re",
    "Os",
    "Ir",
    "Pt",
    "Au",
    "Hg",
    "Tl",
    "Pb",
    "Bi",
    "Po",
    "At",
    "Rn",
    "Fr",
    "Ra",
    "Ac",
    "Th",
    "Pa",
    "U",
    "Np",
    "Pu",
    "Am",
    "Cm",
    "Bk",
    "Cf",
    "Es",
    "Fm",
    "Md",
    "No",
    "Lr",
    "Rf",
    "Db",
    "Sg",
    "Bh",
    "Hs",
    "Mt",
    "Ds",
    "Rg",
    "Cn",
    "Nh",
    "Fl",
    "Mc",
    "Lv",
    "Ts",
    "Og",
)

SYMBOL_TO_Z: dict[str, int] = {sym.lower(): z for z, sym in enumerate(ELEMENTS) if z > 0}

STANDARD_MASSES: tuple[float, ...] = (
    0.0,
    1.007825032,
    4.002603254,
    7.016003437,
    9.01218307,
    11.00930536,
    12.0,
    14.003074004,
    15.994914620,
    18.998403163,
    19.992440176,
    22.989769282,
    23.985041697,
    26.98153853,
    27.976926535,
    30.973761998,
    31.972071174,
    34.968852682,
    39.962383124,
    38.963706486,
    39.962590863,
    44.95590828,
    47.94794198,
    50.94395704,
    51.94050623,
    54.93804391,
    55.93493633,
    58.93319429,
    57.93534241,
    62.92959772,
    63.92914201,
    68.9255735,
    73.92117776,
    74.92159457,
    79.9165218,
    78.9183376,
    83.91149773,
)


def require_lib_gdft() -> Any:
    """Return the loaded ``libgdft`` ctypes library handle, raising ``GDFTError`` if unavailable."""
    if ffi.LIB_GDFT is None:
        raise GDFTError("libgdft shared library not found in build/")
    return ffi.LIB_GDFT


def require_lib_g16() -> Any:
    """Return the loaded ``libgdft_g16`` ctypes library handle, raising ``GDFTError`` if unavailable."""
    if ffi.LIB_G16 is None:
        raise GDFTError("libgdft_g16 shared library not found in build/")
    return ffi.LIB_G16


def copy_double_ptr(ptr: Any, shape: tuple[int, ...]) -> np.ndarray | None:
    """Copy a C ``double *`` buffer of ``shape`` into a new ``float64`` NumPy array, or ``None`` if null."""
    if not ptr:
        return None
    size = 1
    for d in shape:
        size *= d
    if size <= 0:
        return np.empty(shape, dtype=np.float64)
    arr = np.ctypeslib.as_array(ptr, shape=(size,))
    return arr.reshape(shape).copy()


def copy_int_ptr(ptr: Any, shape: tuple[int, ...]) -> np.ndarray | None:
    """Copy a C ``int *`` buffer of ``shape`` into a new ``int32`` NumPy array, or ``None`` if null."""
    if not ptr:
        return None
    size = 1
    for d in shape:
        size *= d
    if size <= 0:
        return np.empty(shape, dtype=np.int32)
    arr = np.ctypeslib.as_array(ptr, shape=(size,))
    return arr.reshape(shape).copy()


def c_str(val: str | None) -> bytes | None:
    """Encode an optional Python string as UTF-8 ``bytes`` for C FFI calls, or return ``None``."""
    if val is None:
        return None
    return val.encode("utf-8")


def ptr_double(arr: np.ndarray | None) -> Any:
    """Return a ``ctypes.POINTER(c_double)`` view of a contiguous ``float64`` array, or ``None``."""
    if arr is None:
        return None
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def ptr_int(arr: np.ndarray | None) -> Any:
    """Return a ``ctypes.POINTER(c_int)`` view of a contiguous ``int32`` array, or ``None``."""
    if arr is None:
        return None
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
