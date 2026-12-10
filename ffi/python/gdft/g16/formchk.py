"""Pure-Python Gaussian formatted checkpoint (`.chk` to `.fchk`) converter and CLI."""

from __future__ import annotations

import argparse
import ctypes
import os
import pathlib as P
import sys

from .. import _ffi as ffi
from .._bridge import require_lib_gdft
from ..errors import GDFTError


def convert(chk_path: str | os.PathLike[str], fchk_path: str | os.PathLike[str] | None = None) -> P.Path:
    """Convert a binary ``libgdft`` checkpoint (``.chk``) file into a Gaussian ``.fchk`` file.

    Args:
        chk_path: Input binary checkpoint path.
        fchk_path: Optional destination ``.fchk`` path (defaults to replacing suffix with ``.fchk``).

    Returns:
        Path to the written ``.fchk`` file.
    """
    src = P.Path(chk_path)
    dst = P.Path(fchk_path) if fchk_path is not None else src.with_suffix(".fchk")
    lib = require_lib_gdft()
    ck = ffi.gdft_ckpt()
    try:
        rc = lib.gdft_ckpt_load(ctypes.byref(ck), os.fsencode(src))
        if rc != 0:
            msg = (
                lib.gdft_ckpt_strerror(rc).decode("utf-8", "replace")
                if hasattr(lib, "gdft_ckpt_strerror")
                else f"rc={rc}"
            )
            raise GDFTError(f"formchk failed to load '{src}': {msg}", code=ffi.GDFT_ERR_RUNTIME)
        rc = lib.gdft_fchk_save(ctypes.byref(ck), os.fsencode(dst))
        if rc != 0:
            msg = (
                lib.gdft_ckpt_strerror(rc).decode("utf-8", "replace")
                if hasattr(lib, "gdft_ckpt_strerror")
                else f"rc={rc}"
            )
            raise GDFTError(f"formchk failed to write '{dst}': {msg}", code=ffi.GDFT_ERR_RUNTIME)
    finally:
        lib.gdft_ckpt_free(ctypes.byref(ck))
    return dst


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point for ``formchk`` (``formchk job.chk [job.fchk]``)."""
    ap = argparse.ArgumentParser(prog="formchk", description="Convert a gdft .chk file to Gaussian .fchk format.")
    ap.add_argument("chk", help="Input .chk file")
    ap.add_argument("fchk", nargs="?", default=None, help="Optional output .fchk file")
    args = ap.parse_args(argv)
    try:
        out = convert(args.chk, args.fchk)
    except (GDFTError, OSError) as exc:
        sys.stderr.write(f"formchk: {exc}\n")
        return 1
    sys.stdout.write(f"Read checkpoint file {args.chk}\nWrite formatted file {out}\n")
    return 0


__all__ = ["convert", "main"]
