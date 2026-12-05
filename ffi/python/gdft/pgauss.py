"""Compiled C11 Gaussian log, formatted checkpoint, cube, gjf, route, and symmetry parsers backed by libgdft."""

from __future__ import annotations

import contextlib
import json
import os
from typing import Any

from . import _ffi as ffi

__all__ = [
    "parse_cube",
    "parse_fchk",
    "parse_gjf",
    "parse_log",
    "parse_route",
    "parse_sdf",
    "parse_symmetry",
    "read_cube",
    "read_fchk",
    "read_gjf",
    "read_log",
    "read_sdf",
    "symmetry",
]


@contextlib.contextmanager
def _arena():
    """Allocate a pgauss arena and release it on exit."""
    arena = ffi.LIB_GDFT.pg_arena_new()
    try:
        yield arena
    finally:
        ffi.LIB_GDFT.pg_arena_free(arena)


def _to_python(arena: Any, value: Any, source: Any) -> Any:
    """Decode a pg_val tree into plain JSON-serializable Python objects."""
    if not value:
        raise ValueError(f"pgauss cannot read {source}")
    raw = ffi.LIB_GDFT.pg_json(arena, value, None)
    if not raw:
        raise ValueError(f"pgauss failed to serialize {source}")
    return json.loads(raw.decode("utf-8", "replace"))


def _encode_path(path: str | os.PathLike[str]) -> bytes:
    return os.fsencode(path)


def parse_log(text: str) -> dict[str, Any]:
    """Parse Gaussian log text held in memory into a structured dict."""
    raw = text.encode("utf-8")
    with _arena() as arena:
        val = ffi.LIB_GDFT.pg_parse_log(arena, raw, len(raw), None, None)
        return _to_python(arena, val, "the log text")


def read_log(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read and parse a Gaussian log file into a structured dict."""
    with _arena() as arena:
        val = ffi.LIB_GDFT.pg_read_log(arena, _encode_path(path), None)
        return _to_python(arena, val, path)


def parse_fchk(text: str) -> dict[str, Any]:
    """Parse Gaussian formatted checkpoint (.fchk) text held in memory."""
    raw = text.encode("utf-8")
    with _arena() as arena:
        fchk = ffi.LIB_GDFT.pg_fchk_parse(arena, raw, len(raw))
        val = ffi.LIB_GDFT.pg_fchk_value(arena, fchk) if fchk else None
        return _to_python(arena, val, "the fchk text")


def read_fchk(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read and parse a Gaussian formatted checkpoint (.fchk) file."""
    with _arena() as arena:
        fchk = ffi.LIB_GDFT.pg_fchk_read(arena, _encode_path(path))
        val = ffi.LIB_GDFT.pg_fchk_value(arena, fchk) if fchk else None
        return _to_python(arena, val, path)


def parse_cube(text: str) -> dict[str, Any]:
    """Parse Gaussian cube file text held in memory (header and statistics)."""
    raw = text.encode("utf-8")
    with _arena() as arena:
        cube = ffi.LIB_GDFT.pg_cube_parse(arena, raw, len(raw))
        val = ffi.LIB_GDFT.pg_cube_value(arena, cube) if cube else None
        return _to_python(arena, val, "the cube text")


def read_cube(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read and parse a Gaussian cube file (header and statistics)."""
    with _arena() as arena:
        cube = ffi.LIB_GDFT.pg_cube_read(arena, _encode_path(path))
        val = ffi.LIB_GDFT.pg_cube_value(arena, cube) if cube else None
        return _to_python(arena, val, path)


def parse_gjf(text: str) -> dict[str, Any]:
    """Parse Gaussian input (.gjf) text held in memory into linked jobs."""
    raw = text.encode("utf-8")
    with _arena() as arena:
        val = ffi.LIB_GDFT.pg_parse_gjf(arena, raw, len(raw))
        jobs = _to_python(arena, val, "the gjf text")
        return {"jobs": jobs}


def read_gjf(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read and parse a Gaussian input (.gjf) file into linked jobs."""
    with _arena() as arena:
        val = ffi.LIB_GDFT.pg_read_gjf(arena, _encode_path(path))
        jobs = _to_python(arena, val, path)
        return {"jobs": jobs}


def parse_route(route: str) -> dict[str, Any]:
    """Parse a Gaussian route line into keywords, request flags, and sections."""
    raw = route.encode("utf-8")
    with _arena() as arena:
        req_val = ffi.LIB_GDFT.pg_request(arena, raw)
        kw_val = ffi.LIB_GDFT.pg_route_keywords(arena, raw)
        sec_val = ffi.LIB_GDFT.pg_route_sections(arena, raw)
        req = _to_python(arena, req_val, "the route")
        req["keywords"] = _to_python(arena, kw_val, "the route keywords")
        req["sections"] = _to_python(arena, sec_val, "the route sections")
        return req


def parse_sdf(text: str) -> list[dict[str, Any]]:
    """Parse SDF or Molfile text held in memory."""
    raw = text.encode("utf-8")
    with _arena() as arena:
        val = ffi.LIB_GDFT.pg_parse_sdf(arena, raw, len(raw))
        return _to_python(arena, val, "the sdf text")


def read_sdf(path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """Read and parse an SDF or Molfile."""
    with _arena() as arena:
        val = ffi.LIB_GDFT.pg_read_sdf(arena, _encode_path(path))
        return _to_python(arena, val, path)


def parse_symmetry(fchk_text: str, tolerance: float = 0.0) -> dict[str, Any]:
    """Compute point group and orbital symmetry from formatted checkpoint text."""
    raw = fchk_text.encode("utf-8")
    with _arena() as arena:
        fchk = ffi.LIB_GDFT.pg_fchk_parse(arena, raw, len(raw))
        val = ffi.LIB_GDFT.pg_symmetry_value(arena, fchk, float(tolerance)) if fchk else None
        return _to_python(arena, val, "the fchk text")


def symmetry(path: str | os.PathLike[str], tolerance: float = 0.0) -> dict[str, Any]:
    """Compute point group and orbital symmetry from a formatted checkpoint file."""
    with _arena() as arena:
        fchk = ffi.LIB_GDFT.pg_fchk_read(arena, _encode_path(path))
        val = ffi.LIB_GDFT.pg_symmetry_value(arena, fchk, float(tolerance)) if fchk else None
        return _to_python(arena, val, path)
