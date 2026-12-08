"""Python FFI wrapper around libgdft C11 span tracing (gdft_trc_*)."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Self

from . import _ffi as ffi
from ._bridge import require_lib_gdft
from .errors import GDFTError


@dataclass(frozen=True)
class TraceSpan:
    """Aggregated timing statistics for one C11 trace span."""

    cat: str
    name: str
    count: int
    total_s: float
    self_s: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize this trace span timing record to a plain dictionary."""
        return asdict(self)


def start(nslot: int = 0, cap: int = 0) -> None:
    """Preallocate trace buffers and start recording spans."""
    lib = require_lib_gdft()
    rc = int(lib.gdft_trc_start(int(nslot), int(cap)))
    if rc != 0:
        raise GDFTError(f"gdft_trc_start failed with rc={rc}", code=ffi.GDFT_ERR_RUNTIME)


def stop() -> None:
    """Stop recording spans while keeping recorded events readable."""
    lib = require_lib_gdft()
    lib.gdft_trc_stop()


def reset() -> None:
    """Clear recorded events, drop count, and memory counters while keeping buffers."""
    lib = require_lib_gdft()
    lib.gdft_trc_reset()


def free() -> None:
    """Free trace buffers."""
    lib = require_lib_gdft()
    lib.gdft_trc_free()


def now() -> float:
    """Return the current trace clock timestamp in seconds."""
    lib = require_lib_gdft()
    return float(lib.gdft_trc_now())


def dropped() -> int:
    """Return the number of trace events lost to full buffers or thread slots."""
    lib = require_lib_gdft()
    return int(lib.gdft_trc_dropped())


def stats(from_t: float = 0.0, initial_cap: int = 1024) -> list[TraceSpan]:
    """Return aggregated span statistics starting at or after ``from_t``."""
    lib = require_lib_gdft()
    cap = max(1, int(initial_cap))
    buf = (ffi.gdft_trc_stat * cap)()
    n = int(lib.gdft_trc_stats(float(from_t), buf, cap))
    if n < 0:
        raise GDFTError(f"gdft_trc_stats failed with rc={n}", code=ffi.GDFT_ERR_RUNTIME)
    if n > cap:
        cap = n
        buf = (ffi.gdft_trc_stat * cap)()
        n = int(lib.gdft_trc_stats(float(from_t), buf, cap))
        if n < 0:
            raise GDFTError(f"gdft_trc_stats failed with rc={n}", code=ffi.GDFT_ERR_RUNTIME)
    out: list[TraceSpan] = []
    for i in range(min(n, cap)):
        row = buf[i]
        cat = row.cat.decode("utf-8", errors="replace") if row.cat else ""
        name = row.name.decode("utf-8", errors="replace") if row.name else ""
        out.append(
            TraceSpan(
                cat=cat,
                name=name,
                count=int(row.cnt),
                total_s=float(row.total),
                self_s=float(row.self),
            )
        )
    return out


def write_json(path: str | Path) -> Path:
    """Write recorded events in Chrome Trace Event Format JSON to ``path``."""
    lib = require_lib_gdft()
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rc = int(lib.gdft_trc_file(os.fsencode(out_path)))
    if rc != 0:
        raise GDFTError(
            f"gdft_trc_file({out_path}) failed with rc={rc}",
            code=ffi.GDFT_ERR_RUNTIME,
        )
    return out_path


class TraceSession:
    """Context manager for scoped C11 span tracing and optional JSON export."""

    def __init__(
        self,
        *,
        nslot: int = 0,
        cap: int = 0,
        trace_path: str | Path | None = None,
        initial_stat_cap: int = 1024,
    ) -> None:
        self.nslot = int(nslot)
        self.cap = int(cap)
        self.trace_path = Path(trace_path) if trace_path is not None else None
        self.initial_stat_cap = int(initial_stat_cap)
        self.t0: float = 0.0
        self.wall_s: float = 0.0
        self.dropped_count: int = 0
        self.spans: list[TraceSpan] = []

    def __enter__(self) -> Self:
        start(self.nslot, self.cap)
        self.t0 = now()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        try:
            stop()
            self.wall_s = max(0.0, now() - self.t0)
            self.dropped_count = dropped()
            self.spans = stats(self.t0, initial_cap=self.initial_stat_cap)
            if self.trace_path is not None:
                write_json(self.trace_path)
        finally:
            try:
                reset()
            finally:
                free()


__all__ = [
    "TraceSession",
    "TraceSpan",
    "dropped",
    "free",
    "now",
    "reset",
    "start",
    "stats",
    "stop",
    "write_json",
]
