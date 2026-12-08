"""Structured exception hierarchy mirroring libgdft C validation and runtime error codes."""

from __future__ import annotations

from . import _ffi as ffi


class GDFTError(RuntimeError):
    """Base exception for libgdft runtime errors."""

    def __init__(self, message: str, *, code: int = ffi.GDFT_ERR_RUNTIME, field: str = "") -> None:
        self.code = int(code)
        self.field = field
        self.message = message
        prefix = f"[{err_name(self.code)}]"
        loc = f" {field}:" if field else ""
        super().__init__(f"{prefix}{loc} {message}")


class GDFTValidationError(ValueError):
    """Raised when a molecule, method configuration, or workflow fails upfront C validation."""

    def __init__(self, message: str, *, code: int = ffi.GDFT_ERR_PARAM, field: str = "") -> None:
        self.code = int(code)
        self.field = field
        self.message = message
        prefix = f"[{err_name(self.code)}]"
        loc = f" {field}:" if field else ""
        super().__init__(f"{prefix}{loc} {message}")


class GDFTConvergenceError(GDFTError):
    """Raised when an iterative solver fails to converge."""


_ERR_NAMES = {
    ffi.GDFT_OK: "GDFT_OK",
    ffi.GDFT_ERR_NULL: "GDFT_ERR_NULL",
    ffi.GDFT_ERR_GEOM_EMPTY: "GDFT_ERR_GEOM_EMPTY",
    ffi.GDFT_ERR_GEOM_NONFINITE: "GDFT_ERR_GEOM_NONFINITE",
    ffi.GDFT_ERR_GEOM_OVERLAP: "GDFT_ERR_GEOM_OVERLAP",
    ffi.GDFT_ERR_ATOM_Z: "GDFT_ERR_ATOM_Z",
    ffi.GDFT_ERR_CHARGE_SPIN: "GDFT_ERR_CHARGE_SPIN",
    ffi.GDFT_ERR_BASIS: "GDFT_ERR_BASIS",
    ffi.GDFT_ERR_FUNC: "GDFT_ERR_FUNC",
    ffi.GDFT_ERR_METHOD_COMPAT: "GDFT_ERR_METHOD_COMPAT",
    ffi.GDFT_ERR_SOLVENT: "GDFT_ERR_SOLVENT",
    ffi.GDFT_ERR_GRID: "GDFT_ERR_GRID",
    ffi.GDFT_ERR_PARAM: "GDFT_ERR_PARAM",
    ffi.GDFT_ERR_STATE: "GDFT_ERR_STATE",
    ffi.GDFT_ERR_POSTHF_BOUNDS: "GDFT_ERR_POSTHF_BOUNDS",
    ffi.GDFT_ERR_WORKFLOW: "GDFT_ERR_WORKFLOW",
    ffi.GDFT_ERR_RUNTIME: "GDFT_ERR_RUNTIME",
    ffi.GDFT_ERR_NOT_CONVERGED: "GDFT_ERR_NOT_CONVERGED",
    ffi.GDFT_ERR_ALLOC: "GDFT_ERR_ALLOC",
}


def err_name(code: int) -> str:
    """Return the symbolic ``GDFT_ERR_*`` constant name for integer status ``code``."""
    return _ERR_NAMES.get(int(code), f"GDFT_ERR_{int(code)}")


def check_rc(rc: int, diag: ffi.gdft_diag | None = None) -> None:
    """Raise GDFTValidationError or GDFTError if rc != GDFT_OK."""
    if rc == ffi.GDFT_OK:
        return
    field = diag.field.decode(errors="replace") if diag is not None else ""
    msg = diag.msg.decode(errors="replace") if diag is not None else ""
    if not msg and ffi.LIB_GDFT is not None:
        raw = ffi.LIB_GDFT.gdft_err_str(int(rc))
        msg = raw.decode(errors="replace") if raw else err_name(rc)
    if rc == ffi.GDFT_ERR_NOT_CONVERGED:
        raise GDFTConvergenceError(msg, code=rc, field=field)
    if rc in (ffi.GDFT_ERR_RUNTIME, ffi.GDFT_ERR_ALLOC):
        raise GDFTError(msg, code=rc, field=field)
    raise GDFTValidationError(msg, code=rc, field=field)


__all__ = ["GDFTConvergenceError", "GDFTError", "GDFTValidationError", "check_rc", "err_name"]
