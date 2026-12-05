"""Structured, validated in-memory Gaussian (.gjf) C API and Python interface."""

from __future__ import annotations

import copy as _copy
import ctypes
import json
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import _ffi as ffi
from . import pgauss as _pgauss
from ._bridge import ANG_PER_BOHR, ELEMENTS, require_lib_g16
from .errors import GDFTValidationError, check_rc
from .gto import Mole

_DISP_NAMES = {1: "gd3", 2: "gd3bj", 3: "gd4"}
_RE_ROUTE_METHOD = re.compile(r"^#[PNTpnTt]?\s+([A-Za-z0-9_+-]+)(?:/([A-Za-z0-9_()*+,-]+))?")


def _decode_c(buf: Any) -> str:
    if not buf:
        return ""
    if isinstance(buf, bytes):
        return buf.decode("utf-8", errors="replace").strip()
    return str(buf).strip()


@dataclass
class G16Job:
    """Structured, mutable Gaussian 16 job configuration."""

    natm: int
    charge: int
    mult: int
    func: int
    basis: str
    work: int
    unres: bool
    rohf: bool
    z: np.ndarray
    xyz_bohr: np.ndarray
    method: str = ""
    title: str = "gdft calculation"
    route: str = ""
    nproc: int = 0
    chk: str = ""
    oldchk: str = ""
    mem: str = ""
    opt: bool = False
    opt_ts: bool = False
    opt_calcfc: bool = False
    freq: bool = False
    raman: bool = False
    freq_anharm: bool = False
    nstates: int = 0
    solvent: str = ""
    scrf: str = ""
    dispersion: str = ""
    nmr: bool = False
    pop: str = ""
    iops: list[str] = field(default_factory=list)
    nosymm: bool = False
    tight: bool = False
    scf_maxit: int = 0
    opt_maxit: int = 0
    temperature: float = 298.15
    pressure: float = 1.0
    freq_scale: float = 1.0
    extra_keywords: list[str] = field(default_factory=list)
    _raw_gjf: str = field(default="", repr=False)
    _dirty: bool = field(default=False, repr=False)

    def __setattr__(self, name: str, value: Any) -> None:
        if name not in ("_raw_gjf", "_dirty") and "_dirty" in self.__dict__:
            object.__setattr__(self, "_dirty", True)
        object.__setattr__(self, name, value)

    @classmethod
    def from_mol(
        cls,
        mol: Mole,
        *,
        method: str = "B3LYP",
        basis: str | None = None,
        title: str = "gdft calculation",
        nproc: int = 0,
        chk: str = "",
        oldchk: str = "",
        opt: bool = False,
        opt_ts: bool = False,
        opt_calcfc: bool = False,
        freq: bool = False,
        raman: bool = False,
        freq_anharm: bool = False,
        nstates: int = 0,
        solvent: str = "",
        scrf: str = "",
        dispersion: str = "",
        nmr: bool = False,
        pop: str = "",
        iops: list[str] | None = None,
        nosymm: bool = False,
        tight: bool = False,
        scf_maxit: int = 0,
        opt_maxit: int = 0,
        temperature: float = 298.15,
        pressure: float = 1.0,
        freq_scale: float = 1.0,
        extra_keywords: list[str] | None = None,
    ) -> G16Job:
        """Build a structured G16Job directly from a gdft.gto.Mole."""
        if not mol._built:
            mol.build()
        coords = np.asarray(mol.atom_coords(unit="Bohr"), dtype=np.float64)
        z = np.asarray(mol.atom_charges(), dtype=np.int32)
        job = cls(
            natm=mol.natm,
            charge=int(mol.charge),
            mult=int(mol.spin) + 1,
            func=0,
            basis=basis or mol.basis or "def2-svp",
            work=0,
            unres=bool(mol.spin != 0),
            rohf=False,
            z=z,
            xyz_bohr=coords,
            method=method,
            title=title,
            nproc=nproc,
            chk=chk,
            oldchk=oldchk,
            opt=opt,
            opt_ts=opt_ts,
            opt_calcfc=opt_calcfc,
            freq=freq,
            raman=raman,
            freq_anharm=freq_anharm,
            nstates=nstates,
            solvent=solvent,
            scrf=scrf,
            dispersion=dispersion,
            nmr=nmr,
            pop=pop,
            iops=list(iops or []),
            nosymm=nosymm,
            tight=tight,
            scf_maxit=scf_maxit,
            opt_maxit=opt_maxit,
            temperature=temperature,
            pressure=pressure,
            freq_scale=freq_scale,
            extra_keywords=list(extra_keywords or []),
            _dirty=True,
        )
        return job

    def configure(self, **kwargs: Any) -> G16Job:
        """Update one or more structured job fields in place and return self."""
        valid = set(self.__dataclass_fields__) - {"_raw_gjf", "_dirty"}
        for k, v in kwargs.items():
            if k not in valid:
                raise GDFTValidationError(f"Unknown G16Job option: {k!r}")
            setattr(self, k, v)
        return self

    def copy(self, **overrides: Any) -> G16Job:
        """Return an independent copy of this G16Job with optional field overrides."""
        dup = _copy.deepcopy(self)
        if overrides:
            dup.configure(**overrides)
        return dup

    def _build_route(self) -> str:
        method = self.method.strip() or "HF"
        if self.rohf and not method.upper().startswith("RO"):
            method = f"RO{method}"
        elif self.unres and not method.upper().startswith(("U", "RO")):
            method = f"U{method}"
        parts = ["#P", f"{method}/{self.basis}" if self.basis else method]
        if self.opt or self.opt_ts:
            oopts = []
            if self.opt_ts:
                oopts.append("TS")
            if self.opt_calcfc:
                oopts.append("CalcFC")
            if self.tight:
                oopts.append("Tight")
            if self.opt_maxit > 0:
                oopts.append(f"MaxCycles={self.opt_maxit}")
            parts.append(f"Opt=({','.join(oopts)})" if oopts else "Opt")
        if self.freq or self.raman or self.freq_anharm:
            fopts = []
            if self.raman:
                fopts.append("Raman")
            if self.freq_anharm:
                fopts.append("Anharm")
            parts.append(f"Freq=({','.join(fopts)})" if fopts else "Freq")
        if self.nstates > 0:
            parts.append(f"TD=(NStates={self.nstates})")
        if self.solvent or self.scrf:
            sopts = []
            if self.scrf:
                sopts.append(self.scrf.upper())
            if self.solvent:
                sopts.append(f"Solvent={self.solvent}")
            parts.append(f"SCRF=({','.join(sopts)})")
        if self.dispersion:
            parts.append(f"EmpiricalDispersion={self.dispersion.upper()}")
        if self.nmr:
            parts.append("NMR=GIAO")
        if self.pop:
            parts.append(f"Pop={self.pop}")
        if self.iops:
            parts.append(f"IOp({','.join(x.strip() for x in self.iops if x.strip())})")
        if self.nosymm:
            parts.append("NoSymm")
        if self.scf_maxit > 0:
            parts.append(f"SCF=(MaxCycle={self.scf_maxit})")
        if abs(self.temperature - 298.15) > 1e-6:
            parts.append(f"Temperature={self.temperature:.4f}")
        if abs(self.pressure - 1.0) > 1e-6:
            parts.append(f"Pressure={self.pressure:.4f}")
        if abs(self.freq_scale - 1.0) > 1e-6:
            parts.append(f"Scale={self.freq_scale:.6f}")
        for kw in self.extra_keywords:
            if kw.strip():
                parts.append(kw.strip())
        return " ".join(parts)

    def to_gjf(self) -> str:
        """Render the structured G16Job into a Gaussian 16 .gjf string."""
        if not self._dirty and self._raw_gjf:
            return self._raw_gjf
        lines: list[str] = []
        if self.nproc > 0:
            lines.append(f"%NProcShared={self.nproc}")
        if self.mem:
            lines.append(f"%Mem={self.mem}")
        if self.oldchk:
            lines.append(f"%OldChk={self.oldchk}")
        if self.chk:
            lines.append(f"%Chk={self.chk}")
        lines.append(self._build_route())
        lines.append("")
        lines.append(self.title or "gdft calculation")
        lines.append("")
        lines.append(f"{self.charge} {self.mult}")
        xyz_ang = np.asarray(self.xyz_bohr, dtype=np.float64) * ANG_PER_BOHR
        for i in range(self.natm):
            sym = ELEMENTS[int(self.z[i])]
            x, y, zc = xyz_ang[i]
            lines.append(f"{sym:2s} {x:14.8f} {y:14.8f} {zc:14.8f}")
        lines.append("")
        return "\n".join(lines) + "\n"

    def validate(self) -> G16Job:
        """Validate this job through C g16_parse_mem and return self."""
        parse(self.to_gjf())
        return self

    def to_mol(self) -> Mole:
        """Convert this G16Job into a composable gdft.gto.Mole."""
        atoms = [(ELEMENTS[int(self.z[i])], tuple(self.xyz_bohr[i] * ANG_PER_BOHR)) for i in range(self.natm)]
        return Mole(
            atom=atoms,
            basis=self.basis or "sto-3g",
            charge=self.charge,
            spin=max(0, self.mult - 1),
            unit="Angstrom",
        ).build()

    def run(self) -> G16Result:
        """Validate and execute this structured G16Job in memory."""
        gjf_text = self.to_gjf()
        parsed = parse(gjf_text)
        log = eval_mem(gjf_text)
        return _make_result(parsed, log)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this G16Job into a JSON-compatible dictionary."""
        return {
            "natm": self.natm,
            "charge": self.charge,
            "mult": self.mult,
            "func": self.func,
            "basis": self.basis,
            "work": self.work,
            "unres": self.unres,
            "rohf": self.rohf,
            "z": np.asarray(self.z, dtype=np.int32).tolist(),
            "xyz_bohr": np.asarray(self.xyz_bohr, dtype=np.float64).tolist(),
            "method": self.method,
            "title": self.title,
            "route": self.route,
            "nproc": self.nproc,
            "chk": self.chk,
            "oldchk": self.oldchk,
            "mem": self.mem,
            "opt": self.opt,
            "opt_ts": self.opt_ts,
            "opt_calcfc": self.opt_calcfc,
            "freq": self.freq,
            "raman": self.raman,
            "freq_anharm": self.freq_anharm,
            "nstates": self.nstates,
            "solvent": self.solvent,
            "scrf": self.scrf,
            "dispersion": self.dispersion,
            "nmr": self.nmr,
            "pop": self.pop,
            "iops": list(self.iops),
            "nosymm": self.nosymm,
            "tight": self.tight,
            "scf_maxit": self.scf_maxit,
            "opt_maxit": self.opt_maxit,
            "temperature": self.temperature,
            "pressure": self.pressure,
            "freq_scale": self.freq_scale,
            "extra_keywords": list(self.extra_keywords),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> G16Job:
        """Reconstruct a G16Job from a dictionary created by to_dict()."""
        data = dict(d)
        data["z"] = np.asarray(data["z"], dtype=np.int32)
        data["xyz_bohr"] = np.asarray(data["xyz_bohr"], dtype=np.float64)
        data["extra_keywords"] = list(data.get("extra_keywords", []))
        data["iops"] = list(data.get("iops", []))
        return cls(**data, _dirty=True)

    def to_json(self) -> str:
        """Serialize this G16Job to a JSON string."""
        return json.dumps(self.to_dict())

    @classmethod
    def from_json(cls, payload: str) -> G16Job:
        """Deserialize a G16Job from a JSON string."""
        return cls.from_dict(json.loads(payload))

    def __repr__(self) -> str:
        return (
            f"<gdft.g16.G16Job method={self.method or self.func!r} basis={self.basis!r} "
            f"natm={self.natm} charge={self.charge} mult={self.mult}>"
        )


@dataclass
class G16Result:
    """Result of an in-memory Gaussian .gjf execution."""

    job: G16Job
    log: str
    e_tot: float | None = None
    converged: bool = False
    frequencies: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    _parsed: dict[str, Any] | None = field(default=None, repr=False, compare=False)

    def parse(self) -> dict[str, Any]:
        """Parse the Gaussian log text with the compiled C11 pgauss parser."""
        if self._parsed is None:
            self._parsed = _pgauss.parse_log(self.log)
        return self._parsed

    def to_dict(self) -> dict[str, Any]:
        """Serialize this G16Result into a JSON-compatible dictionary."""
        return {
            "job": self.job.to_dict(),
            "log": self.log,
            "e_tot": self.e_tot,
            "converged": self.converged,
            "frequencies": np.asarray(self.frequencies, dtype=np.float64).tolist(),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> G16Result:
        """Reconstruct a G16Result from a dictionary created by to_dict()."""
        return cls(
            job=G16Job.from_dict(d["job"]),
            log=str(d["log"]),
            e_tot=float(d["e_tot"]) if d.get("e_tot") is not None else None,
            converged=bool(d.get("converged", False)),
            frequencies=np.asarray(d.get("frequencies", []), dtype=np.float64),
        )

    def to_json(self) -> str:
        """Serialize this G16Result to a JSON string."""
        return json.dumps(self.to_dict())

    @classmethod
    def from_json(cls, payload: str) -> G16Result:
        """Deserialize a G16Result from a JSON string."""
        return cls.from_dict(json.loads(payload))

    def __repr__(self) -> str:
        e_str = f"{self.e_tot:.8f}" if self.e_tot is not None else "None"
        return (
            f"<gdft.g16.G16Result basis={self.job.basis!r} e_tot={e_str} "
            f"converged={self.converged} log_bytes={len(self.log)}>"
        )


def _make_result(job: G16Job, log: str) -> G16Result:
    parsed = _pgauss.parse_log(log)
    jobs = parsed.get("jobs") or []
    last_job = jobs[-1] if jobs else {}
    energies = last_job.get("energies") or []
    e_tot: float | None = None
    _corr_tags = ("ccsd(t)", "ccsd", "qcisd", "cisd", "mp4", "mp3", "mp2", "e(corr)", "eump")
    for entry in energies:
        val = entry.get("energy")
        lbl = str(entry.get("method") or entry.get("label") or entry.get("kind") or "").lower()
        if val is not None and any(tag in lbl for tag in _corr_tags):
            e_tot = float(val)
            break
    if e_tot is None:
        for entry in reversed(energies):
            val = entry.get("energy")
            if val is not None:
                e_tot = float(val)
                break
    status_state = (parsed.get("status") or {}).get("state")
    converged = bool(status_state == "complete")
    freqs = last_job.get("frequencies") or []
    return G16Result(
        job=job,
        log=log,
        e_tot=e_tot,
        converged=converged,
        frequencies=np.asarray(freqs, dtype=np.float64),
        _parsed=parsed,
    )


def parse(gjf_text: str) -> G16Job:
    """Parse and strictly validate a Gaussian .gjf string into a mutable G16Job."""
    job = ffi.gjf_job()
    diag = ffi.gdft_diag()
    rc = require_lib_g16().g16_parse_mem(gjf_text.encode("utf-8"), ctypes.byref(job), ctypes.byref(diag))
    check_rc(rc, diag)
    natm = int(job.natm)
    z = np.array([int(job.z[i]) for i in range(natm)], dtype=np.int32)
    xyz = np.array([[float(job.xyz[3 * i + c]) for c in range(3)] for i in range(natm)], dtype=np.float64)
    basis_str = _decode_c(job.label) or _decode_c(job.basis)
    route_str = _decode_c(job.route)
    m = _RE_ROUTE_METHOD.match(route_str)
    method_str = m.group(1) if m else ""
    scrf_str = "smd" if job.smd else ("cpcm" if job.cpcm else ("iefpcm" if job.solvent else ""))
    solv_name = _decode_c(job.solvent.contents.name) if job.solvent else ""
    return G16Job(
        natm=natm,
        charge=int(job.charge),
        mult=int(job.mult),
        func=int(job.func),
        basis=basis_str,
        work=int(job.work),
        unres=bool(job.unres),
        rohf=bool(job.rohf),
        z=z,
        xyz_bohr=xyz,
        method=method_str,
        title=_decode_c(job.title) or "gdft calculation",
        route=route_str,
        nproc=int(job.nproc),
        chk=_decode_c(job.chk),
        oldchk=_decode_c(job.oldchk),
        opt=bool(job.work in (2, 3) or job.opt_ts),
        opt_ts=bool(job.opt_ts),
        opt_calcfc=bool(job.opt_calcfc),
        freq=bool(job.freq),
        raman=bool(job.raman),
        freq_anharm=bool(job.freq_anharm),
        nstates=int(job.nstates) if job.exc else 0,
        solvent=solv_name,
        scrf=scrf_str,
        dispersion=_DISP_NAMES.get(int(job.disp), ""),
        nmr=bool(job.prop_flags & 1),
        nosymm=bool(job.nosymm),
        tight=bool(job.tight),
        scf_maxit=int(job.scf_maxit),
        opt_maxit=int(job.opt_maxit),
        temperature=float(job.temp) if job.temp > 0.0 else 298.15,
        pressure=float(job.press) if job.press > 0.0 else 1.0,
        freq_scale=float(job.freq_scale) if job.freq_scale > 0.0 else 1.0,
        _raw_gjf=gjf_text,
        _dirty=False,
    )


def eval_mem(gjf_text: str) -> str:
    """Validate and execute a Gaussian .gjf string strictly in memory, returning the log text."""
    out_buf = ctypes.c_char_p()
    out_len = ctypes.c_size_t()
    diag = ffi.gdft_diag()
    rc = require_lib_g16().g16_run_gjf_mem(
        gjf_text.encode("utf-8"),
        ctypes.byref(out_buf),
        ctypes.byref(out_len),
        ctypes.byref(diag),
    )
    try:
        log = ctypes.string_at(out_buf, out_len.value).decode("utf-8", errors="replace") if out_buf else ""
        check_rc(rc, diag)
        return log
    finally:
        if out_buf:
            ctypes.CDLL(None).free(out_buf)


def run(gjf_or_job: str | G16Job) -> G16Result:
    """Validate and execute a G16Job or raw Gaussian .gjf string in memory."""
    if isinstance(gjf_or_job, G16Job):
        return gjf_or_job.run()
    parsed = parse(gjf_or_job)
    log = eval_mem(gjf_or_job)
    return _make_result(parsed, log)


def to_mol(gjf_or_job: str | G16Job) -> Mole:
    """Convert a G16Job or Gaussian .gjf string into a composable gdft.gto.Mole."""
    j = gjf_or_job if isinstance(gjf_or_job, G16Job) else parse(gjf_or_job)
    return j.to_mol()


__all__ = ["G16Job", "G16Result", "eval_mem", "parse", "run", "to_mol"]
