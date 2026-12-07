"""Registry, selection, ordering, and auto-propagation for Molecule x Calculation matrix."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from fnmatch import fnmatch
from typing import Any

_TIER_RANK = {"tiny": 0, "small": 1, "medium": 2, "large": 3}


@dataclass(frozen=True)
class MoleculeSpec:
    """Specification for a benchmark/verification molecule."""

    name: str
    atoms: str
    charge: int = 0
    spin: int = 0
    basis: str = "def2-svp"
    tier: str = "small"
    tags: frozenset[str] = frozenset()
    description: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def natm(self) -> int:
        return sum(1 for ln in self.atoms.strip().splitlines() if ln.strip())

    @property
    def heavy_atoms(self) -> int:
        count = 0
        for ln in self.atoms.strip().splitlines():
            parts = ln.strip().split()
            if parts and parts[0].upper() not in {"H", "1"}:
                count += 1
        return count

    @property
    def complexity(self) -> int:
        tier_base = _TIER_RANK.get(self.tier, 2) * 100
        return tier_base + self.heavy_atoms * 4 + self.natm


@dataclass(frozen=True)
class CalcSpec:
    """Specification for a Python FFI calculation type."""

    name: str
    category: str
    fn: Callable[[Any, MoleculeSpec], dict[str, Any]]
    tags: frozenset[str] = frozenset()
    applies: Callable[[MoleculeSpec], bool] | None = None
    default_timeout: float | None = None
    cost_rank: int = 50
    description: str = ""

    def matches(self, mol: MoleculeSpec) -> bool:
        return True if self.applies is None else bool(self.applies(mol))


@dataclass(frozen=True)
class MatrixCell:
    """One (molecule, calculation) cell in the execution matrix."""

    row_idx: int
    col_idx: int
    mol: MoleculeSpec
    calc: CalcSpec

    @property
    def cell_id(self) -> str:
        return f"{self.mol.name}__{self.calc.name}"


@dataclass
class CellResult:
    """Execution, resource, and C-trace result for a single matrix cell."""

    molecule: str
    tier: str
    natm: int
    basis: str
    calc: str
    category: str
    status: str
    wall_s: float
    peak_rss_mb: float = 0.0
    returncode: int = 0
    energy_ha: float | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    dropped_events: int = 0
    spans: list[dict[str, Any]] = field(default_factory=list)
    trace_file: str | None = None
    error: str | None = None
    timestamp: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "molecule": self.molecule,
            "tier": self.tier,
            "natm": self.natm,
            "basis": self.basis,
            "calc": self.calc,
            "category": self.category,
            "status": self.status,
            "wall_s": self.wall_s,
            "peak_rss_mb": self.peak_rss_mb,
            "returncode": self.returncode,
            "energy_ha": self.energy_ha,
            "metrics": self.metrics,
            "dropped_events": self.dropped_events,
            "spans": self.spans,
            "trace_file": self.trace_file,
            "error": self.error,
            "timestamp": self.timestamp,
        }


CALCULATIONS: list[CalcSpec] = []


def _default_molecules() -> list[MoleculeSpec]:
    from .molecules import MOLECULES

    return MOLECULES


def register_calc(
    name: str,
    *,
    category: str,
    tags: Sequence[str] = (),
    applies: Callable[[MoleculeSpec], bool] | None = None,
    default_timeout: float | None = None,
    cost_rank: int = 50,
    description: str = "",
) -> Callable[
    [Callable[[Any, MoleculeSpec], dict[str, Any]]],
    Callable[[Any, MoleculeSpec], dict[str, Any]],
]:
    """Decorator registering a calculation; it automatically propagates to all molecules."""
    if any(c.name == name for c in CALCULATIONS):
        raise ValueError(f"Duplicate calculation registration: {name}")

    def _wrap(
        fn: Callable[[Any, MoleculeSpec], dict[str, Any]],
    ) -> Callable[[Any, MoleculeSpec], dict[str, Any]]:
        CALCULATIONS.append(
            CalcSpec(
                name=name,
                category=category,
                fn=fn,
                tags=frozenset(tags),
                applies=applies,
                default_timeout=default_timeout,
                cost_rank=cost_rank,
                description=description or (fn.__doc__ or "").strip(),
            )
        )
        return fn

    return _wrap


def get_molecule(
    name: str, registry: Sequence[MoleculeSpec] | None = None
) -> MoleculeSpec:
    pool = _default_molecules() if registry is None else registry
    for m in pool:
        if m.name == name:
            return m
    raise KeyError(f"Unknown molecule: {name!r}")


def get_calc(name: str, registry: Sequence[CalcSpec] | None = None) -> CalcSpec:
    pool = CALCULATIONS if registry is None else registry
    for c in pool:
        if c.name == name:
            return c
    raise KeyError(f"Unknown calculation: {name!r}")


def _match_molecule(m: MoleculeSpec, pat: str) -> bool:
    if pat.startswith("tier:"):
        return m.tier == pat[5:]
    if pat.startswith("tag:"):
        return pat[4:] in m.tags
    return fnmatch(m.name, pat)


def _match_calc(c: CalcSpec, pat: str) -> bool:
    if pat.startswith("cat:"):
        return c.category == pat[4:]
    if pat.startswith("tag:"):
        return pat[4:] in c.tags
    return fnmatch(c.name, pat)


def select_molecules(
    patterns: Sequence[str] | None = None,
    registry: Sequence[MoleculeSpec] | None = None,
) -> list[MoleculeSpec]:
    """Select molecules matching patterns while preserving user-specified pattern order."""
    pool = list(_default_molecules() if registry is None else registry)
    if not patterns:
        return pool
    selected: list[MoleculeSpec] = []
    seen: set[str] = set()
    for pat in patterns:
        for m in pool:
            if m.name not in seen and _match_molecule(m, pat):
                seen.add(m.name)
                selected.append(m)
    return selected


def select_calcs(
    patterns: Sequence[str] | None = None,
    registry: Sequence[CalcSpec] | None = None,
) -> list[CalcSpec]:
    """Select calculations matching patterns while preserving user-specified pattern order."""
    pool = list(CALCULATIONS if registry is None else registry)
    if not patterns:
        return pool
    selected: list[CalcSpec] = []
    seen: set[str] = set()
    for pat in patterns:
        for c in pool:
            if c.name not in seen and _match_calc(c, pat):
                seen.add(c.name)
                selected.append(c)
    return selected


def _is_excluded(mol: MoleculeSpec, calc: CalcSpec, exclude: Sequence[str]) -> bool:
    cid = f"{mol.name}__{calc.name}"
    colon_id = f"{mol.name}:{calc.name}"
    for pat in exclude:
        if ":" in pat and not pat.startswith(("tier:", "cat:", "tag:")):
            mpat, cpat = pat.split(":", 1)
            if _match_molecule(mol, mpat) and _match_calc(calc, cpat):
                return True
        elif (
            fnmatch(cid, pat)
            or fnmatch(colon_id, pat)
            or _match_molecule(mol, pat)
            or _match_calc(calc, pat)
        ):
            return True
    return False


def build_matrix(
    molecules: Sequence[MoleculeSpec] | None = None,
    calcs: Sequence[CalcSpec] | None = None,
    *,
    order: str = "row",
    exclude: Sequence[str] = (),
    custom_pairs: Sequence[str] = (),
) -> list[MatrixCell]:
    """Construct the ordered list of MatrixCell items from molecules x calcs."""
    mols = list(_default_molecules() if molecules is None else molecules)
    cls = list(CALCULATIONS if calcs is None else calcs)
    mol_idx = {m.name: i for i, m in enumerate(mols)}
    calc_idx = {c.name: j for j, c in enumerate(cls)}

    if order == "custom":
        if not custom_pairs:
            raise ValueError(
                "order='custom' requires non-empty custom_pairs ('mol:calc')"
            )
        cells: list[MatrixCell] = []
        seen: set[str] = set()
        for pair in custom_pairs:
            if ":" not in pair:
                raise ValueError(f"Invalid custom pair {pair!r} (expected 'mol:calc')")
            mname, cname = pair.split(":", 1)
            m = get_molecule(mname, mols)
            c = get_calc(cname, cls)
            if not c.matches(m) or _is_excluded(m, c, exclude):
                continue
            cell = MatrixCell(
                row_idx=mol_idx[m.name], col_idx=calc_idx[c.name], mol=m, calc=c
            )
            if cell.cell_id not in seen:
                seen.add(cell.cell_id)
                cells.append(cell)
        return cells

    cells = []
    if order == "row":
        for i, m in enumerate(mols):
            for j, c in enumerate(cls):
                if c.matches(m) and not _is_excluded(m, c, exclude):
                    cells.append(MatrixCell(row_idx=i, col_idx=j, mol=m, calc=c))
    elif order == "col":
        for j, c in enumerate(cls):
            for i, m in enumerate(mols):
                if c.matches(m) and not _is_excluded(m, c, exclude):
                    cells.append(MatrixCell(row_idx=i, col_idx=j, mol=m, calc=c))
    elif order == "complexity":
        for i, m in enumerate(mols):
            for j, c in enumerate(cls):
                if c.matches(m) and not _is_excluded(m, c, exclude):
                    cells.append(MatrixCell(row_idx=i, col_idx=j, mol=m, calc=c))
        cells.sort(
            key=lambda cell: (
                cell.mol.complexity,
                cell.calc.cost_rank,
                cell.row_idx,
                cell.col_idx,
            )
        )
    else:
        raise ValueError(
            f"Unsupported matrix order {order!r} (expected row|col|complexity|custom)"
        )
    return cells
