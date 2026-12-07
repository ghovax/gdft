"""On-demand DataFrame and Markdown hotspot loader from results.jsonl."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


class MatrixFrame:
    """Lightweight columnar DataFrame with Markdown and pandas interop."""

    def __init__(
        self,
        rows: Sequence[Mapping[str, Any]] = (),
        columns: Sequence[str] | None = None,
    ) -> None:
        row_list = [dict(r) for r in rows]
        if columns is not None:
            cols = tuple(columns)
        else:
            seen: list[str] = []
            for r in row_list:
                for k in r:
                    if k not in seen:
                        seen.append(k)
            cols = tuple(seen)
        self.columns: tuple[str, ...] = cols
        self._rows: list[dict[str, Any]] = [
            {c: r.get(c, "") for c in cols} for r in row_list
        ]

    def __len__(self) -> int:
        return len(self._rows)

    def to_records(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self._rows]

    def to_pandas(self) -> Any:
        import pandas as pd

        return pd.DataFrame(self._rows, columns=list(self.columns))

    def to_markdown(self, max_rows: int | None = None) -> str:
        if not self.columns:
            return "_(empty table)_"
        rows = self._rows if max_rows is None else self._rows[:max_rows]
        hdr = "| " + " | ".join(str(c) for c in self.columns) + " |"
        sep = "| " + " | ".join("---" for _ in self.columns) + " |"
        body = [
            "| " + " | ".join(_fmt_md(r.get(c, "")) for c in self.columns) + " |"
            for r in rows
        ]
        return "\n".join([hdr, sep, *body])


def _fmt_md(val: Any) -> str:
    if val is None or val == "":
        return "-"
    if isinstance(val, float):
        return f"{val:.4f}"
    return str(val).replace("|", "\\|").replace("\n", " ")


def _resolve_jsonl(path: Path) -> Path:
    p = Path(path)
    return (p / "results.jsonl") if p.is_dir() else p


def _load_records(path: Path) -> list[dict[str, Any]]:
    jsonl_path = _resolve_jsonl(path)
    if not jsonl_path.exists():
        return []
    records: list[dict[str, Any]] = []
    for raw in jsonl_path.read_text(encoding="utf-8").splitlines():
        if raw.strip():
            records.append(json.loads(raw))
    return records


def _build_pivots(rows: list[dict[str, Any]]) -> tuple[MatrixFrame, MatrixFrame]:
    mols: list[str] = []
    calcs: list[str] = []
    lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for r in rows:
        m, c = r["molecule"], r["calc"]
        if m not in mols:
            mols.append(m)
        if c not in calcs:
            calcs.append(c)
        lookup[(m, c)] = r

    cols = ["molecule", *calcs]
    wall_rows: list[dict[str, Any]] = []
    stat_rows: list[dict[str, Any]] = []
    for m in mols:
        wr: dict[str, Any] = {"molecule": m}
        sr: dict[str, Any] = {"molecule": m}
        for c in calcs:
            rec = lookup.get((m, c))
            if rec is None:
                wr[c] = ""
                sr[c] = "-"
            else:
                wr[c] = round(float(rec["wall_s"]), 4)
                sr[c] = rec["status"]
        wall_rows.append(wr)
        stat_rows.append(sr)
    return MatrixFrame(wall_rows, columns=cols), MatrixFrame(stat_rows, columns=cols)


def load_frames(path: Path) -> dict[str, MatrixFrame]:
    """Load summary, pivot, span, and hotspot DataFrames in memory from results.jsonl."""
    records = _load_records(path)

    summary_rows: list[dict[str, Any]] = []
    span_rows: list[dict[str, Any]] = []
    hotspot_acc: dict[tuple[str, str], dict[str, Any]] = defaultdict(
        lambda: {
            "total_self_s": 0.0,
            "total_s": 0.0,
            "total_calls": 0,
            "cells": set(),
            "max_cell_self_s": 0.0,
            "worst_cell": "",
        }
    )

    for rec in records:
        spans = rec.get("spans") or []
        top = max(spans, key=lambda s: float(s.get("self_s", 0.0)), default=None)
        summary_rows.append(
            {
                "molecule": rec["molecule"],
                "tier": rec.get("tier", ""),
                "natm": rec.get("natm", 0),
                "basis": rec.get("basis", ""),
                "calc": rec["calc"],
                "category": rec.get("category", ""),
                "status": rec["status"],
                "wall_s": float(rec.get("wall_s", 0.0)),
                "energy_ha": rec.get("energy_ha"),
                "peak_rss_mb": float(rec.get("peak_rss_mb", 0.0)),
                "dropped_events": int(rec.get("dropped_events", 0)),
                "top_span": top["name"] if top else "",
                "top_span_self_s": float(top["self_s"]) if top else 0.0,
                "top_span_pct": float(top.get("pct_of_wall", 0.0)) if top else 0.0,
                "trace_file": rec.get("trace_file") or "",
                "error": (rec.get("error") or "").splitlines()[0]
                if rec.get("error")
                else "",
            }
        )
        cell_label = f"{rec['molecule']}__{rec['calc']}"
        for sp in spans:
            self_s = float(sp.get("self_s", 0.0))
            tot_s = float(sp.get("total_s", 0.0))
            cnt = int(sp.get("count", 0))
            span_rows.append(
                {
                    "molecule": rec["molecule"],
                    "calc": rec["calc"],
                    "cat": sp.get("cat", ""),
                    "name": sp.get("name", ""),
                    "count": cnt,
                    "total_s": tot_s,
                    "self_s": self_s,
                    "pct_of_wall": float(sp.get("pct_of_wall", 0.0)),
                }
            )
            acc = hotspot_acc[(sp.get("cat", ""), sp.get("name", ""))]
            acc["total_self_s"] += self_s
            acc["total_s"] += tot_s
            acc["total_calls"] += cnt
            acc["cells"].add(cell_label)
            if self_s > acc["max_cell_self_s"]:
                acc["max_cell_self_s"] = self_s
                acc["worst_cell"] = cell_label

    total_self_all = sum(v["total_self_s"] for v in hotspot_acc.values())
    hotspot_rows: list[dict[str, Any]] = []
    for (cat, name), acc in sorted(
        hotspot_acc.items(), key=lambda kv: kv[1]["total_self_s"], reverse=True
    ):
        pct = (
            (100.0 * acc["total_self_s"] / total_self_all)
            if total_self_all > 0.0
            else 0.0
        )
        hotspot_rows.append(
            {
                "cat": cat,
                "name": name,
                "total_self_s": acc["total_self_s"],
                "total_s": acc["total_s"],
                "pct_of_total_self": pct,
                "total_calls": acc["total_calls"],
                "n_cells": len(acc["cells"]),
                "max_cell_self_s": acc["max_cell_self_s"],
                "worst_cell": acc["worst_cell"],
            }
        )

    summary_df = MatrixFrame(
        summary_rows,
        columns=[
            "molecule",
            "tier",
            "natm",
            "basis",
            "calc",
            "category",
            "status",
            "wall_s",
            "energy_ha",
            "peak_rss_mb",
            "dropped_events",
            "top_span",
            "top_span_self_s",
            "top_span_pct",
            "trace_file",
            "error",
        ],
    )
    wall_df, status_df = _build_pivots(summary_rows)
    spans_df = MatrixFrame(
        span_rows,
        columns=[
            "molecule",
            "calc",
            "cat",
            "name",
            "count",
            "total_s",
            "self_s",
            "pct_of_wall",
        ],
    )
    hotspots_df = MatrixFrame(
        hotspot_rows,
        columns=[
            "cat",
            "name",
            "total_self_s",
            "total_s",
            "pct_of_total_self",
            "total_calls",
            "n_cells",
            "max_cell_self_s",
            "worst_cell",
        ],
    )
    return {
        "summary": summary_df,
        "matrix_wall": wall_df,
        "matrix_status": status_df,
        "spans": spans_df,
        "hotspots": hotspots_df,
    }
