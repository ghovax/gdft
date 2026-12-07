"""Structured DataFrame reporting helper for gdft tests and scripts.

Uses ``pandas.DataFrame`` or ``polars.DataFrame`` when installed in the active
environment, and falls back to a lightweight stdlib ``DataFrame`` with the same
columnar interface so ``uv run --no-sync`` never requires extra dependencies.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


class DataFrame:
    """Minimal columnar DataFrame fallback when pandas/polars are unavailable."""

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

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self._rows), len(self.columns))

    def __len__(self) -> int:
        return len(self._rows)

    def to_dict(self, orient: str = "records") -> Any:
        if orient == "records":
            return [dict(r) for r in self._rows]
        if orient == "list":
            return {c: [r[c] for r in self._rows] for c in self.columns}
        raise ValueError(f"Unsupported orient: {orient!r}")

    def to_string(self, index: bool = False) -> str:
        if not self.columns:
            return "Empty DataFrame"
        cols = list(self.columns)
        str_rows = [[_fmt_cell(r.get(c, "")) for c in cols] for r in self._rows]
        if index:
            cols = [""] + cols
            str_rows = [[str(i)] + row for i, row in enumerate(str_rows)]
        widths = [len(c) for c in cols]
        for row in str_rows:
            for j, val in enumerate(row):
                widths[j] = max(widths[j], len(val))
        header = "  ".join(c.ljust(widths[j]) for j, c in enumerate(cols)).rstrip()
        if not str_rows:
            return f"{header}\n(0 rows)"
        lines = [header]
        for row in str_rows:
            lines.append(
                "  ".join(val.ljust(widths[j]) for j, val in enumerate(row)).rstrip()
            )
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.to_string(index=False)


def _fmt_cell(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, float):
        return f"{val:g}"
    return str(val)


def to_dataframe(
    rows: Sequence[Mapping[str, Any]],
    columns: Sequence[str] | None = None,
) -> Any:
    """Build a pandas, polars, or stdlib DataFrame from row mappings."""
    row_list = [dict(r) for r in rows]
    try:
        import pandas as pd  # type: ignore[import-not-found]

        return pd.DataFrame(
            row_list, columns=list(columns) if columns is not None else None
        )
    except ImportError:
        pass
    try:
        import polars as pl  # type: ignore[import-not-found]

        if columns is not None and not row_list:
            return pl.DataFrame({c: [] for c in columns})
        df = pl.DataFrame(row_list)
        if columns is not None:
            present = [c for c in columns if c in df.columns]
            if present:
                df = df.select(present)
        return df
    except ImportError:
        pass
    return DataFrame(row_list, columns=columns)


def format_dataframe(df: Any, *, title: str | None = None) -> str:
    """Render a pandas, polars, or stdlib DataFrame as a clean text table."""
    mod = type(df).__module__
    if mod.startswith("pandas"):
        body = df.to_string(index=False)
    elif mod.startswith("polars"):
        try:
            import polars as pl  # type: ignore[import-not-found]

            with pl.Config(
                tbl_rows=-1,
                tbl_cols=-1,
                fmt_str_lengths=200,
                tbl_hide_dataframe_shape=True,
                tbl_hide_column_data_types=True,
            ):
                body = str(df)
        except (ImportError, AttributeError, TypeError):
            body = str(df)
    elif hasattr(df, "to_string"):
        body = df.to_string(index=False)
    else:
        body = str(df)
    if title:
        return f"=== {title} ===\n{body}"
    return body


def render_table(
    rows: Sequence[Mapping[str, Any]],
    columns: Sequence[str] | None = None,
    *,
    title: str | None = None,
) -> str:
    """Convert row mappings into a DataFrame and render it to a string."""
    return format_dataframe(to_dataframe(rows, columns=columns), title=title)
