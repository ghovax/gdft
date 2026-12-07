"""Unit tests for structured DataFrame reporting in df_report."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_COMMON = _ROOT / "tests" / "common"
if str(_COMMON) not in sys.path:
    sys.path.insert(0, str(_COMMON))

import df_report


def test_df_report_stdlib_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "pandas", None)
    monkeypatch.setitem(sys.modules, "polars", None)
    rows = [
        {"case": "h2o", "dE": "1.2e-08", "status": "OK"},
        {"case": "ch4", "dE": "3.4e-08", "status": "OK"},
    ]
    df = df_report.to_dataframe(rows, columns=["case", "dE", "status"])
    assert df.shape == (2, 3)
    assert df.columns == ("case", "dE", "status")
    assert len(df) == 2
    rendered = df_report.format_dataframe(df, title="SCF CHECK")
    assert "=== SCF CHECK ===" in rendered
    assert "case" in rendered and "status" in rendered
    assert "h2o" in rendered and "ch4" in rendered


def test_df_report_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakePandasDF:
        __module__ = "pandas.core.frame"

        def __init__(self, rows, columns=None):
            self.rows = rows
            self.columns = columns

        def to_string(self, index=False):
            return f"PANDAS:{len(self.rows)}:{index}"

    fake_pd = types.ModuleType("pandas")
    fake_pd.DataFrame = _FakePandasDF  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pandas", fake_pd)
    out_pd = df_report.render_table([{"a": 1}], ["a"], title="PD")
    assert out_pd == "=== PD ===\nPANDAS:1:False"

    class _FakePolarsDF:
        __module__ = "polars.dataframe.frame"

        def __init__(self, rows):
            self.rows = rows
            self.columns = list(rows[0].keys()) if rows else []

        def select(self, cols):
            self.columns = list(cols)
            return self

        def __str__(self):
            return f"POLARS:{len(self.rows)}:{','.join(self.columns)}"

    fake_pl = types.ModuleType("polars")
    fake_pl.DataFrame = _FakePolarsDF  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pandas", None)
    monkeypatch.setitem(sys.modules, "polars", fake_pl)
    out_pl = df_report.render_table([{"a": 1, "b": 2}], ["b", "a"], title="PL")
    assert out_pl == "=== PL ===\nPOLARS:1:b,a"
