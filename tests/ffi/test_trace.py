"""Unit tests for gdft.trace Python FFI wrapper."""

from __future__ import annotations

import json
from pathlib import Path

import gdft


def test_trace_session(tmp_path: Path) -> None:
    mol = gdft.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g")
    trace_file = tmp_path / "h2_sp.trace.json"

    with gdft.trace.TraceSession(trace_path=trace_file) as ts:
        mf = gdft.dft.RKS(mol, xc="pbe").run()

    assert mf.converged
    assert ts.wall_s > 0.0
    assert ts.dropped_count == 0
    assert len(ts.spans) > 0
    assert any(sp.cat == "drv" for sp in ts.spans)
    assert all(
        sp.count >= 1 and sp.total_s >= 0.0 and sp.self_s >= 0.0 for sp in ts.spans
    )

    assert trace_file.exists()
    payload = json.loads(trace_file.read_text(encoding="utf-8"))
    events = payload if isinstance(payload, list) else payload.get("traceEvents", [])
    assert len(events) > 0
