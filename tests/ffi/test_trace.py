"""Unit tests for gdft.trace Python FFI wrapper (strictly in memory)."""

from __future__ import annotations

import gdft


def test_trace_session() -> None:
    mol = gdft.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g")

    with gdft.trace.TraceSession() as ts:
        mf = gdft.dft.RKS(mol, xc="pbe").run()

    assert mf.converged
    assert ts.wall_s > 0.0
    assert ts.dropped_count == 0
    assert len(ts.spans) > 0
    assert any(sp.cat == "drv" for sp in ts.spans)
    assert all(
        sp.count >= 1 and sp.total_s >= 0.0 and sp.self_s >= 0.0 for sp in ts.spans
    )
