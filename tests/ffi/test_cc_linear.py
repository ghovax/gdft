"""PySCF-oracle tests for default linear/sub-linear DLPNO-CCSD(T) and Counterpoise=2 dimers."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

HA2KCAL = 627.509474


def _g16_bin() -> Path:
    root = Path(__file__).resolve().parents[2]
    b = root / "build" / "g16"
    if not b.exists():
        pytest.skip("build/g16 not built")
    return b


def _run_g16(g16: Path, gjf: str) -> str:
    r = subprocess.run(
        [str(g16)], input=gjf, capture_output=True, text=True, timeout=120, check=True
    )
    return r.stdout


def _extract_last(text: str, pattern: str) -> float:
    ms = re.findall(pattern, text)
    assert ms, f"pattern {pattern!r} not found in g16 output"
    return float(ms[-1])


def _pyscf_cp_ccsdt(geom_a: str, geom_b: str, basis: str) -> tuple[float, float, float]:
    from pyscf import cc, gto, scf

    def one(atom_str: str, ghost_str: str = "") -> float:
        full = atom_str + ("\n" + ghost_str if ghost_str else "")
        mol = gto.M(atom=full, basis=basis, verbose=0)
        mf = scf.RHF(mol).run()
        nf = sum(1 for sym, _ in mol._atom if gto.charge(sym) > 2)
        mycc = cc.CCSD(mf, frozen=nf).run()
        return float(mf.e_tot + mycc.e_corr + mycc.ccsd_t())

    def to_ghost(g: str) -> str:
        return "\n".join("X-" + line.strip() for line in g.strip().splitlines())

    e_ab = one(geom_a + "\n" + geom_b)
    e_a_cp = one(geom_a, to_ghost(geom_b))
    e_b_cp = one(geom_b, to_ghost(geom_a))
    e_a = one(geom_a)
    e_b = one(geom_b)
    de_cp = (e_ab - e_a_cp - e_b_cp) * HA2KCAL
    bsse = (e_a - e_a_cp + e_b - e_b_cp) * HA2KCAL
    e_cp = e_ab + (e_a - e_a_cp + e_b - e_b_cp)
    return e_cp, de_cp, bsse


def _frag_lines(geom: str, frag: int) -> str:
    return "\n".join(
        f"{parts[0]}(Fragment={frag}) {' '.join(parts[1:])}"
        for line in geom.strip().splitlines()
        for parts in [line.split()]
    )


@pytest.mark.parametrize(
    ("name", "geom_a", "geom_b", "basis", "de_tol_kcal", "bsse_tol_kcal"),
    [
        (
            "n2_dimer",
            "N 0.0 0.0 -0.55\nN 0.0 0.0 0.55",
            "N 0.0 3.5 -0.55\nN 0.0 3.5 0.55",
            "cc-pvdz",
            0.15,
            0.10,
        ),
        (
            "h2o_dimer",
            "O -1.551007 -0.114520 0.000000\nH -1.934259 0.762503 0.000000\nH -0.599677 0.040712 0.000000",
            "O 1.350625 0.111469 0.000000\nH 1.680398 -0.373741 -0.758561\nH 1.680398 -0.373741 0.758561",
            "aug-cc-pvdz",
            0.35,
            0.10,
        ),
    ],
)
def test_ccsd_t_counterpoise_linear_pyscf(
    name: str,
    geom_a: str,
    geom_b: str,
    basis: str,
    de_tol_kcal: float,
    bsse_tol_kcal: float,
) -> None:
    """Default linear/sub-linear DLPNO-CCSD(T) matches PySCF canonical CCSD(T) on CP=2 dimers."""
    g16 = _g16_bin()
    _, de_ref, bsse_ref = _pyscf_cp_ccsdt(geom_a, geom_b, basis)

    cp_gjf = (
        f"%nprocshared=4\n#p ccsd(t)/{basis} counterpoise=2 sp\n\n{name}\n\n0 1\n"
        f"{_frag_lines(geom_a, 1)}\n{_frag_lines(geom_b, 2)}\n\n"
    )
    out_cp = _run_g16(g16, cp_gjf)
    e_cp = _extract_last(out_cp, r"Counterpoise corrected energy\s*=\s*([+-]?\d+\.\d+)")
    bsse_ha = _extract_last(out_cp, r"BSSE energy\s*=\s*([+-]?\d+\.\d+)")

    out_a = _run_g16(
        g16, f"%nprocshared=4\n#p ccsd(t)/{basis} sp\n\n{name}_a\n\n0 1\n{geom_a}\n\n"
    )
    out_b = _run_g16(
        g16, f"%nprocshared=4\n#p ccsd(t)/{basis} sp\n\n{name}_b\n\n0 1\n{geom_b}\n\n"
    )
    e_a = _extract_last(out_a, r"CCSD\(T\)=\s*([+-]?\d+\.\d+)")
    e_b = _extract_last(out_b, r"CCSD\(T\)=\s*([+-]?\d+\.\d+)")

    de_gdft = (e_cp - e_a - e_b) * HA2KCAL
    bsse_gdft = bsse_ha * HA2KCAL
    assert abs(de_gdft - de_ref) < de_tol_kcal, (
        f"{name} CP dE mismatch: gdft={de_gdft:.3f} vs PySCF={de_ref:.3f} kcal/mol"
    )
    assert abs(bsse_gdft - bsse_ref) < bsse_tol_kcal, (
        f"{name} BSSE mismatch: gdft={bsse_gdft:.3f} vs PySCF={bsse_ref:.3f} kcal/mol"
    )
