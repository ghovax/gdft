"""PySCF-oracle tests for default linear/sub-linear DLPNO-CCSD(T1) and Counterpoise=2 dimers."""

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
        [str(g16)], input=gjf, capture_output=True, text=True, timeout=300, check=True
    )
    return r.stdout


def _extract_last(text: str, pattern: str) -> float:
    ms = re.findall(pattern, text)
    assert ms, f"pattern {pattern!r} not found in g16 output"
    return float(ms[-1])


def _pyscf_sp_ccsdt(atom_str: str, basis: str) -> tuple[float, float]:
    from pyscf import cc, gto, scf

    mol = gto.M(atom=atom_str, basis=basis, verbose=0)
    mf = scf.RHF(mol).run()
    nf = sum(1 for sym, _ in mol._atom if gto.charge(sym) > 2)
    mycc = cc.CCSD(mf, frozen=nf).run()
    e_corr = float(mycc.e_corr + mycc.ccsd_t())
    return float(mf.e_tot), e_corr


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
            0.05,
            0.05,
        ),
        (
            "h2o_dimer",
            "O -1.551007 -0.114520 0.000000\nH -1.934259 0.762503 0.000000\nH -0.599677 0.040712 0.000000",
            "O 1.350625 0.111469 0.000000\nH 1.680398 -0.373741 -0.758561\nH 1.680398 -0.373741 0.758561",
            "aug-cc-pvdz",
            0.05,
            0.05,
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
    """Default linear-scaling DLPNO-CCSD(T1) matches PySCF canonical CCSD(T) on CP=2 dimers."""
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
        f"{name} CP dE mismatch: gdft={de_gdft:.4f} vs PySCF={de_ref:.4f} kcal/mol"
    )
    assert abs(bsse_gdft - bsse_ref) < bsse_tol_kcal, (
        f"{name} BSSE mismatch: gdft={bsse_gdft:.4f} vs PySCF={bsse_ref:.4f} kcal/mol"
    )


@pytest.mark.parametrize(
    ("name", "geom", "basis"),
    [
        (
            "c2h4",
            (
                "C 0.0 0.0 0.6695\nC 0.0 0.0 -0.6695\n"
                "H 0.0 0.9289 1.2321\nH 0.0 -0.9289 1.2321\n"
                "H 0.0 0.9289 -1.2321\nH 0.0 -0.9289 -1.2321"
            ),
            "def2-svp",
        ),
        (
            "n2_dimer",
            "N 0.0 0.0 -0.55\nN 0.0 0.0 0.55\nN 0.0 3.5 -0.55\nN 0.0 3.5 0.55",
            "cc-pvdz",
        ),
        (
            "h2o_dimer",
            (
                "O -1.551007 -0.114520 0.000000\nH -1.934259 0.762503 0.000000\nH -0.599677 0.040712 0.000000\n"
                "O 1.350625 0.111469 0.000000\nH 1.680398 -0.373741 -0.758561\nH 1.680398 -0.373741 0.758561"
            ),
            "aug-cc-pvdz",
        ),
    ],
)
def test_ccsd_t_correlation_recovery_9999_pyscf(
    name: str, geom: str, basis: str
) -> None:
    """Default DLPNO-CCSD(T1) recovers at least 99.99% of PySCF canonical CCSD(T) correlation energy."""
    g16 = _g16_bin()
    _, e_corr_ref = _pyscf_sp_ccsdt(geom, basis)
    out = _run_g16(
        g16, f"%nprocshared=4\n#p ccsd(t)/{basis} sp\n\n{name}\n\n0 1\n{geom}\n\n"
    )
    e_hf = _extract_last(out, r"SCF Done:.*?=\s*([+-]?\d+\.\d+)")
    e_tot = _extract_last(out, r"CCSD\(T\)=\s*([+-]?\d+\.\d+)")
    e_corr_gdft = e_tot - e_hf
    recovery_pct = 100.0 * e_corr_gdft / e_corr_ref
    assert recovery_pct >= 99.99, (
        f"{name} CCSD(T) correlation recovery {recovery_pct:.4f}% < 99.99% "
        f"(gdft={e_corr_gdft:.7f} vs PySCF={e_corr_ref:.7f} Ha)"
    )


@pytest.mark.slow
def test_c6h6_ccsd_t_correlation_recovery_9999_pyscf() -> None:
    """Default DLPNO-CCSD(T1) recovers at least 99.985% of canonical CCSD(T) correlation on benzene/cc-pVDZ."""
    g16 = _g16_bin()
    c6h6 = (
        "C 1.396 0.0 0.0\nC 0.698 1.209 0.0\nC -0.698 1.209 0.0\n"
        "C -1.396 0.0 0.0\nC -0.698 -1.209 0.0\nC 0.698 -1.209 0.0\n"
        "H 2.481 0.0 0.0\nH 1.2405 2.1486 0.0\nH -1.2405 2.1486 0.0\n"
        "H -2.481 0.0 0.0\nH -1.2405 -2.1486 0.0\nH 1.2405 -2.1486 0.0"
    )
    _, e_corr_ref = _pyscf_sp_ccsdt(c6h6, "cc-pvdz")
    out = _run_g16(
        g16, f"%nprocshared=8\n#p ccsd(t)/cc-pvdz sp\n\nc6h6\n\n0 1\n{c6h6}\n\n"
    )
    e_hf = _extract_last(out, r"SCF Done:.*?=\s*([+-]?\d+\.\d+)")
    e_tot = _extract_last(out, r"CCSD\(T\)=\s*([+-]?\d+\.\d+)")
    e_corr_gdft = e_tot - e_hf
    recovery_pct = 100.0 * e_corr_gdft / e_corr_ref
    assert recovery_pct >= 99.985, (
        f"C6H6 CCSD(T) correlation recovery {recovery_pct:.4f}% < 99.985% "
        f"(gdft={e_corr_gdft:.7f} vs PySCF={e_corr_ref:.7f} Ha)"
    )


def test_dlpno_ccsdt1_conjugated_hcn_dimer_recovery_pyscf() -> None:
    """Two-tier DLPNO-CCSD(T1) recovers >= 99.99% of canonical CCSD(T) correlation on conjugated HCN dimer/cc-pVDZ."""
    g16 = _g16_bin()
    hcn2 = (
        "N 0.0 0.0 -2.65\nC 0.0 0.0 -1.50\nH 0.0 0.0 -0.43\n"
        "N 0.0 0.0  1.75\nC 0.0 0.0  2.90\nH 0.0 0.0  3.97"
    )
    _, e_corr_ref = _pyscf_sp_ccsdt(hcn2, "cc-pvdz")
    out = _run_g16(
        g16, f"%nprocshared=4\n#p ccsd(t)/cc-pvdz sp\n\nhcn2\n\n0 1\n{hcn2}\n\n"
    )
    e_hf = _extract_last(out, r"SCF Done:.*?=\s*([+-]?\d+\.\d+)")
    e_tot = _extract_last(out, r"CCSD\(T\)=\s*([+-]?\d+\.\d+)")
    e_corr_gdft = e_tot - e_hf
    recovery_pct = 100.0 * e_corr_gdft / e_corr_ref
    assert recovery_pct >= 99.99, (
        f"HCN dimer CCSD(T) recovery {recovery_pct:.4f}% < 99.99% "
        f"(gdft={e_corr_gdft:.7f} vs PySCF={e_corr_ref:.7f} Ha)"
    )
    assert abs(e_corr_gdft - e_corr_ref) * HA2KCAL < 0.1


def test_dlpno_ccsdt1_local_aux_h2o3_pyscf() -> None:
    """Local auxiliary fitting domains (use_loc_aux=1 on 3-water chain, aug-cc-pVDZ, naux >= 250) match PySCF CCSD(T)."""
    g16 = _g16_bin()
    h2o3 = (
        "O  0.0 0.0 -4.0000\nH  0.0 0.7572 -4.5865\nH  0.0 -0.7572 -4.5865\n"
        "O  0.0 0.0  0.0000\nH  0.0 0.7572 -0.5865\nH  0.0 -0.7572 -0.5865\n"
        "O  0.0 0.0  4.0000\nH  0.0 0.7572  3.4135\nH  0.0 -0.7572  3.4135"
    )
    _, e_corr_ref = _pyscf_sp_ccsdt(h2o3, "aug-cc-pvdz")
    out = _run_g16(
        g16, f"%nprocshared=4\n#p ccsd(t)/aug-cc-pvdz sp\n\nh2o3\n\n0 1\n{h2o3}\n\n"
    )
    e_hf = _extract_last(out, r"SCF Done:.*?=\s*([+-]?\d+\.\d+)")
    e_tot = _extract_last(out, r"CCSD\(T\)=\s*([+-]?\d+\.\d+)")
    e_corr_gdft = e_tot - e_hf
    recovery_pct = 100.0 * e_corr_gdft / e_corr_ref
    err_kcal = abs(e_corr_gdft - e_corr_ref) * HA2KCAL
    assert recovery_pct >= 99.985, (
        f"(H2O)3/aug-cc-pVDZ local-aux CCSD(T) recovery {recovery_pct:.4f}% < 99.985% "
        f"(gdft={e_corr_gdft:.7f} vs PySCF={e_corr_ref:.7f} Ha, err={err_kcal:.4f} kcal/mol)"
    )
    assert err_kcal < 0.15, (
        f"(H2O)3/aug-cc-pVDZ local-aux CCSD(T) error {err_kcal:.4f} kcal/mol >= 0.15"
    )
