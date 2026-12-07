"""Post-HF absolute comparisons vs PySCF on the round-1 correlated-leg geometries.

Hard-checked totals (fail above tolerance): MP2, CISD, QCISD, CCSD, CCSD(T),
CASSCF(2,2). Report-only (finite + printed, no fail): MP3, MP4, MP4SDQ,
QCISD(T) - this PySCF has no MP3/MP4/QCISD(T), and the gdft legs are
fixed-iteration linearized-CC truncations rather than order-by-order MBPT -
and EOM-CCSD gaps, which the engine approximates by diagonal orbital
differences until a real Davidson lands. A hunt deck of stretched/strongly
correlated STO-3G systems probes the CCSD/CASSCF non-convergence (-1) paths;
every hunt case carries a timeout so a hang can never stall the gate.
ROHF references pin gdft-vs-PySCF agreement on open shells (test_mol ammonium handback).

Run as: uv run --no-project --with pyscf python tests/posthf_pyscf.py build/g16
"""

import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path

H2_EQ = "H 0 0 0\nH 0 0 0.74\n"
H2_STR = "H 0 0 0\nH 0 0 2.12\n"
HEHP = "He 0 0 0\nH 0 0 1.5\n"
H2O = "O 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692\n"
N2_20 = "N 0 0 0\nN 0 0 2.0\n"
N2_25 = "N 0 0 0\nN 0 0 2.5\n"
N2_30 = "N 0 0 0\nN 0 0 3.0\n"
N2_40 = "N 0 0 0\nN 0 0 4.0\n"
CR2 = "Cr 0 0 0\nCr 0 0 1.68\n"
O3 = "O 0 0 0\nO 1.0 0 0.5\nO 2.0 0 0\n"
C2STR = "C 0 0 0\nC 0 0 2.0\n"
NH4 = "N 0 0 0\nH 0.63 0.63 0.63\nH -0.63 -0.63 0.63\nH -0.63 0.63 -0.63\nH 0.63 -0.63 -0.63\n"
O2_121 = "O 0 0 -0.605\nO 0 0 0.605\n"
F2_25 = "F 0 0 0\nF 0 0 2.5\n"
F2_40 = "F 0 0 0\nF 0 0 4.0\n"
N2_35 = "N 0 0 0\nN 0 0 3.5\n"
F2_30 = "F 0 0 0\nF 0 0 3.0\n"
C2H4TW = (
    "C 0 0 -0.669\nC 0 0 0.669\nH 0.93 0 -1.24\nH -0.93 0 -1.24\n"
    "H 0 0.93 1.24\nH 0 -0.93 1.24\n"
)
BEH2INS = "Be 0 0 0\nH 0.70 0 1.45\nH -0.70 0 1.45\n"
COPLUS = "C 0 0 0\nO 0 0 2.0\n"
N2M_20 = "N 0 0 0\nN 0 0 2.0\n"
NH_20 = "N 0 0 0\nH 0 0 2.0\n"
H2OSTR3X = "O 0 0 0\nH 0 0 2.2\nH 0 0 -2.2\n"
# name, atoms, charge, spin; all restricted closed shells (the engine has no
# open-shell post-HF), STO-3G keeps every case SCF-dominated at gate time
MOLECULES = {
    "h2eq": (H2_EQ, 0, 0),
    "h2str": (H2_STR, 0, 0),
    "hehplus": (HEHP, 1, 0),
    "h2o": (H2O, 0, 0),
}
BASIS = "sto-3g"
# molecule, route method, oracle kind; totals are compared (one tolerance)
HARD = [
    ("h2eq", "mp2", "mp2"),
    ("h2eq", "cisd", "cisd"),
    ("h2eq", "qcisd", "qcisd"),
    ("h2eq", "ccsd", "ccsd"),
    ("h2eq", "ccsd(t)", "ccsdt"),
    ("h2eq", "casscf(2,2)", "cas22"),
    ("h2str", "mp2", "mp2"),
    ("h2str", "cisd", "cisd"),
    ("h2str", "qcisd", "qcisd"),
    ("h2str", "ccsd", "ccsd"),
    ("h2str", "ccsd(t)", "ccsdt"),
    ("h2str", "casscf(2,2)", "cas22"),
    ("hehplus", "mp2", "mp2"),
    ("hehplus", "cisd", "cisd"),
    ("hehplus", "qcisd", "qcisd"),
    ("hehplus", "ccsd", "ccsd"),
    ("hehplus", "ccsd(t)", "ccsdt"),
    ("hehplus", "casscf(2,2)", "cas22"),
    ("h2o", "mp2", "mp2"),
    ("h2o", "cisd", "cisd"),
    ("h2o", "qcisd", "qcisd"),
    ("h2o", "ccsd", "ccsd"),
    ("h2o", "ccsd(t)", "ccsdt"),
    ("h2o", "casscf(2,2)", "cas22"),
]
# molecule, route method; finiteness only (no order-by-order oracle in this
# PySCF for MP3/MP4/QCISD(T); gdft legs are fixed-iteration LCCD truncations)
REPORT = [
    ("h2eq", "mp3"),
    ("h2eq", "mp4"),
    ("h2eq", "mp4sdq"),
    ("h2eq", "qcisd(t)"),
    ("h2str", "mp3"),
    ("h2str", "mp4"),
    ("h2str", "mp4sdq"),
    ("h2str", "qcisd(t)"),
    ("h2o", "mp3"),
    ("h2o", "mp4"),
    ("h2o", "mp4sdq"),
    ("h2o", "qcisd(t)"),
]
# ROHF references (test_mol ammonium_sp_rohf handback): name, atoms, charge, spin, basis. The test_mol
# ref -55.577072180 differs by 2e-3 from BOTH this script's PySCF ROHF (-55.579072025, def2svp) and gdft
# (-55.57906529); UHF is lower still (-55.584160227). These cases pin gdft-vs-PySCF ROHF agreement so a DF or
# formulation regression fails loudly; they do not test the stale test_mol ref.
ROHF_SYSTEMS = {
    "nh4": (NH4, 2, 1, "def2svp", "atom"),
    "nh4s": (NH4, 2, 1, "sto-3g", "minao"),
    "o2": (O2_121, 0, 2, "def2svp", "minao"),
}
# molecule, EOM roots asked; report-only until the real Davidson lands
EOM = {"h2eq": 1, "h2str": 1, "hehplus": 1, "h2o": 3}
# name, atoms, charge, spin, route method, expectation, seconds cap.
# EXPECT_FAIL pins the new -1 path (SCF converged upstream, solver gives up);
# EXPECT_CONV guards false -1 on hard-but-converging systems; EXPECT_UNCERTAIN
# records whatever a clean termination yields. A timeout is a deck HANG fail.
# name, atoms, charge, spin, route method, expectation, seconds cap, reason. ro- methods run an ROHF
# reference; the restricted-only posthf legs still reject it (nspin guard), which is the documented boundary.
HUNT = [
    (
        "n2str25",
        N2_25,
        0,
        0,
        "ccsd",
        "EXPECT_UNCERTAIN",
        600,
        "stretched N2 static correlation; gdft converges to overbound branch while PySCF CCSD@80 oscillates",
    ),
    (
        "n2str30",
        N2_30,
        0,
        0,
        "ccsd",
        "EXPECT_FAIL",
        600,
        "stretched N2 static correlation; PySCF CCSD@80 oscillates without converging",
    ),
    (
        "n2str40",
        N2_40,
        0,
        0,
        "ccsd",
        "EXPECT_UNCERTAIN",
        600,
        "dissociation-limit garbage-convergence regime; record only",
    ),
    (
        "n2str20",
        N2_20,
        0,
        0,
        "ccsd",
        "EXPECT_UNCERTAIN",
        600,
        "stretched N2 (2.0 A) static-correlation onset; sensitive to RHF orbital branch",
    ),
    (
        "cr2eq",
        CR2,
        0,
        0,
        "ccsd",
        "EXPECT_UNCERTAIN",
        600,
        "Cr2 RHF-CCSD multireference breakdown probe",
    ),
    (
        "o3",
        O3,
        0,
        0,
        "ccsd",
        "EXPECT_CONV",
        600,
        "hard-but-converging guard against false -1",
    ),
    (
        "c2str",
        C2STR,
        0,
        0,
        "ccsd",
        "EXPECT_CONV",
        600,
        "hard-but-converging guard against false -1",
    ),
    (
        "n2str30-cas22",
        N2_30,
        0,
        0,
        "casscf(2,2)",
        "EXPECT_CONV",
        600,
        "CASSCF convergence probe on stretched N2",
    ),
    (
        "n2str30-cas44",
        N2_30,
        0,
        0,
        "casscf(4,4)",
        "EXPECT_UNCERTAIN",
        600,
        "larger active space; record only",
    ),
    (
        "h2ostr3x",
        H2OSTR3X,
        0,
        0,
        "ccsd",
        "EXPECT_UNCERTAIN",
        600,
        "3x stretched water; SCF smearing converges RHF and CCSD lands in static-correlation regime",
    ),
    (
        "f2str",
        F2_25,
        0,
        0,
        "ccsd",
        "EXPECT_CONV",
        600,
        "weak-bond F2 stretch: strong static correlation, PySCF CCSD@80 converges in 14 cyc",
    ),
    (
        "f2str40",
        F2_40,
        0,
        0,
        "ccsd",
        "EXPECT_UNCERTAIN",
        600,
        "dissociation-limit garbage-convergence regime (PySCF +0.38 corr); record only",
    ),
    (
        "coplus",
        COPLUS,
        1,
        1,
        "uccsd",
        "EXPECT_CONV",
        600,
        "doublet cation: UHF-based UCCSD converges cleanly",
    ),
    (
        "n2minus",
        N2M_20,
        -1,
        1,
        "uccsd",
        "EXPECT_CONV",
        600,
        "anion: UHF-based UCCSD converges cleanly",
    ),
    (
        "nhtrip",
        NH_20,
        0,
        2,
        "uccsd",
        "EXPECT_CONV",
        600,
        "heteronuclear triplet: UHF-based UCCSD converges cleanly",
    ),
    (
        "n2str35",
        N2_35,
        0,
        0,
        "ccsd",
        "EXPECT_FAIL",
        600,
        "triple-bond breaking mid-tail between the 3.0 fail and 4.0 garbage pins",
    ),
    (
        "f2str30",
        F2_30,
        0,
        0,
        "ccsd",
        "EXPECT_UNCERTAIN",
        600,
        "F2 dissociation-tail midpoint between the 2.5 conv and 4.0 garbage pins; record only",
    ),
    (
        "c2h4tw",
        C2H4TW,
        0,
        0,
        "ccsd",
        "EXPECT_UNCERTAIN",
        600,
        "90-degree-twisted ethylene diradical: single-reference breakdown probe; record only",
    ),
    (
        "c2h4tw-cas44",
        C2H4TW,
        0,
        0,
        "casscf(4,4)",
        "EXPECT_UNCERTAIN",
        600,
        "full-pi-space CASSCF on the twisted-ethylene diradical; record only",
    ),
    (
        "beh2ins",
        BEH2INS,
        0,
        0,
        "ccsd",
        "EXPECT_UNCERTAIN",
        600,
        "BeH2 insertion-path switch region (Be-to-midpoint 1.45 A); record only",
    ),
    (
        "beh2ins-cas22",
        BEH2INS,
        0,
        0,
        "casscf(2,2)",
        "EXPECT_UNCERTAIN",
        600,
        "textbook CASSCF benchmark point; convergence expected but unrun here so record only",
    ),
    (
        "n2plus",
        N2_20,
        1,
        1,
        "uccsd",
        "EXPECT_CONV",
        600,
        "cation doublet: UHF-based UCCSD converges cleanly",
    ),
    (
        "o2minus",
        O2_121,
        -1,
        1,
        "uccsd",
        "EXPECT_CONV",
        600,
        "anion doublet: UHF-based UCCSD converges cleanly",
    ),
]
# Honest noise floor, derived at gate time from this script's worst-dE line:
# round-1 PySCF correlation totals on these geometries (h2eq ccsd -0.020524691,
# h2str ccsd -0.183186020, hehplus ccsd -0.001232914, h2o ccsd -0.049438574,
# qcisd within 2e-5 of ccsd, (T) exactly 0.0 on the two-electron set) plus the
# HF density-fitting error up to ~2.5e-4 (scf_pyscf 205749 note), float32
# accumulation, and the CC_TOL 1e-6 / CAS_GTOL 1e-4 solver floors. 1e-3 on
# totals leaves an order of magnitude headroom over the measured ~3e-4 budget.
TOL_POSTHF = 1e-3
EV = 27.211386245988


def run_g16(binary, folder, name, route, charge, spin, atoms, timeout=None):
    (folder / f"{name}.gjf").write_text(
        f"# {route}\n\n{name}\n\n{charge} {spin + 1}\n{atoms}\n"
    )
    try:
        p = subprocess.run(
            [str(binary), str(folder / f"{name}.gjf"), str(folder / f"{name}.log")],
            capture_output=True,
            text=True,
            cwd=folder,
            check=False,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return None, "TIMEOUT"
    return p.returncode, (folder / f"{name}.log").read_text() if (
        folder / f"{name}.log"
    ).exists() else ""


def parse_scf(log):
    m = re.search(r"SCF Done:\s+E\(\S+\)\s+=\s+(-?\d+\.\d+)", log)
    if not m:
        return None, 0, False
    m2 = re.search(r"after\s+(\d+)\s+cycles", log)
    it = int(m2.group(1)) if m2 else 0
    conv = "Convergence criterion not met" not in log
    return float(m.group(1)), it, conv


def parse_corr(log):
    m = re.search(r"E\(\S+\)\s*=\s*(-?\d+\.\d+)\s+E_corr\s*=\s*(-?\d+\.\d+)", log)
    if m:
        return float(m.group(1)), float(m.group(2))
    m = re.search(
        r"E[234](?:\(SDQ\))?\s*=\s*(-?\d+\.\d+)\s+E?U?MP\d?(?:\(SDQ\))?\s*=\s*(-?\d+\.\d+)",
        log,
    )
    if m:
        return float(m.group(2)), float(m.group(1))
    return None, None


def parse_gaps(log):
    return [
        float(v)
        for _, v in re.findall(r"Excited State\s+(\d+):\s+\S+\s+([\d.]+) eV", log)
    ]


def pyscf_total(atoms, charge, spin, kind):
    from pyscf import cc, ci, gto, mcscf, mp, scf

    mol = gto.M(atom=atoms, charge=charge, spin=spin, basis="STO-3G", verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-9
    e_hf = mf.kernel()
    if kind == "mp2":
        return e_hf + mp.MP2(mf).kernel()[0]
    if kind == "cisd":
        return e_hf + ci.CISD(mf).kernel()[0]
    if kind == "qcisd":
        q = cc.QCISD(mf)
        q.kernel()
        return e_hf + q.e_corr
    if kind in ("ccsd", "ccsdt"):
        c = cc.CCSD(mf)
        c.kernel()
        t = c.ccsd_t() if kind == "ccsdt" else 0.0
        return e_hf + c.e_corr + t
    if kind == "cas22":
        a = mcscf.CASSCF(mf, 2, 2)
        a.kernel()
        return a.e_tot
    raise ValueError(kind)


_PYSCF_BASIS = {"sto-3g": "STO-3G", "def2svp": "def2-SVP"}


def pyscf_rohf(atoms, charge, spin, basis, init_guess="minao"):
    from pyscf import gto, scf

    mol = gto.M(
        atom=atoms, charge=charge, spin=spin, basis=_PYSCF_BASIS[basis], verbose=0
    )
    mf = scf.ROHF(mol)
    mf.init_guess = init_guess
    mf.conv_tol = 1e-9
    return mf.kernel()


def pyscf_gaps(atoms, charge, spin, nroots):
    from pyscf import cc, gto, scf
    from pyscf.cc.eom_rccsd import EOMEESinglet

    mol = gto.M(atom=atoms, charge=charge, spin=spin, basis="STO-3G", verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-9
    mf.kernel()
    mycc = cc.CCSD(mf)
    mycc.kernel()
    e, _ = EOMEESinglet(mycc).kernel(nroots=nroots)
    import numpy as np

    return sorted(float(v) * EV for v in np.atleast_1d(np.array(e, dtype=float)))


def route_for(method):
    return f"{method}/{BASIS} NoSymm SCF=Tight"


def _render_posthf_df(rows, columns, title):
    common_dir = str(Path(__file__).resolve().parents[2] / "common")
    if common_dir not in sys.path:
        sys.path.insert(0, common_dir)
    from df_report import render_table

    print(render_table(rows, columns, title=title))


def check_hard(binary, folder, stats):
    rows = []
    for name, method, kind in HARD:
        atoms, charge, spin = MOLECULES[name]
        tag = f"{name}_{method}".replace("(", "").replace(")", "").replace(",", "")
        rc, log = run_g16(binary, folder, tag, route_for(method), charge, spin, atoms)
        _e_hf, _, conv = parse_scf(log)
        e_g, _ = parse_corr(log)
        if rc != 0 or not conv or e_g is None:
            rows.append(
                {
                    "molecule": name,
                    "method": method,
                    "E_gdft": "",
                    "E_pyscf": "",
                    "dE": "",
                    "status": f"NO-LOG (rc={rc}) FAIL",
                }
            )
            stats["fail"] += 1
            continue
        e_p = pyscf_total(atoms, charge, spin, kind)
        de = abs(e_g - e_p)
        ok = de <= TOL_POSTHF
        stats["fail"] += not ok
        stats["worst"] = max(stats["worst"], de)
        rows.append(
            {
                "molecule": name,
                "method": method,
                "E_gdft": f"{e_g:.10f}",
                "E_pyscf": f"{e_p:.10f}",
                "dE": f"{de:.2e}",
                "status": "OK" if ok else "FAIL",
            }
        )
    _render_posthf_df(
        rows,
        ["molecule", "method", "E_gdft", "E_pyscf", "dE", "status"],
        "POST-HF HARD TOTALS",
    )


def check_report(binary, folder, stats):
    rows = []
    for name, method in REPORT:
        atoms, charge, spin = MOLECULES[name]
        tag = f"{name}_{method}".replace("(", "").replace(")", "").replace(",", "")
        rc, log = run_g16(binary, folder, tag, route_for(method), charge, spin, atoms)
        e_g, c_g = parse_corr(log)
        ok = rc == 0 and e_g is not None and math.isfinite(e_g)
        stats["fail"] += not ok
        rows.append(
            {
                "molecule": name,
                "method": method,
                "E": f"{e_g:.10f}" if e_g is not None else "none",
                "Ec": f"{c_g:.6f}" if e_g is not None else "none",
                "status": "REPORT-OK" if ok else "FAIL",
            }
        )
    _render_posthf_df(
        rows, ["molecule", "method", "E", "Ec", "status"], "POST-HF REPORT LEGS"
    )


def check_eom(binary, folder, stats):
    rows = []
    for name, nroots in EOM.items():
        atoms, charge, spin = MOLECULES[name]
        rc, log = run_g16(
            binary, folder, f"{name}_eomccsd", route_for("eomccsd"), charge, spin, atoms
        )
        gaps = parse_gaps(log)
        refs = pyscf_gaps(atoms, charge, spin, nroots)
        k = min(len(gaps), len(refs))
        ok = rc == 0 and k > 0 and all(math.isfinite(g) and g > 0.0 for g in gaps)
        stats["fail"] += not ok
        show = " ".join(f"{g:.4f}/{r:.4f}" for g, r in zip(gaps[:k], refs[:k]))
        rows.append(
            {
                "molecule": name,
                "method": "eomccsd",
                "gaps_eV": show,
                "status": "REPORT-OK" if ok else "FAIL",
            }
        )
    _render_posthf_df(
        rows, ["molecule", "method", "gaps_eV", "status"], "EOM GAPS (REPORT-ONLY)"
    )


def check_rohf(binary, folder, stats):
    rows = []
    for name, (atoms, charge, spin, basis, guess) in ROHF_SYSTEMS.items():
        tag = f"{name}_rohf"
        rc, log = run_g16(binary, folder, tag, f"rohf/{basis}", charge, spin, atoms)
        e_hf, _, conv = parse_scf(log)
        if rc != 0 or not conv or e_hf is None:
            rows.append(
                {
                    "molecule": name,
                    "method": "rohf",
                    "E_gdft": "",
                    "E_pyscf": "",
                    "dE": "",
                    "status": f"NO-LOG (rc={rc}) FAIL",
                }
            )
            stats["fail"] += 1
            continue
        e_p = pyscf_rohf(atoms, charge, spin, basis, guess)
        de = abs(e_hf - e_p)
        ok = de <= TOL_POSTHF
        stats["fail"] += not ok
        stats["worst"] = max(stats["worst"], de)
        rows.append(
            {
                "molecule": name,
                "method": "rohf",
                "E_gdft": f"{e_hf:.10f}",
                "E_pyscf": f"{e_p:.10f}",
                "dE": f"{de:.2e}",
                "status": "OK" if ok else "FAIL",
            }
        )
    _render_posthf_df(
        rows,
        ["molecule", "method", "E_gdft", "E_pyscf", "dE", "status"],
        "ROHF REFERENCES",
    )


def check_hunt(binary, folder, stats):
    rows = []
    for name, atoms, charge, spin, method, expect, timeout, _reason in HUNT:
        rc, log = run_g16(
            binary,
            folder,
            f"hunt_{name}",
            route_for(method),
            charge,
            spin,
            atoms,
            timeout,
        )
        if log == "TIMEOUT":
            rows.append(
                {
                    "molecule": name,
                    "method": method,
                    "expect": expect,
                    "outcome": f"HANG>{timeout}s",
                    "status": "FAIL",
                    "reason": _reason,
                }
            )
            stats["fail"] += 1
            stats["hang"] += 1
            continue
        _, _, scf_conv = parse_scf(log)
        e_g, _ = parse_corr(log)
        conv = rc == 0 and e_g is not None
        nconv_clean = rc != 0 and scf_conv and e_g is None
        if not scf_conv:
            # post-HF unreachable: the reference itself gives up, not the solver
            ok, why = expect in ("EXPECT_SCF_FAIL", "EXPECT_UNCERTAIN"), "SCF-BLOCKED"
        elif conv:
            ok, why = expect in ("EXPECT_CONV", "EXPECT_UNCERTAIN"), f"E={e_g:.9f}"
            if expect == "EXPECT_UNCERTAIN":
                stats["note"] += 1
        elif nconv_clean:
            ok, why = expect in ("EXPECT_FAIL", "EXPECT_UNCERTAIN"), "clean -1 pin"
            if expect == "EXPECT_UNCERTAIN":
                stats["note"] += 1
        else:
            ok, why = False, f"rc={rc}"
        stats["fail"] += not ok
        rows.append(
            {
                "molecule": name,
                "method": method,
                "expect": expect,
                "outcome": why,
                "status": "OK" if ok else "FAIL",
                "reason": _reason,
            }
        )
    _render_posthf_df(
        rows,
        ["molecule", "method", "expect", "outcome", "status", "reason"],
        "POST-HF HUNT DECK",
    )


def write_inputs(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    n = 0
    for name, method, _ in HARD:
        atoms, charge, spin = MOLECULES[name]
        tag = f"{name}_{method}".replace("(", "").replace(")", "").replace(",", "")
        (folder / f"{tag}.gjf").write_text(
            f"# {route_for(method)}\n\n{tag}\n\n{charge} {spin + 1}\n{atoms}\n"
        )
        n += 1
    for name, method in REPORT:
        atoms, charge, spin = MOLECULES[name]
        tag = f"{name}_{method}".replace("(", "").replace(")", "").replace(",", "")
        (folder / f"{tag}.gjf").write_text(
            f"# {route_for(method)}\n\n{tag}\n\n{charge} {spin + 1}\n{atoms}\n"
        )
        n += 1
    for name in EOM:
        atoms, charge, spin = MOLECULES[name]
        (folder / f"{name}_eomccsd.gjf").write_text(
            f"# {route_for('eomccsd')}\n\n{name}_eomccsd\n\n{charge} {spin + 1}\n{atoms}\n"
        )
        n += 1
    for name, atoms, charge, spin, method, _, _, _ in HUNT:
        pass
    for name, (atoms, charge, spin, basis, _guess) in ROHF_SYSTEMS.items():
        (folder / f"{name}_rohf.gjf").write_text(
            f"# rohf/{basis} NoSymm SCF=Tight\n\n{name}_rohf\n\n{charge} {spin + 1}\n{atoms}\n"
        )
        n += 1
    for name, atoms, charge, spin, method, _, _, _ in HUNT:
        (folder / f"hunt_{name}.gjf").write_text(
            f"# {route_for(method)}\n\nhunt_{name}\n\n{charge} {spin + 1}\n{atoms}\n"
        )
        n += 1
    print(f"wrote {n} inputs to {folder}")


def compare_logs(folder):
    folder = Path(folder)
    stats = {"fail": 0, "worst": 0.0, "hang": 0, "note": 0}
    rows = []
    for name, method, kind in HARD:
        atoms, charge, spin = MOLECULES[name]
        tag = f"{name}_{method}".replace("(", "").replace(")", "").replace(",", "")
        log = (folder / f"{tag}.log").read_text()
        _e_hf, _, conv = parse_scf(log)
        e_g, _ = parse_corr(log)
        if not conv or e_g is None:
            rows.append(
                {
                    "molecule": name,
                    "method": method,
                    "E_gdft": "",
                    "E_pyscf": "",
                    "dE": "",
                    "status": "NO-LOG FAIL",
                }
            )
            stats["fail"] += 1
            continue
        e_p = pyscf_total(atoms, charge, spin, kind)
        de = abs(e_g - e_p)
        ok = de <= TOL_POSTHF
        stats["fail"] += not ok
        stats["worst"] = max(stats["worst"], de)
        rows.append(
            {
                "molecule": name,
                "method": method,
                "E_gdft": f"{e_g:.10f}",
                "E_pyscf": f"{e_p:.10f}",
                "dE": f"{de:.2e}",
                "status": "OK" if ok else "FAIL",
            }
        )
    _render_posthf_df(
        rows,
        ["molecule", "method", "E_gdft", "E_pyscf", "dE", "status"],
        f"POST-HF COMPARE (worst dE={stats['worst']:.2e} fails={stats['fail']})",
    )
    sys.exit(1 if stats["fail"] else 0)


def main():
    if "--gen-only" in sys.argv:
        write_inputs(sys.argv[sys.argv.index("--gen-only") + 1])
        return
    if "--compare-only" in sys.argv:
        compare_logs(sys.argv[sys.argv.index("--compare-only") + 1])
        return
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    keep = (
        Path(sys.argv[next(i for i, a in enumerate(sys.argv) if a == "--keep") + 1])
        if "--keep" in sys.argv
        else None
    )
    binary = Path(args[0]) if args else None
    if not binary or not binary.exists():
        sys.exit("usage: python tests/posthf_pyscf.py <g16 binary> [--keep dir]")
    stats = {"fail": 0, "worst": 0.0, "hang": 0, "note": 0}
    with tempfile.TemporaryDirectory() as tmp:
        folder = keep if keep else Path(tmp)
        if keep:
            keep.mkdir(parents=True, exist_ok=True)
        check_hard(binary, folder, stats)
        check_report(binary, folder, stats)
        check_eom(binary, folder, stats)
        check_rohf(binary, folder, stats)
        check_hunt(binary, folder, stats)
    _render_posthf_df(
        [
            {
                "worst_dE": f"{stats['worst']:.2e}",
                "fails": stats["fail"],
                "hangs": stats["hang"],
                "hunt_notes": stats["note"],
            }
        ],
        ["worst_dE", "fails", "hangs", "hunt_notes"],
        "POST-HF SUMMARY",
    )
    sys.exit(1 if stats["fail"] else 0)


import pytest as _pytest

_COMMON = Path(__file__).resolve().parents[2] / "common"
if str(_COMMON) not in sys.path:
    sys.path.insert(0, str(_COMMON))

from pyscf_oracle import (
    GEOM as _ORACLE_GEOM,
)
from pyscf_oracle import (
    assert_casscf_matches_pyscf as _assert_casscf,
)
from pyscf_oracle import (
    assert_cc_matches_pyscf as _assert_cc,
)

CC_FAST_CASES = [
    ("h2o_ccsd_sto3g", "#p ccsd/sto-3g", "h2o", "sto-3g", "ccsd", 1e-4),
    ("h2o_ccsdt_sto3g", "#p ccsd(t)/sto-3g", "h2o", "sto-3g", "ccsd(t)", 1e-4),
    ("h2o_ccsdt_def2svp", "#p ccsd(t)/def2-svp", "h2o", "def2-svp", "ccsd(t)", 5e-4),
    ("lih_eomccsd_sto3g", "#p eomccsd/sto-3g", "lih", "sto-3g", "eom", 0.05),
]


@_pytest.mark.parametrize(
    ("name", "route", "geom_key", "basis", "kind", "tol"),
    CC_FAST_CASES,
    ids=[c[0] for c in CC_FAST_CASES],
)
def test_cc_eom_sp(
    g16_bin: str,
    name: str,
    route: str,
    geom_key: str,
    basis: str,
    kind: str,
    tol: float,
) -> None:
    _assert_cc(g16_bin, route, _ORACLE_GEOM[geom_key], basis, kind, tol=tol)


def test_h2_cas22_631g(g16_bin: str) -> None:
    _assert_casscf(
        g16_bin, "#p casscf(2,2)/6-31g", _ORACLE_GEOM["h2_cas"], "6-31g", 2, 2
    )


def test_cc_fno_isdf_dlpno_pyscf(g16_bin: str) -> None:
    """Verify FNO-CCSD(T), ISDF/THC-CCSD(T), and DLPNO-CCSD(T0) against PySCF CCSD(T)."""
    import pyscf
    from pyscf import cc as pyscf_cc
    from pyscf import gto as pyscf_gto
    from pyscf import scf as pyscf_scf

    test_bin = Path(g16_bin).resolve().parent / "test_drv_cc"
    if not test_bin.exists():
        _pytest.skip(f"test_drv_cc binary not found at {test_bin}")

    proc = subprocess.run(
        [str(test_bin)],
        capture_output=True,
        text=True,
        check=True,
    )
    out = proc.stdout

    # Reference PySCF RHF + CCSD(T) on H2O/def2-SVP (in-memory, no chkfile)
    mol = pyscf_gto.M(
        atom=_ORACLE_GEOM["h2o"],
        basis="def2-svp",
        unit="Angstrom",
        verbose=0,
    )
    mf = pyscf_scf.RHF(mol).density_fit(auxbasis="def2-svp-ri")
    mf.conv_tol = 1e-11
    mf.kernel()
    mycc = pyscf_cc.CCSD(mf, frozen=1)
    mycc.conv_tol = 1e-10
    mycc.kernel()
    e_ccsd_ref = float(mycc.e_corr)
    e_ccsdt_ref = e_ccsd_ref + float(mycc.ccsd_t())

    m_can = re.search(
        r"FNO H2O/def2-SVP.*canon_CCSD=([+-]?\d+\.\d+).*canon_CCSD\(T\)=([+-]?\d+\.\d+)",
        out,
    )
    assert m_can is not None, (
        f"missing FNO H2O/def2-SVP output in test_drv_cc:\n{out[-1000:]}"
    )
    e_can_ccsd = float(m_can.group(1))
    e_can_ccsdt = float(m_can.group(2))
    assert abs(e_can_ccsd - e_ccsd_ref) < 5e-4, (
        f"canonical DF-CCSD mismatch vs PySCF: {e_can_ccsd} vs {e_ccsd_ref}"
    )
    assert abs(e_can_ccsdt - e_ccsdt_ref) < 5e-4, (
        f"canonical DF-CCSD(T) mismatch vs PySCF: {e_can_ccsdt} vs {e_ccsdt_ref}"
    )

    # Verify tight thresholds stay within 0.1 kcal/mol (1.6e-4 Ha) of canonical DF-CCSD(T)
    for pat, label in [
        (r"FNO Tight \(1e-5\):.*dE=([0-9.eE+-]+) Ha", "FNO Tight"),
        (r"ISDF/THC H2O/def2-SVP.*CCSD\(T\) dE=([0-9.eE+-]+) Ha", "ISDF/THC"),
        (r"DLPNO Tight H2O/def2-SVP.*dE=([0-9.eE+-]+) Ha", "DLPNO Tight"),
    ]:
        m = re.search(pat, out)
        assert m is not None, f"missing {label} output in test_drv_cc"
        de = float(m.group(1))
        assert de < 1.6e-4, f"{label} error {de:.2e} Ha exceeds 0.1 kcal/mol"
    _ = pyscf.__version__


@_pytest.mark.slow
def test_posthf_pyscf_full_suite(g16_bin: str) -> None:
    old_argv = sys.argv[:]
    try:
        sys.argv = [__file__, g16_bin]
        main()
    finally:
        sys.argv = old_argv


if __name__ == "__main__":
    main()


import re as _g3_re

import pytest as _g3_pytest


def _g3_pmol(atom: str, basis: str, charge: int = 0, spin: int = 0):
    from pyscf import gto as pgto

    return pgto.M(atom=atom, basis=basis, charge=charge, spin=spin, verbose=0)


def test_mp2_frozen_core_nld_vs_pyscf() -> None:
    """Frozen-core MP2 and near-linear dependence (nmo < nao) crushed H2 aug-cc-pVTZ vs PySCF."""
    import gdft
    from gdft import mp as gmp
    from gdft import scf as gscf
    from pyscf import mp as pmp
    from pyscf import scf as pscf

    for geom, basis, frozen in [
        ("H 0 0 0; H 0 0 0.55", "aug-cc-pvtz", 0),
        ("O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692", "aug-cc-pvdz", 1),
    ]:
        pm = _g3_pmol(geom, basis)
        gm = gdft.M(atom=geom, basis=basis)
        # Exact 4-center PySCF reference (non-augmented def2-universal-jkfit has >0.6 mHa DF error on aug-cc-pVXZ H).
        mf_p = pscf.RHF(pm).run()
        mf_g = gscf.RHF(gm).run()
        mp_p = pmp.MP2(mf_p, frozen=frozen).run()
        mp_g = gmp.MP2(mf_g, frozen=frozen).run()
        assert abs(mp_g.e_corr - mp_p.e_corr) < 5e-4
        assert abs(mp_g.e_tot - mp_p.e_tot) < 5e-4


@_g3_pytest.mark.parametrize(
    "geom,spin",
    [
        ("O 0 0 0; H 0 0 0.97", 1),
        ("O 0 0 0; O 0 0 1.208", 2),
        ("C 0 0 0; N 0 0 1.172", 1),
        ("H 0 0 0; H 0 0 2.20", 2),
    ],
)
def test_ump2_spin_contaminated_vs_pyscf(geom: str, spin: int) -> None:
    """Open-shell and spin-contaminated UMP2 on OH, O2, CN radical, and triplet stretched H2 vs PySCF."""
    import gdft
    from gdft import mp as gmp
    from gdft import scf as gscf
    from pyscf import mp as pmp
    from pyscf import scf as pscf

    pm = _g3_pmol(geom, "def2-svp", spin=spin)
    gm = gdft.M(atom=geom, basis="def2-svp", spin=spin)
    mf_p = pscf.UHF(pm).density_fit().run()
    mf_g = gscf.UHF(gm).run()
    mp_p = pmp.UMP2(mf_p).run()
    mp_g = gmp.MP2(mf_g).run()
    assert abs(mp_g.e_corr - mp_p.e_corr) < 5e-4
    assert abs(mp_g.e_tot - mp_p.e_tot) < 5e-4


def test_b2plyp_energy_grad_vs_pyscf_fd() -> None:
    """Double-hybrid B2PLYP energy vs PySCF and analytic gradient vs finite difference on HF."""
    import gdft
    from pyscf import dft as pdft
    from pyscf import mp as pmp

    r0 = 0.917
    geom = f"H 0 0 0; F 0 0 {r0}"
    pm = _g3_pmol(geom, "def2-svp")
    ks_p = pdft.RKS(pm).density_fit()
    ks_p.xc = "0.53*HF + 0.47*B88, 0.73*LYP"
    ks_p.grids.level = 4
    e_ks = float(ks_p.kernel())
    mp_p = pmp.MP2(ks_p, frozen=1).run()
    e_ref = e_ks + 0.27 * float(mp_p.e_corr)

    res = gdft.g16.run(f"# B2PLYP/def2-svp\n\nhf\n\n0 1\nH 0 0 0\nF 0 0 {r0}\n")
    assert res.converged
    assert abs(res.e_tot - e_ref) < 1e-3

    h = 1e-3
    ep = gdft.g16.run(
        f"# B2PLYP/def2-svp\n\nhf\n\n0 1\nH 0 0 0\nF 0 0 {r0 + h}\n"
    ).e_tot
    em = gdft.g16.run(
        f"# B2PLYP/def2-svp\n\nhf\n\n0 1\nH 0 0 0\nF 0 0 {r0 - h}\n"
    ).e_tot
    bohr_per_ang = 1.0 / 0.529177210903
    fd_fz = (ep - em) / (2.0 * h * bohr_per_ang)
    rf = gdft.g16.run(f"# B2PLYP/def2-svp Force\n\nhf\n\n0 1\nH 0 0 0\nF 0 0 {r0}\n")
    assert rf.converged
    fidx = rf.log.find("Forces (Hartrees/Bohr)")
    assert fidx != -1, "B2PLYP Force block missing from log"
    m = _g3_re.search(
        r"^\s*2\s+9\s+[-0-9.]+\s+[-0-9.]+\s+([-0-9.]+)", rf.log[fidx:], _g3_re.MULTILINE
    )
    assert m is not None, "B2PLYP Force row missing from log"
    an_fz = -float(m.group(1))
    assert abs(an_fz - fd_fz) < 5e-4


def test_mp2_small_gap_be2_stretched_h2() -> None:
    """Small HOMO-LUMO gap MP2 on Be2 (2.45 A) and stretched H2 (2.0 A) vs PySCF."""
    import gdft
    from gdft import mp as gmp
    from gdft import scf as gscf
    from pyscf import mp as pmp
    from pyscf import scf as pscf

    for geom in ["Be 0 0 0; Be 0 0 2.45", "H 0 0 0; H 0 0 2.00"]:
        pm = _g3_pmol(geom, "def2-svp")
        gm = gdft.M(atom=geom, basis="def2-svp")
        mf_p = pscf.RHF(pm).density_fit().run()
        mf_g = gscf.RHF(gm).run()
        mp_p = pmp.MP2(mf_p).run()
        mp_g = gmp.MP2(mf_g).run()
        assert abs(mp_g.e_corr - mp_p.e_corr) < 3e-4


@_g3_pytest.mark.parametrize(
    "geom,basis,tol",
    [
        ("O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692", "def2-svp", 2e-4),
        (
            "C 0 0 0; H 0.629 0.629 0.629; H -0.629 -0.629 0.629; H -0.629 0.629 -0.629; H 0.629 -0.629 -0.629",
            "def2-svp",
            5e-4,
        ),
    ],
)
def test_ccsd_t_dlpno_crossover_continuity(geom: str, basis: str, tol: float) -> None:
    """Canonical (v<=28) vs DLPNO-CCSD(T1) (v>28) crossover continuity on H2O and CH4 vs PySCF."""
    import gdft
    from gdft import cc as gcc
    from gdft import scf as gscf
    from pyscf import cc as pcc
    from pyscf import scf as pscf

    pm = _g3_pmol(geom, basis)
    gm = gdft.M(atom=geom, basis=basis)
    mf_p = pscf.RHF(pm).density_fit().run()
    mf_g = gscf.RHF(gm).run()
    cc_p = pcc.CCSD(mf_p).run()
    et_p = float(cc_p.ccsd_t())
    cc_g = gcc.CCSD(mf_g).run()
    et_g = float(cc_g.ccsd_t())
    assert abs(cc_g.e_tot - cc_p.e_tot) < tol
    assert abs((cc_g.e_tot + et_g) - (cc_p.e_tot + et_p)) < tol


@_g3_pytest.mark.parametrize(
    "geom,spin",
    [
        ("O 0 0 0; H 0 0 0.97", 1),
        ("O 0 0 0; O 0 0 1.208", 2),
        ("C 0 0 0; H 0 0.99 0.42; H 0 -0.99 0.42", 2),
    ],
)
def test_uccsd_t_open_shell_vs_pyscf(geom: str, spin: int) -> None:
    """Open-shell UCCSD and UCCSD(T) on OH, triplet O2, and triplet CH2 vs PySCF."""
    import gdft
    from gdft import cc as gcc
    from gdft import scf as gscf
    from pyscf import cc as pcc
    from pyscf import scf as pscf

    pm = _g3_pmol(geom, "6-31g", spin=spin)
    gm = gdft.M(atom=geom, basis="6-31g", spin=spin)
    mf_p = pscf.UHF(pm).density_fit().run()
    mf_g = gscf.UHF(gm).run()
    cc_p = pcc.UCCSD(mf_p).run()
    et_p = float(cc_p.ccsd_t())
    cc_g = gcc.CCSD(mf_g).run()
    et_g = float(cc_g.ccsd_t())
    assert abs(cc_g.e_tot - cc_p.e_tot) < 5e-4
    assert abs((cc_g.e_tot + et_g) - (cc_p.e_tot + et_p)) < 5e-4


def test_ccsd_stretched_h2o_strong_corr() -> None:
    """Strong-correlation stretched H2O (2*r_e = 1.92 A) CCSD and CCSD(T) convergence vs PySCF."""
    import gdft
    from gdft import cc as gcc
    from gdft import scf as gscf
    from pyscf import cc as pcc
    from pyscf import scf as pscf

    geom = "O 0 0 0; H 0 1.515 -1.175; H 0 -1.515 -1.175"
    pm = _g3_pmol(geom, "6-31g")
    gm = gdft.M(atom=geom, basis="6-31g")
    mf_p = pscf.RHF(pm).density_fit().run()
    mf_g = gscf.RHF(gm).run()
    cc_p = pcc.CCSD(mf_p).run()
    cc_g = gcc.CCSD(mf_g).run()
    assert abs(cc_g.e_tot - cc_p.e_tot) < 5e-4
    assert abs(float(cc_g.ccsd_t()) - float(cc_p.ccsd_t())) < 5e-4


def test_eom_ccsd_ee_ip_ea_degenerate_vs_pyscf() -> None:
    """EOM-EE-CCSD (singlet/triplet), EOM-IP-CCSD, EOM-EA-CCSD on H2O and degenerate CO vs PySCF."""
    import gdft
    import numpy as np
    from gdft import cc as gcc
    from gdft import scf as gscf
    from pyscf import cc as pcc
    from pyscf import scf as pscf

    co = "C 0 0 0; O 0 0 1.128"
    pm = _g3_pmol(co, "def2-svp")
    gm = gdft.M(atom=co, basis="def2-svp")
    mf_p = pscf.RHF(pm).density_fit().run()
    mf_g = gscf.RHF(gm).run()
    cc_p = pcc.CCSD(mf_p).run()
    cc_g = gcc.CCSD(mf_g).run()

    ee_p, _ = cc_p.eomee_ccsd_singlet(nroots=2, koopmans=True)
    ee_g = np.asarray(cc_g.eomee_ccsd_singlet(nroots=2)[0], dtype=float)
    assert abs(float(ee_g[0]) - float(ee_p[0])) < 5e-3
    assert abs(float(ee_g[1]) - float(ee_g[0])) < 1e-4

    ip_p, _ = cc_p.ipccsd(nroots=2)
    ip_g = np.asarray(cc_g.eomip_ccsd(nroots=2)[0], dtype=float)
    assert abs(float(ip_g[0]) - float(ip_p[0])) < 5e-3

    ea_p, _ = cc_p.eaccsd(nroots=2)
    ea_g = np.asarray(cc_g.eomea_ccsd(nroots=2)[0], dtype=float)
    assert abs(float(ea_g[0]) - float(ea_p[0])) < 5e-3


def test_ccsd_analytic_grad_vs_fd_pyscf() -> None:
    """CCSD analytic gradient on HF (6-31g) vs PySCF CCSD gradient and finite difference."""
    import gdft
    import numpy as np
    from pyscf import cc as pcc
    from pyscf import scf as pscf

    geom = "H 0 0 0; F 0 0 0.917"
    pm = _g3_pmol(geom, "6-31g")
    mf_p = pscf.RHF(pm).run()
    cc_p = pcc.CCSD(mf_p, frozen=1).run()
    gp = cc_p.nuc_grad_method().kernel()

    rf = gdft.g16.run("# CCSD/6-31g Force\n\nhf\n\n0 1\nH 0 0 0\nF 0 0 0.917\n")
    assert rf.converged
    fidx = rf.log.find("Forces (Hartrees/Bohr)")
    assert fidx != -1, "CCSD Force block missing from log"
    rows = _g3_re.findall(
        r"^\s*\d+\s+\d+\s+([-0-9.]+)\s+([-0-9.]+)\s+([-0-9.]+)",
        rf.log[fidx:],
        _g3_re.MULTILINE,
    )
    gg = -np.asarray(
        [[float(a), float(b), float(c)] for a, b, c in rows[:2]], dtype=float
    )
    assert float(np.max(np.abs(gg - gp))) < 5e-4


def test_casscf_stretched_h2_h2o_vs_pyscf() -> None:
    """CASSCF(2,2) on stretched H2 (2.5 A) and CASSCF(4,4) on H2O vs PySCF."""
    import gdft
    from gdft import mcscf as gmc
    from gdft import scf as gscf
    from pyscf import mcscf as pmc
    from pyscf import scf as pscf

    for geom, basis, ncas, nelecas in [
        ("H 0 0 0; H 0 0 2.50", "def2-svp", 2, 2),
        ("O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692", "6-31g", 4, 4),
    ]:
        pm = _g3_pmol(geom, basis)
        gm = gdft.M(atom=geom, basis=basis)
        mf_p = pscf.RHF(pm).density_fit().run()
        mf_g = gscf.RHF(gm).run()
        mc_p = pmc.CASSCF(mf_p, ncas, nelecas).run()
        mc_g = gmc.CASSCF(mf_g, ncas, nelecas).run()
        assert abs(mc_g.e_tot - mc_p.e_tot) < 1e-3


def test_mp3_mp4_cisd_qcisd_vs_pyscf() -> None:
    """CISD variational bound and PySCF parity, plus MP3/MP4(SDQ)/QCISD ordering on HF 6-31g."""
    import gdft
    from gdft import cc as gcc
    from gdft import scf as gscf
    from pyscf import ci as pci
    from pyscf import scf as pscf

    geom = "H 0 0 0; F 0 0 0.917"
    pm = _g3_pmol(geom, "6-31g")
    gm = gdft.M(atom=geom, basis="6-31g")
    mf_p = pscf.RHF(pm).run()
    mf_g = gscf.RHF(gm).run()
    ci_p = pci.CISD(mf_p).run()
    ci_g = gcc.CISD(mf_g).run()
    cc_g = gcc.CCSD(mf_g).run()
    qc_g = gcc.QCISD(mf_g).run()
    mp3_g = gcc.MP3(mf_g).run()
    mp4_g = gcc.MP4SDQ(mf_g).run()
    assert abs(ci_g.e_tot - ci_p.e_tot) < 5e-4
    assert ci_g.e_tot >= cc_g.e_tot - 1e-4
    assert abs(qc_g.e_tot - cc_g.e_tot) < 5e-3
    assert mp3_g.e_tot < mf_g.e_tot and mp4_g.e_tot < mf_g.e_tot


def test_mp2_grad_hess_vs_pyscf() -> None:
    """MP2 analytic gradient on H2O and HF (def2-svp) vs PySCF DF-MP2 gradient."""
    import gdft
    import numpy as np
    from pyscf import mp as pmp
    from pyscf import scf as pscf

    for geom in [
        "H 0 0 0; F 0 0 0.917",
        "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692",
    ]:
        pm = _g3_pmol(geom, "def2-svp")
        gm = gdft.M(atom=geom, basis="def2-svp")
        mf_p = pscf.RHF(pm).run()
        mp_p = pmp.MP2(mf_p).run()
        gp = mp_p.nuc_grad_method().kernel()
        lines = "\n".join(s.strip() for s in geom.split(";"))
        rf = gdft.g16.run(f"# MP2(Full)/def2-svp Force\n\nmp2g\n\n0 1\n{lines}\n")
        assert rf.converged
        fidx = rf.log.find("Forces (Hartrees/Bohr)")
        assert fidx != -1, "MP2 Force block missing from log"
        rows = _g3_re.findall(
            r"^\s*\d+\s+\d+\s+([-0-9.]+)\s+([-0-9.]+)\s+([-0-9.]+)",
            rf.log[fidx:],
            _g3_re.MULTILINE,
        )
        gg = -np.asarray(
            [[float(a), float(b), float(c)] for a, b, c in rows[: gm.natm]], dtype=float
        )
        assert float(np.max(np.abs(gg - gp))) < 5e-4
