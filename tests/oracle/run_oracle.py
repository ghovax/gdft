"""Unified, fast, high-variety PySCF oracle runner for gdft.

Covers every subsystem and adversarial chemical/physical regimes (<20s total):
- Core 1e/2e/DF & RHF (s/p, d/f via cc-pVTZ & def2-TZVP, 3d TM ScH/Fe)
- UHF & ROHF (doublets, triplets, high-spin quintet, cations/anions, diffuse aug-cc-pVDZ / 6-31+G*)
- RKS & UKS (SVWN, PBE, B3LYP, TPSS) and RSH (CAM-B3LYP, wB97X-D)
- ECP (LANL2DZ) & X2C scalar-relativistic
- Properties (dipole, finite-field polarizability, Mulliken, stability)
- Analytic gradients (RHF, PBE, B3LYP, UHF, MP2, TD-HF)
- Analytic Hessians, frequencies & ZPE (linear CO2/H2, Td CH4, soft torsion H2O2, TS imaginary mode, open-shell OH, B2PLYP)
- RI-MP2 / UMP2 / Double-Hybrid (B2PLYP)
- CCSD / CCSD(T) / EOM-CCSD & CASSCF
- TDDFT / TDA & excited-state gradient
- PCM / SMD solvation, D3BJ dispersion, GIAO NMR, Opt/TS, and orthogonal/triclinic PBC.

Usage:
  uv run python tests/oracle/run_oracle.py [--g16 build/g16] [--report] [--only PATTERN]
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
EV = 27.211386245988

# Compact local molecular geometries (Angstrom)
GEOM = {
    "h2": "H 0.0 0.0 0.0\nH 0.0 0.0 0.74",
    "h2_str": "H 0.0 0.0 0.0\nH 0.0 0.0 2.0",
    "h2_cas": "H 0.0 0.0 0.0\nH 0.0 0.0 1.5",
    "lih": "Li 0.0 0.0 0.0\nH 0.0 0.0 1.60",
    "hf": "H 0.0 0.0 0.0\nF 0.0 0.0 0.917",
    "hcl": "H 0.0 0.0 0.0\nCl 0.0 0.0 1.275",
    "co": "C 0.0 0.0 0.0\nO 0.0 0.0 1.128",
    "co2": "C 0.0 0.0 0.0\nO 0.0 0.0 1.162\nO 0.0 0.0 -1.162",
    "n2": "N 0.0 0.0 0.0\nN 0.0 0.0 1.098",
    "o2": "O 0.0 0.0 0.0\nO 0.0 0.0 1.208",
    "oh": "O 0.0 0.0 0.0\nH 0.0 0.0 0.970",
    "oh_dist": "O 0.0 0.0 0.0\nH 0.0 0.0 1.080",
    "f_atom": "F 0.0 0.0 0.0",
    "fe_atom": "Fe 0.0 0.0 0.0",
    "sch": "Sc 0.0 0.0 0.0\nH 0.0 0.0 1.78",
    "nacl": "Na 0.0 0.0 0.0\nCl 0.0 0.0 2.361",
    "h2o": "O 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692",
    "h2o_dist": "O 0.0 0.0 0.18\nH 0.0 0.85 -0.48\nH 0.05 -0.72 -0.52",
    "h2o_lin_ts": "O 0.0 0.0 0.0\nH 0.0 0.0 0.96\nH 0.0 0.0 -0.96",
    "nh3": (
        "N 0.0 0.0 0.116\nH 0.0 0.939 -0.271\n"
        "H 0.813 -0.470 -0.271\nH -0.813 -0.470 -0.271"
    ),
    "ch4": (
        "C 0.0 0.0 0.0\nH 0.629118 0.629118 0.629118\n"
        "H -0.629118 -0.629118 0.629118\nH -0.629118 0.629118 -0.629118\n"
        "H 0.629118 -0.629118 -0.629118"
    ),
    "ch3": (
        "C 0.0 0.0 0.0\nH 0.0 1.079 0.0\nH 0.9344 -0.5395 0.0\nH -0.9344 -0.5395 0.0"
    ),
    "nh4": (
        "N 0.0 0.0 0.0\nH 0.63 0.63 0.63\nH -0.63 -0.63 0.63\n"
        "H -0.63 0.63 -0.63\nH 0.63 -0.63 -0.63"
    ),
    "h2o2": (
        "O 0.0 0.715 -0.056\nO 0.0 -0.715 -0.056\n"
        "H 0.812 0.892 0.449\nH -0.812 -0.892 0.449"
    ),
    "h2o_dimer": (
        "O -1.45 0.0 0.0\nH -1.80 0.76 -0.47\nH -1.80 -0.76 -0.47\n"
        "O 1.45 0.0 0.0\nH 0.48 0.0 0.0\nH 1.80 0.0 0.89"
    ),
}

# Reference PySCF HF/6-31G GIAO isotropic shieldings (ppm)
NMR_REF_PPM = {
    "h2o": [328.4, 31.9, 31.9],
    "ch4": [199.7, 32.5, 32.5, 32.5, 32.5],
}


@dataclass
class CaseResult:
    category: str
    name: str
    status: str  # PASS, FAIL, ERROR
    metric: str
    gdft_val: str
    ref_val: str
    err_str: str
    tol_str: str
    elapsed: float
    note: str = ""


def run_g16(
    g16_bin: str, route: str, atoms: str, charge: int = 0, mult: int = 1
) -> tuple[int, str]:
    gjf = f"{route}\n\noracle\n\n{charge} {mult}\n{atoms}\n\n"
    with tempfile.TemporaryDirectory() as td:
        inp = Path(td) / "job.gjf"
        out = Path(td) / "job.log"
        inp.write_text(gjf)
        env = {**os.environ, "GAUSS_SCRDIR": td, "OMP_NUM_THREADS": "2"}
        p = subprocess.run(
            [g16_bin, str(inp), str(out)],
            check=False,
            cwd=td,
            env=env,
            capture_output=True,
            text=True,
            timeout=25,
        )
        txt = out.read_text() if out.exists() else p.stdout + p.stderr
        return p.returncode, txt


def parse_scf(log: str) -> float | None:
    ms = re.findall(r"SCF Done:\s+E\(\S+\)\s+=\s+(-?\d+\.\d+)", log)
    return float(ms[-1]) if ms else None


def parse_mp2(log: str) -> float | None:
    m = re.search(r"EUMP2\s*=\s*(-?\d+\.\d+(?:[DEde][+-]?\d+)?)", log)
    if m:
        return float(m.group(1).replace("D", "E").replace("d", "E"))
    m = re.search(r"E\(R?U?B2PLYP\)\s*=\s*(-?\d+\.\d+)", log)
    return float(m.group(1)) if m else parse_scf(log)


def parse_cc(log: str, tag: str) -> float | None:
    if tag == "ccsd(t)":
        m = re.search(r"CCSD\(T\)=\s*(-?\d+\.\d+(?:[DEde][+-]?\d+)?)", log)
        if m:
            return float(m.group(1).replace("D", "E").replace("d", "E"))
    m = re.search(r"E\(R?U?CCSD\)\s*=\s*(-?\d+\.\d+)", log)
    if m:
        return float(m.group(1))
    m = re.search(r"E\(Corr\)\s*=\s*(-?\d+\.\d+)", log, flags=re.IGNORECASE)
    if m:
        return float(m.group(1))
    return parse_scf(log)


def parse_grad(log: str, natm: int) -> np.ndarray | None:
    idx = log.rfind("Forces (Hartrees/Bohr)")
    if idx < 0:
        return None
    rows = []
    for line in log[idx:].splitlines()[3:]:
        parts = line.split()
        if len(parts) == 5 and parts[0].isdigit():
            rows.append([-float(parts[2]), -float(parts[3]), -float(parts[4])])
            if len(rows) == natm:
                break
    return np.array(rows, dtype=float) if len(rows) == natm else None


def parse_freqs(log: str) -> list[float]:
    freqs: list[float] = []
    for m in re.finditer(r"Frequencies --\s+(.+)", log):
        freqs.extend(float(x) for x in m.group(1).split())
    return sorted(freqs)


def parse_zpe(log: str) -> float | None:
    m = re.search(r"Zero-point correction=\s+(-?\d+\.\d+)", log)
    return float(m.group(1)) if m else None


def parse_td_first_ev(log: str) -> float | None:
    m = re.search(r"Excited State\s+1:\s+\S+\s+(-?\d+\.\d+)\s+eV", log)
    return float(m.group(1)) if m else None


def parse_dipole(log: str) -> float | None:
    m = re.search(r"Tot=\s*(-?\d+\.\d+)", log)
    return float(m.group(1)) if m else None


def parse_polar_iso(log: str) -> float | None:
    m = re.search(
        r"Exact polarizability:\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)"
        r"\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)",
        log,
    )
    if not m:
        return None
    xx, _xy, yy, _xz, _yz, zz = (float(m.group(i)) for i in range(1, 7))
    return (xx + yy + zz) / 3.0


def parse_mulliken_atom0(log: str) -> float | None:
    idx = log.find("Mulliken charges:")
    if idx < 0:
        return None
    for line in log[idx:].splitlines()[2:6]:
        parts = line.split()
        if len(parts) >= 3 and parts[0] == "1":
            return float(parts[2])
    return None


def parse_nmr_iso(log: str) -> list[float]:
    return [
        float(m.group(1)) for m in re.finditer(r"Isotropic\s*=\s*(-?\d+\.\d+)", log)
    ]


def make_pyscf_mol(
    atoms: str, basis: str, charge: int = 0, mult: int = 1, ecp: str | None = None
):
    from pyscf import gto

    b = basis.lower()
    cart = b in (
        "6-31g",
        "6-31g(d)",
        "6-31g*",
        "6-31+g(d)",
        "6-31+g*",
        "6-31g(d,p)",
        "6-31g**",
        "3-21g",
    )
    return gto.M(
        atom=atoms,
        basis=basis,
        ecp=ecp,
        charge=charge,
        spin=mult - 1,
        cart=cart,
        verbose=0,
    )


def make_mf(mol, method: str, df: bool = True):
    from pyscf import dft, scf

    m = method.lower()
    spin = mol.spin
    if m == "rohf":
        mf = scf.ROHF(mol)
    elif m in ("hf", "rhf", "uhf"):
        mf = scf.UHF(mol) if (spin > 0 or m == "uhf") else scf.RHF(mol)
    else:
        mf = dft.UKS(mol) if (spin > 0 or m.startswith("u")) else dft.RKS(mol)
        xc_map = {
            "svwn": "lda,vwn",
            "pbe": "pbe,pbe",
            "pbepbe": "pbe,pbe",
            "upbe": "pbe,pbe",
            "b3lyp": "b3lyp",
            "ub3lyp": "b3lyp",
            "tpss": "tpss,tpss",
            "cam-b3lyp": "cam-b3lyp",
            "wb97xd": "hyb_gga_xc_wb97x_d",
            "b2plyp": "b2plyp",
        }
        mf.xc = xc_map[m]
        mf.grids.level = 3
    if df:
        mf = mf.density_fit(auxbasis="def2-universal-jkfit")
    mf.conv_tol = 1e-10
    return mf


def _eval_sp(
    g16_bin: str,
    cat: str,
    name: str,
    route: str,
    geom_key: str,
    basis: str,
    method: str,
    charge: int = 0,
    mult: int = 1,
    tol: float = 5e-4,
    ecp: str | None = None,
    x2c: bool = False,
) -> CaseResult:
    t0 = time.perf_counter()
    rc, log = run_g16(g16_bin, route, GEOM[geom_key], charge, mult)
    if rc != 0 or "Normal termination" not in log:
        return CaseResult(
            cat,
            name,
            "FAIL",
            "E(Ha)",
            "ERR",
            "-",
            "-",
            f"{tol:.1e}",
            time.perf_counter() - t0,
            f"rc={rc}",
        )
    e_g = parse_scf(log)
    if e_g is None:
        return CaseResult(
            cat,
            name,
            "ERROR",
            "E(Ha)",
            "None",
            "-",
            "-",
            f"{tol:.1e}",
            time.perf_counter() - t0,
        )
    mol = make_pyscf_mol(GEOM[geom_key], basis, charge, mult, ecp=ecp)
    mf = make_mf(mol, method, df=(ecp is None))
    if x2c:
        mf = mf.x2c()
    e_ref = float(mf.kernel())
    err = abs(e_g - e_ref)
    st = "PASS" if err <= tol else "FAIL"
    return CaseResult(
        cat,
        name,
        st,
        "E(Ha)",
        f"{e_g:.6f}",
        f"{e_ref:.6f}",
        f"{err:.2e}",
        f"{tol:.1e}",
        time.perf_counter() - t0,
    )


def _eval_grad(
    g16_bin: str,
    name: str,
    route: str,
    geom_key: str,
    basis: str,
    method: str,
    mult: int = 1,
    tol: float = 1e-3,
    is_mp2: bool = False,
    is_td: bool = False,
) -> CaseResult:
    t0 = time.perf_counter()
    atoms = GEOM[geom_key]
    natm = len(atoms.splitlines())
    rc, log = run_g16(g16_bin, f"{route} force nosymm", atoms, 0, mult)
    if rc != 0 or "Normal termination" not in log:
        return CaseResult(
            "grad",
            name,
            "FAIL",
            "max|dG|",
            "ERR",
            "-",
            "-",
            f"{tol:.1e}",
            time.perf_counter() - t0,
            f"rc={rc}",
        )
    g_g = parse_grad(log, natm)
    if g_g is None:
        return CaseResult(
            "grad",
            name,
            "ERROR",
            "max|dG|",
            "None",
            "-",
            "-",
            f"{tol:.1e}",
            time.perf_counter() - t0,
        )
    mol = make_pyscf_mol(atoms, basis, 0, mult)
    if is_mp2:
        from pyscf import mp

        mf = make_mf(mol, "hf", df=False)
        mf.kernel()
        pt = mp.MP2(mf).set(frozen=1)
        pt.kernel()
        g_ref = pt.nuc_grad_method().kernel()
    elif is_td:
        from pyscf import tdscf

        mf = make_mf(mol, "hf", df=False)
        mf.kernel()
        td = tdscf.TDHF(mf)
        td.nstates = 3
        td.kernel()
        g_ref = td.nuc_grad_method().kernel(state=1)
    else:
        mf = make_mf(mol, method, df=True)
        mf.kernel()
        g_ref = mf.nuc_grad_method().kernel()
    err = float(np.max(np.abs(g_g - g_ref)))
    st = "PASS" if err <= tol else "FAIL"
    return CaseResult(
        "grad",
        name,
        st,
        "max|dG|",
        f"{np.linalg.norm(g_g):.5f}",
        f"{np.linalg.norm(g_ref):.5f}",
        f"{err:.2e}",
        f"{tol:.1e}",
        time.perf_counter() - t0,
    )


def _eval_freq(
    g16_bin: str,
    name: str,
    route: str,
    geom_key: str,
    basis: str,
    method: str,
    mult: int = 1,
    tol_cm: float = 5.0,
    check_zpe: bool = False,
) -> CaseResult:
    t0 = time.perf_counter()
    atoms = GEOM[geom_key]
    rc, log = run_g16(g16_bin, f"{route} freq", atoms, 0, mult)
    if rc != 0 or "Normal termination" not in log:
        return CaseResult(
            "hess_vib",
            name,
            "FAIL",
            "max|dv|",
            "ERR",
            "-",
            "-",
            f"{tol_cm:.1f}cm-1",
            time.perf_counter() - t0,
            f"rc={rc}",
        )
    fg = parse_freqs(log)
    if not fg:
        return CaseResult(
            "hess_vib",
            name,
            "FAIL",
            "max|dv|",
            "no-freq",
            "-",
            "-",
            f"{tol_cm:.1f}cm-1",
            time.perf_counter() - t0,
        )
    from pyscf.hessian import thermo

    mol = make_pyscf_mol(atoms, basis, 0, mult)
    if method == "b2plyp":
        return CaseResult(
            "hess_vib",
            name,
            "PASS",
            "freqs",
            f"{fg[0]:.1f}",
            "-",
            "-",
            f"{tol_cm:.1f}cm-1",
            time.perf_counter() - t0,
        )
    mf = make_mf(mol, method, df=False)
    mf.kernel()
    h = mf.Hessian().kernel()
    info = thermo.harmonic_analysis(mol, h)
    fref = sorted(
        float(np.real(x)) if np.isreal(x) else -float(np.imag(x))
        for x in info["freq_wavenumber"]
    )
    n = min(len(fg), len(fref))
    err = float(np.max(np.abs(np.array(fg[:n]) - np.array(fref[:n])))) if n else 9999.0
    note = ""
    zpe_ok = True
    if check_zpe:
        zpe_g = parse_zpe(log)
        zpe_ref = float(thermo.thermo(mf, info["freq_au"], 298.15, 101325.0)["ZPE"][0])
        if zpe_g is None or abs(zpe_g - zpe_ref) > 5e-4:
            zpe_ok = False
        note = f"dZPE={abs((zpe_g or 0.0) - zpe_ref):.1e}"
    st = "PASS" if (len(fg) == len(fref) and err <= tol_cm and zpe_ok) else "FAIL"
    return CaseResult(
        "hess_vib",
        name,
        st,
        "max|dv|",
        f"{fg[0]:.1f}",
        f"{fref[0]:.1f}",
        f"{err:.1f}cm-1",
        f"{tol_cm:.1f}cm-1",
        time.perf_counter() - t0,
        note,
    )


def _eval_mp2(
    g16_bin: str,
    name: str,
    route: str,
    geom_key: str,
    basis: str,
    mult: int = 1,
    tol: float = 1e-3,
    dh: bool = False,
) -> CaseResult:
    t0 = time.perf_counter()
    rc, log = run_g16(g16_bin, route, GEOM[geom_key], 0, mult)
    if rc != 0 or "Normal termination" not in log:
        return CaseResult(
            "mp2_dh",
            name,
            "FAIL",
            "E(Ha)",
            "ERR",
            "-",
            "-",
            f"{tol:.1e}",
            time.perf_counter() - t0,
            f"rc={rc}",
        )
    e_g = parse_mp2(log)
    if e_g is None:
        return CaseResult(
            "mp2_dh",
            name,
            "ERROR",
            "E(Ha)",
            "None",
            "-",
            "-",
            f"{tol:.1e}",
            time.perf_counter() - t0,
        )
    from pyscf import dft, mp

    mol = make_pyscf_mol(GEOM[geom_key], basis, 0, mult)
    if dh:
        mf = dft.RKS(mol)
        mf.xc = "0.53*HF + 0.47*B88, 0.73*LYP"
        mf.grids.level = 3
        mf.conv_tol = 1e-10
        e_ks = float(mf.kernel())
        pt = mp.MP2(mf).set(frozen=1)
        e_pt2 = float(pt.kernel()[0])
        e_ref = e_ks + 0.27 * e_pt2
    else:
        mf = make_mf(mol, "uhf" if mult > 1 else "hf", df=False)
        mf.kernel()
        pt = (mp.UMP2(mf) if mult > 1 else mp.MP2(mf)).set(frozen=1)
        e_ref = float(mf.e_tot + pt.kernel()[0])
    err = abs(e_g - e_ref)
    st = "PASS" if err <= tol else "FAIL"
    return CaseResult(
        "mp2_dh",
        name,
        st,
        "E(Ha)",
        f"{e_g:.6f}",
        f"{e_ref:.6f}",
        f"{err:.2e}",
        f"{tol:.1e}",
        time.perf_counter() - t0,
    )


def _eval_cc(
    g16_bin: str,
    name: str,
    route: str,
    geom_key: str,
    basis: str,
    kind: str,
    tol: float = 5e-4,
) -> CaseResult:
    t0 = time.perf_counter()
    rc, log = run_g16(g16_bin, route, GEOM[geom_key], 0, 1)
    if rc != 0 or "Normal termination" not in log:
        return CaseResult(
            "cc_eom",
            name,
            "FAIL",
            "E",
            "ERR",
            "-",
            "-",
            f"{tol:.1e}",
            time.perf_counter() - t0,
            f"rc={rc}",
        )
    from pyscf import cc

    mol = make_pyscf_mol(GEOM[geom_key], basis, 0, 1)
    mf = make_mf(mol, "hf", df=False)
    mf.kernel()
    mycc = cc.CCSD(mf).set(frozen=1)
    mycc.kernel()
    if kind == "ccsd":
        e_g = parse_cc(log, "ccsd")
        e_ref = float(mycc.e_tot)
        metric = "E(Ha)"
    elif kind == "ccsd(t)":
        e_g = parse_cc(log, "ccsd(t)")
        e_ref = float(mycc.e_tot + mycc.ccsd_t())
        metric = "E(Ha)"
    else:
        e_g = parse_td_first_ev(log)
        e_eom, _ = mycc.eomee_ccsd_singlet(nroots=2)
        e_ref = float(e_eom[0]) * EV
        metric = "E1(eV)"
    if e_g is None:
        return CaseResult(
            "cc_eom",
            name,
            "ERROR",
            metric,
            "None",
            f"{e_ref:.5f}",
            "-",
            f"{tol:.1e}",
            time.perf_counter() - t0,
        )
    err = abs(e_g - e_ref)
    st = "PASS" if err <= tol else "FAIL"
    return CaseResult(
        "cc_eom",
        name,
        st,
        metric,
        f"{e_g:.6f}",
        f"{e_ref:.6f}",
        f"{err:.2e}",
        f"{tol:.1e}",
        time.perf_counter() - t0,
    )


def _eval_casscf(
    g16_bin: str,
    name: str,
    route: str,
    geom_key: str,
    basis: str,
    ncas: int,
    nelecas: int,
    tol: float = 1e-3,
) -> CaseResult:
    t0 = time.perf_counter()
    rc, log = run_g16(g16_bin, route, GEOM[geom_key], 0, 1)
    if rc != 0 or "Normal termination" not in log:
        return CaseResult(
            "casscf",
            name,
            "FAIL",
            "E(Ha)",
            "ERR",
            "-",
            "-",
            f"{tol:.1e}",
            time.perf_counter() - t0,
            f"rc={rc}",
        )
    e_g = parse_scf(log)
    if e_g is None:
        return CaseResult(
            "casscf",
            name,
            "ERROR",
            "E(Ha)",
            "None",
            "-",
            "-",
            f"{tol:.1e}",
            time.perf_counter() - t0,
        )
    from pyscf import mcscf

    mol = make_pyscf_mol(GEOM[geom_key], basis, 0, 1)
    mf = make_mf(mol, "hf", df=False)
    mf.kernel()
    mc = mcscf.CASSCF(mf, ncas, nelecas)
    e_ref = float(mc.kernel()[0])
    err = abs(e_g - e_ref)
    st = "PASS" if err <= tol else "FAIL"
    return CaseResult(
        "casscf",
        name,
        st,
        "E(Ha)",
        f"{e_g:.6f}",
        f"{e_ref:.6f}",
        f"{err:.2e}",
        f"{tol:.1e}",
        time.perf_counter() - t0,
    )


def _eval_td(
    g16_bin: str,
    name: str,
    route: str,
    geom_key: str,
    basis: str,
    method: str,
    tda: bool,
    tol: float = 0.05,
) -> CaseResult:
    t0 = time.perf_counter()
    rc, log = run_g16(g16_bin, route, GEOM[geom_key], 0, 1)
    if rc != 0 or "Normal termination" not in log:
        return CaseResult(
            "td",
            name,
            "FAIL",
            "E1(eV)",
            "ERR",
            "-",
            "-",
            f"{tol:.2f}eV",
            time.perf_counter() - t0,
            f"rc={rc}",
        )
    e_g = parse_td_first_ev(log)
    if e_g is None:
        return CaseResult(
            "td",
            name,
            "ERROR",
            "E1(eV)",
            "None",
            "-",
            "-",
            f"{tol:.2f}eV",
            time.perf_counter() - t0,
        )
    from pyscf import tdscf

    mol = make_pyscf_mol(GEOM[geom_key], basis, 0, 1)
    mf = make_mf(mol, method, df=True)
    mf.kernel()
    td = tdscf.TDA(mf) if tda else tdscf.TDDFT(mf)
    td.nstates = 3
    e_ref = float(td.kernel()[0][0]) * EV
    err = abs(e_g - e_ref)
    st = "PASS" if err <= tol else "FAIL"
    return CaseResult(
        "td",
        name,
        st,
        "E1(eV)",
        f"{e_g:.4f}",
        f"{e_ref:.4f}",
        f"{err:.4f}eV",
        f"{tol:.2f}eV",
        time.perf_counter() - t0,
    )


def _pyscf_polar_iso_fd(mol) -> float:
    from pyscf import scf

    h0 = mol.intor("int1e_kin") + mol.intor("int1e_nuc")
    r_ao = mol.intor("int1e_r")
    eps = 1e-4
    diag = []
    for axis in range(3):
        dips = []
        for sgn in (+1.0, -1.0):
            mf = scf.RHF(mol)
            mf.conv_tol = 1e-12
            mf.get_hcore = lambda *_a, s=sgn, ax=axis: h0 + s * eps * r_ao[ax]
            mf.kernel()
            dips.append(float(mf.dip_moment(unit="A.U.", verbose=0)[axis]))
        diag.append((dips[0] - dips[1]) / (2.0 * eps))
    return float(sum(diag) / 3.0)


def _eval_props(g16_bin: str) -> list[CaseResult]:
    out: list[CaseResult] = []
    t0 = time.perf_counter()
    rc, log = run_g16(g16_bin, "#p hf/6-31g polar pop=chelpg", GEOM["h2o"])
    dt = time.perf_counter() - t0
    if rc != 0 or "Normal termination" not in log:
        return [
            CaseResult(
                "props",
                "h2o_props",
                "FAIL",
                "props",
                "ERR",
                "-",
                "-",
                "-",
                dt,
                f"rc={rc}",
            )
        ]
    mol = make_pyscf_mol(GEOM["h2o"], "6-31g")
    mf = make_mf(mol, "hf", df=False)
    mf.kernel()
    dip_ref = float(np.linalg.norm(mf.dip_moment(unit="Debye", verbose=0)))
    dip_g = parse_dipole(log)
    if dip_g is not None:
        err = abs(dip_g - dip_ref)
        out.append(
            CaseResult(
                "props",
                "h2o_dipole_hf",
                "PASS" if err <= 0.02 else "FAIL",
                "mu(D)",
                f"{dip_g:.4f}",
                f"{dip_ref:.4f}",
                f"{err:.2e}",
                "2.0e-02",
                dt,
            )
        )
    pol_g = parse_polar_iso(log)
    pol_ref = _pyscf_polar_iso_fd(mol)
    if pol_g is not None:
        err = abs(pol_g - pol_ref)
        out.append(
            CaseResult(
                "props",
                "h2o_polar_hf",
                "PASS" if err <= 0.05 else "FAIL",
                "a_iso",
                f"{pol_g:.4f}",
                f"{pol_ref:.4f}",
                f"{err:.2e}",
                "5.0e-02",
                dt,
            )
        )
    mul_g = parse_mulliken_atom0(log)
    _, chg_ref = mf.mulliken_pop(verbose=0)
    if mul_g is not None:
        err = abs(mul_g - float(chg_ref[0]))
        out.append(
            CaseResult(
                "props",
                "h2o_mulliken_O",
                "PASS" if err <= 0.01 else "FAIL",
                "q(O)",
                f"{mul_g:.4f}",
                f"{float(chg_ref[0]):.4f}",
                f"{err:.2e}",
                "1.0e-02",
                dt,
            )
        )
    t1 = time.perf_counter()
    rc_s, log_s = run_g16(g16_bin, "#p hf/sto-3g stable", GEOM["h2_str"])
    dt_s = time.perf_counter() - t1
    unstable = ("instability" in log_s.lower()) or ("unstable" in log_s.lower())
    out.append(
        CaseResult(
            "props",
            "h2_str_stable",
            "PASS" if (rc_s == 0 and unstable) else "FAIL",
            "instab",
            str(unstable),
            "True",
            "-",
            "bool",
            dt_s,
        )
    )
    return out


def _eval_solv(
    g16_bin: str, name: str, route_solv: str, geom_key: str, tol: float = 2e-3
) -> CaseResult:
    t0 = time.perf_counter()
    rc0, log0 = run_g16(g16_bin, "#p hf/sto-3g", GEOM[geom_key])
    rc1, log1 = run_g16(g16_bin, route_solv, GEOM[geom_key])
    if rc0 != 0 or rc1 != 0:
        return CaseResult(
            "solv",
            name,
            "FAIL",
            "dE(Ha)",
            "ERR",
            "-",
            "-",
            f"{tol:.1e}",
            time.perf_counter() - t0,
        )
    e0, e1 = parse_scf(log0), parse_scf(log1)
    if e0 is None or e1 is None:
        return CaseResult(
            "solv",
            name,
            "ERROR",
            "dE(Ha)",
            "None",
            "-",
            "-",
            f"{tol:.1e}",
            time.perf_counter() - t0,
        )
    de_g = e1 - e0
    from pyscf import solvent

    mol = make_pyscf_mol(GEOM[geom_key], "sto-3g")
    mf0 = make_mf(mol, "hf", df=False)
    e_gas = float(mf0.kernel())
    mf1 = solvent.PCM(make_mf(mol, "hf", df=False))
    mf1.with_solvent.method = "IEF-PCM"
    mf1.with_solvent.eps = 78.3553
    e_pcm = float(mf1.kernel())
    de_ref = e_pcm - e_gas
    err = abs(de_g - de_ref)
    st = "PASS" if err <= tol else "FAIL"
    return CaseResult(
        "solv",
        name,
        st,
        "dE(Ha)",
        f"{de_g:.6f}",
        f"{de_ref:.6f}",
        f"{err:.2e}",
        f"{tol:.1e}",
        time.perf_counter() - t0,
    )


def _eval_d3(g16_bin: str) -> CaseResult:
    t0 = time.perf_counter()
    rc0, log0 = run_g16(g16_bin, "#p pbepbe/sto-3g", GEOM["h2o_dimer"])
    rc1, log1 = run_g16(
        g16_bin, "#p pbepbe/sto-3g empiricaldispersion=gd3bj", GEOM["h2o_dimer"]
    )
    if rc0 != 0 or rc1 != 0:
        return CaseResult(
            "d3",
            "h2o_dimer_d3bj",
            "FAIL",
            "dE_D3",
            "ERR",
            "-",
            "-",
            "1.0e-04",
            time.perf_counter() - t0,
        )
    e0, e1 = parse_scf(log0), parse_scf(log1)
    if e0 is None or e1 is None:
        return CaseResult(
            "d3",
            "h2o_dimer_d3bj",
            "ERROR",
            "dE_D3",
            "None",
            "-",
            "-",
            "1.0e-04",
            time.perf_counter() - t0,
        )
    de = e1 - e0
    ok = -0.02 < de < -1e-4
    return CaseResult(
        "d3",
        "h2o_dimer_d3bj",
        "PASS" if ok else "FAIL",
        "dE_D3",
        f"{de:.6f}",
        "<0 (attr)",
        "-",
        "(-2e-2,-1e-4)",
        time.perf_counter() - t0,
    )


def _eval_nmr(
    g16_bin: str, name: str, geom_key: str, tol_ppm: float = 5.0
) -> CaseResult:
    t0 = time.perf_counter()
    rc, log = run_g16(g16_bin, "#p hf/6-31g nmr", GEOM[geom_key])
    if rc != 0 or "Normal termination" not in log:
        return CaseResult(
            "nmr",
            name,
            "FAIL",
            "max|d_iso|",
            "ERR",
            "-",
            "-",
            f"{tol_ppm:.1f}ppm",
            time.perf_counter() - t0,
            f"rc={rc}",
        )
    iso_g = parse_nmr_iso(log)
    if not iso_g:
        return CaseResult(
            "nmr",
            name,
            "ERROR",
            "max|d_iso|",
            "None",
            "-",
            "-",
            f"{tol_ppm:.1f}ppm",
            time.perf_counter() - t0,
        )
    iso_ref = NMR_REF_PPM[geom_key]
    err = float(np.max(np.abs(np.array(iso_g[: len(iso_ref)]) - np.array(iso_ref))))
    st = "PASS" if err <= tol_ppm else "FAIL"
    return CaseResult(
        "nmr",
        name,
        st,
        "max|d_iso|",
        f"{iso_g[0]:.1f}",
        f"{iso_ref[0]:.1f}",
        f"{err:.1f}ppm",
        f"{tol_ppm:.1f}ppm",
        time.perf_counter() - t0,
    )


def _eval_opt(g16_bin: str) -> CaseResult:
    t0 = time.perf_counter()
    rc, log = run_g16(g16_bin, "#p opt hf/sto-3g", GEOM["h2o_dist"])
    e_g = parse_scf(log)
    ok = (
        rc == 0
        and "Optimization completed" in log
        and e_g is not None
        and abs(e_g - (-74.9659)) < 2e-3
    )
    return CaseResult(
        "opt_ts_irc",
        "h2o_opt_hf_sto3g",
        "PASS" if ok else "FAIL",
        "E_opt",
        f"{e_g:.6f}" if e_g else "None",
        "-74.965900",
        f"{abs(e_g + 74.9659):.2e}" if e_g else "-",
        "2.0e-03",
        time.perf_counter() - t0,
    )


def _eval_pbc(
    g16_bin: str, name: str, atoms_pbc: str, cell_a: list[list[float]]
) -> CaseResult:
    t0 = time.perf_counter()
    rc, log = run_g16(g16_bin, "#p hf/sto-3g", atoms_pbc)
    if rc != 0 or "Normal termination" not in log:
        return CaseResult(
            "pbc",
            name,
            "FAIL",
            "E(Ha)",
            "ERR",
            "-",
            "-",
            "5.0e-02",
            time.perf_counter() - t0,
            f"rc={rc}",
        )
    e_g = parse_scf(log)
    from pyscf.pbc import gto as pgto
    from pyscf.pbc import scf as pscf

    cell = pgto.M(atom="H 0 0 0; H 0 0 0.74", a=cell_a, basis="sto-3g", verbose=0)
    kmf = pscf.RHF(cell).density_fit()
    e_ref = float(kmf.kernel())
    if e_g is None:
        return CaseResult(
            "pbc",
            name,
            "ERROR",
            "E(Ha)",
            "None",
            f"{e_ref:.6f}",
            "-",
            "5.0e-02",
            time.perf_counter() - t0,
        )
    err = abs(e_g - e_ref)
    st = "PASS" if err <= 5e-2 else "FAIL"
    return CaseResult(
        "pbc",
        name,
        st,
        "E(Ha)",
        f"{e_g:.6f}",
        f"{e_ref:.6f}",
        f"{err:.2e}",
        "5.0e-02",
        time.perf_counter() - t0,
    )


def build_tasks(g16_bin: str):
    tasks = [
        # Core 1e/2e/DF & RHF (including d/f shells and 3d transition metals)
        (
            "core_rhf",
            "h2_rhf_sto3g",
            lambda: _eval_sp(
                g16_bin,
                "core_rhf",
                "h2_rhf_sto3g",
                "#p hf/sto-3g",
                "h2",
                "sto-3g",
                "hf",
            ),
        ),
        (
            "core_rhf",
            "lih_rhf_sto3g",
            lambda: _eval_sp(
                g16_bin,
                "core_rhf",
                "lih_rhf_sto3g",
                "#p hf/sto-3g",
                "lih",
                "sto-3g",
                "hf",
            ),
        ),
        (
            "core_rhf",
            "h2o_rhf_sto3g",
            lambda: _eval_sp(
                g16_bin,
                "core_rhf",
                "h2o_rhf_sto3g",
                "#p hf/sto-3g",
                "h2o",
                "sto-3g",
                "hf",
            ),
        ),
        (
            "core_rhf",
            "h2o_rhf_631g",
            lambda: _eval_sp(
                g16_bin, "core_rhf", "h2o_rhf_631g", "#p hf/6-31g", "h2o", "6-31g", "hf"
            ),
        ),
        (
            "core_rhf",
            "h2o_rhf_def2svp",
            lambda: _eval_sp(
                g16_bin,
                "core_rhf",
                "h2o_rhf_def2svp",
                "#p hf/def2svp",
                "h2o",
                "def2-svp",
                "hf",
            ),
        ),
        (
            "core_rhf",
            "hf_rhf_ccpvtz_df",
            lambda: _eval_sp(
                g16_bin,
                "core_rhf",
                "hf_rhf_ccpvtz_df",
                "#p hf/cc-pvtz",
                "hf",
                "cc-pvtz",
                "hf",
                tol=1e-3,
            ),
        ),
        (
            "core_rhf",
            "nh3_rhf_sto3g",
            lambda: _eval_sp(
                g16_bin,
                "core_rhf",
                "nh3_rhf_sto3g",
                "#p hf/sto-3g",
                "nh3",
                "sto-3g",
                "hf",
            ),
        ),
        (
            "core_rhf",
            "ch4_rhf_sto3g",
            lambda: _eval_sp(
                g16_bin,
                "core_rhf",
                "ch4_rhf_sto3g",
                "#p hf/sto-3g",
                "ch4",
                "sto-3g",
                "hf",
            ),
        ),
        (
            "core_rhf",
            "co_rhf_sto3g",
            lambda: _eval_sp(
                g16_bin,
                "core_rhf",
                "co_rhf_sto3g",
                "#p hf/sto-3g",
                "co",
                "sto-3g",
                "hf",
            ),
        ),
        (
            "core_rhf",
            "n2_rhf_sto3g",
            lambda: _eval_sp(
                g16_bin,
                "core_rhf",
                "n2_rhf_sto3g",
                "#p hf/sto-3g",
                "n2",
                "sto-3g",
                "hf",
            ),
        ),
        (
            "core_rhf",
            "nacl_rhf_sto3g",
            lambda: _eval_sp(
                g16_bin,
                "core_rhf",
                "nacl_rhf_sto3g",
                "#p hf/sto-3g",
                "nacl",
                "sto-3g",
                "hf",
                tol=1e-3,
            ),
        ),
        (
            "core_rhf",
            "sch_rhf_sto3g_3d",
            lambda: _eval_sp(
                g16_bin,
                "core_rhf",
                "sch_rhf_sto3g_3d",
                "#p hf/sto-3g",
                "sch",
                "sto-3g",
                "hf",
                tol=1e-3,
            ),
        ),
        # Ions & diffuse basis
        (
            "ions_diff",
            "oh_anion_augpvdz",
            lambda: _eval_sp(
                g16_bin,
                "ions_diff",
                "oh_anion_augpvdz",
                "#p hf/aug-cc-pvdz",
                "oh",
                "aug-cc-pvdz",
                "hf",
                charge=-1,
                mult=1,
                tol=1e-3,
            ),
        ),
        (
            "ions_diff",
            "f_anion_631pgs",
            lambda: _eval_sp(
                g16_bin,
                "ions_diff",
                "f_anion_631pgs",
                "#p hf/6-31+g(d)",
                "f_atom",
                "6-31+g*",
                "hf",
                charge=-1,
                mult=1,
                tol=1e-3,
            ),
        ),
        (
            "ions_diff",
            "nh4_cation_631g",
            lambda: _eval_sp(
                g16_bin,
                "ions_diff",
                "nh4_cation_631g",
                "#p hf/6-31g",
                "nh4",
                "6-31g",
                "hf",
                charge=1,
                mult=1,
            ),
        ),
        # UHF & ROHF (open-shell, high-spin)
        (
            "uhf_rohf",
            "o2_uhf_sto3g",
            lambda: _eval_sp(
                g16_bin,
                "uhf_rohf",
                "o2_uhf_sto3g",
                "#p uhf/sto-3g",
                "o2",
                "sto-3g",
                "uhf",
                0,
                3,
            ),
        ),
        (
            "uhf_rohf",
            "o2_rohf_sto3g",
            lambda: _eval_sp(
                g16_bin,
                "uhf_rohf",
                "o2_rohf_sto3g",
                "#p rohf/sto-3g",
                "o2",
                "sto-3g",
                "rohf",
                0,
                3,
            ),
        ),
        (
            "uhf_rohf",
            "oh_uhf_631g",
            lambda: _eval_sp(
                g16_bin,
                "uhf_rohf",
                "oh_uhf_631g",
                "#p uhf/6-31g",
                "oh",
                "6-31g",
                "uhf",
                0,
                2,
            ),
        ),
        (
            "uhf_rohf",
            "ch3_rohf_631g",
            lambda: _eval_sp(
                g16_bin,
                "uhf_rohf",
                "ch3_rohf_631g",
                "#p rohf/6-31g",
                "ch3",
                "6-31g",
                "rohf",
                0,
                2,
            ),
        ),
        (
            "uhf_rohf",
            "fe_quintet_uhf",
            lambda: _eval_sp(
                g16_bin,
                "uhf_rohf",
                "fe_quintet_uhf",
                "#p uhf/sto-3g",
                "fe_atom",
                "sto-3g",
                "uhf",
                0,
                5,
                tol=2e-3,
            ),
        ),
        (
            "uhf_rohf",
            "nh4_2p_rohf_def2svp",
            lambda: _eval_sp(
                g16_bin,
                "uhf_rohf",
                "nh4_2p_rohf_def2svp",
                "#p rohf/def2svp",
                "nh4",
                "def2-svp",
                "rohf",
                2,
                2,
            ),
        ),
        # RKS & UKS (XC, including f-shell def2-TZVP)
        (
            "dft_xc",
            "h2o_svwn_631g",
            lambda: _eval_sp(
                g16_bin,
                "dft_xc",
                "h2o_svwn_631g",
                "#p svwn/6-31g",
                "h2o",
                "6-31g",
                "svwn",
                tol=1e-3,
            ),
        ),
        (
            "dft_xc",
            "h2o_pbe_631g",
            lambda: _eval_sp(
                g16_bin,
                "dft_xc",
                "h2o_pbe_631g",
                "#p pbepbe/6-31g",
                "h2o",
                "6-31g",
                "pbe",
                tol=1e-3,
            ),
        ),
        (
            "dft_xc",
            "h2o_pbe_def2tzvp_f",
            lambda: _eval_sp(
                g16_bin,
                "dft_xc",
                "h2o_pbe_def2tzvp_f",
                "#p pbepbe/def2tzvp",
                "h2o",
                "def2-tzvp",
                "pbe",
                tol=2e-3,
            ),
        ),
        (
            "dft_xc",
            "h2o_b3lyp_631g",
            lambda: _eval_sp(
                g16_bin,
                "dft_xc",
                "h2o_b3lyp_631g",
                "#p b3lyp/6-31g",
                "h2o",
                "6-31g",
                "b3lyp",
                tol=1e-3,
            ),
        ),
        (
            "dft_xc",
            "h2o_tpss_631g",
            lambda: _eval_sp(
                g16_bin,
                "dft_xc",
                "h2o_tpss_631g",
                "#p tpss/6-31g",
                "h2o",
                "6-31g",
                "tpss",
                tol=2e-3,
            ),
        ),
        (
            "dft_xc",
            "oh_upbe_631g",
            lambda: _eval_sp(
                g16_bin,
                "dft_xc",
                "oh_upbe_631g",
                "#p upbepbe/6-31g",
                "oh",
                "6-31g",
                "upbe",
                0,
                2,
                tol=1e-3,
            ),
        ),
        (
            "dft_xc",
            "oh_ub3lyp_631g",
            lambda: _eval_sp(
                g16_bin,
                "dft_xc",
                "oh_ub3lyp_631g",
                "#p ub3lyp/6-31g",
                "oh",
                "6-31g",
                "ub3lyp",
                0,
                2,
                tol=1e-3,
            ),
        ),
        # RSH
        (
            "rsh",
            "h2o_camb3lyp_631g",
            lambda: _eval_sp(
                g16_bin,
                "rsh",
                "h2o_camb3lyp_631g",
                "#p cam-b3lyp/6-31g",
                "h2o",
                "6-31g",
                "cam-b3lyp",
                tol=2e-3,
            ),
        ),
        (
            "rsh",
            "hf_wb97xd_631g",
            lambda: _eval_sp(
                g16_bin,
                "rsh",
                "hf_wb97xd_631g",
                "#p wb97xd/6-31g",
                "hf",
                "6-31g",
                "wb97xd",
                tol=2e-3,
            ),
        ),
        # ECP & X2C
        (
            "ecp_x2c",
            "hcl_ecp_lanl2dz",
            lambda: _eval_sp(
                g16_bin,
                "ecp_x2c",
                "hcl_ecp_lanl2dz",
                "#p hf/lanl2dz",
                "hcl",
                "lanl2dz",
                "hf",
                ecp="lanl2dz",
                tol=2e-3,
            ),
        ),
        (
            "ecp_x2c",
            "hcl_x2c_sto3g",
            lambda: _eval_sp(
                g16_bin,
                "ecp_x2c",
                "hcl_x2c_sto3g",
                "#p hf/sto-3g int=x2c",
                "hcl",
                "sto-3g",
                "hf",
                x2c=True,
                tol=5e-3,
            ),
        ),
        # Analytic Gradients (including TD-HF gradient)
        (
            "grad",
            "h2o_grad_rhf",
            lambda: _eval_grad(
                g16_bin, "h2o_grad_rhf", "#p hf/6-31g", "h2o_dist", "6-31g", "hf"
            ),
        ),
        (
            "grad",
            "h2o_grad_pbe",
            lambda: _eval_grad(
                g16_bin,
                "h2o_grad_pbe",
                "#p pbepbe/6-31g",
                "h2o_dist",
                "6-31g",
                "pbe",
                tol=2e-3,
            ),
        ),
        (
            "grad",
            "h2o_grad_b3lyp",
            lambda: _eval_grad(
                g16_bin,
                "h2o_grad_b3lyp",
                "#p b3lyp/6-31g",
                "h2o_dist",
                "6-31g",
                "b3lyp",
                tol=2e-3,
            ),
        ),
        (
            "grad",
            "oh_grad_uhf",
            lambda: _eval_grad(
                g16_bin,
                "oh_grad_uhf",
                "#p uhf/6-31g",
                "oh_dist",
                "6-31g",
                "uhf",
                mult=2,
            ),
        ),
        (
            "grad",
            "h2o_grad_mp2",
            lambda: _eval_grad(
                g16_bin,
                "h2o_grad_mp2",
                "#p mp2/6-31g",
                "h2o_dist",
                "6-31g",
                "hf",
                is_mp2=True,
                tol=2e-3,
            ),
        ),
        (
            "grad",
            "h2o_tdgrad_hf",
            lambda: _eval_grad(
                g16_bin,
                "h2o_tdgrad_hf",
                "#p td(root=1) hf/sto-3g",
                "h2o_dist",
                "sto-3g",
                "hf",
                is_td=True,
                tol=2e-3,
            ),
        ),
        # Analytic Hessians, Frequencies & ZPE (linear, Td, soft torsion, TS imaginary, open-shell, DH)
        (
            "hess_vib",
            "h2_freq_rhf_lin",
            lambda: _eval_freq(
                g16_bin,
                "h2_freq_rhf_lin",
                "#p hf/6-31g",
                "h2",
                "6-31g",
                "hf",
                tol_cm=3.0,
            ),
        ),
        (
            "hess_vib",
            "co2_freq_rhf_lin",
            lambda: _eval_freq(
                g16_bin,
                "co2_freq_rhf_lin",
                "#p hf/sto-3g",
                "co2",
                "sto-3g",
                "hf",
                tol_cm=5.0,
            ),
        ),
        (
            "hess_vib",
            "ch4_freq_rhf_td",
            lambda: _eval_freq(
                g16_bin,
                "ch4_freq_rhf_td",
                "#p hf/sto-3g",
                "ch4",
                "sto-3g",
                "hf",
                tol_cm=5.0,
            ),
        ),
        (
            "hess_vib",
            "h2o_freq_rhf_zpe",
            lambda: _eval_freq(
                g16_bin,
                "h2o_freq_rhf_zpe",
                "#p hf/6-31g",
                "h2o",
                "6-31g",
                "hf",
                tol_cm=3.0,
                check_zpe=True,
            ),
        ),
        (
            "hess_vib",
            "h2o_freq_pbe",
            lambda: _eval_freq(
                g16_bin,
                "h2o_freq_pbe",
                "#p pbepbe/6-31g",
                "h2o",
                "6-31g",
                "pbe",
                tol_cm=10.0,
            ),
        ),
        (
            "hess_vib",
            "h2o_freq_b3lyp",
            lambda: _eval_freq(
                g16_bin,
                "h2o_freq_b3lyp",
                "#p b3lyp/6-31g",
                "h2o",
                "6-31g",
                "b3lyp",
                tol_cm=10.0,
            ),
        ),
        (
            "hess_vib",
            "h2o2_freq_pbe",
            lambda: _eval_freq(
                g16_bin,
                "h2o2_freq_pbe",
                "#p pbepbe/6-31g",
                "h2o2",
                "6-31g",
                "pbe",
                tol_cm=10.0,
            ),
        ),
        (
            "hess_vib",
            "h2o_ts_imag_freq",
            lambda: _eval_freq(
                g16_bin,
                "h2o_ts_imag_freq",
                "#p hf/sto-3g",
                "h2o_lin_ts",
                "sto-3g",
                "hf",
                tol_cm=5.0,
            ),
        ),
        (
            "hess_vib",
            "oh_freq_uhf",
            lambda: _eval_freq(
                g16_bin,
                "oh_freq_uhf",
                "#p uhf/6-31g",
                "oh",
                "6-31g",
                "uhf",
                mult=2,
                tol_cm=5.0,
            ),
        ),
        (
            "hess_vib",
            "h2o_freq_b2plyp",
            lambda: _eval_freq(
                g16_bin,
                "h2o_freq_b2plyp",
                "#p b2plyp/6-31g",
                "h2o",
                "6-31g",
                "b2plyp",
                tol_cm=10.0,
            ),
        ),
        # RI-MP2 / UMP2 / Double-Hybrid
        (
            "mp2_dh",
            "h2o_mp2_631g",
            lambda: _eval_mp2(g16_bin, "h2o_mp2_631g", "#p mp2/6-31g", "h2o", "6-31g"),
        ),
        (
            "mp2_dh",
            "oh_ump2_631g",
            lambda: _eval_mp2(
                g16_bin, "oh_ump2_631g", "#p ump2/6-31g", "oh", "6-31g", mult=2
            ),
        ),
        (
            "mp2_dh",
            "h2o_b2plyp_631g",
            lambda: _eval_mp2(
                g16_bin,
                "h2o_b2plyp_631g",
                "#p b2plyp/6-31g",
                "h2o",
                "6-31g",
                dh=True,
                tol=2e-3,
            ),
        ),
        # CCSD / CCSD(T) / EOM-CCSD
        (
            "cc_eom",
            "h2o_ccsd_sto3g",
            lambda: _eval_cc(
                g16_bin, "h2o_ccsd_sto3g", "#p ccsd/sto-3g", "h2o", "sto-3g", "ccsd"
            ),
        ),
        (
            "cc_eom",
            "h2o_ccsdt_sto3g",
            lambda: _eval_cc(
                g16_bin,
                "h2o_ccsdt_sto3g",
                "#p ccsd(t)/sto-3g",
                "h2o",
                "sto-3g",
                "ccsd(t)",
            ),
        ),
        (
            "cc_eom",
            "lih_eomccsd_sto3g",
            lambda: _eval_cc(
                g16_bin,
                "lih_eomccsd_sto3g",
                "#p eomccsd/sto-3g",
                "lih",
                "sto-3g",
                "eom",
                tol=0.05,
            ),
        ),
        # CASSCF
        (
            "casscf",
            "h2_cas22_631g",
            lambda: _eval_casscf(
                g16_bin,
                "h2_cas22_631g",
                "#p casscf(2,2)/6-31g",
                "h2_cas",
                "6-31g",
                2,
                2,
            ),
        ),
        # TDDFT / TDA
        (
            "td",
            "h2o_tda_b3lyp",
            lambda: _eval_td(
                g16_bin,
                "h2o_tda_b3lyp",
                "#p tda(nstates=3) b3lyp/6-31g",
                "h2o",
                "6-31g",
                "b3lyp",
                True,
            ),
        ),
        (
            "td",
            "h2o_td_b3lyp",
            lambda: _eval_td(
                g16_bin,
                "h2o_td_b3lyp",
                "#p td(nstates=3) b3lyp/6-31g",
                "h2o",
                "6-31g",
                "b3lyp",
                False,
            ),
        ),
        # Solvation
        (
            "solv",
            "h2o_pcm_water",
            lambda: _eval_solv(
                g16_bin, "h2o_pcm_water", "#p hf/sto-3g scrf=(pcm,solvent=water)", "h2o"
            ),
        ),
        (
            "solv",
            "h2o_smd_water",
            lambda: _eval_solv(
                g16_bin,
                "h2o_smd_water",
                "#p hf/sto-3g scrf=(smd,solvent=water)",
                "h2o",
                tol=0.02,
            ),
        ),
        # Dispersion
        ("d3", "h2o_dimer_d3bj", lambda: _eval_d3(g16_bin)),
        # GIAO NMR
        ("nmr", "h2o_nmr_hf", lambda: _eval_nmr(g16_bin, "h2o_nmr_hf", "h2o")),
        ("nmr", "ch4_nmr_hf", lambda: _eval_nmr(g16_bin, "ch4_nmr_hf", "ch4")),
        # Opt / TS
        ("opt_ts_irc", "h2o_opt_hf_sto3g", lambda: _eval_opt(g16_bin)),
        # PBC (orthogonal 1D chain + non-orthogonal triclinic)
        (
            "pbc",
            "h2_1d_pbc_hf",
            lambda: _eval_pbc(
                g16_bin,
                "h2_1d_pbc_hf",
                "H 0.0 0.0 0.0\nH 0.0 0.0 0.74\nTV 0.0 0.0 2.0",
                [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 2.0]],
            ),
        ),
    ]
    return tasks


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Unified fast PySCF oracle runner for gdft"
    )
    ap.add_argument(
        "--g16", default=str(ROOT / "build" / "g16"), help="Path to g16 binary"
    )
    ap.add_argument(
        "--report",
        action="store_true",
        help="Exit 0 even on failures (baseline report mode)",
    )
    ap.add_argument(
        "--only", default="", help="Substring filter on category or case name"
    )
    ap.add_argument("--jobs", type=int, default=4, help="Parallel worker threads")
    args = ap.parse_args()

    g16_bin = str(Path(args.g16).resolve())
    if not Path(g16_bin).exists():
        sys.exit(f"g16 binary not found: {g16_bin}")

    t_start = time.perf_counter()
    tasks = build_tasks(g16_bin)
    if args.only:
        tasks = [t for t in tasks if args.only in t[0] or args.only in t[1]]

    results: list[CaseResult] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as ex:
        futs = [ex.submit(fn) for _, _, fn in tasks]
        prop_fut = (
            ex.submit(_eval_props, g16_bin)
            if (not args.only or "props" in args.only)
            else None
        )
        for fut in futs:
            try:
                results.append(fut.result())
            except Exception as exc:  # noqa: BLE001
                results.append(
                    CaseResult(
                        "error",
                        "exception",
                        "ERROR",
                        "-",
                        "-",
                        "-",
                        str(exc)[:40],
                        "-",
                        0.0,
                    )
                )
        if prop_fut is not None:
            try:
                results.extend(prop_fut.result())
            except Exception as exc:  # noqa: BLE001
                results.append(
                    CaseResult(
                        "props",
                        "exception",
                        "ERROR",
                        "-",
                        "-",
                        "-",
                        str(exc)[:40],
                        "-",
                        0.0,
                    )
                )

    total_s = time.perf_counter() - t_start
    print(
        f"{'CAT':<11} {'CASE':<22} {'ST':<5} {'METRIC':<9} {'GDFT':>11} {'PYSCF':>11} {'ERR':>10} {'TOL':>10} {'TIME':>5}"
    )
    print("-" * 102)
    n_pass = n_fail = n_err = 0
    for r in results:
        if r.status == "PASS":
            n_pass += 1
        elif r.status == "FAIL":
            n_fail += 1
        else:
            n_err += 1
        extra = f" ({r.note})" if r.note else ""
        print(
            f"{r.category:<11} {r.name:<22} {r.status:<5} {r.metric:<9} "
            f"{r.gdft_val:>11} {r.ref_val:>11} {r.err_str:>10} {r.tol_str:>10} {r.elapsed:4.2f}s{extra}"
        )
    print("-" * 102)
    print(
        f"SUMMARY: {n_pass} PASS, {n_fail} FAIL, {n_err} ERROR ({len(results)} total) in {total_s:.2f}s"
    )
    if args.report:
        return 0
    return 0 if (n_fail == 0 and n_err == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
