"""Compare g16 SCF energies and iteration counts with PySCF on solver edge cases.

Sanity molecules plus known SCF stressors: stretched bonds (static correlation),
open shells, and an anion. Energies must match; the gdft iteration count is capped
per the solver metric (stable, low, consistent across thread counts).

Run as: uv run --no-project --with pyscf python tests/scf_pyscf.py build/g16
"""

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

H2_EQ = "H 0 0 0\nH 0 0 0.74\n"
H2_STR = "H 0 0 0\nH 0 0 3.0\n"
N2_STR = "N 0 0 0\nN 0 0 2.5\n"
N2_MID = "N 0 0 0\nN 0 0 2.0\n"
O3 = "O 0 0 0\nO 1.0 0 0.5\nO 2.0 0 0\n"
H2OBENT = "O 0 0 0\nH 1 0 0\nH 0 1 0\n"
H2OSTR3X = "O 0 0 0\nH 0 0 2.2\nH 0 0 -2.2\n"
O2 = "O 0 0 0\nO 0 0 1.21\n"
WATER = "O 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692\n"
METHANE = "C 0 0 0\nH 0.629118 0.629118 0.629118\nH -0.629118 -0.629118 0.629118\nH -0.629118 0.629118 -0.629118\nH 0.629118 -0.629118 -0.629118\n"
OHM = "O 0.0 0.0 0.0\nH 0.0 0.0 0.97\n"
OH = "O 0.0 0.0 0.0\nH 0.0 0.0 0.97\n"
CO = "C 0 0 0\nO 0 0 1.128\n"
AMM = "N 0.0 0.0 0.0\nH 0.629118 0.629118 0.629118\nH -0.629118 -0.629118 0.629118\nH -0.629118 0.629118 -0.629118\nH 0.629118 -0.629118 -0.629118\n"
WSTR = "O 0.0 0.0 0.1173\nH 0.0 0.7572 -1.5\nH 0.0 -0.7572 -1.5\n"
NO = "N 0 0 0\nO 0 0 1.15\n"
CH3 = "C 0 0 0\nH 1.09 0 0\nH -0.545 0.9445 0\nH -0.545 -0.9445 0\n"
LIF = "Li 0 0 0\nF 0 0 2.2\n"
COSTR = "C 0 0 0\nO 0 0 2.0\n"
FE = "Fe 0 0 0\n"
N2PLUS = "N 0 0 0\nN 0 0 2.0\n"
C2STR = "C 0 0 0\nC 0 0 2.0\n"
CF = "C 0 0 0\nF 0 0 1.27\n"
TICL4 = "Ti 0 0 0\nCl 1.253 1.253 1.253\nCl -1.253 -1.253 1.253\nCl -1.253 1.253 -1.253\nCl 1.253 -1.253 -1.253\n"
NO2 = "N 0 0 0\nO 0 1.09 0.48\nO 0 -1.09 0.48\n"
SIO = "Si 0 0 0\nO 0 0 1.51\n"
CLO = "Cl 0 0 0\nO 0 0 1.57\n"
FHSTR = "F 0 0 0\nH 0 0 1.8\n"
O2PLUS = "O 0 0 0\nO 0 0 1.12\n"
FMINUS = "F 0 0 0\n"
SO = "S 0 0 0\nO 0 0 1.49\n"
MN = "Mn 0 0 0\n"
NACL = "Na 0 0 0\nCl 0 0 4.0\n"
FEO_STR = "Fe 0 0 0\nO 0 0 2.5\n"
CR = "Cr 0 0 0\n"
NI = "Ni 0 0 0\n"
CH2S = "C 0 0 0\nH 1.0 0 0\nH -0.5 0.866 0\n"
SISTR = "Si 0 0 0\nO 0 0 2.5\n"
N_ATOM = "N 0 0 0\n"
O_ATOM = "O 0 0 0\n"
O2STR = "O 0 0 0\nO 0 0 2.0\n"
# name, atoms, charge, spin, basis
MOLECULES = {
    "water": (WATER, 0, 0, "6-31G"),
    "methane": (METHANE, 0, 0, "6-31G"),
    "h2eq": (H2_EQ, 0, 0, "6-31G"),
    "h2str": (H2_STR, 0, 0, "6-31G"),
    "n2str": (N2_STR, 0, 0, "STO-3G"),
    "o2": (O2, 0, 2, "STO-3G"),
    "n2mid": (N2_MID, 0, 0, "STO-3G"),
    "o3": (O3, 0, 0, "STO-3G"),
    "h2obent": (H2OBENT, 0, 0, "6-31G"),
    "h2ostr3x": (H2OSTR3X, 0, 0, "6-31G"),
    "ohminus": (OHM, -1, 0, "6-31G"),
    "oh": (OH, 0, 1, "6-31G"),
    "co": (CO, 0, 0, "6-31G"),
    "ammonium": (AMM, 1, 0, "6-31G"),
    "wstr": (WSTR, 0, 0, "6-31G"),
    "no": (NO, 0, 1, "STO-3G"),
    "ch3": (CH3, 0, 1, "6-31G"),
    "lif": (LIF, 0, 0, "6-31G"),
    "costr": (COSTR, 0, 0, "6-31G"),
    "fe": (FE, 0, 4, "STO-3G"),
    "n2plus": (N2PLUS, 1, 1, "STO-3G"),
    "c2str": (C2STR, 0, 0, "STO-3G"),
    "cf": (CF, 0, 1, "STO-3G"),
    "ticl4": (TICL4, 0, 0, "LANL2DZ"),
    "no2": (NO2, 0, 1, "STO-3G"),
    "sio": (SIO, 0, 0, "STO-3G"),
    "clo": (CLO, 0, 1, "STO-3G"),
    "fhstr": (FHSTR, 0, 0, "6-31G"),
    "o2plus": (O2PLUS, 1, 1, "STO-3G"),
    "fminus": (FMINUS, -1, 0, "6-31G"),
    "so": (SO, 0, 2, "STO-3G"),
    "mn": (MN, 0, 5, "STO-3G"),
    "nacl": (NACL, 0, 0, "STO-3G"),
    "feo_str": (FEO_STR, 0, 4, "STO-3G"),
    "cr_q": (CR, 0, 4, "STO-3G"),
    "ni_t": (NI, 0, 2, "STO-3G"),
    "ohminus_d": (OHM, -1, 0, "6-31+G*"),
    "fminus_d": (FMINUS, -1, 0, "6-31+G*"),
    "ch2s": (CH2S, 0, 0, "6-31G"),
    "sistr": (SISTR, 0, 0, "STO-3G"),
    "n_atom": (N_ATOM, 0, 3, "STO-3G"),
    "o_atom": (O_ATOM, 0, 2, "STO-3G"),
    "o2str": (O2STR, 0, 2, "STO-3G"),
    "n2_str2": ("N 0 0 0\nN 0 0 2.2\n", 0, 0, "STO-3G"),
    "tih4": (
        "Ti 0 0 0\nH 0.98 0.98 0.98\nH -0.98 -0.98 0.98\nH -0.98 0.98 -0.98\nH 0.98 -0.98 -0.98\n",
        0,
        0,
        "STO-3G",
    ),
    "azulene": (
        "C 0.000 0.720 0.000\nC 0.000 -0.720 0.000\nC 1.180 1.380 0.000\nC 1.180 -1.380 0.000\nC 2.380 0.690 0.000\nC 2.380 -0.690 0.000\nC -1.240 1.310 0.000\nC -1.240 -1.310 0.000\nC -2.380 0.620 0.000\nC -2.380 -0.620 0.000\nH 1.180 2.460 0.000\nH 1.180 -2.460 0.000\nH 3.310 1.240 0.000\nH 3.310 -1.240 0.000\nH -1.300 2.390 0.000\nH -1.300 -2.390 0.000\nH -3.320 1.160 0.000\nH -3.320 -1.160 0.000\n",
        0,
        0,
        "def2-SVP",
    ),
    "c2h4_tw": (
        "C 0.0 0.0 0.67\nC 0.0 0.0 -0.67\nH 0.0 0.93 1.23\nH 0.0 -0.93 1.23\nH 0.898 0.241 -1.23\nH -0.898 -0.241 -1.23\n",
        0,
        0,
        "STO-3G",
    ),
    "mno4_m": (
        "Mn 0.0 0.0 0.0\nO 0.94 0.94 0.94\nO -0.94 -0.94 0.94\nO -0.94 0.94 -0.94\nO 0.94 -0.94 -0.94\n",
        -1,
        0,
        "STO-3G",
    ),
    "feh2": (
        "Fe 0.0 0.0 0.0\nH 0.0 0.0 1.65\nH 0.0 0.0 -1.65\n",
        0,
        4,
        "STO-3G",
    ),
    "cn_m_d": ("C 0 0 0\nN 0 0 1.18\n", -1, 0, "6-31+G*"),
    "o2_m_d": ("O 0 0 0\nO 0 0 1.35\n", -1, 1, "6-31+G*"),
    "nh3_bh3": (
        "N 0.0 0.0 0.83\nB 0.0 0.0 -0.83\nH 0.94 0.0 1.18\nH -0.47 0.814 1.18\nH -0.47 -0.814 1.18\nH 1.14 0.0 -1.16\nH -0.57 0.987 -1.16\nH -0.57 -0.987 -1.16\n",
        0,
        0,
        "STO-3G",
    ),
    "lif_str": ("Li 0 0 0\nF 0 0 3.5\n", 0, 0, "STO-3G"),
    "gly_zwit": (
        "N -1.45 0.12 0.0\nC -0.05 0.55 0.0\nC 0.90 -0.65 0.0\nO 2.12 -0.45 0.0\nO 0.42 -1.80 0.0\nH -1.55 -0.90 0.0\nH -1.95 0.50 0.82\nH -1.95 0.50 -0.82\nH 0.15 1.15 0.89\nH 0.15 1.15 -0.89\n",
        0,
        0,
        "STO-3G",
    ),
    "naphth": (
        "C 0.0 0.71 0.0\nC 0.0 -0.71 0.0\nC 1.24 1.40 0.0\nC 1.24 -1.40 0.0\nC 2.43 0.70 0.0\nC 2.43 -0.70 0.0\nC -1.24 1.40 0.0\nC -1.24 -1.40 0.0\nC -2.43 0.70 0.0\nC -2.43 -0.70 0.0\nH 1.24 2.48 0.0\nH 1.24 -2.48 0.0\nH 3.37 1.24 0.0\nH 3.37 -1.24 0.0\nH -1.24 2.48 0.0\nH -1.24 -2.48 0.0\nH -3.37 1.24 0.0\nH -3.37 -1.24 0.0\n",
        0,
        0,
        "def2-SVP",
    ),
    "znh2": ("Zn 0 0 0\nH 0 0 1.54\nH 0 0 -1.54\n", 0, 0, "def2-SVP"),
    "cucl2": ("Cu 0 0 0\nCl 0 0 2.05\nCl 0 0 -2.05\n", 0, 1, "STO-3G"),
    "ch2_t": ("C 0 0 0\nH 0 0.99 0.43\nH 0 -0.99 0.43\n", 0, 2, "6-31G"),
    "c2h3": (
        "C 0.0 0.0 0.0\nC 1.31 0.0 0.0\nH -0.55 0.92 0.0\nH -0.55 -0.92 0.0\nH 1.88 0.90 0.0\n",
        0,
        1,
        "STO-3G",
    ),
    "hco": ("C 0.0 0.0 0.0\nO 0.0 0.0 1.18\nH 0.95 0.0 -0.55\n", 0, 1, "6-31G"),
    "hf_str2": ("H 0 0 0\nF 0 0 1.8\n", 0, 0, "6-31G"),
    "h2o_nh3": (
        "O 0.0 0.0 0.0\nH 0.96 0.0 0.0\nH -0.24 0.93 0.0\nN 2.85 0.0 0.0\nH 3.25 0.94 0.0\nH 3.25 -0.47 0.81\nH 3.25 -0.47 -0.81\n",
        0,
        0,
        "6-31G",
    ),
}
# gdft route method and the PySCF functional; None is Hartree-Fock
FUNCTIONALS = {"hf": None, "pbepbe": "pbe,pbe", "b3lyp": "HYB_GGA_XC_B3LYP"}
# molecule, method; stressors run HF+PBE, sanity runs all three
CASES = [
    ("water", "hf"),
    ("water", "pbepbe"),
    ("water", "b3lyp"),
    ("methane", "hf"),
    ("methane", "b3lyp"),
    ("h2eq", "hf"),
    ("h2str", "hf"),
    ("h2str", "pbepbe"),
    ("n2str", "hf"),
    ("o2", "hf"),
    ("o2", "pbepbe"),
    ("o2", "b3lyp"),
    ("ohminus", "hf"),
    ("oh", "hf"),
    ("oh", "pbepbe"),
    ("co", "hf"),
    ("co", "pbepbe"),
    ("methane", "pbepbe"),
    ("h2eq", "pbepbe"),
    ("ammonium", "hf"),
    ("ammonium", "b3lyp"),
    ("wstr", "hf"),
    ("wstr", "pbepbe"),
    ("n2mid", "hf"),
    ("n2mid", "pbepbe"),
    ("o3", "hf"),
    ("h2obent", "hf"),
    ("h2ostr3x", "hf"),
    ("h2ostr3x", "pbepbe"),
    ("no", "hf"),
    ("no", "pbepbe"),
    ("ch3", "hf"),
    ("lif", "hf"),
    ("costr", "hf"),
    ("costr", "pbepbe"),
    ("fe", "hf"),
    ("n2plus", "hf"),
    ("c2str", "hf"),
    ("cf", "hf"),
    ("no2", "hf"),
    ("sio", "hf"),
    ("c2str", "pbepbe"),
    ("ch3", "pbepbe"),
    ("ticl4", "hf"),
    ("clo", "hf"),
    ("clo", "pbepbe"),
    ("fhstr", "hf"),
    ("o2plus", "hf"),
    ("fminus", "hf"),
    ("so", "hf"),
    ("mn", "hf"),
    ("nacl", "hf"),
    ("cr_q", "hf"),
    ("ohminus_d", "hf"),
    ("fminus_d", "hf"),
    ("ch2s", "hf"),
    ("n_atom", "hf"),
    ("o_atom", "hf"),
    ("o2str", "hf"),
    ("sistr", "hf"),
    ("feo_str", "hf"),
    ("ni_t", "hf"),
    ("o3", "pbepbe"),
    ("n2_str2", "hf"),
    ("tih4", "hf"),
    ("azulene", "hf"),
    ("c2h4_tw", "hf"),
    ("mno4_m", "hf"),
    ("feh2", "hf"),
    ("cn_m_d", "hf"),
    ("o2_m_d", "hf"),
    ("nh3_bh3", "pbepbe"),
    ("lif_str", "hf"),
    ("gly_zwit", "hf"),
    ("naphth", "hf"),
    ("znh2", "hf"),
    ("ticl4", "pbepbe"),
    ("ch2_t", "hf"),
    ("c2h3", "hf"),
    ("hco", "hf"),
    ("hf_str2", "hf"),
    ("h2o_nh3", "pbepbe"),
]
# Tolerances: DF error on HF up to ~2.5e-4; DFT grid noise up to ~8e-4.
TOL_E_HF, TOL_E_DFT = 5e-4, 2e-3
# h2ostr3x PBE breaks spin symmetry in UKS (S2=1.58); RKS stays symmetric (known limitation).
UKS_REF = {("h2ostr3x", "pbepbe")}
EXPECT_UNCONV = set()
# feo_str UHF reaches a lower-energy minimum (-1322.82 Ha) than PySCF minao/atom/1e (-1322.67 Ha).
VARIATIONAL_UHF = {("feo_str", "hf")}
MAX_IT = 30


def run_g16(binary, folder, name, route, charge, spin, atoms):
    (folder / f"{name}.gjf").write_text(
        f"# {route}\n\n{name}\n\n{charge} {spin + 1}\n{atoms}\n"
    )
    env = dict(os.environ)
    p = subprocess.run(
        [str(binary), str(folder / f"{name}.gjf"), str(folder / f"{name}.log")],
        check=False,
        capture_output=True,
        text=True,
        env=env,
        cwd=folder,
    )
    if p.returncode != 0:
        sys.exit(f"g16 failed on {name}:\n{p.stdout[-2000:]}\n{p.stderr[-2000:]}")
    return (folder / f"{name}.log").read_text()


def parse_log(log):
    m = re.search(r"SCF Done:\s+E\(\S+\)\s+=\s+(-?\d+\.\d+)", log)
    if not m:
        sys.exit(f"no SCF Done in log:\n{log[-2000:]}")
    m2 = re.search(r"after\s+(\d+)\s+cycles", log)
    it = (
        int(m2.group(1))
        if m2
        else len(re.findall(r"^ Cycle\s+\d+", log, flags=re.MULTILINE))
    )
    if "Convergence criterion not met" in log:
        sys.exit("g16 SCF did not converge")
    return float(m.group(1)), it


def pyscf_energy(atoms, charge, spin, basis, functional, uks=False):
    from pyscf import dft, gto, scf

    mol = gto.M(
        atom=atoms,
        charge=charge,
        spin=spin,
        basis=basis,
        ecp="lanl2dz" if basis.upper() == "LANL2DZ" else None,
        cart=("*" in basis),
        verbose=0,
    )
    guesses = ["minao", "atom", "1e"] if (uks or spin) else ["minao"]
    best_e, best_it = 1e30, 0
    for ig in guesses:
        mf = (
            (dft.UKS(mol) if (uks or spin) else dft.RKS(mol))
            if functional
            else (scf.UHF(mol) if (uks or spin) else scf.RHF(mol))
        )
        if functional:
            mf.xc = functional
        mf.init_guess = ig
        mf.conv_tol = 1e-9
        cycles = []
        mf.callback = lambda envs, c=cycles: c.append(envs["e_tot"])
        e = mf.kernel()
        if not mf.converged:
            mf = mf.newton()
            mf.callback = lambda envs, c=cycles: c.append(envs["e_tot"])
            e = mf.kernel()
        if mf.converged and e < best_e:
            best_e, best_it = e, len(cycles)
    if best_e > 1e29:
        return e, len(cycles)
    return best_e, best_it


def write_inputs(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, func in CASES:
        atoms, charge, spin, basis = MOLECULES[name]
        route = f"{'u' if spin else ''}{'b3lyp' if func == 'b3lyp' else ('pbepbe' if func == 'pbepbe' else 'hf')}/{basis} NoSymm SCF=Tight"
        (folder / f"{name}_{func}.gjf").write_text(
            f"# {route}\n\n{name}_{func}\n\n{charge} {spin + 1}\n{atoms}\n"
        )
    print(f"wrote {len(CASES)} inputs to {folder}")


def compare_logs(folder):
    common_dir = str(Path(__file__).resolve().parents[2] / "common")
    if common_dir not in sys.path:
        sys.path.insert(0, common_dir)
    from df_report import render_table

    folder = Path(folder)
    worst_e, worst_it, nfail = 0.0, 0, 0
    rows = []
    for name, func in CASES:
        atoms, charge, spin, basis = MOLECULES[name]
        log = (folder / f"{name}_{func}.log").read_text()
        if (name, func) in EXPECT_UNCONV:
            unconv = "Convergence criterion not met" in log
            e_p, it_p = pyscf_energy(
                atoms, charge, spin, basis, FUNCTIONALS[func], True
            )
            rows.append(
                {
                    "molecule": name,
                    "func": func,
                    "E_gdft": "unconv" if unconv else "conv",
                    "E_pyscf": f"{e_p:.10f}",
                    "dE": "",
                    "it_gdft": "",
                    "it_pyscf": it_p,
                    "status": "OK (known limitation)"
                    if unconv
                    else "FAIL (now converges: upgrade to UKS energy)",
                }
            )
            nfail += not unconv
            continue
        e_g, it_g = parse_log(log)
        u = (name, func) in UKS_REF
        e_p, it_p = pyscf_energy(atoms, charge, spin, basis, FUNCTIONALS[func], u)
        de = abs(e_g - e_p)
        tol = TOL_E_HF if func == "hf" else TOL_E_DFT
        var_ok = (name, func) in VARIATIONAL_UHF and e_g <= e_p + tol
        ok = (de <= tol or var_ok) and it_g <= MAX_IT
        nfail += not ok
        worst_e = max(worst_e, de)
        worst_it = max(worst_it, it_g)
        rows.append(
            {
                "molecule": name,
                "func": func,
                "E_gdft": f"{e_g:.10f}",
                "E_pyscf": f"{e_p:.10f}",
                "dE": f"{de:.2e}",
                "it_gdft": it_g,
                "it_pyscf": f"{it_p} (UKS)" if u else str(it_p),
                "status": "OK" if ok else "FAIL",
            }
        )
    print(
        render_table(
            rows,
            [
                "molecule",
                "func",
                "E_gdft",
                "E_pyscf",
                "dE",
                "it_gdft",
                "it_pyscf",
                "status",
            ],
            title=f"SCF PYSCF (worst dE={worst_e:.2e} worst it={worst_it} fails={nfail})",
        )
    )
    sys.exit(1 if nfail else 0)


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
        sys.exit("usage: python tests/scf_pyscf.py <g16 binary> [--keep dir]")
    common_dir = str(Path(__file__).resolve().parents[2] / "common")
    if common_dir not in sys.path:
        sys.path.insert(0, common_dir)
    from df_report import render_table

    worst_e, worst_it, nfail = 0.0, 0, 0
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        folder = keep if keep else Path(tmp)
        if keep:
            keep.mkdir(parents=True, exist_ok=True)
        for name, func in CASES:
            atoms, charge, spin, basis = MOLECULES[name]
            route = f"{'u' if spin else ''}{'b3lyp' if func == 'b3lyp' else ('pbepbe' if func == 'pbepbe' else 'hf')}/{basis} NoSymm SCF=Tight"
            log = run_g16(binary, folder, f"{name}_{func}", route, charge, spin, atoms)
            if (name, func) in EXPECT_UNCONV:
                unconv = "Convergence criterion not met" in log
                e_p, it_p = pyscf_energy(
                    atoms, charge, spin, basis, FUNCTIONALS[func], True
                )
                rows.append(
                    {
                        "molecule": name,
                        "func": func,
                        "E_gdft": "unconv" if unconv else "conv",
                        "E_pyscf": f"{e_p:.10f}",
                        "dE": "",
                        "it_gdft": "",
                        "it_pyscf": it_p,
                        "status": "OK (known limitation)"
                        if unconv
                        else "FAIL (now converges: upgrade to UKS energy)",
                    }
                )
                nfail += not unconv
                continue
            e_g, it_g = parse_log(log)
            u = (name, func) in UKS_REF
            e_p, it_p = pyscf_energy(atoms, charge, spin, basis, FUNCTIONALS[func], u)
            de = abs(e_g - e_p)
            tol = TOL_E_HF if func == "hf" else TOL_E_DFT
            var_ok = (name, func) in VARIATIONAL_UHF and e_g <= e_p + tol
            ok = (de <= tol or var_ok) and it_g <= MAX_IT
            nfail += not ok
            worst_e = max(worst_e, de)
            worst_it = max(worst_it, it_g)
            rows.append(
                {
                    "molecule": name,
                    "func": func,
                    "E_gdft": f"{e_g:.10f}",
                    "E_pyscf": f"{e_p:.10f}",
                    "dE": f"{de:.2e}",
                    "it_gdft": it_g,
                    "it_pyscf": f"{it_p} (UKS)" if u else str(it_p),
                    "status": "OK" if ok else "FAIL",
                }
            )
    print(
        render_table(
            rows,
            [
                "molecule",
                "func",
                "E_gdft",
                "E_pyscf",
                "dE",
                "it_gdft",
                "it_pyscf",
                "status",
            ],
            title=f"SCF PYSCF (worst dE={worst_e:.2e} worst it={worst_it} fails={nfail})",
        )
    )
    sys.exit(1 if nfail else 0)


import pytest as _pytest

_COMMON = Path(__file__).resolve().parents[2] / "common"
if str(_COMMON) not in sys.path:
    sys.path.insert(0, str(_COMMON))

from pyscf_oracle import GEOM as _ORACLE_GEOM
from pyscf_oracle import assert_sp_matches_pyscf as _assert_sp

UHF_ROHF_FAST_CASES = [
    ("o2_uhf_sto3g", "#p uhf/sto-3g", "o2", "sto-3g", "uhf", 0, 3, 1e-4),
    ("o2_rohf_sto3g", "#p rohf/sto-3g", "o2", "sto-3g", "rohf", 0, 3, 1e-4),
    ("oh_uhf_631g", "#p uhf/6-31g", "oh", "6-31g", "uhf", 0, 2, 1e-4),
    ("ch3_rohf_631g", "#p rohf/6-31g", "ch3", "6-31g", "rohf", 0, 2, 1e-4),
    ("fe_quintet_uhf", "#p uhf/sto-3g", "fe_atom", "sto-3g", "uhf", 0, 5, 1e-4),
    (
        "nh4_2p_rohf_def2svp",
        "#p rohf/def2svp",
        "nh4_d2d",
        "def2-svp",
        "rohf",
        2,
        2,
        1e-4,
    ),
]


@_pytest.mark.parametrize(
    ("name", "route", "geom_key", "basis", "method", "charge", "mult", "tol"),
    UHF_ROHF_FAST_CASES,
    ids=[c[0] for c in UHF_ROHF_FAST_CASES],
)
def test_uhf_rohf_sp(
    g16_bin: str,
    name: str,
    route: str,
    geom_key: str,
    basis: str,
    method: str,
    charge: int,
    mult: int,
    tol: float,
) -> None:
    _assert_sp(
        g16_bin, route, _ORACLE_GEOM[geom_key], basis, method, charge, mult, tol=tol
    )


@_pytest.mark.slow
@_pytest.mark.parametrize(
    ("name", "route", "method", "charge", "mult", "tol"),
    [
        ("anthracene_cat_rohf_ccpvdz", "#p rohf/cc-pvdz", "rohf", 1, 2, 3e-3),
        ("anthracene_cat_uhf_ccpvdz", "#p uhf/cc-pvdz", "uhf", 1, 2, 3e-3),
    ],
    ids=["anthracene_cat_rohf_ccpvdz", "anthracene_cat_uhf_ccpvdz"],
)
def test_anthracene_open_shell_ccpvdz(
    g16_bin: str, name: str, route: str, method: str, charge: int, mult: int, tol: float
) -> None:
    _assert_sp(
        g16_bin,
        route,
        _ORACLE_GEOM["anthracene"],
        "cc-pvdz",
        method,
        charge,
        mult,
        tol=tol,
        timeout=180,
    )


@_pytest.mark.slow
def test_scf_pyscf_full_suite(g16_bin: str) -> None:
    old_argv = sys.argv[:]
    try:
        sys.argv = [__file__, g16_bin]
        main()
    finally:
        sys.argv = old_argv


if __name__ == "__main__":
    main()
