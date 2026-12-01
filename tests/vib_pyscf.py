"""Compare g16 harmonic frequencies and ZPE with PySCF references.

Equilibrium H2, H2O, N2 and CO plus harder held-outs, HF/STO-3G (plus
H2O/PBE) so the cluster gate stays fast. PySCF supplies every reference
number at gate time through pyscf.hessian.thermo; the only constants
here are honest noise-floor tolerances. Solvated cases are excluded:
agent C owns the solvation harness.

Run as: uv run --no-project --with pyscf python tests/vib_pyscf.py build/g16
"""

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

H2 = "H 0 0 0\nH 0 0 0.74\n"
N2 = "N 0 0 0\nN 0 0 1.098\n"
CO = "C 0 0 0\nO 0 0 1.128\n"
H2O = "O 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692\n"
# N2+ cation at its ~1.116 A minimum: open-shell UHF analytic Hessian.
N2PLUS = "N 0 0 0\nN 0 0 1.116\n"
# OH radical at ~0.97 A: doublet UHF, high stretch far from any resonance.
OH = "O 0 0 0\nH 0 0 0.97\n"
# Ozone at experimental geometry: triatomic with a low 679 cm-1 mode.
O3 = "O 0 0 0\nO 1.0885 0 0.6697\nO -1.0885 0 0.6697\n"
# N2 stretched to 1.5 A: soft real mode (~459 cm-1), still bound.
N2STR15 = "N 0 0 0\nN 0 0 1.5\n"
# name, atoms (Angstrom), charge, spin, method, basis, tol/cm-1, tol/Eh
# HF band (5.0/5e-5) is earned: analytic-vs-analytic Hessian, only DF
# noise separates the codes. DFT band (15.0/2e-4) adds PySCF grid noise.
# Open-shell UHF cases keep the HF band: both sides are UHF analytic.
# Deliberately excluded (screened locally, imaginary by design):
# N2 at 2.0 A (dissociation shoulder), bent H2O+ (imaginary), CO at
# 1.5 A (35.6 cm-1 mode too soft for a 5 cm-1 absolute band).
CASES = [
    ("h2", H2, 0, 0, "hf", "STO-3G", 5.0, 5e-5),
    ("n2", N2, 0, 0, "hf", "STO-3G", 5.0, 5e-5),
    ("co", CO, 0, 0, "hf", "STO-3G", 5.0, 5e-5),
    ("h2o", H2O, 0, 0, "hf", "STO-3G", 5.0, 5e-5),
    ("h2o_pbe", H2O, 0, 0, "pbepbe", "STO-3G", 15.0, 2e-4),
    ("n2plus", N2PLUS, 1, 1, "hf", "STO-3G", 5.0, 5e-5),
    ("oh", OH, 0, 1, "hf", "STO-3G", 5.0, 5e-5),
    ("o3", O3, 0, 0, "hf", "STO-3G", 5.0, 5e-5),
    ("n2str15", N2STR15, 0, 0, "hf", "STO-3G", 5.0, 5e-5),
]
FUNCTIONALS = {"hf": None, "pbepbe": "pbe,pbe"}
AU_TO_CM = 219474.6313705


def route_of(spin, method, basis):
    return f"{'u' if spin else ''}{method}/{basis} Freq SCF=Tight"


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


def parse_freq_log(log):
    wnums = []
    for line in log.splitlines():
        if "Frequencies --" in line:
            wnums += [float(x) for x in re.findall(r"-?\d+\.\d+", line)]
    m = re.search(r"Zero-point correction=\s+(\S+)\s+\(Hartree/Particle\)", log)
    if not wnums or not m:
        sys.exit(f"no frequencies/ZPE in log:\n{log[-2000:]}")
    return wnums, float(m.group(1))


def pyscf_freqs(atoms, charge, spin, method, basis):
    from pyscf import dft, gto, hessian, scf

    mol = gto.M(
        atom=atoms,
        basis=basis.lower(),
        unit="Angstrom",
        charge=charge,
        spin=spin,
        verbose=0,
    )
    if FUNCTIONALS[method]:
        mf = (dft.UKS if spin else dft.RKS)(mol)
        mf.xc = FUNCTIONALS[method]
    else:
        mf = (scf.UHF if spin else scf.RHF)(mol)
    mf.conv_tol = 1e-9
    mf.kernel()
    if not mf.converged:
        sys.exit(f"PySCF SCF did not converge for {atoms!r}")
    hclass = hessian.uhf.Hessian if spin and not FUNCTIONALS[method] else None
    if hclass is None:
        hclass = (
            hessian.uks.Hessian
            if (spin and FUNCTIONALS[method])
            else hessian.rks.Hessian
            if FUNCTIONALS[method]
            else hessian.rhf.Hessian
        )
    hess = hclass(mf).kernel()
    from pyscf.hessian import thermo

    info = thermo.harmonic_analysis(mol, hess)
    if isinstance(info, dict):
        raw = [float(x) for x in info["freq_wavenumber"]]
    else:
        raw = [float(x) for x in info[0]]
    pos = sorted(w for w in raw if w > 0.0)
    zpe = 0.5 * sum(pos) / AU_TO_CM
    return raw, pos, zpe


def write_inputs(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, atoms, charge, spin, method, basis, _tw, _tz in CASES:
        route = route_of(spin, method, basis)
        (folder / f"{name}.gjf").write_text(
            f"# {route}\n\n{name}\n\n{charge} {spin + 1}\n{atoms}\n"
        )
    print(f"wrote {len(CASES)} inputs to {folder}")


def compare_logs(folder):
    folder = Path(folder)
    worst_w, worst_z, nfail = 0.0, 0.0, 0
    for name, atoms, charge, spin, method, basis, tol_w, tol_z in CASES:
        log = (folder / f"{name}.log").read_text()
        w_g, z_g = parse_freq_log(log)
        raw_p, pos_p, z_p = pyscf_freqs(atoms, charge, spin, method, basis)
        bad_g = [w for w in w_g if w < 0.0]
        bad_p = [w for w in raw_p if w < -1.0]
        pos_g = sorted(w for w in w_g if w >= 0.0)
        ok = not bad_g and not bad_p and len(pos_g) == len(pos_p)
        dw, dz = 0.0, abs(z_g - z_p)
        if ok:
            dw = max(abs(a - b) for a, b in zip(pos_g, pos_p))
        ok = ok and dw <= tol_w and dz <= tol_z
        nfail += not ok
        worst_w = max(worst_w, dw)
        worst_z = max(worst_z, dz)
        print(
            f"{name:7s} {method:6s} n_gdft={len(pos_g):2d} "
            f"n_pyscf={len(pos_p):2d} dw={dw:.2f}cm-1 "
            f"z_gdft={z_g:.7f} z_pyscf={z_p:.7f} dz={dz:.2e} "
            f"{'OK' if ok else 'FAIL'}"
        )
    print(f"worst dw={worst_w:.2f}cm-1 worst dz={worst_z:.2e} fails={nfail}")
    sys.exit(1 if nfail else 0)


def main():
    if "--gen-only" in sys.argv:
        write_inputs(sys.argv[sys.argv.index("--gen-only") + 1])
        return
    if "--compare-only" in sys.argv:
        compare_logs(sys.argv[sys.argv.index("--compare-only") + 1])
        return
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    binary = Path(args[0]) if args else None
    if not binary or not binary.exists():
        sys.exit("usage: python tests/vib_pyscf.py <g16 binary> [--keep dir]")
    keep = None
    if "--keep" in sys.argv:
        keep = Path(sys.argv[sys.argv.index("--keep") + 1])
    with tempfile.TemporaryDirectory() as tmp:
        folder = keep if keep else Path(tmp)
        if keep:
            keep.mkdir(parents=True, exist_ok=True)
        for name, atoms, charge, spin, method, basis, _tw, _tz in CASES:
            run_g16(
                binary, folder, name, route_of(spin, method, basis), charge, spin, atoms
            )
        compare_logs(folder)


if __name__ == "__main__":
    main()
