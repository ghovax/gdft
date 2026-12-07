"""Compare g16 harmonic frequencies and ZPE with PySCF references.

Equilibrium molecules plus solver-breaking edge cases (near-linear bends,
floppy torsions, degenerate stretches, heavy-atom low modes, H-bonded dimer
shifts, anharmonic X-H stretches), HF/STO-3G (plus H2O/PBE) so the cluster
gate stays fast. PySCF supplies every reference number at gate time through
pyscf.hessian.thermo; the only constants here are honest noise-floor
tolerances. Upstream harmonic_analysis projects 3N-5 modes for linear
molecules (rotor_type LINEAR branch), so CO2/HCN/C2H2 compare 4 modes on
both sides. The hand-built dimer is saddle-graded by cross-code agreement,
not by a minimum premise; ZPE bands scale with mode count (see zpe_tol).
Solvated cases are excluded: agent C owns the solvation harness.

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
# Edge-case geometries (all closed-shell RHF; bond lengths are standard
# equilibrium values, so every Hessian below is positive definite by
# construction except where noted):
CO2 = "C 0 0 0\nO 0 0 1.1621\nO 0 0 -1.1621\n"  # linear: degenerate bend pair
# CO2 bent to 175 deg: near-linear bend splits the degenerate pair; 5 deg off
# the minimum keeps the Hessian positive definite (O(theta^2) perturbation of
# a gapped spectrum). First cluster run is the arbiter for this row.
CO2BENT5 = "C 0 0 0\nO 1.1621 0 0\nO -1.15766 0.10129 0\n"
HCN = "H 0 0 0\nC 0 0 1.0655\nN 0 0 2.2187\n"  # linear, no symmetry degeneracy
C2H2 = "C 0 0 -0.6015\nC 0 0 0.6015\nH 0 0 -1.662\nH 0 0 1.662\n"
CH4 = (
    "C 0 0 0\nH 0.6276 0.6276 0.6276\nH 0.6276 -0.6276 -0.6276\n"
    "H -0.6276 0.6276 -0.6276\nH -0.6276 -0.6276 0.6276\n"
)  # Td stretches
NH3 = (
    "N 0 0 0\nH 0 0.9371 -0.38103\nH -0.81155 -0.46855 -0.38103\n"
    "H 0.81155 -0.46855 -0.38103\n"
)  # umbrella inversion mode
CCL4 = (
    "C 0 0 0\nCl 1.02 1.02 1.02\nCl 1.02 -1.02 -1.02\n"
    "Cl -1.02 1.02 -1.02\nCl -1.02 -1.02 1.02\n"
)  # heavy-atom low E mode
SIH4 = (
    "Si 0 0 0\nH 0.85437 0.85437 0.85437\nH 0.85437 -0.85437 -0.85437\n"
    "H -0.85437 0.85437 -0.85437\nH -0.85437 -0.85437 0.85437\n"
)
HF = "H 0 0 0\nF 0 0 0.9168\n"  # X-H high-frequency end (~4000 cm-1)
HCL = "H 0 0 0\nCl 0 0 1.2746\n"
# trans would be a saddle: gauche (O-O 1.475, O-H 0.97, OOH 94.8, dih 112 deg)
# is the minimum; the torsion (~300 cm-1) is the floppy-mode probe.
H2O2 = "O 0.033586 -0.035786 0.021141\nO 1.427796 0.031853 -0.013232\nH -0.207864 0.934899 -0.020694\nH 1.666482 -0.480966 0.812784\n"
# Water dimer: linear O-H...O bond (O-O 2.98 A), acceptor bisector +z toward
# the donor. Gate 205870 proved this hand-built geometry is NOT stationary at
# HF/STO-3G: both independent analytic Hessians agree it is a saddle
# (n_gdft=n_pyscf=7 of 12, 5 shared imaginary modes, survivors dw=0.00 cm-1,
# dz=6.38e-06 Eh). Cross-code agreement to displayed precision exonerates the
# engine and refutes the geometry as a minimum, so the dimer is NOT in CASES
# (no all-real/absolute-band premise at a saddle). It is graded in
# compare_logs by agreement instead, and the redshift pin reads the O-H
# stretch window there: stretch curvatures are Eh/bohr^2-scale and cannot
# invert without bond rupture, so the top-4 survivors are the four O-H
# stretches with the donor bound-OH lowest (premise enforced at gate time by
# STRETCH_FLOOR, set by spectroscopy not by gate numbers).
H2ODIMER = (
    "O 0 0 0\nH 0.7572 0 -0.5869\nH -0.7572 0 -0.5869\n"
    "O 0 0 2.98\nH 0 0 2.01\nH 0.9391 0 3.2229\n"
)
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
    ("co2", CO2, 0, 0, "hf", "STO-3G", 5.0, 5e-5),
    ("co2bent5", CO2BENT5, 0, 0, "hf", "STO-3G", 5.0, 5e-5),
    ("hcn", HCN, 0, 0, "hf", "STO-3G", 5.0, 5e-5),
    ("c2h2", C2H2, 0, 0, "hf", "STO-3G", 5.0, 5e-5),
    ("ch4", CH4, 0, 0, "hf", "STO-3G", 5.0, 5e-5),
    ("nh3", NH3, 0, 0, "hf", "STO-3G", 5.0, 5e-5),
    ("ccl4", CCL4, 0, 0, "hf", "STO-3G", 5.0, 5e-5),
    ("sih4", SIH4, 0, 0, "hf", "STO-3G", 5.0, 5e-5),
    ("hf", HF, 0, 0, "hf", "STO-3G", 5.0, 5e-5),
    ("hcl", HCL, 0, 0, "hf", "STO-3G", 5.0, 5e-5),
    ("h2o2", H2O2, 0, 0, "hf", "STO-3G", 5.0, 5e-5),
]
FUNCTIONALS = {"hf": None, "pbepbe": "pbe,pbe"}
AU_TO_CM = 219474.6313705
# H-bond redshift resolution margin (cm-1): donor bound-OH redshifts are
# O(100) cm-1 at HF level (5-10x the margin) while the margin is 4x the 5.0
# absolute band (resolution). Scale-separated both ways; never fitted.
SHIFT_MARGIN = 20.0
# Stretch-territory floor (cm-1) guarding the dimer shift-window premise:
# HF/STO-3G O-H stretches sit ~4000, bends ~1700, H-bond modes <500, so the
# floor sits mid-gap, set by vibrational scale separation not gate numbers.
STRETCH_FLOOR = 3000.0
# Dimer agreement tolerances: same HF band as CASES (analytic-vs-analytic).
DIMER_TOL_W = 5.0
DIMER_TOL_Z = 5e-5
# Sub-1 cm-1 imaginary/mode floor (harness noise convention, both codes):
# SCF/Hessian noise flips soft-mode signs at the 0.1-1 cm-1 level, so
# |w| <= 1.0 is the shared no-signal zone (bad lists use w < -1.0, survivors
# w > 0.0 on both codes symmetrically). Genuine saddles (|imag| > 1) still
# trip loudly and count equality is still required, so nothing is masked;
# ZPE bands (zpe_tol) and per-mode bands are untouched by this change.


def zpe_tol(nmodes, tol_w, tol_z):
    """ZPE tolerance consistent with the per-mode band.

    ZPE sums per-mode deviations, so same-sign deviations stack:
    dz <= 0.5*sum|dw_i|/AU_TO_CM <= 0.5*n*tol_w/AU_TO_CM. A constant band
    is inconsistent by construction for n >= 5 (5*5.0/2/AU_TO_CM = 5.7e-5
    already exceeds 5e-5 with every mode inside its band). The scaled band
    is the rigorous worst-case stack of the earned per-mode band, not a
    fit; max() keeps the earned constant floor where already consistent
    (<=3-mode rows) and the wider DFT floor (grid noise).
    """
    return max(tol_z, 0.5 * nmodes * tol_w / AU_TO_CM)


def dimer_verdict(w_g, z_g, raw_p, z_p, mono_pos):
    """Agreement-graded verdict for the non-stationary dimer geometry.

    Returns (agree_ok, pin_ok_or_None, info): agree_ok requires same total,
    positive and imaginary counts on both codes with survivors inside
    DIMER_TOL_W and ZPE inside the mode-count-scaled band (codes disagreeing
    here is an engine signal). pin_ok compares the stretch windows
    (dimer top-4 vs monomer top-2) with SHIFT_MARGIN once agree_ok holds and
    a monomer reference exists; None defers loudly without failing.
    """
    pos_g = sorted(w for w in w_g if w > 0.0)
    pos_p = sorted(w for w in raw_p if w > 0.0)
    nimag_g = len(w_g) - len(pos_g)
    nimag_p = len(raw_p) - len(pos_p)
    dw = 0.0
    if len(pos_g) == len(pos_p) and pos_g:
        dw = max(abs(a - b) for a, b in zip(pos_g, pos_p))
    dz = abs(z_g - z_p)
    agree_ok = (
        len(w_g) == len(raw_p)
        and len(pos_g) == len(pos_p)
        and nimag_g == nimag_p
        and dw <= DIMER_TOL_W
        and dz <= zpe_tol(max(len(pos_g), len(pos_p)), DIMER_TOL_W, DIMER_TOL_Z)
    )
    info = {
        "n_gdft": len(pos_g),
        "n_pyscf": len(pos_p),
        "nimag_gdft": nimag_g,
        "nimag_pyscf": nimag_p,
        "dw": dw,
        "dz": dz,
        "z_gdft": z_g,
        "z_pyscf": z_p,
    }
    pin_ok = None
    info["premise"] = "deferred"
    if agree_ok and mono_pos is not None:
        dim_win = sorted(pos_g)[-4:] if len(pos_g) >= 4 else []
        mono_win = sorted(mono_pos)[-2:] if len(mono_pos) >= 2 else []
        if dim_win and mono_win and min(dim_win) > STRETCH_FLOOR:
            info["premise"] = "stretch-window"
            info["dim_bound"] = min(dim_win)
            info["mono_sym"] = min(mono_win)
            pin_ok = min(dim_win) + SHIFT_MARGIN < min(mono_win)
        else:
            # Window premise broken (geometry edited or saddle structure
            # changed): fail loudly, never pass silently on wrong modes.
            info["premise"] = "window"
            pin_ok = False
    return agree_ok, pin_ok, info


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
        raw = [
            -abs(x.imag) if abs(x.imag) > abs(x.real) else float(x.real)
            for x in info["freq_wavenumber"]
        ]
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
    # Dimer (agreement-graded, not in CASES): same route convention.
    (folder / "h2o_dimer.gjf").write_text(
        f"# {route_of(0, 'hf', 'STO-3G')}\n\nh2o_dimer\n\n0 1\n{H2ODIMER}\n"
    )
    print(f"wrote {len(CASES) + 1} inputs to {folder}")


def compare_logs(folder):
    common_dir = str(Path(__file__).resolve().parents[1] / "common")
    if common_dir not in sys.path:
        sys.path.insert(0, common_dir)
    from df_report import render_table

    folder = Path(folder)
    worst_w, worst_z, nfail = 0.0, 0.0, 0
    store = {}
    rows = []
    for name, atoms, charge, spin, method, basis, tol_w, tol_z in CASES:
        log = (folder / f"{name}.log").read_text()
        w_g, z_g = parse_freq_log(log)
        raw_p, pos_p, z_p = pyscf_freqs(atoms, charge, spin, method, basis)
        bad_g = [w for w in w_g if w < -1.0]
        bad_p = [w for w in raw_p if w < -1.0]
        pos_g = sorted(w for w in w_g if w > 0.0)
        ok = not bad_g and not bad_p and len(pos_g) == len(pos_p)
        dw, dz = 0.0, abs(z_g - z_p)
        if ok:
            dw = max(abs(a - b) for a, b in zip(pos_g, pos_p))
        # ZPE sums per-mode deviations: the band scales with mode count
        # (see zpe_tol). Unchanged for <=3-mode and DFT rows by max().
        ok = (
            ok
            and dw <= tol_w
            and dz <= zpe_tol(max(len(pos_g), len(pos_p)), tol_w, tol_z)
        )
        nfail += not ok
        worst_w = max(worst_w, dw)
        worst_z = max(worst_z, dz)
        rows.append(
            {
                "case": name,
                "method": method,
                "n_gdft": len(pos_g),
                "n_pyscf": len(pos_p),
                "dw_cm1": f"{dw:.2f}",
                "z_gdft": f"{z_g:.7f}",
                "z_pyscf": f"{z_p:.7f}",
                "dz": f"{dz:.2e}",
                "status": "OK" if ok else "FAIL",
            }
        )
        store[name] = (pos_g, ok)
    # H-bond dimer (agreement-graded, not in CASES): the geometry is a
    # both-codes-agree saddle (see H2ODIMER note), so only cross-code
    # agreement is asserted here, never a minimum premise. The redshift pin
    # then reads the stretch window, which stays real and agreed at this
    # saddle (stretch curvatures cannot invert without bond rupture).
    dlog = (folder / "h2o_dimer.log").read_text()
    dw_g, z_dg = parse_freq_log(dlog)
    draw_p, _dpos_p, z_dp = pyscf_freqs(H2ODIMER, 0, 0, "hf", "STO-3G")
    mono_pos, mono_ok = store.get("h2o", (None, False))
    agree_ok, pin_ok, dinfo = dimer_verdict(
        dw_g, z_dg, draw_p, z_dp, mono_pos if mono_ok else None
    )
    nfail += not agree_ok
    worst_w = max(worst_w, dinfo["dw"])
    worst_z = max(worst_z, dinfo["dz"])
    agree_msg = (
        f"OK (saddle-agree {dinfo['nimag_gdft']} imag both)" if agree_ok else "FAIL"
    )
    rows.append(
        {
            "case": "h2o_dimer",
            "method": "hf",
            "n_gdft": dinfo["n_gdft"],
            "n_pyscf": dinfo["n_pyscf"],
            "dw_cm1": f"{dinfo['dw']:.2f}",
            "z_gdft": f"{dinfo['z_gdft']:.7f}",
            "z_pyscf": f"{dinfo['z_pyscf']:.7f}",
            "dz": f"{dinfo['dz']:.2e}",
            "status": agree_msg,
        }
    )
    if pin_ok is None:
        pin_status = "DEFERRED (no agreement or no monomer reference)"
    elif dinfo.get("premise") != "stretch-window":
        nfail += 1
        pin_status = "FAIL (window premise)"
    else:
        nfail += not pin_ok
        pin_status = (
            f"donor={dinfo['dim_bound']:.1f} vs mono={dinfo['mono_sym']:.1f} cm-1 "
            f"{'OK' if pin_ok else 'FAIL (no redshift)'}"
        )
    rows.append(
        {
            "case": "dimer_pin",
            "method": "hf",
            "n_gdft": "",
            "n_pyscf": "",
            "dw_cm1": "",
            "z_gdft": "",
            "z_pyscf": "",
            "dz": "",
            "status": pin_status,
        }
    )
    print(
        render_table(
            rows,
            [
                "case",
                "method",
                "n_gdft",
                "n_pyscf",
                "dw_cm1",
                "z_gdft",
                "z_pyscf",
                "dz",
                "status",
            ],
            title=f"VIB PYSCF (worst dw={worst_w:.2f}cm-1 worst dz={worst_z:.2e} fails={nfail})",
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
        run_g16(
            binary, folder, "h2o_dimer", route_of(0, "hf", "STO-3G"), 0, 0, H2ODIMER
        )
        compare_logs(folder)


def test_h2o_freq_rhf_zpe(g16_bin: str) -> None:
    _common = Path(__file__).resolve().parents[1] / "common"
    if str(_common) not in sys.path:
        sys.path.insert(0, str(_common))
    from pyscf_oracle import GEOM, assert_freq_matches_pyscf

    assert_freq_matches_pyscf(
        g16_bin, "#p hf/6-31g", GEOM["h2o"], "6-31g", "hf", tol_cm=3.0, check_zpe=True
    )


def _pytest_vib_suite():
    import pytest

    @pytest.mark.slow
    def test_vib_pyscf_full_suite(g16_bin: str) -> None:
        old_argv = sys.argv[:]
        try:
            sys.argv = [__file__, g16_bin]
            main()
        finally:
            sys.argv = old_argv

    return test_vib_pyscf_full_suite


test_vib_pyscf_full_suite = _pytest_vib_suite()

if __name__ == "__main__":
    main()
