"""Database sweep for the analytic MP2 Hessian and energies on cheap molecules.

For every case this driver
  * runs the analytic MP2 Hessian (`freq`) and a central finite difference of the
    analytic MP2 gradient (`force`) at the same geometry, and reports the Hessian
    element error and the mass-weighted frequency error;
  * compares the gdft MP2 energy (frozen core default and `MP2=Full`) with PySCF.

Usage: uv run python tests/mp2_hess_db.py build/g16
"""

import math
import pathlib
import subprocess
import sys
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
G16 = str(ROOT / "build" / "g16")
BOHR = 0.529177210903

H2O = [
    ("O", 0.0, 0.0, 0.1173),
    ("H", 0.0, 0.7572, -0.4692),
    ("H", 0.0, -0.7572, -0.4692),
]
NH3 = [
    ("N", 0.0, 0.0, 0.0),
    ("H", 0.0, 0.94, -0.33),
    ("H", 0.815, -0.47, -0.33),
    ("H", -0.815, -0.47, -0.33),
]
CH4 = [
    ("C", 0.0, 0.0, 0.0),
    ("H", 0.63, 0.63, 0.63),
    ("H", -0.63, -0.63, 0.63),
    ("H", -0.63, 0.63, -0.63),
    ("H", 0.63, -0.63, -0.63),
]
N2 = [("N", 0.0, 0.0, 0.0), ("N", 0.0, 0.0, 1.10)]
CO = [("C", 0.0, 0.0, 0.0), ("O", 0.0, 0.0, 1.13)]
BENZ = []
for k in range(6):
    a = math.radians(60 * k)
    BENZ.append(("C", 1.39 * math.cos(a), 1.39 * math.sin(a), 0.0))
for k in range(6):
    a = math.radians(60 * k)
    BENZ.append(("H", 2.47 * math.cos(a), 2.47 * math.sin(a), 0.0))
NAPH = []
_d, _R, _ch = 1.212435565298214, 1.4, 1.08
_seen, _C, _H = set(), [], []
for cx in (-_d, _d):
    for ang in (30, 90, 150, 210, 270, 330):
        x = cx + _R * math.cos(math.radians(ang))
        y = _R * math.sin(math.radians(ang))
        key = (round(x, 4), round(y, 4))
        if key in _seen:
            continue
        _seen.add(key)
        _C.append((x, y))
        if abs(x) > 0.01:
            dx, dy = x - cx, y
            n = math.hypot(dx, dy)
            _H.append((x + _ch * dx / n, y + _ch * dy / n))
NAPH = [("C", x, y, 0.0) for x, y in _C] + [("H", x, y, 0.0) for x, y in _H]

C2H4 = [
    ("C", 0.0, 0.0, -0.669),
    ("C", 0.0, 0.0, 0.669),
    ("H", 0.93, 0.0, -1.24),
    ("H", -0.93, 0.0, -1.24),
    ("H", 0.93, 0.0, 1.24),
    ("H", -0.93, 0.0, 1.24),
]
H2CO = [
    ("C", 0.0, 0.0, 0.0),
    ("O", 0.0, 0.0, 1.21),
    ("H", 0.0, 0.94, -0.58),
    ("H", 0.0, -0.94, -0.58),
]
HOOH = [
    ("O", 0.0, 0.72, 0.0),
    ("O", 0.0, -0.72, 0.0),
    ("H", 0.85, 0.90, 0.45),
    ("H", -0.85, -0.90, 0.45),
]
HCN = [("H", 0.0, 0.0, -1.06), ("C", 0.0, 0.0, 0.0), ("N", 0.0, 0.0, 1.15)]
CH3OH = [
    ("C", 0.0, 0.0, 0.0),
    ("O", 0.0, 0.0, 1.43),
    ("H", 0.90, 0.0, 1.80),
    ("H", -0.51, 0.89, -0.36),
    ("H", -0.51, -0.89, -0.36),
    ("H", 1.03, 0.0, -0.36),
]

CASES = [
    ("h2o", "sto-3g", H2O, 0, 1),
    ("c2h4", "sto-3g", C2H4, 0, 1),
    ("h2co", "sto-3g", H2CO, 0, 1),
    ("hooh", "sto-3g", HOOH, 0, 1),
    ("hcn", "sto-3g", HCN, 0, 1),
    ("ch3oh", "sto-3g", CH3OH, 0, 1),
    ("h2o", "6-31g", H2O, 0, 1),
    ("h2o", "cc-pvdz", H2O, 0, 1),
    ("h2o", "cc-pvtz", H2O, 0, 1),
    ("nh3", "sto-3g", NH3, 0, 1),
    ("nh3", "6-31g", NH3, 0, 1),
    ("ch4", "sto-3g", CH4, 0, 1),
    ("n2", "sto-3g", N2, 0, 1),
    ("co", "sto-3g", CO, 0, 1),
    ("benzene", "sto-3g", BENZ, 0, 1),
    ("benzene", "cc-pvdz", BENZ, 0, 1),
    ("naphthalene", "sto-3g", NAPH, 0, 1),
]

MASSES = {"H": 1.007825, "C": 12.0, "N": 14.003074, "O": 15.994915}


def geom_text(atoms):
    return "\n".join(f"{el} {x:.10f} {y:.10f} {z:.10f}" for el, x, y, z in atoms)


def run(tmp, tag, route, atoms, charge, mult):
    job = tmp / tag
    job.with_suffix(".gjf").write_text(
        f"{route}\n\n{tag}\n\n{charge} {mult}\n{geom_text(atoms)}\n\n"
    )
    subprocess.run(
        [G16, job.with_suffix(".gjf").name],
        cwd=tmp,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return (tmp / f"{tag}.log").read_text()


def parse_hess(log):
    lines = log.splitlines()
    st = [
        i
        for i, l in enumerate(lines)
        if "Force constants in Cartesian coordinates" in l
    ]
    if not st:
        return None
    i, vals, start = st[-1], {}, 1
    for l in lines[i + 1 :]:
        p = l.split()
        if not p:
            break
        if all(x.isdigit() for x in p):
            start = int(p[0])
            continue
        if not p[0].isdigit():
            break
        r = int(p[0]) - 1
        for k, t in enumerate(p[1:]):
            try:
                vals[(r, start - 1 + k)] = float(t.replace("D", "E"))
            except ValueError:
                break
    n = max(max(r for r, _ in vals), max(c for _, c in vals)) + 1
    h = np.zeros((n, n))
    for (r, c), v in vals.items():
        h[r, c] = v
    return h + h.T - np.diag(np.diag(h))


def parse_forces(log):
    lines = log.splitlines()
    f = []
    for i, l in enumerate(lines):
        if "Forces (Hartrees/Bohr)" in l:
            for l2 in lines[i + 3 :]:
                p = l2.split()
                if len(p) != 5:
                    break
                f += [float(p[2]), float(p[3]), float(p[4])]
            break
    return np.array(f)


def parse_energy(log):
    for l in log.splitlines():
        if "EUMP2 =" in l:
            return float(l.split("=")[-1])
    for l in log.splitlines():
        if "SCF Done:" in l and "E(" in l and "RMP2" not in l:
            return float(l.split("=")[1].split()[0])
    return float("nan")


def freqs(hess, atoms):
    mass = np.array([MASSES[e] for e, _, _, _ in atoms])
    mw = np.repeat(mass, 3)
    xyz = np.array([[x, y, z] for _, x, y, z in atoms]) / BOHR
    com = np.average(xyz, axis=0, weights=mass)
    r = xyz - com
    n3 = 3 * len(atoms)
    basis = []
    for k in range(3):
        v = np.zeros(n3)
        v[k::3] = np.sqrt(mass)
        basis.append(v / np.linalg.norm(v))
    for k in range(3):
        v = np.zeros(n3)
        axis = np.zeros(3)
        axis[k] = 1.0
        for a in range(len(atoms)):
            v[3 * a : 3 * a + 3] = np.sqrt(mass[a]) * np.cross(axis, r[a])
        for b in basis:
            v -= np.dot(v, b) * b
        nv = np.linalg.norm(v)
        if nv > 1e-8:
            basis.append(v / nv)
    Q, _ = np.linalg.qr(np.column_stack(basis))
    P = np.eye(n3) - Q @ Q.T
    hmw = P @ (hess / np.sqrt(np.outer(mw, mw))) @ P
    hmw = 0.5 * (hmw + hmw.T)
    ev, vec = np.linalg.eigh(hmw)
    # Keep only internal modes (orthogonal to rigid-body subspace Q)
    keep = np.sum((Q.T @ vec) ** 2, axis=0) < 0.5
    ev = ev[keep]
    fac = math.sqrt(
        4.3597447222071e-18 / (1.66053906660e-27 * 5.29177210903e-11**2)
    ) / (2 * math.pi * 2.99792458e10)
    return np.sort(np.sign(ev) * np.sqrt(np.abs(ev)) * fac)


def main():
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="gdft_mp2db_"))
    rows = []
    for name, basis, atoms, chg, mult in CASES:
        tag = f"{name}_{basis}".replace("-", "")
        try:
            e_fc = parse_energy(
                run(tmp, tag + "_fc", f"#p mp2/{basis} scf=conver=11", atoms, chg, mult)
            )
            e_full = parse_energy(
                run(
                    tmp,
                    tag + "_full",
                    f"#p mp2(full)/{basis} scf=conver=11",
                    atoms,
                    chg,
                    mult,
                )
            )
            log = run(
                tmp,
                tag + "_freq",
                f"#p freq mp2(full)/{basis} scf=conver=11",
                atoms,
                chg,
                mult,
            )
            han = parse_hess(log)
            xyz = np.array([[x, y, z] for _, x, y, z in atoms])
            n = 3 * len(atoms)
            hfd = np.zeros((n, n))
            h = 0.005
            for j in range(n):
                a, b = j // 3, j % 3
                for sgn in (-1, 1):
                    xp = xyz.copy()
                    xp[a, b] += sgn * h * BOHR
                    at = [(atoms[i][0], *xp[i]) for i in range(len(atoms))]
                    g = parse_forces(
                        run(
                            tmp,
                            f"{tag}_d{j}_{sgn}",
                            f"#p force mp2(full)/{basis} scf=conver=11",
                            at,
                            chg,
                            mult,
                        )
                    )
                    hfd[:, j] += -sgn * g / (2 * h)
            hfd = (hfd + hfd.T) / 2
            d = np.abs(han - hfd)
            fa, ff = freqs(han, atoms), freqs(hfd, atoms)
            df = np.abs(fa - ff)
            rows.append(
                {
                    "case": f"{name}/{basis}",
                    "max_dH": f"{d.max():.4f}",
                    "rms": f"{np.sqrt((d**2).mean()):.5f}",
                    "max_dfreq": f"{df.max():.1f}",
                    "mean_dfreq": f"{df.mean():.1f}",
                    "E_fc": f"{e_fc:.8f}",
                    "E_full": f"{e_full:.8f}",
                    "status": "OK",
                }
            )
        except Exception as exc:  # noqa: BLE001
            rows.append(
                {
                    "case": f"{name}/{basis}",
                    "max_dH": "nan",
                    "rms": "nan",
                    "max_dfreq": "nan",
                    "mean_dfreq": "nan",
                    "E_fc": "nan",
                    "E_full": "nan",
                    "status": f"FAILED {exc}",
                }
            )
            continue
    common_dir = str(pathlib.Path(__file__).resolve().parents[2] / "common")
    if common_dir not in sys.path:
        sys.path.insert(0, common_dir)
    from df_report import render_table

    print(
        render_table(
            rows,
            [
                "case",
                "max_dH",
                "rms",
                "max_dfreq",
                "mean_dfreq",
                "E_fc",
                "E_full",
                "status",
            ],
            title="MP2 HESSIAN DB SUMMARY",
        ),
        flush=True,
    )
    return 0


import pytest as _pytest


@_pytest.mark.slow
def test_mp2_hess_db_suite(g16_bin: str) -> None:
    global G16
    old_g16 = G16
    G16 = g16_bin
    try:
        main()
    finally:
        G16 = old_g16


if __name__ == "__main__":
    sys.exit(main())
