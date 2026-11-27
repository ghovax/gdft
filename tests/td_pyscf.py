"""Compare g16 excited states, transition moments and oscillator strengths with PySCF (density fitted, same basis).

Singlets of HF and of the four functionals, triplets, 50-50, many roots and benzene. The two codes differ in the
molecular grid (energies of DFT cases), and otherwise only in the print precision of the log.

Run as: uv run --no-project --with pyscf python tests/td_pyscf.py build/g16 [--no-benzene]
"""

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from pyscf import dft, gto, scf, tdscf

EV = 27.211386245988
METHANE = "C 0 0 0\n" + "".join(
    f"H {x} {y} {z}\n"
    for x, y, z in (
        np.array([[1, 1, 1], [-1, -1, 1], [-1, 1, -1], [1, -1, -1]]) * 0.629118
    ).tolist()
)
BENZENE = "".join(
    f"{z} {r * np.cos(k * np.pi / 3):.6f} {r * np.sin(k * np.pi / 3):.6f} 0.0\n"
    for k in range(6)
    for z, r in (("C", 1.395), ("H", 2.482))
)
MOLECULES = {
    "water": "O 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692\n",
    "methane": METHANE,
    "benzene": BENZENE,
}
# gdft route method and the libxc definition PySCF evaluates; None is Hartree-Fock
FUNCTIONALS = {
    "hf": None,
    "svwn5": "LDA_X,LDA_C_VWN",
    "pbepbe": "pbe,pbe",
    "b3lyp": "HYB_GGA_XC_B3LYP",
    "pbe1pbe": "pbe0",
}
# molecule, method, TD or TDA, spin option, states per multiplicity
CASES = [
    *(("water", f, k, "", 3) for f in FUNCTIONALS for k in ("tda", "td")),
    *(("methane", f, "td", "", 3) for f in ("hf", "b3lyp")),
    *(("water", f, k, "triplets", 3) for f in FUNCTIONALS for k in ("tda", "td")),
    ("water", "b3lyp", "td", "50-50", 4),
    ("water", "hf", "td", "", 14),
    ("water", "pbe1pbe", "tda", "", 14),
    ("benzene", "b3lyp", "td", "", 6),
]
# log precision is four decimals. DFT energies also carry the error of the gdft grid (pruned 50/75 radial shells),
# up to 3e-4 hartree in orbital energies; a denser unpruned gdft grid matches PySCF to 1e-4 eV on water B3LYP
TOL_EV_HF, TOL_EV_DFT, TOL_MOMENT, TOL_STRENGTH = 5e-4, 1.5e-2, 3e-3, 2e-3


def run_front_end(binary, folder, name, route, atoms):
    (folder / f"{name}.gjf").write_text(f"# {route}\n\n{name}\n\n0 1\n{atoms}\n")
    env = {**os.environ, "GAUSS_SCRDIR": str(folder)}
    subprocess.run([binary, f"{name}.gjf"], check=True, cwd=folder, env=env)
    log = (folder / f"{name}.log").read_text()
    states = re.findall(
        r"Excited State +\d+: +(\w+)-\S+ +([\d.]+) eV +[\d.]+ nm +f=([\d.]+)", log
    )
    tables = {}
    for gauge in ("electric", "velocity"):
        block = log.split(f"transition {gauge} dipole moments (Au):\n")[1].splitlines()[
            1 : 1 + len(states)
        ]
        tables[gauge] = np.array(
            [[float(x) for x in line.split()[1:]] for line in block]
        )
    return states, tables


def degenerate_groups(energies):
    groups = [[0]]
    for i in range(1, len(energies)):
        if energies[i] - energies[groups[-1][0]] < 1e-2:
            groups[-1].append(i)
        else:
            groups.append([i])
    return groups


def reference(cache, name, method):
    if (name, method) not in cache:
        mol = gto.M(atom=MOLECULES[name], basis="def2-svp", cart=False, verbose=0)
        xc = FUNCTIONALS[method]
        mf = dft.RKS(mol, xc=xc) if xc else scf.RHF(mol)
        if xc:
            mf.grids.level = 4
        mf = mf.density_fit(auxbasis="def2-universal-jkfit")
        mf.conv_tol = 1e-10
        mf.kernel()
        cache[name, method] = mf
    return cache[name, method]


def compare(mf, kind, spin, count, states, tables):
    """Largest differences (eV, dipole strength, f, velocity f) over complete degenerate sets."""
    worst = np.zeros(4)
    for mult in ("Singlet", "Triplet"):
        if spin != "50-50" and (spin == "triplets") != (mult == "Triplet"):
            continue
        rows = [i for i, row in enumerate(states) if row[0] == mult]
        assert len(rows) == count, (mult, len(rows), count)
        energy = np.array([float(states[i][1]) for i in rows])
        f = np.array([float(states[i][2]) for i in rows])
        td = (tdscf.TDA if kind == "tda" else tdscf.TDDFT)(mf)
        td.singlet = mult == "Singlet"
        # more than compared, so that a degenerate set is complete and no root is missed
        td.nstates = count + 6
        td.conv_tol = 1e-7
        td.kernel()
        ref = td.e * EV
        if mult == "Singlet":
            length = np.sum(td.transition_dipole() ** 2, axis=1)
            velocity = np.sum(td.transition_velocity_dipole() ** 2, axis=1)
            strength = td.oscillator_strength(gauge="length")
            strength_v = td.oscillator_strength(gauge="velocity")
        else:
            length = velocity = strength = strength_v = np.zeros(len(ref))
        for group in degenerate_groups(ref):
            if group[-1] >= count:
                break
            at = [rows[g] for g in group]
            worst = np.maximum(
                worst,
                (
                    np.abs(energy[group] - ref[group]).max(),
                    max(
                        abs(tables["electric"][at, 3].sum() - length[group].sum()),
                        abs(tables["velocity"][at, 3].sum() - velocity[group].sum()),
                    ),
                    abs(f[group].sum() - strength[group].sum()),
                    abs(tables["velocity"][at, 4].sum() - strength_v[group].sum()),
                ),
            )
    return worst


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: python tests/td_pyscf.py <g16 binary> [--no-benzene]")
    binary = str(Path(sys.argv[1]).resolve())
    cache, failed = {}, []
    with tempfile.TemporaryDirectory() as tmp:
        for name, method, kind, spin, count in CASES:
            if name == "benzene" and "--no-benzene" in sys.argv:
                continue
            opts = ",".join(filter(None, (spin, f"nstates={count}")))
            route = f"{method}/def2svp {kind}=({opts})"
            states, tables = run_front_end(
                binary, Path(tmp), name, route, MOLECULES[name]
            )
            worst = compare(
                reference(cache, name, method), kind, spin, count, states, tables
            )
            ok = (
                worst[0] < (TOL_EV_HF if method == "hf" else TOL_EV_DFT)
                and worst[1] < TOL_MOMENT
                and max(worst[2:]) < TOL_STRENGTH
            )
            failed += [] if ok else [route]
            print(
                f"{name:8s} {route:38s} eV {worst[0]:.1e} strength {worst[1]:.1e} f {worst[2]:.1e} fv {worst[3]:.1e}"
                f" {'' if ok else 'FAIL'}",
                flush=True,
            )
    assert not failed, failed
    print("ok")


if __name__ == "__main__":
    main()
