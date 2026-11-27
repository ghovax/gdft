"""Compare g16 excited states, transition moments and oscillator strengths with PySCF (density fitted, same basis).

Run as: uv run --no-project --with pyscf python tests/td_pyscf.py build/g16
"""

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from pyscf import gto, scf, tdscf

EV = 27.211386245988
METHANE = "C 0 0 0\n" + "".join(
    f"H {x} {y} {z}\n"
    for x, y, z in (
        np.array([[1, 1, 1], [-1, -1, 1], [-1, 1, -1], [1, -1, -1]]) * 0.629118
    ).tolist()
)
MOLECULES = {
    "water": "O 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692\n",
    "methane": METHANE,
}
NSTATES = 3
# log precision is four decimals
TOL_EV, TOL_MOMENT, TOL_STRENGTH = 2e-3, 3e-3, 2e-3


def run_front_end(binary, folder, name, route, atoms):
    (folder / f"{name}.gjf").write_text(f"# {route}\n\n{name}\n\n0 1\n{atoms}\n")
    env = {**os.environ, "GAUSS_SCRDIR": str(folder)}
    subprocess.run([binary, f"{name}.gjf"], check=True, cwd=folder, env=env)
    log = (folder / f"{name}.log").read_text()
    states = re.findall(
        r"Excited State +\d+: +\S+ +([\d.]+) eV +[\d.]+ nm +f=([\d.]+)", log
    )
    tables = {}
    for gauge in ("electric", "velocity"):
        block = log.split(f"transition {gauge} dipole moments (Au):\n")[1].splitlines()[
            1 : 1 + NSTATES
        ]
        tables[gauge] = np.array(
            [[float(x) for x in line.split()[1:]] for line in block]
        )
    return np.array([[float(x) for x in row] for row in states]), tables


def degenerate_groups(energies):
    groups = [[0]]
    for i in range(1, len(energies)):
        if energies[i] - energies[groups[-1][0]] < 1e-2:
            groups[-1].append(i)
        else:
            groups.append([i])
    return groups


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: python tests/td_pyscf.py <g16 binary>")
    binary = str(Path(sys.argv[1]).resolve())
    worst = np.zeros(4)
    with tempfile.TemporaryDirectory() as tmp:
        for name, atoms in MOLECULES.items():
            mol = gto.M(atom=atoms, basis="def2-svp", cart=False, verbose=0)
            mf = scf.RHF(mol).density_fit(auxbasis="def2-universal-jkfit")
            mf.conv_tol = 1e-10
            mf.kernel()
            for route, method in (
                ("cis/def2svp", tdscf.TDA),
                ("td hf/def2svp", tdscf.TDHF),
            ):
                td = method(mf)
                td.nstates = (
                    6  # more than compared, so that a degenerate set is complete
                )
                td.kernel()
                energies = td.e * EV
                length = np.sum(td.transition_dipole() ** 2, axis=1)
                velocity = np.sum(td.transition_velocity_dipole() ** 2, axis=1)
                strength = td.oscillator_strength(gauge="length")
                strength_v = td.oscillator_strength(gauge="velocity")
                states, tables = run_front_end(binary, Path(tmp), name, route, atoms)
                for group in degenerate_groups(energies):
                    if group[-1] >= NSTATES:
                        break
                    ours = (
                        np.abs(states[group, 0] - energies[group]).max(),
                        max(
                            abs(
                                tables["electric"][group, 3].sum() - length[group].sum()
                            ),
                            abs(
                                tables["velocity"][group, 3].sum()
                                - velocity[group].sum()
                            ),
                        ),
                        abs(states[group, 1].sum() - strength[group].sum()),
                        abs(
                            tables["velocity"][group, 4].sum() - strength_v[group].sum()
                        ),
                    )
                    worst = np.maximum(worst, ours)
                    print(
                        f"{name:8s} {route:14s} states {group} eV {states[group[0], 0]:.4f}/{energies[group[0]]:.4f}"
                        f" f {states[group, 1].sum():.4f}/{strength[group].sum():.4f}"
                        f" fv {tables['velocity'][group, 4].sum():.4f}/{strength_v[group].sum():.4f}"
                    )
    print(
        "largest differences: eV {:.1e}, dipole strength {:.1e}, f {:.1e}, f velocity {:.1e}".format(
            *worst
        )
    )
    assert worst[0] < TOL_EV and worst[1] < TOL_MOMENT and max(worst[2:]) < TOL_STRENGTH
    print("ok")


if __name__ == "__main__":
    main()
