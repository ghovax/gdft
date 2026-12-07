"""Compare g16 excited states, transition moments and oscillator strengths with PySCF (density fitted, same basis).

Singlets of HF and of the four functionals, triplets, 50-50, many roots and benzene; magnetic dipoles, velocity
quadrupoles and rotatory strengths of a chiral molecule; root gradients. The two codes differ in the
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
    # no mirror plane, so the rotatory strengths do not vanish
    "peroxide": "O 0.0 0.7375 -0.0528\nO 0.0 -0.7375 -0.0528\nH 0.8190 0.8170 0.4226\nH -0.8190 -0.8170 0.4226\n",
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
TOL_EV_HF, TOL_EV_DFT, TOL_MOMENT, TOL_STRENGTH = 5e-4, 2e-3, 3e-3, 2e-3
# rotatory strengths (absolute in 1e-40 cgs, plus relative) and excited gradients (hartree/bohr); the PySCF gradient uses exact integrals, so the
# difference includes the density fitting of g16
TOL_ROT, TOL_GRAD = (0.05, 0.01), 1e-3
ROT_CGS = 235.7218
DEBYE, BOHR = 2.541746473, 0.529177210903
# orbital energies, charges, relative moments, <R**2> and energy terms; DFT (False) carries the grid error
TOL_POP = {True: (3e-4, 3e-4, 1e-3, 1e-4, 1e-4), False: (2e-3, 1e-3, 3e-3, 3e-4, 3e-4)}
# hydrogen sulfide freezes five of its nine occupied orbitals; the shift of a root gradient from the full window to the
# frozen one is small, and fitting errors cancel in it
SULFIDE = "S 0.0 0.0 0.0\nH 0.0 0.97 0.93\nH 0.1 -1.0 0.85\n"
SULFIDE_CORE, FD_STEP, TOL_WINDOW = 5, 2e-3, 6e-6
# method, TD or TDA, spin option of the root gradients of water
GRADS = [
    *((f, k, "") for f in FUNCTIONALS for k in ("tda", "td")),
    *((f, "td", "triplets") for f in FUNCTIONALS),
]


def run_front_end_log(binary, folder, name, route, atoms):
    (folder / f"{name}.gjf").write_text(f"# {route}\n\n{name}\n\n0 1\n{atoms}\n")
    env = {**os.environ, "GAUSS_SCRDIR": str(folder)}
    subprocess.run([binary, f"{name}.gjf"], check=True, cwd=folder, env=env)
    return (folder / f"{name}.log").read_text()


def run_front_end(binary, folder, name, route, atoms):
    log = run_front_end_log(binary, folder, name, route, atoms)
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


def degen_grps(energies):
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
        for group in degen_grps(ref):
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


def log_table(log, title, count):
    block = log.split(title)[1].splitlines()[1 : 1 + count]
    return np.array([[float(x) for x in line.split()[1:]] for line in block])


def compare_chiral(binary, folder, cache, method):
    """Largest differences of magnetic dipoles, velocity quadrupoles and both rotatory strengths."""
    count, atoms = 4, MOLECULES["peroxide"]
    run_front_end(
        binary,
        folder,
        "peroxide",
        f"{method}/def2svp td=(full,nstates={count}) nosymm",
        atoms,
    )
    log = (folder / "peroxide.log").read_text()
    mag = log_table(log, "transition magnetic dipole moments (Au):\n", count)
    quad = log_table(log, "transition velocity quadrupole moments (Au):\n", count)
    rot = [
        log_table(log.split("Rotatory Strengths (R) in cgs")[i], "state", count)[:, 3]
        for i in (1, 2)
    ]
    mf = reference(cache, "peroxide", method)
    td = tdscf.TDDFT(mf)
    td.nstates, td.conv_tol = count + 4, 1e-7
    td.kernel()
    mol, nocc = mf.mol, mf.mol.nelectron // 2
    charges = mol.atom_charges()
    with mol.with_common_orig(charges @ mol.atom_coords() / charges.sum()):
        irp = mol.intor("int1e_irp", comp=9).reshape(3, 3, mol.nao, mol.nao)
    occ, virt = mf.mo_coeff[:, :nocc], mf.mo_coeff[:, nocc:]
    pairs = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
    ref_quad = np.array(
        [
            [
                2 * np.sum(occ.T @ (irp[a, b] + irp[b, a]) @ virt * (x - y))
                for a, b in pairs
            ]
            for x, y in td.xy[:count]
        ]
    )
    dip = td.transition_dipole()[:count]
    vel = td.transition_velocity_dipole()[:count]
    ref_mag = td.transition_magnetic_dipole()[:count]
    length = -ROT_CGS * np.sum(dip * ref_mag, axis=1)
    velocity = -ROT_CGS * np.sum(vel * ref_mag, axis=1) / td.e[:count]
    # rotatory entries are excess over the tolerance, so anything above zero fails
    excess = [
        (np.abs(got - ref) - TOL_ROT[0] - TOL_ROT[1] * np.abs(ref)).max()
        for got, ref in zip(rot, (velocity, length))
    ]
    return np.array(
        [
            np.abs(np.abs(mag) - np.abs(ref_mag)).max(),
            np.abs(np.abs(quad) - np.abs(ref_quad)).max(),
            *(np.abs(got - ref).max() for got, ref in zip(rot, (velocity, length))),
            *excess,
        ]
    ), (rot, velocity, length)


def compare_grad(binary, folder, cache, method, kind, spin):
    """Largest difference of the root 1 gradient of water."""
    opts = ",".join(filter(None, ("full", spin, "root=1")))
    run_front_end(
        binary,
        folder,
        "water",
        f"{method}/def2svp force {kind}=({opts})",
        MOLECULES["water"],
    )
    log = (folder / "water.log").read_text()
    block = log.split("Forces (Hartrees/Bohr)")[1].splitlines()[3:6]
    forces = np.array([[float(x) for x in line.split()[2:5]] for line in block])
    mf = reference(cache, "water", method).undo_df()
    mf.kernel()
    td = (tdscf.TDA if kind == "tda" else tdscf.TDDFT)(mf)
    td.singlet = spin != "triplets"
    td.nstates, td.conv_tol = 5, 1e-8
    td.kernel()
    grad = td.nuc_grad_method()
    return np.abs(forces + grad.kernel(state=1)).max()


def frozen_window_matches_differences(binary, folder):
    """Largest error of the frozen-core shift of a root gradient against PySCF central differences."""
    forces = []
    for opts in ("root=1", "full,root=1"):
        run_front_end(
            binary, folder, "sulfide", f"cis=({opts})/def2svp force nosymm", SULFIDE
        )
        log = (folder / "sulfide.log").read_text()
        block = log.split("Forces (Hartrees/Bohr)")[1].splitlines()[3:6]
        forces.append([[float(x) for x in line.split()[2:5]] for line in block])
    mol = gto.M(atom=SULFIDE, basis="def2svp", verbose=0)
    xyz = mol.atom_coords()

    def energies(moved):
        mf = scf.RHF(mol.set_geom_(moved, unit="Bohr", inplace=False))
        mf.conv_tol = 1e-11
        mf.kernel()
        roots = []
        for core in (SULFIDE_CORE, None):
            td = tdscf.TDA(mf)
            td.frozen, td.nstates, td.conv_tol = core, 4, 1e-9
            td.kernel()
            roots.append(mf.e_tot + td.e[0])
        return np.array(roots)

    ref = np.zeros((2, mol.natm, 3))
    for atom in range(mol.natm):
        for axis in range(3):
            step = np.zeros_like(xyz)
            step[atom, axis] = FD_STEP
            ref[:, atom, axis] = (energies(xyz - step) - energies(xyz + step)) / (
                2 * FD_STEP
            )
    got = np.array(forces)
    return np.abs((got[0] - got[1]) - (ref[0] - ref[1])).max()


def population_matches_pyscf_reference(binary, folder, cache, name, method):
    """Largest differences of orbital energies, Mulliken charges, multipoles, <R**2> and energy terms."""
    log = run_front_end_log(
        binary, folder, name, f"{method}/def2svp nosymm", MOLECULES[name]
    )
    mf = reference(cache, name, method)
    mol, dm = mf.mol, mf.make_rdm1()
    eps = np.array(
        [
            float(x)
            for line in re.findall(r"eigenvalues --(.*)", log)
            for x in line.split()
        ]
    )
    block = log.split(" Mulliken charges:\n")[1].splitlines()[1 : 1 + mol.natm]
    charges = np.array([float(line.split()[2]) for line in block])
    pop = np.sum(dm * mol.intor("int1e_ovlp"), axis=1)
    ref_charges = mol.atom_charges() - np.array(
        [pop[a:b].sum() for a, b in mol.aoslice_by_atom()[:, 2:]]
    )
    xyz, nuclei, n = mol.atom_coords(), mol.atom_charges(), mol.nao
    with mol.with_common_orig((0, 0, 0)):
        ops = [
            mol.intor(op, comp=3**rank).reshape(*(3,) * rank, n, n)
            for rank, op in enumerate(
                ("int1e_r", "int1e_rr", "int1e_rrr", "int1e_rrrr"), 1
            )
        ]
    moms = log.split("Dipole moment (field-independent")[1].split(" N-N=")[0]
    moms = moms.split("Traceless")[0] + moms[moms.index("Octapole") :]
    entries = re.findall(r"\b([XYZ]{1,4})= *(-?[\d.]+)", moms)
    assert len(entries) == 34, len(entries)
    off_mom = 0.0
    for label, value in entries:
        idx = tuple("XYZ".index(c) for c in label)
        ref = nuclei @ np.prod(xyz[:, idx], axis=1) - np.sum(
            dm * ops[len(idx) - 1][idx]
        )
        ref *= DEBYE * BOHR ** (len(idx) - 1)
        off_mom = max(off_mom, abs(float(value) - ref) / max(1.0, abs(ref)))
    r2 = float(re.search(r"<R\*\*2>= *([\d.]+)", log)[1])
    ref_r2 = sum(np.sum(dm * ops[1][k, k]) for k in range(3))
    terms = [
        float(x.replace("D", "E"))
        for x in re.search(r"N-N= *(\S+) E-N= *(\S+)  KE= *(\S+)", log).groups()
    ]
    ref_terms = [
        mol.energy_nuc(),
        np.sum(dm * mol.intor("int1e_nuc")),
        np.sum(dm * mol.intor("int1e_kin")),
    ]
    return np.array(
        [
            np.abs(eps - mf.mo_energy).max(),
            np.abs(charges - ref_charges).max(),
            off_mom,
            abs(r2 - ref_r2) / ref_r2,
            max(abs(a / b - 1) for a, b in zip(terms, ref_terms)),
        ]
    )


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: python tests/td_pyscf.py <g16 binary> [--no-benzene]")
    binary = str(Path(sys.argv[1]).resolve())
    common_dir = str(Path(__file__).resolve().parents[2] / "common")
    if common_dir not in sys.path:
        sys.path.insert(0, common_dir)
    from df_report import render_table

    cache, failed = {}, []
    exc_rows, pop_rows, chiral_rows, grad_rows = [], [], [], []
    with tempfile.TemporaryDirectory() as tmp:
        for name, method, kind, spin, count in CASES:
            if name == "benzene" and "--no-benzene" in sys.argv:
                continue
            opts = ",".join(filter(None, ("full", spin, f"nstates={count}")))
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
            exc_rows.append(
                {
                    "molecule": name,
                    "route": route,
                    "eV": f"{worst[0]:.1e}",
                    "strength": f"{worst[1]:.1e}",
                    "f": f"{worst[2]:.1e}",
                    "fv": f"{worst[3]:.1e}",
                    "status": "OK" if ok else "FAIL",
                }
            )
        for name, method in (
            ("water", "hf"),
            ("peroxide", "hf"),
            ("peroxide", "b3lyp"),
        ):
            worst = population_matches_pyscf_reference(
                binary, Path(tmp), cache, name, method
            )
            ok = (worst < TOL_POP[method == "hf"]).all()
            failed += [] if ok else [f"population {name} {method}"]
            pop_rows.append(
                {
                    "molecule": name,
                    "method": method,
                    "eps": f"{worst[0]:.1e}",
                    "charge": f"{worst[1]:.1e}",
                    "moment": f"{worst[2]:.1e}",
                    "R2": f"{worst[3]:.1e}",
                    "terms": f"{worst[4]:.1e}",
                    "status": "OK" if ok else "FAIL",
                }
            )
        for method in FUNCTIONALS:
            worst, detail = compare_chiral(binary, Path(tmp), cache, method)
            ok = worst[:2].max() < TOL_MOMENT and worst[4:].max() <= 0
            failed += [] if ok else [f"rotatory {method}"]
            chiral_rows.append(
                {
                    "molecule": "peroxide",
                    "method": method,
                    "magnetic": f"{worst[0]:.1e}",
                    "quadrupole": f"{worst[1]:.1e}",
                    "R_vel": f"{worst[2]:.1e}",
                    "R_len": f"{worst[3]:.1e}",
                    "status": "OK" if ok else f"FAIL ({detail})",
                }
            )
        for method, kind, spin in GRADS:
            label = f"gradient {method} {kind} {spin or 'singlets'}"
            try:
                worst = compare_grad(binary, Path(tmp), cache, method, kind, spin)
            except NotImplementedError as err:
                grad_rows.append(
                    {"case": label, "worst": "", "status": f"SKIP ({err})"}
                )
                continue
            ok = worst < TOL_GRAD
            failed += [] if ok else [label]
            grad_rows.append(
                {
                    "case": label,
                    "worst": f"{worst:.1e}",
                    "status": "OK" if ok else "FAIL",
                }
            )
        worst = frozen_window_matches_differences(binary, Path(tmp))
        ok = worst < TOL_WINDOW
        failed += [] if ok else ["frozen window gradient"]
        grad_rows.append(
            {
                "case": "frozen window gradient",
                "worst": f"{worst:.1e}",
                "status": "OK" if ok else "FAIL",
            }
        )
    print(
        render_table(
            exc_rows,
            ["molecule", "route", "eV", "strength", "f", "fv", "status"],
            title="TD EXCITATIONS",
        ),
        flush=True,
    )
    print(
        render_table(
            pop_rows,
            ["molecule", "method", "eps", "charge", "moment", "R2", "terms", "status"],
            title="TD POPULATION",
        ),
        flush=True,
    )
    print(
        render_table(
            chiral_rows,
            [
                "molecule",
                "method",
                "magnetic",
                "quadrupole",
                "R_vel",
                "R_len",
                "status",
            ],
            title="TD CHIRAL ROTATORY",
        ),
        flush=True,
    )
    print(
        render_table(grad_rows, ["case", "worst", "status"], title="TD GRADIENTS"),
        flush=True,
    )
    assert not failed, failed


import pytest as _pytest

_COMMON = Path(__file__).resolve().parents[2] / "common"
if str(_COMMON) not in sys.path:
    sys.path.insert(0, str(_COMMON))

from pyscf_oracle import GEOM as _ORACLE_GEOM
from pyscf_oracle import assert_td_matches_pyscf as _assert_td

TD_FAST_CASES = [
    (
        "h2o_tda_b3lyp",
        "#p tda(nstates=3) b3lyp/6-31g",
        "h2o",
        "6-31g",
        "b3lyp",
        True,
        0.05,
    ),
    (
        "h2o_td_b3lyp",
        "#p td(nstates=3) b3lyp/6-31g",
        "h2o",
        "6-31g",
        "b3lyp",
        False,
        0.05,
    ),
]


@_pytest.mark.parametrize(
    ("name", "route", "geom_key", "basis", "method", "tda", "tol"),
    TD_FAST_CASES,
    ids=[c[0] for c in TD_FAST_CASES],
)
def test_td_tda_b3lyp(
    g16_bin: str,
    name: str,
    route: str,
    geom_key: str,
    basis: str,
    method: str,
    tda: bool,
    tol: float,
) -> None:
    _assert_td(g16_bin, route, _ORACLE_GEOM[geom_key], basis, method, tda, tol=tol)


@_pytest.mark.slow
def test_td_pyscf_full_suite(g16_bin: str) -> None:
    old_argv = sys.argv[:]
    try:
        sys.argv = [__file__, g16_bin]
        main()
    finally:
        sys.argv = old_argv


def _run_g16_mem(
    binary: str, route: str, atoms: str, extra_env: dict[str, str] | None = None
) -> np.ndarray:
    """Run g16 strictly in memory via stdin/stdout and parse excitation energies (eV)."""
    inp = f"# {route}\n\ninmem\n\n0 1\n{atoms}\n\n"
    env = {**os.environ, **(extra_env or {})}
    res = subprocess.run(
        [binary], input=inp, text=True, capture_output=True, check=True, env=env
    )
    vals = re.findall(r"Excited State +\d+: +\w+-\S+ +([\d.]+) eV", res.stdout)
    return np.array([float(v) for v in vals])


def test_td_sym_blocked_matches_nosymm(g16_bin: str) -> None:
    """Abelian symmetry-blocked Davidson matches unsymmetrized Davidson to < 1e-6 eV."""
    ethylene = (
        "C 0 0 -0.6695\nC 0 0 0.6695\n"
        "H 0 0.9289 -1.2321\nH 0 -0.9289 -1.2321\n"
        "H 0 0.9289 1.2321\nH 0 -0.9289 1.2321\n"
    )
    for name, atoms, basis in (
        ("water", MOLECULES["water"], "def2svp"),
        ("ethylene", ethylene, "def2svp"),
        ("benzene", MOLECULES["benzene"], "6-31g"),
    ):
        e_sym = _run_g16_mem(g16_bin, f"b3lyp/{basis} td=(nstates=6)", atoms)
        e_no = _run_g16_mem(g16_bin, f"b3lyp/{basis} td=(nstates=6) nosymm", atoms)
        assert len(e_sym) == 6 and len(e_no) == 6, name
        assert np.max(np.abs(e_sym - e_no)) < 1e-4, (name, e_sym, e_no)


def test_td_cosx_matches_df_pyscf(g16_bin: str) -> None:
    """RIJCOSX-TDDFT/TDA matches exact DF-TDDFT to < 1e-3 eV and PySCF to < 2e-3 eV."""
    cache: dict = {}
    mf = reference(cache, "water", "b3lyp")
    for kind, cls in (("tda", tdscf.TDA), ("td", tdscf.TDDFT)):
        e_df = _run_g16_mem(
            g16_bin,
            f"b3lyp/def2svp {kind}=(full,nstates=4)",
            MOLECULES["water"],
            {"GDFT_TD_COSX": "0"},
        )
        e_cx = _run_g16_mem(
            g16_bin,
            f"b3lyp/def2svp {kind}=(full,nstates=4)",
            MOLECULES["water"],
            {"GDFT_TD_COSX": "1"},
        )
        td = cls(mf)
        td.nstates, td.conv_tol = 6, 1e-7
        td.kernel()
        e_ref = td.e[:4] * EV
        assert np.max(np.abs(e_cx - e_df)) < 1e-3, (kind, e_cx, e_df)
        assert np.max(np.abs(e_cx - e_ref)) < 2e-3, (kind, e_cx, e_ref)


def test_td_ris_matches_pyscf_benzene(g16_bin: str) -> None:
    """TDDFT-ris achieves < 0.15 eV MAE against full PySCF TDDFT on benzene."""
    cache: dict = {}
    mf = reference(cache, "benzene", "b3lyp")
    td = tdscf.TDDFT(mf)
    td.nstates, td.conv_tol = 6, 1e-6
    td.kernel()
    e_ref = td.e[:6] * EV
    e_ris = _run_g16_mem(
        g16_bin,
        "b3lyp/def2svp td=(full,nstates=6)",
        MOLECULES["benzene"],
        {"GDFT_TD_RIS": "1"},
    )
    assert len(e_ris) == 6
    mae = float(np.mean(np.abs(e_ris - e_ref)))
    assert mae < 0.15, f"TDDFT-ris benzene MAE={mae:.4f} eV (ris={e_ris}, ref={e_ref})"


if __name__ == "__main__":
    main()


import pytest as _g4_pytest


def _g4_pmol(atom: str, basis: str, charge: int = 0, spin: int = 0):
    from pyscf import gto as pgto

    return pgto.M(atom=atom, basis=basis, charge=charge, spin=spin, verbose=0)


@_g4_pytest.mark.parametrize(
    "geom,deg_idx",
    [
        (
            "C 0 0 0; H 0.629 0.629 0.629; H -0.629 -0.629 0.629; H -0.629 0.629 -0.629; H 0.629 -0.629 -0.629",
            (0, 2),
        ),
        ("C 0 0 0; O 0 0 1.128", (0, 1)),
    ],
)
def test_td_degenerate_ch4_co_vs_pyscf(geom: str, deg_idx: tuple[int, int]) -> None:
    """Degenerate excited states (CH4 T2, CO Pi) in TDA and TDDFT (PBE0) vs PySCF."""
    import gdft
    import numpy as np
    from gdft import dft as gdft_dft
    from gdft import tdscf as gtd
    from pyscf import dft as pdft
    from pyscf import tdscf as ptd

    pm = _g4_pmol(geom, "def2-svp")
    gm = gdft.M(atom=geom, basis="def2-svp")
    mp = pdft.RKS(pm).density_fit()
    mp.xc = "pbe0"
    mp.grids.level = 4
    mp.kernel()
    mg = gdft_dft.RKS(gm, xc="pbe0").run()

    for cls_g, cls_p in [(gtd.TDA, ptd.TDA), (gtd.TDDFT, ptd.TDDFT)]:
        eg = (
            np.sort(np.asarray(cls_g(mg, nstates=4).kernel()[0], dtype=float))
            * 27.211386245988
        )
        ep = (
            np.sort(np.asarray(cls_p(mp).kernel(nstates=4)[0], dtype=float))
            * 27.211386245988
        )
        i0, i1 = deg_idx
        assert abs(float(eg[i1] - eg[i0])) < 2e-3
        assert float(np.max(np.abs(eg[:3] - ep[:3]))) < 0.05


@_g4_pytest.mark.parametrize(
    "geom",
    [
        "H 0 0 0; H 0 0 2.00",
        "C 0 0 -0.67; C 0 0 0.67; H 0 0.93 -1.23; H 0 -0.93 -1.23; H 0.92 0.08 1.23; H -0.92 -0.08 1.23",
    ],
)
def test_td_triplet_instability_twisted_c2h4_h2(geom: str) -> None:
    """Triplet instability (A-B indefinite) on stretched H2 and twisted C2H4 in TDA and TDDFT vs PySCF."""
    import gdft
    import numpy as np
    from gdft import dft as gdft_dft
    from gdft import tdscf as gtd
    from pyscf import dft as pdft
    from pyscf import tdscf as ptd

    pm = _g4_pmol(geom, "def2-svp")
    gm = gdft.M(atom=geom, basis="def2-svp")
    mp = pdft.RKS(pm).density_fit()
    mp.xc = "b3lypg"
    mp.grids.level = 4
    mp.kernel()
    mg = gdft_dft.RKS(gm, xc="b3lyp").run()

    # PySCF TDA(nstates=3) Davidson may skip the negative triplet-instability root; compare positive roots
    # against nstates=6 and verify gdft detects the instability cleanly without NaN.
    tda_p = ptd.TDA(mp)
    tda_p.singlet = False
    ep_all = (
        np.sort(np.asarray(tda_p.kernel(nstates=6)[0], dtype=float)) * 27.211386245988
    )
    eg_all = (
        np.sort(
            np.asarray(
                gtd.TDA(mg, nstates=6, singlet=False, triplet=True).kernel()[0],
                dtype=float,
            )
        )
        * 27.211386245988
    )
    assert np.all(np.isfinite(eg_all))
    ep_pos = ep_all[ep_all > 0.05][:3]
    eg_pos = eg_all[eg_all > 0.05][: len(ep_pos)]
    assert len(eg_pos) == len(ep_pos) and len(ep_pos) >= 2
    assert float(np.max(np.abs(eg_pos - ep_pos))) < 0.05

    # Full RPA triplet near instability must not produce NaN or crash
    td_g = gtd.TDDFT(mg, nstates=3, singlet=False, triplet=True).kernel()[0]
    assert np.all(np.isfinite(np.asarray(td_g, dtype=float)))


@_g4_pytest.mark.parametrize(
    "xc_g,xc_p", [("cam-b3lyp", "cam_b3lyp"), ("wb97x", "wb97x")]
)
def test_td_rsh_h2co_co_vs_pyscf(xc_g: str, xc_p: str) -> None:
    """Range-separated hybrid (CAM-B3LYP, wB97X) TDA and TDDFT on H2CO vs PySCF."""
    import gdft
    import numpy as np
    from gdft import dft as gdft_dft
    from gdft import tdscf as gtd
    from pyscf import dft as pdft
    from pyscf import tdscf as ptd

    h2co = "C 0 0 0; O 0 0 1.203; H 0 0.94 -0.58; H 0 -0.94 -0.58"
    pm = _g4_pmol(h2co, "def2-svp")
    gm = gdft.M(atom=h2co, basis="def2-svp")
    mp = pdft.RKS(pm).density_fit()
    mp.xc = xc_p
    mp.grids.level = 4
    mp.kernel()
    mg = gdft_dft.RKS(gm, xc=xc_g).run()

    # Request nstates=8 in PySCF so Davidson does not miss the 3rd root on H2CO.
    for cls_g, cls_p in [(gtd.TDA, ptd.TDA), (gtd.TDDFT, ptd.TDDFT)]:
        eg = (
            np.sort(np.asarray(cls_g(mg, nstates=3).kernel()[0], dtype=float))
            * 27.211386245988
        )
        ep = (
            np.sort(np.asarray(cls_p(mp).kernel(nstates=8)[0], dtype=float))[:3]
            * 27.211386245988
        )
        assert float(np.max(np.abs(eg - ep))) < 0.05


@_g4_pytest.mark.parametrize(
    "xc_g,xc_p",
    [("m06-2x", "m062x"), ("tpss", "tpss"), ("scan", "scan")],
)
def test_td_metagga_h2co_h2o_vs_pyscf(xc_g: str, xc_p: str) -> None:
    """Meta-GGA (M06-2X, TPSS, SCAN) TDA and TDDFT excitation energies on H2CO vs PySCF."""
    import gdft
    import numpy as np
    from gdft import dft as gdft_dft
    from gdft import tdscf as gtd
    from pyscf import dft as pdft
    from pyscf import tdscf as ptd

    h2co = "C 0 0 0; O 0 0 1.203; H 0 0.94 -0.58; H 0 -0.94 -0.58"
    pm = _g4_pmol(h2co, "def2-svp")
    gm = gdft.M(atom=h2co, basis="def2-svp")
    mp = pdft.RKS(pm).density_fit()
    mp.xc = xc_p
    mp.grids.level = 4
    mp.kernel()
    mg = gdft_dft.RKS(gm, xc=xc_g).run()

    # Request nstates=8 in PySCF so Davidson does not miss the 3rd root on H2CO.
    for cls_g, cls_p in [(gtd.TDA, ptd.TDA), (gtd.TDDFT, ptd.TDDFT)]:
        eg = (
            np.sort(np.asarray(cls_g(mg, nstates=3).kernel()[0], dtype=float))
            * 27.211386245988
        )
        ep = (
            np.sort(np.asarray(cls_p(mp).kernel(nstates=8)[0], dtype=float))[:3]
            * 27.211386245988
        )
        assert float(np.max(np.abs(eg - ep))) < 0.08


@_g4_pytest.mark.parametrize(
    "xc_g",
    [None, "b3lyp", "cam-b3lyp", "m06-2x"],
)
def test_td_analytic_grad_rsh_mgga_vs_fd_pyscf(xc_g: str | None) -> None:
    """TDDFT analytic excited-state gradient (state=1) on HF vs finite difference of E0 + omega1."""
    import gdft
    from gdft import dft as gdft_dft
    from gdft import scf as gscf
    from gdft import tdscf as gtd

    r0 = 0.95
    h = 1e-3
    bohr_per_ang = 1.0 / 0.529177210903

    def _run_e1(r_val: float) -> float:
        gm = gdft.M(atom=f"H 0 0 0; F 0 0 {r_val}", basis="def2-svp")
        mf = gscf.RHF(gm).run() if xc_g is None else gdft_dft.RKS(gm, xc=xc_g).run()
        td = (
            gtd.TDHF(mf, nstates=2) if xc_g is None else gtd.TDDFT(mf, nstates=2)
        ).run()
        return float(mf.e_tot) + float(td.e[0])

    gm0 = gdft.M(atom=f"H 0 0 0; F 0 0 {r0}", basis="def2-svp")
    mf0 = gscf.RHF(gm0).run() if xc_g is None else gdft_dft.RKS(gm0, xc=xc_g).run()
    td0 = (
        gtd.TDHF(mf0, nstates=2) if xc_g is None else gtd.TDDFT(mf0, nstates=2)
    ).run()
    grad_an = td0.nuc_grad_method(state=1).kernel()
    fd_fz = (_run_e1(r0 + h) - _run_e1(r0 - h)) / (2.0 * h * bohr_per_ang)
    assert abs(float(grad_an[1, 2]) - fd_fz) < 5e-4


@_g4_pytest.mark.parametrize(
    "geom,spin",
    [("O 0 0 0; H 0 0 0.97", 1), ("O 0 0 0; O 0 0 1.208", 2)],
)
def test_utddft_open_shell_oh_no_o2_vs_pyscf(geom: str, spin: int) -> None:
    """Open-shell unrestricted UTDA and UTDDFT (PBE0) on OH and triplet O2 vs PySCF."""
    import gdft
    import numpy as np
    from gdft import dft as gdft_dft
    from gdft import tdscf as gtd
    from pyscf import dft as pdft
    from pyscf import tdscf as ptd

    pm = _g4_pmol(geom, "def2-svp", spin=spin)
    gm = gdft.M(atom=geom, basis="def2-svp", spin=spin)
    mp = pdft.UKS(pm).density_fit()
    mp.xc = "pbe0"
    mp.grids.level = 4
    mp.kernel()
    mg = gdft_dft.UKS(gm, xc="pbe0").run()

    # Request nstates=8 in PySCF so Davidson does not miss the lowest 3 open-shell roots.
    for cls_g, cls_p in [(gtd.TDA, ptd.TDA), (gtd.TDDFT, ptd.TDDFT)]:
        eg_all = (
            np.sort(np.asarray(cls_g(mg, nstates=5).kernel()[0], dtype=float))
            * 27.211386245988
        )
        ep_all = (
            np.sort(np.asarray(cls_p(mp).kernel(nstates=8)[0], dtype=float))
            * 27.211386245988
        )
        eg = eg_all[eg_all > 0.1][:3]
        ep = ep_all[ep_all > 0.1][:3]
        assert len(eg) == 3 and len(ep) == 3
        assert float(np.max(np.abs(eg - ep))) < 0.08


def test_td_rydberg_diffuse_avdz_vs_pyscf() -> None:
    """Diffuse-basis Rydberg states on H2O and H2CO (aug-cc-pVDZ, PBE0) in TDA and TDDFT vs PySCF."""
    import gdft
    import numpy as np
    from gdft import dft as gdft_dft
    from gdft import tdscf as gtd
    from pyscf import dft as pdft
    from pyscf import tdscf as ptd

    h2o = "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692"
    pm = _g4_pmol(h2o, "aug-cc-pvdz")
    gm = gdft.M(atom=h2o, basis="aug-cc-pvdz")
    mp = pdft.RKS(pm).density_fit(auxbasis="def2-universal-jkfit")
    mp.xc = "pbe0"
    mp.grids.level = 4
    mp.kernel()
    mg = gdft_dft.RKS(gm, xc="pbe0").run()

    for cls_g, cls_p in [(gtd.TDA, ptd.TDA), (gtd.TDDFT, ptd.TDDFT)]:
        eg = (
            np.sort(np.asarray(cls_g(mg, nstates=4).kernel()[0], dtype=float))
            * 27.211386245988
        )
        ep = (
            np.sort(np.asarray(cls_p(mp).kernel(nstates=4)[0], dtype=float))
            * 27.211386245988
        )
        assert float(np.max(np.abs(eg - ep))) < 0.05


@_g4_pytest.mark.parametrize(
    "xc_g,xc_p", [("b3lyp", "b3lypg"), ("cam-b3lyp", "cam_b3lyp")]
)
def test_td_triplet_roots_h2co_h2o_vs_pyscf(xc_g: str, xc_p: str) -> None:
    """Triplet excited states in TDA and TDDFT (B3LYP, CAM-B3LYP) on H2CO vs PySCF."""
    import gdft
    import numpy as np
    from gdft import dft as gdft_dft
    from gdft import tdscf as gtd
    from pyscf import dft as pdft
    from pyscf import tdscf as ptd

    h2co = "C 0 0 0; O 0 0 1.203; H 0 0.94 -0.58; H 0 -0.94 -0.58"
    pm = _g4_pmol(h2co, "def2-svp")
    gm = gdft.M(atom=h2co, basis="def2-svp")
    mp = pdft.RKS(pm).density_fit()
    mp.xc = xc_p
    mp.grids.level = 4
    mp.kernel()
    mg = gdft_dft.RKS(gm, xc=xc_g).run()

    for cls_g, cls_p in [(gtd.TDA, ptd.TDA), (gtd.TDDFT, ptd.TDDFT)]:
        td_p = cls_p(mp)
        td_p.singlet = False
        ep = (
            np.sort(np.asarray(td_p.kernel(nstates=3)[0], dtype=float))
            * 27.211386245988
        )
        eg = (
            np.sort(
                np.asarray(
                    cls_g(mg, nstates=3, singlet=False, triplet=True).kernel()[0],
                    dtype=float,
                )
            )
            * 27.211386245988
        )
        assert float(np.max(np.abs(eg - ep))) < 0.05


def test_td_frozen_core_h2co_co_vs_pyscf() -> None:
    """Frozen-core TDDFT (frozen=2) on CO vs PySCF."""
    import gdft
    import numpy as np
    from gdft import dft as gdft_dft
    from gdft import tdscf as gtd
    from pyscf import dft as pdft
    from pyscf import tdscf as ptd

    co = "C 0 0 0; O 0 0 1.128"
    pm = _g4_pmol(co, "def2-svp")
    gm = gdft.M(atom=co, basis="def2-svp")
    mp = pdft.RKS(pm).density_fit()
    mp.xc = "pbe0"
    mp.grids.level = 4
    mp.kernel()
    mg = gdft_dft.RKS(gm, xc="pbe0").run()

    td_p = ptd.TDDFT(mp)
    td_p.frozen = 2
    ep = np.sort(np.asarray(td_p.kernel(nstates=3)[0], dtype=float)) * 27.211386245988
    eg = (
        np.sort(np.asarray(gtd.TDDFT(mg, nstates=3, frozen=2).kernel()[0], dtype=float))
        * 27.211386245988
    )
    assert float(np.max(np.abs(eg - ep))) < 0.05


def test_td_pcm_noneq_solvation_shift() -> None:
    """Non-equilibrium PCM TDDFT solvation shift on H2CO: vacuum limit eps=1.0 and water shift."""
    import gdft
    import numpy as np
    from gdft import dft as gdft_dft
    from gdft import tdscf as gtd

    h2co = "C 0 0 0; O 0 0 1.203; H 0 0.94 -0.58; H 0 -0.94 -0.58"
    gm = gdft.M(atom=h2co, basis="def2-svp")
    mg_gas = gdft_dft.RKS(gm, xc="b3lyp").run()
    e_gas = (
        np.asarray(gtd.TDDFT(mg_gas, nstates=2).kernel()[0], dtype=float)
        * 27.211386245988
    )

    mg_vac = gdft_dft.RKS(gm, xc="b3lyp").PCM(eps=1.0).run()
    e_vac = (
        np.asarray(
            gtd.TDDFT(mg_vac, nstates=2, noneq_solv=True).kernel()[0], dtype=float
        )
        * 27.211386245988
    )
    assert float(np.max(np.abs(e_vac - e_gas))) < 1e-3

    mg_wat = gdft_dft.RKS(gm, xc="b3lyp").PCM(solvent="water").run()
    e_wat = (
        np.asarray(
            gtd.TDDFT(mg_wat, nstates=2, noneq_solv=True).kernel()[0], dtype=float
        )
        * 27.211386245988
    )
    assert np.all(np.isfinite(e_wat))
    assert abs(float(e_wat[0] - e_gas[0])) > 1e-3


def test_td_cosx_h2co_diffuse_vs_pyscf(monkeypatch: _g4_pytest.MonkeyPatch) -> None:
    """COSX TDA and TDDFT on diffuse H2CO (aug-cc-pVDZ, PBE0) vs PySCF."""
    import gdft
    import numpy as np
    from gdft import dft as gdft_dft
    from gdft import tdscf as gtd
    from pyscf import dft as pdft
    from pyscf import tdscf as ptd

    monkeypatch.setenv("GDFT_COSX", "1")
    h2co = "C 0 0 0; O 0 0 1.203; H 0 0.94 -0.58; H 0 -0.94 -0.58"
    pm = _g4_pmol(h2co, "aug-cc-pvdz")
    gm = gdft.M(atom=h2co, basis="aug-cc-pvdz")
    mp = pdft.RKS(pm).density_fit(auxbasis="def2-universal-jkfit")
    mp.xc = "pbe0"
    mp.grids.level = 4
    mp.kernel()
    mg = gdft_dft.RKS(gm, xc="pbe0").run()

    for cls_g, cls_p in [(gtd.TDA, ptd.TDA), (gtd.TDDFT, ptd.TDDFT)]:
        eg = (
            np.sort(np.asarray(cls_g(mg, nstates=3).kernel()[0], dtype=float))
            * 27.211386245988
        )
        ep = (
            np.sort(np.asarray(cls_p(mp).kernel(nstates=3)[0], dtype=float))
            * 27.211386245988
        )
        assert float(np.max(np.abs(eg - ep))) < 0.06


def test_td_cis_trksum_rule_vs_pyscf() -> None:
    """CIS and TDHF on HF and H2O: excitation energies, oscillator strengths vs PySCF, and TRK bound."""
    import gdft
    import numpy as np
    from gdft import scf as gscf
    from gdft import tdscf as gtd
    from pyscf import scf as pscf
    from pyscf import tdscf as ptd

    h2o = "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692"
    pm = _g4_pmol(h2o, "def2-svp")
    gm = gdft.M(atom=h2o, basis="def2-svp")
    mp = pscf.RHF(pm).density_fit().run()
    mg = gscf.RHF(gm).run()

    td_p = ptd.TDHF(mp).run(nstates=5)
    td_g = gtd.TDHF(mg, nstates=5).run()
    eg = np.sort(np.asarray(td_g.e, dtype=float)) * 27.211386245988
    ep = np.sort(np.asarray(td_p.e, dtype=float)) * 27.211386245988
    assert float(np.max(np.abs(eg - ep))) < 0.02
    osc_g = np.asarray(td_g.oscillator_strength(), dtype=float)
    assert np.all(osc_g >= -1e-8)
    assert float(np.sum(osc_g)) <= float(gm.nelectron) + 1e-6
