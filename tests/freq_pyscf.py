"""Analytic frequencies of every method against an independent reference.

Each case runs `freq` and compares the Cartesian force constants and the harmonic frequencies with
  * the analytic density-fitted Hessian of PySCF over gdft's own basis files (HF and Kohn-Sham), or
  * central finite differences of the analytic gdft gradient (`fd` cases: methods PySCF has no matching Hessian for).

Usage: uv run python tests/freq_pyscf.py build/g16 [case ...]
"""

import pathlib
import re
import subprocess
import sys
import tempfile

import numpy as np
from pyscf import dft, scf

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from mp2_hess_db import parse_hess
from mp2_parts import GEOM, read_gbs

ANG = 0.529177210903
MASS = {"H": 1.00783, "C": 12.0, "N": 14.00307, "O": 15.99491, "F": 18.998403}
XC = {
    "pbe": "pbe,pbe",
    "blyp": "blyp",
    "b3lyp": "b3lypg",
    "pbe0": "pbe0",
    "tpss": "tpss,tpss",
    "cam-b3lyp": "camb3lyp",
}


def _ring():
    out = []
    for radius, sym in ((1.39, "C"), (2.47, "H")):
        for k in range(6):
            a = np.radians(60 * k)
            out.append(f"{sym} {radius * np.cos(a):.8f} {radius * np.sin(a):.8f} 0")
    return ";".join(out)


MOLS = {
    **GEOM,
    "benzene": _ring(),
    "hooh": "O 0 .73 0;O 0 -.73 0;H .85 .90 .45;H -.85 -.90 .45",
    "oh": "O 0 0 0;H 0 0 .97",
    "nh2": "N 0 0 0;H 0 .80 .62;H 0 -.82 .60",
    "ch3": "C 0 0 .02;H 1.08 0 0;H -.54 .94 0;H -.55 -.93 0",
}
# name: (method, basis, molecule, multiplicity, reference)
CASES = {
    "hf_h2o": ("hf", "6-31g", "h2o_c1", 1, "pyscf"),
    "hf_hooh": ("hf", "cc-pvdz", "hooh", 1, "pyscf"),
    "hf_benzene": ("hf", "cc-pvdz", "benzene", 1, "pyscf"),
    "pbe_hooh": ("pbe", "cc-pvdz", "hooh", 1, "pyscf"),
    "blyp_h2co": ("blyp", "6-31g", "h2co", 1, "pyscf"),
    "b3lyp_hooh": ("b3lyp", "cc-pvdz", "hooh", 1, "pyscf"),
    "b3lyp_benzene": ("b3lyp", "cc-pvdz", "benzene", 1, "pyscf"),
    "pbe0_c2h4": ("pbe0", "cc-pvdz", "c2h4_c1", 1, "pyscf"),
    "tpss_h2o": ("tpss", "6-31g", "h2o_c1", 1, "pyscf"),
    "camb3lyp_h2o": ("cam-b3lyp", "6-31g", "h2o_c1", 1, "pyscf"),
    "uhf_oh": ("uhf", "cc-pvdz", "oh", 2, "pyscf"),
    "uhf_nh2": ("uhf", "cc-pvdz", "nh2", 2, "pyscf"),
    "uhf_ch3": ("uhf", "cc-pvdz", "ch3", 2, "pyscf"),
    "upbe_nh2": ("upbe", "6-31g", "nh2", 2, "pyscf"),
    "ub3lyp_ch3": ("ub3lyp", "cc-pvdz", "ch3", 2, "pyscf"),
    "rohf_nh2": ("rohf", "6-31g", "nh2", 2, "fd"),
    "mp2_hooh": ("mp2", "cc-pvdz", "hooh", 1, "fd"),
    "ump2_nh2": ("ump2", "cc-pvdz", "nh2", 2, "fd"),
    "b2plyp_hooh": ("b2plyp", "6-31g", "hooh", 1, "fd"),
    "ub2plyp_nh2": ("ub2plyp", "6-31g", "nh2", 2, "fd"),
    "pcm_hf_hooh": ("hf", "6-31g scrf=(pcm,solvent=water)", "hooh", 1, "fd"),
    "pcm_b3lyp_h2co": ("b3lyp", "6-31g scrf=(pcm,solvent=water)", "h2co", 1, "fd"),
    "d3_b3lyp_hooh": ("b3lyp", "6-31g empiricaldispersion=gd3bj", "hooh", 1, "fd"),
    "ecp_hf_h2o": ("hf", "lanl2dz", "h2o_c1", 1, "fd"),
    "td_hf_h2co": ("hf", "6-31g td=(nstates=3,root=1)", "h2co", 1, "fd"),
    "pm7_hooh": ("pm7", "", "hooh", 1, "fd"),
}
# largest force-constant error (Hartree/bohr^2) and frequency error (cm-1) per reference
TOL = {"pyscf": (5e-4, 2.0), "fd": (2e-3, 8.0)}
FD_STEP = 0.003  # angstrom


def atoms_of(mol):
    rows = [ln.split() for ln in MOLS[mol].split(";")]
    return [r[0] for r in rows], np.array([[float(v) for v in r[1:]] for r in rows])


def gjf(case, kind, xyz):
    method, basis, mol, mult, _ = CASES[case]
    sym, _ = atoms_of(mol)
    level = (
        f"{method}/{basis.split()[0]} {' '.join(basis.split()[1:])}"
        if basis
        else method
    )
    body = "\n".join(
        f"{s} {r[0]:.10f} {r[1]:.10f} {r[2]:.10f}" for s, r in zip(sym, xyz)
    )
    return f"#p {kind} nosymm {level} scf=conver=9\n\n{case}\n\n0 {mult}\n{body}\n\n"


def run(binary, text):
    with tempfile.TemporaryDirectory() as work:
        path = pathlib.Path(work)
        (path / "a.gjf").write_text(text)
        proc = subprocess.run(
            [binary, "a.gjf"],
            check=False,
            cwd=work,
            capture_output=True,
            text=True,
            timeout=1800,
        )
        log = (path / "a.log").read_text() if (path / "a.log").exists() else proc.stdout
    if proc.returncode or "Normal termination" not in log:
        tail = [ln for ln in log.splitlines() if ln.strip()][-4:]
        raise RuntimeError(" | ".join(tail))
    return log


def gradient(binary, case, xyz):
    log = run(binary, gjf(case, "force", xyz))
    rows = log.split("Forces (Hartrees/Bohr)")[-1].split("\n")[3 : 3 + len(xyz)]
    return -np.array([[float(v) for v in ln.split()[2:5]] for ln in rows]).ravel()


def ref_fd(binary, case):
    _, xyz = atoms_of(CASES[case][2])
    out = np.zeros((xyz.size, xyz.size))
    for i in range(xyz.size):
        shift = np.zeros(xyz.size)
        shift[i] = FD_STEP
        shift = shift.reshape(xyz.shape)
        out[:, i] = (
            gradient(binary, case, xyz + shift) - gradient(binary, case, xyz - shift)
        ) / (2 * FD_STEP / ANG)
    return 0.5 * (out + out.T), None


def ref_pyscf(case):
    from pyscf import gto

    method, basis, mol, mult, _ = CASES[case]
    sym, xyz = atoms_of(mol)
    pm = gto.M(
        atom=list(zip(sym, map(tuple, xyz))),
        basis=read_gbs(basis, set(sym)),
        spin=mult - 1,
        verbose=0,
    )
    name = method.removeprefix("u")
    if name == "hf":
        mf = (scf.UHF if mult > 1 else scf.RHF)(pm)
    else:
        mf = (dft.UKS if mult > 1 else dft.RKS)(pm)
        mf.xc = XC[name]
        mf.grids.level = 5
    mf = mf.density_fit(auxbasis=read_gbs("def2-universal-jkfit", set(sym)))
    mf.conv_tol = 1e-11
    energy = mf.kernel()
    if not mf.converged:
        raise RuntimeError("PySCF SCF did not converge")
    block = mf.Hessian().kernel()
    nx = 3 * len(sym)
    return block.transpose(0, 2, 1, 3).reshape(nx, nx), energy


def frequencies(hess, sym, xyz):
    mass = np.repeat([MASS[s] for s in sym], 3)
    root = np.sqrt(mass)
    pos = xyz / ANG
    pos = pos - (mass[::3, None] * pos).sum(0) / mass[::3].sum()
    rigid = []
    for axis in np.eye(3):
        rigid.append(np.tile(axis, len(sym)) * root)
        rigid.append(np.cross(axis, pos).ravel() * root)
    u, s, _ = np.linalg.svd(np.array(rigid).T, full_matrices=False)
    basis = u[:, s > 1e-6 * s[0]]
    proj = np.eye(len(mass)) - basis @ basis.T
    vals = np.linalg.eigvalsh(proj @ (hess / np.outer(root, root)) @ proj)
    vals = np.delete(vals, np.argsort(np.abs(vals))[: basis.shape[1]])
    return np.sign(vals) * np.sqrt(np.abs(vals) / 1822.888486) * 219474.63


def main():
    binary = str(pathlib.Path(sys.argv[1]).resolve())
    failed = []
    for case in sys.argv[2:] or CASES:
        mol, kind = CASES[case][2], CASES[case][4]
        sym, xyz = atoms_of(mol)
        try:
            log = run(binary, gjf(case, "freq", xyz))
            mine = parse_hess(log)
            ref, energy = ref_pyscf(case) if kind == "pyscf" else ref_fd(binary, case)
        except (
            RuntimeError,
            OSError,
            subprocess.TimeoutExpired,
            ValueError,
            KeyError,
        ) as err:
            print(
                f"{case:16s} ERROR {type(err).__name__}: {str(err)[:300]}", flush=True
            )
            failed.append(case)
            continue
        dh = np.abs(mine - ref).max()
        df = np.abs(frequencies(mine, sym, xyz) - frequencies(ref, sym, xyz)).max()
        extra = ""
        if energy is not None:
            got = float(re.findall(r"SCF Done:.*?=\s*(\S+)", log)[-1])
            extra = f" dE {got - energy:+.1e}"
        ok = dh <= TOL[kind][0] and df <= TOL[kind][1]
        print(
            f"{case:16s} {kind:5s} max|dH| {dh:.2e} max dfreq {df:8.2f}{extra} {'ok' if ok else 'FAIL'}",
            flush=True,
        )
        if not ok:
            failed.append(case)
    print(f"failing: {failed or 'none'}")
    return bool(failed)


if __name__ == "__main__":
    sys.exit(main())
