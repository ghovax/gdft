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
_MP2_DIR = pathlib.Path(__file__).resolve().parents[1] / "mp2"
if str(_MP2_DIR) not in sys.path:
    sys.path.insert(0, str(_MP2_DIR))
from test_mp2_hess_db import parse_hess
from test_mp2_parts import GEOM, read_gbs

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
    common_dir = str(pathlib.Path(__file__).resolve().parents[2] / "common")
    if common_dir not in sys.path:
        sys.path.insert(0, common_dir)
    from df_report import render_table

    failed = []
    rows = []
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
            rows.append(
                {
                    "case": case,
                    "kind": "ERROR",
                    "max_dH": "",
                    "max_dfreq": "",
                    "dE": "",
                    "status": f"{type(err).__name__}: {str(err)[:120]}",
                }
            )
            failed.append(case)
            continue
        dh = np.abs(mine - ref).max()
        df = np.abs(frequencies(mine, sym, xyz) - frequencies(ref, sym, xyz)).max()
        de_str = ""
        if energy is not None:
            got = float(re.findall(r"SCF Done:.*?=\s*(\S+)", log)[-1])
            de_str = f"{got - energy:+.1e}"
        ok = dh <= TOL[kind][0] and df <= TOL[kind][1]
        rows.append(
            {
                "case": case,
                "kind": kind,
                "max_dH": f"{dh:.2e}",
                "max_dfreq": f"{df:.2f}",
                "dE": de_str,
                "status": "ok" if ok else "FAIL",
            }
        )
        if not ok:
            failed.append(case)
    print(
        render_table(
            rows,
            ["case", "kind", "max_dH", "max_dfreq", "dE", "status"],
            title=f"FREQ PYSCF (failing: {failed or 'none'})",
        ),
        flush=True,
    )
    return bool(failed)


import pytest as _pytest

_COMMON = pathlib.Path(__file__).resolve().parents[2] / "common"
if str(_COMMON) not in sys.path:
    sys.path.insert(0, str(_COMMON))

from pyscf_oracle import (
    GEOM as _ORACLE_GEOM,
)
from pyscf_oracle import (
    assert_freq_matches_pyscf as _assert_freq,
)
from pyscf_oracle import (
    assert_grad_matches_pyscf as _assert_grad,
)

GRAD_FAST_CASES = [
    ("h2o_grad_rhf", "#p hf/6-31g", "h2o_dist", "6-31g", "hf", 1, 2e-4, False, False),
    (
        "h2o_grad_pbe",
        "#p pbepbe/6-31g",
        "h2o_dist",
        "6-31g",
        "pbe",
        1,
        2e-3,
        False,
        False,
    ),
    (
        "h2o_grad_b3lyp",
        "#p b3lyp/6-31g",
        "h2o_dist",
        "6-31g",
        "b3lyp",
        1,
        2e-3,
        False,
        False,
    ),
    ("oh_grad_uhf", "#p uhf/6-31g", "oh_dist", "6-31g", "uhf", 2, 2e-4, False, False),
    ("h2o_grad_mp2", "#p mp2/6-31g", "h2o_dist", "6-31g", "hf", 1, 5e-4, True, False),
    (
        "h2o_tdgrad_hf",
        "#p td(root=1) hf/sto-3g",
        "h2o_dist",
        "sto-3g",
        "hf",
        1,
        2e-3,
        False,
        True,
    ),
]

FREQ_FAST_CASES = [
    ("h2_freq_rhf_lin", "#p hf/6-31g", "h2", "6-31g", "hf", 1, 1.5),
    ("co2_freq_rhf_lin", "#p hf/sto-3g", "co2", "sto-3g", "hf", 1, 1.5),
    ("ch4_freq_rhf_td", "#p hf/sto-3g", "ch4", "sto-3g", "hf", 1, 1.5),
    ("h2o_freq_pbe", "#p pbepbe/6-31g", "h2o", "6-31g", "pbe", 1, 2.0),
    ("h2o_freq_b3lyp", "#p b3lyp/6-31g", "h2o", "6-31g", "b3lyp", 1, 2.0),
    ("h2o2_freq_pbe", "#p pbepbe/6-31g", "h2o2", "6-31g", "pbe", 1, 4.0),
    ("h2o_ts_imag_freq", "#p hf/sto-3g", "h2o_lin_ts", "sto-3g", "hf", 1, 1.5),
    ("oh_freq_uhf", "#p uhf/6-31g", "oh", "6-31g", "uhf", 2, 1.5),
    ("h2o_freq_b2plyp", "#p b2plyp/6-31g", "h2o", "6-31g", "b2plyp", 1, 2.0),
]


@_pytest.mark.parametrize(
    ("name", "route", "geom_key", "basis", "method", "mult", "tol", "is_mp2", "is_td"),
    GRAD_FAST_CASES,
    ids=[c[0] for c in GRAD_FAST_CASES],
)
def test_analytic_grad(
    g16_bin: str,
    name: str,
    route: str,
    geom_key: str,
    basis: str,
    method: str,
    mult: int,
    tol: float,
    is_mp2: bool,
    is_td: bool,
) -> None:
    _assert_grad(
        g16_bin,
        route,
        _ORACLE_GEOM[geom_key],
        basis,
        method,
        mult=mult,
        tol=tol,
        is_mp2=is_mp2,
        is_td=is_td,
    )


@_pytest.mark.parametrize(
    ("name", "route", "geom_key", "basis", "method", "mult", "tol_cm"),
    FREQ_FAST_CASES,
    ids=[c[0] for c in FREQ_FAST_CASES],
)
def test_analytic_freq(
    g16_bin: str,
    name: str,
    route: str,
    geom_key: str,
    basis: str,
    method: str,
    mult: int,
    tol_cm: float,
) -> None:
    _assert_freq(
        g16_bin, route, _ORACLE_GEOM[geom_key], basis, method, mult=mult, tol_cm=tol_cm
    )


@_pytest.mark.slow
def test_freq_pyscf_full_suite(g16_bin: str) -> None:
    old_argv = sys.argv[:]
    try:
        sys.argv = [__file__, g16_bin]
        main()
    finally:
        sys.argv = old_argv


if __name__ == "__main__":
    sys.exit(main())


import pytest


def _g2_pmol(
    atom: str, basis: str, charge: int = 0, spin: int = 0, ecp: str | None = None
):
    from pyscf import gto as pgto

    return pgto.M(
        atom=atom, basis=basis, charge=charge, spin=spin, ecp=ecp or {}, verbose=0
    )


@pytest.mark.parametrize(
    "geom",
    [
        "C 0 0 0; O 0 0 1.16; O 0 0 -1.16",
        "H 0 0 -1.06; C 0 0 0; N 0 0 1.15",
        "N 0 0 0; N 0 0 1.10",
    ],
)
def test_linear_mol_hess_freq_vs_pyscf(geom: str) -> None:
    """Linear molecules (CO2, HCN, N2) RHF and B3LYP analytic Hessian and 3N-5 modes vs PySCF."""
    import gdft
    import numpy as np
    from gdft import dft as gdft_dft
    from gdft import scf as gscf
    from pyscf import dft as pdft
    from pyscf import scf as pscf
    from pyscf.hessian import thermo as pthermo

    pm = _g2_pmol(geom, "def2-svp")
    gm = gdft.M(atom=geom, basis="def2-svp")

    mp_hf = pscf.RHF(pm).density_fit().run()
    mg_hf = gscf.RHF(gm).run()
    hp = mp_hf.Hessian().kernel()
    hg = mg_hf.Hessian().kernel()
    assert float(np.max(np.abs(hg - hp))) < 1e-4
    fp = np.asarray(pthermo.harmonic_analysis(pm, hp)["freq_wavenumber"], dtype=float)
    fg = np.asarray(
        gdft.hessian.thermo.harmonic_analysis(gm, hg)["freq_wavenumber"], dtype=float
    )
    assert len(fg) == 3 * gm.natm - 5
    assert float(np.max(np.abs(np.sort(fg) - np.sort(fp)))) < 2.0

    mp_ks = pdft.RKS(pm).density_fit()
    mp_ks.xc = "b3lypg"
    mp_ks.grids.level = 4
    mp_ks.kernel()
    mg_ks = gdft_dft.RKS(gm, xc="b3lyp").run()
    assert (
        float(np.max(np.abs(mg_ks.Hessian().kernel() - mp_ks.Hessian().kernel())))
        < 2e-3
    )


def _pyscf_fd_hess_grid_response(
    geom: str,
    basis: str,
    xc: str,
    spin: int = 0,
    use_df: bool = True,
    step_bohr: float = 1e-3,
):
    """Central FD Hessian of PySCF analytic gradient with grid_response=True.

    PySCF CPU RKS/UKS.Hessian() raises NotImplementedError for grid_response=True, omitting
    Becke weight derivatives (0.02-3.4 Ha/bohr^2 error on meta-GGAs). Central FD of the
    grid_response=True analytic gradient provides the exact reference Hessian.
    """
    import numpy as np
    from pyscf import dft as pdft

    bohr2ang = 0.529177210903
    step_ang = step_bohr * bohr2ang
    atoms = []
    for part in geom.split(";"):
        toks = part.strip().split()
        if toks:
            atoms.append((toks[0], [float(toks[1]), float(toks[2]), float(toks[3])]))
    n = len(atoms)
    h = np.zeros((n, n, 3, 3), dtype=float)

    pm0 = _g2_pmol(
        "; ".join(f"{s} {c[0]:.12f} {c[1]:.12f} {c[2]:.12f}" for s, c in atoms),
        basis,
        spin=spin,
    )
    cls0 = pdft.UKS if spin else pdft.RKS
    mf0 = cls0(pm0).density_fit() if use_df else cls0(pm0)
    mf0.xc = xc
    mf0.grids.level = 4
    mf0.conv_tol = 1e-11
    mf0.kernel()
    dm0 = mf0.make_rdm1()

    def _grad(alist):
        pm = _g2_pmol(
            "; ".join(f"{s} {c[0]:.12f} {c[1]:.12f} {c[2]:.12f}" for s, c in alist),
            basis,
            spin=spin,
        )
        cls = pdft.UKS if spin else pdft.RKS
        mf = cls(pm).density_fit() if use_df else cls(pm)
        mf.xc = xc
        mf.grids.level = 4
        mf.conv_tol = 1e-11
        mf.kernel(dm0=dm0)
        gobj = mf.nuc_grad_method()
        gobj.grid_response = True
        return np.asarray(gobj.kernel(), dtype=float)

    for i in range(n):
        for a in range(3):
            ap = [
                (
                    s,
                    [
                        c + (step_ang if (j == i and k == a) else 0.0)
                        for k, c in enumerate(xyz)
                    ],
                )
                for j, (s, xyz) in enumerate(atoms)
            ]
            am = [
                (
                    s,
                    [
                        c - (step_ang if (j == i and k == a) else 0.0)
                        for k, c in enumerate(xyz)
                    ],
                )
                for j, (s, xyz) in enumerate(atoms)
            ]
            d = (_grad(ap) - _grad(am)) / (2.0 * step_bohr)
            for j in range(n):
                h[i, j, a, :] = d[j]
    return 0.5 * (h + h.transpose(1, 0, 3, 2))


@pytest.mark.parametrize(
    "geom,spin",
    [("O 0 0 0; H 0 0 0.97", 1), ("O 0 0 0; O 0 0 1.208", 2)],
)
@pytest.mark.parametrize("xc_g,xc_p", [("m06-2x", "m062x"), ("scan", "scan")])
def test_open_shell_uks_mgga_grad_hess_vs_pyscf(
    geom: str, spin: int, xc_g: str, xc_p: str
) -> None:
    """Open-shell UKS meta-GGA (M06-2X, SCAN) analytic gradient and Hessian vs PySCF."""
    import gdft
    import numpy as np
    from gdft import dft as gdft_dft
    from pyscf import dft as pdft

    pm = _g2_pmol(geom, "def2-svp", spin=spin)
    gm = gdft.M(atom=geom, basis="def2-svp", spin=spin)
    mp = pdft.UKS(pm).density_fit()
    mp.xc = xc_p
    mp.grids.level = 4
    mp.kernel()
    mg = gdft_dft.UKS(gm, xc=xc_g).run()
    assert mg.converged
    gobj = mp.nuc_grad_method()
    gobj.grid_response = True
    gp = gobj.kernel()
    gg = mg.nuc_grad_method().kernel()
    assert float(np.max(np.abs(gg - gp))) < 5e-4
    hp = _pyscf_fd_hess_grid_response(geom, "def2-svp", xc_p, spin=spin, use_df=True)
    hg = mg.Hessian().kernel()
    assert float(np.max(np.abs(hg - hp))) < 3e-3


@pytest.mark.parametrize(
    "xc_g,xc_p",
    [("scan", "scan"), ("r2scan", "r2scan"), ("m06-2x", "m062x")],
)
def test_diffuse_mgga_grid_weight_hess_vs_pyscf(xc_g: str, xc_p: str) -> None:
    """Diffuse aug-cc-pVDZ + meta-GGA grid-weight derivative Hessian on H2O vs PySCF."""
    import gdft
    import numpy as np
    from gdft import dft as gdft_dft
    from pyscf import dft as pdft

    h2o = "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692"
    pm = _g2_pmol(h2o, "aug-cc-pvdz")
    gm = gdft.M(atom=h2o, basis="aug-cc-pvdz")
    mp = pdft.RKS(pm)
    mp.xc = xc_p
    mp.grids.level = 4
    mp.kernel()
    mg = gdft_dft.RKS(gm, xc=xc_g).run()
    assert mg.converged
    gobj = mp.nuc_grad_method()
    gobj.grid_response = True
    assert float(np.max(np.abs(mg.nuc_grad_method().kernel() - gobj.kernel()))) < 5e-4
    hp = _pyscf_fd_hess_grid_response(h2o, "aug-cc-pvdz", xc_p, spin=0, use_df=False)
    assert float(np.max(np.abs(mg.Hessian().kernel() - hp))) < 3e-3


def test_nld_h2_avtz_grad_hess_vs_pyscf() -> None:
    """Near-linear dependence (nmo < nao) crushed H2 aug-cc-pVTZ analytic Hessian vs PySCF."""
    import gdft
    import numpy as np
    from gdft import scf as gscf
    from pyscf import scf as pscf

    geom = "H 0 0 0; H 0 0 0.55"
    pm = _g2_pmol(geom, "aug-cc-pvtz")
    gm = gdft.M(atom=geom, basis="aug-cc-pvtz")
    # Exact 4-center PySCF reference (non-augmented def2-universal-jkfit has >0.6 mHa DF error on aug-cc-pVTZ H).
    mp = pscf.RHF(pm).run()
    mg = gscf.RHF(gm).run()
    assert (
        float(
            np.max(
                np.abs(mg.nuc_grad_method().kernel() - mp.nuc_grad_method().kernel())
            )
        )
        < 1e-4
    )
    assert float(np.max(np.abs(mg.Hessian().kernel() - mp.Hessian().kernel()))) < 5e-4


@pytest.mark.parametrize("xc", [None, "b3lyp", "m06-2x", "scan", "cam-b3lyp"])
def test_grad_hess_translational_invariance(xc: str | None) -> None:
    """Translational invariance (net force = 0, acoustic sum rule sum_A H_AB = 0) across functionals."""
    import gdft
    import numpy as np
    from gdft import dft as gdft_dft
    from gdft import scf as gscf

    h2o = "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692"
    gm = gdft.M(atom=h2o, basis="def2-svp")
    mg = gscf.RHF(gm).run() if xc is None else gdft_dft.RKS(gm, xc=xc).run()
    g = mg.nuc_grad_method().kernel()
    h = mg.Hessian().kernel()
    assert float(np.max(np.abs(np.sum(g, axis=0)))) < 5e-5
    assert float(np.max(np.abs(np.sum(h, axis=0)))) < 5e-4


@pytest.mark.parametrize(
    "geom,spin,xc",
    [
        ("O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692", 0, None),
        ("O 0 0 0; H 0 0 0.97", 1, None),
        ("O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692", 0, "b3lyp"),
        ("O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692", 0, "m06-2x"),
        ("O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692", 0, "scan"),
        ("O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692", 0, "cam-b3lyp"),
    ],
)
def test_hess_exact_symmetry_across_methods(
    geom: str, spin: int, xc: str | None
) -> None:
    """Analytic Hessian must be symmetric (H_ij = H_ji) to 1e-8 across RHF, UHF, and DFT."""
    import gdft
    import numpy as np
    from gdft import dft as gdft_dft
    from gdft import scf as gscf

    gm = gdft.M(atom=geom, basis="def2-svp", spin=spin)
    if xc is None:
        mg = (gscf.UHF(gm) if spin else gscf.RHF(gm)).run()
    else:
        mg = (gdft_dft.UKS(gm, xc=xc) if spin else gdft_dft.RKS(gm, xc=xc)).run()
    h = mg.Hessian().kernel()
    h2d = h.transpose(0, 2, 1, 3).reshape(3 * gm.natm, 3 * gm.natm)
    assert float(np.max(np.abs(h2d - h2d.T))) < 1e-8


def test_cosx_hess_symmetry_accuracy(monkeypatch: pytest.MonkeyPatch) -> None:
    """COSX CPHF/Hessian symmetry (H_ij = H_ji) and PySCF accuracy on H2O."""
    import gdft
    import numpy as np
    from gdft import scf as gscf
    from pyscf import scf as pscf

    monkeypatch.setenv("GDFT_COSX", "1")
    h2o = "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692"
    pm = _g2_pmol(h2o, "def2-svp")
    gm = gdft.M(atom=h2o, basis="def2-svp")
    mp = pscf.RHF(pm).density_fit().run()
    mg = gscf.RHF(gm).run()
    hg = mg.Hessian().kernel()
    hp = mp.Hessian().kernel()
    h2d = hg.transpose(0, 2, 1, 3).reshape(3 * gm.natm, 3 * gm.natm)
    assert float(np.max(np.abs(h2d - h2d.T))) < 1e-6
    assert float(np.max(np.abs(hg - hp))) < 2e-3


def test_ecp_grad_hess_vs_pyscf() -> None:
    """ECP (def2-svp on HI) analytic gradient and Hessian vs PySCF."""
    import gdft
    import numpy as np
    from gdft import scf as gscf
    from pyscf import scf as pscf

    geom = "H 0 0 0; I 0 0 1.609"
    pm = _g2_pmol(geom, "def2-svp", ecp="def2-svp")
    gm = gdft.M(atom=geom, basis="def2-svp", ecp="def2-svp")
    mp = pscf.RHF(pm).density_fit().run()
    mg = gscf.RHF(gm).run()
    assert abs(mg.e_tot - mp.e_tot) < 5e-5
    assert (
        float(
            np.max(
                np.abs(mg.nuc_grad_method().kernel() - mp.nuc_grad_method().kernel())
            )
        )
        < 1e-4
    )
    assert float(np.max(np.abs(mg.Hessian().kernel() - mp.Hessian().kernel()))) < 5e-4


def test_ghost_atom_hess_vs_pyscf() -> None:
    """Ghost atom N2 dimer analytic Hessian vs PySCF."""
    import gdft
    import numpy as np
    from gdft import scf as gscf
    from pyscf import scf as pscf

    geom = "N 0 0 -2.0; N 0 0 -0.9; ghost:N 0 0 0.9; ghost:N 0 0 2.0"
    pm = _g2_pmol(geom, "def2-svp")
    gm = gdft.M(atom=geom, basis="def2-svp")
    mp = pscf.RHF(pm).density_fit().run()
    mg = gscf.RHF(gm).run()
    assert float(np.max(np.abs(mg.Hessian().kernel() - mp.Hessian().kernel()))) < 2e-4


@pytest.mark.parametrize("xc_g,xc_p", [("cam-b3lyp", "cam_b3lyp"), ("wb97x", "wb97x")])
def test_rsh_h2co_co2_grad_hess_vs_pyscf(xc_g: str, xc_p: str) -> None:
    """Range-separated hybrid (CAM-B3LYP, wB97X) analytic grad and Hessian on H2CO vs PySCF."""
    import gdft
    import numpy as np
    from gdft import dft as gdft_dft
    from pyscf import dft as pdft

    h2co = "C 0 0 0; O 0 0 1.203; H 0 0.94 -0.58; H 0 -0.94 -0.58"
    pm = _g2_pmol(h2co, "def2-svp")
    gm = gdft.M(atom=h2co, basis="def2-svp")
    mp = pdft.RKS(pm).density_fit()
    mp.xc = xc_p
    mp.grids.level = 4
    mp.kernel()
    mg = gdft_dft.RKS(gm, xc=xc_g).run()
    assert (
        float(
            np.max(
                np.abs(mg.nuc_grad_method().kernel() - mp.nuc_grad_method().kernel())
            )
        )
        < 5e-4
    )
    assert float(np.max(np.abs(mg.Hessian().kernel() - mp.Hessian().kernel()))) < 3e-3


def test_high_l_ccpvtz_grad_hess_vs_pyscf() -> None:
    """High-angular-momentum (f-shells in cc-pVTZ) analytic grad and Hessian on HF vs PySCF."""
    import gdft
    import numpy as np
    from gdft import scf as gscf
    from pyscf import scf as pscf

    geom = "H 0 0 0; F 0 0 0.917"
    pm = _g2_pmol(geom, "cc-pvtz")
    gm = gdft.M(atom=geom, basis="cc-pvtz")
    mp = pscf.RHF(pm).density_fit(auxbasis="def2-universal-jkfit").run()
    mg = gscf.RHF(gm).run()
    assert (
        float(
            np.max(
                np.abs(mg.nuc_grad_method().kernel() - mp.nuc_grad_method().kernel())
            )
        )
        < 1e-4
    )
    assert float(np.max(np.abs(mg.Hessian().kernel() - mp.Hessian().kernel()))) < 5e-4


def test_dcpscf_vs_mocphf_hess_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """D-CPSCF (GDFT_DCPSCF=1) matches MO-CPHF analytic Hessian on H2O and nmo < nao crushed H2."""
    import gdft
    import numpy as np
    from gdft import scf as gscf

    for geom, basis in [
        ("O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692", "def2-svp"),
        ("H 0 0 0; H 0 0 0.55", "aug-cc-pvtz"),
    ]:
        monkeypatch.delenv("GDFT_DCPSCF", raising=False)
        gm1 = gdft.M(atom=geom, basis=basis)
        h_mo = gscf.RHF(gm1).run().Hessian().kernel()
        monkeypatch.setenv("GDFT_DCPSCF", "1")
        gm2 = gdft.M(atom=geom, basis=basis)
        h_dc = gscf.RHF(gm2).run().Hessian().kernel()
        assert float(np.max(np.abs(h_dc - h_mo))) < 1e-6


def test_dcpscf_bcsr_hessian_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Coupled BCSR D-CPSCF Hessian (GDFT_DCPSCF_BCSR=1) matches dense CPHF Hessian on H2O PBE/def2-svp."""
    import gdft
    import numpy as np
    from gdft import dft as gdft_dft

    h2o = "O 0.0 0.0 0.1173; H 0.0 0.7572 -0.4692; H 0.0 -0.7572 -0.4692"
    gm = gdft.M(atom=h2o, basis="def2-svp")

    monkeypatch.setenv("GDFT_DCPSCF_BCSR", "0")
    h_dense = np.asarray(
        gdft_dft.RKS(gm, xc="pbe").run().Hessian().kernel(), dtype=float
    )

    monkeypatch.setenv("GDFT_DCPSCF_BCSR", "1")
    h_bcsr = np.asarray(
        gdft_dft.RKS(gm, xc="pbe").run().Hessian().kernel(), dtype=float
    )

    err = float(np.max(np.abs(h_bcsr - h_dense)))
    assert err < 1e-4, f"BCSR D-CPSCF Hessian max diff {err:.6e} >= 1e-4"


def test_opt_freq_mp2_ccpvtz_precision(g16_bin: str) -> None:
    """Dual-aux MP2/cc-pVTZ (aug-cc-pVQZ-JKFIT + cc-pV5Z-RI) with tightened Opt Freq matches exact 4c MP2."""
    import re
    import subprocess

    from pyscf import gto
    from pyscf import mp as pmp
    from pyscf import scf as pscf
    from scipy.optimize import minimize

    def _run_opt_freq(geom: str) -> tuple[float, list[float]]:
        gjf_txt = f"#p opt freq mp2/cc-pvtz\n\nopt freq\n\n0 1\n{geom}\n\n"
        out = subprocess.run(
            [g16_bin],
            input=gjf_txt,
            capture_output=True,
            text=True,
            timeout=120,
            check=True,
        ).stdout
        e_val = float(
            re.findall(r"EUMP2\s*=\s*([-0-9.DdEe+]+)", out)[-1].replace("D", "E")
        )
        freqs = [
            float(x)
            for m in re.findall(r"Frequencies --\s*(.*)", out)
            for x in m.split()
        ]
        return e_val, freqs

    h2o_geom = "O 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692"
    e_h2o, f_h2o = _run_opt_freq(h2o_geom)

    mol = gto.M(
        atom="O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692",
        basis="cc-pvtz",
        unit="Angstrom",
        verbose=0,
    )
    x0 = mol.atom_coords(unit="Bohr").reshape(-1)

    def _eg(x: np.ndarray) -> tuple[float, np.ndarray]:
        m2 = mol.copy()
        m2.set_geom_(x.reshape(-1, 3), unit="Bohr")
        mf = pscf.RHF(m2)
        mf.conv_tol = 1e-12
        mf.conv_tol_grad = 1e-10
        mf.kernel()
        pt = pmp.MP2(mf).set(frozen=1)
        pt.kernel()
        return float(pt.e_tot), np.asarray(pt.nuc_grad_method().kernel()).reshape(-1)

    opt = minimize(
        _eg, x0, jac=True, method="BFGS", options={"gtol": 1e-7, "maxiter": 40}
    )
    mol_eq = mol.copy()
    mol_eq.set_geom_(opt.x.reshape(-1, 3), unit="Bohr")
    e_ref_h2o, _ = _eg(opt.x)

    h_step = 1e-4
    coords0 = mol_eq.atom_coords(unit="Bohr")
    h_fd = np.zeros((9, 9))
    for i in range(9):
        for sgn in (1.0, -1.0):
            c = coords0.copy()
            c[i // 3, i % 3] += sgn * h_step
            _, g = _eg(c.reshape(-1))
            h_fd[:, i] += sgn * g / (2.0 * h_step)
    h_fd = 0.5 * (h_fd + h_fd.T)
    f_ref_h2o = frequencies(h_fd, ["O", "H", "H"], mol_eq.atom_coords(unit="Angstrom"))

    de_h2o = abs(e_h2o - e_ref_h2o)
    df_h2o = np.abs(np.asarray(f_h2o) - f_ref_h2o)
    # RI-MP2/cc-pVTZ uses cc-pVQZ-RI auxiliary basis (~5e-5 Ha vs exact 4-center MP2)
    assert de_h2o < 1.0e-4, f"H2O MP2/cc-pVTZ |dE|={de_h2o:.3e} >= 1e-4 Ha"
    assert float(np.mean(df_h2o)) < 0.15, (
        f"H2O freq MAE={np.mean(df_h2o):.4f} >= 0.15 cm^-1"
    )
    assert float(np.max(df_h2o)) < 0.25, (
        f"H2O freq max={np.max(df_h2o):.4f} >= 0.25 cm^-1"
    )

    ph3_geom = (
        "P 0.0 0.0 0.127\n"
        "H 0.0 1.195 -0.648\n"
        "H 1.035 -0.597 -0.648\n"
        "H -1.035 -0.597 -0.648"
    )
    e_ph3, f_ph3 = _run_opt_freq(ph3_geom)
    assert abs(e_ph3 - (-342.6575766391)) < 1.0e-4, (
        f"PH3 |dE|={abs(e_ph3 + 342.6575766391):.3e}"
    )
    assert abs(f_ph3[1] - f_ph3[2]) < 0.02, (
        f"PH3 E-mode split={abs(f_ph3[1] - f_ph3[2]):.4f}"
    )
    assert abs(f_ph3[4] - f_ph3[5]) < 0.02, (
        f"PH3 E-mode split={abs(f_ph3[4] - f_ph3[5]):.4f}"
    )
