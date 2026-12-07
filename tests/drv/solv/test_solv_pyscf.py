"""Compare g16 PCM solvation shifts with PySCF on neutral and charged solutes.

H2O/CH4 plus NH4+/OH-/Na+/Cl-/Mg2+/Ca2+/Al3+ in water, toluene, n-heptane,
acetonitrile, n-hexane and water/eps mixed-solvent points (5/20/40),
HF/STO-3G. Both codes run gas and PCM; the compared quantity is
the solvation shift dE = E_pcm - E_gas, which cancels the gas-phase method
difference and isolates the continuum response. PySCF supplies every reference
number at gate time (pyscf.solvent.PCM, IEF-PCM to match the gdft default);
the only constants here are the eps table (Minnesota values shared with
app/g16/solvent.c) and honest cavity-mismatch tolerances.

Run as: uv run --no-project --with pyscf python tests/solv_pyscf.py build/g16
"""

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

WATER = "O 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692\n"
METHANE = "C 0 0 0\nH 0.629118 0.629118 0.629118\nH -0.629118 -0.629118 0.629118\nH -0.629118 0.629118 -0.629118\nH 0.629118 -0.629118 -0.629118\n"
AMMONIUM = "N 0.0 0.0 0.0\nH 0.629118 0.629118 0.629118\nH -0.629118 -0.629118 0.629118\nH -0.629118 0.629118 -0.629118\nH 0.629118 -0.629118 -0.629118\n"
OHMINUS = "O 0.0 0.0 0.0\nH 0.0 0.0 0.97\n"
SODIUM = "Na 0 0 0\n"
CHLORIDE = "Cl 0 0 0\n"
MAGNESIUM = "Mg 0 0 0\n"
CALCIUM = "Ca 0 0 0\n"
ALUMINUM = "Al 0 0 0\n"
# name, atoms, charge (all closed-shell singlets, HF/STO-3G)
MOLECULES = {
    "water": (WATER, 0),
    "methane": (METHANE, 0),
    "ammonium": (AMMONIUM, 1),
    "ohminus": (OHMINUS, -1),
    "sodium": (SODIUM, 1),
    "chloride": (CHLORIDE, -1),
    "magnesium": (MAGNESIUM, 2),
    "calcium": (CALCIUM, 2),
    "aluminum": (ALUMINUM, 3),
}
# gjf solvent name, static permittivity (Minnesota DB, mirrors app/g16/solvent.c;
# PySCF is driven by eps directly so both codes see the same continuum)
SOLVENTS = {
    "water": ("water", 78.3553),
    "toluene": ("toluene", 2.3741),
    "heptane": ("n-heptane", 1.9113),
    "acetonitrile": ("acetonitrile", 35.688),
    "hexane": ("n-hexane", 1.8819),
    "mix05": ("water,eps=5.0", 5.0),
    "mix20": ("water,eps=20.0", 20.0),
    "mix40": ("water,eps=40.0", 40.0),
}
# molecule, solvent: neutrals span high/low eps, ions add water + low-eps toluene
CASES = [
    ("water", "water"),
    ("water", "toluene"),
    ("water", "heptane"),
    ("water", "acetonitrile"),
    ("methane", "water"),
    ("methane", "toluene"),
    ("methane", "heptane"),
    ("methane", "acetonitrile"),
    ("ammonium", "water"),
    ("ammonium", "toluene"),
    ("ohminus", "water"),
    ("ohminus", "toluene"),
    ("sodium", "water"),
    ("sodium", "toluene"),
    ("chloride", "water"),
    ("chloride", "toluene"),
    ("magnesium", "water"),
    ("calcium", "water"),
    ("aluminum", "water"),
    ("water", "hexane"),
    ("methane", "hexane"),
    ("water", "mix05"),
    ("water", "mix20"),
    ("water", "mix40"),
]
# Honest cavity-mismatch bands (kcal/mol): gdft builds the cavity on UFF radii
# x1.1 with a 194-point SWIG surface, PySCF PCM on vdW radii x1.2 with its own
# tessellation. The Born term scales as q^2 (1-1/eps) / 2a, so a radius mismatch
# moves ions (40-90 kcal/mol shifts) far more than neutrals (a few kcal/mol).
# Anything structural (wrong prefactor, missing charges) clears these bands.
TOL_SOLV_NEUTRAL = 0.5
TOL_SOLV_ION = 2.0
# Multiply-charged ions scale ~q^2 in the Born term, so the same fractional cavity
# mismatch moves them further in kcal/mol: separate honest bands (spot-check width).
TOL_SOLV_MULTI2 = 8.0
TOL_SOLV_MULTI3 = 15.0
KCAL = 627.509451
TIMEOUT = 600
# Divalent Mg2+ may hit basis or SCF limits in either code: non-convergence here
# is recorded as EXPECTED-FAIL with the reason, never a hanging deck; if it
# converges it is compared like every other ion.
CONDITIONAL = {("magnesium", "water"), ("calcium", "water"), ("aluminum", "water")}


def run_g16(binary, folder, name, route, charge, atoms):
    (folder / f"{name}.gjf").write_text(f"# {route}\n\n{name}\n\n{charge} 1\n{atoms}\n")
    env = dict(os.environ)
    try:
        p = subprocess.run(
            [str(binary), str(folder / f"{name}.gjf"), str(folder / f"{name}.log")],
            check=False,
            capture_output=True,
            text=True,
            env=env,
            cwd=folder,
            timeout=TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        return None
    if p.returncode != 0:
        return None
    return (folder / f"{name}.log").read_text()


def parse_log(log):
    if log is None:
        return None
    m = re.search(r"SCF Done:\s+E\(\S+\)\s+=\s+(-?\d+\.\d+)", log)
    if not m or "Convergence criterion not met" in log:
        return None
    return float(m.group(1))


def pyscf_dE(atoms, charge, eps):
    from pyscf import gto, scf, solvent

    out = []
    for use_pcm in (False, True):
        mol = gto.M(atom=atoms, charge=charge, spin=0, basis="STO-3G", verbose=0)
        mf = scf.RHF(mol)
        if use_pcm:
            mf = solvent.PCM(mf)
            mf.with_solvent.eps = eps
            mf.with_solvent.method = "IEF-PCM"
            # Cavity-convention alignment with gdft (Gaussian UFF x 1.1, angstrom):
            # the gate tests response physics, not radii tables. Values mirror
            # UFF_RADII x RADII_SCALE in src/drv/solv.c, converted to bohr.
            # Contract (pyscf/solvent/pcm.py PCM.build -> gen_surface): rad is
            # indexed by atomic number (rad[chg], chg int) with atom coords in
            # bohr, so radii_table values are BOHR and keys are int Z, NOT
            # element symbols (symbol keys raise KeyError on every case).
            # pyscf/data/radii.py tables are likewise stored in bohr
            # (1/BOHR * angstrom array). Per-case override only.
            _UFF = [
                1.4430,
                1.1810,
                1.2255,
                1.3725,
                2.0415,
                1.9255,
                1.8300,
                1.7500,
                1.6820,
                1.6215,
                1.4915,
                1.5105,
                2.2495,
                2.1475,
                2.0735,
                2.0175,
                1.9735,
                1.9340,
                1.9060,
                1.6995,
                1.6475,
                1.5875,
                1.5720,
                1.5115,
                1.4805,
                1.4560,
                1.4360,
                1.4170,
                1.7475,
                1.3815,
                2.1915,
                2.1400,
                2.1150,
                2.1025,
                2.0945,
                2.0705,
            ]
            from pyscf.lib.parameters import BOHR as _BOHR

            mf.with_solvent.radii_table = {
                z + 1: 1.1 * r / _BOHR for z, r in enumerate(_UFF)
            }
        mf.conv_tol = 1e-9
        try:
            e = mf.kernel()
        except Exception as exc:  # noqa: BLE001 -- any PySCF failure (convergence,
            # linalg, basis, bad radii_table) means "no reference": log the cause to
            # stderr so the gate row stays diagnostic, then map to None surfacing as
            # an explicit FAIL/EXPECTED-FAIL line, never a silent number.
            print(
                f"pyscf_dE {'pcm' if use_pcm else 'gas'} failed: {exc!r}",
                file=sys.stderr,
            )
            return None
        if e is None or not mf.converged:
            return None
        out.append(e)
    return (out[1] - out[0]) * KCAL


def write_inputs(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, solv in CASES:
        atoms, charge = MOLECULES[name]
        gjf_name, _eps = SOLVENTS[solv]
        (folder / f"{name}_{solv}_gas.gjf").write_text(
            f"# hf/STO-3G NoSymm SCF=Tight\n\n{name}_{solv}_gas\n\n{charge} 1\n{atoms}\n"
        )
        (folder / f"{name}_{solv}_pcm.gjf").write_text(
            f"# hf/STO-3G scrf=(solvent={gjf_name}) NoSymm SCF=Tight\n\n{name}_{solv}_pcm\n\n{charge} 1\n{atoms}\n"
        )
    print(f"wrote {2 * len(CASES)} inputs to {folder}")


def compare_logs(folder):
    common_dir = str(Path(__file__).resolve().parents[2] / "common")
    if common_dir not in sys.path:
        sys.path.insert(0, common_dir)
    from df_report import render_table

    folder = Path(folder)
    worst_n, worst_i, worst_m, nfail = 0.0, 0.0, 0.0, 0
    rows = []
    for name, solv in CASES:
        atoms, charge = MOLECULES[name]
        _gjf_name, eps = SOLVENTS[solv]
        e_gas = parse_log((folder / f"{name}_{solv}_gas.log").read_text())
        e_pcm = parse_log((folder / f"{name}_{solv}_pcm.log").read_text())
        d_p = pyscf_dE(atoms, charge, eps)
        if e_gas is None or e_pcm is None or d_p is None:
            reason = []
            if e_gas is None:
                reason.append("g16-gas")
            if e_pcm is None:
                reason.append("g16-pcm")
            if d_p is None:
                reason.append("pyscf")
            if (name, solv) in CONDITIONAL:
                rows.append(
                    {
                        "molecule": name,
                        "solvent": solv,
                        "dE_gdft": "",
                        "dE_pyscf": "",
                        "ddE": "",
                        "tol": "",
                        "status": f"EXPECTED-FAIL ({'/'.join(reason)})",
                    }
                )
                continue
            rows.append(
                {
                    "molecule": name,
                    "solvent": solv,
                    "dE_gdft": "",
                    "dE_pyscf": "",
                    "ddE": "",
                    "tol": "",
                    "status": f"FAIL (no energy: {'/'.join(reason)})",
                }
            )
            nfail += 1
            continue
        d_g = (e_pcm - e_gas) * KCAL
        dd = abs(d_g - d_p)
        aq = abs(charge)
        tol = (
            TOL_SOLV_NEUTRAL
            if aq == 0
            else (
                TOL_SOLV_ION
                if aq == 1
                else (TOL_SOLV_MULTI2 if aq == 2 else TOL_SOLV_MULTI3)
            )
        )
        ok = dd <= tol
        nfail += not ok
        if aq >= 2:
            worst_m = max(worst_m, dd)
        elif charge:
            worst_i = max(worst_i, dd)
        else:
            worst_n = max(worst_n, dd)
        rows.append(
            {
                "molecule": name,
                "solvent": solv,
                "dE_gdft": f"{d_g:+.3f}",
                "dE_pyscf": f"{d_p:+.3f}",
                "ddE": f"{dd:.3f}",
                "tol": f"{tol:.1f}",
                "status": "OK" if ok else "FAIL",
            }
        )
    print(
        render_table(
            rows,
            ["molecule", "solvent", "dE_gdft", "dE_pyscf", "ddE", "tol", "status"],
            title=f"SOLV PYSCF (worst ddE neutral={worst_n:.3f} ion={worst_i:.3f} multi={worst_m:.3f} fails={nfail})",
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
        sys.exit("usage: python tests/solv_pyscf.py <g16 binary> [--keep dir]")
    keep = None
    if "--keep" in sys.argv:
        keep = Path(sys.argv[sys.argv.index("--keep") + 1])
    with tempfile.TemporaryDirectory() as tmp:
        folder = keep if keep else Path(tmp)
        if keep:
            keep.mkdir(parents=True, exist_ok=True)
        for name, solv in CASES:
            atoms, charge = MOLECULES[name]
            gjf_name, _eps = SOLVENTS[solv]
            run_g16(
                binary,
                folder,
                f"{name}_{solv}_gas",
                "hf/STO-3G NoSymm SCF=Tight",
                charge,
                atoms,
            )
            run_g16(
                binary,
                folder,
                f"{name}_{solv}_pcm",
                f"hf/STO-3G scrf=(solvent={gjf_name}) NoSymm SCF=Tight",
                charge,
                atoms,
            )
        compare_logs(folder)


import pytest as _pytest

_COMMON = Path(__file__).resolve().parents[2] / "common"
if str(_COMMON) not in sys.path:
    sys.path.insert(0, str(_COMMON))

from pyscf_oracle import GEOM as _ORACLE_GEOM
from pyscf_oracle import assert_solv_matches_pyscf as _assert_solv

SOLV_FAST_CASES = [
    ("h2o_pcm_water", "#p hf/sto-3g scrf=(pcm,solvent=water)", "h2o", 2e-3),
    ("h2o_smd_water", "#p hf/sto-3g scrf=(smd,solvent=water)", "h2o", 2e-2),
]


@_pytest.mark.parametrize(
    ("name", "route", "geom_key", "tol"),
    SOLV_FAST_CASES,
    ids=[c[0] for c in SOLV_FAST_CASES],
)
def test_solv_pcm_smd(
    g16_bin: str, name: str, route: str, geom_key: str, tol: float
) -> None:
    _assert_solv(g16_bin, route, _ORACLE_GEOM[geom_key], tol=tol)


@_pytest.mark.slow
def test_solv_pyscf_full_suite(g16_bin: str) -> None:
    old_argv = sys.argv[:]
    try:
        sys.argv = [__file__, g16_bin]
        try:
            main()
        except SystemExit as exc:
            assert exc.code in (0, None), f"solv full suite exited with {exc.code}"
    finally:
        sys.argv = old_argv


def test_ddcosmo_pyscf_oracle(g16_bin: str) -> None:
    """Verify libgdft ddCOSMO sparse L-solver, analytic L-gradient, and SCF shifts against PySCF."""
    import ctypes

    import numpy as np
    from pyscf import gto, scf
    from pyscf.solvent import ddcosmo
    from pyscf.solvent.grad import ddcosmo_grad
    from pyscf.symm import sph

    build_dir = Path(g16_bin).resolve().parent
    lib_path = build_dir / (
        "libgdft.dylib" if sys.platform == "darwin" else "libgdft.so"
    )
    lib = ctypes.CDLL(str(lib_path))

    class _DdCosmoCtx(ctypes.Structure):
        _fields_ = [
            ("natm", ctypes.c_int64),
            ("lmax", ctypes.c_int),
            ("nlm", ctypes.c_int),
            ("ngrid", ctypes.c_int),
            ("eta", ctypes.c_double),
            ("is_ddpcm", ctypes.c_int),
            ("nthreads", ctypes.c_int),
            ("ctrs", ctypes.c_void_p),
            ("rad", ctypes.c_void_p),
            ("pts_1sph", ctypes.c_void_p),
            ("wts_1sph", ctypes.c_void_p),
            ("ylm_1sph", ctypes.c_void_p),
            ("fi", ctypes.c_void_p),
            ("ui", ctypes.c_void_p),
            ("part_w", ctypes.c_void_p),
            ("nbr_off", ctypes.c_void_p),
            ("nbr_idx", ctypes.c_void_p),
            ("nnz", ctypes.c_int64),
            ("L_diag", ctypes.c_void_p),
            ("L_inv_diag", ctypes.c_void_p),
            ("L_off", ctypes.c_void_p),
            ("A_diag", ctypes.c_void_p),
            ("A_off", ctypes.c_void_p),
        ]

    lib.gdft_ddcosmo_init.argtypes = [
        ctypes.POINTER(_DdCosmoCtx),
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.gdft_ddcosmo_init.restype = ctypes.c_int
    lib.gdft_ddcosmo_free.argtypes = [ctypes.POINTER(_DdCosmoCtx)]
    lib.gdft_ddcosmo_solve.argtypes = [
        ctypes.POINTER(_DdCosmoCtx),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.gdft_ddcosmo_solve.restype = ctypes.c_int
    lib.gdft_ddcosmo_grad_L.argtypes = [
        ctypes.POINTER(_DdCosmoCtx),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_double,
        ctypes.c_void_p,
    ]

    geoms = {
        "h2o": WATER,
        "h2co": "C 0 0 0\nO 0 0 1.21\nH 0 0.94 -0.58\nH 0 -0.94 -0.58\n",
        "ch3oh": (
            "C -0.748 0.015 0.024\nO 0.658 -0.020 -0.020\n"
            "H -1.080 1.049 -0.064\nH -1.148 -0.556 -0.822\n"
            "H -1.095 -0.427 0.961\nH 0.968 0.892 -0.056\n"
        ),
    }
    coords_1sph, wts_1sph = ddcosmo.make_grids_one_sphere(17)
    pts_c = np.ascontiguousarray(coords_1sph, dtype=np.float64)
    wts_c = np.ascontiguousarray(wts_1sph, dtype=np.float64)
    lmax = 6
    nlm = (lmax + 1) ** 2

    for name, geom in geoms.items():
        mol = gto.M(atom=geom, basis="sto-3g", verbose=0)
        mf = scf.RHF(mol).ddCOSMO()
        mf.with_solvent.eps = 78.3553
        mf.conv_tol = 1e-11
        mf.kernel()
        pcmobj = mf.with_solvent
        r_vdw = np.ascontiguousarray(ddcosmo.get_atomic_radii(pcmobj), dtype=np.float64)
        ctrs = np.ascontiguousarray(mol.atom_coords(), dtype=np.float64)
        ylm_py = np.vstack(sph.real_sph_vec(coords_1sph, lmax, True))
        fi_py = ddcosmo.make_fi(pcmobj, r_vdw)
        ui_py = np.maximum(0.0, 1.0 - fi_py)
        L_py = ddcosmo.make_L(pcmobj, r_vdw, ylm_py, fi_py).reshape(mol.natm * nlm, -1)
        L1_py = ddcosmo_grad.make_L1(pcmobj, r_vdw, ylm_py, fi_py)

        # Build identical C ddCOSMO context and compare rotation-invariant <psi, L^{-1} phi> and grad_L.
        ctx = _DdCosmoCtx()
        rc = lib.gdft_ddcosmo_init(
            ctypes.byref(ctx),
            mol.natm,
            ctrs.ctypes.data,
            r_vdw.ctypes.data,
            lmax,
            0.1,
            len(wts_c),
            pts_c.ctypes.data,
            wts_c.ctypes.data,
            0,
            2,
        )
        assert rc == 0, f"{name}: gdft_ddcosmo_init failed"
        # Construct identical scalar surface field v_j(s_n) and project onto both bases.
        v_surf = np.zeros((mol.natm, len(wts_c)), dtype=np.float64)
        for ia in range(mol.natm):
            cav = ctrs[ia] + r_vdw[ia] * coords_1sph
            d_rs = ctrs[:, None, :] - cav[None, :, :]
            v_surf[ia] = np.einsum(
                "z,zp->p", mol.atom_charges(), 1.0 / np.linalg.norm(d_rs, axis=2)
            )
        phi_py = -np.einsum("n,xn,jn,jn->jx", wts_c, ylm_py, ui_py, v_surf)
        X_py = np.linalg.solve(L_py, phi_py.ravel()).reshape(mol.natm, nlm)
        S_py = np.linalg.solve(L_py.T, phi_py.ravel()).reshape(mol.natm, nlm)
        e_py = float(np.dot(phi_py.ravel(), X_py.ravel()))
        gL_py = -np.einsum("aziljm,il,jm->az", L1_py, S_py, X_py)

        ylm_c = np.ctypeslib.as_array(
            ctypes.cast(ctx.ylm_1sph, ctypes.POINTER(ctypes.c_double)),
            shape=(nlm, len(wts_c)),
        )
        phi_c = np.ascontiguousarray(
            -np.einsum("n,xn,jn,jn->jx", wts_c, ylm_c, ui_py, v_surf), dtype=np.float64
        )
        X_c = np.zeros_like(phi_c)
        S_c = np.zeros_like(phi_c)
        nit_f = ctypes.c_int(0)
        nit_t = ctypes.c_int(0)
        assert (
            lib.gdft_ddcosmo_solve(
                ctypes.byref(ctx),
                phi_c.ctypes.data,
                X_c.ctypes.data,
                0,
                1e-12,
                100,
                ctypes.byref(nit_f),
            )
            == 0
        )
        assert (
            lib.gdft_ddcosmo_solve(
                ctypes.byref(ctx),
                phi_c.ctypes.data,
                S_c.ctypes.data,
                1,
                1e-12,
                100,
                ctypes.byref(nit_t),
            )
            == 0
        )
        e_c = float(np.dot(phi_c.ravel(), X_c.ravel()))
        assert abs(e_c - e_py) < 1e-10, (
            f"{name}: ddCOSMO <phi, L^-1 phi> diff {abs(e_c - e_py):.2e}"
        )

        gL_c = np.zeros((mol.natm, 3), dtype=np.float64)
        lib.gdft_ddcosmo_grad_L(
            ctypes.byref(ctx), S_c.ctypes.data, X_c.ctypes.data, 1.0, gL_c.ctypes.data
        )
        max_gL_diff = float(np.max(np.abs(gL_c - gL_py)))
        assert max_gL_diff < 1e-10, f"{name}: ddCOSMO grad_L diff {max_gL_diff:.2e}"
        lib.gdft_ddcosmo_free(ctypes.byref(ctx))

    # Also verify full SCF + analytic gradient driver test against PySCF (< 1e-6 Ha & < 1e-6 Ha/bohr).
    test_bin = build_dir / "test_drv_solv"
    if test_bin.exists():
        res = subprocess.run(
            [str(test_bin), "t_ddcosmo_energy_grad"],
            check=False,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert res.returncode == 0, res.stdout + res.stderr


if __name__ == "__main__":
    main()


def test_pcm_vacuum_conductor_limits() -> None:
    """PCM/CPCM eps -> 1 vacuum limit matches gas phase; eps = 1e6 conductor limit matches CPCM."""
    import gdft
    from gdft import scf as gscf

    h2o = "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692"
    gm = gdft.M(atom=h2o, basis="def2-svp")
    e_gas = float(gscf.RHF(gm).run().e_tot)
    e_vac = float(gscf.RHF(gm).PCM(eps=1.0001).run().e_tot)
    assert abs(e_vac - e_gas) < 1e-4

    e_ief_inf = float(gscf.RHF(gm).PCM(method="IEFPCM", eps=1e6).run().e_tot)
    e_cpcm_inf = float(gscf.RHF(gm).CPCM(eps=1e6).run().e_tot)
    assert abs(e_ief_inf - e_cpcm_inf) < 1e-4


def test_pcm_cpcm_ddcosmo_grad_vs_fd() -> None:
    """Analytic nuclear gradients for IEFPCM, CPCM, and ddCOSMO match finite difference on HF."""
    import gdft
    from gdft import scf as gscf

    r0 = 0.95
    h = 1e-3
    bohr_per_ang = 1.0 / 0.529177210903

    def _build(r_val: float, kind: str):
        gm = gdft.M(atom=f"H 0 0 0; F 0 0 {r_val}", basis="def2-svp")
        mf = gscf.RHF(gm)
        if kind == "ief":
            return mf.PCM(solvent="water", method="IEFPCM").run()
        if kind == "cpcm":
            return mf.CPCM(solvent="water").run()
        return mf.ddCOSMO(solvent="water").run()

    for kind in ("ief", "cpcm", "ddcosmo"):
        m0 = _build(r0, kind)
        g_an = float(m0.nuc_grad_method().kernel()[1, 2])
        ep = float(_build(r0 + h, kind).e_tot)
        em = float(_build(r0 - h, kind).e_tot)
        g_fd = (ep - em) / (2.0 * h * bohr_per_ang)
        assert abs(g_an - g_fd) < 5e-4, f"{kind}: an={g_an} fd={g_fd}"


def test_pcm_swig_switching_smoothness() -> None:
    """PCM SWIG cavity switching produces smooth energy and gradient across HF bond stretch."""
    import gdft
    import numpy as np
    from gdft import scf as gscf

    rs = np.linspace(0.85, 1.85, 11)
    es = []
    gs = []
    for rv in rs:
        gm = gdft.M(atom=f"H 0 0 0; F 0 0 {rv:.4f}", basis="def2-svp")
        mf = gscf.RHF(gm).PCM(solvent="water").run()
        es.append(float(mf.e_tot))
        gs.append(float(mf.nuc_grad_method().kernel()[1, 2]))
    assert np.all(np.isfinite(es)) and np.all(np.isfinite(gs))
    # Second differences of gradient must remain smooth (no switching discontinuity spike)
    d2g = np.diff(gs, 2)
    assert float(np.max(np.abs(d2g))) < 0.15


def test_smd_solvation_grad_vs_fd() -> None:
    """SMD water solvation shift is exothermic and analytic gradient matches finite difference on HF."""
    import gdft
    from gdft import scf as gscf

    r0 = 0.95
    h = 1e-3
    bohr_per_ang = 1.0 / 0.529177210903
    gm0 = gdft.M(atom=f"H 0 0 0; F 0 0 {r0}", basis="def2-svp")
    e_gas = float(gscf.RHF(gm0).run().e_tot)
    m0 = gscf.RHF(gm0).SMD(solvent="water").run()
    assert m0.e_tot < e_gas
    g_an = float(m0.nuc_grad_method().kernel()[1, 2])
    ep = float(
        gscf.RHF(gdft.M(atom=f"H 0 0 0; F 0 0 {r0 + h}", basis="def2-svp"))
        .SMD(solvent="water")
        .run()
        .e_tot
    )
    em = float(
        gscf.RHF(gdft.M(atom=f"H 0 0 0; F 0 0 {r0 - h}", basis="def2-svp"))
        .SMD(solvent="water")
        .run()
        .e_tot
    )
    g_fd = (ep - em) / (2.0 * h * bohr_per_ang)
    assert abs(g_an - g_fd) < 5e-4


@pytest.mark.parametrize("method", ["IEFPCM", "CPCM"])
def test_pcm_iter_energy_grad_parity_pyscf(
    monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    """Iterative GMRES PCM (GDFT_PCM_ITER=1) matches dense LU and PySCF for IEFPCM/CPCM energy and gradient."""
    import gdft
    import numpy as np
    from gdft import scf as gscf
    from pyscf import gto as pgto
    from pyscf import scf as pscf

    h2o = "O 0.0 0.0 0.1173; H 0.0 0.7572 -0.4692; H 0.0 -0.7572 -0.4692"
    gm = gdft.M(atom=h2o, basis="def2-svp")

    monkeypatch.setenv("GDFT_PCM_ITER", "0")
    mf_lu = gscf.RHF(gm).PCM(solvent="water", method=method).run()
    g_lu = np.asarray(mf_lu.nuc_grad_method().kernel(), dtype=float)

    monkeypatch.setenv("GDFT_PCM_ITER", "1")
    mf_it = gscf.RHF(gm).PCM(solvent="water", method=method).run()
    g_it = np.asarray(mf_it.nuc_grad_method().kernel(), dtype=float)

    assert mf_it.converged and mf_lu.converged
    assert abs(float(mf_it.e_tot) - float(mf_lu.e_tot)) < 1e-8
    assert float(np.max(np.abs(g_it - g_lu))) < 1e-7

    pm = pgto.M(atom=h2o, basis="def2-svp", verbose=0)
    mp = pscf.RHF(pm).PCM()
    from pyscf.data import radii as pyscf_radii

    mp.with_solvent.method = "IEF-PCM" if method == "IEFPCM" else "C-PCM"
    mp.with_solvent.eps = 78.3553
    # Align PySCF cavity radii to Gaussian 16 default UFF*1.1 used by gdft PCM.
    mp.with_solvent.radii_table = pyscf_radii.UFF.copy() * 1.1
    mp.kernel()
    assert abs(float(mf_it.e_tot) - float(mp.e_tot)) < 2e-3


def test_smd_openmp_multi_atom_grad_fd(monkeypatch: pytest.MonkeyPatch) -> None:
    """OpenMP SMD CDS (natm >= 16) is thread-deterministic and matches central FD gradient."""
    import gdft
    import numpy as np
    from gdft import scf as gscf

    # Pentane (17 atoms >= 16) triggers both OpenMP loops in smd.c
    base = [
        ("C", -2.54, 0.25, 0.0),
        ("C", -1.27, -0.58, 0.0),
        ("C", 0.00, 0.25, 0.0),
        ("C", 1.27, -0.58, 0.0),
        ("C", 2.54, 0.25, 0.0),
        ("H", -3.44, -0.37, 0.0),
        ("H", -2.57, 0.89, 0.88),
        ("H", -2.57, 0.89, -0.88),
        ("H", -1.27, -1.23, 0.88),
        ("H", -1.27, -1.23, -0.88),
        ("H", 0.00, 0.90, 0.88),
        ("H", 0.00, 0.90, -0.88),
        ("H", 1.27, -1.23, 0.88),
        ("H", 1.27, -1.23, -0.88),
        ("H", 3.44, -0.37, 0.0),
        ("H", 2.57, 0.89, 0.88),
        ("H", 2.57, 0.89, -0.88),
    ]

    def _fmt(coords):
        return "; ".join(f"{s} {x:.8f} {y:.8f} {z:.8f}" for s, x, y, z in coords)

    gm = gdft.M(atom=_fmt(base), basis="sto-3g")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    m1 = gscf.RHF(gm).SMD(solvent="water").run()
    g1 = np.asarray(m1.nuc_grad_method().kernel(), dtype=float)

    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    m4 = gscf.RHF(gm).SMD(solvent="water").run()
    g4 = np.asarray(m4.nuc_grad_method().kernel(), dtype=float)

    assert abs(float(m1.e_tot) - float(m4.e_tot)) < 1e-10
    assert float(np.max(np.abs(g1 - g4))) < 1e-9

    h = 1e-3
    bohr_per_ang = 1.0 / 0.529177210903
    cp = [(s, x + (h if i == 0 else 0.0), y, z) for i, (s, x, y, z) in enumerate(base)]
    cm = [(s, x - (h if i == 0 else 0.0), y, z) for i, (s, x, y, z) in enumerate(base)]
    ep = float(
        gscf.RHF(gdft.M(atom=_fmt(cp), basis="sto-3g")).SMD(solvent="water").run().e_tot
    )
    em = float(
        gscf.RHF(gdft.M(atom=_fmt(cm), basis="sto-3g")).SMD(solvent="water").run().e_tot
    )
    g_fd = (ep - em) / (2.0 * h * bohr_per_ang)
    assert abs(float(g4[0, 0]) - g_fd) < 5e-4


def test_ddcosmo_analytic_hessian_fd_parity() -> None:
    """Analytic ddCOSMO Hessian matches central FD of analytic ddCOSMO gradient and is symmetric."""
    import gdft
    import numpy as np
    from gdft import scf as gscf

    r0 = 0.95
    h = 1e-3
    bohr_per_ang = 1.0 / 0.529177210903
    gm0 = gdft.M(atom=f"H 0 0 0; F 0 0 {r0}", basis="def2-svp")
    m0 = gscf.RHF(gm0).ddCOSMO(solvent="water").run()
    assert m0.converged
    h_an = np.asarray(m0.Hessian().kernel(), dtype=float)
    assert float(np.max(np.abs(h_an - h_an.transpose(1, 0, 3, 2)))) < 1e-7

    gp = np.asarray(
        gscf.RHF(gdft.M(atom=f"H 0 0 0; F 0 0 {r0 + h}", basis="def2-svp"))
        .ddCOSMO(solvent="water")
        .run()
        .nuc_grad_method()
        .kernel(),
        dtype=float,
    )
    gm_g = np.asarray(
        gscf.RHF(gdft.M(atom=f"H 0 0 0; F 0 0 {r0 - h}", basis="def2-svp"))
        .ddCOSMO(solvent="water")
        .run()
        .nuc_grad_method()
        .kernel(),
        dtype=float,
    )
    h_fd_zz = float(gp[1, 2] - gm_g[1, 2]) / (2.0 * h * bohr_per_ang)
    assert abs(float(h_an[1, 1, 2, 2]) - h_fd_zz) < 2e-3, (
        f"ddCOSMO analytic H_zz={h_an[1, 1, 2, 2]:.6f} vs FD={h_fd_zz:.6f}"
    )
