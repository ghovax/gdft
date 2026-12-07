"""Stage-by-stage PySCF oracle for the analytic DF-RMP2 Hessian, twin of tests/test_mp2_parts.c.

libmp2_probe runs a gdft job in memory and hands back every intermediate array. This script rebuilds each of them in
double precision from PySCF integrals over gdft's own basis files, with perturbed quantities taken as central
differences of the reference. The reference densities and integral weights are first checked on their own, against
energy derivatives under random perturbations of the integrals.

Usage: uv run python tests/mp2_parts.py [--lib build/libmp2_probe.dylib] [--emit tests/mp2_parts_ref.h] [case ...]
"""

import argparse
import ctypes
import pathlib
import sys

import numpy as np
from pyscf import df, gto, scf
from pyscf.data.elements import ELEMENTS
from scipy.linalg import cholesky, solve_triangular

ROOT = pathlib.Path(__file__).resolve().parents[3]
ANG = 0.529177210903

# name: (route basis, frozen core, atoms in angstrom)
GEOM = {
    "h2o": "O 0 0 .1173;H 0 .7572 -.4692;H 0 -.7572 -.4692",
    "h2o_c1": "O .02 -.01 .1173;H .05 .7972 -.4492;H -.03 -.7372 -.5092",
    "h2co": "C 0 0 0;O 0 0 1.21;H 0 .94 -.58;H 0 -.94 -.58",
    "nh3": "N 0 0 0;H 0 .94 -.33;H .815 -.47 -.33;H -.815 -.47 -.33",
    "ch4": "C 0 0 0;H .63 .63 .63;H -.63 -.63 .63;H -.63 .63 -.63;H .63 -.63 -.63",
    "n2": "N 0 0 0;N 0 0 1.10",
    "c2h2": "C 0 0 .601;C 0 0 -.601;H 0 0 1.663;H 0 0 -1.663",
    "co2": "C 0 0 0;O 0 0 1.17;O 0 0 -1.17",
    "co2_bent": "C 0 0 .05;O 0 1.17 -.02;O 0 -1.16 -.03",
    "hcn": "H 0 0 -1.06;C 0 0 0;N 0 0 1.15",
    "c2h4_c1": "C .01 0 -.669;C 0 .02 .669;H .93 .03 -1.24;H -.95 0 -1.21;H .92 -.04 1.26;H -.91 .01 1.23",
    "c2h4": "C 0 0 -.669;C 0 0 .669;H .93 0 -1.24;H -.93 0 -1.24;H .93 0 1.24;H -.93 0 1.24",
}
CASES = {
    "h2o_full": ("h2o", "sto-3g", True),
    "h2o_c1": ("h2o_c1", "6-31g", False),
    "h2o_dz": ("h2o", "cc-pvdz", False),
    "h2co": ("h2co", "6-31g", False),
    "nh3": ("nh3", "6-31g", False),
    "ch4_deg": ("ch4", "sto-3g", False),
    "n2_full": ("n2", "sto-3g", True),
    "n2_fc": ("n2", "sto-3g", False),
    "c2h2_deg": ("c2h2", "sto-3g", False),
    "co2": ("co2", "sto-3g", False),
    "co2_bent": ("co2_bent", "sto-3g", False),
    "hcn": ("hcn", "sto-3g", False),
    "ethylene_c1": ("c2h4_c1", "sto-3g", False),
    "ch4_dz": ("ch4", "cc-pvdz", False),
    "c2h4": ("c2h4", "sto-3g", False),
}
TOL = {
    "ao_order": 1e-4,
    "scf_fov": 2e-5,
    "eps": 2e-5,
    "fit_eri": 2e-5,
    "ovlp_d": 2e-5,
    "h_d": 5e-5,
    "fock_d": 2e-4,
    "eps_d": 5e-4,
    "p_oo": 5e-5,
    "p_vv": 5e-5,
    "p_unrel": 1e-4,
    "p_tot": 1e-4,
    "w_mp2": 3e-4,
    "grad_2e": 1e-4,
    "dp_tot": 1e-3,
    "dw_mp2": 2e-3,
    "h_final": 5e-4,
}
NORMS = ("p_unrel", "p_tot", "w_mp2", "dp_tot", "dw_mp2", "h_final")


def route(name):
    mol, basis, full = CASES[name]
    atoms = "\n".join(GEOM[mol].split(";"))
    method = "mp2(full)" if full else "mp2"
    return f"#p freq {method}/{basis} scf=conver=11\n\n{name}\n\n0 1\n{atoms}\n\n"


class Probe:
    def __init__(self, path):
        self.lib = ctypes.CDLL(str(path))
        self.lib.mp2_probe_run.argtypes = [
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        self.lib.mp2_probe_get.restype = ctypes.c_void_p

    def run(self, text):
        err = ctypes.create_string_buffer(512)
        if self.lib.mp2_probe_run(text.encode(), err, 512):
            raise RuntimeError(err.value.decode() or "probe failed")
        out = {}
        for i in range(self.lib.mp2_probe_count()):
            name = ctypes.create_string_buffer(24)
            kind, cnt = ctypes.c_char(), ctypes.c_int64()
            ptr = self.lib.mp2_probe_get(i, name, ctypes.byref(kind), ctypes.byref(cnt))
            code = {b"d": "f8", b"q": "i8", b"f": "f4"}[kind.value]
            raw = ctypes.string_at(ptr, cnt.value * int(code[1]))
            out[name.value.decode()] = np.frombuffer(raw, code).copy()
        return out


def read_gbs(stem, symbols):
    """Shells of the shipped Gaussian-format basis file in PySCF's nested-list form."""
    blocks = (ROOT / "basis" / f"{stem}.gbs").read_text().split("****")
    out = {}
    for block in blocks:
        lines = [
            ln.split()
            for ln in block.splitlines()
            if ln.strip() and not ln.startswith("!")
        ]
        if not lines or lines[0][0].lstrip("-") not in symbols:
            continue
        sym, shells, at = lines[0][0].lstrip("-"), [], 1
        while at < len(lines):
            label, nprim = lines[at][0].upper(), int(lines[at][1])
            rows = [
                [float(v.replace("D", "E")) for v in ln]
                for ln in lines[at + 1 : at + 1 + nprim]
            ]
            for col, letter in enumerate(label):
                shells.append(
                    ["SPDFGHI".index(letter), *[[r[0], r[1 + col]] for r in rows]]
                )
            at += 1 + nprim
        out[sym] = shells
    return out


class Ref:
    """Double-precision DF-RMP2 with relaxed and energy-weighted densities for one basis, at any geometry."""

    def __init__(self, symbols, xyz, basis, core):
        self.symbols, self.xyz, self.core = symbols, xyz, core
        self.orb = read_gbs(basis, set(symbols))
        self.aux = read_gbs("def2-universal-jkfit", set(symbols))
        mol = self.mol(xyz)
        self.nocc = mol.nelectron // 2
        guess = scf.RHF(mol).density_fit()
        guess.verbose = 0
        guess.kernel()
        self.guess = guess.make_rdm1()

    def mol(self, xyz):
        atoms = [(s, tuple(r)) for s, r in zip(self.symbols, xyz)]
        return gto.M(atom=atoms, basis=self.orb, unit="Bohr", verbose=0)

    def ints(self, xyz):
        mol = self.mol(xyz)
        aux = df.addons.make_auxmol(mol, self.aux)
        return {
            "S": mol.intor("int1e_ovlp"),
            "H": mol.intor("int1e_kin") + mol.intor("int1e_nuc"),
            "I": df.incore.aux_e2(mol, aux, "int3c2e", aosym="s1"),
            "J": aux.intor("int2c2e"),
            "Enuc": mol.energy_nuc(),
        }

    def energy(self, ints, relax=False):
        h, s, i3, j2 = ints["H"], ints["S"], ints["I"], ints["J"]
        n, naux, nocc, core = len(h), len(j2), self.nocc, self.core
        low = cholesky(j2, lower=True)
        b = solve_triangular(low, i3.reshape(n * n, naux).T, lower=True).reshape(
            naux, n, n
        )

        def jk(x):
            coul = np.tensordot(np.tensordot(b, x, 2), b, 1)
            exch = np.tensordot(b @ x, b, ((0, 2), (0, 2)))
            return coul - 0.5 * exch

        vals, vecs = np.linalg.eigh(s)
        ortho = vecs / np.sqrt(vals) @ vecs.T
        dens, focks, errs = self.guess, [], []
        for _ in range(200):
            fock = h + jk(dens)
            err = ortho @ (fock @ dens @ s - s @ dens @ fock) @ ortho
            if np.abs(err).max() < 1e-10:
                break
            focks, errs = [*focks[-7:], fock], [*errs[-7:], err]
            m = len(errs)
            mat = -np.ones((m + 1, m + 1))
            mat[:m, :m] = [[np.vdot(p, q) for q in errs] for p in errs]
            mat[m, m] = 0.0
            rhs = np.zeros(m + 1)
            rhs[m] = -1.0
            mix = np.linalg.lstsq(mat, rhs, rcond=None)[0][:m]
            fock = sum(c * f for c, f in zip(mix, focks))
            eps, c = np.linalg.eigh(ortho @ fock @ ortho)
            c = ortho @ c
            dens = 2.0 * c[:, :nocc] @ c[:, :nocc].T
        else:
            raise RuntimeError("reference SCF did not converge")
        eps, c = np.linalg.eigh(ortho @ fock @ ortho)
        c = ortho @ c
        co, cv = c[:, core:nocc], c[:, nocc:]
        bov = co.T @ b @ cv
        k = np.einsum("Pia,Pjb->ijab", bov, bov, optimize=True)
        eo, ev = eps[core:nocc], eps[nocc:]
        den = (
            eo[:, None, None, None]
            + eo[None, :, None, None]
            - ev[None, None, :, None]
            - ev[None, None, None, :]
        )
        t = k / den
        tt = 2.0 * t - t.swapaxes(2, 3)
        out = {
            "E": float(np.sum(tt * k)),
            "C": c,
            "eps": eps,
            "F": fock,
            "D": dens,
            "B": b,
        }
        if not relax:
            return out
        nmo = c.shape[1]
        p = np.zeros((nmo, nmo))
        p_oo = -2.0 * np.einsum("ikab,jkab->ij", tt, t, optimize=True)
        p_vv = 2.0 * np.einsum("ijac,ijbc->ab", tt, t, optimize=True)
        p_oo, p_vv = 0.5 * (p_oo + p_oo.T), 0.5 * (p_vv + p_vv.T)
        p[core:nocc, core:nocc], p[nocc:, nocc:] = p_oo, p_vv
        gamma = np.einsum("ijab,Pjb->Pia", tt, bov, optimize=True)

        def y_fock(x):
            xao = c @ x @ c.T
            y = 2.0 * fock @ c @ x
            y[:, :nocc] += 4.0 * jk(xao) @ c[:, :nocc]
            return y

        y_h = y_fock(p)
        y_h[:, core:nocc] += 4.0 * np.einsum(
            "Pmn,na,Pia->mi", b, cv, gamma, optimize=True
        )
        y_h[:, nocc:] += 4.0 * np.einsum("Pnm,ni,Pia->ma", b, co, gamma, optimize=True)
        pairs = [(m, i) for m in range(core) for i in range(core, nocc)]
        pairs += [(i, a) for i in range(nocc) for a in range(nocc, nmo)]
        rows, cols = np.array(pairs).T

        def rot(y):
            m = c.T @ y
            return (m - m.T)[rows, cols]

        def unit(q, r):
            e = np.zeros((nmo, nmo))
            e[q, r] = e[r, q] = 0.5
            return e

        amat = np.array([rot(y_fock(unit(q, r))) for q, r in pairs]).T
        zvec = np.linalg.solve(amat, -rot(y_h))
        z = sum(val * unit(q, r) for val, (q, r) in zip(zvec, pairs))
        z_core = z.copy()
        z_core[:nocc, nocc:] = z_core[nocc:, :nocc] = 0.0
        w = 0.5 * c.T @ (y_h + y_fock(z))
        p_tot = c @ (p + z) @ c.T
        # derivative of the correlation Lagrangian with respect to the fitted factors, then to the raw integrals
        x = p_tot
        gb = np.einsum("P,mn->Pmn", np.tensordot(b, dens, 2), x) + np.einsum(
            "P,mn->Pmn", np.tensordot(b, x, 2), dens
        )
        gb -= 0.5 * (x @ b @ dens + dens @ b @ x)
        three = 4.0 * co @ gamma @ cv.T
        gb += 0.5 * (three + three.swapaxes(1, 2))
        g3 = solve_triangular(low.T, gb.reshape(naux, n * n), lower=False)
        jinv_i = np.linalg.solve(j2, i3.reshape(n * n, naux).T)
        g2 = -0.5 * g3 @ jinv_i.T
        out.update(
            p_oo=p_oo,
            p_vv=p_vv,
            p_unrel=c @ (p + z_core) @ c.T,
            p_tot=p_tot,
            w_mp2=c @ (0.5 * (w + w.T)) @ c.T,
            wts=g3.reshape(naux, n, n),
            metric=0.5 * (g2 + g2.T),
        )
        return out

    def self_check(self, base_ints, base):
        """Largest relative disagreement of the reference densities and weights with energy derivatives."""
        rng, out = np.random.default_rng(7), {}
        for key, dens, sign in (("H", "p_tot", 1.0), ("S", "w_mp2", -1.0)):
            v = rng.standard_normal(base_ints[key].shape)
            v = v + v.swapaxes(0, 1)
            lam = 1e-5
            e = [
                self.energy({**base_ints, key: base_ints[key] + s * lam * v})["E"]
                for s in (1, -1)
            ]
            fd = (e[0] - e[1]) / (2 * lam)
            got = sign * np.sum(base[dens] * v)
            out[dens] = abs(fd - got) / max(1e-3, abs(fd))
        return out

    def moved(self, shifts):
        xyz = self.xyz.copy()
        for coord, step in shifts:
            xyz[coord // 3, coord % 3] += step
        return xyz

    def derivative(self, coord, step=1e-4):
        plus, minus = (self.ints(self.moved([(coord, s * step)])) for s in (1, -1))
        a, b = self.energy(plus, relax=True), self.energy(minus, relax=True)
        out = {
            k: (a[k] - b[k]) / (2 * step) for k in ("E", "F", "eps", "p_tot", "w_mp2")
        }
        out.update({k: (plus[k] - minus[k]) / (2 * step) for k in ("S", "H", "I", "J")})
        return out

    def hessian(self, step=2e-3):
        nx = self.xyz.size
        base = self.energy(self.ints(self.xyz))["E"]
        h = np.zeros((nx, nx))

        def at(*shifts):
            return self.energy(self.ints(self.moved(shifts)))["E"]

        for x in range(nx):
            h[x, x] = (at((x, step)) - 2 * base + at((x, -step))) / step**2
            for y in range(x):
                pp, pm = at((x, step), (y, step)), at((x, step), (y, -step))
                mp, mm = at((x, -step), (y, step)), at((x, -step), (y, -step))
                h[x, y] = h[y, x] = (pp - pm - mp + mm) / (4 * step**2)
        return h


def check(name, probe, emit):
    got = probe.run(route(name))
    n, nmo, nfit, naux, core, no, nv, natm, nxu, _ = got["dims"]
    nocc, nx = core + no, 3 * natm
    symbols = [ELEMENTS[round(got[f"z{a}"][0])] for a in range(natm)]
    xyz = np.array([got[f"xyz{a}"] for a in range(natm)])
    ref = Ref(symbols, xyz, CASES[name][1], int(core))
    ints = ref.ints(xyz)
    base = ref.energy(ints, relax=True)
    own = ref.self_check(ints, base)
    umap = got["u_map"]
    c = got["C"].reshape(n, nmo)
    dens = 2.0 * c[:, :nocc] @ c[:, :nocc].T
    res, norms = {}, {}

    def put(part, mine, truth):
        res[part] = float(np.abs(mine - truth).max() / max(1.0, np.abs(truth).max()))

    put("ao_order", c.T @ ints["S"] @ c, np.eye(nmo))
    b = base["B"]
    coul = np.tensordot(np.tensordot(b, dens, 2), b, 1)
    fock = ints["H"] + coul - 0.5 * np.tensordot(b @ dens, b, ((0, 2), (0, 2)))
    fmo = c.T @ fock @ c
    put("scf_fov", fmo[:nocc, nocc:], np.zeros((nocc, nmo - nocc)))
    put("eps", got["eps"], base["eps"])
    dfb = got["dfb"].reshape(nfit, n * n)
    flat = b.reshape(naux, n * n)
    put("fit_eri", dfb.T @ dfb, flat.T @ flat)
    ao = lambda cmat, m: cmat @ m @ cmat.T
    put(
        "p_oo",
        ao(c[:, core:nocc], got["p_oo"].reshape(no, no)),
        ao(base["C"][:, core:nocc], base["p_oo"]),
    )
    put(
        "p_vv",
        ao(c[:, nocc:], got["p_vv"].reshape(nv, nv)),
        ao(base["C"][:, nocc:], base["p_vv"]),
    )
    for part in ("p_unrel", "p_tot", "w_mp2"):
        mine = got[part].reshape(n, n)
        put(part, 0.5 * (mine + mine.T), base[part])
        norms[part] = np.linalg.norm(base[part])
    deriv = {x: ref.derivative(x) for x in range(nx)}
    for part, key in (("ovlp_d", "S"), ("h_d", "H"), ("fock_d", "F")):
        mine = got[part].reshape(nx, n, n)
        rows = (
            np.arange(nx) if part != "fock_d" else umap
        )  # the response Fock is built for unique atoms only
        put(part, mine[rows], np.array([deriv[int(x)][key] for x in rows]))
    # two-electron weights, contracted with the integral derivatives they multiply in a gradient
    wts, metric = got["wts"].reshape(naux, n, n), got["metric"].reshape(naux, naux)

    def two_electron(w3, w2, d, scale):
        return float(np.einsum("Pmn,mnP->", w3, d["I"]) + scale * np.sum(w2 * d["J"]))

    mine = np.array([two_electron(wts, metric, deriv[x], -0.5) for x in range(nx)])
    truth = np.array(
        [two_electron(base["wts"], base["metric"], deriv[x], 1.0) for x in range(nx)]
    )
    put("grad_2e", mine, truth)
    grad = (
        np.array(
            [
                np.sum(base["p_tot"] * d["H"]) - np.sum(base["w_mp2"] * d["S"])
                for d in deriv.values()
            ]
        )
        + truth
    )
    energy = np.array([deriv[x]["E"] for x in deriv])
    own["grad"] = float(np.abs(grad - energy).max())
    gaps = np.abs(base["eps"][:, None] - base["eps"][None, :]) + np.eye(nmo)
    single = gaps.min(axis=1) > 1e-2
    truth = np.array([deriv[int(x)]["eps"] for x in umap])
    put("eps_d", got["eps_d"].reshape(nx, nmo)[umap][:, single], truth[:, single])
    for part, key in (("dp_tot", "p_tot"), ("dw_mp2", "w_mp2")):
        mine = got[part].reshape(nxu, n, n)
        truth = np.array([deriv[int(x)][key] for x in umap])
        put(part, 0.5 * (mine + mine.swapaxes(1, 2)), truth)
        norms[part] = np.linalg.norm(truth)
    hess = ref.hessian()
    put("h_final", got["h_final"].reshape(nx, nx), hess)
    norms["h_final"] = np.linalg.norm(hess)
    bad = [p for p, v in res.items() if not v <= TOL[p]]
    worst = max(own.values())
    common_dir = str(pathlib.Path(__file__).resolve().parents[2] / "common")
    if common_dir not in sys.path:
        sys.path.insert(0, common_dir)
    from df_report import render_table

    part_rows = [
        {
            "part": p,
            "error": f"{v:.1e}",
            "tol": f"{TOL[p]:.1e}",
            "status": "FAIL" if p in bad else "OK",
        }
        for p, v in res.items()
    ]
    self_chk = " ".join(f"{k}={v:.1e}" for k, v in own.items())
    print(
        render_table(
            part_rows,
            ["part", "error", "tol", "status"],
            title=f"{name} (n={n} core={core} nxu={nxu} self={self_chk} failing={' '.join(bad) or 'none'})",
        ),
        flush=True,
    )
    if emit is not None:
        emit.append((name, norms))
    return res, bad, worst


def write_ref(path, rows):
    lines = [
        "/* generated by tests/mp2_parts.py --emit: the cases and the oracle's norm of each part */"
    ]
    lines.append("static const t_case _cases[] = {")
    for name, _ in rows:
        text = route(name).replace("\n", "\\n")
        lines.append(f'    {{ "{name}", "{text}" }},')
    lines.append("};")
    lines.append("static const t_ref _refs[] = {")
    for name, norms in rows:
        for part in NORMS:
            lines.append(
                f'    {{ "{name}", "{part}", {norms[part]:.10e}, {TOL[part]:.1e} }},'
            )
    lines.append("};")
    path.write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    suffix = "dylib" if sys.platform == "darwin" else "so"
    ap.add_argument("--lib", default=str(ROOT / "build" / f"libmp2_probe.{suffix}"))
    ap.add_argument("--emit")
    ap.add_argument("cases", nargs="*")
    args = ap.parse_args()
    probe, rows, table = Probe(args.lib), [] if args.emit else None, {}
    common_dir = str(pathlib.Path(__file__).resolve().parents[2] / "common")
    if common_dir not in sys.path:
        sys.path.insert(0, common_dir)
    from df_report import render_table

    err_rows = []
    for name in args.cases or CASES:
        try:
            table[name] = check(name, probe, rows)
        except (
            RuntimeError,
            ValueError,
            np.linalg.LinAlgError,
        ) as exc:  # keep the sweep going and report the failure
            err_rows.append({"case": name, "error": f"{type(exc).__name__}: {exc}"})
    if err_rows:
        print(
            render_table(err_rows, ["case", "error"], title="MP2 PARTS ERRORS"),
            flush=True,
        )
    part_summary = []
    for part in TOL:
        hit = [f"{n}({r[0][part]:.1e})" for n, r in table.items() if part in r[1]]
        part_summary.append(
            {
                "part": part,
                "failed": f"{len(hit)}/{len(table)}",
                "cases": " ".join(hit),
            }
        )
    print(
        render_table(
            part_summary, ["part", "failed", "cases"], title="FAILING CASES PER PART"
        ),
        flush=True,
    )
    if args.emit:
        write_ref(pathlib.Path(args.emit), rows)
    return int(
        any(r[1] for r in table.values()) or len(table) < len(args.cases or CASES)
    )


import pytest as _pytest

_COMMON = pathlib.Path(__file__).resolve().parents[2] / "common"
if str(_COMMON) not in sys.path:
    sys.path.insert(0, str(_COMMON))

from pyscf_oracle import GEOM as _ORACLE_GEOM
from pyscf_oracle import assert_mp2_matches_pyscf as _assert_mp2

MP2_FAST_CASES = [
    ("h2o_mp2_631g", "#p mp2/6-31g", "h2o", "6-31g", 1, 1e-4, False),
    ("oh_ump2_631g", "#p ump2/6-31g", "oh", "6-31g", 2, 1e-4, False),
    ("h2o_b2plyp_631g", "#p b2plyp/6-31g", "h2o", "6-31g", 1, 5e-4, True),
]


@_pytest.mark.parametrize(
    ("name", "route", "geom_key", "basis", "mult", "tol", "dh"),
    MP2_FAST_CASES,
    ids=[c[0] for c in MP2_FAST_CASES],
)
def test_mp2_dh_sp(
    g16_bin: str,
    name: str,
    route: str,
    geom_key: str,
    basis: str,
    mult: int,
    tol: float,
    dh: bool,
) -> None:
    _assert_mp2(
        g16_bin, route, _ORACLE_GEOM[geom_key], basis, mult=mult, tol=tol, dh=dh
    )


@_pytest.mark.slow
@_pytest.mark.parametrize(
    ("name", "route", "dh", "tol"),
    [
        ("anthracene_mp2_ccpvdz", "#p mp2/cc-pvdz", False, 1e-4),
        ("anthracene_b2plyp_ccpvdz", "#p b2plyp/cc-pvdz", True, 5e-3),
    ],
    ids=["anthracene_mp2_ccpvdz", "anthracene_b2plyp_ccpvdz"],
)
def test_anthracene_mp2_ccpvdz(
    g16_bin: str, name: str, route: str, dh: bool, tol: float
) -> None:
    _assert_mp2(
        g16_bin,
        route,
        _ORACLE_GEOM["anthracene"],
        "cc-pvdz",
        mult=1,
        tol=tol,
        dh=dh,
        timeout=180,
    )


@_pytest.mark.slow
def test_mp2_parts_probe() -> None:
    suffix = "dylib" if sys.platform == "darwin" else "so"
    lib_path = ROOT / "build" / f"libmp2_probe.{suffix}"
    if not lib_path.exists():
        _pytest.skip(f"libmp2_probe not built: {lib_path}")
    probe = Probe(str(lib_path))
    for name in CASES:
        check(probe, name)


if __name__ == "__main__":
    sys.exit(main())
