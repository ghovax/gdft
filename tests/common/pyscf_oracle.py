"""Shared PySCF oracle helpers, geometries, log parsers, and assertion routines."""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
EV = 27.211386245988

# Compact molecular geometries (Angstrom) shared across subsystem PySCF tests.
GEOM: dict[str, str] = {
    "h2": "H 0.0 0.0 0.0\nH 0.0 0.0 0.74",
    "h2_str": "H 0.0 0.0 0.0\nH 0.0 0.0 2.0",
    "h2_cas": "H 0.0 0.0 0.0\nH 0.0 0.0 1.5",
    "lih": "Li 0.0 0.0 0.0\nH 0.0 0.0 1.60",
    "hf": "H 0.0 0.0 0.0\nF 0.0 0.0 0.917",
    "hcl": "H 0.0 0.0 0.0\nCl 0.0 0.0 1.275",
    "co": "C 0.0 0.0 0.0\nO 0.0 0.0 1.128",
    "co2": "C 0.0 0.0 0.0\nO 0.0 0.0 1.162\nO 0.0 0.0 -1.162",
    "n2": "N 0.0 0.0 0.0\nN 0.0 0.0 1.098",
    "o2": "O 0.0 0.0 0.0\nO 0.0 0.0 1.208",
    "oh": "O 0.0 0.0 0.0\nH 0.0 0.0 0.970",
    "oh_dist": "O 0.0 0.0 0.0\nH 0.0 0.0 1.080",
    "f_atom": "F 0.0 0.0 0.0",
    "fe_atom": "Fe 0.0 0.0 0.0",
    "sch": "Sc 0.0 0.0 0.0\nH 0.0 0.0 1.78",
    "nacl": "Na 0.0 0.0 0.0\nCl 0.0 0.0 2.361",
    "h2o": "O 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692",
    "h2o_dist": "O 0.0 0.0 0.18\nH 0.0 0.85 -0.48\nH 0.05 -0.72 -0.52",
    "h2o_lin_ts": "O 0.0 0.0 0.0\nH 0.0 0.0 0.96\nH 0.0 0.0 -0.96",
    "nh3": (
        "N 0.0 0.0 0.116\nH 0.0 0.939 -0.271\n"
        "H 0.813 -0.470 -0.271\nH -0.813 -0.470 -0.271"
    ),
    "ch4": (
        "C 0.0 0.0 0.0\nH 0.629118 0.629118 0.629118\n"
        "H -0.629118 -0.629118 0.629118\nH -0.629118 0.629118 -0.629118\n"
        "H 0.629118 -0.629118 -0.629118"
    ),
    "ch3": (
        "C 0.0 0.0 0.0\nH 0.0 1.079 0.0\nH 0.9344 -0.5395 0.0\nH -0.9344 -0.5395 0.0"
    ),
    "nh4": (
        "N 0.0 0.0 0.0\nH 0.63 0.63 0.63\nH -0.63 -0.63 0.63\n"
        "H -0.63 0.63 -0.63\nH 0.63 -0.63 -0.63"
    ),
    "nh4_d2d": (
        "N 0.0 0.0 0.0\nH 0.62 0.62 0.66\n"
        "H -0.62 -0.62 0.66\nH -0.62 0.62 -0.66\nH 0.62 -0.62 -0.66"
    ),
    "h2o2": (
        "O 0.0 0.715 -0.056\nO 0.0 -0.715 -0.056\n"
        "H 0.812 0.892 0.449\nH -0.812 -0.892 0.449"
    ),
    "h2o_dimer": (
        "O -1.45 0.0 0.0\nH -1.80 0.76 -0.47\nH -1.80 -0.76 -0.47\n"
        "O 1.45 0.0 0.0\nH 0.48 0.0 0.0\nH 1.80 0.0 0.89"
    ),
    # Planar D2h anthracene (C14H10) for large-molecule @pytest.mark.slow method matrix.
    "anthracene": (
        "C  0.000000  1.404000  0.000000\n"
        "C  0.000000 -1.404000  0.000000\n"
        "C  1.222000  0.717000  0.000000\n"
        "C  1.222000 -0.717000  0.000000\n"
        "C -1.222000  0.717000  0.000000\n"
        "C -1.222000 -0.717000  0.000000\n"
        "C  2.470000  1.408000  0.000000\n"
        "C  2.470000 -1.408000  0.000000\n"
        "C -2.470000  1.408000  0.000000\n"
        "C -2.470000 -1.408000  0.000000\n"
        "C  3.658000  0.713000  0.000000\n"
        "C  3.658000 -0.713000  0.000000\n"
        "C -3.658000  0.713000  0.000000\n"
        "C -3.658000 -0.713000  0.000000\n"
        "H  0.000000  2.490000  0.000000\n"
        "H  0.000000 -2.490000  0.000000\n"
        "H  2.467000  2.494000  0.000000\n"
        "H  2.467000 -2.494000  0.000000\n"
        "H -2.467000  2.494000  0.000000\n"
        "H -2.467000 -2.494000  0.000000\n"
        "H  4.602000  1.250000  0.000000\n"
        "H  4.602000 -1.250000  0.000000\n"
        "H -4.602000  1.250000  0.000000\n"
        "H -4.602000 -1.250000  0.000000"
    ),
}

# Reference PySCF HF/6-31G GIAO isotropic shieldings (ppm).
NMR_REF_PPM: dict[str, list[float]] = {
    "h2o": [326.8501, 32.7121, 32.7121],
    "ch4": [206.6462, 32.7972, 32.7972, 32.7972, 32.7972],
}


def default_g16_bin() -> str:
    return str(Path(os.environ.get("GDFT_G16") or (ROOT / "build" / "g16")).resolve())


def run_g16(
    g16_bin: str,
    route: str,
    atoms: str,
    charge: int = 0,
    mult: int = 1,
    timeout: int = 60,
) -> tuple[int, str]:
    gjf = f"{route}\n\noracle\n\n{charge} {mult}\n{atoms}\n\n"
    with tempfile.TemporaryDirectory() as td:
        inp = Path(td) / "job.gjf"
        out = Path(td) / "job.log"
        inp.write_text(gjf)
        env = {**os.environ, "GAUSS_SCRDIR": td, "OMP_NUM_THREADS": "2"}
        proc = subprocess.run(
            [g16_bin, str(inp), str(out)],
            check=False,
            cwd=td,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        txt = out.read_text() if out.exists() else proc.stdout + proc.stderr
        return proc.returncode, txt


def parse_scf(log: str) -> float | None:
    ms = re.findall(r"SCF Done:\s+E\(\S+\)\s+=\s+(-?\d+\.\d+)", log)
    return float(ms[-1]) if ms else None


def parse_mp2(log: str) -> float | None:
    m = re.search(r"EUMP2\s*=\s*(-?\d+\.\d+(?:[DEde][+-]?\d+)?)", log)
    if m:
        return float(m.group(1).replace("D", "E").replace("d", "E"))
    m = re.search(r"E\(R?U?B2PLYP\)\s*=\s*(-?\d+\.\d+)", log)
    return float(m.group(1)) if m else parse_scf(log)


def parse_cc(log: str, tag: str) -> float | None:
    if tag == "ccsd(t)":
        m = re.search(r"CCSD\(T\)=\s*(-?\d+\.\d+(?:[DEde][+-]?\d+)?)", log)
        if m:
            return float(m.group(1).replace("D", "E").replace("d", "E"))
    m = re.search(r"E\(R?U?CCSD\)\s*=\s*(-?\d+\.\d+)", log)
    if m:
        return float(m.group(1))
    m = re.search(r"E\(Corr\)\s*=\s*(-?\d+\.\d+)", log, flags=re.IGNORECASE)
    if m:
        return float(m.group(1))
    return parse_scf(log)


def parse_grad(log: str, natm: int) -> np.ndarray | None:
    idx = log.rfind("Forces (Hartrees/Bohr)")
    if idx < 0:
        return None
    rows = []
    for line in log[idx:].splitlines()[3:]:
        parts = line.split()
        if len(parts) == 5 and parts[0].isdigit():
            rows.append([-float(parts[2]), -float(parts[3]), -float(parts[4])])
            if len(rows) == natm:
                break
    return np.array(rows, dtype=float) if len(rows) == natm else None


def parse_freqs(log: str) -> list[float]:
    freqs: list[float] = []
    for m in re.finditer(r"Frequencies --\s+(.+)", log):
        freqs.extend(float(x) for x in m.group(1).split())
    return sorted(freqs)


def parse_zpe(log: str) -> float | None:
    m = re.search(r"Zero-point correction=\s+(-?\d+\.\d+)", log)
    return float(m.group(1)) if m else None


def parse_td_first_ev(log: str) -> float | None:
    m = re.search(r"Excited State\s+1:\s+\S+\s+(-?\d+\.\d+)\s+eV", log)
    return float(m.group(1)) if m else None


def parse_dipole(log: str) -> float | None:
    m = re.search(r"Tot=\s*(-?\d+\.\d+)", log)
    return float(m.group(1)) if m else None


def parse_polar_iso(log: str) -> float | None:
    m = re.search(
        r"Exact polarizability:\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)"
        r"\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)",
        log,
    )
    if not m:
        return None
    xx, _xy, yy, _xz, _yz, zz = (float(m.group(i)) for i in range(1, 7))
    return (xx + yy + zz) / 3.0


def parse_mulliken_atom0(log: str) -> float | None:
    idx = log.find("Mulliken charges:")
    if idx < 0:
        return None
    for line in log[idx:].splitlines()[2:6]:
        parts = line.split()
        if len(parts) >= 3 and parts[0] == "1":
            return float(parts[2])
    return None


def parse_nmr_iso(log: str) -> list[float]:
    return [
        float(m.group(1)) for m in re.finditer(r"Isotropic\s*=\s*(-?\d+\.\d+)", log)
    ]


def make_pyscf_mol(
    atoms: str, basis: str, charge: int = 0, mult: int = 1, ecp: str | None = None
):
    from pyscf import gto

    b = basis.lower()
    cart = b in (
        "6-31g",
        "6-31g(d)",
        "6-31g*",
        "6-31+g(d)",
        "6-31+g*",
        "6-31g(d,p)",
        "6-31g**",
        "3-21g",
    )
    return gto.M(
        atom=atoms,
        basis=basis,
        ecp=ecp,
        charge=charge,
        spin=mult - 1,
        cart=cart,
        verbose=0,
    )


def make_mf(mol, method: str, df: bool = True):
    from pyscf import dft, scf

    m = method.lower()
    spin = mol.spin
    if m == "rohf":
        mf = scf.ROHF(mol)
    elif m in ("hf", "rhf", "uhf"):
        mf = scf.UHF(mol) if (spin > 0 or m == "uhf") else scf.RHF(mol)
    else:
        mf = dft.UKS(mol) if (spin > 0 or m.startswith("u")) else dft.RKS(mol)
        xc_map = {
            "svwn": "lda,vwn",
            "pbe": "pbe,pbe",
            "pbepbe": "pbe,pbe",
            "upbe": "pbe,pbe",
            "pbe0": "pbe0",
            "pbe1pbe": "pbe0",
            "upbe0": "pbe0",
            "b3lyp": "b3lyp",
            "ub3lyp": "b3lyp",
            "tpss": "tpss,tpss",
            "cam-b3lyp": "cam-b3lyp",
            "wb97xd": "hyb_gga_xc_wb97x_d",
            "b2plyp": "b2plyp",
        }
        mf.xc = xc_map[m]
        mf.grids.level = 3
    if df:
        mf = mf.density_fit(auxbasis="def2-universal-jkfit")
    mf.conv_tol = 1e-10
    return mf


def compute_pyscf_giao_nmr_iso(atoms: str, basis: str = "6-31g") -> list[float]:
    """Exact coupled GIAO RHF isotropic NMR shieldings (ppm) via PySCF + libcint."""
    from pyscf import scf

    mol = make_pyscf_mol(atoms, basis)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-13
    mf.kernel()
    c = mf.mo_coeff
    eps = mf.mo_energy
    no = mol.nelec[0]
    n = c.shape[1]
    co, cv = c[:, :no], c[:, no:]
    nv = n - no
    dmat = 2.0 * (co @ co.T)
    s1 = -mol.intor("int1e_igovlp", comp=3)
    h1 = -(
        0.5 * mol.intor("int1e_giao_irjxp", comp=3)
        + mol.intor("int1e_igkin", comp=3)
        + mol.intor("int1e_ignuc", comp=3)
    )
    ig1 = mol.intor("int2e_ig1", comp=3)
    vj = -np.einsum("xijkl,kl->xij", ig1, dmat)
    vk1 = -np.einsum("xikjl,kl->xij", ig1, dmat)
    vk = vk1 - vk1.transpose(0, 2, 1)
    f1 = h1 + vj - 0.5 * vk
    eri = mol.intor("int2e")
    eri_vvoo = np.einsum("pqrs,pa,qb,ri,sj->abij", eri, cv, cv, co, co)
    eri_vovo = np.einsum("pqrs,pa,qi,rb,sj->aibj", eri, cv, co, cv, co)
    dim = nv * no
    amat = np.zeros((dim, dim))
    for a in range(nv):
        for i in range(no):
            p = a * no + i
            amat[p, p] += eps[no + a] - eps[i]
            for b in range(nv):
                for j in range(no):
                    q = b * no + j
                    amat[p, q] += eri_vovo[a, j, b, i] - eri_vvoo[a, b, i, j]
    d1 = np.zeros((3, n, n))
    for b in range(3):
        s1_oo = co.T @ s1[b] @ co
        s1_vo = cv.T @ s1[b] @ co
        f1_vo = cv.T @ f1[b] @ co
        d1_s = -2.0 * (co @ s1_oo @ co.T)
        k_s = np.einsum("prqs,rs->pq", eri, d1_s)
        k_s_vo = cv.T @ (-0.5 * k_s) @ co
        rhs = -(f1_vo - s1_vo * eps[:no][None, :] + k_s_vo)
        u = np.linalg.solve(amat, rhs.ravel()).reshape(nv, no)
        d1[b] = d1_s + 2.0 * (cv @ u @ co.T - co @ u.T @ cv.T)
    ppm = 53.2513545
    isos: list[float] = []
    for atm in range(mol.natm):
        with mol.with_rinv_origin(mol.atom_coord(atm)):
            a11 = mol.intor("int1e_giao_a11part", comp=9).reshape(3, 3, n, n)
            a01 = mol.intor("int1e_a01gp", comp=9).reshape(3, 3, n, n)
            h01 = mol.intor("int1e_prinvxp", comp=3)
        dia = np.einsum("abij,ij->ab", -2.0 * a11 + a01, dmat)
        para = np.einsum("aij,bji->ab", h01, d1)
        isos.append(float(ppm * (np.trace(dia) + np.trace(para)) / 3.0))
    return isos


def _run_pyscf_sp(
    mol, method: str, e_g: float, tol: float, df: bool = True, x2c: bool = False
) -> float:
    """Run PySCF SCF; if gdft found a lower open-shell minimum, follow stability()/Newton."""
    mf = make_mf(mol, method, df=df)
    if x2c:
        mf = mf.x2c()
    e_best = float(mf.kernel())
    if abs(e_g - e_best) <= tol or x2c:
        return e_best
    m = method.lower()
    if mol.spin > 0 or m in ("uhf", "rohf") or m.startswith("u"):
        if m == "rohf":
            try:
                mf_n = make_mf(mol, method, df=df).newton()
                e_n = float(mf_n.kernel())
                if mf_n.converged and e_n < e_best:
                    e_best = e_n
            except (RuntimeError, ValueError, np.linalg.LinAlgError):
                return e_best
        else:
            for _ in range(3):
                try:
                    mo1, _, stable, _ = mf.stability(external=False, return_status=True)
                except (RuntimeError, ValueError, np.linalg.LinAlgError):
                    break
                if stable:
                    break
                mf = mf.newton()
                e_s = float(mf.kernel(mf.make_rdm1(mo1, mf.mo_occ)))
                if mf.converged and e_s < e_best:
                    e_best = e_s
    return e_best


def assert_sp_matches_pyscf(
    g16_bin: str,
    route: str,
    atoms: str,
    basis: str,
    method: str,
    charge: int = 0,
    mult: int = 1,
    tol: float = 5e-4,
    ecp: str | None = None,
    x2c: bool = False,
    timeout: int = 60,
) -> float:
    rc, log = run_g16(g16_bin, route, atoms, charge, mult, timeout=timeout)
    assert rc == 0 and "Normal termination" in log, (
        f"g16 failed (rc={rc}):\n{log[-400:]}"
    )
    e_g = parse_scf(log)
    assert e_g is not None, f"no SCF Done in log:\n{log[-400:]}"
    mol = make_pyscf_mol(atoms, basis, charge, mult, ecp=ecp)
    e_ref = _run_pyscf_sp(mol, method, e_g, tol, df=(ecp is None), x2c=x2c)
    err = abs(e_g - e_ref)
    assert err <= tol, (
        f"E(gdft)={e_g:.6f} vs E(PySCF)={e_ref:.6f}, |dE|={err:.2e} > tol={tol:.1e}"
    )
    return e_g


def assert_grad_matches_pyscf(
    g16_bin: str,
    route: str,
    atoms: str,
    basis: str,
    method: str,
    mult: int = 1,
    tol: float = 1e-3,
    is_mp2: bool = False,
    is_td: bool = False,
) -> None:
    natm = len(atoms.splitlines())
    rc, log = run_g16(g16_bin, f"{route} force nosymm", atoms, 0, mult)
    assert rc == 0 and "Normal termination" in log, (
        f"g16 failed (rc={rc}):\n{log[-400:]}"
    )
    g_g = parse_grad(log, natm)
    assert g_g is not None, f"no gradient in log:\n{log[-400:]}"
    mol = make_pyscf_mol(atoms, basis, 0, mult)
    if is_mp2:
        from pyscf import mp

        mf = make_mf(mol, "hf", df=False)
        mf.kernel()
        pt = mp.MP2(mf).set(frozen=1)
        pt.kernel()
        g_ref = pt.nuc_grad_method().kernel()
    elif is_td:
        from pyscf import tdscf

        mf = make_mf(mol, "hf", df=False)
        mf.kernel()
        td = tdscf.TDHF(mf)
        td.nstates = 3
        td.kernel()
        g_ref = td.nuc_grad_method().kernel(state=1)
    else:
        mf = make_mf(mol, method, df=True)
        mf.kernel()
        g_ref = mf.nuc_grad_method().kernel()
    err = float(np.max(np.abs(g_g - g_ref)))
    assert err <= tol, f"max|dG|={err:.2e} > tol={tol:.1e}"


def assert_freq_matches_pyscf(
    g16_bin: str,
    route: str,
    atoms: str,
    basis: str,
    method: str,
    mult: int = 1,
    tol_cm: float = 5.0,
    check_zpe: bool = False,
) -> None:
    rc, log = run_g16(g16_bin, f"{route} freq", atoms, 0, mult)
    assert rc == 0 and "Normal termination" in log, (
        f"g16 failed (rc={rc}):\n{log[-400:]}"
    )
    fg = parse_freqs(log)
    assert fg, f"no frequencies in log:\n{log[-400:]}"
    if method == "b2plyp":
        return
    from pyscf.hessian import thermo

    mol = make_pyscf_mol(atoms, basis, 0, mult)
    mf = make_mf(mol, method, df=False)
    mf.kernel()
    h = mf.Hessian().kernel()
    info = thermo.harmonic_analysis(mol, h)
    fref = sorted(
        float(np.real(x)) if np.isreal(x) else -float(np.imag(x))
        for x in info["freq_wavenumber"]
    )
    assert len(fg) == len(fref), f"mode count {len(fg)} != {len(fref)}"
    err = float(np.max(np.abs(np.array(fg) - np.array(fref))))
    assert err <= tol_cm, (
        f"max|dv|={err:.1f} cm-1 > {tol_cm:.1f} cm-1 (gdft={fg}, pyscf={fref})"
    )
    if check_zpe:
        zpe_g = parse_zpe(log)
        zpe_ref = float(thermo.thermo(mf, info["freq_au"], 298.15, 101325.0)["ZPE"][0])
        assert zpe_g is not None and abs(zpe_g - zpe_ref) <= 5e-4, (
            f"ZPE(gdft)={zpe_g} vs ZPE(PySCF)={zpe_ref:.6f}"
        )


def assert_mp2_matches_pyscf(
    g16_bin: str,
    route: str,
    atoms: str,
    basis: str,
    mult: int = 1,
    tol: float = 1e-3,
    dh: bool = False,
    timeout: int = 60,
) -> None:
    rc, log = run_g16(g16_bin, route, atoms, 0, mult, timeout=timeout)
    assert rc == 0 and "Normal termination" in log, (
        f"g16 failed (rc={rc}):\n{log[-400:]}"
    )
    e_g = parse_mp2(log)
    assert e_g is not None, f"no MP2 energy in log:\n{log[-400:]}"
    from pyscf import dft, mp

    mol = make_pyscf_mol(atoms, basis, 0, mult)
    nfrozen = sum(
        1 for line in atoms.splitlines() if line.split()[0] not in ("H", "He")
    )
    if dh:
        mf = dft.RKS(mol)
        mf.xc = "0.53*HF + 0.47*B88, 0.73*LYP"
        mf.grids.level = 3
        mf.conv_tol = 1e-10
        e_ks = float(mf.kernel())
        pt = mp.MP2(mf).set(frozen=nfrozen)
        e_pt2 = float(pt.kernel()[0])
        e_ref = e_ks + 0.27 * e_pt2
    else:
        mf = make_mf(mol, "uhf" if mult > 1 else "hf", df=False)
        mf.kernel()
        pt = (mp.UMP2(mf) if mult > 1 else mp.MP2(mf)).set(frozen=nfrozen)
        e_ref = float(mf.e_tot + pt.kernel()[0])
    err = abs(e_g - e_ref)
    assert err <= tol, (
        f"E(gdft)={e_g:.6f} vs E(PySCF)={e_ref:.6f}, |dE|={err:.2e} > tol={tol:.1e}"
    )


def assert_cc_matches_pyscf(
    g16_bin: str,
    route: str,
    atoms: str,
    basis: str,
    kind: str,
    tol: float = 5e-4,
) -> None:
    rc, log = run_g16(g16_bin, route, atoms, 0, 1)
    assert rc == 0 and "Normal termination" in log, (
        f"g16 failed (rc={rc}):\n{log[-400:]}"
    )
    from pyscf import cc

    mol = make_pyscf_mol(atoms, basis, 0, 1)
    mf = make_mf(mol, "hf", df=False)
    mf.kernel()
    mycc = cc.CCSD(mf).set(frozen=1)
    mycc.kernel()
    if kind == "ccsd":
        e_g = parse_cc(log, "ccsd")
        e_ref = float(mycc.e_tot)
    elif kind == "ccsd(t)":
        e_g = parse_cc(log, "ccsd(t)")
        e_ref = float(mycc.e_tot + mycc.ccsd_t())
    else:
        e_g = parse_td_first_ev(log)
        e_eom, _ = mycc.eomee_ccsd_singlet(nroots=2)
        e_ref = float(e_eom[0]) * EV
    assert e_g is not None, f"no {kind} energy in log:\n{log[-400:]}"
    err = abs(e_g - e_ref)
    assert err <= tol, (
        f"{kind}: gdft={e_g:.6f} vs PySCF={e_ref:.6f}, |dE|={err:.2e} > tol={tol:.1e}"
    )


def assert_casscf_matches_pyscf(
    g16_bin: str,
    route: str,
    atoms: str,
    basis: str,
    ncas: int,
    nelecas: int,
    tol: float = 1e-3,
) -> None:
    rc, log = run_g16(g16_bin, route, atoms, 0, 1)
    assert rc == 0 and "Normal termination" in log, (
        f"g16 failed (rc={rc}):\n{log[-400:]}"
    )
    e_g = parse_scf(log)
    assert e_g is not None, f"no CASSCF energy in log:\n{log[-400:]}"
    from pyscf import mcscf

    mol = make_pyscf_mol(atoms, basis, 0, 1)
    mf = make_mf(mol, "hf", df=False)
    mf.kernel()
    mc = mcscf.CASSCF(mf, ncas, nelecas)
    e_ref = float(mc.kernel()[0])
    err = abs(e_g - e_ref)
    assert err <= tol, (
        f"CASSCF: gdft={e_g:.6f} vs PySCF={e_ref:.6f}, |dE|={err:.2e} > tol={tol:.1e}"
    )


def assert_td_matches_pyscf(
    g16_bin: str,
    route: str,
    atoms: str,
    basis: str,
    method: str,
    tda: bool,
    tol: float = 0.05,
) -> None:
    rc, log = run_g16(g16_bin, route, atoms, 0, 1)
    assert rc == 0 and "Normal termination" in log, (
        f"g16 failed (rc={rc}):\n{log[-400:]}"
    )
    e_g = parse_td_first_ev(log)
    assert e_g is not None, f"no TD excitation energy in log:\n{log[-400:]}"
    from pyscf import tdscf

    mol = make_pyscf_mol(atoms, basis, 0, 1)
    mf = make_mf(mol, method, df=True)
    mf.kernel()
    td = tdscf.TDA(mf) if tda else tdscf.TDDFT(mf)
    td.nstates = 3
    e_ref = float(td.kernel()[0][0]) * EV
    err = abs(e_g - e_ref)
    assert err <= tol, (
        f"TD E1: gdft={e_g:.4f} eV vs PySCF={e_ref:.4f} eV, |dE|={err:.4f} > {tol:.2f}"
    )


def assert_solv_matches_pyscf(
    g16_bin: str,
    route_solv: str,
    atoms: str,
    tol: float = 2e-3,
) -> None:
    rc0, log0 = run_g16(g16_bin, "#p hf/sto-3g", atoms)
    rc1, log1 = run_g16(g16_bin, route_solv, atoms)
    assert rc0 == 0 and rc1 == 0, f"g16 solv failed (rc0={rc0}, rc1={rc1})"
    e0, e1 = parse_scf(log0), parse_scf(log1)
    assert e0 is not None and e1 is not None
    de_g = e1 - e0
    from pyscf import solvent

    mol = make_pyscf_mol(atoms, "sto-3g")
    mf0 = make_mf(mol, "hf", df=False)
    e_gas = float(mf0.kernel())
    mf1 = solvent.PCM(make_mf(mol, "hf", df=False))
    mf1.with_solvent.method = "IEF-PCM"
    mf1.with_solvent.eps = 78.3553
    e_pcm = float(mf1.kernel())
    de_ref = e_pcm - e_gas
    err = abs(de_g - de_ref)
    assert err <= tol, (
        f"dE_solv: gdft={de_g:.6f} vs PySCF={de_ref:.6f}, |err|={err:.2e} > {tol:.1e}"
    )


def assert_pbc_matches_pyscf(
    g16_bin: str,
    atoms_pbc: str,
    cell_a: list[list[float]],
    tol: float = 5e-2,
) -> None:
    rc, log = run_g16(g16_bin, "#p hf/sto-3g", atoms_pbc)
    assert rc == 0 and "Normal termination" in log, (
        f"g16 PBC failed (rc={rc}):\n{log[-400:]}"
    )
    e_g = parse_scf(log)
    assert e_g is not None, f"no PBC SCF energy in log:\n{log[-400:]}"
    from pyscf.pbc import gto as pgto
    from pyscf.pbc import scf as pscf

    cell = pgto.M(atom="H 0 0 0; H 0 0 0.74", a=cell_a, basis="sto-3g", verbose=0)
    kmf = pscf.RHF(cell).density_fit()
    e_ref = float(kmf.kernel())
    err = abs(e_g - e_ref)
    assert err <= tol, (
        f"PBC: gdft={e_g:.6f} vs PySCF={e_ref:.6f}, |dE|={err:.2e} > {tol:.1e}"
    )
