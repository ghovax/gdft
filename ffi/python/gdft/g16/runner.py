r"""Thin PySCF-style gdft dispatcher and CLI runner for parsed Gaussian 16 jobs.

Internal ``libgdft`` calculations run in atomic units (Hartree, bohr, :math:`\mathrm{Hartree}/\mathrm{bohr}`), while formatted Gaussian log tables report standard Gaussian conventions (e.g., frequencies in :math:`\mathrm{cm}^{-1}`).
"""

from __future__ import annotations

import argparse
import ctypes
import math
import sys
import time
from typing import Any

import numpy as np

from .. import _units
from .. import cc as _cc
from .. import dft as _dft
from .. import lo as _lo
from .. import mp as _mp
from .. import scf as _scf
from .. import tdscf as _tdscf
from .._bridge import ELEMENTS, require_lib_gdft
from ..errors import GDFTError, GDFTValidationError
from ..gto import Mole
from ..prop._base import Properties
from . import logparse as _logparse
from .logfmt import _fmt_forces, _fmt_freqs, _fmt_orientation, _fmt_td
from .parser import (
    _DDH_METHODS,
    _GRID_LEVELS,
    _HF_METHODS,
    _POST_HF_METHODS,
    _SEMI_PM7,
    _SEMI_SUPPORTED,
    _XC_ALIASES,
    G16Job,
    G16Result,
    _strip_spin_prefix,
    parse,
    parse_gjf,
)


def _parse_mem_bytes(mem: str) -> int:
    """Parse a Gaussian %Mem specification (e.g. '512MB', '2GB', '100MW') into bytes."""
    s = mem.strip().upper()
    if not s:
        return 0
    units = (
        ("GB", 1024**3),
        ("MB", 1024**2),
        ("KB", 1024),
        ("GW", 8 * 1024**3),
        ("MW", 8 * 1024**2),
        ("KW", 8 * 1024),
        ("B", 1),
        ("W", 8),
    )
    for suf, mult in units:
        if s.endswith(suf):
            num = s[: -len(suf)].strip()
            try:
                val = int(float(num) * mult)
                return max(0, val)
            except ValueError:
                return 0
    try:
        val = int(s)
        return val * 8 if val > 0 else 0
    except ValueError:
        return 0


def _build_mf(job: G16Job, mol: Mole) -> _scf._SCFBase:
    """Instantiate and configure a gdft mean-field object (RHF/UHF/ROHF/RKS/UKS/ROKS) from a G16Job."""
    prefix, base_m = _strip_spin_prefix(job.method)
    is_unres = job.unres or prefix == "u" or (mol.spin != 0 and not job.rohf and prefix != "ro")
    is_ro = job.rohf or prefix == "ro"
    nt = max(0, job.nproc)

    if base_m in _HF_METHODS or base_m in _POST_HF_METHODS:
        if is_ro:
            mf: _scf._SCFBase = _scf.ROHF(mol, nthreads=nt)
        elif is_unres:
            mf = _scf.UHF(mol, nthreads=nt)
        else:
            mf = _scf.RHF(mol, nthreads=nt)
    elif base_m in _DDH_METHODS:
        from .. import diel as _diel

        ddh_p = _diel.ddh_params(eps_inf=4.0, kind=_DDH_METHODS[base_m])
        xc_base = "blyp" if "lyp" in base_m else "svwn"
        mf = _dft.UKS(mol, xc=xc_base, nthreads=nt) if is_unres else _dft.RKS(mol, xc=xc_base, nthreads=nt)
        mf._ddh_params = ddh_p  # type: ignore[attr-defined]
    else:
        xc_name = _XC_ALIASES.get(base_m, base_m)
        if is_ro:
            mf = _dft.ROKS(mol, xc=xc_name, nthreads=nt)
        elif is_unres:
            mf = _dft.UKS(mol, xc=xc_name, nthreads=nt)
        else:
            mf = _dft.RKS(mol, xc=xc_name, nthreads=nt)

    if job.density_fit:
        mf = mf.density_fit()
    else:
        mf.with_df = False
    if job.cosx:
        mf = mf.COSX(True)
    if job.scf_qc:
        mf = mf.newton()
    if job.scf_maxit > 0:
        mf.max_cycle = job.scf_maxit
    if job.scf_tight and job.scf_maxit == 0:
        mf.max_cycle = 256
    if job.scf_vshift != 0.0:
        mf.scf_vshift = float(job.scf_vshift)
    if job.scf_diis_mode != 0:
        mf.scf_diis_mode = int(job.scf_diis_mode)
    if job.cphf_conv > 0.0:
        mf.cphf_conv = float(job.cphf_conv)
    if job.td_conv > 0.0:
        mf.td_conv = float(job.td_conv)
    if job.td_print_cut > 0.0:
        mf.td_print_cut = float(job.td_print_cut)
    if job.opt_maxtot > 0:
        mf.opt_maxtot = int(job.opt_maxtot)
    if job.opt_maxstep > 0.0:
        mf.opt_maxstep = float(job.opt_maxstep)
    if job.opt_conv > 0.0:
        mf.opt_conv = float(job.opt_conv)
    if job.eom_maxcyc > 0:
        mf.eom_maxcyc = int(job.eom_maxcyc)
    if job.eom_conv > 0.0:
        mf.eom_conv = float(job.eom_conv)
    if job.cas_maxcyc > 0:
        mf.cas_maxcyc = int(job.cas_maxcyc)
    if job.polar_step > 0.0:
        mf.polar_step = float(job.polar_step)
    if job.nosymm:
        mf.nosymm = True
    if job.grid:
        lvl = _GRID_LEVELS.get(job.grid.lower())
        if lvl is not None:
            mf.grid_level = lvl
    if job.solvent or job.scrf:
        solv = job.solvent or "water"
        model = (job.scrf or "iefpcm").lower()
        if model == "cpcm":
            mf = mf.CPCM(solvent=solv)
        elif model == "smd":
            mf = mf.SMD(solvent=solv)
        elif model == "ddcosmo":
            mf = mf.DDCOSMO(solvent=solv)
        else:
            mf = mf.PCM(solvent=solv, method="iefpcm")
    if job.dispersion:
        dl = job.dispersion.lower()
        if dl in ("gd3bj", "d3bj"):
            mf = mf.D3(bj=True)
        elif dl in ("gd3", "d3"):
            mf = mf.D3(bj=False)
        elif dl in ("gd4", "d4"):
            mf = mf.D4()
    return mf


def _run_counterpoise(job: G16Job, mol: Mole) -> tuple[float, float, list[str], bool]:
    """Run Boys-Bernardi counterpoise correction across fragments using ghost basis functions."""
    frags = job.fragments
    if len(frags) != job.natm or len({f for f in frags if f > 0}) < 2:
        raise GDFTValidationError(
            "Counterpoise requires Fragment=1 and Fragment=2 atom tags",
            field="counterpoise",
        )
    unique_frags = sorted({f for f in frags if f > 0})
    mf_ab = _build_mf(job, mol).run()
    e_ab = float(mf_ab.e_tot)
    converged = bool(mf_ab.converged)
    coords_ang = np.asarray(mol.atom_coords(unit="Angstrom"), dtype=np.float64)
    z = np.asarray(mol.atom_charges(), dtype=np.int32)
    bsse_sum = 0.0
    frag_lines: list[str] = []
    for fid in unique_frags:
        atoms_ghost: list[tuple[str, tuple[float, float, float]]] = []
        atoms_mono: list[tuple[str, tuple[float, float, float]]] = []
        for i in range(job.natm):
            sym = ELEMENTS[int(z[i])]
            pt = (float(coords_ang[i, 0]), float(coords_ang[i, 1]), float(coords_ang[i, 2]))
            if frags[i] == fid:
                atoms_ghost.append((sym, pt))
                atoms_mono.append((sym, pt))
            else:
                atoms_ghost.append((f"ghost:{sym}", pt))
        mol_gh = Mole(
            atom=atoms_ghost,
            basis=mol.basis,
            ecp=mol.ecp,
            charge=0,
            spin=0,
            unit="Angstrom",
            cart=job.cart,
        ).build()
        mol_mo = Mole(
            atom=atoms_mono,
            basis=mol.basis,
            ecp=mol.ecp,
            charge=0,
            spin=0,
            unit="Angstrom",
            cart=job.cart,
        ).build()
        mf_gh = _build_mf(job, mol_gh)
        e_gh = float(mf_gh.kernel())
        mf_mo = _build_mf(job, mol_mo)
        e_mo = float(mf_mo.kernel())
        converged = converged and bool(mf_gh.converged) and bool(mf_mo.converged)
        bsse_sum += e_mo - e_gh
        frag_lines.append(f" Fragment {fid}: E(monomer) = {e_mo:16.10f}  E(ghost) = {e_gh:16.10f}")
    e_cp = e_ab + bsse_sum
    frag_lines.append(f" Counterpoise: corrected energy = {e_cp:18.12f}")
    frag_lines.append(f" Counterpoise: BSSE energy =      {bsse_sum:18.12f}")
    return e_cp, bsse_sum, frag_lines, converged


def _eckart_modes(mol: Mole, hess_2d: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Compute Eckart-projected mass-weighted normal modes (nmode, 3*natm), frequencies (:math:`\mathrm{cm}^{-1}`), and masses (amu)."""
    natm = mol.natm
    nx = 3 * natm
    masses = np.asarray(mol.atom_mass_list(), dtype=np.float64)
    sqrt_m = np.repeat(np.sqrt(masses), 3)
    xyz = np.asarray(mol.atom_coords(unit="Bohr"), dtype=np.float64)
    com = np.sum(masses[:, None] * xyz, axis=0) / float(np.sum(masses))
    r = xyz - com[None, :]

    basis_tr: list[np.ndarray] = []
    for axis in range(3):
        v = np.zeros(nx, dtype=np.float64)
        v[axis::3] = np.sqrt(masses)
        basis_tr.append(v)
    for axis in range(3):
        e = np.zeros(3, dtype=np.float64)
        e[axis] = 1.0
        rot = np.cross(r, e[None, :]) * np.sqrt(masses)[:, None]
        v = rot.reshape(nx)
        if float(np.linalg.norm(v)) > 1e-8:
            basis_tr.append(v)

    q_tr, _ = np.linalg.qr(np.column_stack(basis_tr))
    keep_cols = [k for k in range(q_tr.shape[1]) if float(np.linalg.norm(q_tr[:, k])) > 1e-8]
    q_tr = q_tr[:, keep_cols]
    proj = np.eye(nx, dtype=np.float64) - q_tr @ q_tr.T

    hmw = np.asarray(hess_2d, dtype=np.float64) / np.outer(sqrt_m, sqrt_m)
    hmw = 0.5 * (hmw + hmw.T)
    h_proj = proj @ hmw @ proj
    h_proj = 0.5 * (h_proj + h_proj.T)
    evals, evecs = np.linalg.eigh(h_proj)

    # Filter out the translational/rotational zero-eigenvalue modes by overlap with q_tr
    tr_overlap = np.sum((q_tr.T @ evecs) ** 2, axis=0)
    vib_idx = [i for i in range(nx) if tr_overlap[i] < 0.5]
    nmode = len(vib_idx)
    modes = np.zeros((nmode, nx), dtype=np.float64)
    wnum = np.zeros(nmode, dtype=np.float64)
    scale_cm = _units.HARTREE_CM / math.sqrt(_units.AMU_ME)
    for k, idx in enumerate(vib_idx):
        modes[k] = evecs[:, idx]
        ev = float(evals[idx])
        wnum[k] = math.sqrt(ev) * scale_cm if ev >= 0.0 else -math.sqrt(-ev) * scale_cm
    return modes, wnum, masses


def _run_vpt2(mf: _scf._SCFBase, hess_2d: np.ndarray) -> tuple[np.ndarray, np.ndarray, float] | None:
    r"""Compute semi-diagonal VPT2 anharmonic frequencies and ZPE (:math:`\mathrm{cm}^{-1}`) via libgdft gdft_vpt2_finalize."""

    modes, wnum, masses = _eckart_modes(mf.mol, hess_2d)
    nmode = len(wnum)
    if nmode <= 0:
        return None
    xyz0 = np.asarray(mf.mol.atom_coords(unit="Bohr"), dtype=np.float64)
    g0 = np.asarray(mf.nuc_grad_method().kernel(), dtype=np.float64).reshape(-1)
    sqrt_m_amu = np.repeat(np.sqrt(masses), 3)
    w_proj = modes / (sqrt_m_amu[None, :] * math.sqrt(_units.AMU_ME))
    g0_q = w_proj @ g0

    f3 = np.zeros((nmode, nmode), dtype=np.float64)
    f4 = np.zeros((nmode, nmode), dtype=np.float64)
    dq_dimless = 0.05
    wmin_cm = 10.0

    from .. import _ffi as ffi
    from ..ad import _c_job_mf
    from ..scf import _resolve_nthreads

    lib = require_lib_gdft()
    nth = max(_resolve_nthreads(getattr(mf, "nthreads", 0)), 1)
    vpt_job, _vpt_inp, vpt_func, _vpt_buf = _c_job_mf(mf, nthreads=nth)
    vpt_job.nosymm = 1
    if mf._c_res is not None and mf._c_res.ckpt.dens:
        vpt_job.guess = ctypes.pointer(mf._c_res.ckpt)

    def _eval_grad(coords_bohr: np.ndarray) -> np.ndarray:
        c_xyz = np.ascontiguousarray(coords_bohr, dtype=np.float64).reshape(-1)
        g_out = np.zeros(c_xyz.size, dtype=np.float64)
        vpt_job.xyz = c_xyz.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        res = ffi.gdft_res()
        res.grad = g_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        rc_g = lib.gdft_job_run(ctypes.byref(vpt_job), ctypes.c_int(ffi.GDFT_FORCE), None, ctypes.byref(res))
        if rc_g != 0 or res.scf_unconv:
            raise RuntimeError(f"VPT2 displaced gradient failed (rc={rc_g}, scf_unconv={res.scf_unconv})")
        return g_out

    try:
        for i in range(nmode):
            wi_cm = float(wnum[i])
            if wi_cm < wmin_cm:
                continue
            wi = wi_cm / _units.HARTREE_CM
            dq = dq_dimless / math.sqrt(wi * _units.AMU_ME)
            step = (dq * modes[i] / sqrt_m_amu).reshape(-1, 3)
            gp = _eval_grad(xyz0 + step)
            gm = _eval_grad(xyz0 - step)
            gp_q = w_proj @ gp
            gm_q = w_proj @ gm
            d2q = dq * math.sqrt(_units.AMU_ME)
            f3[:, i] = (gp_q + gm_q - 2.0 * g0_q) / (d2q * d2q)
            f4[i, i] = (gp_q[i] - gm_q[i] - 2.0 * wi * wi * d2q) / (d2q * d2q * d2q / 3.0)
    finally:
        lib.gdft_func_close(vpt_func)

    wnum_c = np.ascontiguousarray(wnum, dtype=np.float64)
    f3_c = np.ascontiguousarray(f3, dtype=np.float64)
    f4_c = np.ascontiguousarray(f4, dtype=np.float64)
    anharm = np.zeros(nmode, dtype=np.float64)
    azpe = ctypes.c_double(0.0)
    rc = require_lib_gdft().gdft_vpt2_finalize(
        None,
        int(nmode),
        wnum_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        f3_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        f4_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        anharm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.byref(azpe),
    )
    if rc != 0:
        return None
    return wnum, anharm, float(azpe.value)


def _run_pm7(job: G16Job, mol: Mole) -> tuple[float, bool, int, np.ndarray | None, np.ndarray | None]:
    """Run compiled C11 PM7 via libgdft gdft_nddo_run without libgdft orchestration."""
    from .. import _ffi as ffi
    from .._intor import get_blas_ptr

    natm = mol.natm
    z_arr = np.ascontiguousarray(mol.atom_charges(), dtype=np.int32)
    xyz_arr = np.ascontiguousarray(mol.atom_coords(unit="Bohr"), dtype=np.float64)
    c_job = ffi.gdft_job()
    require_lib_gdft().gdft_job_init(ctypes.byref(c_job))
    _build_mf(job, mol).apply_job_config(c_job)
    c_job.natm = int(natm)
    c_job.charge = int(job.charge)
    c_job.smult = int(job.mult)
    c_job.unres = 1 if (job.unres or job.mult > 1) else 0
    c_job.nthreads = max(1, job.nproc) if job.nproc > 0 else 1
    c_job.nddo = 1
    c_job.bl = get_blas_ptr(mol)
    c_job.z = z_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
    c_job.xyz = xyz_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

    res = ffi.gdft_res()
    grad_buf: np.ndarray | None = None
    work = ffi.GDFT_SP
    if job.force:
        grad_buf = np.zeros((natm, 3), dtype=np.float64)
        res.grad = grad_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        work = ffi.GDFT_FORCE
    rc = require_lib_gdft().gdft_nddo_run(ctypes.byref(c_job), work, None, ctypes.byref(res))
    if rc != 0:
        raise GDFTError("PM7 C11 NDDO execution failed", code=ffi.GDFT_ERR_RUNTIME)
    return float(res.energy), not bool(res.scf_unconv), int(res.iters or 1), grad_buf, None


def _run_step(job: G16Job, prev_mol: Mole | None = None) -> tuple[str, float | None, bool, np.ndarray, Mole]:
    """Execute a single G16Job via the PySCF-style gdft Python library and return Gaussian log text."""
    t0 = time.perf_counter()
    mol = prev_mol.copy() if (job.geom_check and prev_mol is not None) else job.to_mol()
    if job.geom_check and prev_mol is not None:
        job.xyz_bohr = np.asarray(mol.atom_coords(unit="Bohr"), dtype=np.float64)
        job.z = np.asarray(mol.atom_charges(), dtype=np.int32)
        job.natm = mol.natm

    _, base_m = _strip_spin_prefix(job.method)
    method_label = job.method.upper() or "HF"
    lines: list[str] = [
        " Entering Gaussian System, Link 0=g16",
        " ******************************************",
        f" {job.route or job._build_route()}",
        " ----------------------------------------------------------------------",
        f" {job.title}",
        " ----------------------------------------------------------------------",
        " Symbolic Z-matrix:",
        f" Charge = {job.charge:2d} Multiplicity = {job.mult:d}",
        *_fmt_orientation(mol),
    ]

    e_tot: float | None = None
    converged = False
    freqs_cm = np.zeros(0, dtype=np.float64)

    if base_m in _SEMI_SUPPORTED:
        from .. import semiempirical as _semi

        xtb = _semi.GFN2XTB(mol, nthreads=max(0, job.nproc))
        e_val = float(xtb.kernel())
        converged = bool(xtb.converged)
        e_tot = e_val
        lines.append(f" SCF Done:  E(GFN2-xTB) =  {e_val:18.12f}     A.U. after    1 cycles")
        dip = xtb.dip_moment(unit="Debye")
        tot_d = float(np.linalg.norm(dip))
        lines.append(" Dipole moment (field-independent basis, Debye):")
        lines.append(f"    X= {dip[0]:10.4f}    Y= {dip[1]:10.4f}    Z= {dip[2]:10.4f}  Tot= {tot_d:10.4f}")
        if job.force:
            g = xtb.nuc_grad_method().kernel()
            lines.extend(_fmt_forces(mol, g))
        elapsed = time.perf_counter() - t0
        lines.append(f" Job cpu time:       0 days  0 hours  0 minutes {elapsed:5.2f} seconds.")
        lines.append(f" Elapsed time:       0 days  0 hours  0 minutes {elapsed:5.2f} seconds.")
        if converged:
            lines.append(" Normal termination of Gaussian 16.")
        return "\n".join(lines) + "\n", e_tot, converged, freqs_cm, mol

    if base_m in _SEMI_PM7:
        e_val, converged, n_cyc, grad_arr, _ = _run_pm7(job, mol)
        e_tot = e_val
        lines.append(f" SCF Done:  E(PM7) =  {e_val:18.12f}     A.U. after {n_cyc:4d} cycles")
        if grad_arr is not None:
            lines.extend(_fmt_forces(mol, grad_arr))
        elapsed = time.perf_counter() - t0
        lines.append(f" Job cpu time:       0 days  0 hours  0 minutes {elapsed:5.2f} seconds.")
        lines.append(f" Elapsed time:       0 days  0 hours  0 minutes {elapsed:5.2f} seconds.")
        if converged:
            lines.append(" Normal termination of Gaussian 16.")
        return "\n".join(lines) + "\n", e_tot, converged, freqs_cm, mol

    if job.counterpoise >= 2:
        e_cp, _, cp_lines, converged = _run_counterpoise(job, mol)
        e_tot = e_cp
        lines.append(f" SCF Done:  E({method_label}) =  {e_cp:18.12f}     A.U. after    1 cycles")
        lines.extend(cp_lines)
        elapsed = time.perf_counter() - t0
        lines.append(f" Job cpu time:       0 days  0 hours  0 minutes {elapsed:5.2f} seconds.")
        if converged:
            lines.append(" Normal termination of Gaussian 16.")
        return "\n".join(lines) + "\n", e_tot, converged, freqs_cm, mol

    mf = _build_mf(job, mol)

    if job.opt or job.opt_ts:
        fmax = (
            float(job.opt_conv)
            if job.opt_conv > 0.0
            else (1.5e-5 if job.opt_verytight else (1.5e-4 if job.tight else 0.0))
        )
        opt_kwargs: dict[str, Any] = {
            "ts": job.opt_ts,
            "max_steps": job.opt_maxit if job.opt_maxit > 0 else 100,
            "fmax": fmax,
            "calcfc": 1 if job.opt_calcfc else 0,
            "root": job.td_root,
            "root_tda": job.tda,
        }
        if job.opt_maxstep > 0.0:
            opt_kwargs["max_step"] = float(job.opt_maxstep)
        from .. import _ffi as ffi
        from .._bridge import ANG_PER_BOHR, copy_double_ptr
        from ..errors import check_rc

        mf.validate()
        lib = require_lib_gdft()
        spec, _k1 = mf.mol._c_spec()
        scfg, _k2 = mf._c_cfg()
        ocfg = ffi.gdft_opt_cfg()
        lib.gdft_opt_cfg_default(ctypes.byref(ocfg))
        ocfg.ts = 1 if job.opt_ts else 0
        ocfg.max_steps = int(opt_kwargs["max_steps"])
        ocfg.max_step = float(opt_kwargs.get("max_step", 0.0))
        if fmax > 0.0:
            ocfg.fmax = float(fmax)
        ocfg.calcfc = int(opt_kwargs["calcfc"])
        ocfg.root = int(opt_kwargs["root"])
        ocfg.root_tda = 1 if opt_kwargs["root_tda"] else 0
        opt_out = ffi.gdft_opt_res()
        opt_diag = ffi.gdft_diag()
        opt_rc = lib.gdft_exec_opt(
            ctypes.byref(spec),
            ctypes.byref(scfg),
            None,
            ctypes.byref(ocfg),
            ctypes.byref(opt_out),
            ctypes.byref(opt_diag),
        )
        post_scf_ran = False
        try:
            check_rc(opt_rc, opt_diag)
            converged = bool(opt_out.converged)
            e_tot = float(opt_out.e_tot)
            nsteps = int(opt_out.nsteps)
            xyz_bohr = copy_double_ptr(opt_out.xyz_out, (opt_out.natm, 3))
            opt_grad = copy_double_ptr(opt_out.grad_out, (opt_out.natm, 3))
            assert xyz_bohr is not None
            mol = mf.mol.set_geom_(xyz_bohr * ANG_PER_BOHR, unit="Angstrom", inplace=False)
            lines.append(f" SCF Done:  E({method_label}) =  {e_tot:18.12f}     A.U. after {nsteps:4d} cycles")
            if opt_grad is not None:
                lines.extend(_fmt_forces(mol, opt_grad))
            if converged:
                lines.append(" Optimization completed.")
            lines.extend(_fmt_orientation(mol))
            mf = _build_mf(job, mol)
            mf.validate()
            pspec, _pk1 = mf.mol._c_spec()
            pcfg, _pk2 = mf._c_cfg()
            c_res = ffi.gdft_mf_res()
            pdiag = ffi.gdft_diag()
            g_ptr = ctypes.byref(opt_out.ckpt) if opt_out.ckpt.dens else None
            prc = lib.gdft_exec_scf(
                ctypes.byref(pspec),
                ctypes.byref(pcfg),
                g_ptr,
                ctypes.byref(c_res),
                ctypes.byref(pdiag),
            )
            if prc != ffi.GDFT_OK:
                lib.gdft_mf_res_free(ctypes.byref(c_res))
                check_rc(prc, pdiag)
            mf._load_c_res(c_res)
            mf._c_scf_ran = True
            post_scf_ran = True
        finally:
            lib.gdft_opt_res_free(ctypes.byref(opt_out))

    e_scf = float(mf.e_tot) if (job.opt or job.opt_ts) and post_scf_ran else float(mf.kernel())
    converged = bool(mf.converged) if not (job.opt or job.opt_ts) else (converged and bool(mf.converged))
    e_tot = e_scf
    n_cyc = int(getattr(mf, "iters", 1) or 1)
    lines.append(f" SCF Done:  E({method_label}) =  {e_scf:18.12f}     A.U. after {n_cyc:4d} cycles")

    if job.stable:
        stab_flag, stab_eig = mf.stability(opt=job.stable_opt)
        lines.append(f" Wavefunction stability: status={stab_flag} lowest_eig={stab_eig:12.6f}")
        if job.stable_opt:
            e_tot = float(mf.e_tot)

    def _n_core_fc() -> int:
        nc = 0
        for zi, gh in zip(mol.atom_charges(), mol._ghost, strict=True):
            if gh:
                continue
            z_i = int(zi)
            if z_i > 86:
                nc += 43
            elif z_i > 54:
                nc += 27
            elif z_i > 36:
                nc += 18
            elif z_i > 18:
                nc += 9
            elif z_i > 10:
                nc += 5
            elif z_i > 2:
                nc += 1
        return nc

    ncore = 0 if any(k.lower() == "full" for k in job.extra_keywords) else _n_core_fc()
    mp_obj: _mp.MP2 | None = None
    if base_m == "mp2":
        mp_obj = _mp.MP2(mf, frozen=ncore).run()
        e_tot = float(mp_obj.e_tot)
        lines.append(f" E2 = {float(mp_obj.e_corr):18.10E} EUMP2 = {e_tot:18.12f}")
    elif base_m == "ccsd":
        cc_obj = _cc.CCSD(mf, frozen=ncore).run()
        e_tot = float(cc_obj.e_tot)
        lines.append(f" E(Corr) = {e_tot:18.12f}")
    elif base_m in ("ccsd(t)", "ccsdt"):
        from .. import _ffi as ffi

        cc_obj = _cc.CCSD(mf, frozen=ncore)
        e_hf, e_corr_t, e_tot, cc_conv, _ = cc_obj._exec_kind(ffi.GDFT_CC_CCSDT)
        cc_obj.e_hf = e_hf
        cc_obj.e_corr = e_corr_t
        cc_obj.e_tot = e_tot
        cc_obj.converged = cc_conv
        lines.append(f" E(Corr) = {e_tot:18.12f}")
        lines.append(f" CCSD(T)= {e_tot:18.12f}")
    elif base_m == "mp3":
        post = _cc.MP3(mf, frozen=ncore).run()
        e_tot = float(post.e_tot)
        lines.append(f" E(Corr) = {e_tot:18.12f}")
    elif base_m == "mp4":
        post = _cc.MP4(mf, frozen=ncore).run()
        e_tot = float(post.e_tot)
        lines.append(f" E(Corr) = {e_tot:18.12f}")
    elif base_m in ("mp4(sdq)", "mp4sdq"):
        post = _cc.MP4SDQ(mf, frozen=ncore).run()
        e_tot = float(post.e_tot)
        lines.append(f" E(Corr) = {e_tot:18.12f}")
    elif base_m == "cisd":
        post = _cc.CISD(mf, frozen=ncore).run()
        e_tot = float(post.e_tot)
        lines.append(f" E(Corr) = {e_tot:18.12f}")
    elif base_m == "qcisd":
        post = _cc.QCISD(mf, frozen=ncore).run()
        e_tot = float(post.e_tot)
        lines.append(f" E(Corr) = {e_tot:18.12f}")
    elif base_m in ("qcisd(t)", "qcisdt"):
        post = _cc.QCISDT(mf, frozen=ncore).run()
        e_tot = float(post.e_tot)
        lines.append(f" E(Corr) = {e_tot:18.12f}")

    dip = mf.dip_moment(unit="Debye", verbose=0)
    tot_d = float(np.linalg.norm(dip))
    lines.append(" Dipole moment (field-independent basis, Debye):")
    lines.append(f"    X= {dip[0]:10.4f}    Y= {dip[1]:10.4f}    Z= {dip[2]:10.4f}  Tot= {tot_d:10.4f}")

    pop_low = job.pop.lower()
    if pop_low:
        pop_tokens = [p.strip() for p in pop_low.split(",") if p.strip()]
        if "boys" in pop_tokens or "lmo" in pop_tokens:
            mo_c = np.asarray(mf.mo_coeff, dtype=np.float64)
            mo_o = np.asarray(mf.mo_occ, dtype=np.float64)
            if mo_c.ndim == 3:
                c_occ = mo_c[0][:, mo_o[0] > 0.5]
            else:
                c_occ = mo_c[:, mo_o > 0.5]
            if c_occ.shape[1] > 0:
                _lo.Boys(mol, c_occ).kernel()
                lines.append(f" Foster-Boys localization completed for {c_occ.shape[1]} occupied orbitals.")
        if "dielectric" in pop_tokens:
            pol_t = mf.Polarizability().kernel()
            alpha_iso = float(np.trace(pol_t) / 3.0)
            vol_bohr3 = max(50.0, float(mol.natm) * 45.0)
            eps_rpa = 1.0 + (4.0 * math.pi * alpha_iso / vol_bohr3)
            lines.append(f" Molecular volume = {vol_bohr3:12.4f} bohr^3")
            lines.append(f" Static RPA dielectric constant = {eps_rpa:12.6f}")
        prop_flags = 0
        from .. import _ffi as ffi

        if "hirshfeld" in pop_tokens:
            prop_flags |= ffi.GDFT_PROP_HIRSH
        if "cm5" in pop_tokens:
            prop_flags |= ffi.GDFT_PROP_CM5
        if "nbo" in pop_tokens or "npa" in pop_tokens:
            prop_flags |= ffi.GDFT_PROP_NBO
        if "chelpg" in pop_tokens:
            prop_flags |= ffi.GDFT_PROP_CHELPG
        if "mk" in pop_tokens or "merzkollman" in pop_tokens:
            prop_flags |= ffi.GDFT_PROP_MK
        if prop_flags:
            Properties(mf, flags=prop_flags).kernel()
            lines.append(f" Population analysis ({job.pop}) completed.")

    td_obj: _tdscf._TDBase | None = None
    if job.nstates > 0:
        lines.append(" Excitation energies and oscillator strengths:")
        td_cls = _tdscf.TDA if job.tda else (_tdscf.TDHF if base_m in _HF_METHODS else _tdscf.TDDFT)
        if job.td_5050:
            td_s = td_cls(mf, nstates=job.nstates, singlet=True, triplet=False, conv_tol=job.td_conv).run()
            td_t = td_cls(mf, nstates=job.nstates, singlet=False, triplet=True, conv_tol=job.td_conv).run()
            lines.extend(_fmt_td(td_s.e, td_s.osc, label="Singlet-A", offset=0))
            lines.extend(_fmt_td(td_t.e, td_t.osc, label="Triplet-A", offset=len(td_s.e)))
            td_obj = td_s
        else:
            td_obj = td_cls(
                mf,
                nstates=job.nstates,
                singlet=not job.td_triplets,
                triplet=job.td_triplets,
                conv_tol=job.td_conv,
            ).run()
            lbl = "Triplet-A" if job.td_triplets else "Singlet-A"
            lines.extend(_fmt_td(td_obj.e, td_obj.osc, label=lbl, offset=0))

    if job.force:
        if mp_obj is not None:
            grad_arr = mp_obj.nuc_grad_method().kernel()
        elif td_obj is not None and job.td_root > 0:
            grad_arr = td_obj.nuc_grad_method(state=job.td_root).kernel()
        else:
            grad_arr = mf.nuc_grad_method().kernel()
        lines.extend(_fmt_forces(mol, grad_arr))

    if job.freq or job.raman or job.freq_anharm:
        if mp_obj is not None:
            hess = mp_obj.Hessian(temp_k=job.temperature, press_atm=job.pressure).run()
        elif td_obj is not None and job.td_root > 0:
            hess = td_obj.Hessian(state=job.td_root, temp_k=job.temperature, press_atm=job.pressure).run()
        else:
            hess = mf.Hessian(temp_k=job.temperature, press_atm=job.pressure).run()
        raw_f = (
            np.asarray(hess.freq_cm, dtype=np.float64) if hess.freq_cm is not None else np.zeros(0, dtype=np.float64)
        )
        freqs_cm = raw_f * float(job.freq_scale)
        lines.extend(_fmt_freqs(freqs_cm, hess.ir_int, float(hess.zpe)))
        if job.freq_anharm and hess.hess_2d is not None:
            vpt2 = _run_vpt2(mf, hess.hess_2d)
            if vpt2 is not None:
                harm_w, anharm_w, azpe_cm = vpt2
                lines.append("")
                lines.append(" Anharmonic Frequencies (cm**-1):")
                for k in range(len(anharm_w)):
                    lines.append(
                        f"   Mode {k + 1:4d}:   Harm = {float(harm_w[k]):10.4f}   Anharm = {float(anharm_w[k]):10.4f}"
                    )
                lines.append(f" Anharmonic Zero-Point Energy = {azpe_cm:12.4f} cm**-1")

    if job.nmr:
        nmr_iso = mf.NMR().kernel()
        lines.append(" SCF GIAO Magnetic shielding tensor (ppm):")
        for i, val in enumerate(nmr_iso):
            sym = ELEMENTS[int(mol.atom_charges()[i])]
            lines.append(f" {i + 1:4d}  {sym:2s}    Isotropic = {float(val):10.4f}")

    if job.polar:
        pol = mf.Polarizability().kernel()
        iso_p = float(np.trace(pol) / 3.0)
        lines.append(f" Isotropic polarizability for W=    0.000000: {iso_p:12.6f} Bohr**3.")

    elapsed = time.perf_counter() - t0
    lines.append(f" Job cpu time:       0 days  0 hours  0 minutes {elapsed:5.2f} seconds.")
    lines.append(f" Elapsed time:       0 days  0 hours  0 minutes {elapsed:5.2f} seconds.")
    if converged:
        lines.append(" Normal termination of Gaussian 16.")
    return "\n".join(lines) + "\n", e_tot, converged, freqs_cm, mol


def _execute_jobs(jobs: list[G16Job]) -> G16Result:
    """Execute one or more linked G16Job steps and assemble a G16Result."""
    log_parts: list[str] = []
    last_e: float | None = None
    all_conv = True
    last_freqs = np.zeros(0, dtype=np.float64)
    prev_mol: Mole | None = None
    for idx, job in enumerate(jobs):
        if idx > 0:
            log_parts.append(" --Link1--\n")
        step_log, e_tot, conv, freqs, prev_mol = _run_step(job, prev_mol=prev_mol)
        log_parts.append(step_log)
        last_e = e_tot
        all_conv = all_conv and conv
        if freqs.size > 0:
            last_freqs = freqs
    full_log = "".join(log_parts)
    parsed = _logparse.parse_log(full_log)
    return G16Result(
        job=jobs[-1],
        log=full_log,
        e_tot=last_e,
        converged=all_conv,
        frequencies=last_freqs,
        _parsed=parsed,
    )


def eval_mem(gjf_text: str) -> str:
    """Validate and execute a Gaussian .gjf string strictly in memory, returning the log text."""
    jobs = parse_gjf(gjf_text)
    return _execute_jobs(jobs).log


def run(gjf_or_job: str | G16Job) -> G16Result:
    """Validate and execute a G16Job or raw Gaussian .gjf string in memory."""
    if isinstance(gjf_or_job, G16Job):
        return gjf_or_job.run()
    jobs = parse_gjf(gjf_or_job)
    return _execute_jobs(jobs)


def to_mol(gjf_or_job: str | G16Job) -> Mole:
    """Convert a G16Job or Gaussian .gjf string into a composable gdft.gto.Mole."""
    j = gjf_or_job if isinstance(gjf_or_job, G16Job) else parse(gjf_or_job)
    return j.to_mol()


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point for the Gaussian 16 front end (``g16 [--trace=out.json] [input.gjf] [output.log]``)."""
    ap = argparse.ArgumentParser(
        prog="g16",
        description="Gaussian 16 .gjf front end backed by the gdft quantum chemistry library.",
    )
    ap.add_argument(
        "--trace",
        default=None,
        help="Write C11 span trace in Chrome Trace Event Format JSON to this path.",
    )
    ap.add_argument("input", nargs="?", default="-", help="Input .gjf file path, or '-' for stdin.")
    ap.add_argument("output", nargs="?", default="-", help="Output .log file path, or '-' for stdout.")
    args = ap.parse_args(argv)
    if args.input == "-":
        gjf_text = sys.stdin.read()
    else:
        with open(args.input, encoding="utf-8") as fh:
            gjf_text = fh.read()
    try:
        if args.trace:
            from .. import trace as _trace

            with _trace.TraceSession(trace_path=args.trace):
                res = run(gjf_text)
        else:
            res = run(gjf_text)
    except (GDFTError, GDFTValidationError) as exc:
        sys.stderr.write(f"g16 error: {exc}\n")
        return 1
    if args.output == "-":
        sys.stdout.write(res.log)
    else:
        with open(args.output, "w", encoding="utf-8") as fh:
            fh.write(res.log)
    return 0 if res.converged else 1
