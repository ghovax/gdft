"""Python FFI calculation suite automatically propagated across all registered molecules."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import gdft
import numpy as np

from .molecules import MoleculeSpec


@dataclass(frozen=True)
class CalcSpec:
    """Specification for a Python FFI calculation type."""

    name: str
    category: str
    fn: Callable[[Any, MoleculeSpec], dict[str, Any]]
    tags: frozenset[str] = frozenset()
    applies: Callable[[MoleculeSpec], bool] | None = None
    default_timeout: float | None = None
    cost_rank: int = 50
    description: str = ""

    def matches(self, mol: MoleculeSpec) -> bool:
        return True if self.applies is None else bool(self.applies(mol))


CALCULATIONS: list[CalcSpec] = []


def register_calc(
    name: str,
    *,
    category: str,
    tags: Sequence[str] = (),
    applies: Callable[[MoleculeSpec], bool] | None = None,
    default_timeout: float | None = None,
    cost_rank: int = 50,
    description: str = "",
) -> Callable[
    [Callable[[Any, MoleculeSpec], dict[str, Any]]],
    Callable[[Any, MoleculeSpec], dict[str, Any]],
]:
    """Register a calculation so it propagates automatically to all molecules."""
    if any(c.name == name for c in CALCULATIONS):
        raise ValueError(f"Duplicate calculation registration: {name}")

    def _wrap(
        fn: Callable[[Any, MoleculeSpec], dict[str, Any]],
    ) -> Callable[[Any, MoleculeSpec], dict[str, Any]]:
        CALCULATIONS.append(
            CalcSpec(
                name=name,
                category=category,
                fn=fn,
                tags=frozenset(tags),
                applies=applies,
                default_timeout=default_timeout,
                cost_rank=cost_rank,
                description=description or (fn.__doc__ or "").strip(),
            )
        )
        return fn

    return _wrap


def _make_mf(mol: gdft.Mole, xc: str | None = None) -> Any:
    """Create RHF/UHF or RKS/UKS mean-field object matching mol.spin."""
    if xc is None:
        return gdft.scf.RHF(mol) if mol.spin == 0 else gdft.scf.UHF(mol)
    return gdft.dft.RKS(mol, xc=xc) if mol.spin == 0 else gdft.dft.UKS(mol, xc=xc)


# Ground-state Hartree-Fock and DFT single-point energies.
@register_calc("sp_hf", category="scf", cost_rank=10)
def calc_sp_hf(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, None).run()
    return {"energy_ha": float(mf.e_tot), "converged": bool(mf.converged)}


@register_calc("sp_pbe", category="scf", cost_rank=12)
def calc_sp_pbe(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, "pbe").run()
    return {"energy_ha": float(mf.e_tot), "converged": bool(mf.converged)}


@register_calc("sp_b3lyp", category="scf", cost_rank=14)
def calc_sp_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, "b3lyp").run()
    return {"energy_ha": float(mf.e_tot), "converged": bool(mf.converged)}


@register_calc("sp_wb97xd", category="scf", cost_rank=16)
def calc_sp_wb97xd(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, "wb97xd").run()
    return {"energy_ha": float(mf.e_tot), "converged": bool(mf.converged)}


@register_calc("sp_r2scan", category="scf", cost_rank=15)
def calc_sp_r2scan(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, "r2scan").run()
    return {"energy_ha": float(mf.e_tot), "converged": bool(mf.converged)}


# Analytic nuclear gradients.
@register_calc("grad_pbe", category="grad", applies=lambda m: m.natm >= 2, cost_rank=22)
def calc_grad_pbe(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, "pbe").run()
    g = mf.Gradients().kernel()
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged),
        "grad_rms": float(np.sqrt(np.mean(g * g))),
        "grad_max": float(np.max(np.abs(g))),
    }


@register_calc(
    "grad_b3lyp", category="grad", applies=lambda m: m.natm >= 2, cost_rank=24
)
def calc_grad_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, "b3lyp").run()
    g = mf.Gradients().kernel()
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged),
        "grad_rms": float(np.sqrt(np.mean(g * g))),
        "grad_max": float(np.max(np.abs(g))),
    }


# Geometry optimization, transition-state search, and IRC following.
@register_calc("opt_pbe", category="opt", applies=lambda m: m.natm >= 2, cost_rank=45)
def calc_opt_pbe(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, "pbe")
    opt = gdft.geomopt.Optimizer(mf, max_steps=40).run()
    return {
        "energy_ha": float(opt.e_tot),
        "converged": bool(opt.converged),
        "nsteps": int(opt.nsteps),
        "grad_max": float(opt.grad_max),
    }


@register_calc("opt_b3lyp", category="opt", applies=lambda m: m.natm >= 2, cost_rank=48)
def calc_opt_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, "b3lyp")
    opt = gdft.geomopt.Optimizer(mf, max_steps=40).run()
    return {
        "energy_ha": float(opt.e_tot),
        "converged": bool(opt.converged),
        "nsteps": int(opt.nsteps),
        "grad_max": float(opt.grad_max),
    }


@register_calc("ts_b3lyp", category="ts", applies=lambda m: m.natm >= 3, cost_rank=55)
def calc_ts_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, "b3lyp")
    opt = gdft.geomopt.Optimizer(mf, ts=True, calcfc=1, max_steps=40).run()
    return {
        "energy_ha": float(opt.e_tot),
        "converged": bool(opt.converged),
        "nsteps": int(opt.nsteps),
        "grad_max": float(opt.grad_max),
    }


@register_calc("irc_b3lyp", category="ts", applies=lambda m: m.natm >= 3, cost_rank=65)
def calc_irc_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, "b3lyp")
    irc = gdft.geomopt.IRC(mf, max_points=6, step_size=0.1, has_ts_or_hess=True)
    s_pts, e_pts, _ = irc.kernel()
    return {
        "energy_ha": float(e_pts[-1]) if len(e_pts) else None,
        "converged": bool(irc.converged),
        "npts": len(s_pts),
    }


# Analytic nuclear Hessians and harmonic vibrational frequencies.
@register_calc("freq_pbe", category="hess", applies=lambda m: m.natm >= 2, cost_rank=50)
def calc_freq_pbe(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, "pbe").run()
    h = mf.Hessian()
    h.kernel()
    return {
        "energy_ha": float(h.e_tot),
        "converged": bool(h.converged),
        "nimag": int(h.nimag),
        "zpe_ha": float(h.zpe),
        "nmodes": len(h.freq_cm) if h.freq_cm is not None else 0,
    }


@register_calc(
    "freq_b3lyp", category="hess", applies=lambda m: m.natm >= 2, cost_rank=52
)
def calc_freq_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, "b3lyp").run()
    h = mf.Hessian()
    h.kernel()
    return {
        "energy_ha": float(h.e_tot),
        "converged": bool(h.converged),
        "nimag": int(h.nimag),
        "zpe_ha": float(h.zpe),
        "nmodes": len(h.freq_cm) if h.freq_cm is not None else 0,
    }


# Linear-response excited states via TDA and TDDFT.
@register_calc("tda_b3lyp", category="td", cost_rank=32)
def calc_tda_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, "b3lyp").run()
    td = gdft.tdscf.TDA(mf, nstates=3).run()
    e_ha = td.e
    e_ev = e_ha * 27.211386245988 if e_ha is not None else None
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(td.converged),
        "nstates": len(e_ev) if e_ev is not None else 0,
        "exc_ev_0": float(e_ev[0]) if e_ev is not None and len(e_ev) > 0 else None,
    }


@register_calc("tddft_b3lyp", category="td", cost_rank=36)
def calc_tddft_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, "b3lyp").run()
    td = gdft.tdscf.TDDFT(mf, nstates=3).run()
    e_ha = td.e
    e_ev = e_ha * 27.211386245988 if e_ha is not None else None
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(td.converged),
        "nstates": len(e_ev) if e_ev is not None else 0,
        "exc_ev_0": float(e_ev[0]) if e_ev is not None and len(e_ev) > 0 else None,
    }


# Post-Hartree-Fock correlation methods.
@register_calc("mp2", category="posthf", cost_rank=40)
def calc_mp2(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, None).run()
    mp = gdft.mp.MP2(mf).run()
    return {
        "energy_ha": float(mp.e_tot),
        "e_corr_ha": float(mp.e_corr),
        "converged": bool(mp.converged),
    }


@register_calc("dlpno_mp2", category="posthf", cost_rank=42)
def calc_dlpno_mp2(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, None).run()
    mp = gdft.mp.DLPNOMP2(mf).run()
    return {
        "energy_ha": float(mp.e_tot),
        "e_corr_ha": float(mp.e_corr),
        "converged": bool(mp.converged),
    }


@register_calc("ccsd", category="posthf", cost_rank=70)
def calc_ccsd(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, None).run()
    cc = gdft.cc.CCSD(mf).run()
    return {
        "energy_ha": float(cc.e_tot),
        "e_corr_ha": float(cc.e_corr),
        "converged": bool(cc.converged),
    }


@register_calc("ccsd_t", category="posthf", cost_rank=75)
def calc_ccsd_t(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, None).run()
    cc = gdft.cc.CCSDT(mf).run()
    return {
        "energy_ha": float(cc.e_tot),
        "e_corr_ha": float(cc.e_corr),
        "converged": bool(cc.converged),
    }


@register_calc("dlpno_ccsd", category="posthf", cost_rank=72)
def calc_dlpno_ccsd(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, None).run()
    cc = gdft.cc.DLPNOCCSD(mf).run()
    return {
        "energy_ha": float(cc.e_tot),
        "e_corr_ha": float(cc.e_corr),
        "converged": bool(cc.converged),
    }


# Implicit continuum solvation models.
@register_calc("pcm_b3lyp", category="solv", cost_rank=26)
def calc_pcm_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = gdft.solvent.PCM(_make_mf(mol, "b3lyp"), solvent="water").run()
    return {"energy_ha": float(mf.e_tot), "converged": bool(mf.converged)}


@register_calc("smd_b3lyp", category="solv", cost_rank=27)
def calc_smd_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = gdft.solvent.SMD(_make_mf(mol, "b3lyp"), solvent="water").run()
    return {"energy_ha": float(mf.e_tot), "converged": bool(mf.converged)}


@register_calc("ddcosmo_b3lyp", category="solv", cost_rank=28)
def calc_ddcosmo_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = gdft.solvent.ddCOSMO(_make_mf(mol, "b3lyp"), solvent="water").run()
    return {"energy_ha": float(mf.e_tot), "converged": bool(mf.converged)}


# Molecular response and magnetic properties.
@register_calc(
    "nmr_b3lyp", category="prop", applies=lambda m: m.spin == 0, cost_rank=38
)
def calc_nmr_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, "b3lyp").run()
    iso = gdft.prop.NMR(mf).kernel()
    return {
        "energy_ha": float(mf.e_tot),
        "nmr_iso_mean": float(np.mean(iso)) if len(iso) else None,
    }


@register_calc("polar_b3lyp", category="prop", cost_rank=44)
def calc_polar_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, "b3lyp").run()
    pol = gdft.prop.Polarizability(mf).kernel()
    return {
        "energy_ha": float(mf.e_tot),
        "polar_iso": float(np.trace(pol) / 3.0),
    }


@register_calc(
    "mag_b3lyp", category="prop", applies=lambda m: m.spin == 0, cost_rank=40
)
def calc_mag_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, "b3lyp").run()
    mag = gdft.prop.Magnetizability(mf).kernel()
    return {
        "energy_ha": float(mf.e_tot),
        "mag_iso": float(np.trace(mag) / 3.0),
    }


@register_calc("epr_b3lyp", category="prop", applies=lambda m: m.spin > 0, cost_rank=41)
def calc_epr_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, "b3lyp").run()
    epr = gdft.prop.EPR(mf).run()
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged),
        "has_dip": epr.dip is not None,
    }


# Relativistic and semiempirical methods.
@register_calc("x2c_pbe", category="rel", cost_rank=20)
def calc_x2c_pbe(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = gdft.x2c.sfx2c1e(_make_mf(mol, "pbe")).run()
    return {"energy_ha": float(mf.e_tot), "converged": bool(mf.converged)}


@register_calc("pm7_sp", category="semi", cost_rank=5)
def calc_pm7_sp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    pm = gdft.semiempirical.PM7(mol).run()
    return {"energy_ha": float(pm.e_tot), "converged": bool(pm.converged)}


def _to_gjf(mol: gdft.Mole, route: str, title: str) -> str:
    coords = mol.atom_coords(unit="Angstrom")
    lines = [route, "", title, "", f"{mol.charge} {mol.spin + 1}"]
    for i in range(mol.natm):
        sym = mol.atom_pure_symbol(i)
        x, y, z = coords[i]
        lines.append(f"{sym} {x:.8f} {y:.8f} {z:.8f}")
    lines.append("")
    return "\n".join(lines)


@register_calc("sp_b3lyp_d3bj", category="scf", cost_rank=15)
def calc_sp_b3lyp_d3bj(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, "b3lyp").dispersion("d3bj").run()
    return {
        "energy_ha": float(mf.e_tot),
        "e_disp_ha": float(mf.e_disp),
        "converged": bool(mf.converged),
    }


@register_calc(
    "sp_roks_b3lyp", category="scf", applies=lambda m: m.spin > 0, cost_rank=17
)
def calc_sp_roks_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = gdft.dft.ROKS(mol, xc="b3lyp").run()
    return {"energy_ha": float(mf.e_tot), "converged": bool(mf.converged)}


@register_calc(
    "opt_b3lyp_d3bj", category="opt", applies=lambda m: m.natm >= 2, cost_rank=49
)
def calc_opt_b3lyp_d3bj(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, "b3lyp").dispersion("d3bj")
    opt = gdft.geomopt.Optimizer(mf, max_steps=40).run()
    return {
        "energy_ha": float(opt.e_tot),
        "converged": bool(opt.converged),
        "nsteps": int(opt.nsteps),
        "grad_max": float(opt.grad_max),
    }


@register_calc(
    "opt_freq_b3lyp", category="opt", applies=lambda m: m.natm >= 2, cost_rank=60
)
def calc_opt_freq_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, "b3lyp")
    opt = gdft.geomopt.Optimizer(mf, max_steps=40).run()
    mol_eq = opt.mol_eq if opt.mol_eq is not None else mol
    mf_eq = _make_mf(mol_eq, "b3lyp").run()
    h = mf_eq.Hessian()
    h.kernel()
    return {
        "energy_ha": float(h.e_tot),
        "converged": bool(opt.converged and h.converged),
        "nsteps": int(opt.nsteps),
        "nimag": int(h.nimag),
        "zpe_ha": float(h.zpe),
    }


@register_calc(
    "scan_b3lyp", category="opt", applies=lambda m: m.natm >= 2, cost_rank=58
)
def calc_scan_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, "b3lyp")
    mods = [gdft.geomopt.bond_scan_mod(0, 1, 3, 0.05)]
    e_pts, _ = gdft.geomopt.Scan(mf, mods, relaxed=True).kernel()
    return {"energy_ha": float(e_pts[-1]) if len(e_pts) else None, "npts": len(e_pts)}


@register_calc(
    "td_grad_b3lyp", category="td", applies=lambda m: m.natm >= 2, cost_rank=46
)
def calc_td_grad_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, "b3lyp").run()
    g = gdft.grad.Gradients(mf, root=1).kernel()
    return {
        "energy_ha": float(mf.e_tot),
        "grad_rms": float(np.sqrt(np.mean(g * g))),
        "grad_max": float(np.max(np.abs(g))),
    }


@register_calc(
    "pcm_grad_b3lyp", category="solv", applies=lambda m: m.natm >= 2, cost_rank=35
)
def calc_pcm_grad_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = gdft.solvent.PCM(_make_mf(mol, "b3lyp"), solvent="water").run()
    g = mf.Gradients().kernel()
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged),
        "grad_rms": float(np.sqrt(np.mean(g * g))),
    }


@register_calc(
    "pcm_freq_b3lyp", category="solv", applies=lambda m: m.natm >= 2, cost_rank=56
)
def calc_pcm_freq_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = gdft.solvent.PCM(_make_mf(mol, "b3lyp"), solvent="water").run()
    h = mf.Hessian()
    h.kernel()
    return {
        "energy_ha": float(h.e_tot),
        "converged": bool(h.converged),
        "nimag": int(h.nimag),
        "zpe_ha": float(h.zpe),
    }


@register_calc("g16_sp_b3lyp", category="g16", cost_rank=18)
def calc_g16_sp_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    res = gdft.g16.run(_to_gjf(mol, f"# B3LYP/{mol.basis}", spec.name))
    return {"energy_ha": res.e_tot, "converged": bool(res.converged)}


@register_calc(
    "g16_opt_b3lyp", category="g16", applies=lambda m: m.natm >= 2, cost_rank=50
)
def calc_g16_opt_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    res = gdft.g16.run(_to_gjf(mol, f"# B3LYP/{mol.basis} Opt", spec.name))
    return {"energy_ha": res.e_tot, "converged": bool(res.converged)}


@register_calc(
    "g16_freq_b3lyp", category="g16", applies=lambda m: m.natm >= 2, cost_rank=54
)
def calc_g16_freq_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    res = gdft.g16.run(_to_gjf(mol, f"# B3LYP/{mol.basis} Freq", spec.name))
    return {
        "energy_ha": res.e_tot,
        "converged": bool(res.converged),
        "nmodes": len(res.frequencies),
    }


@register_calc(
    "g16_opt_freq_b3lyp", category="g16", applies=lambda m: m.natm >= 2, cost_rank=62
)
def calc_g16_opt_freq_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    res = gdft.g16.run(_to_gjf(mol, f"# B3LYP/{mol.basis} Opt Freq", spec.name))
    return {
        "energy_ha": res.e_tot,
        "converged": bool(res.converged),
        "nmodes": len(res.frequencies),
    }


@register_calc(
    "g16_ts_b3lyp", category="g16", applies=lambda m: m.natm >= 3, cost_rank=58
)
def calc_g16_ts_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    res = gdft.g16.run(
        _to_gjf(mol, f"# B3LYP/{mol.basis} Opt=(TS,CalcFC,NoEigenTest)", spec.name)
    )
    return {"energy_ha": res.e_tot, "converged": bool(res.converged)}


@register_calc(
    "g16_irc_b3lyp", category="g16", applies=lambda m: m.natm >= 3, cost_rank=66
)
def calc_g16_irc_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    res = gdft.g16.run(
        _to_gjf(mol, f"# B3LYP/{mol.basis} IRC=(CalcFC,MaxPoints=6)", spec.name)
    )
    return {"energy_ha": res.e_tot, "converged": bool(res.converged)}
