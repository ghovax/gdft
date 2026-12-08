"""Python FFI calculation suite automatically propagated across all registered molecules."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

import gdft
import numpy as np

from .molecules import MoleculeSpec

_HA_TO_EV = 27.211386245988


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
    pyscf_fn: Callable[[Any, MoleculeSpec], dict[str, Any] | None] | None = None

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
    pyscf_fn: Callable[[Any, MoleculeSpec], dict[str, Any] | None] | None = None,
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
                pyscf_fn=pyscf_fn,
            )
        )
        return fn

    return _wrap


def _make_mf(mol: gdft.Mole, xc: str | None = None) -> Any:
    """Create RHF/UHF or RKS/UKS mean-field object matching mol.spin."""
    if xc is None:
        return gdft.scf.RHF(mol) if mol.spin == 0 else gdft.scf.UHF(mol)
    return gdft.dft.RKS(mol, xc=xc) if mol.spin == 0 else gdft.dft.UKS(mol, xc=xc)


def _pyscf_mf(
    m: Any, spec: MoleculeSpec, xc: str | None = None, *, df: bool = True
) -> Any:
    """Create a PySCF RHF/UHF or RKS/UKS object matching spec.spin."""
    from pyscf import dft, scf

    if xc is None:
        mf = scf.RHF(m) if spec.spin == 0 else scf.UHF(m)
    else:
        mf = dft.RKS(m, xc=xc) if spec.spin == 0 else dft.UKS(m, xc=xc)
    return mf.density_fit() if df else mf


def _pyscf_sp_oracle(xc: str | None) -> Callable[[Any, MoleculeSpec], dict[str, Any]]:
    def _oracle(m: Any, spec: MoleculeSpec) -> dict[str, Any]:
        mf = _pyscf_mf(m, spec, xc, df=True).run()
        return {"energy_ha": float(mf.e_tot)}

    return _oracle


def _pyscf_grad_oracle(xc: str | None) -> Callable[[Any, MoleculeSpec], dict[str, Any]]:
    def _oracle(m: Any, spec: MoleculeSpec) -> dict[str, Any]:
        mf = _pyscf_mf(m, spec, xc, df=True).run()
        g = np.asarray(mf.nuc_grad_method().kernel(), dtype=np.float64)
        return {
            "energy_ha": float(mf.e_tot),
            "grad_rms": float(np.sqrt(np.mean(g * g))),
            "grad_max": float(np.max(np.abs(g))),
        }

    return _oracle


def _pyscf_freq_oracle(xc: str | None) -> Callable[[Any, MoleculeSpec], dict[str, Any]]:
    def _oracle(m: Any, spec: MoleculeSpec) -> dict[str, Any]:
        from pyscf.hessian import thermo

        mf = _pyscf_mf(m, spec, xc, df=True).run()
        hess = mf.Hessian().kernel()
        hinfo = thermo.harmonic_analysis(m, hess)
        tinfo = thermo.thermo(mf, hinfo["freq_au"], 298.15, 101325)
        freqs = np.asarray(hinfo["freq_wavenumber"], dtype=np.float64)
        real_freqs = np.real(freqs)
        return {
            "energy_ha": float(mf.e_tot),
            "zpe_ha": float(tinfo["ZPE"][0]),
            "freq_max_cm": float(np.max(real_freqs)) if len(real_freqs) else 0.0,
        }

    return _oracle


def _pyscf_td_oracle(
    xc: str, *, tda: bool, triplet: bool = False
) -> Callable[[Any, MoleculeSpec], dict[str, Any]]:
    def _oracle(m: Any, spec: MoleculeSpec) -> dict[str, Any]:
        from pyscf import tdscf

        mf = _pyscf_mf(m, spec, xc, df=True).run()
        td = tdscf.TDA(mf) if tda else tdscf.TDDFT(mf)
        td.nstates = 3
        if triplet and spec.spin == 0:
            td.singlet = False
        e_ha, _ = td.kernel()
        e_ev = np.asarray(e_ha, dtype=np.float64) * _HA_TO_EV
        return {
            "energy_ha": float(mf.e_tot),
            "exc_ev_0": float(e_ev[0]) if len(e_ev) > 0 else 0.0,
        }

    return _oracle


def _pyscf_td_grad_oracle(
    xc: str, *, tda: bool
) -> Callable[[Any, MoleculeSpec], dict[str, Any]]:
    def _oracle(m: Any, spec: MoleculeSpec) -> dict[str, Any]:
        from pyscf import tdscf

        # PySCF does not implement DF-TDDFT nuclear gradients; use exact 4c-2e reference.
        mf = _pyscf_mf(m, spec, xc, df=False).run()
        td = (tdscf.TDA(mf) if tda else tdscf.TDDFT(mf)).set(nstates=3).run()
        g = np.asarray(td.nuc_grad_method().kernel(state=1), dtype=np.float64)
        return {
            "energy_ha": float(mf.e_tot),
            "grad_rms": float(np.sqrt(np.mean(g * g))),
            "grad_max": float(np.max(np.abs(g))),
        }

    return _oracle


def _pyscf_dipole_oracle(
    xc: str | None,
) -> Callable[[Any, MoleculeSpec], dict[str, Any]]:
    def _oracle(m: Any, spec: MoleculeSpec) -> dict[str, Any]:
        mf = _pyscf_mf(m, spec, xc, df=True).run()
        dip = np.asarray(mf.dip_moment(verbose=0), dtype=np.float64)
        return {
            "energy_ha": float(mf.e_tot),
            "dip_debye": float(np.linalg.norm(dip)),
        }

    return _oracle


def _pyscf_stab_oracle(xc: str | None) -> Callable[[Any, MoleculeSpec], dict[str, Any]]:
    def _oracle(m: Any, spec: MoleculeSpec) -> dict[str, Any]:
        mf = _pyscf_mf(m, spec, xc, df=True).run()
        res = mf.stability(external=False, return_status=True)
        stable = bool(res[1]) if spec.spin == 0 else bool(res[2])
        return {"energy_ha": float(mf.e_tot), "stable": stable}

    return _oracle


def _pyscf_polar_oracle(
    xc: str | None,
) -> Callable[[Any, MoleculeSpec], dict[str, Any]]:
    def _oracle(m: Any, spec: MoleculeSpec) -> dict[str, Any]:
        mf0 = _pyscf_mf(m, spec, xc, df=xc is not None).set(conv_tol=1e-11).run()
        h0 = mf0.get_hcore()
        dip_ao = m.intor("int1e_r", comp=3)
        field = 1e-4
        alpha = np.zeros((3, 3), dtype=np.float64)

        def _elec_dip(sgn: float, axis: int) -> np.ndarray:
            mf_f = _pyscf_mf(m, spec, xc, df=xc is not None)
            mf_f.conv_tol = 1e-11
            h_f = h0 + (sgn * field) * dip_ao[axis]
            mf_f.get_hcore = lambda *_a, _h=h_f, **_kw: _h
            mf_f.kernel(mf0.make_rdm1())
            dm = mf_f.make_rdm1()
            dm_tot = dm[0] + dm[1] if dm.ndim == 3 else dm
            return -np.einsum("xij,ji->x", dip_ao, dm_tot)

        for axis in range(3):
            alpha[:, axis] = (_elec_dip(1.0, axis) - _elec_dip(-1.0, axis)) / (
                2.0 * field
            )
        return {
            "energy_ha": float(mf0.e_tot),
            "polar_iso": float(np.trace(alpha) / 3.0),
        }

    return _oracle


def _pyscf_nmr_oracle(xc: str) -> Callable[[Any, MoleculeSpec], dict[str, Any]]:
    def _oracle(m: Any, spec: MoleculeSpec) -> dict[str, Any]:
        from pyscf.scf import cphf

        mf = _pyscf_mf(m, spec, xc, df=False).set(conv_tol=1e-11).run()
        dm = mf.make_rdm1()
        mo_coeff = mf.mo_coeff
        mo_occ = mf.mo_occ
        mo_energy = mf.mo_energy
        orbocc = mo_coeff[:, mo_occ > 0]
        orbvir = mo_coeff[:, mo_occ == 0]
        nocc = orbocc.shape[1]
        nvir = orbvir.shape[1]
        hyb = float(mf._numint.hybrid_coeff(mf.xc))

        s1 = m.intor("int1e_igovlp", comp=3)
        h1 = (
            0.5 * m.intor("int1e_giao_irjxp", comp=3)
            + m.intor("int1e_igkin", comp=3)
            + m.intor("int1e_ignuc", comp=3)
        )
        eri_ig1 = m.intor("int2e_ig1", comp=3)
        j1 = np.einsum("xijkl,lk->xij", eri_ig1, dm)
        k1 = np.einsum("xijkl,jk->xil", eri_ig1, dm)
        k1 = k1 - k1.transpose(0, 2, 1)

        ni = mf._numint
        xctype = ni._xc_type(mf.xc)
        coords = mf.grids.coords
        weights = mf.grids.weights
        deriv = 1 if xctype == "GGA" else 0
        ao = ni.eval_ao(m, coords, deriv=deriv)
        rho = ni.eval_rho(m, ao, dm, xctype=xctype)
        _, vxc, _, _ = ni.eval_xc(mf.xc, rho, spin=0, deriv=1)
        wv = weights * vxc[0]
        ao0 = ao[0] if deriv == 1 else ao
        m_mat = np.zeros((3, m.nao, m.nao), dtype=np.float64)
        w_cross = np.zeros((3, m.nao, m.nao), dtype=np.float64)
        if deriv == 1:
            wvg = 2.0 * weights * vxc[1] * rho[1:4]
            g_dot_ao = (
                wvg[0][:, None] * ao[1]
                + wvg[1][:, None] * ao[2]
                + wvg[2][:, None] * ao[3]
            )
            for d in range(3):
                rd = coords[:, d]
                m_mat[d] = (rd[:, None] * (wv[:, None] * ao0 + g_dot_ao)).T @ ao0 + (
                    rd[:, None] * ao0
                ).T @ g_dot_ao
                w_cross[d] = (wvg[d][:, None] * ao0).T @ ao0
        else:
            for d in range(3):
                rd = coords[:, d]
                m_mat[d] = (rd[:, None] * (wv[:, None] * ao0)).T @ ao0
        ao_center = np.zeros((m.nao, 3), dtype=np.float64)
        for a, (_, _, p0, p1) in enumerate(m.aoslice_by_atom()):
            ao_center[p0:p1] = m.atom_coord(a)
        dr = ao_center[:, None, :] - ao_center[None, :, :]
        vxc1 = np.zeros((3, m.nao, m.nao), dtype=np.float64)
        vxc1[0] = -0.5 * (
            dr[:, :, 1] * (m_mat[2] + w_cross[2])
            - dr[:, :, 2] * (m_mat[1] + w_cross[1])
        )
        vxc1[1] = -0.5 * (
            dr[:, :, 2] * (m_mat[0] + w_cross[0])
            - dr[:, :, 0] * (m_mat[2] + w_cross[2])
        )
        vxc1[2] = -0.5 * (
            dr[:, :, 0] * (m_mat[1] + w_cross[1])
            - dr[:, :, 1] * (m_mat[0] + w_cross[0])
        )

        f1_ao = h1 + j1 - 0.5 * hyb * k1 + vxc1
        s1_oo = np.einsum("mi,xmn,nj->xij", orbocc, s1, orbocc)
        s1_vo = np.einsum("ma,xmn,ni->xai", orbvir, s1, orbocc)
        eri = m.intor("int2e")

        def _vind(mo1: np.ndarray) -> np.ndarray:
            if hyb == 0.0:
                return np.zeros_like(mo1)
            u = mo1.reshape(-1, nvir, nocc)
            dm1_u = np.einsum("ma,xai,ni->xmn", orbvir, u, orbocc)
            dm1_u = dm1_u - dm1_u.transpose(0, 2, 1)
            v_ao = -hyb * np.einsum("ijkl,xjk->xil", eri, dm1_u)
            return np.einsum("ma,xmn,ni->xai", orbvir, v_ao, orbocc).reshape(
                -1, nvir * nocc
            )

        dm1_s1 = -2.0 * np.einsum("mi,xij,nj->xmn", orbocc, s1_oo, orbocc)
        rhs_ao = f1_ao - (
            0.5 * hyb * np.einsum("ijkl,xjk->xil", eri, dm1_s1) if hyb != 0.0 else 0.0
        )
        rhs_vo = (
            np.einsum("ma,xmn,ni->xai", orbvir, rhs_ao, orbocc)
            - s1_vo * mo_energy[mo_occ > 0][None, None, :]
        )
        mo1, _ = cphf.solve(_vind, mo_energy, mo_occ, rhs_vo, max_cycle=50, tol=1e-9)
        mo1 = mo1.reshape(3, nvir, nocc)
        dm1 = 2.0 * (
            np.einsum("ma,xai,ni->xmn", orbvir, mo1, orbocc)
            - np.einsum("mi,xai,na->xmn", orbocc, mo1, orbvir)
            - np.einsum("mi,xij,nj->xmn", orbocc, s1_oo, orbocc)
        )

        ppm = 53.2513545
        iso: list[float] = []
        for a in range(m.natm):
            with m.with_rinv_origin(m.atom_coord(a)):
                a11 = m.intor("int1e_giao_a11part", comp=9).reshape(3, 3, m.nao, m.nao)
                a01 = m.intor("int1e_a01gp", comp=9).reshape(3, 3, m.nao, m.nao)
                pso = m.intor("int1e_prinvxp", comp=3)
            dia = np.einsum("xyij,ji->xy", -2.0 * a11 + a01, dm)
            para = -np.einsum("xij,yji->xy", pso, dm1)
            iso.append(float(np.trace(dia + para) / 3.0 * ppm))
        return {
            "energy_ha": float(mf.e_tot),
            "nmr_iso_mean": float(np.mean(iso)) if iso else None,
        }

    return _oracle


def _pyscf_pcm_grad_oracle(xc: str) -> Callable[[Any, MoleculeSpec], dict[str, Any]]:
    def _oracle(m: Any, spec: MoleculeSpec) -> dict[str, Any]:
        mf = _pyscf_mf(m, spec, xc, df=True).PCM().run()
        g = np.asarray(mf.nuc_grad_method().kernel(), dtype=np.float64)
        return {
            "energy_ha": float(mf.e_tot),
            "grad_rms": float(np.sqrt(np.mean(g * g))),
            "grad_max": float(np.max(np.abs(g))),
        }

    return _oracle


def _pyscf_pcm_freq_oracle(xc: str) -> Callable[[Any, MoleculeSpec], dict[str, Any]]:
    def _oracle(m: Any, spec: MoleculeSpec) -> dict[str, Any]:
        from pyscf.hessian import thermo

        mf = _pyscf_mf(m, spec, xc, df=True).PCM().run()
        hess = mf.Hessian().kernel()
        hinfo = thermo.harmonic_analysis(m, hess)
        tinfo = thermo.thermo(mf, hinfo["freq_au"], 298.15, 101325)
        freqs = np.asarray(hinfo["freq_wavenumber"], dtype=np.float64)
        real_freqs = np.real(freqs)
        return {
            "energy_ha": float(mf.e_tot),
            "zpe_ha": float(tinfo["ZPE"][0]),
            "freq_max_cm": float(np.max(real_freqs)) if len(real_freqs) else 0.0,
        }

    return _oracle


def _pyscf_freq_mp2_oracle(m: Any, spec: MoleculeSpec) -> dict[str, Any]:
    from pyscf import mp
    from pyscf.hessian import thermo

    # Exact 4c-2e MP2 Hessian via central finite differences of analytic MP2 nuclear gradients.
    mf0 = _pyscf_mf(m, spec, None, df=False).set(conv_tol=1e-11).run()
    pt0 = mp.MP2(mf0).run()
    coords0 = m.atom_coords(unit="Bohr")
    natm = m.natm
    step = 1e-3
    hess_2d = np.zeros((3 * natm, 3 * natm), dtype=np.float64)

    def _grad_at(c_bohr: np.ndarray) -> np.ndarray:
        mc = m.copy()
        mc.set_geom_(c_bohr, unit="Bohr")
        mf_c = _pyscf_mf(mc, spec, None, df=False).set(conv_tol=1e-11).run()
        return np.asarray(
            mp.MP2(mf_c).run().nuc_grad_method().kernel(), dtype=np.float64
        ).ravel()

    for k in range(3 * natm):
        a, ax = divmod(k, 3)
        cp = coords0.copy()
        cm = coords0.copy()
        cp[a, ax] += step
        cm[a, ax] -= step
        hess_2d[:, k] = (_grad_at(cp) - _grad_at(cm)) / (2.0 * step)
    hess_2d = 0.5 * (hess_2d + hess_2d.T)
    hess_4d = hess_2d.reshape(natm, 3, natm, 3).transpose(0, 2, 1, 3)
    hinfo = thermo.harmonic_analysis(m, hess_4d)
    tinfo = thermo.thermo(mf0, hinfo["freq_au"], 298.15, 101325)
    freqs = np.asarray(hinfo["freq_wavenumber"], dtype=np.float64)
    real_freqs = np.real(freqs)
    return {
        "energy_ha": float(pt0.e_tot),
        "zpe_ha": float(tinfo["ZPE"][0]),
        "freq_max_cm": float(np.max(real_freqs)) if len(real_freqs) else 0.0,
    }


def _pyscf_sp_diffuse_oracle(m: Any, spec: MoleculeSpec) -> dict[str, Any]:
    from pyscf import gto

    kw: dict[str, Any] = {
        "atom": spec.atoms,
        "basis": "def2-tzvpd",
        "charge": spec.charge,
        "spin": spec.spin,
        "unit": "Angstrom",
        "verbose": 0,
    }
    if spec.extra.get("ecp"):
        kw["ecp"] = spec.extra["ecp"]
    md = gto.M(**kw)
    mf = _pyscf_mf(md, spec, "b3lyp", df=True).run()
    return {"energy_ha": float(mf.e_tot), "nao": int(md.nao)}


def _pyscf_opt_freq_b3lyp_oracle(m: Any, spec: MoleculeSpec) -> dict[str, Any]:
    from ase import Atoms
    from ase.calculators.calculator import Calculator, all_changes
    from ase.optimize import BFGS
    from ase.units import Bohr, Hartree
    from pyscf import gto
    from pyscf.hessian import thermo

    basis_name = m.basis
    ecp_name = spec.extra.get("ecp")

    def _make_mol(atoms_obj: Any) -> Any:
        atom_str = "; ".join(
            f"{sym} {x:.12f} {y:.12f} {z:.12f}"
            for sym, (x, y, z) in zip(
                atoms_obj.get_chemical_symbols(),
                atoms_obj.get_positions(),
                strict=True,
            )
        )
        kw: dict[str, Any] = {
            "atom": atom_str,
            "basis": basis_name,
            "charge": spec.charge,
            "spin": spec.spin,
            "unit": "Angstrom",
            "verbose": 0,
        }
        if ecp_name:
            kw["ecp"] = ecp_name
        return gto.M(**kw)

    class _PySCFCalculator(Calculator):
        implemented_properties: ClassVar[list[str]] = ["energy", "forces"]

        def calculate(
            self,
            atoms: Any = None,
            properties: list[str] | None = None,
            system_changes: Any = all_changes,
        ) -> None:
            super().calculate(atoms, properties or ["energy"], system_changes)
            mc = _make_mol(atoms)
            mf = _pyscf_mf(mc, spec, "b3lyp", df=True).run()
            self.results["energy"] = float(mf.e_tot) * Hartree
            if "forces" in (properties or []):
                g = np.asarray(mf.nuc_grad_method().kernel(), dtype=np.float64)
                self.results["forces"] = -g * (Hartree / Bohr)

    symbols = []
    positions = []
    for ln in spec.atoms.strip().splitlines():
        parts = ln.strip().split()
        if parts:
            symbols.append(parts[0])
            positions.append([float(parts[1]), float(parts[2]), float(parts[3])])
    atoms = Atoms(symbols=symbols, positions=positions)
    atoms.calc = _PySCFCalculator()
    dyn = BFGS(atoms, logfile=None, trajectory=None)
    opt_converged = bool(dyn.run(fmax=1e-2, steps=40))

    m_eq = _make_mol(atoms)
    mf_eq = _pyscf_mf(m_eq, spec, "b3lyp", df=True).run()
    hess = mf_eq.Hessian().kernel()
    hinfo = thermo.harmonic_analysis(m_eq, hess)
    tinfo = thermo.thermo(mf_eq, hinfo["freq_au"], 298.15, 101325)
    real_freqs = np.asarray(np.real(hinfo["freq_wavenumber"]), dtype=np.float64)
    return {
        "energy_ha": float(mf_eq.e_tot),
        "zpe_ha": float(tinfo["ZPE"][0]),
        "freq_max_cm": float(np.max(real_freqs)) if len(real_freqs) else 0.0,
        "opt_converged": opt_converged,
        "nsteps": int(dyn.nsteps),
    }


def _pyscf_opt_ase_pbe_oracle(m: Any, spec: MoleculeSpec) -> dict[str, Any]:
    from ase import Atoms
    from ase.calculators.calculator import Calculator, all_changes
    from ase.optimize import BFGS
    from ase.units import Bohr, Hartree
    from pyscf import gto

    basis_name = m.basis

    class _PySCFCalculator(Calculator):
        implemented_properties: ClassVar[list[str]] = ["energy", "forces"]

        def calculate(
            self,
            atoms: Any = None,
            properties: list[str] | None = None,
            system_changes: Any = all_changes,
        ) -> None:
            super().calculate(atoms, properties or ["energy"], system_changes)
            atom_str = "; ".join(
                f"{sym} {x:.12f} {y:.12f} {z:.12f}"
                for sym, (x, y, z) in zip(
                    atoms.get_chemical_symbols(), atoms.get_positions(), strict=True
                )
            )
            mc = gto.M(
                atom=atom_str,
                basis=basis_name,
                charge=spec.charge,
                spin=spec.spin,
                unit="Angstrom",
                verbose=0,
            )
            mf = _pyscf_mf(mc, spec, "pbe", df=True).run()
            self.results["energy"] = float(mf.e_tot) * Hartree
            if "forces" in (properties or []):
                g = np.asarray(mf.nuc_grad_method().kernel(), dtype=np.float64)
                self.results["forces"] = -g * (Hartree / Bohr)

    symbols = []
    positions = []
    for ln in spec.atoms.strip().splitlines():
        parts = ln.strip().split()
        if parts:
            symbols.append(parts[0])
            positions.append([float(parts[1]), float(parts[2]), float(parts[3])])
    atoms = Atoms(symbols=symbols, positions=positions)
    atoms.calc = _PySCFCalculator()
    dyn = BFGS(atoms, logfile=None, trajectory=None)
    converged = bool(dyn.run(fmax=5e-2, steps=25))
    forces = atoms.get_forces()
    fmax_ev_ang = float(np.max(np.linalg.norm(forces, axis=1)))
    return {
        "energy_ha": float(atoms.get_potential_energy() / Hartree),
        "converged": converged,
        "nsteps": int(dyn.nsteps),
        "fmax_ev_ang": fmax_ev_ang,
    }


def _pyscf_x2c_oracle(xc: str) -> Callable[[Any, MoleculeSpec], dict[str, Any]]:
    def _oracle(m: Any, spec: MoleculeSpec) -> dict[str, Any]:
        mf = _pyscf_mf(m, spec, xc, df=True).x2c().run()
        return {"energy_ha": float(mf.e_tot)}

    return _oracle


def _pyscf_rohf_oracle(m: Any, spec: MoleculeSpec) -> dict[str, Any]:
    from pyscf import scf

    mf = scf.ROHF(m).density_fit().run()
    return {"energy_ha": float(mf.e_tot)}


def _pyscf_roks_oracle(xc: str) -> Callable[[Any, MoleculeSpec], dict[str, Any]]:
    def _oracle(m: Any, spec: MoleculeSpec) -> dict[str, Any]:
        from pyscf import dft

        mf = dft.ROKS(m, xc=xc).density_fit().run()
        return {"energy_ha": float(mf.e_tot)}

    return _oracle


def _pyscf_mp2_oracle(m: Any, spec: MoleculeSpec) -> dict[str, Any]:
    from pyscf import mp, scf

    mf = (scf.RHF(m) if spec.spin == 0 else scf.UHF(m)).run()
    my = mp.MP2(mf).run()
    return {"energy_ha": float(my.e_tot), "e_corr_ha": float(my.e_corr)}


def _pyscf_grad_mp2_oracle(m: Any, spec: MoleculeSpec) -> dict[str, Any]:
    from pyscf import mp, scf

    mf = (scf.RHF(m) if spec.spin == 0 else scf.UHF(m)).run()
    my = mp.MP2(mf).run()
    g = np.asarray(my.nuc_grad_method().kernel(), dtype=np.float64)
    return {
        "energy_ha": float(my.e_tot),
        "grad_rms": float(np.sqrt(np.mean(g * g))),
        "grad_max": float(np.max(np.abs(g))),
    }


def _pyscf_ccsd_oracle(m: Any, spec: MoleculeSpec) -> dict[str, Any]:
    from pyscf import cc, scf

    mf = (scf.RHF(m) if spec.spin == 0 else scf.UHF(m)).run()
    my = cc.CCSD(mf).run()
    return {"energy_ha": float(my.e_tot), "e_corr_ha": float(my.e_corr)}


def _pyscf_ccsd_t_oracle(m: Any, spec: MoleculeSpec) -> dict[str, Any]:
    from pyscf import cc, scf

    mf = (scf.RHF(m) if spec.spin == 0 else scf.UHF(m)).run()
    my = cc.CCSD(mf).run()
    et = float(my.ccsd_t())
    return {"energy_ha": float(my.e_tot + et), "e_corr_ha": float(my.e_corr + et)}


def _pyscf_eom_ccsd_oracle(m: Any, spec: MoleculeSpec) -> dict[str, Any]:
    from pyscf import cc, scf

    mf = scf.RHF(m).run()
    my = cc.CCSD(mf).run()
    e_ha, _ = my.eomee_ccsd_singlet(nroots=2)
    e_ev = np.asarray(e_ha, dtype=np.float64) * _HA_TO_EV
    return {
        "energy_ha": float(my.e_tot),
        "exc_ev_0": float(e_ev[0]) if len(e_ev) > 0 else 0.0,
    }


def _casscf_active_space(mol: Any) -> tuple[int, int]:
    nelec = int(mol.nelectron)
    nao = int(mol.nao)
    ncas = min(4, nao)
    nelecas = min(4, nelec, 2 * ncas)
    if nelecas % 2 == 1:
        nelecas -= 1
    return ncas, max(2, nelecas)


def _pyscf_casscf_oracle(m: Any, spec: MoleculeSpec) -> dict[str, Any]:
    from pyscf import mcscf, scf

    mf = scf.RHF(m).run()
    ncas, nelecas = _casscf_active_space(m)
    mc = mcscf.CASSCF(mf, ncas, nelecas)
    e_tot = float(mc.kernel()[0])
    return {"energy_ha": e_tot, "ncas": ncas, "nelecas": nelecas}


def _pyscf_solvent_oracle(
    xc: str, model: str
) -> Callable[[Any, MoleculeSpec], dict[str, Any]]:
    def _oracle(m: Any, spec: MoleculeSpec) -> dict[str, Any]:
        from pyscf import solvent

        mf = _pyscf_mf(m, spec, xc, df=True)
        if model == "ddcosmo":
            mf = mf.ddCOSMO().run()
        elif model == "iefpcm":
            mf = mf.PCM().run()
        elif model == "cpcm":
            mf = mf.PCM()
            mf.with_solvent = solvent.PCM(m)
            mf.with_solvent.method = "C-PCM"
            mf = mf.run()
        else:
            return None
        return {"energy_ha": float(mf.e_tot)}

    return _oracle


def _freq_metrics(h: Any) -> dict[str, Any]:
    freqs = h.freq_cm
    return {
        "energy_ha": float(h.e_tot),
        "converged": bool(h.converged),
        "nimag": int(h.nimag),
        "zpe_ha": float(h.zpe),
        "e_thermal_ha": float(h.e_thermal),
        "h_thermal_ha": float(h.h_thermal),
        "g_thermal_ha": float(h.g_thermal),
        "s_tot": float(h.s_tot),
        "nmodes": len(freqs) if freqs is not None else 0,
        "freq_max_cm": float(np.max(freqs))
        if freqs is not None and len(freqs) > 0
        else 0.0,
    }


# Ground-state Hartree-Fock and DFT single-point energies.
@register_calc("sp_hf", category="scf", cost_rank=10, pyscf_fn=_pyscf_sp_oracle(None))
def calc_sp_hf(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, None).run()
    return {"energy_ha": float(mf.e_tot), "converged": bool(mf.converged)}


@register_calc(
    "sp_rohf",
    category="scf",
    applies=lambda m: m.spin > 0,
    cost_rank=11,
    pyscf_fn=_pyscf_rohf_oracle,
)
def calc_sp_rohf(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = gdft.scf.ROHF(mol).run()
    return {"energy_ha": float(mf.e_tot), "converged": bool(mf.converged)}


@register_calc(
    "sp_lda", category="scf", cost_rank=11, pyscf_fn=_pyscf_sp_oracle("lda,vwn")
)
def calc_sp_lda(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, "lda,vwn").run()
    return {"energy_ha": float(mf.e_tot), "converged": bool(mf.converged)}


@register_calc("sp_pbe", category="scf", cost_rank=12, pyscf_fn=_pyscf_sp_oracle("pbe"))
def calc_sp_pbe(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, "pbe").run()
    return {"energy_ha": float(mf.e_tot), "converged": bool(mf.converged)}


@register_calc(
    "sp_b3lyp", category="scf", cost_rank=14, pyscf_fn=_pyscf_sp_oracle("b3lyp")
)
def calc_sp_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, "b3lyp").run()
    return {"energy_ha": float(mf.e_tot), "converged": bool(mf.converged)}


@register_calc(
    "sp_pbe0", category="scf", cost_rank=14, pyscf_fn=_pyscf_sp_oracle("pbe0")
)
def calc_sp_pbe0(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, "pbe0").run()
    return {"energy_ha": float(mf.e_tot), "converged": bool(mf.converged)}


@register_calc(
    "sp_r2scan", category="scf", cost_rank=15, pyscf_fn=_pyscf_sp_oracle("r2scan")
)
def calc_sp_r2scan(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, "r2scan").run()
    return {"energy_ha": float(mf.e_tot), "converged": bool(mf.converged)}


@register_calc(
    "sp_m062x", category="scf", cost_rank=16, pyscf_fn=_pyscf_sp_oracle("m06-2x")
)
def calc_sp_m062x(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, "m06-2x").run()
    return {"energy_ha": float(mf.e_tot), "converged": bool(mf.converged)}


@register_calc("sp_b3lyp_d3bj", category="scf", cost_rank=15)
def calc_sp_b3lyp_d3bj(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, "b3lyp").dispersion("d3bj").run()
    return {
        "energy_ha": float(mf.e_tot),
        "e_disp_ha": float(mf.e_disp),
        "converged": bool(mf.converged),
    }


@register_calc(
    "sp_cam_b3lyp",
    category="scf",
    cost_rank=16,
    pyscf_fn=_pyscf_sp_oracle("cam-b3lyp"),
)
def calc_sp_cam_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, "cam-b3lyp").run()
    return {"energy_ha": float(mf.e_tot), "converged": bool(mf.converged)}


@register_calc(
    "sp_wb97xd", category="scf", cost_rank=16, pyscf_fn=_pyscf_sp_oracle("wb97xd")
)
def calc_sp_wb97xd(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, "wb97xd").run()
    return {"energy_ha": float(mf.e_tot), "converged": bool(mf.converged)}


@register_calc(
    "sp_roks_b3lyp",
    category="scf",
    applies=lambda m: m.spin > 0,
    cost_rank=17,
    pyscf_fn=_pyscf_roks_oracle("b3lyp"),
)
def calc_sp_roks_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = gdft.dft.ROKS(mol, xc="b3lyp").run()
    return {"energy_ha": float(mf.e_tot), "converged": bool(mf.converged)}


@register_calc(
    "sp_b3lyp_diffuse",
    category="scf",
    applies=lambda m: "ecp" not in m.tags,
    cost_rank=18,
    pyscf_fn=_pyscf_sp_diffuse_oracle,
)
def calc_sp_b3lyp_diffuse(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mol_d = gdft.M(
        atom=spec.atoms,
        basis="def2-tzvpd",
        charge=spec.charge,
        spin=spec.spin,
        ecp=spec.extra.get("ecp"),
        unit="Angstrom",
    )
    mf = _make_mf(mol_d, "b3lyp").run()
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged),
        "nao": int(mol_d.nao),
    }


# Analytic nuclear gradients.
@register_calc(
    "grad_hf",
    category="grad",
    applies=lambda m: m.natm >= 2,
    cost_rank=20,
    pyscf_fn=_pyscf_grad_oracle(None),
)
def calc_grad_hf(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, None).run()
    g = mf.Gradients().kernel()
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged),
        "grad_rms": float(np.sqrt(np.mean(g * g))),
        "grad_max": float(np.max(np.abs(g))),
    }


@register_calc(
    "grad_pbe",
    category="grad",
    applies=lambda m: m.natm >= 2,
    cost_rank=22,
    pyscf_fn=_pyscf_grad_oracle("pbe"),
)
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
    "grad_b3lyp",
    category="grad",
    applies=lambda m: m.natm >= 2,
    cost_rank=24,
    pyscf_fn=_pyscf_grad_oracle("b3lyp"),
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


@register_calc(
    "grad_r2scan",
    category="grad",
    applies=lambda m: m.natm >= 2,
    cost_rank=25,
    pyscf_fn=_pyscf_grad_oracle("r2scan"),
)
def calc_grad_r2scan(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, "r2scan").run()
    g = mf.Gradients().kernel()
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged),
        "grad_rms": float(np.sqrt(np.mean(g * g))),
        "grad_max": float(np.max(np.abs(g))),
    }


@register_calc(
    "grad_wb97xd",
    category="grad",
    applies=lambda m: m.natm >= 2,
    cost_rank=26,
    pyscf_fn=_pyscf_grad_oracle("wb97xd"),
)
def calc_grad_wb97xd(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, "wb97xd").run()
    g = mf.Gradients().kernel()
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged),
        "grad_rms": float(np.sqrt(np.mean(g * g))),
        "grad_max": float(np.max(np.abs(g))),
    }


@register_calc(
    "grad_b3lyp_d3bj", category="grad", applies=lambda m: m.natm >= 2, cost_rank=25
)
def calc_grad_b3lyp_d3bj(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, "b3lyp").dispersion("d3bj").run()
    g = mf.Gradients().kernel()
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged),
        "grad_rms": float(np.sqrt(np.mean(g * g))),
        "grad_max": float(np.max(np.abs(g))),
    }


# Geometry optimization, transition-state search, relaxed scans, and IRC following.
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


@register_calc(
    "opt_freq_b3lyp",
    category="opt",
    applies=lambda m: m.natm >= 2,
    cost_rank=65,
    pyscf_fn=_pyscf_opt_freq_b3lyp_oracle,
)
def calc_opt_freq_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, "b3lyp")
    opt = gdft.geomopt.Optimizer(mf, max_steps=40).run()
    mol_eq = opt.mol_eq
    assert mol_eq is not None
    mf_eq = _make_mf(mol_eq, "b3lyp").run()
    h = mf_eq.Hessian()
    h.kernel()
    out = _freq_metrics(h)
    out.update(
        {
            "opt_converged": bool(opt.converged),
            "nsteps": int(opt.nsteps),
            "grad_max": float(opt.grad_max),
        }
    )
    return out


@register_calc(
    "opt_ase_pbe",
    category="opt",
    applies=lambda m: m.natm >= 2 and "ecp" not in m.tags,
    cost_rank=47,
    pyscf_fn=_pyscf_opt_ase_pbe_oracle,
)
def calc_opt_ase_pbe(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    from ase import Atoms
    from ase.optimize import BFGS
    from ase.units import Hartree

    symbols = []
    positions = []
    for ln in spec.atoms.strip().splitlines():
        parts = ln.strip().split()
        if parts:
            symbols.append(parts[0])
            positions.append([float(parts[1]), float(parts[2]), float(parts[3])])
    atoms = Atoms(symbols=symbols, positions=positions)
    atoms.calc = gdft.ase.GDFTCalculator(
        xc="pbe", basis=mol.basis, charge=mol.charge, spin=mol.spin, nthreads=0
    )
    dyn = BFGS(atoms, logfile=None, trajectory=None)
    converged = bool(dyn.run(fmax=5e-2, steps=25))
    forces = atoms.get_forces()
    fmax_ev_ang = float(np.max(np.linalg.norm(forces, axis=1)))
    return {
        "energy_ha": float(atoms.get_potential_energy() / Hartree),
        "converged": converged,
        "nsteps": int(dyn.nsteps),
        "fmax_ev_ang": fmax_ev_ang,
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


@register_calc(
    "scan_b3lyp", category="opt", applies=lambda m: m.natm >= 2, cost_rank=58
)
def calc_scan_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, "b3lyp")
    mods = [gdft.geomopt.bond_scan_mod(0, 1, 3, 0.05)]
    _, e_pts = gdft.geomopt.Scan(mf, mods, relaxed=True).kernel()
    return {"energy_ha": float(e_pts[-1]) if len(e_pts) else None, "npts": len(e_pts)}


# Analytic nuclear Hessians, harmonic vibrational frequencies, and thermochemistry.
@register_calc(
    "freq_hf",
    category="hess",
    applies=lambda m: m.natm >= 2,
    cost_rank=48,
    pyscf_fn=_pyscf_freq_oracle(None),
)
def calc_freq_hf(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, None).run()
    h = mf.Hessian()
    h.kernel()
    return _freq_metrics(h)


@register_calc(
    "freq_pbe",
    category="hess",
    applies=lambda m: m.natm >= 2,
    cost_rank=50,
    pyscf_fn=_pyscf_freq_oracle("pbe"),
)
def calc_freq_pbe(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, "pbe").run()
    h = mf.Hessian()
    h.kernel()
    return _freq_metrics(h)


@register_calc(
    "freq_b3lyp",
    category="hess",
    applies=lambda m: m.natm >= 2,
    cost_rank=52,
    pyscf_fn=_pyscf_freq_oracle("b3lyp"),
)
def calc_freq_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, "b3lyp").run()
    h = mf.Hessian()
    h.kernel()
    return _freq_metrics(h)


@register_calc(
    "freq_r2scan",
    category="hess",
    applies=lambda m: m.natm >= 2,
    cost_rank=54,
    pyscf_fn=_pyscf_freq_oracle("r2scan"),
)
def calc_freq_r2scan(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, "r2scan").run()
    h = mf.Hessian()
    h.kernel()
    return _freq_metrics(h)


@register_calc(
    "freq_cam_b3lyp",
    category="hess",
    applies=lambda m: m.natm >= 2,
    cost_rank=55,
    pyscf_fn=_pyscf_freq_oracle("cam-b3lyp"),
)
def calc_freq_cam_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, "cam-b3lyp").run()
    h = mf.Hessian()
    h.kernel()
    return _freq_metrics(h)


# Linear-response excited states via TDA, TDDFT (singlets and triplets), and TD gradients.
@register_calc(
    "tda_b3lyp",
    category="td",
    cost_rank=32,
    pyscf_fn=_pyscf_td_oracle("b3lyp", tda=True, triplet=False),
)
def calc_tda_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, "b3lyp").run()
    td = gdft.tdscf.TDA(mf, nstates=3).run()
    e_ha = td.e
    e_ev = e_ha * _HA_TO_EV if e_ha is not None else None
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(td.converged),
        "nstates": len(e_ev) if e_ev is not None else 0,
        "exc_ev_0": float(e_ev[0]) if e_ev is not None and len(e_ev) > 0 else None,
    }


@register_calc(
    "tda_triplet_b3lyp",
    category="td",
    applies=lambda m: m.spin == 0,
    cost_rank=33,
    pyscf_fn=_pyscf_td_oracle("b3lyp", tda=True, triplet=True),
)
def calc_tda_triplet_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, "b3lyp").run()
    td = gdft.tdscf.TDA(mf, nstates=3, singlet=False, triplet=True).run()
    e_ha = td.e
    e_ev = e_ha * _HA_TO_EV if e_ha is not None else None
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(td.converged),
        "nstates": len(e_ev) if e_ev is not None else 0,
        "exc_ev_0": float(e_ev[0]) if e_ev is not None and len(e_ev) > 0 else None,
    }


@register_calc(
    "tddft_b3lyp",
    category="td",
    cost_rank=36,
    pyscf_fn=_pyscf_td_oracle("b3lyp", tda=False, triplet=False),
)
def calc_tddft_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, "b3lyp").run()
    td = gdft.tdscf.TDDFT(mf, nstates=3).run()
    e_ha = td.e
    e_ev = e_ha * _HA_TO_EV if e_ha is not None else None
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(td.converged),
        "nstates": len(e_ev) if e_ev is not None else 0,
        "exc_ev_0": float(e_ev[0]) if e_ev is not None and len(e_ev) > 0 else None,
    }


@register_calc(
    "tddft_pbe0",
    category="td",
    cost_rank=36,
    pyscf_fn=_pyscf_td_oracle("pbe0", tda=False, triplet=False),
)
def calc_tddft_pbe0(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, "pbe0").run()
    td = gdft.tdscf.TDDFT(mf, nstates=3).run()
    e_ha = td.e
    e_ev = e_ha * _HA_TO_EV if e_ha is not None else None
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(td.converged),
        "nstates": len(e_ev) if e_ev is not None else 0,
        "exc_ev_0": float(e_ev[0]) if e_ev is not None and len(e_ev) > 0 else None,
    }


@register_calc(
    "tddft_triplet_b3lyp",
    category="td",
    applies=lambda m: m.spin == 0,
    cost_rank=37,
    pyscf_fn=_pyscf_td_oracle("b3lyp", tda=False, triplet=True),
)
def calc_tddft_triplet_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, "b3lyp").run()
    td = gdft.tdscf.TDDFT(mf, nstates=3, singlet=False, triplet=True).run()
    e_ha = td.e
    e_ev = e_ha * _HA_TO_EV if e_ha is not None else None
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(td.converged),
        "nstates": len(e_ev) if e_ev is not None else 0,
        "exc_ev_0": float(e_ev[0]) if e_ev is not None and len(e_ev) > 0 else None,
    }


@register_calc(
    "tddft_cam_b3lyp",
    category="td",
    cost_rank=38,
    pyscf_fn=_pyscf_td_oracle("cam-b3lyp", tda=False, triplet=False),
)
def calc_tddft_cam_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, "cam-b3lyp").run()
    td = gdft.tdscf.TDDFT(mf, nstates=3).run()
    e_ha = td.e
    e_ev = e_ha * _HA_TO_EV if e_ha is not None else None
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(td.converged),
        "nstates": len(e_ev) if e_ev is not None else 0,
        "exc_ev_0": float(e_ev[0]) if e_ev is not None and len(e_ev) > 0 else None,
    }


@register_calc(
    "tda_grad_b3lyp",
    category="td",
    applies=lambda m: m.natm >= 2 and m.spin == 0,
    cost_rank=44,
    pyscf_fn=_pyscf_td_grad_oracle("b3lyp", tda=True),
)
def calc_tda_grad_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, "b3lyp").run()
    g = gdft.grad.Gradients(mf, root=1, root_tda=True).kernel()
    return {
        "energy_ha": float(mf.e_tot),
        "grad_rms": float(np.sqrt(np.mean(g * g))),
        "grad_max": float(np.max(np.abs(g))),
    }


@register_calc(
    "td_grad_b3lyp",
    category="td",
    applies=lambda m: m.natm >= 2 and m.spin == 0,
    cost_rank=46,
    pyscf_fn=_pyscf_td_grad_oracle("b3lyp", tda=False),
)
def calc_td_grad_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, "b3lyp").run()
    g = gdft.grad.Gradients(mf, root=1).kernel()
    return {
        "energy_ha": float(mf.e_tot),
        "grad_rms": float(np.sqrt(np.mean(g * g))),
        "grad_max": float(np.max(np.abs(g))),
    }


# Post-Hartree-Fock correlation and multireference methods.
@register_calc("mp2", category="posthf", cost_rank=40, pyscf_fn=_pyscf_mp2_oracle)
def calc_mp2(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, None).run()
    mp = gdft.mp.MP2(mf).run()
    return {
        "energy_ha": float(mp.e_tot),
        "e_corr_ha": float(mp.e_corr),
        "converged": bool(mp.converged),
    }


@register_calc(
    "grad_mp2",
    category="posthf",
    applies=lambda m: m.natm >= 2 and m.spin == 0,
    cost_rank=45,
    pyscf_fn=_pyscf_grad_mp2_oracle,
)
def calc_grad_mp2(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, None).run()
    mp = gdft.mp.MP2(mf).run()
    g = mp.nuc_grad_method().kernel()
    return {
        "energy_ha": float(mp.e_tot),
        "e_corr_ha": float(mp.e_corr),
        "grad_rms": float(np.sqrt(np.mean(g * g))),
        "grad_max": float(np.max(np.abs(g))),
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


@register_calc("ccsd", category="posthf", cost_rank=70, pyscf_fn=_pyscf_ccsd_oracle)
def calc_ccsd(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, None).run()
    cc = gdft.cc.CCSD(mf).run()
    return {
        "energy_ha": float(cc.e_tot),
        "e_corr_ha": float(cc.e_corr),
        "converged": bool(cc.converged),
    }


@register_calc("ccsd_t", category="posthf", cost_rank=75, pyscf_fn=_pyscf_ccsd_t_oracle)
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


@register_calc(
    "eom_ccsd",
    category="posthf",
    applies=lambda m: m.spin == 0,
    cost_rank=78,
    pyscf_fn=_pyscf_eom_ccsd_oracle,
)
def calc_eom_ccsd(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, None).run()
    cc = gdft.cc.CCSD(mf).run()
    e_ha, _ = cc.eomee_ccsd_singlet(nroots=2)
    e_ev = np.asarray(e_ha, dtype=np.float64) * _HA_TO_EV
    return {
        "energy_ha": float(cc.e_tot),
        "converged": bool(cc.converged),
        "nstates": len(e_ev),
        "exc_ev_0": float(e_ev[0]) if len(e_ev) > 0 else None,
    }


@register_calc(
    "casscf",
    category="posthf",
    applies=lambda m: m.spin == 0,
    cost_rank=62,
    pyscf_fn=_pyscf_casscf_oracle,
)
def calc_casscf(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, None).run()
    ncas, nelecas = _casscf_active_space(mol)
    mc = gdft.mcscf.CASSCF(mf, ncas, nelecas).run()
    return {
        "energy_ha": float(mc.e_tot),
        "converged": bool(mc.converged),
        "ncas": ncas,
        "nelecas": nelecas,
    }


# Implicit continuum solvation models.
@register_calc(
    "pcm_b3lyp",
    category="solv",
    cost_rank=26,
    pyscf_fn=_pyscf_solvent_oracle("b3lyp", "iefpcm"),
)
def calc_pcm_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = gdft.solvent.PCM(_make_mf(mol, "b3lyp"), solvent="water").run()
    return {"energy_ha": float(mf.e_tot), "converged": bool(mf.converged)}


@register_calc(
    "cpcm_b3lyp",
    category="solv",
    cost_rank=26,
    pyscf_fn=_pyscf_solvent_oracle("b3lyp", "cpcm"),
)
def calc_cpcm_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = gdft.solvent.CPCM(_make_mf(mol, "b3lyp"), solvent="water").run()
    return {"energy_ha": float(mf.e_tot), "converged": bool(mf.converged)}


@register_calc("smd_b3lyp", category="solv", cost_rank=27)
def calc_smd_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = gdft.solvent.SMD(_make_mf(mol, "b3lyp"), solvent="water").run()
    return {"energy_ha": float(mf.e_tot), "converged": bool(mf.converged)}


@register_calc(
    "ddcosmo_b3lyp",
    category="solv",
    cost_rank=28,
    pyscf_fn=_pyscf_solvent_oracle("b3lyp", "ddcosmo"),
)
def calc_ddcosmo_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = gdft.solvent.ddCOSMO(_make_mf(mol, "b3lyp"), solvent="water").run()
    return {"energy_ha": float(mf.e_tot), "converged": bool(mf.converged)}


@register_calc(
    "pcm_grad_b3lyp",
    category="solv",
    applies=lambda m: m.natm >= 2,
    cost_rank=35,
    pyscf_fn=_pyscf_pcm_grad_oracle("b3lyp"),
)
def calc_pcm_grad_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = gdft.solvent.PCM(_make_mf(mol, "b3lyp"), solvent="water").run()
    g = mf.Gradients().kernel()
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged),
        "grad_rms": float(np.sqrt(np.mean(g * g))),
        "grad_max": float(np.max(np.abs(g))),
    }


@register_calc(
    "pcm_freq_b3lyp",
    category="solv",
    applies=lambda m: m.natm >= 2,
    cost_rank=56,
    pyscf_fn=_pyscf_pcm_freq_oracle("b3lyp"),
)
def calc_pcm_freq_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = gdft.solvent.PCM(_make_mf(mol, "b3lyp"), solvent="water").run()
    h = mf.Hessian()
    h.kernel()
    return _freq_metrics(h)


# Molecular response, magnetic, electric, and stability properties.
@register_calc(
    "dipole_b3lyp",
    category="prop",
    cost_rank=15,
    pyscf_fn=_pyscf_dipole_oracle("b3lyp"),
)
def calc_dipole_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, "b3lyp").run()
    dip = mf.dip_moment(unit="Debye")
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged),
        "dip_debye": float(np.linalg.norm(dip)),
    }


@register_calc(
    "nmr_b3lyp",
    category="prop",
    applies=lambda m: m.spin == 0,
    cost_rank=38,
    pyscf_fn=_pyscf_nmr_oracle("b3lyp"),
)
def calc_nmr_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, "b3lyp").run()
    iso = gdft.prop.NMR(mf).kernel()
    return {
        "energy_ha": float(mf.e_tot),
        "nmr_iso_mean": float(np.mean(iso)) if len(iso) else None,
    }


@register_calc(
    "polar_hf", category="prop", cost_rank=42, pyscf_fn=_pyscf_polar_oracle(None)
)
def calc_polar_hf(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, None).run()
    pol = gdft.prop.Polarizability(mf).kernel()
    return {
        "energy_ha": float(mf.e_tot),
        "polar_iso": float(np.trace(pol) / 3.0),
    }


@register_calc(
    "polar_b3lyp", category="prop", cost_rank=44, pyscf_fn=_pyscf_polar_oracle("b3lyp")
)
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


@register_calc(
    "stab_hf", category="prop", cost_rank=28, pyscf_fn=_pyscf_stab_oracle(None)
)
def calc_stab_hf(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, None).run()
    status, eig_min = mf.stability(opt=False)
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged),
        "stable": status == 0,
        "stab_status": int(status),
        "eig_min": float(eig_min),
    }


@register_calc(
    "stab_b3lyp", category="prop", cost_rank=30, pyscf_fn=_pyscf_stab_oracle("b3lyp")
)
def calc_stab_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, "b3lyp").run()
    status, eig_min = mf.stability(opt=False)
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged),
        "stable": status == 0,
        "stab_status": int(status),
        "eig_min": float(eig_min),
    }


# Relativistic and semiempirical methods.
@register_calc(
    "x2c_b3lyp", category="rel", cost_rank=22, pyscf_fn=_pyscf_x2c_oracle("b3lyp")
)
def calc_x2c_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = gdft.x2c.sfx2c1e(_make_mf(mol, "b3lyp")).run()
    return {"energy_ha": float(mf.e_tot), "converged": bool(mf.converged)}


@register_calc("dkh2_pbe", category="rel", cost_rank=21)
def calc_dkh2_pbe(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = gdft.x2c.dkh2(_make_mf(mol, "pbe")).run()
    return {"energy_ha": float(mf.e_tot), "converged": bool(mf.converged)}


@register_calc(
    "pm7_sp",
    category="semi",
    applies=lambda m: "tm" not in m.tags and "ecp" not in m.tags,
    cost_rank=5,
)
def calc_pm7_sp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    pm = gdft.semiempirical.PM7(mol).run()
    return {"energy_ha": float(pm.e_tot), "converged": bool(pm.converged)}


def _split_frags(mol: Any, spec: MoleculeSpec) -> tuple[str, str, str, str]:
    """Return (fragA, fragB, fragA_with_ghostB, fragB_with_ghostA) atom strings."""
    n1, n2 = spec.extra["frags"]
    raw = [line.strip() for line in spec.atoms.strip().splitlines() if line.strip()]
    assert len(raw) == n1 + n2, f"Fragment sizes ({n1}, {n2}) != natm ({len(raw)})"
    a_lines, b_lines = raw[:n1], raw[n1:]
    a_ghost = [f"X-{line}" for line in a_lines]
    b_ghost = [f"X-{line}" for line in b_lines]
    return (
        "\n".join(a_lines),
        "\n".join(b_lines),
        "\n".join(a_lines + b_ghost),
        "\n".join(a_ghost + b_lines),
    )


def _cp_gdft(
    mol: gdft.Mole,
    spec: MoleculeSpec,
    method: str,
    *,
    basis: str | None = None,
) -> dict[str, Any]:
    """Run Boys-Bernardi counterpoise BSSE correction for a two-fragment dimer."""
    bas = mol.basis if basis is None else basis
    a_str, b_str, ag_str, bg_str = _split_frags(mol, spec)
    kw: dict[str, Any] = {"basis": bas, "unit": "Angstrom", "verbose": 0}
    if mol.ecp:
        kw["ecp"] = mol.ecp
    m_ab = (
        mol
        if basis is None
        else gdft.M(
            atom=spec.atoms,
            charge=spec.charge,
            spin=spec.spin,
            **kw,
        )
    )

    def _eval(m_obj: gdft.Mole) -> float:
        if method == "hf":
            return float(_make_mf(m_obj, None).run().e_tot)
        if method == "mp2":
            mf = _make_mf(m_obj, None).run()
            return float(gdft.mp.MP2(mf).run().e_tot)
        if method == "ccsdt":
            mf = _make_mf(m_obj, None).run()
            return float(gdft.cc.CCSDT(mf).run().e_tot)
        return float(_make_mf(m_obj, method).run().e_tot)

    e_ab = _eval(m_ab)
    e_a_g = _eval(gdft.M(atom=ag_str, **kw))
    e_b_g = _eval(gdft.M(atom=bg_str, **kw))
    e_a = _eval(gdft.M(atom=a_str, **kw))
    e_b = _eval(gdft.M(atom=b_str, **kw))
    e_int_cp = e_ab - e_a_g - e_b_g
    bsse = (e_a - e_a_g) + (e_b - e_b_g)
    return {
        "energy_ha": e_ab,
        "e_cp_ha": float(e_ab + bsse),
        "e_int_cp_ha": float(e_int_cp),
        "bsse_ha": float(bsse),
        "nao": int(m_ab.nao),
    }


def _pyscf_cp_oracle(
    method: str,
    *,
    basis: str | None = None,
) -> Callable[[Any, MoleculeSpec], dict[str, Any]]:
    def _oracle(m: Any, spec: MoleculeSpec) -> dict[str, Any]:
        from pyscf import cc, gto, mp

        bas = m.basis if basis is None else basis
        a_str, b_str, ag_str, bg_str = _split_frags(m, spec)
        kw: dict[str, Any] = {"basis": bas, "unit": "Angstrom", "verbose": 0}
        if spec.extra.get("ecp"):
            kw["ecp"] = spec.extra["ecp"]
        m_ab = (
            m
            if basis is None
            else gto.M(
                atom=spec.atoms,
                charge=spec.charge,
                spin=spec.spin,
                **kw,
            )
        )

        def _eval(pm: Any) -> float:
            if method == "hf":
                return float(_pyscf_mf(pm, spec, None, df=True).run().e_tot)
            if method == "mp2":
                mf = _pyscf_mf(pm, spec, None, df=True).run()
                return float(mp.MP2(mf).run().e_tot)
            if method == "ccsdt":
                mf = _pyscf_mf(pm, spec, None, df=False).run()
                mycc = cc.CCSD(mf).run()
                return float(mycc.e_tot + mycc.ccsd_t())
            return float(_pyscf_mf(pm, spec, method, df=True).run().e_tot)

        e_ab = _eval(m_ab)
        e_a_g = _eval(gto.M(atom=ag_str, **kw))
        e_b_g = _eval(gto.M(atom=bg_str, **kw))
        e_a = _eval(gto.M(atom=a_str, **kw))
        e_b = _eval(gto.M(atom=b_str, **kw))
        bsse = (e_a - e_a_g) + (e_b - e_b_g)
        return {
            "energy_ha": e_ab,
            "e_cp_ha": float(e_ab + bsse),
            "e_int_cp_ha": float(e_ab - e_a_g - e_b_g),
            "bsse_ha": float(bsse),
        }

    return _oracle


@register_calc(
    "cp_hf",
    category="nc",
    applies=lambda m: "frags" in m.extra and m.spin == 0,
    cost_rank=24,
    pyscf_fn=_pyscf_cp_oracle("hf"),
)
def calc_cp_hf(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    return _cp_gdft(mol, spec, "hf")


@register_calc(
    "cp_b3lyp",
    category="nc",
    applies=lambda m: "frags" in m.extra and m.spin == 0,
    cost_rank=28,
    pyscf_fn=_pyscf_cp_oracle("b3lyp"),
)
def calc_cp_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    return _cp_gdft(mol, spec, "b3lyp")


@register_calc(
    "cp_mp2",
    category="nc",
    applies=lambda m: "frags" in m.extra and m.spin == 0,
    cost_rank=52,
    pyscf_fn=_pyscf_cp_oracle("mp2"),
)
def calc_cp_mp2(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    return _cp_gdft(mol, spec, "mp2")


@register_calc(
    "freq_mp2",
    category="hess",
    applies=lambda m: m.natm >= 2,
    cost_rank=64,
    pyscf_fn=_pyscf_freq_mp2_oracle,
)
def calc_freq_mp2(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, None).run()
    mp = gdft.mp.MP2(mf).run()
    h = mp.Hessian().run()
    return _freq_metrics(h)


def _opt_freq_mp2(
    mol: gdft.Mole,
    spec: MoleculeSpec,
    *,
    basis: str | None = None,
    max_steps: int = 30,
) -> dict[str, Any]:
    """Run ASE BFGS MP2 geometry optimization followed by analytic MP2 frequencies."""
    from ase import Atoms
    from ase.calculators.calculator import Calculator, all_changes
    from ase.optimize import BFGS
    from ase.units import Bohr, Hartree

    bas = mol.basis if basis is None else basis
    ecp = spec.extra.get("ecp")

    class _MP2Calc(Calculator):
        implemented_properties: ClassVar[list[str]] = ["energy", "forces"]

        def calculate(
            self,
            atoms: Any = None,
            properties: list[str] | None = None,
            system_changes: Any = all_changes,
        ) -> None:
            super().calculate(atoms, properties or ["energy"], system_changes)
            astr = "\n".join(
                f"{sym} {pos[0]:.10f} {pos[1]:.10f} {pos[2]:.10f}"
                for sym, pos in zip(
                    atoms.get_chemical_symbols(), atoms.get_positions(), strict=True
                )
            )
            mc = gdft.M(
                atom=astr,
                basis=bas,
                charge=spec.charge,
                spin=spec.spin,
                ecp=ecp,
                unit="Angstrom",
                verbose=0,
            )
            mf = _make_mf(mc, None).run()
            mp = gdft.mp.MP2(mf).run()
            g = mp.nuc_grad_method().kernel()
            self.results["energy"] = float(mp.e_tot) * Hartree
            self.results["forces"] = -np.asarray(g, dtype=np.float64) * (Hartree / Bohr)

    symbols = []
    positions = []
    for ln in spec.atoms.strip().splitlines():
        parts = ln.strip().split()
        if parts:
            symbols.append(parts[0])
            positions.append([float(parts[1]), float(parts[2]), float(parts[3])])
    atoms = Atoms(symbols=symbols, positions=positions)
    atoms.calc = _MP2Calc()
    dyn = BFGS(atoms, logfile=None, trajectory=None)
    opt_conv = bool(dyn.run(fmax=5e-2, steps=max_steps))
    forces = atoms.get_forces()
    fmax_ev_ang = float(np.max(np.linalg.norm(forces, axis=1)))
    eq_str = "\n".join(
        f"{sym} {pos[0]:.10f} {pos[1]:.10f} {pos[2]:.10f}"
        for sym, pos in zip(
            atoms.get_chemical_symbols(), atoms.get_positions(), strict=True
        )
    )
    mol_eq = gdft.M(
        atom=eq_str,
        basis=bas,
        charge=spec.charge,
        spin=spec.spin,
        ecp=ecp,
        unit="Angstrom",
        verbose=0,
    )
    mf_eq = _make_mf(mol_eq, None).run()
    mp_eq = gdft.mp.MP2(mf_eq).run()
    h = mp_eq.Hessian().run()
    out = _freq_metrics(h)
    out.update(
        {
            "opt_converged": opt_conv,
            "nsteps": int(dyn.nsteps),
            "fmax_ev_ang": fmax_ev_ang,
            "nao": int(mol_eq.nao),
        }
    )
    return out


@register_calc(
    "cp_ccsdt",
    category="nc",
    applies=lambda m: "frags" in m.extra and m.spin == 0,
    cost_rank=82,
    pyscf_fn=_pyscf_cp_oracle("ccsdt"),
)
def calc_cp_ccsdt(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    return _cp_gdft(mol, spec, "ccsdt")


@register_calc(
    "opt_freq_mp2",
    category="opt",
    applies=lambda m: m.natm >= 2 and m.spin == 0 and "ecp" not in m.tags,
    cost_rank=72,
)
def calc_opt_freq_mp2(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    return _opt_freq_mp2(mol, spec)


# Production G16 20261201 basis-specific benchmarks (gated via tag:prod / tag:g16_20261201).
@register_calc(
    "cp_hf_aug_tz",
    category="nc",
    tags=("prod", "g16_20261201"),
    applies=lambda m: "frags" in m.extra and m.spin == 0 and "g16_20261201" in m.tags,
    default_timeout=600.0,
    cost_rank=68,
    pyscf_fn=_pyscf_cp_oracle("hf", basis="aug-cc-pvtz"),
)
def calc_cp_hf_aug_tz(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    return _cp_gdft(mol, spec, "hf", basis="aug-cc-pvtz")


@register_calc(
    "cp_b3lyp_aug_tz",
    category="nc",
    tags=("prod", "g16_20261201"),
    applies=lambda m: "frags" in m.extra and m.spin == 0 and "g16_20261201" in m.tags,
    default_timeout=900.0,
    cost_rank=74,
    pyscf_fn=_pyscf_cp_oracle("b3lyp", basis="aug-cc-pvtz"),
)
def calc_cp_b3lyp_aug_tz(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    return _cp_gdft(mol, spec, "b3lyp", basis="aug-cc-pvtz")


@register_calc(
    "cp_mp2_aug_dz",
    category="nc",
    tags=("prod", "g16_20261201"),
    applies=lambda m: "frags" in m.extra and m.spin == 0 and "g16_20261201" in m.tags,
    default_timeout=600.0,
    cost_rank=76,
    pyscf_fn=_pyscf_cp_oracle("mp2", basis="aug-cc-pvdz"),
)
def calc_cp_mp2_aug_dz(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    return _cp_gdft(mol, spec, "mp2", basis="aug-cc-pvdz")


@register_calc(
    "cp_ccsdt_aug_dz",
    category="nc",
    tags=("prod", "g16_20261201"),
    applies=lambda m: "frags" in m.extra and m.spin == 0 and "g16_20261201" in m.tags,
    default_timeout=3600.0,
    cost_rank=95,
    pyscf_fn=_pyscf_cp_oracle("ccsdt", basis="aug-cc-pvdz"),
)
def calc_cp_ccsdt_aug_dz(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    return _cp_gdft(mol, spec, "ccsdt", basis="aug-cc-pvdz")


@register_calc(
    "grad_mp2_tz",
    category="posthf",
    tags=("prod", "g16_20261201"),
    applies=lambda m: (
        m.natm >= 2
        and m.spin == 0
        and "g16_20261201" in m.tags
        and "frags" not in m.extra
    ),
    default_timeout=600.0,
    cost_rank=66,
)
def calc_grad_mp2_tz(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mol_tz = gdft.M(
        atom=spec.atoms,
        basis="cc-pvtz",
        charge=spec.charge,
        spin=spec.spin,
        ecp=spec.extra.get("ecp"),
        unit="Angstrom",
        verbose=0,
    )
    mf = _make_mf(mol_tz, None).run()
    mp = gdft.mp.MP2(mf).run()
    g = mp.nuc_grad_method().kernel()
    return {
        "energy_ha": float(mp.e_tot),
        "e_corr_ha": float(mp.e_corr),
        "grad_rms": float(np.sqrt(np.mean(g * g))),
        "grad_max": float(np.max(np.abs(g))),
        "nao": int(mol_tz.nao),
    }


@register_calc(
    "opt_freq_mp2_tz",
    category="opt",
    tags=("prod", "g16_20261201"),
    applies=lambda m: (
        m.natm >= 2
        and m.spin == 0
        and "g16_20261201" in m.tags
        and "frags" not in m.extra
    ),
    default_timeout=3600.0,
    cost_rank=90,
)
def calc_opt_freq_mp2_tz(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    return _opt_freq_mp2(mol, spec, basis="cc-pvtz")
