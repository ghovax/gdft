"""Python FFI calculation suite automatically propagated across all registered molecules."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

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

    tag_set = frozenset(tags)
    allow_inter = "intermediate_scale" in tag_set
    allow_front = "frontier_scale" in tag_set
    allow_c1 = "c1_asym" in tag_set
    orig_applies = applies

    def _scoped_applies(mol: MoleculeSpec) -> bool:
        if "intermediate_scale" in mol.tags and not allow_inter:
            return False
        if "frontier_scale" in mol.tags and not allow_front:
            return False
        if "c1_asym" in mol.tags and not allow_c1:
            return False
        if "c1_asym" in mol.tags and "pbc" in mol.tags and "pbc" not in tag_set:
            return False
        return True if orig_applies is None else bool(orig_applies(mol))

    def _wrap(
        fn: Callable[[Any, MoleculeSpec], dict[str, Any]],
    ) -> Callable[[Any, MoleculeSpec], dict[str, Any]]:
        CALCULATIONS.append(
            CalcSpec(
                name=name,
                category=category,
                fn=fn,
                tags=tag_set,
                applies=_scoped_applies,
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
        e_ev = np.asarray(e_ha, dtype=np.float64) * gdft._units.HARTREE_EV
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
    e_ev = np.asarray(e_ha, dtype=np.float64) * gdft._units.HARTREE_EV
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


@register_calc(
    "sp_pbe",
    category="scf",
    tags=("intermediate_scale", "c1_asym"),
    cost_rank=12,
    pyscf_fn=_pyscf_sp_oracle("pbe"),
)
def calc_sp_pbe(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, "pbe").run()
    return {"energy_ha": float(mf.e_tot), "converged": bool(mf.converged)}


@register_calc(
    "sp_b3lyp",
    category="scf",
    tags=("c1_asym",),
    cost_rank=14,
    pyscf_fn=_pyscf_sp_oracle("b3lyp"),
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
    tags=("intermediate_scale",),
    applies=lambda m: (
        m.natm >= 2 and ("intermediate_scale" not in m.tags or m.natm <= 120)
    ),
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
    tags=("c1_asym",),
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
    tags=("c1_asym",),
    applies=lambda m: (
        m.natm >= 2 and ("c1_asym" not in m.tags or m.name == "s_2_ph_propanoic_c1")
    ),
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
    atoms.calc = gdft.GDFTCalculator(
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
    e_ev = e_ha * gdft._units.HARTREE_EV if e_ha is not None else None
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
    e_ev = e_ha * gdft._units.HARTREE_EV if e_ha is not None else None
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
    e_ev = e_ha * gdft._units.HARTREE_EV if e_ha is not None else None
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(td.converged),
        "nstates": len(e_ev) if e_ev is not None else 0,
        "exc_ev_0": float(e_ev[0]) if e_ev is not None and len(e_ev) > 0 else None,
    }


_TD_RIS_MOLS = frozenset({"l_tryptophan", "caffeine", "azulene", "p_nitroaniline"})


@register_calc(
    "tda_ris_b3lyp",
    category="td",
    tags=("c1_asym",),
    applies=lambda m: m.name in _TD_RIS_MOLS,
    cost_rank=34,
)
def calc_tda_ris_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, "b3lyp").run()
    td = gdft.tdscf.TDA(mf, nstates=3, ris=True).run()
    e_ha = td.e
    e_ev = e_ha * gdft._units.HARTREE_EV if e_ha is not None else None
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged and td.converged),
        "nstates": len(e_ev) if e_ev is not None else 0,
        "exc_ev_0": float(e_ev[0]) if e_ev is not None and len(e_ev) > 0 else None,
    }


@register_calc(
    "tddft_ris_b3lyp",
    category="td",
    tags=("c1_asym",),
    applies=lambda m: m.name in _TD_RIS_MOLS,
    cost_rank=35,
)
def calc_tddft_ris_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, "b3lyp").run()
    td = gdft.tdscf.TDDFT(mf, nstates=3, ris=True).run()
    e_ha = td.e
    e_ev = e_ha * gdft._units.HARTREE_EV if e_ha is not None else None
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged and td.converged),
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
    e_ev = e_ha * gdft._units.HARTREE_EV if e_ha is not None else None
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
    e_ev = e_ha * gdft._units.HARTREE_EV if e_ha is not None else None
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
    e_ev = e_ha * gdft._units.HARTREE_EV if e_ha is not None else None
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
    mp = gdft.mp.MP2(_make_mf(mol, None)).run()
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


@register_calc(
    "ccsd_t",
    category="posthf",
    tags=("c1_asym",),
    applies=lambda m: (
        "c1_asym" not in m.tags or m.name in ("chfcl_oh_c1", "s_2_f_butanol_c1")
    ),
    cost_rank=75,
    pyscf_fn=_pyscf_ccsd_t_oracle,
)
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
    tags=("c1_asym",),
    applies=lambda m: (
        m.spin == 0
        and (
            m.name == "s_2_f_3_mefuran_c1"
            or not (
                "c1_asym" in m.tags
                and (m.natm > 6 or "ecp" in m.tags or "pbc" in m.tags)
            )
        )
    ),
    cost_rank=78,
    pyscf_fn=_pyscf_eom_ccsd_oracle,
)
def calc_eom_ccsd(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    mf = _make_mf(mol, None).run()
    cc = gdft.cc.CCSD(mf).run()
    e_ha, _ = cc.eomee_ccsd_singlet(nroots=2)
    e_ev = np.asarray(e_ha, dtype=np.float64) * gdft._units.HARTREE_EV
    return {
        "energy_ha": float(cc.e_tot),
        "converged": bool(cc.converged),
        "nstates": len(e_ev),
        "exc_ev_0": float(e_ev[0]) if len(e_ev) > 0 else None,
    }


@register_calc(
    "casscf",
    category="posthf",
    tags=("c1_asym",),
    applies=lambda m: (
        m.spin == 0 and ("c1_asym" not in m.tags or "multireference" in m.tags)
    ),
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
    "x2c_b3lyp",
    category="rel",
    tags=("rel", "c1_asym"),
    applies=lambda m: "c1_asym" not in m.tags or "rel" in m.tags,
    cost_rank=22,
    pyscf_fn=_pyscf_x2c_oracle("b3lyp"),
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
    tags=("semi", "nddo", "intermediate_scale", "frontier_scale", "c1_asym"),
    applies=lambda m: (
        m.natm <= 768
        and "tm" not in m.tags
        and "ecp" not in m.tags
        and m.name != "prot_ligand_460_c1"
    ),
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
            mf = _make_mf(m_obj, None)
            return float(gdft.mp.MP2(mf).run().e_tot)
        if method == "ccsdt":
            mf = _make_mf(m_obj, None)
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
    mp = gdft.mp.MP2(_make_mf(mol_tz, None)).run()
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


def _has_core_atom(spec: MoleculeSpec) -> bool:
    heavy = {
        "C",
        "N",
        "O",
        "F",
        "Ne",
        "Na",
        "Mg",
        "Al",
        "Si",
        "P",
        "S",
        "Cl",
        "Ar",
        "K",
        "Ca",
        "Sc",
        "Ti",
        "V",
        "Cr",
        "Mn",
        "Fe",
        "Co",
        "Ni",
        "Cu",
        "Zn",
        "Ga",
        "Ge",
        "As",
        "Se",
        "Br",
        "Kr",
    }
    for line in spec.atoms.strip().splitlines():
        parts = line.split()
        if parts and parts[0] in heavy:
            return True
    return False


def _analytic_upf(
    symbol: str,
    z_val: float,
    r_loc: float,
    c1: float,
    rs_beta: float,
    d00_ry: float,
    rp_beta: float,
    d11_ry: float,
    nmesh: int = 201,
    rmax: float = 5.0,
) -> str:
    import math

    r = np.linspace(0.0, rmax, nmesh)
    rab = np.full(nmesh, rmax / (nmesh - 1))
    v_loc_ha = np.empty(nmesh, dtype=np.float64)
    for i, rv in enumerate(r):
        erf_ov_r = (
            math.erf(rv / (math.sqrt(2.0) * r_loc)) / rv
            if rv > 1.0e-12
            else 2.0 / (math.sqrt(math.pi) * math.sqrt(2.0) * r_loc)
        )
        v_loc_ha[i] = -z_val * erf_ov_r + c1 * math.exp(-0.5 * (rv / r_loc) ** 2)
    v_loc_ry = 2.0 * v_loc_ha
    beta_s = r * np.exp(-0.5 * (r / rs_beta) ** 2)
    beta_s /= math.sqrt(float(np.trapezoid(beta_s**2, r)))
    beta_p = (r**2) * np.exp(-0.5 * (r / rp_beta) ** 2)
    beta_p /= math.sqrt(float(np.trapezoid(beta_p**2, r)))
    rho_at = (
        4.0
        * math.pi
        * (r**2)
        * (z_val / (math.pi**1.5 * r_loc**3))
        * np.exp(-((r / r_loc) ** 2))
    )

    def _fmt(arr: np.ndarray) -> str:
        return " ".join(f"{x:.14e}" for x in arr)

    return (
        '<UPF version="2.0.1">\n'
        f'  <PP_HEADER element="{symbol}" z_valence="{z_val:.6f}" l_max="1" '
        f'mesh_size="{nmesh}" number_of_proj="2" is_paw="F" is_ultrasoft="F"/>\n'
        "  <PP_MESH>\n"
        f"    <PP_R>{_fmt(r)}</PP_R>\n"
        f"    <PP_RAB>{_fmt(rab)}</PP_RAB>\n"
        "  </PP_MESH>\n"
        f"  <PP_LOCAL>{_fmt(v_loc_ry)}</PP_LOCAL>\n"
        "  <PP_NONLOCAL>\n"
        f'    <PP_BETA.1 index="1" angular_momentum="0" cutoff_radius_index="{nmesh}">{_fmt(beta_s)}</PP_BETA.1>\n'
        f'    <PP_BETA.2 index="2" angular_momentum="1" cutoff_radius_index="{nmesh}">{_fmt(beta_p)}</PP_BETA.2>\n'
        f"    <PP_DIJ>{d00_ry:.14e} 0.0 0.0 {d11_ry:.14e}</PP_DIJ>\n"
        "  </PP_NONLOCAL>\n"
        f"  <PP_RHOATOM>{_fmt(rho_at)}</PP_RHOATOM>\n"
        "</UPF>\n"
    )


def _pbc_cell(spec: MoleculeSpec, *, basis: str = "sto-3g") -> Any:
    from gdft.pbc.gto import Cell

    a_bohr = spec.extra["a_bohr"]
    atoms_bohr = spec.extra["atoms_bohr"]
    return Cell(
        atom=atoms_bohr,
        a=a_bohr,
        basis=basis,
        spin=spec.spin,
        unit="Bohr",
        pbc_nk=1,
    ).build()


def _pyscf_dhf(pm: Any, _spec: MoleculeSpec) -> dict[str, Any]:
    from pyscf import scf as pscf

    mf = pscf.DHF(pm).run()
    return {"energy_ha": float(mf.e_tot)}


@register_calc(
    "dcb_4c",
    category="rel",
    tags=("rel", "c1_asym"),
    applies=lambda m: (
        m.spin == 0
        and m.natm <= 4
        and "pbc" not in m.tags
        and "ecp" not in m.tags
        and ("c1_asym" not in m.tags or "rel" in m.tags)
    ),
    cost_rank=62,
    pyscf_fn=_pyscf_dhf,
)
def calc_dcb_4c(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Four-component Dirac-Coulomb SCF via gdft.x2c.DHF."""
    mf = gdft.x2c.DHF(mol).run()
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged),
        "n2c": int(len(mf.mo_energy) // 2),
    }


@register_calc(
    "x2c_pce_prop",
    category="rel",
    tags=("rel", "c1_asym"),
    applies=lambda m: (
        m.spin == 0
        and m.natm <= 4
        and "pbc" not in m.tags
        and "ecp" not in m.tags
        and ("c1_asym" not in m.tags or "rel" in m.tags)
    ),
    cost_rank=58,
)
def calc_x2c_pce_prop(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Picture-change-free 2c spinor X2C decoupling and dipole operator transform."""
    import scipy.linalg as la

    dec = gdft.x2c.x2c_spinor_decouple(mol)
    hx = np.asarray(dec["hcore"], dtype=np.complex128)
    s_m = np.asarray(dec["ovlp"], dtype=np.complex128)
    n2c = int(s_m.shape[0])
    evx, cx = la.eigh(hx, s_m)
    ne = int(mol.nelectron)
    dmx = cx[:, :ne] @ cx[:, :ne].conj().T
    o_ll = np.asarray(s_m, dtype=np.complex128)
    z0 = np.zeros((n2c, n2c), dtype=np.complex128)
    o_pce = gdft.x2c.x2c_spinor_pce_transform(mol, o_ll, z0, z0, z0)
    ne_ll_pce = float(np.trace(dmx @ o_pce).real)
    return {
        "energy_ha": float(np.sum(evx[:ne].real)),
        "n2c": n2c,
        "ne_ll_pce": ne_ll_pce,
    }


@register_calc(
    "pw_kb_ibz",
    category="pbc",
    tags=("pbc",),
    applies=lambda m: "pbc" in m.tags and "element" in m.extra,
    cost_rank=64,
)
def calc_pw_kb_ibz(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Plane-wave DFT with Kleinman-Bylander UPF projectors and IBZ symmetry."""
    from gdft.pbc.pw import PWDFT, ibz_reduce

    elem = str(spec.extra["element"])
    lat = np.asarray(spec.extra["a_bohr"], dtype=np.float64)
    atoms = spec.extra["atoms_bohr"]
    if elem == "Si":
        upf_str = _analytic_upf("Si", 4.0, 0.65, 1.2, 0.70, 0.8, 0.75, 0.4)
        nbands = 8
        sigma = 1.0e-3
    elif elem == "Al":
        upf_str = _analytic_upf("Al", 3.0, 0.70, 0.9, 0.75, 0.6, 0.80, 0.3)
        nbands = 6
        sigma = 1.0e-2
    else:
        upf_str = _analytic_upf(elem, 2.0, 0.55, 0.6, 0.60, 0.4, 0.65, 0.2)
        nbands = 4
        sigma = 1.0e-3
    nk = (3, 3, 3)
    _nsym, ibz_k, _ibz_w, _kmap = ibz_reduce(lat, atoms, nk)
    pw = PWDFT(
        lat,
        atoms,
        ecut=5.0,
        nfft=(12, 12, 12),
        nk=nk,
        nbands=nbands,
        xc="lda",
        sigma=sigma,
        upf={elem: upf_str},
        use_sym=True,
        tol_e=1.0e-10,
        tol_rho=1.0e-8,
        calc_stress=True,
        nthreads=2,
    ).run()
    raw_stress = pw.stress() if callable(pw.stress) else pw.stress
    if raw_stress is not None:
        st = np.asarray(raw_stress, dtype=np.float64)
        tr = float(np.trace(st)) if st.ndim == 2 else float(st[0] + st[1] + st[2])
        pressure_gpa = -tr / 3.0 * gdft._units.AU_GPA
    else:
        pressure_gpa = 0.0
    return {
        "energy_ha": float(pw.e_tot),
        "converged": bool(pw.converged),
        "nk_full": int(nk[0] * nk[1] * nk[2]),
        "nk_ibz": len(ibz_k),
        "pressure_gpa": pressure_gpa,
    }


@register_calc(
    "pw_dfpt",
    category="pbc",
    tags=("pbc",),
    applies=lambda m: "pbc" in m.tags and bool(m.extra.get("gto_pbc")),
    cost_rank=68,
)
def calc_pw_dfpt(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """3D periodic DFPT dynamical matrix and phonon frequencies."""
    from gdft.pbc.dfpt import DFPT

    cell = _pbc_cell(spec, basis="sto-3g")
    masses = np.asarray(spec.extra["mass_amu"], dtype=np.float64)
    qpts = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64)
    dfpt = DFPT(cell, disp_bohr=5.0e-4, loto_dir=(1.0, 0.0, 0.0), nthreads=2).run(
        qpts, masses
    )
    freqs = np.asarray(dfpt.freqs_cm, dtype=np.float64)
    d0 = np.asarray(dfpt.dyn[0].real, dtype=np.float64)
    natm = len(masses)
    asr_err = 0.0
    for ax in range(3):
        for bx in range(3):
            s = sum(
                float(np.sqrt(masses[a] * masses[b]))
                * float(d0[3 * a + ax, 3 * b + bx])
                for a in range(natm)
                for b in range(natm)
            )
            asr_err = max(asr_err, abs(s))
    return {
        "energy_ha": float(
            float(np.sum(np.maximum(freqs[0], 0.0)) * 0.5) / gdft._units.HARTREE_CM
        ),
        "freq_max_cm": float(np.max(freqs)),
        "asr_err": float(asr_err),
        "nqpts": len(qpts),
    }


@register_calc(
    "pbc_gw_bse",
    category="pbc",
    tags=("c1_asym", "pbc"),
    applies=lambda m: (
        "pbc" in m.tags
        and "metal" not in m.tags
        and (
            "c1_asym" not in m.tags
            or m.name in ("alp_p1_distorted", "lif_p1_distorted", "alp16_p1_supercell")
        )
    ),
    cost_rank=72,
)
def calc_pbc_gw_bse(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Periodic G=0 head/wing G0W0 and BSE exciton binding."""
    from gdft.pbc.gw import KGW

    cell = _pbc_cell(spec, basis="sto-3g")
    gw = KGW(cell, nk=(2, 2, 2), n_omega=12, do_rpa=True, do_gw=True, nthreads=2).run()
    return {
        "energy_ha": float(gw.e_krpa),
        "converged": bool(gw.converged),
        "eps_macro": float(gw.eps_macro),
        "gw_gap_ev": float(gw.gw_gap * gdft._units.HARTREE_EV),
        "bse_e1_ev": float(gw.bse_e1 * gdft._units.HARTREE_EV),
        "exciton_binding_ev": float(gw.exciton_binding * gdft._units.HARTREE_EV),
    }


@register_calc(
    "pbc_stress",
    category="pbc",
    tags=("pbc",),
    applies=lambda m: "pbc" in m.tags and bool(m.extra.get("gto_pbc")),
    cost_rank=64,
)
def calc_pbc_stress(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Periodic GTO variable-cell analytic stress tensor."""
    from gdft.pbc.scf import RHF as PBCRHF
    from gdft.pbc.scf import UHF as PBCUHF
    from gdft.pbc.scf import pbc_stress

    cell = _pbc_cell(spec, basis="sto-3g")
    mf = PBCRHF(cell, nthreads=2) if spec.spin == 0 else PBCUHF(cell, nthreads=2)
    info = pbc_stress(mf, nthreads=2)
    sig = np.asarray(info["stress"], dtype=np.float64)
    return {
        "energy_ha": float(info["energy"]),
        "converged": bool(info["converged"]),
        "pressure_gpa": float(-np.trace(sig) / 3.0 * gdft._units.AU_GPA),
        "volume_bohr3": float(info["volume"]),
        "stress_asym": float(np.max(np.abs(sig - sig.T))),
    }


@register_calc(
    "adc2",
    category="spec",
    tags=("c1_asym", "spec"),
    applies=lambda m: (
        m.spin == 0 and m.natm <= 12 and "pbc" not in m.tags and "ecp" not in m.tags
    ),
    cost_rank=60,
)
def calc_adc2(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Density-fitted ADC(2) singlet excitation energies and oscillator strengths."""
    mf = gdft.scf.RHF(mol).run()
    adc = gdft.tdscf.ADC2(mf, nstates=3, singlet=True).run()
    e_ev = np.asarray(adc.e, dtype=np.float64) * gdft._units.HARTREE_EV
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(adc.converged),
        "e1_ev": float(e_ev[0]),
        "osc1": float(adc.osc[0]),
        "r2_norm_max": float(np.max(adc.r2_norm)),
    }


@register_calc(
    "soc_somf",
    category="spec",
    tags=("spec",),
    applies=lambda m: m.spin == 0 and m.natm <= 12 and "pbc" not in m.tags,
    cost_rank=58,
)
def calc_soc_somf(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Breit-Pauli SOMF singlet-triplet spin-orbit coupling matrix elements."""
    mf = gdft.scf.RHF(mol).run()
    _soc, rms = gdft.tdscf.soc_matrix(mf, mode="somf", nstates=3, tda=True)
    return {
        "energy_ha": float(mf.e_tot),
        "soc_max_cm": float(np.max(rms)),
        "nstates": 3,
    }


@register_calc(
    "xms_caspt2",
    category="spec",
    tags=("spec", "c1_asym"),
    applies=lambda m: (
        m.spin == 0
        and m.natm <= 6
        and "pbc" not in m.tags
        and "ecp" not in m.tags
        and ("c1_asym" not in m.tags or "multireference" in m.tags)
    ),
    cost_rank=68,
)
def calc_xms_caspt2(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Extended multi-state CASPT2 perturbation energies."""
    mf = gdft.scf.RHF(mol).run()
    nmo = int(mf.mo_coeff.shape[1])
    ncas = min(2, nmo)
    nelecas = min(2, int(mol.nelectron))
    nstates = 2 if ncas >= 2 and nelecas >= 2 else 1
    xms = gdft.mcscf.XMSCASPT2(mf, ncas=ncas, nelecas=nelecas, nstates=nstates)
    e_states = np.asarray(xms.kernel(), dtype=np.float64)
    gap_ev = (
        float((e_states[1] - e_states[0]) * gdft._units.HARTREE_EV)
        if len(e_states) >= 2
        else 0.0
    )
    return {
        "energy_ha": float(e_states[0]),
        "converged": bool(xms.converged),
        "nstates": len(e_states),
        "gap_ev": gap_ev,
    }


@register_calc(
    "vibronic_fc",
    category="spec",
    tags=("spec",),
    applies=lambda m: m.spin == 0 and 2 <= m.natm <= 4 and "pbc" not in m.tags,
    cost_rank=62,
)
def calc_vibronic_fc(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Sharp-Rosenstock Franck-Condon vibronic progression from C11 kernel."""
    import ctypes
    import math

    from gdft._bridge import require_lib_gdft

    class _VibCfg(ctypes.Structure):
        _fields_ = [
            ("nmode", ctypes.c_int),
            ("max_quanta", ctypes.c_int),
            ("max_exc", ctypes.c_int),
            ("emission", ctypes.c_int),
            ("lineshape", ctypes.c_int),
            ("ngrid", ctypes.c_int),
            ("de_00", ctypes.c_double),
            ("broaden", ctypes.c_double),
            ("fc_cutoff", ctypes.c_double),
            ("w_init", ctypes.POINTER(ctypes.c_double)),
            ("w_final", ctypes.POINTER(ctypes.c_double)),
            ("j_dusch", ctypes.POINTER(ctypes.c_double)),
            ("k_shift", ctypes.POINTER(ctypes.c_double)),
            ("mu_0", ctypes.POINTER(ctypes.c_double)),
            ("mu_deriv", ctypes.POINTER(ctypes.c_double)),
            ("omega_grid", ctypes.POINTER(ctypes.c_double)),
        ]

    class _VibRes(ctypes.Structure):
        _fields_ = [
            ("nstates", ctypes.c_int),
            ("ngrid", ctypes.c_int),
            ("fc_00", ctypes.c_double),
            ("fc_sum", ctypes.c_double),
            ("stick_e", ctypes.POINTER(ctypes.c_double)),
            ("stick_fc", ctypes.POINTER(ctypes.c_double)),
            ("stick_int", ctypes.POINTER(ctypes.c_double)),
            ("spec", ctypes.POINTER(ctypes.c_double)),
        ]

    mf = gdft.scf.RHF(mol).run()
    hess = gdft.hessian.Hessian(mf).run()
    freqs_cm = np.asarray(hess.freq_cm, dtype=np.float64)
    pos = freqs_cm[freqs_cm > 50.0]
    w_ha = (
        np.asarray(pos[:2] / gdft._units.HARTREE_CM, dtype=np.float64)
        if len(pos) > 0
        else np.array([0.005], dtype=np.float64)
    )
    w_ha = np.ascontiguousarray(w_ha, dtype=np.float64)
    nmode = len(w_ha)
    j_arr = np.ascontiguousarray(np.eye(nmode, dtype=np.float64))
    k_arr = np.ascontiguousarray(
        np.array([math.sqrt(1.5 / w) for w in w_ha], dtype=np.float64)
    )

    lib = require_lib_gdft()
    lib.gdft_vib_spec_cfg_init.argtypes = [ctypes.POINTER(_VibCfg)]
    lib.gdft_vib_spec_cfg_init.restype = None
    lib.gdft_vib_spec_run.argtypes = [
        ctypes.POINTER(_VibCfg),
        ctypes.POINTER(_VibRes),
    ]
    lib.gdft_vib_spec_run.restype = ctypes.c_int
    lib.gdft_vib_spec_res_free.argtypes = [ctypes.POINTER(_VibRes)]
    lib.gdft_vib_spec_res_free.restype = None

    cfg = _VibCfg()
    lib.gdft_vib_spec_cfg_init(ctypes.byref(cfg))
    cfg.nmode = nmode
    cfg.max_quanta = 12
    cfg.fc_cutoff = 1e-8
    cfg.de_00 = 0.12
    cfg.w_init = w_ha.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    cfg.w_final = w_ha.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    cfg.j_dusch = j_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    cfg.k_shift = k_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    res = _VibRes()
    rc = int(lib.gdft_vib_spec_run(ctypes.byref(cfg), ctypes.byref(res)))
    try:
        if rc != 0:
            raise RuntimeError(f"gdft_vib_spec_run failed rc={rc}")
        return {
            "energy_ha": float(mf.e_tot),
            "fc_00": float(res.fc_00),
            "fc_sum": float(res.fc_sum),
            "nstates": int(res.nstates),
            "nmode": nmode,
        }
    finally:
        lib.gdft_vib_spec_res_free(ctypes.byref(res))


@register_calc(
    "cvs_xas",
    category="spec",
    tags=("spec",),
    applies=lambda m: (
        m.spin == 0
        and m.natm <= 6
        and "pbc" not in m.tags
        and "ecp" not in m.tags
        and _has_core_atom(m)
    ),
    cost_rank=66,
)
def calc_cvs_xas(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Core-valence-separated EOM-CCSD K-edge X-ray absorption spectrum."""
    exc, osc = gdft.x2c.cvs_eom_ccsd(mol, cvs_ncore=1, nroots=3)
    ev = np.asarray(exc, dtype=np.float64) * gdft._units.HARTREE_EV
    return {
        "energy_ha": float(exc[0]),
        "edge_ev": float(ev[0]),
        "osc_max": float(np.max(osc)),
        "nroots": len(exc),
    }


@register_calc(
    "cvs_rixs",
    category="spec",
    tags=("spec",),
    applies=lambda m: (
        m.spin == 0
        and m.natm <= 5
        and "pbc" not in m.tags
        and "ecp" not in m.tags
        and _has_core_atom(m)
    ),
    cost_rank=72,
)
def calc_cvs_rixs(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """CVS-EOM-CCSD resonant inelastic X-ray scattering cross section."""
    import ctypes

    from gdft import _ffi as ffi
    from gdft._bridge import require_lib_gdft

    mf = gdft.scf.RHF(mol, nthreads=2).density_fit()
    mf.conv_tol = 1e-10
    mf.validate()
    lib = require_lib_gdft()
    lib = require_lib_gdft()
    fn = lib.gdft_cvs_eomcc_rixs
    c_dbl_p = ctypes.POINTER(ctypes.c_double)
    fn.argtypes = [
        ctypes.POINTER(ffi.gdft_job),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        c_dbl_p,
        ctypes.c_int,
        c_dbl_p,
        ctypes.c_double,
        ctypes.c_double,
        c_dbl_p,
        c_dbl_p,
        c_dbl_p,
        c_dbl_p,
        c_dbl_p,
        c_dbl_p,
    ]
    fn.restype = ctypes.c_int

    exc_core, _osc_core = gdft.x2c.cvs_eom_ccsd(mol, cvs_ncore=1, nroots=2)
    e_edge = float(exc_core[0])
    win = np.ascontiguousarray(
        np.array([e_edge - 0.01, e_edge, e_edge + 0.01], dtype=np.float64)
    )
    wloss = np.ascontiguousarray(np.linspace(0.0, 0.5, 16), dtype=np.float64)
    n_core, n_val = 2, 2
    job, _inp, func, _buf = gdft.ad._c_job_mf(mf, nthreads=2)
    try:
        job.scf_err = 1e-10
        job.cc_tol = 1e-10
        job.eom_conv = 1e-8
        core_exc = np.zeros(n_core, dtype=np.float64)
        core_osc = np.zeros(n_core, dtype=np.float64)
        val_exc = np.zeros(n_val, dtype=np.float64)
        f_re = np.zeros((len(win), n_val + 1, 3, 3), dtype=np.float64)
        f_im = np.zeros((len(win), n_val + 1, 3, 3), dtype=np.float64)
        sigma = np.zeros((len(win), len(wloss)), dtype=np.float64)
        rc = int(
            fn(
                ctypes.byref(job),
                1,
                n_core,
                n_val,
                len(win),
                win.ctypes.data_as(c_dbl_p),
                len(wloss),
                wloss.ctypes.data_as(c_dbl_p),
                0.005,
                0.005,
                core_exc.ctypes.data_as(c_dbl_p),
                core_osc.ctypes.data_as(c_dbl_p),
                val_exc.ctypes.data_as(c_dbl_p),
                f_re.ctypes.data_as(c_dbl_p),
                f_im.ctypes.data_as(c_dbl_p),
                sigma.ctypes.data_as(c_dbl_p),
            )
        )
        if rc != 0:
            raise RuntimeError(f"gdft_cvs_eomcc_rixs failed rc={rc}")
        return {
            "energy_ha": float(core_exc[0]),
            "core_e1_ev": float(core_exc[0] * gdft._units.HARTREE_EV),
            "rixs_peak": float(np.max(sigma)),
        }
    finally:
        lib.gdft_func_close(func)


@register_calc(
    "rijcosx_b3lyp",
    category="multiscale",
    tags=("multiscale", "intermediate_scale", "c1_asym"),
    applies=lambda m: (
        "pbc" not in m.tags
        and not (
            "c1_asym" in m.tags
            and "intermediate_scale" in m.tags
            and ("ecp" in m.tags or m.natm > 85)
        )
    ),
    cost_rank=28,
)
def calc_rijcosx_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """RIJCOSX chain-of-spheres hybrid B3LYP single-point energy."""
    mf = _make_mf(mol, "b3lyp").density_fit().COSX(True).run()
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged),
        "nao": int(mol.nao),
    }


@register_calc(
    "dlpno_ccsdt",
    category="multiscale",
    tags=("c1_asym", "multiscale"),
    applies=lambda m: (
        m.spin == 0
        and m.natm <= 40
        and "pbc" not in m.tags
        and "ecp" not in m.tags
        and ("c1_asym" not in m.tags or m.name in ("chfcl_oh_c1", "l_ala_val_dipep_c1"))
    ),
    cost_rank=76,
)
def calc_dlpno_ccsdt(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Linear-scaling DLPNO-CCSD(T) total and correlation energy."""
    mf = gdft.scf.RHF(mol).run()
    cc = gdft.cc.DLPNOCCSDT(mf, preset="normal").run()
    return {
        "energy_ha": float(cc.e_tot),
        "e_corr_ha": float(cc.e_corr),
        "e_t_ha": float(getattr(cc, "e_t", 0.0)),
        "converged": bool(mf.converged and cc.converged),
    }


@register_calc(
    "gfn2_xtb",
    category="multiscale",
    tags=("multiscale", "intermediate_scale", "frontier_scale", "c1_asym"),
    applies=lambda m: (
        "pbc" not in m.tags
        and not (
            "ecp" in m.tags and ("intermediate_scale" in m.tags or "c1_asym" in m.tags)
        )
    ),
    cost_rank=12,
)
def calc_gfn2_xtb(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Native C11 GFN2-xTB semi-empirical energy and analytic nuclear gradient."""
    xtb = gdft.semiempirical.GFN2XTB(mol)
    g = np.asarray(xtb.nuc_grad_method().kernel(), dtype=np.float64)
    dip = np.asarray(xtb.dip_moment(), dtype=np.float64)
    return {
        "energy_ha": float(xtb.e_tot),
        "converged": bool(xtb.converged),
        "grad_rms": float(np.sqrt(np.mean(g * g))),
        "grad_max": float(np.max(np.abs(g))),
        "dip_debye": float(np.linalg.norm(dip)),
    }


@register_calc(
    "qmmm_pol",
    category="multiscale",
    tags=("multiscale",),
    applies=lambda m: m.spin == 0 and m.natm <= 12 and "pbc" not in m.tags,
    cost_rank=54,
)
def calc_qmmm_pol(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Thole-damped polarizable QM/MM mutual polarization and analytic gradients."""
    import ctypes

    from gdft import _ffi as ffi
    from gdft._bridge import require_lib_gdft

    class _PolCfg(ctypes.Structure):
        _fields_ = [
            ("thole_a", ctypes.c_double),
            ("pol_tol", ctypes.c_double),
            ("scf_tol", ctypes.c_double),
            ("max_pol_iter", ctypes.c_int),
            ("max_scf_iter", ctypes.c_int),
            ("diis_space", ctypes.c_int),
            ("compute_grad", ctypes.c_int),
        ]

    class _PolRes(ctypes.Structure):
        _fields_ = [
            ("converged", ctypes.c_int),
            ("scf_iters", ctypes.c_int),
            ("pol_iters", ctypes.c_int),
            ("pol_res", ctypes.c_double),
            ("e_tot", ctypes.c_double),
            ("e_qm", ctypes.c_double),
            ("e_mm_perm", ctypes.c_double),
            ("e_pol", ctypes.c_double),
            ("mu_ind", ctypes.POINTER(ctypes.c_double)),
            ("grad_qm", ctypes.POINTER(ctypes.c_double)),
            ("grad_mm", ctypes.POINTER(ctypes.c_double)),
        ]

    coords = np.asarray(mol.atom_coords(unit="Bohr"), dtype=np.float64)
    xmax = float(np.max(coords[:, 0]))
    mm_xyz = np.ascontiguousarray(
        [[xmax + 5.2, 0.3, -0.4], [xmax + 5.8, -1.8, 1.5]], dtype=np.float64
    )
    mm_q = np.ascontiguousarray([-0.8, 0.45], dtype=np.float64)
    mm_alpha = np.ascontiguousarray([6.0, 3.5], dtype=np.float64)

    mf = gdft.scf.RHF(mol).density_fit()
    lib = require_lib_gdft()
    lib = require_lib_gdft()
    fn = lib.gdft_qmmm_pol_run
    c_dbl_p = ctypes.POINTER(ctypes.c_double)
    fn.argtypes = [
        ctypes.POINTER(ffi.gdft_job),
        ctypes.c_int,
        c_dbl_p,
        c_dbl_p,
        c_dbl_p,
        ctypes.POINTER(_PolCfg),
        ctypes.POINTER(_PolRes),
    ]
    fn.restype = ctypes.c_int

    job, _inp, func, _buf = gdft.ad._c_job_mf(mf, nthreads=2)
    try:
        cfg = _PolCfg(2.1304, 1e-10, 1e-10, 64, 64, 8, 1)
        res = _PolRes()
        mu = np.zeros((2, 3), dtype=np.float64)
        gqm = np.zeros((mol.natm, 3), dtype=np.float64)
        gmm = np.zeros((2, 3), dtype=np.float64)
        res.mu_ind = mu.ctypes.data_as(c_dbl_p)
        res.grad_qm = gqm.ctypes.data_as(c_dbl_p)
        res.grad_mm = gmm.ctypes.data_as(c_dbl_p)
        rc = int(
            fn(
                ctypes.byref(job),
                2,
                mm_xyz.ctypes.data_as(c_dbl_p),
                mm_q.ctypes.data_as(c_dbl_p),
                mm_alpha.ctypes.data_as(c_dbl_p),
                ctypes.byref(cfg),
                ctypes.byref(res),
            )
        )
        if rc != 0 or res.converged != 1:
            raise RuntimeError(f"gdft_qmmm_pol_run failed rc={rc} conv={res.converged}")
        return {
            "energy_ha": float(res.e_tot),
            "e_pol_ha": float(res.e_pol),
            "pol_iters": int(res.pol_iters),
            "grad_qm_rms": float(np.sqrt(np.mean(gqm * gqm))),
        }
    finally:
        lib.gdft_func_close(func)


@register_calc(
    "wf_in_dft",
    category="multiscale",
    tags=("multiscale",),
    applies=lambda m: (
        m.spin == 0
        and 2 <= m.natm <= 12
        and "dimer" in m.tags
        and "pbc" not in m.tags
        and "ecp" not in m.tags
    ),
    cost_rank=64,
)
def calc_wf_in_dft(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Huzinaga projection-based MP2-in-PBE wavefunction-in-DFT embedding."""
    import ctypes

    from gdft import _ffi as ffi
    from gdft._bridge import require_lib_gdft

    class _EmbCfg(ctypes.Structure):
        _fields_ = [
            ("proj_mode", ctypes.c_int),
            ("high_method", ctypes.c_int),
            ("nocc_a", ctypes.c_int),
            ("frozen", ctypes.c_int),
            ("level_shift", ctypes.c_double),
            ("scf_tol", ctypes.c_double),
            ("max_scf_iter", ctypes.c_int),
            ("diis_space", ctypes.c_int),
            ("loc_max_iter", ctypes.c_int),
            ("loc_tol", ctypes.c_double),
        ]

    class _EmbRes(ctypes.Structure):
        _fields_ = [
            ("converged", ctypes.c_int),
            ("scf_iters", ctypes.c_int),
            ("nocc_a", ctypes.c_int),
            ("nocc_b", ctypes.c_int),
            ("e_sup", ctypes.c_double),
            ("e_sub_low", ctypes.c_double),
            ("e_sub_high", ctypes.c_double),
            ("e_corr", ctypes.c_double),
            ("e_emb", ctypes.c_double),
            ("orth_err", ctypes.c_double),
        ]

    mf = gdft.dft.RKS(mol, xc="pbe").density_fit()
    lib = require_lib_gdft()
    lib = require_lib_gdft()
    fn = lib.gdft_proj_embed_run
    fn.argtypes = [
        ctypes.POINTER(ffi.gdft_job),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(_EmbCfg),
        ctypes.POINTER(_EmbRes),
    ]
    fn.restype = ctypes.c_int

    active_atoms = np.zeros(mol.natm, dtype=np.int32)
    active_atoms[: max(1, mol.natm // 2)] = 1
    nocc_tot = int(mol.nelectron) // 2
    nocc_a = max(1, nocc_tot // 2)

    job, _inp, func, _buf = gdft.ad._c_job_mf(mf, nthreads=2)
    try:
        cfg = _EmbCfg(1, 1, nocc_a, 0, 1.0e6, 1e-10, 64, 8, 200, 1e-10)
        res = _EmbRes()
        rc = int(
            fn(
                ctypes.byref(job),
                active_atoms.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                ctypes.byref(cfg),
                ctypes.byref(res),
            )
        )
        if rc != 0 or res.converged != 1:
            raise RuntimeError(
                f"gdft_proj_embed_run failed rc={rc} conv={res.converged}"
            )
        return {
            "energy_ha": float(res.e_emb),
            "e_corr_ha": float(res.e_corr),
            "orth_err": float(res.orth_err),
            "nocc_a": int(res.nocc_a),
        }
    finally:
        lib.gdft_func_close(func)


@register_calc(
    "aimd_nve",
    category="dyn",
    tags=("dyn",),
    applies=lambda m: m.spin == 0 and 2 <= m.natm <= 6 and "pbc" not in m.tags,
    cost_rank=66,
)
def calc_aimd_nve(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Short Velocity-Verlet NVE Born-Oppenheimer AIMD trajectory."""
    import ctypes

    from gdft import _ffi as ffi
    from gdft._bridge import require_lib_gdft

    mf = gdft.scf.RHF(mol).density_fit()
    lib = require_lib_gdft()
    lib = require_lib_gdft()
    cb_type = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.POINTER(ffi.gdft_md_pt))
    c_dbl_p = ctypes.POINTER(ctypes.c_double)
    lib.gdft_md_run.argtypes = [
        ctypes.POINTER(ffi.gdft_job),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        c_dbl_p,
        cb_type,
        ctypes.c_void_p,
        c_dbl_p,
        ctypes.POINTER(ffi.gdft_res),
    ]
    lib.gdft_md_run.restype = ctypes.c_int

    pts: list[tuple[float, float]] = []

    @cb_type
    def _trace(_ctx: Any, mp_p: Any) -> None:
        mp = mp_p.contents
        pts.append((float(mp.e_tot), float(mp.temp_k)))

    job, _inp, func, _buf = gdft.ad._c_job_mf(mf, nthreads=2)
    try:
        job.tol_e = 1e-10
        job.tol_g = 1e-8
        xyz_out = np.zeros(3 * mol.natm, dtype=np.float64)
        res = ffi.gdft_res()
        dt_fs = 10.0 * gdft._units.AU_FS
        rc = int(
            lib.gdft_md_run(
                ctypes.byref(job),
                0,
                0,
                8,
                dt_fs,
                0.0,
                ctypes.cast(0, c_dbl_p),
                _trace,
                None,
                xyz_out.ctypes.data_as(c_dbl_p),
                ctypes.byref(res),
            )
        )
        if rc != 0 or not pts:
            raise RuntimeError(f"gdft_md_run failed rc={rc} npts={len(pts)}")
        es = [p[0] for p in pts]
        return {
            "energy_ha": float(es[-1]),
            "nsteps": len(pts),
            "e_drift_ha": float(max(es) - min(es)),
            "temp_k": float(pts[-1][1]),
        }
    finally:
        lib.gdft_func_close(func)


@register_calc(
    "fssh_ci",
    category="dyn",
    tags=("dyn",),
    applies=lambda m: (
        m.spin == 0 and 2 <= m.natm <= 8 and "pbc" not in m.tags and "ecp" not in m.tags
    ),
    cost_rank=70,
)
def calc_fssh_ci(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Analytic TD-NACV coupling and Tully FSSH RK4 propagation step."""
    import ctypes

    from gdft import _ffi as ffi
    from gdft._bridge import require_lib_gdft

    mf = gdft.scf.RHF(mol).density_fit()
    lib = require_lib_gdft()
    lib = require_lib_gdft()
    c_dbl_p = ctypes.POINTER(ctypes.c_double)
    lib.gdft_td_nacv.argtypes = [
        ctypes.POINTER(ffi.gdft_job),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        c_dbl_p,
        c_dbl_p,
    ]
    lib.gdft_td_nacv.restype = ctypes.c_int

    job, _inp, func, _buf = gdft.ad._c_job_mf(mf, nthreads=2)
    try:
        job.td_nstates = 3
        job.td_tda = 1
        nac = np.zeros(3 * mol.natm, dtype=np.float64)
        de_ij = ctypes.c_double(0.0)
        rc_nac = int(
            lib.gdft_td_nacv(
                ctypes.byref(job),
                1,
                2,
                0,
                nac.ctypes.data_as(c_dbl_p),
                ctypes.byref(de_ij),
            )
        )
        if rc_nac != 0:
            raise RuntimeError(f"gdft_td_nacv failed rc={rc_nac}")
        e_ref = float(mf.run().e_tot)
    finally:
        lib.gdft_func_close(func)

    nac_norm = float(np.linalg.norm(nac))
    de_val = abs(float(de_ij.value))
    cb_type = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_int,
        c_dbl_p,
        ctypes.c_int,
        c_dbl_p,
        c_dbl_p,
        c_dbl_p,
        ctypes.c_void_p,
    )
    lib.gdft_fssh_run.argtypes = [
        ctypes.c_int,
        c_dbl_p,
        c_dbl_p,
        c_dbl_p,
        ctypes.POINTER(ffi.gdft_fssh_cfg),
        c_dbl_p,
        c_dbl_p,
        ctypes.POINTER(ffi.gdft_fssh_res),
    ]
    lib.gdft_fssh_run.restype = ctypes.c_int

    @cb_type
    def _eval_cb(
        natm: int,
        xyz_p: Any,
        nst: int,
        e_p: Any,
        g_p: Any,
        nac_p: Any,
        _ctx: Any,
    ) -> int:
        dof = 3 * natm
        x = float(xyz_p[0])
        v12 = 0.005 * float(np.exp(-(x * x)))
        diff = 0.5 * max(de_val, 0.02) * float(np.tanh(x))
        rad = float(np.hypot(diff, v12))
        e_p[0] = e_ref - rad
        e_p[1] = e_ref + rad
        for k in range(2 * dof):
            g_p[k] = 0.0
        for k in range(nst * nst * dof):
            nac_p[k] = 0.0
        nac_p[(0 * nst + 1) * dof] = min(nac_norm, 2.0)
        nac_p[(1 * nst + 0) * dof] = -min(nac_norm, 2.0)
        return 0

    mass_amu = np.array([1.00784], dtype=np.float64)
    xyz0 = np.array([-1.0, 0.0, 0.0], dtype=np.float64)
    vel0 = np.array([0.015, 0.0, 0.0], dtype=np.float64)
    xyz_out = np.zeros(3, dtype=np.float64)
    vel_out = np.zeros(3, dtype=np.float64)
    pops = np.zeros(2, dtype=np.float64)
    cfg = ffi.gdft_fssh_cfg(
        nstates=2,
        init_state=1,
        nsteps=20,
        elec_substeps=10,
        dt_fs=2.0 * gdft._units.AU_FS,
        edc_c=0.1,
        rng_seed=42,
        eval=ctypes.cast(_eval_cb, ffi.gdft_fssh_cb),
        eval_ctx=None,
    )
    fres = ffi.gdft_fssh_res(pops=pops.ctypes.data_as(c_dbl_p))
    rc_fs = int(
        lib.gdft_fssh_run(
            1,
            mass_amu.ctypes.data_as(c_dbl_p),
            xyz0.ctypes.data_as(c_dbl_p),
            vel0.ctypes.data_as(c_dbl_p),
            ctypes.byref(cfg),
            xyz_out.ctypes.data_as(c_dbl_p),
            vel_out.ctypes.data_as(c_dbl_p),
            ctypes.byref(fres),
        )
    )
    if rc_fs != 0:
        raise RuntimeError(f"gdft_fssh_run failed rc={rc_fs}")
    return {
        "energy_ha": e_ref,
        "nacv_norm": nac_norm,
        "de_ev": float(de_val * gdft._units.HARTREE_EV),
        "norm_err": float(abs(np.sum(pops) - 1.0)),
    }


@register_calc(
    "ad_field_polar",
    category="ad",
    tags=("ad",),
    applies=lambda m: m.natm <= 12 and "pbc" not in m.tags,
    cost_rank=44,
)
def calc_ad_field_polar(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Reverse-mode electric-field gradient and static dipole polarizability."""
    method = "rhf" if mol.spin == 0 else "uhf"
    e0, dip0, _gf, alpha = gdft.ad.field_grad(
        mol,
        np.zeros(3, dtype=np.float64),
        method=method,
        polarizability=True,
        conv_tol=1e-10,
    )
    return {
        "energy_ha": float(e0),
        "alpha_iso": float(np.trace(alpha) / 3.0),
        "dip_norm": float(np.linalg.norm(dip0)),
    }


@register_calc(
    "ad_basis",
    category="ad",
    tags=("ad",),
    applies=lambda m: (
        m.spin == 0 and m.natm <= 6 and "pbc" not in m.tags and "ecp" not in m.tags
    ),
    cost_rank=56,
)
def calc_ad_basis(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Reverse-mode basis-parameter gradient dE/d(alpha_p) and dE/d(c_p)."""
    res = gdft.ad.basis_grad(mol, method="rhf", conv_tol=1e-10)
    da = np.asarray(res["exp"], dtype=np.float64)
    dc = np.asarray(res["coeff"], dtype=np.float64)
    return {
        "energy_ha": float(res["e_tot"]),
        "dalpha_norm": float(np.linalg.norm(da)),
        "dcoeff_norm": float(np.linalg.norm(dc)),
        "nprim": len(da),
    }


@register_calc(
    "mlxc_exhf",
    category="mlxc",
    tags=("mlxc",),
    applies=lambda m: m.spin == 0 and m.natm <= 12 and "pbc" not in m.tags,
    cost_rank=52,
)
def calc_mlxc_exhf(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """C11 exact-exchange energy density local-hybrid ML-XC and loss_grad."""
    mf = gdft.scf.RHF(mol).run()
    pts, wts = gdft.dft.build_molecular_grid(mol, level=1)
    pts = np.asarray(pts, dtype=np.float64)
    wts = np.asarray(wts, dtype=np.float64)
    ex_r, _vpot = gdft.ml.eval_ex_hf(mf, pts, wts, vex_hf=np.ones_like(wts), nthreads=2)
    ex_hf_ha = float(np.dot(wts, ex_r))

    c_x = -0.75 * (3.0 / np.pi) ** (1.0 / 3.0)

    def _lh_model(
        rho: np.ndarray, sigma: np.ndarray, tau: np.ndarray, ex_loc: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        r = np.maximum(rho, 1e-14)
        e_dens = 0.75 * c_x * r ** (4.0 / 3.0) + 0.25 * ex_loc
        exc = np.where(rho > 1e-14, e_dens / r, 0.0)
        vr = 0.75 * (4.0 / 3.0) * c_x * r ** (1.0 / 3.0)
        z = np.zeros_like(rho)
        vex = np.full_like(rho, 0.25)
        return exc, vr, z, z, vex

    solver = gdft.ml.LocalHybridMLXC(
        mol, _lh_model, xctype="LDA", grid_level=1, conv_tol=1e-8, max_cycle=40
    )
    e_lh = float(solver.run())

    def _ml_lda(
        rho: np.ndarray, params: np.ndarray
    ) -> tuple[np.ndarray, tuple[np.ndarray], None, None]:
        r = np.maximum(rho, 1e-14)
        a_p = float(params[0])
        exc = a_p * c_x * r ** (1.0 / 3.0)
        vrho = (4.0 / 3.0) * a_p * c_x * r ** (1.0 / 3.0)
        return exc, (vrho,), None, None

    theta0 = np.array([0.95], dtype=np.float64)
    l_val, g_th = gdft.ad.loss_grad(
        mol,
        lambda e, _dm, dip: float(e + 0.5 * np.dot(dip, dip)),
        wrt="xc_params",
        method="rks",
        eval_xc=_ml_lda,
        xc_params=theta0,
        xctype="LDA",
        grid_level=1,
        conv_tol=1e-9,
    )
    return {
        "energy_ha": e_lh,
        "ex_hf_ha": ex_hf_ha,
        "loss_ha": float(l_val),
        "grad_norm": float(np.linalg.norm(g_th)),
    }


@register_calc(
    "trexio_roundtrip",
    category="interop",
    tags=("interop",),
    applies=lambda m: "pbc" not in m.tags and m.natm <= 24,
    cost_rank=24,
)
def calc_trexio_roundtrip(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """In-memory TREXIO and Molden round-trip with CODATA unit verification."""
    mf = _make_mf(mol, "pbe").run()
    e_ha = float(mf.e_tot)
    import pint

    _u = pint.UnitRegistry()
    e_ev = float((e_ha * _u.hartree).to("eV").magnitude)
    e_rt = float((e_ev * _u.eV).to("hartree").magnitude)

    tx_txt = gdft.tools.to_trexio(mf)
    tx_res = gdft.tools.from_trexio(tx_txt)
    md_txt = gdft.tools.to_molden(mf)
    md_res = gdft.tools.from_molden(md_txt)

    mo_orig = np.asarray(mf.mo_energy, dtype=np.float64)
    mo_tx = np.asarray(tx_res["mo_energy"], dtype=np.float64)
    mo_md = np.asarray(md_res["mo_energy"], dtype=np.float64)
    return {
        "energy_ha": e_ha,
        "energy_ev": e_ev,
        "trexio_mo_err": float(np.max(np.abs(mo_orig - mo_tx))),
        "molden_mo_err": float(np.max(np.abs(mo_orig - mo_md))),
        "unit_rt_err": abs(e_rt - e_ha),
    }


@register_calc(
    "sp_pbe0_d3bj",
    category="scf",
    applies=lambda m: "pbc" not in m.tags,
    cost_rank=19,
)
def calc_sp_pbe0_d3bj(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Hybrid PBE0 single point with Grimme D3BJ dispersion."""
    mf = _make_mf(mol, "pbe0").D3(bj=True).run()
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged),
    }


@register_calc(
    "rijcosx_pbe0",
    category="multiscale",
    tags=("multiscale",),
    applies=lambda m: "pbc" not in m.tags,
    cost_rank=29,
)
def calc_rijcosx_pbe0(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """RIJCOSX chain-of-spheres hybrid PBE0 single-point energy."""
    mf = _make_mf(mol, "pbe0").density_fit().COSX(True).run()
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged),
        "nao": int(mol.nao),
    }


@register_calc(
    "grad_pbe0_d3bj",
    category="grad",
    applies=lambda m: "pbc" not in m.tags,
    cost_rank=36,
)
def calc_grad_pbe0_d3bj(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Hybrid PBE0 analytic nuclear gradient with Grimme D3BJ dispersion."""
    mf = _make_mf(mol, "pbe0").D3(bj=True).run()
    g = np.asarray(mf.nuc_grad_method().kernel(), dtype=np.float64)
    return {
        "energy_ha": float(mf.e_tot),
        "grad_rms": float(np.sqrt(np.mean(g * g))),
        "grad_max": float(np.max(np.abs(g))),
    }


@register_calc(
    "cpcm_pbe0",
    category="solv",
    tags=("solv",),
    applies=lambda m: (
        m.natm >= 2
        and "pbc" not in m.tags
        and "ecp" not in m.tags
        and "heavy" not in m.tags
    ),
    cost_rank=39,
)
def calc_cpcm_pbe0(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """CPCM continuum-solvated hybrid PBE0 single point in water."""
    mf = _make_mf(mol, "pbe0").PCM(method="cpcm", eps=78.3553).run()
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged),
    }


@register_calc(
    "tda_pbe0",
    category="td",
    applies=lambda m: "pbc" not in m.tags,
    cost_rank=34,
)
def calc_tda_pbe0(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """TDA-PBE0 singlet vertical excitation energies."""
    mf = _make_mf(mol, "pbe0").run()
    td = gdft.tdscf.TDA(mf, nstates=3).run()
    e_ha = td.e
    e_ev = e_ha * gdft._units.HARTREE_EV if e_ha is not None else None
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(td.converged),
        "nstates": len(e_ev) if e_ev is not None else 0,
        "exc_ev_0": float(e_ev[0]) if e_ev is not None and len(e_ev) > 0 else None,
    }


@register_calc(
    "grad_cam_b3lyp",
    category="grad",
    applies=lambda m: m.natm >= 2 and "pbc" not in m.tags,
    cost_rank=28,
)
def calc_grad_cam_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Range-separated hybrid CAM-B3LYP analytic nuclear gradient."""
    mf = _make_mf(mol, "cam-b3lyp").run()
    g = np.asarray(mf.nuc_grad_method().kernel(), dtype=np.float64)
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged),
        "grad_rms": float(np.sqrt(np.mean(g * g))),
        "grad_max": float(np.max(np.abs(g))),
    }


@register_calc(
    "grad_pbe_d3bj",
    category="grad",
    applies=lambda m: m.natm >= 2 and "pbc" not in m.tags,
    cost_rank=26,
)
def calc_grad_pbe_d3bj(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """GGA PBE analytic nuclear gradient with Grimme D3BJ dispersion."""
    mf = _make_mf(mol, "pbe").D3(bj=True).run()
    g = np.asarray(mf.nuc_grad_method().kernel(), dtype=np.float64)
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged),
        "grad_rms": float(np.sqrt(np.mean(g * g))),
        "grad_max": float(np.max(np.abs(g))),
    }


@register_calc(
    "pcm_pbe0",
    category="solv",
    tags=("solv",),
    applies=lambda m: (
        m.natm >= 2
        and "pbc" not in m.tags
        and "ecp" not in m.tags
        and "heavy" not in m.tags
    ),
    cost_rank=39,
)
def calc_pcm_pbe0(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """IEF-PCM continuum-solvated hybrid PBE0 single point in water."""
    mf = _make_mf(mol, "pbe0").PCM(method="iefpcm", eps=78.3553).run()
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged),
    }


def _has_hydrogen(spec: MoleculeSpec) -> bool:
    return any(
        ln.strip().split()[0].upper() in {"H", "1"}
        for ln in spec.atoms.strip().splitlines()
        if ln.strip()
    )


def _first_hydrogen_idx(mol: gdft.Mole) -> int:
    for i in range(mol.natm):
        if int(mol.atom_charge(i)) == 1:
            return i
    return 0


def _frag_labels(spec: MoleculeSpec, natm: int) -> tuple[int, list[int]]:
    frags = spec.extra.get("frags")
    if frags and sum(frags) == natm:
        labels: list[int] = []
        for idx, count in enumerate(frags):
            labels.extend([idx] * int(count))
        return len(frags), labels
    mid = max(1, natm // 2)
    return 2, [0 if i < mid else 1 for i in range(natm)]


def _atom_masses(mol: gdft.Mole) -> np.ndarray:
    z_mass = {
        1: 1.00784,
        2: 4.002602,
        3: 6.94,
        4: 9.012183,
        5: 10.81,
        6: 12.011,
        7: 14.007,
        8: 15.999,
        9: 18.998403,
        10: 20.1797,
        11: 22.989769,
        12: 24.305,
        13: 26.981539,
        14: 28.085,
        15: 30.973762,
        16: 32.06,
        17: 35.45,
        18: 39.948,
        35: 79.904,
    }
    return np.array(
        [z_mass.get(int(mol.atom_charge(i)), 12.0) for i in range(mol.natm)],
        dtype=np.float64,
    )


@register_calc(
    "vcd_b3lyp",
    category="spec",
    tags=("spec", "chiroptical"),
    applies=lambda m: (
        m.spin == 0 and m.natm <= 12 and "pbc" not in m.tags and "ecp" not in m.tags
    ),
    cost_rank=44,
)
def calc_vcd_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Vibrational circular dichroism property evaluation at B3LYP."""
    mf = _make_mf(mol, "b3lyp").run()
    out = gdft.prop.VCD(mf).kernel()
    dip = np.asarray(out["dip"], dtype=np.float64)
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged),
        "dip_norm": float(np.linalg.norm(dip)),
    }


@register_calc(
    "roa_b3lyp",
    category="spec",
    tags=("spec", "chiroptical"),
    applies=lambda m: (
        m.spin == 0 and m.natm <= 12 and "pbc" not in m.tags and "ecp" not in m.tags
    ),
    cost_rank=45,
)
def calc_roa_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Raman optical activity property evaluation at B3LYP."""
    mf = _make_mf(mol, "b3lyp").run()
    out = gdft.prop.ROA(mf).kernel()
    dip = np.asarray(out["dip"], dtype=np.float64)
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged),
        "dip_norm": float(np.linalg.norm(dip)),
    }


@register_calc(
    "vscf_vci",
    category="spec",
    tags=("spec", "anharmonic"),
    applies=lambda m: (
        m.spin == 0 and 2 <= m.natm <= 6 and "pbc" not in m.tags and "ecp" not in m.tags
    ),
    cost_rank=52,
)
def calc_vscf_vci(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Anharmonic VSCF/VCI vibrational spectrum from PBE harmonic modes."""
    import ctypes

    from gdft import _ffi as ffi
    from gdft._bridge import require_lib_gdft

    mf = _make_mf(mol, "pbe").run()
    h = gdft.hessian.Hessian(mf).run()
    freqs_cm = np.asarray(h.freq_cm, dtype=np.float64)
    pos = freqs_cm[freqs_cm > 50.0]
    if len(pos) == 0:
        pos = np.array([1500.0], dtype=np.float64)
    pos = pos[: min(3, len(pos))]
    omega = np.ascontiguousarray(pos / gdft._units.HARTREE_CM, dtype=np.float64)
    nmodes = len(omega)

    cfg = ffi.gdft_vscf_cfg()
    cfg.nmodes = nmodes
    cfg.n_grid = 7
    cfg.n_modals = 4
    cfg.max_exc = min(2, nmodes)
    cfg.max_sum = 3
    cfg.n_states = 4
    cfg.mr_order = min(2, nmodes)
    cfg.max_iter = 20
    cfg.nthreads = 2
    cfg.tol = 1e-7
    cfg.omega = omega.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

    phi3 = np.zeros(nmodes**3, dtype=np.float64)
    phi4 = np.zeros(nmodes**4, dtype=np.float64)
    phi3[0] = 1e-5
    phi4[0] = 1e-7

    out = ffi.gdft_vscf_res()
    lib = require_lib_gdft()
    lib.gdft_vscf_vci_qff.argtypes = [
        ctypes.POINTER(ffi.gdft_vscf_cfg),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ffi.gdft_vscf_res),
    ]
    lib.gdft_vscf_vci_qff.restype = ctypes.c_int
    rc = lib.gdft_vscf_vci_qff(
        ctypes.byref(cfg),
        phi3.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        phi4.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.byref(out),
    )
    try:
        if rc != 0:
            raise RuntimeError(f"gdft_vscf_vci_qff failed rc={rc}")
        return {
            "energy_ha": float(mf.e_tot),
            "zpe_harm_ha": float(out.zpe_harm),
            "zpe_vscf_ha": float(out.zpe_vscf),
            "zpe_vci_ha": float(out.zpe_vci),
            "vci_dim": int(out.vci_dim),
        }
    finally:
        lib.gdft_vscf_res_free(ctypes.byref(out))


@register_calc(
    "td_hess_b3lyp",
    category="td",
    tags=("td", "hess"),
    applies=lambda m: (
        m.spin == 0 and m.natm <= 4 and "pbc" not in m.tags and "ecp" not in m.tags
    ),
    cost_rank=66,
)
def calc_td_hess_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Excited-state TD-DFT nuclear Hessian and harmonic frequencies at B3LYP."""
    coords = np.asarray(mol.atom_coords(unit="Angstrom"), dtype=np.float64)
    lines = [
        "%nprocshared=2",
        f"#p b3lyp/{mol.basis} TD=(NStates=2,Root=1) Freq",
        "",
        "td_hess",
        "",
        f"{mol.charge} {mol.spin + 1}",
    ]
    for i in range(mol.natm):
        sym = mol.atom_symbol(i)
        x, y, z = coords[i]
        lines.append(f"{sym} {x:.8f} {y:.8f} {z:.8f}")
    lines.extend(["", ""])
    res = gdft.g16.parse("\n".join(lines)).run()
    freqs = list(res.frequencies) if res.frequencies is not None else []
    return {
        "energy_ha": float(res.e_tot),
        "converged": bool(res.converged),
        "nmodes": len(freqs),
        "freq_max_cm": float(max(abs(v) for v in freqs)) if freqs else 0.0,
    }


@register_calc(
    "diel_b3lyp",
    category="prop",
    tags=("prop", "dielectric"),
    applies=lambda m: (
        m.spin == 0 and m.natm <= 16 and "pbc" not in m.tags and "ecp" not in m.tags
    ),
    cost_rank=36,
)
def calc_diel_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Static RPA dielectric constant and molecular volume at B3LYP."""
    res = gdft.diel.dielectric(mol, method="b3lyp", basis=mol.basis, nproc=2)
    return {
        "energy_ha": float(res.e_tot),
        "converged": bool(res.converged),
        "eps_rpa": float(res.eps_rpa) if res.eps_rpa is not None else None,
        "volume_bohr3": (
            float(res.volume_bohr3) if res.volume_bohr3 is not None else None
        ),
    }


@register_calc(
    "grad_ccsd",
    category="posthf",
    tags=("posthf", "grad"),
    applies=lambda m: (
        m.spin == 0 and m.natm <= 4 and "pbc" not in m.tags and "ecp" not in m.tags
    ),
    cost_rank=74,
)
def calc_grad_ccsd(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Analytic CCSD nuclear gradient via compiled C11 coupled-cluster adjoint."""
    x0 = np.asarray(mol.atom_coords(unit="Bohr"), dtype=np.float64)
    e_tot, grad = gdft.ad.grad(
        mol, x0, method="ccsd", frozen=0, conv_tol=1e-10, nthreads=2
    )
    g = np.asarray(grad, dtype=np.float64)
    return {
        "energy_ha": float(e_tot),
        "grad_norm": float(np.linalg.norm(g)),
        "grad_max": float(np.max(np.abs(g))),
    }


@register_calc(
    "eom_ip_ccsd",
    category="posthf",
    tags=("posthf", "eom"),
    applies=lambda m: (
        m.spin == 0 and m.natm <= 6 and "pbc" not in m.tags and "ecp" not in m.tags
    ),
    cost_rank=76,
)
def calc_eom_ip_ccsd(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Ionization-potential EOM-IP-CCSD vertical detachment energies."""
    mf = _make_mf(mol, None).run()
    cc = gdft.cc.CCSD(mf).run()
    e_ha, _ = cc.eomip_ccsd(nroots=2)
    e_ev = np.asarray(e_ha, dtype=np.float64) * gdft._units.HARTREE_EV
    return {
        "energy_ha": float(cc.e_tot),
        "converged": bool(cc.converged),
        "nstates": len(e_ev),
        "ip_ev_0": float(e_ev[0]) if len(e_ev) > 0 else None,
    }


@register_calc(
    "eom_ea_ccsd",
    category="posthf",
    tags=("posthf", "eom"),
    applies=lambda m: (
        m.spin == 0 and m.natm <= 6 and "pbc" not in m.tags and "ecp" not in m.tags
    ),
    cost_rank=76,
)
def calc_eom_ea_ccsd(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Electron-affinity EOM-EA-CCSD vertical attachment energies."""
    mf = _make_mf(mol, None).run()
    cc = gdft.cc.CCSD(mf).run()
    e_ha, _ = cc.eomea_ccsd(nroots=2)
    e_ev = np.asarray(e_ha, dtype=np.float64) * gdft._units.HARTREE_EV
    return {
        "energy_ha": float(cc.e_tot),
        "converged": bool(cc.converged),
        "nstates": len(e_ev),
        "ea_ev_0": float(e_ev[0]) if len(e_ev) > 0 else None,
    }


@register_calc(
    "cas_dmrg",
    category="posthf",
    tags=("c1_asym", "mcscf", "posthf"),
    applies=lambda m: (
        m.spin == 0
        and m.natm <= 6
        and "pbc" not in m.tags
        and "ecp" not in m.tags
        and ("c1_asym" not in m.tags or m.name == "h2c_si_hf_c1")
    ),
    cost_rank=64,
)
def calc_cas_dmrg(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """DMRG-CASSCF active-space solver via compiled MPS-DMRG kernel."""
    mf = _make_mf(mol, None).run()
    ncas, nelecas = _casscf_active_space(mol)
    mc = gdft.mcscf.CASSCF(mf, ncas, nelecas).DMRG().run()
    return {
        "energy_ha": float(mc.e_tot),
        "converged": bool(mc.converged),
        "ncas": ncas,
        "nelecas": nelecas,
    }


@register_calc(
    "cas_shci",
    category="posthf",
    tags=("posthf", "mcscf"),
    applies=lambda m: (
        m.spin == 0 and m.natm <= 6 and "pbc" not in m.tags and "ecp" not in m.tags
    ),
    cost_rank=64,
)
def calc_cas_shci(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """SHCI-CASSCF selected heat-bath CI active-space solver."""
    mf = _make_mf(mol, None).run()
    ncas, nelecas = _casscf_active_space(mol)
    mc = gdft.mcscf.CASSCF(mf, ncas, nelecas).SHCI().run()
    return {
        "energy_ha": float(mc.e_tot),
        "converged": bool(mc.converged),
        "ncas": ncas,
        "nelecas": nelecas,
    }


@register_calc(
    "neo_dft",
    category="posthf",
    tags=("posthf", "nqe"),
    applies=lambda m: (
        m.spin == 0
        and m.natm <= 6
        and "pbc" not in m.tags
        and "ecp" not in m.tags
        and _has_hydrogen(m)
    ),
    cost_rank=56,
)
def calc_neo_dft(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Nuclear-electronic orbital NEO-DFT/EPC17-2 with quantized proton."""
    import ctypes

    from gdft import _ffi as ffi
    from gdft._bridge import require_lib_gdft

    mf = _make_mf(mol, "pbe")
    lib = require_lib_gdft()
    lib16 = require_lib_gdft()
    job, _inp, func, _buf = gdft.ad._c_job_mf(mf, nthreads=2)
    try:
        qidx = (ctypes.c_int * 1)(_first_hydrogen_idx(mol))
        cfg = ffi.gdft_neo_cfg()
        cfg.n_qprot = 1
        cfg.qprot_idx = qidx
        cfg.p_basis = ffi.GDFT_NEO_BAS_PB4S
        cfg.use_epc17_2 = 1
        cfg.max_iter = 60
        cfg.nthreads = 2
        cfg.tol = 1e-7
        out = ffi.gdft_neo_res()
        lib.gdft_neo_run.argtypes = [
            ctypes.POINTER(ffi.gdft_job),
            ctypes.POINTER(ffi.gdft_neo_cfg),
            ctypes.POINTER(ffi.gdft_neo_res),
        ]
        lib.gdft_neo_run.restype = ctypes.c_int
        rc = lib.gdft_neo_run(ctypes.byref(job), ctypes.byref(cfg), ctypes.byref(out))
        try:
            if rc != 0:
                raise RuntimeError(f"gdft_neo_run failed rc={rc}")
            return {
                "energy_ha": float(out.e_neo),
                "converged": bool(out.converged),
                "e_epc_ha": float(out.e_epc),
                "p_kin_ha": float(out.p_kin),
            }
        finally:
            lib.gdft_neo_res_free(ctypes.byref(out))
    finally:
        lib16.gdft_func_close(func)


@register_calc(
    "rism3d_pbe",
    category="solv",
    tags=("solv", "rism"),
    applies=lambda m: (
        m.spin == 0 and m.natm <= 12 and "pbc" not in m.tags and "ecp" not in m.tags
    ),
    cost_rank=42,
)
def calc_rism3d_pbe(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """3D-RISM integral-equation solvation free energy on PBE charges."""
    import ctypes

    from gdft import _ffi as ffi
    from gdft._bridge import require_lib_gdft

    mf = _make_mf(mol, "pbe").run()
    pr = gdft.prop.Properties(mf, flags=0).kernel()
    z = (ctypes.c_int * mol.natm)(*[int(mol.atom_charge(i)) for i in range(mol.natm)])
    xyz = np.ascontiguousarray(mol.atom_coords(unit="Bohr"), dtype=np.float64)
    q = np.ascontiguousarray(pr["mulliken"], dtype=np.float64)

    cfg = ffi.gdft_rism3d_cfg()
    cfg.ngrid = 16
    cfg.box_bohr = 16.0
    cfg.temp_k = 298.15
    cfg.tol = 1e-5
    cfg.max_iter = 80
    cfg.nthreads = 2
    out = ffi.gdft_rism3d_res()

    lib = require_lib_gdft()
    lib.gdft_rism3d_run.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ffi.gdft_rism3d_cfg),
        ctypes.POINTER(ffi.gdft_rism3d_res),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.gdft_rism3d_run.restype = ctypes.c_int
    rc = lib.gdft_rism3d_run(
        mol.natm,
        z,
        xyz.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        q.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.byref(cfg),
        ctypes.byref(out),
        None,
    )
    if rc != 0:
        raise RuntimeError(f"gdft_rism3d_run failed rc={rc}")
    return {
        "energy_ha": float(mf.e_tot) + float(out.dg_solv_ha),
        "converged": bool(out.converged),
        "dg_solv_kcal": float(out.dg_solv_kcal),
        "iters": int(out.iters),
    }


@register_calc(
    "cosmo_rs_pbe",
    category="solv",
    tags=("solv", "cosmo_rs"),
    applies=lambda m: (
        m.spin == 0 and m.natm <= 16 and "pbc" not in m.tags and "ecp" not in m.tags
    ),
    cost_rank=38,
)
def calc_cosmo_rs_pbe(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """COSMO-RS statistical-thermodynamic solvation and logP on PBE charges."""
    import ctypes

    from gdft import _ffi as ffi
    from gdft._bridge import require_lib_gdft

    mf = _make_mf(mol, "pbe").run()
    pr = gdft.prop.Properties(mf, flags=0).kernel()
    z = (ctypes.c_int * mol.natm)(*[int(mol.atom_charge(i)) for i in range(mol.natm)])
    xyz = np.ascontiguousarray(mol.atom_coords(unit="Bohr"), dtype=np.float64)
    q = np.ascontiguousarray(pr["mulliken"], dtype=np.float64)

    cfg = ffi.gdft_cosmo_rs_cfg()
    cfg.temp_k = 298.15
    cfg.solvent_id = 0
    cfg.nthreads = 2
    out = ffi.gdft_cosmo_rs_res()

    lib = require_lib_gdft()
    lib.gdft_cosmo_rs_run.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ffi.gdft_cosmo_rs_cfg),
        ctypes.POINTER(ffi.gdft_cosmo_rs_res),
    ]
    lib.gdft_cosmo_rs_run.restype = ctypes.c_int
    rc = lib.gdft_cosmo_rs_run(
        mol.natm,
        z,
        xyz.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        q.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.byref(cfg),
        ctypes.byref(out),
    )
    if rc != 0:
        raise RuntimeError(f"gdft_cosmo_rs_run failed rc={rc}")
    return {
        "energy_ha": float(mf.e_tot) + float(out.dg_solv_ha),
        "area_ang2": float(out.area_ang2),
        "dg_solv_kcal": float(out.dg_solv_kcal),
        "log_p": float(out.log_p),
    }


@register_calc(
    "gcdft_pbe",
    category="solv",
    tags=("solv", "electrochem"),
    applies=lambda m: (
        m.spin == 0 and m.natm <= 8 and "pbc" not in m.tags and "ecp" not in m.tags
    ),
    cost_rank=48,
)
def calc_gcdft_pbe(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Grand-canonical constant-potential DFT at U_SHE = 0 V with LPB electrolyte."""
    import ctypes

    from gdft import _ffi as ffi
    from gdft._bridge import require_lib_gdft

    mf = _make_mf(mol, "pbe")
    lib = require_lib_gdft()
    lib16 = require_lib_gdft()
    job, _inp, func, _buf = gdft.ad._c_job_mf(mf, nthreads=2)
    try:
        cfg = ffi.gdft_gcdft_cfg()
        cfg.u_she_v = 0.0
        cfg.use_u_she = 1
        cfg.temp_k = 300.0
        cfg.eps_solv = 78.3553
        cfg.max_iter = 30
        cfg.tol = 1e-5
        out = ffi.gdft_gcdft_res()
        lib.gdft_gcdft_run.argtypes = [
            ctypes.POINTER(ffi.gdft_job),
            ctypes.POINTER(ffi.gdft_gcdft_cfg),
            ctypes.POINTER(ffi.gdft_gcdft_res),
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.gdft_gcdft_run.restype = ctypes.c_int
        rc = lib.gdft_gcdft_run(
            ctypes.byref(job), ctypes.byref(cfg), ctypes.byref(out), None
        )
        if rc != 0:
            raise RuntimeError(f"gdft_gcdft_run failed rc={rc}")
        return {
            "energy_ha": float(out.omega),
            "nelec": float(out.nelec),
            "mu_e_ha": float(out.mu_e_ha),
            "iters": int(out.iters),
        }
    finally:
        lib16.gdft_func_close(func)


@register_calc(
    "fmo_pbe",
    category="multiscale",
    tags=("multiscale", "fmo"),
    applies=lambda m: (
        m.spin == 0
        and bool(m.extra.get("frags"))
        and m.natm <= 12
        and "pbc" not in m.tags
        and "ecp" not in m.tags
    ),
    cost_rank=54,
)
def calc_fmo_pbe(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Fragment molecular orbital FMO2-PBE decomposition across molecular fragments."""
    import ctypes

    from gdft import _ffi as ffi
    from gdft._bridge import require_lib_gdft

    mf = _make_mf(mol, "pbe")
    lib = require_lib_gdft()
    lib16 = require_lib_gdft()
    job, _inp, func, _buf = gdft.ad._c_job_mf(mf, nthreads=2)
    try:
        nfrag, labels = _frag_labels(spec, mol.natm)
        af = (ctypes.c_int * mol.natm)(*labels)
        et = ctypes.c_double()
        ec = ctypes.c_double()
        lib.gdft_fmo_fmm_run.argtypes = [
            ctypes.POINTER(ffi.gdft_job),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.gdft_fmo_fmm_run.restype = ctypes.c_int
        rc = lib.gdft_fmo_fmm_run(
            ctypes.byref(job),
            nfrag,
            af,
            2,
            8.0,
            5.5,
            0,
            0,
            ctypes.byref(et),
            ctypes.byref(ec),
            None,
        )
        if rc != 0:
            raise RuntimeError(f"gdft_fmo_fmm_run failed rc={rc}")
        return {
            "energy_ha": float(et.value),
            "e_corr_ha": float(ec.value),
            "n_frag": nfrag,
        }
    finally:
        lib16.gdft_func_close(func)


@register_calc(
    "oniom_pbe",
    category="multiscale",
    tags=("multiscale", "oniom"),
    applies=lambda m: (
        m.spin == 0
        and bool(m.extra.get("frags"))
        and m.natm <= 12
        and "pbc" not in m.tags
        and "ecp" not in m.tags
    ),
    cost_rank=54,
)
def calc_oniom_pbe(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Two-layer subtractive ONIOM(PBE:HF) multiscale embedding."""
    import ctypes

    from gdft import _ffi as ffi
    from gdft._bridge import require_lib_gdft

    mf_hi = _make_mf(mol, "pbe")
    mf_lo = _make_mf(mol, None)
    lib = require_lib_gdft()
    lib16 = require_lib_gdft()
    job, _inp, func_hi, _b1 = gdft.ad._c_job_mf(mf_hi, nthreads=2)
    job_lo, _inp_lo, func_lo, _b2 = gdft.ad._c_job_mf(mf_lo, nthreads=2)
    try:
        _, labels = _frag_labels(spec, mol.natm)
        lay = (ctypes.c_int * mol.natm)(*[0 if v == 0 else 1 for v in labels])
        lhost = (ctypes.c_int * mol.natm)(*([-1] * mol.natm))
        lz = (ctypes.c_int * mol.natm)(*([0] * mol.natm))
        lsc = (ctypes.c_double * mol.natm)(*([0.0] * mol.natm))
        sp = ffi.gdft_oniom_spec()
        sp.nlayers = 2
        sp.embed = 0
        sp.funcs[0] = job.func
        sp.funcs[1] = job_lo.func
        sp.bases[0] = job.basis
        sp.bases[1] = job_lo.basis
        sp.elems[0] = job.elems
        sp.elems[1] = job_lo.elems
        sp.nelems[0] = job.nelem
        sp.nelems[1] = job_lo.nelem
        sp.layer = lay
        sp.link_host = lhost
        sp.link_z = lz
        sp.link_scale = lsc

        res = ffi.gdft_res()
        lib.gdft_oniom_run.argtypes = [
            ctypes.POINTER(ffi.gdft_job),
            ctypes.POINTER(ffi.gdft_oniom_spec),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ffi.gdft_res),
        ]
        lib.gdft_oniom_run.restype = ctypes.c_int
        rc = lib.gdft_oniom_run(
            ctypes.byref(job), ctypes.byref(sp), ffi.GDFT_SP, 0, None, ctypes.byref(res)
        )
        if rc != 0:
            raise RuntimeError(f"gdft_oniom_run failed rc={rc}")
        return {
            "energy_ha": float(res.energy),
            "iters": int(res.iters),
            "nlayers": 2,
        }
    finally:
        lib16.gdft_func_close(func_hi)
        lib16.gdft_func_close(func_lo)


@register_calc(
    "instanton_pbe",
    category="dyn",
    tags=("dyn", "tunneling"),
    applies=lambda m: (
        m.spin == 0 and m.natm <= 4 and "pbc" not in m.tags and "ecp" not in m.tags
    ),
    cost_rank=52,
)
def calc_instanton_pbe(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Ring-polymer instanton quantum tunneling rate anchored to PBE SCF."""
    import ctypes

    from gdft import _ffi as ffi
    from gdft._bridge import require_lib_gdft

    mf = _make_mf(mol, "pbe").run()
    cb_t = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_void_p,
    )

    @cb_t
    def _pes(_dof: int, x_p: Any, e_p: Any, g_p: Any, h_p: Any, _ctx: Any) -> int:
        x = float(x_p[0])
        a = 0.01
        if e_p:
            e_p[0] = a * (x * x - 1.0) ** 2
        if g_p:
            g_p[0] = 4.0 * a * x * (x * x - 1.0)
        if h_p:
            h_p[0] = 4.0 * a * (3.0 * x * x - 1.0)
        return 0

    mass = np.array([1836.15], dtype=np.float64)
    x_ts = np.array([0.0], dtype=np.float64)
    ts_m = np.array([1.0], dtype=np.float64)
    cfg = ffi.gdft_inst_cfg()
    cfg.dof = 1
    cfg.n_beads = 8
    cfg.max_iter = 40
    cfg.nthreads = 2
    cfg.temp_k = 150.0
    cfg.tol = 1e-5
    cfg.v_react = 0.0
    cfg.w_react_prod = 0.006
    cfg.init_spread = 0.3
    cfg.mass = mass.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    cfg.x_ts = x_ts.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    cfg.ts_mode = ts_m.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    out = ffi.gdft_inst_res()

    lib = require_lib_gdft()
    lib.gdft_instanton_run.argtypes = [
        ctypes.POINTER(ffi.gdft_inst_cfg),
        cb_t,
        ctypes.c_void_p,
        ctypes.POINTER(ffi.gdft_inst_res),
    ]
    lib.gdft_instanton_run.restype = ctypes.c_int
    rc = lib.gdft_instanton_run(ctypes.byref(cfg), _pes, None, ctypes.byref(out))
    try:
        if rc != 0:
            raise RuntimeError(f"gdft_instanton_run failed rc={rc}")
        return {
            "energy_ha": float(mf.e_tot),
            "converged": bool(out.converged),
            "t_cross_k": float(out.t_cross_k),
            "action_s": float(out.action_s),
            "kappa_tun": float(out.kappa_tun),
        }
    finally:
        lib.gdft_inst_res_free(ctypes.byref(out))


@register_calc(
    "neb_pbe",
    category="ts",
    tags=("ts", "path"),
    applies=lambda m: (
        m.spin == 0 and 2 <= m.natm <= 4 and "pbc" not in m.tags and "ecp" not in m.tags
    ),
    cost_rank=58,
)
def calc_neb_pbe(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Nudged elastic band reaction-path optimization at PBE."""
    import ctypes

    from gdft import _ffi as ffi
    from gdft._bridge import require_lib_gdft

    mf = _make_mf(mol, "pbe")
    lib = require_lib_gdft()
    lib16 = require_lib_gdft()
    job, _inp, func, _buf = gdft.ad._c_job_mf(mf, nthreads=2)
    try:
        x0 = np.ascontiguousarray(
            mol.atom_coords(unit="Bohr").reshape(-1), dtype=np.float64
        )
        xr = x0.copy()
        xp = x0.copy()
        xp[-1] += 0.25
        nimg = 3
        pxyz = np.zeros(nimg * len(x0), dtype=np.float64)
        pe = np.zeros(nimg, dtype=np.float64)
        cfg = ffi.gdft_path_cfg()
        cfg.n_images = nimg
        cfg.max_iter = 5
        cfg.k_spring = 0.1
        cfg.fmax_tol = 1e-2
        cfg.nthreads = 2
        out = ffi.gdft_path_res()
        lib.gdft_neb_run.argtypes = [
            ctypes.POINTER(ffi.gdft_job),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ffi.gdft_path_cfg),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ffi.gdft_path_res),
        ]
        lib.gdft_neb_run.restype = ctypes.c_int
        rc = lib.gdft_neb_run(
            ctypes.byref(job),
            xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            xp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(cfg),
            pxyz.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            pe.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(out),
        )
        if rc != 0:
            raise RuntimeError(f"gdft_neb_run failed rc={rc}")
        return {
            "energy_ha": float(out.e_ts),
            "iters": int(out.iters),
            "ts_idx": int(out.ts_idx),
            "max_force": float(out.max_force),
        }
    finally:
        lib16.gdft_func_close(func)


@register_calc(
    "aims_ci",
    category="dyn",
    tags=("dyn", "nonadiabatic"),
    applies=lambda m: (
        m.spin == 0 and m.natm <= 6 and "pbc" not in m.tags and "ecp" not in m.tags
    ),
    cost_rank=52,
)
def calc_aims_ci(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Ab initio multiple spawning nonadiabatic dynamics at a conical intersection."""
    import ctypes

    from gdft import _ffi as ffi
    from gdft._bridge import require_lib_gdft

    mf = _make_mf(mol, "pbe").run()
    cb_t = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_void_p,
    )

    @cb_t
    def _pes(
        _dof: int, _nst: int, x_p: Any, e_p: Any, g_p: Any, nac_p: Any, _ctx: Any
    ) -> int:
        x = float(x_p[0])
        k = 0.02
        e_p[0] = 0.5 * k * (x + 0.5) ** 2
        e_p[1] = 0.5 * k * (x - 0.5) ** 2 + 0.01
        g_p[0] = k * (x + 0.5)
        g_p[1] = k * (x - 0.5)
        d01 = 0.005 / (1.0 + x * x)
        nac_p[0] = 0.0
        nac_p[1] = d01
        nac_p[2] = -d01
        nac_p[3] = 0.0
        return 0

    mass = np.array([1836.15], dtype=np.float64)
    alpha = np.array([4.0], dtype=np.float64)
    x0 = np.array([-0.5], dtype=np.float64)
    p0 = np.array([5.0], dtype=np.float64)
    cfg = ffi.gdft_aims_cfg()
    cfg.dof = 1
    cfg.nstates = 2
    cfg.init_state = 1
    cfg.nsteps = 10
    cfg.max_tbf = 8
    cfg.nthreads = 2
    cfg.dt = 5.0
    cfg.spawn_thresh = 0.01
    cfg.min_overlap = 0.5
    cfg.mass = mass.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    cfg.alpha = alpha.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    cfg.x0 = x0.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    cfg.p0 = p0.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    out = ffi.gdft_aims_res()

    lib = require_lib_gdft()
    lib.gdft_aims_run.argtypes = [
        ctypes.POINTER(ffi.gdft_aims_cfg),
        cb_t,
        ctypes.c_void_p,
        ctypes.POINTER(ffi.gdft_aims_res),
    ]
    lib.gdft_aims_run.restype = ctypes.c_int
    rc = lib.gdft_aims_run(ctypes.byref(cfg), _pes, None, ctypes.byref(out))
    try:
        if rc != 0:
            raise RuntimeError(f"gdft_aims_run failed rc={rc}")
        return {
            "energy_ha": float(mf.e_tot),
            "n_tbf_final": int(out.n_tbf_final),
            "n_spawns": int(out.n_spawns),
            "norm_final": float(out.norm_final),
            "aims_e_drift_ha": abs(float(out.e_final) - float(out.e_init)),
        }
    finally:
        lib.gdft_aims_res_free(ctypes.byref(out))


@register_calc(
    "mode_track_pbe",
    category="hess",
    tags=("hess", "mode_track"),
    applies=lambda m: (
        m.spin == 0 and 2 <= m.natm <= 6 and "pbc" not in m.tags and "ecp" not in m.tags
    ),
    cost_rank=48,
)
def calc_mode_track_pbe(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Selective Davidson vibrational mode-tracking at PBE."""
    import ctypes

    from gdft import _ffi as ffi
    from gdft._bridge import require_lib_gdft

    mf = _make_mf(mol, "pbe")
    lib = require_lib_gdft()
    lib16 = require_lib_gdft()
    job, _inp, func, _buf = gdft.ad._c_job_mf(mf, nthreads=2)
    try:
        mass = _atom_masses(mol)
        dof = 3 * mol.natm
        guess = np.zeros(dof, dtype=np.float64)
        coords = np.asarray(mol.atom_coords(unit="Bohr"), dtype=np.float64)
        dv = coords[1] - coords[0]
        nrm = float(np.linalg.norm(dv))
        if nrm > 1e-8:
            dv = dv / nrm
            guess[0:3] = -dv
            guess[3:6] = dv
        else:
            guess[2] = -1.0
            guess[5] = 1.0
        mode_out = np.zeros(dof, dtype=np.float64)
        cfg = ffi.gdft_mode_track_cfg()
        cfg.max_iter = 10
        cfg.res_tol = 1e-4
        cfg.fd_step = 1e-3
        out = ffi.gdft_mode_track_res()
        lib.gdft_mode_track_run.argtypes = [
            ctypes.POINTER(ffi.gdft_job),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ffi.gdft_mode_track_cfg),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ffi.gdft_mode_track_res),
        ]
        lib.gdft_mode_track_run.restype = ctypes.c_int
        rc = lib.gdft_mode_track_run(
            ctypes.byref(job),
            mass.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            guess.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(cfg),
            mode_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(out),
        )
        if rc != 0:
            raise RuntimeError(f"gdft_mode_track_run failed rc={rc}")
        mf_sp = _make_mf(mol, "pbe").run()
        return {
            "energy_ha": float(mf_sp.e_tot),
            "converged": bool(out.converged),
            "iters": int(out.iters),
            "freq_cm": float(out.freq_cm),
        }
    finally:
        lib16.gdft_func_close(func)


@register_calc(
    "aimd_nvt",
    category="dyn",
    tags=("dyn", "nvt"),
    applies=lambda m: (
        m.spin == 0 and m.natm <= 4 and "pbc" not in m.tags and "ecp" not in m.tags
    ),
    cost_rank=56,
)
def calc_aimd_nvt(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Born-Oppenheimer NVT AIMD with Bussi-CSVR canonical velocity rescaling."""
    import ctypes

    from gdft import _ffi as ffi
    from gdft._bridge import require_lib_gdft

    mf = _make_mf(mol, "pbe")
    lib = require_lib_gdft()
    lib16 = require_lib_gdft()
    cb_t = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.POINTER(ffi.gdft_md_pt))
    lib.gdft_md_run.argtypes = [
        ctypes.POINTER(ffi.gdft_job),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_double),
        cb_t,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ffi.gdft_res),
    ]
    lib.gdft_md_run.restype = ctypes.c_int
    pts: list[tuple[float, float]] = []

    @cb_t
    def _trace(_ctx: Any, mp_p: Any) -> None:
        mp = mp_p.contents
        pts.append((float(mp.e_tot), float(mp.temp_k)))

    job, _inp, func, _buf = gdft.ad._c_job_mf(mf, nthreads=2)
    try:
        xyz_out = np.zeros(3 * mol.natm, dtype=np.float64)
        res = ffi.gdft_res()
        rc = lib.gdft_md_run(
            ctypes.byref(job),
            0,
            1,
            4,
            0.5,
            300.0,
            None,
            _trace,
            None,
            xyz_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(res),
        )
        if rc != 0:
            raise RuntimeError(f"gdft_md_run NVT failed rc={rc}")
        return {
            "energy_ha": float(res.energy),
            "nsteps": len(pts),
            "temp_final_k": float(pts[-1][1]) if pts else 0.0,
        }
    finally:
        lib16.gdft_func_close(func)


@register_calc(
    "nbo_b3lyp",
    category="prop",
    tags=("prop", "nbo"),
    applies=lambda m: (
        m.spin == 0 and m.natm <= 16 and "pbc" not in m.tags and "ecp" not in m.tags
    ),
    cost_rank=34,
)
def calc_nbo_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Natural bond orbital population analysis at B3LYP."""
    from gdft import _ffi as ffi

    mf = _make_mf(mol, "b3lyp").run()
    out = gdft.prop.Properties(mf, flags=ffi.GDFT_PROP_NBO).kernel()
    q = np.asarray(out["mulliken"], dtype=np.float64)
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged),
        "q_abs_max": float(np.max(np.abs(q))) if len(q) > 0 else 0.0,
    }


@register_calc(
    "pop_ext_b3lyp",
    category="prop",
    tags=("prop", "population"),
    applies=lambda m: (
        m.spin == 0 and m.natm <= 16 and "pbc" not in m.tags and "ecp" not in m.tags
    ),
    cost_rank=35,
)
def calc_pop_ext_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Hirshfeld and CM5 extended atomic charge analysis at B3LYP."""
    from gdft import _ffi as ffi

    mf = _make_mf(mol, "b3lyp").run()
    out = gdft.prop.Properties(
        mf, flags=ffi.GDFT_PROP_CM5 | ffi.GDFT_PROP_HIRSH
    ).kernel()
    q_cm5 = np.asarray(out["esp_q"], dtype=np.float64)
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged),
        "cm5_abs_max": float(np.max(np.abs(q_cm5))) if len(q_cm5) > 0 else 0.0,
    }


@register_calc(
    "lo_ibo",
    category="prop",
    tags=("prop", "localization"),
    applies=lambda m: (
        m.spin == 0 and m.natm <= 16 and "pbc" not in m.tags and "ecp" not in m.tags
    ),
    cost_rank=32,
)
def calc_lo_ibo(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Intrinsic bond orbital localization on occupied B3LYP orbitals."""
    mf = _make_mf(mol, "b3lyp").run()
    occ_c = np.asarray(mf.mo_coeff, dtype=np.float64)[:, np.asarray(mf.mo_occ) > 0]
    lo = gdft.lo.IBO(mol, occ_c).run()
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(lo.converged),
        "iters": int(lo.iters),
        "nocc": int(occ_c.shape[1]),
    }


@register_calc(
    "sym_b3lyp",
    category="prop",
    tags=("prop", "symmetry"),
    applies=lambda m: m.natm <= 24 and "pbc" not in m.tags and "ecp" not in m.tags,
    cost_rank=28,
)
def calc_sym_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Point-group symmetry detection paired with B3LYP SCF."""
    gpname, _orig, _axes = gdft.symm.detect_symm(mol)
    mf = _make_mf(mol, "b3lyp").run()
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged),
        "point_group": str(gpname),
    }


@register_calc(
    "dcg_4c",
    category="rel",
    tags=("rel", "gaunt"),
    applies=lambda m: (
        m.spin == 0 and m.natm <= 3 and "pbc" not in m.tags and "ecp" not in m.tags
    ),
    cost_rank=70,
)
def calc_dcg_4c(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Four-component Dirac-Coulomb-Gaunt SCF via gdft.x2c.dcb_scf."""
    res = gdft.x2c.dcb_scf(mol, with_gaunt=True, nthreads=2)
    return {
        "energy_ha": float(res["e_tot"]),
        "converged": bool(res["converged"]),
        "n2c": int(res["n2c"]),
    }


@register_calc(
    "dcb_breit_4c",
    category="rel",
    tags=("rel", "breit"),
    applies=lambda m: (
        m.spin == 0 and m.natm <= 3 and "pbc" not in m.tags and "ecp" not in m.tags
    ),
    cost_rank=78,
)
def calc_dcb_breit_4c(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Four-component Dirac-Coulomb-Breit SCF via gdft.x2c.dcb_scf."""
    res = gdft.x2c.dcb_scf(mol, with_breit=True, nthreads=2)
    return {
        "energy_ha": float(res["e_tot"]),
        "converged": bool(res["converged"]),
        "n2c": int(res["n2c"]),
    }


@register_calc(
    "pbc_gto_scf",
    category="pbc",
    tags=("pbc", "gto"),
    applies=lambda m: "pbc" in m.tags and bool(m.extra.get("gto_pbc")),
    cost_rank=54,
)
def calc_pbc_gto_scf(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Periodic Gaussian-basis k-point Hartree-Fock SCF."""
    from gdft.pbc.scf import KRHF

    cell = _pbc_cell(spec, basis="sto-3g")
    mf = KRHF(cell, kpts=cell.make_kpts([2, 2, 2])).run()
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged),
    }


@register_calc(
    "pbc_mp2",
    category="pbc",
    tags=("pbc", "mp2"),
    applies=lambda m: "pbc" in m.tags and bool(m.extra.get("gto_pbc")),
    cost_rank=62,
)
def calc_pbc_mp2(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Periodic k-point DF-MP2 correlation energy."""
    from gdft.pbc.mp import KMP2
    from gdft.pbc.scf import KRHF

    cell = _pbc_cell(spec, basis="sto-3g")
    mf = KRHF(cell, kpts=cell.make_kpts([2, 2, 2])).run()
    mp = KMP2(mf).run()
    return {
        "energy_ha": float(mp.e_tot),
        "e_corr_ha": float(mp.e_corr),
        "converged": bool(mp.converged),
    }


@register_calc(
    "qcschema_roundtrip",
    category="interop",
    tags=("interop", "qcschema"),
    applies=lambda m: m.natm <= 16 and "pbc" not in m.tags and "ecp" not in m.tags,
    cost_rank=26,
)
def calc_qcschema_roundtrip(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """In-memory MolSSI QCSchema molecule export, reload, and AtomicInput execution."""
    mol_dict = gdft.qcschema.qcschema_mol(mol)
    reloaded = gdft.qcschema.qcschema_load_mol(mol_dict, basis=mol.basis)
    out = gdft.qcschema.compute(
        {
            "molecule": mol_dict,
            "driver": "energy",
            "model": {"method": "pbe", "basis": mol.basis},
        }
    )
    return {
        "energy_ha": float(out["return_result"]),
        "success": bool(out["success"]),
        "natm_rt": int(reloaded.natm),
    }


def _opt_freq_dft(mol: gdft.Mole, spec: MoleculeSpec, xc: str) -> dict[str, Any]:
    """Run DFT geometry optimization followed by analytic harmonic frequency analysis."""
    mf = _make_mf(mol, xc)
    opt = gdft.geomopt.Optimizer(mf, max_steps=40).run()
    mol_eq = opt.mol_eq
    assert mol_eq is not None
    mf_eq = _make_mf(mol_eq, xc).run()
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
    "opt_freq_pbe",
    category="opt",
    tags=("g16_workflow",),
    applies=lambda m: m.natm >= 2 and m.natm <= 16 and "pbc" not in m.tags,
    cost_rank=62,
)
def calc_opt_freq_pbe(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Compound PBE geometry optimization, harmonic frequencies, and thermochemistry."""
    return _opt_freq_dft(mol, spec, "pbe")


@register_calc(
    "opt_freq_r2scan",
    category="opt",
    tags=("g16_workflow",),
    applies=lambda m: m.natm >= 2 and m.natm <= 16 and "pbc" not in m.tags,
    cost_rank=66,
)
def calc_opt_freq_r2scan(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Compound meta-GGA r2SCAN geometry optimization and harmonic frequencies."""
    return _opt_freq_dft(mol, spec, "r2scan")


@register_calc(
    "opt_freq_pcm_b3lyp",
    category="solv",
    tags=("g16_workflow", "solv"),
    applies=lambda m: m.natm >= 2 and m.natm <= 16 and "pbc" not in m.tags,
    cost_rank=68,
)
def calc_opt_freq_pcm_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """IEF-PCM water-solvated B3LYP geometry optimization and harmonic frequencies."""
    mf = gdft.solvent.PCM(_make_mf(mol, "b3lyp"), solvent="water")
    opt = gdft.geomopt.Optimizer(mf, max_steps=40).run()
    mol_eq = opt.mol_eq
    assert mol_eq is not None
    mf_eq = gdft.solvent.PCM(_make_mf(mol_eq, "b3lyp"), solvent="water").run()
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
    "ts_freq_b3lyp",
    category="ts",
    tags=("g16_workflow",),
    applies=lambda m: (
        m.natm >= 3 and m.natm <= 16 and "ts_guess" in m.tags and "pbc" not in m.tags
    ),
    cost_rank=68,
)
def calc_ts_freq_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Transition-state search with initial analytic Hessian followed by frequency check."""
    mf = _make_mf(mol, "b3lyp")
    opt = gdft.geomopt.Optimizer(mf, ts=True, calcfc=1, max_steps=40).run()
    mol_ts = opt.mol_eq
    assert mol_ts is not None
    mf_ts = _make_mf(mol_ts, "b3lyp").run()
    h = mf_ts.Hessian()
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
    "stab_opt_b3lyp",
    category="prop",
    tags=("g16_workflow",),
    applies=lambda m: m.natm <= 12 and "pbc" not in m.tags and "ecp" not in m.tags,
    cost_rank=36,
)
def calc_stab_opt_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """B3LYP wavefunction stability check with broken-symmetry orbital re-optimization."""
    mf = gdft.dft.UKS(mol, xc="b3lyp").run()
    e_before = float(mf.e_tot)
    status, eig_min = mf.stability(opt=True)
    e_after = float(mf.e_tot)
    return {
        "energy_ha": e_after,
        "e_before_ha": e_before,
        "e_drop_ha": float(e_before - e_after),
        "converged": bool(mf.converged),
        "stable": status == 0,
        "stab_status": int(status),
        "eig_min": float(eig_min),
    }


@register_calc(
    "td_opt_b3lyp",
    category="td",
    tags=("g16_workflow",),
    applies=lambda m: (
        m.spin == 0 and m.natm >= 2 and m.natm <= 14 and "pbc" not in m.tags
    ),
    cost_rank=64,
)
def calc_td_opt_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Excited-state S1 geometry optimization and vertical TD-DFT emission at B3LYP."""
    mf = _make_mf(mol, "b3lyp")
    opt = gdft.geomopt.Optimizer(mf, root=1, max_steps=25).run()
    mol_eq = opt.mol_eq
    assert mol_eq is not None
    mf_eq = _make_mf(mol_eq, "b3lyp").run()
    td = gdft.tdscf.TDDFT(mf_eq, nstates=3).run()
    e_exc = np.asarray(td.e, dtype=np.float64)
    return {
        "energy_ha": float(opt.e_tot),
        "opt_converged": bool(opt.converged),
        "nsteps": int(opt.nsteps),
        "grad_max": float(opt.grad_max),
        "s1_exc_ha": float(e_exc[0]) if len(e_exc) > 0 else 0.0,
    }


@register_calc(
    "nmr_pcm_b3lyp",
    category="solv",
    tags=("g16_workflow", "solv", "c1_asym"),
    applies=lambda m: (
        m.spin == 0
        and (
            m.natm <= 16
            or ("c1_asym" in m.tags and "solvation" in m.tags and m.natm <= 24)
        )
        and "pbc" not in m.tags
        and "ecp" not in m.tags
    ),
    cost_rank=42,
)
def calc_nmr_pcm_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Water-solvated IEF-PCM GIAO-NMR isotropic magnetic shieldings at B3LYP."""
    mf = gdft.solvent.PCM(_make_mf(mol, "b3lyp"), solvent="water").run()
    iso = gdft.prop.NMR(mf).kernel()
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged),
        "nmr_iso_mean": float(np.mean(iso)) if len(iso) else None,
        "nmr_iso_span": float(np.max(iso) - np.min(iso)) if len(iso) else 0.0,
    }


@register_calc(
    "vpt2_anharm_b3lyp",
    category="spec",
    tags=("g16_workflow", "spec"),
    applies=lambda m: (
        m.spin == 0
        and m.natm >= 2
        and m.natm <= 10
        and "pbc" not in m.tags
        and "ecp" not in m.tags
    ),
    cost_rank=70,
)
def calc_vpt2_anharm_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """In-memory anharmonic VPT2 vibrational frequencies and ZPE at B3LYP."""
    import re as _re

    job = gdft.g16.G16Job.from_mol(mol, method="b3lyp", freq_anharm=True)
    res = job.run()
    anharm = [
        float(m.group(1))
        for m in _re.finditer(r"Anharm\s*=\s*([+-]?\d+(?:\.\d+)?)", res.log)
    ]
    zpe_m = _re.search(
        r"Anharmonic Zero-Point Energy\s*=\s*([+-]?\d+(?:\.\d+)?)", res.log
    )
    return {
        "energy_ha": float(res.e_tot),
        "converged": bool(res.converged),
        "n_anharm": len(anharm),
        "anharm_max_cm": float(max(anharm)) if anharm else 0.0,
        "anharm_zpe_cm": float(zpe_m.group(1)) if zpe_m else 0.0,
    }


@register_calc(
    "optrot_b3lyp",
    category="spec",
    tags=("g16_workflow", "chiroptical", "c1_asym"),
    applies=lambda m: (
        m.spin == 0
        and m.natm >= 4
        and m.natm <= 14
        and "pbc" not in m.tags
        and "ecp" not in m.tags
    ),
    cost_rank=48,
)
def calc_optrot_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Chiroptical electric-magnetic polarizability and optical rotation response at B3LYP."""
    mf = _make_mf(mol, "b3lyp").run()
    pol = gdft.prop.Polarizability(mf).kernel()
    roa = gdft.prop.ROA(mf).kernel()
    dip = np.asarray(roa["dip"], dtype=np.float64)
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged),
        "polar_iso": float(np.trace(pol) / 3.0),
        "dip_norm": float(np.linalg.norm(dip)),
    }


@register_calc(
    "cp_grad_mp2",
    category="nc",
    tags=("g16_workflow",),
    applies=lambda m: (
        "frags" in m.extra and m.spin == 0 and m.natm <= 10 and "ecp" not in m.tags
    ),
    cost_rank=64,
)
def calc_cp_grad_mp2(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Boys-Bernardi counterpoise-corrected MP2 energy and nuclear gradient on a dimer."""
    from gdft.geomopt import ANG_PER_BOHR

    bas = mol.basis
    n1, _n2 = spec.extra["frags"]
    a_str, b_str, ag_str, bg_str = _split_frags(mol, spec)
    kw: dict[str, Any] = {"basis": bas, "unit": "Angstrom", "verbose": 0}

    def _mp2_eg(m_obj: gdft.Mole) -> tuple[float, np.ndarray]:
        mf_i = _make_mf(m_obj, None).run()
        mp_i = gdft.mp.MP2(mf_i).run()
        g_i = np.asarray(mp_i.nuc_grad_method().kernel(), dtype=np.float64)
        return float(mp_i.e_tot), g_i

    def _mp2_fd(atom_str: str) -> tuple[float, np.ndarray]:
        lines = [
            ln.strip().split() for ln in atom_str.strip().splitlines() if ln.strip()
        ]
        syms = [p[0] for p in lines]
        coords = np.array([[float(p[1]), float(p[2]), float(p[3])] for p in lines])
        m0 = gdft.M(atom=atom_str, **kw)
        e0 = float(gdft.mp.MP2(_make_mf(m0, None).run()).run().e_tot)
        step_bohr = 1e-3
        step_ang = step_bohr * ANG_PER_BOHR
        grad = np.zeros_like(coords)
        for ia in range(len(syms)):
            for ic in range(3):
                cp = coords.copy()
                cm = coords.copy()
                cp[ia, ic] += step_ang
                cm[ia, ic] -= step_ang
                sp_str = "\n".join(
                    f"{s} {c[0]:.10f} {c[1]:.10f} {c[2]:.10f}"
                    for s, c in zip(syms, cp, strict=True)
                )
                sm_str = "\n".join(
                    f"{s} {c[0]:.10f} {c[1]:.10f} {c[2]:.10f}"
                    for s, c in zip(syms, cm, strict=True)
                )
                ep = float(
                    gdft.mp.MP2(_make_mf(gdft.M(atom=sp_str, **kw), None).run())
                    .run()
                    .e_tot
                )
                em = float(
                    gdft.mp.MP2(_make_mf(gdft.M(atom=sm_str, **kw), None).run())
                    .run()
                    .e_tot
                )
                grad[ia, ic] = (ep - em) / (2.0 * step_bohr)
        return e0, grad

    e_ab, g_ab = _mp2_eg(mol)
    e_a, g_a = _mp2_eg(gdft.M(atom=a_str, **kw))
    e_b, g_b = _mp2_eg(gdft.M(atom=b_str, **kw))
    e_ag, g_ag = _mp2_fd(ag_str)
    e_bg, g_bg = _mp2_fd(bg_str)
    g_a_pad = np.zeros_like(g_ab)
    g_b_pad = np.zeros_like(g_ab)
    g_a_pad[:n1] = g_a
    g_b_pad[n1:] = g_b
    g_cp = g_ab - (g_ag - g_a_pad) - (g_bg - g_b_pad)
    bsse = (e_a - e_ag) + (e_b - e_bg)
    return {
        "energy_ha": e_ab,
        "e_cp_ha": float(e_ab + bsse),
        "bsse_ha": float(bsse),
        "grad_cp_rms": float(np.sqrt(np.mean(g_cp * g_cp))),
        "grad_cp_max": float(np.max(np.abs(g_cp))),
    }


@register_calc(
    "epr_full_b3lyp",
    category="prop",
    tags=("g16_workflow",),
    applies=lambda m: (
        m.spin > 0 and m.natm <= 12 and "pbc" not in m.tags and "ecp" not in m.tags
    ),
    cost_rank=44,
)
def calc_epr_full_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Full EPR g-tensor, hyperfine coupling, and ZFS D-tensor on an open-shell radical."""
    mf = _make_mf(mol, "b3lyp").run()
    g_res = gdft.x2c.epr_gtensor(mol)
    hf_res = gdft.x2c.epr_hyperfine(mol)
    a_iso = np.asarray(hf_res["a_iso_mhz"], dtype=np.float64)
    out: dict[str, Any] = {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged),
        "dg_iso_ppm": float(g_res["dg_iso_ppm"]),
        "a_iso_max_mhz": float(np.max(np.abs(a_iso))) if len(a_iso) else 0.0,
    }
    if mol.spin >= 2:
        zfs_res = gdft.x2c.epr_zfs(mol)
        out["zfs_d_cm"] = float(zfs_res["D_cm"])
        out["zfs_e_cm"] = float(zfs_res["E_cm"])
    return out


@register_calc(
    "opt_mp2",
    category="opt",
    tags=("g16_workflow",),
    applies=lambda m: (
        m.natm >= 2
        and m.natm <= 12
        and m.spin == 0
        and "pbc" not in m.tags
        and "ecp" not in m.tags
    ),
    cost_rank=58,
)
def calc_opt_mp2(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """MP2 geometry optimization via analytic MP2 gradients and ASE BFGS."""
    from ase import Atoms
    from ase.calculators.calculator import Calculator, all_changes
    from ase.optimize import BFGS
    from ase.units import Bohr, Hartree

    bas = mol.basis

    class _MP2OptCalc(Calculator):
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
                unit="Angstrom",
                verbose=0,
            )
            mf_i = _make_mf(mc, None).run()
            mp_i = gdft.mp.MP2(mf_i).run()
            g_i = mp_i.nuc_grad_method().kernel()
            self.results["energy"] = float(mp_i.e_tot) * Hartree
            self.results["forces"] = -np.asarray(g_i, dtype=np.float64) * (
                Hartree / Bohr
            )

    symbols = []
    positions = []
    for ln in spec.atoms.strip().splitlines():
        parts = ln.strip().split()
        if parts:
            symbols.append(parts[0])
            positions.append([float(parts[1]), float(parts[2]), float(parts[3])])
    atoms = Atoms(symbols=symbols, positions=positions)
    atoms.calc = _MP2OptCalc()
    dyn = BFGS(atoms, logfile=None, trajectory=None)
    opt_conv = bool(dyn.run(fmax=5e-2, steps=25))
    e_ha = float(atoms.get_potential_energy() / Hartree)
    forces = atoms.get_forces()
    return {
        "energy_ha": e_ha,
        "converged": opt_conv,
        "nsteps": int(dyn.nsteps),
        "fmax_ev_ang": float(np.max(np.linalg.norm(forces, axis=1))),
    }


@register_calc(
    "pcm_tddft_b3lyp",
    category="solv",
    tags=("g16_workflow", "solv"),
    applies=lambda m: (
        m.spin == 0 and m.natm <= 16 and "pbc" not in m.tags and "ecp" not in m.tags
    ),
    cost_rank=42,
)
def calc_pcm_tddft_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Water-solvated IEF-PCM vertical TD-DFT electronic excitations at B3LYP."""
    mf = gdft.solvent.PCM(_make_mf(mol, "b3lyp"), solvent="water").run()
    td = gdft.tdscf.TDDFT(mf, nstates=5).run()
    e_exc = np.asarray(td.e, dtype=np.float64)
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged),
        "nstates": len(e_exc),
        "s1_exc_ha": float(e_exc[0]) if len(e_exc) > 0 else 0.0,
    }


@register_calc(
    "pop_full_b3lyp",
    category="prop",
    tags=("g16_workflow", "population"),
    applies=lambda m: (
        m.spin == 0 and m.natm <= 16 and "pbc" not in m.tags and "ecp" not in m.tags
    ),
    cost_rank=36,
)
def calc_pop_full_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Combined NBO, Hirshfeld, CM5 population analysis and dipole moment at B3LYP."""
    from gdft import _ffi as ffi

    mf = _make_mf(mol, "b3lyp").run()
    out = gdft.prop.Properties(
        mf, flags=ffi.GDFT_PROP_NBO | ffi.GDFT_PROP_HIRSH | ffi.GDFT_PROP_CM5
    ).kernel()
    dip = np.asarray(out["dip"], dtype=np.float64)
    q_mul = np.asarray(out["mulliken"], dtype=np.float64)
    q_esp = np.asarray(out["esp_q"], dtype=np.float64)
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged),
        "dip_norm": float(np.linalg.norm(dip)),
        "mulliken_abs_max": float(np.max(np.abs(q_mul))) if len(q_mul) else 0.0,
        "hirsh_abs_max": float(np.max(np.abs(q_esp))) if len(q_esp) else 0.0,
    }


_POPLE_ELEMS = frozenset(
    (
        "H",
        "Li",
        "Be",
        "B",
        "C",
        "N",
        "O",
        "F",
        "Ne",
        "Na",
        "Mg",
        "Al",
        "Si",
        "P",
        "S",
        "Cl",
        "Ar",
    )
)
_DAUG_ELEMS = frozenset(("H", "He", "B", "C", "N", "O", "F", "Ne"))
_EPR3_ELEMS = frozenset(("H", "B", "C", "N", "O", "F"))


def _spec_elems(spec: MoleculeSpec) -> frozenset[str]:
    return frozenset(
        ln.split()[0] for ln in spec.atoms.strip().splitlines() if ln.strip()
    )


def _basis_grad_pbe(
    spec: MoleculeSpec,
    *,
    basis: str,
    cart: bool = False,
    ecp: str | None = None,
) -> dict[str, Any]:
    mol_b = gdft.M(
        atom=spec.atoms,
        basis=basis,
        charge=spec.charge,
        spin=spec.spin,
        cart=cart,
        ecp=ecp,
        unit="Angstrom",
    )
    mf = _make_mf(mol_b, "pbe").run()
    grad = np.asarray(mf.nuc_grad_method().kernel(), dtype=np.float64)
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged),
        "nao": int(mol_b.nao),
        "grad_norm": float(np.linalg.norm(grad)),
        "grad_max": float(np.max(np.abs(grad))),
    }


@register_calc(
    "grad_pople_cart_pbe",
    category="grad",
    tags=("basis_stress", "cart"),
    applies=lambda m: (
        m.natm <= 8
        and "pbc" not in m.tags
        and "ecp" not in m.tags
        and _spec_elems(m) <= _POPLE_ELEMS
    ),
    cost_rank=28,
)
def calc_grad_pople_cart_pbe(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Pople 6D Cartesian 6-311++G(d,p) PBE SCF and analytic nuclear gradient."""
    return _basis_grad_pbe(spec, basis="6-311++g(d,p)", cart=True)


@register_calc(
    "grad_pople_3df3pd_pbe",
    category="grad",
    tags=("basis_stress",),
    applies=lambda m: (
        m.natm <= 6
        and "pbc" not in m.tags
        and "ecp" not in m.tags
        and _spec_elems(m) <= _POPLE_ELEMS
    ),
    cost_rank=34,
)
def calc_grad_pople_3df3pd_pbe(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Pople diffuse triple-polarization 6-311++G(3df,3pd) PBE SCF and analytic gradient."""
    return _basis_grad_pbe(spec, basis="6-311++g(3df,3pd)", cart=False)


@register_calc(
    "grad_pople_3df3pd_cart_pbe",
    category="grad",
    tags=("basis_stress", "cart"),
    applies=lambda m: (
        m.spin == 0
        and m.natm <= 4
        and "pbc" not in m.tags
        and "ecp" not in m.tags
        and _spec_elems(m) <= _POPLE_ELEMS
    ),
    cost_rank=42,
)
def calc_grad_pople_3df3pd_cart_pbe(
    mol: gdft.Mole, spec: MoleculeSpec
) -> dict[str, Any]:
    """Cartesian 6d/10f 6-311++G(3df,3pd) PBE SCF and analytic nuclear gradient."""
    return _basis_grad_pbe(spec, basis="6-311++g(3df,3pd)", cart=True)


@register_calc(
    "grad_def2_qzvp_pbe",
    category="grad",
    tags=("basis_stress", "high_l"),
    applies=lambda m: (
        m.natm <= 4
        and "pbc" not in m.tags
        and "ecp" not in m.tags
        and _spec_elems(m) <= _POPLE_ELEMS
    ),
    cost_rank=38,
)
def calc_grad_def2_qzvp_pbe(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """High-angular-momentum def2-QZVP (g-function) PBE SCF and analytic gradient."""
    return _basis_grad_pbe(spec, basis="def2-qzvp", cart=False)


@register_calc(
    "grad_cc_pvqz_pbe",
    category="grad",
    tags=("basis_stress", "high_l"),
    applies=lambda m: (
        m.natm <= 4
        and "pbc" not in m.tags
        and "ecp" not in m.tags
        and _spec_elems(m) <= _POPLE_ELEMS
    ),
    cost_rank=38,
)
def calc_grad_cc_pvqz_pbe(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Dunning high-angular-momentum cc-pVQZ (g-function) PBE SCF and analytic gradient."""
    return _basis_grad_pbe(spec, basis="cc-pvqz", cart=False)


@register_calc(
    "polar_td_daug_b3lyp",
    category="prop",
    tags=("basis_stress", "diffuse"),
    applies=lambda m: (
        m.spin == 0
        and m.natm <= 5
        and "pbc" not in m.tags
        and "ecp" not in m.tags
        and _spec_elems(m) <= _DAUG_ELEMS
    ),
    cost_rank=44,
)
def calc_polar_td_daug_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Doubly augmented daug-cc-pVDZ B3LYP SCF, static polarizability, and TD-DFT."""
    mol_d = gdft.M(
        atom=spec.atoms,
        basis="daug-cc-pvdz",
        charge=spec.charge,
        spin=spec.spin,
        unit="Angstrom",
    )
    mf = _make_mf(mol_d, "b3lyp").run()
    pol = gdft.prop.Polarizability(mf).run()
    td = gdft.tdscf.TDDFT(mf, nstates=3).run()
    e_exc = np.asarray(td.e, dtype=np.float64)
    alpha = np.asarray(pol.polarizability(), dtype=np.float64)
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged),
        "nao": int(mol_d.nao),
        "alpha_iso_au": float(np.trace(alpha) / 3.0),
        "s1_exc_ha": float(e_exc[0]) if len(e_exc) else 0.0,
    }


@register_calc(
    "epr_epr3_b3lyp",
    category="prop",
    tags=("basis_stress", "epr"),
    applies=lambda m: (
        m.spin > 0
        and m.natm <= 6
        and "pbc" not in m.tags
        and "ecp" not in m.tags
        and _spec_elems(m) <= _EPR3_ELEMS
    ),
    cost_rank=42,
)
def calc_epr_epr3_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Core-tight EPR-III B3LYP open-shell g-tensor and isotropic hyperfine couplings."""
    mol_e = gdft.M(
        atom=spec.atoms,
        basis="epr-iii",
        charge=spec.charge,
        spin=spec.spin,
        unit="Angstrom",
    )
    mf = _make_mf(mol_e, "b3lyp").run()
    g_res = gdft.x2c.epr_gtensor(mol_e)
    hf_res = gdft.x2c.epr_hyperfine(mol_e)
    a_iso = np.asarray(hf_res["a_iso_mhz"], dtype=np.float64)
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged),
        "nao": int(mol_e.nao),
        "dg_iso_ppm": float(g_res["dg_iso_ppm"]),
        "a_iso_max_mhz": float(np.max(np.abs(a_iso))) if len(a_iso) else 0.0,
    }


@register_calc(
    "grad_ecp_lanl2dz_pbe",
    category="grad",
    tags=("ecp_stress",),
    applies=lambda m: "ecp" in m.tags and m.natm <= 12,
    cost_rank=30,
)
def calc_grad_ecp_lanl2dz_pbe(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """LANL2DZ effective core potential PBE SCF and analytic nuclear gradient."""
    return _basis_grad_pbe(spec, basis="lanl2dz", ecp="lanl2dz")


@register_calc(
    "grad_ecp_sdd_pbe",
    category="grad",
    tags=("ecp_stress",),
    applies=lambda m: "ecp" in m.tags and m.natm <= 12,
    cost_rank=30,
)
def calc_grad_ecp_sdd_pbe(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Stuttgart-Dresden SDD effective core potential PBE SCF and analytic gradient."""
    return _basis_grad_pbe(spec, basis="sdd", ecp="sdd")


@register_calc(
    "grad_ecp_sddall_pbe",
    category="grad",
    tags=("ecp_stress",),
    applies=lambda m: "ecp" in m.tags and m.natm <= 12,
    cost_rank=30,
)
def calc_grad_ecp_sddall_pbe(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """SDDALL all-heavy-element effective core potential PBE SCF and analytic gradient."""
    return _basis_grad_pbe(spec, basis="sddall", ecp="sddall")


@register_calc(
    "grad_ecp_cep31g_pbe",
    category="grad",
    tags=("ecp_stress",),
    applies=lambda m: "ecp" in m.tags and m.natm <= 12,
    cost_rank=30,
)
def calc_grad_ecp_cep31g_pbe(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Stevens-Basch-Krauss CEP-31G effective core potential PBE SCF and analytic gradient."""
    return _basis_grad_pbe(spec, basis="cep-31g", ecp="cep-31g")


@register_calc(
    "grad_ecp_shc_pbe",
    category="grad",
    tags=("ecp_stress",),
    applies=lambda m: "ecp" in m.tags and m.natm <= 12,
    cost_rank=30,
)
def calc_grad_ecp_shc_pbe(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """SHC effective core potential PBE SCF and analytic nuclear gradient."""
    return _basis_grad_pbe(spec, basis="shc", ecp="shc")


_ECP_5D_ELEMS = frozenset(("Au", "Pt", "W"))


def _genecp_5d_mol(spec: MoleculeSpec) -> gdft.Mole:
    """Build a 5d transition-metal Mole with per-element GenECP SDD + def2-SVP."""
    metals = sorted(_spec_elems(spec) & _ECP_5D_ELEMS)
    basis_dict: dict[str, str] = {el: "sdd" for el in metals}
    basis_dict["default"] = "def2-svp"
    ecp_dict: dict[str, str] = {el: "sdd" for el in metals}
    return gdft.M(
        atom=spec.atoms,
        basis=basis_dict,
        ecp=ecp_dict,
        charge=spec.charge,
        spin=spec.spin,
        unit="Angstrom",
    )


@register_calc(
    "grad_genecp_5d_pbe",
    category="grad",
    tags=("ecp_stress", "genecp", "5d", "c1_asym"),
    applies=lambda m: "ecp_5d" in m.tags,
    cost_rank=32,
)
def calc_grad_genecp_5d_pbe(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """5d transition-metal GenECP (SDD metal, def2-SVP ligands) PBE SCF and gradient."""
    mol_g = _genecp_5d_mol(spec)
    mf = _make_mf(mol_g, "pbe").run()
    grad = np.asarray(mf.nuc_grad_method().kernel(), dtype=np.float64)
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged),
        "nao": int(mol_g.nao),
        "grad_norm": float(np.linalg.norm(grad)),
    }


@register_calc(
    "sp_genecp_5d_b3lyp",
    category="scf",
    tags=("ecp_stress", "genecp", "5d", "c1_asym"),
    applies=lambda m: "ecp_5d" in m.tags,
    cost_rank=34,
)
def calc_sp_genecp_5d_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """5d transition-metal GenECP (SDD metal, def2-SVP ligands) B3LYP single point."""
    mol_g = _genecp_5d_mol(spec)
    mf = _make_mf(mol_g, "b3lyp").run()
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged),
        "nao": int(mol_g.nao),
    }


@register_calc(
    "grad_m062x",
    category="grad",
    tags=("xc_stress",),
    applies=lambda m: m.natm <= 16 and "pbc" not in m.tags,
    cost_rank=28,
)
def calc_grad_m062x(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Hybrid meta-GGA M06-2X SCF and analytic nuclear gradient."""
    mf = _make_mf(mol, "m06-2x").run()
    grad = np.asarray(mf.nuc_grad_method().kernel(), dtype=np.float64)
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged),
        "grad_norm": float(np.linalg.norm(grad)),
        "grad_max": float(np.max(np.abs(grad))),
    }


@register_calc(
    "grad_b2plyp",
    category="grad",
    tags=("xc_stress",),
    applies=lambda m: m.natm <= 12 and "pbc" not in m.tags,
    cost_rank=36,
)
def calc_grad_b2plyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Double-hybrid B2PLYP SCF and analytic nuclear gradient."""
    mf = _make_mf(mol, "b2plyp").run()
    grad = np.asarray(mf.nuc_grad_method().kernel(), dtype=np.float64)
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged),
        "grad_norm": float(np.linalg.norm(grad)),
        "grad_max": float(np.max(np.abs(grad))),
    }


@register_calc(
    "pw_upf_multispecies_pbe",
    category="pbc",
    tags=("pbc", "xc_stress", "c1_asym"),
    applies=lambda m: "pbc" in m.tags and bool(m.extra.get("multispecies")),
    cost_rank=64,
)
def calc_pw_upf_multispecies_pbe(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Multi-species UPF plane-wave PBE DFT with IBZ reduction, forces, and stress."""
    from gdft.pbc.pw import PWDFT, ibz_reduce

    lat = np.asarray(spec.extra["a_bohr"], dtype=np.float64)
    atoms = spec.extra["atoms_bohr"]
    upf = {
        "Si": _analytic_upf("Si", 4.0, 0.65, 1.2, 0.70, 0.8, 0.75, 0.4),
        "C": _analytic_upf("C", 4.0, 0.50, 1.0, 0.55, 0.7, 0.60, 0.3),
    }
    nk = (2, 2, 2)
    _nsym, ibz_k, _ibz_w, _kmap = ibz_reduce(lat, atoms, nk)
    pw = PWDFT(
        lat,
        atoms,
        ecut=6.0,
        nfft=(12, 12, 12),
        nk=nk,
        nbands=8,
        xc="pbe",
        sigma=1.0e-3,
        upf=upf,
        use_sym=True,
        tol_e=1.0e-10,
        tol_rho=1.0e-8,
        calc_force=True,
        calc_stress=True,
        nthreads=2,
    ).run()
    forces = (
        np.asarray(pw.forces, dtype=np.float64)
        if pw.forces is not None
        else np.zeros((1, 3))
    )
    st = (
        np.asarray(pw.stress_tensor, dtype=np.float64)
        if pw.stress_tensor is not None
        else np.zeros((3, 3))
    )
    pressure_gpa = -float(np.trace(st)) / 3.0 * gdft._units.AU_GPA
    return {
        "energy_ha": float(pw.e_tot),
        "converged": bool(pw.converged),
        "nk_ibz": len(ibz_k),
        "force_max": float(np.max(np.abs(forces))),
        "pressure_gpa": pressure_gpa,
    }


@register_calc(
    "qmmm_pbe_xtb",
    category="multiscale",
    tags=("multiscale", "qmmm", "frontier_scale", "c1_asym"),
    applies=lambda m: (
        "frontier_scale" in m.tags
        and bool(m.extra.get("qm_natm"))
        and "pbc" not in m.tags
        and "ecp" not in m.tags
    ),
    cost_rank=32,
)
def calc_qmmm_pbe_xtb(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Subtractive mechanical-embedding QM/MM with PBE core in GFN2-xTB environment."""
    qm_natm = int(spec.extra["qm_natm"])
    atom_lines = [ln for ln in spec.atoms.strip().splitlines() if ln.strip()]
    qm_atoms = "\n".join(atom_lines[:qm_natm])
    mol_qm = gdft.M(
        atom=qm_atoms,
        basis=spec.basis,
        charge=0,
        spin=0,
        unit="Angstrom",
    )
    xtb_real = gdft.semiempirical.GFN2XTB(mol).run()
    xtb_qm = gdft.semiempirical.GFN2XTB(mol_qm).run()
    mf_qm = _make_mf(mol_qm, "pbe").run()
    e_qmmm = float(xtb_real.e_tot) + float(mf_qm.e_tot) - float(xtb_qm.e_tot)
    return {
        "energy_ha": e_qmmm,
        "e_real_xtb_ha": float(xtb_real.e_tot),
        "e_qm_pbe_ha": float(mf_qm.e_tot),
        "e_qm_xtb_ha": float(xtb_qm.e_tot),
        "qm_natm": qm_natm,
        "converged": bool(xtb_real.converged and xtb_qm.converged and mf_qm.converged),
    }


@register_calc(
    "sp_r2scan_d3bj",
    category="scf",
    tags=("intermediate_scale", "dispersion"),
    cost_rank=16,
)
def calc_sp_r2scan_d3bj(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Meta-GGA r2SCAN single point with D3BJ dispersion."""
    mf = _make_mf(mol, "r2scan").dispersion("d3bj").run()
    return {
        "energy_ha": float(mf.e_tot),
        "e_disp_ha": float(mf.e_disp),
        "converged": bool(mf.converged),
    }


@register_calc(
    "g16_wrapper_opt_freq",
    category="g16",
    tags=("g16_wrapper", "opt", "freq", "solvation", "dispersion"),
    applies=lambda m: m.name in ("h2o", "ch2o"),
    cost_rank=42,
)
def calc_g16_wrapper_opt_freq(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Thin Python gdft.g16 wrapper B3LYP-D3BJ/def2-SVP CPCM Water Opt Freq."""
    from gdft import g16

    gjf = (
        "#p b3lyp/def2-svp EmpiricalDispersion=GD3BJ "
        "SCRF=(CPCM,Solvent=Water) Opt Freq\n\n"
        f"{spec.name} g16 wrapper opt freq\n\n"
        f"{spec.charge} {spec.spin + 1}\n"
        f"{spec.atoms.strip()}\n\n"
    )
    res = g16.run(gjf)
    freqs = np.asarray(res.frequencies, dtype=np.float64)
    return {
        "energy_ha": float(res.e_tot) if res.e_tot is not None else float("nan"),
        "converged": bool(res.converged),
        "n_freq": int(freqs.size),
        "min_freq_cm": float(np.min(freqs)) if freqs.size else 0.0,
        "max_freq_cm": float(np.max(freqs)) if freqs.size else 0.0,
    }


@register_calc(
    "g16_wrapper_genecp_5d",
    category="g16",
    tags=("g16_wrapper", "ecp_stress", "genecp", "5d"),
    applies=lambda m: "ecp_5d" in m.tags,
    cost_rank=35,
)
def calc_g16_wrapper_genecp_5d(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Thin Python gdft.g16 wrapper B3LYP/GenECP single point on 5d TM complexes."""
    from gdft import g16

    elems = _spec_elems(spec)
    metals = sorted(elems & _ECP_5D_ELEMS)
    lights = sorted(elems - _ECP_5D_ELEMS)
    basis_blocks = []
    if lights:
        basis_blocks.append(f"{' '.join(lights)} 0\ndef2-svp\n****")
    for m in metals:
        basis_blocks.append(f"{m} 0\nsdd\n****")
    ecp_blocks = [f"{m} 0\nsdd" for m in metals]
    gjf = (
        "#p b3lyp/genecp SP\n\n"
        f"{spec.name} g16 wrapper genecp\n\n"
        f"{spec.charge} {spec.spin + 1}\n"
        f"{spec.atoms.strip()}\n\n"
        + "\n".join(basis_blocks)
        + "\n\n"
        + "\n".join(ecp_blocks)
        + "\n\n"
    )
    res = g16.run(gjf)
    return {
        "energy_ha": float(res.e_tot) if res.e_tot is not None else float("nan"),
        "converged": bool(res.converged),
    }


def _frag_mols(mol: gdft.Mole, spec: MoleculeSpec) -> tuple[gdft.Mole, ...]:
    frags = spec.extra.get("frags")
    if not frags:
        raise ValueError(f"{spec.name} missing fragment partition")
    lines = [ln.strip() for ln in spec.atoms.strip().splitlines() if ln.strip()]
    out: list[gdft.Mole] = []
    pos = 0
    for count in frags:
        cnt = int(count)
        out.append(
            gdft.M(
                atom="\n".join(lines[pos : pos + cnt]),
                basis=mol.basis,
                unit="Angstrom",
            )
        )
        pos += cnt
    return tuple(out)


def _frag_indices(spec: MoleculeSpec) -> list[list[int]]:
    frags = spec.extra.get("frags")
    if not frags:
        raise ValueError(f"{spec.name} missing fragment partition")
    out: list[list[int]] = []
    pos = 0
    for count in frags:
        cnt = int(count)
        out.append(list(range(pos, pos + cnt)))
        pos += cnt
    return out


@register_calc(
    "sapt0",
    category="eda",
    tags=("eda", "sapt", "c1_asym"),
    applies=lambda m: (
        m.spin == 0
        and len(m.extra.get("frags", ())) == 2
        and m.natm <= 16
        and "pbc" not in m.tags
        and "ecp" not in m.tags
    ),
    cost_rank=42,
)
def calc_sapt0(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Density-fitted DCBS SAPT0 intermolecular interaction energy decomposition."""
    mol_a, mol_b = _frag_mols(mol, spec)
    res = gdft.sapt.SAPT(mol_a, mol_b, basis_type="dcbs", level="sapt0").kernel()
    return {
        "energy_ha": float(res.e_tot),
        "converged": bool(np.isfinite(res.e_tot) and np.isfinite(res.e_disp)),
        "e_elst_ha": float(res.e_elst),
        "e_exch_ha": float(res.e_exch),
        "e_ind_ha": float(res.e_ind),
        "e_disp_ha": float(res.e_disp),
        "delta_hf_ha": float(res.delta_hf),
        "cphf_iters_a": int(res.cphf_iters_a),
        "cphf_iters_b": int(res.cphf_iters_b),
    }


@register_calc(
    "sapt2p3",
    category="eda",
    tags=("eda", "sapt", "c1_asym"),
    applies=lambda m: (
        m.spin == 0
        and len(m.extra.get("frags", ())) == 2
        and m.natm <= 8
        and "pbc" not in m.tags
        and "ecp" not in m.tags
    ),
    cost_rank=62,
)
def calc_sapt2p3(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Density-fitted DCBS SAPT2+(3) correlated intermolecular energy decomposition."""
    mol_a, mol_b = _frag_mols(mol, spec)
    res = gdft.sapt.SAPT(mol_a, mol_b, basis_type="dcbs", level="sapt2+(3)").kernel()
    return {
        "energy_ha": float(res.e_tot),
        "converged": bool(np.isfinite(res.e_tot) and np.isfinite(res.e_disp)),
        "e_elst_ha": float(res.e_elst),
        "e_exch_ha": float(res.e_exch),
        "e_ind_ha": float(res.e_ind),
        "e_disp_ha": float(res.e_disp),
        "e_disp_corr_ha": float(res.e21_disp + res.e22_disp + res.e30_disp),
    }


@register_calc(
    "fsapt0",
    category="eda",
    tags=("eda", "sapt", "c1_asym"),
    applies=lambda m: (
        m.spin == 0
        and len(m.extra.get("frags", ())) == 2
        and 4 <= m.natm <= 16
        and "pbc" not in m.tags
        and "ecp" not in m.tags
    ),
    cost_rank=44,
)
def calc_fsapt0(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Functional-group F-SAPT0 partition verifying exact sum rule."""
    mol_a, mol_b = _frag_mols(mol, spec)
    res = gdft.sapt.FSAPT(mol_a, mol_b, basis_type="dcbs").kernel()
    sum_err = abs(float(np.sum(res.total)) - float(res.tot.e_tot))
    if sum_err >= 1e-8:
        raise RuntimeError(f"F-SAPT0 sum rule violated: err={sum_err:.3e}")
    return {
        "energy_ha": float(res.tot.e_tot),
        "converged": bool(np.isfinite(res.tot.e_tot) and sum_err < 1e-8),
        "sum_rule_err_ha": sum_err,
        "n_frag_a": len(res.fragments_a),
        "n_frag_b": len(res.fragments_b),
    }


@register_calc(
    "almo_eda_pbe",
    category="eda",
    tags=("eda", "almo", "c1_asym"),
    applies=lambda m: (
        m.spin == 0
        and len(m.extra.get("frags", ())) >= 2
        and m.natm <= 16
        and "pbc" not in m.tags
        and "ecp" not in m.tags
    ),
    cost_rank=46,
)
def calc_almo_eda_pbe(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """DFT PBE multi-fragment ALMO-EDA with COV charge-transfer decomposition."""
    mf = _make_mf(mol, "pbe")
    res = gdft.almo.ALMOEDA(mf, _frag_indices(spec)).kernel()
    return {
        "energy_ha": float(res.e_int),
        "converged": bool(res.mi_converged),
        "e_frz_ha": float(res.e_frz),
        "e_pol_ha": float(res.e_pol),
        "e_ct_ha": float(res.e_ct),
        "e_ct_ho_ha": float(res.e_ct_ho),
        "nfrag": int(res.nfrag),
        "mi_iter": int(res.mi_iter),
        "n_nocv_pairs": int(res.n_nocv_pairs),
    }


@register_calc(
    "ets_nocv_pbe",
    category="eda",
    tags=("eda", "almo", "c1_asym"),
    applies=lambda m: (
        m.spin == 0
        and len(m.extra.get("frags", ())) >= 2
        and m.natm <= 16
        and "pbc" not in m.tags
        and "ecp" not in m.tags
    ),
    cost_rank=46,
)
def calc_ets_nocv_pbe(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """DFT PBE ETS-NOCV orbital interaction energy decomposition."""
    mf = _make_mf(mol, "pbe")
    res = gdft.almo.ETSNOCV(mf, _frag_indices(spec)).kernel()
    return {
        "energy_ha": float(res.e_orb_sum),
        "converged": bool(np.isfinite(res.e_orb_sum) and res.n_pairs > 0),
        "nocv_trace": float(res.nocv_trace),
        "n_pairs": int(res.n_pairs),
        "max_pair_nu": float(np.max(res.pair_nu)) if res.pair_nu.size else 0.0,
        "min_pair_de_ha": float(np.min(res.pair_de)) if res.pair_de.size else 0.0,
    }


@register_calc(
    "qtaim_elf_nci",
    category="topology",
    tags=("topology", "c1_asym"),
    applies=lambda m: (
        m.spin == 0
        and ("topology" in m.tags or ("cage" in m.tags and "row2" not in m.tags))
        and m.natm <= 16
        and "pbc" not in m.tags
        and "ecp" not in m.tags
    ),
    cost_rank=48,
)
def calc_qtaim_elf_nci(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Real-space QTAIM critical points, Poincare-Hopf, Bader charges, ELF, and NCI."""
    mf = _make_mf(mol, "pbe")
    mf.kernel()
    cps = gdft.topology.find_cps(mf)
    n_ncp, n_bcp, n_rcp, n_ccp, chi = gdft.topology.poincare_hopf(cps)
    bader = gdft.topology.bader_charges(mf)
    pts = (
        np.asarray([cp.xyz for cp in cps], dtype=np.float64)
        if cps
        else np.zeros((1, 3), dtype=np.float64)
    )
    elf = gdft.topology.eval_elf(mf, pts)
    nci = gdft.topology.eval_nci(mf, pts)
    bader_err = abs(float(bader.total_electrons) - float(mol.nelectron))
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged and chi == 1),
        "n_ncp": int(n_ncp),
        "n_bcp": int(n_bcp),
        "n_rcp": int(n_rcp),
        "n_ccp": int(n_ccp),
        "poincare_hopf": int(chi),
        "bader_nelec": float(bader.total_electrons),
        "bader_err": bader_err,
        "elf_max": float(np.max(elf)),
        "nci_rdg_min": float(np.min(nci.rdg)),
    }


@register_calc(
    "rttddft_pbe",
    category="td",
    tags=("td", "rttddft", "c1_asym"),
    applies=lambda m: (
        m.spin == 0
        and ("nlo" in m.tags or m.name in ("h2", "h2o", "nh3", "co", "hf"))
        and m.natm <= 18
        and "pbc" not in m.tags
        and "ecp" not in m.tags
    ),
    cost_rank=52,
)
def calc_rttddft_pbe(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Real-time TDDFT PBE delta-kick Magnus2 broadband absorption."""
    mf = _make_mf(mol, "pbe")
    mf.kernel()
    res = gdft.rttddft.RTTDDFT(
        mf,
        dt=0.0625,
        n_steps=32,
        propagator="magnus2",
        field_type="delta",
        field_amp=1e-4,
        field_pol=(1.0, 0.0, 0.0),
        damp_gamma=0.01,
    ).kernel()
    conv = bool(
        mf.converged
        and res.pc_unconv_steps == 0
        and res.max_trace_err < 1e-8
        and res.max_energy_drift < 1e-6
    )
    return {
        "energy_ha": float(res.e_final),
        "converged": conv,
        "n_steps": int(res.n_steps),
        "max_energy_drift": float(res.max_energy_drift),
        "max_trace_err": float(res.max_trace_err),
        "max_idemp_err": float(res.max_idemp_err),
        "pc_unconv_steps": int(res.pc_unconv_steps),
        "strength_max": float(np.max(res.strength)) if res.strength.size else 0.0,
        "dip_final_norm": float(np.linalg.norm(res.dipole[-1])),
    }


@register_calc(
    "rttddft_ehrenfest",
    category="td",
    tags=("td", "rttddft", "ehrenfest", "c1_asym"),
    applies=lambda m: (
        m.spin == 0
        and m.name in ("h2", "h2o", "hf", "h2o2_skew_c1")
        and m.natm <= 6
        and "pbc" not in m.tags
        and "ecp" not in m.tags
    ),
    cost_rank=54,
)
def calc_rttddft_ehrenfest(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Real-time Ehrenfest nuclear-electronic dynamics on compact systems."""
    mf = _make_mf(mol, None)
    mf.kernel()
    res = gdft.rttddft.RTTDDFT(
        mf,
        dt=0.0625,
        n_steps=16,
        propagator="magnus2",
        field_type="delta",
        field_amp=1e-4,
        field_pol=(1.0, 0.0, 0.0),
        ehrenfest=True,
        nuc_stride=1,
    ).kernel()
    conv = bool(
        mf.converged
        and res.pc_unconv_steps == 0
        and res.max_energy_drift < 1e-6
        and res.xyz_traj is not None
    )
    return {
        "energy_ha": float(res.e_final),
        "converged": conv,
        "n_steps": int(res.n_steps),
        "max_energy_drift": float(res.max_energy_drift),
        "max_trace_err": float(res.max_trace_err),
        "kin_energy_max": float(np.max(res.kin_energy)) if res.kin_energy.size else 0.0,
        "pc_unconv_steps": int(res.pc_unconv_steps),
    }


@register_calc(
    "nlr_shg_pbe",
    category="response",
    tags=("response", "nlo", "c1_asym"),
    applies=lambda m: (
        m.spin == 0
        and ("nlo" in m.tags or m.name in ("h2o", "nh3", "hf", "co"))
        and m.natm <= 16
        and "pbc" not in m.tags
        and "ecp" not in m.tags
    ),
    cost_rank=56,
)
def calc_nlr_shg_pbe(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """PBE static beta, dynamic SHG beta(-2w;w,w), and static gamma hyperpolarizability."""
    mf = _make_mf(mol, "pbe")
    mf.kernel()
    drv = gdft.nlr.NLR(mf)
    omega = 0.04282
    g_res = drv.gamma()
    shg_res = drv.shg(omega)
    b_stat = g_res.beta
    b_vec = (
        np.einsum("ijj->i", b_stat)
        + np.einsum("jij->i", b_stat)
        + np.einsum("jji->i", b_stat)
    ) / 3.0
    beta_static = float(np.linalg.norm(b_vec))
    conv = bool(
        mf.converged
        and np.isfinite(beta_static)
        and np.isfinite(shg_res.beta_tot)
        and np.isfinite(g_res.gamma_iso)
    )
    return {
        "energy_ha": float(mf.e_tot),
        "converged": conv,
        "beta_static_au": beta_static,
        "beta_shg_au": float(shg_res.beta_tot),
        "gamma_iso_au": float(g_res.gamma_iso),
        "shg_omega_ha": omega,
    }


@register_calc(
    "nlr_ord_ecd_pbe",
    category="response",
    tags=("response", "nlo", "chiroptical", "c1_asym"),
    applies=lambda m: (
        m.spin == 0
        and "chiral" in m.tags
        and ("nlo" in m.tags or m.name in ("propylene_oxide", "s_lactic_acid"))
        and m.natm <= 18
        and "pbc" not in m.tags
        and "ecp" not in m.tags
    ),
    cost_rank=58,
)
def calc_nlr_ord_ecd_pbe(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """PBE gauge-invariant MVG optical rotation and ECD rotatory strengths."""
    mf = _make_mf(mol, "pbe")
    mf.kernel()
    drv = gdft.nlr.NLR(mf)
    omega = 0.07732
    ord_res = drv.ord(omega, gauge="modvel")
    cd_res = drv.tpa_cd(n_states=2)
    conv = bool(
        mf.converged
        and np.isfinite(ord_res.specific_rotation)
        and np.all(np.isfinite(cd_res.rot_vel))
        and np.all(np.isfinite(cd_res.rot_len))
    )
    return {
        "energy_ha": float(mf.e_tot),
        "converged": conv,
        "specific_rotation": float(ord_res.specific_rotation),
        "beta_opt_au": float(ord_res.beta_opt),
        "g_prime_trace": float(np.trace(ord_res.g_prime)),
        "ecd_rot_vel_0": float(cd_res.rot_vel[0]) if cd_res.rot_vel.size else 0.0,
        "ecd_rot_len_0": float(cd_res.rot_len[0]) if cd_res.rot_len.size else 0.0,
        "exc_e0_ha": float(cd_res.exc_e[0]) if cd_res.exc_e.size else 0.0,
    }


@register_calc(
    "nlr_tpa_mcd_pbe",
    category="response",
    tags=("response", "nlo", "c1_asym"),
    applies=lambda m: (
        m.spin == 0
        and ("nlo" in m.tags or m.name in ("h2o", "nh3"))
        and m.natm <= 18
        and "pbc" not in m.tags
        and "ecp" not in m.tags
    ),
    cost_rank=58,
)
def calc_nlr_tpa_mcd_pbe(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """PBE two-photon absorption cross sections and MCD Faraday B-terms."""
    mf = _make_mf(mol, "pbe")
    mf.kernel()
    cd_res = gdft.nlr.tpa_cd(mf, n_states=2)
    conv = bool(
        mf.converged
        and np.all(np.isfinite(cd_res.tpa_lin))
        and np.all(np.isfinite(cd_res.tpa_circ))
        and np.all(np.isfinite(cd_res.mcd_b))
    )
    return {
        "energy_ha": float(mf.e_tot),
        "converged": conv,
        "n_states": int(cd_res.n_states),
        "exc_e0_ha": float(cd_res.exc_e[0]) if cd_res.exc_e.size else 0.0,
        "tpa_lin_max": float(np.max(cd_res.tpa_lin)) if cd_res.tpa_lin.size else 0.0,
        "tpa_circ_max": float(np.max(cd_res.tpa_circ)) if cd_res.tpa_circ.size else 0.0,
        "mcd_b_abs_max": float(np.max(np.abs(cd_res.mcd_b)))
        if cd_res.mcd_b.size
        else 0.0,
    }


def _pbc_chain_cell(spec: MoleculeSpec, *, basis: str = "sto-3g") -> Any:
    from gdft.pbc.gto import Cell

    a_bohr = spec.extra.get("chain_a_bohr", spec.extra["a_bohr"])
    atoms_bohr = spec.extra.get("chain_atoms_bohr", spec.extra["atoms_bohr"])
    dim = 1 if len(a_bohr) == 1 else 3
    return Cell(
        atom=atoms_bohr,
        a=a_bohr,
        basis=basis,
        spin=spec.spin,
        unit="Bohr",
        dimension=dim,
    ).build()


@register_calc(
    "pbc_wannier_mlwf",
    category="pbc",
    tags=("pbc", "wannier", "c1_asym"),
    applies=lambda m: (
        "pbc" in m.tags and m.spin == 0 and bool(m.extra.get("wannier_pbc"))
    ),
    cost_rank=64,
)
def calc_pbc_wannier_mlwf(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Periodic MLWF spread minimization and Wannier band interpolation."""
    from gdft.pbc import wannier as wn

    cell = _pbc_chain_cell(spec, basis="sto-3g")
    nk = (6, 1, 1)
    cfg = wn.WannierConfig(max_iter=256, conv_tol=1e-10, nthreads=2)
    drv, bloch = wn.Wannier.pbc_run(cell, nk, cfg=cfg)
    assert drv.loc_res is not None and drv.ham is not None
    kpts = np.array([[i / nk[0], 0.0, 0.0] for i in range(nk[0])], dtype=np.float64)
    eig_occ = bloch.eigvals[:, : bloch.nocc]
    eig_interp = drv.ham.interp(kpts)
    interp_err = float(np.max(np.abs(eig_interp - eig_occ)))
    energy_ha = float(2.0 * np.mean(np.sum(eig_occ, axis=1)))
    conv = bool(drv.loc_res.converged and interp_err < 1e-10)
    return {
        "energy_ha": energy_ha,
        "converged": conv,
        "nocc": int(bloch.nocc),
        "omega_total": float(drv.loc_res.omega_total),
        "omega_i": float(drv.loc_res.omega_i),
        "omega_od": float(drv.loc_res.omega_od),
        "interp_max_err_ha": interp_err,
    }


@register_calc(
    "pbc_berry_born_piezo",
    category="pbc",
    tags=("pbc", "wannier", "polar", "c1_asym"),
    applies=lambda m: (
        "pbc" in m.tags and m.spin == 0 and bool(m.extra.get("polar_pbc"))
    ),
    cost_rank=66,
)
def calc_pbc_berry_born_piezo(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """King-Smith-Vanderbilt Berry-phase polarization, Born effective charges, and piezoelectric tensor."""
    from gdft.pbc import wannier as wn

    cell = _pbc_chain_cell(spec, basis="sto-3g")
    nk = (6, 1, 1)
    bloch = wn.pbc_bloch(cell, nk, need_overlaps=False, need_pol=True, nthreads=2)
    assert bloch.pol is not None
    z_born = wn.born_charges(cell, nk, cfg=wn.WannierConfig(fd_disp=1e-3, nthreads=2))
    piezo = wn.piezo_tensor(cell, nk, cfg=wn.WannierConfig(fd_strain=1e-3, nthreads=2))
    pol_norm = float(np.linalg.norm(bloch.pol.pol_tot))
    asr_err = float(np.max(np.abs(np.sum(z_born, axis=0))))
    piezo_max = float(np.max(np.abs(piezo)))
    energy_ha = float(2.0 * np.mean(np.sum(bloch.eigvals[:, : bloch.nocc], axis=1)))
    conv = bool(
        np.isfinite(pol_norm)
        and np.all(np.isfinite(z_born))
        and np.all(np.isfinite(piezo))
        and asr_err < 1e-3
    )
    return {
        "energy_ha": energy_ha,
        "converged": conv,
        "pol_norm": pol_norm,
        "born_asr_err": asr_err,
        "born_z0_xx": float(z_born[0, 0, 0]),
        "born_z1_xx": float(z_born[1, 0, 0]),
        "piezo_max": piezo_max,
    }


@register_calc(
    "pbc_topo_chern_z2",
    category="pbc",
    tags=("pbc", "wannier", "topology", "c1_asym"),
    applies=lambda m: "pbc" in m.tags and m.name == "bn_p1_polar",
    cost_rank=62,
)
def calc_pbc_topo_chern_z2(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """FHS Berry curvature, Chern number, Wilson-loop Z2 invariant, and Kubo AHC."""
    from gdft.pbc import wannier as wn

    nk = (12, 12, 1)
    a_lat = np.eye(3, dtype=np.float64)
    kpts = np.array(
        [[i / nk[0], j / nk[1], 0.0] for i in range(nk[0]) for j in range(nk[1])],
        dtype=np.float64,
    )
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    sy = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    nkt = nk[0] * nk[1]
    eig = np.zeros((nkt, 2), dtype=np.float64)
    u_qwz = np.zeros((nkt, 2, 2), dtype=np.complex128)
    u_bhz = np.zeros((nkt, 4, 4), dtype=np.complex128)
    for idx, (kx, ky, _) in enumerate(kpts):
        px, py = 2.0 * np.pi * kx, 2.0 * np.pi * ky
        mass_term = -1.0 + np.cos(px) + np.cos(py)
        h_up = np.sin(px) * sx + np.sin(py) * sy + mass_term * sz
        h_dn = -np.sin(px) * sx + np.sin(py) * sy + mass_term * sz
        w_q, v_q = np.linalg.eigh(h_up)
        eig[idx] = w_q
        u_qwz[idx] = v_q
        h4 = np.zeros((4, 4), dtype=np.complex128)
        h4[:2, :2] = h_up
        h4[2:, 2:] = h_dn
        h4[0, 3] = 0.15
        h4[3, 0] = 0.15
        h4[1, 2] = -0.15
        h4[2, 1] = -0.15
        _, v_b = np.linalg.eigh(h4)
        u_bhz[idx] = v_b

    ch = wn.chern(a_lat, nk, u_qwz[:, :, :1], ax1=0, ax2=1, slice_idx=0)
    ham = wn.ham_r(a_lat, nk, eig, u_qwz)
    ah = ham.ahc(a_lat, (16, 16, 1), 0.0, cfg=wn.WannierConfig(smear=1e-3, nthreads=2))
    wz = wn.wilson_z2(a_lat, nk, u_bhz[:, :, :2], ax1=0, ax2=1, slice_idx=0)
    energy_ha = float(np.mean(eig[:, 0]))
    ahc_xy = float(ah.sigma_e2h[0, 1])
    conv = bool(
        abs(ch.chern_int) == 1
        and wz.z2 == 1
        and np.isfinite(ahc_xy)
        and np.isfinite(ch.max_plaq)
    )
    return {
        "energy_ha": energy_ha,
        "converged": conv,
        "chern_int": int(ch.chern_int),
        "chern_val": float(ch.chern),
        "z2": int(wz.z2),
        "wilson_gap": float(wz.max_gap),
        "ahc_xy_e2h": ahc_xy,
        "max_plaq": float(ch.max_plaq),
    }


@register_calc(
    "pbc_dftu_lr",
    category="pbc",
    tags=("pbc", "corr_solid", "c1_asym"),
    applies=lambda m: "pbc" in m.tags and m.spin == 0 and bool(m.extra.get("corr_pbc")),
    cost_rank=64,
)
def calc_pbc_dftu_lr(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Periodic Dudarev/Liechtenstein DFT+U+V and Cococcioni-de Gironcoli linear-response U."""
    from gdft.pbc import corr_solid as cs
    from gdft.pbc import dft as pbc_dft

    cell = _pbc_chain_cell(spec, basis="sto-3g")
    mf = pbc_dft.RKS(cell, xc="pbe")
    mf.kernel()
    cfg = cs.CorrSolidConfig(lr_alpha=1e-2, scf_tol=1e-8, max_iter=64, nthreads=2)
    lr = cs.lr_dft(mf, sites=[0], cfg=cfg)
    u_val = float(lr["u_site"][0])

    from gdft.pbc import wannier as wn

    bloch = wn.pbc_bloch(
        cell, (2, 1, 1), need_overlaps=False, need_pol=False, nthreads=2
    )
    ovlp = np.asarray(mf.get_ovlp(), dtype=np.float64)
    w_s, v_s = np.linalg.eigh(0.5 * (ovlp + ovlp.T))
    x_mat = (v_s * (1.0 / np.sqrt(np.clip(w_s, cfg.eig_cut, None)))) @ v_s.T
    c_occ = np.real(bloch.u[0, :, : bloch.nocc])
    dm_spin = x_mat @ (c_occ @ c_occ.T) @ x_mat.T
    ao_s = cell.aoslice_by_atom()
    p0, p1 = cs.lowdin_projectors(
        ovlp,
        [
            (int(ao_s[0][2]), int(ao_s[0][3])),
            (int(ao_s[1][2]), int(ao_s[1][3])),
        ],
    )
    occ0 = cs.dftu_project(p0, dm_spin)
    e_dud, _ = cs.dftu_dudarev(occ0, u_val)
    e_lie, _, _ = cs.dftu_liechtenstein(occ0, u_val, 0.1 * u_val)
    e_v, _ = cs.dftuv_intersite(p0.T @ dm_spin @ p1, 0.05)
    conv = bool(
        mf.converged
        and np.isfinite(u_val)
        and u_val > 0.0
        and np.isfinite(e_dud)
        and np.isfinite(e_lie)
        and np.isfinite(e_v)
    )
    return {
        "energy_ha": float(mf.e_tot),
        "converged": conv,
        "u_site_ha": u_val,
        "e_dudarev_ha": float(e_dud),
        "e_liechtenstein_ha": float(e_lie),
        "e_intersite_ha": float(e_v),
    }


@register_calc(
    "pbc_dmet_dmft",
    category="pbc",
    tags=("pbc", "corr_solid", "c1_asym"),
    applies=lambda m: "pbc" in m.tags and m.spin == 0 and bool(m.extra.get("corr_pbc")),
    cost_rank=66,
)
def calc_pbc_dmet_dmft(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Periodic DMET bath+FCI embedding and DMFT ED self-consistency with quasiparticle Z."""
    from gdft.pbc import corr_solid as cs
    from gdft.pbc import wannier as wn

    cell = _pbc_chain_cell(spec, basis="sto-3g")
    nk = (8, 1, 1)
    bloch = wn.pbc_bloch(cell, nk, need_overlaps=False, need_pol=False, nthreads=2)
    band = bloch.eigvals[:, bloch.nocc - 1]
    eps_k = band - float(np.mean(band))
    wk = np.full(len(eps_k), 1.0 / len(eps_k), dtype=np.float64)
    bw = max(float(np.max(eps_k) - np.min(eps_k)), 0.04)
    t_eff = 0.25 * bw
    n_site = 16
    h1 = np.zeros((n_site, n_site), dtype=np.float64)
    for i in range(n_site):
        j = (i + 1) % n_site
        sgn = -1.0 if j == 0 else 1.0
        h1[i, j] = h1[j, i] = -sgn * t_eff
    u_val = 2.0 * t_eff
    cfg = cs.CorrSolidConfig(
        beta=32.0, n_matsubara=64, n_bath=4, scf_tol=1e-7, max_iter=128, nthreads=2
    )
    dmet_res = cs.DMET(h1, n_imp=2, n_occ_spin=n_site // 2, u=u_val, cfg=cfg).kernel()
    dmft_res = cs.DMFT(eps_k, wk, mu=0.5 * u_val, u=u_val, cfg=cfg).kernel()
    conv = bool(
        dmet_res.converged
        and dmft_res.converged
        and np.isfinite(dmet_res.e_site)
        and 0.0 < dmft_res.z_qp < 1.0
    )
    return {
        "energy_ha": float(dmet_res.e_site),
        "converged": conv,
        "dmet_n_imp": float(dmet_res.n_imp_elec),
        "dmet_mu": float(dmet_res.mu),
        "dmft_z_qp": float(dmft_res.z_qp),
        "dmft_n_imp": float(dmft_res.n_imp),
        "dmft_double_occ": float(dmft_res.double_occ),
    }


@register_calc(
    "afqmc_rhf",
    category="qmc",
    tags=("qmc", "afqmc", "c1_asym"),
    applies=lambda m: "qmc" in m.tags and not m.extra.get("qmc_multidet"),
    cost_rank=67,
)
def calc_afqmc_rhf(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Single-determinant phaseless AFQMC over 3-index DF/Cholesky integrals."""
    mf = _make_mf(mol)
    mf.kernel()
    af = gdft.afqmc.AFQMC(
        mf,
        n_walkers=64,
        n_blocks=32,
        n_steps_block=16,
        n_equil_blocks=8,
        seed=42,
    ).run()
    conv = bool(
        mf.converged
        and np.isfinite(af.e_tot)
        and np.isfinite(af.e_err)
        and af.e_err > 0.0
    )
    return {
        "energy_ha": float(af.e_tot),
        "converged": conv,
        "stderr_ha": float(af.e_err),
        "e_hf_ha": float(mf.e_tot),
        "e_corr_ha": float(af.e_corr),
        "e_imag_ha": float(af.e_imag),
    }


@register_calc(
    "afqmc_multidet",
    category="qmc",
    tags=("qmc", "afqmc", "multireference"),
    applies=lambda m: (
        "qmc" in m.tags and m.spin == 0 and bool(m.extra.get("qmc_multidet"))
    ),
    cost_rank=68,
)
def calc_afqmc_multidet(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Multi-determinant phaseless AFQMC with a 2-determinant CAS(2,2) trial wavefunction."""
    mf = gdft.scf.RHF(mol)
    mf.kernel()
    c_act = np.asarray(mf.mo_coeff, dtype=np.float64)[:, :2]
    h1_act = c_act.T @ np.asarray(mf.get_hcore(), dtype=np.float64) @ c_act
    eri_ao = np.asarray(mol.intor("int2e"), dtype=np.float64)
    eri_act = np.einsum("pi,qj,pqrs,rk,sl->ijkl", c_act, c_act, eri_ao, c_act, c_act)
    enuc = float(mol.energy_nuc())
    h00 = enuc + 2.0 * h1_act[0, 0] + eri_act[0, 0, 0, 0]
    h11 = enuc + 2.0 * h1_act[1, 1] + eri_act[1, 1, 1, 1]
    h01 = eri_act[0, 1, 0, 1]
    _, evecs = np.linalg.eigh(np.array([[h00, h01], [h01, h11]], dtype=np.float64))
    det_a = np.array([[0], [1]], dtype=np.int64)
    det_b = np.array([[0], [1]], dtype=np.int64)
    det_c = np.ascontiguousarray(evecs[:, 0], dtype=np.float64)
    af = gdft.afqmc.AFQMC(
        mf,
        det_a=det_a,
        det_b=det_b,
        det_c=det_c,
        n_walkers=64,
        n_blocks=32,
        n_steps_block=16,
        n_equil_blocks=8,
        seed=42,
    ).run()
    conv = bool(
        mf.converged
        and np.isfinite(af.e_tot)
        and np.isfinite(af.e_err)
        and af.e_err > 0.0
        and af.e_tot < mf.e_tot
    )
    return {
        "energy_ha": float(af.e_tot),
        "converged": conv,
        "stderr_ha": float(af.e_err),
        "e_hf_ha": float(mf.e_tot),
        "e_trial_ha": float(af.e_trial),
        "e_corr_ha": float(af.e_corr),
    }


@register_calc(
    "vmc_sj",
    category="qmc",
    tags=("qmc", "vmc", "c1_asym"),
    applies=lambda m: "qmc" in m.tags and not m.extra.get("qmc_multidet"),
    cost_rank=69,
)
def calc_vmc_sj(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Slater-Jastrow VMC with Kato-cusp Pade Jastrow and Stochastic Reconfiguration fit."""
    mf = _make_mf(mol)
    mf.kernel()
    vmc = gdft.qmc.VMC(
        mf,
        n_walkers=128,
        n_blocks=32,
        n_steps_block=16,
        n_equil_blocks=8,
        vmc_step=0.25 if mol.spin else 0.5,
        seed=42,
        use_jastrow=True,
        jastrow_b_ud=1.0,
        jastrow_b_uu=1.0,
        jastrow_sr_iter=4,
    )
    fit_res = vmc.fit_jastrow()
    e_vmc = vmc.kernel()
    conv = bool(
        mf.converged
        and np.isfinite(e_vmc)
        and np.isfinite(vmc.stderr)
        and vmc.stderr > 0.0
        and 0.1 < vmc.accept_rate < 1.0
    )
    return {
        "energy_ha": float(e_vmc),
        "converged": conv,
        "stderr_ha": float(vmc.stderr),
        "e_hf_ha": float(mf.e_tot),
        "e_corr_ha": float(vmc.e_corr),
        "var_e": float(vmc.var_e),
        "accept_rate": float(vmc.accept_rate),
        "jastrow_b_ud": float(fit_res.jastrow_b_ud),
    }


@register_calc(
    "dmc_fn",
    category="qmc",
    tags=("qmc", "dmc", "c1_asym"),
    applies=lambda m: "qmc" in m.tags and not m.extra.get("qmc_multidet"),
    cost_rank=70,
)
def calc_dmc_fn(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Fixed-Node importance-sampled branching DMC with Kato-cusp Pade Jastrow."""
    mf = _make_mf(mol)
    mf.kernel()
    dmc = gdft.qmc.DMC(
        mf,
        n_walkers=128,
        n_blocks=48,
        n_steps_block=16,
        n_equil_blocks=16,
        dmc_dt=0.015625,
        seed=42,
        use_jastrow=True,
        jastrow_b_ud=0.5,
        jastrow_b_uu=0.5,
    )
    e_dmc = dmc.kernel()
    conv = bool(
        mf.converged
        and np.isfinite(e_dmc)
        and np.isfinite(dmc.stderr)
        and dmc.stderr > 0.0
        and e_dmc < mf.e_tot
    )
    return {
        "energy_ha": float(e_dmc),
        "converged": conv,
        "stderr_ha": float(dmc.stderr),
        "e_hf_ha": float(mf.e_tot),
        "e_corr_ha": float(dmc.e_corr),
        "e_trial_ha": float(dmc.e_trial),
        "accept_rate": float(dmc.accept_rate),
    }


@register_calc(
    "pbc_ncmag_mae_dmi",
    category="pbc",
    tags=("pbc", "ncmag", "c1_asym"),
    applies=lambda m: "pbc" in m.tags and bool(m.extra.get("ncmag_pbc")),
    cost_rank=71,
)
def calc_pbc_ncmag_mae_dmi(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Periodic non-collinear spinor SCF, spin-spiral, Force Theorem MAE, and LKAG/DMI."""
    from gdft.pbc import ncmag

    nk = 32
    kpts = np.zeros((nk, 3), dtype=np.float64)
    kpts[:, 0] = np.arange(nk, dtype=np.float64) / nk
    t_hop = np.array([-0.12, -0.10, -0.08], dtype=np.float64)
    eps_cf = np.array([0.04, -0.02, -0.02], dtype=np.float64)
    r_vec = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0]], dtype=np.int32)
    h0_r = np.zeros((3, 3, 3), dtype=np.complex128)
    h0_r[0] = np.diag(eps_cf)
    h0_r[1] = np.diag(t_hop)
    h0_r[2] = np.diag(t_hop)
    h0_k = np.zeros((nk, 3, 3), dtype=np.complex128)
    for ik, kx in enumerate(kpts[:, 0]):
        ph = np.exp(2.0j * np.pi * kx)
        h0_k[ik] = h0_r[0] + h0_r[1] * ph + h0_r[2] * np.conj(ph)

    lx = np.array([[0, 0, 0], [0, 0, -1j], [0, 1j, 0]], dtype=np.complex128)
    ly = np.array([[0, 0, 1j], [0, 0, 0], [-1j, 0, 0]], dtype=np.complex128)
    lz = np.array([[0, -1j, 0], [1j, 0, 0], [0, 0, 0]], dtype=np.complex128)
    xi = float(spec.extra.get("ncmag_soc_xi", 0.045))
    rashba = float(spec.extra.get("ncmag_rashba", 0.025))
    stoner_val = float(spec.extra.get("ncmag_stoner", 0.45))

    h_soc_site = ncmag.soc_ls(np.full(3, xi, dtype=np.float64), lx, ly, lz)
    h_soc_k = np.broadcast_to(h_soc_site[None, :, :], (nk, 6, 6)).copy()
    sigma_y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
    sigma_z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    eye3 = np.eye(3, dtype=np.complex128)
    for ik, kx in enumerate(kpts[:, 0]):
        h_soc_k[ik] += np.kron(2.0 * rashba * np.sin(2.0 * np.pi * kx) * sigma_y, eye3)

    i_stoner = np.full(3, stoner_val, dtype=np.float64)
    m_init = np.array(
        [[0.15, 0.0, 0.45], [0.15, 0.0, 0.45], [0.15, 0.0, 0.45]],
        dtype=np.float64,
    )
    cfg = ncmag.NcmagConfig(smear=0.01, n_contour=32, n_matsubara=8, nthreads=2)
    scf_res = ncmag.ncmag_scf(h0_k, 2.5, i_stoner, m_init, h_soc_k=h_soc_k, cfg=cfg)
    m_mag = np.linalg.norm(scf_res.m_orb, axis=1)
    sp0 = ncmag.spin_spiral(
        h0_r, r_vec, kpts, [0.0, 0.0, 0.0], i_stoner, m_mag, n_elec=2.5, cfg=cfg
    )
    spq = ncmag.spin_spiral(
        h0_r, r_vec, kpts, [0.25, 0.0, 0.0], i_stoner, m_mag, n_elec=2.5, cfg=cfg
    )
    b_mag = -0.5 * i_stoner * m_mag
    mae_zx = ncmag.mae(
        h0_k, 2.5, b_mag, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], h_soc_k=h_soc_k, cfg=cfg
    )
    mae_tr = ncmag.mae(
        h0_k, 2.5, b_mag, [0.0, 0.0, 1.0], [0.0, 0.0, -1.0], h_soc_k=h_soc_k, cfg=cfg
    )
    delta_orb = i_stoner * m_mag
    h_spinor = np.zeros((nk, 6, 6), dtype=np.complex128)
    for ik in range(nk):
        h_spinor[ik] = (
            np.kron(np.eye(2, dtype=np.complex128), h0_k[ik])
            + h_soc_k[ik]
            - 0.5 * np.kron(sigma_z, np.diag(delta_orb))
        )
    lk = ncmag.lkag(
        h_spinor,
        kpts,
        scf_res.mu,
        delta_orb,
        [(0, 0, [1, 0, 0]), (0, 0, [-1, 0, 0])],
        site_offs=[0, 3],
        cfg=cfg,
    )
    dmi_norm = float(np.linalg.norm(lk[0].dmi))
    dmi_asym_err = float(np.linalg.norm(lk[0].dmi + lk[1].dmi))
    m_tot_norm = float(np.linalg.norm(scf_res.m_tot))
    conv = bool(
        scf_res.converged
        and np.isfinite(scf_res.e_tot)
        and m_tot_norm > 0.05
        and abs(mae_tr.mae) < 1e-10
        and dmi_asym_err < 1e-10
        and dmi_norm > 1e-5
    )
    return {
        "energy_ha": float(scf_res.e_tot),
        "converged": conv,
        "m_tot_norm": m_tot_norm,
        "spiral_de_ha": float(spq.e_tot - sp0.e_tot),
        "mae_zx_ha": float(mae_zx.mae),
        "mae_tr_err": float(abs(mae_tr.mae)),
        "lkag_j_iso_ha": float(lk[0].j_iso),
        "dmi_norm_ha": dmi_norm,
        "dmi_asym_err": dmi_asym_err,
    }


@register_calc(
    "pbc_gipaw_nmr_efg",
    category="pbc",
    tags=("pbc", "gipaw", "nmr", "efg", "c1_asym"),
    applies=lambda m: (
        "pbc" in m.tags and m.spin == 0 and bool(m.extra.get("gipaw_pbc"))
    ),
    cost_rank=72,
)
def calc_pbc_gipaw_nmr_efg(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Periodic GIPAW solid-state NMR chemical shielding and traceless Ewald EFG/NQR."""
    from gdft.pbc import gipaw

    cfg = gipaw.GipawConfig(nthreads=2)
    cell = _pbc_chain_cell(spec, basis="sto-3g")
    nmr_res = gipaw.nmr_pbc(cell, nk=(2, 1, 1), cfg=cfg)
    a_lat = np.asarray(spec.extra["a_bohr"], dtype=np.float64)
    atoms_bohr = spec.extra["atoms_bohr"]
    xyz = np.asarray([pos for _, pos in atoms_bohr], dtype=np.float64)
    z_ion = np.asarray(
        gdft.gto.M(
            atom=atoms_bohr, basis="sto-3g", unit="Bohr", verbose=0
        ).atom_charges(),
        dtype=np.float64,
    )
    q_nuc = np.asarray(
        spec.extra.get("q_nuc_barn", [0.04] * len(z_ion)),
        dtype=np.float64,
    )
    efg_res = gipaw.efg(a_lat, xyz, z_ion, q_nuc_barn=q_nuc, cfg=cfg)
    decomp_err = float(
        np.max(
            np.abs(
                nmr_res.sigma
                - (nmr_res.sigma_dia + nmr_res.sigma_para + nmr_res.sigma_macro)
            )
        )
    )
    efg_trace_err = float(np.max(np.abs(efg_res.trace)))
    v_zz_max = float(np.max(np.abs(efg_res.v_zz)))
    cq_max_mhz = float(np.max(np.abs(efg_res.cq_mhz)))
    conv = bool(
        np.all(np.isfinite(nmr_res.sigma_iso))
        and decomp_err < 1e-10
        and efg_trace_err < 1e-10
        and v_zz_max > 1e-4
    )
    return {
        "energy_ha": float(np.mean(nmr_res.sigma_iso)),
        "converged": conv,
        "sigma_iso_0_ppm": float(nmr_res.sigma_iso[0]),
        "sigma_decomp_err": decomp_err,
        "efg_trace_err": efg_trace_err,
        "efg_vzz_max_au": v_zz_max,
        "nqr_cq_max_mhz": cq_max_mhz,
    }


@register_calc(
    "pbc_eels_sq_gr",
    category="pbc",
    tags=("pbc", "gipaw", "eels", "scat", "c1_asym"),
    applies=lambda m: "pbc" in m.tags and m.spin == 0 and bool(m.extra.get("eels_pbc")),
    cost_rank=73,
)
def calc_pbc_eels_sq_gr(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Periodic RPA EELS loss spectrum and X-ray/neutron scattering S(Q) and G(r)."""
    from gdft.pbc import gipaw
    from gdft.pbc import wannier as wn

    cell = _pbc_chain_cell(spec, basis="sto-3g")
    bloch = wn.pbc_bloch(
        cell, (4, 1, 1), need_overlaps=False, need_pol=False, nthreads=2
    )
    a_lat = np.asarray(spec.extra["a_bohr"], dtype=np.float64)
    vol = abs(float(np.linalg.det(a_lat)))
    nkt, nb = bloch.eigvals.shape
    nocc = int(bloch.nocc)
    occ = np.zeros((nkt, nb), dtype=np.float64)
    occ[:, :nocc] = 2.0
    m_kq = np.zeros((nkt, nb, nb), dtype=np.complex128)
    m_kq[:, :nocc, nocc:] = 0.05
    m_kq[:, nocc:, :nocc] = 0.05
    wgt = np.full(nkt, 1.0 / nkt, dtype=np.float64)

    eels_res = gipaw.eels(
        vol,
        [0.05, 0.0, 0.0],
        wgt,
        bloch.eigvals,
        bloch.eigvals,
        occ,
        occ,
        m_kq,
        cfg=gipaw.GipawConfig(n_omega=64, omega_max=2.0, eta=0.05, nthreads=2),
    )
    lind_res = gipaw.eels_lindhard(
        float(2 * nocc) / vol,
        0.05,
        cfg=gipaw.GipawConfig(n_omega=64, omega_max=2.0, eta=0.02, nthreads=2),
    )
    atoms_bohr = spec.extra["atoms_bohr"]
    xyz = np.asarray([pos for _, pos in atoms_bohr], dtype=np.float64)
    zs = np.asarray(
        gdft.gto.M(
            atom=atoms_bohr, basis="sto-3g", unit="Bohr", verbose=0
        ).atom_charges(),
        dtype=np.int32,
    )
    scat_cfg = gipaw.GipawConfig(n_q=128, n_r=128, nthreads=2)
    sc_x = gipaw.scat(zs, xyz, a_lat=a_lat, mode="xray", cfg=scat_cfg)
    sc_n = gipaw.scat(zs, xyz, a_lat=a_lat, mode="neutron", cfg=scat_cfg)
    energy_ha = float(2.0 * np.mean(np.sum(bloch.eigvals[:, :nocc], axis=1)))
    conv = bool(
        np.isfinite(energy_ha)
        and eels_res.loss_peak > 0.0
        and eels_res.f_sum_loss > 0.0
        and lind_res.omega_p_eff > 0.0
        and np.all(np.isfinite(sc_x.s_q))
        and np.all(np.isfinite(sc_x.g_r))
        and np.all(np.isfinite(sc_n.s_q))
        and np.all(np.isfinite(sc_n.g_r))
    )
    return {
        "energy_ha": energy_ha,
        "converged": conv,
        "eels_omega_peak_ha": float(eels_res.omega_peak),
        "eels_loss_peak": float(eels_res.loss_peak),
        "eels_f_sum": float(eels_res.f_sum_loss),
        "lindhard_wp_ha": float(lind_res.omega_p_eff),
        "xray_sq_max": float(np.max(sc_x.s_q)),
        "neutron_sq_max": float(np.max(sc_n.s_q)),
    }


@register_calc(
    "negf_ballistic_iv",
    category="negf",
    tags=("negf", "transport", "c1_asym"),
    applies=lambda m: "negf" in m.tags and m.spin == 0 and bool(m.extra.get("negf")),
    cost_rank=74,
)
def calc_negf_ballistic_iv(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Sancho-Rubio + Landauer-Buttiker non-orthogonal GTO junction T(E), I(V), and LOE/IETS."""
    from gdft.pbc import negf

    mf = gdft.scf.RHF(mol)
    mf.kernel()
    aos = mol.aoslice_by_atom()

    def _atom_aos(atom_ids: list[int]) -> list[int]:
        out: list[int] = []
        for aid in atom_ids:
            out.extend(range(int(aos[aid, 2]), int(aos[aid, 3])))
        return out

    left_bulk_ao = _atom_aos(spec.extra.get("left_bulk_atoms", [0]))
    left_ao = _atom_aos(spec.extra.get("left_atoms", [1]))
    dev_ao = _atom_aos(spec.extra.get("dev_atoms", list(range(2, mol.natm - 2))))
    right_ao = _atom_aos(spec.extra.get("right_atoms", [mol.natm - 2]))
    right_bulk_ao = _atom_aos(spec.extra.get("right_bulk_atoms", [mol.natm - 1]))
    cfg = negf.NEGFConfig(sr_tol=1e-12, eta=1e-5, temp_k=300.0, n_quad=64, nthreads=2)
    junc = negf.NEGF.partition_scf(
        mf,
        left_ao=left_ao,
        dev_ao=dev_ao,
        right_ao=right_ao,
        left_bulk_ao=left_bulk_ao,
        right_bulk_ao=right_bulk_ao,
        cfg=cfg,
    )
    nocc = int(mol.nelectron // 2)
    e_homo = float(mf.mo_energy[nocc - 1])
    e_lumo = float(mf.mo_energy[nocc])
    e_fermi = 0.5 * (e_homo + e_lumo)
    energies = np.linspace(e_homo - 0.4, e_lumo + 0.4, 31)
    sp = junc.spectrum(energies, return_channels=True)
    g_ef = float(junc.conductance(e_fermi))
    biases = np.linspace(-0.2, 0.2, 9)
    iv = junc.iv(e_fermi, biases)
    nd = len(dev_ao)
    i0, i1 = spec.extra.get("ep_pair", [0, min(1, nd - 1)])
    ep_mats = np.zeros((1, nd, nd), dtype=np.complex128)
    ep_mats[0, i0, i1] = 0.04
    ep_mats[0, i1, i0] = 0.04
    loe = junc.loe_iets(e_fermi, [0.05], ep_mats, biases=biases)
    iets_max = float(np.max(np.abs(loe.iets))) if loe.iets is not None else 0.0
    iv_zero_err = float(abs(iv[len(biases) // 2]))
    t_max = float(np.max(sp.trans))
    conv = bool(
        mf.converged
        and np.all(np.isfinite(sp.trans))
        and np.all(sp.trans >= -1e-10)
        and np.all(sp.dos >= -1e-10)
        and t_max > 0.05
        and g_ef >= 0.0
        and iv_zero_err < 1e-12
        and np.max(np.abs(iv)) > 1e-4
        and np.isfinite(iets_max)
        and iets_max > 0.0
    )
    return {
        "energy_ha": float(mf.e_tot),
        "converged": conv,
        "trans_max": t_max,
        "conductance_ef_au": g_ef,
        "iv_max_au": float(np.max(np.abs(iv))),
        "iv_zero_err": iv_zero_err,
        "iets_max": iets_max,
    }


_MASS_AMU: dict[int, float] = {
    1: 1.008,
    3: 6.941,
    4: 9.012,
    5: 10.811,
    6: 12.011,
    7: 14.007,
    8: 15.999,
    9: 18.998,
    13: 26.982,
}


@register_calc(
    "mlip_aimd_pbe",
    category="mlip",
    tags=("mlip", "aimd", "c1_asym", "pbc"),
    applies=lambda m: bool(m.extra.get("mlip_aimd")),
    cost_rank=75,
)
def calc_mlip_aimd_pbe(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Live active-learning BO-AIMD with online O(d^2) Bayesian ACE MLIP and RKS PBE oracle."""
    from gdft import mlip

    z_arr = np.asarray(mol.atom_charges(), dtype=np.int32)
    uniq_z = tuple(dict.fromkeys(int(z) for z in z_arr))
    masses = np.asarray(
        [_MASS_AMU.get(int(z), 2.0 * float(z)) for z in z_arr], dtype=np.float64
    )
    cfg = mlip.MLIPConfig(
        r_cut=8.0,
        n_rad=6,
        l_max=2,
        unc_thresh=0.10,
        dt_au=12.0,
        nthreads=2,
        rng_seed=42,
    )
    model = mlip.ACEModel(cfg, species_z=uniq_z)
    oracle = mlip.make_dft_oracle(mol, xc="pbe", nthreads=2)
    md = mlip.ActiveLearningMD(model, oracle, mol_blas=mol)
    xyz0 = np.asarray(mol.atom_coords(unit="Bohr"), dtype=np.float64)
    n_steps = 6
    res = md.run(z_arr, xyz0, masses, n_steps=n_steps, temp_k=300.0, init_frames=2)
    e_ml, f_ml, _ = model.eval(z_arr, res.positions[-1], want_forces=True)
    assert f_ml is not None
    f_net = float(np.linalg.norm(np.sum(f_ml, axis=0)))
    drift = float(np.ptp(res.energies_tot))
    conv = bool(
        np.all(np.isfinite(res.energies_tot))
        and np.isfinite(e_ml)
        and res.dft_calls >= 2
        and res.mlip_calls >= 1
        and (res.dft_calls + res.mlip_calls) == (n_steps + 1)
        and f_net < 1e-10
    )
    return {
        "energy_ha": float(res.energies_pot[-1]),
        "converged": conv,
        "dft_calls": int(res.dft_calls),
        "mlip_calls": int(res.mlip_calls),
        "max_unc_ha_bohr": float(np.max(res.max_unc)),
        "energy_drift_ha": drift,
        "ace_force_net": f_net,
    }


@register_calc(
    "mlip_delta_xtb",
    category="mlip",
    tags=("mlip", "delta_ml", "linear_scaling", "intermediate_scale", "frontier_scale"),
    applies=lambda m: bool(m.extra.get("mlip_delta")),
    cost_rank=76,
)
def calc_mlip_delta_xtb(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """O(N) spatial-hash ACE force evaluation and GFN2-xTB delta-ML on large water clusters."""
    import time

    from gdft import mlip

    xyz_full = np.asarray(mol.atom_coords(unit="Bohr"), dtype=np.float64)
    z_full = np.asarray(mol.atom_charges(), dtype=np.int32)
    uniq_z = tuple(dict.fromkeys(int(z) for z in z_full))
    cfg = mlip.MLIPConfig(r_cut=8.0, n_rad=8, l_max=2, nthreads=2)
    model = mlip.ACEModel(cfg, species_z=uniq_z)

    core_lines = [ln for ln in spec.atoms.strip().splitlines() if ln.strip()][:9]
    m_core = gdft.M(
        atom="\n".join(core_lines),
        basis="sto-3g",
        charge=spec.charge,
        spin=spec.spin,
        unit="Angstrom",
        verbose=0,
    )
    xyz_c = np.asarray(m_core.atom_coords(unit="Bohr"), dtype=np.float64)
    z_c = np.asarray(m_core.atom_charges(), dtype=np.int32)
    base_fn = mlip.make_xtb_baseline(m_core, nthreads=2)
    ora_fn = mlip.make_dft_oracle(m_core, xc="pbe", nthreads=2)
    for disp in (0.0, 0.04):
        xyzd = xyz_c.copy()
        xyzd[0, 0] += disp
        e_b, f_b = base_fn(xyzd)
        e_o, f_o = ora_fn(xyzd)
        model.update_frame(z_c, xyzd, e_o - e_b, f_o - f_b)

    model.eval(z_full, xyz_full, want_forces=True, want_stress=True)
    t0 = time.perf_counter()
    e_ml, f_ml, s_ml = model.eval(z_full, xyz_full, want_forces=True, want_stress=True)
    eval_ms = (time.perf_counter() - t0) * 1.0e3
    assert f_ml is not None and s_ml is not None
    f_net = float(np.linalg.norm(np.sum(f_ml, axis=0)))
    f_rms = float(np.sqrt(np.mean(f_ml * f_ml)))
    conv = bool(
        np.isfinite(e_ml)
        and np.all(np.isfinite(f_ml))
        and np.all(np.isfinite(s_ml))
        and f_net < 1e-10
        and eval_ms < 10.0
    )
    return {
        "energy_ha": float(e_ml),
        "converged": conv,
        "natm": int(mol.natm),
        "ace_eval_ms": float(eval_ms),
        "ace_force_rms": f_rms,
        "ace_force_net": f_net,
    }


@register_calc(
    "pbc_anharm_sscha",
    category="pbc",
    tags=("pbc", "anharm", "sscha", "c1_asym"),
    applies=lambda m: "pbc" in m.tags and bool(m.extra.get("anharm_pbc")),
    cost_rank=77,
)
def calc_pbc_anharm_sscha(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Sparse FC3/FC4 ASR, mode Gruneisen, RTA thermal conductivity, and antithetic SSCHA."""
    import pint
    from gdft.pbc import anharm

    ureg = pint.UnitRegistry()
    amu_me = float(ureg.Quantity(1.0, "amu").to("electron_mass").magnitude)
    cfg = anharm.AnharmConfig(
        temp_k=300.0,
        smear=1e-3,
        sscha_samples=64,
        sscha_max_iter=32,
        sscha_tol=1e-5,
        sscha_step=0.3,
        seed=42,
        nthreads=2,
    )
    a_lat = np.asarray(spec.extra["a_bohr"], dtype=np.float64)
    cell_vol = abs(float(np.linalg.det(a_lat)))
    masses_amu = np.asarray(spec.extra["mass_amu"], dtype=np.float64)
    masses_au = masses_amu * amu_me
    n_atom = int(masses_au.size)
    n_mode = 3 * n_atom

    rng = np.random.default_rng(17)
    ii3: list[int] = []
    ij3: list[int] = []
    ik3: list[int] = []
    rj3: list[list[float]] = []
    rk3: list[list[float]] = []
    for i in range(n_atom):
        for j in range(n_atom):
            for k in range(n_atom):
                ii3.append(i)
                ij3.append(j)
                ik3.append(k)
                rj3.append([0.55 * (j - i), 0.12 * j, -0.06 * i])
                rk3.append([0.55 * (k - i), -0.09 * k, 0.08 * j])
    fc3_raw = rng.normal(0.0, 2e-3, size=(len(ii3), 3, 3, 3))
    fc3_proj, fc3_res = anharm.fc3_asr(ii3, ij3, ik3, fc3_raw, sym=True, cfg=cfg)

    ii4 = np.repeat(np.arange(n_atom, dtype=np.int32), n_atom)
    ij4 = np.tile(np.arange(n_atom, dtype=np.int32), n_atom)
    ik4 = np.zeros_like(ii4)
    il4 = ij4.copy()
    fc4_raw = rng.normal(0.0, 1e-3, size=(len(ii4), 3, 3, 3, 3))
    _, fc4_res = anharm.fc4_asr(ii4, ij4, ik4, il4, fc4_raw, cfg=cfg)

    nq = 4
    qpts = np.zeros((nq, 3), dtype=np.float64)
    qpts[:, 0] = np.arange(nq, dtype=np.float64) * (
        2.0 * np.pi / (nq * float(np.linalg.norm(a_lat[0])))
    )
    q_sub = np.array(
        [[(a - b) % nq for b in range(nq)] for a in range(nq)], dtype=np.int32
    )
    q_add = np.array(
        [[(a + b) % nq for b in range(nq)] for a in range(nq)], dtype=np.int32
    )
    omega = np.zeros((nq, n_mode), dtype=np.float64)
    evec = np.zeros((nq, n_mode, n_mode), dtype=np.complex128)
    vel = np.zeros((nq, n_mode, 3), dtype=np.float64)
    for iq in range(nq):
        for m in range(n_mode):
            omega[iq, m] = (
                1.5e-3 + 4e-4 * m + 3e-4 * np.sin(np.pi * (iq + 1) / (nq + 1))
            )
            evec[iq, m, m] = 1.0 + 0.0j
            vel[iq, m, 0] = 0.05 * (1.0 + 0.2 * (m % 3))

    gam = anharm.gruneisen(
        masses_au, ii3, ij3, rj3, rk3, fc3_proj, qpts, omega, evec, cfg=cfg
    )
    lw = anharm.linewidth(
        masses_au,
        ii3,
        ij3,
        ik3,
        rj3,
        rk3,
        fc3_proj,
        qpts,
        q_sub,
        q_add,
        omega,
        evec,
        cfg=cfg,
    )
    kap = anharm.kappa_rta(cell_vol, omega, vel, np.maximum(lw, 1e-6), cfg=cfg, si=True)

    m_ss = np.full(3, float(np.min(masses_au)), dtype=np.float64)
    k_h = np.diag([0.08, 0.11, 0.14])
    c4 = np.array([0.06, 0.05, 0.04], dtype=np.float64)

    def _quartic_force(pos: np.ndarray) -> tuple[float, np.ndarray]:
        e_val = 0.5 * float(pos @ (k_h @ pos)) + 0.25 * float(np.sum(c4 * (pos**4)))
        f_val = -(k_h @ pos) - c4 * (pos**3)
        return e_val, f_val

    ss = anharm.sscha_solve(
        m_ss, np.zeros(3), k_h, _quartic_force, fix_centroid=True, cfg=cfg
    )
    om_h = np.sqrt(np.diag(k_h) / m_ss)
    om_ratio = float(np.min(ss.omega / om_h))
    kap_xx = float(kap[0, 0])
    conv = bool(
        ss.converged
        and np.isfinite(ss.free_energy)
        and fc3_res < 1e-10
        and fc4_res < 1e-10
        and np.all(np.isfinite(gam))
        and np.isfinite(kap_xx)
        and kap_xx > 0.0
        and om_ratio > 1.0
    )
    return {
        "energy_ha": float(ss.free_energy),
        "converged": conv,
        "fc3_asr_res": float(fc3_res),
        "fc4_asr_res": float(fc4_res),
        "gruneisen_rms": float(np.sqrt(np.mean(gam * gam))),
        "kappa_xx_wmk": kap_xx,
        "sscha_iters": int(ss.iters),
        "sscha_omega_ratio": om_ratio,
    }


@register_calc(
    "pbc_epw_tc",
    category="pbc",
    tags=("pbc", "epw", "superconductor", "c1_asym"),
    applies=lambda m: "pbc" in m.tags and bool(m.extra.get("epw_pbc")),
    cost_rank=78,
)
def calc_pbc_epw_tc(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Wannier EPW interpolation, alpha^2 F(omega), Allen-Dynes T_c, and Migdal-Eliashberg gap."""
    from gdft.pbc import anharm
    from gdft.pbc import wannier as wn

    cell = _pbc_chain_cell(spec, basis="sto-3g")
    bloch = wn.pbc_bloch(
        cell, (4, 1, 1), need_overlaps=False, need_pol=False, nthreads=2
    )
    nocc = int(bloch.nocc)
    e_ref = float(2.0 * np.mean(np.sum(bloch.eigvals[:, :nocc], axis=1)))

    masses_amu = np.asarray(spec.extra["mass_amu"], dtype=np.float64)
    m_scale = float(np.sqrt(1.008 / float(np.min(masses_amu))))
    n_w, n_p = 2, 2
    re_vec = np.array(
        [[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 0, 0], [1, 0, 0], [-1, 0, 0]],
        dtype=np.float64,
    )
    rp_vec = np.array(
        [[0, 0, 0], [0, 0, 0], [0, 0, 0], [1, 0, 0], [0, 0, 0], [-1, 0, 0]],
        dtype=np.float64,
    )
    idx_m = np.array([0, 0, 1, 1, 0, 1], dtype=np.int32)
    idx_n = np.array([0, 1, 0, 1, 1, 0], dtype=np.int32)
    idx_p = np.array([0, 1, 0, 1, 0, 1], dtype=np.int32)
    g_r = np.array(
        [0.0036, 0.0020 + 0.0005j, 0.0020 - 0.0005j, 0.0032, 0.0016, 0.0016],
        dtype=np.complex128,
    ) * (0.5 + 0.5 * m_scale)
    nkq = 16
    kpts = np.zeros((nkq, 3), dtype=np.float64)
    kpts[:, 0] = np.linspace(0.0, 0.9375, nkq)
    qpts = np.zeros((nkq, 3), dtype=np.float64)
    qpts[:, 0] = np.linspace(0.0625, 0.9375, nkq)

    cfg = anharm.AnharmConfig(
        temp_k=10.0,
        smear=4e-4 * (0.5 + 0.5 * m_scale),
        mu_star=0.1,
        n_matsubara=64,
        me_tol=1e-8,
        me_max_iter=256,
        nthreads=2,
    )
    g_kq = anharm.epw_interp(
        n_w, n_p, re_vec, rp_vec, idx_m, idx_n, idx_p, g_r, kpts, qpts, cfg=cfg
    )
    eig_k = np.column_stack(
        [
            -0.01 * np.cos(2.0 * np.pi * kpts[:, 0]),
            0.01 * np.cos(2.0 * np.pi * kpts[:, 0]),
        ]
    )
    eig_kq = np.column_stack(
        [
            -0.01 * np.cos(2.0 * np.pi * (kpts[:, 0] + qpts[:, 0])),
            0.01 * np.cos(2.0 * np.pi * (kpts[:, 0] + qpts[:, 0])),
        ]
    )
    om_scale = 0.5 + 0.5 * m_scale
    om_q = (
        np.column_stack(
            [
                0.0025 + 0.001 * np.abs(np.sin(np.pi * qpts[:, 0])),
                0.0045 + 0.001 * np.abs(np.sin(np.pi * qpts[:, 0])),
            ]
        )
        * om_scale
    )
    w_grid = np.linspace(0.0005 * om_scale, 0.008 * om_scale, 128)
    a2f = anharm.eliashberg_a2f(
        eig_k,
        eig_kq,
        om_q,
        g_kq,
        e_fermi=0.0,
        dos_ef=8.0,
        w_grid=w_grid,
        smear_el=0.005,
        cfg=cfg,
    )
    tc = anharm.tc_allen_dynes(w_grid, a2f, cfg=cfg)
    me = anharm.eliashberg_solve(w_grid, a2f, delta_init=1e-3, cfg=cfg)
    delta0 = float(me.delta_n[0])
    z0 = float(me.z_n[0])
    conv = bool(
        np.isfinite(e_ref)
        and np.all(np.isfinite(a2f))
        and tc.lam > 0.2
        and tc.omega_log > 0.0
        and tc.tc_ad_k > 10.0
        and me.converged
        and delta0 > 0.0
        and z0 > 1.0
    )
    return {
        "energy_ha": e_ref,
        "converged": conv,
        "epw_lam": float(tc.lam),
        "epw_omega_log_ha": float(tc.omega_log),
        "tc_mcmillan_k": float(tc.tc_mcmillan_k),
        "tc_ad_k": float(tc.tc_ad_k),
        "me_delta0_ha": delta0,
        "me_z0": z0,
    }


@register_calc(
    "tier2_bridge_rt",
    category="bridge",
    tags=("bridge", "interop", "c1_asym", "pbc"),
    applies=lambda m: bool(m.extra.get("bridge_rt")),
    cost_rank=79,
)
def calc_tier2_bridge_rt(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Zero-copy BridgeFrame and LAMMPS, OpenMM, Phono3py, i-PI, PLUMED, and Wannier roundtrip."""
    import ctypes

    import pint
    from gdft import bridge

    ureg = pint.UnitRegistry()
    bohr_ang = float(ureg.Quantity(1.0, "bohr").to("angstrom").magnitude)

    m_run = gdft.M(
        atom=spec.atoms,
        basis="sto-3g",
        charge=spec.charge,
        spin=spec.spin,
        unit="Angstrom",
        verbose=0,
    )
    mf = gdft.dft.RKS(m_run, xc="pbe").run()
    grad = np.asarray(mf.nuc_grad_method().kernel(), dtype=np.float64)
    coords_au = np.ascontiguousarray(m_run.atom_coords(unit="Bohr"), dtype=np.float64)
    forces_au = np.ascontiguousarray(-grad, dtype=np.float64)
    z_nums = np.ascontiguousarray(m_run.atom_charges(), dtype=np.int32)
    cell_au = np.ascontiguousarray(
        spec.extra.get(
            "a_bohr",
            [[12.0, 0.2, 0.0], [0.0, 12.2, 0.15], [0.1, 0.0, 12.4]],
        ),
        dtype=np.float64,
    )
    virial_au = np.array(
        [[0.05, 0.01, -0.005], [0.01, 0.04, 0.002], [-0.005, 0.002, 0.06]],
        dtype=np.float64,
    )
    stress_au = bridge.virial_stress(cell_au, virial_au, invert=False)

    fr_au = bridge.BridgeFrame(
        m_run.natm,
        unit_sys=bridge.UNIT_AU,
        periodic=True,
        energy=float(mf.e_tot),
        coords=coords_au,
        cell=cell_au,
        forces=forces_au,
        stress=stress_au,
        virial=virial_au,
        z_nums=z_nums,
    )
    ptr_zero_copy = bool(
        ctypes.cast(fr_au.c_frame.coords, ctypes.c_void_p).value
        == coords_au.ctypes.data
    )
    fr_rt = (
        fr_au.convert(bridge.UNIT_LAMMPS)
        .convert(bridge.UNIT_OPENMM)
        .convert(bridge.UNIT_AU)
    )
    assert fr_rt.forces is not None and fr_rt.stress is not None
    frame_rt_err = max(
        abs(fr_rt.energy - fr_au.energy),
        float(np.max(np.abs(fr_rt.forces - forces_au))),
        float(np.max(np.abs(fr_rt.stress - stress_au))),
    )

    _, l_lam, _, _ = bridge.unit_factors(bridge.UNIT_LAMMPS)
    _, l_omm, _, _ = bridge.unit_factors(bridge.UNIT_OPENMM)
    assert abs(l_lam - bohr_ang) < 1e-8
    assert abs(l_omm - bohr_ang * 0.1) < 1e-9
    lf = fr_au.convert(bridge.UNIT_LAMMPS).convert(bridge.UNIT_AU)
    of = fr_au.convert(bridge.UNIT_OPENMM).convert(bridge.UNIT_AU)
    assert lf.forces is not None and of.forces is not None
    lammps_openmm_err = max(
        abs(lf.energy - float(mf.e_tot)),
        abs(of.energy - float(mf.e_tot)),
        float(np.max(np.abs(lf.forces - forces_au))),
        float(np.max(np.abs(of.forces - forces_au))),
    )

    pb = bridge.Phono3pyBridge()
    f_ph = pb.export_forces(forces_au, zero_net=True)
    ph_fnet = float(np.linalg.norm(np.sum(f_ph, axis=0)))
    fc2 = np.zeros((m_run.natm, m_run.natm, 3, 3), dtype=np.float64)
    fc2[0, 1] = np.eye(3) * 0.12
    fc2[1, 0] = np.eye(3) * 0.12
    fc2[0, 0] = -np.eye(3) * 0.12
    fc2[1, 1] = -np.eye(3) * 0.12
    fc2_ev, fc2_asr_res = pb.export_fc2(fc2, enforce_asr=True)
    fc2_rt_err = float(np.max(np.abs(pb.import_fc2(fc2_ev) - fc2)))
    trip = np.array([[0, 0, 0], [0, 0, 1]], dtype=np.int32)
    fc3_in = np.zeros((2, 3, 3, 3), dtype=np.float64)
    fc3_in[0] = 0.02
    fc3_in[1] = -0.02
    fc3_pkg = pb.export_fc3(fc3_in, trip, m_run.natm, enforce_asr=True)
    fc3_rt_err = float(np.max(np.abs(pb.import_fc3(fc3_pkg["fc3"]) - fc3_in)))
    phono_rt_err = max(
        fc2_rt_err, fc3_rt_err, fc2_asr_res, float(fc3_pkg["asr_residual"])
    )

    ib = bridge.IPIBridge()
    c_rt, x_rt = ib.unpack_posdata(ib.pack_posdata(cell_au, coords_au))
    e_rt, f_rt, v_rt, ex_rt = ib.unpack_forceready(
        ib.pack_forceready(float(mf.e_tot), forces_au, virial_au, extra=b"gdft")
    )
    ipi_rt_err = max(
        float(np.max(np.abs(c_rt - cell_au))),
        float(np.max(np.abs(x_rt - coords_au))),
        abs(e_rt - float(mf.e_tot)),
        float(np.max(np.abs(f_rt - forces_au))),
        float(np.max(np.abs(v_rt - virial_au))),
        0.0 if ex_rt == b"gdft" else 1.0,
    )

    pl = bridge.PLUMEDBridge()
    cv_d, eb_d, fb_d = pl.bias(
        coords_au, cv_kind="dist", atoms=[0, 1], target=1.5, kappa=0.2
    )
    _, eb_a, fb_a = pl.bias(
        coords_au, cv_kind="angle", atoms=[1, 0, 2], target=1.8, kappa=0.15
    )
    plumed_fnet = max(
        float(np.linalg.norm(np.sum(fb_d, axis=0))),
        float(np.linalg.norm(np.sum(fb_a, axis=0))),
    )

    from gdft.pbc.wannier import WannierBridge

    wb = WannierBridge()
    hr = np.array([[[0.12, 0.03 + 0.01j], [0.03 - 0.01j, -0.08]]], dtype=np.complex128)
    ri = np.array([[0, 0, 0]], dtype=np.int32)
    hr_rt = wb.load_hr(wb.dump_hr(hr, ri))
    tx_rt = wb.load_trexio(wb.dump_trexio(hr, ri))
    wannier_rt_err = max(
        float(np.max(np.abs(hr_rt["ham_r"] - hr))),
        float(np.max(np.abs(tx_rt["ham_r"] - hr))),
    )

    conv = bool(
        mf.converged
        and bridge.abi_version() == bridge.ABI_VERSION
        and ptr_zero_copy
        and frame_rt_err < 1e-12
        and lammps_openmm_err < 1e-12
        and phono_rt_err < 1e-12
        and ph_fnet < 1e-12
        and ipi_rt_err == 0.0
        and plumed_fnet < 1e-12
        and cv_d > 0.0
        and eb_d >= 0.0
        and eb_a >= 0.0
        and wannier_rt_err < 1e-12
    )
    return {
        "energy_ha": float(mf.e_tot),
        "converged": conv,
        "ptr_zero_copy": ptr_zero_copy,
        "frame_rt_err": float(frame_rt_err),
        "lammps_openmm_err": float(lammps_openmm_err),
        "phono_rt_err": float(phono_rt_err),
        "ipi_rt_err": float(ipi_rt_err),
        "plumed_fnet": float(plumed_fnet),
        "wannier_rt_err": float(wannier_rt_err),
    }


_TZVP_DFT_MOLS = frozenset(
    (
        "c6h6",
        "uracil",
        "aspirin",
        "caffeine",
        "ibuprofen_c1",
        "naproxen_c1",
        "binol_c1",
        "coronene",
    )
)
_TZVP_RIJCOSX_MOLS = frozenset(
    ("c6h6", "uracil", "aspirin", "caffeine", "s_2_fluoropropanal_c1")
)
_TZVP_MP2_MOLS = frozenset(
    (
        "c6h6",
        "uracil",
        "aspirin",
        "c2h4",
        "h2co",
        "s_4_f_mandelate_et_c1",
        "ibuprofen_c1",
    )
)
_QZVP_DFT_MOLS = frozenset(
    ("c6h6", "uracil", "c2h4", "h2co", "h2o", "s_2_fluoropropanal_c1")
)


def _build_basis_mol(spec: MoleculeSpec, basis: str) -> gdft.Mole:
    """Construct a gdft.Mole for spec with an explicit large-basis override."""
    return gdft.M(
        atom=spec.atoms,
        basis=basis,
        charge=spec.charge,
        spin=spec.spin,
        ecp=spec.extra.get("ecp"),
        unit="Angstrom",
    )


@register_calc(
    "sp_pbe_tzvp",
    category="scf",
    tags=("basis_stress", "c1_asym", "intermediate_scale"),
    applies=lambda m: m.name in _TZVP_DFT_MOLS and "pbc" not in m.tags,
    cost_rank=32,
)
def calc_sp_pbe_tzvp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Large-basis def2-TZVP pure DFT PBE single-point energy."""
    mol_b = _build_basis_mol(spec, "def2-tzvp")
    mf = _make_mf(mol_b, "pbe").run()
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged),
        "nao": int(mol_b.nao),
    }


@register_calc(
    "rijcosx_b3lyp_tzvp",
    category="multiscale",
    tags=("basis_stress", "c1_asym", "intermediate_scale", "multiscale"),
    applies=lambda m: m.name in _TZVP_RIJCOSX_MOLS and "pbc" not in m.tags,
    cost_rank=42,
)
def calc_rijcosx_b3lyp_tzvp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Large-basis def2-TZVP hybrid B3LYP RIJCOSX single-point energy."""
    mol_b = _build_basis_mol(spec, "def2-tzvp")
    mf = _make_mf(mol_b, "b3lyp").density_fit().COSX(True).run()
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged),
        "nao": int(mol_b.nao),
    }


@register_calc(
    "mp2_tzvp",
    category="posthf",
    tags=("basis_stress", "c1_asym", "mp2", "posthf"),
    applies=lambda m: m.name in _TZVP_MP2_MOLS and m.spin == 0 and "pbc" not in m.tags,
    cost_rank=55,
)
def calc_mp2_tzvp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Large-basis def2-TZVP density-fitted MP2 correlation energy."""
    mol_b = _build_basis_mol(spec, "def2-tzvp")
    mf = _make_mf(mol_b, None).run()
    mp = gdft.mp.MP2(mf).run()
    return {
        "energy_ha": float(mp.e_tot),
        "e_corr_ha": float(mp.e_corr),
        "converged": bool(mp.converged),
        "nao": int(mol_b.nao),
    }


@register_calc(
    "sp_pbe_qzvp",
    category="scf",
    tags=("basis_stress", "c1_asym", "high_l"),
    applies=lambda m: m.name in _QZVP_DFT_MOLS and "pbc" not in m.tags,
    cost_rank=36,
)
def calc_sp_pbe_qzvp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """High-angular-momentum def2-QZVP pure DFT PBE single-point energy."""
    mol_b = _build_basis_mol(spec, "def2-qzvp")
    mf = _make_mf(mol_b, "pbe").run()
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged),
        "nao": int(mol_b.nao),
    }


_AUG_DZ_CCSD_MOLS = frozenset(("h2o", "nh3", "h2o2_skew_c1", "s_fluorooxirane"))
_AUG_DZ_MP2_MOLS = frozenset(
    ("h2o2_skew_c1", "s_fluorooxirane", "s_2nitropropanal_c1", "uracil", "c6h6")
)
_TZVP_RIJCOSX_PBE0_MOLS = frozenset(
    ("c6h6", "uracil", "s_2nitropropanal_c1", "ibuprofen_c1", "naproxen_c1")
)
_TZVP_X2C_MOLS = frozenset(("hbr", "as_f_cl_br_c1", "h2se"))
_TZVP_CASSCF_MOLS = frozenset(("twisted_c2h2fcl_c1", "h2o_stretched", "n2_stretched"))


@register_calc(
    "ccsd_aug_dz",
    category="posthf",
    tags=("basis_stress", "c1_asym", "diffuse", "posthf"),
    applies=lambda m: (
        m.name in _AUG_DZ_CCSD_MOLS and m.spin == 0 and "pbc" not in m.tags
    ),
    cost_rank=72,
)
def calc_ccsd_aug_dz(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Diffuse aug-cc-pVDZ CCSD single-point energy."""
    mol_b = _build_basis_mol(spec, "aug-cc-pvdz")
    mf = _make_mf(mol_b, None).run()
    cc = gdft.cc.CCSD(mf).run()
    return {
        "energy_ha": float(cc.e_tot),
        "e_corr_ha": float(cc.e_corr),
        "converged": bool(cc.converged),
        "nao": int(mol_b.nao),
    }


@register_calc(
    "mp2_aug_dz",
    category="posthf",
    tags=("basis_stress", "c1_asym", "diffuse", "mp2", "posthf"),
    applies=lambda m: (
        m.name in _AUG_DZ_MP2_MOLS and m.spin == 0 and "pbc" not in m.tags
    ),
    cost_rank=54,
)
def calc_mp2_aug_dz(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Diffuse aug-cc-pVDZ DF-MP2 single-point energy."""
    mol_b = _build_basis_mol(spec, "aug-cc-pvdz")
    mf = _make_mf(mol_b, None).run()
    mp = gdft.mp.MP2(mf).run()
    return {
        "energy_ha": float(mp.e_tot),
        "e_corr_ha": float(mp.e_corr),
        "converged": bool(mp.converged),
        "nao": int(mol_b.nao),
    }


@register_calc(
    "rijcosx_pbe0_tzvp",
    category="multiscale",
    tags=("basis_stress", "c1_asym", "intermediate_scale", "multiscale"),
    applies=lambda m: m.name in _TZVP_RIJCOSX_PBE0_MOLS and "pbc" not in m.tags,
    cost_rank=44,
)
def calc_rijcosx_pbe0_tzvp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Large-basis def2-TZVP hybrid PBE0 RIJCOSX single-point energy."""
    mol_b = _build_basis_mol(spec, "def2-tzvp")
    mf = _make_mf(mol_b, "pbe0").density_fit().COSX(True).run()
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged),
        "nao": int(mol_b.nao),
    }


@register_calc(
    "x2c_b3lyp_tzvp",
    category="rel",
    tags=("basis_stress", "c1_asym", "rel"),
    applies=lambda m: m.name in _TZVP_X2C_MOLS and "pbc" not in m.tags,
    cost_rank=46,
)
def calc_x2c_b3lyp_tzvp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Scalar-relativistic sfx2c1e B3LYP single-point energy in def2-TZVP."""
    mol_b = _build_basis_mol(spec, "def2-tzvp")
    mf = gdft.x2c.sfx2c1e(_make_mf(mol_b, "b3lyp")).run()
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged),
        "nao": int(mol_b.nao),
    }


@register_calc(
    "casscf_tzvp",
    category="posthf",
    tags=("basis_stress", "c1_asym", "multireference", "posthf"),
    applies=lambda m: (
        m.name in _TZVP_CASSCF_MOLS and m.spin == 0 and "pbc" not in m.tags
    ),
    cost_rank=66,
)
def calc_casscf_tzvp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Large-basis def2-TZVP CASSCF(2,2) multireference single-point energy."""
    mol_b = _build_basis_mol(spec, "def2-tzvp")
    mf = _make_mf(mol_b, None).run()
    ncas = min(2, int(mol_b.nao))
    nelecas = min(2, int(mol_b.nelectron))
    mc = gdft.mcscf.CASSCF(mf, ncas, nelecas).run()
    return {
        "energy_ha": float(mc.e_tot),
        "converged": bool(mc.converged),
        "ncas": ncas,
        "nelecas": nelecas,
        "nao": int(mol_b.nao),
    }


_TZVP_B3LYP_MOLS = frozenset(
    ("chf_oh_rad_c1", "rh_cl_co_nh3_ph2me_c1", "s_fluorooxirane", "c6h6", "uracil")
)
_UMP2_MOLS = frozenset(
    ("chf_oh_rad_c1", "oh_rad", "no_rad", "o2_trip", "bh_nh2_rad_c1")
)
_UCCSD_MOLS = frozenset(
    ("chf_oh_rad_c1", "oh_rad", "no_rad", "bh_nh2_rad_c1", "s_2_f_butyl_rad_c1")
)
_QZVP_RIJCOSX_B3LYP_MOLS = frozenset(
    ("h2o2_skew_c1", "s_fluorooxirane", "h2s2_skew_c1", "h2o", "s_2_fluoropropanal_c1")
)
_QZVP_MP2_MOLS = frozenset(("h2o2_skew_c1", "s_fluorooxirane", "h2s2_skew_c1", "h2o"))


@register_calc(
    "sp_b3lyp_tzvp",
    category="scf",
    tags=("basis_stress", "c1_asym"),
    applies=lambda m: m.name in _TZVP_B3LYP_MOLS and "pbc" not in m.tags,
    cost_rank=36,
)
def calc_sp_b3lyp_tzvp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Large-basis def2-TZVP hybrid B3LYP single-point energy."""
    mol_b = _build_basis_mol(spec, "def2-tzvp")
    mf = _make_mf(mol_b, "b3lyp").run()
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged),
        "nao": int(mol_b.nao),
    }


@register_calc(
    "ump2",
    category="posthf",
    tags=("c1_asym", "mp2", "open_shell", "posthf"),
    applies=lambda m: m.name in _UMP2_MOLS and m.spin > 0 and "pbc" not in m.tags,
    cost_rank=52,
)
def calc_ump2(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Unrestricted DF-UMP2 correlation energy for open-shell radicals."""
    mf = gdft.scf.UHF(mol).run()
    mp = gdft.mp.UMP2(mf).run()
    return {
        "energy_ha": float(mp.e_tot),
        "e_corr_ha": float(mp.e_corr),
        "converged": bool(mp.converged),
    }


@register_calc(
    "uccsd",
    category="posthf",
    tags=("c1_asym", "open_shell", "posthf"),
    applies=lambda m: m.name in _UCCSD_MOLS and m.spin > 0 and "pbc" not in m.tags,
    cost_rank=74,
)
def calc_uccsd(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Unrestricted UCCSD correlation energy for open-shell radicals."""
    mf = gdft.scf.UHF(mol).run()
    cc = gdft.cc.UCCSD(mf).run()
    return {
        "energy_ha": float(cc.e_tot),
        "e_corr_ha": float(cc.e_corr),
        "converged": bool(cc.converged),
    }


@register_calc(
    "rijcosx_b3lyp_qzvp",
    category="multiscale",
    tags=("basis_stress", "c1_asym", "high_l", "multiscale"),
    applies=lambda m: m.name in _QZVP_RIJCOSX_B3LYP_MOLS and "pbc" not in m.tags,
    cost_rank=48,
)
def calc_rijcosx_b3lyp_qzvp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """High-angular-momentum def2-QZVP hybrid B3LYP RIJCOSX single-point energy."""
    mol_b = _build_basis_mol(spec, "def2-qzvp")
    mf = _make_mf(mol_b, "b3lyp").density_fit().COSX(True).run()
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged),
        "nao": int(mol_b.nao),
    }


@register_calc(
    "mp2_qzvp",
    category="posthf",
    tags=("basis_stress", "c1_asym", "high_l", "mp2", "posthf"),
    applies=lambda m: m.name in _QZVP_MP2_MOLS and m.spin == 0 and "pbc" not in m.tags,
    cost_rank=58,
)
def calc_mp2_qzvp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """High-angular-momentum def2-QZVP DF-MP2 single-point energy."""
    mol_b = _build_basis_mol(spec, "def2-qzvp")
    mf = _make_mf(mol_b, None).run()
    mp = gdft.mp.MP2(mf).run()
    return {
        "energy_ha": float(mp.e_tot),
        "e_corr_ha": float(mp.e_corr),
        "converged": bool(mp.converged),
        "nao": int(mol_b.nao),
    }


_TD_UKS_MOLS = frozenset(("chf_cho_rad_c1",))
_CPCM_GRAD_MOLS = frozenset(("s_2_chloropropanoic_c1",))
_SMD_SP_MOLS = frozenset(("s_2_chloropropanoic_c1",))
_EPR_GHF_MOLS = frozenset(("chcl_nh2_rad_c1",))
_NMR_PBE0_MOLS = frozenset(("chf_cn_oh_c1",))


@register_calc(
    "td_uks_b3lyp",
    category="td",
    tags=("c1_asym", "open_shell", "td"),
    applies=lambda m: m.name in _TD_UKS_MOLS and m.spin > 0 and "pbc" not in m.tags,
    cost_rank=42,
)
def calc_td_uks_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Unrestricted TD-B3LYP vertical excitation energies on open-shell C1 chromophores."""
    mf = _make_mf(mol, "b3lyp").run()
    td = gdft.tdscf.TDDFT(mf, nstates=3).run()
    e_ha = td.e
    e_ev = e_ha * gdft._units.HARTREE_EV if e_ha is not None else None
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged and td.converged),
        "nstates": len(e_ev) if e_ev is not None else 0,
        "exc_ev": [float(x) for x in e_ev] if e_ev is not None else [],
    }


@register_calc(
    "cpcm_grad_b3lyp",
    category="solv",
    tags=("c1_asym", "grad", "solv"),
    applies=lambda m: m.name in _CPCM_GRAD_MOLS and "pbc" not in m.tags,
    cost_rank=36,
)
def calc_cpcm_grad_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """CPCM aqueous-solvated B3LYP analytic nuclear gradient on chiral C1 molecules."""
    mf = gdft.solvent.CPCM(_make_mf(mol, "b3lyp"), solvent="water").run()
    g = mf.Gradients().kernel()
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged),
        "grad_rms": float(np.sqrt(np.mean(g * g))),
        "grad_max": float(np.max(np.abs(g))),
    }


@register_calc(
    "smd_sp_b3lyp",
    category="solv",
    tags=("c1_asym", "solv"),
    applies=lambda m: m.name in _SMD_SP_MOLS and "pbc" not in m.tags,
    cost_rank=28,
)
def calc_smd_sp_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """SMD DMSO-solvated B3LYP single-point energy on chiral C1 molecules."""
    mf = gdft.solvent.SMD(_make_mf(mol, "b3lyp"), solvent="dmso").run()
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged),
    }


@register_calc(
    "epr_g_hyperfine",
    category="prop",
    tags=("c1_asym", "epr", "open_shell", "prop"),
    applies=lambda m: m.name in _EPR_GHF_MOLS and m.spin > 0 and "pbc" not in m.tags,
    cost_rank=44,
)
def calc_epr_g_hyperfine(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Relativistic EPR g-tensor shift and isotropic hyperfine coupling on C1 radicals."""
    mf = _make_mf(mol, "b3lyp").run()
    g_res = gdft.x2c.epr_gtensor(mol)
    hf_res = gdft.x2c.epr_hyperfine(mol)
    a_iso = np.asarray(hf_res["a_iso_mhz"], dtype=np.float64)
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged),
        "dg_iso_ppm": float(g_res["dg_iso_ppm"]),
        "a_iso_max_mhz": float(np.max(np.abs(a_iso))) if a_iso.size else 0.0,
    }


@register_calc(
    "nmr_pbe0",
    category="prop",
    tags=("c1_asym", "nmr", "prop"),
    applies=lambda m: m.name in _NMR_PBE0_MOLS and m.spin == 0 and "pbc" not in m.tags,
    cost_rank=39,
)
def calc_nmr_pbe0(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """PBE0 GIAO isotropic NMR shielding constants on chiral C1 molecules."""
    mf = _make_mf(mol, "pbe0").run()
    iso = gdft.prop.NMR(mf).kernel()
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged),
        "nmr_iso_mean": float(np.mean(iso)) if len(iso) else None,
    }


_TZVP_PBE0_MOLS = frozenset(("s_4_f_mandelate_et_c1", "s_2_fluoropropanal_c1"))
_GRAD_PBE0_TZVP_MOLS = frozenset(("s_2_fluoropropanal_c1", "chf_noh_c1"))
_RT_B3LYP_MOLS = frozenset(("s_2_fluoropropanal_c1",))
_ADC2_TZVP_MOLS = frozenset(("chf_noh_c1",))
_CPCM_PBE_D3BJ_MOLS = frozenset(
    ("l_tryptophan", "s_4_f_mandelate_et_c1", "glycine_4h2o_c1")
)
_QMMM_B3LYP_MOLS = frozenset(
    ("solv_miniprotein_c1", "solv_crambin_c1", "solv_ubiquitin_c1")
)


@register_calc(
    "sp_pbe0_tzvp",
    category="scf",
    tags=("basis_stress", "c1_asym"),
    applies=lambda m: m.name in _TZVP_PBE0_MOLS and "pbc" not in m.tags,
    cost_rank=38,
)
def calc_sp_pbe0_tzvp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Large-basis def2-TZVP hybrid PBE0 single-point energy on chiral C1 molecules."""
    mol_b = _build_basis_mol(spec, "def2-tzvp")
    mf = _make_mf(mol_b, "pbe0").run()
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged),
        "nao": int(mol_b.nao),
    }


@register_calc(
    "grad_pbe0_tzvp",
    category="grad",
    tags=("basis_stress", "c1_asym", "grad"),
    applies=lambda m: m.name in _GRAD_PBE0_TZVP_MOLS and "pbc" not in m.tags,
    cost_rank=44,
)
def calc_grad_pbe0_tzvp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Large-basis def2-TZVP hybrid PBE0 analytic nuclear gradient on chiral C1 molecules."""
    mol_b = _build_basis_mol(spec, "def2-tzvp")
    mf = _make_mf(mol_b, "pbe0").run()
    g = mf.Gradients().kernel()
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged),
        "grad_rms": float(np.sqrt(np.mean(g * g))),
        "grad_max": float(np.max(np.abs(g))),
        "nao": int(mol_b.nao),
    }


@register_calc(
    "rttddft_b3lyp",
    category="td",
    tags=("c1_asym", "rttddft", "td"),
    applies=lambda m: m.name in _RT_B3LYP_MOLS and m.spin == 0 and "pbc" not in m.tags,
    cost_rank=54,
)
def calc_rttddft_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Real-time TDDFT hybrid B3LYP delta-kick Magnus2 propagation on C1 chromophores."""
    mf = _make_mf(mol, "b3lyp")
    mf.kernel()
    res = gdft.rttddft.RTTDDFT(
        mf,
        dt=0.0625,
        n_steps=24,
        propagator="magnus2",
        field_type="delta",
        field_amp=1e-4,
        field_pol=(1.0, 0.0, 0.0),
        damp_gamma=0.01,
    ).kernel()
    conv = bool(
        mf.converged
        and res.pc_unconv_steps == 0
        and res.max_trace_err < 1e-8
        and res.max_energy_drift < 1e-6
    )
    return {
        "energy_ha": float(res.e_final),
        "converged": conv,
        "n_steps": int(res.n_steps),
        "max_energy_drift": float(res.max_energy_drift),
        "max_trace_err": float(res.max_trace_err),
    }


@register_calc(
    "adc2_tzvp",
    category="spec",
    tags=("basis_stress", "c1_asym", "spec"),
    applies=lambda m: m.name in _ADC2_TZVP_MOLS and m.spin == 0 and "pbc" not in m.tags,
    cost_rank=64,
)
def calc_adc2_tzvp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Large-basis def2-TZVP DF-ADC(2) singlet excitation energies on C1 molecules."""
    mol_b = _build_basis_mol(spec, "def2-tzvp")
    mf = gdft.scf.RHF(mol_b).run()
    adc = gdft.tdscf.ADC2(mf, nstates=3, singlet=True).run()
    e_ev = np.asarray(adc.e, dtype=np.float64) * gdft._units.HARTREE_EV
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged and adc.converged),
        "e1_ev": float(e_ev[0]),
        "osc1": float(adc.osc[0]),
        "nao": int(mol_b.nao),
    }


@register_calc(
    "pbc_pw_pbe_stress",
    category="pbc",
    tags=("c1_asym", "pbc"),
    applies=lambda m: "pbc" in m.tags and bool(m.extra.get("pw_pbe_stress")),
    cost_rank=66,
)
def calc_pbc_pw_pbe_stress(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Multi-species UPF plane-wave PBE DFT with IBZ reduction, forces, and Cauchy stress."""
    from gdft.pbc.pw import PWDFT, ibz_reduce

    lat = np.asarray(spec.extra["a_bohr"], dtype=np.float64)
    atoms = spec.extra["atoms_bohr"]
    upf_params = {
        "Li": (1.0, 0.68, 0.65, 0.72, 0.45, 0.75, 0.20),
        "F": (7.0, 0.46, 1.15, 0.50, 0.80, 0.55, 0.30),
        "Mg": (2.0, 0.72, 0.80, 0.78, 0.55, 0.82, 0.25),
        "S": (6.0, 0.58, 1.15, 0.64, 0.80, 0.68, 0.35),
        "Be": (2.0, 0.55, 0.70, 0.60, 0.45, 0.65, 0.20),
        "O": (6.0, 0.48, 1.10, 0.52, 0.75, 0.58, 0.30),
        "B": (3.0, 0.52, 0.85, 0.56, 0.55, 0.62, 0.25),
        "P": (5.0, 0.62, 1.15, 0.68, 0.75, 0.72, 0.35),
        "Al": (3.0, 0.70, 0.90, 0.75, 0.60, 0.80, 0.30),
        "Si": (4.0, 0.65, 1.20, 0.70, 0.80, 0.75, 0.40),
        "C": (4.0, 0.50, 1.00, 0.55, 0.70, 0.60, 0.30),
    }
    elems = list(spec.extra.get("elements", []))
    upf = {el: _analytic_upf(el, *upf_params[el]) for el in elems}
    nk = tuple(spec.extra.get("pw_nk", (2, 2, 2)))
    ecut = float(spec.extra.get("pw_ecut", 6.0))
    nfft = tuple(spec.extra.get("pw_nfft", (12, 12, 12)))
    nbands = int(spec.extra.get("pw_nbands", 10))
    tol_e = float(spec.extra.get("pw_tol_e", 1.0e-10))
    tol_rho = float(spec.extra.get("pw_tol_rho", 1.0e-8))
    nsym, ibz_k, _ibz_w, _kmap = ibz_reduce(lat, atoms, nk)
    pw = PWDFT(
        lat,
        atoms,
        ecut=ecut,
        nfft=nfft,
        nk=nk,
        nbands=nbands,
        xc="pbe",
        sigma=1.0e-3,
        upf=upf,
        use_sym=True,
        tol_e=tol_e,
        tol_rho=tol_rho,
        calc_force=True,
        calc_stress=True,
        nthreads=2,
    )
    e_tot = float(pw.kernel())
    sig = pw.stress()
    return {
        "energy_ha": e_tot,
        "converged": bool(pw.converged),
        "nsym": int(nsym),
        "nibz": len(ibz_k),
        "pressure_gpa": float(-np.trace(sig) / 3.0 * gdft._units.AU_GPA),
        "stress_asym": float(np.max(np.abs(sig - sig.T))),
    }


@register_calc(
    "cpcm_pbe_d3bj",
    category="solv",
    tags=("c1_asym", "protein", "solv"),
    applies=lambda m: m.name in _CPCM_PBE_D3BJ_MOLS and "pbc" not in m.tags,
    cost_rank=30,
)
def calc_cpcm_pbe_d3bj(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Aqueous CPCM dispersion-corrected PBE-D3BJ single point for biomolecules."""
    mf = gdft.solvent.CPCM(
        _make_mf(mol, "pbe").dispersion("d3bj"), solvent="water"
    ).run()
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged),
        "nao": int(mol.nao),
    }


@register_calc(
    "qmmm_b3lyp_xtb",
    category="multiscale",
    tags=("c1_asym", "frontier_scale", "multiscale", "protein", "qmmm"),
    applies=lambda m: (
        m.name in _QMMM_B3LYP_MOLS
        and bool(m.extra.get("qm_natm"))
        and "pbc" not in m.tags
    ),
    cost_rank=36,
)
def calc_qmmm_b3lyp_xtb(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Subtractive QM/MM with hybrid B3LYP active-site core in GFN2-xTB protein environment."""
    qm_natm = int(spec.extra["qm_natm"])
    atom_lines = [ln for ln in spec.atoms.strip().splitlines() if ln.strip()]
    qm_atoms = "\n".join(atom_lines[:qm_natm])
    mol_qm = gdft.M(
        atom=qm_atoms,
        basis=spec.basis,
        charge=0,
        spin=0,
        unit="Angstrom",
    )
    xtb_real = gdft.semiempirical.GFN2XTB(mol).run()
    xtb_qm = gdft.semiempirical.GFN2XTB(mol_qm).run()
    mf_qm = _make_mf(mol_qm, "b3lyp").run()
    e_qmmm = float(xtb_real.e_tot) + float(mf_qm.e_tot) - float(xtb_qm.e_tot)
    return {
        "energy_ha": e_qmmm,
        "e_real_xtb_ha": float(xtb_real.e_tot),
        "e_qm_b3lyp_ha": float(mf_qm.e_tot),
        "e_qm_xtb_ha": float(xtb_qm.e_tot),
        "qm_natm": qm_natm,
        "converged": bool(xtb_real.converged and xtb_qm.converged and mf_qm.converged),
    }


_AFQMC_PROD_MOLS = frozenset(("s_2_f_ethanol_c1",))
_QMMM_TZVP_MOLS = frozenset(
    (
        "mg_kinase_solv_c1",
        "helix_bundle_310_c1",
        "prot_ligand_460_c1",
        "solv_crambin_c1",
    )
)


@register_calc(
    "afqmc_prod",
    category="qmc",
    tags=("qmc", "afqmc", "c1_asym"),
    applies=lambda m: m.name in _AFQMC_PROD_MOLS and "pbc" not in m.tags,
    cost_rank=72,
)
def calc_afqmc_prod(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Production-scale phaseless AFQMC with 128 walkers and 48x24 sampling steps."""
    mf = _make_mf(mol)
    mf.kernel()
    af = gdft.afqmc.AFQMC(
        mf,
        n_walkers=128,
        n_blocks=48,
        n_steps_block=24,
        n_equil_blocks=12,
        seed=42,
    ).run()
    conv = bool(
        mf.converged
        and np.isfinite(af.e_tot)
        and np.isfinite(af.e_err)
        and af.e_err > 0.0
    )
    return {
        "energy_ha": float(af.e_tot),
        "converged": conv,
        "stderr_ha": float(af.e_err),
        "e_hf_ha": float(mf.e_tot),
        "e_corr_ha": float(af.e_corr),
        "e_imag_ha": float(af.e_imag),
    }


@register_calc(
    "qmmm_b3lyp_tzvp_xtb",
    category="multiscale",
    tags=(
        "c1_asym",
        "frontier_scale",
        "intermediate_scale",
        "multiscale",
        "protein",
        "qmmm",
    ),
    applies=lambda m: (
        m.name in _QMMM_TZVP_MOLS
        and bool(m.extra.get("qm_natm"))
        and "pbc" not in m.tags
    ),
    cost_rank=39,
)
def calc_qmmm_b3lyp_tzvp_xtb(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Subtractive QM/MM with def2-tzvp hybrid b3lyp active site in GFN2-xTB protein."""
    qm_natm = int(spec.extra["qm_natm"])
    atom_lines = [ln for ln in spec.atoms.strip().splitlines() if ln.strip()]
    qm_atoms = "\n".join(atom_lines[:qm_natm])
    mol_qm = gdft.M(
        atom=qm_atoms,
        basis="def2-tzvp",
        charge=0,
        spin=0,
        unit="Angstrom",
    )
    xtb_real = gdft.semiempirical.GFN2XTB(mol).run()
    xtb_qm = gdft.semiempirical.GFN2XTB(mol_qm).run()
    mf_qm = _make_mf(mol_qm, "b3lyp").run()
    e_qmmm = float(xtb_real.e_tot) + float(mf_qm.e_tot) - float(xtb_qm.e_tot)
    return {
        "energy_ha": e_qmmm,
        "e_real_xtb_ha": float(xtb_real.e_tot),
        "e_qm_b3lyp_ha": float(mf_qm.e_tot),
        "e_qm_xtb_ha": float(xtb_qm.e_tot),
        "qm_natm": qm_natm,
        "nao_qm": int(mol_qm.nao),
        "converged": bool(xtb_real.converged and xtb_qm.converged and mf_qm.converged),
    }


_SAC_FERMI_SIGMA = 0.005


def _sac_mol(spec: MoleculeSpec) -> gdft.Mole:
    """Build mixed-basis / ECP Mole for a single-atom catalyst specification."""
    basis_spec = spec.extra.get("basis_map", spec.basis)
    ecp_spec = spec.extra.get("ecp")
    return gdft.M(
        atom=spec.atoms,
        basis=basis_spec,
        ecp=ecp_spec,
        charge=spec.charge,
        spin=spec.spin,
        unit="Angstrom",
    )


_SAC_PURE_XCS = frozenset(("pbe", "r2scan", "lda", "svwn"))


def _sac_uks(
    mol: gdft.Mole,
    xc: str,
    *,
    disp: str | None = None,
    fermi: bool = False,
    solvent: str | None = None,
) -> Any:
    """Construct RIJCOSX/RI-J UKS mean-field solver with optional dispersion, Fermi smearing, and CPCM."""
    mf = gdft.dft.UKS(mol, xc=xc).density_fit(auxbasis="def2-universal-jfit")
    if xc.lower() not in _SAC_PURE_XCS:
        mf = mf.COSX(True)
    if disp is not None:
        mf = mf.dispersion(disp)
    if solvent is not None:
        mf = gdft.solvent.SMD(mf, solvent=solvent)
    if fermi:
        mf.fermi = _SAC_FERMI_SIGMA
    return mf


def _sac_rks(
    mol: gdft.Mole,
    xc: str,
    *,
    disp: str | None = None,
) -> Any:
    """Construct RIJCOSX/RI-J RKS mean-field solver with optional empirical dispersion."""
    mf = gdft.dft.RKS(mol, xc=xc).density_fit(auxbasis="def2-universal-jfit")
    if xc.lower() not in _SAC_PURE_XCS:
        mf = mf.COSX(True)
    if disp is not None:
        mf = mf.dispersion(disp)
    return mf


@register_calc(
    "sp_ub3lyp_d3_fermi_genecp",
    category="scf",
    tags=("sac", "genecp", "fermi", "intermediate_scale"),
    applies=lambda m: m.name in {"gcn_ptcl_2l_c1", "gcn_pt_2l_c1"},
    default_timeout=600.0,
    cost_rank=72,
)
def calc_sp_ub3lyp_d3_fermi_genecp(
    mol: gdft.Mole, spec: MoleculeSpec
) -> dict[str, Any]:
    """Unrestricted B3LYP-D3 single point with Fermi smearing and mixed GenECP."""
    del mol
    mol_g = _sac_mol(spec)
    mf = _sac_uks(mol_g, "b3lyp", disp="d3", fermi=True).run()
    return {
        "energy_ha": float(mf.e_tot),
        "e_disp_ha": float(mf.e_disp),
        "converged": bool(mf.converged),
        "nao": int(mol_g.nao),
    }


@register_calc(
    "grad_ub3lyp_d3_fermi_genecp",
    category="grad",
    tags=("sac", "genecp", "fermi", "intermediate_scale"),
    applies=lambda m: m.name == "gcn_ptcl_2l_c1",
    default_timeout=600.0,
    cost_rank=76,
)
def calc_grad_ub3lyp_d3_fermi_genecp(
    mol: gdft.Mole, spec: MoleculeSpec
) -> dict[str, Any]:
    """Unrestricted B3LYP-D3 analytic nuclear gradient with Fermi smearing and GenECP."""
    del mol
    mol_g = _sac_mol(spec)
    mf = _sac_uks(mol_g, "b3lyp", disp="d3", fermi=True).run()
    grad = np.asarray(mf.nuc_grad_method().kernel(), dtype=np.float64)
    return {
        "energy_ha": float(mf.e_tot),
        "e_disp_ha": float(mf.e_disp),
        "converged": bool(mf.converged),
        "nao": int(mol_g.nao),
        "grad_norm": float(np.linalg.norm(grad)),
        "grad_max": float(np.max(np.abs(grad))),
    }


@register_calc(
    "sp_upbe_d3bj_fermi_genecp",
    category="scf",
    tags=("sac", "genecp", "fermi", "intermediate_scale"),
    applies=lambda m: m.name == "gcn_ptcl_2l_c1",
    default_timeout=600.0,
    cost_rank=68,
)
def calc_sp_upbe_d3bj_fermi_genecp(
    mol: gdft.Mole, spec: MoleculeSpec
) -> dict[str, Any]:
    """Unrestricted PBE-D3BJ single point with Fermi smearing and mixed GenECP."""
    del mol
    mol_g = _sac_mol(spec)
    mf = _sac_uks(mol_g, "pbe", disp="d3bj", fermi=True).run()
    return {
        "energy_ha": float(mf.e_tot),
        "e_disp_ha": float(mf.e_disp),
        "converged": bool(mf.converged),
        "nao": int(mol_g.nao),
    }


@register_calc(
    "tda_ris_ub3lyp_d3_n30_genecp",
    category="td",
    tags=("sac", "genecp", "td", "intermediate_scale"),
    applies=lambda m: m.name == "gcn_pt_2l_c1",
    default_timeout=600.0,
    cost_rank=78,
)
def calc_tda_ris_ub3lyp_d3_n30_genecp(
    mol: gdft.Mole, spec: MoleculeSpec
) -> dict[str, Any]:
    """Unrestricted B3LYP-D3 Fermi GenECP with 30-root TDA-ris excited states."""
    del mol
    mol_g = _sac_mol(spec)
    mf = _sac_uks(mol_g, "b3lyp", disp="d3", fermi=True).run()
    td = gdft.tdscf.TDA(mf, nstates=30, ris=True).run()
    e_ha = td.e
    e_ev = e_ha * gdft._units.HARTREE_EV if e_ha is not None else None
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged and td.converged),
        "nstates": len(e_ev) if e_ev is not None else 0,
        "exc_ev_0": float(e_ev[0]) if e_ev is not None and len(e_ev) > 0 else None,
        "nao": int(mol_g.nao),
    }


@register_calc(
    "opt_frozen_ub3lyp_d3_genecp",
    category="opt",
    tags=("sac", "genecp", "opt", "intermediate_scale"),
    applies=lambda m: m.name == "gcn_ptcl_1l_c1",
    default_timeout=600.0,
    cost_rank=80,
)
def calc_opt_frozen_ub3lyp_d3_genecp(
    mol: gdft.Mole, spec: MoleculeSpec
) -> dict[str, Any]:
    """Partial frozen-support optimization relaxing the active N6+PtCl pocket via ASE FixAtoms."""
    del mol
    from ase import Atoms
    from ase.calculators.calculator import Calculator, all_changes
    from ase.constraints import FixAtoms
    from ase.optimize import LBFGS

    lines = [ln.strip().split() for ln in spec.atoms.strip().splitlines() if ln.strip()]
    syms = [p[0] for p in lines]
    pos0 = np.array([[float(x) for x in p[1:4]] for p in lines], dtype=np.float64)
    frozen = list(spec.extra.get("frozen_atoms", ()))
    basis_spec = spec.extra.get("basis_map", spec.basis)
    ecp_spec = spec.extra.get("ecp")
    ha_to_ev = gdft._units.HARTREE_EV
    ang_per_bohr = gdft._units.BOHR

    class _SacCalc(Calculator):
        implemented_properties: ClassVar[list[str]] = ["energy", "forces"]

        def __init__(self) -> None:
            super().__init__()
            self.last_e_ha: float = 0.0
            self.all_conv: bool = True

        def calculate(
            self,
            atoms: Any = None,
            properties: list[str] | None = None,
            system_changes: Any = all_changes,
        ) -> None:
            super().calculate(atoms, properties or ["energy"], system_changes)
            coords = atoms.get_positions()
            atom_str = "\n".join(
                f"{s} {c[0]:.8f} {c[1]:.8f} {c[2]:.8f}"
                for s, c in zip(atoms.get_chemical_symbols(), coords, strict=True)
            )
            m_cur = gdft.M(
                atom=atom_str,
                basis=basis_spec,
                ecp=ecp_spec,
                charge=spec.charge,
                spin=spec.spin,
                unit="Angstrom",
            )
            mf_cur = _sac_uks(m_cur, "b3lyp", disp="d3", fermi=True).run()
            self.last_e_ha = float(mf_cur.e_tot)
            self.all_conv = self.all_conv and bool(mf_cur.converged)
            self.results["energy"] = self.last_e_ha * ha_to_ev
            if "forces" in (properties or ["energy"]):
                g_au = np.asarray(mf_cur.nuc_grad_method().kernel(), dtype=np.float64)
                self.results["forces"] = -g_au * (ha_to_ev / ang_per_bohr)

    calc = _SacCalc()
    atoms = Atoms(symbols=syms, positions=pos0.copy())
    atoms.set_constraint(FixAtoms(indices=frozen))
    atoms.calc = calc
    opt = LBFGS(atoms, logfile=None, trajectory=None)
    opt.run(fmax=0.05, steps=1)
    pos1 = atoms.get_positions()
    frozen_disp = float(np.max(np.abs(pos1[frozen] - pos0[frozen]))) if frozen else 0.0
    active_mask = np.ones(len(syms), dtype=bool)
    active_mask[frozen] = False
    active_disp = float(
        np.max(np.linalg.norm(pos1[active_mask] - pos0[active_mask], axis=1))
    )
    return {
        "energy_ha": float(calc.last_e_ha),
        "converged": bool(calc.all_conv and frozen_disp < 1e-12 and active_disp > 0.0),
        "frozen_max_disp_ang": frozen_disp,
        "active_max_disp_ang": active_disp,
        "n_frozen": len(frozen),
    }


@register_calc(
    "smd_ub3lyp_d3_fermi_genecp",
    category="solv",
    tags=("sac", "genecp", "fermi", "solv", "intermediate_scale"),
    applies=lambda m: m.name in {"gcn_ptcl_1l_c1", "gcn_pt_oh_1l_c1"},
    default_timeout=600.0,
    cost_rank=74,
)
def calc_smd_ub3lyp_d3_fermi_genecp(
    mol: gdft.Mole, spec: MoleculeSpec
) -> dict[str, Any]:
    """Aqueous SMD unrestricted B3LYP-D3 with Fermi smearing and GenECP."""
    del mol
    mol_g = _sac_mol(spec)
    mf = _sac_uks(mol_g, "b3lyp", disp="d3", fermi=True, solvent="water").run()
    return {
        "energy_ha": float(mf.e_tot),
        "e_disp_ha": float(mf.e_disp),
        "converged": bool(mf.converged),
        "nao": int(mol_g.nao),
    }


@register_calc(
    "tddft_ris_b3lyp_n30_genecp",
    category="td",
    tags=("sac", "genecp", "td", "intermediate_scale"),
    applies=lambda m: m.name == "gcn_pt_1l_c1",
    default_timeout=600.0,
    cost_rank=77,
)
def calc_tddft_ris_b3lyp_n30_genecp(
    mol: gdft.Mole, spec: MoleculeSpec
) -> dict[str, Any]:
    """Closed-shell B3LYP-D3 GenECP with 30-root TDDFT-ris excited states."""
    del mol
    mol_g = _sac_mol(spec)
    mf = _sac_rks(mol_g, "b3lyp", disp="d3").run()
    td = gdft.tdscf.TDDFT(mf, nstates=30, ris=True).run()
    e_ha = td.e
    e_ev = e_ha * gdft._units.HARTREE_EV if e_ha is not None else None
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged and td.converged),
        "nstates": len(e_ev) if e_ev is not None else 0,
        "exc_ev_0": float(e_ev[0]) if e_ev is not None and len(e_ev) > 0 else None,
        "nao": int(mol_g.nao),
    }


@register_calc(
    "td_grad_b3lyp_genecp",
    category="td",
    tags=("sac", "genecp", "td", "grad", "intermediate_scale"),
    applies=lambda m: m.name == "gcn_pt_1l_c1",
    default_timeout=600.0,
    cost_rank=79,
)
def calc_td_grad_b3lyp_genecp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Excited-state Root=1 analytic nuclear gradient on B3LYP-D3 GenECP."""
    del mol
    mol_g = _sac_mol(spec)
    mf = _sac_rks(mol_g, "b3lyp", disp="d3").run()
    td = gdft.tdscf.TDA(mf, nstates=3, ris=True).run()
    grad = np.asarray(td.nuc_grad_method(state=1).kernel(), dtype=np.float64)
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged and td.converged and np.all(np.isfinite(grad))),
        "grad_norm": float(np.linalg.norm(grad)),
        "grad_max": float(np.max(np.abs(grad))),
        "nao": int(mol_g.nao),
    }


@register_calc(
    "sp_b3lyp_d3_genecp",
    category="scf",
    tags=("sac", "genecp", "intermediate_scale"),
    applies=lambda m: m.name in {"gcn_ptcl_2l_cat_c1", "gcn_aucl_1l_c1"},
    default_timeout=600.0,
    cost_rank=70,
)
def calc_sp_b3lyp_d3_genecp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Closed-shell B3LYP-D3 single point with mixed GenECP."""
    del mol
    mol_g = _sac_mol(spec)
    mf = _sac_rks(mol_g, "b3lyp", disp="d3").run()
    return {
        "energy_ha": float(mf.e_tot),
        "e_disp_ha": float(mf.e_disp),
        "converged": bool(mf.converged),
        "nao": int(mol_g.nao),
    }


@register_calc(
    "tda_ris_b3lyp_genecp",
    category="td",
    tags=("sac", "genecp", "td", "intermediate_scale"),
    applies=lambda m: m.name == "gcn_aucl_1l_c1",
    default_timeout=600.0,
    cost_rank=74,
)
def calc_tda_ris_b3lyp_genecp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Closed-shell B3LYP-D3 GenECP with 5-root TDA-ris excited states."""
    del mol
    mol_g = _sac_mol(spec)
    mf = _sac_rks(mol_g, "b3lyp", disp="d3").run()
    td = gdft.tdscf.TDA(mf, nstates=5, ris=True).run()
    e_ha = td.e
    e_ev = e_ha * gdft._units.HARTREE_EV if e_ha is not None else None
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged and td.converged),
        "nstates": len(e_ev) if e_ev is not None else 0,
        "exc_ev_0": float(e_ev[0]) if e_ev is not None and len(e_ev) > 0 else None,
        "nao": int(mol_g.nao),
    }


@register_calc(
    "sp_upbe0_d3bj_genecp",
    category="scf",
    tags=("sac", "genecp", "intermediate_scale"),
    applies=lambda m: m.name == "gcn_pdcl_1l_c1",
    default_timeout=600.0,
    cost_rank=71,
)
def calc_sp_upbe0_d3bj_genecp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Unrestricted PBE0-D3BJ single point with def2-svp ECP."""
    del mol
    mol_g = _sac_mol(spec)
    mf = _sac_uks(mol_g, "pbe0", disp="d3bj", fermi=True).run()
    return {
        "energy_ha": float(mf.e_tot),
        "e_disp_ha": float(mf.e_disp),
        "converged": bool(mf.converged),
        "nao": int(mol_g.nao),
    }


@register_calc(
    "sp_utpssh_d3bj_fermi_genecp",
    category="scf",
    tags=("sac", "genecp", "fermi", "intermediate_scale"),
    applies=lambda m: m.name == "gcn_rucl_1l_c1",
    default_timeout=600.0,
    cost_rank=73,
)
def calc_sp_utpssh_d3bj_fermi_genecp(
    mol: gdft.Mole, spec: MoleculeSpec
) -> dict[str, Any]:
    """Unrestricted TPSSh-D3BJ single point with Fermi smearing and def2-svp ECP."""
    del mol
    mol_g = _sac_mol(spec)
    mf = _sac_uks(mol_g, "tpssh", disp="d3bj", fermi=True).run()
    return {
        "energy_ha": float(mf.e_tot),
        "e_disp_ha": float(mf.e_disp),
        "converged": bool(mf.converged),
        "nao": int(mol_g.nao),
    }


@register_calc(
    "sp_ub3lyp_d3bj_fermi",
    category="scf",
    tags=("sac", "fermi", "intermediate_scale"),
    applies=lambda m: m.name == "gcn_fecl_1l_c1",
    default_timeout=600.0,
    cost_rank=72,
)
def calc_sp_ub3lyp_d3bj_fermi(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """All-electron def2-svp high-spin unrestricted B3LYP-D3BJ with Fermi smearing."""
    del mol
    mol_g = _sac_mol(spec)
    mf = _sac_uks(mol_g, "b3lyp", disp="d3bj", fermi=True).run()
    return {
        "energy_ha": float(mf.e_tot),
        "e_disp_ha": float(mf.e_disp),
        "converged": bool(mf.converged),
        "nao": int(mol_g.nao),
    }


@register_calc(
    "grad_b3lyp_d3_genecp",
    category="grad",
    tags=("sac", "genecp", "intermediate_scale"),
    applies=lambda m: m.name == "gcn_pt_co_1l_c1",
    default_timeout=600.0,
    cost_rank=74,
)
def calc_grad_b3lyp_d3_genecp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Closed-shell B3LYP-D3 GenECP analytic nuclear gradient."""
    del mol
    mol_g = _sac_mol(spec)
    mf = _sac_rks(mol_g, "b3lyp", disp="d3").run()
    grad = np.asarray(mf.nuc_grad_method().kernel(), dtype=np.float64)
    return {
        "energy_ha": float(mf.e_tot),
        "e_disp_ha": float(mf.e_disp),
        "converged": bool(mf.converged),
        "grad_norm": float(np.linalg.norm(grad)),
        "grad_max": float(np.max(np.abs(grad))),
        "nao": int(mol_g.nao),
    }


@register_calc(
    "sp_wb97xd_genecp",
    category="scf",
    tags=("sac", "genecp", "intermediate_scale"),
    applies=lambda m: m.name == "gcn_pt_h2_1l_c1",
    default_timeout=600.0,
    cost_rank=72,
)
def calc_sp_wb97xd_genecp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Closed-shell range-separated hybrid wB97X-D single point with GenECP."""
    del mol
    mol_g = _sac_mol(spec)
    mf = _sac_rks(mol_g, "wb97xd").run()
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged),
        "nao": int(mol_g.nao),
    }


@register_calc(
    "sp_r2scan_d3bj_genecp",
    category="scf",
    tags=("sac", "genecp", "intermediate_scale"),
    applies=lambda m: m.name == "gcn_ni_n4_c1",
    default_timeout=600.0,
    cost_rank=68,
)
def calc_sp_r2scan_d3bj_genecp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Closed-shell meta-GGA r2SCAN-D3BJ single point with mixed def2-tzvp/6-31g* basis."""
    del mol
    mol_g = _sac_mol(spec)
    mf = gdft.dft.RKS(mol_g, xc="r2scan").dispersion("d3bj").run()
    return {
        "energy_ha": float(mf.e_tot),
        "e_disp_ha": float(mf.e_disp),
        "converged": bool(mf.converged),
        "nao": int(mol_g.nao),
    }


@register_calc(
    "sp_um06_d3_fermi_genecp",
    category="scf",
    tags=("sac", "genecp", "fermi", "intermediate_scale"),
    applies=lambda m: m.name == "gcn_rhcl_1l_c1",
    default_timeout=600.0,
    cost_rank=74,
)
def calc_sp_um06_d3_fermi_genecp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Unrestricted hybrid meta-GGA M06-D3 single point with Fermi smearing and lanl2dz ECP."""
    del mol
    mol_g = _sac_mol(spec)
    mf = _sac_uks(mol_g, "m06", disp="d3", fermi=True).run()
    return {
        "energy_ha": float(mf.e_tot),
        "e_disp_ha": float(mf.e_disp),
        "converged": bool(mf.converged),
        "nao": int(mol_g.nao),
    }


def _pyscf_gen_stress_sp(
    xc: str | None,
) -> Callable[[Any, MoleculeSpec], dict[str, Any]]:
    def _oracle(m: Any, spec: MoleculeSpec) -> dict[str, Any]:
        from pyscf import dft, scf

        if xc is None:
            mf = scf.RHF(m) if spec.spin == 0 else scf.UHF(m)
        else:
            mf = dft.RKS(m, xc=xc) if spec.spin == 0 else dft.UKS(m, xc=xc)
        mf = mf.density_fit(
            auxbasis="aug-cc-pvtz-jkfit"
            if spec.basis == "aug-cc-pvdz"
            else "def2-universal-jkfit"
        )
        mf.conv_tol = 1e-10
        mf.run()
        return {"energy_ha": float(mf.e_tot), "converged": bool(mf.converged)}

    return _oracle


def _pyscf_gen_stress_grad(m: Any, spec: MoleculeSpec) -> dict[str, Any]:
    from pyscf import scf

    mf = (scf.RHF(m) if spec.spin == 0 else scf.UHF(m)).density_fit(
        auxbasis="aug-cc-pvtz-jkfit"
        if spec.basis == "aug-cc-pvdz"
        else "def2-universal-jkfit"
    )
    mf.conv_tol = 1e-10
    mf.run()
    grad = np.asarray(mf.nuc_grad_method().kernel(), dtype=np.float64)
    return {
        "energy_ha": float(mf.e_tot),
        "grad_rms": float(np.sqrt(np.mean(grad * grad))),
        "grad_max": float(np.max(np.abs(grad))),
    }


@register_calc(
    "sp_b3lyp_gen_stress",
    category="scf",
    tags=("gen_stress",),
    applies=lambda m: "gen_stress" in m.tags and "chromophore" not in m.tags,
    default_timeout=300.0,
    cost_rank=24,
    pyscf_fn=_pyscf_gen_stress_sp("b3lyp"),
)
def calc_sp_b3lyp_gen_stress(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Adversarial generalization B3LYP single point across TM, biradicaloid, and diffuse stress."""
    del spec
    mf = _make_mf(mol, "b3lyp").run()
    return {"energy_ha": float(mf.e_tot), "converged": bool(mf.converged)}


@register_calc(
    "sp_hf_gen_stress",
    category="scf",
    tags=("gen_stress",),
    applies=lambda m: (
        "gen_stress" in m.tags and "chromophore" not in m.tags and m.spin == 0
    ),
    default_timeout=240.0,
    cost_rank=22,
    pyscf_fn=_pyscf_gen_stress_sp(None),
)
def calc_sp_hf_gen_stress(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Adversarial generalization DF-HF single point with tight PySCF parity oracle."""
    del spec
    mf = _make_mf(mol, None)
    mf.conv_tol = 1e-10
    mf.run()
    return {"energy_ha": float(mf.e_tot), "converged": bool(mf.converged)}


@register_calc(
    "grad_hf_gen_stress",
    category="grad",
    tags=("gen_stress",),
    applies=lambda m: "gen_stress" in m.tags and m.spin == 0 and m.natm <= 11,
    default_timeout=300.0,
    cost_rank=32,
    pyscf_fn=_pyscf_gen_stress_grad,
)
def calc_grad_hf_gen_stress(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Adversarial generalization analytic DF-HF gradient on compact stress systems."""
    del spec
    mf = _make_mf(mol, None)
    mf.conv_tol = 1e-10
    mf.run()
    grad = np.asarray(mf.nuc_grad_method().kernel(), dtype=np.float64)
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged),
        "grad_rms": float(np.sqrt(np.mean(grad * grad))),
        "grad_max": float(np.max(np.abs(grad))),
    }


@register_calc(
    "cpcm_b3lyp_diffuse_stress",
    category="solv",
    tags=("gen_stress", "diffuse"),
    applies=lambda m: "gen_stress" in m.tags and "diffuse" in m.tags,
    default_timeout=240.0,
    cost_rank=34,
)
def calc_cpcm_b3lyp_diffuse_stress(
    mol: gdft.Mole, spec: MoleculeSpec
) -> dict[str, Any]:
    """CPCM water solvation B3LYP on diffuse-basis anions and zwitterions."""
    del spec
    mf = gdft.solvent.PCM(_make_mf(mol, "b3lyp"), solvent="water", method="cpcm").run()
    return {"energy_ha": float(mf.e_tot), "converged": bool(mf.converged)}


@register_calc(
    "smd_b3lyp_diffuse_stress",
    category="solv",
    tags=("gen_stress", "diffuse"),
    applies=lambda m: "gen_stress" in m.tags and "diffuse" in m.tags,
    default_timeout=240.0,
    cost_rank=36,
)
def calc_smd_b3lyp_diffuse_stress(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """SMD water solvation B3LYP on diffuse-basis anions and zwitterions."""
    del spec
    mf = gdft.solvent.SMD(_make_mf(mol, "b3lyp"), solvent="water").run()
    return {"energy_ha": float(mf.e_tot), "converged": bool(mf.converged)}


@register_calc(
    "tda_b3lyp_chromophore",
    category="td",
    tags=("gen_stress", "chromophore"),
    applies=lambda m: m.name in ("bf2_diket_nh2_no2_0_c1", "bf2_diket_nh2_cn_45_c1"),
    default_timeout=600.0,
    cost_rank=62,
)
def calc_tda_b3lyp_chromophore(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Full RKS + TDA B3LYP excited-state calculation on twisted donor-acceptor chromophores."""
    nstates = 1 if spec.name == "bf2_diket_nh2_no2_0_c1" else 3
    mf = gdft.dft.RKS(mol, xc="b3lyp").run()
    td = gdft.tdscf.TDA(mf, nstates=nstates).run()
    e_ev = [float(x * 27.211386245988) for x in td.e]
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged and np.all(td.converged)),
        "nstates": len(e_ev),
        "s1_ev": float(e_ev[0]),
    }


@register_calc(
    "tda_cam_b3lyp_chromophore",
    category="td",
    tags=("gen_stress", "chromophore"),
    applies=lambda m: m.name in ("bf2_diket_ome_cn_45_c1", "bf2_diket_ome_h_90_c1"),
    default_timeout=600.0,
    cost_rank=64,
)
def calc_tda_cam_b3lyp_chromophore(
    mol: gdft.Mole, spec: MoleculeSpec
) -> dict[str, Any]:
    """Full RKS + TDA/TDDFT CAM-B3LYP on twisted donor-acceptor chromophores."""
    mf = gdft.dft.RKS(mol, xc="cam-b3lyp").run()
    if spec.name == "bf2_diket_ome_cn_45_c1":
        td = gdft.tdscf.TDA(mf, nstates=2).run()
    else:
        td = gdft.tdscf.TDDFT(mf, nstates=1).run()
    e_ev = [float(x * 27.211386245988) for x in td.e]
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged and np.all(td.converged)),
        "nstates": len(e_ev),
        "s1_ev": float(e_ev[0]),
    }


@register_calc(
    "tddft_wb97xd_chromophore",
    category="td",
    tags=("gen_stress", "chromophore"),
    applies=lambda m: m.name == "bf2_diket_h_no2_90_c1",
    default_timeout=600.0,
    cost_rank=66,
)
def calc_tddft_wb97xd_chromophore(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Full RKS + TDDFT wB97X-D excited-state calculation on orthogonal H/NO2 chromophore."""
    del spec
    mf = gdft.dft.RKS(mol, xc="wb97xd").run()
    td = gdft.tdscf.TDDFT(mf, nstates=2).run()
    e_ev = [float(x * 27.211386245988) for x in td.e]
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged and np.all(td.converged)),
        "nstates": len(e_ev),
        "s1_ev": float(e_ev[0]),
    }


def _rot_trial_dm(mo_coeff: np.ndarray, mo_occ: np.ndarray, angle: float) -> np.ndarray:
    """Build an idempotent perturbed closed-shell trial density via HOMO-LUMO rotation."""
    c_mat = np.asarray(mo_coeff, dtype=np.float64)
    nocc = int(np.sum(np.asarray(mo_occ, dtype=np.float64) > 0.0))
    c_rot = c_mat.copy()
    if nocc > 0 and c_mat.shape[1] > nocc:
        cos_a = float(np.cos(angle))
        sin_a = float(np.sin(angle))
        i_occ = nocc - 1
        i_vir = nocc
        v_occ = c_mat[:, i_occ].copy()
        v_vir = c_mat[:, i_vir].copy()
        c_rot[:, i_occ] = cos_a * v_occ + sin_a * v_vir
        c_rot[:, i_vir] = -sin_a * v_occ + cos_a * v_vir
    c_occ = c_rot[:, :nocc]
    return 2.0 * (c_occ @ c_occ.T)


def _pyscf_veff_loop_oracle(xc: str) -> Callable[[Any, MoleculeSpec], dict[str, Any]]:
    def _oracle(m: Any, spec: MoleculeSpec) -> dict[str, Any]:
        py_xc = "hyb_gga_xc_wb97x_d" if xc == "wb97x-d" else xc
        mf = _pyscf_mf(m, spec, py_xc, df=True).run()
        dm0 = mf.make_rdm1()
        e0 = float(mf.energy_tot(dm=dm0))
        dmt = _rot_trial_dm(mf.mo_coeff, mf.mo_occ, 0.08)
        et = float(mf.energy_tot(dm=dmt))
        return {"energy_ha": e0, "e_trial_ha": et}

    return _oracle


def _pyscf_cpcm_acn_oracle(xc: str) -> Callable[[Any, MoleculeSpec], dict[str, Any]]:
    def _oracle(m: Any, spec: MoleculeSpec) -> dict[str, Any]:
        from pyscf import solvent

        mf = _pyscf_mf(m, spec, xc, df=True).PCM()
        mf.with_solvent = solvent.PCM(m)
        mf.with_solvent.method = "C-PCM"
        mf.with_solvent.eps = 35.69
        mf = mf.run()
        return {"energy_ha": float(mf.e_tot)}

    return _oracle


def _run_veff_loop(mol: gdft.Mole, xc: str) -> dict[str, Any]:
    """Run repeated persistent C11 gdft_fock_op get_veff, energy_tot, and get_jk checks."""
    mf = _make_mf(mol, xc).run()
    dm0 = mf.make_rdm1()
    vhf0 = mf.get_veff(mol, dm0)
    e_tot_dm0 = float(mf.energy_tot(dm=dm0, vhf=vhf0))
    e_disp = float(mf._c_res.e_disp) if getattr(mf, "_c_res", None) is not None else 0.0
    veff_err = abs((e_tot_dm0 + e_disp) - float(mf.e_tot))
    need_k = xc != "pbe"
    vj0, vk0 = mf.get_jk(mol, dm0, with_j=True, with_k=need_k)
    ecoul_jk = 0.5 * float(np.sum(dm0 * vj0))
    ecoul_err = abs(ecoul_jk - float(vhf0.ecoul))
    if not mf.converged:
        raise AssertionError(f"SCF failed to converge for {xc}")
    if veff_err >= 1e-6:
        raise AssertionError(f"energy_tot mismatch for {xc}: {veff_err:.3e} Ha")
    if ecoul_err >= 1e-6:
        raise AssertionError(f"get_jk ecoul mismatch for {xc}: {ecoul_err:.3e} Ha")
    if need_k and (vk0 is None or not np.all(np.isfinite(vk0))):
        raise AssertionError(f"non-finite vk from get_jk for {xc}")
    trial_energies: list[float] = []
    for angle in (0.04, 0.08, 0.12):
        dm_k = _rot_trial_dm(mf.mo_coeff, mf.mo_occ, angle)
        vhf_k = mf.get_veff(mol, dm_k)
        e_k = float(mf.energy_tot(dm=dm_k, vhf=vhf_k))
        vj_k, vk_k = mf.get_jk(mol, dm_k, with_j=True, with_k=need_k)
        if not np.isfinite(e_k) or not np.all(np.isfinite(vhf_k)):
            raise AssertionError(f"non-finite get_veff trial result for {xc}")
        if not np.all(np.isfinite(vj_k)):
            raise AssertionError(f"non-finite vj trial result for {xc}")
        if need_k and (vk_k is None or not np.all(np.isfinite(vk_k))):
            raise AssertionError(f"non-finite vk trial result for {xc}")
        if e_k < e_tot_dm0 - 1e-6:
            raise AssertionError(
                f"variational bound violated for {xc}: {e_k:.8f} < {e_tot_dm0:.8f}"
            )
        trial_energies.append(e_k)
    return {
        "energy_ha": e_tot_dm0,
        "converged": bool(mf.converged),
        "veff_err_ha": float(veff_err),
        "ecoul_err_ha": float(ecoul_err),
        "e_trial_ha": float(trial_energies[1]),
        "n_evals": len(trial_energies) + 1,
    }


@register_calc(
    "veff_loop_b3lyp",
    category="scf",
    tags=("gen_stress", "chromophore"),
    applies=lambda m: m.name in ("bf2_diket_nh2_no2_0_c1", "malonaldehyde"),
    default_timeout=300.0,
    cost_rank=24,
    pyscf_fn=_pyscf_veff_loop_oracle("b3lyp"),
)
def calc_veff_loop_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Variational repeated get_veff, energy_tot, and get_jk loop at B3LYP."""
    del spec
    return _run_veff_loop(mol, "b3lyp")


@register_calc(
    "veff_loop_pbe0",
    category="scf",
    tags=("gen_stress", "chromophore"),
    applies=lambda m: m.name in ("bf2_diket_ome_cn_45_c1", "uracil"),
    default_timeout=300.0,
    cost_rank=25,
    pyscf_fn=_pyscf_veff_loop_oracle("pbe0"),
)
def calc_veff_loop_pbe0(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Variational repeated get_veff, energy_tot, and get_jk loop at PBE0."""
    del spec
    return _run_veff_loop(mol, "pbe0")


@register_calc(
    "veff_loop_wb97xd",
    category="scf",
    tags=("gen_stress", "chromophore"),
    applies=lambda m: m.name in ("bf2_diket_nh2_cn_45_c1", "glycine_zwit"),
    default_timeout=300.0,
    cost_rank=26,
    pyscf_fn=_pyscf_veff_loop_oracle("wb97x-d"),
)
def calc_veff_loop_wb97xd(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Variational repeated get_veff, energy_tot, and get_jk loop at wB97X-D."""
    del spec
    return _run_veff_loop(mol, "wb97x-d")


@register_calc(
    "veff_loop_m062x",
    category="scf",
    tags=("gen_stress", "chromophore"),
    applies=lambda m: m.name in ("bf2_diket_h_no2_90_c1", "phosphorine"),
    default_timeout=300.0,
    cost_rank=27,
    pyscf_fn=_pyscf_veff_loop_oracle("m06-2x"),
)
def calc_veff_loop_m062x(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Variational repeated get_veff, energy_tot, and get_jk loop at M06-2X."""
    del spec
    return _run_veff_loop(mol, "m06-2x")


@register_calc(
    "veff_loop_pbe",
    category="scf",
    tags=("gen_stress", "chromophore"),
    applies=lambda m: m.name in ("bf2_diket_ome_h_90_c1", "c6h6"),
    default_timeout=300.0,
    cost_rank=23,
    pyscf_fn=_pyscf_veff_loop_oracle("pbe"),
)
def calc_veff_loop_pbe(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Variational repeated get_veff, energy_tot, and get_jk loop at PBE."""
    del spec
    return _run_veff_loop(mol, "pbe")


@register_calc(
    "cpcm_acn_b3lyp",
    category="solv",
    tags=("gen_stress", "chromophore"),
    applies=lambda m: (
        m.name
        in (
            "bf2_diket_nh2_no2_0_c1",
            "bf2_diket_ome_cn_45_c1",
            "bf2_diket_nh2_cn_45_c1",
            "bf2_diket_h_no2_90_c1",
            "bf2_diket_ome_h_90_c1",
        )
    ),
    default_timeout=300.0,
    cost_rank=35,
    pyscf_fn=_pyscf_cpcm_acn_oracle("b3lyp"),
)
def calc_cpcm_acn_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Acetonitrile CPCM (eps=35.69) B3LYP single point on BF2-diketonate chelates."""
    del spec
    mf = _make_mf(mol, "b3lyp").CPCM(eps=35.69).run()
    return {"energy_ha": float(mf.e_tot), "converged": bool(mf.converged)}


_CHELATE_B3LYP_MOLS = frozenset(("bf2_chelate_no2_0", "bf2_chelate_ome_0"))
_CHELATE_PBE0_MOLS = frozenset(("bf2_chelate_ph_45", "bf2_chelate_no2_0"))
_CHELATE_M062X_MOLS = frozenset(("bf2_chelate_ph_45",))
_CHELATE_PBE_MOLS = frozenset(("bf2_chelate_nh2_45", "bf2_chelate_nme2_90"))
_CHELATE_CPCM_B3LYP_MOLS = frozenset(("bf2_chelate_no2_0", "bf2_chelate_ome_0"))
_CHELATE_CPCM_CAM_MOLS = frozenset(("bf2_chelate_ph_45", "bf2_chelate_nme2_90"))
_CHELATE_NTO_TDA_MOLS = frozenset(("bf2_chelate_no2_0", "bf2_chelate_nme2_90"))
_CHELATE_NTO_WB97_MOLS = frozenset(("bf2_chelate_ph_45", "bf2_chelate_ome_0"))
_CHELATE_CUBE_MOLS = frozenset(
    ("bf2_chelate_no2_0", "bf2_chelate_ph_45", "bf2_chelate_ome_0")
)


def _pyscf_td_acn_oracle(
    xc: str, nstates: int
) -> Callable[[Any, MoleculeSpec], dict[str, Any]]:
    def _oracle(m: Any, spec: MoleculeSpec) -> dict[str, Any]:
        from pyscf import solvent, tdscf

        mf = _pyscf_mf(m, spec, xc, df=True).PCM()
        mf.with_solvent = solvent.PCM(m)
        mf.with_solvent.method = "C-PCM"
        mf.with_solvent.eps = 35.69
        mf = mf.run()
        td = tdscf.TDDFT(mf)
        td.nstates = nstates
        td.kernel()
        e_ev = np.asarray(td.e, dtype=np.float64) * 27.211386245988
        return {
            "energy_ha": float(mf.e_tot),
            "exc_ev_0": float(e_ev[0]) if len(e_ev) > 0 else 0.0,
        }

    return _oracle


def _pyscf_td_nstates_oracle(
    xc: str, *, tda: bool, nstates: int
) -> Callable[[Any, MoleculeSpec], dict[str, Any]]:
    def _oracle(m: Any, spec: MoleculeSpec) -> dict[str, Any]:
        from pyscf import tdscf

        py_xc = "hyb_gga_xc_wb97x_d" if xc == "wb97x-d" else xc
        mf = _pyscf_mf(m, spec, py_xc, df=True).run()
        td = tdscf.TDA(mf) if tda else tdscf.TDDFT(mf)
        td.nstates = nstates
        td.kernel()
        e_ev = np.asarray(td.e, dtype=np.float64) * 27.211386245988
        return {
            "energy_ha": float(mf.e_tot),
            "exc_ev_0": float(e_ev[0]) if len(e_ev) > 0 else 0.0,
        }

    return _oracle


@register_calc(
    "tddft_chelate_b3lyp",
    category="td",
    tags=("gen_stress", "chromophore", "chelate", "td"),
    applies=lambda m: m.name in _CHELATE_B3LYP_MOLS,
    default_timeout=600.0,
    cost_rank=62,
    pyscf_fn=_pyscf_td_nstates_oracle("b3lyp", tda=False, nstates=5),
)
def calc_tddft_chelate_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Full Casida TDDFT (nstates=5) at B3LYP on bis-BF2 chelates."""
    del spec
    mf = _make_mf(mol, "b3lyp").run()
    td = gdft.tdscf.TDDFT(mf, nstates=5).run()
    e_ev = np.asarray(td.e, dtype=np.float64) * 27.211386245988
    osc = np.asarray(td.oscillator_strength(), dtype=np.float64)
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged and np.all(td.converged)),
        "nstates": len(e_ev),
        "exc_ev_0": float(e_ev[0]),
        "f1": float(osc[0]),
    }


@register_calc(
    "tddft_chelate_pbe0",
    category="td",
    tags=("gen_stress", "chromophore", "chelate", "td"),
    applies=lambda m: m.name in _CHELATE_PBE0_MOLS,
    default_timeout=600.0,
    cost_rank=63,
    pyscf_fn=_pyscf_td_nstates_oracle("pbe0", tda=False, nstates=4),
)
def calc_tddft_chelate_pbe0(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Full Casida TDDFT (nstates=4) at PBE0 on bis-BF2 chelates."""
    del spec
    mf = _make_mf(mol, "pbe0").run()
    td = gdft.tdscf.TDDFT(mf, nstates=4).run()
    e_ev = np.asarray(td.e, dtype=np.float64) * 27.211386245988
    osc = np.asarray(td.oscillator_strength(), dtype=np.float64)
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged and np.all(td.converged)),
        "nstates": len(e_ev),
        "exc_ev_0": float(e_ev[0]),
        "f1": float(osc[0]),
    }


@register_calc(
    "tddft_chelate_m062x",
    category="td",
    tags=("gen_stress", "chromophore", "chelate", "td"),
    applies=lambda m: m.name in _CHELATE_M062X_MOLS,
    default_timeout=600.0,
    cost_rank=64,
    pyscf_fn=_pyscf_td_nstates_oracle("m06-2x", tda=False, nstates=3),
)
def calc_tddft_chelate_m062x(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Full Casida TDDFT (nstates=3) at M06-2X on twisted phenyl bis-BF2 chelate."""
    del spec
    mf = _make_mf(mol, "m06-2x").run()
    td = gdft.tdscf.TDDFT(mf, nstates=3).run()
    e_ev = np.asarray(td.e, dtype=np.float64) * 27.211386245988
    osc = np.asarray(td.oscillator_strength(), dtype=np.float64)
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged and np.all(td.converged)),
        "nstates": len(e_ev),
        "exc_ev_0": float(e_ev[0]),
        "f1": float(osc[0]),
    }


@register_calc(
    "tddft_chelate_pbe",
    category="td",
    tags=("gen_stress", "chromophore", "chelate", "td"),
    applies=lambda m: m.name in _CHELATE_PBE_MOLS,
    default_timeout=600.0,
    cost_rank=65,
    pyscf_fn=_pyscf_td_nstates_oracle("pbe", tda=False, nstates=3),
)
def calc_tddft_chelate_pbe(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Full Casida TDDFT (nstates=3) at PBE on def2-tzvp and 6-311++g** bis-BF2 chelates."""
    del spec
    mf = _make_mf(mol, "pbe").run()
    td = gdft.tdscf.TDDFT(mf, nstates=3).run()
    e_ev = np.asarray(td.e, dtype=np.float64) * 27.211386245988
    osc = np.asarray(td.oscillator_strength(), dtype=np.float64)
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged and np.all(td.converged)),
        "nstates": len(e_ev),
        "exc_ev_0": float(e_ev[0]),
        "f1": float(osc[0]),
    }


@register_calc(
    "utda_chelate_b3lyp",
    category="td",
    tags=("gen_stress", "chromophore", "chelate", "td"),
    applies=lambda m: m.name == "bf2_chelate_ph_0_cat",
    default_timeout=600.0,
    cost_rank=66,
    pyscf_fn=_pyscf_td_nstates_oracle("b3lyp", tda=True, nstates=3),
)
def calc_utda_chelate_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Unrestricted TDA (nstates=3) at UB3LYP on bis-BF2 chelate radical cation."""
    del spec
    mf = gdft.dft.UKS(mol, xc="b3lyp").run()
    td = gdft.tdscf.TDA(mf, nstates=3).run()
    e_ev = np.asarray(td.e, dtype=np.float64) * 27.211386245988
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged and np.all(td.converged)),
        "nstates": len(e_ev),
        "exc_ev_0": float(e_ev[0]),
    }


@register_calc(
    "utddft_pbe0",
    category="td",
    tags=("td", "open_shell"),
    applies=lambda m: m.name in ("no_rad", "o2_trip"),
    default_timeout=300.0,
    cost_rank=42,
    pyscf_fn=_pyscf_td_nstates_oracle("pbe0", tda=False, nstates=3),
)
def calc_utddft_pbe0(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Unrestricted full Casida TDDFT (nstates=3) at UPBE0 on open-shell radicals."""
    del spec
    mf = gdft.dft.UKS(mol, xc="pbe0").run()
    td = gdft.tdscf.TDDFT(mf, nstates=3).run()
    e_ev = np.asarray(td.e, dtype=np.float64) * 27.211386245988
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged and np.all(td.converged)),
        "nstates": len(e_ev),
        "exc_ev_0": float(e_ev[0]),
    }


@register_calc(
    "tddft_cpcm_acn_b3lyp",
    category="solv",
    tags=("gen_stress", "chromophore", "chelate", "solv", "td"),
    applies=lambda m: m.name in _CHELATE_CPCM_B3LYP_MOLS,
    default_timeout=600.0,
    cost_rank=67,
    pyscf_fn=_pyscf_td_acn_oracle("b3lyp", nstates=3),
)
def calc_tddft_cpcm_acn_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Full Casida TDDFT (nstates=3) in CPCM acetonitrile (eps=35.69) at B3LYP."""
    del spec
    mf = gdft.solvent.CPCM(_make_mf(mol, "b3lyp"), eps=35.69).run()
    td = gdft.tdscf.TDDFT(mf, nstates=3).run()
    e_ev = np.asarray(td.e, dtype=np.float64) * 27.211386245988
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged and np.all(td.converged)),
        "nstates": len(e_ev),
        "exc_ev_0": float(e_ev[0]),
    }


@register_calc(
    "tddft_cpcm_acn_cam",
    category="solv",
    tags=("gen_stress", "chromophore", "chelate", "solv", "td"),
    applies=lambda m: m.name in _CHELATE_CPCM_CAM_MOLS,
    default_timeout=600.0,
    cost_rank=68,
    pyscf_fn=_pyscf_td_acn_oracle("cam-b3lyp", nstates=2),
)
def calc_tddft_cpcm_acn_cam(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Full Casida TDDFT (nstates=2) in CPCM acetonitrile (eps=35.69) at CAM-B3LYP."""
    del spec
    mf = gdft.solvent.CPCM(_make_mf(mol, "cam-b3lyp"), eps=35.69).run()
    td = gdft.tdscf.TDDFT(mf, nstates=2).run()
    e_ev = np.asarray(td.e, dtype=np.float64) * 27.211386245988
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged and np.all(td.converged)),
        "nstates": len(e_ev),
        "exc_ev_0": float(e_ev[0]),
    }


@register_calc(
    "tda_nto_b3lyp",
    category="td",
    tags=("gen_stress", "chromophore", "chelate", "td"),
    applies=lambda m: m.name in _CHELATE_NTO_TDA_MOLS,
    default_timeout=600.0,
    cost_rank=61,
    pyscf_fn=_pyscf_td_nstates_oracle("b3lyp", tda=True, nstates=4),
)
def calc_tda_nto_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """TDA (nstates=4) with Natural Transition Orbital decomposition at B3LYP."""
    del spec
    mf = _make_mf(mol, "b3lyp").run()
    td = gdft.tdscf.TDA(mf, nstates=4).run()
    e_ev = np.asarray(td.e, dtype=np.float64) * 27.211386245988
    w1, c1 = td.get_nto(state=1)
    w2, c2 = td.get_nto(state=2)
    w1_arr = np.asarray(w1, dtype=np.float64)
    w2_arr = np.asarray(w2, dtype=np.float64)
    c1_arr = np.asarray(c1, dtype=np.float64)
    c2_arr = np.asarray(c2, dtype=np.float64)
    if not (np.all(np.isfinite(w1_arr)) and np.all(np.isfinite(c1_arr))):
        raise AssertionError("non-finite NTO state 1")
    if not (np.all(np.isfinite(w2_arr)) and np.all(np.isfinite(c2_arr))):
        raise AssertionError("non-finite NTO state 2")
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged and np.all(td.converged)),
        "nstates": len(e_ev),
        "exc_ev_0": float(e_ev[0]),
        "nto_w1_max": float(np.max(w1_arr)),
        "nto_w2_max": float(np.max(w2_arr)),
    }


@register_calc(
    "tddft_nto_wb97xd",
    category="td",
    tags=("gen_stress", "chromophore", "chelate", "td"),
    applies=lambda m: m.name in _CHELATE_NTO_WB97_MOLS,
    default_timeout=600.0,
    cost_rank=64,
    pyscf_fn=_pyscf_td_nstates_oracle("wb97x-d", tda=False, nstates=3),
)
def calc_tddft_nto_wb97xd(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Full Casida TDDFT (nstates=3) with NTO analysis at wB97X-D."""
    del spec
    mf = _make_mf(mol, "wb97x-d").run()
    td = gdft.tdscf.TDDFT(mf, nstates=3).run()
    e_ev = np.asarray(td.e, dtype=np.float64) * 27.211386245988
    w1, c1 = td.get_nto(state=1)
    w1_arr = np.asarray(w1, dtype=np.float64)
    c1_arr = np.asarray(c1, dtype=np.float64)
    if not (np.all(np.isfinite(w1_arr)) and np.all(np.isfinite(c1_arr))):
        raise AssertionError("non-finite NTO state 1")
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged and np.all(td.converged)),
        "nstates": len(e_ev),
        "exc_ev_0": float(e_ev[0]),
        "nto_w1_max": float(np.max(w1_arr)),
    }


@register_calc(
    "rks_veff_cubegen_b3lyp",
    category="scf",
    tags=("gen_stress", "chromophore", "chelate"),
    applies=lambda m: m.name in _CHELATE_CUBE_MOLS,
    default_timeout=600.0,
    cost_rank=45,
    pyscf_fn=_pyscf_veff_loop_oracle("b3lyp"),
)
def calc_rks_veff_cubegen_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """RKS get_veff/get_jk loop paired with in-memory ~250k cubegen density and frontier orbitals."""
    del spec
    res = _run_veff_loop(mol, "b3lyp")
    mf = _make_mf(mol, "b3lyp").run()
    dm = mf.make_rdm1()
    nocc = int(np.sum(np.asarray(mf.mo_occ, dtype=np.float64) > 0.0))
    mo_c = np.asarray(mf.mo_coeff, dtype=np.float64)
    nx = ny = nz = 63
    rho_cube = gdft.tools.cubegen.density(mol, None, dm, nx=nx, ny=ny, nz=nz)
    homo_cube = gdft.tools.cubegen.orbital(
        mol, None, mo_c[:, nocc - 1], nx=nx, ny=ny, nz=nz
    )
    lumo_cube = gdft.tools.cubegen.orbital(
        mol, None, mo_c[:, nocc], nx=nx, ny=ny, nz=nz
    )
    if not (
        np.all(np.isfinite(rho_cube))
        and np.all(np.isfinite(homo_cube))
        and np.all(np.isfinite(lumo_cube))
    ):
        raise AssertionError("non-finite cubegen grid output")
    res["cube_npts"] = int(rho_cube.size)
    res["rho_max"] = float(np.max(rho_cube))
    res["homo_max"] = float(np.max(np.abs(homo_cube)))
    res["lumo_max"] = float(np.max(np.abs(lumo_cube)))
    return res


@register_calc(
    "lo_boys_b3lyp",
    category="prop",
    tags=("prop", "localization"),
    applies=lambda m: (
        m.spin == 0 and m.natm <= 16 and "pbc" not in m.tags and "ecp" not in m.tags
    ),
    cost_rank=32,
    pyscf_fn=_pyscf_sp_oracle("b3lyp"),
)
def calc_lo_boys_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Foster-Boys orbital localization on occupied B3LYP orbitals."""
    del spec
    mf = _make_mf(mol, "b3lyp").run()
    occ_c = np.asarray(mf.mo_coeff, dtype=np.float64)[:, np.asarray(mf.mo_occ) > 0]
    lo = gdft.lo.Boys(mol, occ_c).run()
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged and lo.converged),
        "iters": int(lo.iters),
        "nocc": int(occ_c.shape[1]),
    }


@register_calc(
    "lo_pm_pbe0",
    category="prop",
    tags=("prop", "localization"),
    applies=lambda m: m.name in ("h2", "ch4", "c2h4", "c6h6"),
    cost_rank=33,
    pyscf_fn=_pyscf_sp_oracle("pbe0"),
)
def calc_lo_pm_pbe0(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Pipek-Mezey orbital localization on occupied PBE0 orbitals."""
    del spec
    mf = _make_mf(mol, "pbe0").run()
    occ_c = np.asarray(mf.mo_coeff, dtype=np.float64)[:, np.asarray(mf.mo_occ) > 0]
    lo = gdft.lo.PM(mol, occ_c).run()
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged and lo.converged),
        "iters": int(lo.iters),
        "nocc": int(occ_c.shape[1]),
    }


@register_calc(
    "lo_er_b3lyp",
    category="prop",
    tags=("prop", "localization"),
    applies=lambda m: m.name == "h2",
    cost_rank=36,
    pyscf_fn=_pyscf_sp_oracle("b3lyp"),
)
def calc_lo_er_b3lyp(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Edmiston-Ruedenberg orbital localization on occupied B3LYP orbitals."""
    del spec
    mf = _make_mf(mol, "b3lyp").run()
    occ_c = np.asarray(mf.mo_coeff, dtype=np.float64)[:, np.asarray(mf.mo_occ) > 0]
    lo = gdft.lo.ER(mol, occ_c).run()
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged and lo.converged),
        "iters": int(lo.iters),
        "nocc": int(occ_c.shape[1]),
    }


@register_calc(
    "symm_orb_pbe0",
    category="prop",
    tags=("prop", "symmetry"),
    applies=lambda m: (
        m.spin == 0 and m.natm <= 16 and "pbc" not in m.tags and "ecp" not in m.tags
    ),
    cost_rank=30,
    pyscf_fn=_pyscf_sp_oracle("pbe0"),
)
def calc_symm_orb_pbe0(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Symmetry-adapted orbital labeling and symmetrization on PBE0 orbitals."""
    del spec
    mol_s = gdft.M(
        atom=mol.atom,
        basis=mol.basis,
        charge=mol.charge,
        spin=mol.spin,
        symmetry=True,
    )
    mf = _make_mf(mol_s, "pbe0").run()
    ovlp = mol_s.intor("int1e_ovlp")
    blocks, irrep_names = gdft.symm.symm_orb(mol_s, s=ovlp)
    mo_c = np.asarray(mf.mo_coeff, dtype=np.float64)
    labels = gdft.symm.label_orb_symm(
        mol_s, irrep_names, blocks, mo_c, s=ovlp, check=False
    )
    mo_sym = gdft.symm.symmetrize_orb(mol_s, mo_c, orbsym=labels, s=ovlp, check=False)
    if not np.all(np.isfinite(mo_sym)):
        raise AssertionError("non-finite symmetrized orbitals")
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged),
        "nirrep": len(irrep_names),
        "norb_labeled": len(labels),
    }


@register_calc(
    "ad_xc_param_grad",
    category="ad",
    tags=("ad",),
    applies=lambda m: (
        m.spin == 0 and m.natm <= 6 and "pbc" not in m.tags and "ecp" not in m.tags
    ),
    cost_rank=54,
)
def calc_ad_xc_param_grad(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Reverse-mode XC parameter gradient dE/d(alpha, hyb) via xc_param_grad."""
    del spec
    c_x = -0.75 * (3.0 / np.pi) ** (1.0 / 3.0)
    p0 = np.array([0.8, 0.25], dtype=np.float64)

    def _eval_raw(
        rho: np.ndarray, sigma: Any, tau: Any, spin: int
    ) -> tuple[np.ndarray, np.ndarray]:
        del sigma, tau, spin
        r = np.maximum(np.asarray(rho, dtype=np.float64), 1e-30)
        r13 = np.power(r, 1.0 / 3.0)
        return p0[0] * c_x * r13, p0[0] * (4.0 / 3.0) * c_x * r13

    def _eval_eps_deps(
        rho: np.ndarray, params: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        r = np.maximum(np.asarray(rho, dtype=np.float64), 1e-30)
        r13 = np.power(r, 1.0 / 3.0)
        eps_val = float(params[0]) * c_x * r13
        deps = np.zeros((r.size, 2), dtype=np.float64)
        deps[:, 0] = c_x * r13
        return eps_val, deps

    mf = gdft.dft.RKS(mol)
    mf.with_df = False
    mf.grid_level = 5
    mf.conv_tol = 1e-11
    mf.define_xc_(_eval_raw, xctype="LDA", hyb=float(p0[1]), raw_sigma=True)
    mf.kernel()
    grad_p = gdft.ad.xc_param_grad(
        mf, _eval_eps_deps, p0, xctype="LDA", hyb_param_index=1
    )
    if not np.all(np.isfinite(grad_p)):
        raise AssertionError("non-finite xc_param_grad")
    return {
        "energy_ha": float(mf.e_tot),
        "converged": bool(mf.converged),
        "grad_alpha": float(grad_p[0]),
        "grad_hyb": float(grad_p[1]),
    }


@register_calc(
    "freq_pbe0",
    category="hess",
    applies=lambda m: m.natm >= 2,
    cost_rank=53,
    pyscf_fn=_pyscf_freq_oracle("pbe0"),
)
def calc_freq_pbe0(mol: gdft.Mole, spec: MoleculeSpec) -> dict[str, Any]:
    """Analytic harmonic frequencies at PBE0."""
    del spec
    mf = _make_mf(mol, "pbe0").run()
    h = mf.Hessian()
    h.kernel()
    return _freq_metrics(h)
