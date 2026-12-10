"""Density-fitted SAPT0, SAPT2+(3), and F-SAPT0 intermolecular energy decomposition.

All SAPT and F-SAPT interaction energy components are returned in atomic units (Hartree).
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import _ffi as ffi
from ._bridge import ptr_double, require_lib_gdft
from ._intor import build_df_factors, get_blas_ptr
from .errors import GDFTError, GDFTValidationError
from .gto import Mole
from .scf import RHF

_LEVEL_MAP: dict[str, int] = {
    "sapt0": ffi.GDFT_SAPT0,
    "sapt2+(3)": ffi.GDFT_SAPT2P3,
    "sapt2p3": ffi.GDFT_SAPT2P3,
}


def _core_orbitals_atom(z: int) -> int:
    """Return standard number of chemical core spatial orbitals for atomic number ``z``."""
    if z <= 2:
        return 0
    if z <= 10:
        return 1
    if z <= 18:
        return 5
    if z <= 36:
        return 9
    if z <= 54:
        return 18
    if z <= 86:
        return 27
    return 43


def _count_core_orbitals(mol: Mole) -> int:
    """Return total chemical core spatial orbitals across non-ghost atoms of ``mol``."""
    z_eff = mol.atom_charges()
    return sum(_core_orbitals_atom(int(z)) for z in z_eff if int(z) > 0)


def _atom_entries(mol: Mole, *, ghost: bool = False) -> list[tuple[str, tuple[float, float, float]]]:
    """Extract atom tuples in Bohr from ``mol``, optionally marking all centers as ghost atoms."""
    coords = mol.atom_coords(unit="Bohr")
    out: list[tuple[str, tuple[float, float, float]]] = []
    for i in range(int(mol.natm)):
        sym = mol.atom_pure_symbol(i)
        is_gh = ghost or bool(mol._ghost[i])
        label = f"Ghost-{sym}" if is_gh else sym
        xyz = (float(coords[i, 0]), float(coords[i, 1]), float(coords[i, 2]))
        out.append((label, xyz))
    return out


def _monomer_elem_spec(mol: Mole, spec: Any, field: str, *, allow_none: bool) -> dict[str, str | None]:
    """Resolve a monomer basis or ECP spec onto each unique element symbol present in mol."""
    syms = list(dict.fromkeys(mol.atom_pure_symbol(i) for i in range(int(mol.natm))))
    if spec is None or (isinstance(spec, str) and not spec.strip()):
        if not allow_none:
            raise GDFTValidationError(f"empty {field} specification on monomer", field=field)
        return {sym: None for sym in syms}
    if isinstance(spec, str):
        val = spec.strip()
        return {sym: val for sym in syms}
    if isinstance(spec, dict):
        by_low: dict[str, str | None] = {}
        dflt: str | None = None
        for k, v in spec.items():
            v_norm = None if (v is None or (isinstance(v, str) and not v.strip())) else str(v).strip()
            ks = str(k).strip().lower()
            if ks == "default":
                dflt = v_norm
            else:
                by_low[ks] = v_norm
        out: dict[str, str | None] = {}
        for sym in syms:
            val = by_low.get(sym.lower(), dflt)
            if val is None and not allow_none:
                raise GDFTValidationError(f"{field} dict has no entry for element '{sym}'", field=field)
            out[sym] = val
        return out
    raise GDFTValidationError(f"{field} must be a string or per-element dict", field=field)


def _merge_monomer_spec(mol_a: Mole, mol_b: Mole, field: str, *, allow_none: bool) -> Any:
    """Merge basis or ECP specifications from both monomers, validating conflicting elements."""
    spec_a = getattr(mol_a, field)
    spec_b = getattr(mol_b, field)
    if allow_none and not spec_a and not spec_b:
        return None
    if spec_a == spec_b:
        return spec_a
    map_a = _monomer_elem_spec(mol_a, spec_a, field, allow_none=allow_none)
    map_b = _monomer_elem_spec(mol_b, spec_b, field, allow_none=allow_none)
    merged: dict[str, str] = {}
    for sym, val in map_a.items():
        if sym in map_b and map_b[sym] != val:
            raise GDFTValidationError(
                f"conflicting {field} for element '{sym}': {val!r} vs {map_b[sym]!r}",
                field=field,
            )
        if val is not None:
            merged[sym] = val
    for sym, val in map_b.items():
        if val is not None:
            merged[sym] = val
    if not merged:
        return None if allow_none else spec_a
    return merged


def _build_dimer_mols(mol_a: Mole, mol_b: Mole) -> tuple[Mole, Mole, Mole]:
    """Construct dimer AB and ghost-padded monomer A and B Mole instances in Bohr."""
    if bool(mol_a.cart) != bool(mol_b.cart):
        raise GDFTValidationError(
            "SAPT monomers must have identical Cartesian/spherical convention (cart)",
            field="cart",
        )
    entries_a = _atom_entries(mol_a, ghost=False)
    entries_b = _atom_entries(mol_b, ghost=False)
    ghost_a = _atom_entries(mol_a, ghost=True)
    ghost_b = _atom_entries(mol_b, ghost=True)

    kw: dict[str, Any] = {
        "basis": _merge_monomer_spec(mol_a, mol_b, "basis", allow_none=False),
        "cart": mol_a.cart,
        "unit": "Bohr",
        "verbose": 0,
    }
    merged_ecp = _merge_monomer_spec(mol_a, mol_b, "ecp", allow_none=True)
    if merged_ecp:
        kw["ecp"] = merged_ecp

    mol_ab = Mole(atom=entries_a + entries_b, charge=int(mol_a.charge) + int(mol_b.charge), spin=0, **kw).build()
    mol_a_dcbs = Mole(atom=entries_a + ghost_b, charge=int(mol_a.charge), spin=0, **kw).build()
    mol_b_dcbs = Mole(atom=ghost_a + entries_b, charge=int(mol_b.charge), spin=0, **kw).build()
    return mol_ab, mol_a_dcbs, mol_b_dcbs


def _build_frag_nuc(mol_ab: Mole, atom_indices: list[int]) -> np.ndarray:
    """Compute nuclear attraction AO matrix in dimer basis for a subset of atoms."""
    keep_set = set(atom_indices)
    coords = mol_ab.atom_coords(unit="Bohr")
    charges = mol_ab.atom_charges()
    nelec_sub = 0
    entries: list[tuple[str, tuple[float, float, float]]] = []
    for i in range(int(mol_ab.natm)):
        sym = mol_ab.atom_pure_symbol(i)
        if i in keep_set:
            label = sym
            nelec_sub += int(charges[i])
        else:
            label = f"Ghost-{sym}"
        entries.append((label, (float(coords[i, 0]), float(coords[i, 1]), float(coords[i, 2]))))
    kw: dict[str, Any] = {"basis": mol_ab.basis, "cart": mol_ab.cart, "unit": "Bohr", "verbose": 0}
    if mol_ab.ecp:
        kw["ecp"] = mol_ab.ecp
    m_sub = Mole(atom=entries, charge=0, spin=nelec_sub % 2, **kw).build()
    return np.ascontiguousarray(m_sub.intor("int1e_nuc"), dtype=np.float64)


def _validate_fragments(natm: int, fragments: list[list[int]] | None, name: str) -> list[list[int]]:
    """Validate or default a fragment partition covering ``0 .. natm - 1``."""
    if fragments is None:
        return [[i] for i in range(natm)]
    if not fragments:
        raise GDFTValidationError(f"{name} must be non-empty", code=ffi.GDFT_ERR_PARAM, field=name)
    seen: set[int] = set()
    clean: list[list[int]] = []
    for grp in fragments:
        if not grp:
            raise GDFTValidationError(f"{name} contains an empty fragment", code=ffi.GDFT_ERR_PARAM, field=name)
        g_list = [int(i) for i in grp]
        for idx in g_list:
            if idx < 0 or idx >= natm:
                raise GDFTValidationError(
                    f"{name} atom index {idx} out of range [0, {natm})",
                    code=ffi.GDFT_ERR_PARAM,
                    field=name,
                )
            if idx in seen:
                raise GDFTValidationError(
                    f"{name} assigns atom {idx} to multiple fragments",
                    code=ffi.GDFT_ERR_PARAM,
                    field=name,
                )
            seen.add(idx)
        clean.append(g_list)
    if len(seen) != natm:
        raise GDFTValidationError(
            f"{name} must cover all {natm} atoms",
            code=ffi.GDFT_ERR_PARAM,
            field=name,
        )
    return clean


def _orbital_frag_weights(
    c_occ: np.ndarray,
    ovlp: np.ndarray,
    aoslice: np.ndarray,
    atom_offset: int,
    fragments: list[list[int]],
) -> np.ndarray:
    """Compute normalized Mulliken orbital-to-fragment weights ``(nocc, nfrag)`` summing to 1 per orbital."""
    nocc = c_occ.shape[1]
    nfrag = len(fragments)
    sc = ovlp @ c_occ
    pop_ao = c_occ * sc
    w = np.zeros((nocc, nfrag), dtype=np.float64)
    for fi, atoms in enumerate(fragments):
        for a_idx in atoms:
            p0 = int(aoslice[atom_offset + a_idx, 2])
            p1 = int(aoslice[atom_offset + a_idx, 3])
            w[:, fi] += np.sum(pop_ao[p0:p1, :], axis=0)
    row_sums = np.sum(w, axis=1, keepdims=True)
    safe = np.abs(row_sums) > 1e-12
    w = np.where(safe, w / np.where(safe, row_sums, 1.0), 1.0 / float(nfrag))
    return np.ascontiguousarray(w, dtype=np.float64)


def _sapt_c_types() -> tuple[Any, Any, Any, Any, Any, Any]:
    """Resolve generated ctypes structs and library handle for ``gdft_sapt_*``."""
    lib = require_lib_gdft()
    return lib, ffi.gdft_sapt_cfg, ffi.gdft_sapt_in, ffi.gdft_sapt_res, ffi.gdft_fsapt_in, ffi.gdft_fsapt_res


def _make_sapt_res(cres: Any) -> SAPTResult:
    """Convert a C ``gdft_sapt_res`` struct into a Python ``SAPTResult``."""
    return SAPTResult(
        e10_elst=float(cres.e10_elst),
        e10_exch=float(cres.e10_exch),
        e10_exch_s2=float(cres.e10_exch_s2),
        e20_ind=float(cres.e20_ind),
        e20_ind_r=float(cres.e20_ind_r),
        e20_exch_ind_r=float(cres.e20_exch_ind_r),
        delta_hf=float(cres.delta_hf),
        e20_disp=float(cres.e20_disp),
        e20_exch_disp=float(cres.e20_exch_disp),
        e12_elst_r=float(cres.e12_elst_r),
        e11_exch=float(cres.e11_exch),
        e12_exch=float(cres.e12_exch),
        e22_ind=float(cres.e22_ind),
        e22_exch_ind=float(cres.e22_exch_ind),
        e21_disp=float(cres.e21_disp),
        e22_disp=float(cres.e22_disp),
        e30_disp=float(cres.e30_disp),
        e_hf_int=float(cres.e_hf_int),
        e_elst=float(cres.e_elst),
        e_exch=float(cres.e_exch),
        e_ind=float(cres.e_ind),
        e_disp=float(cres.e_disp),
        e_tot=float(cres.e_tot),
        cphf_iters_a=int(cres.cphf_iters_a),
        cphf_iters_b=int(cres.cphf_iters_b),
    )


@dataclass(frozen=True)
class SAPTResult:
    """Intermolecular energy decomposition result from SAPT0 or SAPT2+(3) in Hartree.

    Attributes:
        e10_elst: First-order electrostatics :math:`E^{(10)}_{\\text{elst}}` (Ha).
        e10_exch: Exact non-:math:`S^2` first-order exchange :math:`E^{(10)}_{\\text{exch}}` (Ha).
        e10_exch_s2: :math:`S^2` first-order exchange :math:`E^{(10)}_{\\text{exch}}(S^2)` (Ha).
        e20_ind: Uncoupled second-order induction :math:`E^{(20)}_{\\text{ind}}` (Ha).
        e20_ind_r: Coupled CPHF second-order induction :math:`E^{(20)}_{\\text{ind},r}` (Ha).
        e20_exch_ind_r: Coupled exchange-induction :math:`E^{(20)}_{\\text{exch-ind},r}` (Ha).
        delta_hf: Higher-order HF induction residual :math:`\\delta E^{(2)}_{\\text{HF}}` (Ha).
        e20_disp: Second-order dispersion :math:`E^{(20)}_{\\text{disp}}` (Ha).
        e20_exch_disp: Second-order exchange-dispersion :math:`E^{(20)}_{\\text{exch-disp}}` (Ha).
        e12_elst_r: Relaxed MP2 electrostatics :math:`E^{(12)}_{\\text{elst},r}` (Ha).
        e11_exch: First-order intramonomer exchange :math:`E^{(11)}_{\\text{exch}}` (Ha).
        e12_exch: Second-order intramonomer exchange :math:`E^{(12)}_{\\text{exch}}` (Ha).
        e22_ind: Intramonomer correlation induction :math:`E^{(22)}_{\\text{ind}}` (Ha).
        e22_exch_ind: Intramonomer correlation exchange-induction (Ha).
        e21_disp: First-order intramonomer dispersion :math:`E^{(21)}_{\\text{disp}}` (Ha).
        e22_disp: Second-order intramonomer dispersion :math:`E^{(22)}_{\\text{disp}}` (Ha).
        e30_disp: Third-order intermolecular dispersion :math:`E^{(30)}_{\\text{disp}}` (Ha).
        e_hf_int: HF interaction energy :math:`E_{AB}^{\\text{HF}} - E_A^{\\text{HF}} - E_B^{\\text{HF}}` (Ha).
        e_elst: Total electrostatic energy (Ha).
        e_exch: Total exchange energy (Ha).
        e_ind: Total induction energy (Ha).
        e_disp: Total dispersion energy (Ha).
        e_tot: Total SAPT interaction energy (Ha).
        cphf_iters_a: CPHF Krylov iterations for monomer A.
        cphf_iters_b: CPHF Krylov iterations for monomer B.
    """

    e10_elst: float
    e10_exch: float
    e10_exch_s2: float
    e20_ind: float
    e20_ind_r: float
    e20_exch_ind_r: float
    delta_hf: float
    e20_disp: float
    e20_exch_disp: float
    e12_elst_r: float
    e11_exch: float
    e12_exch: float
    e22_ind: float
    e22_exch_ind: float
    e21_disp: float
    e22_disp: float
    e30_disp: float
    e_hf_int: float
    e_elst: float
    e_exch: float
    e_ind: float
    e_disp: float
    e_tot: float
    cphf_iters_a: int
    cphf_iters_b: int

    def to_dict(self) -> dict[str, float | int]:
        """Return all energy components and iteration counts as a plain dictionary."""
        return {
            "e10_elst": self.e10_elst,
            "e10_exch": self.e10_exch,
            "e10_exch_s2": self.e10_exch_s2,
            "e20_ind": self.e20_ind,
            "e20_ind_r": self.e20_ind_r,
            "e20_exch_ind_r": self.e20_exch_ind_r,
            "delta_hf": self.delta_hf,
            "e20_disp": self.e20_disp,
            "e20_exch_disp": self.e20_exch_disp,
            "e12_elst_r": self.e12_elst_r,
            "e11_exch": self.e11_exch,
            "e12_exch": self.e12_exch,
            "e22_ind": self.e22_ind,
            "e22_exch_ind": self.e22_exch_ind,
            "e21_disp": self.e21_disp,
            "e22_disp": self.e22_disp,
            "e30_disp": self.e30_disp,
            "e_hf_int": self.e_hf_int,
            "e_elst": self.e_elst,
            "e_exch": self.e_exch,
            "e_ind": self.e_ind,
            "e_disp": self.e_disp,
            "e_tot": self.e_tot,
            "cphf_iters_a": self.cphf_iters_a,
            "cphf_iters_b": self.cphf_iters_b,
        }


@dataclass(frozen=True)
class FSAPTResult:
    """Functional-group F-SAPT0 pairwise interaction partition in Hartree.

    Attributes:
        tot: Total SAPT0 energy decomposition matching the fragment sums.
        elst: Pairwise electrostatic matrix of shape ``(nfrag_a, nfrag_b)`` in Ha.
        exch: Pairwise exchange matrix of shape ``(nfrag_a, nfrag_b)`` in Ha.
        ind: Pairwise induction matrix of shape ``(nfrag_a, nfrag_b)`` in Ha.
        disp: Pairwise dispersion matrix of shape ``(nfrag_a, nfrag_b)`` in Ha.
        total: Pairwise total SAPT0 matrix of shape ``(nfrag_a, nfrag_b)`` in Ha.
        fragments_a: Atom index groups defining monomer A fragments.
        fragments_b: Atom index groups defining monomer B fragments.
    """

    tot: SAPTResult
    elst: np.ndarray
    exch: np.ndarray
    ind: np.ndarray
    disp: np.ndarray
    total: np.ndarray
    fragments_a: list[list[int]]
    fragments_b: list[list[int]]

    def to_dict(self) -> dict[str, Any]:
        """Serialize F-SAPT0 totals and pairwise matrices to a plain dictionary."""
        return {
            "tot": self.tot.to_dict(),
            "elst": self.elst.tolist(),
            "exch": self.exch.tolist(),
            "ind": self.ind.tolist(),
            "disp": self.disp.tolist(),
            "total": self.total.tolist(),
            "fragments_a": [list(g) for g in self.fragments_a],
            "fragments_b": [list(g) for g in self.fragments_b],
        }


class SAPT:
    """Closed-shell density-fitted SAPT0 and SAPT2+(3) energy decomposition driver.

    Args:
        mol_a: Built closed-shell ``gdft.gto.Mole`` for monomer A.
        mol_b: Built closed-shell ``gdft.gto.Mole`` for monomer B.
        basis_type: Basis convention: ``"dcbs"`` (dimer-centered, default) or ``"mcbs"`` (monomer-centered).
        level: Perturbation level: ``"sapt0"`` (default) or ``"sapt2+(3)"``.
        auxbasis: Optional auxiliary density-fitting basis name (default uses ``def2-universal-jkfit``).
        freeze_core: Freeze chemical core occupied orbitals in correlated terms (default ``True``).
        use_delta_hf: Include :math:`\\delta E^{(2)}_{\\text{HF}}` in total induction (default ``True``).
        exch_s2: Use :math:`S^2` approximation for :math:`E^{(10)}_{\\text{exch}}` and :math:`E^{(20)}_{\\text{exch-ind},r}` (default ``False``).
        cphf_tol: CPHF Krylov relative residual tolerance (default ``1e-10``).
        cphf_max_iter: Maximum CPHF Krylov iterations (default ``64``).
        cphf_subspace: Maximum CPHF Krylov subspace size (default ``32``).
        cphf_res_slop: CPHF Krylov acceptance multiplier (default ``10.0``).
        cphf_diag_flr: CPHF diagonal preconditioner floor in Ha (default ``1e-12``).
        cphf_dir_flr: CPHF Krylov direction drop cutoff (default ``1e-14``).
        cphf_rank_flr: CPHF Krylov Gram rank cutoff (default ``1e-12``).
        denom_flr: Orbital-energy denominator safety floor in Ha (default ``1e-12``).
        scf_conv_tol: RHF SCF convergence tolerance in Ha (default ``1e-10``).
        nthreads: OpenMP thread count; ``0`` uses runtime default.
    """

    def __init__(
        self,
        mol_a: Mole,
        mol_b: Mole,
        *,
        basis_type: str = "dcbs",
        level: str = "sapt0",
        auxbasis: str | None = None,
        freeze_core: bool = True,
        use_delta_hf: bool = True,
        exch_s2: bool = False,
        cphf_tol: float = 1e-10,
        cphf_max_iter: int = 64,
        cphf_subspace: int = 32,
        cphf_res_slop: float = 10.0,
        cphf_diag_flr: float = 1e-12,
        cphf_dir_flr: float = 1e-14,
        cphf_rank_flr: float = 1e-12,
        denom_flr: float = 1e-12,
        scf_conv_tol: float = 1e-10,
        nthreads: int = 0,
    ) -> None:
        if not isinstance(mol_a, Mole) or not isinstance(mol_b, Mole):
            raise GDFTValidationError("mol_a and mol_b must be gdft.gto.Mole instances", code=ffi.GDFT_ERR_NULL)
        mol_a._ensure_built()
        mol_b._ensure_built()
        if int(mol_a.spin) != 0 or int(mol_b.spin) != 0:
            raise GDFTValidationError("closed-shell SAPT requires spin=0 monomers", code=ffi.GDFT_ERR_PARAM)
        bt = basis_type.strip().lower()
        if bt not in ("dcbs", "mcbs"):
            raise GDFTValidationError(
                f"basis_type must be 'dcbs' or 'mcbs', got {basis_type!r}",
                code=ffi.GDFT_ERR_PARAM,
                field="basis_type",
            )
        lvl_key = level.strip().lower()
        if lvl_key not in _LEVEL_MAP:
            raise GDFTValidationError(
                f"level must be 'sapt0' or 'sapt2+(3)', got {level!r}",
                code=ffi.GDFT_ERR_PARAM,
                field="level",
            )
        self.mol_a = mol_a
        self.mol_b = mol_b
        self.basis_type = bt
        self.level = lvl_key
        self.auxbasis = auxbasis
        self.freeze_core = bool(freeze_core)
        self.use_delta_hf = bool(use_delta_hf)
        self.exch_s2 = bool(exch_s2)
        self.cphf_tol = float(cphf_tol)
        self.cphf_max_iter = int(cphf_max_iter)
        self.cphf_subspace = int(cphf_subspace)
        self.cphf_res_slop = float(cphf_res_slop)
        self.cphf_diag_flr = float(cphf_diag_flr)
        self.cphf_dir_flr = float(cphf_dir_flr)
        self.cphf_rank_flr = float(cphf_rank_flr)
        self.denom_flr = float(denom_flr)
        self.scf_conv_tol = float(scf_conv_tol)
        self.nthreads = int(nthreads)
        self.result: SAPTResult | None = None
        self.e_tot: float = 0.0
        self.e_elst: float = 0.0
        self.e_exch: float = 0.0
        self.e_ind: float = 0.0
        self.e_disp: float = 0.0

    def _prepare(self) -> tuple[Mole, dict[str, Any]]:
        """Run dimer and monomer RHF calculations and assemble contiguous C11 SAPT inputs."""
        mol_ab, mol_a_dcbs, mol_b_dcbs = _build_dimer_mols(self.mol_a, self.mol_b)

        def _make_rhf(m: Mole) -> RHF:
            mf = RHF(m, conv_tol=self.scf_conv_tol, nthreads=self.nthreads)
            if self.auxbasis:
                mf = mf.density_fit(auxbasis=self.auxbasis)
            return mf

        mf_ab = _make_rhf(mol_ab)
        mf_ab.kernel()
        if not mf_ab.converged:
            raise GDFTError("dimer RHF SCF failed to converge")

        nao = int(mol_ab.nao)
        if self.basis_type == "dcbs":
            mf_a = _make_rhf(mol_a_dcbs)
            mf_b = _make_rhf(mol_b_dcbs)
            mf_a.kernel()
            mf_b.kernel()
            if not mf_a.converged or not mf_b.converged:
                raise GDFTError("monomer RHF SCF failed to converge")
            ca_full = np.ascontiguousarray(mf_a.mo_coeff, dtype=np.float64)
            cb_full = np.ascontiguousarray(mf_b.mo_coeff, dtype=np.float64)
        else:
            mf_a = _make_rhf(self.mol_a)
            mf_b = _make_rhf(self.mol_b)
            mf_a.kernel()
            mf_b.kernel()
            if not mf_a.converged or not mf_b.converged:
                raise GDFTError("monomer RHF SCF failed to converge")
            nao_a = int(self.mol_a.nao)
            nao_b = int(self.mol_b.nao)
            ca_full = np.zeros((nao, mf_a.mo_coeff.shape[1]), dtype=np.float64)
            cb_full = np.zeros((nao, mf_b.mo_coeff.shape[1]), dtype=np.float64)
            ca_full[:nao_a, :] = mf_a.mo_coeff
            cb_full[nao_a : nao_a + nao_b, :] = mf_b.mo_coeff

        oa = int(np.sum(np.asarray(mf_a.mo_occ) > 0.5))
        ob = int(np.sum(np.asarray(mf_b.mo_occ) > 0.5))
        va = int(ca_full.shape[1]) - oa
        vb = int(cb_full.shape[1]) - ob

        ca_o = np.ascontiguousarray(ca_full[:, :oa], dtype=np.float64)
        ca_v = np.ascontiguousarray(ca_full[:, oa:], dtype=np.float64)
        cb_o = np.ascontiguousarray(cb_full[:, :ob], dtype=np.float64)
        cb_v = np.ascontiguousarray(cb_full[:, ob:], dtype=np.float64)
        ea_o = np.ascontiguousarray(mf_a.mo_energy[:oa], dtype=np.float64)
        ea_v = np.ascontiguousarray(mf_a.mo_energy[oa:], dtype=np.float64)
        eb_o = np.ascontiguousarray(mf_b.mo_energy[:ob], dtype=np.float64)
        eb_v = np.ascontiguousarray(mf_b.mo_energy[ob:], dtype=np.float64)

        ovlp = np.ascontiguousarray(mol_ab.intor("int1e_ovlp"), dtype=np.float64)
        va_nuc = np.ascontiguousarray(mol_a_dcbs.intor("int1e_nuc"), dtype=np.float64)
        vb_nuc = np.ascontiguousarray(mol_b_dcbs.intor("int1e_nuc"), dtype=np.float64)
        df_b = np.ascontiguousarray(build_df_factors(mol_ab, auxbasis=self.auxbasis), dtype=np.float64)

        enuc_ab = float(mol_ab.energy_nuc() - self.mol_a.energy_nuc() - self.mol_b.energy_nuc())
        t_kin = np.ascontiguousarray(mol_ab.intor("int1e_kin"), dtype=np.float64)
        h_ab = np.ascontiguousarray(t_kin + va_nuc + vb_nuc, dtype=np.float64)
        h_a = np.ascontiguousarray(t_kin + va_nuc, dtype=np.float64)
        h_b = np.ascontiguousarray(t_kin + vb_nuc, dtype=np.float64)
        oab = int(np.sum(np.asarray(mf_ab.mo_occ) > 0.5))
        cab_o = np.ascontiguousarray(mf_ab.mo_coeff[:, :oab], dtype=np.float64)
        lib = require_lib_gdft()
        bl_ptr = get_blas_ptr(mol_ab)
        rhf_e = lib.gdft_sapt_rhf_energy
        nfit = int(df_b.shape[0])
        e_ab_df = float(
            rhf_e(
                bl_ptr,
                nao,
                nfit,
                oab,
                ptr_double(cab_o),
                ptr_double(h_ab),
                ptr_double(df_b),
                float(mol_ab.energy_nuc()),
            )
        )
        e_a_df = float(
            rhf_e(
                bl_ptr,
                nao,
                nfit,
                oa,
                ptr_double(ca_o),
                ptr_double(h_a),
                ptr_double(df_b),
                float(self.mol_a.energy_nuc()),
            )
        )
        e_b_df = float(
            rhf_e(
                bl_ptr,
                nao,
                nfit,
                ob,
                ptr_double(cb_o),
                ptr_double(h_b),
                ptr_double(df_b),
                float(self.mol_b.energy_nuc()),
            )
        )
        e_hf_int = e_ab_df - e_a_df - e_b_df
        ncore_a = min(_count_core_orbitals(self.mol_a), max(oa - 1, 0))
        ncore_b = min(_count_core_orbitals(self.mol_b), max(ob - 1, 0))

        return mol_ab, {
            "nao": nao,
            "nfit": int(df_b.shape[0]),
            "oa": oa,
            "va": va,
            "ncore_a": ncore_a,
            "ob": ob,
            "vb": vb,
            "ncore_b": ncore_b,
            "ca_o": ca_o,
            "ca_v": ca_v,
            "ea_o": ea_o,
            "ea_v": ea_v,
            "cb_o": cb_o,
            "cb_v": cb_v,
            "eb_o": eb_o,
            "eb_v": eb_v,
            "ovlp": ovlp,
            "va_nuc": va_nuc,
            "vb_nuc": vb_nuc,
            "df_b": df_b,
            "enuc_ab": enuc_ab,
            "e_hf_int": e_hf_int,
        }

    def _build_c_cfg(self, lib: Any, cfg_t: Any) -> Any:
        """Populate a C ``gdft_sapt_cfg`` struct from instance settings."""
        cfg = cfg_t()
        lib.gdft_sapt_cfg_init(ctypes.byref(cfg))
        cfg.cphf_tol = self.cphf_tol
        cfg.cphf_res_slop = self.cphf_res_slop
        cfg.cphf_diag_flr = self.cphf_diag_flr
        cfg.cphf_dir_flr = self.cphf_dir_flr
        cfg.cphf_rank_flr = self.cphf_rank_flr
        cfg.denom_flr = self.denom_flr
        cfg.cphf_max_iter = self.cphf_max_iter
        cfg.cphf_subspace = self.cphf_subspace
        cfg.freeze_core = 1 if self.freeze_core else 0
        cfg.level = _LEVEL_MAP[self.level]
        cfg.use_delta_hf = 1 if self.use_delta_hf else 0
        cfg.exch_s2 = 1 if self.exch_s2 else 0
        cfg.nthreads = self.nthreads
        return cfg

    def _build_c_in(self, in_t: Any, data: dict[str, Any]) -> Any:
        """Populate a C ``gdft_sapt_in`` struct pointing into contiguous ``data`` arrays."""
        cin = in_t()
        cin.nao = data["nao"]
        cin.nfit = data["nfit"]
        cin.oa = data["oa"]
        cin.va = data["va"]
        cin.ncore_a = data["ncore_a"]
        cin.ob = data["ob"]
        cin.vb = data["vb"]
        cin.ncore_b = data["ncore_b"]
        cin.ca_o = ptr_double(data["ca_o"])
        cin.ca_v = ptr_double(data["ca_v"]) if data["va"] > 0 else None
        cin.ea_o = ptr_double(data["ea_o"])
        cin.ea_v = ptr_double(data["ea_v"]) if data["va"] > 0 else None
        cin.cb_o = ptr_double(data["cb_o"])
        cin.cb_v = ptr_double(data["cb_v"]) if data["vb"] > 0 else None
        cin.eb_o = ptr_double(data["eb_o"])
        cin.eb_v = ptr_double(data["eb_v"]) if data["vb"] > 0 else None
        cin.ovlp = ptr_double(data["ovlp"])
        cin.va_nuc = ptr_double(data["va_nuc"])
        cin.vb_nuc = ptr_double(data["vb_nuc"])
        cin.df_b = ptr_double(data["df_b"])
        cin.enuc_ab = data["enuc_ab"]
        cin.e_hf_int = data["e_hf_int"]
        return cin

    def kernel(self) -> SAPTResult:
        """Execute C11 SAPT0 or SAPT2+(3) and return a ``SAPTResult`` in Hartree."""
        mol_ab, data = self._prepare()
        lib, cfg_t, in_t, res_t, _, _ = _sapt_c_types()
        cfg = self._build_c_cfg(lib, cfg_t)
        cin = self._build_c_in(in_t, data)
        cres = res_t()
        bl_ptr = get_blas_ptr(mol_ab)

        rc = int(lib.gdft_sapt_run(bl_ptr, ctypes.byref(cin), ctypes.byref(cfg), ctypes.byref(cres)))
        if rc != 0:
            raise GDFTError(f"gdft_sapt_run failed with status {rc}")

        res = _make_sapt_res(cres)
        self.result = res
        self.e_tot = res.e_tot
        self.e_elst = res.e_elst
        self.e_exch = res.e_exch
        self.e_ind = res.e_ind
        self.e_disp = res.e_disp
        return res

    def run(self) -> SAPT:
        """Run ``kernel()`` and return ``self`` for PySCF-style fluent chaining."""
        self.kernel()
        return self


class FSAPT(SAPT):
    """Functional-group F-SAPT0 pairwise energy partition driver.

    Args:
        mol_a: Built closed-shell ``gdft.gto.Mole`` for monomer A.
        mol_b: Built closed-shell ``gdft.gto.Mole`` for monomer B.
        fragments_a: List of atom index lists partitioning monomer A (default: one fragment per atom).
        fragments_b: List of atom index lists partitioning monomer B (default: one fragment per atom).
        basis_type: Basis convention: ``"dcbs"`` (default) or ``"mcbs"``.
        auxbasis: Optional auxiliary density-fitting basis name.
        freeze_core: Freeze chemical core occupied orbitals in dispersion (default ``True``).
        use_delta_hf: Include :math:`\\delta E^{(2)}_{\\text{HF}}` in induction partition (default ``True``).
        cphf_tol: CPHF Krylov relative residual tolerance (default ``1e-10``).
        cphf_max_iter: Maximum CPHF Krylov iterations (default ``64``).
        cphf_subspace: Maximum CPHF Krylov subspace size (default ``32``).
        cphf_res_slop: CPHF Krylov acceptance multiplier (default ``10.0``).
        cphf_diag_flr: CPHF diagonal preconditioner floor in Ha (default ``1e-12``).
        cphf_dir_flr: CPHF Krylov direction drop cutoff (default ``1e-14``).
        cphf_rank_flr: CPHF Krylov Gram rank cutoff (default ``1e-12``).
        denom_flr: Orbital-energy denominator safety floor in Ha (default ``1e-12``).
        scf_conv_tol: RHF SCF convergence tolerance in Ha (default ``1e-10``).
        nthreads: OpenMP thread count; ``0`` uses runtime default.
    """

    def __init__(
        self,
        mol_a: Mole,
        mol_b: Mole,
        fragments_a: list[list[int]] | None = None,
        fragments_b: list[list[int]] | None = None,
        *,
        basis_type: str = "dcbs",
        auxbasis: str | None = None,
        freeze_core: bool = True,
        use_delta_hf: bool = True,
        cphf_tol: float = 1e-10,
        cphf_max_iter: int = 64,
        cphf_subspace: int = 32,
        cphf_res_slop: float = 10.0,
        cphf_diag_flr: float = 1e-12,
        cphf_dir_flr: float = 1e-14,
        cphf_rank_flr: float = 1e-12,
        denom_flr: float = 1e-12,
        scf_conv_tol: float = 1e-10,
        nthreads: int = 0,
    ) -> None:
        super().__init__(
            mol_a,
            mol_b,
            basis_type=basis_type,
            level="sapt0",
            auxbasis=auxbasis,
            freeze_core=freeze_core,
            use_delta_hf=use_delta_hf,
            exch_s2=False,
            cphf_tol=cphf_tol,
            cphf_max_iter=cphf_max_iter,
            cphf_subspace=cphf_subspace,
            cphf_res_slop=cphf_res_slop,
            cphf_diag_flr=cphf_diag_flr,
            cphf_dir_flr=cphf_dir_flr,
            cphf_rank_flr=cphf_rank_flr,
            denom_flr=denom_flr,
            scf_conv_tol=scf_conv_tol,
            nthreads=nthreads,
        )
        self.fragments_a = _validate_fragments(int(self.mol_a.natm), fragments_a, "fragments_a")
        self.fragments_b = _validate_fragments(int(self.mol_b.natm), fragments_b, "fragments_b")
        self.fsapt_result: FSAPTResult | None = None

    def kernel(self) -> FSAPTResult:
        """Execute C11 F-SAPT0 pairwise partition and return an ``FSAPTResult`` in Hartree."""
        mol_ab, data = self._prepare()
        lib, cfg_t, in_t, _, fin_t, fres_t = _sapt_c_types()
        cfg = self._build_c_cfg(lib, cfg_t)
        cin = self._build_c_in(in_t, data)

        natm_a = int(self.mol_a.natm)
        nfa = len(self.fragments_a)
        nfb = len(self.fragments_b)
        aoslice = mol_ab.aoslice_by_atom()
        wa = _orbital_frag_weights(data["ca_o"], data["ovlp"], aoslice, 0, self.fragments_a)
        wb = _orbital_frag_weights(data["cb_o"], data["ovlp"], aoslice, natm_a, self.fragments_b)

        nao = data["nao"]
        va_frag = np.empty((nfa, nao, nao), dtype=np.float64)
        vb_frag = np.empty((nfb, nao, nao), dtype=np.float64)
        for fi, grp in enumerate(self.fragments_a):
            va_frag[fi] = _build_frag_nuc(mol_ab, grp)
        for fj, grp in enumerate(self.fragments_b):
            vb_frag[fj] = _build_frag_nuc(mol_ab, [natm_a + i for i in grp])

        coords = np.asarray(mol_ab.atom_coords(unit="Bohr"), dtype=np.float64)
        charges = np.asarray(mol_ab.atom_charges(), dtype=np.float64)
        natm_b = int(mol_ab.natm) - natm_a
        coords_a, coords_b = coords[:natm_a], coords[natm_a:]
        charges_a, charges_b = charges[:natm_a], charges[natm_a:]
        dist = np.linalg.norm(coords_a[:, None, :] - coords_b[None, :, :], axis=-1)
        inv_r = np.divide(1.0, dist, out=np.zeros_like(dist), where=dist > 0.0)
        pair_enuc = (charges_a[:, None] * charges_b[None, :]) * inv_r
        ma = np.zeros((nfa, natm_a), dtype=np.float64)
        for fi, grp_a in enumerate(self.fragments_a):
            np.add.at(ma[fi], grp_a, 1.0)
        mb = np.zeros((nfb, natm_b), dtype=np.float64)
        for fj, grp_b in enumerate(self.fragments_b):
            np.add.at(mb[fj], grp_b, 1.0)
        enuc_frag = ma @ pair_enuc @ mb.T

        va_frag = np.ascontiguousarray(va_frag, dtype=np.float64)
        vb_frag = np.ascontiguousarray(vb_frag, dtype=np.float64)
        enuc_frag = np.ascontiguousarray(enuc_frag, dtype=np.float64)

        elst_m = np.empty((nfa, nfb), dtype=np.float64)
        exch_m = np.empty((nfa, nfb), dtype=np.float64)
        ind_m = np.empty((nfa, nfb), dtype=np.float64)
        disp_m = np.empty((nfa, nfb), dtype=np.float64)
        total_m = np.empty((nfa, nfb), dtype=np.float64)

        fin = fin_t()
        fin.base = ctypes.pointer(cin)
        fin.nfrag_a = nfa
        fin.nfrag_b = nfb
        fin.wa = ptr_double(wa)
        fin.wb = ptr_double(wb)
        fin.va_frag = ptr_double(va_frag)
        fin.vb_frag = ptr_double(vb_frag)
        fin.enuc_frag = ptr_double(enuc_frag)

        fres = fres_t()
        fres.elst = ptr_double(elst_m)
        fres.exch = ptr_double(exch_m)
        fres.ind = ptr_double(ind_m)
        fres.disp = ptr_double(disp_m)
        fres.total = ptr_double(total_m)

        bl_ptr = get_blas_ptr(mol_ab)
        rc = int(lib.gdft_fsapt_run(bl_ptr, ctypes.byref(fin), ctypes.byref(cfg), ctypes.byref(fres)))
        if rc != 0:
            raise GDFTError(f"gdft_fsapt_run failed with status {rc}")

        tot = _make_sapt_res(fres.tot)
        out = FSAPTResult(
            tot=tot,
            elst=elst_m,
            exch=exch_m,
            ind=ind_m,
            disp=disp_m,
            total=total_m,
            fragments_a=[list(g) for g in self.fragments_a],
            fragments_b=[list(g) for g in self.fragments_b],
        )
        self.result = tot
        self.fsapt_result = out
        self.e_tot = tot.e_tot
        self.e_elst = tot.e_elst
        self.e_exch = tot.e_exch
        self.e_ind = tot.e_ind
        self.e_disp = tot.e_disp
        return out

    def run(self) -> FSAPT:
        """Run ``kernel()`` and return ``self`` for PySCF-style fluent chaining."""
        self.kernel()
        return self


__all__ = ["FSAPT", "SAPT", "FSAPTResult", "SAPTResult"]
