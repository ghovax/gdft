"""In-memory verification of g-C3N4 single-atom catalyst routes, GenECP, Fermi smearing, and frozen-atom optimization."""

from __future__ import annotations

from typing import Any, ClassVar

import gdft
import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.constraints import FixAtoms
from ase.optimize import LBFGS

from tests.matrix import CALCULATIONS, MOLECULES, build_matrix

_SAC_MOLS = (
    "gcn_ptcl_2l_c1",
    "gcn_pt_2l_c1",
    "gcn_ptcl_2l_cat_c1",
    "gcn_ptcl_1l_c1",
    "gcn_pt_1l_c1",
    "gcn_pdcl_1l_c1",
    "gcn_rucl_1l_c1",
    "gcn_aucl_1l_c1",
    "gcn_fecl_1l_c1",
    "gcn_pt_co_1l_c1",
    "gcn_pt_h2_1l_c1",
    "gcn_pt_oh_1l_c1",
    "gcn_rhcl_1l_c1",
    "gcn_ni_n4_c1",
)

_SAC_CELLS = (
    ("gcn_ptcl_2l_c1", "sp_ub3lyp_d3_fermi_genecp"),
    ("gcn_ptcl_2l_c1", "grad_ub3lyp_d3_fermi_genecp"),
    ("gcn_ptcl_2l_c1", "sp_upbe_d3bj_fermi_genecp"),
    ("gcn_pt_2l_c1", "sp_ub3lyp_d3_fermi_genecp"),
    ("gcn_pt_2l_c1", "tda_ris_ub3lyp_d3_n30_genecp"),
    ("gcn_ptcl_2l_cat_c1", "sp_b3lyp_d3_genecp"),
    ("gcn_ptcl_1l_c1", "opt_frozen_ub3lyp_d3_genecp"),
    ("gcn_ptcl_1l_c1", "smd_ub3lyp_d3_fermi_genecp"),
    ("gcn_pt_1l_c1", "tddft_ris_b3lyp_n30_genecp"),
    ("gcn_pt_1l_c1", "td_grad_b3lyp_genecp"),
    ("gcn_pdcl_1l_c1", "sp_upbe0_d3bj_genecp"),
    ("gcn_rucl_1l_c1", "sp_utpssh_d3bj_fermi_genecp"),
    ("gcn_aucl_1l_c1", "sp_b3lyp_d3_genecp"),
    ("gcn_aucl_1l_c1", "tda_ris_b3lyp_genecp"),
    ("gcn_fecl_1l_c1", "sp_ub3lyp_d3bj_fermi"),
    ("gcn_pt_co_1l_c1", "grad_b3lyp_d3_genecp"),
    ("gcn_pt_h2_1l_c1", "sp_wb97xd_genecp"),
    ("gcn_pt_oh_1l_c1", "smd_ub3lyp_d3_fermi_genecp"),
    ("gcn_rhcl_1l_c1", "sp_um06_d3_fermi_genecp"),
    ("gcn_ni_n4_c1", "sp_r2scan_d3bj_genecp"),
)


def _format_gjf_atoms(spec: Any) -> str:
    frozen = set(spec.extra.get("frozen_atoms", ()))
    out = []
    for idx, ln in enumerate(spec.atoms.strip().splitlines()):
        parts = ln.strip().split()
        flag = -1 if idx in frozen else 0
        out.append(f"{parts[0]} {flag:2d} {parts[1]} {parts[2]} {parts[3]}")
    return "\n".join(out)


def test_sac_registry_geometries_and_routing() -> None:
    """Verify all 14 SAC molecules have valid geometries, zero clashes, and exact matrix routing."""
    mol_by_name = {m.name: m for m in MOLECULES}
    for mname in _SAC_MOLS:
        assert mname in mol_by_name, f"missing SAC molecule: {mname}"
        spec = mol_by_name[mname]
        assert spec.basis == spec.basis.lower()
        lines = [
            ln.strip().split() for ln in spec.atoms.strip().splitlines() if ln.strip()
        ]
        coords = np.array([[float(x) for x in p[1:4]] for p in lines], dtype=np.float64)
        diff = coords[:, None, :] - coords[None, :, :]
        dist = np.sqrt(np.sum(diff * diff, axis=-1))
        np.fill_diagonal(dist, np.inf)
        assert float(np.min(dist)) >= 0.90, (
            f"clash in {mname}: min_d={float(np.min(dist)):.3f}"
        )
        mol = gdft.M(
            atom=spec.atoms,
            basis=spec.extra.get("basis_map", spec.basis),
            ecp=spec.extra.get("ecp"),
            charge=spec.charge,
            spin=spec.spin,
            unit="Angstrom",
        )
        assert mol.natm == spec.natm
        assert mol.nao > 0

    cells = {(c.mol.name, c.calc.name) for c in build_matrix(MOLECULES, CALCULATIONS)}
    for pair in _SAC_CELLS:
        assert pair in cells, f"missing matrix cell: {pair}"


def test_g16_parse_exact_sac_opt_route() -> None:
    """Parse exact 66-atom bilayer g-C3N4 + PtCl Gaussian opt/genECP/GD3/Fermi route in memory."""
    spec = next(m for m in MOLECULES if m.name == "gcn_ptcl_2l_c1")
    gjf = (
        "#p opt UB3LYP/genECP EmpiricalDispersion=GD3 scf=(xqc,fermi) IOp(2/15=3)\n\n"
        "gCN_PtCl_2L_doublet_open\n\n"
        "0 2\n"
        f"{_format_gjf_atoms(spec)}\n\n"
        "C N H Cl 0\n6-31g*\n****\n"
        "Pt 0\nlanl2dz\n****\n\n"
        "Pt 0\nlanl2dz\n\n"
    )
    job = gdft.g16.parse(gjf)
    assert job.opt is True
    assert job.method.lower() == "ub3lyp"
    assert job.basis.lower() == "genecp"
    assert job.dispersion.lower() == "gd3"
    assert job.scf_qc is True
    assert "2/15=3" in job.iops
    assert job.charge == 0 and job.mult == 2
    assert job.natm == 66
    assert job.basis_dict == {
        "C": "6-31g*",
        "N": "6-31g*",
        "H": "6-31g*",
        "Cl": "6-31g*",
        "Pt": "lanl2dz",
    }
    assert job.ecp_dict == {"Pt": "lanl2dz"}


def test_g16_parse_exact_sac_td_route() -> None:
    """Parse exact 65-atom bilayer g-C3N4 + bare Pt TD(NStates=30,Root=1) Density=Current route."""
    spec = next(m for m in MOLECULES if m.name == "gcn_pt_2l_c1")
    gjf = (
        "#p UB3LYP/genECP EmpiricalDispersion=GD3 scf=(xqc,fermi) "
        "IOp(2/15=3) TD(NStates=30,Root=1) Density=Current\n\n"
        "gCN_Pt_2L_singlet_td\n\n"
        "0 1\n"
        f"{_format_gjf_atoms(spec)}\n\n"
        "C N H 0\n6-31g*\n****\n"
        "Pt 0\nlanl2dz\n****\n\n"
        "Pt 0\nlanl2dz\n\n"
    )
    job = gdft.g16.parse(gjf)
    assert job.method.lower() == "ub3lyp"
    assert job.basis.lower() == "genecp"
    assert job.dispersion.lower() == "gd3"
    assert job.scf_qc is True
    assert "2/15=3" in job.iops
    assert job.nstates == 30
    assert job.td_root == 1
    assert job.charge == 0 and job.mult == 1
    assert job.natm == 65
    assert job.ecp_dict == {"Pt": "lanl2dz"}


def test_g16_run_sac_pocket_genecp_and_td() -> None:
    """Execute exact Gaussian GenECP+GD3+Fermi and TD routes in memory on a compact Pt-N2 pocket."""
    gjf_sp = (
        "#p UB3LYP/genECP EmpiricalDispersion=GD3 scf=(xqc,fermi) IOp(2/15=3)\n\n"
        "PtCl_NH3_2_pocket_doublet\n\n"
        "0 2\n"
        "N -1 -2.05 0.00 0.00\n"
        "N -1  2.05 0.00 0.00\n"
        "H -1 -2.45 0.82 0.45\n"
        "H -1 -2.45 -0.82 0.45\n"
        "H -1 -2.45 0.00 -0.92\n"
        "H -1  2.45 0.82 0.45\n"
        "H -1  2.45 -0.82 0.45\n"
        "H -1  2.45 0.00 -0.92\n"
        "Pt 0  0.00 0.00 0.00\n"
        "Cl 0  0.00 0.00 -2.30\n\n"
        "N H Cl 0\n6-31g*\n****\n"
        "Pt 0\nlanl2dz\n****\n\n"
        "Pt 0\nlanl2dz\n\n"
    )
    res_sp = gdft.g16.run(gjf_sp)
    assert res_sp.converged is True
    assert res_sp.e_tot is not None and np.isfinite(res_sp.e_tot)

    gjf_td = (
        "#p B3LYP/genECP EmpiricalDispersion=GD3 scf=(xqc,fermi) "
        "IOp(2/15=3) TD(NStates=3,Root=1) Density=Current\n\n"
        "Pt_NH3_2_pocket_td\n\n"
        "0 1\n"
        "N -1 -2.05 0.00 0.00\n"
        "N -1  2.05 0.00 0.00\n"
        "H -1 -2.45 0.82 0.45\n"
        "H -1 -2.45 -0.82 0.45\n"
        "H -1 -2.45 0.00 -0.92\n"
        "H -1  2.45 0.82 0.45\n"
        "H -1  2.45 -0.82 0.45\n"
        "H -1  2.45 0.00 -0.92\n"
        "Pt 0  0.00 0.00 0.00\n\n"
        "N H 0\n6-31g*\n****\n"
        "Pt 0\nlanl2dz\n****\n\n"
        "Pt 0\nlanl2dz\n\n"
    )
    res_td = gdft.g16.run(gjf_td)
    assert res_td.converged is True
    assert res_td.e_tot is not None and np.isfinite(res_td.e_tot)


def test_sac_frozen_atom_opt_in_memory() -> None:
    """Verify frozen support atoms stay bit-identically fixed while active PtCl relaxes in memory."""
    syms = ["N", "N", "H", "H", "H", "H", "H", "H", "Pt", "Cl"]
    pos0 = np.array(
        [
            [-2.05, 0.00, 0.00],
            [2.05, 0.00, 0.00],
            [-2.45, 0.82, 0.45],
            [-2.45, -0.82, 0.45],
            [-2.45, 0.00, -0.92],
            [2.45, 0.82, 0.45],
            [2.45, -0.82, 0.45],
            [2.45, 0.00, -0.92],
            [0.00, 0.00, 0.00],
            [0.00, 0.00, -2.35],
        ],
        dtype=np.float64,
    )
    frozen = list(range(8))
    bmap = {"N": "6-31g*", "H": "6-31g*", "Cl": "6-31g*", "Pt": "lanl2dz"}
    ecp = {"Pt": "lanl2dz"}
    ha_to_ev = gdft._units.HARTREE_EV
    ang_per_bohr = gdft._units.BOHR

    class _PocketCalc(Calculator):
        implemented_properties: ClassVar[list[str]] = ["energy", "forces"]

        def __init__(self) -> None:
            super().__init__()
            self.all_conv = True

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
            mol = gdft.M(
                atom=atom_str,
                basis=bmap,
                ecp=ecp,
                charge=0,
                spin=1,
                unit="Angstrom",
            )
            mf = gdft.dft.UKS(mol, xc="b3lyp", nthreads=2, max_cycle=200).dispersion(
                "d3"
            )
            mf.fermi = 0.005
            mf.run()
            self.all_conv = self.all_conv and bool(mf.converged)
            self.results["energy"] = float(mf.e_tot) * ha_to_ev
            if "forces" in (properties or ["energy"]):
                g_au = np.asarray(mf.nuc_grad_method().kernel(), dtype=np.float64)
                self.results["forces"] = -g_au * (ha_to_ev / ang_per_bohr)

    calc = _PocketCalc()
    atoms = Atoms(symbols=syms, positions=pos0.copy())
    atoms.set_constraint(FixAtoms(indices=frozen))
    atoms.calc = calc
    opt = LBFGS(atoms, logfile=None, trajectory=None)
    opt.run(fmax=0.05, steps=2)
    pos1 = atoms.get_positions()
    assert calc.all_conv is True
    assert float(np.max(np.abs(pos1[frozen] - pos0[frozen]))) < 1e-12
    assert float(np.max(np.linalg.norm(pos1[8:] - pos0[8:], axis=1))) > 1e-3


def test_smearing_hartree_units() -> None:
    """Verify scf.addons.smearing_ sets Hartree sigma directly (not Kelvin) and converges."""
    mol = gdft.M(
        atom="Pt 0.0 0.0 0.0; H 0.0 1.05 1.13; H 0.0 -1.05 1.13",
        basis={"Pt": "lanl2dz", "H": "6-31g*"},
        ecp={"Pt": "lanl2dz"},
        unit="Angstrom",
    )
    sigma = 0.005
    mf = gdft.scf.addons.smearing_(gdft.dft.RKS(mol, xc="pbe", nthreads=2), sigma=sigma)
    assert np.isclose(mf.fermi, sigma, rtol=0.0, atol=1e-15)
    mf.run()
    assert mf.converged is True
    assert np.isfinite(mf.e_tot)

    mf_ref = gdft.dft.RKS(mol, xc="pbe", nthreads=2)
    mf_ref.fermi = sigma
    mf_ref.run()
    assert mf_ref.converged is True
    assert np.isclose(mf.e_tot, mf_ref.e_tot, rtol=0.0, atol=1e-10)


def test_pt_solvation_cpcm_pcm_ddcosmo() -> None:
    """Verify CPCM, PCM, and ddCOSMO succeed cleanly on Pt (Z=78) complexes."""
    mol = gdft.M(
        atom="Pt 0.0 0.0 0.0; H 0.0 1.05 1.13; H 0.0 -1.05 1.13",
        basis={"Pt": "lanl2dz", "H": "6-31g*"},
        ecp={"Pt": "lanl2dz"},
        unit="Angstrom",
    )
    mf_gas = gdft.dft.RKS(mol, xc="pbe", nthreads=2).run()
    assert mf_gas.converged is True
    assert np.isfinite(mf_gas.e_tot)

    for wrapper in (gdft.solvent.CPCM, gdft.solvent.PCM, gdft.solvent.ddCOSMO):
        mf = wrapper(gdft.dft.RKS(mol, xc="pbe", nthreads=2), solvent="water").run()
        assert mf.converged is True
        assert np.isfinite(mf.e_tot)
        assert float(mf.e_tot) < float(mf_gas.e_tot)
