"""In-memory adversarial generalization stress tests with live PySCF oracle parity."""

from __future__ import annotations

from collections import Counter

import gdft
import numpy as np
import pytest

from tests.matrix import MOLECULES, get_molecule

pyscf = pytest.importorskip("pyscf")
from pyscf import dft as pdft
from pyscf import gto as pgto
from pyscf import scf as pscf

_GEN_STRESS_NAMES = (
    "cr_co5_c1",
    "fe_h2o5_oh_hs_c1",
    "fe_cn5_nh3_ls_c1",
    "cu_h2o4_2p_c1",
    "ir_co3_cl_ecp_c1",
    "os_co4_h2_ecp_c1",
    "c2h3f_twisted_c1",
    "p_xylylene_f_c1",
    "n2h2_stretched_c1",
    "acetate_an_c1",
    "alanine_zwit_c1",
    "formate_h2o_an_c1",
    "bf2_diket_nh2_no2_0_c1",
    "bf2_diket_ome_cn_45_c1",
    "bf2_diket_h_no2_90_c1",
    "bf2_diket_nh2_cn_45_c1",
    "bf2_diket_ome_h_90_c1",
)


def _matched_auxbasis(basis: str) -> str:
    return "aug-cc-pvtz-jkfit" if basis == "aug-cc-pvdz" else "def2-universal-jkfit"


def _formula(atoms: str) -> str:
    counts = Counter(ln.split()[0] for ln in atoms.strip().splitlines() if ln.strip())
    return "".join(
        f"{el}{counts[el] if counts[el] > 1 else ''}" for el in sorted(counts)
    )


def _build_pair(name: str) -> tuple[gdft.Mole, pgto.Mole]:
    spec = get_molecule(name)
    ecp = spec.extra.get("ecp")
    gm = gdft.M(
        atom=spec.atoms,
        basis=spec.basis,
        ecp=ecp,
        charge=spec.charge,
        spin=spec.spin,
        unit="Angstrom",
    )
    pm = pgto.M(
        atom=spec.atoms,
        basis=spec.basis,
        ecp=ecp,
        charge=spec.charge,
        spin=spec.spin,
        unit="Angstrom",
        verbose=0,
    )
    return gm, pm


def test_gen_stress_registry_geometry() -> None:
    """Verify all gen_stress entries are C1 asymmetric, clash-free, and formula-unique."""
    all_formulas = Counter(_formula(m.atoms) for m in MOLECULES)
    ops = (
        np.diag([-1.0, -1.0, -1.0]),
        np.diag([1.0, 1.0, -1.0]),
        np.diag([1.0, -1.0, 1.0]),
        np.diag([-1.0, 1.0, 1.0]),
        np.diag([-1.0, -1.0, 1.0]),
        np.diag([-1.0, 1.0, -1.0]),
        np.diag([1.0, -1.0, -1.0]),
    )
    for name in _GEN_STRESS_NAMES:
        spec = get_molecule(name)
        assert "gen_stress" in spec.tags
        assert spec.basis == spec.basis.lower()
        assert all_formulas[_formula(spec.atoms)] == 1, f"duplicate formula: {name}"
        lines = [ln.strip() for ln in spec.atoms.strip().splitlines() if ln.strip()]
        elems = [ln.split()[0] for ln in lines]
        coords = np.array(
            [[float(x) for x in ln.split()[1:4]] for ln in lines], dtype=np.float64
        )
        diff = coords[:, None, :] - coords[None, :, :]
        dist = np.sqrt(np.sum(diff * diff, axis=-1))
        np.fill_diagonal(dist, np.inf)
        assert float(np.min(dist)) >= 0.90, f"{name} clash detected"

        cen = coords - coords.mean(axis=0)
        min_sym = min(
            max(
                min(
                    float(np.linalg.norm((cen @ op.T)[i] - cen[j]))
                    for j, e2 in enumerate(elems)
                    if e2 == e1
                )
                for i, e1 in enumerate(elems)
            )
            for op in ops
        )
        assert min_sym >= 0.15, f"{name} not strictly C1 asymmetric: {min_sym:.3f} A"


def _run_stable_pyscf_df_rhf(
    pm: pgto.Mole, auxbasis: str, conv_tol: float = 1e-10
) -> pscf.hf.RHF:
    """Run PySCF DF-RHF and follow internal instabilities off higher-energy saddle points."""
    pmf = pscf.RHF(pm).density_fit(auxbasis=auxbasis)
    pmf.conv_tol = conv_tol
    pmf.run()
    for _ in range(3):
        mo_i, _, stable_i, _ = pmf.stability(
            internal=True, external=False, return_status=True
        )
        if stable_i:
            break
        pmf.kernel(dm0=pmf.make_rdm1(mo_i, pmf.mo_occ))
    return pmf


@pytest.mark.parametrize(
    "name",
    (
        "cr_co5_c1",
        "ir_co3_cl_ecp_c1",
        "os_co4_h2_ecp_c1",
        "c2h3f_twisted_c1",
        "n2h2_stretched_c1",
        "acetate_an_c1",
        "formate_h2o_an_c1",
    ),
)
def test_gen_stress_df_hf_pyscf_parity(name: str) -> None:
    """Verify 100% convergence and < 1e-6 Ha DF-HF agreement against live PySCF."""
    gm, pm = _build_pair(name)
    gmf = gdft.scf.RHF(gm)
    gmf.conv_tol = 1e-10
    gmf.run()

    pmf = _run_stable_pyscf_df_rhf(pm, _matched_auxbasis(gm.basis), conv_tol=1e-10)

    assert gmf.converged, f"gdft DF-HF failed to converge on {name}"
    assert pmf.converged, f"PySCF DF-HF failed to converge on {name}"
    assert abs(float(gmf.e_tot) - float(pmf.e_tot)) < 1e-6


@pytest.mark.parametrize(
    "name",
    (
        "ir_co3_cl_ecp_c1",
        "c2h3f_twisted_c1",
        "n2h2_stretched_c1",
        "acetate_an_c1",
    ),
)
def test_gen_stress_grad_pyscf_parity(name: str) -> None:
    """Verify < 1e-5 Ha/bohr analytic DF-HF gradient agreement against live PySCF."""
    gm, pm = _build_pair(name)
    gmf = gdft.scf.RHF(gm)
    gmf.conv_tol = 1e-10
    gmf.run()
    g_grad = np.asarray(gmf.nuc_grad_method().kernel(), dtype=np.float64)

    pmf = _run_stable_pyscf_df_rhf(pm, _matched_auxbasis(gm.basis), conv_tol=1e-10)
    p_grad = np.asarray(pmf.nuc_grad_method().kernel(), dtype=np.float64)

    assert gmf.converged and pmf.converged
    assert abs(float(gmf.e_tot) - float(pmf.e_tot)) < 1e-6
    assert float(np.max(np.abs(g_grad - p_grad))) < 1e-5


@pytest.mark.parametrize(
    ("name", "check_pyscf"),
    (
        ("cu_h2o4_2p_c1", True),
        ("fe_h2o5_oh_hs_c1", True),
        ("fe_cn5_nh3_ls_c1", False),
    ),
)
def test_gen_stress_open_shell_tm_dft(name: str, check_pyscf: bool) -> None:
    """Verify open-shell 3d transition-metal UKS B3LYP convergence and oracle parity."""
    gm, pm = _build_pair(name)
    gmf = gdft.dft.UKS(gm, xc="b3lyp").run()
    assert gmf.converged, f"gdft UKS B3LYP failed on {name}"
    assert np.isfinite(float(gmf.e_tot))

    if check_pyscf:
        pmf = (
            pdft.UKS(pm, xc="b3lyp").density_fit(auxbasis="def2-universal-jkfit").run()
        )
        assert pmf.converged
        assert abs(float(gmf.e_tot) - float(pmf.e_tot)) < 1e-4


@pytest.mark.parametrize(
    "name",
    ("acetate_an_c1", "alanine_zwit_c1", "formate_h2o_an_c1"),
)
def test_gen_stress_diffuse_solvation(name: str) -> None:
    """Verify diffuse-basis anion and zwitterion convergence in gas, CPCM, and SMD."""
    spec = get_molecule(name)
    gm = gdft.M(
        atom=spec.atoms,
        basis=spec.basis,
        charge=spec.charge,
        spin=spec.spin,
        unit="Angstrom",
    )
    mf_gas = gdft.dft.RKS(gm, xc="b3lyp").run()
    mf_cpcm = gdft.solvent.PCM(
        gdft.dft.RKS(gm, xc="b3lyp"), solvent="water", method="cpcm"
    ).run()
    mf_smd = gdft.solvent.SMD(gdft.dft.RKS(gm, xc="b3lyp"), solvent="water").run()

    assert mf_gas.converged and mf_cpcm.converged and mf_smd.converged
    assert float(mf_cpcm.e_tot) < float(mf_gas.e_tot)
    assert float(mf_smd.e_tot) < float(mf_gas.e_tot)
