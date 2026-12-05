"""Composable multi-step workflow parity tests (Gaussian Link1 / Opt Freq / branching DAG, in-memory)."""

from __future__ import annotations

import pathlib as P
import sys

import numpy as np

sys.path.insert(0, str(P.Path(__file__).resolve().parents[2] / "ffi" / "python"))

from gdft import _ffi as ffi
from gdft import dft, geomopt, gto, scf, workflow

H2_ATOM = "H 0 0 0; H 0 0 0.85"
H2O_ATOM = "O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587"


def test_opt_freq_workflow() -> None:
    mol = gto.M(atom=H2_ATOM, basis="sto-3g")
    res = workflow.opt_freq(mol, scf.RHF(mol, nthreads=2))
    assert res.order == ["opt", "freq"]
    assert res.steps["opt"].converged
    assert res.steps["freq"].converged
    assert res.steps["freq"].data["nimag"] == 0
    assert res.steps["freq"].data["freq_cm"][0] > 4000.0
    # Verify final_mol geometry matches standalone optimization
    mol_ref = geomopt.optimize(scf.RHF(mol, nthreads=2))
    assert np.allclose(res.final_mol.atom_coords(), mol_ref.atom_coords(), atol=1e-5)


def test_branching_opt_to_posthf_and_tddft() -> None:
    mol = gto.M(atom=H2_ATOM, basis="sto-3g")
    hf = scf.RHF(mol, nthreads=2)
    b3 = dft.RKS(mol, xc="b3lyp", nthreads=2)
    wf = (
        workflow.Workflow(mol, default_scf=hf)
        .add_opt("opt")
        .add_mp2("mp2", depends_on="opt")
        .add_cc("ccsd", kind=ffi.GDFT_CC_CCSD, depends_on="opt")
        .add_td("tda", scf=b3, tda=True, nstates=1, depends_on="opt")
    )
    wf.validate()
    res = wf.run()
    assert set(res.steps.keys()) == {"opt", "mp2", "ccsd", "tda"}
    assert res.steps["mp2"].e_tot < res.steps["opt"].e_tot
    assert res.steps["ccsd"].e_tot < res.steps["opt"].e_tot
    assert len(res.steps["tda"].data["exc_ha"]) == 1


def test_scf_stab_prop_and_scan() -> None:
    mol = gto.M(atom=H2O_ATOM, basis="sto-3g")
    hf = scf.RHF(mol, nthreads=2)
    res = (
        workflow.Workflow(mol, default_scf=hf)
        .add_scf("scf")
        .add_stab("stab", depends_on="scf")
        .add_prop("nmr", flags=ffi.GDFT_PROP_NMR, depends_on="scf")
        .run()
    )
    assert res.steps["scf"].converged
    assert res.steps["stab"].data["unstable"] == 0
    assert res.steps["nmr"].data["nmr_iso"].shape == (3,)

    # Rigid bond scan on H2
    h2 = gto.M(atom=H2_ATOM, basis="sto-3g")
    mod = geomopt.bond_scan_mod(0, 1, nsteps=2, step_bohr=0.1)
    coords, energies = geomopt.Scan(
        scf.RHF(h2, nthreads=2), [mod], relaxed=False
    ).kernel()
    assert len(coords) == 3 and len(energies) == 3
    assert np.all(np.isfinite(energies))
