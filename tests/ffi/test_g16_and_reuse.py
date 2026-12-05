"""Tests for the validated gdft.g16 C/Python interface, zero-waste PES scan reuse, and purged legacy shims."""

from __future__ import annotations

import json
import pathlib as P
import pickle
import sys

import numpy as np
import pytest

sys.path.insert(0, str(P.Path(__file__).resolve().parents[2] / "ffi" / "python"))

import gdft
from gdft import GDFTValidationError, g16, gto, scf


def test_legacy_shims_purged() -> None:
    assert not hasattr(gdft, "run_raw")
    assert not hasattr(gdft, "eval_gjf_mem")
    assert hasattr(gdft, "g16")


def test_g16_parse_run_and_to_mol() -> None:
    gjf = "#P HF/STO-3G SP\n\nh2 test\n\n0 1\nH 0.0 0.0 0.0\nH 0.0 0.0 0.74\n\n"
    job = g16.parse(gjf)
    assert job.natm == 2
    assert job.charge == 0
    assert job.mult == 1

    res = g16.run(gjf)
    assert "Normal termination" in res.log

    mol = g16.to_mol(gjf)
    assert mol.natm == 2
    e_py = scf.RHF(mol, nthreads=2).kernel()
    assert abs(e_py - (-1.1167593)) < 1e-4


def test_g16_rejects_malformed_input() -> None:
    with pytest.raises(GDFTValidationError):
        g16.parse("")
    with pytest.raises(GDFTValidationError):
        g16.parse("#P BOGUS_METHOD/STO-3G\n\nbad\n\n0 1\nH 0 0 0\n\n")
    with pytest.raises(GDFTValidationError):
        g16.run("#P HF/STO-3G\n\noverlap\n\n0 1\nH 0 0 0\nH 0 0 0.001\n\n")


def test_custom_scan_zero_waste_wfn_reuse() -> None:
    """Custom bottom-up PES scan reusing converged wavefunction checkpoints across points."""
    distances_ang = [0.74, 0.76, 0.78, 0.80]
    prev_mf = None
    energies = []
    warm_iters = []
    for r in distances_ang:
        mol = gto.M(atom=f"H 0 0 0; H 0 0 {r}", basis="def2-svp")
        mf = scf.RHF(mol, nthreads=2)
        e = mf.kernel(guess=prev_mf)
        assert mf.converged
        energies.append(e)
        warm_iters.append(mf.iters)
        prev_mf = mf

    # Cold reference at final point must match energy to machine precision and take >= warm iterations
    mol_last = gto.M(atom=f"H 0 0 0; H 0 0 {distances_ang[-1]}", basis="def2-svp")
    mf_cold = scf.RHF(mol_last, nthreads=2).run()
    assert abs(energies[-1] - mf_cold.e_tot) < 1e-8
    assert warm_iters[-1] <= mf_cold.iters
    assert np.all(np.isfinite(energies))


def test_g16_structured_configure_copy_and_from_mol() -> None:
    """Parse into a mutable G16Job, edit structured options, clone, validate, and run."""
    gjf = "#P HF/STO-3G SP\n\nh2 structured\n\n0 1\nH 0.0 0.0 0.0\nH 0.0 0.0 0.74\n\n"
    job = g16.parse(gjf)
    assert job.method == "HF"
    assert job.basis.upper() == "STO-3G"
    assert not job.freq

    # Mutate structured options and clone with overrides
    job.configure(method="B3LYP", basis="def2-svp", freq=True, nproc=2)
    assert job.freq is True
    assert "Freq" in job.to_gjf()
    assert "%NProcShared=2" in job.to_gjf()

    res = job.validate().run()
    assert res.converged is True
    assert res.e_tot is not None and np.isfinite(res.e_tot)
    assert res.frequencies.size == 1 and res.frequencies[0] > 3000.0

    # Construct directly from gdft.gto.Mole and clone with solvation
    mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g")
    j_mol = g16.G16Job.from_mol(mol, method="HF", nproc=2)
    j_solv = j_mol.copy(solvent="water", scrf="iefpcm")
    r_gas = j_mol.run()
    r_solv = g16.run(j_solv)
    assert r_gas.converged and r_solv.converged
    assert r_gas.e_tot is not None and r_solv.e_tot is not None
    assert "SCRF=(IEFPCM,Solvent=water)" in j_solv.to_gjf()

    # Unknown configuration key fails loud
    with pytest.raises(GDFTValidationError):
        job.configure(not_a_real_option=123)


def test_serialization_json_and_pickle() -> None:
    """Verify Mole, SCF, WorkflowResult, G16Job, and G16Result are fully JSON- and pickle-serializable."""
    mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g")
    mol_rt = gto.Mole.from_json(mol.to_json())
    assert mol_rt.natm == mol.natm
    assert np.allclose(mol_rt.atom_coords(unit="Bohr"), mol.atom_coords(unit="Bohr"))
    assert pickle.loads(pickle.dumps(mol)).natm == mol.natm

    mf = scf.RHF(mol, nthreads=2).run()
    mf_data = json.loads(mf.to_json())
    assert mf_data["converged"] is True
    assert abs(mf_data["e_tot"] - mf.e_tot) < 1e-12
    mf_unpickled = pickle.loads(pickle.dumps(mf))
    assert abs(mf_unpickled.e_tot - mf.e_tot) < 1e-12

    wf_res = gdft.workflow.opt_freq(mol, scf.RHF(mol, nthreads=2))
    wf_data = json.loads(wf_res.to_json())
    assert wf_data["order"] == ["opt", "freq"]
    assert pickle.loads(pickle.dumps(wf_res)).order == ["opt", "freq"]

    job = g16.G16Job.from_mol(mol, method="HF", freq=True, nproc=2)
    job_rt = g16.G16Job.from_json(job.to_json())
    assert job_rt.freq is True and job_rt.method == "HF"
    res = job_rt.run()
    res_rt = g16.G16Result.from_json(res.to_json())
    assert res_rt.converged is True
    assert res_rt.e_tot == pytest.approx(res.e_tot)
    assert np.allclose(res_rt.frequencies, res.frequencies)
    assert pickle.loads(pickle.dumps(res)).converged is True
