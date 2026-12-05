"""Tests for structured G16Job, serialization, PES scan reuse, MolSSI QCSchema, and Shimazaki dielectric/DDH and fragment kernels."""

from __future__ import annotations

import json
import pathlib as P
import pickle
import sys

import numpy as np
import pytest

sys.path.insert(0, str(P.Path(__file__).resolve().parents[2] / "ffi" / "python"))

import gdft
from gdft import GDFTValidationError, diel, g16, gto, hessian, qcschema, scf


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

    job = g16.G16Job.from_mol(mol, method="HF", freq=True, nproc=2)
    job_rt = g16.G16Job.from_json(job.to_json())
    assert job_rt.freq is True and job_rt.method == "HF"
    res = job_rt.run()
    res_rt = g16.G16Result.from_json(res.to_json())
    assert res_rt.converged is True
    assert res_rt.e_tot == pytest.approx(res.e_tot)
    assert np.allclose(res_rt.frequencies, res.frequencies)
    assert pickle.loads(pickle.dumps(res)).converged is True


def test_plain_python_composition_opt_freq_mp2() -> None:
    """Standard PySCF-style composition without a custom workflow DSL."""
    mol = gto.M(atom="H 0 0 0; H 0 0 0.85", basis="def2-svp")
    mf = scf.RHF(mol, nthreads=2)
    mol_opt = mf.optimize(max_steps=30)
    mf_opt = scf.RHF(mol_opt, nthreads=2).run()
    h = mf_opt.Hessian().kernel()
    harm = hessian.thermo.harmonic_analysis(mol_opt, h)
    e_corr, _ = mf_opt.MP2().kernel()
    assert mf_opt.converged
    assert harm["freq_wavenumber"].size == 1 and harm["freq_wavenumber"][0] > 3500.0
    assert np.isfinite(e_corr) and e_corr < 0.0


def test_qcschema_energy_gradient_hessian_and_json() -> None:
    """MolSSI QCSchema AtomicInput/AtomicResult roundtrip across energy, gradient, hessian, and MP2."""
    mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g")
    mol_qc = qcschema.mol_to_qcschema(mol)
    assert mol_qc["schema_name"] == "qcschema_molecule"
    assert mol_qc["symbols"] == ["H", "H"]

    res_e = qcschema.compute(
        json.dumps(
            {
                "driver": "energy",
                "model": {"method": "b3lyp", "basis": "sto-3g"},
                "molecule": mol_qc,
                "keywords": {"nthreads": 2},
            }
        )
    )
    assert res_e["schema_name"] == "qcschema_output"
    assert res_e["success"] is True
    assert np.isfinite(res_e["return_result"])
    # Must be strictly JSON-serializable
    json.loads(json.dumps(res_e))

    res_g = qcschema.compute(
        {
            "driver": "gradient",
            "model": {"method": "hf", "basis": "sto-3g"},
            "molecule": mol_qc,
            "keywords": {"nthreads": 2},
        }
    )
    assert np.asarray(res_g["return_result"]).shape == (2, 3)

    res_h = qcschema.compute(
        {
            "driver": "hessian",
            "model": {"method": "hf", "basis": "sto-3g"},
            "molecule": mol_qc,
            "keywords": {"nthreads": 2},
        }
    )
    assert np.asarray(res_h["return_result"]).shape == (2, 2, 3, 3)

    res_mp2 = qcschema.compute(
        {
            "driver": "energy",
            "model": {"method": "mp2", "basis": "def2-svp"},
            "molecule": mol_qc,
            "keywords": {"nthreads": 2},
        }
    )
    assert res_mp2["properties"]["mp2_correlation_energy"] < 0.0


def test_shimazaki_ddh_dielectric_dipro_gmo() -> None:
    """Exercise compiled C11 Shimazaki DDH/dielectric, DIPRO coupling, and GMO fragment kernels."""
    # 1. Analytical DDH parameters (Shimazaki)
    p = diel.ddh_params(eps_inf=4.0, kind="dd-svwn")
    assert p.hyb_x == pytest.approx(0.25, abs=1e-12)
    assert json.loads(p.to_json())["kind"] == "dd-svwn"

    # 2. Self-consistent DD-SVWN and static RPA dielectric via gdft.lotus and G16Job
    mol = gto.M(
        atom="O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692", basis="sto-3g"
    )
    r_dd = diel.dd_dft(mol, method="DD-SVWN", nproc=2)
    assert r_dd.converged and r_dd.e_tot is not None and np.isfinite(r_dd.e_tot)

    r_diel = diel.dielectric(mol, method="B3LYP", nproc=2)
    assert r_diel.converged and r_diel.e_tot is not None
    assert json.loads(r_diel.to_json())["converged"] is True

    # Structured G16Job with Pop=Boys and custom IOp
    j_boys = g16.G16Job.from_mol(mol, method="HF", pop="Boys", nproc=2)
    assert "Pop=Boys" in j_boys.to_gjf()
    assert j_boys.run().converged is True

    # 3. DIPRO fragment electronic coupling (2-site model dimer)
    ca = np.array([[1.0]], dtype=np.float64)
    cb = np.array([[1.0]], dtype=np.float64)
    f_ab = np.array([[-0.5, -0.08], [-0.08, -0.5]], dtype=np.float64)
    s_ab = np.array([[1.0, 0.1], [0.1, 1.0]], dtype=np.float64)
    cpl = diel.dipro_coupling(ca, cb, f_ab, s_ab)
    assert cpl.j_eff.shape == (1, 1)
    assert cpl.j_eff[0, 0] == pytest.approx((-0.08 + 0.05) / (1.0 - 0.01), abs=1e-12)
    assert json.loads(cpl.to_json())["j_eff"][0][0] == pytest.approx(cpl.j_eff[0, 0])

    # 4. GMO overlap, Lowdin orthonormalization, and intra/inter nuclear repulsion
    ovlp = mol.intor("int1e_ovlp")
    mf = scf.RHF(mol, nthreads=2).run()
    c_occ = mf.mo_coeff[:, mf.mo_occ > 0]
    s_gmo = diel.gmo_overlap(c_occ, ovlp)
    assert np.allclose(s_gmo, np.eye(c_occ.shape[1]), atol=1e-10)
    c_orth = diel.gmo_orthonorm(c_occ * 1.3, ovlp, lowdin=True)
    assert np.allclose(
        diel.gmo_overlap(c_orth, ovlp), np.eye(c_occ.shape[1]), atol=1e-10
    )
    assert diel.gmo_nn_intra(mol) == pytest.approx(mol.energy_nuc(), abs=1e-10)

    h_a = gto.M(atom="H 0 0 0", basis="sto-3g", spin=1)
    h_b = gto.M(atom="H 0 0 1.0", basis="sto-3g", spin=1)
    assert diel.gmo_nn_inter(h_a, h_b) > 0.5


def test_no_bespoke_workflow_dsl() -> None:
    """Ensure the bespoke Workflow.add_* DSL is purged in favor of Python/ASE/QCSchema."""
    assert not hasattr(gdft, "workflow")


def test_pgauss_native_parsers_and_g16_roundtrip() -> None:
    """Verify compiled C11 gdft.pgauss parsers and G16Result.parse() end-to-end roundtrip."""
    h2o_gjf = (
        "#p hf/sto-3g sp\n\n"
        "water\n\n"
        "0 1\n"
        "O 0.0000 0.0000 0.1173\n"
        "H 0.0000 0.7572 -0.4692\n"
        "H 0.0000 -0.7572 -0.4692\n\n"
    )
    # 1. End-to-end g16.run() into G16Result.parse() and gdft.pgauss.parse_log()
    res = g16.run(h2o_gjf)
    assert res.converged is True
    assert res.e_tot is not None
    parsed = res.parse()
    assert parsed["status"]["state"] == "complete"
    assert len(parsed["jobs"]) == 1
    assert parsed["jobs"][0]["normal_termination"] is True
    assert parsed["jobs"][0]["energies"][-1]["energy"] == pytest.approx(
        res.e_tot, abs=1e-12
    )

    direct = gdft.pgauss.parse_log(res.log)
    assert direct["status"]["state"] == "complete"
    assert direct["jobs"][0]["energies"][-1]["energy"] == pytest.approx(
        res.e_tot, abs=1e-12
    )

    # 2. Frequency log parsing through G16Result (no regex scraping)
    freq_gjf = h2o_gjf.replace("#p hf/sto-3g sp", "#p hf/sto-3g freq")
    res_freq = g16.run(freq_gjf)
    assert res_freq.converged is True
    assert res_freq.frequencies.shape == (3,)
    assert np.all(res_freq.frequencies > 1000.0)
    assert res_freq.parse()["jobs"][0]["frequencies"] == pytest.approx(
        res_freq.frequencies.tolist()
    )

    # 3. Route parser
    route = gdft.pgauss.parse_route(
        "#p b3lyp/def2-svp opt freq scrf=(smd,solvent=water)"
    )
    assert "jobs" in route and "keywords" in route and "sections" in route
    kw_names = [kw[0].lower() for kw in route["keywords"]]
    assert "opt" in kw_names and "freq" in kw_names

    # 4. GJF parser
    gjf_parsed = gdft.pgauss.parse_gjf(h2o_gjf)
    assert len(gjf_parsed["jobs"]) == 1
    assert gjf_parsed["jobs"][0]["charge"] == 0
    assert gjf_parsed["jobs"][0]["multiplicity"] == 1

    # 5. Formatted checkpoint (.fchk) parser in memory
    fchk_text = (
        "Water HF/STO-3G\n"
        "SP        RHF                                                         STO-3G\n"
        "Number of atoms                            I                3\n"
        "Charge                                     I                0\n"
        "Multiplicity                               I                1\n"
        "Total Energy                               R    -7.496310991100000E+01\n"
        "Atomic numbers                             I   N=           3\n"
        "           8           1           1\n"
    )
    fchk = gdft.pgauss.parse_fchk(fchk_text)
    assert fchk["Type"] == "SP"
    assert fchk["Method"] == "RHF"
    assert fchk["Basis"] == "STO-3G"
    assert fchk["Number of atoms"] == 3
    assert fchk["Total Energy"] == pytest.approx(-74.963109911, abs=1e-12)
    assert fchk["Atomic numbers"] == [8, 1, 1]

    # 6. Cube parser in memory
    cube_text = (
        "test cube\n"
        "density\n"
        "    1  0.000000  0.000000  0.000000\n"
        "    2  0.500000  0.000000  0.000000\n"
        "    2  0.000000  0.500000  0.000000\n"
        "    2  0.000000  0.000000  0.500000\n"
        "    1  1.000000  0.000000  0.000000  0.000000\n"
        " 1.0 2.0 3.0 4.0 5.0 6.0\n"
        " 7.0 8.0\n"
    )
    cube = gdft.pgauss.parse_cube(cube_text)
    assert cube["atomic_numbers"] == [1]
    assert cube["dimensions"] == [2, 2, 2]
    assert cube["statistics"]["minimum"] == pytest.approx(1.0)
    assert cube["statistics"]["maximum"] == pytest.approx(8.0)
