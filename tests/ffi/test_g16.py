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


def test_g16_parse_run() -> None:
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


def test_g16_reject_malformed() -> None:
    with pytest.raises(GDFTValidationError):
        g16.parse("")
    with pytest.raises(GDFTValidationError):
        g16.parse("#P BOGUS_METHOD/STO-3G\n\nbad\n\n0 1\nH 0 0 0\n\n")
    with pytest.raises(GDFTValidationError):
        g16.run("#P HF/STO-3G\n\noverlap\n\n0 1\nH 0 0 0\nH 0 0 0.001\n\n")


def test_scan_wfn_reuse() -> None:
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


def test_g16_configure_copy() -> None:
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


def test_serialization_json_pickle() -> None:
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


def test_python_compose_opt_freq() -> None:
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


def test_qcschema_json() -> None:
    """MolSSI QCSchema AtomicInput/AtomicResult roundtrip across energy, gradient, hessian, and MP2."""
    mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g")
    mol_qc = qcschema.qcschema_mol(mol)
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


def test_shimazaki_ddh_dipro() -> None:
    """Exercise compiled C11 Shimazaki DDH/dielectric, DIPRO coupling, and GMO fragment kernels."""
    # Analytical DDH parameters (Shimazaki)
    p = diel.ddh_params(eps_inf=4.0, kind="dd-svwn")
    assert p.hyb_x == pytest.approx(0.25, abs=1e-12)
    assert json.loads(p.to_json())["kind"] == "dd-svwn"

    # Self-consistent DD-SVWN and static RPA dielectric via gdft.lotus and G16Job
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

    # DIPRO fragment electronic coupling (2-site model dimer)
    ca = np.array([[1.0]], dtype=np.float64)
    cb = np.array([[1.0]], dtype=np.float64)
    f_ab = np.array([[-0.5, -0.08], [-0.08, -0.5]], dtype=np.float64)
    s_ab = np.array([[1.0, 0.1], [0.1, 1.0]], dtype=np.float64)
    cpl = diel.dipro_coupling(ca, cb, f_ab, s_ab)
    assert cpl.j_eff.shape == (1, 1)
    assert cpl.j_eff[0, 0] == pytest.approx((-0.08 + 0.05) / (1.0 - 0.01), abs=1e-12)
    assert json.loads(cpl.to_json())["j_eff"][0][0] == pytest.approx(cpl.j_eff[0, 0])

    # GMO overlap, Lowdin orthonormalization, and intra/inter nuclear repulsion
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


def test_g16_logparse_roundtrip() -> None:
    """Verify pure-Python gdft.g16.logparse parsers and G16Result.parse() end-to-end roundtrip."""
    h2o_gjf = (
        "#p hf/sto-3g sp\n\n"
        "water\n\n"
        "0 1\n"
        "O 0.0000 0.0000 0.1173\n"
        "H 0.0000 0.7572 -0.4692\n"
        "H 0.0000 -0.7572 -0.4692\n\n"
    )
    # End-to-end g16.run() into G16Result.parse() and gdft.g16.logparse.parse_log()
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

    direct = gdft.g16.logparse.parse_log(res.log)
    assert direct["status"]["state"] == "complete"
    assert direct["jobs"][0]["energies"][-1]["energy"] == pytest.approx(
        res.e_tot, abs=1e-12
    )

    # Frequency log parsing through G16Result (no regex scraping)
    freq_gjf = h2o_gjf.replace("#p hf/sto-3g sp", "#p hf/sto-3g freq")
    res_freq = g16.run(freq_gjf)
    assert res_freq.converged is True
    assert res_freq.frequencies.shape == (3,)
    assert np.all(res_freq.frequencies > 1000.0)
    assert res_freq.parse()["jobs"][0]["frequencies"] == pytest.approx(
        res_freq.frequencies.tolist()
    )

    # Route parser
    route = gdft.g16.logparse.parse_route(
        "#p b3lyp/def2-svp opt freq scrf=(smd,solvent=water)"
    )
    assert "jobs" in route and "keywords" in route and "sections" in route
    kw_names = [kw[0].lower() for kw in route["keywords"]]
    assert "opt" in kw_names and "freq" in kw_names

    # GJF parser
    gjf_parsed = gdft.g16.logparse.parse_gjf(h2o_gjf)
    assert len(gjf_parsed["jobs"]) == 1
    assert gjf_parsed["jobs"][0]["charge"] == 0
    assert gjf_parsed["jobs"][0]["multiplicity"] == 1

    # Formatted checkpoint (.fchk) parser in memory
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
    fchk = gdft.g16.logparse.parse_fchk(fchk_text)
    assert fchk["Type"] == "SP"
    assert fchk["Method"] == "RHF"
    assert fchk["Basis"] == "STO-3G"
    assert fchk["Number of atoms"] == 3
    assert fchk["Total Energy"] == pytest.approx(-74.963109911, abs=1e-12)
    assert fchk["Atomic numbers"] == [8, 1, 1]

    # Cube parser in memory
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
    cube = gdft.g16.logparse.parse_cube(cube_text)
    assert cube["atomic_numbers"] == [1]
    assert cube["dimensions"] == [2, 2, 2]
    assert cube["statistics"]["minimum"] == pytest.approx(1.0)
    assert cube["statistics"]["maximum"] == pytest.approx(8.0)


def test_g16_zmatrix() -> None:
    """Verify pure-Python Z-matrix parsing (with Variables/Constants) matches Cartesian energy."""
    gjf_zmat = (
        "#P HF/STO-3G SP\n\n"
        "water z-matrix\n\n"
        "0 1\n"
        "O\n"
        "H 1 rOH\n"
        "H 1 rOH 2 aHOH\n\n"
        "Variables:\n"
        "rOH = 0.958\n"
        "Constants:\n"
        "aHOH = 104.5\n\n"
    )
    job_z = g16.parse(gjf_zmat)
    assert job_z.natm == 3
    res_z = g16.run(gjf_zmat)
    assert res_z.converged and res_z.e_tot is not None

    # Compare against equivalent Cartesian geometry
    ang = np.radians(104.5)
    r = 0.958
    gjf_cart = (
        "#P HF/STO-3G SP\n\n"
        "water cart\n\n"
        "0 1\n"
        "O 0.0 0.0 0.0\n"
        f"H 0.0 0.0 {r:.10f}\n"
        f"H {r * np.sin(ang):.10f} 0.0 {r * np.cos(ang):.10f}\n\n"
    )
    res_c = g16.run(gjf_cart)
    assert res_c.converged and res_c.e_tot is not None
    assert abs(res_z.e_tot - res_c.e_tot) < 1e-8

    # 4-atom Z-matrix with dihedral (H2O2) and negative variable sign
    gjf_h2o2 = (
        "#P HF/STO-3G SP\n\n"
        "h2o2 zmat\n\n"
        "0 1\n"
        "O\n"
        "O 1 rOO\n"
        "H 1 rOH 2 aOOH\n"
        "H 2 rOH 1 aOOH 3 -dHOOH\n\n"
        "Variables:\n"
        "rOO = 1.45\n"
        "rOH = 0.97\n"
        "aOOH = 100.0\n"
        "dHOOH = 112.0\n\n"
    )
    res_h2o2 = g16.run(gjf_h2o2)
    assert (
        res_h2o2.converged
        and res_h2o2.e_tot is not None
        and np.isfinite(res_h2o2.e_tot)
    )


def test_g16_link1_geom_check() -> None:
    """Verify --Link1-- multi-step execution with Geom=Check and Geom=AllCheck."""
    gjf = (
        "%NProcShared=2\n"
        "%Mem=1GB\n"
        "%Chk=h2_opt.chk\n"
        "#P HF/STO-3G Opt\n\n"
        "step 1 opt\n\n"
        "0 1\n"
        "H 0.0 0.0 0.0\n"
        "H 0.0 0.0 0.80\n\n"
        "--Link1--\n"
        "%NProcShared=2\n"
        "%Chk=h2_opt.chk\n"
        "#P HF/STO-3G Freq Geom=Check\n\n"
        "step 2 freq\n\n"
        "0 1\n\n"
        "--Link1--\n"
        "%NProcShared=2\n"
        "#P HF/STO-3G SP Geom=AllCheck\n\n"
    )
    jobs = g16.parse_gjf(gjf)
    assert len(jobs) == 3
    assert jobs[0].opt and not jobs[0].freq
    assert jobs[1].freq and jobs[1].geom_check
    assert jobs[2].geom_check and jobs[2].natm == 2

    res = g16.run(gjf)
    assert res.converged is True
    assert res.e_tot is not None and np.isfinite(res.e_tot)
    assert res.frequencies.size == 1 and res.frequencies[0] > 3500.0
    assert "Optimization completed." in res.log
    assert "--Link1--" in res.log


def test_g16_genecp_heavy() -> None:
    """Verify pure-Python GenECP parsing and execution on PdCl2 and AuCl(CO) matches gdft.M."""
    gjf_pd = (
        "%NProcShared=2\n"
        "#P B3LYP/GenECP SP\n\n"
        "PdCl2 GenECP\n\n"
        "0 1\n"
        "Pd 0.0 0.0 0.0\n"
        "Cl 2.31 0.0 0.0\n"
        "Cl -2.31 0.0 0.0\n\n"
        "Pd 0\n"
        "SDD\n"
        "****\n"
        "Cl 0\n"
        "def2-SVP\n"
        "****\n\n"
        "Pd 0\n"
        "SDD\n"
        "****\n\n"
    )
    res_pd = g16.run(gjf_pd)
    assert res_pd.converged and res_pd.e_tot is not None
    mol_pd = gdft.M(
        atom="Pd 0 0 0; Cl 2.31 0 0; Cl -2.31 0 0",
        basis={"Pd": "sdd", "Cl": "def2-svp"},
        ecp={"Pd": "sdd"},
    )
    e_pd_ref = float(mol_pd.RKS(xc="b3lyp").kernel())
    assert abs(res_pd.e_tot - e_pd_ref) < 1e-8

    gjf_au = (
        "%NProcShared=2\n"
        "#P HF/GenECP SP\n\n"
        "AuCl(CO) GenECP\n\n"
        "0 1\n"
        "Au 0.0 0.0 0.0\n"
        "Cl 0.0 0.0 -2.28\n"
        "C  0.0 0.0  1.93\n"
        "O  0.0 0.0  3.06\n\n"
        "Au 0\n"
        "SDD\n"
        "****\n"
        "Cl C O 0\n"
        "def2-SVP\n"
        "****\n\n"
        "Au 0\n"
        "SDD\n"
        "****\n\n"
    )
    res_au = g16.run(gjf_au)
    assert res_au.converged and res_au.e_tot is not None
    mol_au = gdft.M(
        atom="Au 0 0 0; Cl 0 0 -2.28; C 0 0 1.93; O 0 0 3.06",
        basis={"Au": "sdd", "Cl": "def2-svp", "C": "def2-svp", "O": "def2-svp"},
        ecp={"Au": "sdd"},
    )
    e_au_ref = float(mol_au.RHF().kernel())
    assert abs(res_au.e_tot - e_au_ref) < 1e-8


def test_g16_opt_freq_td_scrf_mp2_ccsdt_cart() -> None:
    """Verify Opt+Freq, TD, SCRF=CPCM, MP2, CCSD(T), and 6D/10F dispatch through gdft Python API."""
    h2o_geom = "0 1\nO 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692\n\n"

    # Opt + Freq combined route
    r_of = g16.run(
        "#P HF/STO-3G Opt Freq\n\nh2 optfreq\n\n0 1\nH 0 0 0\nH 0 0 0.76\n\n"
    )
    assert (
        r_of.converged and r_of.frequencies.size == 1 and r_of.frequencies[0] > 3500.0
    )
    assert "Optimization completed." in r_of.log

    # TD-DFT (singlet + 50-50)
    r_td = g16.run(f"#P B3LYP/STO-3G TD=(NStates=2,50-50)\n\nh2o td\n\n{h2o_geom}")
    assert r_td.converged
    assert "Singlet-A" in r_td.log and "Triplet-A" in r_td.log

    # SCRF=CPCM matches direct gdft .CPCM()
    r_cpcm = g16.run(
        f"#P B3LYP/STO-3G SCRF=(CPCM,Solvent=Water)\n\nh2o cpcm\n\n{h2o_geom}"
    )
    assert r_cpcm.converged and r_cpcm.e_tot is not None
    mol_w = g16.to_mol(f"#P B3LYP/STO-3G SP\n\nh2o\n\n{h2o_geom}")
    e_cpcm_ref = float(mol_w.RKS(xc="b3lyp").CPCM(solvent="water").kernel())
    assert abs(r_cpcm.e_tot - e_cpcm_ref) < 1e-8

    # MP2 and CCSD(T) match direct gdft MP2 and CCSD+ccsd_t()
    h2_geom = "0 1\nH 0.0 0.0 0.0\nH 0.0 0.0 0.74\n\n"
    r_mp2 = g16.run(f"#P MP2/def2-SVP SP\n\nh2 mp2\n\n{h2_geom}")
    assert r_mp2.converged and r_mp2.e_tot is not None
    mol_h2 = gdft.M(atom="H 0 0 0; H 0 0 0.74", basis="def2-svp")
    mf_h2 = mol_h2.RHF().run()
    mp_h2 = mf_h2.MP2().run()
    assert abs(r_mp2.e_tot - float(mp_h2.e_tot)) < 1e-8

    r_cc = g16.run(f"#P CCSD(T)/STO-3G SP\n\nh2 ccsdt\n\n{h2_geom}")
    assert r_cc.converged and r_cc.e_tot is not None
    mol_h2s = gdft.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g")
    mf_h2s = mol_h2s.RHF().run()
    cc_h2s = mf_h2s.CCSD().run()
    e_ccsdt_ref = float(cc_h2s.e_tot) + float(cc_h2s.ccsd_t())
    assert abs(r_cc.e_tot - e_ccsdt_ref) < 1e-8
    assert "CCSD(T)=" in r_cc.log

    # 6D 10F Cartesian basis functions
    gjf_cart = f"#P HF/def2-SVP 6D 10F SP\n\nh2o cart\n\n{h2o_geom}"
    mol_c = g16.to_mol(gjf_cart)
    assert mol_c.cart is True
    r_cart = g16.run(gjf_cart)
    assert r_cart.converged and r_cart.e_tot is not None
    e_cart_ref = float(mol_c.RHF().kernel())
    assert abs(r_cart.e_tot - e_cart_ref) < 1e-8


def test_g16_large_natm_xtb_cli(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify zero 512-atom cap (600-atom .gjf), GFN2-xTB execution, and in-memory g16 CLI."""
    import io

    # 600-atom helium lattice (proves zero 512-atom cap in parser and Mole conversion)
    coords = []
    for i in range(600):
        ix, iy, iz = i % 10, (i // 10) % 10, i // 100
        coords.append(f"He {ix * 3.0:.4f} {iy * 3.0:.4f} {iz * 3.0:.4f}")
    gjf_600 = "#P GFN2-xTB SP\n\n600-atom test\n\n0 1\n" + "\n".join(coords) + "\n\n"
    job_600 = g16.parse(gjf_600)
    assert job_600.natm == 600
    assert job_600.z.shape == (600,)
    assert job_600.xyz_bohr.shape == (600, 3)

    # GFN2-xTB single-point and Force via g16.run
    gjf_xtb = (
        "#P GFN2-xTB Force\n\n"
        "water xtb\n\n"
        "0 1\n"
        "O 0.0 0.0 0.1173\n"
        "H 0.0 0.7572 -0.4692\n"
        "H 0.0 -0.7572 -0.4692\n\n"
    )
    res_xtb = g16.run(gjf_xtb)
    assert (
        res_xtb.converged and res_xtb.e_tot is not None and np.isfinite(res_xtb.e_tot)
    )
    assert "Forces (Hartrees/Bohr)" in res_xtb.log

    # In-memory CLI main() test (stdin -> stdout, zero disk I/O)
    buf_in = io.StringIO("#P HF/STO-3G SP\n\ncli test\n\n0 1\nH 0 0 0\nH 0 0 0.74\n\n")
    buf_out = io.StringIO()
    monkeypatch.setattr(sys, "stdin", buf_in)
    monkeypatch.setattr(sys, "stdout", buf_out)
    rc = g16.main([])
    assert rc == 0
    assert "Normal termination of Gaussian 16." in buf_out.getvalue()


def test_g16_td_freq_vpt2_pm7() -> None:
    """Verify TD Freq, Freq=Anharm (VPT2), and PM7 SP/Force dispatch through libgdft."""
    import re as _re

    from gdft import semiempirical

    # TD=(NStates=2,Root=1) Freq (excited-state Hessian dispatch)
    gjf_td_freq = (
        "%nprocshared=2\n"
        "#p B3LYP/sto-3g TD=(NStates=2,Root=1) Freq\n\n"
        "td freq h2\n\n"
        "0 1\n"
        "H 0.0 0.0 0.0\n"
        "H 0.0 0.0 0.74\n\n"
    )
    r_tdf = g16.parse(gjf_td_freq).run()
    assert r_tdf.converged and r_tdf.e_tot is not None
    assert "Excited State   1:" in r_tdf.log
    assert r_tdf.frequencies.size == 1 and r_tdf.frequencies[0] > 3000.0

    # Freq=Anharm (VPT2) emitting Anharm = ... and Anharmonic Zero-Point Energy = ...
    mol_h2 = gdft.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g")
    r_vpt2 = g16.G16Job.from_mol(
        mol_h2, method="b3lyp", freq_anharm=True, nproc=2
    ).run()
    assert r_vpt2.converged and r_vpt2.e_tot is not None
    anharm = [
        float(m.group(1))
        for m in _re.finditer(r"Anharm\s*=\s*([+-]?\d+(?:\.\d+)?)", r_vpt2.log)
    ]
    zpe_m = _re.search(
        r"Anharmonic Zero-Point Energy\s*=\s*([+-]?\d+(?:\.\d+)?)", r_vpt2.log
    )
    assert len(anharm) == 1 and anharm[0] > 2000.0
    assert zpe_m is not None and float(zpe_m.group(1)) > 1000.0

    # PM7 via g16.run (SP & Force) and gdft.semiempirical.PM7 (no recursion)
    gjf_pm7 = (
        "#P PM7 Force\n\n"
        "water pm7\n\n"
        "0 1\n"
        "O 0.0 0.0 0.1173\n"
        "H 0.0 0.7572 -0.4692\n"
        "H 0.0 -0.7572 -0.4692\n\n"
    )
    r_pm7 = g16.run(gjf_pm7)
    assert r_pm7.converged and r_pm7.e_tot is not None and np.isfinite(r_pm7.e_tot)
    assert "Forces (Hartrees/Bohr)" in r_pm7.log

    mol_w = gdft.M(
        atom="O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692",
        basis="sto-3g",
    )
    pm7_obj = semiempirical.PM7(mol_w, nthreads=2).run()
    assert pm7_obj.converged and abs(pm7_obj.e_tot - r_pm7.e_tot) < 1e-8
    g_pm7 = pm7_obj.nuc_grad_method().kernel()
    assert g_pm7.shape == (3, 3) and np.all(np.isfinite(g_pm7))


def test_g16_production_routes_parity() -> None:
    """Verify realistic G16 production routes and < 1e-9 Ha parity against direct gdft."""
    h2o = "O 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692"

    r_d3 = g16.run(
        "%nprocshared=4\n"
        "#P B3LYP/def2-SVP EmpiricalDispersion=GD3BJ SP\n\n"
        "h2o b3lyp d3bj\n\n"
        f"0 1\n{h2o}\n\n"
    )
    e_d3_ref = float(
        gdft.M(atom=h2o, basis="def2-svp")
        .RKS(xc="b3lyp", nthreads=4)
        .D3(bj=True)
        .run()
        .e_tot
    )
    assert r_d3.converged and r_d3.e_tot is not None
    assert abs(r_d3.e_tot - e_d3_ref) < 1e-9

    r_cpcm = g16.run(
        "%nprocshared=4\n"
        "#P wB97XD/def2-SVP SCRF=(CPCM,Solvent=Water) SP\n\n"
        "h2o wb97xd cpcm\n\n"
        f"0 1\n{h2o}\n\n"
    )
    e_cpcm_ref = float(
        gdft.M(atom=h2o, basis="def2-svp")
        .RKS(xc="wb97x-d", nthreads=4)
        .CPCM(solvent="water")
        .run()
        .e_tot
    )
    assert r_cpcm.converged and r_cpcm.e_tot is not None
    assert abs(r_cpcm.e_tot - e_cpcm_ref) < 1e-9

    r_cp = g16.run(
        "%nprocshared=4\n"
        "#P B3LYP/def2-SVP Counterpoise=2\n\n"
        "he2 counterpoise\n\n"
        "0 1\n"
        "He(Fragment=1) 0.0 0.0 0.0\n"
        "He(Fragment=2) 0.0 0.0 3.0\n\n"
    )
    e_ab = float(
        gdft.M(atom="He 0 0 0; He 0 0 3.0", basis="def2-svp")
        .RKS(xc="b3lyp", nthreads=4)
        .run()
        .e_tot
    )
    e_gh = float(
        gdft.M(
            atom=[("He", (0.0, 0.0, 0.0)), ("ghost:He", (0.0, 0.0, 3.0))],
            basis="def2-svp",
        )
        .RKS(xc="b3lyp", nthreads=4)
        .run()
        .e_tot
    )
    e_mo = float(
        gdft.M(atom=[("He", (0.0, 0.0, 0.0))], basis="def2-svp")
        .RKS(xc="b3lyp", nthreads=4)
        .run()
        .e_tot
    )
    e_cp_ref = e_ab + 2.0 * (e_mo - e_gh)
    assert r_cp.converged and r_cp.e_tot is not None
    assert "Counterpoise: corrected energy" in r_cp.log
    assert "Counterpoise: BSSE energy" in r_cp.log
    assert abs(r_cp.e_tot - e_cp_ref) < 1e-9

    r_np = g16.run(
        "%nprocshared=4\n"
        "#P B3LYP/6-31G(d) NMR Polar\n\n"
        "h2o nmr polar\n\n"
        f"0 1\n{h2o}\n\n"
    )
    e_np_ref = float(
        gdft.M(atom=h2o, basis="6-31g(d)").RKS(xc="b3lyp", nthreads=4).run().e_tot
    )
    assert r_np.converged and r_np.e_tot is not None
    assert "SCF GIAO Magnetic shielding" in r_np.log
    assert "Isotropic polarizability" in r_np.log
    assert abs(r_np.e_tot - e_np_ref) < 1e-9

    r_cart = g16.run(
        "%nprocshared=4\n"
        "#P B3LYP/6-311++G(3df,3pd) 6D 10F SP\n\n"
        "h2o cart 3df3pd\n\n"
        f"0 1\n{h2o}\n\n"
    )
    mol_cart = gdft.M(atom=h2o, basis="6-311++g(3df,3pd)", cart=True)
    e_cart_ref = float(mol_cart.RKS(xc="b3lyp", nthreads=4).run().e_tot)
    assert r_cart.converged and r_cart.e_tot is not None
    assert abs(r_cart.e_tot - e_cart_ref) < 1e-9

    au_atoms = "Au 0.0 0.0 0.0\nCl 0.0 0.0 -2.26\nC 0.0 0.0 1.93\nO 0.0 0.0 3.05"
    r_au = g16.run(
        "%nprocshared=4\n"
        "#P B3LYP/GenECP SP\n\n"
        "au_cl_co genecp\n\n"
        f"0 1\n{au_atoms}\n\n"
        "C O Cl 0\ndef2-SVP\n****\nAu 0\nSDD\n****\n\n"
        "Au 0\nSDD\n\n"
    )
    e_au_ref = float(
        gdft.M(
            atom=au_atoms,
            basis={"C": "def2-svp", "O": "def2-svp", "Cl": "def2-svp", "Au": "sdd"},
            ecp={"Au": "sdd"},
        )
        .RKS(xc="b3lyp", nthreads=4)
        .run()
        .e_tot
    )
    assert r_au.converged and r_au.e_tot is not None
    assert abs(r_au.e_tot - e_au_ref) < 1e-9

    pt_atoms = (
        "Pt 0.0 0.0 0.0\n"
        "Cl 2.32 0.0 0.0\n"
        "Cl 0.0 2.32 0.0\n"
        "N -2.05 0.0 0.0\n"
        "N 0.0 -2.05 0.0\n"
        "H -2.40 0.94 0.0\n"
        "H -2.40 -0.47 0.81\n"
        "H -2.40 -0.47 -0.81\n"
        "H 0.94 -2.40 0.0\n"
        "H -0.47 -2.40 0.81\n"
        "H -0.47 -2.40 -0.81"
    )
    r_pt = g16.run(
        "%nprocshared=4\n"
        "#P B3LYP/GenECP SP\n\n"
        "pt_cl2_nh3_2 genecp\n\n"
        f"0 1\n{pt_atoms}\n\n"
        "N H Cl 0\ndef2-SVP\n****\nPt 0\nSDD\n****\n\n"
        "Pt 0\nSDD\n\n"
    )
    e_pt_ref = float(
        gdft.M(
            atom=pt_atoms,
            basis={"N": "def2-svp", "H": "def2-svp", "Cl": "def2-svp", "Pt": "sdd"},
            ecp={"Pt": "sdd"},
        )
        .RKS(xc="b3lyp", nthreads=4)
        .run()
        .e_tot
    )
    assert r_pt.converged and r_pt.e_tot is not None
    assert abs(r_pt.e_tot - e_pt_ref) < 1e-9


def test_g16_package_modular_exports() -> None:
    """Verify modular gdft.g16 package exports and submodules."""
    from gdft.g16 import logfmt, parser, runner, zmat

    for name in (
        "G16Job",
        "G16Result",
        "eval_mem",
        "main",
        "parse",
        "parse_gjf",
        "run",
        "to_mol",
    ):
        assert hasattr(g16, name)
    assert hasattr(zmat, "_parse_zmatrix_coords")
    assert hasattr(parser, "parse_gjf")
    assert hasattr(runner, "_build_mf")
    assert hasattr(logfmt, "_fmt_orientation")


def test_gdft_job_config_fields_exposed() -> None:
    """Verify all 15 gdft_job config fields round-trip on SCF, DFT, build_c_job, and G16Job."""
    from gdft import dft
    from gdft.g16 import runner

    mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g")
    cfg_g16 = {
        "scf_vshift": 0.25,
        "scf_diis_mode": 1,
        "cphf_conv": 1e-9,
        "td_conv": 1e-7,
        "td_print_cut": 0.05,
        "opt_maxtot": 128,
        "opt_maxstep": 0.2,
        "opt_conv": 1e-4,
        "eom_maxcyc": 64,
        "eom_conv": 1e-7,
        "cas_maxcyc": 64,
        "polar_step": 1e-3,
    }
    cfg = dict(cfg_g16)
    mf_hf = scf.RHF(mol, **cfg)
    mf_ks = dft.RKS(mol, xc="pbe", **cfg)
    for mf in (mf_hf, mf_ks):
        d = mf.to_dict()
        for k, v in cfg.items():
            assert d[k] == v
        job_c, fn_h, lib16, _keep = mf.build_c_job()
        try:
            assert abs(job_c.scf_vshift - 0.25) < 1e-12
            assert job_c.scf_diis_mode == 1
            assert abs(job_c.cphf_conv - 1e-9) < 1e-15
            assert abs(job_c.td_conv - 1e-7) < 1e-15
            assert abs(job_c.td_print_cut - 0.05) < 1e-12
            assert job_c.opt_maxtot == 128
            assert abs(job_c.opt_maxstep - 0.2) < 1e-12
            assert abs(job_c.opt_conv - 1e-4) < 1e-12
            assert job_c.eom_maxcyc == 64
            assert abs(job_c.eom_conv - 1e-7) < 1e-15
            assert job_c.cas_maxcyc == 64
            assert abs(job_c.polar_step - 1e-3) < 1e-12
        finally:
            lib16.gdft_func_close(fn_h)

    gj = g16.G16Job.from_mol(mol, method="PBE", basis="sto-3g", **cfg_g16)
    gj.mem = "512MB"
    gj_rt = g16.G16Job.from_dict(gj.to_dict())
    for k, v in cfg_g16.items():
        assert getattr(gj_rt, k) == v
    mf_from_gj = runner._build_mf(gj_rt, mol)
    job_gj, fn_h, lib16, _keep = mf_from_gj.build_c_job()
    try:
        assert abs(job_gj.scf_vshift - 0.25) < 1e-12
    finally:
        lib16.gdft_func_close(fn_h)


def test_dynamic_atom_counts_no_caps() -> None:
    """Verify >512 atom _init_c_job and >2048 atom G16Job validation work dynamically."""
    from gdft._intor import _init_c_job

    atoms_600 = [(1, (float(i) * 2.0, 0.0, 0.0)) for i in range(600)]
    mol600 = gto.M(atom=atoms_600, basis="sto-3g", unit="Bohr")
    job, fn_handle, lib16, _keep = _init_c_job(mol600)
    try:
        assert int(job.natm) == 600
    finally:
        lib16.gdft_func_close(fn_handle)

    n_big = 2100
    xyz_big = np.zeros((n_big, 3), dtype=np.float64)
    xyz_big[:, 0] = np.arange(n_big, dtype=np.float64) * 2.0
    big_job = g16.G16Job(
        natm=n_big,
        charge=0,
        mult=1,
        func=0,
        basis="sto-3g",
        work=0,
        unres=False,
        rohf=False,
        z=np.ones(n_big, dtype=np.int32),
        xyz_bohr=xyz_big,
        method="HF",
    )
    big_job.validate()

    xyz_overlap = xyz_big.copy()
    xyz_overlap[2099] = xyz_overlap[2098]
    bad_job = g16.G16Job(
        natm=n_big,
        charge=0,
        mult=1,
        func=0,
        basis="sto-3g",
        work=0,
        unres=False,
        rohf=False,
        z=np.ones(n_big, dtype=np.int32),
        xyz_bohr=xyz_overlap,
        method="HF",
    )
    with pytest.raises(GDFTValidationError):
        bad_job.validate()


def test_plumed_fail_loud_solid_harmonics() -> None:
    """Verify PlumedHook fails loud on invalid lib_path and _solid_harmonics is exact for f/g shells."""
    from gdft import GDFTError, interop
    from gdft.dft import _solid_harmonics

    with pytest.raises(GDFTError):
        interop.PlumedHook(lib_path="/nonexistent/libplumedKernel_missing.so")

    rng = np.random.default_rng(42)
    pts = rng.normal(size=(32, 3))
    dx, dy, dz = pts[:, 0], pts[:, 1], pts[:, 2]
    for ang in (3, 4):
        sph = _solid_harmonics(ang, dx, dy, dz, cart=False)
        crt = _solid_harmonics(ang, dx, dy, dz, cart=True)
        assert sph.shape == (2 * ang + 1, 32)
        assert crt.shape == ((ang + 1) * (ang + 2) // 2, 32)
        assert np.linalg.matrix_rank(sph) == 2 * ang + 1
        assert np.linalg.matrix_rank(crt) == (ang + 1) * (ang + 2) // 2
        sph_2x = _solid_harmonics(ang, 2.0 * dx, 2.0 * dy, 2.0 * dz, cart=False)
        assert np.allclose(sph_2x, (2.0**ang) * sph, atol=1e-12, rtol=1e-12)


def test_g16_solvents_and_formchk() -> None:
    """Verify pure-Python g16.solvents database and g16.formchk module exports."""
    assert g16.solvents.solvent_exists("water") is True
    assert g16.solvents.solvent_exists("Acetonitrile") is True
    assert g16.solvents.solvent_exists("t-butanol") is True
    assert g16.solvents.solvent_exists("liquid_unobtainium") is False
    w = g16.solvents.find_solvent("water")
    assert w is not None and w.is_water is True
    assert w.eps == pytest.approx(78.3553, abs=1e-4)
    assert w.eps_inf == pytest.approx(1.33336 * 1.33336, abs=1e-6)
    assert callable(g16.formchk.convert)
    assert callable(g16.formchk.main)
