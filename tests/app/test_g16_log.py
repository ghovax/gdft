"""Check g16 logs with runflow, an external parser of Gaussian output, which is not a dependency of this repository.

Run as: RUNFLOW_SRC=/path/to/runflow/src uv run --no-project --with numpy --with pint python tests/g16_log.py build/g16
"""

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True  # the parser's tree stays untouched

MOL = "water\n\n0 1\nO 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692\n\n"
BENT = "water\n\n0 1\nO 0.0 0.0 0.20\nH 0.0 0.95 -0.50\nH 0.10 -0.70 -0.60\n\n"
HF_ENERGY = -75.960928765


def run_g16_step(binary, folder, name, text):
    (folder / f"{name}.gjf").write_text(text)
    done = subprocess.run(
        [binary, f"{name}.gjf"], check=False, cwd=folder, capture_output=True, text=True
    )
    return done.returncode, folder / f"{name}.log"


def main():
    source = os.environ.get("RUNFLOW_SRC")
    if not source or len(sys.argv) != 2:
        sys.exit(
            "usage: RUNFLOW_SRC=<runflow/src> python tests/g16_log.py <g16 binary>"
        )
    sys.path.insert(0, source)
    binary = str(Path(sys.argv[1]).resolve())
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        os.environ["RUNFLOW_CACHE"] = str(folder / "cache")
        os.environ["GAUSS_SCRDIR"] = tmp
        from runflow.results import read_gaussian

        common_dir = str(Path(__file__).resolve().parents[1] / "common")
        if common_dir not in sys.path:
            sys.path.insert(0, common_dir)
        from df_report import render_table

        summary_rows = []

        def parsed(name, text, ok=True, complete=None):
            code, log = run_g16_step(binary, folder, name, text)
            assert (code == 0) == ok, (name, code, log.read_text())
            result = read_gaussian(log)
            state = result["status"]["state"]
            evals = [round(e["energy"], 9) for e in result["jobs"][0]["evaluations"]][
                -2:
            ]
            summary_rows.append({"case": name, "state": state, "detail": str(evals)})
            assert state == (
                "complete" if (ok if complete is None else complete) else "failed"
            ), (name, state)
            return result["jobs"][0], log.read_text()

        job, log = parsed("sp", f"# hf/def2svp\n\n{MOL}")
        entry = job["archive"]
        assert (entry["job_type"], entry["method"], entry["basis"]) == (
            "SP",
            "RHF",
            "def2SVP",
        ), entry
        assert entry["properties"]["PG"].startswith("C02V"), entry
        assert abs(entry["properties"]["HF"] - HF_ENERGY) < 1e-6
        assert abs(job["scf_history"][0]["virial_ratio"] - 2.0) < 0.05
        assert abs(job["overlap_minimum"] - 0.0376) < 1e-3
        assert "NATURE IS PLEASED WITH SIMPLICITY." in log
        assert abs(job["evaluations"][-1]["energy"] - HF_ENERGY) < 1e-6
        assert job["geometries"][0]["atomic_numbers"] == [8, 1, 1]
        assert abs(job["geometries"][0]["vectors"][1][1] - 0.7572) < 1e-6
        assert len(job["scf_history"]) == 1

        # general basis input reads back: O has S, SP and each H one S shell, S and P sharing their exponents
        job, log = parsed("gfin", f"# hf/sto-3g gfinput gfprint\n\n{MOL}")
        shells = job["basis"]["shells"]
        assert [(s["atom"], s["shell"]) for s in shells] == [
            (1, "S"),
            (1, "SP"),
            (2, "S"),
            (3, "S"),
        ], shells
        assert all(s["complete"] for s in shells)
        assert abs(shells[0]["coefficients"][0][0] - 0.1543289673) < 1e-6
        assert abs(shells[1]["coefficients"][0][0] + 0.0999672292) < 1e-6
        assert abs(shells[1]["coefficients"][0][1] - 0.1559162750) < 1e-6
        assert log.count("AO basis set (Overlap normalization):") == 1

        job, _ = parsed("force", f"#p hf/def2svp force\n\n{MOL}")
        forces = job["forces"][-1]["vectors"]
        assert len(forces) == 3 and all(
            abs(sum(f[k] for f in forces)) < 1e-4 for k in range(3)
        )
        assert job["evaluations"][-1]["forces"] == 0

        job, log = parsed("opt", f"# opt hf/sto-3g\n\n{BENT}")
        # the parameter tables and the quadratic model of every step
        names = [row["definition"] for row in job["internal_coordinates"]]
        assert names == ["R(1,2)", "R(1,3)", "A(2,1,3)"], names
        assert log.index("Initial Parameters") < log.index("Input orientation")
        assert log.count("   Optimized Parameters   !") == 1
        steps = job["optimization_history"]
        assert all(len(step["eigenvalues"]) == 3 for step in steps), steps
        assert log.count("Predicted change in Energy=") == len(steps)
        assert (
            len(steps) > 2
            and steps[-1]["completed"]
            and len(job["forces"]) == len(steps)
        )
        assert len(steps[-1]["checks"]) == 4 and all(
            c["passed"] for c in steps[-1]["checks"]
        )
        # every geometry is printed in the input and the standard orientation
        frames = [g["frame"] for g in job["geometries"]]
        assert len(frames) == 2 * (len(steps) + 1), frames
        assert sum("standard" in f.lower() for f in frames) == len(steps) + 1, frames

        job, log = parsed("stopped", f"# opt=maxcycle=1 hf/sto-3g\n\n{BENT}", ok=False)
        assert job["optimization_history"][-1]["stopped"]
        assert "! Non-Optimized Parameters !" in log

        # As Gaussian: the energy of an unconverged SCF ends normally, anything derived from it is an error. The parser
        # counts both as failed, as it does for Gaussian's own logs.
        for name, route, ok in (
            ("loose", "hf/sto-3g", True),
            ("garbage", "hf/sto-3g force", False),
        ):
            _, log = parsed(
                name, f"# {route} scf=maxcycle=2\n\n{MOL}", ok=ok, complete=False
            )
            assert ">>>>>>>>>> Convergence criterion not met." in log
            assert ("SCF has not converged." in log) == (not ok)
        parsed("syntax", f"# hf/sto-3g foo\n\n{MOL}", ok=False)

        for name, route, total, strengths in (
            ("cis", "cis/def2svp", "CIS/TDA", (0.0228, 0.0, 0.1040)),
            ("td", "td hf/def2svp", "TD-HF/TD-DFT", (0.0236, 0.0, 0.0979)),
        ):
            job, log = parsed(name, f"# {route}\n\n{MOL}")
            states = job["excitations"]
            assert [s["state"] for s in states] == [1, 2, 3], states
            for state, expected in zip(states, strengths, strict=True):
                assert (
                    abs(state["oscillator"] - expected) < 2e-4
                    and state["spin_squared"] == 0.0
                ), state
                assert (
                    state["configurations"]
                    and state["configurations"][0]["occupied"] <= 5
                )
                assert abs(state["length"]["oscillator"] - state["oscillator"]) < 1e-4
                assert state["velocity"]["oscillator"] >= 0.0
                # Gaussian's sign convention: length and velocity moments of one state oppose each other
                assert all(
                    state["length"][k] * state["velocity"][k] <= 1e-6 for k in "xyz"
                ), state
            energy = float(
                re.search(rf"Total Energy, E\({total}\) = +(-[\d.]+)", log)[1]
            )
            assert (
                abs(
                    energy
                    - job["evaluations"][-1]["energy"]
                    - states[0]["energy"] / 27.211386245988
                )
                < 1e-5
            )
            summary_rows.append(
                {
                    "case": f"{name}:states",
                    "state": "complete",
                    "detail": str([(s["energy"], s["oscillator"]) for s in states]),
                }
            )
        # state labels of trans-diazene (C2h) obey the dipole selection rules, and every moment table is written
        diazene = "N 0 0.0 0.625\nN 0 0.0 -0.625\nH 0 0.96 0.96\nH 0 -0.96 -0.96\n"
        job, log = parsed(
            "exsym", f"# hf/def2svp td=(nstates=6)\n\nsym\n\n0 1\n{diazene}\n"
        )
        labels = re.findall(r"Singlet-(\S+) +[\d.]+ eV +[\d.]+ nm +f=([\d.]+)", log)
        assert len(labels) == 6 and {x for x, _ in labels} <= {
            "AG",
            "BG",
            "AU",
            "BU",
        }, labels
        assert all(float(f) == 0 for x, f in labels if x.endswith("G")), labels
        assert any(float(f) > 0 for x, f in labels if x.endswith("U")), labels
        for title in ("magnetic dipole", "velocity quadrupole"):
            assert f"transition {title} moments (Au):" in log
        assert log.count("Rotatory Strengths (R) in cgs") == 2
        assert [s.get("symmetry") for s in job["excitations"]][:1] in (
            [None],
            [labels[0][0]],
            [f"Singlet-{labels[0][0]}"],
        )

        # Force and Opt on an excited state: the marked state is the root, and the geometry moves on its surface
        job, log = parsed("exforce", f"# b3lyp/def2svp force td=(root=2)\n\n{MOL}")
        assert len(job["excitations"]) == 3 and len(job["forces"]) == 1
        marked = log.split("This state for optimization")[0].rsplit("Excited State", 1)[
            1
        ]
        assert marked.lstrip().startswith("2:"), marked
        job, log = parsed("exopt", f"# opt hf/sto-3g td\n\n{MOL}")
        steps = job["optimization_history"]
        assert steps[-1]["completed"] and log.count("Total Energy, E(TD-HF") == len(
            steps
        )

        # an open shell is unrestricted by default and reports its spin
        doublet = (
            "amidogen\n\n0 2\nN 0.0 0.0 0.14\nH 0.0 0.80 -0.49\nH 0.0 -0.80 -0.49\n\n"
        )
        job, log = parsed("uhf", f"#p hf/sto-3g opt\n\n{doublet}")
        entry = job["archive"]
        assert entry["method"] == "UHF", entry
        assert abs(entry["properties"]["S2"] - 0.7585) < 2e-3, entry
        assert abs(entry["properties"]["S2A"] - 0.75) < 1e-4, entry
        assert entry["properties"]["State"] == "2-B1", entry
        assert job["optimization_history"][-1]["completed"]
        for line in (
            " SCF Done:  E(UHF) =",
            "S**2 before annihilation",
            "  Beta  occ. eigenvalues -- ",
            " Mulliken charges and spin densities:",
            " The electronic state is 2-B1.",
        ):
            assert line in log, line
        summary_rows.append(
            {
                "case": "uhf_spin",
                "state": "complete",
                "detail": f"S2={entry['properties']['S2']} S2A={entry['properties']['S2A']}",
            }
        )

        # Opt Freq runs the frequencies as a second step at the optimized geometry
        code, path = run_g16_step(
            binary, folder, "freq", f"# opt freq hf/sto-3g\n\n{MOL}"
        )
        assert code == 0, path.read_text()
        result = read_gaussian(path)
        assert result["status"]["state"] == "complete", result["status"]
        # the internal step shares the linked job of the optimization, as in a log of Gaussian
        (job,) = result["jobs"]
        assert job["optimization_history"][-1]["completed"]
        waves = job["frequencies"]
        assert len(waves) == len(job["ir_intensities"]) == 3 and min(waves) > 1000.0
        thermo = job["thermochemistry"]
        assert thermo["symmetry_number"] == 2 and thermo["temperature"] == 298.15
        # half the sum of the wavenumbers, in hartree
        assert abs(thermo["zero_point"] - 0.5 * sum(waves) * 4.5563353e-6) < 2e-6
        assert thermo["gibbs"] < thermo["energy_zero_point"] < thermo["enthalpy"]
        assert next(c["component"] for c in job["thermal_components"]) == "total"
        first, last = job["archives"]
        assert (first["job_type"], last["job_type"]) == ("FOpt", "Freq"), last
        assert int(last["properties"]["NImag"]) == 0, last
        assert job["hessians"], "force constants"
        summary_rows.append(
            {
                "case": "freq",
                "state": "complete",
                "detail": f"waves={waves} zpe={thermo['zero_point']} gibbs={thermo['gibbs']}",
            }
        )

        # the continuum reads back with its solvent, and #p carries the atom and nuclear tables
        job, log = parsed(
            "pcm", f"#p b3lyp/def2svp scrf=(solvent=acetonitrile)\n\n{MOL}"
        )
        assert job["solvent"]["pcm"], job["solvent"]
        (solvent,) = job["solvent"]["parameters"]
        assert (solvent["solvent"], solvent["epsilon"]) == ("Acetonitrile", 35.688)
        assert abs(solvent["epsilon_infinity"] - 1.806874) < 1e-6
        assert job["atom_count"] == 3 and job["exact_exchange"] == 0.2
        assert [round(m, 4) for m in job["atomic_masses"]] == [15.9949, 1.0078, 1.0078]
        job, log = parsed("water", f"# hf/sto-3g scrf force\n\n{MOL}")
        assert (
            abs(job["solvent"]["parameters"][0]["epsilon_infinity"] - 1.777849) < 1e-6
        )
        # Gaussian 16 gives -74.967398 with its own cavity; density fitting accounts for 8e-5
        assert abs(job["evaluations"][-1]["energy"] + 74.967475) < 2e-5
        assert len(job["forces"]) == 1 and job["exact_exchange"] == 1.0

        # Cartesian d, general basis, effective core potentials and restarts parse completely
        job, _ = parsed("d6", f"# hf/6-31g(d,p)\n\n{MOL}")
        assert job["basis_count"] == 25 and job["archive"]["basis"] == "6-31G(d,p)"
        shells = "O 0\nSTO-3G\n****\nH 0\nSTO-3G\n****\n\n"
        job, _ = parsed("gen", f"# hf/gen\n\n{MOL}{shells}")
        assert job["basis_count"] == 7 and job["archive"]["basis"] == "Gen"
        ecp = "Br H 0\nSTO-3G\n****\n\nBr 0\nX 0 28\nl\n1\n2 1.0 0.0\n\n"
        hbr = "hbr\n\n0 1\nBr 0 0 0\nH 0 0 1.4\n\n"
        job, _ = parsed("genecp", f"# hf/genecp force\n\n{hbr}{ecp}")
        assert job["electron_counts"] == [4, 4] and len(job["forces"]) == 1, job[
            "electron_counts"
        ]
        assert job["archive"]["basis"] == "GenECP"
        chk = "%chk=l.chk\n"
        code, path = run_g16_step(
            binary,
            folder,
            "link",
            f"{chk}# hf/sto-3g\n\n{MOL}--Link1--\n{chk}# hf/sto-3g geom=allcheck guess=read force\n\n",
        )
        assert code == 0, path.read_text()
        # both steps share the linked job, as in a log of Gaussian
        (job,) = read_gaussian(path)["jobs"]
        first, second = job["evaluations"][0], job["evaluations"][-1]
        assert (
            abs(first["energy"] - second["energy"]) < 2e-6 and len(job["forces"]) == 1
        )
        assert len(job["archives"]) == 2

        # ECP frequencies, 6-31G(d), CPCM, SCRF+TD, Freq=Raman, unrestricted Freq, and .fchk parsing
        core = (
            "# freq hf/gen pseudo=read\n\nhbr\n\n0 1\nBr 0 0 0\nH 0 0 1.4\n\nBr H 0\nSTO-3G\n****\n\n"
            "Br 0\nX 0 28\nl\n1\n2 1.0 0.0\n\n"
        )
        code, path = run_g16_step(binary, folder, "freqecp", core)
        log = path.read_text()
        assert code == 0 and "Frequencies --" in log, log
        job, _ = parsed("d6star", f"# hf/6-31g(d)\n\n{MOL}")
        assert job["basis_count"] == 19 and job["archive"]["basis"] == "6-31G(d)"
        job, _ = parsed("cpcm", f"# hf/sto-3g scrf=(cpcm,solvent=water)\n\n{MOL}")
        assert (
            job["solvent"]["pcm"]
            and abs(job["evaluations"][-1]["energy"] + 74.96747) < 1e-4
        )
        job, log = parsed("pcmtd", f"# b3lyp/def2svp td scrf\n\n{MOL}")
        assert len(job["excitations"]) == 3 and "Excited State   1:" in log
        job, log = parsed("raman", f"# hf/sto-3g freq=raman\n\n{MOL}")
        assert len(job["frequencies"]) == 3 and "Raman Activ --" in log
        nh2 = "nh2\n\n0 2\nN 0 0 0.1\nH 0 0.8 -0.4\nH 0 -0.8 -0.4\n\n"
        job, _ = parsed("ufreq", f"# uhf/sto-3g freq\n\n{nh2}")
        assert len(job["frequencies"]) == 3
        job, _ = parsed("smd", f"# b3lyp/def2svp scrf=smd force\n\n{MOL}")
        assert (
            len(job["forces"]) == 1
            and abs(job["evaluations"][-1]["energy"] + 76.3602) < 1e-2
        )
        job, _ = parsed(
            "smdtol", f"# hf/sto-3g scrf=(smd,solvent=toluene) force\n\n{MOL}"
        )
        assert len(job["forces"]) == 1
        hbr = "hbr\n\n0 1\nBr 0 0 0\nH 0 0 1.4\n\n"
        job, _ = parsed("sdd", f"# b3lyp/sdd force\n\n{hbr}")
        assert (
            len(job["forces"]) == 1
            and abs(job["evaluations"][-1]["energy"] + 13.9706) < 1e-3
        )
        job, _ = parsed("lanl2dz", f"# hf/lanl2dz freq\n\n{hbr}")
        assert (
            len(job["frequencies"]) == 1
            and abs(job["evaluations"][-1]["energy"] + 13.4970) < 1e-3
        )
        from runflow.checkpoints import read_fchk_records, read_gaussian_checkpoint

        fchk_bin = Path(binary).parent / "formchk"
        if fchk_bin.exists():
            run_g16_step(binary, folder, "fchkjob", f"%chk=f.chk\n# hf/sto-3g\n\n{MOL}")
            subprocess.run([str(fchk_bin), "f.chk", "f.fchk"], check=True, cwd=folder)
            recs = read_fchk_records(folder / "f.fchk")
            ckpt = read_gaussian_checkpoint(folder / "f.fchk")
            assert len(recs) > 20 and list(ckpt.numbers) == [8, 1, 1]
    print(
        render_table(summary_rows, ["case", "state", "detail"], title="G16 LOG CHECKS")
    )


import pytest as _pytest


def test_g16_log_runflow(g16_bin: str) -> None:
    if not os.environ.get("RUNFLOW_SRC"):
        _pytest.skip("RUNFLOW_SRC not set")
    old_argv = sys.argv[:]
    try:
        sys.argv = [__file__, g16_bin]
        main()
    finally:
        sys.argv = old_argv


if __name__ == "__main__":
    main()
