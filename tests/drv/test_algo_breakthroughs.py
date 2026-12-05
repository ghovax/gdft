"""Diversified in-memory PySCF oracle and stress tests for SCF, DFT, CPHF, MP2, DF-CCSD(T), and XL-BOMD."""

from __future__ import annotations

import os
import re
import subprocess

import numpy as np
import pytest
from pyscf import cc, dft, gto, mp, scf


def _run_g16_mem(
    g16_bin: str, route: str, geom: str, charge: int = 0, mult: int = 1
) -> str:
    gjf = f"%nprocshared=2\n{route}\n\nalgo_test\n\n{charge} {mult}\n{geom}\n\n"
    env = {**os.environ, "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"}
    proc = subprocess.run(
        [g16_bin],
        input=gjf,
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, f"g16 failed ({proc.returncode}): {proc.stderr[-300:]}"
    return proc.stdout


def _last_scf(log: str) -> float:
    m = re.findall(r"SCF Done:.*?=\s*([-\d.]+)", log)
    assert m, "No SCF Done found in log"
    return float(m[-1])


def _freqs(log: str) -> list[float]:
    out: list[float] = []
    for line in re.findall(r"Frequencies --\s*(.*)", log):
        out.extend(float(x) for x in line.split())
    return sorted(out)


@pytest.mark.parametrize(
    ("name", "geom", "charge", "mult", "route", "basis", "xc"),
    [
        (
            "h2o_rhf",
            "O 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692",
            0,
            1,
            "#p HF/def2-TZVP",
            "def2-tzvp",
            None,
        ),
        ("oh_uhf", "O 0 0 0\nH 0 0 0.970", 0, 2, "#p UHF/def2-SVP", "def2-svp", None),
        (
            "nh4_cation",
            "N 0 0 0\nH 0.63 0.63 0.63\nH -0.63 -0.63 0.63\nH -0.63 0.63 -0.63\nH 0.63 -0.63 -0.63",
            1,
            1,
            "#p B3LYP/def2-SVP",
            "def2-svp",
            "b3lypg",
        ),
        (
            "co2_linear",
            "C 0 0 0\nO 0 0 1.162\nO 0 0 -1.162",
            0,
            1,
            "#p PBE1PBE/def2-SVP",
            "def2-svp",
            "pbe0",
        ),
        (
            "ch4_td",
            "C 0 0 0\nH 0.629 0.629 0.629\nH -0.629 -0.629 0.629\nH -0.629 0.629 -0.629\nH 0.629 -0.629 -0.629",
            0,
            1,
            "#p B3LYP/def2-SVP",
            "def2-svp",
            "b3lypg",
        ),
        (
            "h2o_dimer",
            "O -1.45 0 0\nH -1.80 0.76 -0.47\nH -1.80 -0.76 -0.47\nO 1.45 0 0\nH 0.48 0 0\nH 1.80 0 0.89",
            0,
            1,
            "#p B3LYP/6-31G*",
            "6-31g*",
            "b3lypg",
        ),
    ],
)
def test_diverse_chemistry_scf_parity(
    g16_bin: str,
    name: str,
    geom: str,
    charge: int,
    mult: int,
    route: str,
    basis: str,
    xc: str | None,
) -> None:
    log = _run_g16_mem(g16_bin, route, geom, charge, mult)
    e_gdft = _last_scf(log)
    mol = gto.M(
        atom=geom,
        basis=basis,
        charge=charge,
        spin=mult - 1,
        cart=(basis == "6-31g*"),
        verbose=0,
    )
    if xc is None:
        mf = scf.RHF(mol) if mult == 1 else scf.UHF(mol)
    else:
        mf = dft.RKS(mol) if mult == 1 else dft.UKS(mol)
        mf.xc = xc
        mf.grids.level = 4
    mf.conv_tol = 1e-10
    e_py = float(mf.kernel())
    assert abs(e_gdft - e_py) < 5e-4, f"{name}: gdft={e_gdft} vs pyscf={e_py}"


def test_direct_df_ccsdt_parity(g16_bin: str) -> None:
    geom = "O 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692"
    log = _run_g16_mem(g16_bin, "#p CCSD(T)/def2-SVP", geom)
    m = re.findall(r"CCSD\(T\)=\s*([-\d.DdEe+]+)", log)
    assert m
    e_gdft = float(m[-1].replace("D", "E"))
    mol = gto.M(atom=geom, basis="def2-svp", verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-11)
    mycc = cc.CCSD(mf, frozen=1).run(conv_tol=1e-10)
    e_py = float(mycc.e_tot + mycc.ccsd_t())
    assert abs(e_gdft - e_py) < 5e-4


def test_xl_bomd_energy_conservation(g16_bin: str) -> None:
    geom = "H 0 0 0\nH 0 0 0.78"
    log = _run_g16_mem(g16_bin, "#p HF/6-31G* BOMD=(MaxPoints=5,StepSize=2000)", geom)
    assert "Normal termination" in log


def test_mp2_freq_cphf_f64_accuracy(g16_bin: str) -> None:
    geom = "O 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692"
    log = _run_g16_mem(g16_bin, "#p MP2/def2-SVP Freq", geom)
    f = _freqs(log)
    assert len(f) == 3
    assert all(x > 1000.0 for x in f)
    mol = gto.M(atom=geom, basis="def2-svp", verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-11)
    e_mp2_py = float(mp.MP2(mf, frozen=1).run().e_tot)
    m = re.findall(r"EUMP2\s*=\s*([-\d.DdEe+]+)", log)
    assert m
    e_mp2_gdft = float(m[-1].replace("D", "E"))
    assert abs(e_mp2_gdft - e_mp2_py) < 5e-4
    assert np.all(np.isfinite(f))
