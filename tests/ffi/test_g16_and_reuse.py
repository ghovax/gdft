"""Tests for the validated gdft.g16 C/Python interface, zero-waste PES scan reuse, and purged legacy shims."""

from __future__ import annotations

import pathlib as P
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
