"""Broad adversarial validation tests proving malformed jobs and workflows are strictly rejected."""

from __future__ import annotations

import pathlib as P
import sys

import pytest

sys.path.insert(0, str(P.Path(__file__).resolve().parents[2] / "ffi" / "python"))

from gdft import GDFTValidationError, dft, geomopt, gto, scf, workflow
from gdft import _ffi as ffi

H2O_ATOM = "O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587"


def test_reject_malformed_molecules() -> None:
    # Empty geometry
    with pytest.raises(GDFTValidationError) as exc:
        gto.M(atom="", basis="sto-3g")
    assert exc.value.code == ffi.GDFT_ERR_GEOM_EMPTY

    # Unknown element symbol
    with pytest.raises(GDFTValidationError) as exc:
        gto.M(atom="Xx 0 0 0", basis="sto-3g")
    assert exc.value.code == ffi.GDFT_ERR_ATOM_Z

    # Non-finite coordinates
    with pytest.raises(GDFTValidationError) as exc:
        gto.M(
            atom=[("H", (0.0, float("nan"), 0.0)), ("H", (0.0, 0.0, 1.0))],
            basis="sto-3g",
        )
    assert exc.value.code == ffi.GDFT_ERR_GEOM_NONFINITE

    # Overlapping atoms
    with pytest.raises(GDFTValidationError) as exc:
        gto.M(atom="H 0 0 0; H 0 0 0.01", basis="sto-3g")
    assert exc.value.code == ffi.GDFT_ERR_GEOM_OVERLAP

    # Charge / spin parity mismatch
    with pytest.raises(GDFTValidationError) as exc:
        gto.M(atom=H2O_ATOM, basis="sto-3g", charge=1, spin=0)
    assert exc.value.code == ffi.GDFT_ERR_CHARGE_SPIN

    # Spin > nelectron
    with pytest.raises(GDFTValidationError) as exc:
        gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", spin=4)
    assert exc.value.code == ffi.GDFT_ERR_CHARGE_SPIN

    # Unknown basis set
    with pytest.raises(GDFTValidationError) as exc:
        gto.M(atom=H2O_ATOM, basis="definitely_not_a_basis_999")
    assert exc.value.code == ffi.GDFT_ERR_BASIS


def test_reject_incompatible_methods_and_options() -> None:
    mol = gto.M(atom=H2O_ATOM, basis="sto-3g")
    open_mol = gto.M(atom=H2O_ATOM, basis="sto-3g", charge=1, spin=1)

    # RHF on open-shell spin != 0
    with pytest.raises(GDFTValidationError) as exc:
        scf.RHF(open_mol).validate()
    assert exc.value.code == ffi.GDFT_ERR_METHOD_COMPAT

    # Unknown XC functional
    with pytest.raises(GDFTValidationError) as exc:
        dft.RKS(mol, xc="not_a_real_xc_functional").validate()
    assert exc.value.code == ffi.GDFT_ERR_FUNC

    # Non-HF XC passed to RHF
    mf = scf.RHF(mol)
    mf.xc = "b3lyp"
    with pytest.raises(GDFTValidationError) as exc:
        mf.validate()
    assert exc.value.code == ffi.GDFT_ERR_METHOD_COMPAT

    # Unknown solvent
    with pytest.raises(GDFTValidationError) as exc:
        dft.RKS(mol, xc="b3lyp").PCM(solvent="liquid_unobtainium").validate()
    assert exc.value.code == ffi.GDFT_ERR_SOLVENT

    # Invalid grid level
    ks = dft.RKS(mol, xc="b3lyp")
    ks.grids.level = 99
    with pytest.raises(GDFTValidationError) as exc:
        ks.validate()
    assert exc.value.code == ffi.GDFT_ERR_GRID

    # Invalid tolerance / max_cycle
    mf2 = scf.RHF(mol)
    mf2.conv_tol = -1e-5
    with pytest.raises(GDFTValidationError) as exc:
        mf2.validate()
    assert exc.value.code == ffi.GDFT_ERR_PARAM


def test_reject_invalid_posthf_and_workflows() -> None:
    mol = gto.M(atom=H2O_ATOM, basis="sto-3g")
    hf = scf.RHF(mol)
    ks = dft.RKS(mol, xc="b3lyp")

    # MP2 on DFT reference
    with pytest.raises(GDFTValidationError) as exc:
        ks.MP2().kernel()
    assert exc.value.code == ffi.GDFT_ERR_METHOD_COMPAT

    # Frozen core >= nocc
    with pytest.raises(GDFTValidationError) as exc:
        hf.MP2(frozen=5).kernel()
    assert exc.value.code == ffi.GDFT_ERR_POSTHF_BOUNDS

    with pytest.raises(GDFTValidationError) as exc:
        hf.CCSD(frozen=5).kernel()
    assert exc.value.code == ffi.GDFT_ERR_POSTHF_BOUNDS

    # Invalid CASSCF active space
    with pytest.raises(GDFTValidationError) as exc:
        hf.CASSCF(ncas=2, nelecas=6).kernel()
    assert exc.value.code == ffi.GDFT_ERR_POSTHF_BOUNDS

    # IRC without TS/Hessian
    with pytest.raises(GDFTValidationError) as exc:
        geomopt.IRC(hf, has_ts_or_hess=False).kernel()
    assert exc.value.code == ffi.GDFT_ERR_WORKFLOW

    # Empty workflow
    with pytest.raises(GDFTValidationError) as exc:
        workflow.Workflow(mol, default_scf=hf).validate()
    assert exc.value.code == ffi.GDFT_ERR_WORKFLOW

    # Duplicate step IDs
    with pytest.raises(GDFTValidationError) as exc:
        workflow.Workflow(mol, default_scf=hf).add_scf("s1").add_grad("s1").validate()
    assert exc.value.code == ffi.GDFT_ERR_WORKFLOW

    # Cyclic workflow
    with pytest.raises(GDFTValidationError) as exc:
        (
            workflow.Workflow(mol, default_scf=hf)
            .add_scf("a", depends_on=1)
            .add_grad("b", depends_on=0)
            .validate()
        )
    assert exc.value.code == ffi.GDFT_ERR_WORKFLOW

    # IRC wired after plain minimum Opt (no TS/Hessian)
    with pytest.raises(GDFTValidationError) as exc:
        workflow.Workflow(mol, default_scf=hf).add_opt("opt").add_irc(
            "irc", depends_on="opt"
        ).validate()
    assert exc.value.code == ffi.GDFT_ERR_WORKFLOW
