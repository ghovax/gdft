"""Diversified chemistry, symmetry, ions, radicals, functional ladder, and non-covalent in-memory tests."""

from __future__ import annotations

import pathlib as P
import sys

import numpy as np
import pytest

sys.path.insert(0, str(P.Path(__file__).resolve().parents[2] / "ffi" / "python"))

from gdft import dft, gto, scf
from pyscf import gto as pgto
from pyscf import scf as pscf

CH4_TD = (
    "C 0.0 0.0 0.0; "
    "H 0.629118 0.629118 0.629118; "
    "H -0.629118 -0.629118 0.629118; "
    "H -0.629118 0.629118 -0.629118; "
    "H 0.629118 -0.629118 -0.629118"
)
CO2_LIN = "C 0 0 0; O 0 0 1.16; O 0 0 -1.16"
HCN_LIN = "H 0 0 -1.06; C 0 0 0.0; N 0 0 1.15"
H3O_PLUS = "O 0 0 0; H 0.96 0 0.25; H -0.48 0.831 0.25; H -0.48 -0.831 0.25"
OH_MINUS = "O 0 0 0; H 0 0 0.96"
CH3_RAD = "C 0 0 0; H 1.08 0 0; H -0.54 0.935 0; H -0.54 -0.935 0"
H2O_DIMER = (
    "O 0.0 0.0 0.0; H 0.757 0.587 0.0; H -0.757 0.587 0.0; "
    "O 0.0 0.0 2.95; H 0.757 0.587 2.95; H -0.757 0.587 2.95"
)


@pytest.mark.parametrize(
    ("name", "atom", "charge", "spin", "method"),
    [
        ("CH4_Td", CH4_TD, 0, 0, "RHF"),
        ("CO2_linear", CO2_LIN, 0, 0, "RHF"),
        ("HCN_linear", HCN_LIN, 0, 0, "RHF"),
        ("H3O_cation", H3O_PLUS, 1, 0, "RHF"),
        ("OH_anion", OH_MINUS, -1, 0, "RHF"),
        ("CH3_radical_UHF", CH3_RAD, 0, 1, "UHF"),
        ("CH3_radical_ROHF", CH3_RAD, 0, 1, "ROHF"),
        ("H2O_dimer", H2O_DIMER, 0, 0, "RHF"),
    ],
)
def test_diverse_molecules_vs_pyscf(
    name: str, atom: str, charge: int, spin: int, method: str
) -> None:
    mol = gto.M(atom=atom, basis="sto-3g", charge=charge, spin=spin)
    pmol = pgto.M(atom=atom, basis="sto-3g", charge=charge, spin=spin, verbose=0)
    if method == "RHF":
        mf = scf.RHF(mol, nthreads=2).density_fit()
        pmf = pscf.RHF(pmol).density_fit()
    elif method == "UHF":
        mf = scf.UHF(mol, nthreads=2).density_fit()
        pmf = pscf.UHF(pmol).density_fit()
    else:
        mf = scf.ROHF(mol, nthreads=2).density_fit()
        pmf = pscf.ROHF(pmol).density_fit()
    e_g = mf.kernel()
    e_p = pmf.kernel()
    assert mf.converged, f"{name} did not converge"
    assert abs(e_g - e_p) < 5e-4, f"{name}: gdft={e_g} pyscf={e_p}"


@pytest.mark.parametrize(
    "xc",
    ["svwn5", "pbe", "blyp", "tpss", "r2scan", "b3lyp", "pbe0", "cam-b3lyp", "wb97xd"],
)
def test_functional_ladder_rks_and_uks(xc: str) -> None:
    mol = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="sto-3g")
    ks = dft.RKS(mol, xc=xc, nthreads=2)
    e = ks.kernel()
    assert ks.converged and np.isfinite(e) and e < -74.0

    rad = gto.M(atom=CH3_RAD, basis="sto-3g", spin=1)
    uks = dft.UKS(rad, xc=xc, nthreads=2)
    eu = uks.kernel()
    assert uks.converged and np.isfinite(eu) and eu < -38.0


def test_solvation_models_and_stretched_h2_stability() -> None:
    mol = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="sto-3g")
    e_gas = dft.RKS(mol, xc="b3lyp", nthreads=2).kernel()
    for model in ("IEFPCM", "CPCM", "DDCOSMO", "SMD"):
        e_sol = (
            dft.RKS(mol, xc="b3lyp", nthreads=2)
            .PCM(solvent="water", method=model)
            .kernel()
        )
        assert np.isfinite(e_sol) and e_sol < e_gas

    # Stretched H2 at 2.0 Angstrom: RHF has an RHF->UHF instability, UHF+guess_mix lowers energy
    h2_stretch = gto.M(atom="H 0 0 0; H 0 0 2.0", basis="sto-3g")
    rhf = scf.RHF(h2_stretch, nthreads=2).run()
    unstable, eig = rhf.stability()
    assert unstable != 0 or eig < 0.0
    uhf = scf.UHF(h2_stretch, nthreads=2)
    uhf.guess_mix = True
    e_uhf = uhf.kernel()
    assert uhf.converged and e_uhf < rhf.e_tot
