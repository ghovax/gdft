"""PySCF oracle tests for 5d heavy elements (Z=55..86), per-element dict basis/ECP, and named-ECP GenECP."""

from __future__ import annotations

import gdft
import numpy as np
import pytest
from gdft import g16
from gdft.errors import GDFTValidationError

pyscf = pytest.importorskip("pyscf")
from pyscf import dft as pdft
from pyscf import gto as pgto
from pyscf import scf as pscf

_AUCLCO = "Au 0 0 0; Cl 0 0 -2.28; C 0 0 1.93; O 0 0 3.06"
_CISPLATIN = """
Pt  0.000  0.000  0.000
Cl  2.320  0.000  0.000
Cl  0.000  2.320  0.000
N  -2.050  0.000  0.000
N   0.000 -2.050  0.000
H  -2.400  0.820  0.480
H  -2.400 -0.820  0.480
H  -2.400  0.000 -0.950
H   0.820 -2.400  0.480
H  -0.820 -2.400  0.480
H   0.000 -2.400 -0.950
"""
_WCO6 = """
W  0.000  0.000  0.000
C  2.060  0.000  0.000
O  3.200  0.000  0.000
C -2.060  0.000  0.000
O -3.200  0.000  0.000
C  0.000  2.060  0.000
O  0.000  3.200  0.000
C  0.000 -2.060  0.000
O  0.000 -3.200  0.000
C  0.000  0.000  2.060
O  0.000  0.000  3.200
C  0.000  0.000 -2.060
O  0.000  0.000 -3.200
"""
_PDCL2 = "Pd 0 0 0; Cl 2.31 0 0; Cl -2.31 0 0"


def _pyscf_df_hf(
    atom: str, basis: str | dict[str, str], ecp: str | dict[str, str], spin: int = 0
) -> tuple[int, float]:
    """Run matching DF-HF in PySCF with def2-universal-jkfit."""
    pm = pgto.M(atom=atom, basis=basis, ecp=ecp, spin=spin, verbose=0)
    pmf = (pscf.UHF(pm) if spin else pscf.RHF(pm)).density_fit(
        auxbasis="def2-universal-jkfit"
    )
    pmf.conv_tol = 1e-10
    e_p = float(pmf.kernel())
    assert pmf.converged
    return pm.nao, e_p


def test_5d_au_atom_sdd() -> None:
    """Verify 5d Au atom (Z=79, spin=1) builds and converges with SDD basis and ECP."""
    mol = gdft.M(atom="Au 0 0 0", basis="sdd", ecp="sdd", spin=1)
    assert mol.atom_nelec_core(0) == 60
    mf = mol.UHF()
    e_g = float(mf.kernel())
    assert mf.converged
    nao_p, e_p = _pyscf_df_hf(
        "Au 0 0 0", basis="stuttgartrsc", ecp="stuttgartrsc", spin=1
    )
    assert mol.nao == nao_p
    assert abs(e_g - e_p) < 1e-6


@pytest.mark.parametrize(
    ("basis", "pecp"),
    [
        ("def2-svp", {"Au": "def2-svp"}),
        ("lanl2dz", {"Au": "lanl2dz", "Cl": "lanl2dz"}),
    ],
)
def test_5d_auclco_oracle(basis: str, pecp: dict[str, str]) -> None:
    """Verify AuCl(CO) (Z=79) DF-RHF matches PySCF within 1e-6 Ha."""
    mol = gdft.M(atom=_AUCLCO, basis=basis)
    mf = mol.RHF()
    e_g = float(mf.kernel())
    assert mf.converged
    nao_p, e_p = _pyscf_df_hf(_AUCLCO, basis=basis, ecp=pecp)
    assert mol.nao == nao_p
    assert mol.atom_nelec_core(0) == 60
    assert abs(e_g - e_p) < 1e-6


def test_5d_pt_cisplatin_oracle() -> None:
    """Verify PtCl2(NH3)2 (Z=78) DF-RHF with def2-SVP matches PySCF within 1e-6 Ha."""
    mol = gdft.M(atom=_CISPLATIN, basis="def2-svp")
    mf = mol.RHF()
    e_g = float(mf.kernel())
    assert mf.converged
    nao_p, e_p = _pyscf_df_hf(_CISPLATIN, basis="def2-svp", ecp={"Pt": "def2-svp"})
    assert mol.nao == nao_p
    assert mol.atom_nelec_core(0) == 60
    assert abs(e_g - e_p) < 1e-6


def test_5d_wco6_oracle() -> None:
    """Verify W(CO)6 (Z=74) DF-RHF with def2-SVP matches PySCF within 1e-6 Ha."""
    mol = gdft.M(atom=_WCO6, basis="def2-svp")
    mf = mol.RHF()
    e_g = float(mf.kernel())
    assert mf.converged
    nao_p, e_p = _pyscf_df_hf(_WCO6, basis="def2-svp", ecp={"W": "def2-svp"})
    assert mol.nao == nao_p
    assert mol.atom_nelec_core(0) == 60
    assert abs(e_g - e_p) < 1e-6


@pytest.mark.parametrize(
    ("atom", "elem"),
    [
        ("Hg 0 0 0; Cl 0 0 2.25; Cl 0 0 -2.25", "Hg"),
        (
            "Pb 0 0 0; H 1.0 1.0 1.0; H 1.0 -1.0 -1.0; H -1.0 1.0 -1.0; H -1.0 -1.0 1.0",
            "Pb",
        ),
    ],
)
def test_heavy_hg_pb_oracle(atom: str, elem: str) -> None:
    """Verify heavy 5d/6p elements Hg (Z=80) and Pb (Z=82) match PySCF within 1e-6 Ha."""
    mol = gdft.M(atom=atom, basis="def2-svp")
    mf = mol.RHF()
    e_g = float(mf.kernel())
    assert mf.converged
    nao_p, e_p = _pyscf_df_hf(atom, basis="def2-svp", ecp={elem: "def2-svp"})
    assert mol.nao == nao_p
    assert abs(e_g - e_p) < 1e-6


def test_dict_basis_ecp_pdcl2_oracle() -> None:
    """Verify per-element dict basis and ecp on PdCl2 matches PySCF within 1e-6 Ha."""
    mol = gdft.M(atom=_PDCL2, basis={"Pd": "sdd", "Cl": "def2-svp"}, ecp={"Pd": "sdd"})
    assert mol.atom_nelec_core(0) == 28
    assert mol.atom_nelec_core(1) == 0
    mf = mol.RHF()
    e_g = float(mf.kernel())
    assert mf.converged
    nao_p, e_p = _pyscf_df_hf(
        _PDCL2,
        basis={"Pd": "stuttgartrsc", "Cl": "def2-svp"},
        ecp={"Pd": "stuttgartrsc"},
    )
    assert mol.nao == nao_p
    assert abs(e_g - e_p) < 1e-6
    assert mol.get_ovlp().shape == (mol.nao, mol.nao)
    assert np.allclose(mol.get_ovlp(), mol.get_ovlp().T, atol=1e-12)


def test_dict_basis_default_case() -> None:
    """Verify case-insensitive element keys and default fallback in dict basis and ecp."""
    mol = gdft.M(
        atom=_AUCLCO,
        basis={"au": "sdd", "DEFAULT": "def2-svp"},
        ecp={"AU": "sdd"},
    )
    mf = mol.RHF()
    e_g = float(mf.kernel())
    assert mf.converged
    nao_p, e_p = _pyscf_df_hf(
        _AUCLCO,
        basis={"Au": "stuttgartrsc", "default": "def2-svp"},
        ecp={"Au": "stuttgartrsc"},
    )
    assert mol.nao == nao_p
    assert mol.atom_nelec_core(0) == 60
    assert abs(e_g - e_p) < 1e-6


def test_dict_basis_ecp_pdcl_open_shell() -> None:
    """Verify open-shell PdCl (spin=1) with dict basis and ecp builds and converges."""
    mol = gdft.M(
        atom="Pd 0 0 0; Cl 2.31 0 0",
        basis={"Pd": "sdd", "Cl": "def2-svp"},
        ecp={"Pd": "sdd"},
        spin=1,
    )
    assert mol.atom_nelec_core(0) == 28
    assert mol.atom_nelec_core(1) == 0
    mf = mol.UKS(xc="b3lyp")
    e_g = float(mf.kernel())
    assert mf.converged
    assert np.isfinite(e_g)


def test_g16_named_ecp_genecp_matches_dict() -> None:
    """Verify #P b3lyp/genecp with named SDD ECP block matches dict gdft.M RKS B3LYP."""
    gjf = """#P b3lyp/genecp

PdCl2 named GenECP

0 1
Pd 0.0 0.0 0.0
Cl 2.31 0.0 0.0
Cl -2.31 0.0 0.0

Pd 0
SDD
****
Cl 0
def2-SVP
****

Pd 0
SDD

"""
    res = g16.run(gjf)
    assert res.converged
    mol = gdft.M(atom=_PDCL2, basis={"Pd": "sdd", "Cl": "def2-svp"}, ecp={"Pd": "sdd"})
    mf = mol.RKS(xc="b3lyp")
    e_dict = float(mf.kernel())
    assert mf.converged
    assert abs(res.e_tot - e_dict) < 1e-6

    pm = pgto.M(
        atom=_PDCL2,
        basis={"Pd": "stuttgartrsc", "Cl": "def2-svp"},
        ecp={"Pd": "stuttgartrsc"},
        verbose=0,
    )
    pmf = pdft.RKS(pm, xc="b3lypg").density_fit(auxbasis="def2-universal-jkfit")
    pmf.grids.level = 4
    e_p = float(pmf.kernel())
    assert abs(e_dict - e_p) < 5e-4


def test_dict_basis_ecp_validation_errors() -> None:
    """Verify invalid dict basis and ecp specifications raise GDFTValidationError."""
    with pytest.raises(GDFTValidationError):
        gdft.M(atom=_PDCL2, basis={"Pd": "sdd"})
    with pytest.raises(GDFTValidationError):
        gdft.M(atom=_PDCL2, basis={"Pd": "nonexistent_basis_xyz", "Cl": "def2-svp"})
    with pytest.raises(GDFTValidationError):
        gdft.M(
            atom=_PDCL2,
            basis={"Pd": "sdd", "Cl": "def2-svp"},
            ecp={"Pd": "nonexistent_ecp_xyz"},
        )
    with pytest.raises(GDFTValidationError):
        gdft.M(atom=_PDCL2, basis={"Pd": "genecp", "Cl": "def2-svp"})
