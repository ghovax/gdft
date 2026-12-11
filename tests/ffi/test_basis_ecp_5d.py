"""PySCF oracle tests for 5d heavy elements (Z=55..86), per-element dict basis/ECP, and named-ECP GenECP."""

from __future__ import annotations

import gdft
import numpy as np
import pytest
from gdft import g16
from gdft.errors import GDFTValidationError

pyscf = pytest.importorskip("pyscf")
from pyscf import df as pdf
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


def test_g16_named_ecp_dict_parity() -> None:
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
    # Seed PySCF with gdft density so both codes converge to the same lower-energy
    # RKS state on linear d^8 PdCl2 (PySCF minao otherwise hits a +1.17 mHa state).
    e_p = float(pmf.kernel(dm0=mf.make_rdm1()))
    assert abs(e_dict - e_p) < 5e-4


def test_dict_basis_ecp_validation() -> None:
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


_H2O_CART = "O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587"
_H2O_CART_XYZ = np.array([[0.0, 0.0, 0.0], [0.0, 0.757, 0.587], [0.0, -0.757, 0.587]])
_BOHR_TO_ANG = 0.529177210903


def _pyscf_mixed_cderi(pm: pgto.Mole) -> tuple[pgto.Mole, np.ndarray]:
    """Build exact (Cartesian orbital, spherical def2-universal-jkfit) DF tensor in memory."""
    aux_sph = pgto.M(atom=pm.atom, basis="def2-universal-jkfit", cart=False, verbose=0)
    aux_cart = pgto.M(atom=pm.atom, basis="def2-universal-jkfit", cart=True, verbose=0)
    c2s = aux_sph.cart2sph_coeff()
    j2c_sph = aux_sph.intor("int2c2e_sph")
    j3c_cart = pdf.incore.aux_e2(pm, aux_cart, intor="int3c2e_cart")
    j3c_mixed = np.einsum("ijP,PQ->ijQ", j3c_cart, c2s)
    chol = np.linalg.cholesky(j2c_sph)
    tril = np.tril_indices(pm.nao)
    return aux_sph, np.linalg.solve(chol, j3c_mixed[tril[0], tril[1], :].T)


def _pyscf_mixed_h2o_grad(
    basis: str, make_mf, h_bohr: float = 5e-4
) -> tuple[int, float, np.ndarray]:
    """Compute PySCF mixed-aux energy and central-FD gradient on C2v H2O in memory."""
    pm = pgto.M(atom=_H2O_CART, basis=basis, cart=True, verbose=0)
    aux_sph, cderi = _pyscf_mixed_cderi(pm)
    pmf = make_mf(pm)
    pmf.with_df.auxmol = aux_sph
    pmf.with_df._cderi = cderi
    if hasattr(pmf, "grids"):
        pmf.grids.level = 5
    pmf.conv_tol = 1e-12
    e0 = float(pmf.kernel())
    assert pmf.converged

    h_ang = h_bohr * _BOHR_TO_ANG
    gfd = np.zeros((3, 3))
    for a, c in ((0, 2), (1, 1), (1, 2)):
        for sign in (1.0, -1.0):
            xyz = _H2O_CART_XYZ.copy()
            xyz[a, c] += sign * h_ang
            at = (
                f"O {xyz[0, 0]} {xyz[0, 1]} {xyz[0, 2]}; "
                f"H {xyz[1, 0]} {xyz[1, 1]} {xyz[1, 2]}; "
                f"H {xyz[2, 0]} {xyz[2, 1]} {xyz[2, 2]}"
            )
            p_ = pgto.M(atom=at, basis=basis, cart=True, verbose=0)
            aux_, cd_ = _pyscf_mixed_cderi(p_)
            mf_ = make_mf(p_)
            mf_.with_df.auxmol = aux_
            mf_.with_df._cderi = cd_
            if hasattr(mf_, "grids"):
                mf_.grids.level = 5
            mf_.conv_tol = 1e-12
            gfd[a, c] += sign * float(mf_.kernel()) / (2.0 * h_bohr)
            assert mf_.converged
    gfd[2, 1] = -gfd[1, 1]
    gfd[2, 2] = gfd[1, 2]
    return pm.nao, e0, gfd


def test_cart_10f_h2o_rhf_oracle() -> None:
    """Verify H2O 6-311++G(3df,3pd) cart=True DF-RHF energy (<1e-6) and gradient (<1e-5)."""
    basis = "6-311++g(3df,3pd)"
    mol = gdft.M(atom=_H2O_CART, basis=basis, cart=True)
    mf = mol.RHF()
    e_g = float(mf.kernel())
    assert mf.converged
    g_g = np.asarray(mf.nuc_grad_method().kernel())

    nao_p, e_p, g_p = _pyscf_mixed_h2o_grad(basis, lambda p: pscf.RHF(p).density_fit())
    assert mol.nao == nao_p == 83
    assert abs(e_g - e_p) < 1e-6
    assert np.max(np.abs(g_g - g_p)) < 1e-5


@pytest.mark.parametrize(("xc_g", "xc_p"), [("pbe", "pbe"), ("b3lyp", "b3lypg")])
def test_cart_10f_h2o_dft_oracle(xc_g: str, xc_p: str) -> None:
    """Verify H2O 6-311++G(3df,3pd) cart=True PBE/B3LYP energy (<1e-5) and gradient (<1e-5)."""
    basis = "6-311++g(3df,3pd)"
    mol = gdft.M(atom=_H2O_CART, basis=basis, cart=True)
    mf = mol.RKS(xc=xc_g)
    e_g = float(mf.kernel())
    assert mf.converged
    g_g = np.asarray(mf.nuc_grad_method().kernel())

    nao_p, e_p, g_p = _pyscf_mixed_h2o_grad(
        basis, lambda p: pdft.RKS(p, xc=xc_p).density_fit()
    )
    assert mol.nao == nao_p == 83
    assert abs(e_g - e_p) < 1e-5
    assert np.max(np.abs(g_g - g_p)) < 1e-5


def test_cart_above_f_rejected() -> None:
    """Verify Cartesian basis functions above f (l > 3) raise GDFTValidationError."""
    with pytest.raises(GDFTValidationError):
        gdft.M(atom="O 0 0 0", basis="cc-pvqz", cart=True, spin=2).RHF().kernel()
