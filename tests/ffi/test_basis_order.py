"""In-memory AO shell-ordering parity tests against PySCF."""

from __future__ import annotations

import gdft
import numpy as np
import pytest

pyscf = pytest.importorskip("pyscf")
from pyscf import gto as pgto

CO_GEOM = "C 0 0 0; O 0 0 1.128"
H2O_GEOM = "O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587"

EXACT_BASIS_SETS = [
    "sto-3g",
    "3-21g",
    "def2-svp",
    "cc-pvdz",
    "6-31g",
    "6-31g*",
    "6-31g**",
    "6-31+g*",
    "6-31+g**",
    "6-311g**",
    "6-311++g*",
    "6-311++g**",
]


@pytest.mark.parametrize("basis", EXACT_BASIS_SETS)
@pytest.mark.parametrize("cart", [False, True])
def test_int1e_ovlp_order(basis: str, cart: bool) -> None:
    """Verify gdft 1e overlap, kinetic, and nuclear integrals match PySCF AO ordering."""
    pm = pgto.M(atom=CO_GEOM, basis=basis, cart=cart, verbose=0)
    gm = gdft.M(atom=CO_GEOM, basis=basis, cart=cart)
    for op in ("int1e_ovlp", "int1e_kin", "int1e_nuc"):
        sp = pm.intor(op)
        sg = gm.intor(op)
        assert sg.shape == sp.shape
        assert np.allclose(sg, sp, atol=1e-10), (
            f"{basis} cart={cart} {op}: max diff {np.max(np.abs(sg - sp)):.3e}"
        )


@pytest.mark.parametrize("cart", [False, True])
def test_diffuse_after_pol_sp_order(cart: bool) -> None:
    """Verify SP shells listed after D shells in BSE files (6-31++g*) sort cleanly by l."""
    pm = pgto.M(atom=CO_GEOM, basis="6-31++g*", cart=cart, verbose=0)
    gm = gdft.M(atom=CO_GEOM, basis="6-31++g*", cart=cart)
    sp = pm.intor("int1e_ovlp")
    sg = gm.intor("int1e_ovlp")
    assert sg.shape == sp.shape
    assert np.allclose(sg, sp, atol=1e-6), (
        f"6-31++g* cart={cart}: max diff {np.max(np.abs(sg - sp)):.3e}"
    )


@pytest.mark.parametrize(
    ("geom", "basis"),
    [
        (CO_GEOM, "6-31g*"),
        (H2O_GEOM, "6-311++g**"),
    ],
)
def test_mo_orthonorm_pyscf_ovlp(geom: str, basis: str) -> None:
    """Verify gdft MO coefficients are orthonormal under PySCF overlap matrix."""
    pm = pgto.M(atom=geom, basis=basis, cart=False, verbose=0)
    coords_bohr = pm.atom_coords(unit="Bohr")
    bohr_atom = [(pm.atom_symbol(i), coords_bohr[i]) for i in range(pm.natm)]
    gm = gdft.M(atom=bohr_atom, unit="Bohr", basis=basis, cart=False)
    mf = gdft.scf.RHF(gm)
    mf.kernel()
    assert mf.converged
    s_pyscf = pm.intor("int1e_ovlp")
    c = mf.mo_coeff
    ident = c.T @ s_pyscf @ c
    assert np.allclose(ident, np.eye(c.shape[1]), atol=1e-10)


def test_pople_sp_symm_molden_interop() -> None:
    """Verify symmetry labeling and in-memory Molden/FCHK export on Pople SP basis 6-31g*."""
    from gdft import symm, tools

    gm = gdft.M(atom=H2O_GEOM, basis="6-31g*", cart=False)
    mf = gdft.scf.RHF(gm)
    mf.kernel()
    assert mf.converged
    gp, *_ = symm.detect_symm(gm)
    assert gp == "C2v"
    labels = symm.label_orb_symm(gm, None, None, mf.mo_coeff)
    assert len(labels) == gm.nao_nr()
    mtxt = tools.molden_string(gm, mf.mo_coeff, mf.mo_energy, mf.mo_occ)
    assert "[Molden Format]" in mtxt and "[MO]" in mtxt
    ftxt = tools.fchk_string(mf)
    assert "Alpha MO coefficients" in ftxt
