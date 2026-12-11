"""PySCF parity tests for Mole ECP atom_charges/energy_nuc/get_hcore, ad.py CPKS cleanup/RSH, and PBC DFT stress mixin."""

from __future__ import annotations

import ctypes

import numpy as np
import pytest
from gdft import _ffi as ffi
from gdft import ad, dft, gto
from gdft._bridge import require_lib_gdft
from gdft.errors import GDFTValidationError
from gdft.pbc import dft as pbc_dft
from gdft.pbc.scf import _PBCStressMixin

pyscf_gto = pytest.importorskip("pyscf.gto")


def _pyscf_hcore(pmol) -> np.ndarray:
    hcore = pmol.intor_symmetric("int1e_kin") + pmol.intor_symmetric("int1e_nuc")
    if pmol.has_ecp():
        hcore = hcore + pmol.intor_symmetric("ECPscalar")
    return np.asarray(hcore, dtype=np.float64)


def test_all_electron_h2o_def2_svp_parity() -> None:
    """All-electron H2O/def2-svp matches PySCF atom_charges, energy_nuc, and get_hcore."""
    geom = "O 0 0 0; H 0 1.4305227 1.1073795; H 0 -1.4305227 1.1073795"
    mol = gto.M(atom=geom, basis="def2-svp", unit="Bohr")
    pmol = pyscf_gto.M(atom=geom, basis="def2-svp", unit="Bohr", verbose=0)

    np.testing.assert_array_equal(mol.atom_charges(), pmol.atom_charges())
    assert [mol.atom_charge(i) for i in range(mol.natm)] == [
        int(pmol.atom_charge(i)) for i in range(pmol.natm)
    ]
    assert abs(mol.energy_nuc() - pmol.energy_nuc()) < 1e-12
    assert float(np.max(np.abs(mol.intor("int1e_ecp")))) == 0.0
    assert float(np.max(np.abs(mol.get_hcore() - _pyscf_hcore(pmol)))) < 1e-10


def test_ecp_pth2_lanl2dz_parity() -> None:
    """ECP PtH2/lanl2dz matches PySCF atom_charges, energy_nuc, int1e_ecp, and get_hcore."""
    geom = "Pt 0 0 0; H 0 0 2.8345891868; H 0 2.8345891868 0"
    mol = gto.M(atom=geom, basis="lanl2dz", ecp="lanl2dz", unit="Bohr")
    pmol = pyscf_gto.M(
        atom=geom, basis="lanl2dz", ecp="lanl2dz", unit="Bohr", verbose=0
    )

    np.testing.assert_array_equal(mol.atom_charges(), pmol.atom_charges())
    assert mol.atom_charge(0) == int(pmol.atom_charge(0)) == 18
    assert abs(mol.energy_nuc() - pmol.energy_nuc()) < 1e-12
    ecp_mat = mol.intor("int1e_ecp")
    ecp_alias = mol.intor("ECPscalar")
    np.testing.assert_allclose(ecp_mat, ecp_alias, atol=1e-14)
    assert float(np.max(np.abs(ecp_mat - pmol.intor_symmetric("ECPscalar")))) < 1e-6
    assert float(np.max(np.abs(mol.get_hcore() - _pyscf_hcore(pmol)))) < 1e-6


def test_genecp_fecl2_dict_parity() -> None:
    """Mixed-basis GenECP dict FeCl2 matches PySCF atom_charges, energy_nuc, and get_hcore."""
    geom = "Fe 0 0 0; Cl 0 0 4.0629111678; Cl 0 0 -4.0629111678"
    basis = {"Fe": "lanl2dz", "Cl": "def2-svp"}
    ecp = {"Fe": "lanl2dz"}
    mol = gto.M(atom=geom, basis=basis, ecp=ecp, unit="Bohr")
    pmol = pyscf_gto.M(atom=geom, basis=basis, ecp=ecp, unit="Bohr", verbose=0)

    np.testing.assert_array_equal(mol.atom_charges(), pmol.atom_charges())
    assert [mol.atom_charge(i) for i in range(mol.natm)] == [
        int(pmol.atom_charge(i)) for i in range(pmol.natm)
    ]
    assert abs(mol.energy_nuc() - pmol.energy_nuc()) < 1e-12
    assert (
        float(
            np.max(np.abs(mol.intor("int1e_ecp") - pmol.intor_symmetric("ECPscalar")))
        )
        < 1e-6
    )
    assert float(np.max(np.abs(mol.get_hcore() - _pyscf_hcore(pmol)))) < 1e-6


def test_ecp_ghost_atom_charges() -> None:
    """Ghost centers retain zero effective nuclear charge alongside ECP atoms."""
    mol = gto.M(
        atom="Pt 0 0 0; Ghost-H 0 0 2.8", basis="lanl2dz", ecp="lanl2dz", unit="Bohr"
    )
    np.testing.assert_array_equal(mol.atom_charges(), np.array([18, 0], dtype=np.int32))
    assert mol.atom_charge(0) == 18
    assert mol.atom_charge(1) == 0


def test_ad_fxc_op_closes_c_func_and_rejects_rsh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_build_ks_fxc_op always calls gdft_func_close and rejects range-separated hybrids cleanly."""
    lib = require_lib_gdft()
    orig_close = lib.gdft_func_close
    closed_handles: list[int] = []

    def _spy_close(handle) -> None:
        closed_handles.append(
            int(ctypes.cast(handle, ctypes.c_void_p).value or 0)
            if handle is not None
            else 0
        )
        orig_close(handle)

    mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g")
    mf_pbe = dft.RKS(mol, xc="pbe").run()
    monkeypatch.setattr(lib, "gdft_func_close", _spy_close)
    with ad._build_ks_fxc_op(mf_pbe) as (fxc_op, hyb_x):
        assert hyb_x == 0.0
        out = fxc_op(np.zeros((mol.nao, mol.nao), dtype=np.float64))
        assert out.shape == (mol.nao, mol.nao)
    assert len(closed_handles) >= 1

    mf_rsh = dft.RKS(mol, xc="wb97x-d").run()
    before = len(closed_handles)
    with pytest.raises(GDFTValidationError) as exc_info, ad._build_ks_fxc_op(mf_rsh):
        pass
    assert exc_info.value.code == ffi.GDFT_ERR_METHOD_COMPAT
    assert len(closed_handles) >= before + 1


def test_pbc_dft_stress_mixin_parity() -> None:
    """UKS, ROKS, KUKS, and KROKS inherit _PBCStressMixin matching RKS and KRKS."""
    for cls in (
        pbc_dft.RKS,
        pbc_dft.UKS,
        pbc_dft.ROKS,
        pbc_dft.KRKS,
        pbc_dft.KUKS,
        pbc_dft.KROKS,
    ):
        assert issubclass(cls, _PBCStressMixin)
        assert hasattr(cls, "stress")
