"""Basis-set parity, PySCF agreement, and determinism checks for gdft FFI."""

from __future__ import annotations

import pathlib as P
import re

import gdft
import numpy as np
import pytest
from gdft import ase as gase
from gdft import cc, dft, gto, mp, scf, tdscf
from gdft._bridge import c_str, require_lib_g16
from gdft.errors import GDFTValidationError

ROOT = P.Path(__file__).resolve().parents[2]
H2O_XYZ = "O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587"
OH_XYZ = "O 0 0 0; H 0 0 0.97"


def _parse_route_bases() -> list[tuple[str, str]]:
    text = (ROOT / "app/g16/route.c").read_text()
    match = re.search(r"BASES\[\]\s*=\s*\{(.*?)\};", text, re.DOTALL)
    assert match is not None
    raw = re.findall(
        r'\{\s*"([^"]+)"\s*,\s*"([^"]+)"\s*,\s*"([^"]+)"\s*\}', match.group(1)
    )
    out: list[tuple[str, str]] = []
    for name, key, _lbl in raw:
        dec = (
            name.encode("latin1")
            .decode("unicode_escape")
            .encode("latin1")
            .decode("utf-8")
        )
        out.append((dec, key))
    return out


def _parse_setup_gbs_map() -> dict[str, str]:
    text = (ROOT / "app/g16/setup.c").read_text()
    return dict(re.findall(r'\{\s*"([^"]+)"\s*,\s*"([^"]+\.gbs)"', text))


def test_g16_basis_registry_parity() -> None:
    """Every BASES[] entry in app/g16/route.c is recognized by C and Python APIs."""
    entries = _parse_route_bases()
    assert len(entries) == 275
    lib16 = require_lib_g16()
    for name, key in entries:
        assert lib16.gdft_basis_exists(c_str(name)) == 1, (
            f"missing in gdft_basis_exists: {name}"
        )
        resolved = lib16.gjf_basis_key(c_str(name))
        assert resolved is not None and resolved.decode("utf-8") == key, (
            f"mismatch for {name}"
        )


@pytest.mark.parametrize(
    "basis_name",
    ["4-31G", "CBSB7", "Def2SVPP", "LanL2MB", "Jul-cc-pVDZ", "D95V", "MidiX"],
)
def test_pyscf_rhf_new_basis(basis_name: str) -> None:
    """RHF energies on newly added G16 basis sets match PySCF on the exact .gbs file."""
    pyscf_gto = pytest.importorskip("pyscf.gto")
    pyscf_scf = pytest.importorskip("pyscf.scf")
    from pyscf.gto.basis import parse_gaussian

    lib16 = require_lib_g16()
    key = lib16.gjf_basis_key(c_str(basis_name)).decode("utf-8")
    gbs_file = _parse_setup_gbs_map()[key]
    gbs_text = (ROOT / "basis" / gbs_file).read_text()

    pbas: dict[str, object] = {}
    for blk in gbs_text.split("****"):
        lines = [
            ln
            for ln in blk.splitlines()
            if ln.strip() and not ln.strip().startswith("!")
        ]
        if lines and lines[0].split()[0].upper() in ("O", "H"):
            pbas[lines[0].split()[0].upper()] = parse_gaussian.parse("\n".join(lines))

    gm = gto.M(atom=H2O_XYZ, basis=basis_name)
    gmf = scf.RHF(gm).run()
    assert gmf.converged

    pm = pyscf_gto.M(atom=H2O_XYZ, basis=pbas, cart=gm.cart, verbose=0)
    pmf = pyscf_scf.RHF(pm).run()
    assert gm.nao == pm.nao
    assert abs(gmf.e_tot - pmf.e_tot) < 2.0e-4


def test_dynamic_pople_ugbs_composers() -> None:
    """Dynamic Pople and UGBS basis composers build and converge through Python API."""
    for basis_name in ("6-31G(2df,2pd)", "UGBS2P++"):
        mol = gto.M(atom=H2O_XYZ, basis=basis_name)
        assert mol.nao > 30
        mf = scf.RHF(mol).run()
        assert mf.converged and np.isfinite(mf.e_tot)


def test_methods_new_basis_suite() -> None:
    """RHF, UHF, RKS, UKS, MP2, CCSD, TDA, gradient, Hessian, and ASE work on new bases."""
    mol = gto.M(atom=H2O_XYZ, basis="Def2SVPP")
    rhf = scf.RHF(mol).run()
    rks = dft.RKS(mol, xc="b3lyp").run()
    mp2_res = mp.MP2(rhf).run()
    cc_res = cc.CCSD(rhf).run()
    tda_res = tdscf.TDA(rks).run(nstates=2)
    grad = rhf.nuc_grad_method().kernel()
    hess = rhf.Hessian().kernel()

    assert rhf.converged and rks.converged
    assert mp2_res.e_tot < rhf.e_tot
    assert cc_res.e_tot < rhf.e_tot
    assert len(tda_res.e) == 2 and np.all(tda_res.e > 0.0)
    assert grad.shape == (3, 3) and np.all(np.isfinite(grad))
    assert hess.shape == (3, 3, 3, 3) and np.all(np.isfinite(hess))

    mol_u = gto.M(atom=OH_XYZ, basis="4-31G", spin=1)
    uhf = scf.UHF(mol_u).run()
    uks = dft.UKS(mol_u, xc="pbe").run()
    assert uhf.converged and uks.converged

    ase_mod = pytest.importorskip("ase")
    atoms = ase_mod.Atoms(
        "OH2", positions=[[0, 0, 0], [0, 0.757, 0.587], [0, -0.757, 0.587]]
    )
    atoms.calc = gase.GdftCalculator(method="hf", basis="4-31G")
    e_ev = atoms.get_potential_energy()
    forces = atoms.get_forces()
    assert np.isfinite(e_ev) and forces.shape == (3, 3) and np.all(np.isfinite(forces))


def test_determinism_loud_errors() -> None:
    """Repeated SCF/post-HF runs are deterministic and invalid bases fail loudly."""
    mol = gto.M(atom=H2O_XYZ, basis="CBSB7")
    e1 = scf.RHF(mol).run().e_tot
    e2 = scf.RHF(mol).run().e_tot
    assert abs(e1 - e2) < 1e-12

    for bad_basis in ("nonexistent_basis_xyz", "gen", "genecp", ""):
        with pytest.raises(GDFTValidationError) as exc_info:
            gto.M(atom=H2O_XYZ, basis=bad_basis)
        assert exc_info.value.code == gdft._ffi.GDFT_ERR_BASIS
