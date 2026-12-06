"""Complete Gaussian 16 Rev. C.01 built-in basis set coverage and PySCF oracle tests."""

from __future__ import annotations

import basis_set_exchange as bse
import gdft
import pytest
from gdft import gto, scf
from pyscf import gto as pyscf_gto
from pyscf import scf as pyscf_scf

_H2O = "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692"
_H2 = "H 0 0 0; H 0 0 0.74"
_NAH = "Na 0 0 0; H 0 0 1.887"
_HF = "H 0 0 0; F 0 0 0.917"

# Complete matrix of Gaussian 16 built-in basis keywords: (keyword, geometry)
_G16_BASIS_CASES: list[tuple[str, str]] = [
    # Pople minimal & split-valence
    ("STO-2G", _H2O),
    ("STO-3G", _H2O),
    ("STO-3G*", _NAH),
    ("STO-4G", _H2O),
    ("STO-6G", _H2O),
    ("3-21G", _H2O),
    ("3-21G*", _NAH),
    ("3-21+G", _H2O),
    ("3-21+G*", _NAH),
    ("3-21++G", _H2O),
    ("3-21++G*", _NAH),
    ("4-31G", _H2O),
    ("6-21G", _H2O),
    # 6-31G family & modifiers
    ("6-31G", _H2O),
    ("6-31+G", _H2O),
    ("6-31++G", _H2O),
    ("6-31G*", _H2O),
    ("6-31G(d)", _H2O),
    ("6-31G**", _H2O),
    ("6-31G(d,p)", _H2O),
    ("6-31+G*", _H2O),
    ("6-31+G**", _H2O),
    ("6-31++G*", _H2O),
    ("6-31++G**", _H2O),
    ("6-31G(d')", _H2O),
    ("6-31G(d',p')", _H2O),
    ("6-31G†", _H2O),
    ("6-31G‡", _H2O),
    ("6-31G(2d)", _H2O),
    ("6-31G(2d,p)", _H2O),
    ("6-31G(2d,2p)", _H2O),
    ("6-31G(2df,p)", _H2O),
    ("6-31G(2df,2pd)", _H2O),
    ("6-31G(3df,2p)", _H2O),
    ("6-31G(3df,3pd)", _H2O),
    ("6-31+G(2d,p)", _H2O),
    ("6-31++G(2d,2p)", _H2O),
    ("6-31++G(3df,3pd)", _H2O),
    # 6-311G family, MC-311G, CBSB7
    ("6-311G", _H2O),
    ("MC-311G", _H2O),
    ("MC-311G*", _H2O),
    ("MC-311G**", _H2O),
    ("CBSB7", _H2O),
    ("6-311G(2d,d,p)", _H2O),
    ("6-311+G", _H2O),
    ("6-311++G", _H2O),
    ("6-311G*", _H2O),
    ("6-311G**", _H2O),
    ("6-311+G*", _H2O),
    ("6-311+G**", _H2O),
    ("6-311++G*", _H2O),
    ("6-311++G**", _H2O),
    ("6-311+G(2d,p)", _H2O),
    ("6-311G(2df,2pd)", _H2O),
    ("6-311++G(2d,2p)", _H2O),
    ("6-311++G(3df,3pd)", _H2O),
    ("6-311G(2d,p)", _H2O),
    ("6-311G(3df,2p)", _H2O),
    ("6-311+G(2df,2pd)", _H2O),
    ("6-311++G(3df,2p)", _H2O),
    # Dunning & Truhlar calendar
    ("cc-pVDZ", _H2O),
    ("cc-pVTZ", _H2O),
    ("cc-pVQZ", _H2),
    ("cc-pV5Z", _H2),
    ("AUG-cc-pVDZ", _H2O),
    ("AUG-cc-pVTZ", _H2O),
    ("AUG-cc-pVQZ", _H2),
    ("AUG-cc-pV5Z", _H2),
    ("spAug-cc-pVDZ", _H2O),
    ("spAug-cc-pVTZ", _H2O),
    ("spAug-cc-pVQZ", _H2),
    ("dAug-cc-pVDZ", _H2O),
    ("dAug-cc-pVTZ", _H2),
    ("dAug-cc-pVQZ", _H2),
    ("Jul-cc-pVDZ", _H2O),
    ("Jul-cc-pVTZ", _H2O),
    ("Jul-cc-pVQZ", _H2),
    ("Jun-cc-pVDZ", _H2O),
    ("Jun-cc-pVTZ", _H2O),
    ("Jun-cc-pVQZ", _H2),
    ("May-cc-pVDZ", _H2O),
    ("May-cc-pVTZ", _H2O),
    ("May-cc-pVQZ", _H2),
    ("Apr-cc-pVDZ", _H2O),
    ("Apr-cc-pVTZ", _H2O),
    ("Apr-cc-pVQZ", _H2),
    ("TJul-cc-pVDZ", _H2O),
    ("TJul-cc-pVTZ", _H2O),
    ("TJul-cc-pVQZ", _H2),
    ("TJun-cc-pVDZ", _H2O),
    ("TJun-cc-pVTZ", _H2O),
    ("TJun-cc-pVQZ", _H2),
    ("TMay-cc-pVDZ", _H2O),
    ("TMay-cc-pVTZ", _H2O),
    ("TMay-cc-pVQZ", _H2),
    ("TApr-cc-pVDZ", _H2O),
    ("TApr-cc-pVTZ", _H2O),
    ("TApr-cc-pVQZ", _H2),
    # Ahlrichs / Karlsruhe (both hyphenless G16 and hyphenated)
    ("SV", _H2O),
    ("SVP", _H2O),
    ("TZV", _H2O),
    ("TZVP", _H2O),
    ("QZVP", _H2),
    ("Def2SV", _H2O),
    ("def2-SV", _H2O),
    ("Def2SVP", _H2O),
    ("def2-SVP", _H2O),
    ("Def2SVPP", _H2O),
    ("def2-SV(P)", _H2O),
    ("Def2SVPD", _H2O),
    ("def2-SVPD", _H2O),
    ("Def2TZV", _H2O),
    ("def2-TZV", _H2O),
    ("Def2TZVP", _H2O),
    ("def2-TZVP", _H2O),
    ("Def2TZVPD", _H2O),
    ("def2-TZVPD", _H2O),
    ("Def2TZVPP", _H2O),
    ("def2-TZVPP", _H2O),
    ("Def2TZVPPD", _H2O),
    ("def2-TZVPPD", _H2O),
    ("Def2QZV", _H2),
    ("def2-QZV", _H2),
    ("Def2QZVP", _H2),
    ("def2-QZVP", _H2),
    ("Def2QZVPD", _H2),
    ("def2-QZVPD", _H2),
    ("Def2QZVPP", _H2),
    ("def2-QZVPP", _H2),
    ("Def2QZVPPD", _H2),
    ("def2-QZVPPD", _H2),
    # ECP & Specialized
    ("D95", _H2O),
    ("D95V", _H2O),
    ("SHC", _NAH),
    ("SEC", _NAH),
    ("CEP-4G", _NAH),
    ("CEP-31G", _NAH),
    ("CEP-121G", _NAH),
    ("LanL2DZ", _NAH),
    ("LanL2MB", _NAH),
    ("SDD", _NAH),
    ("OldSDD", _NAH),
    ("SDDAll", _NAH),
    ("MidiX", _H2O),
    ("MIDI!", _H2O),
    ("EPR-II", _HF),
    ("EPR-III", _HF),
    ("UGBS", _H2),
    ("UGBS+", _H2),
    ("UGBS++", _H2),
    ("UGBS2+", _H2),
    ("UGBS2++", _H2),
    ("UGBS1P", _H2),
    ("UGBS2P", _H2),
    ("UGBS3P", _H2),
    ("UGBS1V", _H2),
    ("UGBS2V", _H2),
    ("UGBS3V", _H2),
    ("UGBS1O", _H2),
    ("UGBS2O", _H2),
    ("UGBS3O", _H2),
    ("UGBS1P+", _H2),
    ("UGBS2V++", _H2),
    ("UGBS3O2++", _H2),
    ("MTSmall", _H2),
    ("DGDZVP", _H2O),
    ("DGDZVP2", _H2O),
    ("DGTZVP", _H2O),
]


@pytest.mark.parametrize(
    ("basis", "geom"), _G16_BASIS_CASES, ids=[b for b, _ in _G16_BASIS_CASES]
)
def test_g16_basis_converges(basis: str, geom: str) -> None:
    """Every built-in Gaussian 16 basis keyword resolves, builds, and converges RHF."""
    mol = gto.M(atom=geom, basis=basis)
    assert mol.nao > 0
    mf = scf.RHF(mol)
    e = mf.kernel()
    assert mf.converged, f"RHF failed to converge for basis={basis}"
    assert e < -0.5, f"Unphysical RHF energy {e} for basis={basis}"


@pytest.mark.parametrize(
    ("g16_name", "bse_name"), [("cc-pV6Z", "cc-pV6Z"), ("AUG-cc-pV6Z", "aug-cc-pV6Z")]
)
def test_g16_basis_pv6z_build(g16_name: str, bse_name: str) -> None:
    """cc-pV6Z and AUG-cc-pV6Z parse and build with exact AO count matching PySCF."""
    mol = gto.M(atom=_H2, basis=g16_name)
    bse_nw = bse.get_basis(bse_name, elements=["H"], fmt="nwchem")
    pmol = pyscf_gto.M(atom=_H2, basis={"H": pyscf_gto.basis.parse(bse_nw)}, verbose=0)
    assert mol.nao == pmol.nao_nr()


def test_g16_route_basis_aliases() -> None:
    """Route parser accepts aliases (MC-311G, OldSDD, SEC, MIDI!, Def2SVPP, CBSB7)."""
    for kw, geom in [
        ("MC-311G", _H2),
        ("OldSDD", _NAH),
        ("SEC", _NAH),
        ("MIDI!", _H2),
        ("Def2SVPP", _H2),
        ("CBSB7", _H2),
        ("6-31G(d')", _H2O),
        ("6-31G(d',p')", _H2O),
        ("UGBS1P+", _H2),
    ]:
        gjf = f"#p hf/{kw}\n\ntest\n\n0 1\n" + geom.replace("; ", "\n") + "\n\n"
        res = gdft.g16.run(gjf)
        assert res.converged, f"g16 route failed for {kw}"
        assert res.e_tot < -0.5


@pytest.mark.parametrize(
    ("g16_name", "bse_name", "geom"),
    [
        ("4-31G", "4-31G", _H2O),
        ("6-21G", "6-21G", _H2O),
        ("6-31++G", "6-31++G", _H2O),
        ("6-31++G*", "6-31++G*", _H2O),
        ("6-31G(2df,p)", "6-31G(2df,p)", _H2O),
        ("6-31G(3df,3pd)", "6-31G(3df,3pd)", _H2O),
        ("6-311+G", "6-311+G", _H2O),
        ("6-311+G(2d,p)", "6-311+G(2d,p)", _H2O),
        ("6-311G(2df,2pd)", "6-311G(2df,2pd)", _H2O),
        ("6-311++G(3df,3pd)", "6-311++G(3df,3pd)", _H2O),
        ("cc-pV5Z", "cc-pV5Z", _H2),
        ("AUG-cc-pV5Z", "aug-cc-pV5Z", _H2),
        ("dAug-cc-pVDZ", "d-aug-cc-pVDZ", _H2O),
        ("SV", "Ahlrichs VDZ", _H2O),
        ("SVP", "Ahlrichs pVDZ", _H2O),
        ("Def2SVPP", "def2-SV(P)", _H2O),
        ("Def2QZVPPD", "def2-QZVPPD", _H2),
        ("D95", "DZ (Dunning-Hay)", _H2O),
        ("D95V", "SV (Dunning-Hay)", _H2O),
        ("MidiX", "MIDIX", _H2O),
        ("DGDZVP", "dgauss-dzvp", _H2O),
        ("DGDZVP2", "dgauss-dzvp2", _H2O),
        ("DGTZVP", "dgauss-tzvp", _H2O),
        ("UGBS", "UGBS", _H2),
    ],
)
def test_g16_basis_pyscf_oracle(g16_name: str, bse_name: str, geom: str) -> None:
    """Spot-check newly added G16 basis sets against matched PySCF DF-RHF oracle (< 1e-6 Ha)."""
    mol = gto.M(atom=geom, basis=g16_name)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-9
    e_gdft = mf.kernel()
    assert mf.converged

    els = sorted({tok.split()[0] for tok in geom.split(";")})
    pbasis = {
        el: pyscf_gto.basis.parse(bse.get_basis(bse_name, elements=[el], fmt="nwchem"))
        for el in els
    }
    aux_map = {
        "cc-pV5Z": "cc-pvqz-jkfit",
        "AUG-cc-pV5Z": "aug-cc-pvqz-jkfit",
        "dAug-cc-pVDZ": "aug-cc-pvtz-jkfit",
    }
    aux = aux_map.get(g16_name, "def2-universal-jkfit")
    pmol = pyscf_gto.M(atom=geom, basis=pbasis, verbose=0)
    pmf = pyscf_scf.RHF(pmol).density_fit(auxbasis=aux)
    pmf.conv_tol = 1e-11
    e_pyscf = pmf.kernel()
    assert pmf.converged
    assert mol.nao == pmol.nao_nr(), (
        f"nao mismatch for {g16_name}: {mol.nao} vs {pmol.nao_nr()}"
    )
    assert abs(e_gdft - e_pyscf) < 1e-6, (
        f"{g16_name}: gdft={e_gdft:.10f} vs pyscf={e_pyscf:.10f}"
    )
