"""Comprehensive in-memory point-group symmetry, orientation, SOAO, and SCF parity tests."""

from __future__ import annotations

import math

import gdft
import numpy as np
import pytest
from gdft import dft as gdft_dft
from gdft import gto as gdft_gto
from gdft import scf as gdft_scf
from gdft import symm as gdft_symm
from gdft.errors import GDFTValidationError
from pyscf import dft as pyscf_dft
from pyscf import gto as pyscf_gto
from pyscf import scf as pyscf_scf
from pyscf import symm as pyscf_symm

_BOHR_PER_ANG = 1.0 / 0.529177210903


def _ring(
    n: int, radius: float, z: float, phase: float = 0.0, el: str = "H"
) -> list[tuple[str, tuple[float, float, float]]]:
    return [
        (
            el,
            (
                radius * math.cos(phase + 2.0 * math.pi * k / n),
                radius * math.sin(phase + 2.0 * math.pi * k / n),
                z,
            ),
        )
        for k in range(n)
    ]


def _axis_rot(u: np.ndarray, angle: float) -> np.ndarray:
    u = u / np.linalg.norm(u)
    c, s = math.cos(angle), math.sin(angle)
    ux, uy, uz = u
    k_mat = np.array([[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]])
    return c * np.eye(3) + s * k_mat + (1.0 - c) * np.outer(u, u)


def _gen_group(gens: list[np.ndarray]) -> list[np.ndarray]:
    ops = [np.eye(3)]
    i = 0
    while i < len(ops):
        for g in gens:
            m = ops[i] @ g
            if not any(np.max(np.abs(m - o)) < 1e-6 for o in ops):
                ops.append(m)
        i += 1
    return ops


def _rand_se3(seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0.0:
        q[:, 0] *= -1.0
    t = rng.uniform(-3.0, 3.0, size=3)
    return q, t


def _xform_atoms(
    atoms: list[tuple[str, tuple[float, float, float]]],
    rot: np.ndarray,
    shift: np.ndarray,
) -> list[tuple[str, tuple[float, float, float]]]:
    return [
        (el, tuple((rot @ np.asarray(xyz, dtype=np.float64) + shift).tolist()))
        for el, xyz in atoms
    ]


def _build_all_point_group_cases() -> list[
    tuple[str, str, list[tuple[str, tuple[float, float, float]]]]
]:
    """Construct exact geometries spanning all molecular point groups."""
    phi = 0.5 * (1.0 + math.sqrt(5.0))
    c2z = np.diag([-1.0, -1.0, 1.0])
    c2x = np.diag([1.0, -1.0, -1.0])
    c3d = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    c4z = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    c5 = _axis_rot(np.array([0.0, 1.0, phi]), 2.0 * math.pi / 5.0)
    p0 = np.array([0.5, 1.1, 1.7])

    cases: list[tuple[str, str, list[tuple[str, tuple[float, float, float]]]]] = [
        ("atom_he", "SO3", [("He", (0.0, 0.0, 0.0))]),
        ("atom_ne", "SO3", [("Ne", (1.3, -0.7, 0.4))]),
        ("coov_hf", "Coov", [("H", (0.0, 0.0, 0.0)), ("F", (0.0, 0.0, 0.92))]),
        (
            "coov_hcn",
            "Coov",
            [("H", (0.0, 0.0, -1.06)), ("C", (0.0, 0.0, 0.0)), ("N", (0.0, 0.0, 1.15))],
        ),
        ("dooh_h2", "Dooh", [("H", (0.0, 0.0, -0.37)), ("H", (0.0, 0.0, 0.37))]),
        (
            "dooh_co2",
            "Dooh",
            [("C", (0.0, 0.0, 0.0)), ("O", (0.0, 0.0, 1.16)), ("O", (0.0, 0.0, -1.16))],
        ),
        (
            "c1_chfclbr",
            "C1",
            [
                ("C", (0.0, 0.0, 0.0)),
                ("H", (1.0, 0.0, 0.0)),
                ("F", (0.0, 1.3, 0.0)),
                ("Cl", (0.0, 0.0, 1.7)),
                ("Br", (-1.0, -1.0, -1.0)),
            ],
        ),
        (
            "ci_anti",
            "Ci",
            [
                ("C", (0.5, 0.2, 0.3)),
                ("C", (-0.5, -0.2, -0.3)),
                ("H", (1.2, -0.4, 0.8)),
                ("H", (-1.2, 0.4, -0.8)),
                ("F", (0.1, 1.5, -0.6)),
                ("F", (-0.1, -1.5, 0.6)),
            ],
        ),
        (
            "cs_hof",
            "Cs",
            [("O", (0.0, 0.0, 0.0)), ("H", (0.9, 0.5, 0.0)), ("F", (-1.1, 0.4, 0.0))],
        ),
    ]

    for n in (2, 3, 4, 5, 6):
        cases.append(
            (
                f"c{n}",
                f"C{n}",
                _ring(n, 1.5, 0.5, 0.0, "H") + _ring(n, 1.5, -0.5, 0.3, "F"),
            )
        )
        cases.append(
            (
                f"c{n}v",
                f"C{n}v",
                [("C", (0.0, 0.0, -0.5))] + _ring(n, 1.5, 0.5, 0.0, "H"),
            )
        )
        if n == 4:
            c4h_atoms = (
                _ring(4, 1.2, 0.5, 0.0, "C")
                + _ring(4, 1.2, -0.5, 0.0, "C")
                + _ring(4, 2.2, 0.5, 0.3, "H")
                + _ring(4, 2.2, -0.5, 0.3, "H")
            )
            cases.append(("c4h", "C4h", c4h_atoms))
        else:
            cases.append(
                (
                    f"c{n}h",
                    f"C{n}h",
                    _ring(n, 1.2, 0.0, 0.0, "C") + _ring(n, 2.2, 0.0, 0.3, "H"),
                )
            )
        cases.append(
            (
                f"d{n}",
                f"D{n}",
                _ring(n, 1.5, 0.5, 0.0, "H") + _ring(n, 1.5, -0.5, 0.3, "H"),
            )
        )
        if n == 2:
            d2h_atoms = [
                ("C", (0.0, 0.0, 0.67)),
                ("C", (0.0, 0.0, -0.67)),
                ("H", (0.0, 0.93, 1.24)),
                ("H", (0.0, -0.93, 1.24)),
                ("H", (0.0, 0.93, -1.24)),
                ("H", (0.0, -0.93, -1.24)),
            ]
            cases.append(("d2h", "D2h", d2h_atoms))
        else:
            cases.append(
                (
                    f"d{n}h",
                    f"D{n}h",
                    _ring(n, 1.4, 0.0, 0.0, "C") + _ring(n, 2.4, 0.0, 0.0, "H"),
                )
            )
        if n <= 5:
            cases.append(
                (
                    f"d{n}d",
                    f"D{n}d",
                    _ring(n, 1.5, 0.5, 0.0, "H")
                    + _ring(n, 1.5, -0.5, math.pi / n, "H"),
                )
            )

    for sn in (4, 6, 8):
        pts: list[tuple[str, tuple[float, float, float]]] = []
        for k in range(sn):
            ang = 2.0 * math.pi * k / sn
            sgn = 1.0 if k % 2 == 0 else -1.0
            pts.append(("H", (1.5 * math.cos(ang), 1.5 * math.sin(ang), 0.6 * sgn)))
            pts.append(
                (
                    "F",
                    (2.2 * math.cos(ang + 0.25), 2.2 * math.sin(ang + 0.25), 0.3 * sgn),
                )
            )
        cases.append((f"s{sn}", f"S{sn}", pts))

    cases.append(
        (
            "t_chiral",
            "T",
            [("H", tuple((g @ p0).tolist())) for g in _gen_group([c2z, c2x, c3d])],
        )
    )
    cases.append(
        (
            "td_ch4",
            "Td",
            [
                ("C", (0.0, 0.0, 0.0)),
                ("H", (1.0, 1.0, 1.0)),
                ("H", (1.0, -1.0, -1.0)),
                ("H", (-1.0, 1.0, -1.0)),
                ("H", (-1.0, -1.0, 1.0)),
            ],
        )
    )
    th_pts: list[tuple[str, tuple[float, float, float]]] = []
    for s1 in (-1.0, 1.0):
        for s2 in (-1.0, 1.0):
            th_pts.extend(
                [
                    ("H", (0.0, s1 * 1.0, s2 * 2.0)),
                    ("H", (s2 * 2.0, 0.0, s1 * 1.0)),
                    ("H", (s1 * 1.0, s2 * 2.0, 0.0)),
                ]
            )
    cases.append(("th_pyrito", "Th", th_pts))
    cases.append(
        (
            "o_chiral",
            "O",
            [("H", tuple((g @ p0).tolist())) for g in _gen_group([c4z, c3d])],
        )
    )
    cases.append(
        (
            "oh_sf6",
            "Oh",
            [
                ("S", (0.0, 0.0, 0.0)),
                ("F", (1.5, 0.0, 0.0)),
                ("F", (-1.5, 0.0, 0.0)),
                ("F", (0.0, 1.5, 0.0)),
                ("F", (0.0, -1.5, 0.0)),
                ("F", (0.0, 0.0, 1.5)),
                ("F", (0.0, 0.0, -1.5)),
            ],
        )
    )
    cases.append(
        (
            "i_chiral",
            "I",
            [("H", tuple((g @ p0).tolist())) for g in _gen_group([c2z, c3d, c5])],
        )
    )
    ih_pts: list[tuple[str, tuple[float, float, float]]] = []
    for s1 in (-1.0, 1.0):
        for s2 in (-1.0, 1.0):
            ih_pts.extend(
                [
                    ("H", (0.0, s1 * 1.0, s2 * phi)),
                    ("H", (s2 * phi, 0.0, s1 * 1.0)),
                    ("H", (s1 * 1.0, s2 * phi, 0.0)),
                ]
            )
    cases.append(("ih_icosa", "Ih", ih_pts))
    return cases


_ALL_PG_CASES = _build_all_point_group_cases()


@pytest.mark.parametrize(
    ("case_name", "expected", "atoms"), _ALL_PG_CASES, ids=[c[0] for c in _ALL_PG_CASES]
)
def test_pg_oracle_and_se3_invariance(
    case_name: str,
    expected: str,
    atoms: list[tuple[str, tuple[float, float, float]]],
) -> None:
    """Verify exact PySCF oracle parity and SO(3)+translation invariance across all point groups."""
    spin = sum(pyscf_gto.charge(el) for el, _ in atoms) % 2
    pm = pyscf_gto.Mole(atom=atoms, basis="sto-3g", spin=spin, verbose=0).build()
    gp_pyscf, _, _ = pyscf_symm.detect_symm(pm._atom)
    assert gp_pyscf == expected, (
        f"{case_name}: PySCF returned {gp_pyscf}, expected {expected}"
    )

    gp_gdft, orig, axes = gdft_symm.detect_symm(atoms)
    assert gp_gdft == expected, (
        f"{case_name}: gdft returned {gp_gdft}, expected {expected}"
    )
    assert np.allclose(axes @ axes.T, np.eye(3), atol=1e-12)
    assert abs(float(np.linalg.det(axes)) - 1.0) < 1e-12

    # Arbitrary random 3D rotation + translation via both symm.detect_symm and symm.geom.detect_symm
    seed = sum(ord(ch) for ch in case_name) + 17
    rot, shift_ang = _rand_se3(seed)
    ratoms = _xform_atoms(atoms, rot, shift_ang)
    gp_rot, orig_rot, axes_rot = gdft_symm.geom.detect_symm(ratoms)
    assert gp_rot == expected, (
        f"{case_name} rotated: gdft returned {gp_rot}, expected {expected}"
    )
    assert np.allclose(axes_rot @ axes_rot.T, np.eye(3), atol=1e-12)
    assert abs(float(np.linalg.det(axes_rot)) - 1.0) < 1e-12
    assert np.allclose(orig_rot, rot @ orig + shift_ang * _BOHR_PER_ANG, atol=1e-9)

    if expected in ("Coov", "Dooh"):
        xyz_bohr = (
            np.array([xyz for _, xyz in ratoms], dtype=np.float64) * _BOHR_PER_ANG
        )
        std = (xyz_bohr - orig_rot) @ axes_rot.T
        assert float(np.max(np.abs(std[:, :2]))) < 1e-9


def test_pg_odd_electron_and_heavy_elements() -> None:
    """Verify raw atom specs work without basis/spin restrictions, including radicals and heavy elements."""
    for atoms, expected in [
        ("O 0 0 0; H 0 0 0.97", "Coov"),
        ("N 0 0 0", "SO3"),
        ("Au 0 0 0", "SO3"),
        (
            [("U", (0.0, 0.0, 0.0)), ("O", (0.0, 0.0, 1.78)), ("O", (0.0, 0.0, -1.78))],
            "Dooh",
        ),
        (
            [
                ("C", (0.0, 0.0, 0.0)),
                ("H", (1.08, 0.0, 0.0)),
                ("H", (-0.54, 0.935307436, 0.0)),
                ("H", (-0.54, -0.935307436, 0.0)),
            ],
            "D3h",
        ),
    ]:
        gp, _, _ = gdft_symm.detect_symm(atoms)
        assert gp == expected


def test_pg_perturbation_tolerance_and_element_sensitivity() -> None:
    """Verify symmetry-breaking perturbations, tolerance control, and element substitution."""
    h2o_broken = [
        ("O", (0.0, 0.0, 0.0)),
        ("H", (0.0, -0.757, 0.587)),
        ("H", (0.0, 0.757, 0.610)),
    ]
    gp_tight, _, _ = gdft_symm.detect_symm(h2o_broken, tol=2e-4)
    assert gp_tight == "Cs"
    gp_loose, _, _ = gdft_symm.detect_symm(h2o_broken, tol=0.1)
    assert gp_loose == "C2v"

    h2o_c1 = [
        ("O", (0.0, 0.0, 0.0)),
        ("H", (0.0, -0.757, 0.587)),
        ("H", (0.02, 0.77, 0.61)),
        ("F", (0.5, -0.3, -1.1)),
    ]
    assert gdft_symm.detect_symm(h2o_c1, tol=2e-4)[0] == "C1"

    # Element substitution ladder: CH4 (Td) -> CH3F (C3v) -> CH2FCl (Cs) -> CHFClBr (C1)
    tet = [(1.0, 1.0, 1.0), (1.0, -1.0, -1.0), (-1.0, 1.0, -1.0), (-1.0, -1.0, 1.0)]
    assert (
        gdft_symm.detect_symm([("C", (0.0, 0.0, 0.0))] + [("H", p) for p in tet])[0]
        == "Td"
    )
    assert (
        gdft_symm.detect_symm(
            [("C", (0.0, 0.0, 0.0)), ("F", tet[0])] + [("H", p) for p in tet[1:]]
        )[0]
        == "C3v"
    )
    assert (
        gdft_symm.detect_symm(
            [
                ("C", (0.0, 0.0, 0.0)),
                ("F", tet[0]),
                ("Cl", tet[1]),
                ("H", tet[2]),
                ("H", tet[3]),
            ]
        )[0]
        == "Cs"
    )
    assert (
        gdft_symm.detect_symm(
            [
                ("C", (0.0, 0.0, 0.0)),
                ("F", tet[0]),
                ("Cl", tet[1]),
                ("Br", tet[2]),
                ("H", tet[3]),
            ]
        )[0]
        == "C1"
    )


def test_subgroup_and_geom_helpers() -> None:
    """Verify Abelian subgroup reduction and geom utility helpers."""
    eye = np.eye(3)
    for full, abel in [
        ("SO3", "D2h"),
        ("Dooh", "D2h"),
        ("Oh", "D2h"),
        ("Ih", "D2h"),
        ("Th", "D2h"),
        ("D6h", "D2h"),
        ("Coov", "C2v"),
        ("Td", "C2v"),
        ("D3h", "C2v"),
        ("T", "D2"),
        ("O", "D2"),
        ("I", "D2"),
        ("D3d", "C2h"),
        ("C3v", "Cs"),
        ("S4", "C2"),
        ("S6", "Ci"),
        ("C1", "C1"),
    ]:
        sub, sub_ax = gdft_symm.subgroup(full, eye)
        assert sub == abel
        assert sub_ax.shape == (3, 3)

    atoms = [
        ("O", (0.0, 0.0, 0.0)),
        ("H", (0.0, -0.757, 0.587)),
        ("H", (0.0, 0.757, 0.587)),
    ]
    shifted = gdft_symm.geom.shift_atom(atoms, np.array([1.0, -2.0, 0.5]))
    back = gdft_symm.geom.shift_atom(shifted, np.array([-1.0, 2.0, -0.5]))
    assert gdft_symm.geom.same_mol(atoms, back)
    assert not gdft_symm.geom.same_mol(atoms, shifted)


@pytest.mark.parametrize(
    ("name", "atoms", "basis", "cart"),
    [
        (
            "h2o_c2v_sph",
            [
                ("O", (0.0, 0.0, 0.0)),
                ("H", (0.0, -0.757, 0.587)),
                ("H", (0.0, 0.757, 0.587)),
            ],
            "def2-svp",
            False,
        ),
        (
            "h2o_c2v_cart",
            [
                ("O", (0.0, 0.0, 0.0)),
                ("H", (0.0, -0.757, 0.587)),
                ("H", (0.0, 0.757, 0.587)),
            ],
            "6-31g*",
            True,
        ),
        (
            "c2h4_d2h_sph",
            [
                ("C", (0.0, 0.0, 0.67)),
                ("C", (0.0, 0.0, -0.67)),
                ("H", (0.0, 0.93, 1.24)),
                ("H", (0.0, -0.93, 1.24)),
                ("H", (0.0, 0.93, -1.24)),
                ("H", (0.0, -0.93, -1.24)),
            ],
            "sto-3g",
            False,
        ),
        (
            "hof_cs_sph",
            [("O", (0.0, 0.0, 0.0)), ("H", (0.9, 0.5, 0.0)), ("F", (-1.1, 0.4, 0.0))],
            "sto-3g",
            False,
        ),
    ],
)
def test_soao_label_and_symmetrize_rotated(
    name: str,
    atoms: list[tuple[str, tuple[float, float, float]]],
    basis: str,
    cart: bool,
) -> None:
    """Verify SALC/SOAO block-diagonality, label_orb_symm parity, and symmetrize_orb in arbitrary 3D rotation."""
    rot, shift = _rand_se3(sum(ord(ch) for ch in name) + 99)
    ratoms = _xform_atoms(atoms, rot, shift)

    mol = gdft_gto.Mole(atom=ratoms, basis=basis, cart=cart, symmetry=True).build()
    ovlp = mol.intor("int1e_ovlp")
    blocks, irrep_names = gdft_symm.symm_orb(mol, s=ovlp)
    blocks_id, irrep_ids = gdft_symm.symm_adapted_basis(mol, s=ovlp)
    assert len(blocks) == len(irrep_names) == len(blocks_id) == len(irrep_ids)
    assert sum(b.shape[1] for b in blocks) == mol.nao_nr()

    # Verify exact block-diagonality of U_so^T S U_so across distinct irreps
    for i, bi in enumerate(blocks):
        for j in range(i + 1, len(blocks)):
            cross = bi.T @ ovlp @ blocks[j]
            assert float(np.max(np.abs(cross))) < 1e-9

    # Verify RHF MOs pass check=True and match PySCF irrep labels
    mf = gdft_scf.RHF(mol)
    mf.kernel()
    lbls_gdft = gdft_symm.label_orb_symm(
        mol, irrep_names, blocks, mf.mo_coeff, s=ovlp, check=True, tol=1e-5
    )

    pm = pyscf_gto.M(atom=ratoms, basis=basis, cart=cart, symmetry=True, verbose=0)
    pmf = pyscf_scf.RHF(pm)
    pmf.kernel()
    lbls_pyscf = list(
        pyscf_symm.label_orb_symm(pm, pm.irrep_name, pm.symm_orb, pmf.mo_coeff)
    )
    assert lbls_gdft == lbls_pyscf

    # Verify check=True rejects an intentionally symmetry-mixed orbital, and symmetrize_orb repairs it
    if len(set(lbls_gdft)) >= 2:
        idx0 = 0
        idx1 = next(k for k, lbl in enumerate(lbls_gdft) if lbl != lbls_gdft[idx0])
        mixed = mf.mo_coeff.copy()
        v = mixed[:, idx0] + 0.5 * mixed[:, idx1]
        v /= math.sqrt(float(v @ ovlp @ v))
        mixed[:, idx0] = v
        with pytest.raises(GDFTValidationError):
            gdft_symm.label_orb_symm(
                mol, irrep_names, blocks, mixed, s=ovlp, check=True, tol=1e-5
            )
        repaired = gdft_symm.symmetrize_orb(mol, mixed, s=ovlp)
        repaired_lbls = gdft_symm.label_orb_symm(
            mol, irrep_names, blocks, repaired, s=ovlp, check=True, tol=1e-5
        )
        assert repaired_lbls[idx0] == lbls_gdft[idx0]
        assert abs(float(repaired[:, idx0] @ ovlp @ repaired[:, idx0]) - 1.0) < 1e-12


@pytest.mark.parametrize(
    ("name", "atoms", "basis", "xc"),
    [
        ("h2o_rhf", "O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587", "def2-svp", None),
        ("h2o_pbe", "O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587", "def2-svp", "pbe"),
        (
            "c2h4_rhf",
            "C 0 0 0.67; C 0 0 -0.67; H 0 0.93 1.24; H 0 -0.93 1.24; H 0 0.93 -1.24; H 0 -0.93 -1.24",
            "sto-3g",
            None,
        ),
        ("co2_rhf", "C 0 0 0; O 0 0 1.16; O 0 0 -1.16", "sto-3g", None),
        (
            "ch4_rhf",
            "C 0 0 0; H 0.63 0.63 0.63; H 0.63 -0.63 -0.63; H -0.63 0.63 -0.63; H -0.63 -0.63 0.63",
            "sto-3g",
            None,
        ),
    ],
)
def test_mole_symmetry_scf_energy_parity(
    name: str, atoms: str, basis: str, xc: str | None
) -> None:
    """Verify Mole(symmetry=True) SCF energy parity against symmetry=False (< 1e-8 Ha) and PySCF."""
    m_nosym = gdft_gto.Mole(atom=atoms, basis=basis, symmetry=False).build()
    m_sym = gdft_gto.Mole(atom=atoms, basis=basis, symmetry=True).build()
    pm = pyscf_gto.M(atom=atoms, basis=basis, symmetry=True, verbose=0)

    if xc is None:
        mf_nosym = gdft_scf.RHF(m_nosym)
        mf_sym = gdft_scf.RHF(m_sym)
        pmf = pyscf_scf.RHF(pm).density_fit(auxbasis="def2-universal-jkfit")
        tol_pyscf = 1e-6
    else:
        mf_nosym = gdft_dft.RKS(m_nosym, xc=xc)
        mf_sym = gdft_dft.RKS(m_sym, xc=xc)
        pmf = pyscf_dft.RKS(pm, xc=xc)
        tol_pyscf = 1e-4

    e_nosym = float(mf_nosym.kernel())
    e_sym = float(mf_sym.kernel())
    e_pyscf = float(pmf.kernel())

    assert abs(e_sym - e_nosym) < 1e-8, (
        f"{name}: |E(sym)-E(nosym)|={abs(e_sym - e_nosym):.3e}"
    )
    assert abs(e_sym - e_pyscf) < tol_pyscf, (
        f"{name}: |E(gdft)-E(pyscf)|={abs(e_sym - e_pyscf):.3e}"
    )
    assert gdft.symm.detect_symm(m_sym)[0] == pyscf_symm.detect_symm(pm._atom)[0]
