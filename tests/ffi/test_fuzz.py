"""Comprehensive Hypothesis property-based differential & adversarial fuzz suite for g16/gdft vs PySCF."""

from __future__ import annotations

import math
import os
import pathlib as P
import sys
from typing import Any

import numpy as np
import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st
from pyscf import cc as pcc
from pyscf import dft as pdft
from pyscf import gto as pgto
from pyscf import mp as pmp
from pyscf import scf as pscf
from pyscf import tdscf as ptd
from pyscf.hessian import thermo as pthermo

sys.path.insert(0, str(P.Path(__file__).resolve().parents[2] / "ffi" / "python"))

from gdft import GDFTValidationError, g16, gto, pgauss, scf

HA_TO_EV = 27.211386245988
BOHR_TO_ANG = 0.529177210903

# Configurable sweep depth via GDFT_FUZZ_EXAMPLES (fast deterministic CI default, zero disk DB)
_BASE_EXAMPLES = max(1, int(os.environ.get("GDFT_FUZZ_EXAMPLES", "12")))
_ADV_EXAMPLES = max(10, int(os.environ.get("GDFT_FUZZ_ADV_EXAMPLES", "60")))

_SETTINGS_DIFF = settings(
    max_examples=_BASE_EXAMPLES,
    derandomize=True,
    deadline=None,
    database=None,
    suppress_health_check=[HealthCheck.too_slow],
)
_SETTINGS_SMALL = settings(
    max_examples=max(4, _BASE_EXAMPLES // 2),
    derandomize=True,
    deadline=None,
    database=None,
    suppress_health_check=[HealthCheck.too_slow],
)
_SETTINGS_ADV = settings(
    max_examples=_ADV_EXAMPLES,
    derandomize=True,
    deadline=None,
    database=None,
    suppress_health_check=[HealthCheck.too_slow],
)

# Curated small molecules: (name, charge, mult, [(sym, (x, y, z)), ...]) in Angstrom
_CLOSED_MOLS: list[
    tuple[str, int, int, list[tuple[str, tuple[float, float, float]]]]
] = [
    ("H2", 0, 1, [("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 0.74))]),
    ("LiH", 0, 1, [("Li", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 1.595))]),
    ("HF", 0, 1, [("F", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 0.917))]),
    (
        "H2O",
        0,
        1,
        [
            ("O", (0.0, 0.0, 0.1173)),
            ("H", (0.0, 0.7572, -0.4692)),
            ("H", (0.0, -0.7572, -0.4692)),
        ],
    ),
    (
        "NH3",
        0,
        1,
        [
            ("N", (0.0, 0.0, 0.1165)),
            ("H", (0.0, 0.9397, -0.2718)),
            ("H", (0.8138, -0.4699, -0.2718)),
            ("H", (-0.8138, -0.4699, -0.2718)),
        ],
    ),
    (
        "CH4",
        0,
        1,
        [
            ("C", (0.0, 0.0, 0.0)),
            ("H", (0.6291, 0.6291, 0.6291)),
            ("H", (-0.6291, -0.6291, 0.6291)),
            ("H", (-0.6291, 0.6291, -0.6291)),
            ("H", (0.6291, -0.6291, -0.6291)),
        ],
    ),
    ("CO", 0, 1, [("C", (0.0, 0.0, 0.0)), ("O", (0.0, 0.0, 1.128))]),
    (
        "H2CO",
        0,
        1,
        [
            ("C", (0.0, 0.0, -0.53)),
            ("O", (0.0, 0.0, 0.68)),
            ("H", (0.0, 0.94, -1.12)),
            ("H", (0.0, -0.94, -1.12)),
        ],
    ),
    ("F-", -1, 1, [("F", (0.0, 0.0, 0.0))]),
]

_OPEN_MOLS: list[tuple[str, int, int, list[tuple[str, tuple[float, float, float]]]]] = [
    ("OH", 0, 2, [("O", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 0.97))]),
    (
        "H2O+",
        1,
        2,
        [
            ("O", (0.0, 0.0, 0.1173)),
            ("H", (0.0, 0.7572, -0.4692)),
            ("H", (0.0, -0.7572, -0.4692)),
        ],
    ),
]

_ALL_MOLS = _CLOSED_MOLS + _OPEN_MOLS

_MULTI_ATOM_CLOSED = [m for m in _CLOSED_MOLS if len(m[3]) >= 2]
_SMALL_GRAD_MOLS = [m for m in _CLOSED_MOLS if m[0] in ("H2", "LiH", "HF", "H2O", "CO")]
_POLAR_MOLS = [m for m in _CLOSED_MOLS if m[0] in ("LiH", "HF", "H2O", "NH3")]

_DFT_PYSCF_MAP = {
    "PBE": "pbe",
    "BLYP": "blyp",
    "SVWN": "svwn",
    "TPSS": "tpss",
    "B3LYP": "b3lyp",
    "PBE0": "pbe0",
    "CAM-B3LYP": "cam-b3lyp",
}

_SCF_METHODS = [
    "HF",
    "UHF",
    "ROHF",
    "PBE",
    "BLYP",
    "SVWN",
    "TPSS",
    "B3LYP",
    "PBE0",
    "CAM-B3LYP",
    "wB97X-D",
]
_BASES = ["STO-3G", "3-21G", "6-31G", "6-31G(d)", "def2-SVP"]
_ROUTE_PREFIXES = ["#", "#P", "#N", "#T", "#p", "#n", "#t"]

_Z_MAP = {"H": 1, "Li": 3, "C": 6, "N": 7, "O": 8, "F": 9}


def _rotation_matrix(alpha: float, beta: float, gamma: float) -> np.ndarray:
    """Build a proper SO(3) rotation matrix from ZYZ Euler angles."""
    ca, sa = math.cos(alpha), math.sin(alpha)
    cb, sb = math.cos(beta), math.sin(beta)
    cg, sg = math.cos(gamma), math.sin(gamma)
    rz1 = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])
    ry = np.array([[cb, 0.0, sb], [0.0, 1.0, 0.0], [-sb, 0.0, cb]])
    rz2 = np.array([[cg, -sg, 0.0], [sg, cg, 0.0], [0.0, 0.0, 1.0]])
    return rz1 @ ry @ rz2


def _mix_case(s: str, mask: int) -> str:
    """Deterministically randomize ASCII casing of a route token."""
    out = []
    for i, ch in enumerate(s):
        if ch.isalpha():
            out.append(ch.lower() if ((mask >> (i % 16)) & 1) else ch.upper())
        else:
            out.append(ch)
    return "".join(out)


def _format_gjf(
    route: str,
    charge: int,
    mult: int,
    atoms: list[tuple[str, tuple[float, float, float]]],
    title: str = "fuzz",
) -> str:
    lines = ["%NProcShared=2", route, "", title, "", f"{charge} {mult}"]
    for sym, (x, y, z) in atoms:
        lines.append(f"{sym:2s} {x:14.8f} {y:14.8f} {z:14.8f}")
    lines.append("")
    return "\n".join(lines) + "\n"


def _to_pyscf_atom(
    atoms: list[tuple[str, tuple[float, float, float]]],
) -> list[tuple[str, tuple[float, float, float]]]:
    return [(sym, (float(x), float(y), float(z))) for sym, (x, y, z) in atoms]


def _is_cart_basis(basis: str) -> bool:
    return basis.lower() in ("6-31g(d)", "6-31g*", "6-31g(d,p)", "6-31g**")


def _n_core_gaussian(atoms: list[tuple[str, tuple[float, float, float]]]) -> int:
    """Number of frozen core orbitals in Gaussian default FC for 1st/2nd-row atoms."""
    return sum(1 for sym, _ in atoms if _Z_MAP[sym] >= 3)


@st.composite
def st_perturbed_mol(
    draw: st.DrawFn,
    pool: list[
        tuple[str, int, int, list[tuple[str, tuple[float, float, float]]]]
    ] = _ALL_MOLS,
    allow_transform: bool = True,
) -> tuple[str, int, int, list[tuple[str, tuple[float, float, float]]]]:
    """Generate a valid perturbed molecule with optional SO(3) rotation and translation."""
    name, charge, mult, base_atoms = draw(st.sampled_from(pool))
    syms = [a[0] for a in base_atoms]
    xyz = np.array([a[1] for a in base_atoms], dtype=np.float64)

    # Uniform bond-length scaling +/- 6% + small per-atom jitter keeping atoms well separated
    scale = draw(
        st.floats(min_value=0.94, max_value=1.06, allow_nan=False, allow_infinity=False)
    )
    xyz = xyz * scale
    if len(syms) >= 2:
        for i in range(len(syms)):
            dx = draw(
                st.floats(
                    min_value=-0.03,
                    max_value=0.03,
                    allow_nan=False,
                    allow_infinity=False,
                )
            )
            dy = draw(
                st.floats(
                    min_value=-0.03,
                    max_value=0.03,
                    allow_nan=False,
                    allow_infinity=False,
                )
            )
            dz = draw(
                st.floats(
                    min_value=-0.03,
                    max_value=0.03,
                    allow_nan=False,
                    allow_infinity=False,
                )
            )
            xyz[i] += np.array([dx, dy, dz])

    if allow_transform:
        rot = _rotation_matrix(
            draw(
                st.floats(
                    min_value=0.0,
                    max_value=2.0 * math.pi,
                    allow_nan=False,
                    allow_infinity=False,
                )
            ),
            draw(
                st.floats(
                    min_value=0.0,
                    max_value=math.pi,
                    allow_nan=False,
                    allow_infinity=False,
                )
            ),
            draw(
                st.floats(
                    min_value=0.0,
                    max_value=2.0 * math.pi,
                    allow_nan=False,
                    allow_infinity=False,
                )
            ),
        )
        trans = np.array(
            [
                draw(
                    st.floats(
                        min_value=-4.0,
                        max_value=4.0,
                        allow_nan=False,
                        allow_infinity=False,
                    )
                ),
                draw(
                    st.floats(
                        min_value=-4.0,
                        max_value=4.0,
                        allow_nan=False,
                        allow_infinity=False,
                    )
                ),
                draw(
                    st.floats(
                        min_value=-4.0,
                        max_value=4.0,
                        allow_nan=False,
                        allow_infinity=False,
                    )
                ),
            ]
        )
        xyz = xyz @ rot.T + trans

    atoms = [(s, (float(p[0]), float(p[1]), float(p[2]))) for s, p in zip(syms, xyz)]
    return name, charge, mult, atoms


def _pyscf_scf(
    atoms: list[tuple[str, tuple[float, float, float]]],
    charge: int,
    mult: int,
    method: str,
    basis: str,
) -> Any:
    """Run matching PySCF DF-SCF/DFT oracle and return converged mf object."""
    pmol = pgto.M(
        atom=_to_pyscf_atom(atoms),
        basis=basis,
        charge=charge,
        spin=mult - 1,
        cart=_is_cart_basis(basis),
        verbose=0,
    )
    mu = method.upper()
    if mu == "HF":
        mf = (pscf.UHF(pmol) if mult > 1 else pscf.RHF(pmol)).density_fit(
            auxbasis="def2-universal-jkfit"
        )
    elif mu == "UHF":
        mf = pscf.UHF(pmol).density_fit(auxbasis="def2-universal-jkfit")
    elif mu == "ROHF":
        mf = pscf.ROHF(pmol).density_fit(auxbasis="def2-universal-jkfit")
    elif mu in _DFT_PYSCF_MAP:
        xc = _DFT_PYSCF_MAP[mu]
        mf = (pdft.UKS(pmol, xc=xc) if mult > 1 else pdft.RKS(pmol, xc=xc)).density_fit(
            auxbasis="def2-universal-jkfit"
        )
        mf.grids.level = 4
    else:
        return None
    mf.conv_tol = 1e-10
    mf.max_cycle = 150
    mf.kernel()
    return mf


def _assert_pgauss_roundtrip(res: g16.G16Result) -> dict[str, Any]:
    """Verify g16.run() result parses cleanly through compiled C11 pgauss."""
    assert res.converged is True
    assert res.e_tot is not None and math.isfinite(res.e_tot)
    parsed = res.parse()
    assert parsed["status"]["state"] == "complete"
    assert len(parsed["jobs"]) >= 1
    assert parsed["jobs"][-1]["normal_termination"] is True
    return parsed


# ---------------------------------------------------------------------------
# Axis A — Valid-Input Differential Fuzzing (g16 + gdft vs PySCF Oracle)
# ---------------------------------------------------------------------------


@_SETTINGS_DIFF
@given(
    mol_spec=st_perturbed_mol(_ALL_MOLS, allow_transform=True),
    method=st.sampled_from(_SCF_METHODS),
    basis=st.sampled_from(_BASES),
    prefix=st.sampled_from(_ROUTE_PREFIXES),
    case_mask=st.integers(min_value=0, max_value=65535),
    use_tight=st.booleans(),
)
def test_fuzz_g16_scf_and_dft_vs_pyscf(
    mol_spec: tuple[str, int, int, list[tuple[str, tuple[float, float, float]]]],
    method: str,
    basis: str,
    prefix: str,
    case_mask: int,
    use_tight: bool,
) -> None:
    """Fuzz perturbed/rotated molecules across HF/UHF/ROHF/DFT + bases + route casing vs PySCF."""
    _name, charge, mult, atoms = mol_spec
    # Known bug pinned in test_known_bug_oh_uks_scf_oscillation_and_normal_term:
    assume(not (_name == "OH" and method in _DFT_PYSCF_MAP))
    meth_tok = _mix_case(method, case_mask)
    basis_tok = _mix_case(basis, case_mask >> 3)
    extra = " SCF=Tight" if use_tight else ""
    route = f"{prefix} {meth_tok}/{basis_tok} SP NoSymm{extra}"
    gjf = _format_gjf(route, charge, mult, atoms)

    # 1. C11 g16.parse() roundtrip
    job = g16.parse(gjf)
    assert job.natm == len(atoms)
    assert job.charge == charge
    assert job.mult == mult

    # 2. In-memory g16.run() + pgauss roundtrip
    res = g16.run(gjf)
    parsed = _assert_pgauss_roundtrip(res)

    # 3. Differential oracle comparison against PySCF DF
    pmf = _pyscf_scf(atoms, charge, mult, method, basis)
    if pmf is not None and pmf.converged:
        tol = 2e-5 if method.upper() in ("HF", "UHF", "ROHF") else 2.5e-4
        diff = abs(res.e_tot - float(pmf.e_tot))
        assert diff < tol, (
            f"E_tot mismatch for {method}/{basis} ({_name}, q={charge}, m={mult}): "
            f"g16={res.e_tot:.10f} pyscf={pmf.e_tot:.10f} diff={diff:.3e}"
        )

        # Dipole norm check for neutral multi-atom molecules
        pops = parsed["jobs"][-1].get("populations") or []
        if charge == 0 and len(atoms) >= 2 and pops and pops[-1].get("dipole"):
            dip_g = np.asarray(pops[-1]["dipole"][:3], dtype=np.float64)
            dip_p = np.asarray(pmf.dip_moment(verbose=0), dtype=np.float64)
            dip_diff = float(np.linalg.norm(dip_g - dip_p))
            assert dip_diff < 5e-2, (
                f"Dipole mismatch for {method}/{basis}: g16={dip_g} pyscf={dip_p}"
            )


@_SETTINGS_SMALL
@given(
    mol_spec=st_perturbed_mol(_SMALL_GRAD_MOLS, allow_transform=False),
    method=st.sampled_from(["HF", "PBE", "B3LYP"]),
    basis=st.sampled_from(["STO-3G", "def2-SVP"]),
    alpha=st.floats(
        min_value=0.0, max_value=2.0 * math.pi, allow_nan=False, allow_infinity=False
    ),
    beta=st.floats(
        min_value=0.0, max_value=math.pi, allow_nan=False, allow_infinity=False
    ),
    gamma=st.floats(
        min_value=0.0, max_value=2.0 * math.pi, allow_nan=False, allow_infinity=False
    ),
    tx=st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
    ty=st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
    tz=st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
)
def test_fuzz_rotational_and_translational_invariance(
    mol_spec: tuple[str, int, int, list[tuple[str, tuple[float, float, float]]]],
    method: str,
    basis: str,
    alpha: float,
    beta: float,
    gamma: float,
    tx: float,
    ty: float,
    tz: float,
) -> None:
    """Verify exact translational & rotational invariance of g16 energies."""
    _name, charge, mult, atoms = mol_spec
    syms = [a[0] for a in atoms]
    xyz = np.array([a[1] for a in atoms], dtype=np.float64)
    rot = _rotation_matrix(alpha, beta, gamma)
    trans = np.array([tx, ty, tz], dtype=np.float64)

    xyz_t = xyz + trans
    xyz_rt = xyz @ rot.T + trans

    def _run(coords: np.ndarray) -> float:
        at = [
            (s, (float(p[0]), float(p[1]), float(p[2]))) for s, p in zip(syms, coords)
        ]
        r = g16.run(
            _format_gjf(f"#P {method}/{basis} SP NoSymm SCF=Tight", charge, mult, at)
        )
        _assert_pgauss_roundtrip(r)
        assert r.e_tot is not None
        return r.e_tot

    e0 = _run(xyz)
    e_t = _run(xyz_t)
    e_rt = _run(xyz_rt)

    # Pure translation must be invariant to < 1e-8 Ha for both HF and DFT
    assert abs(e_t - e0) < 1e-8, (
        f"Translational invariance failed ({method}/{basis}): |{e_t} - {e0}| = {abs(e_t - e0):.3e}"
    )
    # Rotation + translation: HF < 1e-8 Ha; DFT atomic Lebedev grid has small lab-frame grid quadrature noise (< 2e-5 Ha)
    rot_tol = 1e-8 if method == "HF" else 2e-5
    assert abs(e_rt - e0) < rot_tol, (
        f"Rotational invariance failed ({method}/{basis}): |{e_rt} - {e0}| = {abs(e_rt - e0):.3e}"
    )


@_SETTINGS_SMALL
@given(
    mol_spec=st_perturbed_mol(_SMALL_GRAD_MOLS, allow_transform=True),
    method=st.sampled_from(["HF", "PBE", "B3LYP"]),
    basis=st.sampled_from(["STO-3G", "3-21G"]),
)
def test_fuzz_grad_hessian_freq_vs_pyscf(
    mol_spec: tuple[str, int, int, list[tuple[str, tuple[float, float, float]]]],
    method: str,
    basis: str,
) -> None:
    """Fuzz nuclear gradients (Force), analytic Hessians, and harmonic frequencies (Freq) vs PySCF."""
    _name, charge, mult, atoms = mol_spec

    # 1. Force (nuclear gradient = -force) via g16.run vs PySCF
    res_f = g16.run(
        _format_gjf(f"#P {method}/{basis} Force NoSymm", charge, mult, atoms)
    )
    parsed_f = _assert_pgauss_roundtrip(res_f)
    forces_list = parsed_f["jobs"][-1].get("forces") or []
    assert len(forces_list) >= 1
    grad_g16 = -np.asarray(forces_list[-1]["vectors"], dtype=np.float64)

    pmf = _pyscf_scf(atoms, charge, mult, method, basis)
    assert pmf is not None and pmf.converged
    grad_p = np.asarray(pmf.nuc_grad_method().kernel(), dtype=np.float64)
    max_gdiff = float(np.max(np.abs(grad_g16 - grad_p)))
    assert max_gdiff < 5e-4, (
        f"Gradient mismatch ({method}/{basis}, {_name}): max_diff={max_gdiff:.3e}"
    )

    # 2. Analytic Hessian (gdft Python API) + Harmonic Frequencies (g16 Freq) vs PySCF for HF/STO-3G
    if method == "HF" and basis == "STO-3G":
        gmol = gto.M(
            atom=_to_pyscf_atom(atoms), basis=basis, charge=charge, spin=mult - 1
        )
        gmf = scf.RHF(gmol, nthreads=2).density_fit().run()
        h_g = np.asarray(gmf.Hessian().kernel(), dtype=np.float64)
        h_p = np.asarray(pmf.Hessian().kernel(), dtype=np.float64)
        max_hdiff = float(np.max(np.abs(h_g - h_p)))
        assert max_hdiff < 5e-4, f"Hessian mismatch ({_name}): max_diff={max_hdiff:.3e}"

        res_fr = g16.run(
            _format_gjf(f"#P {method}/{basis} Freq NoSymm", charge, mult, atoms)
        )
        _assert_pgauss_roundtrip(res_fr)
        ha_p = pthermo.harmonic_analysis(pmf.mol, h_p)
        freqs_p = np.sort(np.real(ha_p["freq_wavenumber"]))
        freqs_g = np.sort(np.asarray(res_fr.frequencies, dtype=np.float64))
        assert freqs_g.size == freqs_p.size
        max_fdiff = float(np.max(np.abs(freqs_g - freqs_p)))
        assert max_fdiff < 5.0, (
            f"Frequency mismatch ({_name}): g16={freqs_g} pyscf={freqs_p} diff={max_fdiff:.2f}"
        )


@_SETTINGS_SMALL
@given(
    mol_spec=st_perturbed_mol(_SMALL_GRAD_MOLS, allow_transform=False),
    method=st.sampled_from(["MP2", "CCSD", "CCSD(T)", "TDA", "TD"]),
    basis=st.sampled_from(["STO-3G", "3-21G"]),
)
def test_fuzz_posthf_and_td_vs_pyscf(
    mol_spec: tuple[str, int, int, list[tuple[str, tuple[float, float, float]]]],
    method: str,
    basis: str,
) -> None:
    """Fuzz MP2, CCSD, CCSD(T), TDA, and TD excited states via g16 vs PySCF DF oracle."""
    _name, charge, mult, atoms = mol_spec
    pmol = pgto.M(
        atom=_to_pyscf_atom(atoms), basis=basis, charge=charge, spin=mult - 1, verbose=0
    )
    pmf = pscf.RHF(pmol).density_fit(auxbasis="def2-universal-jkfit")
    pmf.conv_tol = 1e-10
    pmf.kernel()
    assert pmf.converged

    if method in ("MP2", "CCSD", "CCSD(T)"):
        # Known Bug #4 pinned in test_known_bug_co_ccsd_4mha_discrepancy:
        assume(not (_name == "CO" and method in ("CCSD", "CCSD(T)")))
        res = g16.run(
            _format_gjf(f"#P {method}/{basis} SP NoSymm", charge, mult, atoms)
        )
        parsed = _assert_pgauss_roundtrip(res)
        energies = parsed["jobs"][-1]["energies"]
        ncore = _n_core_gaussian(atoms)

        if method == "MP2":
            e_g = [e["energy"] for e in energies if e["label"] in ("EUMP2", "RMP2")][-1]
            e_p = float(pmp.MP2(pmf, frozen=ncore).run().e_tot)
        elif method == "CCSD":
            e_g = next(
                e["energy"] for e in energies if e["label"] in ("RCCSD", "E(Corr)")
            )
            e_p = float(pcc.CCSD(pmf, frozen=ncore).run().e_tot)
        else:
            e_g = next(e["energy"] for e in energies if e["label"] == "CCSD(T)")
            mycc = pcc.CCSD(pmf, frozen=ncore).run()
            e_p = float(mycc.e_tot + mycc.ccsd_t())

        diff = abs(float(e_g) - e_p)
        tol_posthf = 1e-4 if method == "MP2" else 5e-4
        assert diff < tol_posthf, (
            f"{method}/{basis} ({_name}) mismatch: g16={e_g:.9f} pyscf={e_p:.9f} diff={diff:.3e}"
        )
    else:
        # TDA / TD with NStates=2 (skip H2/STO-3G which only has 1 virtual orbital -> max 1 excitation)
        nocc = pmol.nelectron // 2
        nvirt = pmol.nao - nocc
        if nocc * nvirt < 2:
            return
        res = g16.run(
            _format_gjf(
                f"#P HF/{basis} {method}=(NStates=2) NoSymm", charge, mult, atoms
            )
        )
        parsed = _assert_pgauss_roundtrip(res)
        excs = parsed["jobs"][-1].get("excitations") or []
        assert len(excs) >= 2
        e_g_ev = sorted(float(x["energy"]) for x in excs[:2])

        # Request extra roots in PySCF Davidson so it doesn't miss dark low-lying roots
        n_pyscf = min(nocc * nvirt, 6)
        td_cls = ptd.TDA if method == "TDA" else ptd.TDHF
        e_p_ev = sorted(
            float(x) * HA_TO_EV for x in td_cls(pmf).run(nstates=n_pyscf).e
        )[:2]
        max_td_diff = max(abs(a - b) for a, b in zip(e_g_ev, e_p_ev))
        assert max_td_diff < 2e-2, (
            f"{method}/{basis} ({_name}) mismatch: g16={e_g_ev} pyscf={e_p_ev}"
        )


@_SETTINGS_SMALL
@given(
    mol_spec=st_perturbed_mol(_POLAR_MOLS, allow_transform=False),
    feature=st.sampled_from(
        [
            "disp_gd3",
            "disp_gd3bj",
            "scrf_iefpcm",
            "scrf_cpcm",
            "scrf_smd",
            "scrf_ddcosmo",
            "nmr",
            "pop_boys",
            "pop_diel",
            "opt",
        ]
    ),
    solvent=st.sampled_from(["Water", "Ethanol"]),
    prefix=st.sampled_from(_ROUTE_PREFIXES),
)
def test_fuzz_route_options_solvation_disp_props_opt(
    mol_spec: tuple[str, int, int, list[tuple[str, tuple[float, float, float]]]],
    feature: str,
    solvent: str,
    prefix: str,
) -> None:
    """Fuzz dispersion, SCRF solvation models, NMR=GIAO, Pop=Boys/Dielectric, and Opt."""
    _name, charge, mult, atoms = mol_spec
    if feature == "disp_gd3":
        route = f"{prefix} B3LYP/STO-3G EmpiricalDispersion=GD3 NoSymm"
    elif feature == "disp_gd3bj":
        route = f"{prefix} B3LYP/STO-3G EmpiricalDispersion=GD3BJ NoSymm"
    elif feature == "scrf_iefpcm":
        route = f"{prefix} HF/STO-3G SCRF=(IEFPCM,Solvent={solvent}) NoSymm"
    elif feature == "scrf_cpcm":
        route = f"{prefix} HF/STO-3G SCRF=(CPCM,Solvent={solvent}) NoSymm"
    elif feature == "scrf_smd":
        route = f"{prefix} HF/STO-3G SCRF=(SMD,Solvent={solvent}) NoSymm"
    elif feature == "scrf_ddcosmo":
        # ddCOSMO is exposed on the composable gdft Python API (not a g16 SCRF route keyword)
        gmol = gto.M(
            atom=_to_pyscf_atom(atoms), basis="sto-3g", charge=charge, spin=mult - 1
        )
        e_gas = float(scf.RHF(gmol, nthreads=2).kernel())
        e_dd = float(
            scf.RHF(gmol, nthreads=2).ddCOSMO(solvent=solvent.lower()).kernel()
        )
        assert math.isfinite(e_dd) and e_dd < e_gas
        return
    elif feature == "nmr":
        route = f"{prefix} HF/STO-3G NMR=GIAO NoSymm"
    elif feature == "pop_boys":
        route = f"{prefix} HF/STO-3G Pop=Boys NoSymm"
    elif feature == "pop_diel":
        route = f"{prefix} HF/STO-3G Pop=Dielectric NoSymm"
    else:
        route = f"{prefix} HF/STO-3G Opt NoSymm"

    gjf = _format_gjf(route, charge, mult, atoms)
    job = g16.parse(gjf)
    assert job.natm == len(atoms)
    res = g16.run(gjf)
    parsed = _assert_pgauss_roundtrip(res)
    j0 = parsed["jobs"][-1]

    if feature in ("disp_gd3", "disp_gd3bj"):
        r_bare = g16.run(
            _format_gjf(f"{prefix} B3LYP/STO-3G NoSymm", charge, mult, atoms)
        )
        assert res.e_tot is not None and r_bare.e_tot is not None
        assert res.e_tot <= r_bare.e_tot + 1e-10
    elif feature in ("scrf_iefpcm", "scrf_cpcm", "scrf_ddcosmo"):
        r_gas = g16.run(_format_gjf(f"{prefix} HF/STO-3G NoSymm", charge, mult, atoms))
        assert res.e_tot is not None and r_gas.e_tot is not None
        assert res.e_tot < r_gas.e_tot
    elif feature == "nmr":
        assert j0.get("nmr") is not None
    elif feature == "pop_diel":
        assert j0.get("dielectric") is not None
    elif feature == "opt":
        r_init = g16.run(
            _format_gjf(f"{prefix} HF/STO-3G SP NoSymm", charge, mult, atoms)
        )
        assert res.e_tot is not None and r_init.e_tot is not None
        assert res.e_tot <= r_init.e_tot + 1e-5


# ---------------------------------------------------------------------------
# Axis B — Adversarial / Malformed .gjf & Route Fuzzing (Crash/Validation)
# ---------------------------------------------------------------------------

_VALID_H2_GJF = "#P HF/STO-3G SP\n\nh2\n\n0 1\nH 0.0 0.0 0.0\nH 0.0 0.0 0.74\n\n"


@_SETTINGS_ADV
@given(raw=st.text(min_size=0, max_size=400))
def test_fuzz_malformed_arbitrary_text_never_crashes(raw: str) -> None:
    """Arbitrary UTF-8 text fed to g16.parse and all C11 pgauss parsers must never crash or hang."""
    # Avoid NUL bytes in ctypes c_char_p strings (tested separately in C harness)
    clean = raw.replace("\x00", "")
    try:
        g16.parse(clean)
    except GDFTValidationError:
        pass

    # C11 pgauss parsers must also handle arbitrary input safely without crashing
    for fn in (
        pgauss.parse_gjf,
        pgauss.parse_route,
        pgauss.parse_log,
        pgauss.parse_fchk,
    ):
        try:
            fn(clean)
        except (ValueError, GDFTValidationError):
            pass


@_SETTINGS_ADV
@given(cut=st.integers(min_value=0, max_value=len(_VALID_H2_GJF) - 1))
def test_fuzz_truncated_gjf_rejected_or_valid(cut: int) -> None:
    """Truncating a valid .gjf at any byte offset must never crash; incomplete specs must fail."""
    truncated = _VALID_H2_GJF[:cut]
    try:
        job = g16.parse(truncated)
        # Only valid if truncation happens after at least one complete atom line with valid parity
        assert job.natm >= 1
    except GDFTValidationError:
        pass


@_SETTINGS_ADV
@given(
    bad_case=st.one_of(
        # Broken Link 0 commands
        st.sampled_from(
            [
                "%Chk=\n#P HF/STO-3G\n\nt\n\n0 1\nH 0 0 0\nH 0 0 0.74\n\n",
                "%OldChk=\n#P HF/STO-3G\n\nt\n\n0 1\nH 0 0 0\nH 0 0 0.74\n\n",
                "%NProcShared=-5\n#P HF/STO-3G\n\nt\n\n0 1\nH 0 0 0\nH 0 0 0.74\n\n",
                "%NProcShared=0\n#P HF/STO-3G\n\nt\n\n0 1\nH 0 0 0\nH 0 0 0.74\n\n",
                "%NProcShared=abc\n#P HF/STO-3G\n\nt\n\n0 1\nH 0 0 0\nH 0 0 0.74\n\n",
                "%CPU=bad-range\n#P HF/STO-3G\n\nt\n\n0 1\nH 0 0 0\nH 0 0 0.74\n\n",
                "%UnknownLink0=42\n#P HF/STO-3G\n\nt\n\n0 1\nH 0 0 0\nH 0 0 0.74\n\n",
            ]
        ),
        # Conflicting / malformed route cards
        st.sampled_from(
            [
                "#P HF/STO-3G Opt=TS SP\n\nt\n\n0 1\nH 0 0 0\nH 0 0 0.74\n\n",
                "#P HF/STO-3G Opt Force\n\nt\n\n0 1\nH 0 0 0\nH 0 0 0.74\n\n",
                "#P HF B3LYP/STO-3G SP\n\nt\n\n0 1\nH 0 0 0\nH 0 0 0.74\n\n",
                "#P NoSuchMethod/STO-3G SP\n\nt\n\n0 1\nH 0 0 0\nH 0 0 0.74\n\n",
                "#P HF/NoSuchBasis999 SP\n\nt\n\n0 1\nH 0 0 0\nH 0 0 0.74\n\n",
                "#P HF/STO-3G SCRF=(Solvent=LiquidUnobtainium)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 0.74\n\n",
                "#P HF/STO-3G SCRF=(((\n\nt\n\n0 1\nH 0 0 0\nH 0 0 0.74\n\n",
                "#P HF/STO-3G Opt=((TS\n\nt\n\n0 1\nH 0 0 0\nH 0 0 0.74\n\n",
                "#P HF/STO-3G IOp(999/999=999)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 0.74\n\n",
                "#P HF/STO-3G\x01 SP\n\nt\n\n0 1\nH 0 0 0\nH 0 0 0.74\n\n",
            ]
        ),
        # Overlong route lines (> 2048 chars)
        st.integers(min_value=2100, max_value=4096).map(
            lambda n: f"#P HF/STO-3G {'A' * n}\n\nt\n\n0 1\nH 0 0 0\nH 0 0 0.74\n\n"
        ),
    )
)
def test_fuzz_malformed_link0_and_route_rejected(bad_case: str) -> None:
    """Every broken Link 0 directive, conflicting/unknown keyword, or unclosed paren must be rejected."""
    with pytest.raises(GDFTValidationError):
        g16.parse(bad_case)


@_SETTINGS_ADV
@given(
    bad_geom=st.one_of(
        # Invalid charge / multiplicity parity or impossible multiplicity
        st.sampled_from(["0 2", "1 1", "-1 1", "0 0", "0 -1", "0 5", "10 1"]),
        # Overlapping / coincident atoms (r < 0.1 bohr)
        st.floats(
            min_value=0.0, max_value=0.04, allow_nan=False, allow_infinity=False
        ).map(lambda r: f"0 1\nH 0 0 0\nH 0 0 {r:.6f}"),
        # Non-finite coordinates
        st.sampled_from(
            [
                "0 1\nH nan 0 0\nH 0 0 0.74",
                "0 1\nH inf 0 0\nH 0 0 0.74",
                "0 1\nH -inf 0 0\nH 0 0 0.74",
                "0 1\nH 0 0 0\nH 0 0 NaN",
            ]
        ),
        # Invalid elements
        st.sampled_from(
            [
                "0 1\nZz 0 0 0\nH 0 0 0.74",
                "0 1\n999 0 0 0\nH 0 0 0.74",
                "0 1\n-1 0 0 0\nH 0 0 0.74",
                "0 1\n0 0 0 0\nH 0 0 0.74",
            ]
        ),
    )
)
def test_fuzz_malformed_geometry_and_spin_rejected(bad_geom: str) -> None:
    """Invalid charge/mult parity, overlapping atoms, NaN/Inf coords, and invalid elements must be rejected."""
    if "\n" not in bad_geom:
        gjf = f"#P HF/STO-3G SP\n\nbad\n\n{bad_geom}\nH 0 0 0\nH 0 0 0.74\n\n"
    else:
        gjf = f"#P HF/STO-3G SP\n\nbad\n\n{bad_geom}\n\n"
    with pytest.raises(GDFTValidationError):
        g16.parse(gjf)


# ---------------------------------------------------------------------------
# Explicit Regression Pins for Bugs Discovered by Differential/Adversarial Fuzzing
# ---------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    reason="Bug #1: g16._make_result picks last energy entry (archive RHF) instead of RCCSD/CCSD(T)",
)
def test_known_bug_g16_ccsd_e_tot_reports_rhf() -> None:
    gjf = (
        "%NProcShared=2\n#P CCSD/STO-3G SP NoSymm\n\nwater\n\n"
        "0 1\nO 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692\n\n"
    )
    res = g16.run(gjf)
    e_ccsd = next(
        e["energy"] for e in res.parse()["jobs"][0]["energies"] if e["label"] == "RCCSD"
    )
    assert res.e_tot is not None and abs(res.e_tot - e_ccsd) < 1e-8


@pytest.mark.xfail(
    strict=True,
    reason="Bug #2: app/g16/link0.c ignores %Mem without validating its argument (%Mem=garbage accepted)",
)
def test_known_bug_g16_link0_mem_accepts_garbage() -> None:
    gjf = "%Mem=garbage\n#P HF/STO-3G SP\n\nt\n\n0 1\nH 0 0 0\nH 0 0 0.74\n\n"
    with pytest.raises(GDFTValidationError):
        g16.parse(gjf)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Bug #3: Rotated linear OH radical (0 2) UKS fails to converge (degenerate pi HOMO oscillation) "
        "on both SVWN/STO-3G and CAM-B3LYP/6-31G(d) and still prints Normal termination "
        "(res.converged=True while pgauss state='failed')"
    ),
)
@pytest.mark.parametrize(
    "gjf",
    [
        (
            "%NProcShared=2\n# SVWN/STO-3G SP NoSymm\n\nfuzz\n\n"
            "0 2\nO 0.0 0.0 0.0\nH 0.4410092520 0.6868312157 0.5240932367\n\n"
        ),
        (
            "%NProcShared=2\n# CAM-B3LYP/6-31G(d) SP NoSymm SCF=Tight\n\nfuzz\n\n"
            "0 2\nO -3.7464906982 -2.0977497859 -0.0040888592\n"
            "H -4.2644214162 -2.4379739804 0.7577759811\n\n"
        ),
    ],
    ids=["oh_svwn_sto3g", "oh_cam_b3lyp_631gd"],
)
def test_known_bug_oh_uks_scf_oscillation_and_normal_term(gjf: str) -> None:
    res = g16.run(gjf)
    assert res.parse()["status"]["state"] == "complete"


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Bug #4: CO CCSD/STO-3G (and CCSD(T)) differs from PySCF DF-CCSD by 4.47 mHa "
        "(RHF matches to 4.2e-12 Ha and MP2 to 1.3e-7 Ha; likely missing/incorrect T1 term in src/drv/cc/cc.c)"
    ),
)
def test_known_bug_co_ccsd_4mha_discrepancy() -> None:
    gjf = (
        "%NProcShared=2\n#P CCSD/STO-3G SP NoSymm\n\nco\n\n"
        "0 1\nC 0.0 0.0 0.0\nO 0.0 0.0 1.128\n\n"
    )
    res = g16.run(gjf)
    e_g = next(
        e["energy"] for e in res.parse()["jobs"][0]["energies"] if e["label"] == "RCCSD"
    )
    pmol = pgto.M(atom="C 0 0 0; O 0 0 1.128", basis="sto-3g", verbose=0)
    pmf = pscf.RHF(pmol).density_fit(auxbasis="def2-universal-jkfit").run()
    e_p = float(pcc.CCSD(pmf, frozen=2).run().e_tot)
    assert abs(float(e_g) - e_p) < 1e-4
