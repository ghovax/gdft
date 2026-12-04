"""Chemically disjoint ID/OOD molecule suites, Chrome-trace SCF collector, and augmentation."""

from __future__ import annotations

import json
import math
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .features import STALL_WIN, label_state, make_feat

ROOT = Path(__file__).resolve().parents[2]

_METALS_3D = frozenset({"Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn"})
_MGGA_RSH = frozenset(
    {"tpss", "tpssh", "scan", "m06l", "m06", "m062x", "wb97xd", "cam-b3lyp"}
)

# In-distribution molecules: strictly neutral equilibrium main-group organics/inorganics
# plus simple neutral radicals, using standard valence bases (def2-svp / 6-31g).
ID_MOLS: dict[str, tuple[str, int, int, str]] = {
    "water": (
        "O 0.000 0.000 0.1173\nH 0.000 0.7572 -0.4692\nH 0.000 -0.7572 -0.4692",
        0,
        0,
        "def2-svp",
    ),
    "methane": (
        (
            "C 0.000 0.000 0.000\nH 0.629 0.629 0.629\nH -0.629 -0.629 0.629\n"
            "H -0.629 0.629 -0.629\nH 0.629 -0.629 -0.629"
        ),
        0,
        0,
        "def2-svp",
    ),
    "ammonia": (
        (
            "N 0.000 0.000 0.116\nH 0.000 0.939 -0.271\nH 0.813 -0.469 -0.271\n"
            "H -0.813 -0.469 -0.271"
        ),
        0,
        0,
        "def2-svp",
    ),
    "co": ("C 0.000 0.000 0.000\nO 0.000 0.000 1.128", 0, 0, "def2-svp"),
    "n2": ("N 0.000 0.000 0.000\nN 0.000 0.000 1.098", 0, 0, "def2-svp"),
    "hf_mol": ("H 0.000 0.000 0.000\nF 0.000 0.000 0.917", 0, 0, "def2-svp"),
    "h2co": (
        (
            "C 0.000 0.000 -0.530\nO 0.000 0.000 0.680\nH 0.000 0.940 -1.110\n"
            "H 0.000 -0.940 -1.110"
        ),
        0,
        0,
        "def2-svp",
    ),
    "c2h4": (
        (
            "C 0.000 0.000 0.665\nC 0.000 0.000 -0.665\nH 0.000 0.923 1.233\n"
            "H 0.000 -0.923 1.233\nH 0.000 0.923 -1.233\nH 0.000 -0.923 -1.233"
        ),
        0,
        0,
        "def2-svp",
    ),
    "hcn": (
        "H 0.000 0.000 -1.066\nC 0.000 0.000 0.000\nN 0.000 0.000 1.153",
        0,
        0,
        "def2-svp",
    ),
    "co2": (
        "C 0.000 0.000 0.000\nO 0.000 0.000 1.162\nO 0.000 0.000 -1.162",
        0,
        0,
        "def2-svp",
    ),
    "h2s": (
        "S 0.000 0.000 0.103\nH 0.000 0.961 -0.824\nH 0.000 -0.961 -0.824",
        0,
        0,
        "def2-svp",
    ),
    "ph3": (
        (
            "P 0.000 0.000 0.129\nH 0.000 1.189 -0.640\nH 1.030 -0.594 -0.640\n"
            "H -1.030 -0.594 -0.640"
        ),
        0,
        0,
        "def2-svp",
    ),
    "ch3oh": (
        (
            "C -0.748 0.015 0.000\nO 0.656 -0.020 0.000\nH 1.010 0.878 0.000\n"
            "H -1.090 1.050 0.000\nH -1.140 -0.490 0.890\nH -1.140 -0.490 -0.890"
        ),
        0,
        0,
        "def2-svp",
    ),
    "o3": (
        "O 0.000 0.000 0.000\nO 1.000 0.000 0.500\nO 2.000 0.000 0.000",
        0,
        0,
        "def2-svp",
    ),
    "benzene": (
        (
            "C 0.000 1.396 0.000\nC 1.209 0.698 0.000\nC 1.209 -0.698 0.000\n"
            "C 0.000 -1.396 0.000\nC -1.209 -0.698 0.000\nC -1.209 0.698 0.000\n"
            "H 0.000 2.479 0.000\nH 2.147 1.240 0.000\nH 2.147 -1.240 0.000\n"
            "H 0.000 -2.479 0.000\nH -2.147 -1.240 0.000\nH -2.147 1.240 0.000"
        ),
        0,
        0,
        "def2-svp",
    ),
    "pyridine": (
        (
            "N 0.000 1.339 0.000\nC 1.142 0.694 0.000\nC 1.196 -0.694 0.000\n"
            "C 0.000 -1.385 0.000\nC -1.196 -0.694 0.000\nC -1.142 0.694 0.000\n"
            "H 2.060 1.270 0.000\nH 2.150 -1.210 0.000\nH 0.000 -2.470 0.000\n"
            "H -2.150 -1.210 0.000\nH -2.060 1.270 0.000"
        ),
        0,
        0,
        "def2-svp",
    ),
    "pyrrole": (
        (
            "N 0.000 1.120 0.000\nC 1.120 0.350 0.000\nC 0.710 -0.960 0.000\n"
            "C -0.710 -0.960 0.000\nC -1.120 0.350 0.000\nH 0.000 2.120 0.000\n"
            "H 2.100 0.800 0.000\nH 1.350 -1.830 0.000\nH -1.350 -1.830 0.000\n"
            "H -2.100 0.800 0.000"
        ),
        0,
        0,
        "def2-svp",
    ),
    "furan": (
        (
            "O 0.000 1.100 0.000\nC 1.090 0.340 0.000\nC 0.710 -0.950 0.000\n"
            "C -0.710 -0.950 0.000\nC -1.090 0.340 0.000\nH 2.080 0.780 0.000\n"
            "H 1.340 -1.820 0.000\nH -1.340 -1.820 0.000\nH -2.080 0.780 0.000"
        ),
        0,
        0,
        "def2-svp",
    ),
    "formic_dimer": (
        (
            "C -1.900 0.000 0.000\nO -1.250 1.070 0.000\nO -1.250 -1.070 0.000\n"
            "H -3.000 0.000 0.000\nH -0.250 -1.020 0.000\n"
            "C 1.900 0.000 0.000\nO 1.250 -1.070 0.000\nO 1.250 1.070 0.000\n"
            "H 3.000 0.000 0.000\nH 0.250 1.020 0.000"
        ),
        0,
        0,
        "def2-svp",
    ),
    "glycine_zwit": (
        (
            "N -1.340 0.140 0.000\nC -0.020 -0.520 0.000\nC 1.120 0.480 0.000\n"
            "O 0.900 1.700 0.000\nO 2.260 -0.040 0.000\nH -1.400 0.720 0.840\n"
            "H -1.400 0.720 -0.840\nH -2.100 -0.550 0.000\nH 0.040 -1.160 0.880\n"
            "H 0.040 -1.160 -0.880"
        ),
        0,
        0,
        "def2-svp",
    ),
    # Simple neutral open-shell radicals (equilibrium)
    "oh": ("O 0.000 0.000 0.000\nH 0.000 0.000 0.970", 0, 1, "def2-svp"),
    "no": ("N 0.000 0.000 0.000\nO 0.000 0.000 1.150", 0, 1, "def2-svp"),
    "ch3": (
        (
            "C 0.000 0.000 0.000\nH 1.090 0.000 0.000\nH -0.545 0.944 0.000\n"
            "H -0.545 -0.944 0.000"
        ),
        0,
        1,
        "def2-svp",
    ),
    "o2": ("O 0.000 0.000 0.000\nO 0.000 0.000 1.210", 0, 2, "def2-svp"),
    "ho2": (
        "H 0.000 0.880 -0.600\nO 0.000 0.000 0.000\nO 0.000 0.000 1.330",
        0,
        1,
        "def2-svp",
    ),
    "cf": ("C 0.000 0.000 0.000\nF 0.000 0.000 1.270", 0, 1, "def2-svp"),
}

# Strictly disjoint OOD molecules: 3d transition metals, stretched/dissociating bonds,
# charged anions/cations, and diffuse-basis (aug-cc-pvdz) species.
OOD_MOLS: dict[str, tuple[str, int, int, str]] = {
    # 3d transition metals (atoms, hydrides, oxides, halides, complexes)
    "fe_co": (
        "Fe 0.000 0.000 0.000\nC 0.000 0.000 1.800\nO 0.000 0.000 2.950",
        0,
        2,
        "def2-svp",
    ),
    "feh_q": ("Fe 0.000 0.000 0.000\nH 0.000 0.000 1.650", 0, 3, "def2-svp"),
    "mno_q": ("Mn 0.000 0.000 0.000\nO 0.000 0.000 1.750", 0, 3, "def2-svp"),
    "cuh": ("Cu 0.000 0.000 0.000\nH 0.000 0.000 1.500", 0, 0, "def2-svp"),
    "cr_h2o": (
        "Cr 0.000 0.000 0.000\nO 0.000 0.000 2.050\nH 0.000 0.760 2.650\nH 0.000 -0.760 2.650",
        3,
        3,
        "def2-svp",
    ),
    "cu_nh3": (
        (
            "Cu 0.000 0.000 0.000\nN 0.000 0.000 2.020\nH 0.940 0.000 2.400\n"
            "H -0.470 0.810 2.400\nH -0.470 -0.810 2.400"
        ),
        2,
        1,
        "def2-svp",
    ),
    "ti_cl2": (
        "Ti 0.000 0.000 0.000\nCl 0.000 0.000 2.250\nCl 0.000 0.000 -2.250",
        0,
        2,
        "def2-svp",
    ),
    "zn_oh2": (
        (
            "Zn 0.000 0.000 0.000\nO 0.000 0.000 2.050\nH 0.000 0.760 2.650\n"
            "H 0.000 -0.760 2.650\nO 0.000 0.000 -2.050\nH 0.000 0.760 -2.650\n"
            "H 0.000 -0.760 -2.650"
        ),
        2,
        0,
        "def2-svp",
    ),
    # Stretched / dissociating bonds (strong static correlation)
    "n2_25": ("N 0.000 0.000 0.000\nN 0.000 0.000 2.500", 0, 0, "def2-svp"),
    "co_str": ("C 0.000 0.000 0.000\nO 0.000 0.000 2.200", 0, 0, "def2-svp"),
    "o2_str": ("O 0.000 0.000 0.000\nO 0.000 0.000 2.300", 0, 2, "def2-svp"),
    "f2_str": ("F 0.000 0.000 0.000\nF 0.000 0.000 2.400", 0, 0, "def2-svp"),
    "cl2_str": ("Cl 0.000 0.000 0.000\nCl 0.000 0.000 2.800", 0, 0, "def2-svp"),
    "c2h2_str": (
        "C 0.000 0.000 -1.100\nC 0.000 0.000 1.100\nH 0.000 0.000 -2.160\nH 0.000 0.000 2.160",
        0,
        0,
        "def2-svp",
    ),
    "h2o_str3x": (
        "O 0.000 0.000 0.000\nH 0.000 0.000 2.200\nH 0.000 0.000 -2.200",
        0,
        0,
        "def2-svp",
    ),
    # Anions and cations (charged species + diffuse bases)
    "oh_minus": ("O 0.000 0.000 0.000\nH 0.000 0.000 0.970", -1, 0, "aug-cc-pvdz"),
    "o2_minus": ("O 0.000 0.000 0.000\nO 0.000 0.000 1.350", -1, 1, "aug-cc-pvdz"),
    "cn_minus": ("C 0.000 0.000 0.000\nN 0.000 0.000 1.170", -1, 0, "aug-cc-pvdz"),
    "h3o_plus": (
        "O 0.000 0.000 0.000\nH 0.940 0.000 0.280\nH -0.470 0.810 0.280\nH -0.470 -0.810 0.280",
        1,
        0,
        "aug-cc-pvdz",
    ),
    "nh4_plus": (
        (
            "N 0.000 0.000 0.000\nH 0.629 0.629 0.629\nH -0.629 -0.629 0.629\n"
            "H -0.629 0.629 -0.629\nH 0.629 -0.629 -0.629"
        ),
        1,
        0,
        "def2-svp",
    ),
    # Unseen sulfur/boron/phosphorus families with diffuse bases and meta-GGA/RSH
    "so2_aug": (
        "S 0.000 0.000 0.360\nO 0.000 1.240 -0.360\nO 0.000 -1.240 -0.360",
        0,
        0,
        "aug-cc-pvdz",
    ),
    "s2_t": ("S 0.000 0.000 0.000\nS 0.000 0.000 1.900", 0, 2, "aug-cc-pvdz"),
    "b2h6": (
        (
            "B 0.000 0.000 0.880\nB 0.000 0.000 -0.880\nH 0.000 0.970 0.000\n"
            "H 0.000 -0.970 0.000\nH 1.030 0.000 1.460\nH -1.030 0.000 1.460\n"
            "H 1.030 0.000 -1.460\nH -1.030 0.000 -1.460"
        ),
        0,
        0,
        "def2-svp",
    ),
    "pf3": (
        "P 0.000 0.000 0.450\nF 0.000 1.380 -0.350\nF 1.195 -0.690 -0.350\nF -1.195 -0.690 -0.350",
        0,
        0,
        "aug-cc-pvdz",
    ),
    "thiophene": (
        (
            "S 0.000 1.190 0.000\nC 1.240 0.050 0.000\nC 0.710 -1.220 0.000\n"
            "C -0.710 -1.220 0.000\nC -1.240 0.050 0.000\nH 2.290 0.300 0.000\n"
            "H 1.320 -2.110 0.000\nH -1.320 -2.110 0.000\nH -2.290 0.300 0.000"
        ),
        0,
        0,
        "def2-svp",
    ),
    "feo_q": ("Fe 0.000 0.000 0.000\nO 0.000 0.000 1.620", 0, 4, "def2-svp"),
    "crh_s": ("Cr 0.000 0.000 0.000\nH 0.000 0.000 1.656", 0, 5, "def2-svp"),
    "cuo_d": ("Cu 0.000 0.000 0.000\nO 0.000 0.000 1.725", 0, 1, "def2-svp"),
    "tio_t": ("Ti 0.000 0.000 0.000\nO 0.000 0.000 1.620", 0, 2, "def2-svp"),
    "vo_q": ("V 0.000 0.000 0.000\nO 0.000 0.000 1.589", 0, 3, "def2-svp"),
    "f_minus_aug": ("F 0.000 0.000 0.000", -1, 0, "aug-cc-pvdz"),
    "no_plus": ("N 0.000 0.000 0.000\nO 0.000 0.000 1.063", 1, 0, "def2-svp"),
    "ch3_plus": (
        "C 0.000 0.000 0.000\nH 1.090 0.000 0.000\nH -0.545 0.944 0.000\nH -0.545 -0.944 0.000",
        1,
        0,
        "def2-svp",
    ),
    "c2_str": ("C 0.000 0.000 0.000\nC 0.000 0.000 2.150", 0, 0, "def2-svp"),
    "h2o_aug": (
        "O 0.000 0.000 0.1173\nH 0.000 0.7572 -0.4692\nH 0.000 -0.7572 -0.4692",
        0,
        0,
        "aug-cc-pvdz",
    ),
}

ID_CASES: list[tuple[str, str, str]] = [
    ("water", "hf", ""),
    ("water", "pbepbe", ""),
    ("water", "b3lyp", "SCRF=(PCM,Solvent=Water)"),
    ("methane", "hf", ""),
    ("methane", "pbepbe", ""),
    ("ammonia", "pbepbe", "SCRF=(PCM,Solvent=Water)"),
    ("ammonia", "b3lyp", ""),
    ("co", "hf", ""),
    ("co", "pbepbe", "Grid=Ultrafine"),
    ("co", "b3lyp", ""),
    ("n2", "hf", ""),
    ("n2", "pbepbe", ""),
    ("hf_mol", "b3lyp", ""),
    ("h2co", "pbepbe", ""),
    ("h2co", "b3lyp", ""),
    ("c2h4", "pbepbe", ""),
    ("c2h4", "b3lyp", ""),
    ("hcn", "pbepbe", ""),
    ("co2", "b3lyp", ""),
    ("h2s", "pbepbe", ""),
    ("ph3", "pbepbe", ""),
    ("ch3oh", "pbepbe", "SCRF=(PCM,Solvent=Water)"),
    ("o3", "pbepbe", "Grid=Ultrafine"),
    ("o3", "b3lyp", ""),
    ("benzene", "pbepbe", ""),
    ("benzene", "b3lyp", "SCRF=(PCM,Solvent=Water)"),
    ("pyridine", "pbepbe", ""),
    ("pyridine", "b3lyp", "SCRF=(SMD,Solvent=Water)"),
    ("pyrrole", "pbepbe", ""),
    ("furan", "pbepbe", ""),
    ("formic_dimer", "pbepbe", ""),
    ("formic_dimer", "b3lyp", ""),
    ("glycine_zwit", "pbepbe", ""),
    ("glycine_zwit", "b3lyp", "SCRF=(PCM,Solvent=Water)"),
    ("oh", "pbepbe", ""),
    ("oh", "b3lyp", "SCRF=(PCM,Solvent=Water)"),
    ("no", "pbepbe", ""),
    ("no", "b3lyp", ""),
    ("ch3", "pbepbe", ""),
    ("ch3", "b3lyp", ""),
    ("o2", "pbepbe", ""),
    ("o2", "b3lyp", "SCRF=(SMD,Solvent=Water)"),
    ("ho2", "pbepbe", ""),
    ("ho2", "b3lyp", ""),
    ("cf", "pbepbe", ""),
    ("cf", "b3lyp", ""),
]

OOD_CASES_V1: list[tuple[str, str, str]] = [
    # 3d transition metals
    ("fe_co", "pbepbe", ""),
    ("fe_co", "b3lyp", ""),
    ("feh_q", "pbepbe", ""),
    ("feh_q", "tpss", ""),
    ("mno_q", "pbepbe", ""),
    ("mno_q", "b3lyp", ""),
    ("cuh", "tpss", ""),
    ("cuh", "wb97xd", ""),
    ("cr_h2o", "pbepbe", ""),
    ("cu_nh3", "pbepbe", ""),
    ("ti_cl2", "pbepbe", ""),
    ("zn_oh2", "b3lyp", ""),
    # Stretched / dissociating bonds
    ("n2_25", "pbepbe", ""),
    ("n2_25", "wb97xd", ""),
    ("co_str", "pbepbe", ""),
    ("co_str", "b3lyp", ""),
    ("o2_str", "pbepbe", ""),
    ("f2_str", "pbepbe", ""),
    ("cl2_str", "pbepbe", ""),
    ("c2h2_str", "m062x", ""),
    ("h2o_str3x", "pbepbe", ""),
    ("h2o_str3x", "tpss", ""),
    # Anions, cations, diffuse bases, meta-GGA / RSH
    ("oh_minus", "b3lyp", ""),
    ("oh_minus", "wb97xd", "SCRF=(PCM,Solvent=Water)"),
    ("o2_minus", "pbepbe", ""),
    ("cn_minus", "cam-b3lyp", ""),
    ("h3o_plus", "wb97xd", ""),
    ("nh4_plus", "m062x", ""),
    ("so2_aug", "wb97xd", ""),
    ("s2_t", "tpss", ""),
    ("b2h6", "scan", ""),
    ("pf3", "cam-b3lyp", ""),
    ("thiophene", "m062x", ""),
]
OOD_CASES: list[tuple[str, str, str]] = [
    *OOD_CASES_V1,
    ("feo_q", "pbepbe", ""),
    ("feo_q", "tpss", ""),
    ("crh_s", "pbepbe", ""),
    ("crh_s", "wb97xd", ""),
    ("cuo_d", "pbepbe", ""),
    ("tio_t", "b3lyp", ""),
    ("vo_q", "pbepbe", ""),
    ("f_minus_aug", "b3lyp", ""),
    ("no_plus", "cam-b3lyp", ""),
    ("ch3_plus", "m062x", ""),
    ("c2_str", "pbepbe", ""),
    ("c2_str", "b3lyp", ""),
    ("h2o_aug", "wb97xd", ""),
    ("h2o_aug", "scan", ""),
]


def _mol_elements(atoms: str) -> set[str]:
    return {line.split()[0] for line in atoms.splitlines() if line.strip()}


def assert_disjoint_splits() -> None:
    """Enforce zero chemical/molecule/basis/functional leakage between ID and OOD suites."""
    overlap = set(ID_MOLS) & set(OOD_MOLS)
    if overlap:
        raise AssertionError(f"ID/OOD molecule overlap: {sorted(overlap)}")

    for name, (atoms, charge, _spin, basis) in ID_MOLS.items():
        els = _mol_elements(atoms)
        if els & _METALS_3D:
            raise AssertionError(
                f"3d transition metal leaked into ID_MOLS: {name} ({els & _METALS_3D})"
            )
        if charge != 0:
            raise AssertionError(
                f"Charged ion leaked into ID_MOLS: {name} (charge={charge})"
            )
        if "aug" in basis.lower():
            raise AssertionError(f"Diffuse basis leaked into ID_MOLS: {name} ({basis})")
        if "_str" in name or "str3x" in name or name.endswith("_25"):
            raise AssertionError(f"Stretched bond leaked into ID_MOLS: {name}")

    for name, func, _extra in ID_CASES:
        if name not in ID_MOLS:
            raise AssertionError(f"ID_CASES references non-ID molecule: {name}")
        if func.lower() in _MGGA_RSH:
            raise AssertionError(
                f"Meta-GGA/RSH functional leaked into ID_CASES: {name}/{func}"
            )

    for name, _func, _extra in OOD_CASES:
        if name not in OOD_MOLS:
            raise AssertionError(f"OOD_CASES references non-OOD molecule: {name}")


def _func_regime(func: str) -> float:
    """Return regime_dft_rsh matching src/drv/scf/scf.c: 0.0 HF, 0.5 GGA/hybrid, 1.0 mGGA/RSH."""
    fl = func.lower().strip()
    if fl in ("hf", "rhf", "uhf", "rohf"):
        return 0.0
    if fl in _MGGA_RSH:
        return 1.0
    return 0.5


def _parse_trace_json(
    trc_path: Path, is_uhf: float, regime: float = 0.5
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Extract live per-iteration 16-feature (feat, label) rows from Chrome trace-event JSON."""
    if not trc_path.is_file():
        return []
    raw = json.loads(trc_path.read_text())
    evs = raw.get("traceEvents", raw) if isinstance(raw, dict) else raw
    steps: list[dict[str, float]] = []
    cur: dict[str, float] | None = None
    for ev in evs:
        if ev.get("ph") != "C":
            continue
        name = ev.get("name", "")
        if not name.startswith("scf_"):
            continue
        args = ev.get("args", {})
        if not args:
            continue
        val = float(next(iter(args.values())))
        if name == "scf_e":
            if cur is not None:
                steps.append(cur)
            cur = {"scf_e": val}
        elif cur is not None:
            cur[name] = val
    if cur is not None:
        steps.append(cur)

    rows: list[tuple[np.ndarray, np.ndarray]] = []
    e_best, e_last, prev_err, prev2_err = 1e30, 0.0, 1.0, 1.0
    gap_prev = 0.15
    hist_err: list[float] = []
    de_sgn_win: list[int] = []
    for it, st in enumerate(steps):
        if "scf_err" not in st:
            continue
        e_tot = st["scf_e"]
        err = st["scf_err"]
        gap = st.get("scf_gap", 0.15)
        dim = round(st.get("scf_dim", min(it, 8)))
        crs = round(st.get("scf_crs", 0.0))
        reg = st.get("scf_reg", regime)
        if it >= 3 and not crs and err < 0.5 and e_tot < e_best:
            e_best = e_tot
        if not crs:
            hist_err.append(err)
            if len(hist_err) > STALL_WIN:
                hist_err.pop(0)
        ups = 0
        if not crs and len(hist_err) >= 2:
            for k in range(1, len(hist_err)):
                if hist_err[-k] > 1.2 * hist_err[-k - 1]:
                    ups += 1
        stall_ratio = 0.0
        if not crs and len(hist_err) >= 2:
            oldest = max(1e-12, hist_err[0])
            stall_ratio = math.log10(max(1e-12, err) / oldest)
        de = (e_tot - e_last) if (it > 0 and e_last != 0.0 and not crs) else 0.0
        if not crs and it >= 1 and e_last != 0.0:
            sgn = 1 if de > 1e-7 else (-1 if de < -1e-7 else 0)
            de_sgn_win.append(sgn)
            if len(de_sgn_win) > STALL_WIN:
                de_sgn_win.pop(0)
        de_flip_rate = 0.0
        if not crs and len(de_sgn_win) >= 2:
            flips = sum(
                1
                for k in range(1, len(de_sgn_win))
                if de_sgn_win[k] * de_sgn_win[k - 1] < 0
            )
            de_flip_rate = flips / float(len(de_sgn_win) - 1)
        excess = (
            max(0.0, e_tot - e_best) if (it > 0 and not crs and e_best < 1e20) else 0.0
        )
        err_f = max(1e-12, err)
        prev_f = max(1e-12, prev_err)
        prev2_f = max(1e-12, prev2_err)
        r_cur = max(-2.0, min(2.0, math.log10(err_f / prev_f)))
        r_prev = max(-2.0, min(2.0, math.log10(prev_f / prev2_f))) if it >= 2 else 0.0
        err_accel = (r_cur - r_prev) if it >= 2 else 0.0
        gap_delta = (gap - gap_prev) if it >= 2 else 0.0
        if it >= 1:
            rows.append(
                (
                    make_feat(
                        it,
                        err,
                        prev_err,
                        de,
                        excess,
                        gap,
                        is_uhf,
                        dim,
                        ups,
                        crs,
                        stall_ratio,
                        de_flip_rate,
                        err_accel,
                        gap_delta,
                        reg,
                    ),
                    label_state(
                        it,
                        err,
                        prev_err,
                        de,
                        excess,
                        gap,
                        is_uhf,
                        ups,
                        crs,
                        stall_ratio,
                        de_flip_rate,
                        err_accel,
                        gap_delta,
                        reg,
                    ),
                )
            )
        e_last = e_tot
        prev2_err = prev_err
        prev_err = err
        gap_prev = gap
    return rows


def run_one_case(
    binary: Path,
    item: tuple[str, str, str],
    mols: dict[str, tuple[str, int, int, str]],
) -> tuple[str, list[tuple[np.ndarray, np.ndarray]]]:
    """Run one g16 job with --trace JSON and extract live (feature, label) rows."""
    name, func, extra = item
    atoms, charge, spin, basis = mols[name]
    is_uhf = float(spin > 0)
    reg = _func_regime(func)
    route = f"{'u' if spin else ''}{func}/{basis} NoSymm SCF=Tight {extra}".strip()
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        gjf = d / "job.gjf"
        log = d / "job.log"
        trc = d / "trace.json"
        gjf.write_text(f"# {route}\n\n{name}\n\n{charge} {spin + 1}\n{atoms}\n")
        subprocess.run(
            [str(binary), f"--trace={trc}", str(gjf), str(log)],
            capture_output=True,
            text=True,
            check=False,
            timeout=45,
        )
        rows = _parse_trace_json(trc, is_uhf, regime=reg)
    return name, rows


def collect_traces(
    binary: Path,
    *,
    max_workers: int = 6,
) -> tuple[
    list[tuple[str, list[tuple[np.ndarray, np.ndarray]]]],
    list[tuple[str, list[tuple[np.ndarray, np.ndarray]]]],
]:
    """Collect live SCF traces for strictly disjoint ID and OOD suites."""
    assert_disjoint_splits()
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        id_res = list(ex.map(lambda it: run_one_case(binary, it, ID_MOLS), ID_CASES))
        ood_res = list(ex.map(lambda it: run_one_case(binary, it, OOD_MOLS), OOD_CASES))
    return id_res, ood_res


def stratified_split(
    results: list[tuple[str, list[tuple[np.ndarray, np.ndarray]]]],
    ood_results: list[tuple[str, list[tuple[np.ndarray, np.ndarray]]]],
    seed: int = 123,
) -> dict[str, np.ndarray | tuple[int, int, int, int]]:
    """Molecule-disjoint 70/15/15 ID split plus strictly held-out OOD trajectories."""
    by_mol: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    for mol_name, rows in results:
        if rows:
            by_mol.setdefault(mol_name, []).extend(rows)

    mols = sorted(by_mol)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(mols))
    c1 = max(1, int(0.70 * len(mols)))
    c2 = max(c1 + 1, int(0.85 * len(mols))) if len(mols) >= 3 else len(mols)

    tr_mols = [mols[i] for i in perm[:c1]]
    va_mols = [mols[i] for i in perm[c1:c2]]
    te_mols = [mols[i] for i in perm[c2:]]

    tr_rows = [r for m in tr_mols for r in by_mol[m]]
    va_rows = [r for m in va_mols for r in by_mol[m]]
    te_rows = [r for m in te_mols for r in by_mol[m]]
    ood_rows = [r for _, rows in ood_results for r in rows]

    def _stack(
        rows: list[tuple[np.ndarray, np.ndarray]],
    ) -> tuple[np.ndarray, np.ndarray]:
        if not rows:
            return (
                np.zeros((0, 12), dtype=np.float32),
                np.zeros((0, 4), dtype=np.float32),
            )
        return (
            np.stack([r[0] for r in rows]).astype(np.float32),
            np.stack([r[1] for r in rows]).astype(np.float32),
        )

    x_tr, y_tr = _stack(tr_rows)
    x_va, y_va = _stack(va_rows)
    x_te, y_te = _stack(te_rows)
    x_oo, y_oo = _stack(ood_rows)
    return {
        "x_tr": x_tr,
        "y_tr": y_tr,
        "x_va": x_va,
        "y_va": y_va,
        "x_te": x_te,
        "y_te": y_te,
        "x_oo": x_oo,
        "y_oo": y_oo,
        "counts": (len(tr_mols), len(va_mols), len(te_mols), len(ood_rows)),
    }


def augment_full_state_space(
    rng: np.random.Generator, count: int, ood: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Stratified + boundary-enriched coverage over 16D SCF state space."""
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for k in range(count):
        u = (k + rng.random()) / count
        near_boundary = (not ood) and (rng.random() < 0.30)
        if ood:
            err = 10.0 ** rng.uniform(-6.5, 1.3)
            prev = err * (10.0 ** rng.uniform(-1.5, 1.5))
            de = (
                rng.uniform(-1.5, 4.0)
                if rng.random() < 0.35
                else rng.uniform(-0.1, 0.1)
            )
            excess = (
                rng.uniform(0.0, 7.0) if rng.random() < 0.3 else rng.uniform(0.0, 0.05)
            )
            gap = (
                rng.uniform(-0.20, 0.08)
                if rng.random() < 0.6
                else rng.uniform(0.08, 0.6)
            )
            stall_ratio = (
                rng.uniform(-0.4, 1.8)
                if rng.random() < 0.55
                else rng.uniform(-2.0, -0.4)
            )
            it = int(rng.integers(0, 100))
            reg = float(rng.choice([0.0, 0.5, 1.0], p=[0.15, 0.35, 0.50]))
        elif near_boundary:
            # Dense sampling near physical decision thresholds for sharp OOD generalization.
            err_anchor = float(rng.choice([2e-4, 1e-3, 1e-2, 0.5, 2.0]))
            err = err_anchor * (10.0 ** rng.uniform(-0.45, 0.45))
            prev = err / float(
                rng.choice([0.5, 0.8, 0.9, 1.05, 1.5]) * rng.uniform(0.75, 1.35)
            )
            de = (
                float(rng.uniform(-0.05, 0.25))
                if rng.random() < 0.55
                else float(rng.uniform(-0.5, 1.5))
            )
            excess = (
                float(rng.choice([0.0, 1e-3, 0.02, 1.8, 2.2]) + rng.uniform(0.0, 0.3))
                if rng.random() < 0.45
                else 0.0
            )
            gap = float(
                rng.choice([0.005, 0.015, 0.025, 0.08, 0.15])
                + rng.uniform(-0.015, 0.015)
            )
            stall_ratio = float(rng.uniform(-0.55, 0.25))
            it = int(rng.choice([1, 2, 3, 4, 5, 8, 15, 30]))
            reg = float(rng.choice([0.0, 0.5, 1.0], p=[0.25, 0.50, 0.25]))
        else:
            err = 10.0 ** (-5.5 + 6.2 * u)
            prev = err * (10.0 ** rng.uniform(-1.0, 1.0))
            de = (
                rng.uniform(-0.8, 2.5)
                if rng.random() < 0.28
                else rng.uniform(-0.05, 0.05)
            )
            excess = (
                rng.uniform(0.0, 3.5) if rng.random() < 0.25 else rng.uniform(0.0, 0.02)
            )
            gap = (
                rng.uniform(-0.08, 0.05)
                if rng.random() < 0.55
                else rng.uniform(0.05, 0.4)
            )
            stall_ratio = (
                rng.uniform(-0.4, 1.2)
                if rng.random() < 0.45
                else rng.uniform(-2.0, -0.4)
            )
            it = int(rng.integers(0, 60))
            reg = float(rng.choice([0.0, 0.5, 1.0], p=[0.25, 0.50, 0.25]))
        is_uhf = float(rng.random() < 0.40)
        dim = int(rng.integers(1, 9))
        ups = int(rng.integers(0, 5))
        crs = int(rng.random() < 0.12)
        # Physically correlated temporal/regime features matching real SCF trajectories.
        osc_like = (ups >= 2) or (de > 0.05) or (excess > 0.1)
        de_flip = (
            float(np.clip(0.25 * ups + rng.uniform(-0.15, 0.35), 0.0, 1.0))
            if osc_like
            else float(rng.uniform(0.0, 0.25) if rng.random() < 0.25 else 0.0)
        )
        r_cur = max(-2.0, min(2.0, math.log10(max(1e-12, err) / max(1e-12, prev))))
        err_accel = float(np.clip(0.5 * r_cur + rng.uniform(-0.6, 0.6), -2.0, 2.0))
        gap_delta = float(
            np.clip(
                (-0.02 if gap < 0.04 and de > 0.0 else 0.0)
                + rng.uniform(-0.025, 0.025),
                -0.06,
                0.06,
            )
        )
        xs.append(
            make_feat(
                it,
                err,
                prev,
                de,
                excess,
                gap,
                is_uhf,
                dim,
                ups,
                crs,
                stall_ratio,
                de_flip,
                err_accel,
                gap_delta,
                reg,
            )
        )
        ys.append(
            label_state(
                it,
                err,
                prev,
                de,
                excess,
                gap,
                is_uhf,
                ups,
                crs,
                stall_ratio,
                de_flip,
                err_accel,
                gap_delta,
                reg,
            )
        )
    return np.stack(xs).astype(np.float32), np.stack(ys).astype(np.float32)
