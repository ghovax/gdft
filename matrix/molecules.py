"""Curated array of molecules ordered from simple to complex across chemical space."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

_TIER_RANK = {"tiny": 0, "small": 1, "medium": 2, "large": 3}


@dataclass(frozen=True)
class MoleculeSpec:
    """Specification for a benchmark or verification molecule."""

    name: str
    atoms: str
    charge: int = 0
    spin: int = 0
    basis: str = "def2-svp"
    tier: str = "small"
    tags: frozenset[str] = frozenset()
    description: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def natm(self) -> int:
        return sum(1 for ln in self.atoms.strip().splitlines() if ln.strip())

    @property
    def heavy_atoms(self) -> int:
        count = 0
        for ln in self.atoms.strip().splitlines():
            parts = ln.strip().split()
            if parts and parts[0].upper() not in {"H", "1"}:
                count += 1
        return count

    @property
    def complexity(self) -> int:
        tier_base = _TIER_RANK.get(self.tier, 2) * 100
        return tier_base + self.heavy_atoms * 4 + self.natm


MOLECULES: list[MoleculeSpec] = [
    MoleculeSpec(
        name="h2",
        atoms="H 0.0000 0.0000 0.0000\nH 0.0000 0.0000 0.7414",
        tier="tiny",
        tags=frozenset({"diatomic", "closed_shell"}),
        description="Molecular hydrogen",
    ),
    MoleculeSpec(
        name="hf",
        atoms="H 0.0000 0.0000 0.0000\nF 0.0000 0.0000 0.9168",
        tier="tiny",
        tags=frozenset({"diatomic", "polar", "closed_shell"}),
        description="Hydrogen fluoride",
    ),
    MoleculeSpec(
        name="h2o",
        atoms=(
            "O  0.0000  0.0000  0.1173\n"
            "H  0.0000  0.7572 -0.4692\n"
            "H  0.0000 -0.7572 -0.4692"
        ),
        tier="tiny",
        tags=frozenset({"polar", "closed_shell", "hbond"}),
        description="Water",
    ),
    MoleculeSpec(
        name="oh_rad",
        atoms="O 0.0000 0.0000 0.0000\nH 0.0000 0.0000 0.9697",
        spin=1,
        tier="tiny",
        tags=frozenset({"open_shell", "radical"}),
        description="Hydroxyl radical doublet",
    ),
    MoleculeSpec(
        name="o2_trip",
        atoms="O 0.0000 0.0000 -0.6037\nO 0.0000 0.0000 0.6037",
        spin=2,
        tier="tiny",
        tags=frozenset({"open_shell", "triplet"}),
        description="Triplet dioxygen",
    ),
    MoleculeSpec(
        name="nh3",
        atoms=(
            "N  0.0000  0.0000  0.1128\n"
            "H  0.0000  0.9377 -0.2631\n"
            "H  0.8121 -0.4689 -0.2631\n"
            "H -0.8121 -0.4689 -0.2631"
        ),
        tier="tiny",
        tags=frozenset({"polar", "closed_shell"}),
        description="Ammonia",
    ),
    MoleculeSpec(
        name="ch4",
        atoms=(
            "C  0.0000  0.0000  0.0000\n"
            "H  0.6291  0.6291  0.6291\n"
            "H -0.6291 -0.6291  0.6291\n"
            "H -0.6291  0.6291 -0.6291\n"
            "H  0.6291 -0.6291 -0.6291"
        ),
        tier="tiny",
        tags=frozenset({"alkane", "closed_shell"}),
        description="Methane",
    ),
    MoleculeSpec(
        name="nh4_cat",
        atoms=(
            "N  0.0000  0.0000  0.0000\n"
            "H  0.5880  0.5880  0.5880\n"
            "H -0.5880 -0.5880  0.5880\n"
            "H -0.5880  0.5880 -0.5880\n"
            "H  0.5880 -0.5880 -0.5880"
        ),
        charge=1,
        tier="tiny",
        tags=frozenset({"ion", "cation", "closed_shell"}),
        description="Ammonium cation",
    ),
    MoleculeSpec(
        name="oh_an",
        atoms="O 0.0000 0.0000 0.0000\nH 0.0000 0.0000 0.9640",
        charge=-1,
        tier="tiny",
        tags=frozenset({"ion", "anion", "closed_shell"}),
        description="Hydroxide anion",
    ),
    MoleculeSpec(
        name="hcn_ts",
        atoms=(
            "C  0.0000  0.0000 -0.5900\n"
            "N  0.0000  0.0000  0.6000\n"
            "H  1.1200  0.0000 -0.1200"
        ),
        tier="tiny",
        tags=frozenset({"ts_guess", "closed_shell"}),
        description="HCN <-> HNC isomerization transition-state guess",
    ),
    # Small molecules (6 to 12 atoms) covering common organic and main-group motifs.
    MoleculeSpec(
        name="h2co",
        atoms=(
            "C  0.0000  0.0000 -0.5260\n"
            "O  0.0000  0.0000  0.6780\n"
            "H  0.0000  0.9350 -1.1130\n"
            "H  0.0000 -0.9350 -1.1130"
        ),
        tier="small",
        tags=frozenset({"carbonyl", "closed_shell"}),
        description="Formaldehyde",
    ),
    MoleculeSpec(
        name="c2h4",
        atoms=(
            "C  0.0000  0.0000  0.6650\n"
            "C  0.0000  0.0000 -0.6650\n"
            "H  0.0000  0.9230  1.2380\n"
            "H  0.0000 -0.9230  1.2380\n"
            "H  0.0000  0.9230 -1.2380\n"
            "H  0.0000 -0.9230 -1.2380"
        ),
        tier="small",
        tags=frozenset({"alkene", "closed_shell"}),
        description="Ethylene",
    ),
    MoleculeSpec(
        name="ch3oh",
        atoms=(
            "C -0.0470  0.6640  0.0000\n"
            "O -0.0470 -0.7580  0.0000\n"
            "H  0.8690 -1.0450  0.0000\n"
            "H -1.0870  1.0040  0.0000\n"
            "H  0.4490  1.0740  0.8880\n"
            "H  0.4490  1.0740 -0.8880"
        ),
        tier="small",
        tags=frozenset({"alcohol", "closed_shell"}),
        description="Methanol",
    ),
    MoleculeSpec(
        name="h2o_dimer",
        atoms=(
            "O -1.4900  0.0000  0.1100\n"
            "H -0.5300  0.0000 -0.0500\n"
            "H -1.8700  0.0000 -0.7700\n"
            "O  1.4200  0.0000 -0.1000\n"
            "H  1.8300  0.7600  0.3400\n"
            "H  1.8300 -0.7600  0.3400"
        ),
        tier="small",
        tags=frozenset({"hbond", "cluster", "closed_shell"}),
        description="Water dimer",
    ),
    MoleculeSpec(
        name="sf6",
        atoms=(
            "S  0.0000  0.0000  0.0000\n"
            "F  1.5640  0.0000  0.0000\n"
            "F -1.5640  0.0000  0.0000\n"
            "F  0.0000  1.5640  0.0000\n"
            "F  0.0000 -1.5640  0.0000\n"
            "F  0.0000  0.0000  1.5640\n"
            "F  0.0000  0.0000 -1.5640"
        ),
        tier="small",
        tags=frozenset({"row2", "hypervalent", "closed_shell"}),
        description="Sulfur hexafluoride",
    ),
    MoleculeSpec(
        name="c6h6",
        atoms=(
            "C  1.3960  0.0000  0.0000\n"
            "C  0.6980  1.2090  0.0000\n"
            "C -0.6980  1.2090  0.0000\n"
            "C -1.3960  0.0000  0.0000\n"
            "C -0.6980 -1.2090  0.0000\n"
            "C  0.6980 -1.2090  0.0000\n"
            "H  2.4820  0.0000  0.0000\n"
            "H  1.2410  2.1490  0.0000\n"
            "H -1.2410  2.1490  0.0000\n"
            "H -2.4820  0.0000  0.0000\n"
            "H -1.2410 -2.1490  0.0000\n"
            "H  1.2410 -2.1490  0.0000"
        ),
        tier="small",
        tags=frozenset({"aromatic", "closed_shell"}),
        description="Benzene",
    ),
    MoleculeSpec(
        name="glycine",
        atoms=(
            "N -1.3370 -0.2510  0.0000\n"
            "C -0.0560  0.4310  0.0000\n"
            "C  1.1240 -0.5170  0.0000\n"
            "O  1.0760 -1.7290  0.0000\n"
            "O  2.3130  0.1450  0.0000\n"
            "H -1.3950 -0.8480  0.8220\n"
            "H -1.3950 -0.8480 -0.8220\n"
            "H  0.0140  1.0690  0.8850\n"
            "H  0.0140  1.0690 -0.8850\n"
            "H  3.0410 -0.5020  0.0000"
        ),
        tier="small",
        tags=frozenset({"amino_acid", "polar", "closed_shell"}),
        description="Glycine",
    ),
    # Medium molecules (13 to 24 atoms) including aromatic and organometallic systems.
    MoleculeSpec(
        name="aspirin",
        atoms=(
            "C  1.1500 -0.6500  0.0200\n"
            "C  2.3800  0.0100  0.0300\n"
            "C  2.4200  1.4000 -0.0200\n"
            "C  1.2300  2.1300 -0.0800\n"
            "C  0.0000  1.4700 -0.0900\n"
            "C -0.0400  0.0800 -0.0400\n"
            "C -1.3500 -0.6300 -0.0500\n"
            "O -1.4200 -1.8400 -0.1400\n"
            "O -2.4700  0.1300  0.0400\n"
            "O  1.1100 -2.0200  0.0800\n"
            "C  1.6500 -2.7600 -0.9400\n"
            "O  2.1800 -2.2600 -1.9100\n"
            "C  1.5200 -4.2500 -0.7500\n"
            "H  3.3100 -0.5500  0.0800\n"
            "H  3.3800  1.9100 -0.0100\n"
            "H  1.2600  3.2200 -0.1200\n"
            "H -0.9400  2.0100 -0.1400\n"
            "H -3.2700 -0.4200  0.0200\n"
            "H  1.9600 -4.7700 -1.6100\n"
            "H  2.0400 -4.5500  0.1600\n"
            "H  0.4600 -4.5200 -0.6600"
        ),
        tier="medium",
        tags=frozenset({"organic", "aromatic", "closed_shell"}),
        description="Aspirin (acetylsalicylic acid)",
    ),
    MoleculeSpec(
        name="ferrocene",
        atoms=(
            "Fe  0.0000  0.0000  0.0000\n"
            "C   1.2100  0.0000  1.6600\n"
            "C   0.3740  1.1510  1.6600\n"
            "C  -0.9790  0.7110  1.6600\n"
            "C  -0.9790 -0.7110  1.6600\n"
            "C   0.3740 -1.1510  1.6600\n"
            "H   2.2900  0.0000  1.6600\n"
            "H   0.7080  2.1780  1.6600\n"
            "H  -1.8520  1.3460  1.6600\n"
            "H  -1.8520 -1.3460  1.6600\n"
            "H   0.7080 -2.1780  1.6600\n"
            "C   1.2100  0.0000 -1.6600\n"
            "C   0.3740  1.1510 -1.6600\n"
            "C  -0.9790  0.7110 -1.6600\n"
            "C  -0.9790 -0.7110 -1.6600\n"
            "C   0.3740 -1.1510 -1.6600\n"
            "H   2.2900  0.0000 -1.6600\n"
            "H   0.7080  2.1780 -1.6600\n"
            "H  -1.8520  1.3460 -1.6600\n"
            "H  -1.8520 -1.3460 -1.6600\n"
            "H   0.7080 -2.1780 -1.6600"
        ),
        tier="medium",
        tags=frozenset({"tm", "organometallic", "closed_shell"}),
        description="Ferrocene Fe(C5H5)2",
    ),
    MoleculeSpec(
        name="anthracene",
        atoms=(
            "C -3.6580  0.7060  0.0000\n"
            "C -3.6580 -0.7060  0.0000\n"
            "C -2.4700 -1.4040  0.0000\n"
            "C -1.2240 -0.7220  0.0000\n"
            "C -1.2240  0.7220  0.0000\n"
            "C -2.4700  1.4040  0.0000\n"
            "C  0.0000 -1.4040  0.0000\n"
            "C  1.2240 -0.7220  0.0000\n"
            "C  1.2240  0.7220  0.0000\n"
            "C  0.0000  1.4040  0.0000\n"
            "C  2.4700 -1.4040  0.0000\n"
            "C  3.6580 -0.7060  0.0000\n"
            "C  3.6580  0.7060  0.0000\n"
            "C  2.4700  1.4040  0.0000\n"
            "H -4.6020  1.2460  0.0000\n"
            "H -4.6020 -1.2460  0.0000\n"
            "H -2.4680 -2.4910  0.0000\n"
            "H -2.4680  2.4910  0.0000\n"
            "H  0.0000 -2.4910  0.0000\n"
            "H  0.0000  2.4910  0.0000\n"
            "H  2.4680 -2.4910  0.0000\n"
            "H  4.6020 -1.2460  0.0000\n"
            "H  4.6020  1.2460  0.0000\n"
            "H  2.4680  2.4910  0.0000"
        ),
        tier="medium",
        tags=frozenset({"aromatic", "pah", "closed_shell"}),
        description="Anthracene",
    ),
    # Large molecules (25 or more atoms) for scaling and hotspot stress tests.
    MoleculeSpec(
        name="porphyrin",
        atoms=(
            "N  0.0000  2.0500  0.0000\n"
            "N  2.0500  0.0000  0.0000\n"
            "N  0.0000 -2.0500  0.0000\n"
            "N -2.0500  0.0000  0.0000\n"
            "C -1.0900  2.8600  0.0000\n"
            "C  1.0900  2.8600  0.0000\n"
            "C -0.6800  4.2400  0.0000\n"
            "C  0.6800  4.2400  0.0000\n"
            "C  2.8600  1.0900  0.0000\n"
            "C  2.8600 -1.0900  0.0000\n"
            "C  4.2400  0.6800  0.0000\n"
            "C  4.2400 -0.6800  0.0000\n"
            "C  1.0900 -2.8600  0.0000\n"
            "C -1.0900 -2.8600  0.0000\n"
            "C  0.6800 -4.2400  0.0000\n"
            "C -0.6800 -4.2400  0.0000\n"
            "C -2.8600 -1.0900  0.0000\n"
            "C -2.8600  1.0900  0.0000\n"
            "C -4.2400 -0.6800  0.0000\n"
            "C -4.2400  0.6800  0.0000\n"
            "C  2.4200  2.4200  0.0000\n"
            "C  2.4200 -2.4200  0.0000\n"
            "C -2.4200 -2.4200  0.0000\n"
            "C -2.4200  2.4200  0.0000\n"
            "H  0.0000  1.0400  0.0000\n"
            "H  0.0000 -1.0400  0.0000\n"
            "H -1.3500  5.0900  0.0000\n"
            "H  1.3500  5.0900  0.0000\n"
            "H  5.0900  1.3500  0.0000\n"
            "H  5.0900 -1.3500  0.0000\n"
            "H  1.3500 -5.0900  0.0000\n"
            "H -1.3500 -5.0900  0.0000\n"
            "H -5.0900 -1.3500  0.0000\n"
            "H -5.0900  1.3500  0.0000\n"
            "H  3.1800  3.1800  0.0000\n"
            "H  3.1800 -3.1800  0.0000\n"
            "H -3.1800 -3.1800  0.0000\n"
            "H -3.1800  3.1800  0.0000"
        ),
        tier="large",
        tags=frozenset({"macrocycle", "aromatic", "closed_shell"}),
        description="Free-base porphyrin",
    ),
    MoleculeSpec(
        name="water16",
        atoms="\n".join(
            [
                f"O {x:.3f} {y:.3f} {z:.3f}\n"
                f"H {x + 0.757:.3f} {y:.3f} {z + 0.586:.3f}\n"
                f"H {x - 0.757:.3f} {y:.3f} {z + 0.586:.3f}"
                for ix in range(2)
                for iy in range(2)
                for iz in range(4)
                for x, y, z in [(ix * 2.9, iy * 2.9, iz * 2.9)]
            ]
        ),
        tier="large",
        tags=frozenset({"cluster", "hbond", "closed_shell"}),
        description="16-water 3D cluster (48 atoms)",
    ),
]
