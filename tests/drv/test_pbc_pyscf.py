"""Periodic boundary condition (PBC) PySCF oracle tests."""

from __future__ import annotations

import sys
from pathlib import Path

_COMMON = Path(__file__).resolve().parents[1] / "common"
if str(_COMMON) not in sys.path:
    sys.path.insert(0, str(_COMMON))

from pyscf_oracle import assert_pbc_matches_pyscf


def test_h2_1d_pbc_hf(g16_bin: str) -> None:
    assert_pbc_matches_pyscf(
        g16_bin,
        "H 0.0 0.0 0.0\nH 0.0 0.0 0.74\nTV 0.0 0.0 2.0",
        [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 2.0]],
        tol=5e-2,
    )


def test_pbc_supercell_vs_kmesh_pyscf() -> None:
    """1D H2 chain: 2x1x1 Gamma supercell energy/cell equals 2-kpt KRHF energy and matches PySCF."""
    from gdft.pbc import gto as gpbc_gto
    from gdft.pbc import scf as gpbc_scf
    from pyscf.pbc import gto as ppbc_gto
    from pyscf.pbc import scf as ppbc_scf

    a_unit = [[3.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 8.0]]
    atom_unit = "H 0.0 0.0 0.0; H 0.75 0.0 0.0"
    a_sup = [[6.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 8.0]]
    atom_sup = "H 0.0 0.0 0.0; H 0.75 0.0 0.0; H 3.0 0.0 0.0; H 3.75 0.0 0.0"

    c_u = gpbc_gto.M(atom=atom_unit, a=a_unit, basis="sto-3g")
    c_s = gpbc_gto.M(atom=atom_sup, a=a_sup, basis="sto-3g")
    kpts = c_u.make_kpts([2, 1, 1])
    e_k = float(gpbc_scf.KRHF(c_u, kpts=kpts).run().e_tot)
    e_sup = float(gpbc_scf.RHF(c_s).run().e_tot) / 2.0
    assert abs(e_k - e_sup) < 1e-3

    pc = ppbc_gto.M(atom=atom_unit, a=a_unit, basis="sto-3g", verbose=0)
    pk = pc.make_kpts([2, 1, 1])
    ep_k = float(ppbc_scf.KRHF(pc, pk).density_fit().kernel())
    assert abs(e_k - ep_k) < 5e-2


def test_pbc_rks_pbe_vs_pyscf() -> None:
    """1D H2 chain Gamma-point PBC RKS (PBE) matches PySCF pbc.dft.RKS."""
    from gdft.pbc import gto as gpbc_gto
    from gdft.pbc import scf as gpbc_scf
    from pyscf.pbc import dft as ppbc_dft
    from pyscf.pbc import gto as ppbc_gto

    a_unit = [[3.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 8.0]]
    atom_unit = "H 0.0 0.0 0.0; H 0.75 0.0 0.0"
    cg = gpbc_gto.M(atom=atom_unit, a=a_unit, basis="sto-3g")
    eg = float(gpbc_scf.RKS(cg, xc="pbe").run().e_tot)

    cp = ppbc_gto.M(atom=atom_unit, a=a_unit, basis="sto-3g", verbose=0)
    mp = ppbc_dft.RKS(cp).density_fit()
    mp.xc = "pbe"
    ep = float(mp.kernel())
    assert abs(eg - ep) < 5e-2
