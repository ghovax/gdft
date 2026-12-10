r"""Strictly in-memory test suite for the native VASP front end (``gdft.vasp``).

Tests ``INCAR``, ``POSCAR``/``CONTCAR``, ``KPOINTS``, synthetic multi-species ``POTCAR`` parsing,
live C11 ``gdft.pbc.pw`` SCF/forces/stress finite-difference verification, ionic/cell relaxation
with ``Selective dynamics``, AIMD (``IBRION=0``), finite-difference phonons (``IBRION=5``),
in-memory output formatters (``OUTCAR``, ``OSZICAR``, ``CONTCAR``, ``vasprun.xml``, ``EIGENVAL``),
and real ``ase.io.read`` / ``ase.Atoms`` interoperability without writing any temporary files to disk.
"""

from __future__ import annotations

import io
import pathlib
from xml.etree import ElementTree as ET

import numpy as np
import pytest
from gdft import GDFTValidationError, _units
from gdft.vasp import (
    VaspJob,
    format_contcar,
    format_eigenval,
    format_oszicar,
    format_outcar,
    format_vasprun_xml,
    load_potcar_dir,
    parse_incar,
    parse_kpoints,
    parse_poscar,
    parse_potcar,
    run_vasp,
    write_poscar,
)


class _NamedStringIO(io.StringIO):
    """In-memory text stream carrying a virtual filename for ``ase.io.read(..., format='vasp-out')``."""

    def __init__(self, text: str, name: str = "OUTCAR") -> None:
        super().__init__(text)
        self.name = name


def _make_synthetic_potcar_species(
    variant: str,
    zval: float,
    pomass: float,
    enmax: float,
    lexch: str = "PE",
) -> str:
    """Build a synthetic, non-proprietary VASP-format POTCAR species block in memory."""
    v_loc = " ".join(f"{-1.0 / (1.0 + 0.1 * i):.8E}" for i in range(10))
    core_q = " ".join(f"{0.5 * np.exp(-0.2 * i):.8E}" for i in range(8))
    tau_q = " ".join(f"{0.2 * np.exp(-0.3 * i):.8E}" for i in range(8))
    bq0 = " ".join(f"{0.4 * np.exp(-0.15 * i):.8E}" for i in range(6))
    br0 = " ".join(f"{0.3 * np.exp(-0.25 * i):.8E}" for i in range(6))
    bq1 = " ".join(f"{0.2 * np.exp(-0.20 * i):.8E}" for i in range(6))
    br1 = " ".join(f"{0.1 * np.exp(-0.30 * i):.8E}" for i in range(6))
    rgrid = " ".join(f"{0.01 * np.exp(0.1 * i):.8E}" for i in range(6))
    aepot = " ".join(f"{-2.0 / (0.1 + 0.1 * i):.8E}" for i in range(6))
    crho = " ".join(f"{0.8 * np.exp(-0.4 * i):.8E}" for i in range(6))
    pspot = " ".join(f"{-1.0 / (0.2 + 0.1 * i):.8E}" for i in range(6))
    pswave = " ".join(f"{0.5 * np.exp(-0.2 * i):.8E}" for i in range(6))
    aewave = " ".join(f"{0.6 * np.exp(-0.2 * i):.8E}" for i in range(6))
    sym = variant.split("_", 1)[0]
    return f"""  PAW_PBE {variant} 01Jan2000
   {zval:.14f}
 parameters from PSCTR are:
   VRHFIN ={sym}: s2p2
   LEXCH  = {lexch}
   EATOM  =   100.2500 eV,    7.3682 Ry
   TITEL  = PAW_PBE {variant} 01Jan2000
   LULTRA =        F    use ultrasoft PP ?
   LPAW   =        T    paw PP
   POMASS =  {pomass:.3f}; ZVAL   =    {zval:.3f}    mass and valenz
   RCORE  =    1.900    outmost cutoff radius
   RWIGS  =    2.480; RWIGS  =    1.312    wigner-seitz radius (au A)
   ENMAX  =  {enmax:.3f}; ENMIN  =  {0.75 * enmax:.3f} eV
   EAUG   =  322.069
   DEXC   =    0.000
   RMAX   =    2.300    core radius for proj-oper
   RAUG   =    1.300    factor for augmentation sphere
   RDEP   =    1.950    radius for radial grids
   RDEPT  =    1.850    core radius for aug-charge
   RCLOC  =    1.500    cutoff for local pot
   Atomic configuration
    2 entries
     n  l   j            E        occ.
     3  0  0.50       -10.8000   2.0000
     3  1  0.50        -4.1000   2.0000
   Description
     l       E           TYP  RCUT    TYP  RCUT
     0     -0.5000000     23  1.900
     1     -0.2000000     23  1.900
   END of PSCTR-controll parameters
 local part
   25.00000000000000
  {v_loc}
 gradient corrections used for XC
    2
 core charge-density (partial)
  {core_q}
 kinetic energy density (partial)
  {tau_q}
 Non local Part
    0   2  2.3000000000
    1.2500000000   0.1000000000
    0.1000000000  -0.7500000000
 Reciprocal Space Part
  {bq0}
 Real Space Part
  {br0}
 Reciprocal Space Part
  {bq1}
 Real Space Part
  {br1}
 Non local Part
    1   1  2.1000000000
    0.5500000000
 Reciprocal Space Part
  {bq1}
 Real Space Part
  {br1}
 PAW radial sets
    6  1.9500000000  0.1000000000
 augmentation charges (non spherical)
   0.12000000E+00  -0.34000000E-01   0.56000000E-01
 grid
  {rgrid}
 aepotential
  {aepot}
 core charge-density
  {crho}
 kinetic energy-density
  {tau_q}
 pspotential valence only
  {pspot}
 core charge-density (pseudized)
  {core_q}
 pseudo wavefunction
  {pswave}
 ae wavefunction
  {aewave}
 End of Dataset
"""


def _si_diamond_poscar(
    a_ang: float = 5.43, disp_ang: tuple[float, float, float] = (0.0, 0.0, 0.0)
) -> str:
    """2-atom primitive fcc diamond Si POSCAR in Angstrom."""
    lat = (
        0.5
        * a_ang
        * np.array(
            [[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]], dtype=np.float64
        )
    )
    p1 = 0.25 * (lat[0] + lat[1] + lat[2]) + np.array(disp_ang, dtype=np.float64)
    return write_poscar(
        lat,
        symbols=["Si", "Si"],
        positions=np.array([[0.0, 0.0, 0.0], p1], dtype=np.float64),
        direct=False,
        comment="Diamond Si primitive cell",
    )


def _h2_box_poscar(
    box_ang: float = 3.6,
    bond_ang: float = 0.90,
    sd: np.ndarray | None = None,
) -> str:
    """2-atom H2 in a cubic box POSCAR in Angstrom."""
    lat = np.eye(3, dtype=np.float64) * box_ang
    pos = np.array([[0.0, 0.0, 0.0], [bond_ang, 0.0, 0.0]], dtype=np.float64)
    return write_poscar(
        lat,
        symbols=["H", "H"],
        positions=pos,
        selective_dynamics=sd,
        direct=False,
        comment="H2 in cubic box",
    )


def test_incar_aimd_and_syntax() -> None:
    """Verify INCAR parsing of production AIMD, hybrid, vdW, LDA+U, comments, repeats, and booleans."""
    incar_text = """
    # Production AIMD + hybrid + vdW + LDA+U INCAR test
    SYSTEM = LiFePO4 AIMD run ! inline bang comment
    ISTART = 0 ; ICHARG = 2 ; ISIF = 2
    IBRION = 0 ; NSW = 2000 ; POTIM = 1.5
    ENCUT = 520.0 ; EDIFF = 1.0D-6 ; EDIFFG = -0.02
    NELM = 100 ; NELMIN = 4
    TEBEG = 300.0 ; TEEND = 600.0 ; NBLOCK = 5 ; KBLOCK = 50 ; SMASS = 0.5
    ISYM = 0 ; ISMEAR = 0 ; SIGMA = 0.05
    ISPIN = 2 ; MAGMOM = 60*0.6 4*-1.5
    GGA = PE ; METAGGA = R2SCAN
    LHFCALC = .TRUE. ; HFSCREEN = 0.2 ; AEXX = 0.25
    IVDW = 12
    LDAU = T ; LDAUL = 2*-1 1*2 ; LDAUU = 2*0.0 1*4.3 ; LDAUJ = 3*0.0
    PREC = Accurate ; ALGO = Fast ; LORBIT = 11 ; LREAL = Auto
    LWAVE = .FALSE. ; LCHARG = F ; LPLANE = .TRUE. ; LSCALU = .FALSE.
    NPAR = 4 ; NCORE = 8 ; KPAR = 2
    NELECT = 128.0 ; NUPDOWN = 2
    LSORBIT = .FALSE. ; LNONCOLLINEAR = F ; SAXIS = 0 0 1
    LSOL = .TRUE. ; EB_K = 78.4 ; IDIPOL = 3 ; LDIPOL = T
    """
    tags = parse_incar(incar_text)
    assert tags["SYSTEM"] == "LiFePO4 AIMD run"
    assert tags["ISTART"] == 0 and tags["ICHARG"] == 2 and tags["ISIF"] == 2
    assert tags["IBRION"] == 0 and tags["NSW"] == 2000 and tags["POTIM"] == 1.5
    assert tags["ENCUT"] == 520.0 and abs(tags["EDIFF"] - 1.0e-6) < 1.0e-18
    assert tags["EDIFFG"] == -0.02 and tags["NELM"] == 100 and tags["NELMIN"] == 4
    assert tags["TEBEG"] == 300.0 and tags["TEEND"] == 600.0 and tags["SMASS"] == 0.5
    assert tags["ISPIN"] == 2 and len(tags["MAGMOM"]) == 64
    assert tags["MAGMOM"][0] == 0.6 and tags["MAGMOM"][-1] == -1.5
    assert tags["GGA"] == "PE" and tags["METAGGA"] == "R2SCAN"
    assert tags["LHFCALC"] is True and tags["HFSCREEN"] == 0.2 and tags["AEXX"] == 0.25
    assert tags["IVDW"] == 12
    assert tags["LDAU"] is True and tags["LDAUL"] == [-1, -1, 2]
    assert tags["LDAUU"] == [0.0, 0.0, 4.3] and tags["LDAUJ"] == [0.0, 0.0, 0.0]
    assert (
        tags["PREC"] == "Accurate"
        and tags["ALGO"] == "Fast"
        and tags["LREAL"] == "Auto"
    )
    assert tags["LWAVE"] is False and tags["LCHARG"] is False and tags["LPLANE"] is True
    assert (
        tags["LSCALU"] is False
        and tags["NPAR"] == 4
        and tags["NCORE"] == 8
        and tags["KPAR"] == 2
    )
    assert tags["NELECT"] == 128.0 and tags["NUPDOWN"] == 2
    assert (
        tags["LSORBIT"] is False
        and tags["LNONCOLLINEAR"] is False
        and tags["SAXIS"] == [0, 0, 1]
    )
    assert (
        tags["LSOL"] is True
        and tags["EB_K"] == 78.4
        and tags["IDIPOL"] == 3
        and tags["LDIPOL"] is True
    )


def test_kpoints_modes() -> None:
    """Verify Automatic, Gamma, Monkhorst-Pack, Line-mode, and Explicit KPOINTS parsing."""
    kp_auto = parse_kpoints("""Auto
0
Automatic
25.0
""")
    assert kp_auto.mode == "automatic" and kp_auto.length == 25.0

    # Pymatgen-style Gamma KPOINTS without shift line
    kp_g = parse_kpoints("""pymatgen Gamma
0
Gamma
4 4 4
""")
    assert (
        kp_g.mode == "gamma"
        and kp_g.mesh == (4, 4, 4)
        and kp_g.shift == (0.0, 0.0, 0.0)
    )

    kp_mp = parse_kpoints("""MP mesh
0
Monkhorst-Pack
3 3 3
0.5 0.0 0.5
""")
    assert (
        kp_mp.mode == "monkhorst-pack"
        and kp_mp.mesh == (3, 3, 3)
        and kp_mp.shift == (0.5, 0.0, 0.5)
    )

    kp_line = parse_kpoints("""Band path
5
Line-mode
Reciprocal
0.0 0.0 0.0 ! Gamma
0.5 0.0 0.5 ! X

0.5 0.0 0.5 ! X
0.5 0.5 0.5 ! L
""")
    assert (
        kp_line.mode == "line"
        and kp_line.kpts is not None
        and kp_line.kpts.shape == (10, 3)
    )
    assert kp_line.line_segments is not None and len(kp_line.line_segments) == 2
    assert kp_line.line_segments[0][2] == "Gamma" and kp_line.line_segments[0][3] == "X"

    kp_exp = parse_kpoints("""Explicit
2
Reciprocal
0.0 0.0 0.0 1.0
0.5 0.5 0.5 3.0
""")
    assert (
        kp_exp.mode == "explicit"
        and kp_exp.kpts is not None
        and kp_exp.weights is not None
    )
    assert kp_exp.kpts.shape == (2, 3) and np.allclose(kp_exp.weights, [1.0, 3.0])


def test_poscar_roundtrip_sd_vel() -> None:
    """Verify VASP5/VASP4 POSCAR, negative volume scaling, Selective dynamics, and velocities round-trip."""
    poscar_neg = """Negative volume LiF
-16.0
 1.0 0.0 0.0
 0.0 1.0 0.0
 0.0 0.0 1.0
 Li F
 1 1
Selective dynamics
Direct
 0.0 0.0 0.0 F F F
 0.5 0.5 0.5 T T F
Cartesian
 0.001 -0.002 0.003
 -0.001 0.002 -0.003
"""
    p = parse_poscar(poscar_neg)
    assert abs(p.volume - 16.0) < 1.0e-12
    assert p.symbols == ["Li", "F"] and p.counts == [1, 1]
    assert p.selective_dynamics is not None
    assert np.array_equal(
        p.selective_dynamics, [[False, False, False], [True, True, False]]
    )
    assert p.velocities is not None and np.allclose(
        p.velocities[0], [0.001, -0.002, 0.003]
    )

    rt_text = write_poscar(p, direct=True, vasp5=True)
    p2 = parse_poscar(rt_text)
    assert np.allclose(p2.lattice, p.lattice, atol=1.0e-12)
    assert np.allclose(p2.positions, p.positions, atol=1.0e-12)
    assert p2.selective_dynamics is not None and np.array_equal(
        p2.selective_dynamics, p.selective_dynamics
    )
    assert p2.velocities is not None and np.allclose(
        p2.velocities, p.velocities, atol=1.0e-10
    )

    # VASP4 without element line
    poscar_v4 = """VASP4 Si
5.43
 0.0 0.5 0.5
 0.5 0.0 0.5
 0.5 0.5 0.0
 2
Direct
 0.0 0.0 0.0
 0.25 0.25 0.25
"""
    p4 = parse_poscar(poscar_v4, species=["Si"])
    assert p4.atom_symbols == ["Si", "Si"] and abs(p4.volume - 0.25 * 5.43**3) < 1.0e-10


def test_potcar_synthetic_multispecies(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify multi-species synthetic POTCAR parsing and in-memory load_potcar_dir resolution."""
    pot_ba = _make_synthetic_potcar_species(
        "Ba_sv", zval=10.0, pomass=137.327, enmax=187.18, lexch="PE"
    )
    pot_o = _make_synthetic_potcar_species(
        "O", zval=6.0, pomass=15.999, enmax=400.0, lexch="PE"
    )
    species = parse_potcar(pot_ba + pot_o)
    assert len(species) == 2

    ba, ox = species
    assert ba.element == "Ba" and ba.variant == "Ba_sv" and ba.lexch == "PE"
    assert abs(ba.zval - 10.0) < 1.0e-12 and abs(ba.pomass - 137.327) < 1.0e-12
    assert abs(ba.enmax - 187.18) < 1.0e-12 and ba.lpaw is True and ba.lultra is False
    assert len(ba.atomic_config) == 2 and len(ba.channels) == 2
    assert (
        ba.v_loc_q.size == 10 and ba.core_charge_q.size == 8 and ba.tau_core_q.size == 8
    )
    assert len(ba.nonlocal_parts) == 2
    assert ba.nonlocal_parts[0].l == 0 and ba.nonlocal_parts[0].nproj == 2
    assert ba.nonlocal_parts[0].dij0.shape == (2, 2)
    assert ba.nonlocal_parts[0].beta_q.shape == (2, 6) and ba.nonlocal_parts[
        0
    ].beta_r.shape == (2, 6)
    assert ba.paw_radial is not None
    assert ba.paw_radial.rgrid.size == 6 and ba.paw_radial.ae_pot.size == 6
    assert len(ba.paw_radial.ps_waves) == 1 and len(ba.paw_radial.ae_waves) == 1
    assert ox.element == "O" and abs(ox.enmax - 400.0) < 1.0e-12

    # In-memory test of load_potcar_dir without touching disk
    virtual_fs = {
        pathlib.Path("/virtual/pp/potpaw_PBE/Ba_sv/POTCAR"): pot_ba,
        pathlib.Path("/virtual/pp/potpaw_PBE/O/POTCAR"): pot_o,
    }
    monkeypatch.setattr(pathlib.Path, "is_file", lambda self: self in virtual_fs)
    monkeypatch.setattr(
        pathlib.Path, "read_text", lambda self, *a, **kw: virtual_fs[self]
    )

    loaded = load_potcar_dir(
        ["Ba", "O"], potcar_dir="/virtual/pp", variants={"Ba": "Ba_sv"}
    )
    assert [sp.variant for sp in loaded] == ["Ba_sv", "O"]

    with pytest.raises(FileNotFoundError):
        load_potcar_dir(["Fe"], potcar_dir="/virtual/pp")


def test_pw_scf_forces_stress_fd() -> None:
    """Verify live C11 PW-DFT SCF, analytic forces, and Cauchy stress vs central FD (< 1e-6)."""
    # Displaced diamond Si cell for non-zero analytic forces
    poscar_d = _si_diamond_poscar(a_ang=5.43, disp_ang=(0.04, -0.03, 0.02))
    incar = """ENCUT = 163.268
EDIFF = 1E-10
ISMEAR = 0
SIGMA = 0.05
GGA = CA
ISIF = 2
"""
    kpts = """Gamma
0
Gamma
2 2 2
"""
    pot_si = _make_synthetic_potcar_species(
        "Si", zval=4.0, pomass=28.085, enmax=245.345, lexch="CA"
    )

    res = run_vasp(
        poscar=poscar_d,
        incar=incar,
        kpoints=kpts,
        potcar=pot_si,
        nfft=(16, 16, 16),
        nthreads=2,
    )
    assert res.converged
    assert res.potcar_species is not None and res.potcar_species[0].element == "Si"
    assert res.forces_au.shape == (2, 3)
    assert res.stress_au is not None and res.stress_au.shape == (3, 3)

    # Central finite-difference force verification (< 1e-6 Ha/bohr)
    h_bohr = 1.0e-4
    h_ang = h_bohr * _units.BOHR
    for ax in range(3):
        dp = [0.04, -0.03, 0.02]
        dm = [0.04, -0.03, 0.02]
        dp[ax] += h_ang
        dm[ax] -= h_ang
        ep = run_vasp(
            poscar=_si_diamond_poscar(5.43, (dp[0], dp[1], dp[2])),
            incar=incar,
            kpoints=kpts,
            potcar=pot_si,
            nfft=(16, 16, 16),
            nthreads=2,
        ).e_free
        em = run_vasp(
            poscar=_si_diamond_poscar(5.43, (dm[0], dm[1], dm[2])),
            incar=incar,
            kpoints=kpts,
            potcar=pot_si,
            nfft=(16, 16, 16),
            nthreads=2,
        ).e_free
        fd_f = -(ep - em) / (2.0 * h_bohr)
        err = abs(res.forces_au[1, ax] - fd_f)
        assert err < 1.0e-6, (
            f"force ax={ax} ana={res.forces_au[1, ax]:.8f} fd={fd_f:.8f} err={err:.2e}"
        )

    # Central finite-difference stress verification (< 1e-6 Ha/bohr^3) on sheared diamond Si
    p_base = parse_poscar(_si_diamond_poscar(5.43))
    shear = np.array(
        [[1.0, 0.02, 0.0], [0.02, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
    )
    lat_sh = p_base.lattice @ shear.T
    pos_sh = p_base.positions @ shear.T
    res_s = run_vasp(
        poscar=write_poscar(
            lat_sh, symbols=["Si", "Si"], positions=pos_sh, direct=False
        ),
        incar=incar,
        kpoints=kpts,
        nfft=(16, 16, 16),
        nthreads=2,
    )
    assert res_s.converged and res_s.stress_au is not None
    eps = 1.0e-4
    vol_au = res_s.volume_au
    for al, be in [(0, 0), (0, 1)]:
        de = np.zeros((3, 3), dtype=np.float64)
        de[al, be] = de[be, al] = eps
        lp = lat_sh @ (np.eye(3) + de).T
        lm = lat_sh @ (np.eye(3) - de).T
        pp = pos_sh @ (np.eye(3) + de).T
        pm = pos_sh @ (np.eye(3) - de).T
        ep = run_vasp(
            poscar=write_poscar(lp, symbols=["Si", "Si"], positions=pp, direct=False),
            incar=incar,
            kpoints=kpts,
            nfft=(16, 16, 16),
            nthreads=2,
        ).e_free
        em = run_vasp(
            poscar=write_poscar(lm, symbols=["Si", "Si"], positions=pm, direct=False),
            incar=incar,
            kpoints=kpts,
            nfft=(16, 16, 16),
            nthreads=2,
        ).e_free
        mult = 1.0 if al == be else 2.0
        fd_sig = (ep - em) / (2.0 * eps * mult * vol_au)
        err = abs(res_s.stress_au[al, be] - fd_sig)
        assert err < 1.0e-6, (
            f"stress ({al},{be}) ana={res_s.stress_au[al, be]:.8f} fd={fd_sig:.8f} err={err:.2e}"
        )


def test_relax_selective_dynamics_and_cell() -> None:
    """Verify IBRION=2 ionic relaxation honors Selective dynamics and ISIF=3 relaxes cell volume."""
    sd = np.array([[False, False, False], [True, True, True]], dtype=bool)
    poscar = _h2_box_poscar(box_ang=3.6, bond_ang=0.95, sd=sd)
    incar = """ENCUT = 180.0
EDIFF = 1E-8
EDIFFG = -0.05
IBRION = 2
ISIF = 2
NSW = 6
GGA = CA
ISMEAR = 0
SIGMA = 0.05
"""
    res = run_vasp(poscar=poscar, incar=incar, nfft=(12, 12, 12), nthreads=2)
    assert res.converged and len(res.steps) >= 2
    # Atom 0 is frozen via Selective dynamics
    assert np.allclose(res.final_poscar.positions[0], [0.0, 0.0, 0.0], atol=1.0e-15)
    # Free energy decreases along relaxation
    assert res.steps[-1].energy_free <= res.steps[0].energy_free + 1.0e-8

    # Cell+ion relaxation (ISIF=3)
    incar_cell = """ENCUT = 180.0
EDIFF = 1E-8
IBRION = 2
ISIF = 3
NSW = 3
GGA = CA
ISMEAR = 0
SIGMA = 0.05
"""
    res_c = run_vasp(
        poscar=_h2_box_poscar(box_ang=3.2, bond_ang=0.80),
        incar=incar_cell,
        nfft=(12, 12, 12),
        nthreads=2,
    )
    assert res_c.converged and len(res_c.steps) >= 2
    assert res_c.steps[-1].energy_free <= res_c.steps[0].energy_free + 1.0e-8


def test_aimd_nve_nvt() -> None:
    """Verify IBRION=0 AIMD (NVE and NVT) with Selective dynamics and OSZICAR MD formatting."""
    sd = np.array([[False, False, False], [True, True, True]], dtype=bool)
    poscar = _h2_box_poscar(box_ang=3.6, bond_ang=0.80, sd=sd)
    incar_nvt = """ENCUT = 160.0
EDIFF = 1E-7
IBRION = 0
NSW = 4
POTIM = 0.5
TEBEG = 300.0
TEEND = 300.0
SMASS = 0.5
GGA = CA
ISMEAR = 0
SIGMA = 0.05
"""
    res = run_vasp(
        poscar=poscar, incar=incar_nvt, nfft=(12, 12, 12), nthreads=2, seed=42
    )
    assert res.converged and len(res.steps) == 4
    assert np.allclose(res.final_poscar.positions[0], [0.0, 0.0, 0.0], atol=1.0e-15)
    assert (
        np.linalg.norm(res.final_poscar.positions[1] - np.array([0.80, 0.0, 0.0]))
        > 1.0e-6
    )
    assert all(st.temperature > 0.0 and st.energy_kin_ion > 0.0 for st in res.steps)
    oszi = res.oszicar()
    md_lines = [ln for ln in oszi.splitlines() if "T=" in ln and "EK=" in ln]
    elec_lines = [ln for ln in oszi.splitlines() if ln.startswith("DAV:")]
    assert len(md_lines) == 4
    assert len(elec_lines) >= 4


def test_phonons_ibrion5() -> None:
    """Verify IBRION=5 finite-difference phonons with Selective dynamics."""
    sd = np.array([[False, False, False], [True, True, True]], dtype=bool)
    poscar = _h2_box_poscar(box_ang=3.6, bond_ang=0.76, sd=sd)
    incar = """ENCUT = 160.0
EDIFF = 1E-9
IBRION = 5
NFREE = 2
POTIM = 0.02
GGA = CA
ISMEAR = 0
SIGMA = 0.05
"""
    res = run_vasp(poscar=poscar, incar=incar, nfft=(12, 12, 12), nthreads=2)
    assert res.converged
    assert res.phonon_freqs_cm1 is not None and res.phonon_freqs_cm1.shape == (3,)
    assert res.phonon_modes is not None and res.phonon_modes.shape == (3, 3)
    # Orthonormal eigenvectors and positive H-H stretching frequency
    assert np.allclose(res.phonon_modes.T @ res.phonon_modes, np.eye(3), atol=1.0e-12)
    assert float(np.max(res.phonon_freqs_cm1)) > 100.0
    out = res.outcar()
    assert "Eigenvectors and eigenvalues of the dynamical matrix" in out


def test_outfmt_in_memory() -> None:
    """Verify authentic VASP OUTCAR, OSZICAR, CONTCAR, EIGENVAL, and vasprun.xml with zero custom banners."""
    res = run_vasp(
        poscar=_h2_box_poscar(box_ang=3.6, bond_ang=0.76),
        incar="""SYSTEM = H2_test
ENCUT = 160.0
EDIFF = 1E-8
GGA = CA
ISIF = 2
""",
        nfft=(12, 12, 12),
        nthreads=2,
    )
    outcar = format_outcar(res)
    oszicar = format_oszicar(res)
    contcar = format_contcar(res)
    vasprun = format_vasprun_xml(res)
    eigenval = format_eigenval(res)

    for label, text in (
        ("OUTCAR", outcar),
        ("OSZICAR", oszicar),
        ("CONTCAR", contcar),
        ("vasprun.xml", vasprun),
        ("EIGENVAL", eigenval),
    ):
        assert "gdft" not in text.lower(), f"non-standard gdft string found in {label}"

    # Authentic VASP 6.4.2 OUTCAR sections
    for required in (
        "vasp.6.4.2",
        "executed on",
        "running",
        "INCAR:",
        "POTCAR:",
        "ions per type",
        "direct lattice vectors",
        "FREE ENERGIE OF THE ION-ELECTRON SYSTEM (eV)",
        "TOTAL-FORCE (eV/Angst)",
        "in kB",
        "General timing and accounting informations for this job:",
    ):
        assert required in outcar, f"missing OUTCAR section: {required}"

    # OSZICAR electronic + ionic sections
    assert "DAV:" in oszicar and "F=" in oszicar and "E0=" in oszicar
    assert parse_poscar(contcar).natm == 2
    assert "CAR" in eigenval

    root = ET.fromstring(vasprun)
    assert root.tag == "modeling"
    prog = root.find("./generator/i[@name='program']")
    ver = root.find("./generator/i[@name='version']")
    assert prog is not None and prog.text == "vasp"
    assert ver is not None and ver.text == "6.4.2"
    assert root.find("./parameters") is not None
    assert root.find("./atominfo/array[@name='atomtypes']") is not None
    assert root.find("./structure[@name='initialpos']") is not None
    assert root.find("./structure[@name='finalpos']") is not None
    calcs = root.findall("./calculation")
    assert len(calcs) == 1
    assert calcs[0].find("./scstep/energy") is not None
    assert calcs[0].find("./dos/i[@name='efermi']") is not None


def test_outfmt_ase_roundtrip_static_and_stress() -> None:
    """Verify real ase.io.read parses OUTCAR, vasprun.xml, and CONTCAR accurately in memory."""
    ase_io = pytest.importorskip("ase.io")
    from ase.constraints import FixAtoms, FixScaled

    sd = np.array([[False, False, False], [True, False, True]], dtype=bool)
    res = run_vasp(
        poscar=_h2_box_poscar(box_ang=3.6, bond_ang=0.82, sd=sd),
        incar="""SYSTEM = H2_ase_rt
ENCUT = 160.0
EDIFF = 1E-8
GGA = CA
ISIF = 2
""",
        nfft=(12, 12, 12),
        nthreads=2,
    )
    outcar_text = format_outcar(res)
    xml_text = format_vasprun_xml(res)
    contcar_text = format_contcar(res)
    ref_ase = res.to_ase()

    atoms_out = ase_io.read(_NamedStringIO(outcar_text, "OUTCAR"), format="vasp-out")
    atoms_xml = ase_io.read(io.StringIO(xml_text), format="vasp-xml")
    atoms_cnt = ase_io.read(io.StringIO(contcar_text), format="vasp")

    for atoms in (atoms_out, atoms_xml):
        assert atoms.get_chemical_symbols() == ["H", "H"]
        assert abs(atoms.get_potential_energy() - res.energy_ev) < 1.0e-7
        assert (
            abs(atoms.get_potential_energy(force_consistent=True) - res.energy_free_ev)
            < 1.0e-7
        )
        assert np.allclose(atoms.cell.array, res.final_poscar.lattice, atol=1.0e-7)
        assert np.allclose(
            atoms.get_positions(), res.final_poscar.positions, atol=1.0e-5
        )
        assert np.allclose(
            atoms.get_forces(apply_constraint=False), res.forces_ev_ang, atol=1.0e-5
        )
        assert np.allclose(
            atoms.get_stress(voigt=True), ref_ase.get_stress(voigt=True), atol=1.0e-5
        )
        assert abs(atoms.calc.get_fermi_level() - res.e_fermi_ev) < 1.0e-3

    # Selective dynamics constraints round-trip through both vasprun.xml and CONTCAR
    for atoms_sd in (atoms_xml, atoms_cnt):
        assert any(isinstance(c, FixAtoms) for c in atoms_sd.constraints)
        assert any(isinstance(c, FixScaled) for c in atoms_sd.constraints)
    assert np.allclose(
        atoms_cnt.get_positions(), res.final_poscar.positions, atol=1.0e-12
    )


def test_outfmt_spin_polarized_ispin2() -> None:
    """Verify ISPIN=2 formatting across OUTCAR, vasprun.xml, and EIGENVAL with ASE parsing."""
    ase_io = pytest.importorskip("ase.io")

    res = run_vasp(
        poscar=_h2_box_poscar(box_ang=3.6, bond_ang=0.78),
        incar="""SYSTEM = H2_spin
ENCUT = 160.0
EDIFF = 1E-8
ISPIN = 2
GGA = CA
ISIF = 2
""",
        nfft=(12, 12, 12),
        nthreads=2,
    )
    outcar = format_outcar(res)
    vasprun = format_vasprun_xml(res)
    eigenval = format_eigenval(res)

    assert "ISPIN  =      2" in outcar
    assert "spin component 1" in outcar and "spin component 2" in outcar

    atoms_out = ase_io.read(_NamedStringIO(outcar, "OUTCAR"), format="vasp-out")
    atoms_xml = ase_io.read(io.StringIO(vasprun), format="vasp-xml")
    assert atoms_out.calc.get_number_of_spins() == 2
    assert atoms_xml.calc.get_number_of_spins() == 2
    assert abs(atoms_out.get_potential_energy() - res.energy_ev) < 1.0e-7
    assert abs(atoms_xml.get_potential_energy() - res.energy_ev) < 1.0e-7

    # EIGENVAL ISPIN=2 header and 5-column band lines (index, e_up, e_dn, occ_up, occ_dn)
    eig_lines = eigenval.splitlines()
    assert eig_lines[0].split()[-1] == "2"
    nk, nb = res.eigvals_ev.shape
    assert int(eig_lines[5].split()[1]) == nk
    assert int(eig_lines[5].split()[2]) == nb
    first_band_cols = eig_lines[8].split()
    assert len(first_band_cols) == 5 and first_band_cols[0] == "1"


def test_outfmt_multistep_relax_and_aimd_ase() -> None:
    """Verify multi-step ISIF=3 relaxation and IBRION=0 AIMD trajectories parse via ase.io.read(..., index=':')."""
    ase_io = pytest.importorskip("ase.io")

    # Multi-step ISIF=3 cell+ion relaxation
    res_rel = run_vasp(
        poscar=_h2_box_poscar(box_ang=3.3, bond_ang=0.82),
        incar="""SYSTEM = H2_isif3
ENCUT = 160.0
EDIFF = 1E-8
IBRION = 2
ISIF = 3
NSW = 3
GGA = CA
ISMEAR = 0
SIGMA = 0.05
""",
        nfft=(12, 12, 12),
        nthreads=2,
    )
    n_rel = len(res_rel.steps)
    assert n_rel >= 2

    traj_out = ase_io.read(
        _NamedStringIO(format_outcar(res_rel), "OUTCAR"), format="vasp-out", index=":"
    )
    traj_xml = ase_io.read(
        io.StringIO(format_vasprun_xml(res_rel)), format="vasp-xml", index=":"
    )
    assert len(traj_out) == n_rel and len(traj_xml) == n_rel
    for idx, st in enumerate(res_rel.steps):
        for frame in (traj_out[idx], traj_xml[idx]):
            assert abs(frame.get_potential_energy() - st.energy_tot) < 1.0e-7
            assert np.allclose(frame.cell.array, st.lattice, atol=1.0e-6)
            assert np.allclose(frame.get_positions(), st.positions, atol=1.0e-5)
            assert np.allclose(
                frame.get_forces(apply_constraint=False), st.forces, atol=1.0e-5
            )
            assert frame.get_stress(voigt=True).shape == (6,)

    # Multi-step IBRION=0 AIMD trajectory
    res_md = run_vasp(
        poscar=_h2_box_poscar(box_ang=3.6, bond_ang=0.80),
        incar="""SYSTEM = H2_aimd
ENCUT = 160.0
EDIFF = 1E-7
IBRION = 0
NSW = 4
POTIM = 0.5
TEBEG = 300.0
TEEND = 300.0
SMASS = 0.5
GGA = CA
ISMEAR = 0
SIGMA = 0.05
""",
        nfft=(12, 12, 12),
        nthreads=2,
        seed=7,
    )
    md_out = ase_io.read(
        _NamedStringIO(format_outcar(res_md), "OUTCAR"), format="vasp-out", index=":"
    )
    md_xml = ase_io.read(
        io.StringIO(format_vasprun_xml(res_md)), format="vasp-xml", index=":"
    )
    assert len(md_out) == 4 and len(md_xml) == 4
    for idx, st in enumerate(res_md.steps):
        assert abs(md_out[idx].get_potential_energy() - st.energy_tot) < 1.0e-7
        assert abs(md_xml[idx].get_potential_energy() - st.energy_tot) < 1.0e-7
        assert np.allclose(md_out[idx].get_positions(), st.positions, atol=1.0e-5)
        assert np.allclose(md_xml[idx].get_positions(), st.positions, atol=1.0e-5)


def test_eigenval_kpoints_and_parser_edge_cases() -> None:
    """Verify multi-k-point EIGENVAL blocks, multi-species OUTCAR POTCAR parsing, and parser edge cases."""
    ase_io = pytest.importorskip("ase.io")

    # Multi-k-point diamond Si with synthetic POTCAR
    pot_si = _make_synthetic_potcar_species(
        "Si", zval=4.0, pomass=28.085, enmax=245.345, lexch="CA"
    )
    res_si = run_vasp(
        poscar=_si_diamond_poscar(a_ang=5.43),
        incar="""SYSTEM = Si_kpts
ENCUT = 160.0
EDIFF = 1E-8
GGA = CA
ISIF = 2
""",
        kpoints="""Gamma 2x2x2
0
Gamma
2 2 2
""",
        potcar=pot_si,
        nfft=(12, 12, 12),
        nthreads=2,
    )
    eig_txt = format_eigenval(res_si)
    eig_lines = eig_txt.splitlines()
    nelec_i, nk_i, nb_i = (int(x) for x in eig_lines[5].split())
    assert nelec_i == round(res_si.nelec)
    assert nk_i == res_si.kpts_frac.shape[0] and nk_i >= 2
    assert nb_i == res_si.eigvals_ev.shape[1]
    assert "Si_kpts" in eig_lines[4]
    # Verify every k-point block has header + nb band lines
    cursor = 6
    for ik in range(nk_i):
        assert eig_lines[cursor] == ""
        kp_vals = [float(x) for x in eig_lines[cursor + 1].split()]
        assert len(kp_vals) == 4
        assert np.allclose(kp_vals[:3], res_si.kpts_frac[ik], atol=1.0e-6)
        assert abs(kp_vals[3] - res_si.kpts_wgt[ik]) < 1.0e-6
        for ib in range(nb_i):
            b_cols = eig_lines[cursor + 2 + ib].split()
            assert int(b_cols[0]) == ib + 1
            assert len(b_cols) == 3
        cursor += 2 + nb_i

    # Verify OUTCAR two-pass POTCAR and k-point/eigenvalue parsing by ASE, plus vasprun.xml IBZ k-points
    atoms_si = ase_io.read(
        _NamedStringIO(format_outcar(res_si), "OUTCAR"), format="vasp-out"
    )
    atoms_si_xml = ase_io.read(
        io.StringIO(format_vasprun_xml(res_si)), format="vasp-xml"
    )
    assert atoms_si.get_chemical_symbols() == ["Si", "Si"]
    assert len(atoms_si.calc.kpts) == nk_i
    assert np.allclose(
        atoms_si.calc.get_eigenvalues(kpt=0), res_si.eigvals_ev[0], atol=1.0e-3
    )
    assert atoms_si_xml.calc.get_ibz_k_points().shape == (nk_i, 3)
    assert np.allclose(
        atoms_si_xml.calc.get_eigenvalues(kpt=0), res_si.eigvals_ev[0], atol=1.0e-3
    )

    # INCAR edge cases: empty/comments-only, Fortran D exponents, inline # and ! comments
    assert (
        parse_incar("""
    # comment only
    ! bang comment only
    """)
        == {}
    )
    edge_tags = parse_incar("""
    ENCUT = 400.0 # hash comment
    EDIFF = 1.0d-7 ! bang comment
    ISMEAR = -5 ; SIGMA = 0.05
    MAGMOM = 2*1.5 2*-1.5
    """)
    assert edge_tags["ENCUT"] == 400.0
    assert abs(edge_tags["EDIFF"] - 1.0e-7) < 1.0e-18
    assert edge_tags["ISMEAR"] == -5 and edge_tags["MAGMOM"] == [1.5, 1.5, -1.5, -1.5]

    # KPOINTS edge case: Gamma with non-zero shift
    kp_shift = parse_kpoints("""Shifted Gamma
0
Gamma
2 2 2
0.25 0.25 0.25
""")
    assert kp_shift.mode == "gamma" and kp_shift.shift == (0.25, 0.25, 0.25)

    # POTCAR edge case: empty string fails loud with GDFTValidationError
    with pytest.raises(GDFTValidationError):
        parse_potcar("")


def test_ase_atoms_roundtrip() -> None:
    """Verify real ase.Atoms interoperability including FixAtoms and FixScaled constraints."""
    ase = pytest.importorskip("ase")
    from ase.constraints import FixAtoms, FixScaled

    atoms = ase.Atoms(
        symbols=["H", "H"],
        positions=[[0.0, 0.0, 0.0], [0.78, 0.0, 0.0]],
        cell=np.eye(3) * 3.6,
        pbc=True,
    )
    atoms.set_constraint(
        [FixAtoms(indices=[0]), FixScaled(1, mask=[False, True, True])]
    )

    job = VaspJob.from_ase(
        atoms,
        incar={"ENCUT": 160.0, "EDIFF": 1.0e-8, "GGA": "CA", "ISIF": 2},
        nfft=(12, 12, 12),
        nthreads=2,
    )
    assert job.poscar.selective_dynamics is not None
    assert np.array_equal(
        job.poscar.selective_dynamics, [[False, False, False], [True, False, False]]
    )

    atoms_rt = job.to_ase()
    assert isinstance(atoms_rt, ase.Atoms)
    assert atoms_rt.get_chemical_symbols() == ["H", "H"]
    assert np.allclose(atoms_rt.cell.array, atoms.cell.array, atol=1.0e-12)
    assert np.allclose(atoms_rt.get_positions(), atoms.get_positions(), atol=1.0e-12)
    assert len(atoms_rt.constraints) == 2

    res = job.run()
    atoms_out = res.to_ase()
    assert abs(atoms_out.get_potential_energy() - res.energy_ev) < 1.0e-10
    assert np.allclose(
        atoms_out.get_forces(apply_constraint=False), res.forces_ev_ang, atol=1.0e-10
    )
    assert np.allclose(
        atoms_out.get_forces(apply_constraint=True)[0], [0.0, 0.0, 0.0], atol=1.0e-15
    )
    stress_voigt = atoms_out.get_stress(voigt=True)
    assert stress_voigt.shape == (6,)
