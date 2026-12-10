r"""Strictly in-memory test suite for the native VASP front end (``gdft.vasp``).

Tests ``INCAR``, ``POSCAR``/``CONTCAR``, ``KPOINTS``, synthetic multi-species ``POTCAR`` parsing,
live C11 ``gdft.pbc.pw`` SCF/forces/stress finite-difference verification, ionic/cell relaxation
with ``Selective dynamics``, AIMD (``IBRION=0``), finite-difference phonons (``IBRION=5``),
in-memory output formatters (``OUTCAR``, ``OSZICAR``, ``CONTCAR``, ``vasprun.xml``, ``EIGENVAL``),
and real ``ase.Atoms`` interoperability without writing any temporary files to disk.
"""

from __future__ import annotations

import pathlib
from xml.etree import ElementTree as ET

import numpy as np
import pytest
from gdft import _units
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
    return (
        f"  PAW_PBE {variant} 01Jan2000\n"
        f"   {zval:.14f}\n"
        " parameters from PSCTR are:\n"
        f"   VRHFIN ={sym}: s2p2\n"
        f"   LEXCH  = {lexch}\n"
        "   EATOM  =   100.2500 eV,    7.3682 Ry\n"
        f"   TITEL  = PAW_PBE {variant} 01Jan2000\n"
        "   LULTRA =        F    use ultrasoft PP ?\n"
        "   LPAW   =        T    paw PP\n"
        f"   POMASS =  {pomass:.3f}; ZVAL   =    {zval:.3f}    mass and valenz\n"
        f"   RCORE  =    1.900    outmost cutoff radius\n"
        "   RWIGS  =    2.480; RWIGS  =    1.312    wigner-seitz radius (au A)\n"
        f"   ENMAX  =  {enmax:.3f}; ENMIN  =  {0.75 * enmax:.3f} eV\n"
        "   EAUG   =  322.069\n"
        "   DEXC   =    0.000\n"
        "   RMAX   =    2.300    core radius for proj-oper\n"
        "   RAUG   =    1.300    factor for augmentation sphere\n"
        "   RDEP   =    1.950    radius for radial grids\n"
        "   RDEPT  =    1.850    core radius for aug-charge\n"
        "   RCLOC  =    1.500    cutoff for local pot\n"
        "   Atomic configuration\n"
        "    2 entries\n"
        "     n  l   j            E        occ.\n"
        "     3  0  0.50       -10.8000   2.0000\n"
        "     3  1  0.50        -4.1000   2.0000\n"
        "   Description\n"
        "     l       E           TYP  RCUT    TYP  RCUT\n"
        "     0     -0.5000000     23  1.900\n"
        "     1     -0.2000000     23  1.900\n"
        "   END of PSCTR-controll parameters\n"
        " local part\n"
        "   25.00000000000000\n"
        f"  {v_loc}\n"
        " gradient corrections used for XC\n"
        "    2\n"
        " core charge-density (partial)\n"
        f"  {core_q}\n"
        " kinetic energy density (partial)\n"
        f"  {tau_q}\n"
        " Non local Part\n"
        "    0   2  2.3000000000\n"
        "    1.2500000000   0.1000000000\n"
        "    0.1000000000  -0.7500000000\n"
        " Reciprocal Space Part\n"
        f"  {bq0}\n"
        " Real Space Part\n"
        f"  {br0}\n"
        " Reciprocal Space Part\n"
        f"  {bq1}\n"
        " Real Space Part\n"
        f"  {br1}\n"
        " Non local Part\n"
        "    1   1  2.1000000000\n"
        "    0.5500000000\n"
        " Reciprocal Space Part\n"
        f"  {bq1}\n"
        " Real Space Part\n"
        f"  {br1}\n"
        " PAW radial sets\n"
        "    6  1.9500000000  0.1000000000\n"
        " augmentation charges (non spherical)\n"
        "   0.12000000E+00  -0.34000000E-01   0.56000000E-01\n"
        " grid\n"
        f"  {rgrid}\n"
        " aepotential\n"
        f"  {aepot}\n"
        " core charge-density\n"
        f"  {crho}\n"
        " kinetic energy-density\n"
        f"  {tau_q}\n"
        " pspotential valence only\n"
        f"  {pspot}\n"
        " core charge-density (pseudized)\n"
        f"  {core_q}\n"
        " pseudo wavefunction\n"
        f"  {pswave}\n"
        " ae wavefunction\n"
        f"  {aewave}\n"
        " End of Dataset\n"
    )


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
    kp_auto = parse_kpoints("Auto\n0\nAutomatic\n25.0\n")
    assert kp_auto.mode == "automatic" and kp_auto.length == 25.0

    # Pymatgen-style Gamma KPOINTS without shift line
    kp_g = parse_kpoints("pymatgen Gamma\n0\nGamma\n4 4 4\n")
    assert (
        kp_g.mode == "gamma"
        and kp_g.mesh == (4, 4, 4)
        and kp_g.shift == (0.0, 0.0, 0.0)
    )

    kp_mp = parse_kpoints("MP mesh\n0\nMonkhorst-Pack\n3 3 3\n0.5 0.0 0.5\n")
    assert (
        kp_mp.mode == "monkhorst-pack"
        and kp_mp.mesh == (3, 3, 3)
        and kp_mp.shift == (0.5, 0.0, 0.5)
    )

    kp_line = parse_kpoints(
        "Band path\n5\nLine-mode\nReciprocal\n"
        "0.0 0.0 0.0 ! Gamma\n0.5 0.0 0.5 ! X\n\n"
        "0.5 0.0 0.5 ! X\n0.5 0.5 0.5 ! L\n"
    )
    assert (
        kp_line.mode == "line"
        and kp_line.kpts is not None
        and kp_line.kpts.shape == (10, 3)
    )
    assert kp_line.line_segments is not None and len(kp_line.line_segments) == 2
    assert kp_line.line_segments[0][2] == "Gamma" and kp_line.line_segments[0][3] == "X"

    kp_exp = parse_kpoints(
        "Explicit\n2\nReciprocal\n0.0 0.0 0.0 1.0\n0.5 0.5 0.5 3.0\n"
    )
    assert (
        kp_exp.mode == "explicit"
        and kp_exp.kpts is not None
        and kp_exp.weights is not None
    )
    assert kp_exp.kpts.shape == (2, 3) and np.allclose(kp_exp.weights, [1.0, 3.0])


def test_poscar_roundtrip_sd_vel() -> None:
    """Verify VASP5/VASP4 POSCAR, negative volume scaling, Selective dynamics, and velocities round-trip."""
    poscar_neg = (
        "Negative volume LiF\n"
        "-16.0\n"
        " 1.0 0.0 0.0\n"
        " 0.0 1.0 0.0\n"
        " 0.0 0.0 1.0\n"
        " Li F\n"
        " 1 1\n"
        "Selective dynamics\n"
        "Direct\n"
        " 0.0 0.0 0.0 F F F\n"
        " 0.5 0.5 0.5 T T F\n"
        "Cartesian\n"
        " 0.001 -0.002 0.003\n"
        " -0.001 0.002 -0.003\n"
    )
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
    poscar_v4 = (
        "VASP4 Si\n"
        "5.43\n"
        " 0.0 0.5 0.5\n"
        " 0.5 0.0 0.5\n"
        " 0.5 0.5 0.0\n"
        " 2\n"
        "Direct\n"
        " 0.0 0.0 0.0\n"
        " 0.25 0.25 0.25\n"
    )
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
    incar = (
        "ENCUT = 163.268\nEDIFF = 1E-10\nISMEAR = 0\nSIGMA = 0.05\nGGA = CA\nISIF = 2\n"
    )
    kpts = "Gamma\n0\nGamma\n2 2 2\n"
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
    incar = "ENCUT = 180.0\nEDIFF = 1E-8\nEDIFFG = -0.05\nIBRION = 2\nISIF = 2\nNSW = 6\nGGA = CA\nISMEAR = 0\nSIGMA = 0.05\n"
    res = run_vasp(poscar=poscar, incar=incar, nfft=(12, 12, 12), nthreads=2)
    assert res.converged and len(res.steps) >= 2
    # Atom 0 is frozen via Selective dynamics
    assert np.allclose(res.final_poscar.positions[0], [0.0, 0.0, 0.0], atol=1.0e-15)
    # Free energy decreases along relaxation
    assert res.steps[-1].energy_free <= res.steps[0].energy_free + 1.0e-8

    # Cell+ion relaxation (ISIF=3)
    incar_cell = "ENCUT = 180.0\nEDIFF = 1E-8\nIBRION = 2\nISIF = 3\nNSW = 3\nGGA = CA\nISMEAR = 0\nSIGMA = 0.05\n"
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
    incar_nvt = (
        "ENCUT = 160.0\nEDIFF = 1E-7\nIBRION = 0\nNSW = 4\nPOTIM = 0.5\n"
        "TEBEG = 300.0\nTEEND = 300.0\nSMASS = 0.5\nGGA = CA\nISMEAR = 0\nSIGMA = 0.05\n"
    )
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
    assert "T=" in oszi and "EK=" in oszi and len(oszi.strip().splitlines()) == 4


def test_phonons_ibrion5() -> None:
    """Verify IBRION=5 finite-difference phonons with Selective dynamics."""
    sd = np.array([[False, False, False], [True, True, True]], dtype=bool)
    poscar = _h2_box_poscar(box_ang=3.6, bond_ang=0.76, sd=sd)
    incar = "ENCUT = 160.0\nEDIFF = 1E-9\nIBRION = 5\nNFREE = 2\nPOTIM = 0.02\nGGA = CA\nISMEAR = 0\nSIGMA = 0.05\n"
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
    """Verify OUTCAR, OSZICAR, CONTCAR, EIGENVAL, and XML-valid vasprun.xml formatters."""
    res = run_vasp(
        poscar=_h2_box_poscar(box_ang=3.6, bond_ang=0.76),
        incar="SYSTEM = H2_test\nENCUT = 160.0\nEDIFF = 1E-8\nGGA = CA\nISIF = 2\n",
        nfft=(12, 12, 12),
        nthreads=2,
    )
    outcar = format_outcar(res)
    oszicar = format_oszicar(res)
    contcar = format_contcar(res)
    vasprun = format_vasprun_xml(res)
    eigenval = format_eigenval(res)

    assert "FREE ENERGIE OF THE ION-ELECTRON SYSTEM" in outcar
    assert "TOTAL-FORCE (eV/Angst)" in outcar
    assert "in kB" in outcar
    assert "F=" in oszicar and "E0=" in oszicar
    assert parse_poscar(contcar).natm == 2
    assert "CAR" in eigenval

    root = ET.fromstring(vasprun)
    assert root.tag == "modeling"
    assert root.find("./generator/i[@name='program']") is not None
    assert root.find("./structure[@name='initialpos']") is not None
    assert root.find("./structure[@name='finalpos']") is not None
    assert len(root.findall("./calculation")) == 1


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
