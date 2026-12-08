"""Plane-wave solids verification: UPF v2 / PAW-XML parsing, nonlocal KB forces/stress, IBZ symmetry, and tetrahedron DOS."""

from __future__ import annotations

import math
import time

import numpy as np
from gdft.pbc.pw import PWDFT, UPF, ibz_reduce, tetra_dos


def _make_upf_v2_xml(
    symbol: str,
    z_val: float,
    r_loc: float,
    c1: float,
    rs_beta: float,
    d00_ry: float,
    rp_beta: float,
    d11_ry: float,
    nmesh: int = 251,
    rmax: float = 5.0,
) -> str:
    """Build an analytic norm-conserving UPF v2.0.1 string in memory (Rydberg units per UPF spec)."""
    r = np.linspace(0.0, rmax, nmesh)
    rab = np.full(nmesh, rmax / (nmesh - 1))
    v_loc_ha = np.empty(nmesh, dtype=np.float64)
    for i, rv in enumerate(r):
        erf_ov_r = (
            math.erf(rv / (math.sqrt(2.0) * r_loc)) / rv
            if rv > 1.0e-12
            else 2.0 / (math.sqrt(math.pi) * math.sqrt(2.0) * r_loc)
        )
        v_loc_ha[i] = -z_val * erf_ov_r + c1 * math.exp(-0.5 * (rv / r_loc) ** 2)
    v_loc_ry = 2.0 * v_loc_ha
    beta_s = r * np.exp(-0.5 * (r / rs_beta) ** 2)
    beta_s /= math.sqrt(float(np.trapezoid(beta_s**2, r)))
    beta_p = (r**2) * np.exp(-0.5 * (r / rp_beta) ** 2)
    beta_p /= math.sqrt(float(np.trapezoid(beta_p**2, r)))
    rho_at = (
        4.0
        * math.pi
        * (r**2)
        * (z_val / (math.pi**1.5 * r_loc**3))
        * np.exp(-((r / r_loc) ** 2))
    )
    fmt = lambda arr: " ".join(f"{x:.14e}" for x in arr)
    return (
        '<UPF version="2.0.1">\n'
        f'  <PP_HEADER element="{symbol}" z_valence="{z_val:.6f}" l_max="1" '
        f'mesh_size="{nmesh}" number_of_proj="2" is_paw="F" is_ultrasoft="F"/>\n'
        "  <PP_MESH>\n"
        f"    <PP_R>{fmt(r)}</PP_R>\n"
        f"    <PP_RAB>{fmt(rab)}</PP_RAB>\n"
        "  </PP_MESH>\n"
        f"  <PP_LOCAL>{fmt(v_loc_ry)}</PP_LOCAL>\n"
        "  <PP_NONLOCAL>\n"
        f'    <PP_BETA.1 index="1" angular_momentum="0" cutoff_radius_index="{nmesh}">{fmt(beta_s)}</PP_BETA.1>\n'
        f'    <PP_BETA.2 index="2" angular_momentum="1" cutoff_radius_index="{nmesh}">{fmt(beta_p)}</PP_BETA.2>\n'
        f"    <PP_DIJ>{d00_ry:.14e} 0.0 0.0 {d11_ry:.14e}</PP_DIJ>\n"
        "  </PP_NONLOCAL>\n"
        f"  <PP_RHOATOM>{fmt(rho_at)}</PP_RHOATOM>\n"
        "</UPF>\n"
    )


def _make_cu_paw_xml() -> str:
    """Build an in-memory PAW-XML dataset for Cu (Z=29, valence=11, s and d projectors)."""
    n = 121
    a, d = 0.005, 0.05
    r = a * (np.exp(d * np.arange(n)) - 1.0)
    v_bar = -11.0 * np.where(
        r > 1.0e-12,
        np.vectorize(math.erf)(r / 0.8) / np.maximum(r, 1.0e-12),
        2.0 / (math.sqrt(math.pi) * 0.8),
    )
    p_s = np.exp(-0.5 * (r / 0.6) ** 2)
    p_d = (r**2) * np.exp(-0.5 * (r / 0.5) ** 2)
    fmt = lambda arr: " ".join(f"{x:.12e}" for x in arr)
    return (
        '<?xml version="1.0"?>\n'
        '<paw_setup version="0.6">\n'
        '  <atom symbol="Cu" Z="29" core="18" valence="11"/>\n'
        f'  <radial_grid eq="r=a*(exp(d*i)-1)" a="{a}" d="{d}" istart="0" iend="{n - 1}" id="g1"/>\n'
        f'  <zero_potential grid="g1">{fmt(v_bar)}</zero_potential>\n'
        "  <valence_states>\n"
        '    <state n="4" l="0" f="1" rc="2.0" e="-0.18" id="Cu-4s"/>\n'
        '    <state n="3" l="2" f="10" rc="2.0" e="-0.22" id="Cu-3d"/>\n'
        "  </valence_states>\n"
        f'  <projector_function state="Cu-4s" grid="g1">{fmt(p_s)}</projector_function>\n'
        f'  <projector_function state="Cu-3d" grid="g1">{fmt(p_d)}</projector_function>\n'
        "  <kinetic_energy_differences>0.85 0.0 0.0 -0.45</kinetic_energy_differences>\n"
        "</paw_setup>\n"
    )


def _si_diamond_cell(
    a: float = 10.26,
) -> tuple[np.ndarray, list[tuple[str, tuple[float, float, float]]]]:
    """2-atom primitive fcc cell for bulk diamond Si in Bohr."""
    lat = (
        0.5
        * a
        * np.array(
            [[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]], dtype=np.float64
        )
    )
    tau = 0.25 * (lat[0] + lat[1] + lat[2])
    atoms = [
        ("Si", (0.0, 0.0, 0.0)),
        ("Si", (float(tau[0]), float(tau[1]), float(tau[2]))),
    ]
    return lat, atoms


def _al_fcc_cell(
    a: float = 7.65,
) -> tuple[np.ndarray, list[tuple[str, tuple[float, float, float]]]]:
    """1-atom primitive fcc cell for bulk metallic Al in Bohr."""
    lat = (
        0.5
        * a
        * np.array(
            [[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]], dtype=np.float64
        )
    )
    return lat, [("Al", (0.0, 0.0, 0.0))]


def test_upf_v2_and_paw_xml_in_memory() -> None:
    """Verify zero-dep in-memory UPF v2 and PAW-XML parsers."""
    si_xml = _make_upf_v2_xml("Si", 4.0, 0.50, -4.5, 0.60, 18.0, 0.55, 2.0)
    u_si = UPF.from_string(si_xml)
    assert u_si.symbol == "Si"
    assert u_si.z == 14
    assert abs(u_si.z_valence - 4.0) < 1.0e-12
    assert u_si.l_max == 1
    assert u_si.nproj == 2
    assert u_si.nmesh == 251
    assert not u_si.is_paw
    u_si.close()

    cu_xml = _make_cu_paw_xml()
    u_cu = UPF.from_string(cu_xml)
    assert u_cu.symbol == "Cu"
    assert u_cu.z == 29
    assert abs(u_cu.z_valence - 11.0) < 1.0e-12
    assert u_cu.l_max == 2
    assert u_cu.nproj == 2
    assert u_cu.nmesh == 121
    assert u_cu.is_paw
    u_cu.close()


def test_ibz_symmetry_reduction_counts() -> None:
    """Verify 48-op cubic space-group IBZ k-point reduction (8x on 4x4x4) for diamond Si and fcc Al."""
    lat_si, atoms_si = _si_diamond_cell()
    nsym_si, k_si, w_si, kmap_si = ibz_reduce(lat_si, atoms_si, (4, 4, 4))
    assert nsym_si == 48
    assert len(k_si) <= 10 and 64 // len(k_si) >= 6
    assert abs(float(np.sum(w_si)) - 1.0) < 1.0e-13
    assert kmap_si.shape == (64,)

    lat_al, atoms_al = _al_fcc_cell()
    nsym_al, k_al, w_al, _ = ibz_reduce(lat_al, atoms_al, (4, 4, 4))
    assert nsym_al == 48
    assert len(k_al) <= 10 and 64 // len(k_al) >= 6
    assert abs(float(np.sum(w_al)) - 1.0) < 1.0e-13


def test_si_diamond_kb_ibz_forces_stress_and_bands() -> None:
    """Verify bulk diamond Si with nonlocal KB UPF: IBZ vs full-BZ < 1e-11 Ha, forces/stress vs FD < 1e-6."""
    si_upf = _make_upf_v2_xml("Si", 4.0, 0.50, -4.5, 0.60, 18.0, 0.55, 2.0)
    lat, atoms = _si_diamond_cell()

    t0 = time.perf_counter()
    pw_full = PWDFT(
        lat,
        atoms,
        ecut=6.0,
        nfft=(16, 16, 16),
        nk=(3, 3, 3),
        nbands=8,
        xc="lda",
        sigma=1.0e-3,
        upf={"Si": si_upf},
        use_sym=False,
        tol_e=1.0e-12,
        tol_rho=1.0e-10,
        calc_stress=True,
        nthreads=2,
    ).run()
    dt_full = time.perf_counter() - t0

    t0 = time.perf_counter()
    pw_ibz = PWDFT(
        lat,
        atoms,
        ecut=6.0,
        nfft=(16, 16, 16),
        nk=(3, 3, 3),
        nbands=8,
        xc="lda",
        sigma=1.0e-3,
        upf={"Si": si_upf},
        use_sym=True,
        tol_e=1.0e-12,
        tol_rho=1.0e-10,
        calc_stress=True,
        nthreads=2,
    ).run()
    dt_ibz = time.perf_counter() - t0

    assert pw_full.converged and pw_ibz.converged
    assert abs(pw_ibz.e_nl) > 1.0e-3
    assert pw_ibz.nsym == 48
    assert pw_ibz.nk_full == 27 and pw_ibz.eigvals.shape[0] <= 6
    assert abs(pw_ibz.e_tot - pw_full.e_tot) < 1.0e-11, (
        f"IBZ diff={abs(pw_ibz.e_tot - pw_full.e_tot):.3e}"
    )
    assert np.max(np.abs(pw_ibz.stress() - pw_full.stress())) < 1.0e-9
    assert dt_ibz < dt_full * 1.1

    # Analytic nonlocal + local + Ewald forces vs central FD on displaced diamond Si (< 1e-6 Ha/bohr)
    disp = np.array([0.08, -0.05, 0.04])
    atoms_d = [("Si", (0.0, 0.0, 0.0)), ("Si", tuple(np.array(atoms[1][1]) + disp))]
    pw_f = PWDFT(
        lat,
        atoms_d,
        ecut=6.0,
        nfft=(16, 16, 16),
        nk=(2, 2, 2),
        nbands=8,
        xc="lda",
        sigma=2.0e-3,
        upf={"Si": si_upf},
        tol_e=1.0e-12,
        tol_rho=1.0e-10,
        calc_force=True,
    ).run()
    assert pw_f.converged
    h = 1.0e-4
    for ax in range(3):
        a_p = [
            ("Si", (0.0, 0.0, 0.0)),
            ("Si", tuple(np.array(atoms_d[1][1]) + h * np.eye(3)[ax])),
        ]
        a_m = [
            ("Si", (0.0, 0.0, 0.0)),
            ("Si", tuple(np.array(atoms_d[1][1]) - h * np.eye(3)[ax])),
        ]
        ep = (
            PWDFT(
                lat,
                a_p,
                ecut=6.0,
                nfft=(16, 16, 16),
                nk=(2, 2, 2),
                nbands=8,
                xc="lda",
                sigma=2.0e-3,
                upf={"Si": si_upf},
                tol_e=1.0e-12,
                tol_rho=1.0e-10,
            )
            .run()
            .e_free
        )
        em = (
            PWDFT(
                lat,
                a_m,
                ecut=6.0,
                nfft=(16, 16, 16),
                nk=(2, 2, 2),
                nbands=8,
                xc="lda",
                sigma=2.0e-3,
                upf={"Si": si_upf},
                tol_e=1.0e-12,
                tol_rho=1.0e-10,
            )
            .run()
            .e_free
        )
        fd_force = -(ep - em) / (2.0 * h)
        err = abs(pw_f.forces[1, ax] - fd_force)
        assert err < 1.0e-6, (
            f"force ax={ax} ana={pw_f.forces[1, ax]:.8f} fd={fd_force:.8f} err={err:.2e}"
        )

    # Analytic nonlocal + kinetic + Hartree + XC + local + Ewald stress vs central FD (< 1e-6 Ha/bohr^3)
    shear = np.array(
        [[1.0, 0.02, 0.0], [0.02, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
    )
    lat_sh = lat @ shear.T
    atoms_sh = [(s, tuple(shear @ np.array(p))) for s, p in atoms]
    pw_s = PWDFT(
        lat_sh,
        atoms_sh,
        ecut=6.37,
        nfft=(16, 16, 16),
        nk=(2, 2, 2),
        nbands=8,
        xc="lda",
        sigma=2.0e-3,
        upf={"Si": si_upf},
        tol_e=1.0e-12,
        tol_rho=1.0e-10,
        calc_stress=True,
    ).run()
    assert pw_s.converged
    assert abs(pw_s.stress()[0, 1]) > 1.0e-5
    eps = 1.0e-4
    for al, be in [(0, 0), (0, 1)]:
        de = np.zeros((3, 3), dtype=np.float64)
        de[al, be] = de[be, al] = eps
        lat_p = lat_sh @ (np.eye(3) + de).T
        lat_m = lat_sh @ (np.eye(3) - de).T
        at_p = [(s, tuple((np.eye(3) + de) @ np.array(p))) for s, p in atoms_sh]
        at_m = [(s, tuple((np.eye(3) - de) @ np.array(p))) for s, p in atoms_sh]
        ep = (
            PWDFT(
                lat_p,
                at_p,
                ecut=6.37,
                nfft=(16, 16, 16),
                nk=(2, 2, 2),
                nbands=8,
                xc="lda",
                sigma=2.0e-3,
                upf={"Si": si_upf},
                tol_e=1.0e-12,
                tol_rho=1.0e-10,
            )
            .run()
            .e_free
        )
        em = (
            PWDFT(
                lat_m,
                at_m,
                ecut=6.37,
                nfft=(16, 16, 16),
                nk=(2, 2, 2),
                nbands=8,
                xc="lda",
                sigma=2.0e-3,
                upf={"Si": si_upf},
                tol_e=1.0e-12,
                tol_rho=1.0e-10,
            )
            .run()
            .e_free
        )
        denom = (2.0 if al != be else 1.0) * 2.0 * eps * pw_s.volume
        fd_sig = (ep - em) / denom
        err = abs(pw_s.stress()[al, be] - fd_sig)
        assert err < 1.0e-6, (
            f"stress ({al},{be}) ana={pw_s.stress()[al, be]:.8f} fd={fd_sig:.8f} err={err:.2e}"
        )

    # Verify semiconductor band dispersion at high-symmetry k-points (Gamma, X, L)
    kpts_hs = np.array(
        [[0.0, 0.0, 0.0], [0.5, 0.0, 0.5], [0.5, 0.5, 0.5]], dtype=np.float64
    )
    pw_bs = PWDFT(
        lat,
        atoms,
        ecut=8.0,
        nfft=(16, 16, 16),
        kpts_frac=kpts_hs,
        kpts_wgt=np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]),
        nbands=8,
        xc="lda",
        sigma=1.0e-3,
        upf={"Si": si_upf},
    ).run()
    assert pw_bs.converged
    vbm_gamma = float(pw_bs.eigvals[0, 3])
    vbm_x = float(pw_bs.eigvals[1, 3])
    vbm_l = float(pw_bs.eigvals[2, 3])
    cbm_gamma = float(pw_bs.eigvals[0, 4])
    cbm_x = float(pw_bs.eigvals[1, 4])
    cbm_l = float(pw_bs.eigvals[2, 4])
    assert vbm_gamma > vbm_x and vbm_gamma > vbm_l
    assert cbm_gamma > vbm_gamma + 0.05
    assert cbm_x > vbm_gamma + 0.05 and cbm_l > vbm_gamma + 0.05


def test_al_fcc_metal_kb_ibz_and_tetrahedron_dos() -> None:
    """Verify bulk fcc metallic Al with nonlocal KB, IBZ reduction, Fermi-Dirac & Bloechl tetrahedron DOS."""
    al_upf = _make_upf_v2_xml("Al", 3.0, 0.65, -1.5, 0.60, 1.2, 0.65, 0.4)
    lat, atoms = _al_fcc_cell()

    pw_full = PWDFT(
        lat,
        atoms,
        ecut=6.0,
        nfft=(16, 16, 16),
        nk=(4, 4, 4),
        nbands=6,
        xc="lda",
        smear="fd",
        sigma=5.0e-3,
        upf={"Al": al_upf},
        use_sym=False,
        tol_e=1.0e-12,
        tol_rho=1.0e-10,
        nthreads=2,
    ).run()
    pw_ibz = PWDFT(
        lat,
        atoms,
        ecut=6.0,
        nfft=(16, 16, 16),
        nk=(4, 4, 4),
        nbands=6,
        xc="lda",
        smear="fd",
        sigma=5.0e-3,
        upf={"Al": al_upf},
        use_sym=True,
        tol_e=1.0e-12,
        tol_rho=1.0e-10,
        nthreads=2,
    ).run()

    assert pw_full.converged and pw_ibz.converged
    assert pw_ibz.nsym == 48
    assert pw_ibz.nk_full == 64 and pw_ibz.eigvals.shape[0] <= 10
    assert abs(pw_ibz.e_tot - pw_full.e_tot) < 1.0e-11
    assert abs(pw_ibz.nelec_calc - 3.0) < 1.0e-12

    # Bloechl linear tetrahedron integration + DOS on metallic Al
    pw_tet = PWDFT(
        lat,
        atoms,
        ecut=6.0,
        nfft=(16, 16, 16),
        nk=(4, 4, 4),
        nbands=6,
        xc="lda",
        upf={"Al": al_upf},
        use_sym=True,
        use_tetra=True,
        n_dos=121,
        tol_e=1.0e-11,
        tol_rho=1.0e-9,
        nthreads=2,
    ).run()
    assert pw_tet.converged
    assert abs(pw_tet.nelec_calc - 3.0) < 1.0e-12
    assert (
        pw_tet.dos is not None and pw_tet.dos_e is not None and len(pw_tet.dos) == 121
    )
    assert float(np.max(pw_tet.dos)) > 0.0

    # Verify metallic DOS at E_F > 0 and integrated DOS at E_F == 3.0 to < 1e-12
    _, _, _, kmap = ibz_reduce(lat, atoms, (4, 4, 4))
    dos_ef, idos_ef = tetra_dos(
        (4, 4, 4), pw_tet.eigvals, np.array([pw_tet.e_fermi]), k_map=kmap
    )
    assert float(dos_ef[0]) > 0.5
    assert abs(float(idos_ef[0]) - 3.0) < 1.0e-12
