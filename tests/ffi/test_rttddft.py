"""In-memory verification of C11 RT-TDDFT and Ehrenfest dynamics against PySCF and Casida oracles."""

from __future__ import annotations

import gdft
import numpy as np
import pytest
from gdft import rttddft, tdscf

pyscf = pytest.importorskip("pyscf")
from pyscf import dft as pyscf_dft
from pyscf import gto as pyscf_gto
from pyscf import scf as pyscf_scf


def _unitary_step_py(f_mat: np.ndarray, dt: float, p_mat: np.ndarray) -> np.ndarray:
    w, v = np.linalg.eigh(f_mat)
    u = (v * np.exp(-1j * w * dt)) @ v.conj().T
    p_new = u @ p_mat @ u.conj().T
    return 0.5 * (p_new + p_new.conj().T)


def _pyscf_magnus2_ref(
    atom: str,
    basis: str,
    xc: str | None,
    *,
    dt: float,
    n_steps: int,
    field_amp: float,
    field_pol: tuple[float, float, float],
    pc_tol: float = 1e-10,
    pc_max_iter: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Independent Python Magnus2 RT-TDDFT reference over PySCF DF AO integrals."""
    pmol = pyscf_gto.M(atom=atom, basis=basis, verbose=0)
    if xc is None:
        pmf = pyscf_scf.RHF(pmol).density_fit(auxbasis="def2-universal-jkfit")
    else:
        pmf = pyscf_dft.RKS(pmol).density_fit(auxbasis="def2-universal-jkfit")
        pmf.xc = xc
        pmf.grids.level = 3
    pmf.conv_tol = 1e-12
    pmf.kernel()

    s_mat = pmol.intor("int1e_ovlp")
    h0 = pmol.intor("int1e_kin") + pmol.intor("int1e_nuc")
    r_ao = pmol.intor("int1e_r")
    w_s, u_s = np.linalg.eigh(s_mat)
    x_mat = (u_s * (1.0 / np.sqrt(w_s))) @ u_s.T
    s_half = (u_s * np.sqrt(w_s)) @ u_s.T

    pol = np.asarray(field_pol, dtype=np.float64)
    pol = pol / np.linalg.norm(pol)
    nuc_dip = np.einsum("a,ax->x", pmol.atom_charges(), pmol.atom_coords())

    dm0 = pmf.make_rdm1()
    p_orth = s_half @ dm0 @ s_half
    p_orth = p_orth.astype(np.complex128)

    if abs(field_amp) > 0.0:
        kick_ao = field_amp * np.einsum("c,cij->ij", pol, r_ao)
        kick_orth = x_mat.T @ kick_ao @ x_mat
        p_orth = _unitary_step_py(kick_orth, 1.0, p_orth)

    ni = pyscf_dft.numint.NumInt() if xc is not None else None
    hyb_x = 1.0 if xc is None else float(ni.hybrid_coeff(xc))

    # Build unpacked 3-index DF tensor B_Q(mu, nu) matching PySCF DF.
    with_df = pmf.with_df
    naux = with_df.get_naoaux()
    nao = pmol.nao
    cderi = np.zeros((naux, nao, nao), dtype=np.float64)
    p0 = 0
    for eri1 in with_df.loop():
        blk = eri1.shape[0]
        for q in range(blk):
            cderi[p0 + q] = pyscf.lib.unpack_tril(eri1[q])
        p0 += blk

    def eval_fock_orth(p_o: np.ndarray) -> np.ndarray:
        p_ao = x_mat @ p_o @ x_mat.T
        p_re = p_ao.real
        p_im = p_ao.imag
        q_vec = np.einsum("qij,ij->q", cderi, p_re)
        j_mat = np.einsum("q,qij->ij", q_vec, cderi)
        f_re = h0 + j_mat
        f_im = np.zeros_like(h0)
        if hyb_x != 0.0:
            k_re = np.einsum("qik,kl,qlj->ij", cderi, p_re, cderi)
            f_re = f_re - 0.5 * hyb_x * k_re
            if np.linalg.norm(p_im) > 1e-18:
                k_im = np.einsum("qik,kl,qlj->ij", cderi, p_im, cderi)
                f_im = -0.5 * hyb_x * k_im
        if xc is not None and ni is not None:
            _, _, vxc = ni.nr_rks(pmol, pmf.grids, xc, p_re)
            f_re = f_re + vxc
        f_ao = f_re + 1j * f_im
        f_o = x_mat.T @ f_ao @ x_mat
        return 0.5 * (f_o + f_o.conj().T)

    def dip_eval(p_o: np.ndarray) -> np.ndarray:
        p_re = (x_mat @ p_o @ x_mat.T).real
        return nuc_dip - np.einsum("ij,cij->c", p_re, r_ao)

    dip_traj = np.zeros((n_steps + 1, 3), dtype=np.float64)
    dip_traj[0] = dip_eval(p_orth)
    f_curr = eval_fock_orth(p_orth)

    for step in range(1, n_steps + 1):
        f_mid = f_curr.copy()
        p_prev = p_orth.copy()
        for it in range(pc_max_iter):
            p_next = _unitary_step_py(f_mid, dt, p_orth)
            f_next = eval_fock_orth(p_next)
            f_mid_new = 0.5 * (f_curr + f_next)
            f_err = np.linalg.norm(f_mid_new - f_mid)
            p_err = np.linalg.norm(p_next - p_prev) if it > 0 else 1.0
            f_mid = f_mid_new
            p_prev = p_next
            if f_err < pc_tol or (it > 0 and p_err < pc_tol):
                break
        p_orth = p_next
        f_curr = f_next
        dip_traj[step] = dip_eval(p_orth)

    return dip_traj, (x_mat @ p_orth @ x_mat.T)


@pytest.mark.parametrize("propagator", ["magnus2", "etrs"])
@pytest.mark.parametrize("xc", [None, "pbe"])
def test_rt_conservation(propagator: str, xc: str | None) -> None:
    """Verify exact trace, Hermiticity, idempotency, and zero-field energy conservation."""
    mol = gdft.M(atom="H 0 0 0; H 0 0 0.74", basis="def2-svp", unit="Angstrom")
    mf = gdft.scf.RHF(mol) if xc is None else gdft.dft.RKS(mol, xc=xc)
    res = rttddft.RTTDDFT(
        mf,
        dt=0.0625,
        n_steps=64,
        propagator=propagator,
        field_type="delta",
        field_amp=1e-4,
        field_pol=(0.0, 0.0, 1.0),
    ).kernel()
    assert res.pc_unconv_steps == 0
    assert res.max_trace_err < 1e-12
    assert res.max_herm_err < 1e-12
    assert res.max_idemp_err < 1e-11
    assert res.max_energy_drift < 1e-10

    res0 = rttddft.RTTDDFT(
        mf,
        dt=0.0625,
        n_steps=32,
        propagator=propagator,
        field_type="delta",
        field_amp=0.0,
    ).kernel()
    assert res0.max_trace_err < 1e-12
    assert res0.max_herm_err < 1e-12
    assert res0.max_idemp_err < 1e-11
    assert res0.max_energy_drift < 1e-12


@pytest.mark.parametrize(
    "atom,basis,xc,pol",
    [
        ("H 0 0 0; H 0 0 0.74", "def2-svp", None, (0.0, 0.0, 1.0)),
        ("He 0 0 0; H 0 0 0.77", "def2-svp", None, (0.0, 0.0, 1.0)),
        (
            "O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587",
            "def2-svp",
            None,
            (0.0, 1.0, 0.0),
        ),
        ("H 0 0 0; H 0 0 0.74", "def2-svp", "pbe", (0.0, 0.0, 1.0)),
        (
            "O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587",
            "def2-svp",
            "pbe",
            (0.0, 1.0, 0.0),
        ),
    ],
)
def test_rt_pyscf_oracle(
    atom: str, basis: str, xc: str | None, pol: tuple[float, float, float]
) -> None:
    """Verify dipole trajectory matches independent Python Magnus2 reference over PySCF integrals < 1e-6 a.u."""
    charge = 1 if "He" in atom else 0
    mol = gdft.M(atom=atom, basis=basis, charge=charge, unit="Angstrom")
    mf = gdft.scf.RHF(mol) if xc is None else gdft.dft.RKS(mol, xc=xc)
    dt = 0.0625
    n_steps = 32
    amp = 1e-3
    res = rttddft.RTTDDFT(
        mf,
        dt=dt,
        n_steps=n_steps,
        propagator="magnus2",
        field_type="delta",
        field_amp=amp,
        field_pol=pol,
    ).kernel()
    pmol_atom = atom
    if charge != 0:
        pmol = pyscf_gto.M(atom=pmol_atom, basis=basis, charge=charge, verbose=0)
        pmf = pyscf_scf.RHF(pmol).density_fit(auxbasis="def2-universal-jkfit")
        pmf.conv_tol = 1e-12
        pmf.kernel()
        # Run reference with charge=1
        s_mat = pmol.intor("int1e_ovlp")
        h0 = pmol.intor("int1e_kin") + pmol.intor("int1e_nuc")
        r_ao = pmol.intor("int1e_r")
        w_s, u_s = np.linalg.eigh(s_mat)
        x_mat = (u_s * (1.0 / np.sqrt(w_s))) @ u_s.T
        s_half = (u_s * np.sqrt(w_s)) @ u_s.T
        upol = np.asarray(pol, dtype=np.float64) / np.linalg.norm(pol)
        nuc_dip = np.einsum("a,ax->x", pmol.atom_charges(), pmol.atom_coords())
        p_orth = (s_half @ pmf.make_rdm1() @ s_half).astype(np.complex128)
        p_orth = _unitary_step_py(
            x_mat.T @ (amp * np.einsum("c,cij->ij", upol, r_ao)) @ x_mat, 1.0, p_orth
        )
        naux = pmf.with_df.get_naoaux()
        nao = pmol.nao
        cderi = np.zeros((naux, nao, nao), dtype=np.float64)
        p0 = 0
        for eri1 in pmf.with_df.loop():
            for q in range(eri1.shape[0]):
                cderi[p0 + q] = pyscf.lib.unpack_tril(eri1[q])
            p0 += eri1.shape[0]

        def eval_f(po: np.ndarray) -> np.ndarray:
            pao = x_mat @ po @ x_mat.T
            j = np.einsum("q,qij->ij", np.einsum("qij,ij->q", cderi, pao.real), cderi)
            kr = np.einsum("qik,kl,qlj->ij", cderi, pao.real, cderi)
            ki = np.einsum("qik,kl,qlj->ij", cderi, pao.imag, cderi)
            fo = x_mat.T @ (h0 + j - 0.5 * kr - 0.5j * ki) @ x_mat
            return 0.5 * (fo + fo.conj().T)

        ref_dip = np.zeros((n_steps + 1, 3), dtype=np.float64)
        ref_dip[0] = nuc_dip - np.einsum(
            "ij,cij->c", (x_mat @ p_orth @ x_mat.T).real, r_ao
        )
        f_curr = eval_f(p_orth)
        for st in range(1, n_steps + 1):
            f_mid = f_curr.copy()
            p_prev = p_orth.copy()
            for it in range(8):
                p_next = _unitary_step_py(f_mid, dt, p_orth)
                f_next = eval_f(p_next)
                f_new = 0.5 * (f_curr + f_next)
                if np.linalg.norm(f_new - f_mid) < 1e-10 or (
                    it > 0 and np.linalg.norm(p_next - p_prev) < 1e-10
                ):
                    break
                f_mid = f_new
                p_prev = p_next
            p_orth = p_next
            f_curr = f_next
            ref_dip[st] = nuc_dip - np.einsum(
                "ij,cij->c", (x_mat @ p_orth @ x_mat.T).real, r_ao
            )
    else:
        ref_dip, _ = _pyscf_magnus2_ref(
            atom, basis, xc, dt=dt, n_steps=n_steps, field_amp=amp, field_pol=pol
        )
    max_err = float(np.max(np.abs(res.dipole - ref_dip)))
    assert max_err < 1e-6, f"max dipole err={max_err:.3e}"


def test_rt_casida_peak_match_h2_h2o() -> None:
    """Verify delta-kick RT-TDDFT absorption peaks match linear-response Casida TDDFT."""
    # H2 along z: first bright sigma_u excitation
    mol_h2 = gdft.M(atom="H 0 0 0; H 0 0 0.74", basis="def2-svp", unit="Angstrom")
    mf_h2 = gdft.scf.RHF(mol_h2)
    mf_h2.kernel()
    td_h2 = tdscf.TDHF(mf_h2)
    td_h2.nstates = 4
    td_h2.kernel()
    e_casida_h2 = float(td_h2.e[0])

    res_h2 = rttddft.RTTDDFT(
        mf_h2,
        dt=0.125,
        n_steps=2048,
        field_type="delta",
        field_amp=1e-4,
        field_pol=(0.0, 0.0, 1.0),
        damp_gamma=0.005,
    ).kernel()
    peaks_h2 = res_h2.peak_energies(n_peaks=3, min_freq=0.1)
    assert peaks_h2.size >= 1
    assert abs(float(peaks_h2[0]) - e_casida_h2) < 0.02

    # H2O: isotropic spectrum matches lowest bright Casida TDDFT excitation
    mol_w = gdft.M(
        atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587",
        basis="sto-3g",
        unit="Angstrom",
    )
    mf_w = gdft.dft.RKS(mol_w, xc="pbe")
    mf_w.kernel()
    td_w = tdscf.TDDFT(mf_w)
    td_w.nstates = 4
    td_w.kernel()
    bright = np.flatnonzero(td_w.osc > 0.05)
    e_casida_w = float(td_w.e[bright[0]])

    iso = rttddft.isotropic_spectrum(
        mf_w, dt=0.125, n_steps=1024, field_amp=1e-4, damp_gamma=0.01
    )
    w = iso["freq"]
    s = iso["strength"]
    idx = (
        np.flatnonzero(
            (w[1:-1] >= 0.1) & (s[1:-1] > s[:-2]) & (s[1:-1] >= s[2:]) & (s[1:-1] > 0.0)
        )
        + 1
    )
    assert idx.size >= 1
    nearest = float(np.min(np.abs(w[idx] - e_casida_w)))
    assert nearest < 0.03


def test_rt_gauss_hhg_cw() -> None:
    """Verify Gaussian laser pulse HHG spectrum and CW field evaluation."""
    e_g = rttddft.field_eval(
        5.0,
        field_type="gauss",
        field_amp=0.05,
        field_pol=(0.0, 0.0, 1.0),
        field_omega=0.5,
        field_t0=5.0,
        field_sigma=2.0,
        field_chirp=0.01,
    )
    assert np.allclose(e_g, [0.0, 0.0, 0.05], atol=1e-14)
    e_cw = rttddft.field_eval(
        0.5 * np.pi / 0.25,
        field_type="cw",
        field_amp=0.02,
        field_pol=(1.0, 0.0, 0.0),
        field_omega=0.25,
    )
    assert np.allclose(e_cw, [0.02, 0.0, 0.0], atol=1e-14)

    mol = gdft.M(atom="H 0 0 0; H 0 0 0.74", basis="def2-svp", unit="Angstrom")
    mf = gdft.scf.RHF(mol)
    res = rttddft.RTTDDFT(
        mf,
        dt=0.0625,
        n_steps=256,
        field_type="gauss",
        field_amp=0.05,
        field_pol=(0.0, 0.0, 1.0),
        field_omega=0.4,
        field_t0=8.0,
        field_sigma=2.0,
    ).kernel()
    assert np.all(np.isfinite(res.hhg))
    assert np.all(res.hhg >= 0.0)
    assert float(np.max(res.hhg)) > 1e-6
    spec = rttddft.spectrum(res.dipole, 0.0625, pol=(0.0, 0.0, 1.0), field_amp=0.05)
    assert np.allclose(spec["hhg"], res.hhg, rtol=1e-12, atol=1e-14)


def test_rt_ehrenfest_h2_energy_conservation() -> None:
    """Verify Velocity-Verlet Ehrenfest dynamics conserves total energy on stretched H2."""
    mol = gdft.M(atom="H 0 0 0; H 0 0 0.85", basis="def2-svp", unit="Angstrom")
    mf = gdft.scf.RHF(mol)
    res = rttddft.RTTDDFT(
        mf,
        dt=0.0625,
        n_steps=64,
        propagator="magnus2",
        field_type="delta",
        field_amp=0.0,
        ehrenfest=True,
        nuc_stride=1,
    ).kernel()
    assert res.xyz_traj is not None and res.vel_traj is not None
    assert res.xyz_traj.shape == (65, 2, 3)
    # Nuclei must move under restoring bond force and gain kinetic energy
    disp = float(np.linalg.norm(res.xyz_traj[-1] - res.xyz_traj[0]))
    assert disp > 1e-4
    assert float(res.kin_energy[-1]) > 1e-6
    assert res.max_trace_err < 1e-12
    assert res.max_idemp_err < 1e-11
    assert res.max_energy_drift < 1e-6


@pytest.mark.parametrize("xc", ["lda", "pbe"])
def test_rt_ehrenfest_dft(xc: str) -> None:
    """Verify DFT Ehrenfest dynamics runs cleanly and conserves invariants on H2O."""
    mol = gdft.M(
        atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587",
        basis="def2-svp",
        unit="Angstrom",
    )
    mf = gdft.dft.RKS(mol, xc=xc)
    res = rttddft.RTTDDFT(
        mf,
        dt=0.0625,
        n_steps=4,
        propagator="magnus2",
        field_type="delta",
        field_amp=0.0,
        ehrenfest=True,
        nuc_stride=1,
    ).kernel()
    assert res.xyz_traj is not None and res.vel_traj is not None
    assert res.xyz_traj.shape == (5, 3, 3)
    assert np.all(np.isfinite(res.xyz_traj))
    assert np.all(np.isfinite(res.vel_traj))
    assert np.all(np.isfinite(res.energy))
    assert np.all(np.isfinite(res.kin_energy))
    assert res.max_trace_err < 1e-12
    assert res.max_idemp_err < 1e-11
    assert res.max_energy_drift < 1e-5


def test_rt_cfg_defaults() -> None:
    """Verify Python RTTDDFT defaults match C gdft_rt_cfg_init values."""
    import ctypes

    from gdft import _ffi as ffi
    from gdft._bridge import require_lib_gdft

    c = ffi.gdft_rt_cfg()
    require_lib_gdft().gdft_rt_cfg_init(ctypes.byref(c))
    mol = gdft.gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g")
    rt = rttddft.RTTDDFT(gdft.scf.RHF(mol))
    assert rt.eig_cut == pytest.approx(float(c.eig_cut))
    assert rt.norm_cut == pytest.approx(float(c.norm_cut))
    assert rt.im_cut == pytest.approx(float(c.im_cut))
    assert rt.xc_dens_cut == pytest.approx(float(c.xc_dens_cut))
    assert rt.eig_cut == pytest.approx(1e-12)
    assert rt.norm_cut == pytest.approx(1e-15)
    assert rt.im_cut == pytest.approx(1e-18)
    assert rt.xc_dens_cut == pytest.approx(1e-12)
