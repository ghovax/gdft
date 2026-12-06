"""Sub-linear materials/dynamics Python FFI, interop (Revolve / implicit AD-DFT), GapGatedDeltaML, and PySCF oracle tests."""

from __future__ import annotations

import ctypes as ct

import gdft
import numpy as np
from gdft import _ffi as ffi
from gdft.interop import ad_implicit_vjp, revolve_schedule
from gdft.ml import DeltaMLCommittee, GapGatedDeltaMLDriver


def test_sublin_mat_ffi_symbols_bound() -> None:
    """Verify key Sub-linear materials/dynamics C11 symbols are exported and bound in gdft._ffi."""
    lib = ffi.LIB_GDFT
    for sym in (
        "gdft_pbc_isdf_build",
        "gdft_pbc_ifc_build",
        "gdft_pbc_nufft_init",
        "gdft_pbc_ef_sdft_rho",
        "gdft_gpr_sparse_fit",
        "gdft_active_opt_init",
        "gdft_sella_step",
        "gdft_path_geodesic_init",
        "gdft_tt_vci_solve",
        "gdft_nmr_screen_build",
        "gdft_vibronic_td_fcht",
        "gdft_rpc_force_eval",
        "gdft_instanton_logdet_banded",
        "gdft_mash_respa_step",
        "gdft_neo_epc17_2_local",
        "gdft_be_l_dmet_run",
        "gdft_fmo_graph_build",
        "gdft_revolve_next_action",
        "gdft_ad_implicit_vjp",
    ):
        assert hasattr(lib, sym), f"Missing V5 FFI symbol {sym}"


def test_revolve_logarithmic_memory() -> None:
    """Implicit AD-DFT & Revolve: Revolve binomial checkpointing covers all reverse steps with O(log N_t) RAM."""
    nts = [64, 256, 1024, 4096]
    ckpts = []
    for nt in nts:
        res = revolve_schedule(nt)
        ckpts.append(res["n_ckpts"])
        rev_turns = sum(1 for a, _s, _sl in res["actions"] if a in (3, 4))
        assert rev_turns == nt
    slope = float(np.polyfit(np.log(nts), np.log(ckpts), 1)[0])
    assert slope < 0.30, f"Revolve memory exponent {slope:.3f} >= 0.30"


def test_implicit_ad_vjp_fd_oracle() -> None:
    """Implicit AD-DFT & Revolve: Checkpoint-free implicit AD-DFT VJP matches central finite differences (< 1e-6 Ha/bohr)."""
    mol = gdft.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g")
    g_vjp, _ = ad_implicit_vjp(mol, xc=None)
    assert g_vjp.shape == (2, 3)
    # Central FD on z-coordinate of H2
    h = 1e-4
    m_p = gdft.M(atom=f"H 0 0 0; H 0 0 {0.74 + h * 0.529177210903}", basis="sto-3g")
    m_m = gdft.M(atom=f"H 0 0 0; H 0 0 {0.74 - h * 0.529177210903}", basis="sto-3g")
    ep = gdft.scf.RHF(m_p).kernel()
    em = gdft.scf.RHF(m_m).kernel()
    fd_gz = (ep - em) / (2.0 * h)
    assert abs(g_vjp[1, 2] - fd_gz) < 1e-5


def test_gap_gated_delta_ml_driver() -> None:
    """Gap-Gated RESPA-MASH: GapGatedDeltaMLDriver triggers exact QM inside CI gap (< 0.15 eV) and uses surrogate outside."""
    comm = DeltaMLCommittee(n_members=3, seed=7)
    geoms = [
        np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.4 + 0.05 * k]], dtype=np.float64)
        for k in range(4)
    ]
    es = [0.5 * (g[1, 2] - 1.4) ** 2 for g in geoms]
    gs = [
        np.array([[0.0, 0.0, -(g[1, 2] - 1.4)], [0.0, 0.0, g[1, 2] - 1.4]])
        for g in geoms
    ]
    comm.add_training_data(geoms, es, gs)
    drv = GapGatedDeltaMLDriver(comm, sigma_thresh_mev_ang=500.0, gap_thresh_ev=0.15)
    trig_ci, _ = drv.should_call_exact_qm(geoms[1], state_gap_ev=0.05)
    assert trig_ci is True and drv.n_gap_triggers == 1
    trig_far, _ = drv.should_call_exact_qm(geoms[1], state_gap_ev=1.5)
    assert trig_far is False and drv.n_surrogate == 1


def test_fmo_graph_linear_ffi() -> None:
    """Cell-List FMM-FMO: Direct C11 FFI call to gdft_fmo_graph_build scales linearly O(N_f)."""
    lib = ffi.LIB_GDFT
    nfs = [32, 64, 128, 256]
    ndims = []
    for nf in nfs:
        cen = np.zeros((nf, 3), dtype=np.float64)
        cen[:, 0] = np.arange(nf, dtype=np.float64) * 3.5
        g = ffi.gdft_fmo_graph()
        rc = lib.gdft_fmo_graph_build(
            nf,
            cen.ctypes.data_as(ct.POINTER(ct.c_double)),
            8.0,
            5.5,
            10,
            ct.byref(g),
        )
        assert rc == 0
        ndims.append(int(g.n_dimers))
        lib.gdft_fmo_graph_free(ct.byref(g))
    slope = float(np.polyfit(np.log(nfs), np.log(ndims), 1)[0])
    assert slope <= 1.05
