"""In-memory verification tests for Tier-2 zero-copy C-ABI and ecosystem bridges."""

from __future__ import annotations

import ctypes

import numpy as np
import pytest
from gdft import _units as units
from gdft import bridge, dft, gto
from gdft.ase import GDFTCalculator
from gdft.errors import GDFTValidationError


def _ptr_addr(ptr: object) -> int:
    return int(ctypes.cast(ptr, ctypes.c_void_p).value or 0)


def test_zero_copy_ptr_identity() -> None:
    assert bridge.abi_version() == bridge.ABI_VERSION == 1
    coords = np.ascontiguousarray(
        [[0.0, 0.0, 0.0], [1.4, 0.2, -0.1], [-0.3, 1.5, 0.4]], dtype=np.float64
    )
    cell = np.ascontiguousarray(
        [[10.0, 0.5, 0.0], [0.0, 11.0, 0.3], [0.2, 0.0, 12.0]], dtype=np.float64
    )
    forces = np.ascontiguousarray(
        [[0.1, -0.2, 0.3], [-0.05, 0.1, -0.2], [-0.05, 0.1, -0.1]], dtype=np.float64
    )
    stress = np.ascontiguousarray(np.eye(3) * 0.01, dtype=np.float64)
    virial = np.ascontiguousarray(np.eye(3) * -12.0, dtype=np.float64)
    charges = np.ascontiguousarray([-0.8, 0.4, 0.4], dtype=np.float64)
    z_nums = np.ascontiguousarray([8, 1, 1], dtype=np.int32)

    frame = bridge.BridgeFrame(
        3,
        unit_sys=bridge.UNIT_AU,
        periodic=True,
        energy=-75.5,
        coords=coords,
        cell=cell,
        forces=forces,
        stress=stress,
        virial=virial,
        charges=charges,
        z_nums=z_nums,
    )
    cf = frame.c_frame
    assert frame.abi_version == bridge.ABI_VERSION
    assert _ptr_addr(cf.coords) == coords.ctypes.data
    assert _ptr_addr(cf.cell) == cell.ctypes.data
    assert _ptr_addr(cf.forces) == forces.ctypes.data
    assert _ptr_addr(cf.stress) == stress.ctypes.data
    assert _ptr_addr(cf.virial) == virial.ctypes.data
    assert _ptr_addr(cf.charges) == charges.ctypes.data
    assert _ptr_addr(cf.z_nums) == z_nums.ctypes.data


def test_codata_unit_conversions() -> None:
    e_lam, l_lam, f_lam, s_lam = bridge.unit_factors(bridge.UNIT_LAMMPS)
    assert abs(e_lam - units.HARTREE_EV) < 1e-12
    assert abs(l_lam - units.BOHR) < 1e-12
    assert abs(f_lam - units.HARTREE_EV / units.BOHR) < 1e-12
    assert abs(s_lam - units.HARTREE_EV / (units.BOHR**3)) < 1e-12

    e_omm, l_omm, f_omm, s_omm = bridge.unit_factors(bridge.UNIT_OPENMM)
    assert abs(e_omm - units.HARTREE_KJ) / abs(units.HARTREE_KJ) < 1e-12
    assert abs(l_omm - units.BOHR * 0.1) < 1e-12
    assert (
        abs(f_omm - units.HARTREE_KJ / (units.BOHR * 0.1))
        / abs(units.HARTREE_KJ / (units.BOHR * 0.1))
        < 1e-12
    )
    assert (
        abs(s_omm - units.HARTREE_KJ / ((units.BOHR * 0.1) ** 3))
        / abs(units.HARTREE_KJ / ((units.BOHR * 0.1) ** 3))
        < 1e-12
    )

    coords = np.array([[0.0, 0.0, 0.0], [1.8, 0.4, -0.2]], dtype=np.float64)
    cell = np.array(
        [[10.0, 0.3, 0.0], [0.1, 9.5, 0.2], [0.0, 0.4, 11.0]], dtype=np.float64
    )
    forces = np.array([[0.12, -0.04, 0.07], [-0.12, 0.04, -0.07]], dtype=np.float64)
    virial = np.array(
        [[0.5, 0.02, -0.01], [0.02, 0.4, 0.03], [-0.01, 0.03, 0.6]], dtype=np.float64
    )
    stress = bridge.virial_stress(cell, virial, invert=False)

    au_frame = bridge.BridgeFrame(
        2,
        unit_sys=bridge.UNIT_AU,
        periodic=True,
        energy=-10.25,
        coords=coords.copy(),
        cell=cell.copy(),
        forces=forces.copy(),
        stress=stress.copy(),
        virial=virial.copy(),
    )
    lam_frame = au_frame.convert(bridge.UNIT_LAMMPS)
    assert abs(lam_frame.energy - (-10.25 * units.HARTREE_EV)) < 1e-12
    assert np.max(np.abs(lam_frame.coords - coords * units.BOHR)) < 1e-12
    assert (
        np.max(np.abs(lam_frame.forces - forces * (units.HARTREE_EV / units.BOHR)))
        < 1e-12
    )
    assert (
        np.max(np.abs(lam_frame.stress - stress * (units.HARTREE_EV / (units.BOHR**3))))
        < 1e-12
    )

    omm_frame = lam_frame.convert(bridge.UNIT_OPENMM)
    assert (
        abs(omm_frame.energy - (-10.25 * units.HARTREE_KJ))
        / abs(-10.25 * units.HARTREE_KJ)
        < 1e-12
    )
    assert np.max(np.abs(omm_frame.coords - coords * (units.BOHR * 0.1))) < 1e-12
    ref_f_omm = forces * (units.HARTREE_KJ / (units.BOHR * 0.1))
    assert (
        np.max(np.abs(omm_frame.forces - ref_f_omm)) / np.max(np.abs(ref_f_omm)) < 1e-12
    )

    back_au = omm_frame.convert(bridge.UNIT_AU, in_place=True)
    assert back_au is omm_frame
    assert abs(back_au.energy - (-10.25)) < 1e-12
    assert np.max(np.abs(back_au.coords - coords)) < 1e-12
    assert np.max(np.abs(back_au.forces - forces)) < 1e-12
    assert np.max(np.abs(back_au.stress - stress)) < 1e-12
    assert np.max(np.abs(back_au.virial - virial)) < 1e-12


def test_virial_stress_relation() -> None:
    cell = np.array(
        [[8.2, 0.7, -0.3], [0.4, 9.1, 0.5], [-0.2, 0.6, 7.8]], dtype=np.float64
    )
    vol = abs(float(np.linalg.det(cell)))
    virial = np.array(
        [[1.2, -0.3, 0.1], [-0.3, 0.8, 0.2], [0.1, 0.2, -0.5]], dtype=np.float64
    )
    stress = bridge.virial_stress(cell, virial, invert=False)
    assert np.max(np.abs(stress - (-virial / vol))) < 1e-12
    virial_rt = bridge.virial_stress(cell, stress, invert=True)
    assert np.max(np.abs(virial_rt - virial)) < 1e-12

    singular = np.zeros((3, 3), dtype=np.float64)
    with pytest.raises(GDFTValidationError):
        bridge.virial_stress(singular, virial)


def test_scale_forces_zero_net() -> None:
    rng = np.random.default_rng(7)
    raw = rng.normal(size=(64, 3))
    cfg = bridge.BridgeConfig(nthreads=4)
    assert cfg.angle_floor == 1e-30
    assert cfg.rat_cut == 1e-5
    out = bridge.scale_forces(raw, 2.5, zero_net=True, cfg=cfg)
    assert np.max(np.abs(np.sum(out, axis=0))) < 1e-13
    expected = raw * 2.5 - np.mean(raw * 2.5, axis=0, keepdims=True)
    assert np.max(np.abs(out - expected)) < 1e-13


def test_ipi_binary_roundtrip() -> None:
    ipi = bridge.IPIBridge()
    cell = np.array(
        [[12.5, 0.4, -0.2], [0.1, 11.3, 0.6], [-0.3, 0.2, 13.1]], dtype=np.float64
    )
    coords = np.array(
        [[0.1, 0.2, 0.3], [1.9, -0.4, 0.7], [-0.8, 1.5, -0.6]], dtype=np.float64
    )
    pos_wire = ipi.pack_posdata(cell, coords)
    assert pos_wire[:12] == b"POSDATA     "
    cell_out, coords_out = ipi.unpack_posdata(pos_wire)
    assert float(np.max(np.abs(cell_out - cell))) == 0.0
    assert float(np.max(np.abs(coords_out - coords))) == 0.0

    energy = -76.41234567890123
    forces = np.array(
        [[0.05, -0.02, 0.01], [-0.03, 0.04, -0.02], [-0.02, -0.02, 0.01]],
        dtype=np.float64,
    )
    virial = np.array(
        [[0.4, 0.01, -0.02], [0.01, 0.3, 0.05], [-0.02, 0.05, 0.2]], dtype=np.float64
    )
    extra = b'{"step": 42, "code": "gdft"}'
    frc_wire = ipi.pack_forceready(energy, forces, virial, extra=extra)
    assert frc_wire[:12] == b"FORCEREADY  "
    e_out, f_out, v_out, x_out = ipi.unpack_forceready(frc_wire)
    assert e_out == energy
    assert float(np.max(np.abs(f_out - forces))) == 0.0
    assert float(np.max(np.abs(v_out - virial))) == 0.0
    assert x_out == extra


@pytest.mark.parametrize(
    ("cv_kind", "atoms", "target", "kappa", "cv_params"),
    [
        (bridge.CV_DIST, (0, 1), 2.0, 0.35, None),
        (bridge.CV_ANGLE, (0, 1, 2), 1.8, 0.25, None),
        (bridge.CV_COORD, (0, 1), 0.5, 0.4, (2.5, 6.0, 12.0)),
        (bridge.CV_COORD, (0, 1), 0.4, 0.3, (1.8138357147217055, 6.0, 12.0)),
    ],
)
def test_plumed_umbrella_fd(
    cv_kind: int,
    atoms: tuple[int, ...],
    target: float,
    kappa: float,
    cv_params: tuple[float, float, float] | None,
) -> None:
    plumed = bridge.PLUMEDBridge()
    coords = np.array(
        [[0.0, 0.0, 0.0], [1.6, 0.8, 0.3], [0.4, 2.2, -0.5]],
        dtype=np.float64,
    )
    base_f = np.array(
        [[0.1, -0.1, 0.05], [-0.05, 0.05, 0.0], [-0.05, 0.05, -0.05]], dtype=np.float64
    )
    f_acc = base_f.copy()
    cv_val, eb, f_out = plumed.bias(
        coords,
        cv_kind=cv_kind,
        atoms=atoms,
        target=target,
        kappa=kappa,
        cv_params=cv_params,
        forces=f_acc,
    )
    assert f_out is f_acc
    assert abs(eb - 0.5 * kappa * (cv_val - target) ** 2) < 1e-14
    f_bias = f_out - base_f
    assert np.max(np.abs(np.sum(f_bias, axis=0))) < 1e-13

    eps = 1e-6
    f_fd = np.zeros_like(coords)
    for a in range(coords.shape[0]):
        for d in range(3):
            cp = coords.copy()
            cm = coords.copy()
            cp[a, d] += eps
            cm[a, d] -= eps
            _, ep, _ = plumed.bias(
                cp,
                cv_kind=cv_kind,
                atoms=atoms,
                target=target,
                kappa=kappa,
                cv_params=cv_params,
            )
            _, em, _ = plumed.bias(
                cm,
                cv_kind=cv_kind,
                atoms=atoms,
                target=target,
                kappa=kappa,
                cv_params=cv_params,
            )
            f_fd[a, d] = -(ep - em) / (2.0 * eps)
    assert np.max(np.abs(f_bias - f_fd)) < 1e-10


def test_phono3py_fc2_fc3_asr() -> None:
    ph = bridge.Phono3pyBridge()
    rng = np.random.default_rng(19)

    forces_au = rng.normal(size=(4, 5, 3)) * 0.05
    forces_ev = ph.export_forces(forces_au, zero_net=True)
    assert forces_ev.shape == (4, 5, 3)
    assert np.max(np.abs(np.sum(forces_ev, axis=1))) < 1e-12

    natm = 4
    fc2_raw = rng.normal(size=(natm, natm, 3, 3)) * 0.1
    fc2_ev, res2 = ph.export_fc2(fc2_raw, enforce_asr=True)
    assert res2 < 1e-12
    assert np.max(np.abs(np.sum(fc2_ev, axis=1))) < 1e-12
    assert np.max(np.abs(fc2_ev - np.transpose(fc2_ev, (1, 0, 3, 2)))) < 1e-12
    fc2_au_back = ph.import_fc2(fc2_ev)
    fc2_ev_rt, res2_rt = ph.export_fc2(fc2_au_back, enforce_asr=True)
    assert res2_rt < 1e-12
    assert np.max(np.abs(fc2_ev_rt - fc2_ev)) < 1e-12

    triplets = np.array(
        [[i, j, k] for i in range(natm) for j in range(natm) for k in range(natm)],
        dtype=np.int32,
    )
    fc3_raw = rng.normal(size=(len(triplets), 3, 3, 3)) * 0.02
    pack = ph.export_fc3(fc3_raw, triplets, natm, enforce_asr=True)
    assert pack["units"] == "eV/Angstrom^3"
    assert pack["asr_residual"] < 1e-12
    fc3_ev = pack["fc3"]
    for i in range(natm):
        for j in range(natm):
            mask = (triplets[:, 0] == i) & (triplets[:, 1] == j)
            assert np.max(np.abs(np.sum(fc3_ev[mask], axis=0))) < 1e-12
    fc3_au_back = ph.import_fc3(fc3_ev)
    pack_rt = ph.export_fc3(fc3_au_back, triplets, natm, enforce_asr=True)
    assert pack_rt["asr_residual"] < 1e-12
    assert np.max(np.abs(pack_rt["fc3"] - fc3_ev)) < 1e-12


def test_wannier_hr_trexio_roundtrip() -> None:
    wb = bridge.WannierBridge()
    r_int = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0]], dtype=np.int32)
    r_cart = r_int.astype(np.float64) * 5.2
    deg = np.array([1, 2, 2, 1], dtype=np.int32)
    rng = np.random.default_rng(31)
    ham_r = rng.normal(size=(4, 3, 3)) + 1j * rng.normal(size=(4, 3, 3))
    ham_r[0] = 0.5 * (ham_r[0] + ham_r[0].conj().T)

    hr_text = wb.dump_hr(ham_r, r_int, degeneracies=deg, unit="eV")
    loaded = wb.load_hr(hr_text, unit="eV")
    assert loaded["num_wann"] == 3
    assert loaded["nrpts"] == 4
    assert np.array_equal(loaded["r_int"], r_int)
    assert np.array_equal(loaded["degeneracies"], deg)
    assert np.max(np.abs(loaded["ham_r"] - ham_r)) < 1e-12

    tx = wb.dump_trexio(ham_r, r_int, r_cart=r_cart, degeneracies=deg)
    tx_loaded = wb.load_trexio(tx)
    assert np.array_equal(tx_loaded["r_int"], r_int)
    assert np.array_equal(tx_loaded["degeneracies"], deg)
    assert float(np.max(np.abs(tx_loaded["r_cart"] - r_cart))) == 0.0
    assert float(np.max(np.abs(tx_loaded["ham_r"] - ham_r))) == 0.0


def test_rks_h2o_lammps_openmm_live() -> None:
    coords_ang = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.757, 0.586, 0.0],
            [-0.757, 0.586, 0.0],
        ],
        dtype=np.float64,
    )
    mol = gto.Mole(
        atom=[
            ("O", tuple(coords_ang[0])),
            ("H", tuple(coords_ang[1])),
            ("H", tuple(coords_ang[2])),
        ],
        basis="sto-3g",
        unit="Angstrom",
    ).build()

    mf = dft.RKS(mol, xc="pbe")
    mf.run()
    grad_au = np.asarray(mf.nuc_grad_method().kernel(), dtype=np.float64)
    forces_au = -grad_au
    forces_au -= np.mean(forces_au, axis=0, keepdims=True)
    e_ha = float(mf.e_tot)

    lam = bridge.LAMMPSBridge(mol, xc="pbe", nthreads=1, zero_net=True)
    lam_frame = lam.evaluate(coords_ang)
    assert lam_frame.unit_sys == bridge.UNIT_LAMMPS
    assert abs(lam_frame.energy - e_ha * units.HARTREE_EV) < 1e-10
    assert (
        np.max(np.abs(lam_frame.forces - forces_au * (units.HARTREE_EV / units.BOHR)))
        < 1e-8
    )
    assert np.max(np.abs(np.sum(lam_frame.forces, axis=0))) < 1e-13
    assert isinstance(lam.ase_calculator(), GDFTCalculator)

    omm = bridge.OpenMMBridge(mol, xc="pbe", nthreads=1, zero_net=True)
    coords_nm = coords_ang * 0.1
    omm_frame = omm.evaluate(coords_nm)
    assert omm_frame.unit_sys == bridge.UNIT_OPENMM
    assert (
        abs(omm_frame.energy - e_ha * units.HARTREE_KJ) / abs(e_ha * units.HARTREE_KJ)
        < 1e-12
    )
    assert (
        np.max(
            np.abs(
                omm_frame.forces - forces_au * (units.HARTREE_KJ / (units.BOHR * 0.1))
            )
        )
        < 1e-8
    )
    assert np.max(np.abs(np.sum(omm_frame.forces, axis=0))) < 1e-12
